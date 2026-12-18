"""Gated DeltaNet kernels of Qwen4 MoE's linear-attention layers (CUDA only; lazy import).

``forward_gdn`` runs a layer's core on the card: the causal depthwise conv1d (k = 4) with its SiLU
on the ``[B, S, C]`` layout (``_CausalConv4SiLUFn``), the chunked gated delta rule
(``chunk_gdn_v2``: 64-token chunks; the decay, the unit lower-triangular inverse and the
recurrent state in fp32, the chunk products on bf16 Tensor Cores with fp32 accumulation) and the
gated RMSNorm (``_RMSNormGatedFn``). Its accuracy against ``torch_chunk_gated_delta_rule`` is
checked once per (card, dtype) (``probe``); it returns None where it does not run.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from poros.core.linear_attention import _l2norm

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

logger = logging.getLogger(__name__)

__all__ = ["forward_gdn", "probe", "chunk_gdn_v2"]

CHUNK_SIZE = 64
_PROBE_CACHE: dict[tuple[str, torch.dtype], bool] = {}


if triton is not None:

    @triton.jit
    def _inv_unit_tril_16(L_blk):
        """(I + L)^-1 of a 16x16 unit lower-triangular block, fp32: with N = -L (strictly lower,
        so N^16 = 0), (I + N)(I + N^2)(I + N^4)(I + N^8)."""
        r = tl.arange(0, 16)
        strict = r[:, None] > r[None, :]
        eye = tl.where(r[:, None] == r[None, :], 1.0, 0.0).to(tl.float32)
        N = tl.where(strict, -L_blk, 0.0).to(tl.float32)
        N2 = tl.dot(N, N, input_precision="ieee")
        N4 = tl.dot(N2, N2, input_precision="ieee")
        N8 = tl.dot(N4, N4, input_precision="ieee")
        A = tl.dot(eye + N, eye + N2, input_precision="ieee")
        B = tl.dot(eye + N4, eye + N8, input_precision="ieee")
        return tl.dot(A, B, input_precision="ieee")

    @triton.jit
    def _rmsnorm_gated_fwd_kernel(x_ptr, g_ptr, w_ptr, y_ptr, rstd_ptr, D: tl.constexpr, eps,
                                  USE_SIGMOID: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        x = tl.load(x_ptr + row * D + offs).to(tl.float32)
        g = tl.load(g_ptr + row * D + offs).to(tl.float32)
        w = tl.load(w_ptr + offs).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + row, rstd)
        xn = (x * rstd).to(x_ptr.dtype.element_ty).to(tl.float32) * w
        act = tl.sigmoid(g) if USE_SIGMOID else (g * tl.sigmoid(g))
        tl.store(y_ptr + row * D + offs, (xn * act).to(y_ptr.dtype.element_ty))

    @triton.jit
    def _rmsnorm_gated_bwd_kernel(dy_ptr, x_ptr, g_ptr, w_ptr, rstd_ptr, dx_ptr, dg_ptr,
                                  D: tl.constexpr, USE_SIGMOID: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, D)
        dy = tl.load(dy_ptr + row * D + offs).to(tl.float32)
        x = tl.load(x_ptr + row * D + offs).to(tl.float32)
        g = tl.load(g_ptr + row * D + offs).to(tl.float32)
        w = tl.load(w_ptr + offs).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        sig = tl.sigmoid(g)
        if USE_SIGMOID:
            act = sig
            dact = sig * (1.0 - sig)
        else:
            act = g * sig
            dact = sig * (1.0 + g * (1.0 - sig))
        dg = dy * (x_hat * w) * dact
        du = dy * act * w
        dot = tl.sum(du * x_hat, axis=0) / D
        dx = rstd * (du - x_hat * dot)
        tl.store(dx_ptr + row * D + offs, dx.to(dx_ptr.dtype.element_ty))
        tl.store(dg_ptr + row * D + offs, dg.to(dg_ptr.dtype.element_ty))

    @triton.jit
    def _causal_conv4_silu_fwd_kernel(x_ptr, w_ptr, y_ptr, B, S, C, BLOCK_S: tl.constexpr,
                                      BLOCK_C: tl.constexpr):
        """Causal depthwise conv1d (k = 4) + SiLU on the [B, S, C] layout."""
        b = tl.program_id(2).to(tl.int64)
        s0 = tl.program_id(0).to(tl.int64) * BLOCK_S
        c0 = tl.program_id(1).to(tl.int64) * BLOCK_C
        s = s0 + tl.arange(0, BLOCK_S)
        c = c0 + tl.arange(0, BLOCK_C)
        mc = c < C
        ms = s < S

        base = x_ptr + b * S * C
        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            wk = tl.load(w_ptr + c * 4 + k, mask=mc, other=0.0).to(tl.float32)
            sk = s - (3 - k)
            ok = ms & (sk >= 0)
            xk = tl.load(
                base + sk[:, None] * C + c[None, :], mask=ok[:, None] & mc[None, :], other=0.0
            ).to(tl.float32)
            acc += xk * wk[None, :]
        y = acc * tl.sigmoid(acc)
        tl.store(y_ptr + b * S * C + s[:, None] * C + c[None, :], y.to(y_ptr.dtype.element_ty),
                 mask=ms[:, None] & mc[None, :])

    @triton.jit
    def _causal_conv4_silu_bwd_kernel(dy_ptr, x_ptr, w_ptr, dx_ptr, B, S, C, BLOCK_S: tl.constexpr,
                                      BLOCK_C: tl.constexpr):
        """Atomic-free dX for causal depthwise conv1d(k=4) + SiLU on [B, S, C] layout."""
        b = tl.program_id(2).to(tl.int64)
        s0 = tl.program_id(0).to(tl.int64) * BLOCK_S
        c0 = tl.program_id(1).to(tl.int64) * BLOCK_C
        s = s0 + tl.arange(0, BLOCK_S)
        c = c0 + tl.arange(0, BLOCK_C)
        mc = c < C
        ms = s < S

        xbase = x_ptr + b * S * C
        dybase = dy_ptr + b * S * C
        dx = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        # x[s] contributes to pre-act z[t] for t = s + (3 - k), k in {0, 1, 2, 3}
        for k in tl.static_range(0, 4):
            wk = tl.load(w_ptr + c * 4 + k, mask=mc, other=0.0).to(tl.float32)
            t = s + (3 - k)
            mt = ms & (t < S)
            zt = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            for j in tl.static_range(0, 4):
                wj = tl.load(w_ptr + c * 4 + j, mask=mc, other=0.0).to(tl.float32)
                tj = t - (3 - j)
                ok = mt & (tj >= 0)
                xj = tl.load(
                    xbase + tj[:, None] * C + c[None, :], mask=ok[:, None] & mc[None, :], other=0.0
                ).to(tl.float32)
                zt += xj * wj[None, :]
            sig = tl.sigmoid(zt)
            dsilu = sig * (1.0 + zt * (1.0 - sig))
            dyt = tl.load(
                dybase + t[:, None] * C + c[None, :], mask=mt[:, None] & mc[None, :], other=0.0
            ).to(tl.float32)
            dx += (dyt * dsilu) * wk[None, :]

        tl.store(dx_ptr + b * S * C + s[:, None] * C + c[None, :], dx.to(dx_ptr.dtype.element_ty),
                 mask=ms[:, None] & mc[None, :])

    @triton.jit
    def _tril_inv_64_kernel(L_ptr, T_ptr, N):
        """Exact block 4x(16x16) unit lower-triangular inverse of [N, 64, 64] in fp32."""
        pid = tl.program_id(0).to(tl.int64)
        if pid >= N:
            return
        base_l = L_ptr + pid * 64 * 64
        base_t = T_ptr + pid * 64 * 64
        r = tl.arange(0, 16)
        c = tl.arange(0, 16)

        # Load diagonal 16x16 blocks and invert
        L00 = tl.load(base_l + r[:, None] * 64 + c[None, :])
        L11 = tl.load(base_l + (r[:, None] + 16) * 64 + (c[None, :] + 16))
        L22 = tl.load(base_l + (r[:, None] + 32) * 64 + (c[None, :] + 32))
        L33 = tl.load(base_l + (r[:, None] + 48) * 64 + (c[None, :] + 48))

        T00 = _inv_unit_tril_16(L00)
        T11 = _inv_unit_tril_16(L11)
        T22 = _inv_unit_tril_16(L22)
        T33 = _inv_unit_tril_16(L33)

        # Off-diagonal blocks
        L10 = tl.load(base_l + (r[:, None] + 16) * 64 + c[None, :])
        L20 = tl.load(base_l + (r[:, None] + 32) * 64 + c[None, :])
        L21 = tl.load(base_l + (r[:, None] + 32) * 64 + (c[None, :] + 16))
        L30 = tl.load(base_l + (r[:, None] + 48) * 64 + c[None, :])
        L31 = tl.load(base_l + (r[:, None] + 48) * 64 + (c[None, :] + 16))
        L32 = tl.load(base_l + (r[:, None] + 48) * 64 + (c[None, :] + 32))

        T10 = -tl.dot(T11, tl.dot(L10, T00, input_precision="ieee"), input_precision="ieee")
        T21 = -tl.dot(T22, tl.dot(L21, T11, input_precision="ieee"), input_precision="ieee")
        T32 = -tl.dot(T33, tl.dot(L32, T22, input_precision="ieee"), input_precision="ieee")

        T20 = -tl.dot(
            T22,
            tl.dot(L20, T00, input_precision="ieee") + tl.dot(L21, T10, input_precision="ieee"),
            input_precision="ieee",
        )
        T31 = -tl.dot(
            T33,
            tl.dot(L31, T11, input_precision="ieee") + tl.dot(L32, T21, input_precision="ieee"),
            input_precision="ieee",
        )
        T30 = -tl.dot(
            T33,
            tl.dot(L30, T00, input_precision="ieee")
            + tl.dot(L31, T10, input_precision="ieee")
            + tl.dot(L32, T20, input_precision="ieee"),
            input_precision="ieee",
        )

        zeros = tl.zeros((16, 16), dtype=tl.float32)
        # Store all 16 sub-blocks
        tl.store(base_t + r[:, None] * 64 + c[None, :], T00)
        tl.store(base_t + r[:, None] * 64 + (c[None, :] + 16), zeros)
        tl.store(base_t + r[:, None] * 64 + (c[None, :] + 32), zeros)
        tl.store(base_t + r[:, None] * 64 + (c[None, :] + 48), zeros)

        tl.store(base_t + (r[:, None] + 16) * 64 + c[None, :], T10)
        tl.store(base_t + (r[:, None] + 16) * 64 + (c[None, :] + 16), T11)
        tl.store(base_t + (r[:, None] + 16) * 64 + (c[None, :] + 32), zeros)
        tl.store(base_t + (r[:, None] + 16) * 64 + (c[None, :] + 48), zeros)

        tl.store(base_t + (r[:, None] + 32) * 64 + c[None, :], T20)
        tl.store(base_t + (r[:, None] + 32) * 64 + (c[None, :] + 16), T21)
        tl.store(base_t + (r[:, None] + 32) * 64 + (c[None, :] + 32), T22)
        tl.store(base_t + (r[:, None] + 32) * 64 + (c[None, :] + 48), zeros)

        tl.store(base_t + (r[:, None] + 48) * 64 + c[None, :], T30)
        tl.store(base_t + (r[:, None] + 48) * 64 + (c[None, :] + 16), T31)
        tl.store(base_t + (r[:, None] + 48) * 64 + (c[None, :] + 32), T32)
        tl.store(base_t + (r[:, None] + 48) * 64 + (c[None, :] + 48), T33)

    @triton.jit
    def _gdn_recurrence_fwd_bf16tc(q_ptr, k_ptr, u_ptr, w_ptr, m_ptr, g_last_ptr, h_hist_ptr,
                                   v_new_ptr, out_ptr, BH, NC, DK: tl.constexpr, DV: tl.constexpr,
                                   C: tl.constexpr, BV: tl.constexpr):
        """Fused chunk recurrence keeping S [DK, BV] in fp32 registers across all NC chunks,
        using BF16 Tensor Cores for [C, DK]@[DK, BV] and [DK, C]@[C, BV] products."""
        bh = tl.program_id(0).to(tl.int64)
        iv = tl.program_id(1).to(tl.int64)
        v_offs = iv * BV + tl.arange(0, BV)
        k_offs = tl.arange(0, DK)
        c_offs = tl.arange(0, C)

        S = tl.zeros((DK, BV), dtype=tl.float32)

        for i in range(0, NC):
            ci = bh * NC + i
            # Save pre-chunk state S for backward
            tl.store(h_hist_ptr + ci * DK * DV + k_offs[:, None] * DV + v_offs[None, :],
                     S.to(tl.bfloat16))
            w_tile = tl.load(w_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            u_tile = tl.load(u_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :]).to(
                tl.float32
            )
            v_new = u_tile - tl.dot(w_tile, S.to(tl.bfloat16))  # [C, BV] fp32
            tl.store(v_new_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :],
                     v_new.to(tl.bfloat16))

            q_tile = tl.load(q_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            m_tile = tl.load(m_ptr + ci * C * C + c_offs[:, None] * C + c_offs[None, :]).to(
                tl.bfloat16
            )
            inter = tl.dot(q_tile, S.to(tl.bfloat16))
            intra = tl.dot(m_tile, v_new.to(tl.bfloat16))
            tl.store(out_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :],
                     (inter + intra).to(out_ptr.dtype.element_ty))

            g_last = tl.load(g_last_ptr + ci)
            k_tile = tl.load(k_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            S = S * g_last + tl.dot(tl.trans(k_tile), v_new.to(tl.bfloat16))

    @triton.jit
    def _gdn_recurrence_bwd_bf16tc(q_ptr, k_ptr, w_ptr, m_ptr, g_last_ptr, h_hist_ptr, v_new_ptr,
                                   do_ptr, dq_ptr, dk_ptr, du_ptr, dw_ptr, dm_ptr, dglast_ptr, BH,
                                   NC, DK: tl.constexpr, DV: tl.constexpr, C: tl.constexpr,
                                   BV: tl.constexpr):
        """Reverse chunk recurrence keeping dS [DK, BV] in fp32 registers (BF16 Tensor Cores)."""
        bh = tl.program_id(0).to(tl.int64)
        iv = tl.program_id(1).to(tl.int64)
        v_offs = iv * BV + tl.arange(0, BV)
        k_offs = tl.arange(0, DK)
        c_offs = tl.arange(0, C)
        n_v = DV // BV

        dS = tl.zeros((DK, BV), dtype=tl.float32)

        for step in range(0, NC):
            i = NC - 1 - step
            ci = bh * NC + i
            S = tl.load(h_hist_ptr + ci * DK * DV + k_offs[:, None] * DV + v_offs[None, :]).to(
                tl.float32
            )
            do = tl.load(do_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :]).to(
                tl.bfloat16
            )
            v_new = tl.load(v_new_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :]).to(
                tl.bfloat16
            )
            m_tile = tl.load(m_ptr + ci * C * C + c_offs[:, None] * C + c_offs[None, :]).to(
                tl.bfloat16
            )
            k_tile = tl.load(k_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            q_tile = tl.load(q_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            w_tile = tl.load(w_ptr + ci * C * DK + c_offs[:, None] * DK + k_offs[None, :]).to(
                tl.bfloat16
            )
            g_last = tl.load(g_last_ptr + ci)

            # d_v_new = M^T @ dO + K @ dS
            dv_new = tl.dot(tl.trans(m_tile), do) + tl.dot(k_tile, dS.to(tl.bfloat16))
            tl.store(du_ptr + ci * C * DV + c_offs[:, None] * DV + v_offs[None, :],
                     dv_new.to(tl.bfloat16))

            # partial sums over the BV slices, one per (ci, iv): no atomics
            dq_part = tl.dot(do, tl.trans(S.to(tl.bfloat16)))
            dk_part = tl.dot(v_new, tl.trans(dS.to(tl.bfloat16)))
            dw_part = -tl.dot(dv_new.to(tl.bfloat16), tl.trans(S.to(tl.bfloat16)))
            dm_part = tl.dot(do, tl.trans(v_new))
            dg_part = tl.sum(S * dS)

            tl.store(dq_ptr + (ci * n_v + iv) * C * DK + c_offs[:, None] * DK + k_offs[None, :],
                     dq_part.to(tl.bfloat16))
            tl.store(dk_ptr + (ci * n_v + iv) * C * DK + c_offs[:, None] * DK + k_offs[None, :],
                     dk_part.to(tl.bfloat16))
            tl.store(dw_ptr + (ci * n_v + iv) * C * DK + c_offs[:, None] * DK + k_offs[None, :],
                     dw_part.to(tl.bfloat16))
            tl.store(dm_ptr + (ci * n_v + iv) * C * C + c_offs[:, None] * C + c_offs[None, :],
                     dm_part.to(tl.bfloat16))
            tl.store(dglast_ptr + ci * n_v + iv, dg_part)

            # Update dS for previous chunk: dS_prev = g_last * dS + Q^T @ dO - W^T @ d_v_new
            dS = (
                dS * g_last
                + tl.dot(tl.trans(q_tile), do)
                - tl.dot(tl.trans(w_tile), dv_new.to(tl.bfloat16))
            )


class _RMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float, use_sigmoid: bool
    ):
        x_c, g_c, w_c = x.contiguous(), g.contiguous(), w.contiguous()
        d = x_c.shape[-1]
        rows = x_c.numel() // d
        y = torch.empty_like(x_c)
        rstd = torch.empty(rows, dtype=torch.float32, device=x_c.device)
        _rmsnorm_gated_fwd_kernel[(rows,)](
            x_c, g_c, w_c, y, rstd, D=d, eps=eps, USE_SIGMOID=use_sigmoid, num_warps=4
        )
        ctx.save_for_backward(x_c, g_c, w_c, rstd)
        ctx.use_sigmoid = use_sigmoid
        ctx.d = d
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c, w_c, rstd = ctx.saved_tensors
        dy_c = dy.contiguous()
        d = ctx.d
        rows = x_c.numel() // d
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        _rmsnorm_gated_bwd_kernel[(rows,)](
            dy_c, x_c, g_c, w_c, rstd, dx, dg, D=d, USE_SIGMOID=ctx.use_sigmoid, num_warps=4
        )
        dw = None
        if ctx.needs_input_grad[2]:
            x_hat = x_c.reshape(rows, d).float() * rstd[:, None]
            act = (
                torch.sigmoid(g_c.reshape(rows, d).float())
                if ctx.use_sigmoid
                else F.silu(g_c.reshape(rows, d).float())
            )
            dw = (dy_c.reshape(rows, d).float() * x_hat * act).sum(dim=0).to(w_c.dtype)
        return dx, dg, dw, None, None


class _CausalConv4SiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        x_c, w_c = x.contiguous(), w.contiguous()
        B, S, C = x_c.shape
        y = torch.empty_like(x_c)
        grid = (triton.cdiv(S, 32), triton.cdiv(C, 64), B)
        _causal_conv4_silu_fwd_kernel[grid](
            x_c, w_c, y, B, S, C, BLOCK_S=32, BLOCK_C=64, num_warps=4
        )
        ctx.save_for_backward(x_c, w_c)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, S, C = x_c.shape
        dx = torch.empty_like(x_c)
        grid = (triton.cdiv(S, 32), triton.cdiv(C, 64), B)
        _causal_conv4_silu_bwd_kernel[grid](
            dy_c, x_c, w_c, dx, B, S, C, BLOCK_S=32, BLOCK_C=64, num_warps=4
        )
        # w is frozen in poros.moe; if ever trainable, compute exact dw via conv1d
        dw = None
        if ctx.needs_input_grad[1]:
            xt = x_c.transpose(1, 2).float()
            zt = F.conv1d(xt, w_c.float().unsqueeze(1), padding=3, groups=C)[:, :, :S]
            sig = torch.sigmoid(zt)
            dz = dy_c.transpose(1, 2).float() * (sig * (1.0 + zt * (1.0 - sig)))
            xpad = F.pad(xt, (3, 0))
            dw = torch.stack(
                [(dz * xpad[:, :, k : k + S]).sum(dim=(0, 2)) for k in range(4)], dim=-1
            ).to(w_c.dtype)
        return dx, dw


class _ChunkRecurrenceBF16TCFn(torch.autograd.Function):
    """The chunk recurrence (``_gdn_recurrence_*_bf16tc``) as an autograd function."""

    @staticmethod
    def forward(ctx, q, k, u, w, m, g_last):
        # Shapes: q/k/w [BH, NC, C, DK], u [BH, NC, C, DV], m [BH, NC, C, C], g_last [BH, NC]
        BH, NC, C, DK = q.shape
        DV = u.shape[-1]
        BV = 32 if DV >= 32 else DV
        q_c, k_c, u_c, w_c, m_c = (t.contiguous() for t in (q, k, u, w, m))
        gl_c = g_last.contiguous().float()
        h_hist = torch.empty((BH, NC, DK, DV), dtype=torch.bfloat16, device=q.device)
        v_new = torch.empty((BH, NC, C, DV), dtype=torch.bfloat16, device=q.device)
        out = torch.empty((BH, NC, C, DV), dtype=torch.bfloat16, device=q.device)
        _gdn_recurrence_fwd_bf16tc[(BH, DV // BV)](q_c, k_c, u_c, w_c, m_c, gl_c, h_hist, v_new,
                                                   out, BH, NC, DK=DK, DV=DV, C=C, BV=BV,
                                                   num_warps=4, num_stages=2)
        ctx.save_for_backward(q_c, k_c, w_c, m_c, gl_c, h_hist, v_new)
        ctx.BV = BV
        return out

    @staticmethod
    def backward(ctx, do):
        q_c, k_c, w_c, m_c, gl_c, h_hist, v_new = ctx.saved_tensors
        BH, NC, C, DK = q_c.shape
        DV = v_new.shape[-1]
        BV = ctx.BV
        n_v = DV // BV
        do_c = do.contiguous()

        dq_p = torch.empty((BH, NC, n_v, C, DK), dtype=torch.bfloat16, device=q_c.device)
        dk_p = torch.empty((BH, NC, n_v, C, DK), dtype=torch.bfloat16, device=q_c.device)
        dw_p = torch.empty((BH, NC, n_v, C, DK), dtype=torch.bfloat16, device=q_c.device)
        dm_p = torch.empty((BH, NC, n_v, C, C), dtype=torch.bfloat16, device=q_c.device)
        dg_p = torch.empty((BH, NC, n_v), dtype=torch.float32, device=q_c.device)
        du = torch.empty((BH, NC, C, DV), dtype=torch.bfloat16, device=q_c.device)

        _gdn_recurrence_bwd_bf16tc[(BH, n_v)](q_c, k_c, w_c, m_c, gl_c, h_hist, v_new, do_c, dq_p,
                                              dk_p, du, dw_p, dm_p, dg_p, BH, NC, DK=DK, DV=DV, C=C,
                                              BV=BV, num_warps=4, num_stages=2)
        return (dq_p.float().sum(dim=2), dk_p.float().sum(dim=2), du.float(),
                dw_p.float().sum(dim=2), dm_p.float().sum(dim=2), dg_p.sum(dim=2))


class _TrilInv64Fn(torch.autograd.Function):
    """Exact unit lower-triangular inverse ``T = (I + L_strict)^-1`` for ``[N, 64, 64]``."""

    @staticmethod
    def forward(ctx, L: torch.Tensor):
        L_c = L.contiguous().float()
        N = L_c.shape[0]
        T = torch.empty_like(L_c)
        _tril_inv_64_kernel[(N,)](L_c, T, N, num_warps=4)
        ctx.save_for_backward(T)
        return T

    @staticmethod
    def backward(ctx, dT: torch.Tensor):
        (T,) = ctx.saved_tensors
        # d(A^-1) = -A^-T @ dT @ A^-T
        dL = -torch.bmm(torch.bmm(T.transpose(-1, -2), dT.float()), T.transpose(-1, -2))
        return dL.tril(-1)


def chunk_gdn_v2(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor,
                  beta: torch.Tensor) -> torch.Tensor:
    """The chunked gated delta rule with q/k l2-normalized in fp32 (64-token chunks)."""
    initial_dtype = query.dtype
    B, S, num_k_heads, dk = key.shape
    num_v_heads, dv = value.shape[-2:]
    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = query.transpose(1, 2).float()
    k = key.transpose(1, 2).float()
    v = value.transpose(1, 2).float()
    beta_f = beta.transpose(1, 2).float()
    decay = g.transpose(1, 2).float()

    q = _l2norm(q) * (dk**-0.5)
    k = _l2norm(k)

    C = CHUNK_SIZE
    pad = (C - S % C) % C
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        beta_f, decay = (F.pad(x, (0, pad)) for x in (beta_f, decay))

    BH = B * num_v_heads
    NC = (S + pad) // C
    q = q.reshape(BH, NC, C, dk)
    k = k.reshape(BH, NC, C, dk)
    v = v.reshape(BH, NC, C, dv)
    beta_f = beta_f.reshape(BH, NC, C)
    decay = decay.reshape(BH, NC, C)

    cum_decay = decay.cumsum(dim=-1)
    triu = torch.ones((C, C), dtype=torch.bool, device=q.device).triu(1)
    pw = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(triu, float("-inf")).exp()

    k_beta = k * beta_f.unsqueeze(-1)
    v_beta = v * beta_f.unsqueeze(-1)
    exp_cd = cum_decay.exp()

    # BF16 Tensor-Core intra-chunk Gram matrices (fp32 accumulation via bf16 matmul)
    ut_sys = (
        torch.matmul(k_beta.to(torch.bfloat16), k.to(torch.bfloat16).transpose(-1, -2)).float()
    ) * pw
    intra_m = (
        torch.matmul(q.to(torch.bfloat16), k.to(torch.bfloat16).transpose(-1, -2)).float()
    ) * pw

    # the 64x64 unit-triangular inverse in registers (``_tril_inv_64_kernel``)
    T = _TrilInv64Fn.apply(ut_sys.reshape(BH * NC, C, C)).reshape(BH, NC, C, C)
    T_bf16 = T.to(torch.bfloat16)
    u = torch.matmul(T_bf16, v_beta.to(torch.bfloat16))  # [BH, NC, C, DV]
    w = torch.matmul(T_bf16, (k_beta * exp_cd.unsqueeze(-1)).to(torch.bfloat16))  # [BH, NC, C, DK]

    q_dec = (q * exp_cd.unsqueeze(-1)).to(torch.bfloat16)
    k_dec = (k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)).to(torch.bfloat16)
    g_last = cum_decay[..., -1].exp()

    out = _ChunkRecurrenceBF16TCFn.apply(q_dec, k_dec, u, w, intra_m.to(torch.bfloat16), g_last)
    out = out.reshape(B, num_v_heads, S + pad, dv)[:, :, :S].transpose(1, 2).contiguous()
    return out.to(initial_dtype)


def probe(device: torch.device, dtype: torch.dtype) -> bool:
    """Verify GDN v2 fwd/bwd accuracy against torch_chunk_gated_delta_rule once per card."""
    if triton is None or device.type != "cuda":
        return False
    key = (str(device), dtype)
    ok = _PROBE_CACHE.get(key)
    if ok is not None:
        return ok
    try:
        from poros.moe.qwen4.modeling import torch_chunk_gated_delta_rule

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[dev_idx]), torch.enable_grad():
            torch.manual_seed(0)
            q = torch.randn(1, 128, 2, 128, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(1, 128, 2, 128, device=device, dtype=dtype, requires_grad=True)
            v = torch.randn(1, 128, 4, 128, device=device, dtype=dtype, requires_grad=True)
            g = -F.softplus(
                torch.randn(1, 128, 4, device=device, dtype=torch.float32)
            ).requires_grad_(True)
            beta = torch.sigmoid(torch.randn(1, 128, 4, device=device, dtype=dtype)).requires_grad_(
                True
            )

            o_ref, _ = torch_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
            go = torch.randn_like(o_ref)
            g_ref = torch.autograd.grad(o_ref, (q, k, v, g, beta), go)

            q2, k2, v2, g2, b2 = (
                t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)
            )
            o_v2 = chunk_gdn_v2(q2, k2, v2, g2, b2)
            g_v2 = torch.autograd.grad(o_v2, (q2, k2, v2, g2, b2), go)

        fwd_err = (o_v2.float() - o_ref.float()).norm() / o_ref.float().norm().clamp_min(1e-6)
        bwd_err = max(
            (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-6)
            for a, b in zip(g_v2, g_ref, strict=True)
        )
        ok = bool(fwd_err < 2e-2 and bwd_err < 5e-2)
        if not ok:
            logger.warning(
                "Qwen4 GDN v2 probe failed (fwd=%.4f, bwd=%.4f); falling back", fwd_err, bwd_err
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Qwen4 GDN v2 probe raised %s: %s; falling back", type(exc).__name__, exc)
        ok = False
    _PROBE_CACHE[key] = ok
    return ok


def forward_gdn(mixed_qkv: torch.Tensor, conv_weight: torch.Tensor, a: torch.Tensor,
                b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor, z: torch.Tensor,
                norm_weight: torch.Tensor, *, key_dim: int, value_dim: int, head_k_dim: int,
                head_v_dim: int, eps: float, gate_activation: str,
                conv_activation: str) -> Optional[torch.Tensor]:
    """Run full GDN v2 fused stack on CUDA; returns None to fall back to reference."""
    if (
        triton is None
        or not mixed_qkv.is_cuda
        or conv_weight.shape[-1] != 4
        or conv_activation not in ("silu", "swish")
        or gate_activation not in ("sigmoid", "silu")
        or (head_k_dim & (head_k_dim - 1)) != 0
        or (head_v_dim & (head_v_dim - 1)) != 0
        or head_k_dim > 128
        or head_v_dim > 128
    ):
        return None
    if not probe(mixed_qkv.device, mixed_qkv.dtype):
        return None

    B, S, _ = mixed_qkv.shape
    conv_out = _CausalConv4SiLUFn.apply(mixed_qkv, conv_weight)
    query, key, value = torch.split(conv_out, [key_dim, key_dim, value_dim], dim=-1)
    query = query.reshape(B, S, -1, head_k_dim)
    key = key.reshape(B, S, -1, head_k_dim)
    value = value.reshape(B, S, -1, head_v_dim)

    beta = b.sigmoid()
    g = -a_log.float().exp() * F.softplus(a.float() + dt_bias)

    from poros.moe.qwen4.gdn_graphs import chunk  # from a graph of the shape where one serves

    core = chunk(query, key, value, g, beta)
    normed = _RMSNormGatedFn.apply(core.reshape(-1, head_v_dim), z.reshape(-1, head_v_dim),
                                   norm_weight, eps, gate_activation == "sigmoid")
    return normed.reshape(B, S, -1)

