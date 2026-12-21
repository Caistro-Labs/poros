"""Fused Triton kernels for Qwen4's 4-stream Hyper-Connections (CUDA only; lazy import).

Qwen4 runs ``Qwen4MoeTextGatedResidual`` twice per layer (80x forward + 80x backward per
microbatch) over a 4-stream residual ``[B, S, 4 * H]`` (width 8,192). Naive PyTorch launches
~12 elementwise/norm/reshape ops per call, reading/writing ``[B, S, 8192]`` repeatedly.

This module provides deterministic, atomic-free Triton kernels with exact fp32 accumulation:
- ``_hc_group_rmsnorm_fwd`` / ``_hc_group_rmsnorm_bwd``: 4-group RMSNorm with ``(1 + weight)``.
- ``_hc_mix_fwd`` / ``_hc_mix_bwd``: fuses ``sigmoid(up) * hyper_normed -> mean(dim=-2)``.
- ``_hc_inject_add_fwd`` / ``_hc_inject_add_bwd``: fuses ``hyper + sub * inject`` and computes
  ``(d_sub, d_inject)`` in one pass without materializing ``[B, S, 4, H]`` grad buffers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None

__all__ = ["hc_pre", "hc_inject_add", "hc_inject_dsub"]


def _block_h(hidden_size: int) -> int:
    """The column block of the mix and injection kernels."""
    return 256 if hidden_size >= 256 else triton.next_power_of_2(hidden_size)


if triton is not None:

    @triton.jit
    def _group_rmsnorm_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, N_GROUPS, H, eps,
                                  BLOCK_H: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)  # token_idx * hc_count + group_idx
        g = row % N_GROUPS
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + g * H + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / H
        rstd = tl.math.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        y = (x * rstd) * (1.0 + w)
        tl.store(y_ptr + row * H + cols, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _group_rmsnorm_bwd_dx_kernel(dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, N_GROUPS, H,
                                     BLOCK_H: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        g = row % N_GROUPS
        cols = tl.arange(0, BLOCK_H)
        mask = cols < H
        dy = tl.load(dy_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + g * H + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        dy_w = dy * (1.0 + w)
        dot = tl.sum(dy_w * x_hat, axis=0) / H
        dx = rstd * (dy_w - x_hat * dot)
        tl.store(dx_ptr + row * H + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_mix_fwd_kernel(up_ptr, normed_ptr, out_ptr, T, HC: tl.constexpr, H,
                           BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        inv_hc = 1.0 / HC
        for g in tl.static_range(0, HC):
            off = (tok * HC + g) * H + cols
            u = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(normed_ptr + off, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(u)
            acc += sig * x
        acc = acc * inv_hc
        tl.store(out_ptr + tok * H + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_mix_bwd_kernel(dout_ptr, up_ptr, normed_ptr, dup_ptr, dnormed_ptr, T, HC: tl.constexpr,
                           H, BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        inv_hc = 1.0 / HC
        do = tl.load(dout_ptr + tok * H + cols, mask=mask, other=0.0).to(tl.float32) * inv_hc
        for g in tl.static_range(0, HC):
            off = (tok * HC + g) * H + cols
            u = tl.load(up_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(normed_ptr + off, mask=mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(u)
            du = do * x * sig * (1.0 - sig)
            dx = do * sig
            tl.store(dup_ptr + off, du.to(dup_ptr.dtype.element_ty), mask=mask)
            tl.store(dnormed_ptr + off, dx.to(dnormed_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_inject_add_fwd_kernel(hyper_ptr, sub_ptr, inj_ptr, out_ptr, T, HC: tl.constexpr, H,
                                  BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        sub = tl.load(sub_ptr + tok * H + cols, mask=mask, other=0.0).to(tl.float32)
        for g in tl.static_range(0, HC):
            w = tl.load(inj_ptr + tok * HC + g).to(tl.float32)
            off = (tok * HC + g) * H + cols
            hy = tl.load(hyper_ptr + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(out_ptr + off, (hy + sub * w).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_inject_add_bwd_kernel(dout_ptr, sub_ptr, inj_ptr, dsub_ptr, dinj_part_ptr, T,
                                  HC: tl.constexpr, H, N_BLOCKS, BLOCK_H: tl.constexpr):
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        sub = tl.load(sub_ptr + tok * H + cols, mask=mask, other=0.0).to(tl.float32)
        dsub = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for g in tl.static_range(0, HC):
            w = tl.load(inj_ptr + tok * HC + g).to(tl.float32)
            off = (tok * HC + g) * H + cols
            do = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dsub += do * w
            part = tl.sum(do * sub, axis=0)
            tl.store(dinj_part_ptr + (tok * HC + g) * N_BLOCKS + h_blk, part)
        tl.store(dsub_ptr + tok * H + cols, dsub.to(dsub_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _hc_inject_dsub_kernel(dout_ptr, inj_ptr, dsub_ptr, T, HC: tl.constexpr, H,
                               BLOCK_H: tl.constexpr):
        """Exact same fp32 loop order as ``_hc_inject_add_bwd_kernel`` for ``dsub`` alone."""
        tok = tl.program_id(0).to(tl.int64)
        h_blk = tl.program_id(1).to(tl.int64)
        cols = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < H
        dsub = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for g in tl.static_range(0, HC):
            w = tl.load(inj_ptr + tok * HC + g).to(tl.float32)
            off = (tok * HC + g) * H + cols
            do = tl.load(dout_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dsub += do * w
        tl.store(dsub_ptr + tok * H + cols, dsub.to(dsub_ptr.dtype.element_ty), mask=mask)


class _GroupRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, x: torch.Tensor, weight: torch.Tensor, hc_count: int, hidden_size: int, eps: float
    ):
        x_c = x.contiguous()
        orig_shape = x_c.shape
        rows = x_c.numel() // hidden_size
        y = torch.empty_like(x_c)
        rstd = torch.empty(rows, dtype=torch.float32, device=x_c.device)
        block_h = triton.next_power_of_2(hidden_size)
        _group_rmsnorm_fwd_kernel[(rows,)](
            x_c, weight, y, rstd, hc_count, hidden_size, eps, BLOCK_H=block_h, num_warps=4
        )
        ctx.save_for_backward(x_c, weight, rstd)
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        ctx.orig_shape = orig_shape
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, weight, rstd = ctx.saved_tensors
        hc_count, hidden_size = ctx.hc_count, ctx.hidden_size
        dy_c = dy.contiguous()
        rows = x_c.numel() // hidden_size
        dx = torch.empty_like(x_c)
        block_h = triton.next_power_of_2(hidden_size)
        _group_rmsnorm_bwd_dx_kernel[(rows,)](
            dy_c, x_c, weight, rstd, dx, hc_count, hidden_size, BLOCK_H=block_h, num_warps=4
        )
        dw = None
        if ctx.needs_input_grad[1]:
            x_hat = (x_c.reshape(-1, hidden_size).float() * rstd[:, None]).reshape(
                -1, hc_count * hidden_size
            )
            dw = (
                (dy_c.reshape(-1, hc_count * hidden_size).float() * x_hat)
                .sum(dim=0)
                .to(weight.dtype)
            )
        return dx, dw, None, None, None


class _HCMixFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, up: torch.Tensor, normed: torch.Tensor, hc_count: int, hidden_size: int):
        up_c = up.contiguous()
        norm_c = normed.contiguous()
        t = up_c.numel() // (hc_count * hidden_size)
        out = torch.empty((*up_c.shape[:-1], hidden_size), dtype=up_c.dtype, device=up_c.device)
        block_h = _block_h(hidden_size)
        grid = (t, triton.cdiv(hidden_size, block_h))
        _hc_mix_fwd_kernel[grid](
            up_c, norm_c, out, t, hc_count, hidden_size, BLOCK_H=block_h, num_warps=4
        )
        ctx.save_for_backward(up_c, norm_c)
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        ctx.block_h = block_h
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        up_c, norm_c = ctx.saved_tensors
        hc_count, hidden_size, block_h = ctx.hc_count, ctx.hidden_size, ctx.block_h
        dout_c = dout.contiguous()
        t = up_c.numel() // (hc_count * hidden_size)
        dup = torch.empty_like(up_c)
        dnorm = torch.empty_like(norm_c)
        grid = (t, triton.cdiv(hidden_size, block_h))
        _hc_mix_bwd_kernel[grid](
            dout_c, up_c, norm_c, dup, dnorm, t, hc_count, hidden_size, BLOCK_H=block_h, num_warps=4
        )
        return dup, dnorm, None, None


class _HCInjectAddFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hyper_input: torch.Tensor, sublayer_out: torch.Tensor, injection_weights: torch.Tensor
    ):
        hy_c = hyper_input.contiguous()
        sub_c = sublayer_out.contiguous()
        inj_c = injection_weights.contiguous()
        hc_count = inj_c.shape[-1]
        hidden_size = sub_c.shape[-1]
        t = sub_c.numel() // hidden_size
        out = torch.empty_like(hy_c)
        block_h = _block_h(hidden_size)
        grid = (t, triton.cdiv(hidden_size, block_h))
        _hc_inject_add_fwd_kernel[grid](
            hy_c, sub_c, inj_c, out, t, hc_count, hidden_size, BLOCK_H=block_h, num_warps=4
        )
        ctx.save_for_backward(sub_c, inj_c)
        ctx.hc_count = hc_count
        ctx.hidden_size = hidden_size
        ctx.block_h = block_h
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        sub_c, inj_c = ctx.saved_tensors
        hc_count, hidden_size, block_h = ctx.hc_count, ctx.hidden_size, ctx.block_h
        dout_c = dout.contiguous()
        t = sub_c.numel() // hidden_size
        n_blocks = triton.cdiv(hidden_size, block_h)
        dsub = torch.empty_like(sub_c)
        dinj_part = torch.empty((t * hc_count, n_blocks), dtype=torch.float32, device=sub_c.device)
        _hc_inject_add_bwd_kernel[(t, n_blocks)](dout_c, sub_c, inj_c, dsub, dinj_part, t, hc_count,
                                                 hidden_size, n_blocks, BLOCK_H=block_h,
                                                 num_warps=4)
        dinj = dinj_part.sum(dim=-1).reshape_as(inj_c).to(inj_c.dtype)
        # d_hyper_input is identically dout_c
        return dout_c, dsub, dinj


def _supported(x: torch.Tensor, hc_count: int, hidden_size: int) -> bool:
    return (
        triton is not None
        and x.is_cuda
        and hc_count in (2, 4, 8)
        and hidden_size <= 4096
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def hc_pre(hyper_input: torch.Tensor, norm_weight: torch.Tensor, eps: float,
           down_weight: torch.Tensor, up_weight: torch.Tensor, inject_weight: torch.Tensor | None,
           *, hc_count: int, hidden_size: int):
    """Fused ``Qwen4MoeTextGatedResidual.forward``. Each of the three projections is a weight
    or the module itself (a LoRA-adapted linear, ``poros.moe.adapters``), called as it is."""
    if not _supported(hyper_input, hc_count, hidden_size):
        raise ImportError("hc_kernels unsupported for this shape/device")

    def proj(w, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, w) if isinstance(w, torch.Tensor) else w(x)

    hyper_normed = _GroupRMSNormFn.apply(hyper_input, norm_weight, hc_count, hidden_size, eps)
    down = F.silu(proj(down_weight, hyper_normed) / hc_count)
    up = proj(up_weight, down)
    mixed = _HCMixFn.apply(up, hyper_normed, hc_count, hidden_size)
    if inject_weight is None:
        return mixed
    inject = 2.0 * torch.sigmoid(proj(inject_weight, hyper_normed) / hc_count)
    return mixed, hyper_input, inject


def hc_inject_add(
    hyper_input: torch.Tensor, sublayer_out: torch.Tensor, injection_weights: torch.Tensor
) -> torch.Tensor:
    """Fused 4-stream HC injection: hyper_input + broadcast(sublayer_out * injection_weights)."""
    hc_count = injection_weights.shape[-1]
    hidden_size = sublayer_out.shape[-1]
    if not _supported(hyper_input, hc_count, hidden_size):
        injection = sublayer_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
        return hyper_input + injection.flatten(-2)
    return _HCInjectAddFn.apply(hyper_input, sublayer_out, injection_weights)


def hc_inject_dsub(dout: torch.Tensor, injection_weights: torch.Tensor) -> torch.Tensor:
    """Compute ``d_sublayer_out`` for ``hc_inject_add``, bit-for-bit matching its backward."""
    hc_count = injection_weights.shape[-1]
    hidden_size = dout.shape[-1] // hc_count
    if _supported(dout, hc_count, hidden_size):
        dout_c = dout.contiguous()
        inj_c = injection_weights.contiguous()
        t = dout_c.numel() // (hc_count * hidden_size)
        block_h = _block_h(hidden_size)
        n_blocks = triton.cdiv(hidden_size, block_h)
        dsub = torch.empty(
            (*dout_c.shape[:-1], hidden_size), dtype=dout_c.dtype, device=dout_c.device
        )
        _hc_inject_dsub_kernel[(t, n_blocks)](
            dout_c, inj_c, dsub, t, hc_count, hidden_size, BLOCK_H=block_h, num_warps=4
        )
        return dsub
    return (dout.unflatten(-1, (hc_count, hidden_size)) * injection_weights.unsqueeze(-1)).sum(
        dim=-2
    )
