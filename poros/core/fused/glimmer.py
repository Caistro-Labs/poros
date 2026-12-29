"""Fused Triton kernels, autograd Functions, and decoder-layer forward for Muse Glimmer.

All kernel math is fp32, fixed launch configuration per shape, no atomics, int64 element offsets,
and CUDA-graph capturable (no host sync, no value-dependent allocation or control flow).
"""

from __future__ import annotations

import contextlib
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from poros.core.fused import frozen_keep
from poros.core.fused.launch import launch

_GATE_BLOCK = 1024
_PE_CACHE = "_poros_glimmer_packed_pe"


def _norm_warps(block: int) -> int:
    return 8 if block >= 4096 else 4


def _qk_warps(block_half: int) -> int:
    return 4 if block_half >= 128 else 2


@triton.jit
def _qk_norm_rope_fwd(
    q_in, k_in, cos, sin, q_out, k_out, rstd,
    S, BC, Hq, Hkv, qk_scale, eps,
    HALF: tl.constexpr, BLOCK_HALF: tl.constexpr, HAS_ROPE: tl.constexpr,
):
    """One head-row of fused Q/K weightless RMSNorm, Q scaling, optional RoPE, and transpose
    from [B, S, H*D] to [B, H, S, D] in fp32; saves per-head-row rstd for the backward."""
    pid = tl.program_id(0).to(tl.int64)
    Htot = Hq + Hkv
    m = pid // Htot
    h = pid % Htot
    b = m // S
    s = m % S
    is_q = h < Hq

    oh = tl.arange(0, BLOCK_HALF)
    mh = oh < HALF
    D = 2 * HALF

    x1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    x2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    if is_q:
        in_base = (m * Hq + h) * D
        x1 = tl.load(q_in + in_base + oh, mask=mh, other=0.0)
        x2 = tl.load(q_in + in_base + HALF + oh, mask=mh, other=0.0)
    else:
        hk = h - Hq
        in_base = (m * Hkv + hk) * D
        x1 = tl.load(k_in + in_base + oh, mask=mh, other=0.0)
        x2 = tl.load(k_in + in_base + HALF + oh, mask=mh, other=0.0)

    var = tl.sum(x1 * x1 + x2 * x2, axis=0) / D
    r = 1.0 / tl.sqrt(var + eps)
    tl.store(rstd + pid, r)

    u1 = x1 * r
    u2 = x2 * r
    if is_q:
        u1 = u1 * qk_scale
        u2 = u2 * qk_scale

    if HAS_ROPE:
        crow = (b % BC) * S + s
        c_base = crow * D
        c1 = tl.load(cos + c_base + oh, mask=mh, other=0.0)
        c2 = tl.load(cos + c_base + HALF + oh, mask=mh, other=0.0)
        s1 = tl.load(sin + c_base + oh, mask=mh, other=0.0)
        s2 = tl.load(sin + c_base + HALF + oh, mask=mh, other=0.0)
        y1 = u1 * c1 - u2 * s1
        y2 = u2 * c2 + u1 * s2
    else:
        y1 = u1
        y2 = u2

    if is_q:
        out_base = ((b * Hq + h) * S + s) * D
        tl.store(q_out + out_base + oh, y1, mask=mh)
        tl.store(q_out + out_base + HALF + oh, y2, mask=mh)
    else:
        hk = h - Hq
        out_base = ((b * Hkv + hk) * S + s) * D
        tl.store(k_out + out_base + oh, y1, mask=mh)
        tl.store(k_out + out_base + HALF + oh, y2, mask=mh)


@triton.jit
def _qk_norm_rope_bwd(
    dq_out, dk_out, q_in, k_in, cos, sin, rstd, dq_in, dk_in,
    dq_sb, dq_sh, dq_ss, dk_sb, dk_sh, dk_ss,
    S, BC, Hq, Hkv, qk_scale,
    HALF: tl.constexpr, BLOCK_HALF: tl.constexpr, HAS_ROPE: tl.constexpr,
):
    """One head-row of the backward of ``_qk_norm_rope_fwd`` in fp32 (accepts arbitrary last-
    contiguous strides on ``dq_out`` and ``dk_out``)."""
    pid = tl.program_id(0).to(tl.int64)
    Htot = Hq + Hkv
    m = pid // Htot
    h = pid % Htot
    b = m // S
    s = m % S
    is_q = h < Hq

    oh = tl.arange(0, BLOCK_HALF)
    mh = oh < HALF
    D = 2 * HALF

    dy1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dy2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    x1 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    x2 = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    if is_q:
        dy_base = b * dq_sb + h * dq_sh + s * dq_ss
        dy1 = tl.load(dq_out + dy_base + oh, mask=mh, other=0.0)
        dy2 = tl.load(dq_out + dy_base + HALF + oh, mask=mh, other=0.0)
        in_base = (m * Hq + h) * D
        x1 = tl.load(q_in + in_base + oh, mask=mh, other=0.0)
        x2 = tl.load(q_in + in_base + HALF + oh, mask=mh, other=0.0)
    else:
        hk = h - Hq
        dy_base = b * dk_sb + hk * dk_sh + s * dk_ss
        dy1 = tl.load(dk_out + dy_base + oh, mask=mh, other=0.0)
        dy2 = tl.load(dk_out + dy_base + HALF + oh, mask=mh, other=0.0)
        in_base = (m * Hkv + hk) * D
        x1 = tl.load(k_in + in_base + oh, mask=mh, other=0.0)
        x2 = tl.load(k_in + in_base + HALF + oh, mask=mh, other=0.0)

    if HAS_ROPE:
        crow = (b % BC) * S + s
        c_base = crow * D
        c1 = tl.load(cos + c_base + oh, mask=mh, other=0.0)
        c2 = tl.load(cos + c_base + HALF + oh, mask=mh, other=0.0)
        s1 = tl.load(sin + c_base + oh, mask=mh, other=0.0)
        s2 = tl.load(sin + c_base + HALF + oh, mask=mh, other=0.0)
        du1 = dy1 * c1 + dy2 * s2
        du2 = dy2 * c2 - dy1 * s1
    else:
        du1 = dy1
        du2 = dy2

    g1 = du1
    g2 = du2
    if is_q:
        g1 = g1 * qk_scale
        g2 = g2 * qk_scale

    r = tl.load(rstd + pid)
    xh1 = x1 * r
    xh2 = x2 * r
    c = tl.sum(xh1 * g1 + xh2 * g2, axis=0) / D
    dx1 = (g1 - xh1 * c) * r
    dx2 = (g2 - xh2 * c) * r

    if is_q:
        out_base = (m * Hq + h) * D
        tl.store(dq_in + out_base + oh, dx1, mask=mh)
        tl.store(dq_in + out_base + HALF + oh, dx2, mask=mh)
    else:
        hk = h - Hq
        out_base = (m * Hkv + hk) * D
        tl.store(dk_in + out_base + oh, dx1, mask=mh)
        tl.store(dk_in + out_base + HALF + oh, dx2, mask=mh)


@triton.jit
def _gate_mul_fwd(o, g, y, N, BLOCK: tl.constexpr):
    """Elementwise y = o * sigmoid(g) in fp32."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    ov = tl.load(o + offs, mask=m, other=0.0)
    gv = tl.load(g + offs, mask=m, other=0.0)
    s = 1.0 / (1.0 + tl.exp(-gv))
    tl.store(y + offs, ov * s, mask=m)


@triton.jit
def _gate_mul_bwd(dy, o, g, do, dg, N, BLOCK: tl.constexpr):
    """Elementwise backward of y = o * sigmoid(g) in fp32."""
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    dyv = tl.load(dy + offs, mask=m, other=0.0)
    ov = tl.load(o + offs, mask=m, other=0.0)
    gv = tl.load(g + offs, mask=m, other=0.0)
    s = 1.0 / (1.0 + tl.exp(-gv))
    dov = dyv * s
    dgv = dov * ov * (1.0 - s)
    tl.store(do + offs, dov, mask=m)
    tl.store(dg + offs, dgv, mask=m)


@triton.jit
def _rmsnorm_residual_fwd(
    x, res, w, y, rstd, H, eps, BLOCK: tl.constexpr, ONE: tl.constexpr = True,
):
    """One row: y = res + w * (x * rsqrt(mean(x^2) + eps)) in fp32; ``ONE`` forms weight 1 + w."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < H
    base = row * H + cols
    xv = tl.load(x + base, mask=m, other=0.0)
    var = tl.sum(xv * xv, axis=0) / H
    r = 1.0 / tl.sqrt(var + eps)
    wv = tl.load(w + cols, mask=m, other=0.0)
    if ONE:
        wv = 1.0 + wv
    rv = tl.load(res + base, mask=m, other=0.0)
    tl.store(y + base, rv + wv * (xv * r), mask=m)
    tl.store(rstd + row, r)


class QKNormRope(torch.autograd.Function):
    """Fused Q/K weightless RMSNorm, Q scale, optional RoPE, and ``[B, S, H*D] -> [B, H, S, D]``
    transpose in fp32, one kernel per pass for Q and K together."""

    @staticmethod
    def forward(
        ctx: Any,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        qk_scale: float,
        eps: float,
        head_dim: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, q_dim = q_in.shape
        Hq, Hkv = q_dim // head_dim, k_in.shape[2] // head_dim
        has_rope = cos is not None
        cos_c = cos.contiguous() if has_rope else None
        sin_c = sin.contiguous() if has_rope else None
        bc = int(cos_c.shape[0]) if has_rope else 1
        q_c = q_in.contiguous()
        k_c = k_in.contiguous()
        M = B * S
        Htot = Hq + Hkv
        q_out = torch.empty((B, Hq, S, head_dim), dtype=torch.float32, device=q_in.device)
        k_out = torch.empty((B, Hkv, S, head_dim), dtype=torch.float32, device=q_in.device)
        rstd = torch.empty(M * Htot, dtype=torch.float32, device=q_in.device)

        half = head_dim // 2
        block_half = 1 << (half - 1).bit_length()
        scale_f = float(qk_scale)
        launch(
            _qk_norm_rope_fwd, (M * Htot,),
            q_c, k_c,
            cos_c if has_rope else q_c, sin_c if has_rope else q_c,
            q_out, k_out, rstd,
            S, bc, Hq, Hkv, scale_f, float(eps),
            HALF=half, BLOCK_HALF=block_half, HAS_ROPE=has_rope,
            enable_fp_fusion=True, num_warps=_qk_warps(block_half),
        )
        ctx.save_for_backward(q_c, k_c, rstd, cos_c, sin_c)
        ctx.meta = (B, S, Hq, Hkv, head_dim, scale_f, has_rope)
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq: Optional[torch.Tensor], dk: Optional[torch.Tensor]):
        q_c, k_c, rstd, cos_c, sin_c = ctx.saved_tensors
        B, S, Hq, Hkv, head_dim, scale_f, has_rope = ctx.meta
        need_q = dq is not None and ctx.needs_input_grad[0]
        need_k = dk is not None and ctx.needs_input_grad[1]
        if not need_q and not need_k:
            return None, None, None, None, None, None, None

        if not need_q:
            dq = q_c.new_zeros(head_dim).expand(B, Hq, S, head_dim)
        elif dq.stride(-1) != 1:
            dq = dq.contiguous()
        if not need_k:
            dk = k_c.new_zeros(head_dim).expand(B, Hkv, S, head_dim)
        elif dk.stride(-1) != 1:
            dk = dk.contiguous()

        M = B * S
        Htot = Hq + Hkv
        dq_in = torch.empty_like(q_c)
        dk_in = torch.empty_like(k_c)
        half = head_dim // 2
        block_half = 1 << (half - 1).bit_length()
        bc = int(cos_c.shape[0]) if has_rope else 1
        launch(
            _qk_norm_rope_bwd, (M * Htot,),
            dq, dk, q_c, k_c,
            cos_c if has_rope else q_c, sin_c if has_rope else q_c,
            rstd, dq_in, dk_in,
            dq.stride(0), dq.stride(1), dq.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2),
            S, bc, Hq, Hkv, scale_f,
            HALF=half, BLOCK_HALF=block_half, HAS_ROPE=has_rope,
            enable_fp_fusion=True, num_warps=_qk_warps(block_half),
        )
        return (dq_in if need_q else None, dk_in if need_k else None,
                None, None, None, None, None)


class GateMul(torch.autograd.Function):
    """Fused attention output gate: ``o.reshape(g.shape) * sigmoid(g)`` in fp32, one kernel per
    pass. Accepts contiguous ``[B, S, H, D]`` from ``attn32`` without a reshape copy."""

    @staticmethod
    def forward(ctx: Any, o: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        o_c = o.contiguous()
        g_c = g.contiguous()
        y = torch.empty_like(g_c)
        N = g_c.numel()
        if N > 0:
            launch(
                _gate_mul_fwd, (triton.cdiv(N, _GATE_BLOCK),),
                o_c.view(-1), g_c.view(-1), y.view(-1), N,
                BLOCK=_GATE_BLOCK, enable_fp_fusion=True, num_warps=4,
            )
        ctx.save_for_backward(o_c, g_c)
        return y

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        o_c, g_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        do = torch.empty_like(o_c)
        dg = torch.empty_like(g_c)
        N = g_c.numel()
        if N > 0:
            launch(
                _gate_mul_bwd, (triton.cdiv(N, _GATE_BLOCK),),
                dy_c.view(-1), o_c.view(-1), g_c.view(-1), do.view(-1), dg.view(-1), N,
                BLOCK=_GATE_BLOCK, enable_fp_fusion=True, num_warps=4,
            )
        return do, dg


class RMSNormResidual(torch.autograd.Function):
    """Fused ``res + RMSNorm(x, w, eps, one=True)`` on an fp32 input with a frozen weight: one
    kernel forward, ``_rmsnorm_bwd`` for ``dx`` and ``dy`` returned directly as ``dres``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        res: torch.Tensor,
        w: torch.Tensor,
        eps: float,
        one: bool = True,
    ) -> torch.Tensor:
        H = x.shape[-1]
        x2 = x.reshape(-1, H).contiguous()
        res2 = res.reshape(-1, H).contiguous()
        w1 = w.contiguous()
        M = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty(M, dtype=torch.float32, device=x.device)
        block = 1 << (H - 1).bit_length()
        launch(
            _rmsnorm_residual_fwd, (M,),
            x2, res2, w1, y, rstd, H, float(eps),
            BLOCK=block, ONE=one, enable_fp_fusion=True, num_warps=_norm_warps(block),
        )
        ctx.save_for_backward(x2, w1, rstd)
        ctx.shape, ctx.one = x.shape, one
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        from poros.core.fused import kernels as K

        x2, w1, rstd = ctx.saved_tensors
        M, H = x2.shape
        dx_out: Optional[torch.Tensor] = None
        if ctx.needs_input_grad[0]:
            dy2 = dy.reshape(M, H).contiguous()
            dx = torch.empty_like(x2)
            block = 1 << (H - 1).bit_length()
            K.launch(
                K._rmsnorm_bwd, (M,),
                dy2, x2, w1, rstd, dx, H,
                BLOCK=block, ONE=ctx.one, enable_fp_fusion=True, num_warps=_norm_warps(block),
            )
            dx_out = dx.view(ctx.shape)
        dres_out = dy if ctx.needs_input_grad[1] else None
        return dx_out, dres_out, None, None, None


def _lora_drops(mod: nn.Module, adapter: str) -> bool:
    drop = mod.lora_dropout[adapter]
    if isinstance(drop, nn.Identity):
        return False
    if isinstance(drop, nn.Dropout):
        return float(drop.p) > 0.0 and drop.training
    return True


def _pack_rows(t: torch.Tensor, rows: Tuple[int, ...], seg: Tuple[int, ...]) -> torch.Tensor:
    """Rows of ``t`` [1 or B, S, D] packed: row r's first ``rows[r]`` positions, zeros after them
    to ``seg[r]``, the rows concatenated ([1, sum(seg), D])."""
    if len(rows) == 1 and seg == rows:
        return t[:, :rows[0]]
    bc = t.shape[0]
    return torch.cat([F.pad(t[r if bc > 1 else 0, :n], (0, 0, 0, L - n))
                      for r, (n, L) in enumerate(zip(rows, seg))], dim=0).unsqueeze(0)


def _packed_pe(mask: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rows: Tuple[int, ...],
               seg: Tuple[int, ...]) -> Tuple[torch.Tensor, torch.Tensor]:
    """The rotary tables ``[1 or B, S, D]`` packed as the hidden states are (``_pack_rows``),
    once a micro-batch: kept on its mask, which every layer of it (and their rematerialization)
    gets."""
    kept = getattr(mask, _PE_CACHE, None)
    if kept is None or kept[0] is not cos or kept[1] is not sin or kept[2] != seg:
        with torch.no_grad():
            kept = (cos, sin, seg, _pack_rows(cos, rows, seg), _pack_rows(sin, rows, seg))
        setattr(mask, _PE_CACHE, kept)
    return kept[3], kept[4]


def glimmer_layer_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.Tensor] = None,
    past_key_values: Any = None,
    **kwargs: Any,
) -> torch.Tensor:
    """MuseGlimmerTextDecoderLayer forward over Poros's fused pieces (centered RMSNorm, QKV
    LoraLinears group, QKNormRope, attn32, GateMul, SwiGLUMLP, RMSNormResidual). Right-padded
    micro-batches tagged by ``layer_graphs.tag_rows`` run packed over their real tokens with
    per-row causal attention and zeroed padding outputs; falls back to ``self._poros_orig_forward``
    whenever unmasked causal fp32 execution does not apply."""
    import poros.core.fused as fused
    from poros.core.fused import glimmer_layer, layer_graphs, lora

    def _fallback() -> torch.Tensor:
        return self._poros_orig_forward(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )

    attn, mlp = self.self_attn, self.mlp
    B, S = hidden_states.shape[:2] if hidden_states.dim() == 3 else (0, 0)
    linears = (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj,
               mlp.gate_proj, mlp.up_proj, mlp.down_proj)
    norms = (self.input_layernorm, self.post_attention_layernorm,
             self.pre_feedforward_layernorm, self.post_feedforward_layernorm)
    window = attn.sliding_window
    pe = position_embeddings
    # a right-padded micro-batch's mask (layer_graphs.tag_rows) carries per-row lengths; pack real
    # tokens so frozen GEMMs, norms and MLP skip padding, and run attn32 causally per row
    rows = getattr(attention_mask, "_poros_lg_rows", None) if attention_mask is not None else None
    masked = attention_mask is not None and rows is None
    pack = rows is not None and any(n < S for n in rows)
    # packed one-row micro-batches (block_major._pack): each row as its micro-batch runs alone (its
    # graph's padding to whole chunks on a rotary layer), the adapters per micro-batch (segments)
    one = (pack and B > 1 and getattr(attention_mask, layer_graphs.MICRO_BATCHES, False)
           and fused.fixed_gemms(self))
    seg = tuple(layer_graphs.one_row_length(self, n) for n in rows) if one else rows
    max_len = max(rows) if pack else S
    if (masked or past_key_values is not None or not S
            or not fused._usable(hidden_states)
            # rows past a sliding window, their lengths known: attn32's own window, where it has one
            or (window is not None and max_len > window
                and (rows is None or attn.head_dim not in (64, 128)))
            or (attn.training and attn.attention_dropout > 0)
            or attn.head_dim not in (64, 128, 256) or attn.qk_norm.with_scale
            or any(fused._adapter(m) is None or _lora_drops(m, fused._adapter(m))
                   for m in linears)
            or not all(fused._frozen_f32(n.weight, hidden_states) for n in norms)
            or (pe is not None and not (len(pe) == 2
                                        and pe[0].dtype == torch.float32
                                        and pe[1].dtype == torch.float32
                                        and pe[0].dim() == 3 and pe[1].shape == pe[0].shape
                                        and pe[0].shape[1] == S
                                        and pe[0].shape[0] in (1, B)
                                        and pe[0].shape[2] == attn.head_dim))):
        return _fallback()
    head_dim = attn.head_dim
    Hkv = attn.k_proj.base_layer.out_features // head_dim
    cos, sin = pe if pe is not None else (None, None)

    if pack:
        x = _pack_rows(hidden_states, rows, seg)
        if cos is not None:
            cos, sin = _packed_pe(attention_mask, cos, sin, rows, seg)
        b_eff, s_eff = 1, sum(seg)
    else:
        x = hidden_states
        b_eff, s_eff = B, S
    within = seg if pack and B > 1 else None  # the rows the attention keeps apart
    # block-major's two passes: without gradients, and again where the output only roots them
    grad = torch.is_grad_enabled()
    if not one and self.__dict__.get("_poros_two_passes") and (
            not grad or self.__dict__.get("_poros_output_unused")
            # torch.utils.checkpoint around the layer (the sequential path) would run it twice
            and not getattr(self, "gradient_checkpointing", False)):
        h = (glimmer_layer.rematerialized if grad else glimmer_layer.forward)(
            self, x, cos, sin, within)
    else:
        with lora.segments(seg, rows) if one else contextlib.nullcontext():
            h = _glimmer_body(self, x, cos, sin, b_eff, s_eff, Hkv, within)
    if pack:
        if B == 1:
            h = F.pad(h, (0, 0, 0, S - rows[0]))
        else:
            h = torch.stack(
                [F.pad(p[:n], (0, 0, 0, S - n)) if n < S else p[:n]
                 for p, n in zip(h.squeeze(0).split(seg, dim=0), rows)],
                dim=0,
            )
    return h


def _attention(attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               seg: Optional[Tuple[int, ...]]) -> torch.Tensor:
    """The layer's causal attention over ``q`` [B, Hq, S, D] and its ``k`` and ``v`` (with ``seg``,
    within each of those lengths of S): [B, S, Hq, D]; from the forward pass's output and
    log-sum-exps where it kept them (``frozen_keep``). Rows past the layer's sliding window attend
    within it (at full precision alone)."""
    from poros.core.fused import attn32

    B, Hq, S, D = q.shape
    scale = float(attn.scaling)
    parts = [(q, k, v)] if seg is None else list(zip(*(t.split(seg, dim=2) for t in (q, k, v))))
    windows = [None if attn.sliding_window is None or part[0].shape[2] <= attn.sliding_window
               else int(attn.sliding_window) for part in parts]
    products = [attn32.PRODUCTS[0] if window is None else 3 for window in windows]
    keeps = set(products) == {3}  # precision fast: its backward reads more than these
    out, lse = (frozen_keep.take(attn, B * S, what) if keeps else None for what in ("out", "lse"))
    if out is not None and lse is not None:
        out, lse = out.view(B, S, Hq, D), lse.view(B, S, Hq).transpose(1, 2).contiguous()
    else:
        out = None
    found: List[torch.Tensor] = []
    outs, a = [], 0
    for (qr, kr, vr), p, window in zip(parts, products, windows):
        b = a + qr.shape[2]
        outs.append(attn32.attention(
            qr, kr, vr, scale, products=p, window=window, lse=found,
            kept=None if out is None else (out[:, a:b], lse[:, :, a:b].contiguous())))
        a = b
    y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
    if found and keeps:
        for what, value in (("out", lambda: y.reshape(B * S, Hq * D)),
                            ("lse", lambda: torch.cat(found, 2).transpose(1, 2).reshape(-1, Hq))):
            to = frozen_keep.dest(attn, B * S, what)
            if to is not None:
                to.copy_(value())
    return y


def _glimmer_body(self: nn.Module, x: torch.Tensor, cos: Optional[torch.Tensor],
                  sin: Optional[torch.Tensor], b_eff: int, s_eff: int, Hkv: int,
                  seg: Optional[Tuple[int, ...]]) -> torch.Tensor:
    """The layer over ``x`` [b_eff, s_eff, H]; with ``seg``, its rows packed (causal attention
    within each of those lengths)."""
    attn = self.self_attn
    head_dim = attn.head_dim
    residual = x
    h = self.input_layernorm(x)

    q2 = attn.q_proj(h)
    k2 = attn.k_proj(h)
    v2 = attn.v_proj(h)

    q, k = QKNormRope.apply(q2, k2, cos, sin, float(attn.qk_scale_factor),
                            float(attn.qk_norm.eps), head_dim)
    v = v2.reshape(b_eff, s_eff, Hkv, head_dim).transpose(1, 2)
    attn_out = _attention(attn, q, k, v, seg)
    gated = GateMul.apply(attn_out, attn.gate_proj(h))
    attn_out = attn.o_proj(gated)

    h = RMSNormResidual.apply(
        attn_out, residual,
        self.post_attention_layernorm.weight,
        float(self.post_attention_layernorm.eps),
        True,
    )
    residual = h
    h = self.pre_feedforward_layernorm(h)
    h = self.mlp(h)
    return RMSNormResidual.apply(
        h, residual,
        self.post_feedforward_layernorm.weight,
        float(self.post_feedforward_layernorm.eps),
        True,
    )
