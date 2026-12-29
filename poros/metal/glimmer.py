"""Muse Glimmer's decoder layer on a Mac: the small operations around its frozen products fused.

A layer's time beside its frozen GEMMs goes to fp32 operations over ``[tokens, 19968]`` and
``[tokens, 6656]``, each its own pass over memory. Here each group of them is one Metal kernel
behind an autograd Function: a frozen product and its LoRA term added, SwiGLU, a centered RMSNorm
with its residual, the rotary turn. The matrix products, the softmax and the dropout stay torch's,
in the order PEFT and transformers run them, so the adapter and its random stream are the same.
Same operations in fp32, other rounding: a run on a Mac's GPU always takes this forward
(``install``), whatever its tier, what it keeps, or whether it trains, scores or resumes.
"""

from __future__ import annotations

from functools import cache
from types import MethodType
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

SOURCE = """\
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

// one thread per element; l is read at i * k (k = 0: no LoRA term, l holds one zero)
kernel void add_lora(device float* out, device const bfloat* y, device const float* l,
                     constant long& k, uint i [[thread_position_in_grid]]) {
    out[i] = float(y[i]) + l[i * k];
}

kernel void swiglu(device float* out, device bfloat* rounded, device const bfloat* g,
                   device const bfloat* u, device const float* lg, device const float* lu,
                   constant long& kg, constant long& ku, uint i [[thread_position_in_grid]]) {
    const float x = float(g[i]) + lg[i * kg];
    const float y = x / (1.0f + exp(-x)) * (float(u[i]) + lu[i * ku]);
    out[i] = y;
    rounded[i] = bfloat(y);
}

// d: the cotangent of out; dr: of rounded
kernel void swiglu_vjp(device float* dg, device float* du, device bfloat* dgr, device bfloat* dur,
                       device const float* d, device const bfloat* dr, device const bfloat* g,
                       device const bfloat* u, device const float* lg, device const float* lu,
                       constant long& kd, constant long& kg, constant long& ku,
                       uint i [[thread_position_in_grid]]) {
    const float x = float(g[i]) + lg[i * kg];
    const float s = 1.0f / (1.0f + exp(-x));
    const float dy = d[i * kd] + float(dr[i]);
    const float a = dy * (float(u[i]) + lu[i * ku]) * (s * (1.0f + x * (1.0f - s)));
    const float b = dy * (x * s);
    dg[i] = a; du[i] = b; dgr[i] = bfloat(a); dur[i] = bfloat(b);
}

// 32 partial sums a row of x * y * m, in a fixed order
kernel void row_dot(device float* out, device const float* x, device const float* y,
                    device const float* m, constant long& h, constant long& weighted,
                    uint2 at [[thread_position_in_grid]]) {
    const long row = long(at.y) * h, to = long(at.x + 1) * h / 32;
    float s = 0.0f;
    for (long j = long(at.x) * h / 32; j < to; ++j)
        s += x[row + j] * y[row + j] * (weighted ? m[j] : 1.0f);
    out[at.y * 32 + at.x] = s;
}

kernel void norm(device float* out, device const float* x, device const float* r,
                 device const float* m, device const float* res, constant long& k,
                 uint2 at [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    const long i = long(at.y) * size.x + at.x;
    out[i] = x[i] * r[at.y] * m[at.x] + res[i * k];
}

kernel void norm_vjp(device float* dx, device const float* x, device const float* d,
                     device const float* r, device const float* c, device const float* m,
                     uint2 at [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    const long i = long(at.y) * size.x + at.x;
    dx[i] = d[i] * m[at.x] * r[at.y] - x[i] * c[at.y];
}

// each head's halves turned by the token's angles; sign -1 turns back, which is the VJP
kernel void rope(device float* out, device const float* x, device const float* cos,
                 device const float* sin, constant float& sign,
                 uint3 at [[thread_position_in_grid]], uint3 size [[threads_per_grid]]) {
    const long n = size.x, i = (long(at.z) * size.y + at.y) * 2 * n + at.x;
    const long t = long(at.y) * 2 * n + at.x;
    const float c = cos[t], s = sign * sin[t], a = x[i], b = x[i + n];
    out[i] = a * c - b * s;
    out[i + n] = b * c + a * s;
}
"""


@cache
def library() -> Any:
    return torch.mps.compile_shader(SOURCE)


def _or_zero(t: Optional[torch.Tensor], like: torch.Tensor) -> tuple[torch.Tensor, int]:
    return (torch.zeros(1, dtype=torch.float32, device=like.device), 0) if t is None else (t, 1)


class AddLora(torch.autograd.Function):
    """The frozen product, bf16, plus its LoRA term, in fp32."""

    @staticmethod
    def forward(ctx, y, lora):
        out = torch.empty(y.shape, dtype=torch.float32, device=y.device)
        library().add_lora(out, y, *_or_zero(lora, y), threads=[y.numel()])
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        return d.to(torch.bfloat16), d if ctx.needs_input_grad[1] else None


class SwiGLU(torch.autograd.Function):
    """``silu(gate) * up`` of the two products and their LoRA terms: in fp32, and rounded to bf16
    for the frozen product that takes it."""

    @staticmethod
    def forward(ctx, g, u, lora_g, lora_u):
        out = torch.empty(g.shape, dtype=torch.float32, device=g.device)
        rounded = torch.empty_like(g)
        (lg, kg), (lu, ku) = _or_zero(lora_g, g), _or_zero(lora_u, g)
        library().swiglu(out, rounded, g, u, lg, lu, kg, ku, threads=[g.numel()])
        ctx.save_for_backward(g, u, lg, lu)
        ctx.k = kg, ku
        ctx.set_materialize_grads(False)
        return out, rounded

    @staticmethod
    @once_differentiable
    def backward(ctx, d, dr):
        g, u, lg, lu = ctx.saved_tensors
        d, kd = _or_zero(d, g)
        dg, du = (torch.empty(g.shape, dtype=torch.float32, device=g.device) for _ in "gu")
        dgr, dur = torch.empty_like(g), torch.empty_like(g)
        library().swiglu_vjp(dg, du, dgr, dur, d, dr, g, u, lg, lu, kd, *ctx.k,
                             threads=[g.numel()])
        return dgr, dur, *(t if k else None for t, k in zip((dg, du), ctx.k))


def _row_dot(x, y, m=None):
    rows, h = x.shape
    part = torch.empty(rows, 32, dtype=torch.float32, device=x.device)
    library().row_dot(part, x, y, x if m is None else m, h, int(m is not None),
                      threads=(32, rows))
    return part.sum(1)


class Norm(torch.autograd.Function):
    """RMSNorm of each row of ``x``, times ``m``, plus ``residual``."""

    @staticmethod
    def forward(ctx, x, m, eps, residual=None):
        r = torch.rsqrt(_row_dot(x, x) / x.shape[1] + eps)
        out = torch.empty_like(x)
        library().norm(out, x, r, m, *_or_zero(residual, x), threads=x.shape[::-1])
        ctx.save_for_backward(x, m, r)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        x, m, r = ctx.saved_tensors
        c = _row_dot(x, d, m) / x.shape[1] * r * r * r
        dx = torch.empty_like(x)
        library().norm_vjp(dx, x, d, r, c, m, threads=x.shape[::-1])
        return dx, None, None, d if ctx.needs_input_grad[3] else None


def _turn(x, cos, sin, sign):
    b, heads, t, width = x.shape
    out = torch.empty_like(x)
    for i in range(b):  # a batch's rows may hold their tokens at other positions
        j = min(i, cos.shape[0] - 1)
        library().rope(out[i], x[i], cos[j], sin[j], sign, threads=(width // 2, t, heads))
    return out


class Rope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _turn(x, cos, sin, 1.0)

    @staticmethod
    @once_differentiable
    def backward(ctx, d):
        return _turn(d.contiguous(), *ctx.saved_tensors, -1.0), None, None


class Rounded(torch.autograd.Function):
    """``x`` in bf16 for each of ``n`` frozen products; their cotangents are summed in fp32."""

    @staticmethod
    def forward(ctx, x, n):
        y = x.to(torch.bfloat16)
        return tuple(y.view_as(y) for _ in range(n))

    @staticmethod
    @once_differentiable
    def backward(ctx, *ds):
        total = ds[0].to(torch.float32)
        for d in ds[1:]:
            total += d
        return total, None


def _product(module, x, rounded):
    """(the frozen product of ``rounded``, bf16; its LoRA term on ``x``, or None), as PEFT's
    ``lora.Linear`` computes them."""
    y = getattr(module, "base_layer", module).matmul(rounded)
    if module is getattr(module, "base_layer", module) or module.disable_adapters:
        return y, None
    a = F.linear(module.lora_dropout["default"](x), module.lora_A["default"].weight)
    return y, F.linear(a * module.scaling["default"], module.lora_B["default"].weight)


def _attend(attn, q, k, v, mask):
    """Eager attention without the copies of k and v for each query group: ``[N, heads * width]``.
    A run whose long rows go a chunk at a time takes that (poros.metal.chunked)."""
    from poros.metal import chunked

    if hasattr(attn, chunked.STATE):
        return chunked.attention_forward(attn, q, k, v, mask, scaling=attn.scaling,
                                         sliding_window=attn.sliding_window)[0]
    b, heads, t, width = q.shape
    groups = k.shape[1]
    s = torch.matmul(q.reshape(b, groups, -1, width), k.transpose(2, 3)) * attn.scaling
    if mask is not None:
        s = (s.view(b, heads, t, t) + mask).view(s.shape)
    return torch.matmul(F.softmax(s, dim=-1), v).view(b, heads, t, width).transpose(1, 2)


def forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None):
    """``MuseGlimmerTextDecoderLayer.forward`` of a training or scoring pass (no cache)."""
    attn, mlp, shape = self.self_attn, self.mlp, hidden_states.shape
    b, t, width = *shape[:2], attn.head_dim

    def norm(x, module, residual=None):
        return Norm.apply(x, 1.0 + module.weight.float(), module.eps, residual)

    def heads(product, scale):
        """[N, heads * width] -> normed over each head, times ``scale``: [B, heads, T, width]."""
        x = AddLora.apply(*product).view(b, t, -1, width).transpose(1, 2)
        m = torch.full((width,), scale, dtype=torch.float32, device=x.device)
        x = Norm.apply(x.reshape(-1, width), m, attn.qk_norm.eps, None).view(x.shape)
        return x if position_embeddings is None else Rope.apply(x, *position_embeddings)

    h = hidden_states.reshape(-1, shape[-1])
    x = norm(h, self.input_layernorm)
    r = Rounded.apply(x, 4)
    q = heads(_product(attn.q_proj, x, r[0]), attn.qk_scale_factor)
    k = heads(_product(attn.k_proj, x, r[1]), 1.0)
    v = AddLora.apply(*_product(attn.v_proj, x, r[2])).view(b, t, -1, width).transpose(1, 2)
    y = _attend(attn, q, k, v, attention_mask).reshape(h.shape[0], -1)
    y = y * torch.sigmoid(AddLora.apply(*_product(attn.gate_proj, x, r[3])))
    y = AddLora.apply(*_product(attn.o_proj, y, y.to(torch.bfloat16)))
    h = norm(y, self.post_attention_layernorm, h)

    x = norm(h, self.pre_feedforward_layernorm)
    r = Rounded.apply(x, 2)
    (g, lora_g), (u, lora_u) = _product(mlp.gate_proj, x, r[0]), _product(mlp.up_proj, x, r[1])
    y = AddLora.apply(*_product(mlp.down_proj, *SwiGLU.apply(g, u, lora_g, lora_u)))
    return norm(y, self.post_feedforward_layernorm, h).view(shape)


def install(layers) -> None:
    for layer in layers:
        layer.forward = MethodType(forward, layer)
