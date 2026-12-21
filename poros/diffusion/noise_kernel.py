"""Optional fp32 DDPM noising and velocity in one flattened Triton launch."""

import torch
import triton
import triton.language as tl

from poros.core.fused.launch import launch


@triton.jit
def _pair(X, N, T, A, Y, V, total, stride, VELOCITY: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < total
    step = tl.load(T + offsets // stride, mask=valid, other=0)
    a = tl.load(A + step)
    x = tl.load(X + offsets, mask=valid, other=0.)
    n = tl.load(N + offsets, mask=valid, other=0.)
    s = tl.sqrt(a)
    c = tl.sqrt(1. - a)
    tl.store(Y + offsets, s * x + c * n, mask=valid)
    if VELOCITY:
        tl.store(V + offsets, s * n - c * x, mask=valid)


def pair(alphas, clean, noise, t, velocity):
    clean, noise = clean.contiguous(), noise.contiguous()
    result = torch.empty_like(clean)
    target = torch.empty_like(noise) if velocity else noise
    launch(_pair, (triton.cdiv(clean.numel(), 256),), clean, noise, t.contiguous(), alphas,
           result, target, clean.numel(), clean[0].numel(), VELOCITY=velocity, BLOCK=256,
           enable_fp_fusion=False)
    return result, target


@triton.jit
def _flow(X, N, T, M, MIX, FLOW, COND, total, stride, bins, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < total
    x = tl.load(X + i, mask=valid, other=0.)
    n = tl.load(N + i, mask=valid, other=0.)
    t = tl.load(T + i // stride, mask=valid, other=0.)
    masked = tl.load(M + i // bins, mask=valid, other=False)
    tl.store(MIX + i, (1. - t) * n + t * x, mask=valid)
    tl.store(FLOW + i, x - n, mask=valid)
    tl.store(COND + i, tl.where(masked, 0., x), mask=valid)


def flow_terms(clean, noise, time, mask):
    clean, noise = clean.contiguous(), noise.contiguous()
    mixed, target, cond = (torch.empty_like(clean) for _ in range(3))
    launch(_flow, (triton.cdiv(clean.numel(), 256),), clean, noise, time.contiguous(),
           mask.contiguous(), mixed, target, cond, clean.numel(), clean[0].numel(),
           clean.shape[-1], BLOCK=256, enable_fp_fusion=False)
    return mixed, target, cond
