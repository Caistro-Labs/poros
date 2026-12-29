"""The soft-capped chunked head's elementwise work in two Triton kernels, bit for bit the torch ops
it replaces (``poros.core.fused.head.HeadTokenLogprobs``, a bf16-valued table's two-GEMM products).

A chunk's logits come as two fp32 products (the rows' bf16 tails and heads times the table). The
torch ops add them, cap them (``c * tanh(l / c)``), shift each row by its maximum, take the
log-sum-exp, form the gradient's logits and split those into bf16 halves for the next two GEMMs:
about 35 passes over a [512, vocab] fp32 tensor. ``cap`` does everything up to the log-sum-exp
and ``grad_halves`` everything after it, in 5 passes; the log-sum-exp between them stays
torch's (its sum's order is its own). Each step rounds as torch's CUDA kernel does:

* ``x.div_(c)`` multiplies by fp32 ``1 / c``;
* ``tanh`` and ``exp`` are libdevice's single-precision functions, which torch calls; Triton builds
  them flushing subnormals, so ``tanh`` returns ``x`` itself below 2**-12, where that is its
  rounded value, and ``exp`` only ever sees arguments in [-2c - log(vocab), 0]: ``fits``;
* no fused multiply-add (``enable_fp_fusion=False``);
* a maximum is exact in any order, and a NaN reaches it as torch's ``amax`` passes it on.

tests/gpu/test_softcap_head.py compares them with the torch ops bit for bit, the elementary
functions over every fp32 value.
"""

from __future__ import annotations

import functools
import math
from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from poros.core.fused.launch import launch

BLOCK = 4096


@functools.lru_cache(maxsize=None)
def _constants(softcap: float) -> Tuple[float, float]:
    """fp32 ``c`` and ``1 / c``."""
    c = torch.tensor(softcap, dtype=torch.float32)
    return float(c), float(torch.ones((), dtype=torch.float32) / c)


def fits(softcap: float, vocab: int) -> bool:
    """Whether every argument of the gradient's ``exp`` keeps its result a normal number."""
    return softcap > 0 and 2 * softcap + math.log(vocab) < 87


@triton.jit
def _tanh(x):
    return tl.where(tl.abs(x) < 2.44140625e-4, x, libdevice.tanh(x))


@triton.jit
def _bf16(x):
    # torch's conversion gives every NaN these bits
    nan = tl.full((1,), 0x7FC0, dtype=tl.int16).to(tl.bfloat16, bitcast=True)
    return tl.where(x == x, x.to(tl.bfloat16), nan)


@triton.jit
def _cap(lo, hi, V, c, inv, BLOCK: tl.constexpr):
    # one row: th = tanh((lo + hi) / c) over hi, then c * th less the row's maximum over lo
    row = tl.program_id(0).to(tl.int64) * V
    cols = tl.arange(0, BLOCK)
    top = tl.full((), float("-inf"), tl.float32)
    nans = tl.zeros((), dtype=tl.int32)
    for v0 in range(0, V, BLOCK):
        at, m = row + v0 + cols, v0 + cols < V
        logits = tl.load(lo + at, mask=m, other=0.0) + tl.load(hi + at, mask=m, other=0.0)
        th = _tanh(logits * inv)
        tl.store(hi + at, th, mask=m)
        z = th * c
        nans += tl.sum((m & (z != z)).to(tl.int32), axis=0)
        top = tl.maximum(top, tl.max(tl.where(m, z, float("-inf")), axis=0))
    top = tl.where(nans > 0, float("nan"), top)
    tl.debug_barrier()
    for v0 in range(0, V, BLOCK):
        at, m = row + v0 + cols, v0 + cols < V
        tl.store(lo + at, tl.load(hi + at, mask=m, other=0.0) * c - top, mask=m)


@triton.jit
def _halves(z, th, lse, target, lp, hi, lo, V, BLOCK: tl.constexpr):
    # one block of a row: (onehot - exp(z - lse)) * (1 - th * th), as bf16 and what that left
    pid = tl.program_id(0).to(tl.int64)
    row, cols = pid * V, tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    at, m = row + cols, cols < V
    s, t = tl.load(lse + pid), tl.load(target + pid)
    if tl.program_id(1) == 0:
        tl.store(lp + pid, tl.load(z + row + t) - s)
    p = -libdevice.exp(tl.load(z + at, mask=m, other=0.0) - s)
    u = tl.load(th + at, mask=m, other=0.0)
    g = tl.where(cols == t, p + 1.0, p) * (-(u * u) + 1.0)
    h = _bf16(g)
    tl.store(hi + at, h, mask=m)
    tl.store(lo + at, _bf16(g - h.to(tl.float32)), mask=m)


def cap(lo: torch.Tensor, hi: torch.Tensor, softcap: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The capped ``lo + hi`` less each row's maximum, and their ``tanh``: in the
    products' own storage ([R, V] fp32 each, contiguous)."""
    launch(_cap, (lo.shape[0],), lo, hi, lo.shape[1], *_constants(softcap), BLOCK=BLOCK,
           enable_fp_fusion=False, num_warps=8, num_stages=1)
    return lo, hi


def grad_halves(z: torch.Tensor, th: torch.Tensor, lse: torch.Tensor, target: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """From ``cap``'s two and the rows' log-sum-exps [R]: the targets' log probabilities
    [R], and ``(onehot - softmax) * (1 - th^2)`` as two bf16 halves [R, V]."""
    R, V = z.shape
    lp = torch.empty(R, dtype=torch.float32, device=z.device)
    hi, lo = (torch.empty(R, V, dtype=torch.bfloat16, device=z.device) for _ in range(2))
    launch(_halves, (R, triton.cdiv(V, BLOCK)), z, th, lse, target, lp, hi, lo, V, BLOCK=BLOCK,
           enable_fp_fusion=False, num_warps=8, num_stages=1)
    return lp, hi, lo
