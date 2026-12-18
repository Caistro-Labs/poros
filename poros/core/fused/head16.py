"""The dense chunked head's two GEMMs on fp16 tensor cores (CUDA, Triton): one product each way.

``HeadTokenLogprobs`` (poros.core.fused.head) multiplied a compact head (bf16 values) as bf16
halves: the hidden rows split into a bf16 head and tail, two GEMMs for the logits and two more
for the rows' gradient, every product exact but for the operand's bits past 16. Here the table
is multiplied in fp16 (its values exact there), with fp32 sums:

* the table: its bf16 values times 2**W_EXP, in fp16, inside the kernels (no fp16 copy of the
  table is ever held). Exact for every value whose magnitude is below 2**(15 - W_EXP) and at
  least 2**(-17 - W_EXP); ``table_fits`` says whether a table's largest one is in range (the
  caller decides once a run); values smaller than that lose bits below 2**-25 of their row.
* the logits: each hidden row times a power of two that puts its largest value in
  [2**14, 2**15), rounded to fp16 (2**-12 of each value at most): one GEMM where the halves ran
  two. The log probability is then taken back to the rows' own values to first order, from the
  gradient the backward needs anyway (``chunk``): per token, about 1e-6 from fp64, where the
  bf16 halves gave 1e-5 and the fp16 rounding alone 5e-4.
* the rows' gradient ``onehot - softmax`` (in [-1, 1]): times 2**G_EXP, rounded to fp16 (11
  bits, where the bf16 halves kept 16): one GEMM where they ran two. With the softmax of the
  rounded rows' logits, its error (a few 1e-4 of the gradient's norm) is still well below the
  bf16 rounding the next layer's backward GEMMs give it (2**-9).

The cross-entropy between them is one Triton kernel a row (``_row_ce``): the row's maximum and
log-sum-exp in fp32 (an online sweep), the target's log probability, then the gradient written
in place over the row's fp32 logits as fp16 (the row's first half: no second buffer).

Every reduction runs in a fixed order with fixed tile shapes and no atomics (the split of the
gradient GEMM's sum over the vocabulary depends only on the shapes, its parts added in order):
the same bits run to run, and in every placement of the table.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl

from poros.core.fused.launch import launch

W_EXP = 8  # the table's values times 2**8 in fp16: exact for 2**-25 <= |w| < 2**7
G_EXP = 14  # the gradient's values (|g| <= 1) times 2**14 in fp16
W_LIMIT = 2.0 ** (15 - W_EXP)  # a table's largest magnitude must stay below this

# tile shapes, fixed (an autotuned choice could change the sums' order run to run)
LG_BM, LG_BN, LG_BK, LG_WARPS, LG_STAGES = 128, 128, 32, 8, 4
DH_BM, DH_BN, DH_BK, DH_WARPS, DH_STAGES = 128, 128, 32, 8, 4
CE_BLOCK, CE_WARPS = 4096, 8


def table_fits(weight: torch.Tensor) -> bool:
    """Whether the table's values all keep their bf16 bits in the kernels' fp16 (the largest
    magnitude below ``W_LIMIT``): decided once a run by the caller."""
    if weight.is_cuda and torch.cuda.get_device_capability(weight.device) < (8, 0):
        return False  # bf16 tables and fp16 tensor-core sums as these kernels take them: sm_80+
    lo, hi = torch.aminmax(weight)
    return max(abs(float(lo)), abs(float(hi))) < W_LIMIT


@triton.jit
def _logits_kernel(a_ptr, w_ptr, c_ptr, rs_ptr, M, N, K, stride_am, stride_wn, stride_cm,
                   W_SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   BK: tl.constexpr):
    # c = (a @ W^T) * rs per row
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    # rows fastest: the programs running together read the same slice of the table
    pid_m = pid % num_m
    pid_n = pid // num_m
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    n_ok = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=m_ok[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_ok[:, None], other=0.0)
        w16 = (w.to(tl.float32) * W_SCALE).to(tl.float16)
        acc = tl.dot(a, tl.trans(w16), acc, out_dtype=tl.float32)
        a_ptrs += BK
        w_ptrs += BK
    rs = tl.load(rs_ptr + offs_m, mask=m_ok, other=0.0)  # each row's power of two back
    c = acc * rs[:, None]
    c_ptrs = c_ptr + offs_m[:, None].to(tl.int64) * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, c, mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _row_ce(c_ptr, t_ptr, lp_ptr, V, stride_c, G_SCALE: tl.constexpr, GRAD: tl.constexpr,
            BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = c_ptr + row * stride_c
    m = tl.full((), float("-inf"), tl.float32)
    s = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BLOCK):
        cols = v0 + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < V, other=float("-inf"))
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    ls = tl.log(s)
    t = tl.load(t_ptr + row)
    picked = tl.load(base + t)
    tl.store(lp_ptr + row, (picked - m) - ls)
    if GRAD:
        # (onehot - softmax) * 2**G_EXP in fp16, over the row's own first half: a block's
        # stores land on fp32 values this program has read already
        gbase = c_ptr.to(tl.pointer_type(tl.float16)) + row * (2 * stride_c)
        for v0 in range(0, V, BLOCK):
            cols = v0 + tl.arange(0, BLOCK)
            mc = cols < V
            x = tl.load(base + cols, mask=mc, other=0.0)
            g = tl.where(cols == t, 1.0, 0.0) - tl.exp((x - m) - ls)
            tl.debug_barrier()
            tl.store(gbase + cols, (g * G_SCALE).to(tl.float16), mask=mc)


@triton.jit
def _dh_kernel(g_ptr, w_ptr, p_ptr, M, N, V, VPER, stride_gm, stride_wv,
               W_SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    pid_m = pid % num_m
    rest = pid // num_m
    pid_n = rest % num_n
    sp = rest // num_n
    v_lo = sp * VPER
    v_hi = tl.minimum(V, v_lo + VPER)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_ok = offs_m < M
    n_ok = offs_n < N
    g_ptrs = g_ptr + offs_m[:, None].to(tl.int64) * stride_gm + (v_lo + offs_k)[None, :]
    w_ptrs = w_ptr + (v_lo + offs_k)[:, None].to(tl.int64) * stride_wv + offs_n[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for v in range(v_lo, v_hi, BK):
        k_ok = (v + offs_k) < v_hi
        g = tl.load(g_ptrs, mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_ok[:, None] & n_ok[None, :], other=0.0)
        w16 = (w.to(tl.float32) * W_SCALE).to(tl.float16)
        acc = tl.dot(g, w16, acc, out_dtype=tl.float32)
        g_ptrs += BK
        w_ptrs += BK * stride_wv
    p_ptrs = p_ptr + (sp * M + offs_m)[:, None].to(tl.int64) * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=m_ok[:, None] & n_ok[None, :])


def _rows_fp16(h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 rows [R, H] as fp16, each times the power of two that puts its largest magnitude in
    [2**14, 2**15) (exact scaling; a zero row as it is); the powers that take a product with the
    table back (``2**-W_EXP`` included); and what the rounding left out, ``h - fp16(h)`` in the
    rows' own scale (fp32, exact)."""
    amax = h.abs().amax(dim=1)
    _, e = torch.frexp(amax)  # amax < 2**e
    e = e.clamp(-100, 100)
    one = torch.ones_like(amax)
    hs = h * torch.ldexp(one, 15 - e)[:, None]
    a = hs.to(torch.float16)
    rest = (hs - a.float()).mul_(torch.ldexp(one, e - 15)[:, None])
    return a, torch.ldexp(one, e - 15 - W_EXP), rest


def logits(rows: torch.Tensor, weight: torch.Tensor,
           rest: bool = False) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """fp32 logits [R, V] of fp32 ``rows`` [R, H] and the bf16 table ``weight`` [V, H], from the
    rows' fp16 rounding; ``rest``: also what that rounding left out of the rows (``_rows_fp16``),
    for ``chunk``'s first-order correction."""
    a, back, left = _rows_fp16(rows.contiguous())
    R, H = a.shape
    V = weight.shape[0]
    assert weight.dtype == torch.bfloat16 and weight.stride(1) == 1 and H % LG_BK == 0
    out = torch.empty((R, V), dtype=torch.float32, device=rows.device)
    grid = (triton.cdiv(R, LG_BM) * triton.cdiv(V, LG_BN),)
    launch(_logits_kernel, grid, a, weight, out, back, R, V, H, a.stride(0), weight.stride(0),
           out.stride(0), W_SCALE=float(2.0 ** W_EXP), BM=LG_BM, BN=LG_BN,
           BK=LG_BK, num_warps=LG_WARPS, num_stages=LG_STAGES)
    return (out, left) if rest else out


def chunk(rows: torch.Tensor, weight: torch.Tensor,
          target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """A chunk of the run head: per row of fp32 ``rows`` [R, H], ``log softmax(rows @ W^T)
    [target]`` [R] fp32 and its gradient with respect to the row, ``(onehot - softmax) @ W``
    [R, H] fp32. The logits come from the rows' fp16 rounding (2**-12 of each value at most),
    and the log probability is taken back to the rows' own values to first order: with
    ``d = rows - fp16(rows)``, the exact one is ``lp + d @ (onehot - softmax) @ W = lp + d . G``
    (the logits move by ``d @ W^T``, the target's by its own, the log-sum-exp by their
    softmax-weighted mean), up to second-order terms (the square of the rounding: about 1e-7
    of a logit). G is the gradient the backward needs anyway: one more dot a row."""
    lc, left = logits(rows, weight, rest=True)
    lp, g = row_logprobs(lc, target, True)
    G = row_grads(g, weight)
    del lc, g
    return lp.add_((left * G).sum(dim=1)), G


def row_logprobs(lc: torch.Tensor, target: torch.Tensor,
                 grad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per row of the fp32 logits ``lc`` [R, V] (contiguous): ``log softmax[target]`` [R]
    fp32; with ``grad``, also ``(onehot - softmax) * 2**G_EXP`` as fp16, written over ``lc``'s
    storage, returned as an [R, V] view (row stride 2V)."""
    R, V = lc.shape
    lp = torch.empty(R, dtype=torch.float32, device=lc.device)
    launch(_row_ce, (R,), lc, target, lp, V, lc.stride(0), G_SCALE=float(2.0 ** G_EXP),
           GRAD=grad, BLOCK=CE_BLOCK, num_warps=CE_WARPS, num_stages=1)
    g = lc.view(torch.float16).view(R, 2 * V)[:, :V] if grad else lc
    return lp, g


def _splits(R: int, H: int, V: int) -> int:
    """Parts of the gradient GEMM's sum over the vocabulary: enough tiles for the card's SMs
    (a function of the shapes alone, so its bits are too)."""
    tiles = triton.cdiv(R, DH_BM) * triton.cdiv(H, DH_BN)
    return max(1, min(8, triton.cdiv(512, tiles)))


def row_grads(g: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """fp32 [R, H]: ``(onehot - softmax) @ W`` from ``row_logprobs``' fp16 gradient ``g``."""
    R, V = g.shape
    H = weight.shape[1]
    S = _splits(R, H, V)
    vper = triton.cdiv(triton.cdiv(V, S), DH_BK) * DH_BK
    S = triton.cdiv(V, vper)
    parts = torch.empty((S, R, H), dtype=torch.float32, device=g.device)
    grid = (triton.cdiv(R, DH_BM) * triton.cdiv(H, DH_BN) * S,)
    launch(_dh_kernel, grid, g, weight, parts, R, H, V, vper, g.stride(0), weight.stride(0),
           W_SCALE=float(2.0 ** W_EXP), BM=DH_BM, BN=DH_BN, BK=DH_BK, num_warps=DH_WARPS,
           num_stages=DH_STAGES)
    out = parts[0]
    for i in range(1, S):  # in order: the same bits every run
        out = out.add_(parts[i]) if i > 1 else out + parts[i]
    return out.mul_(2.0 ** -(G_EXP + W_EXP))
