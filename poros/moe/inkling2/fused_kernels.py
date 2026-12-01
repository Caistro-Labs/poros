"""Triton kernels of Inkling 2 Mini's fused expert compute (CUDA only; imported lazily).

The family's experts compute a softcapped SwiGLU, ``h = (cg * tanh(g / cg)) * sigmoid(g) *
(cu * tanh(u / cu))`` (poros.moe.inkling2.modeling.SoftcappedSwiGLU), where the other MoE
families' kernels (poros.moe.kernels) compute ``silu(g) * u``. These kernels are those kernels'
gate/up forward, down forward, mid backward and input-grad GEMMs with this activation, plus the
routing plan, built on the device. Everything a launch needs is sized from shapes the host knows,
so a layer call waits on nothing from the GPU:

- ``_plan``: from the expert-sorted row order, each sorted row's token, unsorted index and routing
  weight; each expert's first and end sorted row (a binary search of the sorted ids); and the GEMM
  row tiles, ``BM`` rows of one expert each, written at the front of a table sized for the most
  tiles any routing can need (``rows / BM`` rounded up, plus one per expert). The slots past the
  last tile hold empty tiles (first row = end row).
- the GEMM kernels run one program per tile slot and return at once on an empty tile, so the
  padding costs a launch slot, not a weight read.

Values: bf16 weights and activations into the GEMMs, fp32 accumulation, the adapter products, the
activation and its derivative in fp32, ``h`` rounded to bf16 once (the down GEMM's input), each
token's weighted rows summed in fp32 in a fixed order (``poros.moe.kernels._combine``). The
gate/up forward and the mid backward compute ``g``, ``u`` and ``h`` with one shared function
(``_gate_up_tile``) at one tile configuration, so the backward's ``h`` is the forward's, bit for
bit (the visit witness compares them where an asserted run has one). The launches turn fp
fusion off, so each written operation rounds on its own. Division is ``div_rn`` (IEEE), tanh is
libdevice's ``tanh``. Every output row of a GEMM depends on that row's inputs alone, in one
reduction order, and nothing is summed with atomics: a call's values do not depend on the other
rows in it, and two calls give the same bits.

Integer arguments that change from call to call (row and tile counts) are named in
``do_not_specialize``, so a probe at any size runs the binaries a run launches; the model's own
sizes (hidden, intermediate, rank, top-k) are the same in the probe and the run.
"""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice

PLAN_ROWS = 1024  # sorted rows a ``_plan`` program maps
PLAN_EXPERTS = 128  # experts a ``_plan`` step searches at once
PLAN_FILL = 1024  # empty tile slots written at once


@triton.jit
def _tanh(x):
    return libdevice.tanh(x)


@triton.jit
def _lower_bound(flat, order, n_rows, target):
    """For each ``target``: the first sorted row whose expert id is not below it (the rows sorted
    by ``order``: sorted row j is unsorted row ``order[j]``, of expert ``flat[order[j]]``)."""
    lo = tl.zeros_like(target)
    hi = lo + n_rows
    for _ in range(32):  # n_rows < 2**31
        go = lo < hi
        mid = lo + (hi - lo) // 2
        row = tl.load(order + mid, mask=go, other=0)
        e = tl.load(flat + row, mask=go, other=0)
        right = go & (e < target)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where(go & (e >= target), mid, hi)
    return lo


@triton.jit(do_not_specialize=["n_rows", "n_experts", "max_tiles", "top_k"])
def _plan(flat, order, weights, row_tok, dest, w_sorted, t_r0, t_r1, t_e, g_r0, g_r1,
          n_rows, n_experts, max_tiles, top_k, BM: tl.constexpr, BR: tl.constexpr,
          BE: tl.constexpr, BF: tl.constexpr):
    """Program 0: the experts' sorted-row ranges ``[g_r0[e], g_r1[e])`` and the GEMM row tiles
    (``t_r0``, ``t_r1``, ``t_e``; slots past the last tile empty). Program p > 0: sorted rows
    ``[(p - 1) * BR, p * BR)``: ``row_tok`` (token), ``dest`` (unsorted index token * top_k +
    slot), ``w_sorted`` (routing weight, fp32)."""
    pid = tl.program_id(0)
    if pid > 0:
        i = (pid - 1) * BR + tl.arange(0, BR)
        m = i < n_rows
        o = tl.load(order + i, mask=m, other=0)
        tl.store(row_tok + i, (o // top_k).to(tl.int32), mask=m)
        tl.store(dest + i, o.to(tl.int32), mask=m)
        tl.store(w_sorted + i, tl.load(weights + o, mask=m, other=0.0).to(tl.float32), mask=m)
    else:
        done = n_rows * 0  # tiles written so far (an int32 scalar)
        for e0 in range(0, n_experts, BE):
            e = e0 + tl.arange(0, BE)
            me = e < n_experts
            lo = _lower_bound(flat, order, n_rows, e)
            hi = _lower_bound(flat, order, n_rows, e + 1)
            tl.store(g_r0 + e, lo.to(tl.int32), mask=me)
            tl.store(g_r1 + e, hi.to(tl.int32), mask=me)
            nt = tl.where(me, (hi - lo + BM - 1) // BM, 0).to(tl.int32)
            first = done + tl.cumsum(nt, 0) - nt
            for j in range(0, tl.max(nt, 0)):
                mj = me & (j < nt)
                r0 = lo + j * BM
                tl.store(t_r0 + first + j, r0.to(tl.int32), mask=mj)
                tl.store(t_r1 + first + j, tl.minimum(r0 + BM, hi).to(tl.int32), mask=mj)
                tl.store(t_e + first + j, e.to(tl.int32), mask=mj)
            done += tl.sum(nt, 0)
        for s0 in range(done, max_tiles, BF):
            s = s0 + tl.arange(0, BF)
            ms = s < max_tiles
            zero = tl.zeros((BF,), dtype=tl.int32)
            tl.store(t_r0 + s, zero, mask=ms)
            tl.store(t_r1 + s, zero, mask=ms)
            tl.store(t_e + s, zero, mask=ms)


@triton.jit
def _gate_up_tile(x, src, mr, rows, wbase, cols, mc, a1, bb, H, NI, r, s, RP: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """g, u (fp32, [BM, BN]): the gate / up columns ``cols`` of x[src] @ W_e^T + s * a1 @ B_e^T
    for one tile's rows; W_e at ``wbase`` [2I, H], B_e at ``bb`` [2I, r]."""
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        xt = tl.load(x + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :],
                     other=0.0)
        wg = tl.load(wbase + cols[None, :].to(tl.int64) * H + kk[:, None],
                     mask=mc[None, :] & mk[:, None], other=0.0)
        wu = tl.load(wbase + (cols[None, :] + NI).to(tl.int64) * H + kk[:, None],
                     mask=mc[None, :] & mk[:, None], other=0.0)
        accg = tl.dot(xt, wg, accg)
        accu = tl.dot(xt, wu, accu)
    jj = tl.arange(0, RP)
    at = tl.load(a1 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None], other=0.0)
    bg = tl.load(bb + cols[None, :] * r + jj[:, None], mask=(jj[:, None] < r) & mc[None, :],
                 other=0.0).to(tl.float32)
    bu = tl.load(bb + (cols[None, :] + NI) * r + jj[:, None], mask=(jj[:, None] < r) & mc[None, :],
                 other=0.0).to(tl.float32)
    accg = accg + s * tl.dot(at, bg, input_precision="ieee")
    accu = accu + s * tl.dot(at, bu, input_precision="ieee")
    return accg, accu


@triton.jit
def _act(g, u, cg, cu):
    """The softcapped SwiGLU in fp32: (tanh(g / cg), cg * tanh(g / cg), sigmoid(g),
    tanh(u / cu), cu * tanh(u / cu), the gate factor cg * tanh(g / cg) * sigmoid(g), and h)."""
    tg = _tanh(tl.math.div_rn(g, cg))
    capg = tg * cg
    sig = 1.0 / (1.0 + tl.exp(-g))
    tu = _tanh(tl.math.div_rn(u, cu))
    capu = tu * cu
    f = capg * sig
    return tg, capg, sig, tu, capu, f, f * capu


@triton.jit(do_not_specialize=["n_rows"])
def _gate_up_fwd(x, row_tok, w, a1, b, hb, t_r0, t_r1, t_e, n_rows, H, NI, r, s, cg, cu,
                 RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """hb[i, cols] = h (bf16) for the rows of tile pid_m: g / u from ``_gate_up_tile``; W [E, 2I,
    H] the layer's decoded weights, B [E, 2I, r]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    src = tl.load(row_tok + rows, mask=mr, other=0).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    mc = cols < NI
    g, u = _gate_up_tile(x, src, mr, rows, w + e * (2 * NI) * H, cols, mc, a1,
                         b + e * (2 * NI) * r, H, NI, r, s, RP, BM, BN, BK)
    _, _, _, _, _, _, h = _act(g, u, cg, cu)
    tl.store(hb + rows[:, None].to(tl.int64) * NI + cols[None, :], h.to(hb.dtype.element_ty),
             mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows"])
def _down_fwd(hb, w, a2, b, wr, dest, buf, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
              RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """buf[dest[i], cols] (fp32) = wr[i] * (hb[i] @ Wd_e^T + s * a2[i] @ Bd_e^T) for the rows of
    tile pid_m; Wd [E, H, I] decoded weights, Bd [E, H, r]."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    cols = pid_n * BN + tl.arange(0, BN)
    mc = cols < H
    wbase = w + e * H * NI
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, NI, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < NI
        ht = tl.load(hb + rows[:, None].to(tl.int64) * NI + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        wt = tl.load(wbase + cols[None, :].to(tl.int64) * NI + kk[:, None],
                     mask=mc[None, :] & mk[:, None], other=0.0)
        acc = tl.dot(ht, wt, acc)
    jj = tl.arange(0, RP)
    at = tl.load(a2 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None], other=0.0)
    bt = tl.load(b + e * H * r + cols[None, :] * r + jj[:, None],
                 mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
    acc = acc + s * tl.dot(at, bt, input_precision="ieee")
    wv = tl.load(wr + rows, mask=mr, other=0.0)
    d = tl.load(dest + rows, mask=mr, other=0).to(tl.int64)
    tl.store(buf + d[:, None] * H + cols[None, :], acc * wv[:, None],
             mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows"])
def _mid_bwd(x, gy, row_tok, wgu, wd, a1, c2, bgu, ad, wr, hb, dgu, dw_part, keep_h, pscale,
             t_r0, t_r1, t_e, n_rows, H, NI, r, s, cg, cu, RP: tl.constexpr, BM: tl.constexpr,
             BN: tl.constexpr, BK: tl.constexpr, DROP: tl.constexpr):
    """Backward through the down projection and the softcapped SwiGLU, for the rows of tile pid_m
    and intermediate columns pid_n: recomputes g, u and h (``_gate_up_tile``, ``_act``: the
    forward's bits), takes ud = gy[tok] @ Wd_e + s * c2 @ Ad_e (c2 = gy[tok] @ Bd_e, the down
    adapter's input grad through its dropout), writes hb (h, the forward's down input),
    dgu = d[g, u] (bf16) and the routing-weight grad partial dw_part[pid_n, i] = sum over these
    columns of ud * hb."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    src = tl.load(row_tok + rows, mask=mr, other=0).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    mc = cols < NI
    g, u = _gate_up_tile(x, src, mr, rows, wgu + e * (2 * NI) * H, cols, mc, a1,
                         bgu + e * (2 * NI) * r, H, NI, r, s, RP, BM, BN, BK)
    dbase = wd + e * H * NI
    accd = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        gt = tl.load(gy + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :],
                     other=0.0)
        wdt = tl.load(dbase + kk[:, None].to(tl.int64) * NI + cols[None, :],
                      mask=mk[:, None] & mc[None, :], other=0.0)
        accd = tl.dot(gt, wdt, accd)
    jj = tl.arange(0, RP)
    ct = tl.load(c2 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None], other=0.0)
    adt = tl.load(ad + e * r * NI + jj[:, None] * NI + cols[None, :],
                  mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
    lora_d = s * tl.dot(ct, adt, input_precision="ieee")
    if DROP:  # the down adapter's input is dropout(h): its grad goes back through the mask
        kt = tl.load(keep_h + rows[:, None].to(tl.int64) * NI + cols[None, :],
                     mask=mr[:, None] & mc[None, :], other=0)
        lora_d = lora_d * kt.to(tl.float32) * pscale
    accd = accd + lora_d
    tg, capg, sig, tu, capu, f, h = _act(g, u, cg, cu)
    hbv = h.to(hb.dtype.element_ty)
    m2 = mr[:, None] & mc[None, :]
    tl.store(hb + rows[:, None].to(tl.int64) * NI + cols[None, :], hbv, mask=m2)
    tl.store(dw_part + pid_n.to(tl.int64) * n_rows + rows,
             tl.sum(tl.where(m2, accd * hbv.to(tl.float32), 0.0), axis=1), mask=mr)
    wv = tl.load(wr + rows, mask=mr, other=0.0)
    dh = accd * wv[:, None]
    # dh/dg = cu tanh(u/cu) * ((1 - tanh(g/cg)^2) sigmoid(g) + cg tanh(g/cg) sigmoid(g) (1 - s(g)))
    dg = dh * capu * ((1.0 - tg * tg) * sig + capg * (sig * (1.0 - sig)))
    # dh/du = cg tanh(g/cg) sigmoid(g) * (1 - tanh(u/cu)^2)
    du = dh * f * (1.0 - tu * tu)
    drow = dgu + rows[:, None].to(tl.int64) * (2 * NI)
    tl.store(drow + cols[None, :], dg.to(dgu.dtype.element_ty), mask=m2)
    tl.store(drow + NI + cols[None, :], du.to(dgu.dtype.element_ty), mask=m2)


@triton.jit(do_not_specialize=["n_rows"])
def _dx_rows(dgu, wgu, c1, agu, dest, buf, keep_x, pscale, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
             RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             DROP: tl.constexpr):
    """buf[dest[i], cols] (fp32) = dgu[i] @ Wgu_e + s * c1[i] @ Agu_e (through the gate/up
    adapter's dropout): a row's input grad."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    cols = pid_n * BN + tl.arange(0, BN)
    mc = cols < H
    wbase = wgu + e * (2 * NI) * H
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, 2 * NI, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < 2 * NI
        dt = tl.load(dgu + rows[:, None].to(tl.int64) * (2 * NI) + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        wt = tl.load(wbase + kk[:, None].to(tl.int64) * H + cols[None, :],
                     mask=mk[:, None] & mc[None, :], other=0.0)
        acc = tl.dot(dt, wt, acc)
    jj = tl.arange(0, RP)
    ct = tl.load(c1 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None], other=0.0)
    at = tl.load(agu + e * r * H + jj[:, None] * H + cols[None, :],
                 mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
    lora_x = s * tl.dot(ct, at, input_precision="ieee")
    if DROP:  # the gate/up adapter's input is dropout(x)
        kt = tl.load(keep_x + rows[:, None].to(tl.int64) * H + cols[None, :],
                     mask=mr[:, None] & mc[None, :], other=0)
        lora_x = lora_x * kt.to(tl.float32) * pscale
    acc = acc + lora_x
    d = tl.load(dest + rows, mask=mr, other=0).to(tl.int64)
    tl.store(buf + d[:, None] * H + cols[None, :], acc, mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n"])
def _sum_parts_to(part, dest, out, n, P: tl.constexpr, BLOCK: tl.constexpr):
    """out[dest[i]] = part[0, i] + part[1, i] + ... + part[P-1, i] in fp32, in that order, then
    cast to out's dtype: a sorted row's routing-weight grad, written at its unsorted place."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    acc = tl.load(part + i, mask=m, other=0.0)
    for p in tl.static_range(1, P):
        acc += tl.load(part + p * n + i, mask=m, other=0.0)
    d = tl.load(dest + i, mask=m, other=0).to(tl.int64)
    tl.store(out + d, acc.to(out.dtype.element_ty), mask=m)
