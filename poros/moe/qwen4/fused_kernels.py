"""Triton kernels of Qwen4 MoE's fused expert compute (CUDA only; imported lazily).

The layout of ``poros.moe.inkling2.fused_kernels`` with the SiLU SwiGLU, the routing plan built on
the device (``_plan_segmented``: rows sorted by (expert, segment), so a block-major call of several
micro-batches gives each one the bits of its own call) and two weight sources per GEMM:

- ``CODEC = 1``: the expert's resident Block-128x128 FP8 slab, each tile decoded in registers
  inside the K loop (``_load_w_tile_fp8``: the fp8 values times their block's fp32 scale, rounded
  to bf16 once), through a table of slab pointers; no decoded copy of the layer.
- ``CODEC = 0``: the layer's weights decoded to bf16 (``EXPERT_DQ_CACHE``).

bf16 operands, fp32 accumulation, the adapter products and the activation in fp32, no atomics:
each output row depends on that row's inputs alone, in one reduction order.
"""

from __future__ import annotations

import triton
import triton.language as tl

from poros.moe.inkling2.fused_kernels import (  # noqa: F401  (the plan's sizes, shared)
    PLAN_EXPERTS,
    PLAN_FILL,
    PLAN_ROWS,
    _lower_bound,
)


@triton.jit(do_not_specialize=["n_rows", "n_experts", "max_tiles", "top_k"])
def _plan_segmented(sort_key, order, weights, row_tok, dest, w_sorted, t_r0, t_r1, t_e, g_r0, g_r1,
                    n_rows, n_experts, max_tiles, top_k, NSEG: tl.constexpr, BM: tl.constexpr,
                    BR: tl.constexpr, BE: tl.constexpr, BF: tl.constexpr):
    """``poros.moe.inkling2.fused_kernels._plan`` over (expert, segment) groups: ``sort_key`` is
    ``expert * NSEG + segment``; ``g_r0`` / ``g_r1`` hold every group's sorted-row range."""
    pid = tl.program_id(0)
    if pid > 0:
        i = (pid - 1) * BR + tl.arange(0, BR)
        m = i < n_rows
        o = tl.load(order + i, mask=m, other=0)
        tl.store(row_tok + i, (o // top_k).to(tl.int32), mask=m)
        tl.store(dest + i, o.to(tl.int32), mask=m)
        tl.store(w_sorted + i, tl.load(weights + o, mask=m, other=0.0).to(tl.float32), mask=m)
    else:
        total_groups = n_experts * NSEG
        for g0 in range(0, total_groups, BE):
            g = g0 + tl.arange(0, BE)
            mg = g < total_groups
            lo = _lower_bound(sort_key, order, n_rows, g)
            hi = _lower_bound(sort_key, order, n_rows, g + 1)
            tl.store(g_r0 + g, lo.to(tl.int32), mask=mg)
            tl.store(g_r1 + g, hi.to(tl.int32), mask=mg)

        done = n_rows * 0
        for e0 in range(0, n_experts, BE):
            e = e0 + tl.arange(0, BE)
            me = e < n_experts
            lo = _lower_bound(sort_key, order, n_rows, e * NSEG)
            hi = _lower_bound(sort_key, order, n_rows, (e + 1) * NSEG)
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
def _load_w_tile_fp8(base, r_start, c_start, rows_idx, cols_idx, mr, mc, total_rows, total_cols):
    """Decode a ``[R, C]`` tile from a Block-128x128 FP8 slab directly in registers (bf16)."""
    n = tl.full((), total_rows, tl.int64) * tl.full((), total_cols, tl.int64)
    offs = rows_idx[:, None].to(tl.int64) * total_cols + cols_idx[None, :].to(tl.int64)
    mask = mr[:, None] & mc[None, :]
    fp8_ptr = base.to(tl.pointer_type(tl.float8e4nv))
    vals = tl.load(fp8_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    cb = total_cols // 128
    s_idx = (r_start // 128) * cb + (c_start // 128)
    s_off = n + tl.full((), s_idx, tl.int64) * 4
    b0 = tl.load(base + s_off).to(tl.uint32)
    b1 = tl.load(base + s_off + 1).to(tl.uint32)
    b2 = tl.load(base + s_off + 2).to(tl.uint32)
    b3 = tl.load(base + s_off + 3).to(tl.uint32)
    scale = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.float32, bitcast=True)
    return (vals * scale).to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _swiglu(g, u):
    return (g * tl.sigmoid(g)) * u


@triton.jit
def _gu_tiles(w, col_start, k0, cols, kk, mc, mk, H, NI, CODEC: tl.constexpr):
    """The gate and up ``[BK, BN]`` weight tiles (rows ``cols`` and ``cols + NI`` of one expert's
    gate_up ``[2I, H]``, columns ``kk``): from its FP8 slab at ``w`` (CODEC 1) or its decoded
    weights at ``w``."""
    if CODEC == 1:
        wg = tl.trans(_load_w_tile_fp8(w, col_start, k0, cols, kk, mc, mk, 2 * NI, H))
        wu = tl.trans(_load_w_tile_fp8(w, col_start + NI, k0, cols + NI, kk, mc, mk, 2 * NI, H))
    else:
        wg = tl.load(w + cols[None, :] * H + kk[:, None], mask=mk[:, None] & mc[None, :],
                     other=0.0)
        wu = tl.load(w + (cols[None, :] + NI) * H + kk[:, None], mask=mk[:, None] & mc[None, :],
                     other=0.0)
    return wg, wu


@triton.jit
def _lora_gu(g, u, a1, rows, mr, b, e, cols, mc, NI, r, s, RP: tl.constexpr):
    """g, u plus the gate/up adapter's ``s * a1 @ B_e^T`` columns (fp32), B at ``b`` [E, 2I, r]."""
    jj = tl.arange(0, RP)
    at = tl.load(a1 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None], other=0.0)
    bb = b + e * (2 * NI) * r
    bg = tl.load(bb + cols[None, :] * r + jj[:, None], mask=(jj[:, None] < r) & mc[None, :],
                 other=0.0).to(tl.float32)
    bu = tl.load(bb + (cols[None, :] + NI) * r + jj[:, None], mask=(jj[:, None] < r) & mc[None, :],
                 other=0.0).to(tl.float32)
    g = g + s * tl.dot(at, bg, input_precision="ieee")
    u = u + s * tl.dot(at, bu, input_precision="ieee")
    return g, u


@triton.jit(do_not_specialize=["n_rows", "gu_start"])
def _gate_up_fwd_q4(x, row_tok, w_or_ptrs, a1, b, hb, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
                    gu_start, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr, CODEC: tl.constexpr, LORA: tl.constexpr):
    """Gate/up forward + LoRA + SiLU SwiGLU: hb (bf16) for the rows of tile pid_m."""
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
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < NI
    if CODEC == 1:
        wbase = tl.load(w_or_ptrs + e).to(tl.pointer_type(tl.uint8)) + gu_start
    else:
        wbase = w_or_ptrs + e * (2 * NI) * H
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        xt = tl.load(x + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :], other=0.0)
        wg, wu = _gu_tiles(wbase, col_start, k0, cols, kk, mc, mk, H, NI, CODEC)
        accg = tl.dot(xt, wg, accg)
        accu = tl.dot(xt, wu, accu)
    if LORA:
        accg, accu = _lora_gu(accg, accu, a1, rows, mr, b, e, cols, mc, NI, r, s, RP)
    h = _swiglu(accg, accu)
    tl.store(hb + rows[:, None].to(tl.int64) * NI + cols[None, :], h.to(hb.dtype.element_ty),
             mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows", "d_start"])
def _down_fwd_q4(hb, w_or_ptrs, a2, b, wr, dest, buf, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
                 d_start, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 CODEC: tl.constexpr, LORA: tl.constexpr):
    """Down forward + LoRA + routing weight: buf[dest[i], cols] (fp32)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < H
    if CODEC == 1:
        base = tl.load(w_or_ptrs + e).to(tl.pointer_type(tl.uint8)) + d_start
    else:
        wbase = w_or_ptrs + e * H * NI
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, NI, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < NI
        ht = tl.load(hb + rows[:, None].to(tl.int64) * NI + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        if CODEC == 1:
            wt = tl.trans(_load_w_tile_fp8(base, col_start, k0, cols, kk, mc, mk, H, NI))
        else:
            wt = tl.load(wbase + cols[None, :] * NI + kk[:, None], mask=mk[:, None] & mc[None, :],
                         other=0.0)
        acc = tl.dot(ht, wt, acc)
    if LORA:
        jj = tl.arange(0, RP)
        at = tl.load(a2 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None],
                     other=0.0)
        bt = tl.load(b + e * H * r + cols[None, :] * r + jj[:, None],
                     mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
        acc = acc + s * tl.dot(at, bt, input_precision="ieee")
    wv = tl.load(wr + rows, mask=mr, other=0.0)
    d = tl.load(dest + rows, mask=mr, other=0).to(tl.int64)
    tl.store(buf + d[:, None] * H + cols[None, :], acc * wv[:, None],
             mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows", "gu_start", "d_start"])
def _mid_bwd_q4(x, gy, row_tok, wgu_or_ptrs, wd_or_dummy, a1, c2, bgu, ad, wr, hb, dgu, dw_part,
                keep, pscale, t_r0, t_r1, t_e, n_rows, H, NI, r, s, gu_start, d_start,
                RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                CODEC: tl.constexpr, LORA: tl.constexpr, DROP: tl.constexpr):
    """Backward through the down projection and the SiLU SwiGLU: recomputes g, u and h, writes
    hb, dgu = d[g, u] (bf16) and the routing-weight grad partial dw_part[pid_n, i]."""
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
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < NI
    if CODEC == 1:
        slab = tl.load(wgu_or_ptrs + e).to(tl.pointer_type(tl.uint8))
        gu_base = slab + gu_start
        d_base = slab + d_start
    else:
        gu_base = wgu_or_ptrs + e * (2 * NI) * H
        wd_base = wd_or_dummy + e * H * NI
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    accd = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        xt = tl.load(x + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :], other=0.0)
        gt = tl.load(gy + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :], other=0.0)
        wg, wu = _gu_tiles(gu_base, col_start, k0, cols, kk, mc, mk, H, NI, CODEC)
        if CODEC == 1:
            wd = _load_w_tile_fp8(d_base, k0, col_start, kk, cols, mk, mc, H, NI)
        else:
            wd = tl.load(wd_base + kk[:, None].to(tl.int64) * NI + cols[None, :],
                         mask=mk[:, None] & mc[None, :], other=0.0)
        accg = tl.dot(xt, wg, accg)
        accu = tl.dot(xt, wu, accu)
        accd = tl.dot(gt, wd, accd)

    g = accg
    u = accu
    ud = accd
    if LORA:
        g, u = _lora_gu(g, u, a1, rows, mr, bgu, e, cols, mc, NI, r, s, RP)
        jj = tl.arange(0, RP)
        ct = tl.load(c2 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None],
                     other=0.0)
        adt = tl.load(ad + e * r * NI + jj[:, None] * NI + cols[None, :],
                      mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
        delta_ud = s * tl.dot(ct, adt, input_precision="ieee")
        if DROP:
            km = tl.load(keep + rows[:, None].to(tl.int64) * NI + cols[None, :],
                         mask=mr[:, None] & mc[None, :], other=0)
            delta_ud = tl.where(km != 0, delta_ud * pscale, 0.0)
        ud = ud + delta_ud

    sig = tl.sigmoid(g)
    silu_g = g * sig
    h = (silu_g * u).to(hb.dtype.element_ty)
    tl.store(hb + rows[:, None].to(tl.int64) * NI + cols[None, :], h,
             mask=mr[:, None] & mc[None, :])

    wv = tl.load(wr + rows, mask=mr, other=0.0)
    dh = ud * wv[:, None]
    dg = dh * u * (sig * (1.0 + g * (1.0 - sig)))
    du = dh * silu_g
    tl.store(dgu + rows[:, None].to(tl.int64) * (2 * NI) + cols[None, :],
             dg.to(dgu.dtype.element_ty), mask=mr[:, None] & mc[None, :])
    tl.store(dgu + rows[:, None].to(tl.int64) * (2 * NI) + (cols[None, :] + NI),
             du.to(dgu.dtype.element_ty), mask=mr[:, None] & mc[None, :])

    part = tl.sum(tl.where(mc[None, :], ud * h.to(tl.float32), 0.0), axis=1)
    tl.store(dw_part + pid_n.to(tl.int64) * n_rows + rows, part, mask=mr)


@triton.jit(do_not_specialize=["n_rows", "gu_start"])
def _dx_rows_q4(dgu, wgu_or_ptrs, c1, agu, dest, buf, keep, pscale, t_r0, t_r1, t_e, n_rows, H,
                NI, r, s, gu_start, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, CODEC: tl.constexpr, LORA: tl.constexpr, DROP: tl.constexpr):
    """Input-grad GEMM ``dgu @ W_gu + s * c1 @ A_gu``: buf[dest[i], cols] (fp32)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    r0 = tl.load(t_r0 + pid_m)
    r1 = tl.load(t_r1 + pid_m)
    if r0 >= r1:
        return
    e = tl.load(t_e + pid_m).to(tl.int64)
    rows = r0 + tl.arange(0, BM)
    mr = rows < r1
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < H
    if CODEC == 1:
        base = tl.load(wgu_or_ptrs + e).to(tl.pointer_type(tl.uint8)) + gu_start
    else:
        wbase = wgu_or_ptrs + e * (2 * NI) * H
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    two_ni = 2 * NI
    for k0 in range(0, two_ni, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < two_ni
        dt = tl.load(dgu + rows[:, None].to(tl.int64) * two_ni + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        if CODEC == 1:
            wt = _load_w_tile_fp8(base, k0, col_start, kk, cols, mk, mc, two_ni, H)
        else:
            wt = tl.load(wbase + kk[:, None].to(tl.int64) * H + cols[None, :],
                         mask=mk[:, None] & mc[None, :], other=0.0)
        acc = tl.dot(dt, wt, acc)
    if LORA:
        jj = tl.arange(0, RP)
        ct = tl.load(c1 + rows[:, None].to(tl.int64) * RP + jj[None, :], mask=mr[:, None],
                     other=0.0)
        at = tl.load(agu + e * r * H + jj[:, None] * H + cols[None, :],
                     mask=(jj[:, None] < r) & mc[None, :], other=0.0).to(tl.float32)
        delta_dx = s * tl.dot(ct, at, input_precision="ieee")
        if DROP:
            km = tl.load(keep + rows[:, None].to(tl.int64) * H + cols[None, :],
                         mask=mr[:, None] & mc[None, :], other=0)
            delta_dx = tl.where(km != 0, delta_dx * pscale, 0.0)
        acc = acc + delta_dx
    d = tl.load(dest + rows, mask=mr, other=0).to(tl.int64)
    tl.store(buf + d[:, None] * H + cols[None, :], acc, mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows"])
def _sum_parts_to(dw_part, dest, dw_out, n_rows, P: tl.constexpr, BLOCK: tl.constexpr):
    """Sum ``P`` partial routing-weight grads per sorted row and scatter directly to ``dest``."""
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n_rows
    n64 = tl.full((), n_rows, tl.int64)
    i64 = i.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for p in tl.static_range(0, P):
        acc += tl.load(dw_part + p * n64 + i64, mask=m, other=0.0)
    d = tl.load(dest + i, mask=m, other=0).to(tl.int64)
    tl.store(dw_out + d, acc.to(dw_out.dtype.element_ty), mask=m)
