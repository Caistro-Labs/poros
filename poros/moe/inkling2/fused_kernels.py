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

Weight codecs (``CODEC: tl.constexpr``):

- ``0``: decoded bf16 weight tensors ``[E, 2I, H]`` / ``[E, H, I]``.
- ``3``: released NVFP4 slabs via an ``int64`` device table of ``E`` slab base addresses and byte
  offsets ``gu_start`` / ``d_start``, decoded in registers from bits with 32-bit loads and IEEE
  multiplies.
- ``4``: released MXFP8 slabs, same plumbing.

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

Integer arguments that change from call to call (row and tile counts, slab tensor byte offsets)
are named in ``do_not_specialize``, so a probe at any size runs the binaries a run launches; the
model's own sizes (hidden, intermediate, rank, top-k) are the same in the probe and the run.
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
def _mul_rn_f32(a, b):
    """IEEE fp32 multiply (PTX ``mul.rn.f32``: explicit ``.rn`` prevents FMA contraction)."""
    a, b = tl.broadcast(a, b)
    return tl.inline_asm_elementwise(
        asm="mul.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e2m1_to_f32(c):
    """Exact IEEE fp32 value of an E2M1 code (low 4 bits of int32 ``c``), matching
    ``codec.E2M1_VALUES[c & 15]`` bit for bit (including ``-0.0`` for code 8)."""
    raw = (((c & 8) << 28) | ((c & 7) << 22)).to(tl.float32, bitcast=True)
    scale = tl.full((), 0x7E800000, tl.int32).to(tl.float32, bitcast=True)  # 2**126
    return _mul_rn_f32(raw, scale)


@triton.jit
def _e4m3_to_f32(b):
    """Exact IEEE fp32 value of a float8 e4m3fn byte (low 8 bits of int32 ``b``), matching
    ``torch.tensor([b], dtype=torch.uint8).view(torch.float8_e4m3fn).float()`` bit for bit."""
    sign = (b & 0x80) << 24
    mag = b & 0x7F
    raw = (sign | (mag << 20)).to(tl.float32, bitcast=True)
    scale = tl.full((), 0x7B800000, tl.int32).to(tl.float32, bitcast=True)  # 2**120
    val = _mul_rn_f32(raw, scale).to(tl.int32, bitcast=True)
    bits = tl.where(mag == 0x7F, sign | 0x7FC00000, val)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _pow2_to_f32(s):
    """Exact IEEE fp32 value of ``2 ** (s - 127)`` for byte ``s`` (low 8 bits of int32),
    matching ``torch.exp2(byte.float() - 127)`` bit for bit."""
    sb = s & 255
    bits = tl.where(sb == 0, 0x00400000, sb << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _load_w_tile_nvfp4(base, rows_idx, cols_idx, mr, mc, total_rows, total_cols, c0, lut, e4m3,
                       R: tl.constexpr, C: tl.constexpr):
    """Decode a ``[R, C]`` tile (tensor rows ``rows_idx``, columns ``cols_idx = c0 + arange(C)``)
    from an NVFP4 slab tensor in registers (bf16), equal bit for bit to
    ``released_kernels._nvfp4``.

    Every load is 32-bit (fp32 factor, int32 scale and code words) and all values are decoded
    from bits in registers (``lut`` and ``e4m3`` kept in signature for launch-site compatibility)
    so the dot operand keeps the CODEC 0 MMA ``kWidth``. ``base`` and the scale/code sections are
    4-byte aligned, ``total_cols`` is a multiple of 32, ``C`` is a power of two >= 32, and ``c0``
    is a multiple of ``C``.
    """
    NS: tl.constexpr = C // 16
    W: tl.constexpr = C // 8
    n = tl.full((), total_rows, tl.int64) * tl.full((), total_cols, tl.int64)
    factor = tl.load(base.to(tl.pointer_type(tl.float32)))
    scale_words = (base + 4).to(tl.pointer_type(tl.int32))
    code_words = (base + 4 + (n >> 4)).to(tl.pointer_type(tl.int32))
    sb_per_row = total_cols >> 4

    # Scales: 1 float8 e4m3 byte per 16 elements, row-major [total_rows, total_cols / 16].
    # Since total_cols is a multiple of 32, sb_per_row is even and every tile starts on an even
    # scale byte (0 or 2 mod 4); for total_cols a multiple of 64, half is always False.
    if C == 32:
        sb_col = c0 >> 4
        sb0 = rows_idx.to(tl.int64) * sb_per_row + sb_col
        w0 = tl.load(scale_words + (sb0 >> 2), mask=mr & (sb_col < sb_per_row), other=0)
        bshift = ((sb0 & 2) * 8).to(tl.int32)
        sb = w0[:, None] >> (bshift[:, None] + (tl.arange(0, 2) * 8)[None, :])
        sc = _e4m3_to_f32(sb)
    elif C == 64:
        sb_col = c0 >> 4
        sb0 = rows_idx.to(tl.int64) * sb_per_row + sb_col
        w0_idx = sb0 >> 2
        half = (sb0 & 2) != 0
        w0 = tl.load(scale_words + w0_idx, mask=mr & (sb_col < sb_per_row), other=0)
        m1 = mr & half & ((sb_col + 2) < sb_per_row)
        w1 = tl.load(scale_words + (w0_idx + 1), mask=m1, other=0)
        sw = tl.where(half, ((w0 >> 16) & 0xFFFF) | (w1 << 16), w0)
        sb = sw[:, None] >> (tl.arange(0, 4) * 8)[None, :]
        sc = _e4m3_to_f32(sb)
    else:
        SW: tl.constexpr = C // 64
        sb_col = c0 >> 4
        sb0 = rows_idx.to(tl.int64) * sb_per_row + sb_col
        w0_idx = sb0 >> 2
        half = (sb0 & 2) != 0
        j = tl.arange(0, SW)[None, :]
        j_lo = tl.where(j == 0, 0, j * 4 - tl.where(half[:, None], 2, 0))
        m_lo = mr[:, None] & ((sb_col + j_lo) < sb_per_row)
        w_lo = tl.load(scale_words + (w0_idx[:, None] + j), mask=m_lo, other=0)
        j_hi = (j + 1) * 4 - 2
        m_hi = mr[:, None] & half[:, None] & ((sb_col + j_hi) < sb_per_row)
        w_hi = tl.load(scale_words + (w0_idx[:, None] + j + 1), mask=m_hi, other=0)
        sw = tl.where(half[:, None], ((w_lo >> 16) & 0xFFFF) | (w_hi << 16), w_lo)
        sb = (sw[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :]).reshape(R, NS)
        sc = _e4m3_to_f32(sb)

    # Codes: 2 E2M1 nibbles per byte, even element in the low nibble -> 8 elements per int32 word.
    wcols = (c0 >> 3) + tl.arange(0, W)
    mw = wcols < (total_cols >> 3)
    w_off = rows_idx[:, None].to(tl.int64) * (total_cols >> 3) + wcols[None, :].to(tl.int64)
    words = tl.load(code_words + w_off, mask=mr[:, None] & mw[None, :], other=0)
    shift = tl.arange(0, 8) * 4
    nib = (words[:, :, None] >> shift[None, None, :]).reshape(R, C)
    v = _e2m1_to_f32(nib)

    sc_full = tl.broadcast_to(sc[:, :, None], (R, NS, 16)).reshape(R, C)
    vals = _mul_rn_f32(v, sc_full)
    vals = _mul_rn_f32(vals, factor)
    vals = tl.where(mr[:, None] & mc[None, :], vals, 0.0)
    return vals.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _load_w_tile_mxfp8(base, rows_idx, cols_idx, mr, mc, total_rows, total_cols, c0, e4m3, pow2,
                       R: tl.constexpr, C: tl.constexpr):
    """Decode a ``[R, C]`` tile (tensor rows ``rows_idx``, columns ``cols_idx = c0 + arange(C)``)
    from an MXFP8 slab tensor in registers (bf16), equal bit for bit to
    ``released_kernels._mxfp8``.

    Every load is 32-bit (int32 value and exponent words) and all values are decoded from bits in
    registers (``e4m3`` and ``pow2`` kept in signature for launch-site compatibility) so the dot
    operand keeps the CODEC 0 MMA ``kWidth``. ``base`` is 4-byte aligned, ``total_cols`` is a
    multiple of 32, ``C`` is a power of two >= 32, and ``c0`` is a multiple of ``C``.
    """
    NE: tl.constexpr = C // 32
    VW: tl.constexpr = C // 4
    n = tl.full((), total_rows, tl.int64) * tl.full((), total_cols, tl.int64)
    val_words = base.to(tl.pointer_type(tl.int32))
    exp_words = (base + n).to(tl.pointer_type(tl.int32))
    eb_per_row = total_cols >> 5

    # Exponents: 1 byte per 32 elements, row-major [total_rows, total_cols / 32].
    if C == 32:
        eb_col = c0 >> 5
        eb0 = rows_idx.to(tl.int64) * eb_per_row + eb_col
        ew = tl.load(exp_words + (eb0 >> 2), mask=mr & (eb_col < eb_per_row), other=0)
        sbyte = ew >> ((eb0 & 3) * 8).to(tl.int32)
        sc = _pow2_to_f32(sbyte)
    elif C == 64:
        eb_col = c0 >> 5
        eb0 = rows_idx.to(tl.int64) * eb_per_row + eb_col
        w0_idx = eb0 >> 2
        b0 = (eb0 & 3).to(tl.int32)
        w0 = tl.load(exp_words + w0_idx, mask=mr & (eb_col < eb_per_row), other=0)
        m1 = mr & (b0 == 3) & ((eb_col + 1) < eb_per_row)
        w1 = tl.load(exp_words + (w0_idx + 1), mask=m1, other=0)
        u0 = tl.where(b0 == 3, ((w0 >> 24) & 255) | (w1 << 8), w0 >> (b0 * 8))
        sbyte = u0[:, None] >> (tl.arange(0, 2) * 8)[None, :]
        sc = _pow2_to_f32(sbyte)
    elif C == 128:
        eb_col = c0 >> 5
        eb0 = rows_idx.to(tl.int64) * eb_per_row + eb_col
        w0_idx = eb0 >> 2
        b0 = (eb0 & 3).to(tl.int32)
        aligned = b0 == 0
        s_lo = b0 * 8
        s_hi = (32 - s_lo) & 31
        w0 = tl.load(exp_words + w0_idx, mask=mr & (eb_col < eb_per_row), other=0)
        m1 = mr & (b0 != 0) & ((eb_col + 4 - b0) < eb_per_row)
        w1 = tl.load(exp_words + (w0_idx + 1), mask=m1, other=0)
        lo_mask = (tl.full((R,), 1, tl.int32) << s_hi) - 1
        u0 = tl.where(aligned, w0, ((w0 >> s_lo) & lo_mask) | (w1 << s_hi))
        sbyte = u0[:, None] >> (tl.arange(0, 4) * 8)[None, :]
        sc = _pow2_to_f32(sbyte)
    else:
        EW: tl.constexpr = C // 128
        eb_col = c0 >> 5
        eb0 = rows_idx.to(tl.int64) * eb_per_row + eb_col
        w0_idx = eb0 >> 2
        b0 = (eb0 & 3).to(tl.int32)
        aligned = b0 == 0
        s_lo = b0 * 8
        s_hi = (32 - s_lo) & 31
        j = tl.arange(0, EW)[None, :]
        j_lo = tl.where(j == 0, 0, j * 4 - b0[:, None])
        m_lo = mr[:, None] & ((eb_col + j_lo) < eb_per_row)
        w_lo = tl.load(exp_words + (w0_idx[:, None] + j), mask=m_lo, other=0)
        j_hi = (j + 1) * 4 - b0[:, None]
        m_hi = mr[:, None] & (b0[:, None] != 0) & ((eb_col + j_hi) < eb_per_row)
        w_hi = tl.load(exp_words + (w0_idx[:, None] + j + 1), mask=m_hi, other=0)
        lo_mask = (tl.full((R,), 1, tl.int32) << s_hi) - 1
        u = tl.where(aligned[:, None], w_lo,
                     ((w_lo >> s_lo[:, None]) & lo_mask[:, None]) | (w_hi << s_hi[:, None]))
        sbyte = (u[:, :, None] >> (tl.arange(0, 4) * 8)[None, None, :]).reshape(R, NE)
        sc = _pow2_to_f32(sbyte)

    # Values: 1 float8 e4m3 byte per element -> 4 elements per int32 word, little-endian.
    vw_cols = (c0 >> 2) + tl.arange(0, VW)
    mvw = vw_cols < (total_cols >> 2)
    vw_off = rows_idx[:, None].to(tl.int64) * (total_cols >> 2) + vw_cols[None, :].to(tl.int64)
    vwords = tl.load(val_words + vw_off, mask=mr[:, None] & mvw[None, :], other=0)
    vshift = tl.arange(0, 4) * 8
    vbyte = (vwords[:, :, None] >> vshift[None, None, :]).reshape(R, C)
    v = _e4m3_to_f32(vbyte)

    if C == 32:
        sc_full = sc[:, None]
    else:
        sc_full = tl.broadcast_to(sc[:, :, None], (R, NE, 32)).reshape(R, C)
    vals = _mul_rn_f32(v, sc_full)
    vals = tl.where(mr[:, None] & mc[None, :], vals, 0.0)
    return vals.to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _gate_up_tile(x, src, mr, rows, wbase, cols, mc, a1, bb, H, NI, r, s, lut, e4m3, pow2,
                  RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  CODEC: tl.constexpr):
    """g, u (fp32, [BM, BN]): the gate / up columns ``cols`` of x[src] @ W_e^T + s * a1 @ B_e^T
    for one tile's rows; W_e at ``wbase`` [2I, H] (decoded bf16 for CODEC 0, NVFP4 slab tensor for
    CODEC 3, MXFP8 slab tensor for CODEC 4), B_e at ``bb`` [2I, r]."""
    accg = tl.zeros((BM, BN), dtype=tl.float32)
    accu = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        xt = tl.load(x + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :],
                     other=0.0)
        if CODEC == 0:
            wg = tl.load(wbase + cols[None, :].to(tl.int64) * H + kk[:, None],
                         mask=mc[None, :] & mk[:, None], other=0.0)
            wu = tl.load(wbase + (cols[None, :] + NI).to(tl.int64) * H + kk[:, None],
                         mask=mc[None, :] & mk[:, None], other=0.0)
            accg = tl.dot(xt, wg, accg)
            accu = tl.dot(xt, wu, accu)
        elif CODEC == 3:
            wg = tl.trans(_load_w_tile_nvfp4(wbase, cols, kk, mc, mk, 2 * NI, H, k0, lut, e4m3,
                                             BN, BK))
            accg = tl.dot(xt, wg, accg)
            wu = tl.trans(_load_w_tile_nvfp4(wbase, cols + NI, kk, mc, mk, 2 * NI, H, k0, lut,
                                             e4m3, BN, BK))
            accu = tl.dot(xt, wu, accu)
        else:
            wg = tl.trans(_load_w_tile_mxfp8(wbase, cols, kk, mc, mk, 2 * NI, H, k0, e4m3, pow2,
                                             BN, BK))
            accg = tl.dot(xt, wg, accg)
            wu = tl.trans(_load_w_tile_mxfp8(wbase, cols + NI, kk, mc, mk, 2 * NI, H, k0, e4m3,
                                             pow2, BN, BK))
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


@triton.jit(do_not_specialize=["n_rows", "gu_start"])
def _gate_up_fwd(x, row_tok, w, a1, b, hb, t_r0, t_r1, t_e, n_rows, H, NI, r, s, cg, cu,
                 gu_start, lut, e4m3, pow2, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr, CODEC: tl.constexpr):
    """hb[i, cols] = h (bf16) for the rows of tile pid_m: g / u from ``_gate_up_tile``; ``w`` is
    the layer's decoded bf16 weights [E, 2I, H] (CODEC 0) or int64 slab base pointers [E]
    (CODEC 3 NVFP4, CODEC 4 MXFP8; gate_up at byte offset ``gu_start``), B [E, 2I, r]."""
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
    if CODEC != 0:
        wbase = tl.load(w + e).to(tl.pointer_type(tl.uint8)) + gu_start
    else:
        wbase = w + e * (2 * NI) * H
    g, u = _gate_up_tile(x, src, mr, rows, wbase, cols, mc, a1, b + e * (2 * NI) * r, H, NI, r, s,
                         lut, e4m3, pow2, RP, BM, BN, BK, CODEC)
    _, _, _, _, _, _, h = _act(g, u, cg, cu)
    tl.store(hb + rows[:, None].to(tl.int64) * NI + cols[None, :], h.to(hb.dtype.element_ty),
             mask=mr[:, None] & mc[None, :])


@triton.jit(do_not_specialize=["n_rows", "d_start"])
def _down_fwd(hb, w, a2, b, wr, dest, buf, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
              d_start, lut, e4m3, pow2, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              BK: tl.constexpr, CODEC: tl.constexpr):
    """buf[dest[i], cols] (fp32) = wr[i] * (hb[i] @ Wd_e^T + s * a2[i] @ Bd_e^T) for the rows of
    tile pid_m; ``w`` is Wd [E, H, I] decoded bf16 (CODEC 0) or int64 slab base pointers [E]
    (CODEC 3 NVFP4, CODEC 4 MXFP8; down at byte offset ``d_start``), Bd [E, H, r]."""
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
    if CODEC != 0:
        wbase = tl.load(w + e).to(tl.pointer_type(tl.uint8)) + d_start
    else:
        wbase = w + e * H * NI
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, NI, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < NI
        ht = tl.load(hb + rows[:, None].to(tl.int64) * NI + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        if CODEC == 0:
            wt = tl.load(wbase + cols[None, :].to(tl.int64) * NI + kk[:, None],
                         mask=mc[None, :] & mk[:, None], other=0.0)
        elif CODEC == 3:
            wt = tl.trans(_load_w_tile_nvfp4(wbase, cols, kk, mc, mk, H, NI, k0, lut, e4m3,
                                             BN, BK))
        else:
            wt = tl.trans(_load_w_tile_mxfp8(wbase, cols, kk, mc, mk, H, NI, k0, e4m3, pow2,
                                             BN, BK))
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


@triton.jit(do_not_specialize=["n_rows", "gu_start", "d_start"])
def _mid_bwd(x, gy, row_tok, wgu, wd, a1, c2, bgu, ad, wr, hb, dgu, dw_part, keep_h, pscale,
             t_r0, t_r1, t_e, n_rows, H, NI, r, s, cg, cu, gu_start, d_start, lut, e4m3, pow2,
             RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             DROP: tl.constexpr, CODEC: tl.constexpr):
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
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < NI
    if CODEC != 0:
        gubase = tl.load(wgu + e).to(tl.pointer_type(tl.uint8)) + gu_start
        dbase = tl.load(wd + e).to(tl.pointer_type(tl.uint8)) + d_start
    else:
        gubase = wgu + e * (2 * NI) * H
        dbase = wd + e * H * NI
    g, u = _gate_up_tile(x, src, mr, rows, gubase, cols, mc, a1, bgu + e * (2 * NI) * r, H, NI, r,
                         s, lut, e4m3, pow2, RP, BM, BN, BK, CODEC)
    accd = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < H
        gt = tl.load(gy + src[:, None] * H + kk[None, :], mask=mr[:, None] & mk[None, :],
                     other=0.0)
        if CODEC == 0:
            wdt = tl.load(dbase + kk[:, None].to(tl.int64) * NI + cols[None, :],
                          mask=mk[:, None] & mc[None, :], other=0.0)
        elif CODEC == 3:
            wdt = _load_w_tile_nvfp4(dbase, kk, cols, mk, mc, H, NI, col_start, lut, e4m3, BK, BN)
        else:
            wdt = _load_w_tile_mxfp8(dbase, kk, cols, mk, mc, H, NI, col_start, e4m3, pow2, BK, BN)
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


@triton.jit(do_not_specialize=["n_rows", "gu_start"])
def _dx_rows(dgu, wgu, c1, agu, dest, buf, keep_x, pscale, t_r0, t_r1, t_e, n_rows, H, NI, r, s,
             gu_start, lut, e4m3, pow2, RP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, DROP: tl.constexpr, CODEC: tl.constexpr):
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
    col_start = pid_n * BN
    cols = col_start + tl.arange(0, BN)
    mc = cols < H
    if CODEC != 0:
        wbase = tl.load(wgu + e).to(tl.pointer_type(tl.uint8)) + gu_start
    else:
        wbase = wgu + e * (2 * NI) * H
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, 2 * NI, BK):
        kk = k0 + tl.arange(0, BK)
        mk = kk < 2 * NI
        dt = tl.load(dgu + rows[:, None].to(tl.int64) * (2 * NI) + kk[None, :],
                     mask=mr[:, None] & mk[None, :], other=0.0)
        if CODEC == 0:
            wt = tl.load(wbase + kk[:, None].to(tl.int64) * H + cols[None, :],
                         mask=mk[:, None] & mc[None, :], other=0.0)
        elif CODEC == 3:
            wt = _load_w_tile_nvfp4(wbase, kk, cols, mk, mc, 2 * NI, H, col_start, lut, e4m3,
                                    BK, BN)
        else:
            wt = _load_w_tile_mxfp8(wbase, kk, cols, mk, mc, 2 * NI, H, col_start, e4m3, pow2,
                                    BK, BN)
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
