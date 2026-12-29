"""FP32-accurate and fast single-product causal GQA on Tensor Cores (Triton).

Two precision modes selected via `attention(..., products=3 | 1)`:

`products=3` (default, fp32-accurate):
- Splits fp32 tiles into power-of-2-scaled (hi, lo) fp16 pairs and computes each
  GEMM from three fp16 Tensor Core dots (two cross terms with fp16 accumulation
  for 2x throughput on sm_89, followed by hi @ hi in fp32 on top of the scaled
  cross terms). Softmax, online rescaling, log-sum-exp, delta, and cross-tile
  accumulations remain in fp32.
- A sliding window (`window=`, D in {64, 128}) is a compile-time constant of the same kernels:
  the tiles outside it are not visited, those its edge crosses are masked.
- Forward: D = 256 uses fused Q/K/V pre-split into 4x64 chunks + _fwd_kernel_4c;
  D in {64, 128} uses K/V pre-split + _fwd_kernel_1h.
- Backward: unified _bwd_prep_all_kernel + per-(batch, qhead, tile) dK/dV with
  deterministic GQA reduction + per-(batch, qhead, tile) dQ.

`products=1` (opt-in fast single-product mode, D in {64, 128, 256}):
- Rounds fp32 operands to power-of-2-scaled fp16 (hi-only; no lo buffers) so
  full-D tiles fit cleanly in <= 72 KB shared memory with cp.async pipelining.
- Softmax-facing products (S = Q @ K^T and dP = dO @ V^T) accumulate in fp32;
  per-tile output/gradient products (P @ V, P^T @ dO, dS^T @ Q, dS @ K) use
  fp16 Tensor Core accumulation (2x throughput on sm_89, bounded well below
  fp16 max) and immediately promote/accumulate into fp32 across tiles.
- Forward pre-quantizes K and V once into contiguous [B, Hkv, S_pad, D] fp16
  and reuses those buffers in backward via autograd ctx; Q is loaded from fp32
  and row-quantized in registers once per CTA.
- Backward runs dQ first (evict_first on dQ stores to keep 58.8 MB of quantized
  Q/dO/K/V hot in the 72 MB L2) followed by adaptive G-grouped dK/dV (looping
  over G_PER_CTA query heads in fixed order to eliminate partial writes and the
  GQA reduction pass whenever B * Hkv * num_n >= 240).

Bitwise deterministic (no atomics; fixed reduction order everywhere) and
CUDA-graph capturable (no host sync, no value-dependent control flow or sizing).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2E: float = math.log2(math.e)  # 1.4426950408889634
_TILE_S: int = 64  # Pre-split sequence tile size (all BM/BN in {16, 32, 64} divide 64)


# ---------------------------------------------------------------------------
# Split & tensor-core dot helpers (products=3)
# ---------------------------------------------------------------------------
# Scaling places max|xs| in [4, 8) (exponent shift +2 = 0x01000000):
#   |x_hi| <= 8.0, |xs - x_hi| <= 2^-9, |x_lo| = |(xs - x_hi) * 2048| <= 4.0.
# For any contraction depth K <= 256:
#   |a_hi @ b_lo + a_lo @ b_hi| <= 64 * K <= 16384 << 65504 (4x margin at K=256,
#   16x margin at K=64, 32x margin at K=32), so fp16 accumulation of the cross
#   terms cannot overflow while running at 2x HMMA.16816.F32 rate on sm_89.


@triton.jit
def _split_fp32_tile(x):
    xm = tl.max(tl.abs(x))
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    xs = x * x_inv
    x_hi = xs.to(tl.float16, fp_downcast_rounding="rtne")
    x_lo = ((xs - x_hi.to(tl.float32)) * 2048.0).to(
        tl.float16, fp_downcast_rounding="rtne"
    )
    return x_hi, x_lo, x_out


@triton.jit
def _split_fp32_row(x):
    xm = tl.max(tl.abs(x), axis=1)
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    xs = x * x_inv[:, None]
    x_hi = xs.to(tl.float16, fp_downcast_rounding="rtne")
    x_lo = ((xs - x_hi.to(tl.float32)) * 2048.0).to(
        tl.float16, fp_downcast_rounding="rtne"
    )
    return x_hi, x_lo, x_out


@triton.jit
def _split_fp32_col(x):
    xm = tl.max(tl.abs(x), axis=0)
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    xs = x * x_inv[None, :]
    x_hi = xs.to(tl.float16, fp_downcast_rounding="rtne")
    x_lo = ((xs - x_hi.to(tl.float32)) * 2048.0).to(
        tl.float16, fp_downcast_rounding="rtne"
    )
    return x_hi, x_lo, x_out


@triton.jit
def _split_dot(a_hi, a_lo, b_hi, b_lo):
    d_lo = tl.dot(a_hi, b_lo, out_dtype=tl.float16)
    d_lo = tl.dot(a_lo, b_hi, acc=d_lo, out_dtype=tl.float16)
    return tl.dot(
        a_hi,
        b_hi,
        acc=d_lo.to(tl.float32) * (1.0 / 2048.0),
        out_dtype=tl.float32,
    )


# ---------------------------------------------------------------------------
# Forward pre-split kernels (products=3)
# ---------------------------------------------------------------------------


@triton.jit
def _split_one_tile(
    Src_ptr,
    Hi_ptr,
    Lo_ptr,
    Sc_ptr,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_dst_chunk,
    S,
    N_TILES,
    b,
    h,
    pid_bh,
    tile_idx,
    chunk,
    N_CHUNKS: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    start_n = tile_idx * 64
    offs_n = start_n + tl.arange(0, 64)
    offs_d = tl.arange(0, D_CHUNK)
    src_ptrs = (
        Src_ptr
        + b.to(tl.int64) * stride_sb
        + h.to(tl.int64) * stride_sh
        + offs_n.to(tl.int64)[:, None] * stride_ss
        + (chunk * D_CHUNK + offs_d)[None, :]
    )
    x = tl.load(src_ptrs, mask=offs_n[:, None] < S, other=0.0)
    x_hi, x_lo, x_out = _split_fp32_tile(x)

    bh_chunk = pid_bh.to(tl.int64) * N_CHUNKS + chunk
    dst_off = bh_chunk * stride_dst_chunk + offs_n[:, None] * D_CHUNK + offs_d[None, :]
    tl.store(Hi_ptr + dst_off, x_hi)
    tl.store(Lo_ptr + dst_off, x_lo)
    tl.store(Sc_ptr + bh_chunk * N_TILES + tile_idx, x_out)


@triton.jit
def _split_kv_kernel(
    K_ptr,
    V_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dst_chunk,
    S,
    Hkv,
    N_TILES,
    N_CHUNKS: tl.constexpr,
    D_CHUNK: tl.constexpr,
):
    pid_tc = tl.program_id(0)
    tile_idx = pid_tc // N_CHUNKS
    chunk = pid_tc % N_CHUNKS
    pid_bhkv = tl.program_id(1)
    b = pid_bhkv // Hkv
    hkv = pid_bhkv % Hkv

    if tl.program_id(2) == 0:
        _split_one_tile(
            K_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            stride_kb,
            stride_kh,
            stride_ks,
            stride_dst_chunk,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            chunk,
            N_CHUNKS,
            D_CHUNK,
        )
    else:
        _split_one_tile(
            V_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            stride_vb,
            stride_vh,
            stride_vs,
            stride_dst_chunk,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            chunk,
            N_CHUNKS,
            D_CHUNK,
        )


@triton.jit
def _split_qkv_4c_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dst_chunk,
    S,
    Hq,
    Hkv,
    total_q,
    total_kv,
    N_TILES,
):
    pid_tc = tl.program_id(0)
    tile_idx = pid_tc // 4
    chunk = pid_tc % 4
    pid_all = tl.program_id(1)

    if pid_all < total_q:
        pid_bh = pid_all
        b = pid_bh // Hq
        h = pid_bh % Hq
        _split_one_tile(
            Q_ptr,
            Q_hi_ptr,
            Q_lo_ptr,
            Q_sc_ptr,
            stride_qb,
            stride_qh,
            stride_qs,
            stride_dst_chunk,
            S,
            N_TILES,
            b,
            h,
            pid_bh,
            tile_idx,
            chunk,
            4,
            64,
        )
    elif pid_all < total_q + total_kv:
        pid_bh = pid_all - total_q
        b = pid_bh // Hkv
        h = pid_bh % Hkv
        _split_one_tile(
            K_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            stride_kb,
            stride_kh,
            stride_ks,
            stride_dst_chunk,
            S,
            N_TILES,
            b,
            h,
            pid_bh,
            tile_idx,
            chunk,
            4,
            64,
        )
    else:
        pid_bh = pid_all - total_q - total_kv
        b = pid_bh // Hkv
        h = pid_bh % Hkv
        _split_one_tile(
            V_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            stride_vb,
            stride_vh,
            stride_vs,
            stride_dst_chunk,
            S,
            N_TILES,
            b,
            h,
            pid_bh,
            tile_idx,
            chunk,
            4,
            64,
        )


# ---------------------------------------------------------------------------
# Forward kernels (products=3)
# ---------------------------------------------------------------------------


@triton.jit
def _fwd_step_1h(
    q0_hi,
    q0_lo,
    q0_out,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    kv_base0,
    sc_base0,
    offs_m,
    offs_d,
    start_n,
    sm_scale_log2,
    m_i,
    l_i,
    acc0,
    BN: tl.constexpr,
    D_CHUNK: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_LOWER: tl.constexpr,
    WINDOW: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_off = offs_n[:, None] * D_CHUNK + offs_d[None, :]

    k0_hi = tl.load(K_hi_ptr + kv_base0 + kv_off)
    k0_lo = tl.load(K_lo_ptr + kv_base0 + kv_off)
    k0_out = tl.load(K_sc_ptr + sc_base0 + tile_k)
    s = _split_dot(q0_hi, q0_lo, tl.trans(k0_hi), tl.trans(k0_lo))
    s = s * (q0_out * k0_out)[:, None] * sm_scale_log2

    if MASK_CAUSAL:
        causal_mask = offs_m[:, None] >= offs_n[None, :]
        if MASK_LOWER:
            causal_mask = causal_mask & (offs_n[None, :] > offs_m[:, None] - WINDOW)
        s = tl.where(causal_mask, s, float("-inf"))
    elif MASK_LOWER:
        causal_mask = offs_n[None, :] > offs_m[:, None] - WINDOW
        s = tl.where(causal_mask, s, float("-inf"))

    m_ij = tl.max(s, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    if MASK_LOWER:  # a row may have no key yet: -inf - -inf is no number, and it adds nothing
        m_ref = tl.where(m_new > float("-inf"), m_new, 0.0)
        alpha = tl.exp2(m_i - m_ref)
        p = tl.where(causal_mask, tl.exp2(s - m_ref[:, None]), 0.0)
    else:
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        if MASK_CAUSAL:
            p = tl.where(causal_mask, p, 0.0)

    l_i = l_i * alpha + tl.sum(p, axis=1)
    m_i = m_new

    p_hi, p_lo, p_out = _split_fp32_row(p)
    v0_hi = tl.load(V_hi_ptr + kv_base0 + kv_off)
    v0_lo = tl.load(V_lo_ptr + kv_base0 + kv_off)
    v0_out = tl.load(V_sc_ptr + sc_base0 + tile_k)
    pv0 = _split_dot(p_hi, p_lo, v0_hi, v0_lo)
    acc0 = acc0 * alpha[:, None] + pv0 * (p_out * v0_out)[:, None]
    return m_i, l_i, acc0


@triton.jit
def _fwd_kernel_1h(
    Q_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_ob,
    stride_os,
    stride_oh,
    stride_kv_chunk,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D_CHUNK: tl.constexpr,
    WINDOW: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D_CHUNK)

    q_ptrs = (
        Q_ptr
        + b.to(tl.int64) * stride_qb
        + hq.to(tl.int64) * stride_qh
        + offs_m.to(tl.int64)[:, None] * stride_qs
        + offs_d[None, :]
    )
    q0 = tl.load(q_ptrs, mask=offs_m[:, None] < S, other=0.0)
    q0_hi, q0_lo, q0_out = _split_fp32_row(q0)

    kv_base0 = bhkv.to(tl.int64) * stride_kv_chunk
    sc_base0 = bhkv.to(tl.int64) * N_TILES

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, D_CHUNK], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    first_n = 0
    if WINDOW > 0:  # the tiles before the lower edge of the last row, from the first row's
        edge_n = tl.maximum(start_m - WINDOW + 1, 0) // BN * BN
        first_n = tl.minimum((tl.maximum(end_n - WINDOW, 0) + BN - 1) // BN * BN, unmasked_end)
        for start_n in range(edge_n, first_n, BN):
            m_i, l_i, acc0 = _fwd_step_1h(
                q0_hi,
                q0_lo,
                q0_out,
                K_hi_ptr,
                K_lo_ptr,
                K_sc_ptr,
                V_hi_ptr,
                V_lo_ptr,
                V_sc_ptr,
                kv_base0,
                sc_base0,
                offs_m,
                offs_d,
                start_n,
                sm_scale_log2,
                m_i,
                l_i,
                acc0,
                BN,
                D_CHUNK,
                False,
                True,
                WINDOW,
            )

    for start_n in range(first_n, unmasked_end, BN):
        m_i, l_i, acc0 = _fwd_step_1h(
            q0_hi,
            q0_lo,
            q0_out,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            kv_base0,
            sc_base0,
            offs_m,
            offs_d,
            start_n,
            sm_scale_log2,
            m_i,
            l_i,
            acc0,
            BN,
            D_CHUNK,
            False,
            False,
            WINDOW,
        )

    for start_n in range(unmasked_end, end_n, BN):
        m_i, l_i, acc0 = _fwd_step_1h(
            q0_hi,
            q0_lo,
            q0_out,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            kv_base0,
            sc_base0,
            offs_m,
            offs_d,
            start_n,
            sm_scale_log2,
            m_i,
            l_i,
            acc0,
            BN,
            D_CHUNK,
            True,
            WINDOW > 0,
            WINDOW,
        )

    inv_l = 1.0 / l_i
    acc0 = acc0 * inv_l[:, None]
    lse = m_i + tl.log2(l_i)

    o_ptrs = (
        Out_ptr
        + b.to(tl.int64) * stride_ob
        + hq.to(tl.int64) * stride_oh
        + offs_m.to(tl.int64)[:, None] * stride_os
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc0, mask=offs_m[:, None] < S)
    tl.store(Lse_ptr + pid_bhq.to(tl.int64) * S + offs_m, lse, mask=offs_m < S)


@triton.jit
def _fwd_pv_chunk(
    p_hi,
    p_lo,
    p_out,
    alpha,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    v_off,
    vsc_off,
    acc_q,
):
    v_hi = tl.load(V_hi_ptr + v_off)
    v_lo = tl.load(V_lo_ptr + v_off)
    v_out = tl.load(V_sc_ptr + vsc_off)
    pv = _split_dot(p_hi, p_lo, v_hi, v_lo)
    return acc_q * alpha[:, None] + pv * (p_out * v_out)[:, None]


@triton.jit
def _fwd_step_4c(
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    q_base0,
    qsc_base0,
    kv_base0,
    kvsc_base0,
    stride_chunk,
    N_TILES,
    offs_m,
    offs_d,
    start_n,
    sm_scale_log2,
    m_i,
    l_i,
    acc0,
    acc1,
    acc2,
    acc3,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_off = offs_n[:, None] * 64 + offs_d[None, :]

    s = tl.zeros([BM, BN], dtype=tl.float32)
    for c in range(4):
        q_c_off = q_base0 + c * stride_chunk
        k_c_off = kv_base0 + c * stride_chunk + kv_off
        q_hi = tl.load(Q_hi_ptr + q_c_off)
        q_lo = tl.load(Q_lo_ptr + q_c_off)
        q_out = tl.load(Q_sc_ptr + qsc_base0 + c * N_TILES)
        k_hi = tl.load(K_hi_ptr + k_c_off)
        k_lo = tl.load(K_lo_ptr + k_c_off)
        k_out = tl.load(K_sc_ptr + kvsc_base0 + c * N_TILES + tile_k)
        s = s + _split_dot(q_hi, q_lo, tl.trans(k_hi), tl.trans(k_lo)) * (q_out * k_out)

    s = s * sm_scale_log2
    if MASK_CAUSAL:
        causal_mask = offs_m[:, None] >= offs_n[None, :]
        s = tl.where(causal_mask, s, float("-inf"))

    m_ij = tl.max(s, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    if MASK_CAUSAL:
        p = tl.where(causal_mask, p, 0.0)

    l_i = l_i * alpha + tl.sum(p, axis=1)
    m_i = m_new

    p_hi, p_lo, p_out = _split_fp32_row(p)

    v_off0 = kv_base0 + kv_off
    vsc_off0 = kvsc_base0 + tile_k
    acc0 = _fwd_pv_chunk(
        p_hi, p_lo, p_out, alpha, V_hi_ptr, V_lo_ptr, V_sc_ptr, v_off0, vsc_off0, acc0
    )
    acc1 = _fwd_pv_chunk(
        p_hi,
        p_lo,
        p_out,
        alpha,
        V_hi_ptr,
        V_lo_ptr,
        V_sc_ptr,
        v_off0 + stride_chunk,
        vsc_off0 + N_TILES,
        acc1,
    )
    acc2 = _fwd_pv_chunk(
        p_hi,
        p_lo,
        p_out,
        alpha,
        V_hi_ptr,
        V_lo_ptr,
        V_sc_ptr,
        v_off0 + 2 * stride_chunk,
        vsc_off0 + 2 * N_TILES,
        acc2,
    )
    acc3 = _fwd_pv_chunk(
        p_hi,
        p_lo,
        p_out,
        alpha,
        V_hi_ptr,
        V_lo_ptr,
        V_sc_ptr,
        v_off0 + 3 * stride_chunk,
        vsc_off0 + 3 * N_TILES,
        acc3,
    )
    return m_i, l_i, acc0, acc1, acc2, acc3


@triton.jit
def _fwd_kernel_4c(
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Out_ptr,
    Lse_ptr,
    stride_ob,
    stride_os,
    stride_oh,
    stride_chunk,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, 64)
    tile_q = start_m // 64

    bhq64 = pid_bhq.to(tl.int64)
    q_base0 = (bhq64 * 4) * stride_chunk + offs_m[:, None] * 64 + offs_d[None, :]
    qsc_base0 = (bhq64 * 4) * N_TILES + tile_q

    bhkv64 = bhkv.to(tl.int64)
    kv_base0 = (bhkv64 * 4) * stride_chunk
    kvsc_base0 = (bhkv64 * 4) * N_TILES

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, 64], dtype=tl.float32)
    acc1 = tl.zeros([BM, 64], dtype=tl.float32)
    acc2 = tl.zeros([BM, 64], dtype=tl.float32)
    acc3 = tl.zeros([BM, 64], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    for start_n in range(0, unmasked_end, BN):
        m_i, l_i, acc0, acc1, acc2, acc3 = _fwd_step_4c(
            Q_hi_ptr,
            Q_lo_ptr,
            Q_sc_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            q_base0,
            qsc_base0,
            kv_base0,
            kvsc_base0,
            stride_chunk,
            N_TILES,
            offs_m,
            offs_d,
            start_n,
            sm_scale_log2,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            BM,
            BN,
            False,
        )

    for start_n in range(unmasked_end, end_n, BN):
        m_i, l_i, acc0, acc1, acc2, acc3 = _fwd_step_4c(
            Q_hi_ptr,
            Q_lo_ptr,
            Q_sc_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            q_base0,
            qsc_base0,
            kv_base0,
            kvsc_base0,
            stride_chunk,
            N_TILES,
            offs_m,
            offs_d,
            start_n,
            sm_scale_log2,
            m_i,
            l_i,
            acc0,
            acc1,
            acc2,
            acc3,
            BM,
            BN,
            True,
        )

    inv_l = 1.0 / l_i
    acc0 = acc0 * inv_l[:, None]
    acc1 = acc1 * inv_l[:, None]
    acc2 = acc2 * inv_l[:, None]
    acc3 = acc3 * inv_l[:, None]
    lse = m_i + tl.log2(l_i)

    o_base = (
        Out_ptr
        + b.to(tl.int64) * stride_ob
        + hq.to(tl.int64) * stride_oh
        + offs_m.to(tl.int64)[:, None] * stride_os
        + offs_d[None, :]
    )
    mask_m = offs_m[:, None] < S
    tl.store(o_base, acc0, mask=mask_m)
    tl.store(o_base + 64, acc1, mask=mask_m)
    tl.store(o_base + 128, acc2, mask=mask_m)
    tl.store(o_base + 192, acc3, mask=mask_m)
    tl.store(Lse_ptr + bhq64 * S + offs_m, lse, mask=offs_m < S)


# ---------------------------------------------------------------------------
# Unified backward prep kernel (products=3)
# ---------------------------------------------------------------------------
# Writes contiguous [B, H, S_pad, D] fp16 hi/lo tensors and [B, H, N_TILES] fp32
# per-(64, D) tile scales in one kernel launch (no 4-pass strided thrashing on
# transposed [B, S, H, D] inputs, and no separate _split_kv_kernel launch).


@triton.jit
def _split_full_d_tile(
    Src_ptr,
    Hi_ptr,
    Lo_ptr,
    Sc_ptr,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_dst_bh,
    S,
    N_TILES,
    b,
    h,
    pid_bh,
    tile_idx,
    D: tl.constexpr,
):
    offs_n = tile_idx * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    src_ptrs = (
        Src_ptr
        + b.to(tl.int64) * stride_sb
        + h.to(tl.int64) * stride_sh
        + offs_n.to(tl.int64)[:, None] * stride_ss
        + offs_d[None, :]
    )
    x = tl.load(src_ptrs, mask=offs_n[:, None] < S, other=0.0)
    x_hi, x_lo, x_out = _split_fp32_tile(x)

    bh64 = pid_bh.to(tl.int64)
    dst_off = bh64 * stride_dst_bh + offs_n[:, None] * D + offs_d[None, :]
    tl.store(Hi_ptr + dst_off, x_hi)
    tl.store(Lo_ptr + dst_off, x_lo)
    tl.store(Sc_ptr + bh64 * N_TILES + tile_idx, x_out)


@triton.jit
def _bwd_prep_all_kernel(
    Q_ptr,
    O_ptr,
    dO_ptr,
    K_ptr,
    V_ptr,
    Delta_ptr,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_ob,
    stride_os,
    stride_oh,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dst_bh,
    S,
    Hq,
    Hkv,
    total_q,
    total_kv,
    N_TILES,
    D: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    pid_all = tl.program_id(1)

    if pid_all < total_q:
        pid_bhq = pid_all
        b = pid_bhq // Hq
        hq = pid_bhq % Hq
        offs_m = tile_idx * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        mask_m = offs_m[:, None] < S

        b64 = b.to(tl.int64)
        hq64 = hq.to(tl.int64)
        m64 = offs_m.to(tl.int64)[:, None]
        bhq64 = pid_bhq.to(tl.int64)
        dst_off = bhq64 * stride_dst_bh + offs_m[:, None] * D + offs_d[None, :]
        sc_off = bhq64 * N_TILES + tile_idx

        o = tl.load(
            O_ptr + b64 * stride_ob + hq64 * stride_oh + m64 * stride_os + offs_d[None, :],
            mask=mask_m,
            other=0.0,
        )
        do = tl.load(
            dO_ptr
            + b64 * stride_dob
            + hq64 * stride_doh
            + m64 * stride_dos
            + offs_d[None, :],
            mask=mask_m,
            other=0.0,
        )
        delta = tl.sum(do * o, axis=1)
        tl.store(Delta_ptr + bhq64 * S + offs_m, delta, mask=offs_m < S)

        do_hi, do_lo, do_out = _split_fp32_tile(do)
        tl.store(dO_hi_ptr + dst_off, do_hi)
        tl.store(dO_lo_ptr + dst_off, do_lo)
        tl.store(dO_sc_ptr + sc_off, do_out)

        q = tl.load(
            Q_ptr + b64 * stride_qb + hq64 * stride_qh + m64 * stride_qs + offs_d[None, :],
            mask=mask_m,
            other=0.0,
        )
        q_hi, q_lo, q_out = _split_fp32_tile(q)
        tl.store(Q_hi_ptr + dst_off, q_hi)
        tl.store(Q_lo_ptr + dst_off, q_lo)
        tl.store(Q_sc_ptr + sc_off, q_out)
    elif pid_all < total_q + total_kv:
        pid_bhkv = pid_all - total_q
        b = pid_bhkv // Hkv
        hkv = pid_bhkv % Hkv
        _split_full_d_tile(
            K_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            stride_kb,
            stride_kh,
            stride_ks,
            stride_dst_bh,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            D,
        )
    else:
        pid_bhkv = pid_all - total_q - total_kv
        b = pid_bhkv // Hkv
        hkv = pid_bhkv % Hkv
        _split_full_d_tile(
            V_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            stride_vb,
            stride_vh,
            stride_vs,
            stride_dst_bh,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            D,
        )


# ---------------------------------------------------------------------------
# Deterministic GQA reduction for per-query-head / partial dK / dV (shared)
# ---------------------------------------------------------------------------


@triton.jit
def _reduce_gqa_one(
    Src_ptr,
    Dst_ptr,
    bhkv64,
    offs,
    mask,
    SD,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    src_ptrs = Src_ptr + (bhkv64 * G) * SD + offs
    for _ in range(G):
        acc = acc + tl.load(src_ptrs, mask=mask, other=0.0)
        src_ptrs = src_ptrs + SD
    tl.store(Dst_ptr + bhkv64 * SD + offs, acc, mask=mask)


@triton.jit
def _reduce_gqa_dkdv_kernel(
    dK_part_ptr,
    dV_part_ptr,
    dK_ptr,
    dV_ptr,
    SD,
    G: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_blk = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    offs = pid_blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < SD
    bhkv64 = pid_bhkv.to(tl.int64)

    if tl.program_id(2) == 0:
        _reduce_gqa_one(dK_part_ptr, dK_ptr, bhkv64, offs, mask, SD, G, BLOCK)
    else:
        _reduce_gqa_one(dV_part_ptr, dV_ptr, bhkv64, offs, mask, SD, G, BLOCK)


# ---------------------------------------------------------------------------
# Backward dK / dV kernels (products=3)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_accum_half(a_hi, a_lo, scale_col, B_hi_ptr, B_lo_ptr, b_off, acc_h):
    b_hi = tl.load(B_hi_ptr + b_off)
    b_lo = tl.load(B_lo_ptr + b_off)
    return acc_h + _split_dot(a_hi, a_lo, b_hi, b_lo) * scale_col


@triton.jit
def _bwd_dkdv_step_1h(
    k0_hi_t,
    k0_lo_t,
    k0_out,
    v0_hi_t,
    v0_lo_t,
    v0_out,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    q_base,
    qsc_base,
    lse_base,
    offs_n,
    offs_d,
    start_m,
    S,
    sm_scale_log2,
    dk0,
    dv0,
    BM: tl.constexpr,
    D: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_M: tl.constexpr,
    MASK_LOWER: tl.constexpr,
    WINDOW: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BM)
    tile_q = start_m // 64
    q_off = q_base + offs_m[:, None] * D + offs_d[None, :]

    q0_hi = tl.load(Q_hi_ptr + q_off)
    q0_lo = tl.load(Q_lo_ptr + q_off)
    q0_out = tl.load(Q_sc_ptr + qsc_base + tile_q)

    s = _split_dot(q0_hi, q0_lo, k0_hi_t, k0_lo_t) * (q0_out * k0_out)

    if MASK_M:
        lse = tl.load(Lse_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(Delta_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
    else:
        lse = tl.load(Lse_ptr + lse_base + offs_m)
        delta = tl.load(Delta_ptr + lse_base + offs_m)

    s_log2 = s * sm_scale_log2 - lse[:, None]
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        if MASK_LOWER:
            valid = valid & (offs_n[None, :] > offs_m[:, None] - WINDOW)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    elif MASK_M:
        valid = offs_m[:, None] < S
        if MASK_LOWER:
            valid = valid & (offs_n[None, :] > offs_m[:, None] - WINDOW)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p = tl.exp2(s_log2)

    do0_hi = tl.load(dO_hi_ptr + q_off)
    do0_lo = tl.load(dO_lo_ptr + q_off)
    do0_out = tl.load(dO_sc_ptr + qsc_base + tile_q)

    dp = _split_dot(do0_hi, do0_lo, v0_hi_t, v0_lo_t) * (do0_out * v0_out)

    ds = p * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds = tl.where(valid & (offs_m[:, None] > 0), ds, 0.0)
    elif MASK_M:
        ds = tl.where(valid, ds, 0.0)

    p_hi, p_lo, p_out = _split_fp32_col(p)
    dv0 = dv0 + _split_dot(tl.trans(p_hi), tl.trans(p_lo), do0_hi, do0_lo) * (
        p_out * do0_out
    )[:, None]

    ds_hi, ds_lo, ds_out = _split_fp32_col(ds)
    dk0 = dk0 + _split_dot(tl.trans(ds_hi), tl.trans(ds_lo), q0_hi, q0_lo) * (
        ds_out * q0_out
    )[:, None]
    return dk0, dv0


@triton.jit
def _bwd_dkdv_kernel_1h(
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dK_dst_ptr,
    dV_dst_ptr,
    stride_pad_bh,
    stride_out_bh,
    scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    pid_n = tl.program_id(1)
    start_n = pid_n * BN
    offs_n = start_n + tl.arange(0, BN)
    offs_d = tl.arange(0, D)

    tile_k = start_n // 64
    bhkv64 = bhkv.to(tl.int64)
    kv_off = bhkv64 * stride_pad_bh + offs_n[:, None] * D + offs_d[None, :]
    kvsc_off = bhkv64 * N_TILES + tile_k

    k0_hi_t = tl.trans(tl.load(K_hi_ptr + kv_off))
    k0_lo_t = tl.trans(tl.load(K_lo_ptr + kv_off))
    k0_out = tl.load(K_sc_ptr + kvsc_off)
    v0_hi_t = tl.trans(tl.load(V_hi_ptr + kv_off))
    v0_lo_t = tl.trans(tl.load(V_lo_ptr + kv_off))
    v0_out = tl.load(V_sc_ptr + kvsc_off)

    bhq64 = pid_bhq.to(tl.int64)
    q_base = bhq64 * stride_pad_bh
    qsc_base = bhq64 * N_TILES
    lse_base = bhq64 * S

    dk0 = tl.zeros([BN, D], dtype=tl.float32)
    dv0 = tl.zeros([BN, D], dtype=tl.float32)

    first_m = (start_n // BM) * BM
    full_start = first_m + BM
    full_end = (S // BM) * BM
    if WINDOW > 0:  # past the first key's window a tile is masked, and past the last's not visited
        full_end = tl.minimum(start_n + WINDOW, S) // BM * BM
    full_hi = tl.maximum(full_start, full_end)

    dk0, dv0 = _bwd_dkdv_step_1h(
        k0_hi_t,
        k0_lo_t,
        k0_out,
        v0_hi_t,
        v0_lo_t,
        v0_out,
        Q_hi_ptr,
        Q_lo_ptr,
        Q_sc_ptr,
        dO_hi_ptr,
        dO_lo_ptr,
        dO_sc_ptr,
        Lse_ptr,
        Delta_ptr,
        q_base,
        qsc_base,
        lse_base,
        offs_n,
        offs_d,
        first_m,
        S,
        sm_scale_log2,
        dk0,
        dv0,
        BM,
        D,
        True,
        True,
        WINDOW > 0,
        WINDOW,
    )

    for start_m in range(full_start, full_hi, BM):
        dk0, dv0 = _bwd_dkdv_step_1h(
            k0_hi_t,
            k0_lo_t,
            k0_out,
            v0_hi_t,
            v0_lo_t,
            v0_out,
            Q_hi_ptr,
            Q_lo_ptr,
            Q_sc_ptr,
            dO_hi_ptr,
            dO_lo_ptr,
            dO_sc_ptr,
            Lse_ptr,
            Delta_ptr,
            q_base,
            qsc_base,
            lse_base,
            offs_n,
            offs_d,
            start_m,
            S,
            sm_scale_log2,
            dk0,
            dv0,
            BM,
            D,
            False,
            False,
            False,
            WINDOW,
        )

    if WINDOW > 0:
        end_m = tl.minimum(start_n + BN + WINDOW - 1, S)
        for start_m in range(full_hi, end_m, BM):
            dk0, dv0 = _bwd_dkdv_step_1h(
                k0_hi_t,
                k0_lo_t,
                k0_out,
                v0_hi_t,
                v0_lo_t,
                v0_out,
                Q_hi_ptr,
                Q_lo_ptr,
                Q_sc_ptr,
                dO_hi_ptr,
                dO_lo_ptr,
                dO_sc_ptr,
                Lse_ptr,
                Delta_ptr,
                q_base,
                qsc_base,
                lse_base,
                offs_n,
                offs_d,
                start_m,
                S,
                sm_scale_log2,
                dk0,
                dv0,
                BM,
                D,
                False,
                True,
                True,
                WINDOW,
            )
    elif full_end < S:
        if full_end > first_m:
            dk0, dv0 = _bwd_dkdv_step_1h(
                k0_hi_t,
                k0_lo_t,
                k0_out,
                v0_hi_t,
                v0_lo_t,
                v0_out,
                Q_hi_ptr,
                Q_lo_ptr,
                Q_sc_ptr,
                dO_hi_ptr,
                dO_lo_ptr,
                dO_sc_ptr,
                Lse_ptr,
                Delta_ptr,
                q_base,
                qsc_base,
                lse_base,
                offs_n,
                offs_d,
                full_end,
                S,
                sm_scale_log2,
                dk0,
                dv0,
                BM,
                D,
                False,
                True,
                False,
                WINDOW,
            )

    dk0 = dk0 * scale
    out_off = bhq64 * stride_out_bh + offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]
    mask_n = offs_n[:, None] < S
    tl.store(dK_dst_ptr + out_off, dk0, mask=mask_n)
    tl.store(dV_dst_ptr + out_off, dv0, mask=mask_n)


@triton.jit
def _bwd_dkdv_step_4c(
    K_hi_ptr,
    K_lo_ptr,
    V_hi_ptr,
    V_lo_ptr,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    kv_base64,
    q_base,
    qsc_base,
    lse_base,
    k_out,
    v_out,
    offs_n,
    offs_d64,
    offs_d128,
    start_m,
    S,
    sm_scale_log2,
    dk0,
    dk1,
    dv0,
    dv1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_M: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BM)
    tile_q = start_m // 64
    q_row_base = q_base + offs_m[:, None] * 256
    q_row64 = q_row_base + offs_d64[None, :]

    q_out = tl.load(Q_sc_ptr + qsc_base + tile_q)
    do_out = tl.load(dO_sc_ptr + qsc_base + tile_q)

    # 1. S = Q @ K^T: pipelined 4x64 contraction with shared (64, 256) tile scales.
    s_lo = tl.zeros([BM, BN], dtype=tl.float16)
    s = tl.zeros([BM, BN], dtype=tl.float32)
    for c in tl.range(0, 4, num_stages=2):
        c_col = c * 64
        q_hi = tl.load(Q_hi_ptr + q_row64 + c_col)
        q_lo = tl.load(Q_lo_ptr + q_row64 + c_col)
        k_hi = tl.load(K_hi_ptr + kv_base64 + c_col)
        k_lo = tl.load(K_lo_ptr + kv_base64 + c_col)
        k_hi_t = tl.trans(k_hi)
        k_lo_t = tl.trans(k_lo)
        s_lo = tl.dot(q_hi, k_lo_t, acc=s_lo, out_dtype=tl.float16)
        s_lo = tl.dot(q_lo, k_hi_t, acc=s_lo, out_dtype=tl.float16)
        s = tl.dot(q_hi, k_hi_t, acc=s, out_dtype=tl.float32)
    s = (s + s_lo.to(tl.float32) * (1.0 / 2048.0)) * (q_out * k_out)

    if MASK_M:
        lse = tl.load(Lse_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(Delta_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
    else:
        lse = tl.load(Lse_ptr + lse_base + offs_m)
        delta = tl.load(Delta_ptr + lse_base + offs_m)

    s_log2 = s * sm_scale_log2 - lse[:, None]
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    elif MASK_M:
        valid = offs_m[:, None] < S
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p = tl.exp2(s_log2)

    # 2. dP = dO @ V^T: pipelined 4x64 contraction (prevents LICM hoisting of V).
    dp_lo = tl.zeros([BM, BN], dtype=tl.float16)
    dp = tl.zeros([BM, BN], dtype=tl.float32)
    for c in tl.range(0, 4, num_stages=2):
        c_col = c * 64
        do_hi = tl.load(dO_hi_ptr + q_row64 + c_col)
        do_lo = tl.load(dO_lo_ptr + q_row64 + c_col)
        v_hi = tl.load(V_hi_ptr + kv_base64 + c_col)
        v_lo = tl.load(V_lo_ptr + kv_base64 + c_col)
        v_hi_t = tl.trans(v_hi)
        v_lo_t = tl.trans(v_lo)
        dp_lo = tl.dot(do_hi, v_lo_t, acc=dp_lo, out_dtype=tl.float16)
        dp_lo = tl.dot(do_lo, v_hi_t, acc=dp_lo, out_dtype=tl.float16)
        dp = tl.dot(do_hi, v_hi_t, acc=dp, out_dtype=tl.float32)
    dp = (dp + dp_lo.to(tl.float32) * (1.0 / 2048.0)) * (do_out * v_out)

    # Compute dS now so dp dies before step 3 and p dies as soon as pt is split.
    ds = p * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds = tl.where(valid & (offs_m[:, None] > 0), ds, 0.0)
    elif MASK_M:
        ds = tl.where(valid, ds, 0.0)

    # 3. dV += P^T @ dO in two 128-wide halves (dO hits L1 cache from step 2).
    p_hi, p_lo, p_out = _split_fp32_col(p)
    pt_hi = tl.trans(p_hi)
    pt_lo = tl.trans(p_lo)
    p_do_sc = (p_out * do_out)[:, None]
    q_row128 = q_row_base + offs_d128[None, :]
    dv0 = _bwd_accum_half(pt_hi, pt_lo, p_do_sc, dO_hi_ptr, dO_lo_ptr, q_row128, dv0)
    dv1 = _bwd_accum_half(
        pt_hi, pt_lo, p_do_sc, dO_hi_ptr, dO_lo_ptr, q_row128 + 128, dv1
    )

    # 4. dK += dS^T @ Q in two 128-wide halves (Q hits L1 cache from step 1).
    ds_hi, ds_lo, ds_out = _split_fp32_col(ds)
    dst_hi = tl.trans(ds_hi)
    dst_lo = tl.trans(ds_lo)
    ds_q_sc = (ds_out * q_out)[:, None]
    dk0 = _bwd_accum_half(dst_hi, dst_lo, ds_q_sc, Q_hi_ptr, Q_lo_ptr, q_row128, dk0)
    dk1 = _bwd_accum_half(
        dst_hi, dst_lo, ds_q_sc, Q_hi_ptr, Q_lo_ptr, q_row128 + 128, dk1
    )
    return dk0, dk1, dv0, dv1


@triton.jit
def _bwd_dkdv_kernel_4c(
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dK_dst_ptr,
    dV_dst_ptr,
    stride_pad_bh,
    stride_out_bh,
    scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    # pid_n = 0 is the longest key tile; launch longest first across all 128 SMs.
    pid_n = tl.program_id(1)
    start_n = pid_n * BN
    offs_n = start_n + tl.arange(0, BN)
    offs_d64 = tl.arange(0, 64)
    offs_d128 = tl.arange(0, 128)

    tile_k = start_n // 64
    bhkv64 = bhkv.to(tl.int64)
    kv_base64 = bhkv64 * stride_pad_bh + offs_n[:, None] * 256 + offs_d64[None, :]
    kvsc_off = bhkv64 * N_TILES + tile_k
    k_out = tl.load(K_sc_ptr + kvsc_off)
    v_out = tl.load(V_sc_ptr + kvsc_off)

    bhq64 = pid_bhq.to(tl.int64)
    q_base = bhq64 * stride_pad_bh
    qsc_base = bhq64 * N_TILES
    lse_base = bhq64 * S

    dk0 = tl.zeros([BN, 128], dtype=tl.float32)
    dk1 = tl.zeros([BN, 128], dtype=tl.float32)
    dv0 = tl.zeros([BN, 128], dtype=tl.float32)
    dv1 = tl.zeros([BN, 128], dtype=tl.float32)

    first_m = (start_n // BM) * BM
    full_start = first_m + BM
    full_end = (S // BM) * BM
    full_hi = tl.maximum(full_start, full_end)

    dk0, dk1, dv0, dv1 = _bwd_dkdv_step_4c(
        K_hi_ptr,
        K_lo_ptr,
        V_hi_ptr,
        V_lo_ptr,
        Q_hi_ptr,
        Q_lo_ptr,
        Q_sc_ptr,
        dO_hi_ptr,
        dO_lo_ptr,
        dO_sc_ptr,
        Lse_ptr,
        Delta_ptr,
        kv_base64,
        q_base,
        qsc_base,
        lse_base,
        k_out,
        v_out,
        offs_n,
        offs_d64,
        offs_d128,
        first_m,
        S,
        sm_scale_log2,
        dk0,
        dk1,
        dv0,
        dv1,
        BM,
        BN,
        True,
        True,
    )

    for start_m in range(full_start, full_hi, BM):
        dk0, dk1, dv0, dv1 = _bwd_dkdv_step_4c(
            K_hi_ptr,
            K_lo_ptr,
            V_hi_ptr,
            V_lo_ptr,
            Q_hi_ptr,
            Q_lo_ptr,
            Q_sc_ptr,
            dO_hi_ptr,
            dO_lo_ptr,
            dO_sc_ptr,
            Lse_ptr,
            Delta_ptr,
            kv_base64,
            q_base,
            qsc_base,
            lse_base,
            k_out,
            v_out,
            offs_n,
            offs_d64,
            offs_d128,
            start_m,
            S,
            sm_scale_log2,
            dk0,
            dk1,
            dv0,
            dv1,
            BM,
            BN,
            False,
            False,
        )

    if full_end < S:
        if full_end > first_m:
            dk0, dk1, dv0, dv1 = _bwd_dkdv_step_4c(
                K_hi_ptr,
                K_lo_ptr,
                V_hi_ptr,
                V_lo_ptr,
                Q_hi_ptr,
                Q_lo_ptr,
                Q_sc_ptr,
                dO_hi_ptr,
                dO_lo_ptr,
                dO_sc_ptr,
                Lse_ptr,
                Delta_ptr,
                kv_base64,
                q_base,
                qsc_base,
                lse_base,
                k_out,
                v_out,
                offs_n,
                offs_d64,
                offs_d128,
                full_end,
                S,
                sm_scale_log2,
                dk0,
                dk1,
                dv0,
                dv1,
                BM,
                BN,
                False,
                True,
            )

    dk0 = dk0 * scale
    dk1 = dk1 * scale
    out_off = (
        bhq64 * stride_out_bh + offs_n.to(tl.int64)[:, None] * 256 + offs_d128[None, :]
    )
    mask_n = offs_n[:, None] < S
    tl.store(dK_dst_ptr + out_off, dk0, mask=mask_n)
    tl.store(dK_dst_ptr + out_off + 128, dk1, mask=mask_n)
    tl.store(dV_dst_ptr + out_off, dv0, mask=mask_n)
    tl.store(dV_dst_ptr + out_off + 128, dv1, mask=mask_n)


# ---------------------------------------------------------------------------
# Backward dQ kernels (products=3)
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_dq_step_1h(
    q0_hi,
    q0_lo,
    q0_out,
    do0_hi,
    do0_lo,
    do0_out,
    lse,
    delta,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    kv_base,
    kvsc_base,
    offs_m,
    offs_d,
    start_n,
    S,
    sm_scale_log2,
    dq0,
    BN: tl.constexpr,
    D: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_LOWER: tl.constexpr,
    WINDOW: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_off = kv_base + offs_n[:, None] * D + offs_d[None, :]

    k0_hi = tl.load(K_hi_ptr + kv_off)
    k0_lo = tl.load(K_lo_ptr + kv_off)
    k0_out = tl.load(K_sc_ptr + kvsc_base + tile_k)
    s = _split_dot(q0_hi, q0_lo, tl.trans(k0_hi), tl.trans(k0_lo)) * (q0_out * k0_out)

    s_log2 = s * sm_scale_log2 - lse[:, None]
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        if MASK_LOWER:
            valid = valid & (offs_n[None, :] > offs_m[:, None] - WINDOW)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    elif MASK_LOWER:
        valid = (offs_n[None, :] > offs_m[:, None] - WINDOW) & (offs_m[:, None] < S)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p = tl.exp2(s_log2)

    v0_hi = tl.load(V_hi_ptr + kv_off)
    v0_lo = tl.load(V_lo_ptr + kv_off)
    v0_out = tl.load(V_sc_ptr + kvsc_base + tile_k)
    dp = _split_dot(do0_hi, do0_lo, tl.trans(v0_hi), tl.trans(v0_lo)) * (
        do0_out * v0_out
    )

    ds = p * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds = tl.where(valid & (offs_m[:, None] > 0), ds, 0.0)
    elif MASK_LOWER:
        ds = tl.where(valid, ds, 0.0)

    ds_hi, ds_lo, ds_out = _split_fp32_row(ds)
    dq0 = dq0 + _split_dot(ds_hi, ds_lo, k0_hi, k0_lo) * (ds_out * k0_out)[:, None]
    return dq0


@triton.jit
def _bwd_dq_kernel_1h(
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dQ_ptr,
    stride_pad_bh,
    stride_dq_bh,
    scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D)

    tile_q = start_m // 64
    bhq64 = pid_bhq.to(tl.int64)
    q_off = bhq64 * stride_pad_bh + offs_m[:, None] * D + offs_d[None, :]
    qsc_off = bhq64 * N_TILES + tile_q

    q0_hi = tl.load(Q_hi_ptr + q_off)
    q0_lo = tl.load(Q_lo_ptr + q_off)
    q0_out = tl.load(Q_sc_ptr + qsc_off)
    do0_hi = tl.load(dO_hi_ptr + q_off)
    do0_lo = tl.load(dO_lo_ptr + q_off)
    do0_out = tl.load(dO_sc_ptr + qsc_off)

    lse = tl.load(Lse_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)
    delta = tl.load(Delta_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)

    bhkv64 = bhkv.to(tl.int64)
    kv_base = bhkv64 * stride_pad_bh
    kvsc_base = bhkv64 * N_TILES

    dq0 = tl.zeros([BM, D], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    first_n = 0
    if WINDOW > 0:  # the tiles before the lower edge of the last row, from the first row's
        edge_n = tl.maximum(start_m - WINDOW + 1, 0) // BN * BN
        first_n = tl.minimum((tl.maximum(end_n - WINDOW, 0) + BN - 1) // BN * BN, unmasked_end)
        for start_n in range(edge_n, first_n, BN):
            dq0 = _bwd_dq_step_1h(
                q0_hi,
                q0_lo,
                q0_out,
                do0_hi,
                do0_lo,
                do0_out,
                lse,
                delta,
                K_hi_ptr,
                K_lo_ptr,
                K_sc_ptr,
                V_hi_ptr,
                V_lo_ptr,
                V_sc_ptr,
                kv_base,
                kvsc_base,
                offs_m,
                offs_d,
                start_n,
                S,
                sm_scale_log2,
                dq0,
                BN,
                D,
                False,
                True,
                WINDOW,
            )

    for start_n in range(first_n, unmasked_end, BN):
        dq0 = _bwd_dq_step_1h(
            q0_hi,
            q0_lo,
            q0_out,
            do0_hi,
            do0_lo,
            do0_out,
            lse,
            delta,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            S,
            sm_scale_log2,
            dq0,
            BN,
            D,
            False,
            False,
            WINDOW,
        )

    for start_n in range(unmasked_end, end_n, BN):
        dq0 = _bwd_dq_step_1h(
            q0_hi,
            q0_lo,
            q0_out,
            do0_hi,
            do0_lo,
            do0_out,
            lse,
            delta,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            S,
            sm_scale_log2,
            dq0,
            BN,
            D,
            True,
            WINDOW > 0,
            WINDOW,
        )

    dq0 = dq0 * scale
    out_off = bhq64 * stride_dq_bh + offs_m.to(tl.int64)[:, None] * D + offs_d[None, :]
    tl.store(dQ_ptr + out_off, dq0, mask=offs_m[:, None] < S)


@triton.jit
def _bwd_dq_step_4c(
    Q_hi_ptr,
    Q_lo_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    q_base64,
    kv_base,
    kvsc_base,
    q_out,
    do_out,
    lse,
    delta,
    offs_m,
    offs_d64,
    offs_d128,
    start_n,
    S,
    sm_scale_log2,
    dq0,
    dq1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_row_base = kv_base + offs_n[:, None] * 256
    kv_row64 = kv_row_base + offs_d64[None, :]

    k_out = tl.load(K_sc_ptr + kvsc_base + tile_k)
    v_out = tl.load(V_sc_ptr + kvsc_base + tile_k)

    # 1. S = Q @ K^T: pipelined 4x64 contraction with shared (64, 256) tile scales.
    s_lo = tl.zeros([BM, BN], dtype=tl.float16)
    s = tl.zeros([BM, BN], dtype=tl.float32)
    for c in tl.range(0, 4, num_stages=2):
        c_col = c * 64
        q_hi = tl.load(Q_hi_ptr + q_base64 + c_col)
        q_lo = tl.load(Q_lo_ptr + q_base64 + c_col)
        k_hi = tl.load(K_hi_ptr + kv_row64 + c_col)
        k_lo = tl.load(K_lo_ptr + kv_row64 + c_col)
        k_hi_t = tl.trans(k_hi)
        k_lo_t = tl.trans(k_lo)
        s_lo = tl.dot(q_hi, k_lo_t, acc=s_lo, out_dtype=tl.float16)
        s_lo = tl.dot(q_lo, k_hi_t, acc=s_lo, out_dtype=tl.float16)
        s = tl.dot(q_hi, k_hi_t, acc=s, out_dtype=tl.float32)
    s = (s + s_lo.to(tl.float32) * (1.0 / 2048.0)) * (q_out * k_out)

    s_log2 = s * sm_scale_log2 - lse[:, None]
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p = tl.exp2(s_log2)

    # 2. dP = dO @ V^T: pipelined 4x64 contraction (reuses step 1's 32 KB smem).
    dp_lo = tl.zeros([BM, BN], dtype=tl.float16)
    dp = tl.zeros([BM, BN], dtype=tl.float32)
    for c in tl.range(0, 4, num_stages=2):
        c_col = c * 64
        do_hi = tl.load(dO_hi_ptr + q_base64 + c_col)
        do_lo = tl.load(dO_lo_ptr + q_base64 + c_col)
        v_hi = tl.load(V_hi_ptr + kv_row64 + c_col)
        v_lo = tl.load(V_lo_ptr + kv_row64 + c_col)
        v_hi_t = tl.trans(v_hi)
        v_lo_t = tl.trans(v_lo)
        dp_lo = tl.dot(do_hi, v_lo_t, acc=dp_lo, out_dtype=tl.float16)
        dp_lo = tl.dot(do_lo, v_hi_t, acc=dp_lo, out_dtype=tl.float16)
        dp = tl.dot(do_hi, v_hi_t, acc=dp, out_dtype=tl.float32)
    dp = (dp + dp_lo.to(tl.float32) * (1.0 / 2048.0)) * (do_out * v_out)

    # 3. dS = P * (dP - delta); row 0 has P[0, 0] == 1 identically so dS[0, :] == 0.
    ds = p * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds = tl.where(valid & (offs_m[:, None] > 0), ds, 0.0)

    # 4. dQ += dS @ K in two 128-wide halves (K hits L1 cache from step 1).
    ds_hi, ds_lo, ds_out = _split_fp32_row(ds)
    ds_k_sc = (ds_out * k_out)[:, None]
    kv_row128 = kv_row_base + offs_d128[None, :]
    dq0 = _bwd_accum_half(ds_hi, ds_lo, ds_k_sc, K_hi_ptr, K_lo_ptr, kv_row128, dq0)
    dq1 = _bwd_accum_half(
        ds_hi, ds_lo, ds_k_sc, K_hi_ptr, K_lo_ptr, kv_row128 + 128, dq1
    )
    return dq0, dq1


@triton.jit
def _bwd_dq_kernel_4c(
    Q_hi_ptr,
    Q_lo_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_lo_ptr,
    dO_sc_ptr,
    K_hi_ptr,
    K_lo_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_lo_ptr,
    V_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dQ_ptr,
    stride_pad_bh,
    stride_dq_bh,
    scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    # Schedule longest query tiles first to eliminate causal tail waves.
    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d64 = tl.arange(0, 64)
    offs_d128 = tl.arange(0, 128)
    tile_q = start_m // 64

    bhq64 = pid_bhq.to(tl.int64)
    q_base64 = bhq64 * stride_pad_bh + offs_m[:, None] * 256 + offs_d64[None, :]
    qsc_off = bhq64 * N_TILES + tile_q
    q_out = tl.load(Q_sc_ptr + qsc_off)
    do_out = tl.load(dO_sc_ptr + qsc_off)

    lse = tl.load(Lse_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)
    delta = tl.load(Delta_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)

    bhkv64 = bhkv.to(tl.int64)
    kv_base = bhkv64 * stride_pad_bh
    kvsc_base = bhkv64 * N_TILES

    dq0 = tl.zeros([BM, 128], dtype=tl.float32)
    dq1 = tl.zeros([BM, 128], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    for start_n in range(0, unmasked_end, BN):
        dq0, dq1 = _bwd_dq_step_4c(
            Q_hi_ptr,
            Q_lo_ptr,
            dO_hi_ptr,
            dO_lo_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            q_base64,
            kv_base,
            kvsc_base,
            q_out,
            do_out,
            lse,
            delta,
            offs_m,
            offs_d64,
            offs_d128,
            start_n,
            S,
            sm_scale_log2,
            dq0,
            dq1,
            BM,
            BN,
            False,
        )

    for start_n in range(unmasked_end, end_n, BN):
        dq0, dq1 = _bwd_dq_step_4c(
            Q_hi_ptr,
            Q_lo_ptr,
            dO_hi_ptr,
            dO_lo_ptr,
            K_hi_ptr,
            K_lo_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_lo_ptr,
            V_sc_ptr,
            q_base64,
            kv_base,
            kvsc_base,
            q_out,
            do_out,
            lse,
            delta,
            offs_m,
            offs_d64,
            offs_d128,
            start_n,
            S,
            sm_scale_log2,
            dq0,
            dq1,
            BM,
            BN,
            True,
        )

    dq0 = dq0 * scale
    dq1 = dq1 * scale
    out_off = (
        bhq64 * stride_dq_bh + offs_m.to(tl.int64)[:, None] * 256 + offs_d128[None, :]
    )
    mask_m = offs_m[:, None] < S
    tl.store(dQ_ptr + out_off, dq0, mask=mask_m)
    tl.store(dQ_ptr + out_off + 128, dq1, mask=mask_m)


# ---------------------------------------------------------------------------
# Static per-D tile config table (products=3, fits <= 99 KB smem on sm_89)
# ---------------------------------------------------------------------------
# Returns (BM, BN, num_warps, num_stages) keyed only on static shape metadata.


def _fwd_config(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    ctas_64 = B * Hq * triton.cdiv(S, 64)
    if D == 256:
        if ctas_64 >= 192:
            return (64, 64, 8, 1)
        return (32, 32, 4, 1)
    if D == 128:
        if ctas_64 >= 192:
            return (64, 32, 8, 2)
        return (32, 32, 4, 2)
    # D == 64
    if ctas_64 >= 192:
        return (64, 64, 4, 2)
    return (32, 32, 4, 2)


def _bwd_dkdv_config(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    if D == 256:
        # Outer stages=1; inner 4x64 contraction loops use tl.range(..., num_stages=2).
        return (32, 32, 4, 1)
    if D == 128:
        return (32, 32, 4, 1)
    # D == 64
    if S > 256:
        return (64, 32, 4, 2)
    return (32, 32, 4, 1)


def _bwd_dq_config(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    if D == 256:
        # Outer stages=1; inner 4x64 contraction loops use tl.range(..., num_stages=2).
        return (32, 32, 4, 1)
    ctas_64 = B * Hq * triton.cdiv(S, 64)
    if D == 128:
        if ctas_64 >= 192:
            return (64, 32, 8, 1)
        return (32, 32, 4, 1)
    # D == 64
    stages = 2 if S > 256 else 1
    if ctas_64 >= 192:
        return (64, 32, 4, stages)
    return (32, 32, 4, stages)


# ---------------------------------------------------------------------------
# Fast single-product mode (products=1): helpers, kernels, configs, launchers
# ---------------------------------------------------------------------------
# Uses the same power-of-2 scaling (max|xs| in [4, 8), |x_hi| <= 8.0) as
# products=3, omitting the lo half completely. Every tile dot for non-softmax
# products contracts over BM or BN <= 64, so:
#   - P @ V:     |p_hi| <= 1,  |v_hi| <= 8  -> |dot| <= 64 * 8 = 512 << 65504
#   - P^T @ dO:  |32*P| <= 32, |do_hi| <= 8 -> |dot| <= 64 * 256 = 16384 << 65504
#   - dS^T @ Q:  |ds_hi| <= 8, |q_hi| <= 8  -> |dot| <= 64 * 64 = 4096 << 65504
#   - dS @ K:    |ds_hi| <= 8, |k_hi| <= 8  -> |dot| <= 64 * 64 = 4096 << 65504
# All four run at 2x HMMA.16816.F16 rate on sm_89 and accumulate in fp32 across
# tiles; S = Q @ K^T and dP = dO @ V^T accumulate directly in fp32.


@triton.jit
def _quant_fp16_tile(x):
    xm = tl.max(tl.abs(x))
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_hi = (x * x_inv).to(tl.float16, fp_downcast_rounding="rtne")
    return x_hi, x_out


@triton.jit
def _quant_fp16_row(x):
    xm = tl.max(tl.abs(x), axis=1)
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_hi = (x * x_inv[:, None]).to(tl.float16, fp_downcast_rounding="rtne")
    return x_hi, x_out


@triton.jit
def _quant_fp16_col(x):
    xm = tl.max(tl.abs(x), axis=0)
    mask_nz = xm > 1e-34
    x_safe = tl.where(mask_nz, xm, 1.0)
    x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
    x_inv = tl.where(
        mask_nz,
        ((0x7F000000 - x_exp) + 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_out = tl.where(
        mask_nz,
        (x_exp - 0x01000000).to(tl.float32, bitcast=True),
        0.0,
    )
    x_hi = (x * x_inv[None, :]).to(tl.float16, fp_downcast_rounding="rtne")
    return x_hi, x_out


@triton.jit
def _quant_full_d_tile(
    Src_ptr,
    Hi_ptr,
    Sc_ptr,
    stride_sb,
    stride_sh,
    stride_ss,
    stride_dst_bh,
    S,
    N_TILES,
    b,
    h,
    pid_bh,
    tile_idx,
    D: tl.constexpr,
):
    offs_n = tile_idx * 64 + tl.arange(0, 64)
    offs_d = tl.arange(0, D)
    src_ptrs = (
        Src_ptr
        + b.to(tl.int64) * stride_sb
        + h.to(tl.int64) * stride_sh
        + offs_n.to(tl.int64)[:, None] * stride_ss
        + offs_d[None, :]
    )
    x = tl.load(src_ptrs, mask=offs_n[:, None] < S, other=0.0)
    x_hi, x_out = _quant_fp16_tile(x)

    bh64 = pid_bh.to(tl.int64)
    dst_off = bh64 * stride_dst_bh + offs_n[:, None] * D + offs_d[None, :]
    tl.store(Hi_ptr + dst_off, x_hi)
    tl.store(Sc_ptr + bh64 * N_TILES + tile_idx, x_out)


@triton.jit
def _quant_kv_p1_kernel(
    K_ptr,
    V_ptr,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dst_bh,
    S,
    Hkv,
    N_TILES,
    D: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    pid_bhkv = tl.program_id(1)
    b = pid_bhkv // Hkv
    hkv = pid_bhkv % Hkv

    if tl.program_id(2) == 0:
        _quant_full_d_tile(
            K_ptr,
            K_hi_ptr,
            K_sc_ptr,
            stride_kb,
            stride_kh,
            stride_ks,
            stride_dst_bh,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            D,
        )
    else:
        _quant_full_d_tile(
            V_ptr,
            V_hi_ptr,
            V_sc_ptr,
            stride_vb,
            stride_vh,
            stride_vs,
            stride_dst_bh,
            S,
            N_TILES,
            b,
            hkv,
            pid_bhkv,
            tile_idx,
            D,
        )


@triton.jit
def _fwd_step_p1(
    q_hi,
    q_out_sm,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    kv_base,
    kvsc_base,
    offs_m,
    offs_d,
    start_n,
    m_i,
    l_i,
    acc,
    BN: tl.constexpr,
    D: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_off = kv_base + offs_n[:, None] * D + offs_d[None, :]

    k_hi = tl.load(K_hi_ptr + kv_off)
    k_out = tl.load(K_sc_ptr + kvsc_base + tile_k)
    s = tl.dot(q_hi, tl.trans(k_hi), out_dtype=tl.float32)
    s = s * (q_out_sm * k_out)[:, None]

    if MASK_CAUSAL:
        causal_mask = offs_m[:, None] >= offs_n[None, :]
        s = tl.where(causal_mask, s, float("-inf"))

    m_ij = tl.max(s, axis=1)
    m_new = tl.maximum(m_i, m_ij)
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    if MASK_CAUSAL:
        p = tl.where(causal_mask, p, 0.0)

    l_i = l_i * alpha + tl.sum(p, axis=1)
    m_i = m_new
    acc = acc * alpha[:, None]

    p_hi = p.to(tl.float16, fp_downcast_rounding="rtne")
    v_hi = tl.load(V_hi_ptr + kv_off)
    v_out = tl.load(V_sc_ptr + kvsc_base + tile_k)
    pv = tl.dot(p_hi, v_hi, out_dtype=tl.float16)
    acc = acc + pv.to(tl.float32) * v_out
    return m_i, l_i, acc


@triton.jit
def _fwd_kernel_p1(
    Q_ptr,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    Out_ptr,
    Lse_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_ob,
    stride_os,
    stride_oh,
    stride_kv_bh,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    # Schedule longest query tiles first to avoid causal tail waves.
    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D)

    q_ptrs = (
        Q_ptr
        + b.to(tl.int64) * stride_qb
        + hq.to(tl.int64) * stride_qh
        + offs_m.to(tl.int64)[:, None] * stride_qs
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=offs_m[:, None] < S, other=0.0)
    q_hi, q_out = _quant_fp16_row(q)
    q_out_sm = q_out * sm_scale_log2

    bhkv64 = bhkv.to(tl.int64)
    kv_base = bhkv64 * stride_kv_bh
    kvsc_base = bhkv64 * N_TILES

    m_i = tl.full([BM], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    for start_n in tl.range(0, unmasked_end, BN, num_stages=LOOP_STAGES):
        m_i, l_i, acc = _fwd_step_p1(
            q_hi,
            q_out_sm,
            K_hi_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            m_i,
            l_i,
            acc,
            BN,
            D,
            False,
        )

    for start_n in range(unmasked_end, end_n, BN):
        m_i, l_i, acc = _fwd_step_p1(
            q_hi,
            q_out_sm,
            K_hi_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            m_i,
            l_i,
            acc,
            BN,
            D,
            True,
        )

    inv_l = 1.0 / l_i
    acc = acc * inv_l[:, None]
    lse = m_i + tl.log2(l_i)

    o_ptrs = (
        Out_ptr
        + b.to(tl.int64) * stride_ob
        + hq.to(tl.int64) * stride_oh
        + offs_m.to(tl.int64)[:, None] * stride_os
        + offs_d[None, :]
    )
    tl.store(o_ptrs, acc, mask=offs_m[:, None] < S)
    tl.store(Lse_ptr + pid_bhq.to(tl.int64) * S + offs_m, lse, mask=offs_m < S)


@triton.jit
def _bwd_prep_p1_kernel(
    Q_ptr,
    O_ptr,
    dO_ptr,
    K_ptr,
    V_ptr,
    Delta_ptr,
    Q_hi_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_sc_ptr,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    stride_qb,
    stride_qh,
    stride_qs,
    stride_ob,
    stride_os,
    stride_oh,
    stride_dob,
    stride_dos,
    stride_doh,
    stride_kb,
    stride_kh,
    stride_ks,
    stride_vb,
    stride_vh,
    stride_vs,
    stride_dst_bh,
    S,
    Hq,
    Hkv,
    total_q,
    total_kv,
    N_TILES,
    D: tl.constexpr,
    HAVE_KV: tl.constexpr,
):
    tile_idx = tl.program_id(0)
    pid_all = tl.program_id(1)

    if pid_all < total_q:
        pid_bhq = pid_all
        b = pid_bhq // Hq
        hq = pid_bhq % Hq
        offs_m = tile_idx * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        mask_m = offs_m[:, None] < S

        b64 = b.to(tl.int64)
        hq64 = hq.to(tl.int64)
        m64 = offs_m.to(tl.int64)[:, None]
        bhq64 = pid_bhq.to(tl.int64)
        dst_off = bhq64 * stride_dst_bh + offs_m[:, None] * D + offs_d[None, :]
        sc_off = bhq64 * N_TILES + tile_idx

        o = tl.load(
            O_ptr + b64 * stride_ob + hq64 * stride_oh + m64 * stride_os + offs_d[None, :],
            mask=mask_m,
            other=0.0,
        )
        do = tl.load(
            dO_ptr
            + b64 * stride_dob
            + hq64 * stride_doh
            + m64 * stride_dos
            + offs_d[None, :],
            mask=mask_m,
            other=0.0,
        )
        delta = tl.sum(do * o, axis=1)
        tl.store(Delta_ptr + bhq64 * S + offs_m, delta, mask=offs_m < S)

        do_hi, do_out = _quant_fp16_tile(do)
        tl.store(dO_hi_ptr + dst_off, do_hi)
        tl.store(dO_sc_ptr + sc_off, do_out)
    elif pid_all < 2 * total_q:
        pid_bhq = pid_all - total_q
        b = pid_bhq // Hq
        hq = pid_bhq % Hq
        _quant_full_d_tile(
            Q_ptr,
            Q_hi_ptr,
            Q_sc_ptr,
            stride_qb,
            stride_qh,
            stride_qs,
            stride_dst_bh,
            S,
            N_TILES,
            b,
            hq,
            pid_bhq,
            tile_idx,
            D,
        )
    else:
        if not HAVE_KV:
            if pid_all < 2 * total_q + total_kv:
                pid_bhkv = pid_all - 2 * total_q
                b = pid_bhkv // Hkv
                hkv = pid_bhkv % Hkv
                _quant_full_d_tile(
                    K_ptr,
                    K_hi_ptr,
                    K_sc_ptr,
                    stride_kb,
                    stride_kh,
                    stride_ks,
                    stride_dst_bh,
                    S,
                    N_TILES,
                    b,
                    hkv,
                    pid_bhkv,
                    tile_idx,
                    D,
                )
            else:
                pid_bhkv = pid_all - 2 * total_q - total_kv
                b = pid_bhkv // Hkv
                hkv = pid_bhkv % Hkv
                _quant_full_d_tile(
                    V_ptr,
                    V_hi_ptr,
                    V_sc_ptr,
                    stride_vb,
                    stride_vh,
                    stride_vs,
                    stride_dst_bh,
                    S,
                    N_TILES,
                    b,
                    hkv,
                    pid_bhkv,
                    tile_idx,
                    D,
                )


@triton.jit
def _bwd_dq_step_p1(
    q_hi,
    q_out_sm,
    do_hi,
    do_out,
    lse,
    delta,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    kv_base,
    kvsc_base,
    offs_m,
    offs_d,
    start_n,
    S,
    dq,
    BN: tl.constexpr,
    D: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
):
    offs_n = start_n + tl.arange(0, BN)
    tile_k = start_n // 64
    kv_off = kv_base + offs_n[:, None] * D + offs_d[None, :]

    k_hi = tl.load(K_hi_ptr + kv_off)
    k_out = tl.load(K_sc_ptr + kvsc_base + tile_k)
    s_log2 = (
        tl.dot(q_hi, tl.trans(k_hi), out_dtype=tl.float32) * (q_out_sm * k_out)
        - lse[:, None]
    )
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        p = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p = tl.exp2(s_log2)

    v_hi = tl.load(V_hi_ptr + kv_off)
    v_out = tl.load(V_sc_ptr + kvsc_base + tile_k)
    dp = tl.dot(do_hi, tl.trans(v_hi), out_dtype=tl.float32) * (do_out * v_out)

    ds = p * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds = tl.where(valid & (offs_m[:, None] > 0), ds, 0.0)

    ds_hi, ds_out = _quant_fp16_row(ds)
    dq_tile = tl.dot(ds_hi, k_hi, out_dtype=tl.float16)
    dq = dq + dq_tile.to(tl.float32) * (ds_out * k_out)[:, None]
    return dq


@triton.jit
def _bwd_dq_kernel_p1(
    Q_hi_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_sc_ptr,
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dQ_ptr,
    stride_pad_bh,
    stride_dq_bh,
    scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    num_m,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    pid_bhq = tl.program_id(0)
    b = pid_bhq // Hq
    hq = pid_bhq % Hq
    hkv = hq // G
    bhkv = b * Hkv + hkv

    # Schedule longest query tiles first to eliminate causal tail waves.
    pid_m = (num_m - 1) - tl.program_id(1)
    start_m = pid_m * BM
    offs_m = start_m + tl.arange(0, BM)
    offs_d = tl.arange(0, D)

    tile_q = start_m // 64
    bhq64 = pid_bhq.to(tl.int64)
    q_off = bhq64 * stride_pad_bh + offs_m[:, None] * D + offs_d[None, :]
    qsc_off = bhq64 * N_TILES + tile_q

    q_hi = tl.load(Q_hi_ptr + q_off)
    q_out_sm = tl.load(Q_sc_ptr + qsc_off) * sm_scale_log2
    do_hi = tl.load(dO_hi_ptr + q_off)
    do_out = tl.load(dO_sc_ptr + qsc_off)

    lse = tl.load(Lse_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)
    delta = tl.load(Delta_ptr + bhq64 * S + offs_m, mask=offs_m < S, other=0.0)

    bhkv64 = bhkv.to(tl.int64)
    kv_base = bhkv64 * stride_pad_bh
    kvsc_base = bhkv64 * N_TILES

    dq = tl.zeros([BM, D], dtype=tl.float32)

    unmasked_end = (start_m // BN) * BN
    end_n = tl.minimum(start_m + BM, S)

    for start_n in tl.range(0, unmasked_end, BN, num_stages=LOOP_STAGES):
        dq = _bwd_dq_step_p1(
            q_hi,
            q_out_sm,
            do_hi,
            do_out,
            lse,
            delta,
            K_hi_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            S,
            dq,
            BN,
            D,
            False,
        )

    for start_n in range(unmasked_end, end_n, BN):
        dq = _bwd_dq_step_p1(
            q_hi,
            q_out_sm,
            do_hi,
            do_out,
            lse,
            delta,
            K_hi_ptr,
            K_sc_ptr,
            V_hi_ptr,
            V_sc_ptr,
            kv_base,
            kvsc_base,
            offs_m,
            offs_d,
            start_n,
            S,
            dq,
            BN,
            D,
            True,
        )

    dq = dq * scale
    out_off = bhq64 * stride_dq_bh + offs_m.to(tl.int64)[:, None] * D + offs_d[None, :]
    tl.store(
        dQ_ptr + out_off, dq, mask=offs_m[:, None] < S, eviction_policy="evict_first"
    )


@triton.jit
def _bwd_dkdv_step_p1(
    k_hi_t,
    k_out_sm,
    v_hi_t,
    v_out,
    Q_hi_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    q_base,
    qsc_base,
    lse_base,
    offs_n,
    offs_d,
    start_m,
    S,
    dk,
    dv,
    BM: tl.constexpr,
    D: tl.constexpr,
    MASK_CAUSAL: tl.constexpr,
    MASK_M: tl.constexpr,
):
    offs_m = start_m + tl.arange(0, BM)
    tile_q = start_m // 64
    q_off = q_base + offs_m[:, None] * D + offs_d[None, :]

    q_hi = tl.load(Q_hi_ptr + q_off)
    q_out = tl.load(Q_sc_ptr + qsc_base + tile_q)

    s = tl.dot(q_hi, k_hi_t, out_dtype=tl.float32) * (q_out * k_out_sm)

    if MASK_M:
        lse = tl.load(Lse_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
        delta = tl.load(Delta_ptr + lse_base + offs_m, mask=offs_m < S, other=0.0)
    else:
        lse = tl.load(Lse_ptr + lse_base + offs_m)
        delta = tl.load(Delta_ptr + lse_base + offs_m)

    # Shift log2(P) by +5 (factor 32x) so P stays in normal fp16 range even at
    # long S while |(32*P)^T @ dO_hi| <= BM * 32 * 8 <= 16384 << 65504.
    s_log2 = s - lse[:, None] + 5.0
    if MASK_CAUSAL:
        valid = (offs_m[:, None] >= offs_n[None, :]) & (offs_m[:, None] < S)
        p32 = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    elif MASK_M:
        valid = offs_m[:, None] < S
        p32 = tl.where(valid, tl.exp2(tl.where(valid, s_log2, float("-inf"))), 0.0)
    else:
        p32 = tl.exp2(s_log2)

    do_hi = tl.load(dO_hi_ptr + q_off)
    do_out = tl.load(dO_sc_ptr + qsc_base + tile_q)

    dp = tl.dot(do_hi, v_hi_t, out_dtype=tl.float32) * (do_out * v_out)

    ds32 = p32 * (dp - delta[:, None])
    if MASK_CAUSAL:
        ds32 = tl.where(valid & (offs_m[:, None] > 0), ds32, 0.0)
    elif MASK_M:
        ds32 = tl.where(valid, ds32, 0.0)

    pt_hi = tl.trans(p32.to(tl.float16, fp_downcast_rounding="rtne"))
    dv_tile = tl.dot(pt_hi, do_hi, out_dtype=tl.float16)
    dv = dv + dv_tile.to(tl.float32) * (do_out * 0.03125)

    ds_hi, ds_out = _quant_fp16_col(ds32)
    dk_tile = tl.dot(tl.trans(ds_hi), q_hi, out_dtype=tl.float16)
    dk = dk + dk_tile.to(tl.float32) * (ds_out * q_out)[:, None]
    return dk, dv


@triton.jit
def _bwd_dkdv_kernel_p1(
    K_hi_ptr,
    K_sc_ptr,
    V_hi_ptr,
    V_sc_ptr,
    Q_hi_ptr,
    Q_sc_ptr,
    dO_hi_ptr,
    dO_sc_ptr,
    Lse_ptr,
    Delta_ptr,
    dK_dst_ptr,
    dV_dst_ptr,
    stride_pad_bh,
    stride_out_bh,
    dk_scale,
    sm_scale_log2,
    S,
    Hq,
    Hkv,
    N_TILES,
    G: tl.constexpr,
    G_PARTS: tl.constexpr,
    G_PER_CTA: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    pid_0 = tl.program_id(0)
    bhkv = pid_0 // G_PARTS
    part = pid_0 % G_PARTS
    b = bhkv // Hkv
    hkv = bhkv % Hkv
    hq_base = hkv * G + part * G_PER_CTA

    # pid_n = 0 is the longest key tile; launch longest first across all 128 SMs.
    pid_n = tl.program_id(1)
    start_n = pid_n * BN
    offs_n = start_n + tl.arange(0, BN)
    offs_d = tl.arange(0, D)

    tile_k = start_n // 64
    bhkv64 = bhkv.to(tl.int64)
    kv_off = bhkv64 * stride_pad_bh + offs_n[:, None] * D + offs_d[None, :]
    kvsc_off = bhkv64 * N_TILES + tile_k

    k_hi_t = tl.trans(tl.load(K_hi_ptr + kv_off))
    k_out_sm = tl.load(K_sc_ptr + kvsc_off) * sm_scale_log2
    v_hi_t = tl.trans(tl.load(V_hi_ptr + kv_off))
    v_out = tl.load(V_sc_ptr + kvsc_off)

    dk = tl.zeros([BN, D], dtype=tl.float32)
    dv = tl.zeros([BN, D], dtype=tl.float32)

    first_m = (start_n // BM) * BM
    full_start = first_m + BM
    full_end = (S // BM) * BM
    full_hi = tl.maximum(full_start, full_end)

    for g in range(G_PER_CTA):
        bhq64 = (b * Hq + hq_base + g).to(tl.int64)
        q_base = bhq64 * stride_pad_bh
        qsc_base = bhq64 * N_TILES
        lse_base = bhq64 * S

        dk, dv = _bwd_dkdv_step_p1(
            k_hi_t,
            k_out_sm,
            v_hi_t,
            v_out,
            Q_hi_ptr,
            Q_sc_ptr,
            dO_hi_ptr,
            dO_sc_ptr,
            Lse_ptr,
            Delta_ptr,
            q_base,
            qsc_base,
            lse_base,
            offs_n,
            offs_d,
            first_m,
            S,
            dk,
            dv,
            BM,
            D,
            True,
            True,
        )

        for start_m in tl.range(full_start, full_hi, BM, num_stages=LOOP_STAGES):
            dk, dv = _bwd_dkdv_step_p1(
                k_hi_t,
                k_out_sm,
                v_hi_t,
                v_out,
                Q_hi_ptr,
                Q_sc_ptr,
                dO_hi_ptr,
                dO_sc_ptr,
                Lse_ptr,
                Delta_ptr,
                q_base,
                qsc_base,
                lse_base,
                offs_n,
                offs_d,
                start_m,
                S,
                dk,
                dv,
                BM,
                D,
                False,
                False,
            )

        if full_end < S:
            if full_end > first_m:
                dk, dv = _bwd_dkdv_step_p1(
                    k_hi_t,
                    k_out_sm,
                    v_hi_t,
                    v_out,
                    Q_hi_ptr,
                    Q_sc_ptr,
                    dO_hi_ptr,
                    dO_sc_ptr,
                    Lse_ptr,
                    Delta_ptr,
                    q_base,
                    qsc_base,
                    lse_base,
                    offs_n,
                    offs_d,
                    full_end,
                    S,
                    dk,
                    dv,
                    BM,
                    D,
                    False,
                    True,
                )

    dk = dk * dk_scale
    pid0_64 = pid_0.to(tl.int64)
    out_off = pid0_64 * stride_out_bh + offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]
    mask_n = offs_n[:, None] < S
    tl.store(dK_dst_ptr + out_off, dk, mask=mask_n)
    tl.store(dV_dst_ptr + out_off, dv, mask=mask_n)


# ---------------------------------------------------------------------------
# Static per-D tile config table (products=1, fits <= 99 KB smem on sm_89)
# ---------------------------------------------------------------------------
# Returns (BM, BN, num_warps, loop_stages); kernel launch uses num_stages=1 and
# pipelines only the main unmasked loop via tl.range(..., num_stages=loop_stages).


def _fwd_config_p1(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    ctas_64 = B * Hq * triton.cdiv(S, 64)
    if D == 256:
        if ctas_64 >= 192:
            return (64, 32, 8, 1)  # loop_stages 2 asked 102,420 bytes of shared memory (RTX 4090)
        return (32, 32, 4, 2)
    if D == 128:
        if ctas_64 >= 192:
            return (64, 64, 4, 2)
        return (32, 32, 4, 2)
    # D == 64
    if ctas_64 >= 192:
        return (64, 64, 4, 2)
    return (32, 32, 4, 2)


def _bwd_dq_config_p1(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    ctas_64 = B * Hq * triton.cdiv(S, 64)
    if D == 256:
        if ctas_64 >= 192:
            return (64, 32, 8, 1)  # loop_stages 2 asked 102,420 bytes of shared memory (RTX 4090)
        return (32, 32, 4, 2)
    if D == 128:
        if ctas_64 >= 192:
            return (64, 64, 8, 2)
        return (32, 32, 4, 2)
    # D == 64
    if ctas_64 >= 192:
        return (64, 64, 4, 2)
    return (32, 32, 4, 2)


def _bwd_dkdv_config_p1(D: int, B: int, Hq: int, S: int) -> tuple[int, int, int, int]:
    # Invariant: BM >= BN and both divide _TILE_S (64).
    if D == 256:
        return (32, 32, 8, 2)
    ctas_64 = B * Hq * triton.cdiv(S, 64)
    if D == 128:  # 64 x 64 tiles asked 107,028 bytes of shared memory (RTX 4090: 101,376)
        return (32, 32, 4, 2)
    # D == 64
    if ctas_64 >= 192:
        return (64, 64, 4, 2)
    return (32, 32, 4, 2)


def _bwd_dkdv_g_parts(G: int, B: int, Hkv: int, num_n: int) -> int:
    """Smallest divisor of G yielding >= 240 CTAs (~2 waves on 128 SMs)."""
    if G == 1:
        return 1
    base = B * Hkv * num_n
    if base >= 240:
        return 1
    for d in range(2, G + 1):
        if G % d == 0 and base * d >= 240:
            return d
    return G


# ---------------------------------------------------------------------------
# Launch wrappers
# ---------------------------------------------------------------------------


def _ensure_unit_d_stride(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


def _split_kv(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
]:
    B, Hkv, S, D = k.shape
    n_tiles = triton.cdiv(S, _TILE_S)
    s_pad = n_tiles * _TILE_S
    dev = k.device

    k_hi = torch.empty((B, Hkv, 1, s_pad, D), device=dev, dtype=torch.float16)
    k_lo = torch.empty((B, Hkv, 1, s_pad, D), device=dev, dtype=torch.float16)
    k_sc = torch.empty((B, Hkv, 1, n_tiles), device=dev, dtype=torch.float32)
    v_hi = torch.empty((B, Hkv, 1, s_pad, D), device=dev, dtype=torch.float16)
    v_lo = torch.empty((B, Hkv, 1, s_pad, D), device=dev, dtype=torch.float16)
    v_sc = torch.empty((B, Hkv, 1, n_tiles), device=dev, dtype=torch.float32)

    grid = (n_tiles, B * Hkv, 2)
    num_warps = 8 if D == 128 else 4
    _split_kv_kernel[grid](
        k,
        v,
        k_hi,
        k_lo,
        k_sc,
        v_hi,
        v_lo,
        v_sc,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        s_pad * D,
        S,
        Hkv,
        n_tiles,
        N_CHUNKS=1,
        D_CHUNK=D,
        num_warps=num_warps,
        num_stages=1,
    )
    return k_hi, k_lo, k_sc, v_hi, v_lo, v_sc, s_pad, n_tiles


def _split_qkv_4c(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
]:
    B, Hq, S, _ = q.shape
    Hkv = k.shape[1]
    n_tiles = triton.cdiv(S, _TILE_S)
    s_pad = n_tiles * _TILE_S
    dev = q.device

    q_hi = torch.empty((B, Hq, 4, s_pad, 64), device=dev, dtype=torch.float16)
    q_lo = torch.empty((B, Hq, 4, s_pad, 64), device=dev, dtype=torch.float16)
    q_sc = torch.empty((B, Hq, 4, n_tiles), device=dev, dtype=torch.float32)
    k_hi = torch.empty((B, Hkv, 4, s_pad, 64), device=dev, dtype=torch.float16)
    k_lo = torch.empty((B, Hkv, 4, s_pad, 64), device=dev, dtype=torch.float16)
    k_sc = torch.empty((B, Hkv, 4, n_tiles), device=dev, dtype=torch.float32)
    v_hi = torch.empty((B, Hkv, 4, s_pad, 64), device=dev, dtype=torch.float16)
    v_lo = torch.empty((B, Hkv, 4, s_pad, 64), device=dev, dtype=torch.float16)
    v_sc = torch.empty((B, Hkv, 4, n_tiles), device=dev, dtype=torch.float32)

    total_q = B * Hq
    total_kv = B * Hkv
    grid = (n_tiles * 4, total_q + 2 * total_kv)
    _split_qkv_4c_kernel[grid](
        q,
        k,
        v,
        q_hi,
        q_lo,
        q_sc,
        k_hi,
        k_lo,
        k_sc,
        v_hi,
        v_lo,
        v_sc,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        s_pad * 64,
        S,
        Hq,
        Hkv,
        total_q,
        total_kv,
        n_tiles,
        num_warps=4,
        num_stages=1,
    )
    return q_hi, q_lo, q_sc, k_hi, k_lo, k_sc, v_hi, v_lo, v_sc, s_pad, n_tiles


def _quant_kv_p1(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    B, Hkv, S, D = k.shape
    n_tiles = triton.cdiv(S, _TILE_S)
    s_pad = n_tiles * _TILE_S
    dev = k.device

    k_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
    k_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)
    v_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
    v_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)

    grid = (n_tiles, B * Hkv, 2)
    num_warps = 8 if D == 256 else 4
    _quant_kv_p1_kernel[grid](
        k,
        v,
        k_hi,
        k_sc,
        v_hi,
        v_sc,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        s_pad * D,
        S,
        Hkv,
        n_tiles,
        D=D,
        num_warps=num_warps,
        num_stages=1,
    )
    return k_hi, k_sc, v_hi, v_sc, s_pad, n_tiles


def _attn_fwd_p1(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    dev = q.device

    q_ = _ensure_unit_d_stride(q)
    k_ = _ensure_unit_d_stride(k)
    v_ = _ensure_unit_d_stride(v)

    with torch.cuda.device(dev):
        out = torch.empty((B, S, Hq, D), device=dev, dtype=torch.float32)
        lse = torch.empty((B, Hq, S), device=dev, dtype=torch.float32)

        k_hi, k_sc, v_hi, v_sc, s_pad, n_tiles = _quant_kv_p1(k_, v_)

        bm, bn, num_warps, loop_stages = _fwd_config_p1(D, B, Hq, S)
        num_m = triton.cdiv(S, bm)
        sm_scale_log2 = scale * _LOG2E
        grid = (B * Hq, num_m)

        _fwd_kernel_p1[grid](
            q_,
            k_hi,
            k_sc,
            v_hi,
            v_sc,
            out,
            lse,
            q_.stride(0),
            q_.stride(1),
            q_.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            s_pad * D,
            sm_scale_log2,
            S,
            Hq,
            Hkv,
            n_tiles,
            num_m,
            G=G,
            BM=bm,
            BN=bn,
            D=D,
            LOOP_STAGES=loop_stages,
            num_warps=num_warps,
            num_stages=1,
        )

    return out, lse, k_hi, k_sc, v_hi, v_sc


def _attn_bwd_p1(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    k_hi: torch.Tensor | None = None,
    k_sc: torch.Tensor | None = None,
    v_hi: torch.Tensor | None = None,
    v_sc: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    dev = q.device

    n_tiles = triton.cdiv(S, _TILE_S)
    s_pad = n_tiles * _TILE_S
    stride_pad_bh = s_pad * D
    sm_scale_log2 = scale * _LOG2E

    have_kv = (
        k_hi is not None and k_sc is not None and v_hi is not None and v_sc is not None
    )

    q_ = _ensure_unit_d_stride(q)
    k_ = k if have_kv else _ensure_unit_d_stride(k)
    v_ = v if have_kv else _ensure_unit_d_stride(v)
    o_ = _ensure_unit_d_stride(out)
    do_ = grad_out if grad_out.dtype == torch.float32 else grad_out.to(torch.float32)
    do_ = _ensure_unit_d_stride(do_)

    with torch.cuda.device(dev):
        delta = torch.empty((B, Hq, S), device=dev, dtype=torch.float32)
        q_hi = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        q_sc = torch.empty((B, Hq, n_tiles), device=dev, dtype=torch.float32)
        do_hi = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        do_sc = torch.empty((B, Hq, n_tiles), device=dev, dtype=torch.float32)
        if not have_kv:
            k_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
            k_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)
            v_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
            v_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)

        total_q = B * Hq
        total_kv = B * Hkv
        prep_warps = 8 if D == 256 else 4
        prep_y = 2 * total_q if have_kv else (2 * total_q + 2 * total_kv)
        _bwd_prep_p1_kernel[(n_tiles, prep_y)](
            q_,
            o_,
            do_,
            k_,
            v_,
            delta,
            q_hi,
            q_sc,
            do_hi,
            do_sc,
            k_hi,
            k_sc,
            v_hi,
            v_sc,
            q_.stride(0),
            q_.stride(1),
            q_.stride(2),
            o_.stride(0),
            o_.stride(1),
            o_.stride(2),
            do_.stride(0),
            do_.stride(1),
            do_.stride(2),
            k_.stride(0),
            k_.stride(1),
            k_.stride(2),
            v_.stride(0),
            v_.stride(1),
            v_.stride(2),
            stride_pad_bh,
            S,
            Hq,
            Hkv,
            total_q,
            total_kv,
            n_tiles,
            D=D,
            HAVE_KV=have_kv,
            num_warps=prep_warps,
            num_stages=1,
        )

        # Run dQ first while Q_hi, dO_hi, K_hi, V_hi are hot in L2 (evict_first
        # on dQ stores preserves them in L2 for dK/dV immediately after).
        dq_out: torch.Tensor | None = None
        if need_dq:
            dq = torch.empty((B, Hq, S, D), device=dev, dtype=torch.float32)
            bm, bn, num_warps, loop_stages = _bwd_dq_config_p1(D, B, Hq, S)
            num_m = triton.cdiv(S, bm)
            _bwd_dq_kernel_p1[(total_q, num_m)](
                q_hi,
                q_sc,
                do_hi,
                do_sc,
                k_hi,
                k_sc,
                v_hi,
                v_sc,
                lse,
                delta,
                dq,
                stride_pad_bh,
                S * D,
                scale,
                sm_scale_log2,
                S,
                Hq,
                Hkv,
                n_tiles,
                num_m,
                G=G,
                BM=bm,
                BN=bn,
                D=D,
                LOOP_STAGES=loop_stages,
                num_warps=num_warps,
                num_stages=1,
            )
            dq_out = dq

        dk_out: torch.Tensor | None = None
        dv_out: torch.Tensor | None = None
        if need_dk or need_dv:
            bm, bn, num_warps, loop_stages = _bwd_dkdv_config_p1(D, B, Hq, S)
            num_n = triton.cdiv(S, bn)
            g_parts = _bwd_dkdv_g_parts(G, B, Hkv, num_n)
            g_per_cta = G // g_parts

            if g_parts == 1:
                dk_dst = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                dv_dst = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
            else:
                dk_dst = torch.empty(
                    (B, Hkv, g_parts, S, D), device=dev, dtype=torch.float32
                )
                dv_dst = torch.empty(
                    (B, Hkv, g_parts, S, D), device=dev, dtype=torch.float32
                )

            _bwd_dkdv_kernel_p1[(total_kv * g_parts, num_n)](
                k_hi,
                k_sc,
                v_hi,
                v_sc,
                q_hi,
                q_sc,
                do_hi,
                do_sc,
                lse,
                delta,
                dk_dst,
                dv_dst,
                stride_pad_bh,
                S * D,
                scale * 0.03125,
                sm_scale_log2,
                S,
                Hq,
                Hkv,
                n_tiles,
                G=G,
                G_PARTS=g_parts,
                G_PER_CTA=g_per_cta,
                BM=bm,
                BN=bn,
                D=D,
                LOOP_STAGES=loop_stages,
                num_warps=num_warps,
                num_stages=1,
            )

            if g_parts == 1:
                dk, dv = dk_dst, dv_dst
            else:
                dk = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                dv = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                sd = S * D
                red_block = 1024
                _reduce_gqa_dkdv_kernel[(triton.cdiv(sd, red_block), total_kv, 2)](
                    dk_dst,
                    dv_dst,
                    dk,
                    dv,
                    sd,
                    G=g_parts,
                    BLOCK=red_block,
                    num_warps=4,
                    num_stages=1,
                )

            dk_out = dk if need_dk else None
            dv_out = dv if need_dv else None

    return dq_out, dk_out, dv_out


def _attn_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    products: int = 3,
    window: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if products == 1:
        out, lse, _, _, _, _ = _attn_fwd_p1(q, k, v, scale)
        return out, lse
    if products != 3:
        raise ValueError(f"attn32 products must be 1 or 3, got {products}")

    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    dev = q.device

    q_ = _ensure_unit_d_stride(q)
    k_ = _ensure_unit_d_stride(k)
    v_ = _ensure_unit_d_stride(v)

    with torch.cuda.device(dev):
        out = torch.empty((B, S, Hq, D), device=dev, dtype=torch.float32)
        lse = torch.empty((B, Hq, S), device=dev, dtype=torch.float32)

        bm, bn, num_warps, num_stages = _fwd_config(D, B, Hq, S)
        num_m = triton.cdiv(S, bm)
        sm_scale_log2 = scale * _LOG2E
        grid = (B * Hq, num_m)

        if D == 256:
            (
                q_hi,
                q_lo,
                q_sc,
                k_hi,
                k_lo,
                k_sc,
                v_hi,
                v_lo,
                v_sc,
                s_pad,
                n_tiles,
            ) = _split_qkv_4c(q_, k_, v_)
            _fwd_kernel_4c[grid](
                q_hi,
                q_lo,
                q_sc,
                k_hi,
                k_lo,
                k_sc,
                v_hi,
                v_lo,
                v_sc,
                out,
                lse,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                s_pad * 64,
                sm_scale_log2,
                S,
                Hq,
                Hkv,
                n_tiles,
                num_m,
                G=G,
                BM=bm,
                BN=bn,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        else:
            k_hi, k_lo, k_sc, v_hi, v_lo, v_sc, s_pad, n_tiles = _split_kv(k_, v_)
            _fwd_kernel_1h[grid](
                q_,
                k_hi,
                k_lo,
                k_sc,
                v_hi,
                v_lo,
                v_sc,
                out,
                lse,
                q_.stride(0),
                q_.stride(1),
                q_.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                s_pad * D,
                sm_scale_log2,
                S,
                Hq,
                Hkv,
                n_tiles,
                num_m,
                G=G,
                BM=bm,
                BN=bn,
                D_CHUNK=D,
                WINDOW=window,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    return out, lse


def _attn_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    products: int = 3,
    k_hi: torch.Tensor | None = None,
    k_sc: torch.Tensor | None = None,
    v_hi: torch.Tensor | None = None,
    v_sc: torch.Tensor | None = None,
    window: int = 0,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    if products == 1:
        return _attn_bwd_p1(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            scale,
            need_dq,
            need_dk,
            need_dv,
            k_hi=k_hi,
            k_sc=k_sc,
            v_hi=v_hi,
            v_sc=v_sc,
        )
    if products != 3:
        raise ValueError(f"attn32 products must be 1 or 3, got {products}")

    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    dev = q.device

    n_tiles = triton.cdiv(S, _TILE_S)
    s_pad = n_tiles * _TILE_S
    stride_pad_bh = s_pad * D
    sm_scale_log2 = scale * _LOG2E

    q_ = _ensure_unit_d_stride(q)
    k_ = _ensure_unit_d_stride(k)
    v_ = _ensure_unit_d_stride(v)
    o_ = _ensure_unit_d_stride(out)
    do_ = grad_out if grad_out.dtype == torch.float32 else grad_out.to(torch.float32)
    do_ = _ensure_unit_d_stride(do_)

    with torch.cuda.device(dev):
        delta = torch.empty((B, Hq, S), device=dev, dtype=torch.float32)
        q_hi = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        q_lo = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        q_sc = torch.empty((B, Hq, n_tiles), device=dev, dtype=torch.float32)
        do_hi = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        do_lo = torch.empty((B, Hq, s_pad, D), device=dev, dtype=torch.float16)
        do_sc = torch.empty((B, Hq, n_tiles), device=dev, dtype=torch.float32)
        k_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
        k_lo = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
        k_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)
        v_hi = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
        v_lo = torch.empty((B, Hkv, s_pad, D), device=dev, dtype=torch.float16)
        v_sc = torch.empty((B, Hkv, n_tiles), device=dev, dtype=torch.float32)

        total_q = B * Hq
        total_kv = B * Hkv
        prep_warps = 8 if D == 256 else 4
        _bwd_prep_all_kernel[(n_tiles, total_q + 2 * total_kv)](
            q_,
            o_,
            do_,
            k_,
            v_,
            delta,
            q_hi,
            q_lo,
            q_sc,
            do_hi,
            do_lo,
            do_sc,
            k_hi,
            k_lo,
            k_sc,
            v_hi,
            v_lo,
            v_sc,
            q_.stride(0),
            q_.stride(1),
            q_.stride(2),
            o_.stride(0),
            o_.stride(1),
            o_.stride(2),
            do_.stride(0),
            do_.stride(1),
            do_.stride(2),
            k_.stride(0),
            k_.stride(1),
            k_.stride(2),
            v_.stride(0),
            v_.stride(1),
            v_.stride(2),
            stride_pad_bh,
            S,
            Hq,
            Hkv,
            total_q,
            total_kv,
            n_tiles,
            D=D,
            num_warps=prep_warps,
            num_stages=1,
        )

        dk_out: torch.Tensor | None = None
        dv_out: torch.Tensor | None = None
        if need_dk or need_dv:
            if G == 1:
                dk_dst = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                dv_dst = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
            else:
                dk_dst = torch.empty((B, Hq, S, D), device=dev, dtype=torch.float32)
                dv_dst = torch.empty((B, Hq, S, D), device=dev, dtype=torch.float32)

            bm, bn, num_warps, num_stages = _bwd_dkdv_config(D, B, Hq, S)
            num_n = triton.cdiv(S, bn)
            grid_dkdv = (total_q, num_n)

            if D == 256:
                _bwd_dkdv_kernel_4c[grid_dkdv](
                    k_hi,
                    k_lo,
                    k_sc,
                    v_hi,
                    v_lo,
                    v_sc,
                    q_hi,
                    q_lo,
                    q_sc,
                    do_hi,
                    do_lo,
                    do_sc,
                    lse,
                    delta,
                    dk_dst,
                    dv_dst,
                    stride_pad_bh,
                    S * D,
                    scale,
                    sm_scale_log2,
                    S,
                    Hq,
                    Hkv,
                    n_tiles,
                    G=G,
                    BM=bm,
                    BN=bn,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                _bwd_dkdv_kernel_1h[grid_dkdv](
                    k_hi,
                    k_lo,
                    k_sc,
                    v_hi,
                    v_lo,
                    v_sc,
                    q_hi,
                    q_lo,
                    q_sc,
                    do_hi,
                    do_lo,
                    do_sc,
                    lse,
                    delta,
                    dk_dst,
                    dv_dst,
                    stride_pad_bh,
                    S * D,
                    scale,
                    sm_scale_log2,
                    S,
                    Hq,
                    Hkv,
                    n_tiles,
                    G=G,
                    BM=bm,
                    BN=bn,
                    D=D,
                    WINDOW=window,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )

            if G == 1:
                dk, dv = dk_dst, dv_dst
            else:
                dk = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                dv = torch.empty((B, Hkv, S, D), device=dev, dtype=torch.float32)
                sd = S * D
                red_block = 1024
                _reduce_gqa_dkdv_kernel[(triton.cdiv(sd, red_block), total_kv, 2)](
                    dk_dst,
                    dv_dst,
                    dk,
                    dv,
                    sd,
                    G=G,
                    BLOCK=red_block,
                    num_warps=4,
                    num_stages=1,
                )

            dk_out = dk if need_dk else None
            dv_out = dv if need_dv else None

        dq_out: torch.Tensor | None = None
        if need_dq:
            dq = torch.empty((B, Hq, S, D), device=dev, dtype=torch.float32)
            bm, bn, num_warps, num_stages = _bwd_dq_config(D, B, Hq, S)
            num_m = triton.cdiv(S, bm)
            grid_dq = (total_q, num_m)

            if D == 256:
                _bwd_dq_kernel_4c[grid_dq](
                    q_hi,
                    q_lo,
                    q_sc,
                    do_hi,
                    do_lo,
                    do_sc,
                    k_hi,
                    k_lo,
                    k_sc,
                    v_hi,
                    v_lo,
                    v_sc,
                    lse,
                    delta,
                    dq,
                    stride_pad_bh,
                    S * D,
                    scale,
                    sm_scale_log2,
                    S,
                    Hq,
                    Hkv,
                    n_tiles,
                    num_m,
                    G=G,
                    BM=bm,
                    BN=bn,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            else:
                _bwd_dq_kernel_1h[grid_dq](
                    q_hi,
                    q_lo,
                    q_sc,
                    do_hi,
                    do_lo,
                    do_sc,
                    k_hi,
                    k_lo,
                    k_sc,
                    v_hi,
                    v_lo,
                    v_sc,
                    lse,
                    delta,
                    dq,
                    stride_pad_bh,
                    S * D,
                    scale,
                    sm_scale_log2,
                    S,
                    Hq,
                    Hkv,
                    n_tiles,
                    num_m,
                    G=G,
                    BM=bm,
                    BN=bn,
                    D=D,
                    WINDOW=window,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
            dq_out = dq

    return dq_out, dk_out, dv_out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class _Attn32Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        products: int = 3,
        window: int = 0,
        kept: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if products == 1:
            out, lse, k_hi, k_sc, v_hi, v_sc = _attn_fwd_p1(q, k, v, scale)
            ctx.save_for_backward(q, k, v, out, lse, k_hi, k_sc, v_hi, v_sc)
        else:
            out, lse = kept or _attn_fwd(q, k, v, scale, products=products, window=window)
            ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        ctx.products = products
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dq, need_dk, need_dv = ctx.needs_input_grad[:3]
        if not (need_dq or need_dk or need_dv):
            return None, None, None, None, None, None, None
        if ctx.products == 1:
            q, k, v, out, lse, k_hi, k_sc, v_hi, v_sc = ctx.saved_tensors
            dq, dk, dv = _attn_bwd(
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                ctx.scale,
                need_dq,
                need_dk,
                need_dv,
                products=1,
                k_hi=k_hi,
                k_sc=k_sc,
                v_hi=v_hi,
                v_sc=v_sc,
            )
        else:
            q, k, v, out, lse = ctx.saved_tensors
            dq, dk, dv = _attn_bwd(
                grad_out,
                q,
                k,
                v,
                out,
                lse,
                ctx.scale,
                need_dq,
                need_dk,
                need_dv,
                products=ctx.products,
                window=ctx.window,
            )
        return dq, dk, dv, None, None, None, None


#: The products a call through ``fused_products`` takes: 3 (precision "full", the default:
#: fp32-accurate) or 1 (precision "fast", opt-in). Set by ``set_precision``.
PRODUCTS = [3]


def set_precision(precision: str) -> None:
    """``PRODUCTS`` for the calls that follow: "full" (3) or "fast" (1)."""
    if precision not in ("full", "fast"):
        raise ValueError(f"precision must be 'full' or 'fast', not {precision!r}")
    PRODUCTS[0] = 3 if precision == "full" else 1


def supported(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return True if (q, k, v) can run on the fp32-accurate Tensor Core kernel."""
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
    ):
        return False
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return False
    if not (q.device == k.device == v.device):
        return False
    if not (
        q.dtype == torch.float32
        and k.dtype == torch.float32
        and v.dtype == torch.float32
    ):
        return False
    if not (q.ndim == 4 and k.ndim == 4 and v.ndim == 4):
        return False
    B, Hq, S, D = q.shape
    if k.shape[0] != B or v.shape[0] != B:
        return False
    Hkv = k.shape[1]
    if v.shape[1] != Hkv:
        return False
    if k.shape[2] != S or v.shape[2] != S:
        return False
    if k.shape[3] != D or v.shape[3] != D:
        return False
    if B < 1 or S < 1 or Hq < 1 or Hkv < 1:
        return False
    if Hq % Hkv != 0:
        return False
    if D not in (64, 128, 256):
        return False
    return True


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    products: int = 3,
    window: int | None = None,
    kept: tuple[torch.Tensor, torch.Tensor] | None = None,
    lse: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Causal GQA on Tensor Cores in fp32-accurate (products=3) or fast
    single-product (products=1) mode.

    Args:
        q: [B, Hq, S, D] fp32 CUDA tensor (any strides).
        k: [B, Hkv, S, D] fp32 CUDA tensor (any strides), Hq % Hkv == 0.
        v: [B, Hkv, S, D] fp32 CUDA tensor (any strides).
        scale: Attention logit scale (e.g. D ** -0.5).
        products: Number of fp16 Tensor Core dots per GEMM (3 = fp32-accurate
            default; 1 = single hi-only fp16 dot fast path).
        window: A sliding window: position i attends i - window < j <= i, and nothing sized
            S x S is held or visited. None, or one no row reaches, is the plain causal call.
            products=3 and D in {64, 128} only.
        kept: ``out`` and the [B, Hq, S] log-sum-exps of an earlier call on these inputs
            (products=3), used instead of the forward kernel.
        lse: A list that gets a call without gradients' log-sum-exps.

    Returns:
        out: Contiguous [B, S, Hq, D] fp32 tensor.
    """
    if products not in (1, 3):
        raise ValueError(f"attn32 products must be 1 or 3, got {products}")
    assert supported(q, k, v), (
        f"attn32 unsupported inputs: q={tuple(q.shape)} {q.dtype} {q.device}, "
        f"k={tuple(k.shape)} {k.dtype} {k.device}, v={tuple(v.shape)} {v.dtype} {v.device}"
    )
    w = 0
    if window is not None and window < q.shape[2]:
        if window < 1 or products != 3 or q.shape[3] not in (64, 128):
            raise ValueError(f"attn32 takes no window of {window} at products={products}, "
                             f"head_dim {q.shape[3]}")
        w = int(window)
    s = float(scale)
    if not torch.is_grad_enabled() or not (
        q.requires_grad or k.requires_grad or v.requires_grad
    ):
        out, found = _attn_fwd(q, k, v, s, products=products, window=w)
        if lse is not None:
            lse.append(found)
        return out
    return _Attn32Fn.apply(q, k, v, s, products, w, kept)
