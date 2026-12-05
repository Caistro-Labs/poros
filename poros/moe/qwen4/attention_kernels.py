"""Dual-regime Qwen Sparse Attention (QSA) kernels for Qwen4 MoE (CUDA only; lazy import).

Qwen4's 10 QSA layers use GQA (16 Q heads, 2 KV heads, ``head_dim=256``) with an indexer
(``indexer_budget=2048``, ``indexer_compress_ratio=4``). Naive transformers materializes a dense
``[B, 1, S, S]`` selection mask even when ``S <= 2048``, breaking FlashAttention.

Two regimes keep memory O(S) and maximize throughput:
- **Regime A (``S <= indexer_budget = 2048``, unpadded):** mathematically identical to causal
  attention (all complete 4-token groups + tail up to query ``i`` are selected). Dispatches
  directly to PyTorch's deterministic FlashAttention / memory-efficient SDPA with native GQA
  (``head_dim=256``), bypassing the indexer and ``[B, 1, S, S]`` mask completely.
- **Regime B (``S > indexer_budget``: 4K, 8K, 16K+):** deterministic Triton block-sparse
  FlashAttention over the ``<= 2048`` selected tokens per query (``O(S * 2048)`` compute and
  ``O(S)`` memory, never allocating ``[B, 1, S, S]``).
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

__all__ = ["attend_regime_a", "attend_regime_b"]


def attend_regime_a(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                    scaling: float) -> torch.Tensor:
    """Regime A (``S <= indexer_budget``, unpadded): deterministic Flash/Efficient causal GQA.

    ``query``: ``[B, Hq, S, D]``, ``key/value``: ``[B, Hkv, S, D]``. Returns ``[B, S, Hq, D]``.
    """
    from torch.nn.attention import SDPBackend, sdpa_kernel

    enable_gqa = query.shape[1] != key.shape[1]
    # Try FlashAttention first (fastest, deterministic under torch.use_deterministic_algorithms),
    # falling back cleanly to EFFICIENT_ATTENTION if head_dim/card doesn't support Flash.
    if query.dtype in (torch.bfloat16, torch.float16):
        try:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = F.scaled_dot_product_attention(
                    query, key, value, is_causal=True, scale=scaling, enable_gqa=enable_gqa
                )
            return out.transpose(1, 2).contiguous()
        except RuntimeError:
            pass
    if enable_gqa:
        rep = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(rep, dim=1)
        value = value.repeat_interleave(rep, dim=1)
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling)
    return out.transpose(1, 2).contiguous()


if triton is not None:

    @triton.jit
    def _qsa_sparse_fwd_3d(q_ptr, k_ptr, v_ptr, idx_ptr, o_ptr, lse_ptr, stride_qb, stride_qh,
                           stride_qs, stride_kb, stride_kh, stride_ks, stride_ib, stride_is, n_rep,
                           K_SEL, S_KV, scale, D: tl.constexpr, BLOCK_K: tl.constexpr):
        """3D grid: (query_pos, q_head, batch). Exact O(K_SEL * D) online softmax per query."""
        q_pos = tl.program_id(0).to(tl.int64)
        qh = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        kvh = qh // n_rep

        d_offs = tl.arange(0, D)
        q_base = q_ptr + b * stride_qb + qh * stride_qh + q_pos * stride_qs
        q_vec = tl.load(q_base + d_offs).to(tl.float32) * scale  # [D]

        k_head = k_ptr + b * stride_kb + kvh * stride_kh
        v_head = v_ptr + b * stride_kb + kvh * stride_kh
        i_row = idx_ptr + b * stride_ib + q_pos * stride_is

        m = tl.full((), float("-inf"), tl.float32)
        l_sum = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((D,), dtype=tl.float32)

        for k0 in range(0, K_SEL, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            in_b = k_offs < K_SEL
            raw_idx = tl.load(i_row + k_offs, mask=in_b, other=-1).to(tl.int64)
            valid = in_b & (raw_idx >= 0) & (raw_idx < S_KV)
            safe_idx = tl.where(valid, raw_idx, 0)

            # Load K [BLOCK_K, D]
            k_mat = tl.load(
                k_head + safe_idx[:, None] * stride_ks + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_mat * q_vec[None, :], axis=1)  # [BLOCK_K]
            scores = tl.where(valid, scores, float("-inf"))

            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m, m_blk)
            alpha = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
            p = tl.where(valid, tl.exp(scores - m_new), 0.0)
            l_sum = l_sum * alpha + tl.sum(p, axis=0)

            v_mat = tl.load(
                v_head + safe_idx[:, None] * stride_ks + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v_mat, axis=0)
            m = m_new

        inv_l = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
        out_vec = acc * inv_l
        lse = tl.where(l_sum > 0.0, m + tl.log(l_sum), float("-inf"))
        o_base = o_ptr + b * stride_qb + qh * stride_qh + q_pos * stride_qs
        tl.store(o_base + d_offs, out_vec.to(o_ptr.dtype.element_ty))
        tl.store(lse_ptr + (b * tl.num_programs(1) + qh) * tl.num_programs(0) + q_pos, lse)

    @triton.jit
    def _qsa_sparse_bwd_dq_3d(q_ptr, k_ptr, v_ptr, o_ptr, do_ptr, lse_ptr, idx_ptr, dq_ptr,
                              stride_qb, stride_qh, stride_qs, stride_kb, stride_kh, stride_ks,
                              stride_ib, stride_is, n_rep, K_SEL, S_KV, scale, D: tl.constexpr,
                              BLOCK_K: tl.constexpr):
        """Atomic-free dQ kernel: one program per (query_pos, q_head, batch)."""
        q_pos = tl.program_id(0).to(tl.int64)
        qh = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        kvh = qh // n_rep

        d_offs = tl.arange(0, D)
        q_off = b * stride_qb + qh * stride_qh + q_pos * stride_qs
        q_vec = tl.load(q_ptr + q_off + d_offs).to(tl.float32) * scale
        o_vec = tl.load(o_ptr + q_off + d_offs).to(tl.float32)
        do_vec = tl.load(do_ptr + q_off + d_offs).to(tl.float32)
        delta = tl.sum(o_vec * do_vec, axis=0)
        lse = tl.load(lse_ptr + (b * tl.num_programs(1) + qh) * tl.num_programs(0) + q_pos)

        k_head = k_ptr + b * stride_kb + kvh * stride_kh
        v_head = v_ptr + b * stride_kb + kvh * stride_kh
        i_row = idx_ptr + b * stride_ib + q_pos * stride_is

        dq_acc = tl.zeros((D,), dtype=tl.float32)
        for k0 in range(0, K_SEL, BLOCK_K):
            k_offs = k0 + tl.arange(0, BLOCK_K)
            in_b = k_offs < K_SEL
            raw_idx = tl.load(i_row + k_offs, mask=in_b, other=-1).to(tl.int64)
            valid = in_b & (raw_idx >= 0) & (raw_idx < S_KV)
            safe_idx = tl.where(valid, raw_idx, 0)

            k_mat = tl.load(
                k_head + safe_idx[:, None] * stride_ks + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            v_mat = tl.load(
                v_head + safe_idx[:, None] * stride_ks + d_offs[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k_mat * q_vec[None, :], axis=1)
            p = tl.where(valid, tl.exp(scores - lse), 0.0)
            dp = tl.sum(v_mat * do_vec[None, :], axis=1)
            ds = p * (dp - delta) * scale
            dq_acc += tl.sum(ds[:, None] * k_mat, axis=0)

        tl.store(dq_ptr + q_off + d_offs, dq_acc.to(dq_ptr.dtype.element_ty))

    @triton.jit
    def _qsa_sparse_bwd_dkv_csr(q_ptr, k_ptr, v_ptr, o_ptr, do_ptr, lse_ptr, csr_off_ptr, csr_q_ptr,
                                dk_ptr, dv_ptr, stride_qb, stride_qh, stride_qs, stride_kb,
                                stride_kh, stride_ks, S_Q, S_KV, n_rep, scale, D: tl.constexpr,
                                BLOCK_Q: tl.constexpr):
        """Atomic-free deterministic dK/dV via CSR transpose of topk_indices: one program per
        (kv_pos, kv_head, batch), iterating in ascending query order over its GQA group."""
        kv_pos = tl.program_id(0).to(tl.int64)
        kvh = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        d_offs = tl.arange(0, D)
        kv_off = b * stride_kb + kvh * stride_kh + kv_pos * stride_ks
        k_vec = tl.load(k_ptr + kv_off + d_offs).to(tl.float32)
        v_vec = tl.load(v_ptr + kv_off + d_offs).to(tl.float32)

        row_id = b * S_KV + kv_pos
        start = tl.load(csr_off_ptr + row_id).to(tl.int64)
        end = tl.load(csr_off_ptr + row_id + 1).to(tl.int64)

        dk_acc = tl.zeros((D,), dtype=tl.float32)
        dv_acc = tl.zeros((D,), dtype=tl.float32)

        n_q_heads = tl.num_programs(1) * n_rep
        for r in range(0, n_rep):
            qh = kvh * n_rep + r
            q_head = q_ptr + b * stride_qb + qh * stride_qh
            o_head = o_ptr + b * stride_qb + qh * stride_qh
            do_head = do_ptr + b * stride_qb + qh * stride_qh
            lse_head = lse_ptr + (b * n_q_heads + qh) * S_Q

            pos = start
            while pos < end:
                offs = pos + tl.arange(0, BLOCK_Q)
                mask = offs < end
                q_pos = tl.load(csr_q_ptr + offs, mask=mask, other=0).to(tl.int64)
                q_mat = tl.load(
                    q_head + q_pos[:, None] * stride_qs + d_offs[None, :],
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                o_mat = tl.load(
                    o_head + q_pos[:, None] * stride_qs + d_offs[None, :],
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                do_mat = tl.load(
                    do_head + q_pos[:, None] * stride_qs + d_offs[None, :],
                    mask=mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                lse_v = tl.load(lse_head + q_pos, mask=mask, other=0.0)
                delta = tl.sum(o_mat * do_mat, axis=1)
                scores = tl.sum(q_mat * k_vec[None, :], axis=1) * scale
                p = tl.where(mask, tl.exp(scores - lse_v), 0.0)
                dp = tl.sum(do_mat * v_vec[None, :], axis=1)
                ds = p * (dp - delta) * scale
                dv_acc += tl.sum(p[:, None] * do_mat, axis=0)
                dk_acc += tl.sum(ds[:, None] * q_mat, axis=0)
                pos += BLOCK_Q

        tl.store(dk_ptr + kv_off + d_offs, dk_acc.to(dk_ptr.dtype.element_ty))
        tl.store(dv_ptr + kv_off + d_offs, dv_acc.to(dv_ptr.dtype.element_ty))


def _dedupe_topk(topk_indices: torch.Tensor, s_kv: int) -> torch.Tensor:
    """Sort & deduplicate valid key indices per query so duplicates never double-weight softmax."""
    valid = (topk_indices >= 0) & (topk_indices < s_kv)
    sentinel = s_kv
    clean = torch.where(valid, topk_indices.to(torch.int32), sentinel)
    sorted_idx, _ = clean.sort(dim=-1, stable=True)
    is_dup = torch.zeros_like(sorted_idx, dtype=torch.bool)
    is_dup[..., 1:] = sorted_idx[..., 1:] == sorted_idx[..., :-1]
    keep = (sorted_idx < sentinel) & (~is_dup)
    return torch.where(keep, sorted_idx, -1)


def _build_kv_csr(dedup_idx: torch.Tensor, s_kv: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic CSR index (per batch*kv_pos -> sorted query positions) on GPU."""
    B, S_q, K_sel = dedup_idx.shape
    dev = dedup_idx.device
    valid = (dedup_idx >= 0) & (dedup_idx < s_kv)
    b_ids = torch.arange(B, device=dev, dtype=torch.int64)[:, None, None].expand(B, S_q, K_sel)
    q_ids = torch.arange(S_q, device=dev, dtype=torch.int32)[None, :, None].expand(B, S_q, K_sel)
    kv_ids = dedup_idx.to(torch.int64)
    m = valid.reshape(-1)
    flat_row = (b_ids * s_kv + kv_ids).reshape(-1)[m]
    flat_q = q_ids.reshape(-1)[m]
    # Stable sort by (batch * s_kv + kv_pos); original order already has ascending q_pos!
    order = flat_row.argsort(stable=True)
    sorted_row = flat_row[order]
    sorted_q = flat_q[order].contiguous()
    counts = torch.bincount(sorted_row, minlength=B * s_kv)
    offsets = torch.zeros(B * s_kv + 1, dtype=torch.int64, device=dev)
    offsets[1:] = counts.cumsum(0)
    return offsets, sorted_q


def _strides(q: torch.Tensor, k: torch.Tensor) -> tuple[int, ...]:
    """The kernels' (batch, head, position) strides of q (also o, dO) and of k (also v)."""
    return (*q.stride()[:3], *k.stride()[:3])


class _QSASparseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, topk_indices: torch.Tensor,
                scaling: float):
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        B, Hq, S_q, D = q_c.shape
        Hkv, S_kv = k_c.shape[1], k_c.shape[2]
        n_rep = Hq // Hkv
        dedup = _dedupe_topk(topk_indices, S_kv).contiguous()
        K_sel = dedup.shape[-1]

        out = torch.empty_like(q_c)
        lse = torch.empty((B, Hq, S_q), dtype=torch.float32, device=q_c.device)
        block_k = 32 if D >= 256 else 64
        _qsa_sparse_fwd_3d[(S_q, Hq, B)](q_c, k_c, v_c, dedup, out, lse, *_strides(q_c, k_c),
                                         *dedup.stride()[:2], n_rep, K_sel, S_kv, scaling, D=D,
                                         BLOCK_K=block_k, num_warps=4)
        ctx.save_for_backward(q_c, k_c, v_c, out, lse, dedup)
        ctx.scaling = scaling
        ctx.n_rep = n_rep
        ctx.block_k = block_k
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q_c, k_c, v_c, out, lse, dedup = ctx.saved_tensors
        B, Hq, S_q, D = q_c.shape
        Hkv, S_kv = k_c.shape[1], k_c.shape[2]
        K_sel = dedup.shape[-1]
        do_c = dout.contiguous()

        dq = torch.empty_like(q_c)
        _qsa_sparse_bwd_dq_3d[(S_q, Hq, B)](q_c, k_c, v_c, out, do_c, lse, dedup, dq,
                                            *_strides(q_c, k_c), *dedup.stride()[:2], ctx.n_rep,
                                            K_sel, S_kv, ctx.scaling, D=D, BLOCK_K=ctx.block_k,
                                            num_warps=4)

        csr_off, csr_q = _build_kv_csr(dedup, S_kv)
        dk = torch.empty_like(k_c)
        dv = torch.empty_like(v_c)
        block_q = 16 if D >= 256 else 32
        _qsa_sparse_bwd_dkv_csr[(S_kv, Hkv, B)](q_c, k_c, v_c, out, do_c, lse, csr_off, csr_q, dk,
                                                dv, *_strides(q_c, k_c), S_q, S_kv, ctx.n_rep,
                                                ctx.scaling, D=D, BLOCK_Q=block_q, num_warps=4)
        return dq, dk, dv, None, None


def attend_regime_b(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *,
                    topk_indices: torch.Tensor, scaling: float) -> torch.Tensor:
    """Regime B (``S > indexer_budget``): O(S * K_sel) atomic-free Triton block-sparse attention."""
    D = query.shape[-1]
    if triton is None or not query.is_cuda or (D & (D - 1)) != 0 or D > 256:
        raise ImportError("QSA Regime B Triton kernel unsupported for this shape/device")
    out = _QSASparseFn.apply(query, key, value, topk_indices, scaling)
    return out.transpose(1, 2).contiguous()
