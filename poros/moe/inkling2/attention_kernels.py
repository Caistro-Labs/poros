"""Fused tiled attention for looped mixture-of-experts layers.

Computes causal (global or sliding-window) grouped-query attention with a
per-query relative-position bias table and a per-query probability sink in
O(T) memory beyond inputs and outputs:

  score[i, j] = scaling * dot(q[i], k[j]) + bias[i, j]
  bias[i, j]  = bias_logits[i, i - j]   if 0 <= i - j < extent else 0
  allowed(i, j) = (j <= i) and (window is None or i - j < window)
                  and (pad_mask is None or pad_mask[j] != 0)
  p[i, 0..T-1], p_sink[i] = softmax([score[i, 0..T-1], sink[i]])
  out[i] = sum_{j allowed} p[i, j] * v[j]

All internal accumulations run in fp32 (or fp64 in the reference path when
inputs are fp64). For bf16 inputs, the GPU kernels use bf16 matrix-multiply
units with fp32 accumulation (with round-to-nearest-even when downcasting
probabilities and score gradients); fp32 inputs use IEEE fp32 matmuls.
Backward avoids atomics by assigning one program per query tile for dQ/dBias
and one program per key tile (looping over grouped query heads and query tiles
in a fixed order) for dK/dV. Gradient buffers match dense input strides so
transposed views incur no layout-conversion copy.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None


logger = logging.getLogger(__name__)

TORCH_BLOCK_M = 256
TORCH_BLOCK_N = 256
_MAX_BLOCK_D = 256
_MAX_WINDOW_I32 = 1 << 30

# Keyed by (str(normalized_device), dtype, actual_head_dim).
_PROBE_CACHE: dict[tuple[str, torch.dtype, int], dict[str, Any]] = {}
_DUMMY_U8: dict[torch.device, torch.Tensor] = {}


def _norm_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype)
    return name[6:] if name.startswith("torch.") else name


def _is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is an out-of-memory error (including compiler/launcher RuntimeError)."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda_error_out_of_memory" in msg
    return False


def _block_d(head_dim: int) -> int:
    # Matrix-multiply tiles require dimensions of at least 16 and a power of two.
    if head_dim <= 16:
        return 16
    return 1 << (head_dim - 1).bit_length()


def _is_dense_non_overlapping(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Whether (shape, strides) is a compact, non-overlapping permutation of numel elements."""
    if 0 in shape:
        return False
    dims = [(st, sz) for sz, st in zip(shape, strides) if sz > 1]
    dims.sort(key=lambda pair: pair[0])
    expected = 1
    for st, sz in dims:
        if st != expected:
            return False
        expected *= sz
    return True


def _empty_like_layout(t: torch.Tensor) -> torch.Tensor:
    """Allocate an uninitialized tensor matching ``t``'s strides when dense and non-overlapping."""
    if _is_dense_non_overlapping(tuple(t.shape), tuple(t.stride())):
        return torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device)
    return torch.empty(t.shape, dtype=t.dtype, device=t.device)


def _zeros_like_layout(t: torch.Tensor) -> torch.Tensor:
    out = _empty_like_layout(t)
    out.zero_()
    return out


def _cast_like_layout(src: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
    if src.dtype == template.dtype and tuple(src.stride()) == tuple(template.stride()):
        return src
    dst = _empty_like_layout(template)
    dst.copy_(src)
    return dst


def _fwd_config(block_d: int, use_bf16_tc: bool) -> tuple[int, int, int, int]:
    """Return (block_m, block_n, num_warps, num_stages) for the forward kernel."""
    if use_bf16_tc:
        if block_d <= 128:
            return 64, 64, 4, 2
        return 32, 32, 4, 2
    if block_d <= 64:
        return 32, 32, 4, 2
    if block_d <= 128:
        # fp32 tiles double shared-memory footprint; keep stages at 1 to fit in 99 KiB.
        return 32, 32, 4, 1
    return 16, 16, 4, 1


def _bwd_dq_config(block_d: int, use_bf16_tc: bool) -> tuple[int, int, int, int]:
    """Return (block_m, block_n, num_warps, num_stages) for the dQ/dBias kernel."""
    if use_bf16_tc:
        if block_d <= 64:
            return 64, 64, 4, 2
        if block_d <= 128:
            return 64, 64, 8, 2
        return 32, 32, 8, 1
    if block_d <= 64:
        return 32, 32, 4, 2
    if block_d <= 128:
        return 32, 32, 8, 1
    return 16, 16, 8, 1


def _bwd_dkv_config(block_d: int, use_bf16_tc: bool) -> tuple[int, int, int, int]:
    """Return (block_m, block_n, num_warps, num_stages) for the dK/dV kernel."""
    if use_bf16_tc:
        if block_d <= 64:
            return 64, 64, 4, 2
        if block_d <= 128:
            # 32 x 64 keeps 2x Q/dO reuse across keys while keeping shared memory well below 99 KiB
            # even with transposed P/dS scratch buffers.
            return 32, 64, 8, 2
        return 32, 32, 8, 1
    if block_d <= 64:
        return 32, 32, 4, 2
    if block_d <= 128:
        return 32, 32, 8, 1
    return 16, 16, 8, 1


def _dummy_u8(device: torch.device) -> torch.Tensor:
    dev = _norm_device(device)
    buf = _DUMMY_U8.get(dev)
    if buf is None:
        buf = torch.zeros(1, dtype=torch.uint8, device=dev)
        _DUMMY_U8[dev] = buf
    return buf


def _prepare_pad_u8(
    pad_mask: torch.Tensor | None, device: torch.device
) -> tuple[torch.Tensor, int, int]:
    if pad_mask is None:
        return _dummy_u8(device), 0, 1
    if pad_mask.dtype == torch.bool:
        if pad_mask.stride(-1) != 1:
            pad_mask = pad_mask.contiguous()
        u8 = pad_mask.view(torch.uint8)
    elif pad_mask.dtype == torch.uint8:
        u8 = pad_mask if pad_mask.stride(-1) == 1 else pad_mask.contiguous()
    else:
        u8 = pad_mask.ne(0).view(torch.uint8)
    return u8, u8.stride(0), u8.stride(1)


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    window: int | None,
    pad_mask: torch.Tensor | None,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"q, k, v must be 4D [batch, heads, seq, dim], got {q.ndim}D, {k.ndim}D, {v.ndim}D"
        )
    batch, heads, seq, dim = q.shape
    if k.shape != v.shape:
        raise ValueError(f"k and v shapes must match, got {tuple(k.shape)} vs {tuple(v.shape)}")
    kv_heads = k.shape[1]
    if k.shape[0] != batch or k.shape[2] != seq or k.shape[3] != dim:
        raise ValueError(f"k/v shape {tuple(k.shape)} incompatible with q shape {tuple(q.shape)}")
    if kv_heads <= 0 or heads % kv_heads != 0:
        raise ValueError(f"heads ({heads}) must be a positive multiple of kv_heads ({kv_heads})")
    if bias_logits.ndim != 4 or tuple(bias_logits.shape[:3]) != (batch, heads, seq):
        raise ValueError(
            f"bias_logits must be [{batch}, {heads}, {seq}, extent], got {tuple(bias_logits.shape)}"
        )
    if sinks.ndim != 4 or tuple(sinks.shape) != (batch, heads, seq, 1):
        raise ValueError(
            f"sinks must be [{batch}, {heads}, {seq}, 1], got {tuple(sinks.shape)}"
        )
    if window is not None:
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise ValueError(f"window must be None or a positive int, got {window!r}")
    if pad_mask is not None:
        if pad_mask.ndim != 2 or tuple(pad_mask.shape) != (batch, seq):
            raise ValueError(
                f"pad_mask must be [{batch}, {seq}], got {tuple(pad_mask.shape)}"
            )
    dev = q.device
    for name, tensor in (
        ("k", k),
        ("v", v),
        ("bias_logits", bias_logits),
        ("sinks", sinks),
    ):
        if tensor.device != dev:
            raise ValueError(f"{name} is on {tensor.device}, expected {dev}")
    if pad_mask is not None and pad_mask.device != dev:
        raise ValueError(f"pad_mask is on {pad_mask.device}, expected {dev}")
    return batch, heads, kv_heads, seq, dim, bias_logits.shape[3]


def _repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    batch, heads, seq, dim = x.shape
    return (
        x[:, :, None]
        .expand(batch, heads, n_rep, seq, dim)
        .reshape(batch, heads * n_rep, seq, dim)
    )


def eager_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dense reference matching the original attention path (materializes T x T masks and gather).

    Uses fp32 softmax for bf16/fp16/fp32 (rounding probabilities back to q.dtype before matmul
    with v), and keeps fp64 softmax when inputs are fp64 so high-precision tests can check
    algebraic equivalence without precision loss.
    """
    batch, heads, kv_heads, seq, _dim, extent = _validate_inputs(
        q, k, v, bias_logits, sinks, window, pad_mask
    )
    device, dtype = q.device, q.dtype
    group = heads // kv_heads
    k_rep = _repeat_kv(k, group)
    v_rep = _repeat_kv(v, group)

    pos = torch.arange(seq, device=device)
    distance = pos[:, None] - pos[None, :]
    allowed = distance >= 0
    if window is not None:
        allowed = allowed & (distance < window)
    ok = allowed[None, None].expand(batch, 1, seq, seq)
    if pad_mask is not None:
        ok = ok & pad_mask[:, None, None, :].bool()
    mask = torch.zeros(ok.shape, dtype=dtype, device=device).masked_fill(
        ~ok, torch.finfo(dtype).min
    )

    if extent > 0:
        index = distance.clamp(0, extent - 1).expand(batch, heads, seq, seq)
        bias = bias_logits.gather(-1, index)
        bias = bias.masked_fill((distance < 0) | (distance >= extent), 0.0)
    else:
        bias = torch.zeros((batch, heads, seq, seq), dtype=dtype, device=device)

    scores = torch.matmul(q, k_rep.transpose(2, 3)) * scaling
    scores = scores + bias
    scores = scores + mask.to(scores.dtype)
    soft_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    probs = F.softmax(torch.cat([scores, sinks], dim=-1).to(soft_dtype), dim=-1)[..., :-1].to(
        dtype
    )
    return torch.matmul(probs, v_rep)


def reset_probe_cache() -> None:
    """Clear cached per-card probe records."""
    _PROBE_CACHE.clear()


class AttentionKernelError(RuntimeError):
    """A kernel call failed in a run whose card check passed. Nothing switches to the torch
    tiling in the middle of a run: the error stops the update (``attend``)."""


# A kernel call failed after the card's check passed.
KERNEL_FAILED = ("The fused attention GPU kernel failed during {phase} on {device} ({dtype}, head "
                 "size {head_dim}): {error}. This update stopped without switching to the torch "
                 "tiling; restart with POROS_INKLING_ATTENTION=eager to use eager attention.")


# ---------------------------------------------------------------------------
# Pure-tensor tiled oracle and fallback (O(T) memory, deterministic)
# ---------------------------------------------------------------------------


def _torch_tiled_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_mask: torch.Tensor | None,
    block_m: int,
    block_n: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, kv_heads, seq, dim, extent = _validate_inputs(
        q, k, v, bias_logits, sinks, window, pad_mask
    )
    device = q.device
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    group = heads // kv_heads

    out = torch.empty((batch, heads, seq, dim), dtype=q.dtype, device=device)
    m_out = torch.empty((batch, heads, seq), dtype=acc_dtype, device=device)
    l_out = torch.empty((batch, heads, seq), dtype=acc_dtype, device=device)
    if batch == 0 or seq == 0:
        return out, m_out, l_out

    pad_bool = pad_mask.bool() if pad_mask is not None else None
    scale = float(scaling)

    for m_start in range(0, seq, block_m):
        m_end = min(m_start + block_m, seq)
        bm = m_end - m_start
        q_m = q[:, :, m_start:m_end, :].to(acc_dtype).reshape(batch, kv_heads, group, bm, dim)
        # Seed the online softmax state with the sink (zero value vector, strictly positive mass).
        m_i = sinks[:, :, m_start:m_end, 0].to(acc_dtype)
        l_i = torch.ones((batch, heads, bm), dtype=acc_dtype, device=device)
        acc = torch.zeros((batch, kv_heads, group, bm, dim), dtype=acc_dtype, device=device)

        i_idx = torch.arange(m_start, m_end, device=device)
        n_lo = max(0, m_start - window + 1) if window is not None else 0
        n_hi = m_end

        for n_start in range(n_lo, n_hi, block_n):
            n_end = min(n_start + block_n, n_hi)
            bn = n_end - n_start
            j_idx = torch.arange(n_start, n_end, device=device)

            k_n = k[:, :, n_start:n_end, :].to(acc_dtype).reshape(batch, kv_heads, 1, bn, dim)
            s = (torch.matmul(q_m, k_n.transpose(-2, -1)) * scale).reshape(batch, heads, bm, bn)

            r = i_idx[:, None] - j_idx[None, :]
            valid = r >= 0
            if window is not None:
                valid = valid & (r < window)
            valid_4d = valid[None, None, :, :]
            if pad_bool is not None:
                valid_4d = valid_4d & pad_bool[:, None, None, n_start:n_end]

            if extent > 0:
                mask_bias = valid_4d & (r[None, None, :, :] < extent)
                r_clamped = r.clamp(0, extent - 1).expand(batch, heads, bm, bn)
                bias_tile = (
                    bias_logits[:, :, m_start:m_end, :].gather(-1, r_clamped).to(acc_dtype)
                )
                bias_tile = bias_tile.masked_fill(~mask_bias, 0.0)
                s = s + bias_tile

            s_masked = s.masked_fill(~valid_4d, float("-inf"))
            m_blk = s_masked.amax(dim=-1)
            m_new = torch.maximum(m_i, m_blk)
            alpha = torch.exp(m_i - m_new)
            zeros = torch.zeros_like(s)
            p = torch.where(
                valid_4d,
                torch.exp(torch.where(valid_4d, s - m_new.unsqueeze(-1), zeros)),
                zeros,
            )

            v_n = v[:, :, n_start:n_end, :].to(acc_dtype).reshape(batch, kv_heads, 1, bn, dim)
            acc = acc * alpha.reshape(batch, kv_heads, group, bm, 1) + torch.matmul(
                p.reshape(batch, kv_heads, group, bm, bn), v_n
            )
            l_i = l_i * alpha + p.sum(dim=-1)
            m_i = m_new

        out[:, :, m_start:m_end, :] = (
            acc.reshape(batch, heads, bm, dim) / l_i.unsqueeze(-1)
        ).to(q.dtype)
        m_out[:, :, m_start:m_end] = m_i
        l_out[:, :, m_start:m_end] = l_i

    return out, m_out, l_out


def _torch_tiled_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    m: torch.Tensor,
    l: torch.Tensor,  # noqa: E741
    grad_out: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_mask: torch.Tensor | None,
    needs_grad: tuple[bool, bool, bool, bool, bool],
    block_m: int,
    block_n: int,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    batch, heads, seq, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    extent = bias_logits.shape[3]
    device = q.device
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    needs_q, needs_k, needs_v, needs_bias, needs_sink = needs_grad

    if batch == 0 or seq == 0:
        return (
            _zeros_like_layout(q) if needs_q else None,
            _zeros_like_layout(k) if needs_k else None,
            _zeros_like_layout(v) if needs_v else None,
            _zeros_like_layout(bias_logits) if needs_bias else None,
            _zeros_like_layout(sinks) if needs_sink else None,
        )

    # Because the sink carries a zero value vector, sum_c p_c dp_c reduces to dot(do, o).
    delta = (grad_out.to(acc_dtype) * out.to(acc_dtype)).sum(dim=-1)
    if needs_sink:
        p_sink = torch.exp(sinks.squeeze(-1).to(acc_dtype) - m) / l
        dsink = _cast_like_layout((-p_sink * delta).unsqueeze(-1), sinks)
    else:
        dsink = None

    if not (needs_q or needs_k or needs_v or needs_bias):
        return None, None, None, None, dsink

    dq = torch.zeros((batch, heads, seq, dim), dtype=acc_dtype, device=device) if needs_q else None
    dk = (
        torch.zeros((batch, kv_heads, seq, dim), dtype=acc_dtype, device=device)
        if needs_k
        else None
    )
    dv = (
        torch.zeros((batch, kv_heads, seq, dim), dtype=acc_dtype, device=device)
        if needs_v
        else None
    )
    dbias = _zeros_like_layout(bias_logits) if needs_bias else None

    pad_bool = pad_mask.bool() if pad_mask is not None else None
    scale = float(scaling)

    for m_start in range(0, seq, block_m):
        m_end = min(m_start + block_m, seq)
        bm = m_end - m_start
        q_m = q[:, :, m_start:m_end, :].to(acc_dtype).reshape(batch, kv_heads, group, bm, dim)
        do_m = (
            grad_out[:, :, m_start:m_end, :]
            .to(acc_dtype)
            .reshape(batch, kv_heads, group, bm, dim)
        )
        m_i = m[:, :, m_start:m_end].unsqueeze(-1)
        l_i = l[:, :, m_start:m_end].unsqueeze(-1)
        delta_i = delta[:, :, m_start:m_end].unsqueeze(-1)
        dq_m = (
            torch.zeros((batch, kv_heads, group, bm, dim), dtype=acc_dtype, device=device)
            if needs_q
            else None
        )

        i_idx = torch.arange(m_start, m_end, device=device)
        n_lo = max(0, m_start - window + 1) if window is not None else 0
        n_hi = m_end

        for n_start in range(n_lo, n_hi, block_n):
            n_end = min(n_start + block_n, n_hi)
            bn = n_end - n_start
            j_idx = torch.arange(n_start, n_end, device=device)

            k_n = k[:, :, n_start:n_end, :].to(acc_dtype).reshape(batch, kv_heads, 1, bn, dim)
            v_n = v[:, :, n_start:n_end, :].to(acc_dtype).reshape(batch, kv_heads, 1, bn, dim)
            s = (torch.matmul(q_m, k_n.transpose(-2, -1)) * scale).reshape(batch, heads, bm, bn)

            r = i_idx[:, None] - j_idx[None, :]
            valid = r >= 0
            if window is not None:
                valid = valid & (r < window)
            valid_4d = valid[None, None, :, :]
            if pad_bool is not None:
                valid_4d = valid_4d & pad_bool[:, None, None, n_start:n_end]

            if extent > 0:
                mask_bias = valid_4d & (r[None, None, :, :] < extent)
                r_clamped = r.clamp(0, extent - 1).expand(batch, heads, bm, bn)
                bias_tile = (
                    bias_logits[:, :, m_start:m_end, :].gather(-1, r_clamped).to(acc_dtype)
                )
                bias_tile = bias_tile.masked_fill(~mask_bias, 0.0)
                s = s + bias_tile

            zeros = torch.zeros_like(s)
            p = torch.where(
                valid_4d,
                torch.exp(torch.where(valid_4d, s - m_i, zeros)) / l_i,
                zeros,
            )
            p_g = p.reshape(batch, kv_heads, group, bm, bn)

            if needs_v:
                dv[:, :, n_start:n_end, :] += torch.matmul(p_g.transpose(-2, -1), do_m).sum(dim=2)

            if needs_q or needs_k or needs_bias:
                dp = torch.matmul(do_m, v_n.transpose(-2, -1)).reshape(batch, heads, bm, bn)
                ds = torch.where(valid_4d, p * (dp - delta_i), zeros)
                ds_g = ds.reshape(batch, kv_heads, group, bm, bn)

                if needs_q:
                    dq_m += torch.matmul(ds_g, k_n)

                if needs_k:
                    dk[:, :, n_start:n_end, :] += torch.matmul(
                        ds_g.transpose(-2, -1), q_m
                    ).sum(dim=2)

                if needs_bias and extent > 0:
                    # Flip and skew maps (row p, col q) to (row p, distance r = i - j)
                    # deterministically with no scatter or host-device sync.
                    mask_bias = valid_4d & (r[None, None, :, :] < extent)
                    ds_b = ds.masked_fill(~mask_bias, 0.0)
                    w_span = bm + bn - 1
                    r0 = m_start - n_start - (bn - 1)
                    lo = max(0, r0)
                    hi = min(extent, r0 + w_span)
                    if lo < hi:
                        padded = F.pad(ds_b.flip(-1), (0, bm))
                        skewed = padded.reshape(batch, heads, bm * (bn + bm))[
                            :, :, : bm * w_span
                        ].reshape(batch, heads, bm, w_span)
                        dbias[:, :, m_start:m_end, lo:hi].add_(
                            skewed[:, :, :, (lo - r0) : (hi - r0)].to(bias_logits.dtype)
                        )

        if needs_q:
            dq[:, :, m_start:m_end, :] = (dq_m * scale).reshape(batch, heads, bm, dim)

    if needs_k:
        dk.mul_(scale)

    return (
        _cast_like_layout(dq, q) if dq is not None else None,
        _cast_like_layout(dk, k) if dk is not None else None,
        _cast_like_layout(dv, v) if dv is not None else None,
        dbias,
        dsink,
    )


class _TorchTiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bias_logits: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        window: int | None,
        pad_mask: torch.Tensor | None,
        block_m: int,
        block_n: int,
    ) -> torch.Tensor:
        out, m, l = _torch_tiled_forward(  # noqa: E741
            q, k, v, bias_logits, sinks, scaling, window, pad_mask, block_m, block_n
        )
        ctx.save_for_backward(q, k, v, bias_logits, sinks, out, m, l, pad_mask)
        ctx.scaling = float(scaling)
        ctx.window = window
        ctx.block_m = block_m
        ctx.block_n = block_n
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        q, k, v, bias_logits, sinks, out, m, l, pad_mask = ctx.saved_tensors  # noqa: E741
        if grad_out.dtype != q.dtype:
            grad_out = grad_out.to(q.dtype)
        needs = tuple(bool(x) for x in ctx.needs_input_grad[:5])
        dq, dk, dv, dbias, dsink = _torch_tiled_backward(
            q,
            k,
            v,
            bias_logits,
            sinks,
            out,
            m,
            l,
            grad_out,
            ctx.scaling,
            ctx.window,
            pad_mask,
            needs,
            ctx.block_m,
            ctx.block_n,
        )
        return dq, dk, dv, dbias, dsink, None, None, None, None, None


def torch_tiled_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
    *,
    block_m: int = TORCH_BLOCK_M,
    block_n: int = TORCH_BLOCK_N,
) -> torch.Tensor:
    """Pure-tensor tiled attention oracle and fallback (O(T) memory, deterministic)."""
    if block_m <= 0 or block_n <= 0:
        raise ValueError(f"block_m and block_n must be positive, got {block_m}, {block_n}")
    return _TorchTiledAttention.apply(
        q, k, v, bias_logits, sinks, float(scaling), window, pad_mask, block_m, block_n
    )


# ---------------------------------------------------------------------------
# GPU kernels (defined only when the kernel compiler is installed)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _store(base, offs, vals, mask, CAST: tl.constexpr):
        # Match Tensor.to rounding (round to nearest even) when downcasting from fp32.
        if CAST:
            tl.store(
                base + offs,
                vals.to(base.dtype.element_ty, fp_downcast_rounding="rtne"),
                mask=mask,
            )
        else:
            tl.store(base + offs, vals, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "H",
            "G",
            "T",
            "D",
            "E",
            "window",
            "stride_qb",
            "stride_qh",
            "stride_qt",
            "stride_kb",
            "stride_kh",
            "stride_kt",
            "stride_vb",
            "stride_vh",
            "stride_vt",
            "stride_blb",
            "stride_blh",
            "stride_blt",
            "stride_sb",
            "stride_sh",
            "stride_st",
            "stride_pmb",
        ]
    )
    def _fwd_kernel(
        Q,
        K,
        V,
        BIAS,
        SINK,
        PAD,
        OUT,
        M_OUT,
        L_OUT,
        scaling,
        H,
        G,
        T,
        D,
        E,
        window,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_blb,
        stride_blh,
        stride_blt,
        stride_blr,
        stride_sb,
        stride_sh,
        stride_st,
        stride_pmb,
        stride_pmt,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_PAD: tl.constexpr,
        USE_BF16_TC: tl.constexpr,
        CAST: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        h_kv = h // G

        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)
        hkv_i64 = h_kv.to(tl.int64)

        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)
        mask_md = mask_m[:, None] & mask_d[None, :]

        q_base = Q + b_i64 * stride_qb + h_i64 * stride_qh
        q = tl.load(
            q_base + offs_m_i64[:, None] * stride_qt + offs_d_i64[None, :] * stride_qd,
            mask=mask_md,
            other=0.0,
        )
        if not USE_BF16_TC:
            q = q.to(tl.float32)

        # Seed online softmax with the sink so l_i >= 1 even when every key is masked.
        sink_base = SINK + b_i64 * stride_sb + h_i64 * stride_sh
        m_i = tl.load(sink_base + offs_m_i64 * stride_st, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        k_base = K + b_i64 * stride_kb + hkv_i64 * stride_kh
        v_base = V + b_i64 * stride_vb + hkv_i64 * stride_vh
        bias_base = BIAS + b_i64 * stride_blb + h_i64 * stride_blh
        pad_base = PAD + b_i64 * stride_pmb

        n_lo = tl.maximum(m_start - window + 1, 0) if HAS_WINDOW else 0
        n_hi = tl.minimum(m_start + BLOCK_M, T)

        # On global layers, keys strictly before (m_start - E + 1) are always strictly causal
        # and beyond relative-bias extent, so skip causal masking and bias loads there.
        if not HAS_WINDOW:
            raw_fast_end = tl.minimum(m_start, m_start - E + 1)
            n_fast_end = (tl.maximum(raw_fast_end, 0) // BLOCK_N) * BLOCK_N
            for n_start in range(0, n_fast_end, BLOCK_N):
                offs_n = n_start + tl.arange(0, BLOCK_N)
                offs_n_i64 = offs_n.to(tl.int64)
                mask_nd = (offs_n[:, None] < T) & mask_d[None, :]

                k = tl.load(
                    k_base + offs_n_i64[:, None] * stride_kt + offs_d_i64[None, :] * stride_kd,
                    mask=mask_nd,
                    other=0.0,
                )
                if USE_BF16_TC:
                    s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
                else:
                    s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee") * scaling

                if HAS_PAD:
                    key_ok = (
                        tl.load(pad_base + offs_n_i64 * stride_pmt, mask=offs_n < T, other=0) != 0
                    )
                    valid_fast = mask_m[:, None] & key_ok[None, :]
                    s_masked = tl.where(valid_fast, s, float("-inf"))
                    m_blk = tl.max(s_masked, axis=1)
                    m_new = tl.maximum(m_i, m_blk)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.where(
                        valid_fast,
                        tl.exp(tl.where(valid_fast, s - m_new[:, None], 0.0)),
                        0.0,
                    )
                else:
                    m_blk = tl.max(s, axis=1)
                    m_new = tl.maximum(m_i, m_blk)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.exp(s - m_new[:, None])

                v = tl.load(
                    v_base + offs_n_i64[:, None] * stride_vt + offs_d_i64[None, :] * stride_vd,
                    mask=mask_nd,
                    other=0.0,
                )
                acc = acc * alpha[:, None]
                if USE_BF16_TC:
                    p_tc = p.to(tl.bfloat16, fp_downcast_rounding="rtne")
                    acc = tl.dot(p_tc, v, acc=acc)
                else:
                    acc = tl.dot(p, v.to(tl.float32), acc=acc, input_precision="ieee")
                l_i = l_i * alpha + tl.sum(p, axis=1)
                m_i = m_new
            n_loop2_lo = n_fast_end
        else:
            n_loop2_lo = n_lo

        for n_start in range(n_loop2_lo, n_hi, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_hi
            offs_n_i64 = offs_n.to(tl.int64)
            mask_nd = mask_n[:, None] & mask_d[None, :]

            k = tl.load(
                k_base + offs_n_i64[:, None] * stride_kt + offs_d_i64[None, :] * stride_kd,
                mask=mask_nd,
                other=0.0,
            )
            if USE_BF16_TC:
                s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
            else:
                s = tl.dot(q, tl.trans(k.to(tl.float32)), input_precision="ieee") * scaling

            r = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (r >= 0)
            if HAS_WINDOW:
                valid = valid & (r < window)
            if HAS_PAD:
                key_ok = tl.load(pad_base + offs_n_i64 * stride_pmt, mask=mask_n, other=0) != 0
                valid = valid & key_ok[None, :]

            mask_bias = valid & (r < E)
            r_safe = tl.where(mask_bias, r, 0).to(tl.int64)
            bias = tl.load(
                bias_base + offs_m_i64[:, None] * stride_blt + r_safe * stride_blr,
                mask=mask_bias,
                other=0.0,
            ).to(tl.float32)
            s = s + bias

            s_masked = tl.where(valid, s, float("-inf"))
            m_blk = tl.max(s_masked, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(valid, tl.exp(tl.where(valid, s - m_new[:, None], 0.0)), 0.0)

            v = tl.load(
                v_base + offs_n_i64[:, None] * stride_vt + offs_d_i64[None, :] * stride_vd,
                mask=mask_nd,
                other=0.0,
            )
            acc = acc * alpha[:, None]
            if USE_BF16_TC:
                p_tc = p.to(tl.bfloat16, fp_downcast_rounding="rtne")
                acc = tl.dot(p_tc, v, acc=acc)
            else:
                acc = tl.dot(p, v.to(tl.float32), acc=acc, input_precision="ieee")
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        out = acc / l_i[:, None]
        out_base = OUT + pid_bh.to(tl.int64) * T * D
        _store(out_base, offs_m_i64[:, None] * D + offs_d_i64[None, :], out, mask_md, CAST)

        mh_base = pid_bh.to(tl.int64) * T
        tl.store(M_OUT + mh_base + offs_m_i64, m_i, mask=mask_m)
        tl.store(L_OUT + mh_base + offs_m_i64, l_i, mask=mask_m)

    @triton.jit(
        do_not_specialize=[
            "H",
            "T",
            "D",
            "stride_ob",
            "stride_oh",
            "stride_ot",
            "stride_dob",
            "stride_doh",
            "stride_dot",
            "stride_sb",
            "stride_sh",
            "stride_st",
            "stride_dsb",
            "stride_dsh",
            "stride_dst",
        ]
    )
    def _bwd_preprocess_kernel(
        O,  # noqa: E741
        DO,
        SINK,
        M_IN,
        L_IN,
        DELTA,
        DSINK,
        H,
        T,
        D,
        stride_ob,
        stride_oh,
        stride_ot,
        stride_od,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_sb,
        stride_sh,
        stride_st,
        stride_dsb,
        stride_dsh,
        stride_dst,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
        CAST: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)

        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)
        mask_md = mask_m[:, None] & mask_d[None, :]

        o_base = O + b_i64 * stride_ob + h_i64 * stride_oh
        do_base = DO + b_i64 * stride_dob + h_i64 * stride_doh
        o = tl.load(
            o_base + offs_m_i64[:, None] * stride_ot + offs_d_i64[None, :] * stride_od,
            mask=mask_md,
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            do_base + offs_m_i64[:, None] * stride_dot + offs_d_i64[None, :] * stride_dod,
            mask=mask_md,
            other=0.0,
        ).to(tl.float32)

        delta = tl.sum(o * do, axis=1)

        mh_base = pid_bh.to(tl.int64) * T
        tl.store(DELTA + mh_base + offs_m_i64, delta, mask=mask_m)

        m_i = tl.load(M_IN + mh_base + offs_m_i64, mask=mask_m, other=0.0)
        l_i = tl.load(L_IN + mh_base + offs_m_i64, mask=mask_m, other=1.0)
        sink_base = SINK + b_i64 * stride_sb + h_i64 * stride_sh
        sink_i = tl.load(sink_base + offs_m_i64 * stride_st, mask=mask_m, other=0.0).to(tl.float32)
        p_sink = tl.exp(sink_i - m_i) / l_i
        dsink = -p_sink * delta

        dsink_base = DSINK + b_i64 * stride_dsb + h_i64 * stride_dsh
        _store(dsink_base, offs_m_i64 * stride_dst, dsink, mask_m, CAST)

    @triton.jit(
        do_not_specialize=[
            "H",
            "G",
            "T",
            "D",
            "E",
            "window",
            "stride_qb",
            "stride_qh",
            "stride_qt",
            "stride_kb",
            "stride_kh",
            "stride_kt",
            "stride_vb",
            "stride_vh",
            "stride_vt",
            "stride_blb",
            "stride_blh",
            "stride_blt",
            "stride_dob",
            "stride_doh",
            "stride_dot",
            "stride_pmb",
            "stride_dqb",
            "stride_dqh",
            "stride_dqt",
            "stride_dbb",
            "stride_dbh",
            "stride_dbt",
        ]
    )
    def _bwd_dq_dbias_kernel(
        Q,
        K,
        V,
        BIAS,
        DO,
        M_IN,
        L_IN,
        DELTA,
        PAD,
        DQ,
        DBIAS,
        scaling,
        H,
        G,
        T,
        D,
        E,
        window,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_blb,
        stride_blh,
        stride_blt,
        stride_blr,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_pmb,
        stride_pmt,
        stride_dqb,
        stride_dqh,
        stride_dqt,
        stride_dqd,
        stride_dbb,
        stride_dbh,
        stride_dbt,
        stride_dbr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_PAD: tl.constexpr,
        WRITE_DBIAS: tl.constexpr,
        USE_BF16_TC: tl.constexpr,
        CAST: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        h_kv = h // G

        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)
        hkv_i64 = h_kv.to(tl.int64)

        m_start = pid_m * BLOCK_M
        offs_m = m_start + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)
        mask_md = mask_m[:, None] & mask_d[None, :]

        q_base = Q + b_i64 * stride_qb + h_i64 * stride_qh
        do_base = DO + b_i64 * stride_dob + h_i64 * stride_doh
        q = tl.load(
            q_base + offs_m_i64[:, None] * stride_qt + offs_d_i64[None, :] * stride_qd,
            mask=mask_md,
            other=0.0,
        )
        do = tl.load(
            do_base + offs_m_i64[:, None] * stride_dot + offs_d_i64[None, :] * stride_dod,
            mask=mask_md,
            other=0.0,
        )
        if not USE_BF16_TC:
            q = q.to(tl.float32)
            do = do.to(tl.float32)

        mh_base = pid_bh.to(tl.int64) * T
        m_i = tl.load(M_IN + mh_base + offs_m_i64, mask=mask_m, other=0.0)
        l_i = tl.load(L_IN + mh_base + offs_m_i64, mask=mask_m, other=1.0)
        delta_i = tl.load(DELTA + mh_base + offs_m_i64, mask=mask_m, other=0.0)

        k_base = K + b_i64 * stride_kb + hkv_i64 * stride_kh
        v_base = V + b_i64 * stride_vb + hkv_i64 * stride_vh
        bias_base = BIAS + b_i64 * stride_blb + h_i64 * stride_blh
        pad_base = PAD + b_i64 * stride_pmb
        dbias_base = DBIAS + b_i64 * stride_dbb + h_i64 * stride_dbh

        eff_e = tl.minimum(E, window) if HAS_WINDOW else E
        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        n_lo = tl.maximum(m_start - window + 1, 0) if HAS_WINDOW else 0
        n_hi = tl.minimum(m_start + BLOCK_M, T)

        # Off-band keys on global layers have i - j >= E and j < i: skip bias loads and dBias
        # writes.
        if not HAS_WINDOW:
            raw_fast_end = tl.minimum(m_start, m_start - E + 1)
            n_fast_end = (tl.maximum(raw_fast_end, 0) // BLOCK_N) * BLOCK_N
            for n_start in range(0, n_fast_end, BLOCK_N):
                offs_n = n_start + tl.arange(0, BLOCK_N)
                offs_n_i64 = offs_n.to(tl.int64)
                mask_nd = (offs_n[:, None] < T) & mask_d[None, :]

                k = tl.load(
                    k_base + offs_n_i64[:, None] * stride_kt + offs_d_i64[None, :] * stride_kd,
                    mask=mask_nd,
                    other=0.0,
                )
                v = tl.load(
                    v_base + offs_n_i64[:, None] * stride_vt + offs_d_i64[None, :] * stride_vd,
                    mask=mask_nd,
                    other=0.0,
                )
                if not USE_BF16_TC:
                    k = k.to(tl.float32)
                    v = v.to(tl.float32)

                if USE_BF16_TC:
                    s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
                    dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
                else:
                    s = tl.dot(q, tl.trans(k), input_precision="ieee") * scaling
                    dp = tl.dot(do, tl.trans(v), input_precision="ieee")

                if HAS_PAD:
                    key_ok = (
                        tl.load(pad_base + offs_n_i64 * stride_pmt, mask=offs_n < T, other=0) != 0
                    )
                    valid_fast = mask_m[:, None] & key_ok[None, :]
                    p = tl.where(
                        valid_fast,
                        tl.exp(tl.where(valid_fast, s - m_i[:, None], 0.0)) / l_i[:, None],
                        0.0,
                    )
                    ds = tl.where(valid_fast, p * (dp - delta_i[:, None]), 0.0)
                else:
                    p = tl.exp(s - m_i[:, None]) / l_i[:, None]
                    ds = p * (dp - delta_i[:, None])

                if USE_BF16_TC:
                    ds_tc = ds.to(tl.bfloat16, fp_downcast_rounding="rtne")
                    dq_acc = tl.dot(ds_tc, k, acc=dq_acc)
                else:
                    dq_acc = tl.dot(ds, k, acc=dq_acc, input_precision="ieee")
            n_loop2_lo = n_fast_end
        else:
            n_loop2_lo = n_lo

        for n_start in range(n_loop2_lo, n_hi, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < n_hi
            offs_n_i64 = offs_n.to(tl.int64)
            mask_nd = mask_n[:, None] & mask_d[None, :]

            k = tl.load(
                k_base + offs_n_i64[:, None] * stride_kt + offs_d_i64[None, :] * stride_kd,
                mask=mask_nd,
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n_i64[:, None] * stride_vt + offs_d_i64[None, :] * stride_vd,
                mask=mask_nd,
                other=0.0,
            )
            if not USE_BF16_TC:
                k = k.to(tl.float32)
                v = v.to(tl.float32)

            if USE_BF16_TC:
                s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
                dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
            else:
                s = tl.dot(q, tl.trans(k), input_precision="ieee") * scaling
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")

            r = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (r >= 0)
            if HAS_WINDOW:
                valid = valid & (r < window)
            if HAS_PAD:
                key_ok = tl.load(pad_base + offs_n_i64 * stride_pmt, mask=mask_n, other=0) != 0
                valid = valid & key_ok[None, :]

            mask_bias = valid & (r < E)
            r_safe = tl.where(mask_bias, r, 0).to(tl.int64)
            bias = tl.load(
                bias_base + offs_m_i64[:, None] * stride_blt + r_safe * stride_blr,
                mask=mask_bias,
                other=0.0,
            ).to(tl.float32)
            s = s + bias

            p = tl.where(
                valid,
                tl.exp(tl.where(valid, s - m_i[:, None], 0.0)) / l_i[:, None],
                0.0,
            )
            ds = tl.where(valid, p * (dp - delta_i[:, None]), 0.0)

            if USE_BF16_TC:
                ds_tc = ds.to(tl.bfloat16, fp_downcast_rounding="rtne")
                dq_acc = tl.dot(ds_tc, k, acc=dq_acc)
            else:
                dq_acc = tl.dot(ds, k, acc=dq_acc, input_precision="ieee")

            if WRITE_DBIAS:
                # Each (i, j) maps to a unique (i, r = i - j); padded keys write zero here too
                # so the full [T, E] table is written once without a separate zero-fill pass.
                mask_db = mask_m[:, None] & mask_n[None, :] & (r >= 0) & (r < eff_e)
                r_db = tl.where(mask_db, r, 0).to(tl.int64)
                _store(
                    dbias_base,
                    offs_m_i64[:, None] * stride_dbt + r_db * stride_dbr,
                    ds,
                    mask_db,
                    CAST,
                )

        dq_acc = dq_acc * scaling
        dq_base = DQ + b_i64 * stride_dqb + h_i64 * stride_dqh
        _store(
            dq_base,
            offs_m_i64[:, None] * stride_dqt + offs_d_i64[None, :] * stride_dqd,
            dq_acc,
            mask_md,
            CAST,
        )

        if WRITE_DBIAS:
            zero_tile = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            # Zero distances r > i (no non-negative key index j = i - r).
            for r_start in range(m_start, eff_e, BLOCK_N):
                offs_r = r_start + tl.arange(0, BLOCK_N)
                mask_r2 = (
                    mask_m[:, None]
                    & (offs_r[None, :] > offs_m[:, None])
                    & (offs_r[None, :] < eff_e)
                )
                r2_safe = tl.where(offs_r < eff_e, offs_r, 0).to(tl.int64)
                _store(
                    dbias_base,
                    offs_m_i64[:, None] * stride_dbt + r2_safe[None, :] * stride_dbr,
                    zero_tile,
                    mask_r2,
                    CAST,
                )
            # Zero distances r >= window when the bias table is wider than the sliding window.
            if HAS_WINDOW:
                for r_start in range(eff_e, E, BLOCK_N):
                    offs_r = r_start + tl.arange(0, BLOCK_N)
                    mask_r3 = mask_m[:, None] & (offs_r[None, :] < E)
                    r3_safe = tl.where(offs_r < E, offs_r, 0).to(tl.int64)
                    _store(
                        dbias_base,
                        offs_m_i64[:, None] * stride_dbt + r3_safe[None, :] * stride_dbr,
                        zero_tile,
                        mask_r3,
                        CAST,
                    )

    @triton.jit(
        do_not_specialize=[
            "H",
            "H_kv",
            "G",
            "T",
            "D",
            "E",
            "window",
            "stride_qb",
            "stride_qh",
            "stride_qt",
            "stride_kb",
            "stride_kh",
            "stride_kt",
            "stride_vb",
            "stride_vh",
            "stride_vt",
            "stride_blb",
            "stride_blh",
            "stride_blt",
            "stride_dob",
            "stride_doh",
            "stride_dot",
            "stride_pmb",
            "stride_dkb",
            "stride_dkh",
            "stride_dkt",
            "stride_dvb",
            "stride_dvh",
            "stride_dvt",
        ]
    )
    def _bwd_dkv_kernel(
        Q,
        K,
        V,
        BIAS,
        DO,
        M_IN,
        L_IN,
        DELTA,
        PAD,
        DK,
        DV,
        scaling,
        H,
        H_kv,
        G,
        T,
        D,
        E,
        window,
        stride_qb,
        stride_qh,
        stride_qt,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_blb,
        stride_blh,
        stride_blt,
        stride_blr,
        stride_dob,
        stride_doh,
        stride_dot,
        stride_dod,
        stride_pmb,
        stride_pmt,
        stride_dkb,
        stride_dkh,
        stride_dkt,
        stride_dkd,
        stride_dvb,
        stride_dvh,
        stride_dvt,
        stride_dvd,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        HAS_WINDOW: tl.constexpr,
        HAS_PAD: tl.constexpr,
        USE_BF16_TC: tl.constexpr,
        CAST: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = pid_bhkv // H_kv
        h_kv = pid_bhkv % H_kv

        b_i64 = b.to(tl.int64)
        hkv_i64 = h_kv.to(tl.int64)

        n_start = pid_n * BLOCK_N
        offs_n = n_start + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T
        mask_d = offs_d < D
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d_i64 = offs_d.to(tl.int64)
        mask_nd = mask_n[:, None] & mask_d[None, :]

        k_base = K + b_i64 * stride_kb + hkv_i64 * stride_kh
        v_base = V + b_i64 * stride_vb + hkv_i64 * stride_vh
        k = tl.load(
            k_base + offs_n_i64[:, None] * stride_kt + offs_d_i64[None, :] * stride_kd,
            mask=mask_nd,
            other=0.0,
        )
        v = tl.load(
            v_base + offs_n_i64[:, None] * stride_vt + offs_d_i64[None, :] * stride_vd,
            mask=mask_nd,
            other=0.0,
        )
        if not USE_BF16_TC:
            k = k.to(tl.float32)
            v = v.to(tl.float32)

        pad_base = PAD + b_i64 * stride_pmb
        if HAS_PAD:
            key_ok = tl.load(pad_base + offs_n_i64 * stride_pmt, mask=mask_n, other=0) != 0
            key_mask = mask_n & key_ok
        else:
            key_mask = mask_n

        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

        m_lo = n_start
        if HAS_WINDOW:
            m_bias_hi = tl.minimum(T, n_start + BLOCK_N + window - 1)
        else:
            # First query tile beyond which every (i, j) has i > j and i - j >= E.
            delta_bias = BLOCK_N - 1 + E
            k_steps = (delta_bias + BLOCK_M - 1) // BLOCK_M
            m_bias_hi = tl.minimum(T, n_start + k_steps * BLOCK_M)

        # Accumulate over grouped query heads and query tiles in fixed order so results are
        # bitwise reproducible without atomics.
        for g in range(0, G):
            h = h_kv * G + g
            h_i64 = h.to(tl.int64)
            bh_i64 = b_i64 * H + h_i64

            q_base = Q + b_i64 * stride_qb + h_i64 * stride_qh
            do_base = DO + b_i64 * stride_dob + h_i64 * stride_doh
            bias_base = BIAS + b_i64 * stride_blb + h_i64 * stride_blh
            mh_base = bh_i64 * T

            for m_start in range(m_lo, m_bias_hi, BLOCK_M):
                offs_m = m_start + tl.arange(0, BLOCK_M)
                mask_m = offs_m < m_bias_hi
                offs_m_i64 = offs_m.to(tl.int64)
                mask_md = mask_m[:, None] & mask_d[None, :]

                q = tl.load(
                    q_base + offs_m_i64[:, None] * stride_qt + offs_d_i64[None, :] * stride_qd,
                    mask=mask_md,
                    other=0.0,
                )
                do = tl.load(
                    do_base + offs_m_i64[:, None] * stride_dot + offs_d_i64[None, :] * stride_dod,
                    mask=mask_md,
                    other=0.0,
                )
                if not USE_BF16_TC:
                    q = q.to(tl.float32)
                    do = do.to(tl.float32)

                m_i = tl.load(M_IN + mh_base + offs_m_i64, mask=mask_m, other=0.0)
                l_i = tl.load(L_IN + mh_base + offs_m_i64, mask=mask_m, other=1.0)
                delta_i = tl.load(DELTA + mh_base + offs_m_i64, mask=mask_m, other=0.0)

                if USE_BF16_TC:
                    s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
                    dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
                else:
                    s = tl.dot(q, tl.trans(k), input_precision="ieee") * scaling
                    dp = tl.dot(do, tl.trans(v), input_precision="ieee")

                r = offs_m[:, None] - offs_n[None, :]
                valid = mask_m[:, None] & key_mask[None, :] & (r >= 0)
                if HAS_WINDOW:
                    valid = valid & (r < window)

                mask_bias = valid & (r < E)
                r_safe = tl.where(mask_bias, r, 0).to(tl.int64)
                bias = tl.load(
                    bias_base + offs_m_i64[:, None] * stride_blt + r_safe * stride_blr,
                    mask=mask_bias,
                    other=0.0,
                ).to(tl.float32)
                s = s + bias

                p = tl.where(
                    valid,
                    tl.exp(tl.where(valid, s - m_i[:, None], 0.0)) / l_i[:, None],
                    0.0,
                )
                ds = tl.where(valid, p * (dp - delta_i[:, None]), 0.0)

                if USE_BF16_TC:
                    p_tc = p.to(tl.bfloat16, fp_downcast_rounding="rtne")
                    ds_tc = ds.to(tl.bfloat16, fp_downcast_rounding="rtne")
                    dv_acc = tl.dot(tl.trans(p_tc), do, acc=dv_acc)
                    dk_acc = tl.dot(tl.trans(ds_tc), q, acc=dk_acc)
                else:
                    dv_acc = tl.dot(tl.trans(p), do, acc=dv_acc, input_precision="ieee")
                    dk_acc = tl.dot(tl.trans(ds), q, acc=dk_acc, input_precision="ieee")

            if not HAS_WINDOW:
                for m_start in range(m_bias_hi, T, BLOCK_M):
                    offs_m = m_start + tl.arange(0, BLOCK_M)
                    mask_m = offs_m < T
                    offs_m_i64 = offs_m.to(tl.int64)
                    mask_md = mask_m[:, None] & mask_d[None, :]

                    q = tl.load(
                        q_base + offs_m_i64[:, None] * stride_qt + offs_d_i64[None, :] * stride_qd,
                        mask=mask_md,
                        other=0.0,
                    )
                    do = tl.load(
                        do_base + offs_m_i64[:, None] * stride_dot
                        + offs_d_i64[None, :] * stride_dod,
                        mask=mask_md,
                        other=0.0,
                    )
                    if not USE_BF16_TC:
                        q = q.to(tl.float32)
                        do = do.to(tl.float32)

                    m_i = tl.load(M_IN + mh_base + offs_m_i64, mask=mask_m, other=0.0)
                    l_i = tl.load(L_IN + mh_base + offs_m_i64, mask=mask_m, other=1.0)
                    delta_i = tl.load(DELTA + mh_base + offs_m_i64, mask=mask_m, other=0.0)

                    if USE_BF16_TC:
                        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scaling
                        dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
                    else:
                        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scaling
                        dp = tl.dot(do, tl.trans(v), input_precision="ieee")

                    valid_fast = mask_m[:, None] & key_mask[None, :]
                    p = tl.where(
                        valid_fast,
                        tl.exp(tl.where(valid_fast, s - m_i[:, None], 0.0)) / l_i[:, None],
                        0.0,
                    )
                    ds = tl.where(valid_fast, p * (dp - delta_i[:, None]), 0.0)

                    if USE_BF16_TC:
                        p_tc = p.to(tl.bfloat16, fp_downcast_rounding="rtne")
                        ds_tc = ds.to(tl.bfloat16, fp_downcast_rounding="rtne")
                        dv_acc = tl.dot(tl.trans(p_tc), do, acc=dv_acc)
                        dk_acc = tl.dot(tl.trans(ds_tc), q, acc=dk_acc)
                    else:
                        dv_acc = tl.dot(tl.trans(p), do, acc=dv_acc, input_precision="ieee")
                        dk_acc = tl.dot(tl.trans(ds), q, acc=dk_acc, input_precision="ieee")

        dk_acc = dk_acc * scaling
        dk_base = DK + b_i64 * stride_dkb + hkv_i64 * stride_dkh
        dv_base = DV + b_i64 * stride_dvb + hkv_i64 * stride_dvh
        _store(
            dk_base,
            offs_n_i64[:, None] * stride_dkt + offs_d_i64[None, :] * stride_dkd,
            dk_acc,
            mask_nd,
            CAST,
        )
        _store(
            dv_base,
            offs_n_i64[:, None] * stride_dvt + offs_d_i64[None, :] * stride_dvd,
            dv_acc,
            mask_nd,
            CAST,
        )


def unsupported_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
) -> str | None:
    """Return a plain-words reason why the GPU kernels cannot run this call, or None."""
    if not q.is_cuda:
        return f"device {q.device.type} is not a GPU"
    if triton is None:
        return "kernel compiler is not installed"
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return f"unsupported dtype {_dtype_name(q.dtype)}"
    other_dtypes = sorted(
        {_dtype_name(t.dtype) for t in (k, v, bias_logits, sinks) if t.dtype != q.dtype}
    )
    if other_dtypes:
        return (
            f"mixed dtypes: q is {_dtype_name(q.dtype)}, "
            f"others include {', '.join(other_dtypes)}"
        )
    try:
        _batch, _heads, _kv_heads, _seq, dim, _extent = _validate_inputs(
            q, k, v, bias_logits, sinks, window, pad_mask
        )
    except ValueError as exc:
        return f"invalid inputs: {exc}"
    if dim <= 0:
        return f"invalid head_dim {dim}"
    if dim > _MAX_BLOCK_D:
        return f"head_dim {dim} exceeds maximum {_MAX_BLOCK_D}"
    return None


def supports(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
) -> bool:
    """Whether the GPU kernels support this call's shapes, dtypes and device."""
    return unsupported_reason(q, k, v, bias_logits, sinks, window, pad_mask) is None


def _triton_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if triton is None:
        raise RuntimeError("kernel compiler is not installed")
    reason = unsupported_reason(q, k, v, bias_logits, sinks, window, pad_mask)
    if reason is not None:
        raise ValueError(f"inputs are not supported by the fused GPU kernel: {reason}")

    batch, heads, kv_heads, seq, dim, extent = _validate_inputs(
        q, k, v, bias_logits, sinks, window, pad_mask
    )
    device = q.device
    out = torch.empty((batch, heads, seq, dim), dtype=q.dtype, device=device)
    m_out = torch.empty((batch, heads, seq), dtype=torch.float32, device=device)
    l_out = torch.empty((batch, heads, seq), dtype=torch.float32, device=device)
    if batch == 0 or seq == 0:
        return out, m_out, l_out, pad_mask

    pad_u8, stride_pmb, stride_pmt = _prepare_pad_u8(pad_mask, device)
    saved_pad = pad_u8 if pad_mask is not None else None
    cast = q.dtype != torch.float32
    use_bf16_tc = q.dtype == torch.bfloat16
    block_d = _block_d(dim)
    block_m, block_n, fwd_warps, fwd_stages = _fwd_config(block_d, use_bf16_tc)
    has_window = window is not None
    win_int = min(int(window), _MAX_WINDOW_I32) if has_window else 0
    group = heads // kv_heads
    grid = (triton.cdiv(seq, block_m), batch * heads)

    # Launch on the tensors' device regardless of whichever GPU is currently active.
    on = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with on:
        _fwd_kernel[grid](
            q,
            k,
            v,
            bias_logits,
            sinks,
            pad_u8,
            out,
            m_out,
            l_out,
            float(scaling),
            heads,
            group,
            seq,
            dim,
            extent,
            win_int,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            bias_logits.stride(0),
            bias_logits.stride(1),
            bias_logits.stride(2),
            bias_logits.stride(3),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            stride_pmb,
            stride_pmt,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            HAS_WINDOW=has_window,
            HAS_PAD=pad_mask is not None,
            USE_BF16_TC=use_bf16_tc,
            CAST=cast,
            num_warps=fwd_warps,
            num_stages=fwd_stages,
        )
    return out, m_out, l_out, saved_pad


def _triton_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    m: torch.Tensor,
    l: torch.Tensor,  # noqa: E741
    grad_out: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_u8_saved: torch.Tensor | None,
    needs_grad: tuple[bool, bool, bool, bool, bool],
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if triton is None:
        raise RuntimeError("kernel compiler is not installed")
    batch, heads, seq, dim = q.shape
    kv_heads = k.shape[1]
    group = heads // kv_heads
    extent = bias_logits.shape[3]
    device = q.device
    needs_q, needs_k, needs_v, needs_bias, needs_sink = needs_grad

    if not any(needs_grad):
        return None, None, None, None, None
    if batch == 0 or seq == 0:
        return (
            _zeros_like_layout(q) if needs_q else None,
            _zeros_like_layout(k) if needs_k else None,
            _zeros_like_layout(v) if needs_v else None,
            _zeros_like_layout(bias_logits) if needs_bias else None,
            _zeros_like_layout(sinks) if needs_sink else None,
        )

    cast = q.dtype != torch.float32
    use_bf16_tc = q.dtype == torch.bfloat16
    block_d = _block_d(dim)
    dq_bm, dq_bn, dq_warps, dq_stages = _bwd_dq_config(block_d, use_bf16_tc)
    dkv_bm, dkv_bn, dkv_warps, dkv_stages = _bwd_dkv_config(block_d, use_bf16_tc)
    pre_bm = dq_bm
    has_window = window is not None
    win_int = min(int(window), _MAX_WINDOW_I32) if has_window else 0
    has_pad = pad_u8_saved is not None
    pad_u8, stride_pmb, stride_pmt = _prepare_pad_u8(pad_u8_saved, device)

    delta = torch.empty((batch, heads, seq), dtype=torch.float32, device=device)
    dsink = _empty_like_layout(sinks)

    on = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
    with on:
        grid_pre = (triton.cdiv(seq, pre_bm), batch * heads)
        _bwd_preprocess_kernel[grid_pre](
            out,
            grad_out,
            sinks,
            m,
            l,
            delta,
            dsink,
            heads,
            seq,
            dim,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_out.stride(3),
            sinks.stride(0),
            sinks.stride(1),
            sinks.stride(2),
            dsink.stride(0),
            dsink.stride(1),
            dsink.stride(2),
            BLOCK_M=pre_bm,
            BLOCK_D=block_d,
            CAST=cast,
            num_warps=4,
            num_stages=1,
        )

        dq = None
        dbias = None
        if needs_q or needs_bias:
            dq_buf = _empty_like_layout(q)
            if needs_bias:
                dbias_buf = _empty_like_layout(bias_logits)
                stride_dbb = dbias_buf.stride(0)
                stride_dbh = dbias_buf.stride(1)
                stride_dbt = dbias_buf.stride(2)
                stride_dbr = dbias_buf.stride(3)
            else:
                dbias_buf = dq_buf
                stride_dbb, stride_dbh, stride_dbt, stride_dbr = 0, 0, 0, 1
            grid_dq = (triton.cdiv(seq, dq_bm), batch * heads)
            _bwd_dq_dbias_kernel[grid_dq](
                q,
                k,
                v,
                bias_logits,
                grad_out,
                m,
                l,
                delta,
                pad_u8,
                dq_buf,
                dbias_buf,
                float(scaling),
                heads,
                group,
                seq,
                dim,
                extent,
                win_int,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                bias_logits.stride(0),
                bias_logits.stride(1),
                bias_logits.stride(2),
                bias_logits.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                stride_pmb,
                stride_pmt,
                dq_buf.stride(0),
                dq_buf.stride(1),
                dq_buf.stride(2),
                dq_buf.stride(3),
                stride_dbb,
                stride_dbh,
                stride_dbt,
                stride_dbr,
                BLOCK_M=dq_bm,
                BLOCK_N=dq_bn,
                BLOCK_D=block_d,
                HAS_WINDOW=has_window,
                HAS_PAD=has_pad,
                WRITE_DBIAS=needs_bias,
                USE_BF16_TC=use_bf16_tc,
                CAST=cast,
                num_warps=dq_warps,
                num_stages=dq_stages,
            )
            dq = dq_buf if needs_q else None
            dbias = dbias_buf if needs_bias else None

        dk = None
        dv = None
        if needs_k or needs_v:
            dk_buf = _empty_like_layout(k)
            dv_buf = _empty_like_layout(v)
            grid_dkv = (triton.cdiv(seq, dkv_bn), batch * kv_heads)
            _bwd_dkv_kernel[grid_dkv](
                q,
                k,
                v,
                bias_logits,
                grad_out,
                m,
                l,
                delta,
                pad_u8,
                dk_buf,
                dv_buf,
                float(scaling),
                heads,
                kv_heads,
                group,
                seq,
                dim,
                extent,
                win_int,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                k.stride(3),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                v.stride(3),
                bias_logits.stride(0),
                bias_logits.stride(1),
                bias_logits.stride(2),
                bias_logits.stride(3),
                grad_out.stride(0),
                grad_out.stride(1),
                grad_out.stride(2),
                grad_out.stride(3),
                stride_pmb,
                stride_pmt,
                dk_buf.stride(0),
                dk_buf.stride(1),
                dk_buf.stride(2),
                dk_buf.stride(3),
                dv_buf.stride(0),
                dv_buf.stride(1),
                dv_buf.stride(2),
                dv_buf.stride(3),
                BLOCK_M=dkv_bm,
                BLOCK_N=dkv_bn,
                BLOCK_D=block_d,
                HAS_WINDOW=has_window,
                HAS_PAD=has_pad,
                USE_BF16_TC=use_bf16_tc,
                CAST=cast,
                num_warps=dkv_warps,
                num_stages=dkv_stages,
            )
            dk = dk_buf if needs_k else None
            dv = dv_buf if needs_v else None

    return dq, dk, dv, dbias, (dsink if needs_sink else None)


class _TritonAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bias_logits: torch.Tensor,
        sinks: torch.Tensor,
        scaling: float,
        window: int | None,
        pad_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        out, m, l, saved_pad = _triton_forward(  # noqa: E741
            q, k, v, bias_logits, sinks, scaling, window, pad_mask
        )
        ctx.save_for_backward(q, k, v, bias_logits, sinks, out, m, l, saved_pad)
        ctx.scaling = float(scaling)
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        q, k, v, bias_logits, sinks, out, m, l, saved_pad = ctx.saved_tensors  # noqa: E741
        if grad_out.dtype != q.dtype:
            grad_out = grad_out.to(q.dtype)
        needs = tuple(bool(x) for x in ctx.needs_input_grad[:5])
        try:
            dq, dk, dv, dbias, dsink = _triton_backward(
                q,
                k,
                v,
                bias_logits,
                sinks,
                out,
                m,
                l,
                grad_out,
                ctx.scaling,
                ctx.window,
                saved_pad,
                needs,
            )
        except Exception as exc:
            if isinstance(exc, (torch.OutOfMemoryError, AttentionKernelError)):
                raise _marked(exc)  # as it came: never chained to itself
            if _is_out_of_memory(exc):
                raise _marked(_kernel_oom(exc)) from exc
            raise _marked(_failed(q, exc, "backward")) from exc
        return dq, dk, dv, dbias, dsink, None, None, None


def triton_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the fused GPU kernels directly (a kernel error raises)."""
    return _TritonAttention.apply(q, k, v, bias_logits, sinks, float(scaling), window, pad_mask)


#: The attribute every exception the kernels raise in a run carries (their own failure, or an
#: out-of-memory error they let through): poros.Run drops the update in progress on it.
KERNEL_FAILED_MARK = "poros_kernel_failed"


def _marked(exc: BaseException) -> BaseException:
    setattr(exc, KERNEL_FAILED_MARK, True)
    return exc


def _kernel_oom(exc: BaseException) -> torch.OutOfMemoryError:
    """A kernel launch's out-of-memory error that came as a plain RuntimeError (the compiler or
    the driver), raised as CUDA's own (``torch.OutOfMemoryError``), so every out-of-memory
    handler a run has takes it."""
    return torch.OutOfMemoryError(str(exc))


def _failed(q: torch.Tensor, exc: BaseException, phase: str) -> BaseException:
    """The ``AttentionKernelError`` naming a failed kernel call (an out-of-memory error, or one
    already wrapped, is raised as it came by the caller, never through here)."""
    return AttentionKernelError(KERNEL_FAILED.format(
        device=_norm_device(q.device), dtype=_dtype_name(q.dtype), head_dim=int(q.shape[-1]),
        phase=phase, error=f"{type(exc).__name__}: {exc}"))


# ---------------------------------------------------------------------------
# Per-card probe and single entry point
# ---------------------------------------------------------------------------


def _probe_tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 5e-3, 5e-3
    return 2.5e-2, 2.5e-2


def _probe_cases(head_dim: int) -> list[dict[str, Any]]:
    # Sequences cross multiple 64-token tiles in both M and N so both the kernel and the
    # tiled oracle exercise cross-tile online-softmax rescaling, off-band and on-band loops,
    # sliding windows wider and narrower than tiles, padding, and frozen bias.
    return [
        {
            "name": "global_unpadded",
            "batch": 1,
            "heads": 6,
            "kv_heads": 2,
            "seq": 197,
            "dim": head_dim,
            "extent": 19,
            "window": None,
            "pad": None,
            "bias_grad": True,
            "check_det": False,
        },
        {
            "name": "global_no_dbias",
            "batch": 1,
            "heads": 6,
            "kv_heads": 2,
            "seq": 131,
            "dim": head_dim,
            "extent": 16,
            "window": None,
            "pad": None,
            "bias_grad": False,
            "check_det": False,
        },
        {
            "name": "sliding_unpadded",
            "batch": 1,
            "heads": 6,
            "kv_heads": 2,
            "seq": 145,
            "dim": head_dim,
            "extent": 24,
            "window": 17,
            "pad": None,
            "bias_grad": True,
            "check_det": True,
        },
        {
            "name": "global_padded",
            "batch": 2,
            "heads": 6,
            "kv_heads": 2,
            "seq": 133,
            "dim": head_dim,
            "extent": 20,
            "window": None,
            "pad": ([0] * 3 + [1] * 125 + [0] * 5, [1] * 124 + [0] * 9),
            "bias_grad": True,
            "check_det": False,
        },
        {
            "name": "sliding_padded",
            "batch": 2,
            "heads": 6,
            "kv_heads": 2,
            "seq": 145,
            "dim": head_dim,
            "extent": 80,
            "window": 80,
            "pad": ([0] * 4 + [1] * 141, [1] * 137 + [0] * 8),
            "bias_grad": True,
            "check_det": True,
        },
    ]


def _run_probe_pair(
    fn,
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    bias0: torch.Tensor,
    sinks0: torch.Tensor,
    dout: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_mask: torch.Tensor | None,
    bias_grad: bool,
) -> tuple[torch.Tensor, ...]:
    q = q0.detach().clone().requires_grad_(True)
    k = k0.detach().clone().requires_grad_(True)
    v = v0.detach().clone().requires_grad_(True)
    bias = bias0.detach().clone().requires_grad_(bias_grad)
    sinks = sinks0.detach().clone().requires_grad_(True)
    out = fn(q, k, v, bias, sinks, scaling, window, pad_mask)
    out.backward(dout)
    return out.detach(), q.grad, k.grad, v.grad, bias.grad, sinks.grad


def probe(
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Check kernels against the tiled oracle on ``device`` and cache ``{path, why}``.

    Propagates out-of-memory errors unchanged without caching or switching. Any other
    compile, runtime, tolerance or determinism failure records ``path == "torch"`` with the
    reason: the run then takes the torch tiling from its start (``attend``'s ``path``).
    Cached per device, dtype, head size and whether deterministic algorithms are on: a verdict
    never crosses a change of determinism (poros train's check before the trainer enforces it).
    """
    dev = _norm_device(device)
    dim = int(head_dim)
    key = (str(dev), dtype, dim, torch.are_deterministic_algorithms_enabled())
    if not force and key in _PROBE_CACHE:
        return dict(_PROBE_CACHE[key])

    dtype_name = _dtype_name(dtype)

    def _finish(rec: dict[str, Any]) -> dict[str, Any]:
        _PROBE_CACHE[key] = rec
        return dict(rec)

    if dim <= 0:
        return _finish({"path": "torch", "why": f"invalid head_dim {dim}"})
    if dev.type != "cuda":
        return _finish({"path": "torch", "why": f"device {dev} is not a GPU"})
    if triton is None:
        return _finish({"path": "torch", "why": "kernel compiler is not installed"})
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return _finish({"path": "torch", "why": f"unsupported dtype {dtype_name}"})

    block_d = _block_d(dim)
    if block_d > _MAX_BLOCK_D:
        return _finish(
            {"path": "torch", "why": f"head_dim {dim} exceeds maximum block {_MAX_BLOCK_D}"}
        )

    use_bf16_tc = dtype == torch.bfloat16
    oracle_bm, oracle_bn, _w, _s = _fwd_config(block_d, use_bf16_tc)
    rtol, atol = _probe_tolerances(dtype)

    def _oracle(q, k, v, b, s, sc, w, pm):
        return torch_tiled_attend(q, k, v, b, s, sc, w, pm, block_m=oracle_bm, block_n=oracle_bn)

    try:
        # Probe must remain valid even if the first call occurs inside inference_mode or no_grad.
        with torch.cuda.device(dev), torch.inference_mode(False), torch.enable_grad():
            gen = torch.Generator(device=dev).manual_seed(0)
            for case in _probe_cases(dim):
                b = case["batch"]
                h = case["heads"]
                h_kv = case["kv_heads"]
                t = case["seq"]
                d = case["dim"]
                e = case["extent"]
                win = case["window"]
                scaling = d**-0.5

                q0 = torch.randn((b, h, t, d), generator=gen, device=dev, dtype=dtype) * 0.5
                k0 = torch.randn((b, h_kv, t, d), generator=gen, device=dev, dtype=dtype) * 0.5
                v0 = torch.randn((b, h_kv, t, d), generator=gen, device=dev, dtype=dtype) * 0.5
                # Exercise the transposed layout produced by the relative-bias and sink projections.
                bias0 = (
                    torch.randn((b, t, h, e), generator=gen, device=dev, dtype=dtype) * 0.25
                ).transpose(1, 2)
                sinks0 = (
                    torch.randn((b, t, h), generator=gen, device=dev, dtype=dtype) * 0.5
                ).transpose(1, 2).unsqueeze(-1)
                dout = torch.randn((b, h, t, d), generator=gen, device=dev, dtype=dtype) * 0.5
                pad_mask = (
                    torch.tensor(case["pad"], dtype=torch.bool, device=dev)
                    if case["pad"] is not None
                    else None
                )

                got = _run_probe_pair(
                    triton_attend,
                    q0,
                    k0,
                    v0,
                    bias0,
                    sinks0,
                    dout,
                    scaling,
                    win,
                    pad_mask,
                    case["bias_grad"],
                )
                ref = _run_probe_pair(
                    _oracle,
                    q0,
                    k0,
                    v0,
                    bias0,
                    sinks0,
                    dout,
                    scaling,
                    win,
                    pad_mask,
                    case["bias_grad"],
                )

                names = ("out", "dq", "dk", "dv", "dbias", "dsink")
                for name, g_t, r_t in zip(names, got, ref):
                    if g_t is None and r_t is None:
                        continue
                    if g_t is None or r_t is None:
                        raise AssertionError(f"{case['name']} {name}: unexpected None gradient")
                    if not torch.allclose(g_t, r_t, rtol=rtol, atol=atol):
                        max_err = (g_t.float() - r_t.float()).abs().max().item()
                        raise AssertionError(
                            f"{case['name']} {name}: max abs diff {max_err:.3e} "
                            f"exceeded rtol={rtol}, atol={atol}"
                        )

                if case["check_det"]:
                    got2 = _run_probe_pair(
                        triton_attend,
                        q0,
                        k0,
                        v0,
                        bias0,
                        sinks0,
                        dout,
                        scaling,
                        win,
                        pad_mask,
                        case["bias_grad"],
                    )
                    for name, g1, g2 in zip(names, got, got2):
                        if g1 is not None and not torch.equal(g1, g2):
                            raise AssertionError(f"{case['name']} {name}: non-deterministic run")

        rec: dict[str, Any] = {
            "path": "kernel",
            "why": f"verified on {dev} ({dtype_name}, head_dim={dim}, block_d={block_d})",
        }
    except Exception as exc:
        if isinstance(exc, torch.OutOfMemoryError):
            raise _marked(exc)  # as it came: never chained to itself
        if _is_out_of_memory(exc):
            raise _marked(_kernel_oom(exc)) from exc
        rec = {
            "path": "torch",
            "why": f"probe failed on {dev} ({dtype_name}, head_dim={dim}, block_d={block_d}): "
            f"{type(exc).__name__}: {exc}",
        }
        logger.warning(
            "Fused attention probe fell back to torch on %s (%s, head_dim=%d): %s",
            dev,
            dtype_name,
            dim,
            rec["why"],
        )

    return _finish(rec)


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_logits: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    window: int | None = None,
    pad_mask: torch.Tensor | None = None,
    *,
    path: str | None = None,
) -> torch.Tensor:
    """Fused attention on ``path``: "kernel" or "torch", which a run decides once from the
    card's ``probe`` of its device, dtype and head size and keeps for the whole run (None: the
    probe's verdict, cached per process). The torch tiling runs only where the probe refused
    the kernel. On the kernel, a call it cannot take (mixed dtypes, inputs of the wrong shapes)
    raises ``ValueError``, and a kernel error raises (``_failed``): the update stops, nothing
    is retried on the torch tiling."""
    if path is None:
        path = probe(q.device, q.dtype, int(q.shape[-1]))["path"]
    if path == "torch":
        return torch_tiled_attend(q, k, v, bias_logits, sinks, scaling, window, pad_mask)
    if path != "kernel":
        raise ValueError(f"path must be kernel or torch, not {path!r}")
    reason = unsupported_reason(q, k, v, bias_logits, sinks, window, pad_mask)
    if reason is not None:
        raise ValueError(f"the fused attention kernel cannot take this call: {reason}")
    try:
        return triton_attend(q, k, v, bias_logits, sinks, scaling, window, pad_mask)
    except Exception as exc:
        if isinstance(exc, (torch.OutOfMemoryError, AttentionKernelError)):
            raise _marked(exc)  # as it came: never chained to itself
        if _is_out_of_memory(exc):
            raise _marked(_kernel_oom(exc)) from exc
        raise _marked(_failed(q, exc, "forward")) from exc
