"""Windowed and fused gated linear attention (chunked delta rule).

Two execution stages keep backward activation memory bounded in sequence length:

- Stage 1 (exact reference path): splits the sequence into windows of ``W`` tokens
  (a multiple of ``chunk_size``), runs each window without saving intra-window
  intermediates, and retains only the recurrent state at each window edge. Backward
  recomputes one window at a time in reverse order with exact gradient flow through
  the carried state and preserves the reference's gradient memory layout so downstream
  producers receive identical reductions. Available both at the rule level and one
  level up across the full gated linear-attention module (also carrying the short
  causal convolution's left context across window edges).
- Stage 2 (fused GPU kernels): replaces the per-chunk loop and triangular solve
  with deterministic fp32 kernels that process a whole window (all chunks and heads)
  in a fixed handful of launches, keeping the recurrent state in registers across
  chunks inside each window.

Nothing is enabled by default; callers opt in explicitly or via ``install``. Every
GPU card is probed in an isolated subprocess against the exact reference before
Stage 2 is used on that card, falling back to Stage 1 with the reason recorded on
any mismatch or failure without risking the training process's device context.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_CHUNK_SIZE = 64
DEFAULT_WINDOW_SIZE = 256
#: The kernel's windows (kernel_chunk_gated_delta_rule) at the default size hold this many
#: tokens across the batch: one row 1,024 tokens a window, four rows 256, as before. The kernel's
#: values are the same bits at any window (out and every gradient torch.equal from 256 to 4,096
#: tokens, 1 and 4 rows, 285 to 2,048 tokens, Qwen3.8-27B's heads, RTX 4090); fewer windows are
#: fewer launches of the same work: one row of 2,048 tokens 17.4 ms forward and backward at 256,
#: 9.7 at 1,024; of 600 tokens 7.2 ms and 3.1. No more workspace than four rows at 256 held.
KERNEL_WINDOW_TOKENS = 1024

#: What a call keeps for its backward inside ``keeping_forward``, in tokens across its rows
#: (its last windows', whole): at the 27B's heads about 200 MiB a 1,024 tokens.
KEEP_TOKENS = 2048

#: Inside ``keeping_forward`` (a rematerialization whose backward follows at once: block-major's
#: per-layer recompute), a kernel call with grad keeps its last window's preparation and states
#: for its backward instead of the backward computing them again (the same values). Outside, as
#: before: a forward that holds many layers' activations keeps none.
_KEEPING = [0]

#: The kernels' products: False (precision "full", the default) multiplies every fp32 product in
#: fp16 thirds (three tensor-core dots, fp32-accurate); True (precision "fast", opt-in) one dot of
#: the power-of-two scaled fp16 halves with fp32 sums (tf32 where "full" uses the FMA units):
#: bf16-level error, still deterministic. Set by ``set_precision``; the probe always checks
#: the full-precision kernels.
_ONE = [False]


def set_precision(precision: str) -> None:
    """The kernels' arithmetic for the calls that follow: "full" or "fast" (``_ONE``)."""
    if precision not in ("full", "fast"):
        raise ValueError(f"precision must be 'full' or 'fast', not {precision!r}")
    _ONE[0] = precision == "fast"


@contextlib.contextmanager
def keeping_forward():
    """Kernel calls with grad keep their last window's forward for their backward (above)."""
    _KEEPING[0] += 1
    try:
        yield
    finally:
        _KEEPING[0] -= 1


# Tolerances for Stage 2 fp32 kernels against the exact reference.
FWD_ATOL_FP32 = 1e-4
FWD_RTOL_FP32 = 1e-3
BWD_ATOL_FP32 = 5e-4
BWD_RTOL_FP32 = 2e-3
MIXED_ATOL_BF16 = 2e-2
MIXED_RTOL_BF16 = 2e-2

_PATCH_ATTR = "_poros_linear_attn_patch"
_PROBE_PREFIX = "PROBE_RESULT_JSON:"

# Cached per-(device_index, chunk_size) probe records.
_PROBE_CACHE: dict[tuple[int, int], dict[str, Any]] = {}

# Lazily built kernel bundle so CPU environments without the kernel compiler work.
_KERNELS: dict[str, Any] | None = None
_KERNELS_ERR: str | None = None


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def _apply_activation(x: torch.Tensor, activation: str | None) -> torch.Tensor:
    if activation is None:
        return x
    if activation in ("silu", "swish"):
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "relu":
        return F.relu(x)
    from transformers.activations import ACT2FN

    return ACT2FN[activation](x)


def _validate_window(chunk_size: int, window_size: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if window_size < chunk_size or window_size % chunk_size != 0:
        raise ValueError(
            f"window_size ({window_size}) must be a positive multiple of chunk_size ({chunk_size})"
        )


def _window_bounds(
    seq_len: int, window_size: int, chunk_size: int
) -> list[tuple[int, int]]:
    """Partition ``[0, seq_len)`` into chunk-aligned windows.

    When ``window_size >= 2 * chunk_size`` and the final tail would hold only one
    chunk (``<= chunk_size`` tokens), rebalance the last two windows so every window
    holds at least two chunks. That avoids a single-chunk reduction-order change in
    the reference backward while keeping peak window size bounded by ``window_size``
    whenever ``window_size >= 3 * chunk_size``.
    """
    if seq_len <= 0:
        return []
    bounds = [(s, min(s + window_size, seq_len)) for s in range(0, seq_len, window_size)]
    if len(bounds) >= 2 and window_size >= 2 * chunk_size:
        last_s, last_e = bounds[-1]
        if last_e - last_s <= chunk_size:
            prev_s, prev_e = bounds[-2]
            if prev_e - prev_s >= 3 * chunk_size:
                split = prev_e - chunk_size
                bounds[-2] = (prev_s, split)
                bounds[-1] = (split, last_e)
            else:
                bounds[-2] = (prev_s, last_e)
                bounds.pop()
    return bounds


def _alloc_bht_zeros(x: torch.Tensor) -> torch.Tensor:
    """Allocate zeros matching the reference input-gradient layout (contiguous [B, H, T, ...] transposed)."""  # noqa: E501
    return torch.zeros_like(
        x.transpose(1, 2), memory_format=torch.contiguous_format
    ).transpose(1, 2)


def _alloc_bht_empty(x: torch.Tensor) -> torch.Tensor:
    """Allocate uninitialized storage matching the reference input-gradient layout."""
    return torch.empty_like(
        x.transpose(1, 2), memory_format=torch.contiguous_format
    ).transpose(1, 2)


def _alloc_bht_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    """``_alloc_bht_empty`` of ``x`` [B, T, h, D] repeated to ``heads`` heads (repeat_interleave):
    its gradient's layout where the kernel reads x at h // (heads // h) (supports_kernel)."""
    B, T, _, D = x.shape
    return torch.empty((B, heads, T, D), dtype=x.dtype, device=x.device).transpose(1, 2)


def _sum_heads(grad: torch.Tensor, heads: int) -> torch.Tensor:
    """``grad`` [B, T, H, D] of a repeat_interleave of ``heads`` heads to H, summed back to them
    as autograd's backward of that repeat sums it (its view, then sum_to_size of the expanded
    head): the same reduction on the same layout, so the same bits."""
    B, T, H, D = grad.shape
    return grad.view(B, T, heads, H // heads, D).sum_to_size(B, T, heads, 1, D).squeeze(3)


def _alloc_bht_zeros_shape(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    perm_shape = (shape[0], shape[2], shape[1], *shape[3:])
    return torch.zeros(perm_shape, dtype=dtype, device=device).transpose(1, 2)


def reference_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact fp32 chunked gated delta rule matching the reference op-for-op."""
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1, eps=1e-6)
        key = _l2norm(key, dim=-1, eps=1e-6)
    scaling = query.shape[-1] ** -0.5
    query = query * scaling

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))

    total_sequence_length = sequence_length + pad_size
    num_chunks = total_sequence_length // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)

    strictly_upper_mask = torch.ones(
        chunk_size, chunk_size, dtype=torch.bool, device=query.device
    ).triu(1)

    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    pairwise_decay = pairwise_decay.exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(
        ut_system, v_beta, upper=False, unitriangular=True
    )
    k_cumdecay = torch.linalg.solve_triangular(
        ut_system, decayed_k_beta, upper=False, unitriangular=True
    )

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            recurrent_state_shape, dtype=new_values.dtype, device=new_values.device
        )
    else:
        last_recurrent_state = initial_state.to(new_values)
    core_attn_out = torch.zeros_like(new_values)

    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        last_recurrent_state = (
            last_recurrent_state * chunk_decay[:, :, i]
            + key[:, :, i].transpose(-1, -2) @ v_new
        )

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# Stage 1 (rule-level): exact windowed autograd over the reference chunk rule
# ---------------------------------------------------------------------------


class _WindowedGatedDeltaRuleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        chunk_size: int,
        window_size: int,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
    ):
        # Preserve None for unused outputs so final-state-only backward keeps query.grad None.
        ctx.set_materialize_grads(False)
        batch_size, seq_len, _, _ = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        out = torch.empty(
            (batch_size, seq_len, num_v_heads, v_head_dim),
            dtype=query.dtype,
            device=query.device,
        )

        bounds = _window_bounds(seq_len, window_size, chunk_size)
        num_windows = len(bounds)
        edge_states: list[torch.Tensor] = []
        state = initial_state

        for w, (s, e) in enumerate(bounds):
            win_out, state = reference_chunk_gated_delta_rule(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                chunk_size=chunk_size,
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            out[:, s:e] = win_out
            if w + 1 < num_windows:
                assert state is not None
                edge_states.append(state)

        final_state = state if output_final_state else None
        ctx.save_for_backward(query, key, value, g, beta, initial_state, *edge_states)
        ctx.chunk_size = chunk_size
        ctx.bounds = bounds
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final_state: torch.Tensor | None):
        needs = ctx.needs_input_grad[:6]
        if not any(needs) or (grad_out is None and grad_final_state is None):
            return (None,) * 10

        saved = ctx.saved_tensors
        query, key, value, g, beta, initial_state = saved[:6]
        edge_states = saved[6:]
        chunk_size = ctx.chunk_size
        bounds = ctx.bounds
        use_l2norm = ctx.use_qk_l2norm_in_kernel
        num_windows = len(bounds)

        grad_q: torch.Tensor | None = None
        grad_k: torch.Tensor | None = None
        grad_v: torch.Tensor | None = None
        grad_g: torch.Tensor | None = None
        grad_beta: torch.Tensor | None = None
        grad_init: torch.Tensor | None = None

        grad_state = (
            grad_final_state.to(torch.float32) if grad_final_state is not None else None
        )
        # Only key/value/g/beta/initial_state affect the carried state across windows.
        need_carry_grad = any(needs[1:6])

        for w in range(num_windows - 1, -1, -1):
            s, e = bounds[w]

            if grad_out is None and grad_state is None:
                break

            win_state_in = initial_state if w == 0 else edge_states[w - 1]
            need_state_in = (w > 0 and need_carry_grad) or (
                w == 0 and needs[5] and initial_state is not None
            )

            with torch.enable_grad():
                q_w = query[:, s:e].detach().requires_grad_(needs[0])
                k_w = key[:, s:e].detach().requires_grad_(needs[1])
                v_w = value[:, s:e].detach().requires_grad_(needs[2])
                g_w = g[:, s:e].detach().requires_grad_(needs[3])
                b_w = beta[:, s:e].detach().requires_grad_(needs[4])
                s_in = (
                    win_state_in.detach().requires_grad_(need_state_in)
                    if win_state_in is not None
                    else None
                )

                win_out, win_state = reference_chunk_gated_delta_rule(
                    q_w,
                    k_w,
                    v_w,
                    g_w,
                    b_w,
                    chunk_size=chunk_size,
                    initial_state=s_in,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=use_l2norm,
                )

                outputs: list[torch.Tensor] = []
                grad_outputs: list[torch.Tensor] = []
                if grad_out is not None and win_out.requires_grad:
                    outputs.append(win_out)
                    grad_outputs.append(grad_out[:, s:e])
                if grad_state is not None and win_state is not None and win_state.requires_grad:
                    outputs.append(win_state)
                    grad_outputs.append(grad_state)

                inputs: list[torch.Tensor] = []
                tags: list[int] = []
                for idx, (flag, tensor) in enumerate(
                    (
                        (needs[0], q_w),
                        (needs[1], k_w),
                        (needs[2], v_w),
                        (needs[3], g_w),
                        (needs[4], b_w),
                        (need_state_in, s_in),
                    )
                ):
                    if flag and tensor is not None:
                        inputs.append(tensor)
                        tags.append(idx)

                if not outputs or not inputs:
                    grad_state = None
                    continue

                grads = torch.autograd.grad(
                    outputs, inputs, grad_outputs, allow_unused=True
                )

            next_grad_state: torch.Tensor | None = None
            for tag, gr in zip(tags, grads):
                if gr is None:
                    continue
                if tag == 0:
                    if grad_q is None:
                        grad_q = _alloc_bht_zeros(query)
                    grad_q[:, s:e] = gr
                elif tag == 1:
                    if grad_k is None:
                        grad_k = _alloc_bht_zeros(key)
                    grad_k[:, s:e] = gr
                elif tag == 2:
                    if grad_v is None:
                        grad_v = _alloc_bht_zeros(value)
                    grad_v[:, s:e] = gr
                elif tag == 3:
                    if grad_g is None:
                        grad_g = _alloc_bht_zeros(g)
                    grad_g[:, s:e] = gr
                elif tag == 4:
                    if grad_beta is None:
                        grad_beta = _alloc_bht_zeros(beta)
                    grad_beta[:, s:e] = gr
                elif tag == 5:
                    if w == 0:
                        grad_init = gr
                    else:
                        next_grad_state = gr
            grad_state = next_grad_state

        return (
            grad_q,
            grad_k,
            grad_v,
            grad_g,
            grad_beta,
            grad_init,
            None,
            None,
            None,
            None,
        )


def _refuse_packed(kwargs: dict[str, Any]) -> None:
    # Packed rows (several sequences in one row, split by cu_seqlens) would run as one
    # recurrence here, each sequence starting from the one before's state. The installed module
    # hands packed calls to the model's own forward; a direct caller is refused.
    if kwargs.get("cu_seqlens") is not None:
        raise ValueError(
            "this rule does not accept packed rows (cu_seqlens) because state would leak across "
            "sequences. Call the model's linear-attention layer forward")


def windowed_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact Stage 1 windowed chunked gated delta rule."""
    _validate_window(chunk_size, window_size)
    _refuse_packed(kwargs)

    batch_size, seq_len, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    if seq_len == 0:
        out = torch.empty(
            (batch_size, 0, num_v_heads, v_head_dim),
            dtype=query.dtype,
            device=query.device,
        )
        if not output_final_state:
            return out, None
        if initial_state is None:
            return out, torch.zeros(
                (batch_size, num_v_heads, k_head_dim, v_head_dim),
                dtype=torch.float32,
                device=query.device,
            )
        return out, initial_state.to(torch.float32)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (query, key, value, g, beta, initial_state)
    )
    if not needs_grad:
        # Keep no edge states when backward will not run.
        with torch.no_grad():
            out = torch.empty(
                (batch_size, seq_len, num_v_heads, v_head_dim),
                dtype=query.dtype,
                device=query.device,
            )
            state = initial_state
            for s, e in _window_bounds(seq_len, window_size, chunk_size):
                win_out, state = reference_chunk_gated_delta_rule(
                    query[:, s:e],
                    key[:, s:e],
                    value[:, s:e],
                    g[:, s:e],
                    beta[:, s:e],
                    chunk_size=chunk_size,
                    initial_state=state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                )
                out[:, s:e] = win_out
            return out, (state if output_final_state else None)

    return _WindowedGatedDeltaRuleFn.apply(
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        chunk_size,
        window_size,
        output_final_state,
        use_qk_l2norm_in_kernel,
    )


# ---------------------------------------------------------------------------
# Stage 1 (module-level): whole gated linear-attention forward in windows
# ---------------------------------------------------------------------------


def _window_conv1d(
    module: nn.Module,
    mixed_qkv: torch.Tensor,
    conv_ctx: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run depthwise causal conv1d for one window, carrying the left context across edges."""
    batch_size, conv_dim, win_len = mixed_qkv.shape
    pad = module.conv_kernel_size - 1
    conv_weight = module.conv1d.weight
    if pad > 0:
        if conv_ctx is None:
            # Window 0 uses the exact padding path of the unwindowed module.
            conv_out = F.conv1d(
                mixed_qkv.to(conv_weight.dtype),
                weight=conv_weight,
                bias=module.conv1d.bias,
                padding=pad,
                groups=conv_dim,
            )[:, :, :win_len]
            if win_len >= pad:
                next_conv_ctx: torch.Tensor | None = mixed_qkv[:, :, -pad:]
            else:
                zpad = torch.zeros(
                    (batch_size, conv_dim, pad - win_len),
                    dtype=mixed_qkv.dtype,
                    device=mixed_qkv.device,
                )
                next_conv_ctx = torch.cat([zpad, mixed_qkv], dim=-1)
        else:
            x_ext = torch.cat([conv_ctx, mixed_qkv], dim=-1)
            next_conv_ctx = x_ext[:, :, -pad:]
            conv_out = F.conv1d(
                x_ext.to(conv_weight.dtype),
                weight=conv_weight,
                bias=module.conv1d.bias,
                padding=0,
                groups=conv_dim,
            )
    else:
        next_conv_ctx = None
        conv_out = F.conv1d(
            mixed_qkv.to(conv_weight.dtype),
            weight=conv_weight,
            bias=module.conv1d.bias,
            padding=0,
            groups=conv_dim,
        )
    return conv_out, next_conv_ctx


def _module_window_step(
    module: nn.Module,
    h_w: torch.Tensor,
    mask_w: torch.Tensor | None,
    state: torch.Tensor | None,
    conv_ctx: torch.Tensor | None,
    rule_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    chunk_size: int,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if mask_w is not None:
        dtype = h_w.dtype
        h_w = (h_w * mask_w[:, :, None]).to(dtype)

    batch_size, win_len, _ = h_w.shape
    mixed_qkv = module.in_proj_qkv(h_w).transpose(1, 2)
    z = module.in_proj_z(h_w).reshape(batch_size, win_len, -1, module.head_v_dim)
    b = module.in_proj_b(h_w)
    a = module.in_proj_a(h_w)

    conv_out, next_conv_ctx = _window_conv1d(module, mixed_qkv, conv_ctx)
    conv_out = _apply_activation(conv_out, module.activation)
    mixed_qkv_act = conv_out.to(mixed_qkv.dtype).transpose(1, 2)

    query, key, value = torch.split(
        mixed_qkv_act, [module.key_dim, module.key_dim, module.value_dim], dim=-1
    )
    query = query.reshape(batch_size, win_len, -1, module.head_k_dim)
    key = key.reshape(batch_size, win_len, -1, module.head_k_dim)
    value = value.reshape(batch_size, win_len, -1, module.head_v_dim)

    beta = b.sigmoid()
    g = -module.A_log.float().exp() * F.softplus(a.float() + module.dt_bias)
    repeat_factor = module.num_v_heads // module.num_k_heads
    if repeat_factor > 1:
        query = query.repeat_interleave(repeat_factor, dim=2)
        key = key.repeat_interleave(repeat_factor, dim=2)

    eff_window = max(window_size, ((win_len + chunk_size - 1) // chunk_size) * chunk_size)
    core_attn_out, next_state = rule_fn(
        query,
        key,
        value,
        g=g,
        beta=beta,
        chunk_size=chunk_size,
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        window_size=eff_window,
    )

    core_attn_out = core_attn_out.reshape(-1, module.head_v_dim)
    z = z.reshape(-1, module.head_v_dim)
    core_attn_out = module.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, win_len, -1)
    out_w = module.out_proj(core_attn_out)
    assert next_state is not None
    return out_w, next_state, next_conv_ctx


class _ModuleWindowedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None,
        module: nn.Module,
        rule_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
        window_size: int,
        chunk_size: int,
        *params: torch.Tensor,
    ):
        ctx.set_materialize_grads(False)
        batch_size, seq_len, _ = hidden_states.shape
        bounds = _window_bounds(seq_len, window_size, chunk_size)
        num_windows = len(bounds)
        pad = module.conv_kernel_size - 1

        edge_states: list[torch.Tensor] = []
        edge_conv_ctxs: list[torch.Tensor] = []
        state: torch.Tensor | None = None
        conv_ctx: torch.Tensor | None = None
        out: torch.Tensor | None = None

        for w, (s, e) in enumerate(bounds):
            mask_w = attention_mask[:, s:e] if attention_mask is not None else None
            out_w, state, next_conv_ctx = _module_window_step(
                module,
                hidden_states[:, s:e],
                mask_w,
                state,
                conv_ctx,
                rule_fn,
                chunk_size,
                window_size,
            )
            if out is None:
                out = torch.empty(
                    (batch_size, seq_len, out_w.shape[-1]),
                    dtype=out_w.dtype,
                    device=out_w.device,
                )
            out[:, s:e] = out_w
            if w + 1 < num_windows:
                edge_states.append(state)
                if pad > 0 and next_conv_ctx is not None:
                    # Clone so the saved slice does not pin the full window's conv buffer.
                    conv_ctx = next_conv_ctx.contiguous().clone()
                    edge_conv_ctxs.append(conv_ctx)
                else:
                    conv_ctx = None

        assert out is not None
        ctx.save_for_backward(
            hidden_states, attention_mask, *params, *edge_states, *edge_conv_ctxs
        )
        ctx.module = module
        ctx.rule_fn = rule_fn
        ctx.window_size = window_size
        ctx.chunk_size = chunk_size
        ctx.bounds = bounds
        ctx.num_params = len(params)
        ctx.num_edges = len(edge_states)
        ctx.has_conv_ctx = pad > 0

        dev_type = hidden_states.device.type
        ctx.autocast_device = dev_type
        if dev_type == "cuda":
            ctx.autocast_enabled = torch.is_autocast_enabled()
            ctx.autocast_dtype = torch.get_autocast_gpu_dtype()
        elif dev_type == "cpu":
            ctx.autocast_enabled = torch.is_autocast_cpu_enabled()
            ctx.autocast_dtype = torch.get_autocast_cpu_dtype()
        else:
            ctx.autocast_enabled = False
            ctx.autocast_dtype = None
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        num_params = ctx.num_params
        needs = ctx.needs_input_grad
        need_hidden = needs[0]
        req_param_indices = [i for i in range(num_params) if needs[6 + i]]

        if grad_out is None or (not need_hidden and not req_param_indices):
            return (None,) * (6 + num_params)

        saved = ctx.saved_tensors
        hidden_states = saved[0]
        attention_mask = saved[1]
        params = saved[2 : 2 + num_params]
        edge_states = saved[2 + num_params : 2 + num_params + ctx.num_edges]
        edge_conv_ctxs = saved[2 + num_params + ctx.num_edges :]

        module = ctx.module
        rule_fn = ctx.rule_fn
        window_size = ctx.window_size
        chunk_size = ctx.chunk_size
        bounds = ctx.bounds
        num_windows = len(bounds)
        has_conv_ctx = ctx.has_conv_ctx
        pad = module.conv_kernel_size - 1
        batch_size, seq_len, _ = hidden_states.shape
        conv_weight = module.conv1d.weight
        repeat_factor = module.num_v_heads // module.num_k_heads

        # Map required parameters by object identity so tensor __eq__ is never invoked.
        req_id_to_idx: dict[int, int] = {id(params[i]): i for i in req_param_indices}

        def _req_of(submod: nn.Module) -> list[torch.Tensor]:
            return [p for p in submod.parameters() if id(p) in req_id_to_idx]

        out_params = _req_of(module.out_proj)
        norm_params = _req_of(module.norm)
        conv_params = _req_of(module.conv1d)
        qkv_params = _req_of(module.in_proj_qkv)
        z_params = _req_of(module.in_proj_z)
        b_params = _req_of(module.in_proj_b)
        a_params = _req_of(module.in_proj_a)
        gate_params = [
            p for p in (module.A_log, module.dt_bias) if id(p) in req_id_to_idx
        ]

        need_p_out = bool(out_params)
        need_p_norm = bool(norm_params)
        need_p_conv = bool(conv_params)
        # Assemble full-sequence transient inputs only for submodules with trainable params
        # so their parameter reductions match the unwindowed module bitwise, while frozen
        # submodules keep purely window-sized backward memory.
        need_top_full = bool(
            qkv_params or z_params or b_params or a_params or conv_params or gate_params
        )
        need_mq_top = bool(qkv_params) or need_hidden
        need_z_top = bool(z_params) or need_hidden
        need_b_top = bool(b_params) or need_hidden
        need_a_top = bool(a_params) or bool(gate_params) or need_hidden

        param_grads: list[torch.Tensor | None] = [None] * num_params
        grad_hidden: torch.Tensor | None = (
            torch.zeros_like(hidden_states) if (need_hidden and not need_top_full) else None
        )

        # Transient full-T buffers allocated lazily only for active trainable groups.
        full_normed: torch.Tensor | None = None
        full_core: torch.Tensor | None = None
        full_z: torch.Tensor | None = None
        full_d_normed: torch.Tensor | None = None
        full_mixed_qkv_raw: torch.Tensor | None = None
        full_d_mq_act: torch.Tensor | None = None
        full_d_mq_raw: torch.Tensor | None = None
        full_dz: torch.Tensor | None = None
        full_dbeta: torch.Tensor | None = None
        full_dg: torch.Tensor | None = None

        grad_state: torch.Tensor | None = None
        # Right-boundary conv output gradients (pad tokens) carried from window w+1 to w
        # so the depthwise conv backward uses the exact same tap summation order at window edges.
        d_conv_out_right: torch.Tensor | None = None

        autocast_ctx = (
            torch.amp.autocast(
                ctx.autocast_device,
                enabled=ctx.autocast_enabled,
                dtype=ctx.autocast_dtype,
            )
            if ctx.autocast_device in ("cuda", "cpu")
            else contextlib.nullcontext()
        )

        for w in range(num_windows - 1, -1, -1):
            s, e = bounds[w]
            win_len = e - s
            mask_w = attention_mask[:, s:e] if attention_mask is not None else None
            state_in = edge_states[w - 1] if w > 0 else None
            conv_in = edge_conv_ctxs[w - 1] if (w > 0 and has_conv_ctx) else None
            eff_window = max(
                window_size, ((win_len + chunk_size - 1) // chunk_size) * chunk_size
            )

            with autocast_ctx:
                if not need_top_full and need_hidden:
                    with torch.enable_grad():
                        h_w_in = hidden_states[:, s:e].detach().requires_grad_(True)
                        h_w_eff = (
                            (h_w_in * mask_w[:, :, None]).to(h_w_in.dtype)
                            if mask_w is not None
                            else h_w_in
                        )
                        # Preserve forward creation order (qkv, z, b, a) for autograd reduction
                        # order.
                        mq_raw_top = module.in_proj_qkv(h_w_eff).transpose(1, 2)
                        z_top = module.in_proj_z(h_w_eff).reshape(
                            batch_size, win_len, -1, module.head_v_dim
                        )
                        b_top = module.in_proj_b(h_w_eff)
                        a_top = module.in_proj_a(h_w_eff)
                        beta_top = b_top.sigmoid()
                        g_top = -module.A_log.float().exp() * F.softplus(
                            a_top.float() + module.dt_bias
                        )
                    mq_raw_w = mq_raw_top.detach()
                    z_w = z_top.detach()
                    beta_w = beta_top.detach()
                    g_w = g_top.detach()
                else:
                    h_w_in = None
                    mq_raw_top = z_top = beta_top = g_top = None
                    with torch.no_grad():
                        h_w_raw = hidden_states[:, s:e]
                        h_w_eff = (
                            (h_w_raw * mask_w[:, :, None]).to(h_w_raw.dtype)
                            if mask_w is not None
                            else h_w_raw
                        )
                        mq_raw_w = module.in_proj_qkv(h_w_eff).transpose(1, 2)
                        z_w = module.in_proj_z(h_w_eff).reshape(
                            batch_size, win_len, -1, module.head_v_dim
                        )
                        b_w = module.in_proj_b(h_w_eff)
                        a_w = module.in_proj_a(h_w_eff)
                        beta_w = b_w.sigmoid()
                        g_w = -module.A_log.float().exp() * F.softplus(
                            a_w.float() + module.dt_bias
                        )

                with torch.no_grad():
                    conv_out_w, _ = _window_conv1d(module, mq_raw_w, conv_in)
                    if need_p_conv:
                        mq_act_w = (
                            _apply_activation(conv_out_w, module.activation)
                            .to(mq_raw_w.dtype)
                            .transpose(1, 2)
                        )
                    else:
                        mq_act_w = None

                # Block 1: recompute rule + norm + out_proj input grad for window w.
                with torch.enable_grad():
                    if need_p_conv:
                        assert mq_act_w is not None
                        leaf_conv = mq_act_w.detach().requires_grad_(True)
                        mq_act_cur = leaf_conv
                    else:
                        leaf_conv = conv_out_w.detach().requires_grad_(True)
                        mq_act_cur = (
                            _apply_activation(leaf_conv, module.activation)
                            .to(mq_raw_w.dtype)
                            .transpose(1, 2)
                        )

                    q_w, k_w, v_w = torch.split(
                        mq_act_cur,
                        [module.key_dim, module.key_dim, module.value_dim],
                        dim=-1,
                    )
                    q_w = q_w.reshape(batch_size, win_len, -1, module.head_k_dim)
                    k_w = k_w.reshape(batch_size, win_len, -1, module.head_k_dim)
                    v_w = v_w.reshape(batch_size, win_len, -1, module.head_v_dim)
                    if repeat_factor > 1:
                        q_w = q_w.repeat_interleave(repeat_factor, dim=2)
                        k_w = k_w.repeat_interleave(repeat_factor, dim=2)

                    z_leaf = z_w.detach().requires_grad_(True)
                    beta_leaf = beta_w.detach().requires_grad_(True)
                    g_leaf = g_w.detach().requires_grad_(True)
                    s_in = (
                        state_in.detach().requires_grad_(True)
                        if state_in is not None
                        else None
                    )

                    core_w, next_state = rule_fn(
                        q_w,
                        k_w,
                        v_w,
                        g=g_leaf,
                        beta=beta_leaf,
                        chunk_size=chunk_size,
                        initial_state=s_in,
                        output_final_state=True,
                        use_qk_l2norm_in_kernel=True,
                        window_size=eff_window,
                    )
                    normed_w = module.norm(
                        core_w.reshape(-1, module.head_v_dim),
                        z_leaf.reshape(-1, module.head_v_dim),
                    ).reshape(batch_size, win_len, -1)

                    normed_leaf = normed_w.detach().requires_grad_(True)
                    out_w = module.out_proj(normed_leaf)
                    (d_normed_w,) = torch.autograd.grad(
                        out_w, normed_leaf, grad_out[:, s:e]
                    )

                    b1_outputs: list[torch.Tensor] = [normed_w]
                    b1_grad_outputs: list[torch.Tensor] = [d_normed_w]
                    if (
                        grad_state is not None
                        and next_state is not None
                        and next_state.requires_grad
                    ):
                        b1_outputs.append(next_state)
                        b1_grad_outputs.append(grad_state)

                    b1_inputs: list[torch.Tensor] = [
                        leaf_conv,
                        z_leaf,
                        beta_leaf,
                        g_leaf,
                    ]
                    if s_in is not None:
                        b1_inputs.append(s_in)

                    b1_grads = torch.autograd.grad(
                        b1_outputs, b1_inputs, b1_grad_outputs, allow_unused=True
                    )

                d_leaf_conv = b1_grads[0]
                d_z_w = b1_grads[1]
                d_beta_w = b1_grads[2]
                d_g_w = b1_grads[3]
                grad_state = b1_grads[4] if s_in is not None else None

                if need_p_out:
                    if full_normed is None:
                        full_normed = torch.empty(
                            (batch_size, seq_len, normed_w.shape[-1]),
                            dtype=normed_w.dtype,
                            device=normed_w.device,
                        )
                    full_normed[:, s:e] = normed_w.detach()

                if need_p_norm:
                    if full_core is None:
                        full_core = torch.empty(
                            (batch_size, seq_len, module.num_v_heads, module.head_v_dim),
                            dtype=core_w.dtype,
                            device=core_w.device,
                        )
                        full_z = torch.empty(
                            (batch_size, seq_len, module.num_v_heads, module.head_v_dim),
                            dtype=z_w.dtype,
                            device=z_w.device,
                        )
                        full_d_normed = torch.empty(
                            (batch_size, seq_len, d_normed_w.shape[-1]),
                            dtype=d_normed_w.dtype,
                            device=d_normed_w.device,
                        )
                    assert full_z is not None and full_d_normed is not None
                    full_core[:, s:e] = core_w.detach()
                    full_z[:, s:e] = z_w
                    full_d_normed[:, s:e] = d_normed_w

                # Block 2: conv1d backward (exact boundary-carried when conv1d is frozen).
                if need_p_conv:
                    if full_mixed_qkv_raw is None:
                        full_mixed_qkv_raw = torch.empty(
                            (batch_size, mq_raw_w.shape[1], seq_len),
                            dtype=mq_raw_w.dtype,
                            device=mq_raw_w.device,
                        )
                        full_d_mq_act = torch.empty(
                            (batch_size, seq_len, mq_raw_w.shape[1]),
                            dtype=mq_raw_w.dtype,
                            device=mq_raw_w.device,
                        )
                    assert full_d_mq_act is not None
                    full_mixed_qkv_raw[:, :, s:e] = mq_raw_w
                    if d_leaf_conv is None:
                        full_d_mq_act[:, s:e].zero_()
                    else:
                        full_d_mq_act[:, s:e] = d_leaf_conv
                    d_mq_raw_w: torch.Tensor | None = None
                elif need_mq_top:
                    conv_dim = mq_raw_w.shape[1]
                    d_conv_w = (
                        d_leaf_conv
                        if d_leaf_conv is not None
                        else torch.zeros_like(conv_out_w)
                    )
                    if pad > 0:
                        d_right = (
                            d_conv_out_right
                            if d_conv_out_right is not None
                            else torch.zeros(
                                (batch_size, conv_dim, pad),
                                dtype=d_conv_w.dtype,
                                device=d_conv_w.device,
                            )
                        )
                        d_conv_ext = torch.cat([d_conv_w, d_right], dim=-1)
                        d_conv_out_right = d_conv_ext[:, :, :pad].contiguous().clone()
                    else:
                        d_conv_ext = d_conv_w
                    with torch.enable_grad():
                        x_zero = torch.zeros(
                            (batch_size, conv_dim, win_len),
                            dtype=conv_weight.dtype,
                            device=d_conv_w.device,
                            requires_grad=True,
                        )
                        y_zero = F.conv1d(
                            x_zero,
                            weight=conv_weight.detach(),
                            bias=None,
                            padding=pad,
                            groups=conv_dim,
                        )
                        (d_mq_raw_w,) = torch.autograd.grad(y_zero, x_zero, d_conv_ext)
                    if d_mq_raw_w.dtype != mq_raw_w.dtype:
                        d_mq_raw_w = d_mq_raw_w.to(mq_raw_w.dtype)
                else:
                    d_mq_raw_w = None

                # Block 3: either finish window grad_hidden locally (frozen top) or stash for
                # a single full-sequence exact pass over the trainable top submodules.
                if not need_top_full:
                    if need_hidden:
                        assert (
                            h_w_in is not None
                            and mq_raw_top is not None
                            and z_top is not None
                            and beta_top is not None
                            and g_top is not None
                            and d_mq_raw_w is not None
                            and grad_hidden is not None
                        )
                        with torch.enable_grad():
                            (gh_w,) = torch.autograd.grad(
                                [mq_raw_top, z_top, beta_top, g_top],
                                [h_w_in],
                                [
                                    d_mq_raw_w,
                                    d_z_w if d_z_w is not None else torch.zeros_like(z_top),
                                    (
                                        d_beta_w
                                        if d_beta_w is not None
                                        else torch.zeros_like(beta_top)
                                    ),
                                    d_g_w if d_g_w is not None else torch.zeros_like(g_top),
                                ],
                                allow_unused=True,
                            )
                        if gh_w is not None:
                            grad_hidden[:, s:e] = gh_w
                else:
                    if need_mq_top and not need_p_conv:
                        assert d_mq_raw_w is not None
                        if full_d_mq_raw is None:
                            full_d_mq_raw = torch.empty(
                                (batch_size, mq_raw_w.shape[1], seq_len),
                                dtype=d_mq_raw_w.dtype,
                                device=d_mq_raw_w.device,
                            )
                        full_d_mq_raw[:, :, s:e] = d_mq_raw_w
                    if need_z_top:
                        if full_dz is None:
                            full_dz = torch.empty(
                                (batch_size, seq_len, module.num_v_heads, module.head_v_dim),
                                dtype=z_w.dtype,
                                device=z_w.device,
                            )
                        if d_z_w is None:
                            full_dz[:, s:e].zero_()
                        else:
                            full_dz[:, s:e] = d_z_w
                    if need_b_top:
                        if full_dbeta is None:
                            full_dbeta = _alloc_bht_zeros_shape(
                                (batch_size, seq_len, module.num_v_heads),
                                beta_w.dtype,
                                beta_w.device,
                            )
                        if d_beta_w is not None:
                            full_dbeta[:, s:e] = d_beta_w
                    if need_a_top:
                        if full_dg is None:
                            full_dg = _alloc_bht_zeros_shape(
                                (batch_size, seq_len, module.num_v_heads),
                                g_w.dtype,
                                g_w.device,
                            )
                        if d_g_w is not None:
                            full_dg[:, s:e] = d_g_w

        # Post-window exact full-sequence parameter backward passes.
        with torch.enable_grad(), autocast_ctx:
            if need_p_out:
                assert full_normed is not None
                out_f = module.out_proj(full_normed.detach())
                grads_out = torch.autograd.grad(
                    out_f, out_params, grad_out, allow_unused=True
                )
                for p, g_p in zip(out_params, grads_out):
                    param_grads[req_id_to_idx[id(p)]] = g_p
                del full_normed, out_f

            if need_p_norm:
                assert (
                    full_core is not None
                    and full_z is not None
                    and full_d_normed is not None
                )
                n_f = module.norm(
                    full_core.detach().reshape(-1, module.head_v_dim),
                    full_z.detach().reshape(-1, module.head_v_dim),
                )
                grads_norm = torch.autograd.grad(
                    n_f,
                    norm_params,
                    full_d_normed.reshape(-1, module.head_v_dim),
                    allow_unused=True,
                )
                for p, g_p in zip(norm_params, grads_norm):
                    param_grads[req_id_to_idx[id(p)]] = g_p
                del full_core, full_z, full_d_normed, n_f

            if need_p_conv:
                assert full_mixed_qkv_raw is not None and full_d_mq_act is not None
                mq_raw_leaf = full_mixed_qkv_raw.detach().requires_grad_(need_mq_top)
                c_out = F.conv1d(
                    mq_raw_leaf.to(conv_weight.dtype),
                    weight=conv_weight,
                    bias=module.conv1d.bias,
                    padding=pad,
                    groups=mq_raw_leaf.shape[1],
                )[:, :, :seq_len]
                c_act = _apply_activation(c_out, module.activation).to(mq_raw_leaf.dtype)
                conv_inputs: list[torch.Tensor] = list(conv_params)
                if need_mq_top:
                    conv_inputs.append(mq_raw_leaf)
                grads_conv = torch.autograd.grad(
                    c_act,
                    conv_inputs,
                    full_d_mq_act.transpose(1, 2),
                    allow_unused=True,
                )
                for p, g_p in zip(conv_params, grads_conv[: len(conv_params)]):
                    param_grads[req_id_to_idx[id(p)]] = g_p
                if need_mq_top:
                    full_d_mq_raw = grads_conv[-1]
                del full_mixed_qkv_raw, full_d_mq_act, c_out, c_act

            if need_top_full:
                h_in = hidden_states.detach().requires_grad_(need_hidden)
                h_eff = (
                    (h_in * attention_mask[:, :, None]).to(h_in.dtype)
                    if attention_mask is not None
                    else h_in
                )
                # Keep exact forward creation order (qkv, z, b, a, sigmoid, gate) so autograd
                # executes backward nodes and accumulates into h_in in the exact plain order.
                mq_f = module.in_proj_qkv(h_eff).transpose(1, 2) if need_mq_top else None
                z_f = (
                    module.in_proj_z(h_eff).reshape(
                        batch_size, seq_len, -1, module.head_v_dim
                    )
                    if need_z_top
                    else None
                )
                b_f = module.in_proj_b(h_eff) if need_b_top else None
                a_f = module.in_proj_a(h_eff) if need_a_top else None
                beta_f = b_f.sigmoid() if b_f is not None else None
                g_f = (
                    -module.A_log.float().exp() * F.softplus(a_f.float() + module.dt_bias)
                    if a_f is not None
                    else None
                )

                top_outputs: list[torch.Tensor] = []
                top_grad_outputs: list[torch.Tensor] = []
                if mq_f is not None and full_d_mq_raw is not None:
                    top_outputs.append(mq_f)
                    top_grad_outputs.append(full_d_mq_raw)
                if z_f is not None and full_dz is not None:
                    top_outputs.append(z_f)
                    top_grad_outputs.append(full_dz)
                if beta_f is not None and full_dbeta is not None:
                    top_outputs.append(beta_f)
                    top_grad_outputs.append(full_dbeta)
                if g_f is not None and full_dg is not None:
                    top_outputs.append(g_f)
                    top_grad_outputs.append(full_dg)

                top_params = qkv_params + z_params + b_params + a_params + gate_params
                top_inputs: list[torch.Tensor] = (
                    ([h_in] if need_hidden else []) + top_params
                )
                if top_outputs and top_inputs:
                    top_grads = torch.autograd.grad(
                        top_outputs, top_inputs, top_grad_outputs, allow_unused=True
                    )
                    offset = 0
                    if need_hidden:
                        grad_hidden = top_grads[0]
                        offset = 1
                    for p, g_p in zip(top_params, top_grads[offset:]):
                        param_grads[req_id_to_idx[id(p)]] = g_p

        return (grad_hidden, None, None, None, None, None, *param_grads)


def windowed_gated_delta_net_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    rule_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]] | None = None,
) -> torch.Tensor:
    """Run the full gated linear-attention module path in windows of ``window_size``."""
    _validate_window(chunk_size, window_size)
    if rule_fn is None:
        rule_fn = reference_chunk_gated_delta_rule

    batch_size, seq_len, _ = hidden_states.shape
    if seq_len == 0:
        return torch.empty(
            (batch_size, 0, module.hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )

    params = tuple(module.parameters())
    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad or any(p.requires_grad for p in params)
    )
    if not needs_grad:
        with torch.no_grad():
            pad = module.conv_kernel_size - 1
            state: torch.Tensor | None = None
            conv_ctx: torch.Tensor | None = None
            out: torch.Tensor | None = None
            for s, e in _window_bounds(seq_len, window_size, chunk_size):
                mask_w = attention_mask[:, s:e] if attention_mask is not None else None
                out_w, state, next_conv_ctx = _module_window_step(
                    module,
                    hidden_states[:, s:e],
                    mask_w,
                    state,
                    conv_ctx,
                    rule_fn,
                    chunk_size,
                    window_size,
                )
                if out is None:
                    out = torch.empty(
                        (batch_size, seq_len, out_w.shape[-1]),
                        dtype=out_w.dtype,
                        device=out_w.device,
                    )
                out[:, s:e] = out_w
                if pad > 0 and next_conv_ctx is not None:
                    conv_ctx = next_conv_ctx.contiguous().clone()
                else:
                    conv_ctx = None
            assert out is not None
            return out

    return _ModuleWindowedFn.apply(
        hidden_states,
        attention_mask,
        module,
        rule_fn,
        window_size,
        chunk_size,
        *params,
    )


# ---------------------------------------------------------------------------
# Stage 2: deterministic fp32 fused GPU kernels (lazy-loaded)
# ---------------------------------------------------------------------------


def _choose_tile_dims(dk: int, dv: int) -> tuple[int, int, int, int]:
    """Select tile sizes keeping shared memory <= 24 KiB and register spills minimal.

    Returns ``(bk, num_k_tiles, bv_rec, bv_mat)`` where ``bk`` is 16 (for ``dk <= 16``)
    or 32 (up to 4 tiles for ``dk <= 128``), ``bv_rec`` is 16 for register-resident
    state sweeps, and ``bv_mat`` is 16 or 32 for chunk-parallel matmuls.
    """
    if dk <= 16:
        bk, num_k_tiles = 16, 1
    else:
        bk = 32
        num_k_tiles = (dk + 31) // 32
    bv_rec = 16
    bv_mat = 16 if dv <= 16 else 32
    return bk, num_k_tiles, bv_rec, bv_mat


def _load_kernels() -> dict[str, Any]:
    global _KERNELS, _KERNELS_ERR
    if _KERNELS is not None:
        return _KERNELS
    if _KERNELS_ERR is not None:
        raise RuntimeError(_KERNELS_ERR)

    try:
        import triton
        import triton.language as tl
    except Exception as exc:
        _KERNELS_ERR = f"Triton kernel runtime failed to load: {type(exc).__name__}: {exc}"
        raise RuntimeError(_KERNELS_ERR) from exc

    # Kernels evaluate deferred annotations and helper names through module globals.
    globals()["triton"] = triton
    globals()["tl"] = tl

    @triton.jit
    def _cast_for_ptr(vals, ptr, CAST: tl.constexpr):
        # One return statement: the compiler rejects returns of different types.
        if CAST:
            out = vals.to(ptr.dtype.element_ty, fp_downcast_rounding="rtne")
        else:
            out = vals
        return out

    @triton.jit
    def _inv_unit_tril_16(L_blk):
        offs = tl.arange(0, 16)
        T = tl.where(offs[:, None] > offs[None, :], -L_blk, 0.0)
        for i in range(1, 16):
            row_mask = offs == i
            row_i = tl.sum(tl.where(row_mask[:, None], T, 0.0), axis=0)
            upd = row_i + tl.sum(row_i[:, None] * T, axis=0)
            T = tl.where(row_mask[:, None], upd[None, :], T)
        return tl.where(offs[:, None] == offs[None, :], 1.0, T)

    @triton.jit
    def _load_blk16(base_ptr, br: tl.constexpr, bc: tl.constexpr):
        r = br * 16 + tl.arange(0, 16)
        c = bc * 16 + tl.arange(0, 16)
        return tl.load(base_ptr + r[:, None] * 64 + c[None, :])

    @triton.jit
    def _store_blk16(base_ptr, br: tl.constexpr, bc: tl.constexpr, val):
        r = br * 16 + tl.arange(0, 16)
        c = bc * 16 + tl.arange(0, 16)
        tl.store(base_ptr + r[:, None] * 64 + c[None, :], val)

    @triton.jit
    def _load_state_tile(
        base_ptr, k_start: tl.constexpr, offs_k, offs_v, Dk, Dv, v_mask
    ):
        k_idx = k_start + offs_k
        mask = (k_idx[:, None] < Dk) & v_mask[None, :]
        off = k_idx[:, None].to(tl.int64) * Dv + offs_v[None, :]
        return tl.load(base_ptr + off, mask=mask, other=0.0).to(tl.float32)

    @triton.jit
    def _store_state_tile(
        base_ptr, k_start: tl.constexpr, offs_k, offs_v, Dk, Dv, v_mask, val
    ):
        k_idx = k_start + offs_k
        mask = (k_idx[:, None] < Dk) & v_mask[None, :]
        off = k_idx[:, None].to(tl.int64) * Dv + offs_v[None, :]
        tl.store(base_ptr + off, val, mask=mask)

    @triton.jit
    def _load_ck_tile(base_ptr, k_start: tl.constexpr, offs_c, offs_k, Dk):
        k_idx = k_start + offs_k
        mask = (offs_c[:, None] >= 0) & (k_idx[None, :] < Dk)
        off = offs_c[:, None].to(tl.int64) * Dk + k_idx[None, :]
        return tl.load(base_ptr + off, mask=mask, other=0.0)

    @triton.jit
    def _pdot(a, b, ONE: tl.constexpr):
        """An fp32 product on the FMA units (ieee); on tf32 tensor cores where ONE (one product)."""
        if ONE:
            d = tl.dot(a, b, input_precision="tf32")
        else:
            d = tl.dot(a, b, input_precision="ieee")
        return d

    @triton.jit
    def _xd1(a, b, ONE: tl.constexpr):
        """A cross term of an fp16-thirds product (a low half in it): none where ONE."""
        if ONE:
            d = tl.zeros((a.shape[0], b.shape[1]), dtype=tl.float32)
        else:
            d = tl.dot(a, b, out_dtype=tl.float32)
        return d

    @triton.jit
    def _xd2(a, b, acc, ONE: tl.constexpr):
        """The second cross term, added to ``acc``: none where ONE."""
        if not ONE:
            acc = tl.dot(a, b, acc=acc, out_dtype=tl.float32)
        return acc

    @triton.jit
    def _fp16x3_dot_core(x_hi, x_lo, y_hi, y_lo, ONE: tl.constexpr):
        d_lo = _xd1(x_hi, y_lo, ONE)
        d_lo = _xd2(x_lo, y_hi, d_lo, ONE)
        return tl.dot(x_hi, y_hi, acc=d_lo * (1.0 / 2048.0), out_dtype=tl.float32)

    @triton.jit
    def _fp16x3_split_row(x):
        xm = tl.max(tl.abs(x), axis=1)
        x_safe = tl.where(xm > 1e-34, xm, 1.0)
        x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
        x_inv = tl.where(
            xm > 1e-34,
            ((0x7F000000 - x_exp) + 0x02800000).to(tl.float32, bitcast=True),
            0.0,
        )
        x_out = tl.where(
            xm > 1e-34,
            (x_exp - 0x02800000).to(tl.float32, bitcast=True),
            0.0,
        )
        xs = x * x_inv[:, None]
        x_hi = xs.to(tl.float16, fp_downcast_rounding="rtne")
        x_lo = ((xs - x_hi.to(tl.float32)) * 2048.0).to(
            tl.float16, fp_downcast_rounding="rtne"
        )
        return x_hi, x_lo, x_out

    @triton.jit
    def _fp16x3_split_scalar(x):
        xm = tl.max(tl.abs(x))
        x_safe = tl.where(xm > 1e-34, xm, 1.0)
        x_exp = x_safe.to(tl.int32, bitcast=True) & 0x7F800000
        x_inv = tl.where(
            xm > 1e-34,
            ((0x7F000000 - x_exp) + 0x02800000).to(tl.float32, bitcast=True),
            0.0,
        )
        x_out = tl.where(
            xm > 1e-34,
            (x_exp - 0x02800000).to(tl.float32, bitcast=True),
            0.0,
        )
        xs = x * x_inv
        x_hi = xs.to(tl.float16, fp_downcast_rounding="rtne")
        x_lo = ((xs - x_hi.to(tl.float32)) * 2048.0).to(
            tl.float16, fp_downcast_rounding="rtne"
        )
        return x_hi, x_lo, x_out

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "num_k_tiles",
            "sq_b",
            "sq_t",
            "sq_h",
            "sq_d",
            "sk_b",
            "sk_t",
            "sk_h",
            "sk_d",
            "sg_b",
            "sg_t",
            "sg_h",
        ]
    )
    def _fwd_norm_g_kernel(
        q_ptr,
        k_ptr,
        g_ptr,
        q_norm_ptr,
        k_norm_ptr,
        G_ptr,
        q_inv_ptr,
        k_inv_ptr,
        T,
        N,
        H,
        Dk,
        num_k_tiles,
        sq_b,
        sq_t,
        sq_h,
        sq_d,
        sk_b,
        sk_t,
        sk_h,
        sk_d,
        sg_b,
        sg_t,
        sg_h,
        scale,
        BK: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        USE_L2NORM: tl.constexpr,
        GROUP: tl.constexpr = 1,
    ):
        # GROUP: value heads a query/key head serves (q and k of H // GROUP heads, read at head
        # h // GROUP: the model's repeat_interleave of them, without the copy).
        # Axis 2 splits q+g (0) and k (1) so k_norm finishes last (warm in L2 for gram)
        # while doubling CTA parallelism and eliminating the 2-pass reload for Dk <= 128.
        n = tl.program_id(0)
        bh = tl.program_id(1)
        pid_kind = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        t64 = t_idx.to(tl.int64)

        qk_base = chunk_idx * 64 * Dk
        c_off = offs_c[:, None].to(tl.int64) * Dk

        if pid_kind == 0:
            g = tl.load(
                g_ptr + b64 * sg_b + t64 * sg_t + h64 * sg_h, mask=t_mask, other=0.0
            ).to(tl.float32)
            lower_mask = offs_c[:, None] >= offs_c[None, :]
            # Masked reduction gives deterministic cumsum without scan lowering overhead.
            G = tl.sum(tl.where(lower_mask, g[None, :], 0.0), axis=1)
            tl.store(G_ptr + chunk_idx * 64 + offs_c, G)

            q_bh_base = q_ptr + b64 * sq_b + (h64 // GROUP) * sq_h
            if SINGLE_PASS:
                offs_k = tl.arange(0, BK)
                k_mask = offs_k < Dk
                qt = tl.load(
                    q_bh_base
                    + t64[:, None] * sq_t
                    + offs_k[None, :].to(tl.int64) * sq_d,
                    mask=t_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                if USE_L2NORM:
                    q_ss = tl.sum(qt * qt, axis=1)
                    q_inv = 1.0 / tl.sqrt(q_ss + 1e-6)
                    tl.store(q_inv_ptr + chunk_idx * 64 + offs_c, q_inv)
                    qt = qt * (q_inv * scale)[:, None]
                else:
                    qt = qt * scale
                tl.store(
                    q_norm_ptr + qk_base + c_off + offs_k[None, :],
                    qt,
                    mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                )
            else:
                if USE_L2NORM:
                    q_ss = tl.zeros((64,), dtype=tl.float32)
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        qt = tl.load(
                            q_bh_base
                            + t64[:, None] * sq_t
                            + offs_k[None, :].to(tl.int64) * sq_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        q_ss += tl.sum(qt * qt, axis=1)
                    q_inv = 1.0 / tl.sqrt(q_ss + 1e-6)
                    tl.store(q_inv_ptr + chunk_idx * 64 + offs_c, q_inv)
                    q_mult = q_inv * scale
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        qt = tl.load(
                            q_bh_base
                            + t64[:, None] * sq_t
                            + offs_k[None, :].to(tl.int64) * sq_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        tl.store(
                            q_norm_ptr + qk_base + c_off + offs_k[None, :],
                            qt * q_mult[:, None],
                            mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                        )
                else:
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        qt = tl.load(
                            q_bh_base
                            + t64[:, None] * sq_t
                            + offs_k[None, :].to(tl.int64) * sq_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        tl.store(
                            q_norm_ptr + qk_base + c_off + offs_k[None, :],
                            qt * scale,
                            mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                        )
        else:
            k_bh_base = k_ptr + b64 * sk_b + (h64 // GROUP) * sk_h
            if SINGLE_PASS:
                offs_k = tl.arange(0, BK)
                k_mask = offs_k < Dk
                kt_val = tl.load(
                    k_bh_base
                    + t64[:, None] * sk_t
                    + offs_k[None, :].to(tl.int64) * sk_d,
                    mask=t_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                if USE_L2NORM:
                    k_ss = tl.sum(kt_val * kt_val, axis=1)
                    k_inv = 1.0 / tl.sqrt(k_ss + 1e-6)
                    tl.store(k_inv_ptr + chunk_idx * 64 + offs_c, k_inv)
                    kt_val = kt_val * k_inv[:, None]
                tl.store(
                    k_norm_ptr + qk_base + c_off + offs_k[None, :],
                    kt_val,
                    mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                )
            else:
                if USE_L2NORM:
                    k_ss = tl.zeros((64,), dtype=tl.float32)
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        kt_val = tl.load(
                            k_bh_base
                            + t64[:, None] * sk_t
                            + offs_k[None, :].to(tl.int64) * sk_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        k_ss += tl.sum(kt_val * kt_val, axis=1)
                    k_inv = 1.0 / tl.sqrt(k_ss + 1e-6)
                    tl.store(k_inv_ptr + chunk_idx * 64 + offs_c, k_inv)
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        kt_val = tl.load(
                            k_bh_base
                            + t64[:, None] * sk_t
                            + offs_k[None, :].to(tl.int64) * sk_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        tl.store(
                            k_norm_ptr + qk_base + c_off + offs_k[None, :],
                            kt_val * k_inv[:, None],
                            mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                        )
                else:
                    for kt in range(0, num_k_tiles):
                        offs_k = kt * BK + tl.arange(0, BK)
                        k_mask = offs_k < Dk
                        kt_val = tl.load(
                            k_bh_base
                            + t64[:, None] * sk_t
                            + offs_k[None, :].to(tl.int64) * sk_d,
                            mask=t_mask[:, None] & k_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        tl.store(
                            k_norm_ptr + qk_base + c_off + offs_k[None, :],
                            kt_val,
                            mask=(offs_c[:, None] >= 0) & k_mask[None, :],
                        )

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "num_k_tiles",
            "sb_b",
            "sb_t",
            "sb_h",
        ]
    )
    def _fwd_gram_kernel(
        q_norm_ptr,
        k_norm_ptr,
        G_ptr,
        beta_ptr,
        M_ptr,
        L_ptr,
        T,
        N,
        H,
        Dk,
        num_k_tiles,
        sb_b,
        sb_t,
        sb_h,
        BK: tl.constexpr,
        ONE: tl.constexpr,
    ):
        # Program axis 0 separates M (0) and L (1) so only one [64, 64] accumulator is live.
        pid_kind = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        qk_base = chunk_idx * 64 * Dk
        c_off = offs_c[:, None].to(tl.int64) * Dk
        mat_base = chunk_idx * 4096
        mat_offs = offs_c[:, None] * 64 + offs_c[None, :]

        acc = tl.zeros((64, 64), dtype=tl.float32)
        if pid_kind == 0:
            for kt in range(0, num_k_tiles):
                offs_k = kt * BK + tl.arange(0, BK)
                ck_mask = (offs_c[:, None] >= 0) & (offs_k[None, :] < Dk)
                qt = tl.load(
                    q_norm_ptr + qk_base + c_off + offs_k[None, :],
                    mask=ck_mask,
                    other=0.0,
                )
                kt_val = tl.load(
                    k_norm_ptr + qk_base + c_off + offs_k[None, :],
                    mask=ck_mask,
                    other=0.0,
                )
                qh, ql, qo = _fp16x3_split_scalar(qt)
                kh, kl, ko = _fp16x3_split_scalar(kt_val)
                acc += _fp16x3_dot_core(qh, ql, tl.trans(kh), tl.trans(kl), ONE) * (
                    qo * ko
                )
            G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
            lower_mask = offs_c[:, None] >= offs_c[None, :]
            diff = G[:, None] - G[None, :]
            P = tl.where(lower_mask, tl.exp(tl.where(lower_mask, diff, 0.0)), 0.0)
            tl.store(M_ptr + mat_base + mat_offs, acc * P)
        else:
            for kt in range(0, num_k_tiles):
                offs_k = kt * BK + tl.arange(0, BK)
                ck_mask = (offs_c[:, None] >= 0) & (offs_k[None, :] < Dk)
                kt_val = tl.load(
                    k_norm_ptr + qk_base + c_off + offs_k[None, :],
                    mask=ck_mask,
                    other=0.0,
                )
                kh, kl, ko = _fp16x3_split_scalar(kt_val)
                acc += _fp16x3_dot_core(kh, kl, tl.trans(kh), tl.trans(kl), ONE) * (
                    ko * ko
                )
            t_idx = n * 64 + offs_c
            t_mask = t_idx < T
            beta = tl.load(
                beta_ptr + b64 * sb_b + t_idx.to(tl.int64) * sb_t + h64 * sb_h,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
            strict_lower_mask = offs_c[:, None] > offs_c[None, :]
            diff = G[:, None] - G[None, :]
            P = tl.where(
                strict_lower_mask,
                tl.exp(tl.where(strict_lower_mask, diff, 0.0)),
                0.0,
            )
            tl.store(
                L_ptr + mat_base + mat_offs,
                tl.where(strict_lower_mask, (acc * beta[:, None]) * P, 0.0),
            )

    @triton.jit(do_not_specialize=["N"])
    def _fwd_tril_inv_64_kernel(L_ptr, T_ptr, N):
        n = tl.program_id(0)
        bh = tl.program_id(1)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)
        L_base = L_ptr + chunk_idx * 4096
        T_base = T_ptr + chunk_idx * 4096

        # Invert all four 16x16 diagonal blocks in parallel (15 iterations instead of 60).
        offs_b = tl.arange(0, 4)
        offs_16 = tl.arange(0, 16)
        diag_r = offs_b[:, None, None] * 16 + offs_16[None, :, None]
        diag_c = offs_b[:, None, None] * 16 + offs_16[None, None, :]
        L_diag = tl.load(L_base + diag_r * 64 + diag_c)

        T4 = tl.where(offs_16[None, :, None] > offs_16[None, None, :], -L_diag, 0.0)
        for i in range(1, 16):
            row_mask = offs_16 == i
            row_i = tl.sum(tl.where(row_mask[None, :, None], T4, 0.0), axis=1)
            upd = row_i + tl.sum(row_i[:, :, None] * T4, axis=1)
            T4 = tl.where(row_mask[None, :, None], upd[:, None, :], T4)
        T4 = tl.where(offs_16[None, :, None] == offs_16[None, None, :], 1.0, T4)

        tl.store(T_base + diag_r * 64 + diag_c, T4)
        T00 = tl.sum(tl.where(offs_b[:, None, None] == 0, T4, 0.0), axis=0)
        T11 = tl.sum(tl.where(offs_b[:, None, None] == 1, T4, 0.0), axis=0)
        T22 = tl.sum(tl.where(offs_b[:, None, None] == 2, T4, 0.0), axis=0)
        T33 = tl.sum(tl.where(offs_b[:, None, None] == 3, T4, 0.0), axis=0)

        A10 = _load_blk16(L_base, 1, 0)
        A21 = _load_blk16(L_base, 2, 1)
        A32 = _load_blk16(L_base, 3, 2)

        T10 = -tl.dot(T11, tl.dot(A10, T00, input_precision="ieee"), input_precision="ieee")
        T21 = -tl.dot(T22, tl.dot(A21, T11, input_precision="ieee"), input_precision="ieee")
        T32 = -tl.dot(T33, tl.dot(A32, T22, input_precision="ieee"), input_precision="ieee")

        _store_blk16(T_base, 1, 0, T10)
        _store_blk16(T_base, 2, 1, T21)
        _store_blk16(T_base, 3, 2, T32)

        A20 = _load_blk16(L_base, 2, 0)
        A31 = _load_blk16(L_base, 3, 1)

        T20 = -tl.dot(
            tl.dot(T22, A20, input_precision="ieee")
            + tl.dot(T21, A10, input_precision="ieee"),
            T00,
            input_precision="ieee",
        )
        T31 = -tl.dot(
            tl.dot(T33, A31, input_precision="ieee")
            + tl.dot(T32, A21, input_precision="ieee"),
            T11,
            input_precision="ieee",
        )

        _store_blk16(T_base, 2, 0, T20)
        _store_blk16(T_base, 3, 1, T31)

        A30 = _load_blk16(L_base, 3, 0)
        T30 = -tl.dot(
            tl.dot(T33, A30, input_precision="ieee")
            + tl.dot(T32, A20, input_precision="ieee")
            + tl.dot(T31, A10, input_precision="ieee"),
            T00,
            input_precision="ieee",
        )
        _store_blk16(T_base, 3, 0, T30)

        offs_32 = tl.arange(0, 32)
        tl.store(
            T_base + offs_32[:, None] * 64 + (32 + offs_32[None, :]),
            tl.zeros((32, 32), dtype=tl.float32),
        )
        zeros16 = tl.zeros((16, 16), dtype=tl.float32)
        _store_blk16(T_base, 0, 1, zeros16)
        _store_blk16(T_base, 2, 3, zeros16)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dv",
            "sv_b",
            "sv_t",
            "sv_h",
            "sv_d",
            "sb_b",
            "sb_t",
            "sb_h",
        ]
    )
    def _fwd_u_kernel(
        T_ptr,
        v_ptr,
        beta_ptr,
        U_ptr,
        T,
        N,
        H,
        Dv,
        sv_b,
        sv_t,
        sv_h,
        sv_d,
        sb_b,
        sb_t,
        sb_h,
        BV: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        offs_v = pid_v * BV + tl.arange(0, BV)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        v_mask = offs_v < Dv
        t64 = t_idx.to(tl.int64)

        T_mat = tl.load(
            T_ptr + chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]
        )
        beta = tl.load(
            beta_ptr + b64 * sb_b + t64 * sb_t + h64 * sb_h, mask=t_mask, other=0.0
        ).to(tl.float32)
        v_ptrs = (
            v_ptr
            + b64 * sv_b
            + t64[:, None] * sv_t
            + h64 * sv_h
            + offs_v[None, :].to(tl.int64) * sv_d
        )
        v = tl.load(v_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0).to(
            tl.float32
        )
        U = _pdot(T_mat, v * beta[:, None], ONE)
        u_ptrs = (
            U_ptr
            + chunk_idx * 64 * Dv
            + offs_c[:, None].to(tl.int64) * Dv
            + offs_v[None, :]
        )
        tl.store(u_ptrs, U, mask=(offs_c[:, None] >= 0) & v_mask[None, :])

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "sb_b",
            "sb_t",
            "sb_h",
        ]
    )
    def _fwd_w_kernel(
        T_ptr,
        k_norm_ptr,
        G_ptr,
        beta_ptr,
        W_ptr,
        T,
        N,
        H,
        Dk,
        sb_b,
        sb_t,
        sb_h,
        BK: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        offs_k = pid_k * BK + tl.arange(0, BK)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        k_mask = offs_k < Dk
        ck_mask = (offs_c[:, None] >= 0) & k_mask[None, :]

        T_mat = tl.load(
            T_ptr + chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]
        )
        G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
        beta = tl.load(
            beta_ptr + b64 * sb_b + t_idx.to(tl.int64) * sb_t + h64 * sb_h,
            mask=t_mask,
            other=0.0,
        ).to(tl.float32)

        k_base = chunk_idx * 64 * Dk + offs_c[:, None].to(tl.int64) * Dk + offs_k[None, :]
        k_tile = tl.load(k_norm_ptr + k_base, mask=ck_mask, other=0.0)
        k_be = k_tile * (beta * tl.exp(G))[:, None]
        W = _pdot(T_mat, k_be, ONE)
        tl.store(W_ptr + k_base, W, mask=ck_mask)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "Dv",
            "so_b",
            "so_t",
            "so_h",
            "so_d",
        ]
    )
    def _fwd_recurrence_kernel(
        q_norm_ptr,
        k_norm_ptr,
        G_ptr,
        M_ptr,
        U_ptr,
        W_ptr,
        init_state_ptr,
        out_ptr,
        final_state_ptr,
        S_all_ptr,
        V_new_all_ptr,
        T,
        N,
        H,
        Dk,
        Dv,
        so_b,
        so_t,
        so_h,
        so_d,
        BK: tl.constexpr,
        BV: tl.constexpr,
        NUM_K_TILES: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr,
        WRITE_OUT: tl.constexpr,
        WRITE_FINAL_STATE: tl.constexpr,
        SAVE_STATES: tl.constexpr,
        CAST_OUT: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        bh64 = bh.to(tl.int64)

        offs_c = tl.arange(0, 64)
        offs_k = tl.arange(0, BK)
        offs_v = pid_v * BV + tl.arange(0, BV)
        v_mask = offs_v < Dv
        cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]

        if HAS_INIT_STATE:
            init_base = init_state_ptr + bh64 * Dk * Dv
            S0 = _load_state_tile(init_base, 0, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 2:
                S1 = _load_state_tile(init_base, BK, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 3:
                S2 = _load_state_tile(init_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 4:
                S3 = _load_state_tile(init_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask)
        else:
            S0 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 2:
                S1 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 3:
                S2 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 4:
                S3 = tl.zeros((BK, BV), dtype=tl.float32)

        c_v_off = offs_c[:, None].to(tl.int64) * Dv

        for n in range(0, N):
            chunk_idx = bh64 * N + n
            if HAS_INIT_STATE:
                has_S = True
            else:
                has_S = n > 0

            if SAVE_STATES:
                if has_S:
                    s_base = S_all_ptr + chunk_idx * Dk * Dv
                    _store_state_tile(s_base, 0, offs_k, offs_v, Dk, Dv, v_mask, S0)
                    if NUM_K_TILES >= 2:
                        _store_state_tile(s_base, BK, offs_k, offs_v, Dk, Dv, v_mask, S1)
                    if NUM_K_TILES >= 3:
                        _store_state_tile(
                            s_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask, S2
                        )
                    if NUM_K_TILES >= 4:
                        _store_state_tile(
                            s_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask, S3
                        )

            u_base = chunk_idx * 64 * Dv + c_v_off + offs_v[None, :]
            qk_off = chunk_idx * 64 * Dk

            if has_S:
                W_base = W_ptr + qk_off
                Q_base = q_norm_ptr + qk_off

                # Tile 0: single-scalar power-of-2 scaled fp16x3; reuse S0 split for W and Q.
                sm = tl.max(tl.abs(S0))
                s_safe = tl.where(sm > 1e-34, sm, 1.0)
                s_exp = s_safe.to(tl.int32, bitcast=True) & 0x7F800000
                s_inv = tl.where(
                    sm > 1e-34,
                    ((0x7F000000 - s_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                s_out = tl.where(
                    sm > 1e-34,
                    (s_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ss = S0 * s_inv
                S_hi = Ss.to(tl.float16, fp_downcast_rounding="rtne")
                S_lo = ((Ss - S_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                W_tile = _load_ck_tile(W_base, 0, offs_c, offs_k, Dk)
                wm = tl.max(tl.abs(W_tile))
                w_safe = tl.where(wm > 1e-34, wm, 1.0)
                w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                w_inv = tl.where(
                    wm > 1e-34,
                    ((0x7F000000 - w_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                w_out = tl.where(
                    wm > 1e-34,
                    (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ws = W_tile * w_inv
                W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )
                d_lo_ws = _xd1(W_hi, S_lo, ONE)
                d_lo_ws = _xd2(W_lo, S_hi, d_lo_ws, ONE)
                ws = tl.dot(
                    W_hi, S_hi, acc=d_lo_ws * (1.0 / 2048.0), out_dtype=tl.float32
                ) * (w_out * s_out)

                if WRITE_OUT:
                    Q_tile = _load_ck_tile(Q_base, 0, offs_c, offs_k, Dk)
                    qm = tl.max(tl.abs(Q_tile))
                    q_safe = tl.where(qm > 1e-34, qm, 1.0)
                    q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    q_inv = tl.where(
                        qm > 1e-34,
                        ((0x7F000000 - q_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    q_out = tl.where(
                        qm > 1e-34,
                        (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Qs = Q_tile * q_inv
                    Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                    Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_qs = _xd1(Q_hi, S_lo, ONE)
                    d_lo_qs = _xd2(Q_lo, S_hi, d_lo_qs, ONE)
                    O_n = tl.dot(
                        Q_hi, S_hi, acc=d_lo_qs * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (q_out * s_out)

                if NUM_K_TILES >= 2:
                    sm = tl.max(tl.abs(S1))
                    s_safe = tl.where(sm > 1e-34, sm, 1.0)
                    s_exp = s_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    s_inv = tl.where(
                        sm > 1e-34,
                        ((0x7F000000 - s_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    s_out = tl.where(
                        sm > 1e-34,
                        (s_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ss = S1 * s_inv
                    S_hi = Ss.to(tl.float16, fp_downcast_rounding="rtne")
                    S_lo = ((Ss - S_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    W_tile = _load_ck_tile(W_base, BK, offs_c, offs_k, Dk)
                    wm = tl.max(tl.abs(W_tile))
                    w_safe = tl.where(wm > 1e-34, wm, 1.0)
                    w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    w_inv = tl.where(
                        wm > 1e-34,
                        ((0x7F000000 - w_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    w_out = tl.where(
                        wm > 1e-34,
                        (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ws = W_tile * w_inv
                    W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                    W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ws = _xd1(W_hi, S_lo, ONE)
                    d_lo_ws = _xd2(W_lo, S_hi, d_lo_ws, ONE)
                    ws += tl.dot(
                        W_hi, S_hi, acc=d_lo_ws * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (w_out * s_out)

                    if WRITE_OUT:
                        Q_tile = _load_ck_tile(Q_base, BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qs = _xd1(Q_hi, S_lo, ONE)
                        d_lo_qs = _xd2(Q_lo, S_hi, d_lo_qs, ONE)
                        O_n += tl.dot(
                            Q_hi,
                            S_hi,
                            acc=d_lo_qs * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * s_out)

                if NUM_K_TILES >= 3:
                    sm = tl.max(tl.abs(S2))
                    s_safe = tl.where(sm > 1e-34, sm, 1.0)
                    s_exp = s_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    s_inv = tl.where(
                        sm > 1e-34,
                        ((0x7F000000 - s_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    s_out = tl.where(
                        sm > 1e-34,
                        (s_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ss = S2 * s_inv
                    S_hi = Ss.to(tl.float16, fp_downcast_rounding="rtne")
                    S_lo = ((Ss - S_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    W_tile = _load_ck_tile(W_base, 2 * BK, offs_c, offs_k, Dk)
                    wm = tl.max(tl.abs(W_tile))
                    w_safe = tl.where(wm > 1e-34, wm, 1.0)
                    w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    w_inv = tl.where(
                        wm > 1e-34,
                        ((0x7F000000 - w_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    w_out = tl.where(
                        wm > 1e-34,
                        (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ws = W_tile * w_inv
                    W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                    W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ws = _xd1(W_hi, S_lo, ONE)
                    d_lo_ws = _xd2(W_lo, S_hi, d_lo_ws, ONE)
                    ws += tl.dot(
                        W_hi, S_hi, acc=d_lo_ws * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (w_out * s_out)

                    if WRITE_OUT:
                        Q_tile = _load_ck_tile(Q_base, 2 * BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qs = _xd1(Q_hi, S_lo, ONE)
                        d_lo_qs = _xd2(Q_lo, S_hi, d_lo_qs, ONE)
                        O_n += tl.dot(
                            Q_hi,
                            S_hi,
                            acc=d_lo_qs * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * s_out)

                if NUM_K_TILES >= 4:
                    sm = tl.max(tl.abs(S3))
                    s_safe = tl.where(sm > 1e-34, sm, 1.0)
                    s_exp = s_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    s_inv = tl.where(
                        sm > 1e-34,
                        ((0x7F000000 - s_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    s_out = tl.where(
                        sm > 1e-34,
                        (s_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ss = S3 * s_inv
                    S_hi = Ss.to(tl.float16, fp_downcast_rounding="rtne")
                    S_lo = ((Ss - S_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    W_tile = _load_ck_tile(W_base, 3 * BK, offs_c, offs_k, Dk)
                    wm = tl.max(tl.abs(W_tile))
                    w_safe = tl.where(wm > 1e-34, wm, 1.0)
                    w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    w_inv = tl.where(
                        wm > 1e-34,
                        ((0x7F000000 - w_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    w_out = tl.where(
                        wm > 1e-34,
                        (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ws = W_tile * w_inv
                    W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                    W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ws = _xd1(W_hi, S_lo, ONE)
                    d_lo_ws = _xd2(W_lo, S_hi, d_lo_ws, ONE)
                    ws += tl.dot(
                        W_hi, S_hi, acc=d_lo_ws * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (w_out * s_out)

                    if WRITE_OUT:
                        Q_tile = _load_ck_tile(Q_base, 3 * BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qs = _xd1(Q_hi, S_lo, ONE)
                        d_lo_qs = _xd2(Q_lo, S_hi, d_lo_qs, ONE)
                        O_n += tl.dot(
                            Q_hi,
                            S_hi,
                            acc=d_lo_qs * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * s_out)

                U_n = tl.load(U_ptr + u_base, mask=cv_mask, other=0.0)
                V_new = U_n - ws
            else:
                V_new = tl.load(U_ptr + u_base, mask=cv_mask, other=0.0)
                if WRITE_OUT:
                    O_n = tl.zeros((64, BV), dtype=tl.float32)

            if SAVE_STATES:
                tl.store(V_new_all_ptr + u_base, V_new, mask=cv_mask)

            if WRITE_FINAL_STATE:
                need_update = True
            else:
                need_update = n + 1 < N

            if WRITE_OUT:
                G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
                M_n = tl.load(
                    M_ptr + chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]
                )
                mm = tl.max(tl.abs(M_n))
                m_safe = tl.where(mm > 1e-34, mm, 1.0)
                m_exp = m_safe.to(tl.int32, bitcast=True) & 0x7F800000
                m_inv = tl.where(
                    mm > 1e-34,
                    ((0x7F000000 - m_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                m_out = tl.where(
                    mm > 1e-34,
                    (m_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ms = M_n * m_inv
                M_hi = Ms.to(tl.float16, fp_downcast_rounding="rtne")
                M_lo = ((Ms - M_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                vm = tl.max(tl.abs(V_new))
                v_safe = tl.where(vm > 1e-34, vm, 1.0)
                v_exp = v_safe.to(tl.int32, bitcast=True) & 0x7F800000
                v_inv = tl.where(
                    vm > 1e-34,
                    ((0x7F000000 - v_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                v_out = tl.where(
                    vm > 1e-34,
                    (v_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Vs = V_new * v_inv
                V_hi = Vs.to(tl.float16, fp_downcast_rounding="rtne")
                V_lo = ((Vs - V_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                d_lo_mv = _xd1(M_hi, V_lo, ONE)
                d_lo_mv = _xd2(M_lo, V_hi, d_lo_mv, ONE)
                mv_out = tl.dot(
                    M_hi, V_hi, acc=d_lo_mv * (1.0 / 2048.0), out_dtype=tl.float32
                ) * (m_out * v_out)
                if has_S:
                    exp_G = tl.exp(G)
                    O_n = O_n * exp_G[:, None] + mv_out
                else:
                    O_n = mv_out

                t_idx = n * 64 + offs_c
                t_mask = t_idx < T
                o_ptrs = (
                    out_ptr
                    + b64 * so_b
                    + t_idx[:, None].to(tl.int64) * so_t
                    + h64 * so_h
                    + offs_v[None, :].to(tl.int64) * so_d
                )
                tl.store(
                    o_ptrs,
                    _cast_for_ptr(O_n, out_ptr, CAST_OUT),
                    mask=t_mask[:, None] & v_mask[None, :],
                )

            if need_update:
                if not WRITE_OUT:
                    G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
                G_last = tl.load(G_ptr + chunk_idx * 64 + 63)
                gamma = tl.exp(G_last)
                exp_k = tl.exp(G_last - G)

                V_exp = V_new * exp_k[:, None]
                vem = tl.max(tl.abs(V_exp))
                ve_safe = tl.where(vem > 1e-34, vem, 1.0)
                ve_exp = ve_safe.to(tl.int32, bitcast=True) & 0x7F800000
                ve_inv = tl.where(
                    vem > 1e-34,
                    ((0x7F000000 - ve_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                ve_out = tl.where(
                    vem > 1e-34,
                    (ve_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ves = V_exp * ve_inv
                Ve_hi = Ves.to(tl.float16, fp_downcast_rounding="rtne")
                Ve_lo = ((Ves - Ve_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                K_base = k_norm_ptr + qk_off

                K_tile = _load_ck_tile(K_base, 0, offs_c, offs_k, Dk)
                km = tl.max(tl.abs(K_tile))
                k_safe = tl.where(km > 1e-34, km, 1.0)
                k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                k_inv = tl.where(
                    km > 1e-34,
                    ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                k_out = tl.where(
                    km > 1e-34,
                    (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ks = K_tile * k_inv
                K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )
                d_lo_kv = _xd1(tl.trans(K_hi), Ve_lo, ONE)
                d_lo_kv = _xd2(tl.trans(K_lo), Ve_hi, d_lo_kv, ONE)
                kv_out = tl.dot(
                    tl.trans(K_hi),
                    Ve_hi,
                    acc=d_lo_kv * (1.0 / 2048.0),
                    out_dtype=tl.float32,
                ) * (k_out * ve_out)
                if has_S:
                    S0 = S0 * gamma + kv_out
                else:
                    S0 = kv_out

                if NUM_K_TILES >= 2:
                    K_tile = _load_ck_tile(K_base, BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_kv = _xd1(tl.trans(K_hi), Ve_lo, ONE)
                    d_lo_kv = _xd2(tl.trans(K_lo), Ve_hi, d_lo_kv, ONE)
                    kv_out = tl.dot(
                        tl.trans(K_hi),
                        Ve_hi,
                        acc=d_lo_kv * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (k_out * ve_out)
                    if has_S:
                        S1 = S1 * gamma + kv_out
                    else:
                        S1 = kv_out

                if NUM_K_TILES >= 3:
                    K_tile = _load_ck_tile(K_base, 2 * BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_kv = _xd1(tl.trans(K_hi), Ve_lo, ONE)
                    d_lo_kv = _xd2(tl.trans(K_lo), Ve_hi, d_lo_kv, ONE)
                    kv_out = tl.dot(
                        tl.trans(K_hi),
                        Ve_hi,
                        acc=d_lo_kv * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (k_out * ve_out)
                    if has_S:
                        S2 = S2 * gamma + kv_out
                    else:
                        S2 = kv_out

                if NUM_K_TILES >= 4:
                    K_tile = _load_ck_tile(K_base, 3 * BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_kv = _xd1(tl.trans(K_hi), Ve_lo, ONE)
                    d_lo_kv = _xd2(tl.trans(K_lo), Ve_hi, d_lo_kv, ONE)
                    kv_out = tl.dot(
                        tl.trans(K_hi),
                        Ve_hi,
                        acc=d_lo_kv * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (k_out * ve_out)
                    if has_S:
                        S3 = S3 * gamma + kv_out
                    else:
                        S3 = kv_out

        if WRITE_FINAL_STATE:
            fin_base = final_state_ptr + bh64 * Dk * Dv
            _store_state_tile(fin_base, 0, offs_k, offs_v, Dk, Dv, v_mask, S0)
            if NUM_K_TILES >= 2:
                _store_state_tile(fin_base, BK, offs_k, offs_v, Dk, Dv, v_mask, S1)
            if NUM_K_TILES >= 3:
                _store_state_tile(fin_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask, S2)
            if NUM_K_TILES >= 4:
                _store_state_tile(fin_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask, S3)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "Dv",
            "sdo_b",
            "sdo_t",
            "sdo_h",
            "sdo_d",
        ]
    )
    def _bwd_state_recurrence_kernel(
        q_norm_ptr,
        k_norm_ptr,
        G_ptr,
        M_ptr,
        W_ptr,
        dO_ptr,
        dS_final_ptr,
        dS_all_ptr,
        dV_new_all_ptr,
        dS_init_ptr,
        T,
        N,
        H,
        Dk,
        Dv,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_d,
        BK: tl.constexpr,
        BV: tl.constexpr,
        NUM_K_TILES: tl.constexpr,
        HAS_DO: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        WRITE_DS_INIT: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_v = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        bh64 = bh.to(tl.int64)

        offs_c = tl.arange(0, 64)
        offs_k = tl.arange(0, BK)
        offs_v = pid_v * BV + tl.arange(0, BV)
        v_mask = offs_v < Dv
        cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]

        if HAS_DS_FINAL:
            fin_base = dS_final_ptr + bh64 * Dk * Dv
            dS0 = _load_state_tile(fin_base, 0, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 2:
                dS1 = _load_state_tile(fin_base, BK, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 3:
                dS2 = _load_state_tile(fin_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask)
            if NUM_K_TILES >= 4:
                dS3 = _load_state_tile(fin_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask)
        else:
            dS0 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 2:
                dS1 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 3:
                dS2 = tl.zeros((BK, BV), dtype=tl.float32)
            if NUM_K_TILES >= 4:
                dS3 = tl.zeros((BK, BV), dtype=tl.float32)

        c_v_off = offs_c[:, None].to(tl.int64) * Dv

        for step in range(0, N):
            n = N - 1 - step
            chunk_idx = bh64 * N + n
            if HAS_DS_FINAL:
                has_dS = True
            else:
                has_dS = step > 0

            if has_dS:
                ds_base = dS_all_ptr + chunk_idx * Dk * Dv
                _store_state_tile(ds_base, 0, offs_k, offs_v, Dk, Dv, v_mask, dS0)
                if NUM_K_TILES >= 2:
                    _store_state_tile(ds_base, BK, offs_k, offs_v, Dk, Dv, v_mask, dS1)
                if NUM_K_TILES >= 3:
                    _store_state_tile(
                        ds_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask, dS2
                    )
                if NUM_K_TILES >= 4:
                    _store_state_tile(
                        ds_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask, dS3
                    )

            G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
            G_last = tl.load(G_ptr + chunk_idx * 64 + 63)
            qk_off = chunk_idx * 64 * Dk

            if has_dS:
                K_base = k_norm_ptr + qk_off

                dsm = tl.max(tl.abs(dS0))
                ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                ds_inv = tl.where(
                    dsm > 1e-34,
                    ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                ds_out = tl.where(
                    dsm > 1e-34,
                    (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dSs = dS0 * ds_inv
                dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                K_tile = _load_ck_tile(K_base, 0, offs_c, offs_k, Dk)
                km = tl.max(tl.abs(K_tile))
                k_safe = tl.where(km > 1e-34, km, 1.0)
                k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                k_inv = tl.where(
                    km > 1e-34,
                    ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                k_out = tl.where(
                    km > 1e-34,
                    (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ks = K_tile * k_inv
                K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )
                d_lo_ks = _xd1(K_hi, dS_lo, ONE)
                d_lo_ks = _xd2(K_lo, dS_hi, d_lo_ks, ONE)
                dV_unexp = tl.dot(
                    K_hi, dS_hi, acc=d_lo_ks * (1.0 / 2048.0), out_dtype=tl.float32
                ) * (k_out * ds_out)

                if NUM_K_TILES >= 2:
                    dsm = tl.max(tl.abs(dS1))
                    ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                    ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    ds_inv = tl.where(
                        dsm > 1e-34,
                        ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    ds_out = tl.where(
                        dsm > 1e-34,
                        (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dSs = dS1 * ds_inv
                    dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                    dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    K_tile = _load_ck_tile(K_base, BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ks = _xd1(K_hi, dS_lo, ONE)
                    d_lo_ks = _xd2(K_lo, dS_hi, d_lo_ks, ONE)
                    dV_unexp += tl.dot(
                        K_hi, dS_hi, acc=d_lo_ks * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (k_out * ds_out)

                if NUM_K_TILES >= 3:
                    dsm = tl.max(tl.abs(dS2))
                    ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                    ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    ds_inv = tl.where(
                        dsm > 1e-34,
                        ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    ds_out = tl.where(
                        dsm > 1e-34,
                        (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dSs = dS2 * ds_inv
                    dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                    dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    K_tile = _load_ck_tile(K_base, 2 * BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ks = _xd1(K_hi, dS_lo, ONE)
                    d_lo_ks = _xd2(K_lo, dS_hi, d_lo_ks, ONE)
                    dV_unexp += tl.dot(
                        K_hi, dS_hi, acc=d_lo_ks * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (k_out * ds_out)

                if NUM_K_TILES >= 4:
                    dsm = tl.max(tl.abs(dS3))
                    ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                    ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    ds_inv = tl.where(
                        dsm > 1e-34,
                        ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    ds_out = tl.where(
                        dsm > 1e-34,
                        (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dSs = dS3 * ds_inv
                    dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                    dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    K_tile = _load_ck_tile(K_base, 3 * BK, offs_c, offs_k, Dk)
                    km = tl.max(tl.abs(K_tile))
                    k_safe = tl.where(km > 1e-34, km, 1.0)
                    k_exp = k_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    k_inv = tl.where(
                        km > 1e-34,
                        ((0x7F000000 - k_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    k_out = tl.where(
                        km > 1e-34,
                        (k_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ks = K_tile * k_inv
                    K_hi = Ks.to(tl.float16, fp_downcast_rounding="rtne")
                    K_lo = ((Ks - K_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_ks = _xd1(K_hi, dS_lo, ONE)
                    d_lo_ks = _xd2(K_lo, dS_hi, d_lo_ks, ONE)
                    dV_unexp += tl.dot(
                        K_hi, dS_hi, acc=d_lo_ks * (1.0 / 2048.0), out_dtype=tl.float32
                    ) * (k_out * ds_out)

                exp_k = tl.exp(G_last - G)
                dV_new = dV_unexp * exp_k[:, None]
            else:
                dV_unexp = tl.zeros((64, BV), dtype=tl.float32)
                dV_new = tl.zeros((64, BV), dtype=tl.float32)

            if HAS_DO:
                t_idx = n * 64 + offs_c
                t_mask = t_idx < T
                do_ptrs = (
                    dO_ptr
                    + b64 * sdo_b
                    + t_idx[:, None].to(tl.int64) * sdo_t
                    + h64 * sdo_h
                    + offs_v[None, :].to(tl.int64) * sdo_d
                )
                dO_n = tl.load(
                    do_ptrs, mask=t_mask[:, None] & v_mask[None, :], other=0.0
                ).to(tl.float32)
                M_n = tl.load(
                    M_ptr + chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]
                )

                mm = tl.max(tl.abs(M_n))
                m_safe = tl.where(mm > 1e-34, mm, 1.0)
                m_exp = m_safe.to(tl.int32, bitcast=True) & 0x7F800000
                m_inv = tl.where(
                    mm > 1e-34,
                    ((0x7F000000 - m_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                m_out = tl.where(
                    mm > 1e-34,
                    (m_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ms = M_n * m_inv
                M_hi = Ms.to(tl.float16, fp_downcast_rounding="rtne")
                M_lo = ((Ms - M_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                dom = tl.max(tl.abs(dO_n))
                do_safe = tl.where(dom > 1e-34, dom, 1.0)
                do_exp = do_safe.to(tl.int32, bitcast=True) & 0x7F800000
                do_inv = tl.where(
                    dom > 1e-34,
                    ((0x7F000000 - do_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                do_out = tl.where(
                    dom > 1e-34,
                    (do_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dOs = dO_n * do_inv
                dO_hi = dOs.to(tl.float16, fp_downcast_rounding="rtne")
                dO_lo = ((dOs - dO_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                d_lo_mo = _xd1(tl.trans(M_hi), dO_lo, ONE)
                d_lo_mo = _xd2(tl.trans(M_lo), dO_hi, d_lo_mo, ONE)
                dV_new += tl.dot(
                    tl.trans(M_hi),
                    dO_hi,
                    acc=d_lo_mo * (1.0 / 2048.0),
                    out_dtype=tl.float32,
                ) * (m_out * do_out)

            tl.store(
                dV_new_all_ptr + chunk_idx * 64 * Dv + c_v_off + offs_v[None, :],
                dV_new,
                mask=cv_mask,
            )

            if WRITE_DS_INIT:
                need_update = True
            else:
                need_update = n > 0

            if need_update:
                gamma = tl.exp(G_last)
                W_base = W_ptr + qk_off

                if HAS_DO:
                    dvm = tl.max(tl.abs(dV_new))
                    dv_safe = tl.where(dvm > 1e-34, dvm, 1.0)
                    dv_exp = dv_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    dv_inv = tl.where(
                        dvm > 1e-34,
                        ((0x7F000000 - dv_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dv_out = tl.where(
                        dvm > 1e-34,
                        (dv_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dVs = dV_new * dv_inv
                    dV_hi = dVs.to(tl.float16, fp_downcast_rounding="rtne")
                    dV_lo = ((dVs - dV_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    W_tile = _load_ck_tile(W_base, 0, offs_c, offs_k, Dk)
                    wm = tl.max(tl.abs(W_tile))
                    w_safe = tl.where(wm > 1e-34, wm, 1.0)
                    w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    w_inv = tl.where(
                        wm > 1e-34,
                        ((0x7F000000 - w_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    w_out = tl.where(
                        wm > 1e-34,
                        (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Ws = W_tile * w_inv
                    W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                    W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_wv = _xd1(tl.trans(W_hi), dV_lo, ONE)
                    d_lo_wv = _xd2(tl.trans(W_lo), dV_hi, d_lo_wv, ONE)
                    dS0 = dS0 * gamma - tl.dot(
                        tl.trans(W_hi),
                        dV_hi,
                        acc=d_lo_wv * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (w_out * dv_out)

                    if NUM_K_TILES >= 2:
                        W_tile = _load_ck_tile(W_base, BK, offs_c, offs_k, Dk)
                        wm = tl.max(tl.abs(W_tile))
                        w_safe = tl.where(wm > 1e-34, wm, 1.0)
                        w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        w_inv = tl.where(
                            wm > 1e-34,
                            ((0x7F000000 - w_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        w_out = tl.where(
                            wm > 1e-34,
                            (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Ws = W_tile * w_inv
                        W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                        W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wv = _xd1(tl.trans(W_hi), dV_lo, ONE)
                        d_lo_wv = _xd2(tl.trans(W_lo), dV_hi, d_lo_wv, ONE)
                        dS1 = dS1 * gamma - tl.dot(
                            tl.trans(W_hi),
                            dV_hi,
                            acc=d_lo_wv * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (w_out * dv_out)

                    if NUM_K_TILES >= 3:
                        W_tile = _load_ck_tile(W_base, 2 * BK, offs_c, offs_k, Dk)
                        wm = tl.max(tl.abs(W_tile))
                        w_safe = tl.where(wm > 1e-34, wm, 1.0)
                        w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        w_inv = tl.where(
                            wm > 1e-34,
                            ((0x7F000000 - w_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        w_out = tl.where(
                            wm > 1e-34,
                            (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Ws = W_tile * w_inv
                        W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                        W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wv = _xd1(tl.trans(W_hi), dV_lo, ONE)
                        d_lo_wv = _xd2(tl.trans(W_lo), dV_hi, d_lo_wv, ONE)
                        dS2 = dS2 * gamma - tl.dot(
                            tl.trans(W_hi),
                            dV_hi,
                            acc=d_lo_wv * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (w_out * dv_out)

                    if NUM_K_TILES >= 4:
                        W_tile = _load_ck_tile(W_base, 3 * BK, offs_c, offs_k, Dk)
                        wm = tl.max(tl.abs(W_tile))
                        w_safe = tl.where(wm > 1e-34, wm, 1.0)
                        w_exp = w_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        w_inv = tl.where(
                            wm > 1e-34,
                            ((0x7F000000 - w_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        w_out = tl.where(
                            wm > 1e-34,
                            (w_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Ws = W_tile * w_inv
                        W_hi = Ws.to(tl.float16, fp_downcast_rounding="rtne")
                        W_lo = ((Ws - W_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wv = _xd1(tl.trans(W_hi), dV_lo, ONE)
                        d_lo_wv = _xd2(tl.trans(W_lo), dV_hi, d_lo_wv, ONE)
                        dS3 = dS3 * gamma - tl.dot(
                            tl.trans(W_hi),
                            dV_hi,
                            acc=d_lo_wv * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (w_out * dv_out)

                    exp_G = tl.exp(G)
                    dO_exp = dO_n * exp_G[:, None]
                    doem = tl.max(tl.abs(dO_exp))
                    doe_safe = tl.where(doem > 1e-34, doem, 1.0)
                    doe_exp = doe_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    doe_inv = tl.where(
                        doem > 1e-34,
                        ((0x7F000000 - doe_exp) + 0x02800000).to(
                            tl.float32, bitcast=True
                        ),
                        0.0,
                    )
                    doe_out = tl.where(
                        doem > 1e-34,
                        (doe_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dOes = dO_exp * doe_inv
                    dOe_hi = dOes.to(tl.float16, fp_downcast_rounding="rtne")
                    dOe_lo = ((dOes - dOe_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    Q_base = q_norm_ptr + qk_off

                    Q_tile = _load_ck_tile(Q_base, 0, offs_c, offs_k, Dk)
                    qm = tl.max(tl.abs(Q_tile))
                    q_safe = tl.where(qm > 1e-34, qm, 1.0)
                    q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    q_inv = tl.where(
                        qm > 1e-34,
                        ((0x7F000000 - q_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    q_out = tl.where(
                        qm > 1e-34,
                        (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Qs = Q_tile * q_inv
                    Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                    Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_qo = _xd1(tl.trans(Q_hi), dOe_lo, ONE)
                    d_lo_qo = _xd2(tl.trans(Q_lo), dOe_hi, d_lo_qo, ONE)
                    dS0 = dS0 + tl.dot(
                        tl.trans(Q_hi),
                        dOe_hi,
                        acc=d_lo_qo * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (q_out * doe_out)

                    if NUM_K_TILES >= 2:
                        Q_tile = _load_ck_tile(Q_base, BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qo = _xd1(tl.trans(Q_hi), dOe_lo, ONE)
                        d_lo_qo = _xd2(tl.trans(Q_lo), dOe_hi, d_lo_qo, ONE)
                        dS1 = dS1 + tl.dot(
                            tl.trans(Q_hi),
                            dOe_hi,
                            acc=d_lo_qo * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * doe_out)

                    if NUM_K_TILES >= 3:
                        Q_tile = _load_ck_tile(Q_base, 2 * BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qo = _xd1(tl.trans(Q_hi), dOe_lo, ONE)
                        d_lo_qo = _xd2(tl.trans(Q_lo), dOe_hi, d_lo_qo, ONE)
                        dS2 = dS2 + tl.dot(
                            tl.trans(Q_hi),
                            dOe_hi,
                            acc=d_lo_qo * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * doe_out)

                    if NUM_K_TILES >= 4:
                        Q_tile = _load_ck_tile(Q_base, 3 * BK, offs_c, offs_k, Dk)
                        qm = tl.max(tl.abs(Q_tile))
                        q_safe = tl.where(qm > 1e-34, qm, 1.0)
                        q_exp = q_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        q_inv = tl.where(
                            qm > 1e-34,
                            ((0x7F000000 - q_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        q_out = tl.where(
                            qm > 1e-34,
                            (q_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Qs = Q_tile * q_inv
                        Q_hi = Qs.to(tl.float16, fp_downcast_rounding="rtne")
                        Q_lo = ((Qs - Q_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_qo = _xd1(tl.trans(Q_hi), dOe_lo, ONE)
                        d_lo_qo = _xd2(tl.trans(Q_lo), dOe_hi, d_lo_qo, ONE)
                        dS3 = dS3 + tl.dot(
                            tl.trans(Q_hi),
                            dOe_hi,
                            acc=d_lo_qo * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        ) * (q_out * doe_out)
                else:
                    # Final-state-only backward: gamma factored out, so W*exp(-G) and dV_unexp
                    # stay O(1).
                    G_c = tl.maximum(tl.minimum(G, 30.0), -30.0)
                    exp_negGc = tl.exp(-G_c)
                    dV_bal = dV_unexp * tl.exp(G_c - G)[:, None]
                    dvbm = tl.max(tl.abs(dV_bal))
                    dvb_safe = tl.where(dvbm > 1e-34, dvbm, 1.0)
                    dvb_exp = dvb_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    dvb_inv = tl.where(
                        dvbm > 1e-34,
                        ((0x7F000000 - dvb_exp) + 0x02800000).to(
                            tl.float32, bitcast=True
                        ),
                        0.0,
                    )
                    dvb_out = tl.where(
                        dvbm > 1e-34,
                        (dvb_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dVbs = dV_bal * dvb_inv
                    dVb_hi = dVbs.to(tl.float16, fp_downcast_rounding="rtne")
                    dVb_lo = ((dVbs - dVb_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    W_bal = _load_ck_tile(W_base, 0, offs_c, offs_k, Dk) * exp_negGc[:, None]
                    wbm = tl.max(tl.abs(W_bal))
                    wb_safe = tl.where(wbm > 1e-34, wbm, 1.0)
                    wb_exp = wb_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    wb_inv = tl.where(
                        wbm > 1e-34,
                        ((0x7F000000 - wb_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    wb_out = tl.where(
                        wbm > 1e-34,
                        (wb_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Wbs = W_bal * wb_inv
                    Wb_hi = Wbs.to(tl.float16, fp_downcast_rounding="rtne")
                    Wb_lo = ((Wbs - Wb_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )
                    d_lo_wvb = _xd1(tl.trans(Wb_hi), dVb_lo, ONE)
                    d_lo_wvb = _xd2(tl.trans(Wb_lo), dVb_hi, d_lo_wvb, ONE)
                    dS0 = (
                        dS0
                        - tl.dot(
                            tl.trans(Wb_hi),
                            dVb_hi,
                            acc=d_lo_wvb * (1.0 / 2048.0),
                            out_dtype=tl.float32,
                        )
                        * (wb_out * dvb_out)
                    ) * gamma

                    if NUM_K_TILES >= 2:
                        W_bal = (
                            _load_ck_tile(W_base, BK, offs_c, offs_k, Dk)
                            * exp_negGc[:, None]
                        )
                        wbm = tl.max(tl.abs(W_bal))
                        wb_safe = tl.where(wbm > 1e-34, wbm, 1.0)
                        wb_exp = wb_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        wb_inv = tl.where(
                            wbm > 1e-34,
                            ((0x7F000000 - wb_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        wb_out = tl.where(
                            wbm > 1e-34,
                            (wb_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Wbs = W_bal * wb_inv
                        Wb_hi = Wbs.to(tl.float16, fp_downcast_rounding="rtne")
                        Wb_lo = ((Wbs - Wb_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wvb = _xd1(tl.trans(Wb_hi), dVb_lo, ONE)
                        d_lo_wvb = _xd2(tl.trans(Wb_lo), dVb_hi, d_lo_wvb, ONE)
                        dS1 = (
                            dS1
                            - tl.dot(
                                tl.trans(Wb_hi),
                                dVb_hi,
                                acc=d_lo_wvb * (1.0 / 2048.0),
                                out_dtype=tl.float32,
                            )
                            * (wb_out * dvb_out)
                        ) * gamma

                    if NUM_K_TILES >= 3:
                        W_bal = (
                            _load_ck_tile(W_base, 2 * BK, offs_c, offs_k, Dk)
                            * exp_negGc[:, None]
                        )
                        wbm = tl.max(tl.abs(W_bal))
                        wb_safe = tl.where(wbm > 1e-34, wbm, 1.0)
                        wb_exp = wb_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        wb_inv = tl.where(
                            wbm > 1e-34,
                            ((0x7F000000 - wb_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        wb_out = tl.where(
                            wbm > 1e-34,
                            (wb_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Wbs = W_bal * wb_inv
                        Wb_hi = Wbs.to(tl.float16, fp_downcast_rounding="rtne")
                        Wb_lo = ((Wbs - Wb_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wvb = _xd1(tl.trans(Wb_hi), dVb_lo, ONE)
                        d_lo_wvb = _xd2(tl.trans(Wb_lo), dVb_hi, d_lo_wvb, ONE)
                        dS2 = (
                            dS2
                            - tl.dot(
                                tl.trans(Wb_hi),
                                dVb_hi,
                                acc=d_lo_wvb * (1.0 / 2048.0),
                                out_dtype=tl.float32,
                            )
                            * (wb_out * dvb_out)
                        ) * gamma

                    if NUM_K_TILES >= 4:
                        W_bal = (
                            _load_ck_tile(W_base, 3 * BK, offs_c, offs_k, Dk)
                            * exp_negGc[:, None]
                        )
                        wbm = tl.max(tl.abs(W_bal))
                        wb_safe = tl.where(wbm > 1e-34, wbm, 1.0)
                        wb_exp = wb_safe.to(tl.int32, bitcast=True) & 0x7F800000
                        wb_inv = tl.where(
                            wbm > 1e-34,
                            ((0x7F000000 - wb_exp) + 0x02800000).to(
                                tl.float32, bitcast=True
                            ),
                            0.0,
                        )
                        wb_out = tl.where(
                            wbm > 1e-34,
                            (wb_exp - 0x02800000).to(tl.float32, bitcast=True),
                            0.0,
                        )
                        Wbs = W_bal * wb_inv
                        Wb_hi = Wbs.to(tl.float16, fp_downcast_rounding="rtne")
                        Wb_lo = ((Wbs - Wb_hi.to(tl.float32)) * 2048.0).to(
                            tl.float16, fp_downcast_rounding="rtne"
                        )
                        d_lo_wvb = _xd1(tl.trans(Wb_hi), dVb_lo, ONE)
                        d_lo_wvb = _xd2(tl.trans(Wb_lo), dVb_hi, d_lo_wvb, ONE)
                        dS3 = (
                            dS3
                            - tl.dot(
                                tl.trans(Wb_hi),
                                dVb_hi,
                                acc=d_lo_wvb * (1.0 / 2048.0),
                                out_dtype=tl.float32,
                            )
                            * (wb_out * dvb_out)
                        ) * gamma

        if WRITE_DS_INIT:
            init_base = dS_init_ptr + bh64 * Dk * Dv
            _store_state_tile(init_base, 0, offs_k, offs_v, Dk, Dv, v_mask, dS0)
            if NUM_K_TILES >= 2:
                _store_state_tile(init_base, BK, offs_k, offs_v, Dk, Dv, v_mask, dS1)
            if NUM_K_TILES >= 3:
                _store_state_tile(init_base, 2 * BK, offs_k, offs_v, Dk, Dv, v_mask, dS2)
            if NUM_K_TILES >= 4:
                _store_state_tile(init_base, 3 * BK, offs_k, offs_v, Dk, Dv, v_mask, dS3)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dv",
            "num_v_tiles",
            "sv_b",
            "sv_t",
            "sv_h",
            "sv_d",
            "sb_b",
            "sb_t",
            "sb_h",
            "sdo_b",
            "sdo_t",
            "sdo_h",
            "sdo_d",
            "sdv_b",
            "sdv_t",
            "sdv_h",
            "sdv_d",
        ]
    )
    def _bwd_v_reduce_kernel(
        T_ptr,
        v_ptr,
        beta_ptr,
        U_ptr,
        dO_ptr,
        V_new_all_ptr,
        dV_new_all_ptr,
        dv_ptr,
        dL_v_ptr,
        dM_acc_ptr,
        dbeta_v_ptr,
        T,
        N,
        H,
        Dv,
        num_v_tiles,
        sv_b,
        sv_t,
        sv_h,
        sv_d,
        sb_b,
        sb_t,
        sb_h,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_d,
        sdv_b,
        sdv_t,
        sdv_h,
        sdv_d,
        BV: tl.constexpr,
        WRITE_DV: tl.constexpr,
        CAST_DV: tl.constexpr,
        ONE: tl.constexpr,
    ):
        # Axis 0 splits (dv, dL_v, dbeta_v) from dM_acc so at most two [64, 64] tiles live.
        pid_kind = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        t64 = t_idx.to(tl.int64)
        mat_offs = offs_c[:, None] * 64 + offs_c[None, :]
        c_v_off = offs_c[:, None].to(tl.int64) * Dv

        if pid_kind == 0:
            beta = tl.load(
                beta_ptr + b64 * sb_b + t64 * sb_t + h64 * sb_h, mask=t_mask, other=0.0
            ).to(tl.float32)
            T_mat_T = tl.trans(tl.load(T_ptr + chunk_idx * 4096 + mat_offs))
            tm = tl.max(tl.abs(T_mat_T))
            t_safe = tl.where(tm > 1e-34, tm, 1.0)
            t_exp = t_safe.to(tl.int32, bitcast=True) & 0x7F800000
            t_inv = tl.where(
                tm > 1e-34,
                ((0x7F000000 - t_exp) + 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            t_out = tl.where(
                tm > 1e-34,
                (t_exp - 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            Ts = T_mat_T * t_inv
            T_hi = Ts.to(tl.float16, fp_downcast_rounding="rtne")
            T_lo = ((Ts - T_hi.to(tl.float32)) * 2048.0).to(
                tl.float16, fp_downcast_rounding="rtne"
            )

            dL_v = tl.zeros((64, 64), dtype=tl.float32)
            dbeta_v = tl.zeros((64,), dtype=tl.float32)

            for v_tile in range(0, num_v_tiles):
                offs_v = v_tile * BV + tl.arange(0, BV)
                v_mask = offs_v < Dv
                cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]
                tv_mask = t_mask[:, None] & v_mask[None, :]
                v64 = offs_v[None, :].to(tl.int64)

                u_base = chunk_idx * 64 * Dv + c_v_off + offs_v[None, :]
                dV_new = tl.load(dV_new_all_ptr + u_base, mask=cv_mask, other=0.0)
                dvm = tl.max(tl.abs(dV_new))
                dv_safe = tl.where(dvm > 1e-34, dvm, 1.0)
                dv_exp = dv_safe.to(tl.int32, bitcast=True) & 0x7F800000
                dv_inv = tl.where(
                    dvm > 1e-34,
                    ((0x7F000000 - dv_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dv_out = tl.where(
                    dvm > 1e-34,
                    (dv_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dVs = dV_new * dv_inv
                dV_hi = dVs.to(tl.float16, fp_downcast_rounding="rtne")
                dV_lo = ((dVs - dV_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )
                d_lo_tv = _xd1(T_hi, dV_lo, ONE)
                d_lo_tv = _xd2(T_lo, dV_hi, d_lo_tv, ONE)
                dV_beta = tl.dot(
                    T_hi, dV_hi, acc=d_lo_tv * (1.0 / 2048.0), out_dtype=tl.float32
                ) * (t_out * dv_out)

                if WRITE_DV:
                    dv_ptrs = (
                        dv_ptr
                        + b64 * sdv_b
                        + t64[:, None] * sdv_t
                        + h64 * sdv_h
                        + v64 * sdv_d
                    )
                    tl.store(
                        dv_ptrs,
                        _cast_for_ptr(dV_beta * beta[:, None], dv_ptr, CAST_DV),
                        mask=tv_mask,
                    )

                v_ptrs = v_ptr + b64 * sv_b + t64[:, None] * sv_t + h64 * sv_h + v64 * sv_d
                V_tile = tl.load(v_ptrs, mask=tv_mask, other=0.0).to(tl.float32)
                dbeta_v += tl.sum(dV_beta * V_tile, axis=1)

                bm = tl.max(tl.abs(dV_beta))
                b_safe = tl.where(bm > 1e-34, bm, 1.0)
                b_exp = b_safe.to(tl.int32, bitcast=True) & 0x7F800000
                b_inv = tl.where(
                    bm > 1e-34,
                    ((0x7F000000 - b_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                b_out = tl.where(
                    bm > 1e-34,
                    (b_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Bs = dV_beta * b_inv
                B_hi = Bs.to(tl.float16, fp_downcast_rounding="rtne")
                B_lo = ((Bs - B_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                U_tile = tl.load(U_ptr + u_base, mask=cv_mask, other=0.0)
                um = tl.max(tl.abs(U_tile))
                u_safe = tl.where(um > 1e-34, um, 1.0)
                u_exp = u_safe.to(tl.int32, bitcast=True) & 0x7F800000
                u_inv = tl.where(
                    um > 1e-34,
                    ((0x7F000000 - u_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                u_out = tl.where(
                    um > 1e-34,
                    (u_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Us = U_tile * u_inv
                U_hi = Us.to(tl.float16, fp_downcast_rounding="rtne")
                U_lo = ((Us - U_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                d_lo_bu = _xd1(B_hi, tl.trans(U_lo), ONE)
                d_lo_bu = _xd2(B_lo, tl.trans(U_hi), d_lo_bu, ONE)
                dL_v -= tl.dot(
                    B_hi,
                    tl.trans(U_hi),
                    acc=d_lo_bu * (1.0 / 2048.0),
                    out_dtype=tl.float32,
                ) * (b_out * u_out)

            tl.store(dL_v_ptr + chunk_idx * 4096 + mat_offs, dL_v)
            tl.store(dbeta_v_ptr + chunk_idx * 64 + offs_c, dbeta_v)
        else:
            dM_acc = tl.zeros((64, 64), dtype=tl.float32)
            for v_tile in range(0, num_v_tiles):
                offs_v = v_tile * BV + tl.arange(0, BV)
                v_mask = offs_v < Dv
                cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]
                tv_mask = t_mask[:, None] & v_mask[None, :]
                v64 = offs_v[None, :].to(tl.int64)

                u_base = chunk_idx * 64 * Dv + c_v_off + offs_v[None, :]
                do_ptrs = (
                    dO_ptr
                    + b64 * sdo_b
                    + t64[:, None] * sdo_t
                    + h64 * sdo_h
                    + v64 * sdo_d
                )
                dO_tile = tl.load(do_ptrs, mask=tv_mask, other=0.0).to(tl.float32)
                dom = tl.max(tl.abs(dO_tile))
                do_safe = tl.where(dom > 1e-34, dom, 1.0)
                do_exp = do_safe.to(tl.int32, bitcast=True) & 0x7F800000
                do_inv = tl.where(
                    dom > 1e-34,
                    ((0x7F000000 - do_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                do_out = tl.where(
                    dom > 1e-34,
                    (do_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dOs = dO_tile * do_inv
                dO_hi = dOs.to(tl.float16, fp_downcast_rounding="rtne")
                dO_lo = ((dOs - dO_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                V_new_tile = tl.load(V_new_all_ptr + u_base, mask=cv_mask, other=0.0)
                vnm = tl.max(tl.abs(V_new_tile))
                vn_safe = tl.where(vnm > 1e-34, vnm, 1.0)
                vn_exp = vn_safe.to(tl.int32, bitcast=True) & 0x7F800000
                vn_inv = tl.where(
                    vnm > 1e-34,
                    ((0x7F000000 - vn_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                vn_out = tl.where(
                    vnm > 1e-34,
                    (vn_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Vns = V_new_tile * vn_inv
                Vn_hi = Vns.to(tl.float16, fp_downcast_rounding="rtne")
                Vn_lo = ((Vns - Vn_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                d_lo_ov = _xd1(dO_hi, tl.trans(Vn_lo), ONE)
                d_lo_ov = _xd2(dO_lo, tl.trans(Vn_hi), d_lo_ov, ONE)
                dM_acc += tl.dot(
                    dO_hi,
                    tl.trans(Vn_hi),
                    acc=d_lo_ov * (1.0 / 2048.0),
                    out_dtype=tl.float32,
                ) * (do_out * vn_out)
            tl.store(dM_acc_ptr + chunk_idx * 4096 + mat_offs, dM_acc)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "Dv",
            "num_v_tiles",
            "sdo_b",
            "sdo_t",
            "sdo_h",
            "sdo_d",
        ]
    )
    def _bwd_k_reduce_kernel(
        S_all_ptr,
        dS_all_ptr,
        V_new_all_ptr,
        dV_new_all_ptr,
        dO_ptr,
        T_ptr,
        dQ_e_ptr,
        dK_e_ptr,
        dK_be_ptr,
        dgamma_part_ptr,
        T,
        N,
        H,
        Dk,
        Dv,
        num_v_tiles,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_d,
        BK: tl.constexpr,
        BV: tl.constexpr,
        NUM_K_TILES_OUT: tl.constexpr,
        K_SUB: tl.constexpr,
        HAS_DO: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr,
        HAS_DS_FINAL: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        t64 = t_idx.to(tl.int64)

        offs_k = pid_k * BK + tl.arange(0, BK)
        k_mask = offs_k < Dk
        ck_mask = (offs_c[:, None] >= 0) & k_mask[None, :]

        dQ_e = tl.zeros((64, BK), dtype=tl.float32)
        dK_e = tl.zeros((64, BK), dtype=tl.float32)
        dW = tl.zeros((64, BK), dtype=tl.float32)
        dgamma_k = tl.zeros((BK,), dtype=tl.float32)

        if HAS_INIT_STATE:
            has_S = True
        else:
            has_S = n > 0
        if HAS_DS_FINAL:
            has_dS = True
        else:
            has_dS = n < N - 1

        s_base = chunk_idx * Dk * Dv
        k_v_off = offs_k[:, None].to(tl.int64) * Dv
        c_v_off = offs_c[:, None].to(tl.int64) * Dv

        if has_S:
            for v_tile in range(0, num_v_tiles):
                offs_v = v_tile * BV + tl.arange(0, BV)
                v_mask = offs_v < Dv
                kv_mask = k_mask[:, None] & v_mask[None, :]
                cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]
                tv_mask = t_mask[:, None] & v_mask[None, :]
                u_base = chunk_idx * 64 * Dv + c_v_off + offs_v[None, :]

                S_tile = tl.load(
                    S_all_ptr + s_base + k_v_off + offs_v[None, :],
                    mask=kv_mask,
                    other=0.0,
                )

                if has_dS:
                    dS_tile = tl.load(
                        dS_all_ptr + s_base + k_v_off + offs_v[None, :],
                        mask=kv_mask,
                        other=0.0,
                    )
                    dgamma_k += tl.sum(dS_tile * S_tile, axis=1)

                    dsm = tl.max(tl.abs(dS_tile))
                    ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                    ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    ds_inv = tl.where(
                        dsm > 1e-34,
                        ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    ds_out = tl.where(
                        dsm > 1e-34,
                        (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dSs = dS_tile * ds_inv
                    dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                    dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    V_new_tile = tl.load(V_new_all_ptr + u_base, mask=cv_mask, other=0.0)
                    vnm = tl.max(tl.abs(V_new_tile))
                    vn_safe = tl.where(vnm > 1e-34, vnm, 1.0)
                    vn_exp = vn_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    vn_inv = tl.where(
                        vnm > 1e-34,
                        ((0x7F000000 - vn_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    vn_out = tl.where(
                        vnm > 1e-34,
                        (vn_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Vns = V_new_tile * vn_inv
                    Vn_hi = Vns.to(tl.float16, fp_downcast_rounding="rtne")
                    Vn_lo = ((Vns - Vn_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    d_lo_ke = _xd1(Vn_hi, tl.trans(dS_lo), ONE)
                    d_lo_ke = _xd2(Vn_lo, tl.trans(dS_hi), d_lo_ke, ONE)
                    dK_e += tl.dot(
                        Vn_hi,
                        tl.trans(dS_hi),
                        acc=d_lo_ke * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (vn_out * ds_out)

                # Split S_tile once and reuse for both dW and dQ_e.
                sm = tl.max(tl.abs(S_tile))
                s_safe = tl.where(sm > 1e-34, sm, 1.0)
                s_exp = s_safe.to(tl.int32, bitcast=True) & 0x7F800000
                s_inv = tl.where(
                    sm > 1e-34,
                    ((0x7F000000 - s_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                s_out = tl.where(
                    sm > 1e-34,
                    (s_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                Ss = S_tile * s_inv
                S_hi = Ss.to(tl.float16, fp_downcast_rounding="rtne")
                S_lo = ((Ss - S_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                dV_new_tile = tl.load(dV_new_all_ptr + u_base, mask=cv_mask, other=0.0)
                dvnm = tl.max(tl.abs(dV_new_tile))
                dvn_safe = tl.where(dvnm > 1e-34, dvnm, 1.0)
                dvn_exp = dvn_safe.to(tl.int32, bitcast=True) & 0x7F800000
                dvn_inv = tl.where(
                    dvnm > 1e-34,
                    ((0x7F000000 - dvn_exp) + 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dvn_out = tl.where(
                    dvnm > 1e-34,
                    (dvn_exp - 0x02800000).to(tl.float32, bitcast=True),
                    0.0,
                )
                dVns = dV_new_tile * dvn_inv
                dVn_hi = dVns.to(tl.float16, fp_downcast_rounding="rtne")
                dVn_lo = ((dVns - dVn_hi.to(tl.float32)) * 2048.0).to(
                    tl.float16, fp_downcast_rounding="rtne"
                )

                d_lo_dw = _xd1(dVn_hi, tl.trans(S_lo), ONE)
                d_lo_dw = _xd2(dVn_lo, tl.trans(S_hi), d_lo_dw, ONE)
                dW -= tl.dot(
                    dVn_hi,
                    tl.trans(S_hi),
                    acc=d_lo_dw * (1.0 / 2048.0),
                    out_dtype=tl.float32,
                ) * (dvn_out * s_out)

                if HAS_DO:
                    do_ptrs = (
                        dO_ptr
                        + b64 * sdo_b
                        + t64[:, None] * sdo_t
                        + h64 * sdo_h
                        + offs_v[None, :].to(tl.int64) * sdo_d
                    )
                    dO_tile = tl.load(do_ptrs, mask=tv_mask, other=0.0).to(tl.float32)
                    dom = tl.max(tl.abs(dO_tile))
                    do_safe = tl.where(dom > 1e-34, dom, 1.0)
                    do_exp = do_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    do_inv = tl.where(
                        dom > 1e-34,
                        ((0x7F000000 - do_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    do_out = tl.where(
                        dom > 1e-34,
                        (do_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dOs = dO_tile * do_inv
                    dO_hi = dOs.to(tl.float16, fp_downcast_rounding="rtne")
                    dO_lo = ((dOs - dO_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    d_lo_qe = _xd1(dO_hi, tl.trans(S_lo), ONE)
                    d_lo_qe = _xd2(dO_lo, tl.trans(S_hi), d_lo_qe, ONE)
                    dQ_e += tl.dot(
                        dO_hi,
                        tl.trans(S_hi),
                        acc=d_lo_qe * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (do_out * s_out)
        else:
            if has_dS:
                for v_tile in range(0, num_v_tiles):
                    offs_v = v_tile * BV + tl.arange(0, BV)
                    v_mask = offs_v < Dv
                    kv_mask = k_mask[:, None] & v_mask[None, :]
                    cv_mask = (offs_c[:, None] >= 0) & v_mask[None, :]
                    u_base = chunk_idx * 64 * Dv + c_v_off + offs_v[None, :]

                    dS_tile = tl.load(
                        dS_all_ptr + s_base + k_v_off + offs_v[None, :],
                        mask=kv_mask,
                        other=0.0,
                    )
                    dsm = tl.max(tl.abs(dS_tile))
                    ds_safe = tl.where(dsm > 1e-34, dsm, 1.0)
                    ds_exp = ds_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    ds_inv = tl.where(
                        dsm > 1e-34,
                        ((0x7F000000 - ds_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    ds_out = tl.where(
                        dsm > 1e-34,
                        (ds_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    dSs = dS_tile * ds_inv
                    dS_hi = dSs.to(tl.float16, fp_downcast_rounding="rtne")
                    dS_lo = ((dSs - dS_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    V_new_tile = tl.load(V_new_all_ptr + u_base, mask=cv_mask, other=0.0)
                    vnm = tl.max(tl.abs(V_new_tile))
                    vn_safe = tl.where(vnm > 1e-34, vnm, 1.0)
                    vn_exp = vn_safe.to(tl.int32, bitcast=True) & 0x7F800000
                    vn_inv = tl.where(
                        vnm > 1e-34,
                        ((0x7F000000 - vn_exp) + 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    vn_out = tl.where(
                        vnm > 1e-34,
                        (vn_exp - 0x02800000).to(tl.float32, bitcast=True),
                        0.0,
                    )
                    Vns = V_new_tile * vn_inv
                    Vn_hi = Vns.to(tl.float16, fp_downcast_rounding="rtne")
                    Vn_lo = ((Vns - Vn_hi.to(tl.float32)) * 2048.0).to(
                        tl.float16, fp_downcast_rounding="rtne"
                    )

                    d_lo_ke = _xd1(Vn_hi, tl.trans(dS_lo), ONE)
                    d_lo_ke = _xd2(Vn_lo, tl.trans(dS_hi), d_lo_ke, ONE)
                    dK_e += tl.dot(
                        Vn_hi,
                        tl.trans(dS_hi),
                        acc=d_lo_ke * (1.0 / 2048.0),
                        out_dtype=tl.float32,
                    ) * (vn_out * ds_out)

        k_out_base = chunk_idx * 64 * Dk + offs_c[:, None].to(tl.int64) * Dk + offs_k[None, :]
        tl.store(dQ_e_ptr + k_out_base, dQ_e, mask=ck_mask)
        tl.store(dK_e_ptr + k_out_base, dK_e, mask=ck_mask)

        if K_SUB == 2:
            k_local = tl.arange(0, BK)
            dg0 = tl.sum(tl.where(k_local < 32, dgamma_k, 0.0), axis=0)
            dg1 = tl.sum(tl.where(k_local >= 32, dgamma_k, 0.0), axis=0)
            dg_base = chunk_idx * NUM_K_TILES_OUT + pid_k * 2
            tl.store(dgamma_part_ptr + dg_base, dg0)
            if pid_k * 2 + 1 < NUM_K_TILES_OUT:
                tl.store(dgamma_part_ptr + dg_base + 1, dg1)
        else:
            tl.store(
                dgamma_part_ptr + chunk_idx * NUM_K_TILES_OUT + pid_k,
                tl.sum(dgamma_k, axis=0),
            )

        # Apply T^T while dW is resident so later kernels never need dW or T.
        if has_S:
            T_mat_T = tl.trans(
                tl.load(
                    T_ptr + chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]
                )
            )
            tm = tl.max(tl.abs(T_mat_T))
            t_safe = tl.where(tm > 1e-34, tm, 1.0)
            t_exp = t_safe.to(tl.int32, bitcast=True) & 0x7F800000
            t_inv = tl.where(
                tm > 1e-34,
                ((0x7F000000 - t_exp) + 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            t_out = tl.where(
                tm > 1e-34,
                (t_exp - 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            Ts = T_mat_T * t_inv
            T_hi = Ts.to(tl.float16, fp_downcast_rounding="rtne")
            T_lo = ((Ts - T_hi.to(tl.float32)) * 2048.0).to(
                tl.float16, fp_downcast_rounding="rtne"
            )

            dwm = tl.max(tl.abs(dW))
            dw_safe = tl.where(dwm > 1e-34, dwm, 1.0)
            dw_exp = dw_safe.to(tl.int32, bitcast=True) & 0x7F800000
            dw_inv = tl.where(
                dwm > 1e-34,
                ((0x7F000000 - dw_exp) + 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            dw_out = tl.where(
                dwm > 1e-34,
                (dw_exp - 0x02800000).to(tl.float32, bitcast=True),
                0.0,
            )
            dWs = dW * dw_inv
            dW_hi = dWs.to(tl.float16, fp_downcast_rounding="rtne")
            dW_lo = ((dWs - dW_hi.to(tl.float32)) * 2048.0).to(
                tl.float16, fp_downcast_rounding="rtne"
            )

            d_lo_kbe = _xd1(T_hi, dW_lo, ONE)
            d_lo_kbe = _xd2(T_lo, dW_hi, d_lo_kbe, ONE)
            dK_be = tl.dot(
                T_hi, dW_hi, acc=d_lo_kbe * (1.0 / 2048.0), out_dtype=tl.float32
            ) * (t_out * dw_out)
            tl.store(dK_be_ptr + k_out_base, dK_be, mask=ck_mask)
        else:
            tl.store(
                dK_be_ptr + k_out_base,
                tl.zeros((64, BK), dtype=tl.float32),
                mask=ck_mask,
            )

    @triton.jit(do_not_specialize=["N", "Dk", "num_k_tiles"])
    def _bwd_dL_dM_P_kernel(
        dL_v_ptr,
        dM_acc_ptr,
        W_ptr,
        dK_be_ptr,
        G_ptr,
        dL_P_ptr,
        dM_P_ptr,
        N,
        Dk,
        num_k_tiles,
        BK: tl.constexpr,
        HAS_DO: tl.constexpr,
        ONE: tl.constexpr,
    ):
        n = tl.program_id(0)
        bh = tl.program_id(1)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        mat_base = chunk_idx * 4096
        mat_offs = offs_c[:, None] * 64 + offs_c[None, :]
        qk_base = chunk_idx * 64 * Dk
        c_k_off = offs_c[:, None].to(tl.int64) * Dk

        dL = tl.load(dL_v_ptr + mat_base + mat_offs)
        for kt in range(0, num_k_tiles):
            offs_k = kt * BK + tl.arange(0, BK)
            ck_mask = (offs_c[:, None] >= 0) & (offs_k[None, :] < Dk)
            W_t = tl.load(
                W_ptr + qk_base + c_k_off + offs_k[None, :],
                mask=ck_mask,
                other=0.0,
            )
            dK_be_t = tl.load(
                dK_be_ptr + qk_base + c_k_off + offs_k[None, :],
                mask=ck_mask,
                other=0.0,
            )
            # Per-row power-of-two scaling preserves full 22-bit precision even when
            # W rows span many orders of magnitude under intra-chunk exp(G) decay.
            bh_t, bl_t, bo_t = _fp16x3_split_row(dK_be_t)
            wh_t, wl_t, wo_t = _fp16x3_split_row(W_t)
            dL -= (
                _fp16x3_dot_core(bh_t, bl_t, tl.trans(wh_t), tl.trans(wl_t), ONE)
                * bo_t[:, None]
            ) * wo_t[None, :]

        G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
        lower_mask = offs_c[:, None] >= offs_c[None, :]
        strict_lower_mask = offs_c[:, None] > offs_c[None, :]
        diff = G[:, None] - G[None, :]
        P = tl.where(lower_mask, tl.exp(tl.where(lower_mask, diff, 0.0)), 0.0)

        tl.store(
            dL_P_ptr + mat_base + mat_offs, tl.where(strict_lower_mask, dL * P, 0.0)
        )
        if HAS_DO:
            dM_acc = tl.load(dM_acc_ptr + mat_base + mat_offs)
            tl.store(
                dM_P_ptr + mat_base + mat_offs,
                tl.where(lower_mask, dM_acc * P, 0.0),
            )
        else:
            tl.store(
                dM_P_ptr + mat_base + mat_offs,
                tl.zeros((64, 64), dtype=tl.float32),
            )

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "sb_b",
            "sb_t",
            "sb_h",
            "sdq_b",
            "sdq_t",
            "sdq_h",
            "sdq_d",
            "sdk_b",
            "sdk_t",
            "sdk_h",
            "sdk_d",
        ]
    )
    def _bwd_qk_gb_tile_kernel(
        dL_P_ptr,
        dM_P_ptr,
        dK_be_ptr,
        G_ptr,
        beta_ptr,
        dgamma_part_ptr,
        q_norm_ptr,
        k_norm_ptr,
        dQ_e_ptr,
        dK_e_ptr,
        dq_out_ptr,
        dk_out_ptr,
        dG_part_ptr,
        dbeta_part_ptr,
        dG_last_part_ptr,
        T,
        N,
        H,
        Dk,
        sb_b,
        sb_t,
        sb_h,
        sdq_b,
        sdq_t,
        sdq_h,
        sdq_d,
        sdk_b,
        sdk_t,
        sdk_h,
        sdk_d,
        scale,
        BK: tl.constexpr,
        NUM_K_TILES: tl.constexpr,
        APPLY_SCALE_TO_DQ: tl.constexpr,
        WRITE_DQ: tl.constexpr,
        WRITE_DK: tl.constexpr,
        CAST_DQ: tl.constexpr,
        CAST_DK: tl.constexpr,
        ONE: tl.constexpr,
    ):
        pid_k = tl.program_id(0)
        n = tl.program_id(1)
        bh = tl.program_id(2)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        t64 = t_idx.to(tl.int64)

        offs_k = pid_k * BK + tl.arange(0, BK)
        k_mask = offs_k < Dk
        ck_mask = (offs_c[:, None] >= 0) & k_mask[None, :]
        tk_mask = t_mask[:, None] & k_mask[None, :]
        k64 = offs_k[None, :].to(tl.int64)

        qk_base = chunk_idx * 64 * Dk + offs_c[:, None].to(tl.int64) * Dk + offs_k[None, :]
        mat_base = chunk_idx * 4096 + offs_c[:, None] * 64 + offs_c[None, :]

        G = tl.load(G_ptr + chunk_idx * 64 + offs_c)
        G_last = tl.load(G_ptr + chunk_idx * 64 + 63)
        exp_G = tl.exp(G)
        exp_k = tl.exp(G_last - G)
        gamma = tl.exp(G_last)

        # Phase 1: finish dQ and dM_P terms before loading dL_P so only one [64, 64] lives.
        Q_t = tl.load(q_norm_ptr + qk_base, mask=ck_mask, other=0.0)
        K_t = tl.load(k_norm_ptr + qk_base, mask=ck_mask, other=0.0)
        dM_P = tl.load(dM_P_ptr + mat_base)

        dQ_M = _pdot(dM_P, K_t, ONE)
        dK_M = _pdot(tl.trans(dM_P), Q_t, ONE)
        dG_t = tl.sum(Q_t * dQ_M, axis=1) - tl.sum(K_t * dK_M, axis=1)

        dQ_e_t = tl.load(dQ_e_ptr + qk_base, mask=ck_mask, other=0.0)
        dQ_from_e = dQ_e_t * exp_G[:, None]
        dG_t += tl.sum(Q_t * dQ_from_e, axis=1)
        dQ_t = dQ_from_e + dQ_M

        if WRITE_DQ:
            if APPLY_SCALE_TO_DQ:
                dq_val = dQ_t * scale
            else:
                dq_val = dQ_t
            dq_ptrs = (
                dq_out_ptr
                + b64 * sdq_b
                + t64[:, None] * sdq_t
                + h64 * sdq_h
                + k64 * sdq_d
            )
            tl.store(dq_ptrs, _cast_for_ptr(dq_val, dq_out_ptr, CAST_DQ), mask=tk_mask)

        # Phase 2: finish dK and dL_P terms.
        beta = tl.load(
            beta_ptr + b64 * sb_b + t64 * sb_t + h64 * sb_h, mask=t_mask, other=0.0
        ).to(tl.float32)
        dL_P = tl.load(dL_P_ptr + mat_base)
        K_beta_t = K_t * beta[:, None]

        dK_beta_L = _pdot(dL_P, K_t, ONE)
        dK_L = _pdot(tl.trans(dL_P), K_beta_t, ONE)
        dG_t += tl.sum(K_beta_t * dK_beta_L, axis=1) - tl.sum(K_t * dK_L, axis=1)

        dK_be_t = tl.load(dK_be_ptr + qk_base, mask=ck_mask, other=0.0)
        dK_beta_from_e = dK_be_t * exp_G[:, None]
        dG_t += tl.sum(K_beta_t * dK_beta_from_e, axis=1)
        dK_beta_t = dK_beta_from_e + dK_beta_L

        dbeta_k = tl.sum(dK_beta_t * K_t, axis=1)
        dK_e_t = tl.load(dK_e_ptr + qk_base, mask=ck_mask, other=0.0)
        dK_from_e = dK_e_t * exp_k[:, None]
        ke_dot = tl.sum(K_t * dK_from_e, axis=1)
        dG_t -= ke_dot

        dgamma_t = tl.load(dgamma_part_ptr + chunk_idx * NUM_K_TILES + pid_k)
        dG_last_k = tl.sum(ke_dot, axis=0) + gamma * dgamma_t

        if WRITE_DK:
            dK_t = dK_beta_t * beta[:, None] + dK_M + dK_L + dK_from_e
            dk_ptrs = (
                dk_out_ptr
                + b64 * sdk_b
                + t64[:, None] * sdk_t
                + h64 * sdk_h
                + k64 * sdk_d
            )
            tl.store(dk_ptrs, _cast_for_ptr(dK_t, dk_out_ptr, CAST_DK), mask=tk_mask)

        part_idx = chunk_idx * NUM_K_TILES + pid_k
        tl.store(dG_part_ptr + part_idx * 64 + offs_c, dG_t)
        tl.store(dbeta_part_ptr + part_idx * 64 + offs_c, dbeta_k)
        tl.store(dG_last_part_ptr + part_idx, dG_last_k)

    @triton.jit(
        do_not_specialize=[
            "T",
            "N",
            "H",
            "Dk",
            "num_k_tiles",
            "sdq_b",
            "sdq_t",
            "sdq_h",
            "sdq_d",
            "sdk_b",
            "sdk_t",
            "sdk_h",
            "sdk_d",
            "sdg_b",
            "sdg_t",
            "sdg_h",
            "sdb_b",
            "sdb_t",
            "sdb_h",
        ]
    )
    def _bwd_finalize_kernel(
        dG_part_ptr,
        dbeta_part_ptr,
        dG_last_part_ptr,
        dbeta_v_ptr,
        q_norm_ptr,
        k_norm_ptr,
        dQ_tmp_ptr,
        dK_tmp_ptr,
        q_inv_ptr,
        k_inv_ptr,
        dq_ptr,
        dk_ptr,
        dg_ptr,
        dbeta_ptr,
        T,
        N,
        H,
        Dk,
        num_k_tiles,
        sdq_b,
        sdq_t,
        sdq_h,
        sdq_d,
        sdk_b,
        sdk_t,
        sdk_h,
        sdk_d,
        sdg_b,
        sdg_t,
        sdg_h,
        sdb_b,
        sdb_t,
        sdb_h,
        scale,
        inv_scale,
        BK: tl.constexpr,
        USE_L2NORM: tl.constexpr,
        WRITE_DQ: tl.constexpr,
        WRITE_DK: tl.constexpr,
        WRITE_DG: tl.constexpr,
        WRITE_DBETA: tl.constexpr,
        CAST_DQ: tl.constexpr,
        CAST_DK: tl.constexpr,
        CAST_DG: tl.constexpr,
        CAST_DBETA: tl.constexpr,
    ):
        n = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // H
        h = bh % H

        b64 = b.to(tl.int64)
        h64 = h.to(tl.int64)
        chunk_idx = bh.to(tl.int64) * N + n.to(tl.int64)

        offs_c = tl.arange(0, 64)
        t_idx = n * 64 + offs_c
        t_mask = t_idx < T
        t64 = t_idx.to(tl.int64)

        dG = tl.zeros((64,), dtype=tl.float32)
        dbeta = tl.load(dbeta_v_ptr + chunk_idx * 64 + offs_c)
        is_last = offs_c == 63

        # Deterministic tile reduction over Dk tiles (no atomics).
        for kt in range(0, num_k_tiles):
            part_idx = chunk_idx * num_k_tiles + kt
            dG += tl.load(dG_part_ptr + part_idx * 64 + offs_c)
            dbeta += tl.load(dbeta_part_ptr + part_idx * 64 + offs_c)
            dG_last_k = tl.load(dG_last_part_ptr + part_idx)
            dG = tl.where(is_last, dG + dG_last_k, dG)

        upper_mask = offs_c[:, None] <= offs_c[None, :]
        dg = tl.sum(tl.where(upper_mask, dG[None, :], 0.0), axis=1)

        if WRITE_DG:
            dg_ptrs = dg_ptr + b64 * sdg_b + t64 * sdg_t + h64 * sdg_h
            tl.store(dg_ptrs, _cast_for_ptr(dg, dg_ptr, CAST_DG), mask=t_mask)
        if WRITE_DBETA:
            db_ptrs = dbeta_ptr + b64 * sdb_b + t64 * sdb_t + h64 * sdb_h
            tl.store(db_ptrs, _cast_for_ptr(dbeta, dbeta_ptr, CAST_DBETA), mask=t_mask)

        if USE_L2NORM:
            qk_base = chunk_idx * 64 * Dk
            c_k_off = offs_c[:, None].to(tl.int64) * Dk

            if WRITE_DQ:
                q_inv = tl.load(q_inv_ptr + chunk_idx * 64 + offs_c)
                q_dot = tl.zeros((64,), dtype=tl.float32)
                for kt in range(0, num_k_tiles):
                    offs_k = kt * BK + tl.arange(0, BK)
                    tk_mask = t_mask[:, None] & (offs_k[None, :] < Dk)
                    Qt = tl.load(
                        q_norm_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dQt = tl.load(
                        dQ_tmp_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    q_dot += tl.sum(Qt * dQt, axis=1)
                for kt in range(0, num_k_tiles):
                    offs_k = kt * BK + tl.arange(0, BK)
                    tk_mask = t_mask[:, None] & (offs_k[None, :] < Dk)
                    Qt = tl.load(
                        q_norm_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dQt = tl.load(
                        dQ_tmp_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dq = q_inv[:, None] * (dQt * scale - q_dot[:, None] * (Qt * inv_scale))
                    dq_ptrs = (
                        dq_ptr
                        + b64 * sdq_b
                        + t64[:, None] * sdq_t
                        + h64 * sdq_h
                        + offs_k[None, :].to(tl.int64) * sdq_d
                    )
                    tl.store(dq_ptrs, _cast_for_ptr(dq, dq_ptr, CAST_DQ), mask=tk_mask)

            if WRITE_DK:
                k_inv = tl.load(k_inv_ptr + chunk_idx * 64 + offs_c)
                k_dot = tl.zeros((64,), dtype=tl.float32)
                for kt in range(0, num_k_tiles):
                    offs_k = kt * BK + tl.arange(0, BK)
                    tk_mask = t_mask[:, None] & (offs_k[None, :] < Dk)
                    Kt = tl.load(
                        k_norm_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dKt = tl.load(
                        dK_tmp_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    k_dot += tl.sum(Kt * dKt, axis=1)
                for kt in range(0, num_k_tiles):
                    offs_k = kt * BK + tl.arange(0, BK)
                    tk_mask = t_mask[:, None] & (offs_k[None, :] < Dk)
                    Kt = tl.load(
                        k_norm_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dKt = tl.load(
                        dK_tmp_ptr + qk_base + c_k_off + offs_k[None, :],
                        mask=tk_mask,
                        other=0.0,
                    )
                    dk = k_inv[:, None] * (dKt - k_dot[:, None] * Kt)
                    dk_ptrs = (
                        dk_ptr
                        + b64 * sdk_b
                        + t64[:, None] * sdk_t
                        + h64 * sdk_h
                        + offs_k[None, :].to(tl.int64) * sdk_d
                    )
                    tl.store(dk_ptrs, _cast_for_ptr(dk, dk_ptr, CAST_DK), mask=tk_mask)

    _KERNELS = {
        "cdiv": triton.cdiv,
        "fwd_norm_g": _fwd_norm_g_kernel,
        "fwd_gram": _fwd_gram_kernel,
        "fwd_tril_inv_64": _fwd_tril_inv_64_kernel,
        "fwd_u": _fwd_u_kernel,
        "fwd_w": _fwd_w_kernel,
        "fwd_recurrence": _fwd_recurrence_kernel,
        "bwd_state_recurrence": _bwd_state_recurrence_kernel,
        "bwd_v_reduce": _bwd_v_reduce_kernel,
        "bwd_k_reduce": _bwd_k_reduce_kernel,
        "bwd_dL_dM_P": _bwd_dL_dM_P_kernel,
        "bwd_qk_gb_tile": _bwd_qk_gb_tile_kernel,
        "bwd_finalize": _bwd_finalize_kernel,
    }
    return _KERNELS


def _launch_window_prep(
    kernels: dict[str, Any],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    use_l2norm: bool,
) -> dict[str, torch.Tensor]:
    B, T, H, Dv = v.shape  # q and k: H // GROUP heads (supports_kernel)
    Dk = q.shape[-1]
    N = (T + 63) // 64
    device = q.device
    bk, num_k_tiles, _, bv_mat = _choose_tile_dims(Dk, Dv)
    scale = float(Dk**-0.5)
    cdiv = kernels["cdiv"]

    if Dk <= 16:
        bk_norm, single_pass_norm, norm_warps = 16, True, 4
    elif Dk <= 32:
        bk_norm, single_pass_norm, norm_warps = 32, True, 4
    elif Dk <= 64:
        bk_norm, single_pass_norm, norm_warps = 64, True, 4
    elif Dk <= 128:
        bk_norm, single_pass_norm, norm_warps = 128, True, 8
    else:
        bk_norm, single_pass_norm, norm_warps = 64, False, 4
    num_k_norm = cdiv(Dk, bk_norm)

    bk_gram = 16 if Dk <= 16 else (32 if Dk <= 32 else 64)
    num_k_gram = cdiv(Dk, bk_gram)
    gram_warps = 8 if bk_gram == 64 else 4

    q_norm = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
    k_norm = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
    G = torch.empty((B, H, N, 64), dtype=torch.float32, device=device)
    L = torch.empty((B, H, N, 64, 64), dtype=torch.float32, device=device)
    T_mat = torch.empty((B, H, N, 64, 64), dtype=torch.float32, device=device)
    M = torch.empty((B, H, N, 64, 64), dtype=torch.float32, device=device)
    q_inv = (
        torch.empty((B, H, N, 64), dtype=torch.float32, device=device)
        if use_l2norm
        else G
    )
    k_inv = (
        torch.empty((B, H, N, 64), dtype=torch.float32, device=device)
        if use_l2norm
        else G
    )
    U = torch.empty((B, H, N * 64, Dv), dtype=torch.float32, device=device)
    W = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)

    kernels["fwd_norm_g"][(N, B * H, 2)](
        q,
        k,
        g,
        q_norm,
        k_norm,
        G,
        q_inv,
        k_inv,
        T,
        N,
        H,
        Dk,
        num_k_norm,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        g.stride(0),
        g.stride(1),
        g.stride(2),
        scale,
        BK=bk_norm,
        SINGLE_PASS=single_pass_norm,
        USE_L2NORM=use_l2norm,
        GROUP=H // q.shape[2],
        num_warps=norm_warps,
        num_stages=1,
    )
    kernels["fwd_gram"][(2, N, B * H)](
        q_norm,
        k_norm,
        G,
        beta,
        M,
        L,
        T,
        N,
        H,
        Dk,
        num_k_gram,
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        BK=bk_gram,
        num_warps=gram_warps,
        num_stages=1,
        ONE=_ONE[0],
    )
    kernels["fwd_tril_inv_64"][(N, B * H)](
        L,
        T_mat,
        N,
        num_warps=2,
        num_stages=1,
    )
    kernels["fwd_u"][(cdiv(Dv, bv_mat), N, B * H)](
        T_mat,
        v,
        beta,
        U,
        T,
        N,
        H,
        Dv,
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        BV=bv_mat,
        num_warps=4,
        num_stages=1,
        ONE=_ONE[0],
    )
    kernels["fwd_w"][(num_k_tiles, N, B * H)](
        T_mat,
        k_norm,
        G,
        beta,
        W,
        T,
        N,
        H,
        Dk,
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        BK=bk,
        num_warps=4,
        num_stages=1,
        ONE=_ONE[0],
    )
    return {
        "q_norm": q_norm,
        "k_norm": k_norm,
        "G": G,
        "L": L,
        "T_mat": T_mat,
        "M": M,
        "q_inv": q_inv,
        "k_inv": k_inv,
        "U": U,
        "W": W,
    }


def _kernel_window_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    out: torch.Tensor,
    init_state: torch.Tensor | None,
    use_l2norm: bool,
    write_final_state: bool,
    keep: list | None = None,
) -> torch.Tensor | None:
    """One window's forward. ``keep`` (a list): the window's preparation and its per-chunk
    states and new values (the forward recurrence's SAVE_STATES outputs, written beside its
    output in the same sweep) are appended to it, for ``_kernel_window_backward`` to take
    instead of computing them again: the same kernels on the same inputs, so the same values."""
    kernels = _load_kernels()
    B, T, H, Dv = v.shape
    Dk = q.shape[-1]
    N = (T + 63) // 64
    bk_rec = 16 if Dk <= 16 else (32 if Dk <= 32 else 64)
    num_k_rec = (Dk + bk_rec - 1) // bk_rec
    bv_rec = 16 if Dv <= 16 else 32
    cdiv = kernels["cdiv"]

    with torch.cuda.device(q.device):
        ws = _launch_window_prep(kernels, q, k, v, g, beta, use_l2norm)
        final_state = (
            torch.empty((B, H, Dk, Dv), dtype=torch.float32, device=q.device)
            if write_final_state
            else ws["U"]
        )
        init_arg = init_state.contiguous() if init_state is not None else ws["U"]
        S_all = V_new_all = ws["U"]
        if keep is not None:
            S_all = torch.empty((B, H, N, Dk, Dv), dtype=torch.float32, device=q.device)
            V_new_all = torch.empty((B, H, N, 64, Dv), dtype=torch.float32, device=q.device)
            keep.append((ws, S_all, V_new_all))
        kernels["fwd_recurrence"][(cdiv(Dv, bv_rec), B * H)](
            ws["q_norm"],
            ws["k_norm"],
            ws["G"],
            ws["M"],
            ws["U"],
            ws["W"],
            init_arg,
            out,
            final_state,
            S_all,
            V_new_all,
            T,
            N,
            H,
            Dk,
            Dv,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            BK=bk_rec,
            BV=bv_rec,
            NUM_K_TILES=num_k_rec,
            HAS_INIT_STATE=init_state is not None,
            WRITE_OUT=True,
            WRITE_FINAL_STATE=write_final_state,
            SAVE_STATES=keep is not None,
            CAST_OUT=out.dtype != torch.float32,
            num_warps=4,
            num_stages=1,
            ONE=_ONE[0],
        )
    return final_state if write_final_state else None


def _kernel_window_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    init_state: torch.Tensor | None,
    grad_out: torch.Tensor | None,
    grad_state_out: torch.Tensor | None,
    grad_q: torch.Tensor | None,
    grad_k: torch.Tensor | None,
    grad_v: torch.Tensor | None,
    grad_g: torch.Tensor | None,
    grad_beta: torch.Tensor | None,
    need_ds_init: bool,
    use_l2norm: bool,
    kept: tuple | None = None,
) -> torch.Tensor | None:
    """One window's backward; ``kept``: its forward's preparation and states
    (``_kernel_window_forward``'s ``keep``), taken instead of computing them again (its
    buffers are the backward's scratch from here)."""
    kernels = _load_kernels()
    B, T, H, Dv = v.shape
    Dk = q.shape[-1]
    N = (T + 63) // 64
    device = q.device
    bk, num_k_tiles, _, _ = _choose_tile_dims(Dk, Dv)
    bk_rec = 16 if Dk <= 16 else (32 if Dk <= 32 else 64)
    num_k_rec = (Dk + bk_rec - 1) // bk_rec
    bv_rec = 16 if Dv <= 16 else 32
    # For bwd_state_recurrence, BK=128 (8 warps) wins at large B*H (768 CTAs = 6 full waves),
    # whereas BK=64 (4 warps) keeps 2-3 CTAs/SM and avoids 2-wave quantization at B=1 (192 CTAs).
    if Dk > 64 and B * H >= 128:
        bk_bwd_rec = 128
        bwd_rec_warps = 8
    else:
        bk_bwd_rec = bk_rec
        bwd_rec_warps = 4
    num_k_bwd_rec = (Dk + bk_bwd_rec - 1) // bk_bwd_rec
    bv_vred = 16 if Dv <= 16 else (32 if Dv <= 32 else 64)
    num_v_tiles_vred = (Dv + bv_vred - 1) // bv_vred
    vred_warps = 8 if bv_vred == 64 else 4
    bk_kred = 16 if Dk <= 16 else (32 if Dk <= 32 else 64)
    num_k_kred = (Dk + bk_kred - 1) // bk_kred
    bv_kred = 16 if Dv <= 16 else (32 if Dv <= 32 else 64)
    num_v_tiles_kred = (Dv + bv_kred - 1) // bv_kred
    kred_warps = 8 if bk_kred == 64 else 4
    k_sub = bk_kred // bk
    scale = float(Dk**-0.5)
    inv_scale = float(math.sqrt(Dk))
    cdiv = kernels["cdiv"]

    bk_dldm = 16 if Dk <= 16 else (32 if Dk <= 32 else 64)
    num_k_dldm = cdiv(Dk, bk_dldm)
    dldm_warps = 8 if bk_dldm == 64 else 4

    with torch.cuda.device(device):
        if kept is not None:
            ws, S_all, V_new_all = kept
        else:
            ws = _launch_window_prep(kernels, q, k, v, g, beta, use_l2norm)
            S_all = torch.empty((B, H, N, Dk, Dv), dtype=torch.float32, device=device)
            V_new_all = torch.empty((B, H, N, 64, Dv), dtype=torch.float32, device=device)
        init_arg = init_state.contiguous() if init_state is not None else ws["U"]

        if kept is None:  # the forward's states again (else its own, kept)
            kernels["fwd_recurrence"][(cdiv(Dv, bv_rec), B * H)](
                ws["q_norm"],
                ws["k_norm"],
                ws["G"],
                ws["M"],
                ws["U"],
                ws["W"],
                init_arg,
                ws["U"],
                ws["U"],
                S_all,
                V_new_all,
                T,
                N,
                H,
                Dk,
                Dv,
                0,
                0,
                0,
                0,
                BK=bk_rec,
                BV=bv_rec,
                NUM_K_TILES=num_k_rec,
                HAS_INIT_STATE=init_state is not None,
                WRITE_OUT=False,
                WRITE_FINAL_STATE=False,
                SAVE_STATES=True,
                CAST_OUT=False,
                num_warps=4,
                num_stages=1,
                ONE=_ONE[0],
            )

        dS_all = torch.empty((B, H, N, Dk, Dv), dtype=torch.float32, device=device)
        dV_new_all = torch.empty((B, H, N, 64, Dv), dtype=torch.float32, device=device)
        dS_init = (
            torch.empty((B, H, Dk, Dv), dtype=torch.float32, device=device)
            if need_ds_init
            else dS_all
        )
        has_do = grad_out is not None
        dO_arg = grad_out if has_do else ws["U"]
        sdo = (
            (grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3))
            if has_do
            else (0, 0, 0, 0)
        )
        has_ds_final = grad_state_out is not None
        dS_fin_arg = grad_state_out.contiguous() if has_ds_final else dS_all

        kernels["bwd_state_recurrence"][(cdiv(Dv, bv_rec), B * H)](
            ws["q_norm"],
            ws["k_norm"],
            ws["G"],
            ws["M"],
            ws["W"],
            dO_arg,
            dS_fin_arg,
            dS_all,
            dV_new_all,
            dS_init,
            T,
            N,
            H,
            Dk,
            Dv,
            sdo[0],
            sdo[1],
            sdo[2],
            sdo[3],
            BK=bk_bwd_rec,
            BV=bv_rec,
            NUM_K_TILES=num_k_bwd_rec,
            HAS_DO=has_do,
            HAS_DS_FINAL=has_ds_final,
            WRITE_DS_INIT=need_ds_init,
            num_warps=bwd_rec_warps,
            num_stages=1,
            ONE=_ONE[0],
        )

        # L is dead after triangular inversion and M is dead after state sweep; reuse across
        # launches.
        dL_v = ws["L"]
        dM_acc = ws["M"]
        dbeta_v = torch.empty((B, H, N, 64), dtype=torch.float32, device=device)
        write_dv = grad_v is not None
        dv_arg = grad_v if write_dv else v
        sdv = (
            (grad_v.stride(0), grad_v.stride(1), grad_v.stride(2), grad_v.stride(3))
            if write_dv
            else (0, 0, 0, 0)
        )

        kernels["bwd_v_reduce"][(2 if has_do else 1, N, B * H)](
            ws["T_mat"],
            v,
            beta,
            ws["U"],
            dO_arg,
            V_new_all,
            dV_new_all,
            dv_arg,
            dL_v,
            dM_acc,
            dbeta_v,
            T,
            N,
            H,
            Dv,
            num_v_tiles_vred,
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            sdo[0],
            sdo[1],
            sdo[2],
            sdo[3],
            sdv[0],
            sdv[1],
            sdv[2],
            sdv[3],
            BV=bv_vred,
            WRITE_DV=write_dv,
            CAST_DV=write_dv and grad_v.dtype != torch.float32,
            num_warps=vred_warps,
            num_stages=1,
            ONE=_ONE[0],
        )

        dQ_e = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
        dK_e = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
        dK_be = torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
        dgamma_part = torch.empty(
            (B, H, N, num_k_tiles), dtype=torch.float32, device=device
        )

        kernels["bwd_k_reduce"][(num_k_kred, N, B * H)](
            S_all,
            dS_all,
            V_new_all,
            dV_new_all,
            dO_arg,
            ws["T_mat"],
            dQ_e,
            dK_e,
            dK_be,
            dgamma_part,
            T,
            N,
            H,
            Dk,
            Dv,
            num_v_tiles_kred,
            sdo[0],
            sdo[1],
            sdo[2],
            sdo[3],
            BK=bk_kred,
            BV=bv_kred,
            NUM_K_TILES_OUT=num_k_tiles,
            K_SUB=k_sub,
            HAS_DO=has_do,
            HAS_INIT_STATE=init_state is not None,
            HAS_DS_FINAL=has_ds_final,
            num_warps=kred_warps,
            num_stages=1,
            ONE=_ONE[0],
        )

        # T_mat is dead after bwd_k_reduce; reuse it for dL_P.
        dL_P = ws["T_mat"]
        dM_P = torch.empty((B, H, N, 64, 64), dtype=torch.float32, device=device)
        kernels["bwd_dL_dM_P"][(N, B * H)](
            dL_v,
            dM_acc,
            ws["W"],
            dK_be,
            ws["G"],
            dL_P,
            dM_P,
            N,
            Dk,
            num_k_dldm,
            BK=bk_dldm,
            HAS_DO=has_do,
            num_warps=dldm_warps,
            num_stages=1,
            ONE=_ONE[0],
        )

        write_dq = grad_q is not None
        write_dk = grad_k is not None
        write_dg = grad_g is not None
        write_dbeta = grad_beta is not None

        if use_l2norm:
            # W is dead after bwd_dL_dM_P; reuse it for dQ_tmp.
            dQ_tmp = ws["W"]
            dK_tmp = (
                torch.empty((B, H, N * 64, Dk), dtype=torch.float32, device=device)
                if write_dk
                else dK_e
            )
            dq_stage = dQ_tmp
            dk_stage = dK_tmp
            # Map [B, H, N*64, Dk] into (b, t, h, d) strides for uniform store addressing.
            sdq_stage = (
                (dQ_tmp.stride(0), dQ_tmp.stride(2), dQ_tmp.stride(1), dQ_tmp.stride(3))
                if write_dq
                else (0, 0, 0, 0)
            )
            sdk_stage = (
                (dK_tmp.stride(0), dK_tmp.stride(2), dK_tmp.stride(1), dK_tmp.stride(3))
                if write_dk
                else (0, 0, 0, 0)
            )
            cast_dq_stage = False
            cast_dk_stage = False
        else:
            dQ_tmp = dQ_e
            dK_tmp = dK_e
            dq_stage = grad_q if write_dq else q
            dk_stage = grad_k if write_dk else k
            sdq_stage = (
                (grad_q.stride(0), grad_q.stride(1), grad_q.stride(2), grad_q.stride(3))
                if write_dq
                else (0, 0, 0, 0)
            )
            sdk_stage = (
                (grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3))
                if write_dk
                else (0, 0, 0, 0)
            )
            cast_dq_stage = write_dq and grad_q.dtype != torch.float32
            cast_dk_stage = write_dk and grad_k.dtype != torch.float32

        dG_part = torch.empty(
            (B, H, N, num_k_tiles, 64), dtype=torch.float32, device=device
        )
        dbeta_part = torch.empty(
            (B, H, N, num_k_tiles, 64), dtype=torch.float32, device=device
        )
        dG_last_part = torch.empty(
            (B, H, N, num_k_tiles), dtype=torch.float32, device=device
        )

        kernels["bwd_qk_gb_tile"][(num_k_tiles, N, B * H)](
            dL_P,
            dM_P,
            dK_be,
            ws["G"],
            beta,
            dgamma_part,
            ws["q_norm"],
            ws["k_norm"],
            dQ_e,
            dK_e,
            dq_stage,
            dk_stage,
            dG_part,
            dbeta_part,
            dG_last_part,
            T,
            N,
            H,
            Dk,
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            sdq_stage[0],
            sdq_stage[1],
            sdq_stage[2],
            sdq_stage[3],
            sdk_stage[0],
            sdk_stage[1],
            sdk_stage[2],
            sdk_stage[3],
            scale,
            BK=bk,
            NUM_K_TILES=num_k_tiles,
            APPLY_SCALE_TO_DQ=not use_l2norm,
            WRITE_DQ=write_dq,
            WRITE_DK=write_dk,
            CAST_DQ=cast_dq_stage,
            CAST_DK=cast_dk_stage,
            num_warps=8,
            num_stages=1,
            ONE=_ONE[0],
        )

        dq_arg = grad_q if write_dq else q
        dk_arg = grad_k if write_dk else k
        sdq = (
            (grad_q.stride(0), grad_q.stride(1), grad_q.stride(2), grad_q.stride(3))
            if write_dq
            else (0, 0, 0, 0)
        )
        sdk = (
            (grad_k.stride(0), grad_k.stride(1), grad_k.stride(2), grad_k.stride(3))
            if write_dk
            else (0, 0, 0, 0)
        )
        dg_arg = grad_g if write_dg else g
        sdg = (
            (grad_g.stride(0), grad_g.stride(1), grad_g.stride(2))
            if write_dg
            else (0, 0, 0)
        )
        db_arg = grad_beta if write_dbeta else beta
        sdb = (
            (grad_beta.stride(0), grad_beta.stride(1), grad_beta.stride(2))
            if write_dbeta
            else (0, 0, 0)
        )

        kernels["bwd_finalize"][(N, B * H)](
            dG_part,
            dbeta_part,
            dG_last_part,
            dbeta_v,
            ws["q_norm"],
            ws["k_norm"],
            dQ_tmp,
            dK_tmp,
            ws["q_inv"],
            ws["k_inv"],
            dq_arg,
            dk_arg,
            dg_arg,
            db_arg,
            T,
            N,
            H,
            Dk,
            num_k_tiles,
            sdq[0],
            sdq[1],
            sdq[2],
            sdq[3],
            sdk[0],
            sdk[1],
            sdk[2],
            sdk[3],
            sdg[0],
            sdg[1],
            sdg[2],
            sdb[0],
            sdb[1],
            sdb[2],
            scale,
            inv_scale,
            BK=bk,
            USE_L2NORM=use_l2norm,
            WRITE_DQ=write_dq,
            WRITE_DK=write_dk,
            WRITE_DG=write_dg,
            WRITE_DBETA=write_dbeta,
            CAST_DQ=write_dq and grad_q.dtype != torch.float32,
            CAST_DK=write_dk and grad_k.dtype != torch.float32,
            CAST_DG=write_dg and grad_g.dtype != torch.float32,
            CAST_DBETA=write_dbeta and grad_beta.dtype != torch.float32,
            num_warps=4,
            num_stages=1,
        )

    return dS_init if need_ds_init else None


class _KernelWindowedGatedDeltaRuleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None,
        chunk_size: int,
        window_size: int,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
    ):
        ctx.set_materialize_grads(False)
        batch_size, seq_len, num_heads, v_head_dim = value.shape
        out = torch.empty(
            (batch_size, seq_len, num_heads, v_head_dim),
            dtype=query.dtype,
            device=query.device,
        )

        bounds = _window_bounds(seq_len, window_size, chunk_size)
        num_windows = len(bounds)
        edge_states: list[torch.Tensor] = []
        state = initial_state
        # in a rematerialization (keeping_forward): the last windows' preparation and states,
        # up to KEEP_TOKENS tokens across the rows (one row of 2,048 tokens: both its windows),
        # kept for their backwards (the first windows the backward takes; it computed them again
        # from the inputs): the same values, those windows' backwards less a forward. Held only
        # until that backward, which follows at once; a longer call's earlier windows compute
        # theirs again as before, so what a call keeps does not grow with its length.
        kept: list = [[] for _ in range(num_windows)]
        rows = int(query.shape[0])
        first_kept = num_windows
        # not in a graph's capture: its backward frees what it kept into the graphs' shared
        # pool, which a later capture may take while this forward's backward still waits
        if _KEEPING[0] > 0 and not torch.cuda.is_current_stream_capturing():
            tokens = 0
            while first_kept > 0:
                s, e = bounds[first_kept - 1]
                if tokens + rows * (e - s) > KEEP_TOKENS:
                    break
                tokens += rows * (e - s)
                first_kept -= 1

        for w, (s, e) in enumerate(bounds):
            need_state_out = (w + 1 < num_windows) or output_final_state
            state = _kernel_window_forward(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                out[:, s:e],
                state,
                use_qk_l2norm_in_kernel,
                need_state_out,
                keep=kept[w] if w >= first_kept else None,
            )
            if w + 1 < num_windows:
                assert state is not None
                edge_states.append(state)

        final_state = state if output_final_state else None
        ctx.save_for_backward(query, key, value, g, beta, initial_state, *edge_states)
        ctx.kept = kept
        ctx.chunk_size = chunk_size
        ctx.bounds = bounds
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        return out, final_state

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final_state: torch.Tensor | None):
        # The backward's launches run when autograd calls this, after the forward's handler in
        # kernel_chunk_gated_delta_rule returned: the same translation and mark here.
        try:
            return _KernelWindowedGatedDeltaRuleFn._backward(ctx, grad_out, grad_final_state)
        except Exception as exc:
            failure = _as_kernel_failure(exc)
            if failure is exc:
                raise
            raise failure from exc

    @staticmethod
    def _backward(ctx, grad_out: torch.Tensor | None, grad_final_state: torch.Tensor | None):
        needs = ctx.needs_input_grad[:6]
        if not any(needs) or (grad_out is None and grad_final_state is None):
            return (None,) * 10

        saved = ctx.saved_tensors
        query, key, value, g, beta, initial_state = saved[:6]
        edge_states = saved[6:]
        bounds = ctx.bounds
        use_l2norm = ctx.use_qk_l2norm_in_kernel
        num_windows = len(bounds)

        # Match the reference's [B, H, T, ...]-transposed gradient layout; query stays None
        # on final-state-only backward because query never enters the state update.
        heads = value.shape[2]  # q and k may have fewer (supports_kernel): summed back below
        grad_q = (_alloc_bht_heads(query, heads) if (needs[0] and grad_out is not None)
                  else None)
        grad_k = _alloc_bht_heads(key, heads) if needs[1] else None
        # v's, g's and beta's in their [B, T, ...] order: their backward reshapes them so (a copy
        # of the [B, H, T] layout) and sums nothing over them, so the same values
        grad_v, grad_g, grad_beta = (torch.empty(t.shape, dtype=t.dtype, device=t.device)
                                     if need else None
                                     for t, need in ((value, needs[2]), (g, needs[3]),
                                                     (beta, needs[4])))
        grad_init: torch.Tensor | None = None

        grad_state = (
            grad_final_state.to(torch.float32).contiguous()
            if grad_final_state is not None
            else None
        )
        need_carry_grad = any(needs[1:6])
        kept = [k[0] if k else None for k in (getattr(ctx, "kept", None) or [])]
        kept += [None] * (num_windows - len(kept))
        ctx.kept = None  # one backward takes them (its scratch from here)

        for w in range(num_windows - 1, -1, -1):
            s, e = bounds[w]
            window_kept, kept[w] = kept[w], None  # freed as the windows go
            win_state_in = initial_state if w == 0 else edge_states[w - 1]
            need_ds_init = (w > 0 and need_carry_grad) or (
                w == 0 and needs[5] and initial_state is not None
            )

            next_grad_state = _kernel_window_backward(
                query[:, s:e],
                key[:, s:e],
                value[:, s:e],
                g[:, s:e],
                beta[:, s:e],
                win_state_in,
                grad_out[:, s:e] if grad_out is not None else None,
                grad_state,
                grad_q[:, s:e] if grad_q is not None else None,
                grad_k[:, s:e] if grad_k is not None else None,
                grad_v[:, s:e] if grad_v is not None else None,
                grad_g[:, s:e] if grad_g is not None else None,
                grad_beta[:, s:e] if grad_beta is not None else None,
                need_ds_init,
                use_l2norm,
                kept=window_kept,
            )
            del window_kept
            if w == 0 and need_ds_init and next_grad_state is not None:
                assert initial_state is not None
                grad_init = (
                    next_grad_state.to(initial_state.dtype)
                    if initial_state.dtype != torch.float32
                    else next_grad_state
                )
            else:
                grad_state = next_grad_state

        if grad_q is not None and query.shape[2] != heads:
            grad_q = _sum_heads(grad_q, query.shape[2])
        if grad_k is not None and key.shape[2] != heads:
            grad_k = _sum_heads(grad_k, key.shape[2])
        return (
            grad_q,
            grad_k,
            grad_v,
            grad_g,
            grad_beta,
            grad_init,
            None,
            None,
            None,
            None,
        )


def supports_kernel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: torch.Tensor | None = None,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for whether Stage 2 kernels accept these inputs."""
    if chunk_size != 64:
        return False, f"unsupported chunk_size {chunk_size} (kernel requires 64)"
    if query.device.type != "cuda":
        return False, f"device {query.device.type} is not a GPU"
    tensors = (query, key, value, g, beta) + (
        (initial_state,) if initial_state is not None else ()
    )
    if any(t.device != query.device for t in tensors):
        return False, "all inputs must reside on the same device"
    allowed = (torch.float32, torch.bfloat16, torch.float16)
    if any(t.dtype not in allowed for t in tensors):
        return False, "unsupported input dtype"
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        return False, "unexpected tensor ranks"
    B, T, Hk, Dk = query.shape
    if key.shape != (B, T, Hk, Dk):
        return False, "query and key shapes must match"
    Hq = value.shape[2]  # q and k of Hq or a divisor of it: read at head h // (Hq // Hk)
    if value.shape[:2] != (B, T) or Hk < 1 or Hq % Hk:
        return False, "head count must match across query, key and value"
    if g.shape != (B, T, Hq) or beta.shape != (B, T, Hq):
        return False, "g and beta shapes must match [B, T, H]"
    Dv = value.shape[3]
    if initial_state is not None and tuple(initial_state.shape) != (B, Hq, Dk, Dv):
        return False, "initial_state shape mismatch"
    if Dk < 1 or Dk > 128 or Dv < 1:
        return False, f"unsupported head dims ({Dk}, {Dv}); kernel supports Dk in 1..128"
    if not 0 < B * Hq <= 65535:  # the launches put rows x heads on a grid axis capped at 65,535
        return False, f"{B} rows x {Hq} heads (the kernel takes 1 to 65,535)"
    return True, "supported"


def _run_kernel_unchecked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
    window_size: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_len, num_heads, v_head_dim = value.shape
    k_head_dim = key.shape[-1]
    if seq_len == 0:
        out = torch.empty(
            (batch_size, 0, num_heads, v_head_dim),
            dtype=query.dtype,
            device=query.device,
        )
        if not output_final_state:
            return out, None
        if initial_state is None:
            return out, torch.zeros(
                (batch_size, num_heads, k_head_dim, v_head_dim),
                dtype=torch.float32,
                device=query.device,
            )
        return out, initial_state.to(torch.float32)

    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (query, key, value, g, beta, initial_state)
    )
    if not needs_grad:
        with torch.no_grad():
            out = torch.empty(
                (batch_size, seq_len, num_heads, v_head_dim),
                dtype=query.dtype,
                device=query.device,
            )
            bounds = _window_bounds(seq_len, window_size, chunk_size)
            num_windows = len(bounds)
            state = initial_state
            for w, (s, e) in enumerate(bounds):
                need_state_out = (w + 1 < num_windows) or output_final_state
                state = _kernel_window_forward(
                    query[:, s:e],
                    key[:, s:e],
                    value[:, s:e],
                    g[:, s:e],
                    beta[:, s:e],
                    out[:, s:e],
                    state,
                    use_qk_l2norm_in_kernel,
                    need_state_out,
                )
            return out, (state if output_final_state else None)

    return _KernelWindowedGatedDeltaRuleFn.apply(
        query,
        key,
        value,
        g,
        beta,
        initial_state,
        chunk_size,
        window_size,
        output_final_state,
        use_qk_l2norm_in_kernel,
    )


def _check_close(
    name: str, got: torch.Tensor, want: torch.Tensor, atol: float, rtol: float
) -> tuple[bool, float, float, str]:
    if not torch.isfinite(got).all():
        return False, float("inf"), float("inf"), f"{name} contains non-finite values"
    diff = (got.float() - want.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_ref = float(want.float().abs().max().item()) if want.numel() else 0.0
    limit = atol + rtol * max_ref
    if max_abs > limit:
        return (
            False,
            max_abs,
            max_abs / max(max_ref, 1e-12),
            f"{name} max abs diff {max_abs:.3e} exceeds limit {limit:.3e} (max ref {max_ref:.3e})",
        )
    return True, max_abs, max_abs / max(max_ref, 1e-12), ""


def clear_probe_cache() -> None:
    """Clear cached per-card probe results."""
    _PROBE_CACHE.clear()


def _probe_in_process(dev: torch.device, chunk_size: int) -> dict[str, Any]:
    """Execute the Stage 2 accuracy and determinism checks directly on ``dev``: always of the
    fp32-accurate kernels (``_ONE``), at the probe's own tolerances."""
    one, _ONE[0] = _ONE[0], False
    try:
        return _probe_checks(dev, chunk_size)
    finally:
        _ONE[0] = one


def _probe_checks(dev: torch.device, chunk_size: int) -> dict[str, Any]:
    try:
        _load_kernels()

        def _run_case(
            B: int,
            T: int,
            H: int,
            Dk: int,
            Dv: int,
            W: int,
            dtype: torch.dtype,
            fwd_atol: float,
            fwd_rtol: float,
            bwd_atol: float,
            bwd_rtol: float,
            seed: int,
        ) -> tuple[bool, str, dict[str, float]]:
            gen = torch.Generator(device=dev).manual_seed(seed)
            q0 = torch.randn((B, T, H, Dk), generator=gen, device=dev, dtype=dtype)
            k0 = torch.randn((B, T, H, Dk), generator=gen, device=dev, dtype=dtype)
            v0 = torch.randn((B, T, H, Dv), generator=gen, device=dev, dtype=dtype)
            # Keep decay in fp32 as in the linear-attention module.
            g0 = -torch.rand((B, T, H), generator=gen, device=dev, dtype=torch.float32) * 0.1
            b0 = torch.rand((B, T, H), generator=gen, device=dev, dtype=dtype)
            s0 = (
                torch.randn((B, H, Dk, Dv), generator=gen, device=dev, dtype=torch.float32)
                * 0.2
            )
            ro = torch.randn((B, T, H, Dv), generator=gen, device=dev, dtype=dtype)
            rs = torch.randn((B, H, Dk, Dv), generator=gen, device=dev, dtype=torch.float32)

            def _eval(use_kernel: bool):
                ts = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, b0, s0)]
                with torch.enable_grad():
                    if use_kernel:
                        out, fin = _run_kernel_unchecked(
                            ts[0],
                            ts[1],
                            ts[2],
                            ts[3],
                            ts[4],
                            chunk_size=chunk_size,
                            initial_state=ts[5],
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                            window_size=W,
                        )
                    else:
                        out, fin = reference_chunk_gated_delta_rule(
                            ts[0],
                            ts[1],
                            ts[2],
                            ts[3],
                            ts[4],
                            chunk_size=chunk_size,
                            initial_state=ts[5],
                            output_final_state=True,
                            use_qk_l2norm_in_kernel=True,
                        )
                    assert fin is not None
                    loss = (out.float() * ro.float()).sum() + (fin * rs).sum()
                    loss.backward()
                torch.cuda.synchronize(dev)
                return out.detach(), fin.detach(), [t.grad.detach() for t in ts]

            ref_out, ref_fin, ref_grads = _eval(False)
            got_out, got_fin, got_grads = _eval(True)
            got_out2, got_fin2, got_grads2 = _eval(True)

            if not torch.equal(got_out, got_out2) or not torch.equal(got_fin, got_fin2):
                return False, "forward is not bitwise deterministic across runs", {}
            for name, g1, g2 in zip(
                ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got_grads, got_grads2
            ):
                if not torch.equal(g1, g2):
                    return False, f"backward {name} is not bitwise deterministic across runs", {}

            metrics: dict[str, float] = {}
            for name, got, want, atol, rtol in (
                ("out", got_out, ref_out, fwd_atol, fwd_rtol),
                ("final_state", got_fin, ref_fin, fwd_atol, fwd_rtol),
                ("dq", got_grads[0], ref_grads[0], bwd_atol, bwd_rtol),
                ("dk", got_grads[1], ref_grads[1], bwd_atol, bwd_rtol),
                ("dv", got_grads[2], ref_grads[2], bwd_atol, bwd_rtol),
                ("dg", got_grads[3], ref_grads[3], bwd_atol, bwd_rtol),
                ("dbeta", got_grads[4], ref_grads[4], bwd_atol, bwd_rtol),
                ("dinit", got_grads[5], ref_grads[5], bwd_atol, bwd_rtol),
            ):
                ok, max_abs, _, err = _check_close(name, got, want, atol, rtol)
                metrics[name] = max_abs
                if not ok:
                    return False, err, metrics
            return True, "", metrics

        with torch.cuda.device(dev):
            # Case 1: four K-tiles (Dk=128), multi-window, non-multiple of 64 tail, fp32.
            ok, err, m1 = _run_case(
                1,
                137,
                2,
                128,
                128,
                64,
                torch.float32,
                FWD_ATOL_FP32,
                FWD_RTOL_FP32,
                BWD_ATOL_FP32,
                BWD_RTOL_FP32,
                seed=11,
            )
            if not ok:
                return {"ok": False, "mode": "windowed", "why": f"probe fp32 failed: {err}"}

            # Case 2: single K-tile (Dk=32), batch > 1 (non-contiguous slices), mixed bf16/fp32.
            ok, err, m2 = _run_case(
                2,
                128,
                2,
                32,
                32,
                64,
                torch.bfloat16,
                MIXED_ATOL_BF16,
                MIXED_RTOL_BF16,
                MIXED_ATOL_BF16,
                MIXED_RTOL_BF16,
                seed=17,
            )
            if not ok:
                return {"ok": False, "mode": "windowed", "why": f"probe bf16 failed: {err}"}

        return {
            "ok": True,
            "mode": "kernel",
            "why": "probe passed (fp32 and bf16 forward, backward, and determinism verified)",
            "fp32_max_abs": m1,
            "bf16_max_abs": m2,
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "windowed",
            "why": f"probe failed: {type(exc).__name__}: {exc}",
        }


def _probe_subprocess(dev_idx: int, chunk_size: int, timeout: int = 180) -> dict[str, Any]:
    """Run the card probe in a child process so a device fault cannot poison the caller."""
    repo_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root

    script = (
        "import json, torch; "
        "from poros.core.linear_attention import _probe_in_process; "
        f"rec = _probe_in_process(torch.device('cuda', {dev_idx}), {chunk_size}); "
        f"print({_PROBE_PREFIX!r} + json.dumps(rec), flush=True)"
    )
    try:
        proc = subprocess.run(
            # -P: the working folder stays off the child's sys.path
            [sys.executable, "-P", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "mode": "windowed",
            "why": f"probe timed out after {timeout}s",
        }
    except Exception as exc:
        return {
            "ok": False,
            "mode": "windowed",
            "why": f"probe launch failed: {type(exc).__name__}: {exc}",
        }

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_PROBE_PREFIX):
            try:
                parsed = json.loads(line[len(_PROBE_PREFIX) :])
                if isinstance(parsed, dict) and "ok" in parsed and "mode" in parsed:
                    return parsed
            except Exception:
                break

    stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
    detail = stderr_lines[-1] if stderr_lines else f"exit code {proc.returncode}"
    return {
        "ok": False,
        "mode": "windowed",
        "why": f"probe subprocess failed (rc={proc.returncode}): {detail}",
    }


def probe(
    device: torch.device | str | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    force: bool = False,
    isolate: bool = True,
) -> dict[str, Any]:
    """Validate Stage 2 kernels on ``device`` against the exact reference and cache the result."""
    if not torch.cuda.is_available():
        return {
            "ok": False,
            "mode": "windowed",
            "why": "gpu device unavailable",
        }
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return {
            "ok": False,
            "mode": "windowed",
            "why": f"device {dev} is not a GPU",
        }
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    dev = torch.device("cuda", dev_idx)
    key = (dev_idx, chunk_size)
    if not force and key in _PROBE_CACHE:
        return dict(_PROBE_CACHE[key])

    if chunk_size != 64:
        rec = {
            "ok": False,
            "mode": "windowed",
            "why": f"unsupported chunk_size {chunk_size} (kernel requires 64)",
        }
        _PROBE_CACHE[key] = rec
        return dict(rec)

    rec = (
        _probe_subprocess(dev_idx, chunk_size)
        if isolate
        else _probe_in_process(dev, chunk_size)
    )
    _PROBE_CACHE[key] = rec
    return dict(rec)


#: direct calls in this process that ran the reference instead, by reason (an input the kernel
#: never takes); an installed model never detours (``_ModelRule``)
_KERNEL_FALLBACKS: dict[str, int] = {}


def kernel_fallbacks() -> dict[str, int]:
    """Kernel calls in this process that ran the reference instead, by reason."""
    return dict(_KERNEL_FALLBACKS)


def reset_kernel_fallbacks() -> None:
    """Start this process's count again."""
    _KERNEL_FALLBACKS.clear()


def _reference_instead(why: str, *args: Any, **kwargs: Any):
    # A direct caller's inputs the kernel never takes: the reference, counted. An installed
    # model never comes here (``_ModelRule``: one verdict per model, and a raise after it).
    _KERNEL_FALLBACKS[why] = _KERNEL_FALLBACKS.get(why, 0) + 1
    kwargs.pop("window_size", None)
    return reference_chunk_gated_delta_rule(*args, **kwargs)


# A kernel that failed during a run.
KERNEL_FAILED = ("A linear-attention kernel call failed ({why}). The run stopped and discarded "
                 "this update instead of switching to standard mode.")
KERNEL_FAILED_REMEDY = ("Set linear_attention: reference and unset POROS_LINEAR_ATTENTION, then "
                        "start a new run (from scratch or with --from) to use the standard "
                        "implementation. Resuming a checkpoint keeps its recorded mode.")


def _is_out_of_memory(exc: BaseException) -> bool:
    """Every form of out of memory: torch's own error, and a runtime error from the compiler or
    the launcher that says it."""
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _kernel_failed(why: str) -> Exception:
    from poros.core.errors import PorosStackUnsupportedError

    exc = PorosStackUnsupportedError(KERNEL_FAILED.format(why=why),
                                     remediation=KERNEL_FAILED_REMEDY)
    exc.poros_kernel_failed = True  # the update in progress is dropped (poros.train.run)
    return exc


# A call the installed path never takes.
PATH_REFUSED = ("The linear-attention mode set by linear_attention or POROS_LINEAR_ATTENTION "
                "does not support {what} (it needs unpacked rows and [B, T] attention masks). "
                "Training stopped and discarded the current update.")


def _path_refused(what: str) -> Exception:
    from poros.core.errors import PorosStackUnsupportedError

    exc = PorosStackUnsupportedError(PATH_REFUSED.format(what=what),
                                     remediation=KERNEL_FAILED_REMEDY)
    exc.poros_kernel_failed = True  # the update in progress is dropped (poros.train.run)
    return exc


def _as_kernel_failure(exc: BaseException) -> BaseException:
    """What a kernel launch's error goes up as: CUDA's own out of memory as it came, a launcher's
    or compiler's out of memory (a plain RuntimeError) as ``torch.OutOfMemoryError`` caused by
    it, so every out-of-memory handler a run has takes it; a failure the kernel already marked
    as is; anything else as the kernel's own failure. Each marked ``poros_kernel_failed`` so the
    update in progress is dropped before it goes on."""
    if getattr(exc, "poros_kernel_failed", False):
        return exc
    if isinstance(exc, torch.OutOfMemoryError):
        exc.poros_kernel_failed = True
        return exc
    if _is_out_of_memory(exc):
        oom = torch.OutOfMemoryError(str(exc))
        oom.poros_kernel_failed = True
        return oom
    return _kernel_failed(f"{type(exc).__name__}: {exc}")


def kernel_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    window_size: int = DEFAULT_WINDOW_SIZE,
    require_probe: bool = True,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stage 2 fused GPU chunked gated delta rule with a per-card probe. Inputs the kernel never
    takes (``supports_kernel``: a decision on their device, dtype and shapes alone, the same in a
    forward and its recompute) run the reference, counted in this process (a direct caller's
    detour; an installed model decides once, ``_ModelRule``). A probe that refuses the card, or a
    kernel error, raises (``PorosStackUnsupportedError``; out of memory as it came): nothing
    switches arithmetic mid-run."""
    _validate_window(chunk_size, window_size)
    _refuse_packed(kwargs)

    ok, why = supports_kernel(
        query, key, value, g, beta, chunk_size=chunk_size, initial_state=initial_state
    )
    if not ok:
        if query.ndim == key.ndim == value.ndim == 4 and 0 < query.shape[2] < value.shape[2]:
            r = value.shape[2] // query.shape[2]  # the reference takes them repeated
            query, key = query.repeat_interleave(r, dim=2), key.repeat_interleave(r, dim=2)
        return _reference_instead(
            f"inputs the kernel does not take: {why}",
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    if require_probe:
        res = probe(query.device, chunk_size=chunk_size)
        if not res["ok"]:
            raise _kernel_failed(f"the GPU kernel probe did not pass: {res['why']}")
    if window_size == DEFAULT_WINDOW_SIZE:  # the default: as wide as KERNEL_WINDOW_TOKENS allows
        rows = max(1, int(query.shape[0]))
        window_size = max(window_size, KERNEL_WINDOW_TOKENS // rows // chunk_size * chunk_size)

    try:
        return _run_kernel_unchecked(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            window_size=window_size,
        )
    except Exception as exc:
        # No mid-run fallback: a window that ran the reference here could be recomputed on the
        # kernel in its backward (or the other way round), a gradient of other arithmetic than
        # the forward's. The update in progress fails and is discarded; out of memory goes up
        # as it came, for the trainer's own out-of-memory handling.
        failure = _as_kernel_failure(exc)
        if failure is exc:
            raise
        raise failure from exc


# ---------------------------------------------------------------------------
# Model installation / removal
# ---------------------------------------------------------------------------


_REQUIRED_MODULE_ATTRS = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "conv1d",
    "dt_bias",
    "A_log",
    "norm",
    "out_proj",
    "num_v_heads",
    "num_k_heads",
    "head_k_dim",
    "head_v_dim",
    "key_dim",
    "value_dim",
    "conv_kernel_size",
    "activation",
)


def _is_gated_linear_attention_module(module: nn.Module) -> bool:
    return all(hasattr(module, attr) for attr in _REQUIRED_MODULE_ATTRS)


def layer_refusal(module: nn.Module) -> str | None:
    """Why the kernel can never take this Gated DeltaNet layer's calls, from its sizes alone
    (``supports_kernel``'s head-size limits), else None."""
    dk, dv = int(getattr(module, "head_k_dim", 0)), int(getattr(module, "head_v_dim", 0))
    if not 1 <= dk <= 128 or dv < 1:
        return f"head sizes ({dk}, {dv}); the kernel takes a key head of 1 to 128"
    return None


def model_refusal(model: nn.Module) -> str | None:
    """The first of ``model``'s Gated DeltaNet layers the kernel can never take, and why; None
    where it takes every one."""
    for name, module in model.named_modules():
        if _is_gated_linear_attention_module(module):
            why = layer_refusal(module)
            if why is not None:
                return f"{name or 'the layer'}: {why}"
    return None


class _ModelRule:
    """An installed model's kernel rule: one verdict for the whole model, at its first call,
    from what that call is (``supports_kernel``: its device, dtype and shapes); the kernel from
    then on, or the reference for every call where the first one could not take it
    (``on_verdict(path, why)`` tells the run once). After a kernel verdict, a call the kernel
    cannot take raises (the kernel's own failure, marked): nothing switches path mid-run."""

    def __init__(self, on_verdict: Callable[[str, str], None] | None = None) -> None:
        self.path: str | None = None
        self.why = ""
        self.on_verdict = on_verdict
        self.window = DEFAULT_WINDOW_SIZE  # the window a graphed call runs (_kernel_out)

    def bind_kernel(self, why: str) -> None:
        """Decide the kernel now, before any call (a training resume of a kernel run on a card
        whose probe passed): a first call the kernel cannot take then raises, as a later one
        does, instead of choosing the reference for the rest of the run."""
        self.path, self.why = "kernel", why

    def __call__(self, query, key, value, g, beta, chunk_size=DEFAULT_CHUNK_SIZE,
                 initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
                 **kwargs):
        _refuse_packed(kwargs)
        ok, why = supports_kernel(query, key, value, g, beta, chunk_size=chunk_size,
                                  initial_state=initial_state)
        if self.path is None:
            self.path = "kernel" if ok else "reference"
            self.why = (f"on {query.device.type}, {str(query.dtype).replace('torch.', '')}"
                        if ok else f"kernel could not handle these inputs: {why}")
            if self.on_verdict is not None:
                self.on_verdict(self.path, self.why)
        args = dict(chunk_size=chunk_size, initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
        if self.path == "reference":
            return reference_chunk_gated_delta_rule(query, key, value, g, beta, **args)
        if not ok:
            raise _kernel_failed(f"later call unsupported after kernel selection: "
                                 f"{self.why}; {why}")
        window = int(kwargs.get("window_size", DEFAULT_WINDOW_SIZE))
        if (initial_state is None and not output_final_state and use_qk_l2norm_in_kernel
                and chunk_size == DEFAULT_CHUNK_SIZE and query.is_cuda
                and set(kwargs) <= {"window_size"}):
            from poros.core import rule_graphs

            if rule_graphs.graphs_on():  # replayed from a CUDA graph of its shape where one serves
                from poros.moe.qwen4.gdn_graphs import chunk

                self.window = window
                return chunk(query, key, value, g, beta, rule=self._kernel_out), None
        return kernel_chunk_gated_delta_rule(query, key, value, g, beta, **args, **kwargs)

    def _kernel_out(self, query, key, value, g, beta):
        """The kernel's output alone, as a graph captures it (its card probed at the first call)."""
        return kernel_chunk_gated_delta_rule(query, key, value, g, beta,
                                             use_qk_l2norm_in_kernel=True,
                                             window_size=self.window, require_probe=False)[0]


def _infer_probe_device(
    model: nn.Module, explicit: torch.device | str | None
) -> torch.device | None:
    if explicit is not None:
        return torch.device(explicit)
    for p in model.parameters():
        if p.device.type == "cuda":
            return p.device
    for b in model.buffers():
        if b.device.type == "cuda":
            return b.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


def _conv4_silu_ok(module: nn.Module, mixed_qkv: torch.Tensor) -> bool:
    """Whether a call's causal conv is the one ``_CausalConv4SiLUFn`` computes: fp32 on CUDA, a
    frozen depthwise k = 4 kernel without bias, SiLU after it."""
    w = module.conv1d.weight
    return (mixed_qkv.is_cuda and mixed_qkv.dtype == torch.float32 and w.dtype == torch.float32
            and not w.requires_grad and module.conv1d.bias is None
            and tuple(w.shape) == (mixed_qkv.shape[1], 1, 4)
            and module.activation in ("silu", "swish") and not torch.is_autocast_enabled())


def _make_patched_forward(
    orig_bound_forward: Callable[..., Any],
    rule_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    *,
    level: str,
    window_size: int,
    chunk_size: int,
) -> Callable[..., Any]:
    # the kernel path's conv is a kernel too; the reference paths keep F.conv1d (a model rule
    # whose verdict is the reference, from its first call on)
    def fused_conv() -> bool:
        if isinstance(rule_fn, _ModelRule):
            return rule_fn.path != "reference"
        return rule_fn is kernel_chunk_gated_delta_rule

    def kernel_rule() -> bool:  # decided on the kernel (a model's first call decides on copies)
        if isinstance(rule_fn, _ModelRule):
            return rule_fn.path == "kernel"
        return rule_fn is kernel_chunk_gated_delta_rule
    def _patched_forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        cache_params: Any = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if (
            cache_params is not None
            or kwargs.get("cu_seq_lens_q") is not None
            or kwargs.get("cu_seqlens") is not None
            or (attention_mask is not None and attention_mask.ndim != 2)
        ):
            if cache_params is None:
                # a model this code installed (the kernel or the windowed path): an uncached call
                # it cannot take (packed rows, a mask that is not [B, T]) is refused, marked, in
                # both modes and before or after a verdict, never handed to the model's own
                # forward (a second arithmetic in one run, and an unmarked error a resume would
                # treat otherwise); cached decode (eval's generation, no gradient) still goes there
                what = ("packed rows (cu_seqlens)"
                        if kwargs.get("cu_seq_lens_q") is not None
                        or kwargs.get("cu_seqlens") is not None
                        else f"{attention_mask.ndim}D attention masks")
                raise _path_refused(what)
            return orig_bound_forward(
                hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )

        if level == "module":
            return windowed_gated_delta_net_forward(
                self,
                hidden_states,
                attention_mask=attention_mask,
                window_size=window_size,
                chunk_size=chunk_size,
                rule_fn=rule_fn,
            )

        if attention_mask is not None:
            dtype = hidden_states.dtype
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        conv_weight = self.conv1d.weight
        if fused_conv() and _conv4_silu_ok(self, mixed_qkv):
            # the kernel's own conv: k = 4 and its SiLU in one pass each way on [B, T, C]
            from poros.moe.qwen4.gdn_kernels import _CausalConv4SiLUFn

            mixed_qkv = _CausalConv4SiLUFn.apply(mixed_qkv.transpose(1, 2), conv_weight)
        else:
            padding = conv_weight.shape[-1] - 1
            conv_out = F.conv1d(
                mixed_qkv.to(conv_weight.dtype),
                weight=conv_weight,
                bias=self.conv1d.bias,
                padding=padding,
                groups=mixed_qkv.shape[1],
            )[:, :, :seq_len]
            conv_out = _apply_activation(conv_out, self.activation)
            mixed_qkv = conv_out.to(mixed_qkv.dtype).transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        repeat_factor = self.num_v_heads // self.num_k_heads
        if repeat_factor > 1 and not kernel_rule():  # the kernel reads them at h // factor
            query = query.repeat_interleave(repeat_factor, dim=2)
            key = key.repeat_interleave(repeat_factor, dim=2)

        core_attn_out, _ = rule_fn(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            window_size=window_size,
        )

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    return _patched_forward


def install(
    model: nn.Module,
    mode: str = "windowed",
    *,
    level: str = "rule",
    window_size: int = DEFAULT_WINDOW_SIZE,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    device: torch.device | str | None = None,
    on_verdict: Callable[[str, str], None] | None = None,
) -> dict[str, str]:
    """Route ``model``'s gated linear-attention modules to Stage 1 or Stage 2.

    In kernel mode a model with a layer the kernel can never take (``model_refusal``) is left
    on its own forward: ``{"mode": "reference", "why": ...}``. Otherwise the model's calls go
    through one ``_ModelRule``: ``on_verdict(path, why)`` hears its one verdict, at the first
    call.

    ``mode`` may be ``"windowed"``, ``"kernel"``, or ``"off"`` (plus ``"windowed_module"``
    and ``"kernel_module"`` shorthands for ``level="module"``). Cached calls with
    ``cache_params is not None`` delegate to the original forward. Returns ``{"mode", "why"}``.
    """
    _validate_window(chunk_size, window_size)

    if mode == "windowed_module":
        mode, level = "windowed", "module"
    elif mode == "kernel_module":
        mode, level = "kernel", "module"

    if mode not in ("windowed", "kernel", "off"):
        raise ValueError(
            f"unsupported mode {mode!r}; expected 'windowed', 'kernel', or 'off'"
        )
    if level not in ("rule", "module"):
        raise ValueError(f"unsupported level {level!r}; expected 'rule' or 'module'")

    uninstall(model)
    if mode == "off":
        return {"mode": "off", "why": "disabled"}

    targets = [m for m in model.modules() if _is_gated_linear_attention_module(m)]
    if not targets:
        return {"mode": "off", "why": "no gated linear-attention modules found"}

    actual_mode = mode
    why = f"installed on {len(targets)} modules (level={level}, window={window_size})"

    if mode == "kernel":
        refused = model_refusal(model)
        if refused is not None:  # one verdict for the whole model, before any call
            return {"mode": "reference", "why": refused}
        probe_dev = _infer_probe_device(model, device)
        if probe_dev is None or probe_dev.type != "cuda":
            actual_mode = "windowed"
            why = (
                f"fallback on {len(targets)} modules (level={level}, window={window_size}): "
                "gpu device unavailable"
            )
        else:
            res = probe(probe_dev, chunk_size=chunk_size)
            if res["ok"]:
                actual_mode = "kernel"
                why = (
                    f"installed on {len(targets)} modules (level={level}, window={window_size}): "
                    f"{res['why']}"
                )
            else:
                actual_mode = "windowed"
                why = (
                    f"fallback on {len(targets)} modules (level={level}, window={window_size}): "
                    f"{res['why']}"
                )

    rule_fn = (
        kernel_chunk_gated_delta_rule
        if actual_mode == "kernel"
        else windowed_chunk_gated_delta_rule
    )
    if actual_mode == "kernel":
        rule_fn = _ModelRule(on_verdict)
        model._poros_linear_attn_rule = rule_fn  # its one verdict (``bind_kernel_verdict``)
    # In module-level windowed mode, each window is already sized by _window_bounds so calling
    # the exact reference directly avoids nesting two autograd Functions.
    effective_rule_fn = (
        reference_chunk_gated_delta_rule
        if (level == "module" and actual_mode == "windowed")
        else rule_fn
    )

    for module in targets:
        had_instance_forward = "forward" in module.__dict__
        orig_instance_forward = module.__dict__.get("forward")
        orig_bound_forward = module.forward
        setattr(
            module,
            _PATCH_ATTR,
            (had_instance_forward, orig_instance_forward, orig_bound_forward),
        )
        patched = _make_patched_forward(
            orig_bound_forward,
            effective_rule_fn,
            level=level,
            window_size=window_size,
            chunk_size=chunk_size,
        )
        module.forward = types.MethodType(patched, module)
        module._poros_linear_attn = (actual_mode, level, window_size, chunk_size)

    return {"mode": actual_mode, "why": why}


def bind_kernel_verdict(model: nn.Module, why: str) -> bool:
    """Bind the kernel verdict of the model ``install`` put on the kernel (see
    ``_ModelRule.bind_kernel``); False where it has none."""
    rule = getattr(model, "_poros_linear_attn_rule", None)
    if rule is None:
        return False
    rule.bind_kernel(why)
    return True


def reset_verdict(model: nn.Module) -> bool:
    """Make the kernel verdict of the model ``install`` put on the kernel undecided again (a
    training restore of a checkpoint saved before its run's first call); False where it has
    none."""
    rule = getattr(model, "_poros_linear_attn_rule", None)
    if rule is None:
        return False
    rule.path, rule.why = None, ""
    return True


def uninstall(model: nn.Module) -> bool:
    """Restore every gated linear-attention module patched by ``install``."""
    model.__dict__.pop("_poros_linear_attn_rule", None)
    restored = False
    for module in model.modules():
        saved = getattr(module, _PATCH_ATTR, None)
        if saved is None:
            continue
        had_instance_forward, orig_instance_forward, _ = saved
        if had_instance_forward:
            module.__dict__["forward"] = orig_instance_forward
        else:
            module.__dict__.pop("forward", None)
        delattr(module, _PATCH_ATTR)
        module.__dict__.pop("_poros_linear_attn", None)
        restored = True
    return restored
