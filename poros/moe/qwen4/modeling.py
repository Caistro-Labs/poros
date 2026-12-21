"""Qwen4 MoE text decoder, carried by Poros (text only; skips vision tower and MTP head).

Written from the official implementation in Hugging Face transformers 5.26.0,
``models/qwen4_moe/modeling_qwen4_moe.py`` (Copyright 2026 The Qwen Team and The HuggingFace Inc.
team, Apache License 2.0; see NOTICE). Parameter names match the released checkpoint (after
stripping ``model.language_model.``) so state dicts move between the two unchanged.

Design for Poros streaming and its fused kernels:
- Non-looped 40-layer hybrid decoder (30 Gated DeltaNet + 10 Qwen Sparse Attention layers),
  so it runs standard ``poros.train.block_major`` (``path: efficient`` and ``path: fast``) on
  CUDA and layer-by-layer streaming on Apple Silicon Macs.
- Routed MoE block (``Qwen4MoeTextSparseMoeBlock``) matches ``qwen3_moe``/``qwen3_5_moe``
  (``gate`` + fused 3-D ``experts.{gate_up_proj, down_proj}`` + sigmoid-gated ``shared_expert``),
  so ``poros.moe`` manages and adapts its experts directly.
- Layer 1 PLE n-gram embedding backs onto ``poros.moe.qwen4.ple.PleStore`` (0 GB VRAM, cached
  across backward recompute) when attached by ``load.py``, or an in-memory ``nn.Embedding`` for
  tiny CPU tests.
- Clean opt-in kernel hooks for CUDA (``hc_kernels``, ``gdn_kernels``, ``attention_kernels``)
  paired with exact PyTorch reference math.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from poros.core.linear_attention import _l2norm
from poros.moe.qwen4.config import Qwen4MoeConfig, Qwen4MoeTextConfig, text_config_of
from poros.moe.qwen4.ple import (
    PleStore,
    build_layer_multipliers,
    compute_ngram_ids,
    ngram_head_layout,
)

__all__ = [
    "Qwen4MoeForCausalLM",
    "Qwen4MoeTextModel",
    "Qwen4MoeTextDecoderLayer",
    "Qwen4MoeTextSparseMoeBlock",
    "Qwen4MoeTextExperts",
    "Qwen4MoeTextGatedDeltaNet",
    "Qwen4MoeTextAttention",
    "Qwen4MoeTextGatedResidual",
    "Qwen4MoeTextPLELayer",
    "Qwen4MoeTextNGramEmbedding",
    "FP32_MODULES",
    "create_compression_mask",
    "create_recurrent_attention_mask",
    "build_selection_mask",
]

#: Modules kept in fp32 when present (A_log/dt_bias do float() inside forward; router/norms in bf16
#: match transformers 5.26 defaults; empty tuple keeps exact bf16 parity with checkpoint dtypes).
FP32_MODULES: Tuple[str, ...] = ()
#: a block-major update's layer graphs (poros.moe.qwen4.layer_graphs.forward), or None
_LAYER_GRAPHS: list = [None]


# ---------------------------------------------------------------------------
# Norms & helpers (exact transformers 5.26 math)
# ---------------------------------------------------------------------------


class Qwen4MoeTextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: Optional[int] = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})."
            )

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float())
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)


class Qwen4MoeTextRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
        return hidden_states.to(input_dtype)


def _eos_id(config: Qwen4MoeTextConfig) -> Any:
    """The first end-of-sequence id (PLE n-grams restart after it and pad with it)."""
    eos = config.eos_token_id
    return eos[0] if isinstance(eos, list) else eos


def _apply_mask_to_padding_states(
    hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


def _causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    dilation: int = 1,
) -> torch.Tensor:
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * dilation
    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Exact fp32 chunked gated delta rule matching transformers 5.26 op-for-op."""
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
    decay = g

    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)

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

    # solve_triangular is deterministic on CUDA & CPU; MPS falls back to exact forward substitution
    if query.device.type == "mps":
        ut_inv = -ut_system.tril(-1)
        for i in range(1, chunk_size):
            row = ut_inv[..., i, :i].clone()
            sub = ut_inv[..., :i, :i].clone()
            ut_inv[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        ut_inv = ut_inv + torch.eye(chunk_size, dtype=ut_inv.dtype, device=ut_inv.device)
        new_values, k_cumdecay = ut_inv @ v_beta, ut_inv @ decayed_k_beta
    else:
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
            last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
        )

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).to(
        initial_dtype, memory_format=torch.contiguous_format
    )
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# Gated DeltaNet (30 of 40 layers)
# ---------------------------------------------------------------------------


class Qwen4MoeTextGatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        self.layer_type = config.layer_types[layer_idx]

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0.01, 16)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = Qwen4MoeTextRMSNormGated(
            self.head_v_dim,
            eps=self.layer_norm_epsilon,
            activation=config.output_gate_type or config.hidden_act,
        )
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        # Optional kernel hook installed by poros.moe.qwen4.gdn_kernels
        self._poros_gdn_mode: Optional[str] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = _apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mode = self._poros_gdn_mode
        if mode is None and hidden_states.is_cuda:
            mode = os.environ.get("POROS_QWEN4_GDN", "fused").strip().lower()
        if mode == "fused" and hidden_states.is_cuda:
            try:
                from poros.moe.qwen4 import gdn_kernels

                core_attn_out = gdn_kernels.forward_gdn(
                    mixed_qkv,
                    self.conv1d.weight.squeeze(1),
                    a,
                    b,
                    self.A_log,
                    self.dt_bias,
                    z,
                    self.norm.weight,
                    key_dim=self.key_dim,
                    value_dim=self.value_dim,
                    head_k_dim=self.head_k_dim,
                    head_v_dim=self.head_v_dim,
                    eps=self.layer_norm_epsilon,
                    gate_activation=self.norm.activation,
                    conv_activation=self.activation,
                )
                if core_attn_out is not None:
                    return self.out_proj(core_attn_out)
            except ImportError:
                pass

        mixed_qkv = _causal_conv1d_fn(
            mixed_qkv.transpose(1, 2),
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            activation=self.activation,
        ).transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        core_attn_out, _ = torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, use_qk_l2norm_in_kernel=True
        )
        core_attn_out = self.norm(
            core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
        ).reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


# ---------------------------------------------------------------------------
# MoE block (exact qwen3_moe / qwen3_5_moe layout for poros.moe)
# ---------------------------------------------------------------------------


class Qwen4MoeTextMLP(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, intermediate_size: Optional[int] = None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = (
            config.moe_intermediate_size if intermediate_size is None else intermediate_size
        )
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen4MoeTextExperts(nn.Module):
    """Fused 3-D expert tensors matching transformers 5.26 and ``poros.moe``."""

    qwen4_fused = True

    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim)
        )
        self.down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim)
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            idx = expert_idx[0]
            if idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[idx]).chunk(2, dim=-1)
            current = self.act_fn(gate) * up
            current = F.linear(current, self.down_proj[idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
        return final_hidden_states


class Qwen4MoeTextTopKRouter(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.norm_topk_prob = config.norm_topk_prob
        self.hidden_dim = config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))

    def forward(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = F.softmax(router_logits, dtype=torch.float32, dim=-1)
        router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True)
        return router_logits, router_top_value.to(router_logits.dtype), router_indices


class Qwen4MoeTextSparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__()
        self.gate = Qwen4MoeTextTopKRouter(config)
        self.experts = Qwen4MoeTextExperts(config)
        self.shared_expert = Qwen4MoeTextMLP(
            config, intermediate_size=config.shared_expert_intermediate_size
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        flat = hidden_states.view(-1, hidden_dim)
        shared = F.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        _, routing_weights, selected_experts = self.gate(flat)
        expert_out = self.experts(flat, selected_experts, routing_weights)
        return (expert_out + shared).reshape(batch_size, seq_len, hidden_dim)


# ---------------------------------------------------------------------------
# PLE / N-gram Embedding (Layer 1)
# ---------------------------------------------------------------------------


class Qwen4MoeTextNGramEmbedding(nn.Module):
    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int = 0,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.head_dim_per_ngram = embedding_dim // self.ngram_heads
        self.seed = config.seed
        self.eos_token_id = _eos_id(config)

        head_sizes, head_offsets, padded_vocab = ngram_head_layout(
            self.ngram_size,
            self.heads_per_ngram,
            self.ngram_vocab_size_base,
            config.make_ngram_vocab_size_divisible_by,
            self.ple_layer_index,
        )

        self.register_buffer(
            "layer_multipliers",
            build_layer_multipliers(
                self.unigram_vocab_size, self.ngram_size, self.ple_layer_index, self.seed
            ),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(head_sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(head_offsets, dtype=torch.long),
            persistent=True,
        )
        self.ngram_embedding: Optional[nn.Embedding] = nn.Embedding(
            padded_vocab, self.head_dim_per_ngram
        )
        self.ple_store: Optional[PleStore] = None

    def attach_store(self, store: PleStore) -> None:
        """Replace in-memory ``nn.Embedding`` with a zero-VRAM ``PleStore``."""
        self.ple_store = store
        self.ngram_embedding = None

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
        seq_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_device = input_ids.device if device is None else device
        ngram_ids = compute_ngram_ids(
            input_ids,
            ngram_size=self.ngram_size,
            heads_per_ngram=self.heads_per_ngram,
            eos_token_id=int(self.eos_token_id),
            layer_multipliers=self.layer_multipliers,
            head_vocab_sizes=self.ngram_heads_vocab_sizes,
            head_offsets=self.ngram_heads_offsets,
            seq_idx=seq_idx,
        )
        if self.ple_store is not None:
            return self.ple_store.lookup(ngram_ids, dtype=dtype, device=target_device)
        assert self.ngram_embedding is not None, "PLE has neither ngram_embedding nor ple_store"
        exec_dev = (
            self.ngram_embedding.weight.device
            if self.ngram_embedding.weight.device.type != "meta"
            else target_device
        )
        out = self.ngram_embedding(ngram_ids.to(exec_dev)).to(device=target_device, dtype=dtype)
        return out.flatten(-2)


class Qwen4MoeTextPLELayer(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        ple_embed_dim = config.ple_embed_dim
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4MoeTextNGramEmbedding(
            config, ple_embed_dim, layer_idx, ple_layer_index
        )
        self.conv_dilation = config.ngram_size
        self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4MoeTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_query = Qwen4MoeTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.norm_conv = Qwen4MoeTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            groups=hc_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        ple_embeddings: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if ple_embeddings is not None:
            embeddings = ple_embeddings.to(device=hidden_states.device, dtype=hidden_states.dtype)
        else:
            if input_ids is None:
                raise ValueError("PLELayer requires either ple_embeddings or ple_input_ids")
            embeddings = self.ple_embedding(
                input_ids, dtype=hidden_states.dtype, device=hidden_states.device, seq_idx=seq_idx
            )
        key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        value = self.value_proj(embeddings)
        query_normed = self.norm_query(hidden_states).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
        gated_value_normed = self.norm_conv(gated_value.flatten(-2))
        gated_value = gated_value.flatten(-2)
        if conv_mask is not None:
            gated_value = _apply_mask_to_padding_states(gated_value, conv_mask)
            gated_value_normed = _apply_mask_to_padding_states(gated_value_normed, conv_mask)
        conv_out = _causal_conv1d_fn(
            gated_value_normed.transpose(1, 2),
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            activation="silu",
            dilation=self.conv_dilation,
        ).transpose(1, 2)
        return gated_value + conv_out


# ---------------------------------------------------------------------------
# M-RoPE & Qwen Sparse Attention (QSA, 10 of 40 layers)
# ---------------------------------------------------------------------------


class Qwen4MoeTextRotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__()
        self.config = config
        base = config.rope_parameters["rope_theta"]
        partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
        head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1.0
        self.mrope_section = config.rope_parameters.get("mrope_section", [11, 11, 10])

    def _recompose(self, freq: torch.Tensor) -> torch.Tensor:
        freqs_thw = freq[0].clone()
        for dim, offset in enumerate((1, 2), start=1):
            length = self.mrope_section[dim] * 3
            idx = slice(offset, length, 3)
            freqs_thw[..., idx] = freq[dim, ..., idx]
        return torch.cat((freqs_thw, freqs_thw), dim=-1)

    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim == 2:
            pos = position_ids[None, ...].expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            pos = position_ids[1:]
        elif position_ids.shape[0] == 1:
            pos = position_ids.expand(3, -1, -1)
        else:
            pos = position_ids
        freqs = pos[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        cos = self._recompose(freqs.cos() * self.attention_scaling)
        sin = self._recompose(freqs.sin() * self.attention_scaling)
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    unsqueeze_dim: int = 1,
):
    assert cos is not None and sin is not None
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rot = torch.cat([(q_rope * cos) + (_rotate_half(q_rope) * sin), q_nope], dim=-1)
    if k is None:
        return q_rot
    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    k_rot = torch.cat([(k_rope * cos) + (_rotate_half(k_rope) * sin), k_nope], dim=-1)
    return q_rot, k_rot


def create_compression_mask(
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Right-aligned cumulative valid-token counts matching transformers 5.26."""
    batch_size, query_length = inputs_embeds.shape[:2]
    device = inputs_embeds.device
    positions = torch.arange(-query_length, 1, device=device) + query_length
    if attention_mask is None:
        return positions.expand(batch_size, -1).contiguous()
    prefix = F.pad(attention_mask.to(device=device).cumsum(-1, dtype=torch.long), (1, 0))
    return torch.where(positions < 0, positions, prefix.index_select(1, positions.clamp_min(0)))


def create_recurrent_attention_mask(
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    if attention_mask is None or attention_mask.ndim != 2:
        return None
    if inputs_embeds.shape[1] == 1:
        return None
    if bool(torch.all(attention_mask == 1).item()):
        return None
    return attention_mask[:, -inputs_embeds.shape[1] :].contiguous()


def _select_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
    """The top ``budget`` indices by a stable sort (deterministic ties); -1 where -inf."""
    k = min(budget, scores.shape[-1])
    top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
    top_scores, indices = top_scores[..., :k], indices[..., :k]
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _prepare_compression_groups(
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    group_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_length, dim = states.shape
    device = states.device
    num_candidates = (seq_length + group_size - 1) // group_size
    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])
    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups
    spare = (num_candidates + 1) * group_size
    window = states.new_zeros(batch_size, spare + 1, dim)
    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0
    # A deterministic scatter (scatter_add_ is not on MPS/CUDA): each real token's slot is its own;
    # a padding position goes to a spare slot past the window, dropped below, never onto a real
    # token's slot (which would zero its key)
    window.scatter_(
        1,
        torch.where(valid, slots, torch.full_like(slots, spare))[..., None].expand_as(states),
        states,
    )
    groups = window[:, :spare].unflatten(1, (-1, group_size))
    batch_indices = torch.arange(batch_size, device=device)
    tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], tail


def _select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
) -> torch.Tensor:
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    groups = _select_topk_indices(scores, group_budget)
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
    # searchsorted on MPS can lack int32 output; compute in int64 then cast
    flat_idx = indices.flatten(1)
    found = torch.searchsorted(attention_mask, flat_idx, right=True).reshape_as(indices)
    return (found - 1 + attention_mask[0, 0]).to(torch.int32)


def build_selection_mask(topk_indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """Boolean ``[B, Q, kv_length]`` selection mask from ``topk_indices`` (-1 = invalid)."""
    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    # Scatter invalid entries into sentinel column kv_length so -1 never overwrites valid slot 0
    safe = torch.where(topk_valid, topk_indices.long(), kv_length)
    mask = torch.zeros(
        (*topk_indices.shape[:-1], kv_length + 1), dtype=torch.bool, device=topk_indices.device
    )
    mask.scatter_(-1, safe, True)
    return mask[..., :kv_length]


class Qwen4MoeTextQSAIndexer(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.index_n_heads = config.indexer_n_heads
        self.index_kv_heads = config.indexer_kv_heads
        self.index_head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4MoeTextRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4MoeTextRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio

        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk,
            [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)

        rope_dim = cos.shape[-1]
        states = torch.cat(
            (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
        )
        groups, _ = _prepare_compression_groups(states, attention_mask, group_size=group_size)
        keys, cos_groups, sin_groups = groups.split(
            [self.index_head_dim, rope_dim, rope_dim], dim=-1
        )
        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = apply_rotary_pos_emb(
            k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)

        scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
        return _select_compression_indices(
            scores, attention_mask, self.token_budget, group_size=group_size
        )


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, kv_heads, slen, dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch, kv_heads, n_rep, slen, dim)
        .reshape(batch, kv_heads * n_rep, slen, dim)
    )


class Qwen4MoeTextAttention(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen4MoeTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4MoeTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4MoeTextQSAIndexer(config, layer_idx)
        self._poros_qsa_mode: Optional[str] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        seq_len = input_shape[-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        mode = self._poros_qsa_mode
        if mode is None and hidden_states.is_cuda:
            mode = os.environ.get("POROS_QWEN4_ATTENTION", "fused").strip().lower()

        # Regime A fast path (exact causal equivalence when seq_len <= budget and no padding)
        if (
            mode == "fused"
            and hidden_states.is_cuda
            and conv_mask is None
            and seq_len <= self.indexer.token_budget
        ):
            try:
                from poros.moe.qwen4 import attention_kernels

                attn_output = attention_kernels.attend_regime_a(
                    query_states, key_states, value_states, scaling=self.scaling
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output * torch.sigmoid(gate))
            except ImportError:
                pass

        if attention_mask is None:
            attention_mask = create_compression_mask(hidden_states, conv_mask)

        topk_indices = self.indexer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
        )

        # Regime B block-sparse Triton FlashAttention when seq_len > indexer_budget
        if mode == "fused" and hidden_states.is_cuda and seq_len > self.indexer.token_budget:
            try:
                from poros.moe.qwen4 import attention_kernels

                attn_output = attention_kernels.attend_regime_b(
                    query_states,
                    key_states,
                    value_states,
                    topk_indices=topk_indices,
                    scaling=self.scaling,
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                return self.o_proj(attn_output * torch.sigmoid(gate))
            except ImportError:
                pass

        # Exact eager reference matching transformers 5.26 Qwen4MoeTextAttention
        sel_mask = build_selection_mask(topk_indices, key_states.shape[-2]).unsqueeze(1)
        key_rep = _repeat_kv(key_states, self.num_key_value_groups)
        val_rep = _repeat_kv(value_states, self.num_key_value_groups)
        attn_weights = torch.matmul(query_states, key_rep.transpose(2, 3)) * self.scaling
        min_val = torch.finfo(query_states.dtype).min
        add_mask = torch.where(
            sel_mask,
            torch.zeros((), device=query_states.device, dtype=query_states.dtype),
            torch.full((), min_val, device=query_states.device, dtype=query_states.dtype),
        )
        attn_weights = attn_weights + add_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, val_rep).transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        return self.o_proj(attn_output)


# ---------------------------------------------------------------------------
# Hyper-Connections (4-stream residual)
# ---------------------------------------------------------------------------


class Qwen4MoeTextGatedResidual(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4MoeTextRMSNorm(
            hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps
        )
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = (
            nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None
        )
        self._poros_hc_mode: Optional[str] = None

    def forward(self, hyper_input: torch.Tensor):
        mode = self._poros_hc_mode
        if mode is None and hyper_input.is_cuda:
            mode = os.environ.get("POROS_QWEN4_HC", "fused").strip().lower()
        if mode == "fused" and hyper_input.is_cuda:
            try:
                from poros.moe.qwen4 import hc_kernels

                return hc_kernels.hc_pre(
                    hyper_input,
                    self.hc_norm.weight,
                    self.hc_norm.eps,
                    # the modules: a LoRA-adapted one has no weight of its own to pass
                    self.input_mix_weight_down,
                    self.input_mix_weight_up,
                    self.block_inject_weight,
                    hc_count=self.hc_count,
                    hidden_size=self.hidden_size,
                )
            except ImportError:
                pass

        hyper_normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(hyper_normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        mix = mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed_input = (mix * hyper_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(
            dim=-2
        )
        if self.block_inject_weight is None:
            return mixed_input
        injection_weights = 2 * torch.sigmoid(
            self.block_inject_weight(hyper_normed) / self.hc_count
        )
        return mixed_input, hyper_input, injection_weights


def _hc_inject_add(
    hyper_input: torch.Tensor, sublayer_out: torch.Tensor, injection_weights: torch.Tensor
) -> torch.Tensor:
    if hyper_input.is_cuda and os.environ.get("POROS_QWEN4_HC", "fused").strip().lower() == "fused":
        try:
            from poros.moe.qwen4 import hc_kernels

            return hc_kernels.hc_inject_add(hyper_input, sublayer_out, injection_weights)
        except ImportError:
            pass
    injection = sublayer_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


# ---------------------------------------------------------------------------
# Decoder Layer, Text Model, and CausalLM
# ---------------------------------------------------------------------------


class Qwen4MoeTextDecoderLayer(nn.Module):
    def __init__(self, config: Qwen4MoeTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4MoeTextGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = Qwen4MoeTextAttention(config, layer_idx)
        self.mlp = Qwen4MoeTextSparseMoeBlock(config)
        ple_idx = (
            config.ple_layer_ids.index(layer_idx + 1)
            if (layer_idx + 1) in config.ple_layer_ids
            else None
        )
        self.ple = Qwen4MoeTextPLELayer(config, layer_idx, ple_idx) if ple_idx is not None else None
        self.attn_hyper_connection = Qwen4MoeTextGatedResidual(config)
        self.mlp_hyper_connection = Qwen4MoeTextGatedResidual(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        conv_mask: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        ple_embeddings: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        graphs = _LAYER_GRAPHS[0]
        if graphs is not None:
            out = graphs(self, hidden_states, position_embeddings, attention_mask, conv_mask,
                         ple_embeddings)
            if out is not None:
                return out
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states,
                input_ids=ple_input_ids,
                conv_mask=conv_mask,
                ple_embeddings=ple_embeddings,
            )

        sub_in, hyper_input, inject_w = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(sub_in, attention_mask=conv_mask)
        else:
            assert position_embeddings is not None
            attn_out = self.self_attn(
                sub_in,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                conv_mask=conv_mask,
            )
        hidden_states = _hc_inject_add(hyper_input, attn_out, inject_w)

        mlp_in, hyper_input, inject_w = self.mlp_hyper_connection(hidden_states)
        # Allow Qwen4 block-major batching hook to record HC injection weights & shared expert
        batch_hook = getattr(self, "_poros_qwen4_mlp_hook", None)
        if batch_hook is not None:
            return batch_hook(self.mlp, mlp_in, hyper_input, inject_w)

        mlp_out = self.mlp(mlp_in)
        return _hc_inject_add(hyper_input, mlp_out, inject_w)


class Qwen4MoeTextModel(PreTrainedModel):
    config_class = Qwen4MoeTextConfig
    base_model_prefix = "model"

    def __init__(self, config: Qwen4MoeTextConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen4MoeTextDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        object.__setattr__(
            self,
            "_ple_layer",
            self.layers[config.ple_layer_ids[0] - 1].ple if config.ple_layer_ids else None,
        )
        self.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        self.gradient_checkpointing = False
        self.post_init()

    @property
    def norm(self) -> nn.Module:
        """Expose ``hyper_connection_mixer`` as the final norm for ``PorosTrainer`` block-major."""
        return self.hyper_connection_mixer

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def poros_expand_hidden(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        """Expand ``[B, S, H]`` -> ``[B, S, hc_count * H]`` before layer 0."""
        return inputs_embeds.repeat(1, 1, self.config.hc_count)

    def poros_warm_ple(self, rows: Sequence[Sequence[int]]) -> None:
        """Hint the PLE store the n-gram rows these token rows (a later step's, unpadded) will
        gather, so its pages are read ahead of that step (``SafetensorsMmapPleStore.warm``: a
        worker thread computes the ids and asks the kernel for the pages). Rows padded in that
        step gather their padding's few n-grams cold. No value changes."""
        ple_layer = getattr(self, "_ple_layer", None)
        emb = getattr(ple_layer, "ple_embedding", None) if ple_layer is not None else None
        store = getattr(emb, "ple_store", None)
        if store is None or not hasattr(store, "warm") or not rows:
            return
        rows = [list(r) for r in rows if len(r)]
        if not rows:
            return
        cpu = getattr(emb, "_cpu_ngram_buffers", None)

        def make_ids() -> torch.Tensor:
            nonlocal cpu
            if cpu is None:  # once, on the worker: the buffers' copy waits on the GPU there
                cpu = emb._cpu_ngram_buffers = tuple(
                    b.detach().to("cpu") for b in (emb.layer_multipliers,
                                                    emb.ngram_heads_vocab_sizes,
                                                    emb.ngram_heads_offsets))
            return torch.cat([compute_ngram_ids(
                torch.tensor(r, dtype=torch.long)[None], ngram_size=emb.ngram_size,
                heads_per_ngram=emb.heads_per_ngram, eos_token_id=int(emb.eos_token_id),
                layer_multipliers=cpu[0], head_vocab_sizes=cpu[1], head_offsets=cpu[2],
            ).reshape(-1) for r in rows])

        store.warm(make_ids)

    def poros_pre_gather_ple(
        self,
        input_ids: Optional[torch.Tensor],
        conv_mask: Optional[torch.Tensor],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Pre-gather Layer-1 PLE n-gram embeddings once per microbatch (reused on backward)."""
        if not self.config.ple_layer_ids or input_ids is None:
            return None
        ple_ids = input_ids
        if conv_mask is not None:
            eos = int(_eos_id(self.config))
            ple_ids = torch.where(conv_mask.to(ple_ids.device).bool(), ple_ids, eos)
        ple_layer = getattr(self, "_ple_layer", None)
        if ple_layer is None:
            layer_idx = self.config.ple_layer_ids[0] - 1
            ple_layer = getattr(self.layers[layer_idx], "ple", None)
        if ple_layer is None:
            return None
        with torch.no_grad():
            return ple_layer.ple_embedding(ple_ids, dtype=dtype, device=device)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        ple_input_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_tokens(input_ids)
        if self.config.ple_layer_ids and ple_input_ids is None:
            ple_input_ids = input_ids

        if position_ids is None:
            position_ids = (
                torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
                .view(1, 1, -1)
                .expand(3, inputs_embeds.shape[0], -1)
            )
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        indexed_mask = create_compression_mask(inputs_embeds, attention_mask)
        conv_mask = create_recurrent_attention_mask(inputs_embeds, attention_mask)
        if self.config.ple_layer_ids and conv_mask is not None and ple_input_ids is not None:
            ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, int(_eos_id(self.config)))

        ple_embeddings = self.poros_pre_gather_ple(
            ple_input_ids, None, inputs_embeds.dtype, inputs_embeds.device
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = self.poros_expand_hidden(inputs_embeds)

        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=indexed_mask,
                conv_mask=conv_mask,
                ple_input_ids=ple_input_ids,
                ple_embeddings=ple_embeddings,
            )

        hidden_states = self.hyper_connection_mixer(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)


class Qwen4MoeForCausalLM(PreTrainedModel):
    config_class = Qwen4MoeTextConfig
    base_model_prefix = "model"
    poros_visits = False
    poros_keep_fp32 = FP32_MODULES
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: Qwen4MoeConfig | Qwen4MoeTextConfig):
        text_cfg = text_config_of(config)
        super().__init__(text_cfg)
        self.config = text_cfg
        self.model = Qwen4MoeTextModel(text_cfg)
        self.vocab_size = text_cfg.vocab_size
        self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> nn.Module:
        return self.model

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size)
        return CausalLMOutputWithPast(loss=loss, logits=logits)
