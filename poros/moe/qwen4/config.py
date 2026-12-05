"""Qwen4 MoE text configuration, carried by Poros (no transformers 5.26 class needed).

The released checkpoint (``Qwen/Qwen4-35B-A3B`` and ``Qwen/Qwen4-35B-A3B-FP8``) is a multimodal
wrapper, ``model_type: qwen4_moe``, whose ``text_config`` describes the 40-layer hybrid MoE text
decoder Poros trains (30 Gated DeltaNet + 10 Qwen Sparse Attention layers, 4-stream
hyper-connections, 256 routed experts + 1 shared expert, and a Layer-1 Per-Layer N-gram Embedding).

The field set and defaults follow transformers 5.26.0
``models/qwen4_moe/configuration_qwen4_moe.py`` (Apache-2.0, see NOTICE).
"""

from __future__ import annotations

from typing import Any

from transformers import PreTrainedConfig

__all__ = [
    "Qwen4MoeTextConfig",
    "Qwen4MoeConfig",
    "CONFIG_CLASSES",
    "text_config_of",
    "register",
]


class Qwen4MoeTextConfig(PreTrainedConfig):
    """Text decoder config of Qwen4 MoE (non-looped: runs standard block-major paths)."""

    model_type = "qwen4_moe_text"
    poros_visits = False
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    ignore_keys_at_rope_validation = {"mrope_section", "mrope_interleaved"}

    def __init__(
        self,
        vocab_size: int = 248320,
        hidden_size: int = 2048,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 2,
        hidden_act: str = "silu",
        max_position_embeddings: int = 1048576,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        rope_parameters: dict[str, Any] | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        head_dim: int = 256,
        partial_rotary_factor: float = 0.25,
        linear_conv_kernel_dim: int = 4,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        num_experts_per_tok: int = 8,
        num_experts: int = 256,
        output_router_logits: bool = False,
        router_aux_loss_coef: float = 0.001,
        layer_types: list[str] | None = None,
        full_attention_interval: int = 4,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 248044,
        eos_token_id: int | list[int] | None = 248044,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        ple_layer_ids: list[int] | None = None,
        ple_embed_dim: int | None = None,
        ple_conv_kernel_size: int = 4,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        ngram_vocab_size_base: int = 10_000_000,
        make_ngram_vocab_size_divisible_by: int = 512,
        seed: int = 1234,
        split_ngram_parts: int = 128,
        indexer_n_heads: int = 4,
        indexer_kv_heads: int = 1,
        indexer_head_dim: int = 128,
        indexer_budget: int = 2048,
        indexer_compress_ratio: int = 4,
        norm_topk_prob: bool = True,
        output_gate_type: str | None = "sigmoid",
        mamba_ssm_dtype: str = "float32",
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.hidden_act = str(hidden_act)
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.rms_norm_eps = float(rms_norm_eps)
        self.use_cache = bool(use_cache)
        self.attention_bias = bool(attention_bias)
        self.attention_dropout = float(attention_dropout)
        self.head_dim = int(head_dim)
        self.partial_rotary_factor = float(partial_rotary_factor)
        if rope_parameters is None:
            rope_parameters = {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": self.partial_rotary_factor,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            }
        else:
            rope_parameters = dict(rope_parameters)
            rope_parameters.setdefault("rope_type", "default")
            rope_parameters.setdefault("rope_theta", 10_000_000)
            rope_parameters.setdefault("partial_rotary_factor", self.partial_rotary_factor)
            rope_parameters.setdefault("mrope_section", [11, 11, 10])
        self.rope_parameters = rope_parameters
        self.rope_theta = float(rope_parameters.get("rope_theta", 10_000_000))

        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)

        self.moe_intermediate_size = int(moe_intermediate_size)
        self.shared_expert_intermediate_size = int(shared_expert_intermediate_size)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.num_experts = int(num_experts)
        self.output_router_logits = bool(output_router_logits)
        self.router_aux_loss_coef = float(router_aux_loss_coef)
        self.full_attention_interval = int(full_attention_interval)

        if layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            # Keep "full_attention" (in ALLOWED_LAYER_TYPES across transformers 5.13-5.26);
            # normalize any "indexed_attention" synonym to "full_attention".
            self.layer_types = [
                "full_attention" if lt == "indexed_attention" else str(lt) for lt in layer_types
            ]

        self.hc_count = int(hc_count)
        self.hc_lowrank = int(hc_lowrank)
        self.ple_layer_ids = (
            [] if ple_layer_ids is None else sorted(set(int(x) for x in ple_layer_ids))
        )
        self.ple_embed_dim = self.hidden_size if ple_embed_dim is None else int(ple_embed_dim)
        self.ple_conv_kernel_size = int(ple_conv_kernel_size)
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_vocab_size_base = int(ngram_vocab_size_base)
        self.make_ngram_vocab_size_divisible_by = int(make_ngram_vocab_size_divisible_by)
        self.seed = int(seed)
        self.split_ngram_parts = int(split_ngram_parts)
        self.number_of_conv_states = 3 if self.ple_layer_ids else 1

        self.indexer_n_heads = int(indexer_n_heads)
        self.indexer_kv_heads = int(indexer_kv_heads)
        self.indexer_head_dim = int(indexer_head_dim)
        self.indexer_budget = int(indexer_budget)
        self.indexer_compress_ratio = int(indexer_compress_ratio)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.output_gate_type = output_gate_type
        self.mamba_ssm_dtype = str(mamba_ssm_dtype)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.validate_architecture()

    def validate_architecture(self) -> None:
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) != "
                f"num_hidden_layers ({self.num_hidden_layers})"
            )
        unsupported = sorted(set(self.layer_types) - {"linear_attention", "full_attention"})
        if unsupported:
            raise ValueError(f"Unsupported Qwen4 layer types: {unsupported}")
        out_gate = self.output_gate_type or self.hidden_act
        if out_gate not in {"sigmoid", "silu"}:
            raise ValueError(f"Unsupported Qwen4 output gate activation: {out_gate}")
        if self.hc_count <= 1:
            raise ValueError(f"Qwen4 requires hc_count > 1, got {self.hc_count}")
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError(
                f"num_experts_per_tok ({self.num_experts_per_tok}) "
                f"must be in [1, {self.num_experts}]"
            )
        if self.indexer_kv_heads != 1:
            raise ValueError(f"Qwen4 QSA requires indexer_kv_heads=1, got {self.indexer_kv_heads}")
        if self.indexer_budget % self.indexer_compress_ratio != 0:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio")
        rotary_dim = int(self.head_dim * self.rope_parameters.get("partial_rotary_factor", 1.0))
        if rotary_dim > self.indexer_head_dim:
            raise ValueError(
                f"rotary_dim ({rotary_dim}) must not exceed indexer_head_dim "
                f"({self.indexer_head_dim})"
            )
        if self.ple_layer_ids:
            ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
            if ngram_heads <= 0 or self.ple_embed_dim % ngram_heads != 0:
                raise ValueError(
                    f"ple_embed_dim ({self.ple_embed_dim}) must be divisible by "
                    f"ngram_heads ({ngram_heads})"
                )
            for lid in self.ple_layer_ids:
                if lid < 1 or lid > self.num_hidden_layers:
                    raise ValueError(
                        f"ple_layer_ids entry {lid} out of [1, {self.num_hidden_layers}]"
                    )
                if self.layer_types[lid - 1] != "linear_attention":
                    raise ValueError(f"PLE layer {lid} must be a linear_attention layer")
            if self.eos_token_id is None or (
                isinstance(self.eos_token_id, list) and not self.eos_token_id
            ):
                raise ValueError("eos_token_id must be set when PLE layers are enabled")


class Qwen4MoeConfig(PreTrainedConfig):
    """The released multimodal wrapper (``model_type: qwen4_moe``): Poros trains ``text_config``
    and skips the vision tower and multi-token prediction head."""

    model_type = "qwen4_moe"
    poros_visits = False
    sub_configs = {"text_config": Qwen4MoeTextConfig}

    def __init__(
        self,
        text_config: Qwen4MoeTextConfig | dict[str, Any] | None = None,
        vision_config: dict[str, Any] | None = None,
        quantization_config: dict[str, Any] | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        if text_config is None:
            self.text_config = Qwen4MoeTextConfig()
        elif isinstance(text_config, dict):
            self.text_config = Qwen4MoeTextConfig(**text_config)
        else:
            self.text_config = text_config
        self.vision_config = vision_config
        self.quantization_config = quantization_config
        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, decoder: bool = False) -> Qwen4MoeTextConfig:  # noqa: ARG002
        return self.text_config


def text_config_of(config: Any) -> Qwen4MoeTextConfig:
    """The ``Qwen4MoeTextConfig`` behind a wrapper, a text config, or a config.json dict."""
    if isinstance(config, Qwen4MoeTextConfig):
        return config
    if isinstance(config, Qwen4MoeConfig):
        return config.text_config
    if isinstance(config, dict):
        inner = config.get("text_config")
        return Qwen4MoeTextConfig(**(inner if isinstance(inner, dict) else config))
    inner = getattr(config, "text_config", None)
    if inner is not None:
        return text_config_of(inner)
    raise TypeError(f"not a Qwen4 MoE config: {type(config).__name__}")


CONFIG_CLASSES = {
    "qwen4_moe": Qwen4MoeConfig,
    "qwen4_moe_text": Qwen4MoeTextConfig,
}

_REGISTERED = False


def register() -> None:
    """Register Qwen4 MoE configs and ``Qwen4MoeForCausalLM`` with transformers' Auto classes;
    idempotent. Called on demand by ``poros.moe.carried.ensure_registered``."""
    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AutoConfig, AutoModelForCausalLM

    from poros.moe.qwen4.modeling import Qwen4MoeForCausalLM

    class _Qwen4MoeWrapperForCausalLM(Qwen4MoeForCausalLM):
        config_class = Qwen4MoeConfig

    AutoConfig.register("qwen4_moe_text", Qwen4MoeTextConfig, exist_ok=True)
    AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
    AutoModelForCausalLM.register(Qwen4MoeTextConfig, Qwen4MoeForCausalLM, exist_ok=True)
    AutoModelForCausalLM.register(Qwen4MoeConfig, _Qwen4MoeWrapperForCausalLM, exist_ok=True)
    _REGISTERED = True
