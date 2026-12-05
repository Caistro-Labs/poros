"""Tiny Qwen4 MoE fixtures (BF16 and Block-128x128 FP8) for fast hermetic CPU/GPU tests.

Mirrors ``tests/moe/inkling2_tiny.py``: builds a tiny 4-layer Qwen4 MoE (3 Gated DeltaNet +
1 QSA layer, 4-stream hyper-connections, Layer 1 PLE n-gram table split across shards,
8 routed experts + 1 shared expert) in either BF16 or native Block-128x128 FP8 checkpoint format.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import save_file

from poros.moe.qwen4 import codec
from poros.moe.qwen4.config import Qwen4MoeConfig, Qwen4MoeTextConfig
from poros.moe.qwen4.modeling import Qwen4MoeForCausalLM


def tiny_config(*, fp8_shapes: bool = False) -> Qwen4MoeConfig:
    """Tiny valid Qwen4 config: 4 layers (3 GDN + 1 QSA), PLE at layer 1, 8 experts (top-2).

    ``fp8_shapes=True`` uses 128-divisible ``hidden_size=256, moe_intermediate_size=128`` so
    native Block-128x128 FP8 expert quantization applies cleanly.
    """
    h = 256 if fp8_shapes else 64
    inter = 128 if fp8_shapes else 32
    head_dim = 64 if fp8_shapes else 32
    k_dim = 32 if fp8_shapes else 16
    text = Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=h,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=head_dim,
        partial_rotary_factor=0.5,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [4, 4, 4] if fp8_shapes else [2, 2, 2],
            "mrope_interleaved": True,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=k_dim,
        linear_value_head_dim=k_dim,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        moe_intermediate_size=inter,
        shared_expert_intermediate_size=inter,
        num_experts=8,
        num_experts_per_tok=2,
        full_attention_interval=4,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=h,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=16,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    return Qwen4MoeConfig(text_config=text)


def write_tiny_checkpoint(
    dst: Path,
    *,
    quantized_fp8: bool = False,
    fp8_shapes: bool | None = None,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Path, Qwen4MoeConfig, Qwen4MoeForCausalLM]:
    """Write a complete released-layout tiny Qwen4 checkpoint (with sharded PLE) to ``dst``."""
    torch.manual_seed(seed)
    cfg = tiny_config(fp8_shapes=quantized_fp8 if fp8_shapes is None else fp8_shapes)
    model = Qwen4MoeForCausalLM(cfg).to(dtype)
    # Initialize weights with small non-zero values so routing and norms are non-degenerate
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point():
                torch.nn.init.normal_(p, mean=0.0, std=0.02)

    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    raw_cfg = cfg.to_dict()
    if quantized_fp8:
        raw_cfg["quantization_config"] = {
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
        }
    (dst / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    sd = model.state_dict()
    tensors: Dict[str, torch.Tensor] = {}
    split_parts = cfg.text_config.split_ngram_parts

    for name, tensor in sd.items():
        # Prefix model.* as model.language_model.* to mirror the released checkpoint layout
        ckpt_name = (
            "model.language_model." + name[len("model."):]
            if name.startswith("model.")
            else name
        )

        # Split PLE n-gram embedding into split_parts shards
        if name.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            prefix = ckpt_name[: -len(".weight")]
            rows = tensor.shape[0]
            assert rows % split_parts == 0
            chunk = rows // split_parts
            if quantized_fp8:
                amax = tensor.float().abs().max().clamp_min(1e-6)
                scale = (amax / 448.0).to(dtype).reshape(1)
                q_all = (
                    (tensor.float() / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
                tensors[f"{prefix}.weight_scale"] = scale
                for i in range(split_parts):
                    tensors[f"{prefix}.shard_{i}.weight"] = q_all[
                        i * chunk : (i + 1) * chunk
                    ].contiguous()
            else:
                for i in range(split_parts):
                    tensors[f"{prefix}.shard_{i}.weight"] = tensor[
                        i * chunk : (i + 1) * chunk
                    ].contiguous()
            continue

        # Optionally split & quantize experts into Block-128x128 FP8
        if quantized_fp8 and name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            prefix = ckpt_name.rpartition(".")[0]
            if name.endswith(".gate_up_proj"):
                for e in range(tensor.shape[0]):
                    g, u = tensor[e].chunk(2, dim=0)
                    gw, gs = codec.quantize_fp8_block128(g)
                    uw, us = codec.quantize_fp8_block128(u)
                    tensors[f"{prefix}.{e}.gate_proj.weight"] = gw
                    tensors[f"{prefix}.{e}.gate_proj.weight_scale_inv"] = gs
                    tensors[f"{prefix}.{e}.up_proj.weight"] = uw
                    tensors[f"{prefix}.{e}.up_proj.weight_scale_inv"] = us
            else:
                for e in range(tensor.shape[0]):
                    dw, ds = codec.quantize_fp8_block128(tensor[e])
                    tensors[f"{prefix}.{e}.down_proj.weight"] = dw
                    tensors[f"{prefix}.{e}.down_proj.weight_scale_inv"] = ds
            continue

        tensors[ckpt_name] = tensor.contiguous()

    # Add dummy vision & MTP tensors to verify loader cleanly skips them
    tensors["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 3, 2, 2, dtype=dtype)
    tensors["mtp.fc_hidden.weight"] = torch.zeros(4, 4, dtype=dtype)

    # Split across 2 safetensors shards to exercise multi-shard streaming
    keys = sorted(tensors)
    mid = len(keys) // 2
    s1 = {k: tensors[k] for k in keys[:mid]}
    s2 = {k: tensors[k] for k in keys[mid:]}
    save_file(s1, str(dst / "model-00001-of-00002.safetensors"))
    save_file(s2, str(dst / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in s1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm}, indent=2), encoding="utf-8"
    )
    return dst, cfg, model
