"""Merged export of a Qwen4 MoE run: merges expert LoRAs on CPU, one expert at a time.

Preserves untouched frozen PLE shards without duplicating 20-41 GB on disk when on the same
filesystem (hardlink fallback to copy), and writes unquantized merged experts in ``dtype``
(dropping ``quantization_config`` when merging from an FP8 base).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from poros.moe.inkling2.export import _EXPERT_FACTORS
from poros.moe.inkling2.export import _seen as _seen_expert
from poros.moe.qwen4 import codec

__all__ = ["export_merged"]


def export_merged(
    model_name_or_path: str,
    adapter: Dict[str, torch.Tensor],
    output_dir: str,
    *,
    scaling: float,
    dtype: torch.dtype = torch.bfloat16,
    revision: Optional[str] = None,
    expert_codec: Optional[str] = None,
) -> None:
    """Merge ``adapter`` into Qwen4 base at ``model_name_or_path`` and write to ``output_dir``."""
    from poros.train.export import merge_weight
    from poros.train.streamed_load import _shard_map

    src = Path(model_name_or_path)
    if not src.is_dir():
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(model_name_or_path, revision=revision))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer/config (drop FP8 quantization_config if merging to BF16)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (src / fname).is_file():
            shutil.copy2(src / fname, out / fname)
    if (src / "tokenizer-compat").is_dir() and not (out / "tokenizer-compat").exists():
        shutil.copytree(src / "tokenizer-compat", out / "tokenizer-compat")

    text_cfg = cfg.get("text_config", cfg)
    num_experts = int(text_cfg.get("num_experts", 0))

    by_shard = _shard_map(str(src))

    def _adapter_for(layer: int, tname: str):
        prefix = f"model.layers.{layer}.mlp.adapter."
        return tuple(adapter.get(prefix + factor) for factor in _EXPERT_FACTORS[tname])

    pending_fp8: Dict[tuple[int, int, str], Dict[str, torch.Tensor]] = {}
    new_wm: Dict[str, str] = {}
    # Stack merged FP8 per-expert weights into standard Qwen4 3-D tensors per (layer, proj)
    # so merged checkpoints load identically in HF / vLLM / SGLang / Poros.
    pending_3d: Dict[tuple[int, str], Dict[int, torch.Tensor]] = {}
    out_shard_idx = 0

    def _flush_3d(layer: int, tname: str, by_exp: Dict[int, torch.Tensor]) -> None:
        nonlocal out_shard_idx
        out_shard_idx += 1
        stacked = torch.stack([by_exp[e] for e in range(len(by_exp))], dim=0).contiguous()
        out_name = f"model.language_model.layers.{layer}.mlp.experts.{tname}"
        mname = f"model-merged-experts-{out_shard_idx:04d}.safetensors"
        save_file({out_name: stacked}, str(out / mname))
        new_wm[out_name] = mname

    for sh, names in sorted(by_shard.items()):
        # Fast path: if a shard holds ONLY PLE shards (no experts or modified tensors), hardlink it
        has_expert = any(
            codec.parse_fp8_expert(n) is not None
            or n.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj"))
            for n in names
        )
        if not has_expert:
            dst_sh = out / sh
            if not dst_sh.exists():
                try:
                    os.link(src / sh, dst_sh)
                except OSError:
                    shutil.copy2(src / sh, dst_sh)
            for n in names:
                new_wm[n] = sh
            continue

        out_sh_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(src / sh, framework="pt", device="cpu") as f:
            for name in sorted(names):
                fp8 = codec.parse_fp8_expert(name)
                if fp8 is not None:
                    layer, exp, proj, _ = fp8
                    key = (
                        layer,
                        exp,
                        "gate_up_proj" if proj in ("gate_proj", "up_proj") else "down_proj",
                    )
                    bucket = pending_fp8.setdefault(key, {})
                    bucket[name] = f.get_tensor(name).clone()
                    if len(bucket) < (4 if key[2] == "gate_up_proj" else 2):
                        continue
                    del pending_fp8[key]
                    w_fp8, s_inv = codec.join_fp8_expert(bucket, key[2])
                    w = codec.decode_fp8_block128(w_fp8, s_inv, dtype=dtype)
                    w = _seen_expert(w, expert_codec, dtype)
                    a, b = _adapter_for(layer, key[2])
                    if a is not None and b is not None:
                        w = merge_weight(w, a[exp], b[exp], scaling=scaling, dtype=dtype)
                    layer_bucket = pending_3d.setdefault((layer, key[2]), {})
                    layer_bucket[exp] = w
                    if num_experts > 0 and len(layer_bucket) == num_experts:
                        del pending_3d[(layer, key[2])]
                        _flush_3d(layer, key[2], layer_bucket)
                    continue

                if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
                    tname = "gate_up_proj" if name.endswith(".gate_up_proj") else "down_proj"
                    layer = int(name.split(".layers.")[1].split(".")[0])
                    w3d = f.get_tensor(name).to(dtype)
                    a, b = _adapter_for(layer, tname)
                    out_w = torch.empty_like(w3d)
                    for e in range(w3d.shape[0]):
                        we = _seen_expert(w3d[e], expert_codec, dtype)
                        if a is not None and b is not None:
                            we = merge_weight(we, a[e], b[e], scaling=scaling, dtype=dtype)
                        out_w[e] = we
                    out_sh_tensors[name] = out_w
                    continue

                out_sh_tensors[name] = f.get_tensor(name).clone()

        if out_sh_tensors:
            save_file(out_sh_tensors, str(out / sh))
            for k in out_sh_tensors:
                new_wm[k] = sh

    for (layer, tname), by_exp in sorted(pending_3d.items()):
        _flush_3d(layer, tname, by_exp)
    pending_3d.clear()

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": new_wm}, indent=2),
        encoding="utf-8",
    )
