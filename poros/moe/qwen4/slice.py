"""Slice a Qwen4 MoE checkpoint (BF16 or FP8) into a smaller valid checkpoint in its own format.

Used by small-card / on-card parity gates when the full 256-expert resident arm cannot fit in
24 GB VRAM: keeps the first ``layers`` (multiple of 4 so both GDN and QSA layers run, and >= 2
so Layer 1's PLE runs) and the first ``experts`` experts per layer (with matching router rows),
leaving vision and MTP out and hardlinking PLE shards (or copying the small metadata).
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from poros.moe.qwen4 import codec
from poros.train.streamed_load import _shard_map

__all__ = ["cut"]

_LAYER_RE = re.compile(r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.(.*)$")


def cut(src: str | os.PathLike, dst: str | os.PathLike, layers: int = 4, experts: int = 16) -> Path:
    """Create a smaller Qwen4 checkpoint at ``dst`` keeping ``layers`` layers and ``experts``
    routed experts per layer (preserving BF16 or Block-128x128 FP8 format)."""
    src_p, dst_p = Path(src), Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((src_p / "config.json").read_text(encoding="utf-8"))
    text = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg
    text["num_hidden_layers"] = int(layers)
    text["num_experts"] = int(experts)
    text["num_experts_per_tok"] = min(int(text.get("num_experts_per_tok", 8)), int(experts))
    if isinstance(text.get("layer_types"), list):
        text["layer_types"] = text["layer_types"][:layers]
    if isinstance(text.get("ple_layer_ids"), list):
        text["ple_layer_ids"] = [i for i in text["ple_layer_ids"] if i <= layers]
    (dst_p / "config.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")

    for extra in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if (src_p / extra).is_file():
            shutil.copy2(src_p / extra, dst_p / extra)

    by_shard = _shard_map(str(src_p))

    out_tensors: Dict[str, torch.Tensor] = {}
    out_weight_map: Dict[str, str] = {}
    ple_shard_files: set[str] = set()

    for sh, names in sorted(by_shard.items()):
        with safe_open(src_p / sh, framework="pt", device="cpu") as f:
            for name in sorted(names):
                if name.startswith(codec.SKIPPED_PREFIXES):
                    continue
                ps = codec.parse_ple_shard(name)
                if ps is not None:
                    if ps[0] < layers:
                        # Hardlink original shard file for zero-copy PLE access
                        ple_shard_files.add(sh)
                        out_weight_map[name] = sh
                    continue
                sc = codec.parse_ple_scale(name)
                if sc is not None:
                    if sc < layers:
                        out_tensors[name] = f.get_tensor(name).clone()
                    continue
                fp8 = codec.parse_fp8_expert(name)
                if fp8 is not None:
                    l_idx, e_idx, _, _ = fp8
                    if l_idx < layers and e_idx < experts:
                        out_tensors[name] = f.get_tensor(name).clone()
                    continue
                m = _LAYER_RE.match(name)
                if m:
                    l_idx, rest = int(m[1]), m[2]
                    if l_idx >= layers:
                        continue
                    t = f.get_tensor(name)
                    if rest in (
                        "mlp.experts.gate_up_proj",
                        "mlp.experts.down_proj",
                        "mlp.gate.weight",
                    ):
                        t = t[:experts].contiguous()
                    out_tensors[name] = t.clone()
                else:
                    out_tensors[name] = f.get_tensor(name).clone()

    main_shard = "model-sliced.safetensors"
    save_file(out_tensors, str(dst_p / main_shard))
    for k in out_tensors:
        out_weight_map[k] = main_shard
    for sh in sorted(ple_shard_files):
        target = dst_p / sh
        if not target.exists():
            try:
                os.link(os.path.realpath(src_p / sh), target)  # a Hub cache file is a symlink
            except OSError:
                os.symlink((src_p / sh).resolve(), target)

    (dst_p / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": out_weight_map}, indent=2),
        encoding="utf-8",
    )
    compat_src = src_p / "tokenizer-compat"
    if compat_src.is_dir() and not (dst_p / "tokenizer-compat").exists():
        shutil.copytree(compat_src, dst_p / "tokenizer-compat")
    return dst_p
