"""Single-pass streamed loader for Qwen4 MoE checkpoints (BF16 and Block-128x128 FP8).

Mirrors ``poros.moe.inkling2.load``:
- Walks the checkpoint shards once:
  - skips vision (``model.visual.*``) and MTP (``mtp.*``) tensors;
  - assigns all non-expert text parameters into the meta skeleton;
  - streams routed experts into ``ReleasedSlabArena`` (native FP8) or NF4 ``SlabArena``;
  - indexes the 128 PLE n-gram embedding shards into a zero-VRAM ``SafetensorsMmapPleStore``
    attached to Layer 1's ``ple.ple_embedding`` (never copying 20-41 GB into RAM or VRAM!).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

from poros.moe.qwen4 import codec, formats
from poros.moe.qwen4.modeling import FP32_MODULES
from poros.moe.qwen4.ple import SafetensorsMmapPleStore

logger = logging.getLogger(__name__)

__all__ = ["fill", "released_formats"]


def released_formats(shards: Dict[str, List[str]], ordinal: Dict[str, int]) -> Optional[List[str]]:
    """Return ``["fp8_block128", ...]`` per MoE layer when the checkpoint stores FP8 experts,
    else None (BF16 experts, which take NF4)."""
    names = [n for ns in shards.values() for n in ns]
    st = formats.checkpoint_state(names)
    if st != formats.QUANTIZED:
        return None
    return ["fp8_block128"] * len(ordinal)


def _dtype_for(name: str, dtype: torch.dtype) -> torch.dtype:
    return torch.float32 if any(key in name for key in FP32_MODULES) else dtype


def fill(
    model: nn.Module,
    checkpoint_dir: str,
    shards: Dict[str, List[str]],
    *,
    dtype: torch.dtype,
    ordinal: Dict[str, int],
    arena: Any,
    assign: Callable[[nn.Module, str, torch.Tensor, torch.dtype], None],
    locate: Callable[[nn.Module, str], Any],
    released: Optional[List[str]] = None,
) -> List[str]:
    """Load Qwen4 ``shards`` into ``model`` and experts into ``arena``, and attach ``PleStore``."""
    from safetensors import safe_open

    all_names = [n for ns in shards.values() for n in ns]
    targets = codec.checkpoint_targets(all_names)
    source_of = {s: t for t, sources in targets.items() for s in sources}
    defined = set(model.state_dict().keys())

    # Index PLE n-gram shards (sorted by shard index) and locate optional FP8 weight_scale
    ple_shards_by_layer: Dict[int, List[Tuple[int, str, str]]] = {}
    ple_scale_loc: Dict[int, Tuple[str, str]] = {}
    for shard_file, shard_names in shards.items():
        for name in shard_names:
            ps = codec.parse_ple_shard(name)
            if ps is not None:
                layer_idx, shard_idx = ps
                ple_shards_by_layer.setdefault(layer_idx, []).append((shard_idx, shard_file, name))
                continue
            sc = codec.parse_ple_scale(name)
            if sc is not None:
                ple_scale_loc[sc] = (shard_file, name)

    pending: Dict[str, Dict[str, torch.Tensor]] = {}
    left: List[str] = [
        n
        for n in all_names
        if n not in source_of
        and codec.parse_ple_shard(n) is None
        and codec.parse_ple_scale(n) is None
    ]

    for shard_file, shard_names in sorted(shards.items()):
        shard_path = os.path.join(checkpoint_dir, shard_file)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for name in sorted(shard_names):
                target = source_of.get(name)
                if target is None:
                    continue

                # Case 1: Split FP8 per-expert target (gate_up_proj / down_proj)
                fp8 = codec.parse_fp8_expert(name)
                if fp8 is not None:
                    if arena is None:
                        continue
                    parts = pending.setdefault(target, {})
                    parts[name] = f.get_tensor(name).clone()
                    if len(parts) < len(targets[target]):
                        continue
                    del pending[target]
                    layer_idx, expert_idx, _, _ = fp8
                    key = (ordinal[f"model.layers.{layer_idx}.mlp.experts"], expert_idx)
                    tname = "gate_up_proj" if target.endswith(".gate_up_proj") else "down_proj"
                    w_fp8, s_inv = codec.join_fp8_expert(parts, target)
                    if released is not None:
                        arena.write_parts(key, tname, {"weight": w_fp8, "scale_inv": s_inv})
                    else:
                        arena.write(key, tname, codec.decode_fp8_block128(w_fp8, s_inv, dtype))
                    continue

                # Case 2: Fused 3-D BF16 experts (gate_up_proj / down_proj)
                module_name, _, tname = target.rpartition(".")
                if tname in ("gate_up_proj", "down_proj") and module_name in ordinal:
                    if arena is None:
                        continue
                    w3d = f.get_tensor(name).to(dtype)
                    layer_ord = ordinal[module_name]
                    for e in range(w3d.shape[0]):
                        arena.write((layer_ord, e), tname, w3d[e])
                    continue

                # Case 3: Standard non-expert parameter or buffer (including PLE buffers)
                if target not in defined:
                    left.append(name)
                    continue
                tensor = f.get_tensor(name)
                if tensor.dtype in (torch.int64, torch.int32, torch.bool):
                    _assign_buffer(model, target, tensor)
                else:
                    mod, attr = locate(model, target)
                    assign(mod, attr, tensor, _dtype_for(target, dtype))

    if pending:
        raise RuntimeError(f"incomplete Qwen4 checkpoint targets: {sorted(pending)[:5]}")

    # Attach zero-VRAM mmap PleStore for every PLE layer (drops placeholder meta nn.Embedding)
    for layer_idx, entries in ple_shards_by_layer.items():
        entries.sort(key=lambda item: item[0])
        locs = [(sf, tn) for _, sf, tn in entries]
        scale_t: Optional[torch.Tensor] = None
        if layer_idx in ple_scale_loc:
            sf, tn = ple_scale_loc[layer_idx]
            with safe_open(os.path.join(checkpoint_dir, sf), framework="pt", device="cpu") as f:
                scale_t = f.get_tensor(tn).clone()
        store = SafetensorsMmapPleStore(checkpoint_dir, locs, weight_scale=scale_t)
        ple_layer = model.model.layers[layer_idx].ple
        if ple_layer is not None:
            ple_layer.ple_embedding.attach_store(store)

    return left


def _assign_buffer(model: nn.Module, target: str, tensor: torch.Tensor) -> None:
    parent_name, _, attr = target.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    parent.register_buffer(attr, tensor.clone(), persistent=True)
