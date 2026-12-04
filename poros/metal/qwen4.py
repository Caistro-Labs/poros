"""Apple Metal support for Qwen4 MoE (``qwen4_moe`` / ``qwen4_moe_text``).

Packs Qwen4 checkpoints (both BF16 and native Block-128x128 FP8) cleanly for 16 GB Apple Silicon:
- 40 decoder layers: each layer's 256 routed experts are decoded one expert at a time (peak RAM
  < 32 MB) and NF4-quantized into the layer's ``.sss`` slab; dense GDN/QSA/HC/shared-expert
  linears stay bf16 in the same slab, as on CUDA.
- Layer 1 PLE n-gram table (160M rows across 128 shards): streamed one shard at a time into
  ``<pack_dir>/ple.bin`` + ``ple.json`` (20.5 GB FP8 or 41 GB BF16 on SSD) and served via
  zero-RAM ``PackedPleStore`` — zero unified-memory bloat!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import torch
from safetensors import safe_open
from torch import nn

from poros.moe.qwen4 import codec, formats
from poros.moe.qwen4.ple import PackedPleStore

__all__ = [
    "is_qwen4_model",
    "released_tensors",
    "pack_ple",
    "attach_packed_ple",
    "drop_ple_from_small",
]


def is_qwen4_model(obj: Any) -> bool:
    """True if ``obj`` (nn.Module, config object, or config dict) is Qwen4 MoE."""
    if isinstance(obj, dict):
        mt = obj.get("model_type")
        if mt in formats.FAMILIES:
            return True
        tc = obj.get("text_config")
        return isinstance(tc, dict) and tc.get("model_type") in formats.FAMILIES
    cfg = getattr(obj, "config", obj)
    mt = getattr(cfg, "model_type", None)
    if mt in formats.FAMILIES:
        return True
    tc = getattr(cfg, "text_config", None)
    return getattr(tc, "model_type", None) in formats.FAMILIES


def drop_ple_from_small(small: list[str]) -> list[str]:
    """Exclude PLE n-gram embedding weights from ``small.safetensors`` (packed into ``ple.bin``)."""
    return [n for n in small if ".ple.ple_embedding.ngram_embedding.weight" not in n]


def _decode_fp8_expert(tensors: dict[str, torch.Tensor], target: str) -> torch.Tensor:
    w_fp8, s_inv = codec.join_fp8_expert(tensors, target)
    return codec.decode_fp8_block128(w_fp8, s_inv, dtype=torch.bfloat16)


def released_tensors(source: Path, model: nn.Module) -> Optional[dict[str, Any]]:
    """Map a Qwen4 checkpoint (BF16 or FP8) to the split-expert Mac skeleton's tensor names."""
    if not is_qwen4_model(model):
        return None
    from poros.metal.pack import Made, _tensors

    stored = _tensors(source, lambda name: name)
    all_names = sorted(stored.keys())
    targets = codec.checkpoint_targets(all_names)
    state = model.state_dict()
    out: dict[str, Any] = {}

    # checkpoint_targets leaves out the PLE shards (pack_ple's) and the vision and MTP tensors
    for target, src_names in targets.items():
        # Split per-expert FP8 target: model.layers.L.mlp.experts.E.{gate_up_proj,down_proj}
        fp8_first = codec.parse_fp8_expert(src_names[0])
        if fp8_first is not None:
            layer_idx, expert_idx, _, _ = fp8_first
            tname = target.rpartition(".")[2]
            dst_name = f"model.layers.{layer_idx}.mlp.experts.{tname}.{expert_idx}.weight"
            out[dst_name] = Made(
                tuple(stored[n] for n in src_names),
                lambda t, target=target: _decode_fp8_expert(t, target),
                list(state[dst_name].shape),
                "BF16",
            )
            continue

        # A plain tensor, or fused 3-D BF16 experts
        if len(src_names) == 1:
            out[target] = stored[src_names[0]]

    return out


def pack_ple(source: Path, out_dir: Path, model: nn.Module) -> None:
    """Stream Qwen4's sharded PLE table into ``out_dir/ple.bin`` + ``ple.json``."""
    if not is_qwen4_model(model):
        return
    from poros.metal.pack import _tensors

    stored = _tensors(source, lambda name: name)
    ple_by_layer: dict[int, list[tuple[int, Any]]] = {}
    scale_by_layer: dict[int, Any] = {}
    for name, st in stored.items():
        ps = codec.parse_ple_shard(name)
        if ps is not None:
            ple_by_layer.setdefault(ps[0], []).append((ps[1], st))
            continue
        sc = codec.parse_ple_scale(name)
        if sc is not None:
            scale_by_layer[sc] = st

    if not ple_by_layer:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_layers = []
    for layer_idx, entries in sorted(ple_by_layer.items()):
        entries.sort(key=lambda item: item[0])
        bin_name = f"ple_layer{layer_idx}.bin"
        bin_path = out_dir / bin_name
        total_rows = 0
        embed_dim = 0
        dtype_str = ""
        with open(bin_path, "wb") as fout:
            for _, st in entries:
                with safe_open(st.shard, framework="pt", device="cpu") as f:
                    t = f.get_tensor(st.name).contiguous()
                if not dtype_str:
                    dtype_str = str(t.dtype).removeprefix("torch.")
                    embed_dim = int(t.shape[1])
                total_rows += int(t.shape[0])
                raw = t.view(torch.uint8).numpy().tobytes()
                fout.write(raw)
                del t, raw

        weight_scale: Optional[float] = None
        if layer_idx in scale_by_layer:
            sc_st = scale_by_layer[layer_idx]
            with safe_open(sc_st.shard, framework="pt", device="cpu") as f:
                weight_scale = float(f.get_tensor(sc_st.name).float().item())

        meta_layers.append(
            {
                "layer_idx": layer_idx,
                "file": bin_name,
                "total_rows": total_rows,
                "embed_dim": embed_dim,
                "dtype": dtype_str,
                "weight_scale": weight_scale,
            }
        )

    (out_dir / "ple.json").write_text(
        json.dumps({"layers": meta_layers}, indent=2), encoding="utf-8"
    )


def attach_packed_ple(pack_path: Path, model: nn.Module) -> None:
    """Attach zero-RAM SSD-backed ``PackedPleStore`` to Qwen4 PLE layers on load."""
    ple_meta_path = pack_path / "ple.json"
    if not ple_meta_path.is_file() or not is_qwen4_model(model):
        return
    meta = json.loads(ple_meta_path.read_text(encoding="utf-8"))
    for entry in meta.get("layers", []):
        layer_idx = int(entry["layer_idx"])
        dt_str = str(entry["dtype"])
        dtype_tag = "F8_E4M3" if "float8" in dt_str else "BF16" if "bfloat16" in dt_str else "F32"
        scale = entry.get("weight_scale")
        store = PackedPleStore(
            str(pack_path / entry["file"]),
            total_rows=int(entry["total_rows"]),
            head_dim=int(entry["embed_dim"]),
            dtype_tag=dtype_tag,
            weight_scale=float(scale) if scale is not None else None,
        )
        ple_layer = model.model.layers[layer_idx].ple
        if ple_layer is not None:
            ple_layer.ple_embedding.attach_store(store)
            object.__setattr__(model.model, "_ple_layer", ple_layer)
