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
from poros.moe.qwen4.formats import _FUSED_EXPERT  # the main layers' experts, never mtp.*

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
    """Merge ``adapter`` (the run's ``model.layers.N.mlp.adapter.lora_*``) into the Qwen4 base at
    ``model_name_or_path`` and write it to ``output_dir``, through a staging folder: a model there
    before is never left half old and half new. Refused before anything is written: the output
    folder being the base itself, an adapter that does not match the checkpoint's expert layers,
    and (after the merge) an expert set the checkpoint did not hold whole."""
    from poros.train.export import merge_weight, staged_output
    from poros.train.streamed_load import _shard_map

    src = Path(model_name_or_path)
    if not src.is_dir():
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(model_name_or_path, revision=revision))

    if os.path.realpath(output_dir) == os.path.realpath(src):
        raise ValueError(f"Output folder {output_dir} is the base checkpoint. Choose "
                         "another folder.")
    by_shard = _shard_map(str(src))
    layers = sorted({codec.parse_fp8_expert(n)[0] for ns in by_shard.values() for n in ns
                     if codec.parse_fp8_expert(n) is not None}
                    | {int(m[1]) for ns in by_shard.values() for n in ns
                       if (m := _FUSED_EXPERT.match(n))})
    expected = {f"model.layers.{layer}.mlp.adapter.{factor}" for layer in layers
                for factors in _EXPERT_FACTORS.values() for factor in factors}
    # the decoder layers' other adapted linears (poros.moe.adapters), each a lora_A and lora_B
    linears = {k.removesuffix(".lora_A") for k in adapter.keys() - expected
               if k.endswith(".lora_A")}
    expected |= {f"{m}.{f}" for m in linears for f in ("lora_A", "lora_B")}
    if not expected <= adapter.keys() or adapter.keys() - expected:
        raise ValueError(
            f"Adapter does not match {model_name_or_path}'s LoRA: missing "
            f"{sorted(expected - adapter.keys())[:3]}, unexpected "
            f"{sorted(adapter.keys() - expected)[:3]}.")
    # an earlier export in the folder: its own shards (what its index lists), so none of them
    # outlives this one; a file the index does not name is the user's and stays
    old_index = Path(output_dir, "model.safetensors.index.json")
    try:
        old = set(json.loads(old_index.read_text(encoding="utf-8"))["weight_map"].values())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        old = set()
    with staged_output(output_dir) as out:
        merged = _write(src, by_shard, adapter, out, scaling=scaling, dtype=dtype,
                        expert_codec=expert_codec, merge_weight=merge_weight, linears=linears)
        if merged != linears:  # an adapted linear the checkpoint does not hold: nothing lands
            raise ValueError(f"Adapter does not match {model_name_or_path}: no weight in its "
                             f"checkpoint for {sorted(linears - merged)[:3]}.")
    new = set(json.loads(old_index.read_text(encoding="utf-8"))["weight_map"].values())
    for shard in sorted(old - new):
        stale = Path(output_dir, shard)
        if stale.parent.resolve() == Path(output_dir).resolve() and stale.is_file():
            stale.unlink()


def _scale_of(name: str, where: Dict[str, str]) -> Optional[str]:
    """The scale tensor an FP8 ``name`` is read with, by the checkpoint's names: a block-128
    ``<x>.weight_scale_inv`` beside it, or the per-layer embedding table's one scalar
    ``...ngram_embedding.weight_scale`` (held once for all its 128 shards); None where neither."""
    if name.endswith(".weight") and f"{name}_scale_inv" in where:
        return f"{name}_scale_inv"
    ple = codec.parse_ple_shard(name)
    if ple is not None:
        scale = name.rsplit(".shard_", 1)[0] + ".weight_scale"
        return scale if scale in where else None
    return None


def _write(src: Path, by_shard, adapter, out: Path, *, scaling: float, dtype: torch.dtype,
           expert_codec: Optional[str], merge_weight, linears: frozenset = frozenset()) -> set:
    """Write the merged checkpoint to ``out``; returns the adapted ``linears`` it merged."""
    merged: set = set()

    def _linear(name: str, weight: torch.Tensor) -> torch.Tensor:
        # an adapted non-expert linear: the weight the run saw (decoded, in ``dtype``) plus its
        # delta, rounded once to the dtype it is written in
        module = codec.strip_wrapper_prefix(name).removesuffix(".weight")
        if module not in linears:
            return weight
        merged.add(module)
        return merge_weight(weight.to(dtype), adapter[f"{module}.lora_A"],
                            adapter[f"{module}.lora_B"], scaling=scaling, dtype=weight.dtype)

    # Copy tokenizer/config (drop FP8 quantization_config if merging to BF16)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "processor_config.json",
        "LICENSE",
    ):
        if (src / fname).is_file():
            shutil.copy2(src / fname, out / fname)
    if (src / "tokenizer-compat").is_dir() and not (out / "tokenizer-compat").exists():
        shutil.copytree(src / "tokenizer-compat", out / "tokenizer-compat")

    text_cfg = cfg.get("text_config", cfg)
    num_experts = int(text_cfg.get("num_experts", 0))

    def _adapter_for(layer: int, tname: str):
        prefix = f"model.layers.{layer}.mlp.adapter."
        return tuple(adapter.get(prefix + factor) for factor in _EXPERT_FACTORS[tname])

    pending_fp8: Dict[tuple[int, int, str], Dict[str, torch.Tensor]] = {}
    new_wm: Dict[str, str] = {}
    # Stack merged FP8 per-expert weights into standard Qwen4 3-D tensors per (layer, proj)
    # so merged checkpoints load identically in HF / vLLM / SGLang / Poros.
    pending_3d: Dict[tuple[int, str], Dict[int, torch.Tensor]] = {}
    out_shard_idx = 0
    where = {n: sh for sh, names in by_shard.items() for n in names}
    # FP8 tensors outside the experts: decoded with their scale, never copied
    fp8_names: set = set()
    for sh, names in by_shard.items():
        with safe_open(src / sh, framework="pt", device="cpu") as f:
            for n in names:
                if codec.parse_fp8_expert(n) is None and f.get_slice(n).get_dtype() in (
                        "F8_E4M3", "F8_E5M2"):
                    fp8_names.add(n)
    scales = {_scale_of(n, where) for n in fp8_names} - {None}
    unscaled = sorted(n for n in fp8_names if _scale_of(n, where) is None)
    if unscaled:
        raise ValueError(f"Checkpoint has FP8 tensors with no scale and cannot be "
                         f"merged: {unscaled[:3]}.")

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
            or _FUSED_EXPERT.match(n)
            for n in names
        )
        adapted = any(codec.strip_wrapper_prefix(n).removesuffix(".weight") in linears
                      for n in names)
        # nothing to merge or decode
        if not has_expert and not adapted and not (set(names) & (fp8_names | scales)):
            dst_sh = out / sh
            if not dst_sh.exists():
                real = os.path.realpath(src / sh)  # a Hub cache file is a relative symlink
                try:
                    os.link(real, dst_sh)
                except OSError:
                    shutil.copy2(real, dst_sh)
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

                fused = _FUSED_EXPERT.match(name)
                if fused:
                    layer, tname = int(fused[1]), fused[2]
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

                if name in scales:  # read with its weight below; the export holds no FP8
                    continue
                if name in fp8_names:
                    scale_name = _scale_of(name, where)
                    with safe_open(src / where[scale_name], framework="pt", device="cpu") as g:
                        scale = g.get_tensor(scale_name)
                    w = f.get_tensor(name)
                    out_sh_tensors[name] = _linear(name, (
                        codec.decode_fp8_block128(w, scale, dtype=dtype)
                        if scale_name.endswith("_scale_inv")
                        else (w.float() * scale.float().reshape(())).to(dtype)))
                    continue
                out_sh_tensors[name] = _linear(name, f.get_tensor(name).clone())

        if out_sh_tensors:
            save_file(out_sh_tensors, str(out / sh))
            for k in out_sh_tensors:
                new_wm[k] = sh

    if pending_fp8 or pending_3d:  # an expert or a layer the checkpoint did not hold whole
        raise ValueError(
            f"Checkpoint has an incomplete expert set: {len(pending_fp8)} experts missing "
            f"parts, {len(pending_3d)} layers short of {num_experts} experts. Nothing was "
            "written.")

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": new_wm}, indent=2),
        encoding="utf-8",
    )
    return merged
