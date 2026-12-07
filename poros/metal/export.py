"""Merged export on a Mac: the LoRA folded into the base one shard at a time, on the CPU.

The merge is ``poros.moe.export``'s, with its one rounding. A frozen weight becomes what training
saw, its NF4 round trip, plus ``scaling * B @ A``, added in fp32 and rounded to the checkpoint's
dtype. Every other tensor is copied. Nothing holds more than one shard and the adapter, so 16 GB is
no limit, and the output keeps the base's names, shards and index, so plain transformers loads it.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from poros.cli.verbs.shared import size_of
from poros.cli.words.models import by_id

MERGES_UP_TO_B = 7.0  # above this, a merged model has never been loaded back
_PREFIX = "base_model.model."


def merges(model_id: str) -> bool:
    """A catalog model of a size this release merges, or a developer's own directory."""
    entry = by_id(model_id)
    return entry is None or size_of(entry) <= MERGES_UP_TO_B


def _factors(adapter: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """Base tensor name -> (lora_A, lora_B), from the names in PEFT's own file."""
    factors = {
        name.removeprefix(_PREFIX).replace(".lora_A.weight", ".weight"):
            (a, adapter[name.replace(".lora_A.", ".lora_B.")])
        for name, a in adapter.items()
        if ".lora_A." in name
    }
    if len(adapter) != 2 * len(factors):
        raise ValueError(f"the adapter holds more than LoRA factors: {sorted(adapter)[:3]}")
    return factors


def merged(config: Any, adapter_dir: Path, output_dir: Path) -> None:
    """Write the base of ``config``, a run's own, with its adapter folded in, to ``output_dir``."""
    # It warns on import that a Mac has no stdout redirects, which nothing here uses.
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").disabled = True
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig

    from poros.metal import experts, runs_visits, same_base, settle
    from poros.metal.load import fetch
    from poros.metal.pack import skeleton
    from poros.moe.export import _merge, copy_base_files, export_merged
    from poros.plan.configs import read_model_config
    from poros.train.streamed_load import _key_remapper, _shard_map

    raw = read_model_config(config.model_name_or_path, config.model_revision) or {}
    from poros.metal import qwen4 as metal_qwen4

    if metal_qwen4.is_qwen4_model(raw):
        from poros.moe.qwen4.export import export_merged as qwen4_export_merged

        settle(config)
        source, _, revision = fetch(config, weights=True)
        same_base(config.model_revision, revision, adapter_dir, config.model_name_or_path)
        if Path(output_dir).resolve() == Path(source).resolve():
            raise ValueError(f"Output folder {output_dir} is the base checkpoint. "
                             "Choose another folder.")
        scaling = config.lora_alpha / config.lora_rank
        adapter = (
            experts.read_adapter(adapter_dir)
            if (adapter_dir / "adapter_config.json").is_file()
            else torch.load(adapter_dir / "adapter_weights.pt", weights_only=True)
        )
        qwen4_export_merged(
            str(source),
            adapter,
            str(output_dir),
            scaling=scaling,
            dtype=getattr(torch, config.torch_dtype),
            expert_codec=getattr(config, "moe_expert_format", None) or "nf4",
        )
        return
    if runs_visits(raw):  # a looped decoder's run: its family's own merge
        from poros.core.arch_registry import asserted_inside, registry_type

        # the store's place and the base's revision as its run settled them; a merge trains
        # nothing, so the family's not being validated does not stop it here
        with asserted_inside(registry_type(raw)):
            settle(config)
        source, _, revision = fetch(config, weights=True)
        same_base(config.model_revision, revision, adapter_dir, config.model_name_or_path)
        _merge_looped(config, source, adapter_dir, output_dir)
        return
    settle(config)
    source, _, revision = fetch(config, weights=True)
    same_base(config.model_revision, revision, adapter_dir, config.model_name_or_path)
    shards = _shard_map(str(source))
    from poros.moe.carried import ensure_registered

    ensure_registered(source)  # a family Poros carries registers itself first
    base = skeleton(AutoConfig.from_pretrained(source, trust_remote_code=False))
    moe = experts.is_moe(base)
    if not moe:
        # The adapter says the model's names, and a shard may say others: Gemma 3's are older.
        model_name = _key_remapper(base)
        factors = _factors(load_file(adapter_dir / "adapter_model.safetensors"))
        unknown = factors.keys() - {model_name(name) for names in shards.values() for name in names}
        if unknown:
            raise ValueError(f"the adapter does not match this base: {sorted(unknown)[:3]}")

    if output_dir.resolve() == source.resolve():
        raise ValueError(f"refusing to merge into the base model's own folder: {source}")
    from poros.train.export import room_for, staged_output

    room_for(sum((source / shard).stat().st_size for shard in shards), output_dir)
    scaling = config.lora_alpha / config.lora_rank
    if moe:
        if (adapter_dir / "adapter_config.json").is_file():  # a Mac's run: PEFT's files
            export_merged(str(source), experts.read_adapter(adapter_dir), str(output_dir),
                          scaling=scaling)
        else:  # a CUDA run's, moved here: its own tensors, merged as its own export merges them
            export_merged(str(source),
                          torch.load(adapter_dir / "adapter_weights.pt", weights_only=True),
                          str(output_dir), scaling=scaling,
                          dtype=getattr(torch, config.torch_dtype))
        return
    with staged_output(output_dir) as stage:  # a failed merge leaves the folder as it was
        for shard, names in sorted(shards.items()):
            tensors = {}
            with safe_open(source / shard, framework="pt", device="cpu") as f:
                for name in sorted(names):
                    tensors[name] = f.get_tensor(name)
                    if model_name(name) in factors:
                        a, b = factors[model_name(name)]
                        tensors[name] = _merge(tensors[name], a, b, scaling, torch.bfloat16)
            save_file(tensors, stage / shard, metadata={"format": "pt"})
        copy_base_files(source, stage)


def _merge_looped(config: Any, source: Path, adapter_dir: Path, output_dir: Path) -> None:
    """A looped decoder's run on a Mac (poros.moe.inkling2): its experts' and attention's
    adapters (``adapter_weights.pt``, as the CUDA route saves them) merged against the experts
    as the run held them (its recorded ``moe_expert_format``, NF4 on a Mac). A base in the
    release's layout goes to the family's own exporter; a save of the decoder under its own names
    (which only a Mac trains) is merged here, in those names (``_merge_native``)."""
    import torch

    from poros.train.streamed_load import _shard_map

    if Path(output_dir).resolve() == Path(source).resolve():
        raise ValueError(f"refusing to merge into the base model's own folder: {source}")
    adapter = torch.load(adapter_dir / "adapter_weights.pt", weights_only=True)
    scaling, dtype = config.lora_alpha / config.lora_rank, getattr(torch, config.torch_dtype)
    codec = getattr(config, "moe_expert_format", None)
    names = [n for ns in _shard_map(str(source)).values() for n in ns]
    if not any(n.startswith("model.llm.") for n in names):
        _merge_native(source, adapter, Path(output_dir), scaling, dtype, codec)
        return
    from poros.moe.inkling2.export import export_merged

    export_merged(str(source), adapter, str(output_dir), scaling=scaling, dtype=dtype,
                  expert_codec=codec)


_NATIVE_EXPERTS = re.compile(r"model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)")
# Why a run on a decoder's own save, recorded as holding
# its experts other than as NF4, is not merged (every Mac run on such a base held them as NF4).
NATIVE_NOT_NF4 = ("This run recorded expert format {codec}, but this base uses nf4 on a Mac: merge "
                  "stopped because these are not the weights the adapter trained on")
NATIVE_NOT_NF4_FIX = ("Export the adapter alone with --format adapter from a run, or use the "
                      "adapter folder directly without merging.")


def _merge_native(source: Path, adapter: dict, output_dir: Path, scaling: float, dtype: Any,
                  codec: Any) -> None:
    """The decoder's own save (``save_pretrained`` of ``Inkling2LoopForCausalLM``: fused
    ``experts.gate_up_proj`` / ``down_proj`` and ``self_attn.*_proj.linear.weight``, under the
    names the adapter has) with the adapter folded in, as the family's exporter folds it: each
    expert the weight the run saw (its NF4 round trip) plus ``scaling * B @ A``, each adapted
    attention linear its weight plus the same, in fp32, rounded once; every other tensor copied.
    One tensor at a time is held. The adapter must be exactly this base's: both factors of every
    expert projection and of every attention linear the run attaches (the family's
    ``ATTENTION_TARGETS``), and nothing else. The run must record nf4, as every Mac run on such a
    base holds its experts; the round trip is bf16's, as the pack's is."""
    import json

    import torch
    from safetensors import safe_open

    from poros.moe.export import copy_base_files
    from poros.moe.inkling2 import codec as codecs
    from poros.moe.inkling2.export import (
        _EXPERT_FACTORS,
        _nbytes,
        _seen,
        _ShardWriter,
        _torch_dtype,
    )
    from poros.moe.inkling2.modeling import Inkling2LoopForCausalLM
    from poros.train.export import merge_weight, room_for, staged_output
    from poros.train.streamed_load import _shard_map

    if codec not in {c.value for c in codecs.ExpertCodec}:
        from poros.core.errors import PorosConfigError

        raise PorosConfigError(
            "This run does not record how it held Inkling 2 Mini's experts (moe_expert_format: "
            f"{codec!r}), so the weights it trained against cannot be told: no merge.",
            remediation="Export the adapter, or merge a run that records moe_expert_format.")
    if codec != codecs.ExpertCodec.NF4.value:
        from poros.core.errors import PorosConfigError

        raise PorosConfigError(NATIVE_NOT_NF4.format(codec=codec) + ".",
                               remediation=NATIVE_NOT_NF4_FIX)
    shards = _shard_map(str(source))
    names = sorted(n for ns in shards.values() for n in ns)
    experts = {n: n.rpartition(".experts.")[0] + ".adapter" for n in names
               if _NATIVE_EXPERTS.fullmatch(n)}
    targets = tuple(f"{t}.weight" for t in Inkling2LoopForCausalLM.ATTENTION_TARGETS)
    attention = {n: n[: -len(".weight")] for n in names
                 if n.startswith("model.layers.") and n.endswith(targets)}
    expected = {f"{prefix}.{factor}" for n, prefix in experts.items()
                for factor in _EXPERT_FACTORS[n.rpartition(".")[2]]}
    expected |= {f"{m}.lora_{x}" for m in attention.values() for x in "AB"}
    if not expected <= adapter.keys() or adapter.keys() - expected:
        raise ValueError(
            f"the adapter does not match {source}'s expert and attention LoRA: missing "
            f"{sorted(expected - adapter.keys())[:3]}, unexpected "
            f"{sorted(adapter.keys() - expected)[:3]}")
    plan: dict = {}
    for shard, shard_names in sorted(shards.items()):
        with safe_open(str(source / shard), framework="pt") as f:
            plan[shard] = {}
            for name in sorted(shard_names):
                piece = f.get_slice(name)
                kept = _torch_dtype(piece.get_dtype())
                plan[shard][name] = (dtype if name in experts else kept,
                                     tuple(piece.get_shape()))
    room_for(sum(_nbytes(*spec) for specs in plan.values() for spec in specs.values()),
             output_dir)
    with staged_output(output_dir) as stage:
        index = {}
        for shard, specs in plan.items():
            writer = _ShardWriter(Path(stage, shard), specs)
            with safe_open(str(source / shard), framework="pt") as f:
                for name in specs:
                    tensor = f.get_tensor(name)
                    if name in experts:
                        a_name, b_name = _EXPERT_FACTORS[name.rpartition(".")[2]]
                        a = adapter[f"{experts[name]}.{a_name}"]
                        b = adapter[f"{experts[name]}.{b_name}"]
                        tensor = torch.stack([  # the NF4 round trip of bf16, as the pack's
                            merge_weight(_seen(tensor[e], codec, torch.bfloat16), a[e], b[e],
                                         scaling, dtype)
                            for e in range(tensor.shape[0])]).contiguous()
                    elif name in attention:
                        module = attention[name]
                        tensor = merge_weight(tensor, adapter[f"{module}.lora_A"],
                                              adapter[f"{module}.lora_B"], scaling, tensor.dtype)
                    writer.write(name, tensor)
                    index[name] = shard
            writer.close()
        copy_base_files(source, stage)
        Path(stage, "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": dict(sorted(index.items()))}, indent=2))
