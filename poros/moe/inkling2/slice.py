"""A smaller Inkling 2 Mini cut from a checkpoint, in that checkpoint's own format.

What the on-card check (``poros.moe.card_check``) compares when the whole model's resident arm
cannot fit the card: a prefix of the decoder, ``layers`` long (a multiple of the residual block,
and at least to the loop's end, so the loop is kept whole and still runs its passes), with the
first ``experts`` of every layer and the router's rows for them. Every kept tensor keeps its
bytes: released NVFP4 and MXFP8 experts stay released, unquantized ones stay unquantized. The
vision tower and the multi-token-prediction head are left out. The package form of
``scripts/inkling2/slice_released.py`` (whose default, layers 0-17 and 9 experts, is
``cut(src, dst, 18, 9)``); a prefix needs no renumbering, so the loop's bounds stay as they are.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

_LAYER = re.compile(r"^model\.llm\.layers\.(\d+)\.(.*)$")
_ATTN_Q = re.compile(r"^model\.llm\.attn_res\.attn_queries\.(\d+)$")  # .j is layer j + 1's
_MLP_Q = re.compile(r"^model\.llm\.attn_res\.mlp_queries\.(\d+)$")
_COPIED = ("hf_quant_config.json", "generation_config.json")
#: The refusal of a checkpoint whose tensors are not under the released names
#: (``model.llm.layers.N``): a slice keeps layers and experts by those names alone.
NOT_RELEASED_NAMES = ("{src} has no model.llm.layers.N tensors (released checkpoint naming), so no "
                      "checkpoint slice can be cut")


def text_of(raw: dict) -> dict:
    """The decoder's config in config.json (a wrapper's ``text_config``, or the file itself)."""
    return raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw


def loop_of(text: dict) -> tuple[int, int, int]:
    """(start, end, passes) of the loop, by either name config.json may give it."""
    from poros.moe.inkling2.config import Inkling2LoopTextConfig as Default

    loop = text.get("loop_config") or {}
    return (int(loop.get("core_start", text.get("loop_layer_index_start",
                                                Default.loop_layer_index_start))),
            int(loop.get("core_end", text.get("loop_layer_index_end",
                                              Default.loop_layer_index_end))),
            int(loop.get("num_passes", text.get("loop_num_passes", Default.loop_num_passes))))


def prefixes(text: dict) -> list[int]:
    """Every prefix length a slice may keep, longest first: multiples of the residual block
    from the whole decoder down to the loop's end."""
    layers = int(text["num_hidden_layers"])
    block = int(text.get("n_layers_per_attn_res_block", 6))
    _, end, _ = loop_of(text)
    return [n for n in range(layers, end - 1, -1) if n % block == 0 or n == layers]


def _target(name: str, layers: int) -> Optional[tuple[str, bool]]:
    """(name, cut to the first experts) for a kept tensor, or None for one left out."""
    if name.startswith(("model.visual.", "mtp.")):
        return None
    m = _LAYER.match(name)
    if m:
        if int(m[1]) >= layers:
            return None
        rest = m[2]
        experts = ((rest.startswith("mlp.experts.")
                    and not rest.endswith("outer_scale_denominator"))
                   or rest in ("mlp.gate.weight", "mlp.gate.bias"))
        return name, experts
    m = _ATTN_Q.match(name)
    if m:
        return (name, False) if int(m[1]) + 1 < layers else None
    m = _MLP_Q.match(name)
    if m:
        return (name, False) if int(m[1]) < layers else None
    return name, False


#: The largest header a safetensors file may have (the safetensors library's own limit).
MAX_HEADER = 100_000_000
#: The refusal of a shard whose header length is past that limit or past the file.
HEADER_UNREADABLE = ("{shard} declares an invalid safetensors header length ({n} bytes), so the "
                     "shard cannot be read")


def header(shard: Any) -> dict:
    """A safetensors file's header (each tensor's dtype, shape and data offsets), read alone: a
    length past ``MAX_HEADER`` or past the file is refused (``ValueError``) before anything
    beyond its first 8 bytes is read, so a damaged length never reads a shard into RAM."""
    shard = Path(shard)
    with open(shard, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= min(MAX_HEADER, shard.stat().st_size - 8):
            raise ValueError(HEADER_UNREADABLE.format(shard=shard, n=n))
        return json.loads(f.read(n))


def _names(shard: Path) -> list:
    """A safetensors file's tensor names, from its header alone."""
    return [n for n in header(shard) if n != "__metadata__"]


def cut(src: Any, dst: Any, layers: int, experts: int) -> dict:
    """Write the slice of the checkpoint folder ``src`` into ``dst``: its first ``layers``
    decoder layers (one of ``prefixes``) and first ``experts`` experts. One output shard per
    input shard; an expert tensor is read only as far as its kept rows. Returns what it kept."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    raw = json.loads((src / "config.json").read_text())
    text = text_of(raw)
    if layers not in prefixes(text):
        raise ValueError(f"a slice keeps one of {prefixes(text)} layers, not {layers}")
    total = int(text["n_routed_experts"])
    if not 0 < experts <= total:
        raise ValueError(f"a slice keeps 1 to {total} experts, not {experts}")
    index = src / "model.safetensors.index.json"
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values()))
              if index.is_file() else sorted(p.name for p in src.glob("*.safetensors")))
    # before anything is written: another naming (a decoder's own, model.layers.N) would be
    # copied whole beside a config that says it was cut
    if not any(_LAYER.match(name) for shard in shards for name in _names(src / shard)):
        raise ValueError(NOT_RELEASED_NAMES.format(src=src))
    dst.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard in shards:
        out = {}
        with safe_open(str(src / shard), "pt") as f:
            for name in f.keys():
                spec = _target(name, layers)
                if spec is None:
                    continue
                new, by_expert = spec
                tensor = f.get_slice(name)[:experts] if by_expert else f.get_tensor(name)
                out[new] = tensor.contiguous()
        if out:
            save_file(out, str(dst / shard))
            weight_map.update(dict.fromkeys(out, shard))
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": dict(sorted(weight_map.items()))}))
    kept = dict(text, num_hidden_layers=layers, n_routed_experts=experts,
                num_experts_per_tok=min(int(text["num_experts_per_tok"]), experts))
    if isinstance(text.get("layer_types"), list):
        kept["layer_types"] = text["layer_types"][:layers]
    if isinstance(text.get("local_layer_ids"), list):
        kept["local_layer_ids"] = [i for i in text["local_layer_ids"] if i < layers]
    config = {k: v for k, v in raw.items()
              if k not in ("vision_config", "mtp_config", "quantization_config")}
    if isinstance(raw.get("text_config"), dict):
        config["text_config"] = kept
    else:
        config = {k: v for k, v in kept.items() if k != "quantization_config"}
    (dst / "config.json").write_text(json.dumps(config, indent=1))
    for extra in _COPIED:  # the slice still says it is quantized before its weights are read
        if (src / extra).is_file():
            (dst / extra).write_bytes((src / extra).read_bytes())
    start, end, passes = loop_of(text)
    return {"layers": layers, "experts": experts, "loop": [start, end], "passes": passes,
            "tensors": len(weight_map)}
