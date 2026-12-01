"""The receipts the plan reads (``CELLS``, from ``cells.json``; ``MAC_CELLS``, a Mac's, never mixed
with a CUDA card's), and the shapes that let one model's receipts plan another of the same shapes
(``SHAPES``, ``shape_twin``).

The one home of the receipt set: every part of the plan reads ``cells.CELLS``, ``cells.SHAPES``
and ``cells.shape_twin`` from this module at call time, so a narrowed set (the leave-one-out
check, a test: ``monkeypatch.setattr(cells, "CELLS", ...)``) applies to the whole plan.
Torch-free.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import Optional

from poros.core.arch_registry import registry_type

_ALL_CELLS: list[dict] = json.loads(
    resources.files("poros.plan").joinpath("cells.json").read_text()
)


def _recipe_shape(cells: list[dict]) -> None:
    """A recipe's certification run (its id "recipe-<key>-...") trained through poros.Run: its
    key says so, the head it took (every position's logits at once: "full") and whether a pass
    held a pair. Certification runs of one machine that share a key give one cell the highest
    peaks of them all (scripts/certify), naming them (host "recipes"): where those it names mix
    pairs and single rows, the cell stands for either ("any", the larger in every order:
    receipts.holds_no_less); a cell that names none stands for its own recipe only. Every other
    receipt ran the classic loop (the key's defaults: poros.plan.receipts._key_value)."""
    from poros.recipes import PAIRS
    from poros.recipes.presets import DEFINED

    loops = {r.key: r.loop for r in DEFINED}
    for c in cells:
        if not c["id"].startswith("recipe-") or "head" in c["key"]:
            continue
        named = [k.strip() for k in str(c.get("host", {}).get("recipes", "")).split(",")
                 if k.strip()]
        if not named:  # its own recipe: the longest key its id starts with
            own = [k for k in loops if c["id"].startswith(f"recipe-{k}-")]
            named = [max(own, key=len)] if own else []
        sharing = {loops[k] in PAIRS for k in named if k in loops}
        c["key"].setdefault("head", "full")
        c["key"].setdefault("pair", "any" if len(sharing) > 1 else True in sharing)


_recipe_shape(_ALL_CELLS)
# A figure never crosses between CUDA and a Mac, in either direction.
CELLS = [c for c in _ALL_CELLS if not c["key"]["gpu"].startswith("Apple")
         and not c.get("only_its_machine") and not c.get("memory_held_back")]
MAC_CELLS = [c for c in _ALL_CELLS if c["key"]["gpu"].startswith("Apple")]
# A CUDA certification run's cells (only_its_machine): each answers its own card and no other
# machine's plan, twin or words, so they are read only through ``here``.
CERTIFIED = [c for c in _ALL_CELLS if not c["key"]["gpu"].startswith("Apple")
             and c.get("only_its_machine")]
# Runs on a card with part of its memory held back (memory_held_back), each recording the VRAM it
# could hold: read only by a plan whose expert cache grows to its card (poros.plan.make's
# by_budget, poros.plan.receipts.bound), another card's as an estimate.
HELD_BACK = [c for c in _ALL_CELLS if c.get("memory_held_back")]


def here(gpu_name: Optional[str]) -> list[dict]:
    """The cells a plan on the card ``gpu_name`` reads: CELLS, and that card's own CERTIFIED."""
    from poros.core.card import _norm

    read = CELLS + [c for c in CERTIFIED
                    if gpu_name is not None and _norm(c["key"]["gpu"]) == _norm(gpu_name)]
    _recipe_shape(read)  # a certification run's cell written since load keys its shape too
    return read


# What of a config.json decides a run's memory: the plan's receipts of one model plan another
# whose config gives the same of each (a local folder of it, a fine-tune of it).
SHAPE_KEYS = ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size",
              "num_attention_heads", "num_key_value_heads", "head_dim", "tie_word_embeddings",
              "moe_intermediate_size", "num_experts", "n_routed_experts", "num_local_experts",
              "num_experts_per_tok", "top_k_experts", "n_shared_experts",
              "shared_expert_intermediate_size", "decoder_sparse_step", "mlp_only_layers",
              "layer_types")
# A looped decoder's own (Inkling 2 Mini: its middle layers rerun once per pass, local and global
# attention by layer, a relative-position bias over rel_extent with d_rel dims, a short convolution
# sconv_kernel_size wide; conv_kernel_size in the official class's layout): two configs alike in
# SHAPE_KEYS but not in these hold other activations (the eager global attention's logits grow with
# rel_extent, poros/moe/inkling2/modeling.py).
# In a signature only where the config has a loop, so every other model's is as it was. "loop" is
# the loop as the decoder runs it (_loop), whichever way config.json writes it.
LOOPED_SHAPE_KEYS = ("loop", "n_layers_per_attn_res_block", "local_layer_ids",
                     "sliding_window_size", "swa_head_dim", "swa_num_attention_heads",
                     "swa_num_key_value_heads", "rel_extent", "d_rel", "sconv_kernel_size",
                     "conv_kernel_size")
# The official class's flat fields for the loop, with its defaults (poros.moe.inkling2.config,
# transformers 5.24's Inkling2LoopTextConfig); the release nests them in loop_config.
_FLAT_LOOP = (("start", "loop_layer_index_start", "core_start", 6),
              ("end", "loop_layer_index_end", "core_end", 18),
              ("passes", "loop_num_passes", "num_passes", 3),
              ("gate_rank", "loop_gate_rank", "gate_rank", 64))


class _Unsigned(Exception):
    """A looped decoder's config the decoder cannot build (a null where it reads an int): no
    signature is made up for it."""


def _loop(text: dict, model_type: Optional[str]) -> Optional[dict]:
    """A looped decoder's loop (first and end layer, passes, gate rank), each field exactly as the
    decoder resolves it (poros.moe.inkling2.config.Inkling2LoopTextConfig): the release's nested
    ``loop_config`` value where the key is there, else the official class's flat field
    (``loop_layer_index_start``, ``loop_layer_index_end``, ``loop_num_passes``,
    ``loop_gate_rank``) where it is there, else the class's default. A null either way is a value
    the decoder cannot run (int(None), or None where it needs an int): _Unsigned. A config is
    looped where it nests a loop, writes a flat field that is not null, or names a looped family
    (poros.moe.carried.LOOPED: its decoder loops at the defaults). None: no loop."""
    from poros.moe.carried import LOOPED

    nested = text.get("loop_config")
    if nested is not None and not isinstance(nested, dict):  # the decoder calls .get on it
        raise _Unsigned("loop_config")
    if not (isinstance(nested, dict) or model_type in LOOPED
            or any(text.get(flat) is not None for _, flat, _, _ in _FLAT_LOOP)):
        return None
    nested = nested if isinstance(nested, dict) else {}
    out = {}
    for key, flat, inner, default in _FLAT_LOOP:
        value = nested[inner] if inner in nested else text[flat] if flat in text else default
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _Unsigned(key)
        out[key] = int(value)
    return out


SHAPES = json.loads(resources.files("poros.plan").joinpath("shapes.json").read_text())


def shape_signature(model_config: Optional[dict]) -> Optional[dict]:
    """The shapes of ``model_config`` (config.json) that decide a run's memory, with what the
    registry calls the model: two models with the same signature use the same VRAM at the same
    settings. A looped decoder's also carry LOOPED_SHAPE_KEYS. None without a model_type or a
    layer count, or for a looped decoder's config its decoder cannot build (_loop)."""
    if not isinstance(model_config, dict):
        return None
    text = model_config.get("text_config")
    text = text if isinstance(text, dict) else model_config
    out = {"model_type": registry_type(model_config)}
    out.update({k: text.get(k) for k in SHAPE_KEYS})
    try:
        loop = _loop(text, out["model_type"])
    except _Unsigned:  # the decoder cannot build it: nothing to plan from
        return None
    if loop is not None:
        out.update({k: text.get(k) for k in LOOPED_SHAPE_KEYS})
        out["loop"] = loop
    if out["model_type"] is None or not out["num_hidden_layers"]:
        return None
    return out


def prequantized(model_config: Optional[dict]) -> Optional[str]:
    """The quantizer a checkpoint's config.json says its weights are stored in (AWQ, GPTQ, FP8,
    bitsandbytes, ...: ``quantization_config.quant_method``), or None for an unquantized one."""
    if not isinstance(model_config, dict):
        return None
    text = model_config.get("text_config")
    for c in (model_config, text if isinstance(text, dict) else {}):
        q = c.get("quantization_config")
        if isinstance(q, dict):
            return str(q.get("quant_method") or "quantized")
        if q:
            return "quantized"
    return None


def _catalog_twin(model: str) -> Optional[str]:
    """The receipt model the catalog lists ``model`` as having the shapes of (a ``same-shape``
    entry's ``via``, an instruct of a base): what plans it where its config.json cannot be read,
    so a plan says the same online and offline."""
    from poros import catalog

    low = model.lower()
    row = next((m for m in catalog.raw()["model"] if m["id"].lower() == low), None)
    via = row.get("via") if row and row.get("evidence") == "same-shape" else None
    return via if via and any(c["key"]["model"] == via for c in CELLS) else None


def shape_twin(model: str, model_config: Optional[dict]) -> Optional[str]:
    """The receipt model whose config.json has ``model_config``'s shapes (``SHAPES``), for a
    model no receipt names (a local folder, a fine-tune): its receipts plan this one. None where
    receipts name ``model`` itself, no receipt model has its shapes, or its checkpoint is stored
    pre-quantized (``prequantized``: an AWQ / GPTQ / FP8 copy loads through another quantizer
    than the bf16 checkpoints the receipts trained, so their memory is not its)."""
    if any(c["key"]["model"] == model for c in CELLS):
        return None
    if prequantized(model_config):  # its weights load through another quantizer: other memory
        return None
    sig = shape_signature(model_config)
    if sig is None:  # no config.json was read (offline, not cached): the catalog's own record
        return _catalog_twin(model)
    # only a model with receipts here plans another (never itself: a twin names its own cells)
    twins = [m for m, entry in SHAPES["models"].items() if entry["signature"] == sig
             and m != model and any(c["key"]["model"] == m for c in CELLS)]
    # several (an instruct and its base): the one with the most receipts, then by name
    return min(twins, key=lambda m: (-sum(c["key"]["model"] == m for c in CELLS), m),
               default=None)
