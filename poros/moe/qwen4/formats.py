"""How a run holds Qwen4 MoE's experts: decided once, from the checkpoint and the setting.

Torch-free (the pre-run checks read it). Exact same contract as ``poros.moe.inkling2.formats``:

- A checkpoint whose experts are stored quantized in Block-128x128 FP8
  (``Qwen/Qwen4-35B-A3B-FP8``) is held ``nf4`` (the default: about half the host RAM of FP8) or
  ``released`` when asked (``moe_expert_format: released`` or ``POROS_QWEN4_EXPERTS=released``:
  native FP8 bytes decoded on demand, or fused in GEMM).
- A checkpoint whose experts are unquantized (``Qwen/Qwen4-35B-A3B`` bf16, or a merged export)
  is held ``nf4``, as every other MoE family's experts are. Asking ``released`` of it is refused.
- A checkpoint quantized on some layers and not others is refused in words.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable, Optional

# the same formats, checkpoint states and refusal as Inkling 2 Mini's
from poros.moe.inkling2.formats import (
    FORMATS,
    MIXED,
    NF4,
    QUANTIZED,
    RELEASED,
    UNQUANTIZED,
    _refuse,
)

__all__ = [
    "RELEASED",
    "NF4",
    "FAMILIES",
    "FORMATS",
    "QUANTIZED",
    "UNQUANTIZED",
    "MIXED",
    "asked_format",
    "checkpoint_state",
    "decide",
    "from_config",
    "state_before_download",
    "NOT_YET",
]

FAMILIES = ("qwen4_moe", "qwen4_moe_text")

# BF16 checkpoints store 3D fused experts:
#   model.language_model.layers.{L}.mlp.experts.{gate_up_proj,down_proj}
#   (or model.layers.{L}.mlp.experts.{gate_up_proj,down_proj})
# FP8 checkpoints store per-expert 2D weights + block-128x128 scale_inv:
#   model.language_model.layers.{L}.mlp.experts.{E}.{gate_proj,up_proj,down_proj}.weight[_scale_inv]
_FUSED_EXPERT = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$"
)
_SPLIT_FP8_EXPERT = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def asked_format(config: Any) -> Optional[str]:
    """The format a run asks for: ``moe_expert_format``, else ``POROS_QWEN4_EXPERTS``, else None."""
    env = os.environ.get("POROS_QWEN4_EXPERTS")
    if env is not None and env not in FORMATS:
        raise _refuse(
            f"POROS_QWEN4_EXPERTS={env!r}: one of released, nf4.",
            "Unset POROS_QWEN4_EXPERTS, or set released or nf4.",
        )
    said = getattr(config, "moe_expert_format", None)
    if said is not None and getattr(config, "_expert_format_recorded", False):
        return said
    if said is not None and env is not None and env != said:
        raise _refuse(
            f"This run holds Qwen4's experts as {said}, and POROS_QWEN4_EXPERTS says {env}: "
            "they would be other weights.",
            "Unset POROS_QWEN4_EXPERTS, or set moe_expert_format to match it in a new run.",
        )
    return said or env


def checkpoint_state(names: Iterable[str]) -> Optional[str]:
    """``quantized`` (every layer carries FP8 scales), ``unquantized`` (none do), or ``mixed``."""
    layers: dict[int, bool] = {}
    for name in names:
        m = _SPLIT_FP8_EXPERT.match(name)
        if m:
            layer = int(m[1])
            layers[layer] = layers.get(layer, False) or m[4] == "weight_scale_inv"
            continue
        m = _FUSED_EXPERT.match(name)
        if m:
            layer = int(m[1])
            layers.setdefault(layer, False)
    if not layers:
        return None
    states = set(layers.values())
    return MIXED if len(states) > 1 else QUANTIZED if states == {True} else UNQUANTIZED


def decide(state: Optional[str], asked: Optional[str]) -> str:
    """The format a run holds the experts in, or a refusal in words."""
    if state == MIXED:
        raise _refuse(
            "This checkpoint stores Qwen4's experts quantized on some layers and unquantized "
            "on others: no one format holds them, so it does not train.",
            "Train from the released BF16 or FP8 checkpoint, or a uniform merged save.",
        )
    if state == UNQUANTIZED:
        if asked == RELEASED:
            raise _refuse(
                "Holding experts as released keeps a checkpoint's own FP8 bytes, and this "
                "checkpoint stores its experts unquantized (BF16): there are no FP8 bytes to keep.",
                "Unset moe_expert_format and POROS_QWEN4_EXPERTS (experts are held in NF4), "
                "or set either to nf4.",
            )
        return NF4
    return asked or NF4


def _config_state(config_json: Optional[dict]) -> Optional[str]:
    """Quick pre-download checkpoint state from config.json's ``quantization_config``."""
    if not isinstance(config_json, dict):
        return None
    qcfg = config_json.get("quantization_config")
    if isinstance(qcfg, dict) and qcfg.get("quant_method") == "fp8":
        return QUANTIZED
    return UNQUANTIZED


def from_config(config_json: Optional[dict], asked: Optional[str] = None) -> str:
    """Held expert format implied by ``config_json`` and optional ``asked``."""
    return RELEASED if _config_state(config_json) == QUANTIZED and asked == RELEASED else NF4


def state_before_download(
    model: str, revision: Optional[str] = None, model_json: Optional[dict] = None
) -> tuple[Optional[str], bool]:
    """Read local folder index or config.json without downloading weights: ``(state, certain)``."""
    if os.path.isdir(model):
        idx = os.path.join(model, "model.safetensors.index.json")
        if os.path.isfile(idx):
            try:
                with open(idx, encoding="utf-8") as f:
                    wm = json.load(f).get("weight_map") or {}
                st = checkpoint_state(wm.keys())
                if st is not None:
                    return st, True
            except (OSError, ValueError):
                pass
        cfg = os.path.join(model, "config.json")
        if os.path.isfile(cfg):
            try:
                with open(cfg, encoding="utf-8") as f:
                    return _config_state(json.load(f)), False
            except (OSError, ValueError):
                pass
    if model_json is not None:
        return _config_state(model_json), False
    return None, False


NOT_YET = (
    "Poros cannot tell yet whether this Qwen4 checkpoint stores its experts in FP8 or BF16: "
    "its index is not readable before download. The load decides from its files."
)
