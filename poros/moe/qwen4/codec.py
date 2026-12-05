"""Qwen4 MoE checkpoints (BF16 and Block-128x128 FP8): tensor names and exact decoders.

Both official releases (``Qwen/Qwen4-35B-A3B`` in BF16 and ``Qwen/Qwen4-35B-A3B-FP8`` in
Block-128x128 FP8) store text weights under ``model.language_model.*`` alongside ``lm_head.weight``,
plus vision weights (``model.visual.*``) and MTP weights (``mtp.*``) which text-only training skips.

Two expert layouts are supported:
- BF16 (unquantized): fused 3-D tensors ``layers.L.mlp.experts.{gate_up_proj, down_proj}``.
- FP8 (``quant_method: "fp8"``, ``weight_block_size: [128, 128]``): per-expert 2-D
  ``float8_e4m3fn`` weights + ``float32`` ``weight_scale_inv`` for ``gate_proj``, ``up_proj``,
  ``down_proj``; decoded as ``w_fp8.float() * scale_inv[r // 128, c // 128]``.

Per-Layer N-gram Embedding (PLE) shards:
- 128 shards ``layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`` (BF16 in BF16
  checkpoint; ``float8_e4m3fn`` + scalar ``weight_scale`` in FP8 checkpoint).
"""

from __future__ import annotations

import enum
import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import torch

__all__ = [
    "ExpertCodec",
    "FP8_BLOCK",
    "SKIPPED_PREFIXES",
    "decode_fp8_block128",
    "quantize_fp8_block128",
    "strip_wrapper_prefix",
    "parse_fp8_expert",
    "join_fp8_expert",
    "parse_ple_shard",
    "checkpoint_targets",
]

FP8_BLOCK = 128
SKIPPED_PREFIXES = ("model.visual.", "mtp.")


class ExpertCodec(str, enum.Enum):
    """How a run holds Qwen4's routed experts."""

    RELEASED = "released"  # native Block-128x128 FP8 bytes, decoded on demand / fused in GEMM
    NF4 = "nf4"  # NF4 double-quantized slabs (default for BF16 checkpoints, opt-in for FP8)


_WRAPPER = "model.language_model."
_FP8_EXPERT_RE = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)
_PLE_SHARD_RE = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\."
    r"shard_(\d+)\.weight$"
)
_PLE_SCALE_RE = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\."
    r"weight_scale$"
)


def strip_wrapper_prefix(name: str) -> str:
    """Map ``model.language_model.X`` -> ``model.X``; leave ``model.X`` and ``lm_head.X`` as-is."""
    if name.startswith(_WRAPPER):
        return "model." + name[len(_WRAPPER) :]
    return name


def parse_fp8_expert(name: str) -> Optional[Tuple[int, int, str, str]]:
    """Return ``(layer_idx, expert_idx, proj, kind)`` for an FP8 expert tensor, else None."""
    m = _FP8_EXPERT_RE.match(name)
    if not m:
        return None
    return int(m[1]), int(m[2]), m[3], m[4]


def parse_ple_shard(name: str) -> Optional[Tuple[int, int]]:
    """Return ``(layer_idx, shard_idx)`` for a PLE n-gram embedding shard, else None."""
    m = _PLE_SHARD_RE.match(name)
    if not m:
        return None
    return int(m[1]), int(m[2])


def parse_ple_scale(name: str) -> Optional[int]:
    """Return ``layer_idx`` for an FP8 PLE scalar ``weight_scale`` tensor, else None."""
    m = _PLE_SCALE_RE.match(name)
    if not m:
        return None
    return int(m[1])


def quantize_fp8_block128(
    weight: torch.Tensor,
    block: int = FP8_BLOCK,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``[rows, cols]`` weight to Block-128x128 FP8 + float32 scale_inv."""
    rows, cols = weight.shape
    if rows % block != 0 or cols % block != 0:
        raise ValueError(f"weight shape {tuple(weight.shape)} not divisible by {block}")
    rb, cb = rows // block, cols // block
    blocks = weight.float().reshape(rb, block, cb, block)
    amax = blocks.abs().amax(dim=(1, 3)).clamp_min(1e-6)
    scale_inv = (amax / 448.0).to(torch.float32)
    q = (blocks / scale_inv[:, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(rows, cols).contiguous(), scale_inv.contiguous()


def decode_fp8_block128(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
    block: int = FP8_BLOCK,
) -> torch.Tensor:
    """Decode Block-128x128 FP8 ``[..., rows, cols]`` + ``[..., r//128, c//128]`` to ``dtype``.

    Exact fp32 product, rounded once to ``dtype``. Matches Hugging Face FineGrainedFP8.
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"FP8 weight must be float8_e4m3fn, got {weight.dtype}")
    *lead, rows, cols = weight.shape
    if rows % block != 0 or cols % block != 0:
        raise ValueError(
            f"FP8 block-{block} requires dims divisible by {block}, got {(rows, cols)}"
        )
    rb, cb = rows // block, cols // block
    if tuple(scale_inv.shape) != (*lead, rb, cb):
        raise ValueError(
            f"scale_inv shape {tuple(scale_inv.shape)} does not match {(*lead, rb, cb)}"
        )
    w = weight.float().reshape(*lead, rb, block, cb, block)
    s = scale_inv.float().reshape(*lead, rb, 1, cb, 1)
    return (w * s).reshape(*lead, rows, cols).to(dtype)


def join_fp8_expert(
    parts: Mapping[str, torch.Tensor], target: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One FP8 expert target from its checkpoint tensors by name: ``(weight, scale_inv)`` with
    gate then up rows for ``...gate_up_proj`` (down alone for ``...down_proj``)."""
    by_role = {parse_fp8_expert(name)[2:]: t for name, t in parts.items()}
    projs = ("gate_proj", "up_proj") if target.endswith("gate_up_proj") else ("down_proj",)
    weight = torch.cat([by_role[(p, "weight")] for p in projs]).contiguous()
    scale_inv = torch.cat([by_role[(p, "weight_scale_inv")] for p in projs]).float().contiguous()
    return weight, scale_inv


def checkpoint_targets(names: Iterable[str]) -> Dict[str, List[str]]:
    """Map each decoder target parameter name to its source checkpoint tensor name(s).

    Skips vision and MTP tensors, and excludes PLE shard tensors (handled by ``PleStore``).
    FP8 per-expert tensors are grouped under ``model.layers.{L}.mlp.experts.{E}.*``.
    """
    targets: Dict[str, List[str]] = {}
    for name in names:
        if name.startswith(SKIPPED_PREFIXES):
            continue
        if parse_ple_shard(name) is not None or parse_ple_scale(name) is not None:
            continue
        fp8 = parse_fp8_expert(name)
        if fp8 is not None:
            layer, expert, proj, _ = fp8
            key = "gate_up_proj" if proj in ("gate_proj", "up_proj") else "down_proj"
            target = f"model.layers.{layer}.mlp.experts.{expert}.{key}"
            targets.setdefault(target, []).append(name)
            continue
        target = strip_wrapper_prefix(name)
        targets.setdefault(target, []).append(name)
    return targets
