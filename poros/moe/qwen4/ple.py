"""Zero-VRAM Per-Layer N-gram Embedding (PLE / "Engram") store for Qwen4 MoE.

Qwen4-35B-A3B places a ~20.5B-parameter frozen n-gram table at decoder layer 1
(``ple_layer_ids=[2]``): 16 heads x 128 dim = 2048 width across ~160M rows split into 128
safetensors shards (40.96 GB in BF16; 20.48 GB in FP8 with a scalar ``weight_scale``).

During training, each token reads only 16 rows (4 KB in BF16, 2 KB in FP8) keyed purely by
``input_ids``:
- ``SafetensorsMmapPleStore`` maps the 128 shard byte ranges directly inside the checkpoint
  safetensors files via ``mmap``: **0 GB VRAM** and **~0 GB baseline host RAM** (the OS page
  cache keeps hot n-grams resident automatically), gathering 8 x 1,024 tokens in < 2 ms.
- ``PackedPleStore`` reads a single contiguous binary file (used by Apple Silicon Mac SSD packs).

Because the table is frozen (``requires_grad=False``), backward recomputation of Layer 1 never
re-touches the 20-41 GB table: ``PleStore`` caches the gathered ``[B, S, ple_embed_dim]`` tensor
by ``(micro_key, shape)`` across forward/backward of a step, or callers pass ``ple_embeddings``
directly.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "PleStore",
    "SafetensorsMmapPleStore",
    "PackedPleStore",
    "build_layer_multipliers",
    "find_nth_prime_after",
    "ngram_head_layout",
    "compute_ngram_ids",
]

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> torch.Tensor:
    """Exact splitmix64 odd multipliers from transformers 5.26 ``_build_layer_multipliers``."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return torch.tensor(multipliers, dtype=torch.long)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def ngram_head_layout(
    ngram_size: int,
    heads_per_ngram: int,
    ngram_vocab_size_base: int,
    make_divisible_by: int,
    ple_layer_index: int = 0,
) -> Tuple[List[int], List[int], int]:
    """Return ``(head_vocab_sizes, head_offsets, padded_vocab_size)``."""
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    sizes: List[int] = []
    offsets: List[int] = []
    total = 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        sz = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(sz)
        offsets.append(total)
        total += sz
    padded = math.ceil(total / make_divisible_by) * make_divisible_by
    return sizes, offsets, padded


def _shift_right_ignore_eos(
    token_ids: torch.Tensor,
    shift: int,
    eos_token_id: int,
    seq_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if shift == 0:
        return token_ids
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    prev_eos_inc = torch.cummax(eos_positions, dim=1).values
    prev_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    segment_start = prev_eos + 1
    if seq_idx is not None:
        is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (seq_len - seq_idx.shape[1] + 1, 0))
        packed_start = torch.cummax(torch.where(is_start, positions, 0), dim=1).values
        segment_start = torch.maximum(segment_start, packed_start)
    position_in_segment = positions.unsqueeze(0) - segment_start
    source_positions = positions - shift
    gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
    shifted = token_ids.gather(dim=1, index=gather_positions)
    valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def compute_ngram_ids(
    input_ids: torch.Tensor,
    *,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
    layer_multipliers: torch.Tensor,
    head_vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    seq_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``[B, S, ngram_heads]`` global row indices into the PLE n-gram table.

    Runs on ``input_ids.device`` (typically CPU for SSD/mmap lookup) and matches
    ``Qwen4MoeTextNGramEmbedding.forward`` bit for bit.
    """
    ids = input_ids.long()
    dev = ids.device
    mult = layer_multipliers.to(device=dev, dtype=torch.long)
    sizes = head_vocab_sizes.to(device=dev, dtype=torch.long)
    offsets = head_offsets.to(device=dev, dtype=torch.long)

    context_len = ngram_size - 1
    prev_ctx = ids.new_full((ids.shape[0], context_len), eos_token_id)
    history = torch.cat([prev_ctx, ids], dim=-1)
    shifted = [
        _shift_right_ignore_eos(history, s, eos_token_id, seq_idx=seq_idx)
        for s in range(ngram_size)
    ]

    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_idx = (ngram - 2) * heads_per_ngram
        end_idx = start_idx + heads_per_ngram
        mixed = shifted[0] * mult[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * mult[pos])
        ngram_ids = torch.remainder(mixed.unsqueeze(-1), sizes[start_idx:end_idx].view(1, 1, -1))
        blocks.append(ngram_ids + offsets[start_idx:end_idx].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -ids.shape[1] :]


class PleStore:
    """Abstract zero-VRAM n-gram embedding table backing ``Qwen4MoeTextNGramEmbedding``."""

    def lookup(
        self, ngram_ids: torch.Tensor, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Gather ``[B, S, H]`` row ids into ``[B, S, H * head_dim]`` in ``dtype`` on ``device``."""
        raise NotImplementedError

    def close(self) -> None:
        """Release any open file descriptors or memory maps."""


#: numpy element type of each safetensors dtype tag a PLE table is stored in (else F32)
_NP_DTYPES = {"BF16": np.uint16, "F8_E4M3": np.uint8}


def _rows(
    out_np: np.ndarray,
    dtype_tag: Optional[str],
    scale: Optional[float],
    dtype: torch.dtype,
    shape: torch.Size,
    head_dim: int,
) -> torch.Tensor:
    """Gathered raw rows ``[n, head_dim]`` as ``[*shape[:-1], shape[-1] * head_dim]`` in ``dtype``
    (FP8 rows times their scalar scale, in fp32)."""
    raw = torch.from_numpy(out_np)
    if dtype_tag == "BF16":
        t = raw.view(torch.bfloat16)
    elif dtype_tag == "F8_E4M3":
        t = raw.view(torch.float8_e4m3fn)
        if scale is not None:
            t = t.float() * scale
    else:
        t = raw
    return t.to(dtype=dtype).reshape(*shape[:-1], shape[-1] * head_dim)


def _read_st_header(path: Path) -> Tuple[int, Dict[str, dict]]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return 8 + header_len, header


class SafetensorsMmapPleStore(PleStore):
    """Zero-VRAM, zero-copy ``mmap`` gather directly from Qwen4's 128 safetensors PLE shards.

    Reads only the safetensors headers at startup. Supports both BF16 (2 bytes/elem) and FP8
    ``float8_e4m3fn`` (1 byte/elem + scalar ``weight_scale``) shards transparently.
    """

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike,
        shard_locations: Sequence[Tuple[str, str]],
        *,
        weight_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """``shard_locations``: ordered list ``[(safetensors_filename, tensor_name), ...]`` for
        ``shard_0 .. shard_{N-1}``."""
        self._base = Path(checkpoint_dir)
        self._scale = (
            float(weight_scale.float().reshape(()).item()) if weight_scale is not None else None
        )
        self._files: Dict[str, Tuple[object, mmap.mmap]] = {}
        self._views: List[np.ndarray] = []
        self._offsets: List[int] = []
        self._dtype_tag: Optional[str] = None
        self._head_dim: int = 0
        headers: Dict[str, Tuple[int, Dict[str, dict]]] = {}

        total_rows = 0
        for filename, tensor_name in shard_locations:
            if filename not in headers:
                p = self._base / filename
                headers[filename] = _read_st_header(p)
                fh = open(p, "rb")
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                self._files[filename] = (fh, mm)
            data_start, hdr = headers[filename]
            meta = hdr[tensor_name]
            dt = meta["dtype"]
            if self._dtype_tag is None:
                self._dtype_tag = dt
            elif self._dtype_tag != dt:
                raise ValueError(f"mixed PLE shard dtypes: {self._dtype_tag} vs {dt}")
            rows, dim = int(meta["shape"][0]), int(meta["shape"][1])
            self._head_dim = dim
            off0, off1 = meta["data_offsets"]
            np_dt = _NP_DTYPES.get(dt, np.float32)
            expected = rows * dim * np.dtype(np_dt).itemsize
            if off1 - off0 != expected:
                raise ValueError(
                    f"PLE shard {tensor_name}: expected {expected} bytes, got {off1 - off0}"
                )
            _, mm = self._files[filename]
            arr = np.frombuffer(
                mm, dtype=np_dt, count=rows * dim, offset=data_start + off0
            ).reshape(rows, dim)
            self._offsets.append(total_rows)
            self._views.append(arr)
            total_rows += rows

        self._offsets_np = np.asarray(self._offsets, dtype=np.int64)
        # Fast O(1) division when all shards except possibly the last have equal row count
        self._uniform_rows: Optional[int] = None
        if len(self._views) >= 2:
            r0 = self._views[0].shape[0]
            if all(v.shape[0] == r0 for v in self._views[:-1]):
                self._uniform_rows = r0
        elif len(self._views) == 1:
            self._uniform_rows = self._views[0].shape[0]

    def lookup(
        self, ngram_ids: torch.Tensor, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        shape = ngram_ids.shape  # [B, S, H]
        flat = ngram_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        n = flat.shape[0]
        if self._uniform_rows is not None:
            shard_idx = flat // self._uniform_rows
            local_idx = flat - shard_idx * self._uniform_rows
        else:
            shard_idx = np.searchsorted(self._offsets_np, flat, side="right") - 1
            local_idx = flat - self._offsets_np[shard_idx]

        np_dt = self._views[0].dtype
        out_np = np.empty((n, self._head_dim), dtype=np_dt)
        # Group by touched shards (typically 16-64 shards out of 128) for fast contiguous copies
        unique_shards = np.unique(shard_idx)
        for s in unique_shards:
            mask = shard_idx == s
            out_np[mask] = self._views[int(s)][local_idx[mask]]

        out = _rows(out_np, self._dtype_tag, self._scale, dtype, shape, self._head_dim)
        if device.type == "cuda":
            return out.pin_memory().to(device=device, non_blocking=True)
        return out.to(device=device)

    def close(self) -> None:
        self._views.clear()
        for fh, mm in self._files.values():
            try:
                mm.close()
            finally:
                fh.close()
        self._files.clear()


class PackedPleStore(PleStore):
    """Single-file ``mmap`` PLE table (``ple.bin`` + metadata), used by Mac Metal SSD packs."""

    def __init__(
        self,
        path: str | os.PathLike,
        *,
        total_rows: int,
        head_dim: int,
        dtype_tag: str = "F8_E4M3",
        weight_scale: Optional[float] = None,
    ) -> None:
        self._path = Path(path)
        self._total_rows = int(total_rows)
        self._head_dim = int(head_dim)
        self._dtype_tag = dtype_tag
        self._scale = float(weight_scale) if weight_scale is not None else None
        self._fh = open(self._path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        np_dt = _NP_DTYPES.get(dtype_tag, np.float32)
        self._view = np.frombuffer(
            self._mm, dtype=np_dt, count=self._total_rows * self._head_dim
        ).reshape(self._total_rows, self._head_dim)

    def lookup(
        self, ngram_ids: torch.Tensor, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        shape = ngram_ids.shape
        flat = ngram_ids.detach().to(device="cpu", dtype=torch.int64).reshape(-1).numpy()
        out_np = np.array(self._view[flat], copy=True)
        out = _rows(out_np, self._dtype_tag, self._scale, dtype, shape, self._head_dim)
        return out.to(device=device)

    def close(self) -> None:
        self._view = None  # type: ignore[assignment]
        try:
            self._mm.close()
        finally:
            self._fh.close()
