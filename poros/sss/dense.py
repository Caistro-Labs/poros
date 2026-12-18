"""A dense model's frozen layers on an SSD (``store: ssd`` on CUDA): one slab per decoder layer.

The block loop reads a layer's slab into one device buffer and points the layer's frozen
parameters at views of it; the RAM store copies each parameter from its own host copy. The bytes
are the same, so a run trains bit for bit the same on either store. Host RAM then holds the read
ring (``sss_ram``) instead of the frozen layers.

Under ``store_path``: ``<model>.dense.sss`` and its ``.idx`` (the layers' 4-bit weights, every
tensor 512-byte aligned in its slab, as the GPU allocator aligns it), and ``<model>.dense.sss.qs``
(their quantization states, bitsandbytes' own safetensors form, a few percent of the weights;
they stay on the GPU, as on the RAM store). The states are written first and the index last,
which records their checksum, so an index found means both files are complete. The store is
reused while its reuse key matches (checkpoint, layout, versions) and rebuilt otherwise.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from poros.sss.format import ALIGNMENT, HEADER_NBYTES, SssFile, SssFormatError, SssWriter
from poros.sss.source import SlabKey

logger = logging.getLogger(__name__)

__all__ = ["DenseStore", "Entry", "dense_file_path"]

ALIGN = 512  # a tensor's offset in its slab: what the CUDA caching allocator gives a tensor
_KIND = "poros.dense.layers"

# One frozen tensor of a layer: (its name, dtype, shape)
Entry = tuple[str, torch.dtype, tuple[int, ...]]


def dense_file_path(store_path: str | os.PathLike, model_name_or_path: str) -> Path:
    """A dense model's ``.sss`` under ``store_path`` (a directory, or the file itself)."""
    path = Path(store_path)
    if path.suffix == ".sss":
        return path
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model_name_or_path.strip("/")).strip("-")
    return path / f"{slug or 'model'}.dense.sss"


def _nbytes(dtype: torch.dtype, shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * torch.empty((), dtype=dtype).element_size()


def _up(n: int, to: int) -> int:
    return -(-n // to) * to


@dataclass(frozen=True)
class _View:
    key: SlabKey
    offset: int
    nbytes: int
    dtype: torch.dtype
    shape: tuple[int, ...]

    def of(self, slab: torch.Tensor) -> torch.Tensor:
        return slab[self.offset : self.offset + self.nbytes].view(self.dtype).view(self.shape)


def _layout(layers: Sequence[Sequence[Entry]]) -> tuple[list[tuple[SlabKey, int]], dict]:
    """Slab sizes and every tensor's place: layer i is slab (i, 0)."""
    slabs, views = [], {}
    for i, entries in enumerate(layers):
        off = 0
        for name, dtype, shape in entries:
            off = _up(off, ALIGN)
            n = _nbytes(dtype, shape)
            views[name] = _View((i, 0), off, n, dtype, tuple(int(d) for d in shape))
            off += n
        if off:
            slabs.append(((i, 0), off))
    return slabs, views


def _file_hash(path: Path) -> str:
    h = hashlib.blake2b(digest_size=8)
    with open(path, "rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


class DenseStore:
    """The SSD store of one dense model: its file, and once open, its source and where each frozen
    parameter sits in it (by the parameter itself: names change when adapters wrap a layer).

    ``prepare(meta, layers)`` reuses the file or starts its build; a build ``write``s every tensor
    and ``commit``s; ``open`` starts the reader (``SsdSource`` with ``ssd_options``); ``bind``
    ties a parameter to its tensor; ``read`` fills one layer's slab on a device.
    ``build_path``: the store_path a run folder recorded is only read; with no store to reuse
    there, the store is built here instead (``poros.stores.recorded_store``)."""

    def __init__(self, path: str | os.PathLike, *, ssd_options: Mapping[str, Any] | None = None,
                 build_path: str | os.PathLike | None = None, source_factory: Any = None) -> None:
        self.path = Path(path)
        self.build_path = None if build_path is None else Path(build_path)
        self.ssd_options = dict(ssd_options or {})
        self.source: Any = None
        self.reused = False
        self._factory = source_factory
        self._views: dict[str, _View] = {}
        self._bound: dict[int, _View] = {}
        self._writer: SssWriter | None = None
        self._meta: dict = {}

    @property
    def quant_path(self) -> Path:
        return Path(str(self.path) + ".qs")

    # -- reuse or build -------------------------------------------------------------------

    def _matches(self, meta: dict) -> bool:
        try:
            with SssFile.open(self.path) as f:
                stored = dict(f.meta)
        except (SssFormatError, OSError):
            return False
        want = stored.pop("quant_state", None)
        if stored != json.loads(json.dumps(meta)):
            return False
        if want is None:
            return True
        try:
            return _file_hash(self.quant_path) == want
        except OSError:
            return False

    def prepare(self, meta: Mapping[str, Any], layers: Sequence[Sequence[Entry]]) -> bool:
        """Reuse the store if one for exactly ``meta`` and ``layers`` is there (True), else
        start writing one (False). The layout is part of the reuse key."""
        slabs, self._views = _layout(layers)
        self._meta = {**dict(meta), "kind": _KIND, "layout": [
            [[n, str(d).removeprefix("torch."), list(s)] for n, d, s in entries]
            for entries in layers]}
        if self._matches(self._meta):
            self.reused = True
            return True
        if self.build_path is not None:
            from poros.stores import moved_store_note

            logger.warning(moved_store_note(self.path.parent, self.build_path))
            self.path = self.build_path / self.path.name
            if self._matches(self._meta):
                self.reused = True
                return True
        # the slabs, and the quantization states' .qs (a 64th of a byte a weight)
        need = HEADER_NBYTES + sum(_up(n, ALIGNMENT) + -(-n // 32) for _, n in slabs)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.path.parent).free
        if free < need:
            from poros.core.errors import PorosDiskError

            raise PorosDiskError(
                f"store_path {self.path.parent} has {free / 2**30:.1f} GiB free; the dense "
                f"store needs {need / 2**30:.1f} GiB",
                remediation="Free some space there, or name another store_path.")
        views = {}
        for name, v in self._views.items():
            views.setdefault(v.key, []).append({
                "name": name, "offset": v.offset, "nbytes": v.nbytes,
                "dtype": str(v.dtype).removeprefix("torch."), "shape": list(v.shape)})
        self._writer = SssWriter(self.path, slabs, meta=self._meta,
                                 kinds={k: "layer" for k, _ in slabs}, views=views)
        return False

    def write(self, name: str, tensor: torch.Tensor) -> None:
        """One tensor of the build, as declared (its dtype and shape), from host memory."""
        v = self._views[name]
        if tensor.dtype != v.dtype or tuple(tensor.shape) != v.shape:
            raise ValueError(f"{name}: {tensor.dtype} {tuple(tensor.shape)} is not the declared "
                             f"{v.dtype} {v.shape}")
        flat = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
        assert self._writer is not None
        self._writer.write(v.key, v.offset, flat)

    def commit(self, quant_states: Mapping[str, Mapping[str, torch.Tensor]] | None = None) -> None:
        """Seal the build: the quantization states first, then the data and the index."""
        assert self._writer is not None
        writer, self._writer = self._writer, None
        try:
            # the padding between tensors is never written: write it as zeros
            for key, size in _pads(self._views):
                writer.write(key[0], key[1], torch.zeros(size, dtype=torch.uint8))
            if quant_states:
                from safetensors.torch import save_file

                tmp = Path(str(self.quant_path) + ".tmp")
                flat = {f"{name}|{k}": t.detach().to("cpu").contiguous()
                        for name, qs in quant_states.items() for k, t in qs.items()}
                save_file(flat, str(tmp))
                with open(tmp, "rb") as f:
                    os.fsync(f.fileno())
                os.replace(tmp, self.quant_path)
                writer._meta["quant_state"] = _file_hash(self.quant_path)
            writer.finish().close()
        except BaseException:
            writer.abort()
            Path(str(self.quant_path) + ".tmp").unlink(missing_ok=True)
            raise

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.abort()
            self._writer = None

    def quant_states(self) -> dict[str, dict[str, torch.Tensor]]:
        """A reused store's quantization states by tensor name (host tensors)."""
        from safetensors.torch import load_file

        out: dict[str, dict[str, torch.Tensor]] = {}
        if not self.quant_path.exists():
            return out
        for key, t in load_file(str(self.quant_path)).items():
            name, _, part = key.partition("|")
            out.setdefault(name, {})[part] = t
        return out

    # -- reading --------------------------------------------------------------------------

    def open(self) -> None:
        """Start the reader over the committed file."""
        if self._factory is not None:
            self.source = self._factory(self.path)
            return
        from poros.sss.ssd import SsdSource

        self.source = SsdSource(self.path, **self.ssd_options)

    def names(self) -> list[str]:
        return list(self._views)

    def bind(self, name: str, param: torch.Tensor) -> None:
        """``param`` (its object) is the stored tensor ``name``."""
        self._bound[id(param)] = self._views[name]

    def bound(self) -> set[int]:
        return set(self._bound)

    def view(self, param: torch.Tensor) -> _View | None:
        return self._bound.get(id(param))

    def prefetch(self, keys: Sequence[SlabKey]) -> None:
        """Start reading ``keys`` now, in this order (the reader's best effort; no wait)."""
        if hasattr(self.source, "prefetch"):
            self.source.prefetch(keys)

    def read(self, key: SlabKey, device: torch.device) -> torch.Tensor:
        """Layer ``key``'s slab in a new buffer on ``device``, on the current stream."""
        buf = torch.empty(self.source.nbytes(key), dtype=torch.uint8, device=device)
        self.source.read_into(key, buf)
        return buf

    def close(self) -> None:
        if self.source is not None and hasattr(self.source, "close"):
            self.source.close()


def _pads(views: Mapping[str, _View]) -> list[tuple[tuple[SlabKey, int], int]]:
    """The gaps between a slab's tensors: (slab key, offset), size."""
    ends: dict[SlabKey, list[tuple[int, int]]] = {}
    for v in views.values():
        ends.setdefault(v.key, []).append((v.offset, v.offset + v.nbytes))
    out = []
    for key, spans in ends.items():
        pos = 0
        for start, end in sorted(spans):
            if start > pos:
                out.append(((key, pos), start - pos))
            pos = end
    return out
