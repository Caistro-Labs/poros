"""Released expert store for Qwen4-35B-A3B-FP8: native Block-128x128 FP8 slabs.

Mirrors ``poros.moe.inkling2.released``:
- One flat uint8 slab per ``(layer, expert)``, holding ``gate_up_proj`` then ``down_proj``.
- Each FP8 tensor ``[rows, cols]`` stores ``float8_e4m3fn`` bytes ``[rows, cols]`` followed by
  ``float32`` ``scale_inv`` bytes ``[rows // 128, cols // 128]``.
- On CUDA, decodes in one Triton pass (``released_kernels.decode_into``) where the card probe
  matches ``codec.decode_fp8_block128`` bit for bit, or directly inside fused dequant-in-GEMM.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping, Sequence

import torch

from poros.moe.contracts import ExpertKey, ExpertLayout
from poros.moe.qwen4 import codec
from poros.moe.store import MoeExpertStore, SinkFactory
from poros.sss.format import RamSink
from poros.sss.source import SlabSource

__all__ = [
    "FORMATS",
    "ReleasedSlabArena",
    "ReleasedExpertStore",
    "tensor_nbytes",
    "pack",
    "decode",
    "decoder",
]

logger = logging.getLogger(__name__)

FORMATS = ("fp8_block128",)
DECODER_ENV = "POROS_RELEASED_DECODER"
_VERDICTS: dict = {}


def _parts(fmt: str, shape: Sequence[int]) -> list[tuple[str, torch.dtype, tuple[int, ...]]]:
    if fmt != "fp8_block128":
        raise ValueError(f"unknown Qwen4 released expert format {fmt!r}")
    rows, cols = int(shape[0]), int(shape[1])
    b = codec.FP8_BLOCK
    if rows % b != 0 or cols % b != 0:
        raise ValueError(f"fp8_block128 requires dims divisible by {b}, got {(rows, cols)}")
    return [
        ("weight", torch.float8_e4m3fn, (rows, cols)),
        ("scale_inv", torch.float32, (rows // b, cols // b)),
    ]


def tensor_nbytes(fmt: str, shape: Sequence[int]) -> int:
    return sum(
        math.prod(s) * torch.empty((), dtype=d).element_size() for _, d, s in _parts(fmt, shape)
    )


def pack(fmt: str, shape: Sequence[int], parts: Mapping[str, torch.Tensor]) -> torch.Tensor:
    blobs = []
    for name, dtype, part_shape in _parts(fmt, shape):
        t = parts[name]
        if t.dtype != dtype or tuple(t.shape) != part_shape:
            raise ValueError(
                f"{fmt} {name}: expected {dtype} {part_shape}, got {t.dtype} {tuple(t.shape)}"
            )
        blobs.append(t.contiguous().reshape(-1).view(torch.uint8))
    return torch.cat(blobs)


def decode(fmt: str, shape: Sequence[int], blobs: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    n = blobs.shape[0]
    views, start = {}, 0
    for name, part_dtype, part_shape in _parts(fmt, shape):
        size = math.prod(part_shape) * torch.empty((), dtype=part_dtype).element_size()
        raw = blobs[:, start : start + size].contiguous()
        views[name] = raw.view(part_dtype).reshape(n, *part_shape)
        start += size
    return codec.decode_fp8_block128(views["weight"], views["scale_inv"], dtype=dtype)


def _layout(
    formats: Sequence[str], tensor_names: Sequence[str], shapes: Mapping[str, tuple[int, ...]]
):
    offsets: list[dict[str, tuple[int, int]]] = []
    sizes: list[int] = []
    for fmt in formats:
        start, layer = 0, {}
        for name in tensor_names:
            size = tensor_nbytes(fmt, shapes[name])
            layer[name] = (start, start + size)
            start += size
        offsets.append(layer)
        sizes.append(start)
    return offsets, sizes


class ReleasedSlabArena:
    """Writes Qwen4 Block-128x128 FP8 slabs without re-quantizing."""

    def __init__(
        self,
        layout: ExpertLayout,
        tensor_shapes: Mapping[str, Sequence[int]],
        formats: Sequence[str],
        *,
        sink: SinkFactory | None = None,
    ) -> None:
        if len(formats) != layout.num_layers or any(f not in FORMATS for f in formats):
            raise ValueError(f"one released format per MoE layer, of {FORMATS}: {formats}")
        self._layout = layout
        self._formats = tuple(formats)
        self._shapes = {n: tuple(int(d) for d in tensor_shapes[n]) for n in layout.tensor_names}
        self._offsets, self._sizes = _layout(self._formats, layout.tensor_names, self._shapes)
        keys = [
            (layer, e)
            for layer in range(layout.num_layers)
            for e in range(layout.experts_per_layer)
        ]
        self._unwritten = {(k, n) for k in keys for n in layout.tensor_names}
        slabs = [(k, self._sizes[k[0]]) for k in keys]
        self._sink = sink(slabs) if sink is not None else RamSink(slabs)

    def write_parts(
        self, key: ExpertKey, tensor_name: str, parts: Mapping[str, torch.Tensor]
    ) -> None:
        layer = key[0]
        blob = pack(self._formats[layer], self._shapes[tensor_name], parts)
        start, end = self._offsets[layer][tensor_name]
        assert blob.numel() == end - start
        self._sink.write(key, start, blob)
        self._unwritten.discard((key, tensor_name))

    def build(self, compute_dtype: torch.dtype) -> "ReleasedExpertStore":
        if self._unwritten:
            key, name = min(self._unwritten)
            raise ValueError(
                f"{len(self._unwritten)} expert tensor(s) never written, e.g. {name} of {key}"
            )
        return ReleasedExpertStore(
            self._sink.finish(), self._layout, self._shapes, self._formats, compute_dtype
        )

    def abort(self) -> None:
        abort = getattr(self._sink, "abort", None)
        if abort is not None:
            abort()


class ReleasedExpertStore(MoeExpertStore):
    """``MoeExpertStore`` over Qwen4 Block-128x128 FP8 slabs."""

    def __init__(
        self,
        source: SlabSource | dict,
        layout: ExpertLayout,
        tensor_shapes: Mapping[str, tuple[int, ...]],
        formats: Sequence[str],
        compute_dtype: torch.dtype,
    ) -> None:
        offsets, sizes = _layout(formats, layout.tensor_names, tensor_shapes)
        super().__init__(source, layout, dict(tensor_shapes), offsets[0], max(sizes), compute_dtype)
        self.formats = tuple(formats)
        self._listeners: list = []
        self._layer_offsets = offsets
        self._layer_sizes = sizes

    @classmethod
    def over_released(
        cls,
        source: SlabSource,
        layout: ExpertLayout,
        tensor_shapes: Mapping[str, Sequence[int]],
        formats: Sequence[str],
        compute_dtype: torch.dtype,
    ) -> "ReleasedExpertStore":
        shapes = {n: tuple(int(d) for d in tensor_shapes[n]) for n in layout.tensor_names}
        _, sizes = _layout(formats, layout.tensor_names, shapes)
        have = set(source.keys())
        for layer in range(layout.num_layers):
            for e in range(layout.experts_per_layer):
                if (layer, e) not in have or source.nbytes((layer, e)) != sizes[layer]:
                    raise ValueError(
                        f"source does not hold expert slab {(layer, e)} of {sizes[layer]} bytes"
                    )
        return cls(source, layout, shapes, formats, compute_dtype)

    @property
    def max_layer_nbytes(self) -> int:
        return self._layout.experts_per_layer * max(self._layer_sizes)

    def slice_nbytes(self, key: ExpertKey) -> int:
        self._check(key)
        return self._layer_sizes[key[0]]

    def load_slice(self, key: ExpertKey, dst: torch.Tensor) -> None:
        self._check(key)
        if dst.dtype != torch.uint8 or dst.numel() != self._layer_sizes[key[0]]:
            raise ValueError(f"dst for {key} must be uint8[{self._layer_sizes[key[0]]}]")
        self._source.read_into(key, dst)

    def dequantize_experts(
        self, keys: Sequence[ExpertKey], tensor_name: str, slabs: torch.Tensor
    ) -> torch.Tensor:
        for key in keys:
            self._check(key)
        layers = {k[0] for k in keys}
        if len(layers) != 1:
            raise ValueError(f"released slabs decode one layer at a time, got {layers}")
        (layer,) = layers
        size = self._layer_sizes[layer]
        if slabs.dtype != torch.uint8 or slabs.shape != (len(keys), size):
            raise ValueError(f"slabs must be uint8[{len(keys)}, {size}]")
        start, end = self._layer_offsets[layer][tensor_name]
        return decode(
            self.formats[layer],
            self._tensor_shapes[tensor_name],
            slabs[:, start:end],
            self._compute_dtype,
        )

    def dequantize_resident(
        self, keys: Sequence[ExpertKey], tensor_name: str, slabs: Sequence[torch.Tensor]
    ) -> torch.Tensor | None:
        if not slabs or not slabs[0].is_cuda or tensor_name not in self._tensor_shapes:
            return None
        for key in keys:
            self._check(key)
        layers = {k[0] for k in keys}
        if len(layers) != 1:
            raise ValueError(f"released slabs decode one layer at a time, got {layers}")
        (layer,) = layers
        fmt, shape = self.formats[layer], self._tensor_shapes[tensor_name]
        if decoder(slabs[0].device, self._compute_dtype)["path"] != "kernel":
            return None
        from poros.moe.kernels import slab_pointers
        from poros.moe.qwen4 import released_kernels

        if not released_kernels.supports(fmt, shape):
            return None
        start, _ = self._layer_offsets[layer][tensor_name]
        try:
            out = torch.empty(
                (len(keys), *shape), dtype=self._compute_dtype, device=slabs[0].device
            )
            return released_kernels.decode_into(out, slab_pointers(slabs), start, fmt, shape)
        except Exception as exc:  # noqa: BLE001
            verdict = {
                "path": "torch",
                "why": f"FP8 Triton decoder raised {type(exc).__name__}: {exc}",
            }
            _VERDICTS[(str(slabs[0].device), self._compute_dtype)] = verdict
            for listener in self._listeners:
                listener(verdict)
            return None

    def decoder(self, device: torch.device | str) -> dict:
        return decoder(device, self._compute_dtype)

    def on_decoder_switch(self, listener) -> None:
        self._listeners.append(listener)


def _probe(device: torch.device, dtype: torch.dtype) -> dict:
    try:
        from poros.moe.kernels import slab_pointers
        from poros.moe.qwen4 import released_kernels
    except ImportError as exc:
        return {"path": "torch", "why": f"Triton unavailable: {exc}"}
    try:
        shape = (128, 256)
        w = torch.arange(128 * 256, device=device, dtype=torch.int32).remainder(240).to(torch.uint8)
        w = w.view(torch.float8_e4m3fn).reshape(shape)
        s = torch.tensor([[0.0005, 0.00125]], dtype=torch.float32, device=device)
        blob = pack("fp8_block128", shape, {"weight": w, "scale_inv": s})
        ref = decode("fp8_block128", shape, blob.unsqueeze(0), dtype)
        out = torch.empty((1, *shape), dtype=dtype, device=device)
        released_kernels.decode_into(out, slab_pointers([blob]), 0, "fp8_block128", shape)
        if not torch.equal(out.view(torch.uint8), ref.view(torch.uint8)):
            return {"path": "torch", "why": "FP8 Triton decoder bits differed from torch reference"}
        return {"path": "kernel", "why": "fp8_block128 Triton decoder matched torch bit for bit"}
    except Exception as exc:  # noqa: BLE001
        return {"path": "torch", "why": f"FP8 Triton probe raised {type(exc).__name__}: {exc}"}


def decoder(device: torch.device | str, dtype: torch.dtype) -> dict:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return {"path": "torch", "why": f"torch decoder on {dev.type}"}
    if os.environ.get(DECODER_ENV, "").strip().lower() == "torch":
        return {"path": "torch", "why": f"{DECODER_ENV}=torch"}
    key = (str(dev), dtype)
    verdict = _VERDICTS.get(key)
    if verdict is None:
        verdict = _VERDICTS[key] = _probe(dev, dtype)
        if verdict["path"] != "kernel":
            logger.warning("Qwen4 FP8 experts decode with torch on %s: %s", dev, verdict["why"])
    return dict(verdict)
