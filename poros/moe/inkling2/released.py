"""The released expert store: Inkling 2 Mini's experts kept in their released NVFP4 / MXFP8 bytes.

``ExpertCodec.RELEASED`` (poros.moe.inkling2.codec): a run computes with exactly the released
weights, decoded for each use, never rounded again. The store is ``MoeExpertStore``'s, with
other bytes in its slabs:

- one flat uint8 slab per (MoE layer, expert), the expert's tensors in ``tensor_names`` order;
- an NVFP4 tensor ``[rows, cols]``: its fp32 factor (``amax / outer_scale_denominator``, as the
  decode computes it), then its float8 e4m3 scales ``[rows, cols / 16]``, then its codes
  ``[rows, cols / 2]``;
- an MXFP8 tensor: its float8 e4m3 values ``[rows, cols]``, then its exponent bytes
  ``[rows, cols / 32]``.

A layer's format is the checkpoint's (NVFP4 on most layers, MXFP8 on the last few), so slabs
differ in size between layers; every slab of one layer has the same size. The gate / up rows
are de-interleaved in the slab (a row permutation: every scale lies within a row), so the
decoded tensor is the model's ``gate_up_proj``. Decoding is ``codec.decode_nvfp4`` /
``decode_mxfp8``, the same values bit for bit as decoding the checkpoint whole.

On a CUDA device the resident slabs decode in one Triton pass each
(poros.moe.inkling2.released_kernels) where the card's kernel gives the torch decoder's bits:
``decoder`` checks that on the card once per process and dtype (``PROBE``: every code and scale
byte of both formats, the special factors, odd sizes) before the kernel is used, and otherwise,
or without Triton, or with ``POROS_RELEASED_DECODER=torch``, the torch decoder runs, the same
values. The CPU and a Mac always run the torch decoder. A run records which ran and why
(``ran_compute``'s ``released_decoder``).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence

import torch

from poros.moe.contracts import ExpertKey, ExpertLayout
from poros.moe.inkling2 import codec
from poros.moe.store import MoeExpertStore, SinkFactory
from poros.sss.format import RamSink
from poros.sss.source import SlabSource

__all__ = [
    "FORMATS",
    "ReleasedSlabArena",
    "ReleasedExpertStore",
    "tensor_nbytes",
    "pack",
    "decoder",
    "probe_cases",
]

logger = logging.getLogger(__name__)

FORMATS = ("nvfp4", "mxfp8")

#: Set to ``torch`` to decode with the torch decoder on a CUDA device too.
DECODER_ENV = "POROS_RELEASED_DECODER"


def _parts(fmt: str, shape: Sequence[int]) -> list[tuple[str, torch.dtype, tuple[int, ...]]]:
    rows, cols = shape
    if fmt == "nvfp4":
        return [
            ("factor", torch.float32, ()),
            ("scale", torch.float8_e4m3fn, (rows, cols // 16)),
            ("codes", torch.uint8, (rows, cols // 2)),
        ]
    if fmt == "mxfp8":
        return [
            ("values", torch.float8_e4m3fn, (rows, cols)),
            ("scale", torch.uint8, (rows, cols // 32)),
        ]
    raise ValueError(f"unknown released expert format {fmt!r}")


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def tensor_nbytes(fmt: str, shape: Sequence[int]) -> int:
    """Bytes of one expert's tensor of ``shape`` in ``fmt``."""
    return sum(
        _numel(s) * torch.empty((), dtype=d).element_size() for _, d, s in _parts(fmt, shape)
    )


def pack(fmt: str, shape: Sequence[int], parts: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """One expert's tensor as slab bytes. ``parts``: ``factor``, ``scale``, ``codes`` (NVFP4) or
    ``values``, ``scale`` (MXFP8), for this expert alone."""
    blobs = []
    for name, dtype, part_shape in _parts(fmt, shape):
        tensor = parts[name]
        if tensor.dtype != dtype or tuple(tensor.shape) != part_shape:
            raise ValueError(
                f"{fmt} {name}: expected {dtype} {part_shape}, got "
                f"{tensor.dtype} {tuple(tensor.shape)}"
            )
        blobs.append(tensor.contiguous().reshape(-1).view(torch.uint8))
    return torch.cat(blobs)


def decode(fmt: str, shape: Sequence[int], blobs: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``[n, nbytes]`` slab bytes of one tensor of n experts to ``[n, *shape]`` in ``dtype``."""
    n = blobs.shape[0]
    views, start = {}, 0
    for name, part_dtype, part_shape in _parts(fmt, shape):
        size = _numel(part_shape) * torch.empty((), dtype=part_dtype).element_size()
        raw = blobs[:, start : start + size].contiguous()
        views[name] = raw.view(part_dtype).reshape(n, *part_shape)
        start += size
    if fmt == "nvfp4":
        one = torch.ones(1, dtype=torch.float32, device=blobs.device)
        return codec.decode_nvfp4(
            views["codes"], views["scale"], views["factor"].reshape(n), one, dtype
        )
    return codec.decode_mxfp8(views["values"], views["scale"], dtype)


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
    """The slabs of a ``ReleasedExpertStore``, written one expert tensor at a time (no
    quantization: the released bytes go in as they are)."""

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
        self._shapes = {n: tuple(tensor_shapes[n]) for n in layout.tensor_names}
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


def _on_cuda(slab: torch.Tensor) -> bool:
    """Whether a resident slab is on a CUDA device (where the kernel may decode it)."""
    return slab.is_cuda


class ReleasedExpertStore(MoeExpertStore):
    """``MoeExpertStore`` over released-format slabs (module doc); per-layer slab sizes."""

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
        """A store over slabs that already exist (a reused ``.sss``); checks every size."""
        shapes = {n: tuple(tensor_shapes[n]) for n in layout.tensor_names}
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
        """The largest MoE layer's slabs, in bytes (residency sizes its one-layer floor by it)."""
        return self._layout.experts_per_layer * max(self._layer_sizes)

    def slice_nbytes(self, key: ExpertKey) -> int:
        self._check(key)
        return self._layer_sizes[key[0]]

    def load_slice(self, key: ExpertKey, dst: torch.Tensor) -> None:
        self._check(key)
        if dst.dtype != torch.uint8 or dst.numel() != self._layer_sizes[key[0]]:
            raise ValueError(
                f"dst for {key} must be a uint8 tensor of {self._layer_sizes[key[0]]} bytes"
            )
        self._source.read_into(key, dst)

    def dequantize_experts(
        self, keys: Sequence[ExpertKey], tensor_name: str, slabs: torch.Tensor
    ) -> torch.Tensor:
        for key in keys:
            self._check(key)
        layers = {k[0] for k in keys}
        if len(layers) != 1:
            raise ValueError(f"released slabs decode one layer at a time, got layers {layers}")
        (layer,) = layers
        size = self._layer_sizes[layer]
        if slabs.dtype != torch.uint8 or slabs.shape != (len(keys), size):
            raise ValueError(f"slabs for {list(keys)} must be uint8 [{len(keys)}, {size}]")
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
        """``dequantize_experts`` of CUDA slabs where they lie, by the Triton decoder, where
        ``decoder`` chose it for this card and dtype: the same values bit for bit. None (the
        caller stacks the slabs for ``dequantize_experts``, the torch decoder) elsewhere."""
        if not slabs or not _on_cuda(slabs[0]) or tensor_name not in self._tensor_shapes:
            return None
        for key in keys:
            self._check(key)
        layers = {k[0] for k in keys}
        if len(layers) != 1:
            raise ValueError(f"released slabs decode one layer at a time, got layers {layers}")
        (layer,) = layers
        fmt, shape = self.formats[layer], self._tensor_shapes[tensor_name]
        if decoder(slabs[0].device, self._compute_dtype)["path"] != "kernel":
            return None
        from poros.moe.inkling2 import released_kernels
        from poros.moe.kernels import slab_pointers

        if not released_kernels.supports(fmt, shape):
            return None
        size = self._layer_sizes[layer]
        for key, slab in zip(keys, slabs, strict=True):
            if slab.dtype != torch.uint8 or slab.numel() != size:
                raise ValueError(f"slab of {key} must be uint8 [{size}]")
        start, _ = self._layer_offsets[layer][tensor_name]
        try:
            out = torch.empty(
                (len(keys), *shape), dtype=self._compute_dtype, device=slabs[0].device
            )
            return released_kernels.decode_into(out, slab_pointers(slabs), start, fmt, shape)
        except Exception as exc:  # noqa: BLE001 - the torch decoder takes over, said and recorded
            # Switching decoders in the middle of a run is safe: the kernel decodes only where
            # its probe found the torch decoder's bits on this card, so every weight either one
            # gives is the same, and the run's values do not change.
            verdict = fall_back(slabs[0].device, self._compute_dtype, exc,
                                f"{fmt} {tensor_name} of layer {layer}")
            for listener in self._listeners:
                listener(verdict)
            return None

    def decoder(self, device: torch.device | str) -> dict:
        """Which decoder turns this store's slabs into weights on ``device`` and why
        (``decoder``), for the run's record."""
        return decoder(device, self._compute_dtype)

    def on_decoder_switch(self, listener) -> None:
        """Call ``listener(verdict)`` (``decoder``'s dict) when a kernel error turns this store's
        decoding over to the torch decoder for the rest of the process (``fall_back``)."""
        self._listeners.append(listener)


# -- which decoder runs ---------------------------------------------------------------------------

KERNEL_DIFFERS = "the Triton decoder does not give the torch decoder's bits on this card"
_VERDICTS: dict = {}  # (device, dtype): the probe's verdict, kept for the process


def decoder(device: torch.device | str, dtype: torch.dtype) -> dict:
    """Which decoder decodes released slabs on ``device`` into ``dtype``: ``{"path": "kernel" or
    "torch", "why": in words}``. The kernel only on a CUDA device, with Triton, on a card it
    compiles for, not turned off (``POROS_RELEASED_DECODER=torch``), and where it gives the torch
    decoder's bits over ``PROBE`` on that card (checked once per process, device and dtype).
    Either gives the same values; the torch decoder is slower and holds more scratch."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        return {"path": "torch", "why": f"the torch decoder on {dev.type}: the kernel is CUDA's"}
    if os.environ.get(DECODER_ENV, "").strip().lower() == "torch":
        return {"path": "torch", "why": f"{DECODER_ENV}=torch"}
    key = (str(dev), dtype)
    verdict = _VERDICTS.get(key)
    if verdict is None:
        verdict = _VERDICTS[key] = _choose(dev, dtype)
        if verdict["path"] != "kernel":
            logger.warning("Released experts decode with torch on %s: %s", dev, verdict["why"])
    return dict(verdict)


KERNEL_RAISED = "the Triton decoder raised"


def fall_back(device: torch.device | str, dtype: torch.dtype, exc: BaseException,
              what: str) -> dict:
    """A kernel error in a run (a compile that fails for a new shape, the device out of memory):
    the torch decoder decodes on ``device`` into ``dtype`` for the rest of the process (the
    kernel is not tried again), said in an error log line; returns the new verdict, which names
    the decoder that finishes the run and why."""
    dev = torch.device(device)
    verdict = {"path": "torch", "switched_from": "kernel",
               "why": f"{KERNEL_RAISED} {type(exc).__name__} decoding {what} ({exc}); the torch "
                      "decoder decodes from then on, to the end of the run (the same values)"}
    _VERDICTS[(str(dev), dtype)] = verdict
    logger.error("Released experts on %s: %s", dev, verdict["why"])
    return dict(verdict)


def _choose(dev: torch.device, dtype: torch.dtype) -> dict:
    try:
        from poros.moe.inkling2 import released_kernels  # noqa: F401  (imports Triton)
    except ImportError as exc:
        return {"path": "torch", "why": f"Triton is not available ({exc})"}
    from poros.core.card import capability, triton_reason

    card = triton_reason(capability(dev))
    if card is not None:
        return {"path": "torch", "why": card}
    try:
        diff = probe_differences(dev, dtype)
    except Exception as first:  # noqa: BLE001 - said, then tried once more
        logger.warning("The released decoder's check on %s raised %s: %s; freeing memory and "
                       "checking once more", dev, type(first).__name__, first)
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        try:
            diff = probe_differences(dev, dtype)
        except Exception as exc:  # noqa: BLE001 - the torch decoder gives the same values
            return {"path": "torch", "why": f"the kernel's check raised {type(exc).__name__}: "
                    f"{exc} (and {type(first).__name__} before)"}
    if diff is not None:
        return {"path": "torch", "why": f"{KERNEL_DIFFERS}: {diff}"}
    return {"path": "kernel", "why": "the Triton decoder gives the torch decoder's bits on this "
            "card (checked over every code and scale byte)"}


_FACTORS = (
    1.0, -1.0, 0.0, -0.0, 2.0**-126, 2.0**-149, 2.0**-140, 3.4028234663852886e38, 2.0**-30,
    0.00123, 1.0e30, float("inf"), float("-inf"), float("nan"),
)


def _nvfp4_parts(codes: torch.Tensor, scale: torch.Tensor, factor: float) -> dict:
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return {
        "factor": torch.tensor(factor, dtype=torch.float32),
        "scale": scale.to(torch.uint8).view(torch.float8_e4m3fn),
        "codes": packed,
    }


def probe_cases() -> list[tuple[str, tuple[int, int], list[dict]]]:
    """The inputs the kernel is checked on: ``(format, shape, one parts dict per expert)``.

    - NVFP4 ``[16, 256]``: its 256 scale blocks take every scale byte (the zeros, the smallest
      and largest scales, the NaN bytes), each block holding all 16 codes (zero, negative
      zero); one expert per factor of ``_FACTORS`` (zero, negative zero, the smallest normal and
      subnormal, the largest, the infinities, NaN) and per nibble parity, so every code meets
      every scale byte in both nibbles of a byte under every factor;
    - MXFP8 ``[256, 256]``: row r has the 256 value bytes and scale byte r, so every value byte
      meets every scale byte (``2 ** -127``, a subnormal, to ``2 ** 128``, infinite);
    - random bytes at sizes that are not whole kernel blocks (a block's tail) and smaller than
      one, for both formats.
    """
    cases: list = []
    col = torch.arange(256)
    row = torch.arange(16)[:, None]
    scale = torch.arange(256).reshape(16, 16)
    experts = []
    for factor in _FACTORS:
        for parity in (0, 1):
            codes = (col[None, :] + row + parity) % 16
            experts.append(_nvfp4_parts(codes, scale, factor))
    cases.append(("nvfp4", (16, 256), experts))
    values = torch.arange(256, dtype=torch.uint8).repeat(256, 1).view(torch.float8_e4m3fn)
    exps = torch.arange(256, dtype=torch.uint8)[:, None].repeat(1, 8)
    cases.append(("mxfp8", (256, 256), [{"values": values, "scale": exps}]))
    g = torch.Generator().manual_seed(20261124)

    def rand(*shape):
        return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

    for rows, cols in ((1, 16), (3, 48), (7, 176), (5, 2320)):
        cases.append(("nvfp4", (rows, cols), [
            {"factor": torch.tensor(f, dtype=torch.float32),
             "scale": rand(rows, cols // 16).view(torch.float8_e4m3fn),
             "codes": rand(rows, cols // 2)}
            for f in (0.75, 1.0e-3, 2.0**-130)]))
    for rows, cols in ((1, 32), (3, 96), (5, 288), (7, 2336)):
        cases.append(("mxfp8", (rows, cols), [
            {"values": rand(rows, cols).view(torch.float8_e4m3fn),
             "scale": rand(rows, cols // 32)} for _ in range(3)]))
    return cases


#: Bytes before the probe's tensor in each slab: an odd offset, so the factor's bytes sit at no
#: alignment, as the second tensor of a real slab may.
PROBE_OFFSET = 3
#: Every probe case runs at these offsets: 0, as every layer's first tensor sits, and the odd one.
PROBE_OFFSETS = (0, PROBE_OFFSET)


def probe_slabs(fmt: str, shape, experts: list, device, offset: int = PROBE_OFFSET
                ) -> torch.Tensor:
    """``[experts, offset + nbytes]`` uint8 slabs of one probe case on ``device``."""
    pad = torch.full((offset,), 0xA5, dtype=torch.uint8)
    return torch.stack([torch.cat([pad, pack(fmt, shape, p)]) for p in experts]).to(device)


def bits(t: torch.Tensor) -> torch.Tensor:
    """A float tensor's bits as integers of its width (NaN payloads and signed zeros kept)."""
    return t.view({2: torch.int16, 4: torch.int32}[t.element_size()])


def first_difference(fmt: str, shape, slabs: torch.Tensor, got: torch.Tensor,
                     want: torch.Tensor, *, offset: int = PROBE_OFFSET) -> str | None:
    """None where ``got`` and ``want`` are equal bit for bit, else the first element that is
    not, in words: its expert, row, column, code or value byte, scale byte and both outputs.
    ``slabs``: the decoded tensor's bytes start at byte ``offset`` of each row."""
    bad = (bits(got) != bits(want)).nonzero()
    if bad.numel() == 0:
        return None
    e, r, c = (int(i) for i in bad[0])
    rows, cols = shape
    slab = slabs[e, offset:].cpu().clone()
    if fmt == "nvfp4":
        byte = int(slab[4 + rows * cols // 16 + (r * cols + c) // 2])
        code = (byte >> (4 * (c % 2))) & 15
        sbyte = int(slab[4 + (r * cols + c) // 16])
        factor = float(slab[:4].view(torch.float32))
        what = f"code {code}, scale byte {sbyte:#04x}, factor {factor!r}"
    else:
        vbyte = int(slab[r * cols + c])
        sbyte = int(slab[rows * cols + (r * cols + c) // 32])
        what = f"value byte {vbyte:#04x}, scale byte {sbyte}"
    g, w = got[e, r, c], want[e, r, c]
    width = (1 << (8 * got.element_size())) - 1  # the element's own bits, never sign-extended
    return (f"{int(bad.shape[0])} of {got.numel()} {fmt} {tuple(shape)} elements differ; the "
            f"first, expert {e} row {r} column {c} ({what}): kernel {float(g)!r} "
            f"(bits {int(bits(g)) & width:#x}) against torch {float(w)!r} "
            f"(bits {int(bits(w)) & width:#x})")


def probe_differences(device, dtype: torch.dtype, *, seen: dict | None = None) -> str | None:
    """The kernel against the torch decoder (``decode``) on ``device`` into ``dtype`` over every
    ``probe_cases`` case at each of ``PROBE_OFFSETS``: the first difference in words, or None.
    ``seen`` collects the compiled binaries the probe ran (``released_kernels.decode_into``)."""
    from poros.moe.inkling2 import released_kernels
    from poros.moe.kernels import slab_pointers

    for fmt, shape, experts in probe_cases():
        for offset in PROBE_OFFSETS:
            slabs = probe_slabs(fmt, shape, experts, device, offset)
            want = decode(fmt, shape, slabs[:, offset:], dtype)
            out = torch.empty((len(experts), *shape), dtype=dtype, device=slabs.device)
            got = released_kernels.decode_into(out, slab_pointers(slabs), offset, fmt, shape,
                                               seen=seen)
            diff = first_difference(fmt, shape, slabs, got, want, offset=offset)
            if diff is not None:
                return f"at byte offset {offset}: {diff}"
    return None
