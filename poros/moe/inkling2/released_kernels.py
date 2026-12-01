"""Triton decoders of the released expert formats (CUDA only; imported lazily).

``decode_into`` turns one tensor of each of a layer's resident slabs (poros.moe.inkling2.released:
an NVFP4 tensor is its fp32 factor, its float8 e4m3 scales and its packed codes; an MXFP8 tensor
its float8 e4m3 values and its exponent bytes) into the compute dtype in one pass: the packed bytes
read once, the weights written once, no fp32 intermediates in memory. It gives the torch decoder's
bits (``codec.decode_nvfp4`` / ``decode_mxfp8``):

- every conversion of a byte to fp32 is a lookup in a 16- or 256-entry table that torch itself
  computes on the device, with the reference's own operations (``E2M1_VALUES`` as fp32, a float8
  e4m3 byte's ``.float()``, ``exp2(byte.float() - 127)``), so those values are the reference's by
  construction;
- the arithmetic left is the reference's, op for op, in fp32: NVFP4 ``(lut[code] * scale) *
  (factor / 1)`` (the store passes a denominator of one, and the division is IEEE's, ``div_rn``,
  as torch's), MXFP8 ``value * 2 ** (s - 127)``; the launch turns off fp fusion, as the repository's
  other bit-exact kernels do, so nothing contracts;
- one cast to the compute dtype, to nearest even (``Tensor.to``'s rounding).

Each output element depends only on its own bytes: no sums, no atomics, so the result does not
depend on the launch's tiling. The kernels read each expert's slab through a table of device
pointers (``poros.moe.kernels.slab_pointers``), so resident slabs decode where they lie. Every byte
is read as a byte (the factor's four too), so no slab offset needs any alignment.

Whether a card's kernel gives the reference's bits is checked on that card before it is used
(``poros.moe.inkling2.released.decoder``). The probe must run the very binaries a run then
launches, so the kernels compile one binary per (format, output dtype, BLOCK): Triton specializes
an integer argument by its value (a multiple of 16, or 1) unless it is named in
``do_not_specialize``, and the byte offset ``start`` and the element count ``n`` are named there,
so a tensor at offset 0 (every layer's ``gate_up_proj``) runs the binary a probe at any other
offset ran. The pointer arguments are still specialized on 16-byte alignment; every one is a
fresh torch allocation (the output, the pointer table, the tables), aligned in the probe and in
a run alike. ``decode_into(..., seen=)`` collects the compiled binaries it launched, so a test
can check that a run's binaries are the probe's.
"""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl

from poros.moe.inkling2 import codec

BLOCK = 1024  # output elements per program

_TABLES: dict = {}


def tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The E2M1 values, a float8 e4m3 byte's fp32 value and ``2 ** (byte - 127)``, by code or
    byte, fp32 on ``device``: computed by torch there, with the reference decoder's own ops."""
    device = torch.device(device)
    t = _TABLES.get(device)
    if t is None:
        byte = torch.arange(256, dtype=torch.uint8, device=device)
        t = _TABLES[device] = (
            torch.tensor(codec.E2M1_VALUES, dtype=torch.float32, device=device),
            byte.view(torch.float8_e4m3fn).float(),
            torch.exp2(byte.float() - 127),
        )
    return t


@triton.jit
def _store(out, offs, vals, ok, CAST: tl.constexpr):
    """fp32 values stored in the output's dtype, rounded to nearest even (``Tensor.to``), or as
    they are (an fp32 output)."""
    if CAST:
        tl.store(out + offs, vals.to(out.dtype.element_ty, fp_downcast_rounding="rtne"),
                 mask=ok)
    else:
        tl.store(out + offs, vals, mask=ok)


@triton.jit(do_not_specialize=["start", "n"])
def _nvfp4(slab_ptrs, out, lut, e4m3, start, n, BLOCK: tl.constexpr, CAST: tl.constexpr):
    """Program (element block, expert): BLOCK elements of one expert's NVFP4 tensor of n."""
    pid = tl.program_id(0)
    e = tl.program_id(1)
    base = tl.load(slab_ptrs + e).to(tl.pointer_type(tl.uint8)) + start
    # the expert's fp32 factor, its four bytes little-endian (no alignment assumed)
    f0 = tl.load(base).to(tl.uint32)
    f1 = tl.load(base + 1).to(tl.uint32)
    f2 = tl.load(base + 2).to(tl.uint32)
    f3 = tl.load(base + 3).to(tl.uint32)
    factor = (f0 | (f1 << 8) | (f2 << 16) | (f3 << 24)).to(tl.float32, bitcast=True)
    factor = tl.math.div_rn(factor, 1.0)  # amax / denominator, the store's denominator one
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < n
    sbyte = tl.load(base + 4 + offs // 16, mask=ok, other=0).to(tl.int32)
    byte = tl.load(base + 4 + n // 16 + offs // 2, mask=ok, other=0).to(tl.int32)
    code = (byte >> ((offs % 2) * 4)) & 15  # the even element in the low nibble
    vals = tl.load(lut + code) * tl.load(e4m3 + sbyte)
    vals = vals * factor
    _store(out + e.to(tl.int64) * n, offs, vals, ok, CAST)


@triton.jit(do_not_specialize=["start", "n"])
def _mxfp8(slab_ptrs, out, e4m3, pow2, start, n, BLOCK: tl.constexpr, CAST: tl.constexpr):
    """Program (element block, expert): BLOCK elements of one expert's MXFP8 tensor of n."""
    pid = tl.program_id(0)
    e = tl.program_id(1)
    base = tl.load(slab_ptrs + e).to(tl.pointer_type(tl.uint8)) + start
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < n
    vbyte = tl.load(base + offs, mask=ok, other=0).to(tl.int32)
    sbyte = tl.load(base + n + offs // 32, mask=ok, other=0).to(tl.int32)
    vals = tl.load(e4m3 + vbyte) * tl.load(pow2 + sbyte)
    _store(out + e.to(tl.int64) * n, offs, vals, ok, CAST)


def supports(fmt: str, shape) -> bool:
    """Whether ``decode_into`` decodes a tensor of this format and ``[rows, cols]`` shape: the
    shapes the torch decoder takes (whole scale blocks along a row)."""
    if len(shape) != 2:
        return False
    rows, cols = (int(d) for d in shape)
    block = {"nvfp4": 16, "mxfp8": 32}.get(fmt)
    return block is not None and rows > 0 and cols > 0 and cols % block == 0


def decode_into(out: torch.Tensor, ptrs: torch.Tensor, start: int, fmt: str, shape,
                *, block: int = BLOCK, seen: dict | None = None) -> torch.Tensor:
    """Decode one ``fmt`` tensor (``shape``, its bytes at byte ``start`` of each slab) of every
    slab in ``ptrs`` into ``out`` ``[len(ptrs), *shape]`` (bf16, fp16 or fp32): the torch
    decoder's bits (module doc). ``seen``: a dict that collects the compiled binary launched,
    by its hash (what Triton's launch returns)."""
    if not supports(fmt, shape):
        raise ValueError(f"no {fmt} kernel for a tensor of shape {tuple(shape)}")
    rows, cols = (int(d) for d in shape)
    n = rows * cols
    if out.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"the released decoders write bf16, fp16 or fp32, not {out.dtype}")
    if tuple(out.shape) != (ptrs.numel(), rows, cols) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous [{ptrs.numel()}, {rows}, {cols}]")
    if ptrs.numel() == 0:
        return out
    lut, e4m3, pow2 = tables(out.device)
    grid = (triton.cdiv(n, block), ptrs.numel())
    cast = out.dtype != torch.float32
    # launched on the output's card, whichever is current (Triton launches on the current device)
    on = torch.cuda.device(out.device) if out.device.type == "cuda" else contextlib.nullcontext()
    with on:
        if fmt == "nvfp4":
            compiled = _nvfp4[grid](ptrs, out, lut, e4m3, start, n, BLOCK=block, CAST=cast,
                                    num_warps=4, enable_fp_fusion=False)
        else:
            compiled = _mxfp8[grid](ptrs, out, e4m3, pow2, start, n, BLOCK=block, CAST=cast,
                                    num_warps=4, enable_fp_fusion=False)
    if seen is not None:
        seen[getattr(compiled, "hash", None) or id(compiled)] = compiled
    return out
