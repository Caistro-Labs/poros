"""Triton decoder of Qwen4's Block-128x128 FP8 expert slabs (CUDA only; imported lazily).

``decode_into`` turns one tensor of each resident slab (``float8_e4m3fn`` values ``[rows, cols]``
then the fp32 block scales ``[rows // 128, cols // 128]``) into the compute dtype in one pass, bit
for bit ``codec.decode_fp8_block128``, as ``poros.moe.inkling2.released_kernels`` does for its
formats: a byte's fp32 value from torch's own table, the scale read as four little-endian bytes
(no alignment assumed), one fp32 product with fp fusion off, one round-to-nearest-even cast.
"""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl

from poros.moe.inkling2.released_kernels import _store, tables

BLOCK = 1024  # output elements per program
FP8_BLOCK = 128


def e4m3_lut(device: torch.device) -> torch.Tensor:
    """A float8 e4m3 byte's fp32 value, by byte, on ``device`` (computed there by torch)."""
    return tables(device)[1]


@triton.jit(do_not_specialize=["start", "rows", "cols"])
def _fp8_block128(slab_ptrs, out, e4m3, start, rows, cols, BLOCK: tl.constexpr,
                  CAST: tl.constexpr):
    """Program (element block, expert): decode BLOCK elements of one expert's FP8 tensor."""
    pid = tl.program_id(0)
    e = tl.program_id(1)
    n = rows * cols
    base = tl.load(slab_ptrs + e).to(tl.pointer_type(tl.uint8)) + start
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < n
    vbyte = tl.load(base + offs, mask=ok, other=0).to(tl.int32)
    r = offs // cols
    c = offs - r * cols
    cb = cols // 128
    s_idx = (r // 128) * cb + (c // 128)
    s_off = n + s_idx * 4
    b0 = tl.load(base + s_off, mask=ok, other=0).to(tl.uint32)
    b1 = tl.load(base + s_off + 1, mask=ok, other=0).to(tl.uint32)
    b2 = tl.load(base + s_off + 2, mask=ok, other=0).to(tl.uint32)
    b3 = tl.load(base + s_off + 3, mask=ok, other=0).to(tl.uint32)
    scale = (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)).to(tl.float32, bitcast=True)
    vals = tl.load(e4m3 + vbyte) * scale
    _store(out + e.to(tl.int64) * n, offs, vals, ok, CAST)


def supports(fmt: str, shape) -> bool:
    if fmt != "fp8_block128" or len(shape) != 2:
        return False
    rows, cols = int(shape[0]), int(shape[1])
    return rows > 0 and cols > 0 and rows % FP8_BLOCK == 0 and cols % FP8_BLOCK == 0


def decode_into(out: torch.Tensor, ptrs: torch.Tensor, start: int, fmt: str, shape,
                *, block: int = BLOCK, seen: dict | None = None) -> torch.Tensor:
    """Decode one ``fmt`` tensor (``shape``, at byte ``start`` of each slab) of every slab in
    ``ptrs`` into ``out`` ``[len(ptrs), *shape]`` (bf16, fp16 or fp32); ``seen`` collects the
    compiled binary by its hash."""
    if not supports(fmt, shape):
        raise ValueError(f"no {fmt} kernel for tensor shape {tuple(shape)}")
    rows, cols = int(shape[0]), int(shape[1])
    n = rows * cols
    if out.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"released FP8 decoder writes bf16/fp16/fp32, not {out.dtype}")
    if tuple(out.shape) != (ptrs.numel(), rows, cols) or not out.is_contiguous():
        raise ValueError(f"out must be contiguous [{ptrs.numel()}, {rows}, {cols}]")
    if ptrs.numel() == 0:
        return out
    lut = e4m3_lut(out.device)
    grid = (triton.cdiv(n, block), ptrs.numel())
    cast = out.dtype != torch.float32
    on = torch.cuda.device(out.device) if out.device.type == "cuda" else contextlib.nullcontext()
    with on:
        compiled = _fp8_block128[grid](ptrs, out, lut, start, rows, cols, BLOCK=block, CAST=cast,
                                       num_warps=4, enable_fp_fusion=False)
    if seen is not None:
        seen[getattr(compiled, "hash", None) or id(compiled)] = compiled
    return out
