"""Embed and head: bf16 rows at rest, widened to fp32 on the CPU, with no standing memory.

Rows are any bf16 matrix indexed by a slice or by ids: a tensor on the RAM tier, ``FileRows`` on
the SSS tier. Stored bf16 is never named ``weight``. ``trainer.py`` calls
``next(embed.parameters())`` and casts hidden to ``lm_head.weight.dtype``, so both modules hold a
zero-size ``weight`` of the dtype activations have. That is fp32, as bitsandbytes leaves a dense
model: a bf16 one would round hidden to bf16 in every arm, and no comparison between arms could see
it. A MoE model computes in bf16, as it does on CUDA, and its logits are fp32 only for the loss.
"""

from __future__ import annotations

import hashlib
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from poros.sss.format import SssCorruptError, SssFile

CHUNK_ROWS = 16384
READ_ROWS = 4096  # a head read ahead holds several chunks at once: smaller ones, less memory
_PIECE = 64 << 20  # macOS refuses a read over 2 GiB, and a large model's table is more


def _pages(nbytes: int) -> mmap.mmap:
    """Memory that starts on a page: a read into any other goes through macOS's file cache, even
    where the file is read past it (F_NOCACHE), and a large head would fill it every update."""
    return mmap.mmap(-1, nbytes)


class FileRows:
    """A bf16 matrix in one slab of a ``.sss``, read on demand with ``pread``.

    Its checksum is verified on first touch, in pieces, so the matrix is never whole in memory.
    """

    def __init__(self, file: SssFile, key: tuple[int, int]):
        self.file, self.entry = file, file.entry(key)
        self.shape = tuple(self.entry.views[0]["shape"])
        self.verified = False

    def _verify(self) -> None:
        e, h = self.entry, hashlib.blake2b(digest_size=8)
        piece, pos, end = memoryview(_pages(_PIECE)), e.offset, e.offset + e.nbytes
        while pos < end and (got := os.preadv(self.file.fd, [piece[:end - pos]], pos)):
            h.update(piece[:got])
            pos += got
        if h.hexdigest() != e.checksum:
            raise SssCorruptError(f"slab {e.key} in {self.file.path} fails its checksum")
        self.verified = True

    def __getitem__(self, index: slice | torch.Tensor) -> torch.Tensor:
        if not self.verified:
            self._verify()
        if isinstance(index, slice):
            runs = [(index.start, index.stop - index.start)]
        else:
            runs = [(row, 1) for row in index.tolist()]
        hidden = self.shape[1]
        pages = _pages(sum(n for _, n in runs) * hidden * 2)
        out = torch.frombuffer(pages, dtype=torch.bfloat16).view(-1, hidden)
        dst = memoryview(pages)
        for row, n in runs:
            pos, left = self.entry.offset + row * hidden * 2, n * hidden * 2
            while left:
                got = os.preadv(self.file.fd, [dst[:min(left, _PIECE)]], pos)
                if got <= 0:
                    raise SssCorruptError(f"short read of row {row} in {self.file.path}")
                dst, pos, left = dst[got:], pos + got, left - got
        return out


class EmbedRows(nn.Module):
    """Input embeddings: the unique token rows, widened on the CPU, then one blit. Exact. A model
    that scales its embeddings, as Gemma does, has them scaled here, in the fp32 it computes in.
    ``embed_norm``: the embedding's own norm (Inkling 2 Mini's, Muse Glimmer's), run on the rows as
    its own forward runs it, after the lookup, on the device."""

    def __init__(self, rows, *, scale: float | None = None, embed_norm: nn.Module | None = None):
        super().__init__()
        self.rows, self.scale = rows, scale
        self.weight = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
        self.embed_norm = embed_norm

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        unique, inverse = input_ids.cpu().unique(return_inverse=True)
        found = self.rows[unique].to(self.weight.dtype)
        if self.scale is not None:
            found = found * self.scale
        found = found[inverse].to(input_ids.device)
        return found if self.embed_norm is None else self.embed_norm(found)


class ChunkedHead(nn.Module):
    """The LM head: an fp32 GEMM per chunk of rows. Hidden stays fp32 at the head. ``one_read``:
    the chunked loss reads it once an update (``read``, ``poros.metal.chunked._OneReadLogprob``)."""

    def __init__(self, rows, *, one_read: bool = False):
        super().__init__()
        self.rows, self.out_features, self.one_read = rows, rows.shape[0], one_read
        self.spans = self._spans(CHUNK_ROWS)
        self.weight = nn.Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)

    def _spans(self, rows: int) -> list[tuple[int, int]]:
        return [(a, min(a + rows, self.out_features)) for a in range(0, self.out_features, rows)]

    def chunk(self, start: int, stop: int, device: torch.device) -> torch.Tensor:
        return self.rows[start:stop].to(self.weight.dtype).to(device)

    def read(self, device: torch.device):
        """(start, stop, its fp32 rows on ``device``) of each ``READ_ROWS`` in order, the next ones
        read while the caller computes with these."""
        spans = self._spans(READ_ROWS)
        with ThreadPoolExecutor(1, thread_name_prefix="poros-head") as reader:
            ahead = reader.submit(self.rows.__getitem__, slice(*spans[0]))
            for (a, b), after in zip(spans, [*spans[1:], None]):
                rows = ahead.result()
                if after:
                    ahead = reader.submit(self.rows.__getitem__, slice(*after))
                yield a, b, rows.to(device).to(self.weight.dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = _ChunkedHeadFn.apply(hidden.reshape(-1, hidden.shape[-1]), self)
        return logits.reshape(*hidden.shape[:-1], -1)


class _ChunkedHeadFn(torch.autograd.Function):
    """Holds no chunk between its forward and its backward: each one is read again."""

    @staticmethod
    def forward(ctx, h2d: torch.Tensor, head: ChunkedHead) -> torch.Tensor:
        ctx.head = head
        out = h2d.new_empty(h2d.shape[0], head.out_features)
        for a, b in head.spans:
            out[:, a:b] = F.linear(h2d, head.chunk(a, b, h2d.device))
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):
        # Descending, because that is what autograd through torch.cat sums, so the plain arm
        # matches in bytes. Contiguous, because torch's own comment says mm on a view of a
        # matrix wider than 2^15 was silently wrong or crashed (ops/LinearAlgebra.mm:1171-1172).
        acc = None
        for a, b in reversed(ctx.head.spans):
            p = torch.mm(g[:, a:b].contiguous(), ctx.head.chunk(a, b, g.device))
            acc = p if acc is None else acc + p
        return acc, None
