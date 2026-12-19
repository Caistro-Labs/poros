"""CUDA graphs of Qwen4's chunked gated delta rule (``gdn_kernels.chunk_gdn_v2``).

The rule is about sixty small kernels forward and a hundred backward for a layer of a few hundred
tokens, and a run calls it in each of 30 linear-attention layers, twice forward (the block's pass
and its rematerialization) and once backward, per micro-batch: at short rows the host's time to
launch them, not the GPU's to run them, sets its cost (8 ms of host time for 0.9 ms of GPU work a
forward and backward at one row of 285 tokens on an RTX 4090). It has no parameters and depends on
its five inputs alone, so one graph per input shape serves every layer: replayed, it launches the
same kernels on the same shapes, so its outputs and gradients are the eager call's, bit for bit.

A shape is the batch and the row length rounded up to the rule's 64-token chunk: the rule pads
its inputs with zeros to whole chunks itself, so inputs padded with zeros before the call give
the same chunks, and the same values for the real positions. The tests hold both (tests/gpu).

The graphs share one memory pool, so they hold one graph's working memory between them, beside
each one's inputs and outputs. One forward's saved state for its backward is held at a time: a
call made while a replayed forward's backward can still run (a resident model's whole forward
before its backward) runs eagerly, so no backward ever reads another call's state. A graph is
captured only by a call that will run its backward; a call without grad replays one that exists.
A capture that runs out of memory turns the graphs off for the process (the rule runs eagerly,
as before). ``POROS_QWEN4_GDN_GRAPHS=0`` turns them off.

``chunk(..., rule=f)`` graphs another rule of the same five inputs and one output (a dense
Qwen3.5's transformers reference, poros.core.linear_attention.reference_graphs): its graphs are
keyed apart, and replay its own kernels, so its outputs and gradients are its eager call's too.
"""

from __future__ import annotations

import logging
import os
import weakref
from collections import OrderedDict
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from poros.moe.qwen4.gdn_kernels import CHUNK_SIZE, chunk_gdn_v2

logger = logging.getLogger(__name__)

__all__ = ["GRAPHS_ENV", "chunk", "clear"]

GRAPHS_ENV = "POROS_QWEN4_GDN_GRAPHS"
#: rows x padded length above which the rule runs eagerly. Long calls spend their time in the
#: kernels, not in launching them, and memory is tight there: four rows of about 300 tokens a call
#: already reserve 23.8 of an RTX 4090's 25.3 GB on Qwen4-35B-A3B, and their graph's pool on top
#: ran a run out of memory.
MAX_TOKENS = 1024
#: graphs kept, the least recently used beyond them dropped
KEEP = 8


class _State:
    graphs: "OrderedDict[tuple, _Graph]" = OrderedDict()
    pools: dict = {}  # device -> the graphs' shared memory pool and capture stream
    pending: Optional[weakref.ref] = None  # the node of a replayed forward awaiting its backward
    off = False  # a capture ran out of memory


class _Token:
    """Lives as long as the autograd node of one replayed forward (``_State.pending``)."""


def _busy() -> bool:
    """Whether a replayed forward's backward can still run (its node is alive)."""
    return _State.pending is not None and _State.pending() is not None


class _Graph:
    """One input shape's forward and backward graphs over static buffers, in the shared pool."""

    def __init__(self, sample: tuple[torch.Tensor, ...], pool: Any,
                 side: torch.cuda.Stream, rule: Any = chunk_gdn_v2) -> None:
        # made, warmed up (as torch's capture asks) and captured on the one side stream every
        # capture uses (each stream would hold a cuBLAS workspace of its own), so autograd sees
        # its static inputs on the stream that captures them
        side.wait_stream(torch.cuda.current_stream())
        self.fwd = torch.cuda.CUDAGraph()
        self.bwd = torch.cuda.CUDAGraph()
        with torch.cuda.stream(side), torch.enable_grad():
            self.inputs = tuple(t.detach().clone().requires_grad_(True) for t in sample)
            for _ in range(2):
                out = rule(*self.inputs)
                torch.autograd.grad(out, self.inputs, torch.ones_like(out))
            del out
            with torch.cuda.graph(self.fwd, pool=pool, stream=side,
                                  capture_error_mode="thread_local"):
                self.out = rule(*self.inputs)
            self.grad_out = torch.empty_like(self.out)
            with torch.cuda.graph(self.bwd, pool=pool, stream=side,
                                  capture_error_mode="thread_local"):
                self.grads = torch.autograd.grad(self.out, self.inputs, self.grad_out)
        torch.cuda.current_stream().wait_stream(side)


class _Replay(torch.autograd.Function):
    """``chunk_gdn_v2`` on inputs already padded to the graph's shape, from its graphs."""

    @staticmethod
    def forward(ctx, graph: _Graph, *inputs: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        for static, x in zip(graph.inputs, inputs):
            static.copy_(x)
        graph.fwd.replay()
        ctx.graph = graph
        # dies with this node: right away where the call records none (no grad)
        ctx.token = token = _Token()
        _State.pending = weakref.ref(token)
        return graph.out.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        graph = ctx.graph
        if _State.pending is None or _State.pending() is not ctx.token:
            raise RuntimeError("Qwen4 GDN graph: a backward found another forward's state")
        graph.grad_out.copy_(grad)
        graph.bwd.replay()
        _State.pending = None
        return (None, *(g.clone() if need else None
                        for g, need in zip(graph.grads, ctx.needs_input_grad[1:])))


def _pad(x: torch.Tensor, length: int) -> torch.Tensor:
    """``x`` [B, S, ...] with zeros after its S positions up to ``length``."""
    extra = length - x.shape[1]
    return x if extra == 0 else F.pad(x, (0, 0) * (x.dim() - 2) + (0, extra))


def _capture(shape: tuple, inputs: tuple, length: int, rule: Any) -> Optional[_Graph]:
    """The graph of ``shape``, captured on ``inputs`` padded to ``length``; None (and the graphs
    off for the process) where the capture runs out of memory."""
    while len(_State.graphs) >= KEEP:
        _State.graphs.popitem(last=False)
    device = inputs[0].device
    pool = _State.pools.get(device)
    if pool is None:
        pool = _State.pools[device] = (torch.cuda.graph_pool_handle(),
                                       torch.cuda.Stream(device=device))
    try:
        graph = _Graph(tuple(_pad(t.detach(), length) for t in inputs), *pool, rule)
    except torch.OutOfMemoryError:
        _State.off = True
        clear()
        logger.info("Qwen4 GDN graphs off: their capture ran out of GPU memory; the gated delta "
                    "rule runs eagerly")
        return None
    _State.graphs[shape] = graph
    return graph


def chunk(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor,
          beta: torch.Tensor, rule: Any = chunk_gdn_v2) -> torch.Tensor:
    """``rule(query, key, value, g, beta)`` (``chunk_gdn_v2``), from a graph of its shape where one
    serves."""
    inputs = (query, key, value, g, beta)
    batch, seq = int(query.shape[0]), int(query.shape[1])
    length = -(-seq // CHUNK_SIZE) * CHUNK_SIZE
    if (_State.off or not query.is_cuda or batch * length > MAX_TOKENS
            or os.environ.get(GRAPHS_ENV, "1").strip().lower() in ("0", "false", "off", "no")
            or _busy() or torch.cuda.is_current_stream_capturing()):
        return rule(*inputs)
    shape = (rule, query.device, batch, length) + tuple(
        (tuple(t.shape[2:]), t.dtype) for t in inputs)
    graph = _State.graphs.get(shape)
    if graph is None:
        if not (torch.is_grad_enabled() and any(t.requires_grad for t in inputs)):
            return rule(*inputs)  # captured by a call that runs its backward too
        graph = _capture(shape, inputs, length, rule)
        if graph is None:
            return rule(*inputs)
    _State.graphs.move_to_end(shape)
    out = _Replay.apply(graph, *(_pad(t, length) for t in inputs))
    return out if length == seq else out[:, :seq]


def clear() -> None:
    """Drop every graph and their pool (their memory goes back to the allocator)."""
    _State.graphs.clear()
    _State.pools.clear()
    _State.pending = None
