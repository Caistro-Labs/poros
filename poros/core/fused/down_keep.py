"""The down linear's frozen output kept from block-major's forward pass for the rematerialization.

Block-major runs a layer's forward twice an update: once without gradients (the forward pass) and
again with them from the same saved input (the backward pass's rematerialization), so each frozen
GEMM runs twice on the same values. A layer whose MLP output is read by what follows it (Muse
Glimmer's post-FFN norm: ``fused.output_unused`` cannot skip it) can keep its down linear's frozen
output (bf16, ``[tokens, hidden]``) from the forward pass and hand it to the rematerialization: the
same input, the same GEMM, so the same bits, one GEMM fewer. Its LoRA term and everything else are
computed again as before.

``DownKeep`` holds them for one update, within a byte budget (the run's plan sizes it: what does
not fit is computed again, a layer at a time). The driver opens ``DownKeep.scope(g, "keep")``
around micro-batch ``g``'s forward pass of a block and ``scope(g, "use")`` around its
rematerialization; the fused MLP (``fused._mlp_forward``) asks ``slot`` for its call and reports
with ``done``. A layer graph (``layer_graphs``) keeps the output its capture computed, and a
rematerialization's graph reads one from a static input: ``keeping`` and ``taking`` say what a call
in the open scope would do. ``POROS_DOWN_KEEP=0`` keeps none.
"""

from __future__ import annotations

import contextlib
import os
from typing import Dict, Iterator, List, Optional, Tuple

import torch

_SCOPE: Optional[Tuple["DownKeep", int, str]] = None
#: inside a layer graph's capture: the list a call's ``slot`` returns ([] to record, [t] to read)
_CAPTURE: Optional[List[torch.Tensor]] = None


def enabled() -> bool:
    return os.environ.get("POROS_DOWN_KEEP", "1").strip().lower() not in ("0", "false", "off", "no")


class DownKeep:
    """One update's kept down outputs, by (MLP, micro-batch), within ``budget`` bytes."""

    def __init__(self, budget: int) -> None:
        self.budget = int(budget)
        self.held: Dict[Tuple[int, int], torch.Tensor] = {}
        self.bytes = 0
        self.kept = self.used = 0  # this run's counts (receipts)

    def clear(self) -> None:
        self.held.clear()
        self.bytes = 0

    @contextlib.contextmanager
    def scope(self, g: int, mode: str) -> Iterator[None]:
        global _SCOPE
        was, _SCOPE = _SCOPE, (self, g, mode)
        try:
            yield
        finally:
            _SCOPE = was

    def put(self, mlp: torch.nn.Module, g: int, t: torch.Tensor) -> None:
        n = t.numel() * t.element_size()
        if self.bytes + n <= self.budget:
            self.held[(id(mlp), g)] = t
            self.bytes += n
            self.kept += 1

    def take(self, mlp: torch.nn.Module, g: int, rows: int) -> Optional[torch.Tensor]:
        t = self.held.pop((id(mlp), g), None)
        if t is None:
            return None
        self.bytes -= t.numel() * t.element_size()
        if t.shape[0] != rows:  # another shape than this call's: computed again
            return None
        self.used += 1
        return t


def _rows(x: torch.Tensor) -> int:
    return x.numel() // x.shape[-1]


def keeping(mlp: torch.nn.Module) -> bool:
    """Whether a call of ``mlp`` in the open scope keeps its down output (the forward pass)."""
    return (_SCOPE is not None and _SCOPE[2] == "keep" and enabled()
            and bool(getattr(mlp, "_poros_keep_down", False)))


def taking(mlp: torch.nn.Module, rows: int) -> Optional[torch.Tensor]:
    """The kept down output a call of ``mlp`` on ``rows`` tokens in the open scope reads (the
    rematerialization), taken out of the store; None: it runs the GEMM."""
    if _SCOPE is None or _SCOPE[2] != "use" or not getattr(mlp, "_poros_keep_down", False):
        return None
    store, g, _ = _SCOPE
    return store.take(mlp, g, rows)


def slot(mlp: torch.nn.Module, x: torch.Tensor) -> Optional[List[torch.Tensor]]:
    """What ``fused.SwiGLUMLP`` gets as ``kept`` for this call (see its docstring)."""
    if _CAPTURE is not None and getattr(mlp, "_poros_keep_down", False):
        return _CAPTURE
    if keeping(mlp):
        return []
    t = taking(mlp, _rows(x))
    return None if t is None else [t]


def done(mlp: torch.nn.Module, kept: Optional[List[torch.Tensor]]) -> None:
    """After the call: a forward pass's computed output goes into the store."""
    if kept and kept is not _CAPTURE and keeping(mlp):
        store, g, _ = _SCOPE  # type: ignore[misc]
        store.put(mlp, g, kept[0])


@contextlib.contextmanager
def capturing(kept: List[torch.Tensor]) -> Iterator[None]:
    """A layer graph's capture: the MLP records its down output into ``kept`` (empty) or reads it
    from ``kept[0]`` (the graph's static input)."""
    global _CAPTURE
    was, _CAPTURE = _CAPTURE, kept
    try:
        yield
    finally:
        _CAPTURE = was


def offer(mlp: torch.nn.Module, t: torch.Tensor) -> None:
    """A forward pass's replay computed ``t`` (a graph's own buffer): a copy goes into the store,
    where the scope keeps and the budget allows."""
    if keeping(mlp):
        store, g, _ = _SCOPE  # type: ignore[misc]
        if store.bytes + t.numel() * t.element_size() <= store.budget:
            store.put(mlp, g, t.clone())
