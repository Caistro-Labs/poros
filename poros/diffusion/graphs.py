"""A resident denoiser's forward and backward captured once as CUDA graphs
(``torch.cuda.make_graphed_callables``) and replayed every step: the same kernels on the same
values, without Python launching each one, so a resident step runs faster and trains the same
adapter. One graph per input layout (shapes, dtypes and the call's other values); a layout the
capture refuses (a host sync inside the model, say) runs as before, eagerly."""

from __future__ import annotations

import logging

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

logger = logging.getLogger(__name__)


class _Call(torch.nn.Module):
    def __init__(self, net, leaves, spec, slots):
        super().__init__()
        self.net, self.leaves, self.spec, self.slots = net, leaves, spec, slots

    def forward(self, *tensors):
        leaves = list(self.leaves)
        for i, t in zip(self.slots, tensors, strict=True):
            leaves[i] = t
        out = self.net(**tree_unflatten(leaves, self.spec))
        return out[0] if isinstance(out, tuple) else out.sample


class Graphed:
    """``graphed(**kwargs)`` returns ``(prediction,)`` as ``net(**kwargs)`` would; ``forward`` is
    the net's, for its signature. ``layouts`` caps the graphs kept (each holds one step's
    activations)."""

    def __init__(self, net, layouts=2):
        self.net, self.forward, self.layouts = net, net.forward, layouts
        self.graphs, self.refused = {}, None

    def __call__(self, **kwargs):
        leaves, spec = tree_flatten(kwargs)
        slots = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor)]
        key = (spec, tuple((tuple(x.shape), x.dtype, x.device, x.requires_grad)
                           if isinstance(x, torch.Tensor) else x for x in leaves))
        graph = self.graphs.get(key)
        if graph is None:
            if self.refused or len(self.graphs) >= self.layouts:
                return self.net(**kwargs)
            call = _Call(self.net, leaves, spec, slots)
            try:
                graph = torch.cuda.make_graphed_callables(call, tuple(leaves[i] for i in slots))
            except Exception as exc:  # noqa: BLE001 -- the model cannot be captured: eager
                self.refused = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("CUDA graphs off for this run, the step runs eagerly: %s",
                               self.refused)
                torch.cuda.synchronize()
                return self.net(**kwargs)
            self.graphs[key] = graph
        return (graph(*(leaves[i] for i in slots)),)
