"""A dense Qwen3.5's reference gated delta rule, replayed from CUDA graphs.

transformers' ``torch_chunk_gated_delta_rule`` is about a hundred small kernels forward and as many
backward at a few hundred tokens, so the host's time to launch them, not the GPU's to run them,
sets its cost: 14.3 ms a forward and backward at 285 tokens of Qwen3.8-27B's 48 heads on an RTX
4090, 2.5 ms replayed. ``install`` routes the module's calls through ``poros.moe.qwen4.gdn_graphs``
(one graph per input shape, rounded up to the rule's 64-token chunk), graphs of this same function:
they launch its kernels on the same shapes, so its outputs and gradients are the eager call's, bit
for bit. Kept apart from ``poros.core.linear_attention`` (the kernel's module), which a run on the
reference never imports. ``POROS_LINEAR_ATTENTION_GRAPHS=0`` keeps the rule eager.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

import torch
from torch import nn

#: ``POROS_LINEAR_ATTENTION_GRAPHS=0`` keeps the reference eager.
GRAPHS_ENV = "POROS_LINEAR_ATTENTION_GRAPHS"
CHUNK_SIZE = 64


class GraphedReference:
    """The rule as a dense Qwen3.5 module calls it, from a graph where the call is one a graph
    serves (no carried state, 64-token chunks, q/k l2-normalized, no packed rows, on CUDA); any
    other call goes to the function as before."""

    def __init__(self, orig: Callable[..., Any]) -> None:
        self.orig = orig

    def out(self, query, key, value, g, beta):  # the graphed function: five inputs, one output
        return self.orig(query, key, value, g, beta, use_qk_l2norm_in_kernel=True)[0]

    def __call__(self, query, key, value, g, beta, chunk_size=CHUNK_SIZE, initial_state=None,
                 output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        if (initial_state is None and not output_final_state and use_qk_l2norm_in_kernel
                and chunk_size == CHUNK_SIZE and query.is_cuda
                and kwargs.get("cu_seqlens") is None and graphs_on()):
            from poros.moe.qwen4.gdn_graphs import chunk

            return chunk(query, key, value, g, beta, rule=self.out), None
        return self.orig(query, key, value, g, beta, chunk_size=chunk_size,
                         initial_state=initial_state, output_final_state=output_final_state,
                         use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)


def graphs_on() -> bool:
    """Whether a call may replay a graph: not switched off (GRAPHS_ENV), and no saved-tensor
    hooks on (_saving_hooks)."""
    off = os.environ.get(GRAPHS_ENV, "1").strip().lower() in ("0", "false", "off")
    return not off and not _saving_hooks()


def _saving_hooks() -> bool:
    """Whether saved-tensor hooks are on (a non-reentrant checkpoint's forward or recompute: the
    sequential loop's). A graph's capture there would save other tensors in the forward than in
    its recompute, which the checkpoint refuses; such a call runs the rule as before."""
    top = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    return top is None or top(False) is not None


def install(model: nn.Module) -> bool:
    """Set ``GraphedReference`` on the transformers module each of ``model``'s Gated DeltaNet
    layer classes is defined in, where it names the rule; idempotent. True where the model has
    such layers."""
    mods = {type(m).__module__ for m in model.modules()
            if type(m).__name__.endswith("GatedDeltaNet")}
    for name in mods:
        hf = sys.modules.get(name)
        orig = getattr(hf, "torch_chunk_gated_delta_rule", None)
        if orig is not None and not isinstance(orig, GraphedReference):
            hf.torch_chunk_gated_delta_rule = GraphedReference(orig)
    return bool(mods)
