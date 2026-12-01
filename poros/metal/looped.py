"""A looped decoder's own ops on the Mac (Inkling 2 Mini, poros.moe.inkling2), where MPS has no
deterministic kernel for them.

The family takes rows with ``gather`` twice: the relative-position bias picks each key's
bias-by-distance profile, and the router picks the chosen experts' scores. ``gather``'s
backward is a scatter-add, which torch 2.15 on MPS refuses under deterministic algorithms
(``scatter_reduce_mps does not have a deterministic implementation``: measured on the 16 GB M4,
lc101-41-inkmps). Here each of the two computes its forward as the family does, on the device,
and its backward as torch's own (``zeros.scatter_add_(dim, index, grad)``) on the CPU, whose
kernel is deterministic, then copies the gradient back. The same op on the same values, so the
same bits: on the CPU the path is torch's own, and the Mac's CPU double is held to the family's
visits bit for bit through it (tests/metal/test_looped.py). Every other op of the family runs as
it is (depthwise conv1d and unfold repeated bit for bit on MPS at the real model's sizes).
"""

from __future__ import annotations

import types
from typing import Tuple

import torch
from torch import nn
from torch.autograd.function import once_differentiable


class _Gather(torch.autograd.Function):
    """``x.gather(dim, index)``, its VJP torch's own scatter-add, computed on the CPU."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
        ctx.shape, ctx.dim = x.shape, dim
        ctx.save_for_backward(index)
        return x.gather(dim, index)

    @staticmethod
    @once_differentiable
    def backward(ctx, g: torch.Tensor):
        (index,) = ctx.saved_tensors
        out = torch.zeros(ctx.shape, dtype=g.dtype, device="cpu").scatter_add_(
            ctx.dim, to_cpu_index(index), g.to("cpu"))
        return out.to(g.device), None, None


def to_cpu_index(index: torch.Tensor) -> torch.Tensor:
    """``index`` on the CPU, its broadcast dimensions (size over 1, stride 0: the bias's heads,
    expanded from one distance table) copied once and expanded again there, so the copy is the
    table's size, not the heads' times it. The same values, so the same scatter."""
    narrow = index
    for dim in range(index.dim()):
        if index.size(dim) > 1 and index.stride(dim) == 0:
            narrow = narrow.narrow(dim, 0, 1)
    return narrow.to("cpu").expand(index.shape)


def gather(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """``x.gather(dim, index)`` whose backward MPS can run under deterministic algorithms."""
    if not torch.is_grad_enabled() or not x.requires_grad:
        return x.gather(dim, index)
    return _Gather.apply(x, dim, index)


def _relative_position_bias(self, hidden: torch.Tensor, distance: torch.Tensor,
                            position_ids: torch.Tensor) -> torch.Tensor:
    """``modeling.RelativePositionBias.forward``, its gather this module's."""
    rel = self.linear(hidden).view(*hidden.shape[:-1], self.num_heads, -1)
    rel = self.norm(rel, position_ids)
    logits = (rel @ self.proj).transpose(1, 2)  # [batch, heads, q, extent]
    index = distance.clamp(0, self.rel_extent - 1).expand(*logits.shape[:2], -1, -1)
    bias = gather(logits, -1, index)
    return bias.masked_fill((distance < 0) | (distance >= self.rel_extent), 0.0)


def _router(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``modeling.TopKRouter.forward``, its gather this module's."""
    flat = hidden.float().reshape(-1, self.hidden_dim)
    logits = torch.nn.functional.linear(flat, self.weight)
    scores = torch.sigmoid(logits)
    index = torch.topk(
        scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False
    ).indices
    weights = gather(scores, 1, index)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    return logits, weights * self.routed_scaling_factor, index


def install(model: nn.Module) -> int:
    """Give every relative-position bias and router of a looped decoder (poros.moe.inkling2)
    this module's gather; returns how many modules took it. Other models have neither."""
    from poros.moe.inkling2.modeling import RelativePositionBias, TopKRouter

    done = 0
    for module in model.modules():
        if isinstance(module, RelativePositionBias):
            module.forward = types.MethodType(_relative_position_bias, module)
            done += 1
        elif isinstance(module, TopKRouter):
            module.forward = types.MethodType(_router, module)
            done += 1
    return done
