"""What a CUDA graph's capture reads beside its input tensors.

A capture records the kernels one call launched, and any later call that finds the graph replays
them, whatever has changed since: a second run in the same process too. So whatever chooses a
kernel or a constant during the call belongs in the graph's key, or the call must not replay. The
caches that key on these: ``poros.core.fused.layer_graphs`` (dense layers) and
``poros.moe.qwen4.layer_graphs``. A new switch read inside a layer's forward goes in theirs.
"""

from __future__ import annotations

import torch
from torch import nn


def process() -> tuple:
    """torch's own switches, held for the whole process: deterministic algorithms (cuDNN's and
    SDPA's choices go with them: ``enforce_determinism``) and TF32 products."""
    return torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32


def settings(module: nn.Module) -> tuple:
    """The plain numbers, names and flags ``module`` and its submodules hold (epsilons, head
    counts, scales, activations): constants of the kernels a call launches, which two models of
    one shape need not share. A layer's own index is no setting."""
    return tuple((name, type(m).__name__, tuple(sorted(
        (k, v) for k, v in vars(m).items() if isinstance(v, (bool, int, float, str))
        and not k.startswith("_") and k not in ("training", "layer_idx"))))
        for name, m in module.named_modules())
