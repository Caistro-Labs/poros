"""A MoE run saved before 1.0.5 recorded ``lora_target_modules: null``, which then meant its experts
alone; 1.0.5 reads null as the experts and the layers' linears. ``recorded_targets`` reads such a
run back as ``experts``, so its adapter loads, resumes and continues as it trained."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional


def recorded_targets(value: Any, folder: Optional[str | Path]) -> Any:
    """``value`` as the run recorded it; ``"experts"`` where it recorded none and the adapter in
    ``folder`` (or, for a run that stopped before its final save, its newest checkpoint) holds
    expert adapters alone: every key under an ``.adapter.`` module (``...mlp.adapter.*``, or a
    layer-routed family's ``...layers.N.adapter.*``); a layer adapter's keys end in ``.lora_A``."""
    if value is not None or folder is None:
        return value
    path = Path(folder) / "adapter_weights.pt"
    if not path.is_file():
        steps = sorted(Path(folder).glob("checkpoint-*/adapter_weights.pt"),
                       key=lambda p: int(p.parent.name.split("-")[-1])
                       if p.parent.name.split("-")[-1].isdigit() else -1)
        if not steps:
            return value
        path = steps[-1]
    try:  # the key names only: mmap reads no tensor data (no torch, a light install: unread)
        import torch

        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception:
        return value
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    keys = [str(k) for k in state] if isinstance(state, dict) else []
    return "experts" if keys and all(".adapter." in k for k in keys) else value
