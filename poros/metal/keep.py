"""What a dense run that streams from the drive keeps on the device beside the layer it computes.

An update reads every streamed layer twice, going up and coming back, and runs a layer's forward
twice, once to reach the loss and once to rebuild its graph. In the room the plan leaves on this
Mac (``poros.metal.table.keep_gb``) a family in ``table.KEEPING`` keeps, in this order:

* frozen products (``Nf4Linear.keeps``): the bf16 output of a layer's matrices from the forward
  pass, which the recompute takes instead of decoding and multiplying again. The widest inputs
  first: a product costs its input's width, and holds only its output's. They cost a few bytes
  a second saved at short rows and most of the room at long ones;
* layers (``FileLayers.keep``): their packed bytes, read once a run. Spread evenly among the
  streamed ones, so the reader works through them. The first and the last are never kept: the
  order turns there, so each is read once an update anyway.

Neither changes a value: a kept product is what the same matrix gave the same input, a kept layer
is the same bytes. What ran is ran_compute's ``mac_kept``.
"""

from __future__ import annotations

import fcntl
import sys
from functools import partial
from typing import Any

import torch

from poros.metal.nf4 import Nf4Linear


def products(layers: list[list[Nf4Linear]], tokens: int, room: float) -> tuple[list, float]:
    """(the matrices whose products fit ``room`` bytes at ``tokens`` a pass, what they hold): the
    widest inputs of every layer first."""
    kept, held = [], 0
    every = sorted((-m.in_features, i, j) for i, ms in enumerate(layers) for j, m in enumerate(ms))
    for _, i, j in every:
        size = 2 * tokens * layers[i][j].out_features
        if held + size > room:
            break
        kept.append(layers[i][j])
        held += size
    return kept, held


def spread(count: int, layers: int) -> list[int]:
    """``count`` of ``layers`` layers, evenly among those between the first and the last; every
    layer where all of them fit."""
    if count >= layers:
        return list(range(layers))
    inner = layers - 2
    count = min(count, inner)
    return [1 + (2 * i + 1) * inner // (2 * count) for i in range(count)]


def _same_input(linears: list[Nf4Linear], seen: dict, layer: torch.nn.Module, args: tuple) -> None:
    """Before a layer runs: its kept products belong to the input its forward pass had. A recompute
    of any other input (another pass ran in between) computes them again."""
    at = args[0].data_ptr()
    if not torch.is_grad_enabled():
        seen["at"] = at
    elif seen.get("at") != at:
        for linear in linears:
            linear.kept = None


def _past_the_file_cache(*files: Any) -> None:
    """Read what this run streams past macOS's file cache. The run holds what it reads again itself;
    the cache would only push other apps' memory to swap for layers it drops before their next read
    (Muse Glimmer on the 16 GB M4, 128 tokens: 11.0 s an update through it, 8.6 s past it)."""
    if sys.platform == "darwin":
        for file in files:
            fd = getattr(getattr(file, "file", file), "fd", None)  # FileRows, or the file itself
            if fd is not None:
                fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)


def install(trainer: Any) -> None:
    """Make ``trainer``'s run keep what fits this Mac, from its first block on (``_keep``)."""
    manager = trainer.block_manager
    if getattr(manager.source, "slot", None) is not None:  # the SSD store: RAM holds every layer
        _past_the_file_cache(manager.source.source.file, getattr(trainer._get_lm_head(), "rows", 0))
        manager.scores_a_layer_once = True  # a group of held-out rows a read, not one
    manager.at_first_use, manager.kept_for = partial(_keep, trainer), 0


def resize(trainer: Any) -> None:
    """``train(seq_len=)`` after a pass at a shorter length: what that one kept filled the room
    these rows need, so it is let go and sized again at the next first block."""
    manager = trainer.block_manager
    if not 0 < getattr(manager, "kept_for", 0) < _rows(trainer)[1] * trainer.config.max_seq_length:
        return
    for linears in manager._linears:
        for linear in linears:
            linear.keeps, linear.kept = 0, None
    if kept := getattr(manager.source, "kept", None):
        kept.clear()
        if trainer.device.type == "mps":
            torch.mps.empty_cache()
    manager.at_first_use = partial(_keep, trainer)


def _rows(trainer: Any) -> tuple[Any, int]:
    """(the run's config, the rows a pass of it holds): a config that names no pairs, where a
    script hands them over itself, says one row, and the pass has shown two."""
    from poros.metal.longrow import rows_per_pass

    cfg, seen = trainer.config, trainer.compute.pass_rows()
    if seen > (rows := rows_per_pass(cfg)):
        return cfg.model_copy(update={"per_device_batch_size": seen}), seen
    return cfg, rows


def _keep(trainer: Any) -> None:
    """At the run's first block: at the length it then has (``train(seq_len=)``), and once a resume
    has read its checkpoint: Adam's state passes through memory three times on its way in, and
    beside the kept layers that pushed 2 GB to swap."""
    from poros import metal
    from poros.metal import table

    manager, (cfg, rows) = trainer.block_manager, _rows(trainer)
    room, tokens = table.keep_gb(cfg, metal.device_class()) * 1e9, cfg.max_seq_length * rows
    kept, held = products(manager._linears, tokens, room)
    first, manager.kept_for = not manager.kept_for, tokens
    for linear in kept:
        linear.keeps = tokens
    if first:
        for (_, layer), linears in zip(manager.transformer_layers, manager._linears):
            layer.register_forward_pre_hook(partial(_same_input, linears, {}))
    said = {"products": len(kept), "of": sum(map(len, manager._linears)),
            "products_gb": round(held / 1e9, 2)}
    size = getattr(manager.source, "slot", None)
    if size is not None:
        count = int((room - held) // size.numel())
        said["layers"] = manager.keep(spread(count, manager.num_layers))
        if manager.source.fallback_reason:
            said["fallback"] = manager.source.fallback_reason
    trainer.compute.note(mac_kept=said)
