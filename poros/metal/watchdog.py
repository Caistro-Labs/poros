"""On one pool, too little memory looks like a slow machine, not an error.

A timer thread and not a check at each step boundary: a swapping step has no upper bound, so a check
there would run least when it is needed. What would hurt the machine sets ``fired``, and the loop
checkpoints and stops at its next step boundary. If no boundary comes in time, the process exits,
and the last periodic checkpoint is what ``poros runs continue`` goes on from. It reads and never
touches a tensor, so a run it does not stop is the same run. ``memory_guard=false`` turns it off.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from poros import metal
from poros.core.errors import EXIT_CODES, PorosDiskError, PorosOOMError
from poros.metal import machine

CRITICAL = 4  # kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical
# The figures below are the 16 GB reference's, and another Mac's are the same share of its memory.
REFERENCE_MEMORY = 16 * 2**30
# Swap is the whole machine's, and macOS moves a little aside by itself. Growth of 24, 26 and 51 MB
# left a run's peak where a run without it had it. At 483 and 740 MB the peak read 10% and 23% low.
SPILL_BYTES = 250_000_000
# What stops a run. Growth up to about 750 MB did no harm here. Swap lives on the boot disk whatever
# drive the run uses, so that disk has a floor too, the same on every Mac: it keeps the disk from
# filling, and whichever stop comes first stops the run.
SWAP_STOP_BYTES = 2_000_000_000
BOOT_STOP_BYTES = 3_000_000_000
BOOT_DATA = Path("/System/Volumes/Data")  # where the boot disk's writes go; "/" is sealed
INTERVAL_S = 5.0
STEP_WAIT_S = 600.0


def _share(figure: int, memory: int) -> int:
    return figure if memory == REFERENCE_MEMORY else round(figure * memory / REFERENCE_MEMORY)


def spill_bytes(memory: int) -> int:
    """Swap growth at which a run's memory figures read low, on a Mac with this memory."""
    return _share(SPILL_BYTES, memory)


def swap_stop_bytes(memory: int) -> int:
    """Swap growth that stops a run: an eighth of memory, 2 GB on 16 GB."""
    return _share(SWAP_STOP_BYTES, memory)


def boot_stop_bytes(memory: int) -> int:
    """The boot disk's floor, 3 GB on any Mac: a larger one would stop a large Mac whose disk
    simply has less free than its share of memory, before any swap grew."""
    return BOOT_STOP_BYTES


def this_memory() -> int:
    """This Mac's memory as every plan reads it, the reference's if it cannot be read."""
    return metal.memory_bytes() or REFERENCE_MEMORY


def _boot_free() -> int:
    return shutil.disk_usage("/").free


class Watchdog:
    def __init__(self, guard: bool = True, since: Optional["Watchdog"] = None,
                 saved: Callable[[], bool] = lambda: True):
        """``since``: the guard of the run's pass before this one, whose start and peak are this
        one's. ``saved``: whether the run has a checkpoint to go on from."""
        self.fired = threading.Event()
        self.why = ""  # what fired it, as the start of a sentence
        self._guard, self._saved = guard, saved
        self._stopped = threading.Event()
        memory = this_memory()
        self.swap_stop, self.boot_stop = swap_stop_bytes(memory), boot_stop_bytes(memory)
        now = machine.swap_used()
        self._swap_start = now if since is None else since._swap_start
        self._swap_peak = now if since is None else max(since._swap_peak, now)
        threading.Thread(target=self._watch, name="poros-watchdog", daemon=True).start()

    @property
    def swap_growth(self) -> int:
        """Bytes swap grew by in this run. At ``spill_bytes``, its memory figures read low."""
        return self._swap_peak - self._swap_start

    @property
    def live(self) -> bool:
        return not self._stopped.is_set()

    def stop(self) -> None:
        self._swap_peak = max(self._swap_peak, machine.swap_used())
        self._stopped.set()

    def _over(self) -> str:
        if machine.pressure() == CRITICAL:
            return "This Mac ran out of memory"
        if self.swap_growth > self.swap_stop:
            return f"Swap grew by {self.swap_growth / 1e9:.1f} GB"
        if (free := _boot_free()) < self.boot_stop:
            return f"The boot disk, where swap lives, fell to {free / 1e9:.1f} GB free"
        return ""

    def _watch(self) -> None:
        while not self._stopped.wait(INTERVAL_S):
            self._swap_peak = max(self._swap_peak, machine.swap_used())
            self.why = self._over() if self._guard else ""
            if self.why:
                self.fired.set()
                if not self._stopped.wait(STEP_WAIT_S):
                    print(
                        f"{self.why}, and the step did not finish. "
                        f"{_next_steps(self.why, self._saved())}",
                        file=sys.stderr,
                        flush=True,
                    )
                    os._exit(EXIT_CODES["E_OOM"])
                return


def _next_steps(why: str, saved: bool = True) -> str:
    first = "Free some space on it" if why.startswith("The boot disk") else "Close other apps"
    if not saved:  # nothing for `runs continue` to go on from
        return (f"{first}, then start the run again. If it stops again, use a shorter --seq-len or "
                "a lower --rank. memory_guard=false turns this check off.")
    return (
        f"{first}, then `poros runs continue`. If it stops again, start a new run with a shorter "
        "--seq-len or a lower --rank, since a run keeps its settings. memory_guard=false turns "
        "this check off."
    )


def has_checkpoint(trainer: Any) -> bool:
    """Whether the run has a checkpoint `poros runs continue` goes on from."""
    try:
        return bool(trainer._own_checkpoints())
    except Exception:  # noqa: BLE001 -- the advice never hides the stop
        return False


def checkpoint_first(trainer: Any) -> None:
    """Keep the run if that is safe: not onto a boot disk already under its floor, and a disk that
    cannot take it leaves the last checkpoint standing. The stop is what the user needs to hear."""
    from poros.metal import store

    on_boot = store._same_disk(Path(trainer.config.output_dir), BOOT_DATA)
    if on_boot and _boot_free() < boot_stop_bytes(this_memory()):
        return
    try:
        trainer._save_checkpoint()
    except PorosDiskError:
        pass


def is_cap_oom(exc: BaseException) -> bool:
    """torch's MPS allocator refusing an allocation past its cap (its plain RuntimeError, which
    names the cap: "max allowed"), not a command buffer that failed for want of memory."""
    return not _is_torch_oom(exc) and "MPS backend out of memory" in str(exc)


def _is_torch_oom(exc: BaseException) -> bool:
    import torch

    return isinstance(exc, torch.OutOfMemoryError)


def is_mps_oom(exc: BaseException) -> bool:
    """Both forms torch raises on ``mps``: the allocator's plain RuntimeError, and
    OutOfMemoryError from a failed command buffer, which arrives at the next sync."""
    import torch

    return isinstance(exc, torch.OutOfMemoryError) or "MPS backend out of memory" in str(exc)


# torch's MPS allocator refused one allocation past its cap (the high watermark times the GPU's
# working set): a fixed limit that closing other apps does not move, so its remedy is a shorter
# row, or the chunked long-row paths where the run left one whole.
CAP_WHY = "This run hit this Mac's fixed GPU memory cap and stopped"
CAP_SHORTER = "Start a fresh run with a shorter --seq-len"
CAP_LONGEST = " (the plan allows up to {seq:,} tokens on this Mac)"
CAP_MEASURED = " (measured training on a Mac of this class succeeded at {seq:,} tokens)"
CAP_CHUNKED = ", or with mac_long_rows: true to run attention and loss in chunks where supported"


def _cap_remedy(trainer: Any) -> str:
    """What a run that hit the allocator's cap can do: a shorter row (the longest the check allows
    here, where it can say), and the chunked paths where this run computed one of them whole."""
    words = CAP_SHORTER
    try:
        from poros.metal.plan import longest_here

        seq, measured = longest_here(trainer.config)
        if seq:
            words += (CAP_MEASURED if measured else CAP_LONGEST).format(seq=seq)
    except Exception:  # noqa: BLE001 -- the remedy stands without the figure
        pass
    ran = (getattr(trainer.config, "ran_compute", None) or {}).get("mac_long_rows") or {}
    could = set(ran.get("true_chunks") or ())  # what mac_long_rows: true would chunk here
    whole = [k for k, v in (("attention", "eager"), ("loss", "whole"))
             if ran.get(k) == v and k in could]
    return words + (CAP_CHUNKED if whole else "") + "."


def oom_error(trainer: Any, why: str = "This Mac ran out of memory",
              exc: Any = None) -> PorosOOMError:
    """The error for a Mac out of memory, or nearly. No block_size advice: halving it does not
    relieve one shared pool. ``exc``: torch's own error; where it is the allocator refusing past
    its cap (``is_cap_oom``) the remedy is a shorter row, never closing other apps. A failed
    command buffer (the machine short of memory) keeps the words that say to free some."""
    import torch

    trainer.optimizer.zero_grad(set_to_none=True)
    trainer._release_retained_forward_blocks()
    torch.mps.empty_cache()
    if exc is not None and is_cap_oom(exc):
        return PorosOOMError(f"{CAP_WHY} at step {trainer.global_step}.",
                             remediation=_cap_remedy(trainer))
    return PorosOOMError(f"{why} at step {trainer.global_step}.",
                         remediation=_next_steps(why, has_checkpoint(trainer)))
