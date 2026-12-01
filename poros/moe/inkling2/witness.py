"""Every visit's forward output against its recompute in the backward, bit for bit, on every step.

The CUDA counterpart of ``poros.metal.witness.RematWitness`` for a decoder that runs as visits
(``poros.moe.inkling2.visits``): on for a run of a carried MoE family Poros has not validated
(``poros.core.arch_registry.asserted_moe_types``), where it is the one check that covers the
whole model at every step (the on-card check before the run may cover a slice only). Off for a
validated family, whose run is unchanged.

What it keeps: a reference to each training forward's visit outputs (the new hidden state and the
block states it appends), keyed by (layer, pass). They are the next visits' inputs, which those
visits' ``JITVisitFunction`` saves until their backward anyway, so holding them costs no copy;
what it adds is that a visit's outputs live from its successor's backward to its own recompute,
in reverse order, so at most one visit's outputs beyond what autograd holds (one hidden state
and the block states it appends: 2.4 MB a tensor at 512 tokens of Inkling 2 Mini in bf16, 19 MB
at 4,096), and the last visit's.

What it compares: when the visit's backward recomputes it, each recomputed output against the
kept one, as integers of the same width (bits, not values: a NaN equals itself and -0 differs
from 0), with one elementwise compare and a reduction on the device, no host sync. The flags are
read once a step, after the step's loss is read (``check``), before the update. A difference stops
the run with ``E_STEP_CHECK`` and names the first visit (layer and pass) that differed.

It reads tensors and changes none, draws no random number and records nothing in autograd.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

_AS_INT = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    if not t.is_floating_point():
        return t
    return t.contiguous().view(_AS_INT[t.element_size()])


class VisitWitness:
    """``visits_per_forward``: how many visits a training forward runs (the schedule's length):
    an update's compared visits must be that many times its forwards, or the step fails.
    ``note(**ran)``: where the number compared each update is recorded (``ran_compute``)."""

    def __init__(self, events: Callable[[], Any], output_dir: str, visits_per_forward: int,
                 note: Optional[Callable[..., None]] = None,
                 remats_per_forward: int = 0) -> None:
        self._events, self.output_dir = events, Path(output_dir)
        self.visits_per_forward, self._note = int(visits_per_forward), note
        # the expert rematerializations a training forward's backward runs (one per MoE block
        # a visit runs), each compared by ``saw_remat``
        self.remats_per_forward = int(remats_per_forward)
        self.forwards = self.compared = self.mismatches = 0
        self._kept: Dict[Tuple[int, ...], Tuple[torch.Tensor, ...]] = {}
        self._flags: List[Tuple[Tuple[int, ...], str, torch.Tensor]] = []
        # this update's: training forwards begun, visits kept, recomputes with nothing kept
        self._passes = self._expected = 0
        self._missing: List[Tuple[int, ...]] = []
        self.last_compared: Optional[int] = None

    def saw(self, key: Any, outs: Sequence[torch.Tensor], recompute: bool) -> None:
        """A visit ran: a training forward (kept), or its backward's recompute (compared). A
        recompute whose forward was not kept is a gap, which fails the step (``check``)."""
        # (layer, pass), and the micro-batch where an update runs visit-major: then every
        # micro-batch's forward is under way at once, each visit kept apart
        visit = tuple(int(part) for part in key.tag)
        if not recompute:
            if key.position == 0:  # a new forward: what an unfinished one kept goes
                if not getattr(key, "micro", None):  # (one at a time, or the update's first)
                    self._kept.clear()  # (its visits, never compared, fail this update)
                self._passes += 1
            self._kept[visit] = tuple(o.detach() for o in outs)
            self.forwards += 1
            self._expected += 1
            return
        kept = self._kept.pop(visit, None)
        if kept is None:
            self._missing.append(visit)
            return
        with torch.no_grad():
            flags = [torch.ones((), dtype=torch.bool, device=outs[0].device)
                     if len(kept) != len(outs) else torch.zeros((), dtype=torch.bool,
                                                                 device=outs[0].device)]
            for a, b in zip(kept, outs):
                if a.shape != b.shape or a.dtype != b.dtype:
                    flags.append(torch.ones((), dtype=torch.bool, device=b.device))
                else:
                    flags.append(_bits(a).ne(_bits(b)).any())
            differs = torch.stack(flags).any()
        self._flags.append((visit, "visit outputs", differs))

    def saw_remat(self, visit: Any, forward: torch.Tensor, remat: torch.Tensor) -> None:
        """A visit's expert function evaluated its experts a second time in the backward (the
        evaluation the gradients come from, ``poros.moe.modules._ManagedExpertFunction``):
        compared, bit for bit, with that function's own evaluation in the visit's recompute,
        which the visit's outputs carry to the forward's (``saw``)."""
        with torch.no_grad():
            if forward.shape != remat.shape or forward.dtype != remat.dtype:
                differs = torch.ones((), dtype=torch.bool, device=remat.device)
            else:
                differs = _bits(forward).ne(_bits(remat)).any()
        self._flags.append((tuple(int(part) for part in visit), "expert rematerialization",
                            differs))

    def mark(self) -> tuple:
        """Where this update's counts stand, for ``rewind``."""
        return (self._passes, self._expected, self.forwards, len(self._flags),
                len(self._missing))

    def rewind(self, mark: tuple) -> None:
        """Forwards run since ``mark`` are given up before any of them was compared (an update
        that will run again another way): their counts and kept outputs go; what came before
        stays."""
        self._passes, self._expected, self.forwards, flags, missing = mark
        del self._flags[flags:], self._missing[missing:]
        self._kept.clear()

    def drop_kept(self) -> None:
        """Let go of the kept forward outputs (an update's passes ended, or a pass stopped):
        what was never compared still counts against this update."""
        self._kept.clear()

    def abandon(self) -> None:
        """A pass failed and its update is given up (``poros.Run`` discards it): nothing of it
        is kept, compared or counted."""
        self._kept.clear()
        self._flags.clear()
        self._missing.clear()
        self._passes = self._expected = 0

    def remove(self) -> None:
        self.abandon()

    def check(self, step: int, loss: float) -> None:
        """Right after the step's loss read, before its update: ``E_STEP_CHECK`` where a visit's
        recompute differed from its forward."""
        from poros.core import checkpoints
        from poros.core.errors import PorosStepCheckError
        from poros.core.events import PorosEvent

        differing: List[Tuple[int, ...]] = []
        compared = len(self._flags)
        kinds: List[str] = []
        if self._flags:
            visits, what, flags = zip(*self._flags)
            hits = torch.stack(flags).tolist()
            differing = [v for v, hit in zip(visits, hits) if hit]
            kinds = [k for k, hit in zip(what, hits) if hit]
            self.compared += len(visits)
            self.mismatches += len(differing)
            self._flags.clear()
        expected = self._passes * (self.visits_per_forward + self.remats_per_forward)
        missing, self._missing = self._missing, []
        # no training forward seen at all: nothing of the update was compared (a gradient with
        # no visit behind it, or counts given up), which fails as a count too short does
        unseen = self._passes == 0
        short = (unseen or compared < expected
                 or self._expected < self._passes * self.visits_per_forward or bool(missing))
        self._passes = self._expected = 0
        self._kept.clear()
        if compared != self.last_compared and self._note is not None:
            self._note(visit_witness_compared_per_update=compared)
        self.last_compared = compared
        if not differing and not short:
            return
        first = (differing or missing or [None])[0]
        record = {"mismatches": self.mismatches, "compared": compared, "expected": expected,
                  "missing_visits": [{"layer": v[0], "pass": v[1]} for v in missing],
                  "first_layer": first[0] if first else None,
                  "first_visit": {"layer": first[0], "pass": first[1]} if first else None,
                  "first_check": (kinds[0] if kinds else "missing" if missing
                                  else "no forward" if unseen else "fewer than expected"),
                  "step": step + 1, "nonfinite_loss": not math.isfinite(loss)}
        events: Optional[Any] = self._events()
        if events is not None:
            events.emit(PorosEvent(event_type="error", step=step,
                                   data={"code": PorosStepCheckError.code, "witness": record}))
        saved = checkpoints.list_checkpoints(self.output_dir)
        kept = f"Nothing after step {saved[-1][0] + 1} was kept." if saved else "Nothing was kept."
        raise PorosStepCheckError(  # RematWitness's words, the same check
            f"A check on step {step + 1} failed, so this run stopped. {kept}",
            remediation=(
                "`poros runs continue` goes on from there." if saved else "Start the run again."
            ),
            witness=record,
        )
