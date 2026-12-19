"""ExpertBlockManager: expert-granular residency for MoE training.

Owns movement of quantized expert slabs between the host-side ExpertStore
(workstream B) and the compute device, under the dense engine's residency
discipline (poros/core/residency.py): a static schedule, a look-ahead
window, LRU eviction under a byte capacity, and bit-exact backward
rematerialization from immutable host slabs.

Guarantees:

- Static, router-independent schedule. Per MoE layer, slices stream in
  fixed ascending expert order; a training micro-batch saturates the route
  union, so the transfer pattern is identical every step.
- Bitwise rematerialization. Host slabs are the immutable source of truth,
  so a slice re-ensured after eviction is bit-identical (torch.equal) to
  its previous instance. Backward simply calls ensure again, in reverse
  layer order -- that loop lives in the caller; this manager is
  autograd-agnostic.
- No approximation, ever. ensure never drops, substitutes, or approximates
  a requested key; a key that cannot be made resident is a hard error,
  never a silent skip.
- Exact accounting. bytes_transferred counts every host-to-device slab
  byte, including rematerializations (feeds G-BYTES).

RNG: slab movement is a pure byte copy and consumes no RNG, so the INV-1
save/restore of poros/core/blockwise.py needs no hook here. Dropout in the
MoE path lives in the resident adapters (workstream B), which own their
RNG discipline.
"""

from __future__ import annotations

import functools
import os
import threading
from collections import OrderedDict, deque
from collections.abc import Sequence
from itertools import groupby
from operator import itemgetter

import torch

from poros.moe.contracts import ExpertKey, ExpertResidency, ExpertStore

__all__ = ["COPY_AHEAD_ENV", "COPY_AHEAD_LOOPED", "ExpertBlockManager", "copy_ahead_bound"]


# host_runs answers kept: a pass asks for each layer's slabs (and the subsets a layer lacked), so a
# few hundred cover a model; older ones are recomputed when asked again.
_RUNS_KEPT = 512

#: The bound a looped decoder's residency runs with (``ExpertBlockManager(copy_ahead=...)``, set by
#: ``poros.moe.prepare.prepare_moe``): bulk copies (one device buffer each, a layer's slabs) the
#: host may queue ahead of the compute stream. An evicted slab the compute stream has still to read
#: is freed with ``record_stream`` and its memory is reused only once that work has run; the copy
#: stream has its own allocator pool, so a host running N layers ahead holds about N freed layer
#: buffers there, reserved and unusable by the compute stream, and the expert cache's sizing
#: (``poros.sss.tune.grow_expert_cache``) reads them as the run's peak. Inkling 2 Mini's fused
#: experts with a one-layer cache, 16 GB free on an RTX 4090: 5.74 GiB reserved on the copy stream
#: for 0.98 GiB allocated, the cache left at its floor, 27.0 s an update; bounded at 2: 2.17 GiB,
#: a 2.91 GiB cache, 19.3 s, the same adapter bytes. Other families run unbounded (0). Only a
#: residency with a CUDA copy stream is bounded: elsewhere every copy completes on return.
COPY_AHEAD_LOOPED = 2
#: Read only where a bound was asked for (the looped decoder's): N >= 1 bounds it at N, 0 turns it
#: off (for measurements). A residency asked for none runs unbounded, the variable set or not, as
#: released.
COPY_AHEAD_ENV = "POROS_MOE_COPY_AHEAD"
#: ``boundary_room``: whole layers at most, and the bytes left for the optimizer step's and the
#: next forward's first transients beside them
BOUNDARY_LAYERS = 6
BOUNDARY_ALLOWANCE = 1 << 30
#: ``POROS_MOE_BOUNDARY_PREFETCH=0`` turns the copies at an update's end off (for measurements)
BOUNDARY_ENV = "POROS_MOE_BOUNDARY_PREFETCH"


def copy_ahead_bound(asked: int) -> int:
    """The bound a residency asked for ``asked`` runs with: 0 where none was asked for, whatever
    ``COPY_AHEAD_ENV`` says; else the variable where it is set to a whole number (0: off), else
    ``asked``."""
    asked = max(int(asked), 0)
    if asked == 0:
        return 0
    said = os.environ.get(COPY_AHEAD_ENV, "").strip()
    if said:
        try:
            return max(int(said), 0)
        except ValueError:
            pass
    return asked


def _locked(method):
    """``method`` under the residency's lock: a backward on a worker thread
    (poros.train.block_major._backward_overlapped) and the host's rematerialization may both ask
    for slabs."""
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


def _capturing(device: torch.device) -> bool:
    """Whether ``device``'s current stream is capturing a CUDA graph."""
    with torch.cuda.device(device):
        return bool(torch.cuda.is_current_stream_capturing())


def runs_from_source(source, on_device_stream: bool) -> bool:
    """Whether ``source``'s slabs are copied to the device a request at a time (one buffer, one
    event): a streaming source that keeps a host cache (the SSD store with ``store_options:
    {cache: ...}``), where reads are RAM copies and per-slab bookkeeping sets the pace, on a
    device with a copy stream. Without the cache an SSD store's reads wait on the disk, which
    hides that bookkeeping, and one buffer a request would only hold more VRAM reserved
    (Qwen3-30B-A3B, path efficient: 8.88 GiB against 8.33), so each slab lands on its own. A
    host-RAM source has its own runs (``host_runs``)."""
    from poros.sss.source import RamSource

    return (on_device_stream and source is not None and not isinstance(source, RamSource)
            and bool(getattr(source, "host_cache", False)))


class _TransferEngine:
    """Host-to-device movement of one expert slab, behind one small seam.

    CPU: ``load_slice`` is synchronous, so a transfer is complete on return
    and ``wait`` is a no-op -- the stream machinery's correct degenerate
    case. CUDA: the copy runs on a dedicated side stream so look-ahead
    transfers overlap compute; one event per key orders the compute stream
    after the copy, and the slab is ``record_stream``-ed against the
    default stream, mirroring the dense engine's INV-2 cross-stream safety
    rule (poros/core/residency.py).
    """

    def __init__(self, store: ExpertStore, device: torch.device, copy_ahead: int = 0) -> None:
        self._store = store
        self._device = device
        self._events: dict[ExpertKey, torch.cuda.Event] = {}
        self._marks: deque = deque()  # the compute stream's progress at each bulk copy
        # host_runs per key list (the slabs never move), the most recent _RUNS_KEPT of them
        self._runs: OrderedDict[tuple, list | None] = OrderedDict()
        self._waited: tuple | None = None  # (event, stream) the last wait ordered
        self._stream: torch.cuda.Stream | None = None
        if device.type == "cuda" and torch.cuda.is_available():
            self._stream = torch.cuda.Stream(device)
        #: slabs come through a streaming source's reads, copied a request at a time
        #: (source_runs; runs_from_source says when)
        self.streaming = runs_from_source(getattr(store, "source", None), self._stream is not None)
        #: bulk copies the host may queue ahead of the compute stream (0: no bound; ``_bound``)
        self.copy_ahead = 0
        self.set_copy_ahead(copy_ahead)

    def set_copy_ahead(self, copy_ahead: int) -> None:
        """The bound, decided once here: ``copy_ahead_bound(copy_ahead)`` on a device with a
        copy stream, 0 without one (the CPU, a Mac: every copy completes on return)."""
        self.copy_ahead = copy_ahead_bound(copy_ahead) if self._stream is not None else 0
        self._marks.clear()

    def _bound(self) -> None:
        """Before a bulk copy's buffer is allocated: with a bound (``copy_ahead``), wait until
        the compute stream has reached where it was ``copy_ahead`` bulk copies ago, so the
        buffers evicted since then are reused instead of growing the copy stream's pool
        (``COPY_AHEAD_LOOPED``). Within the bound, and without one, it returns at once. When
        bytes move, never which: no value changes. While the device's current stream captures a
        CUDA graph it records and waits for nothing (a captured event cannot be waited on)."""
        if self.copy_ahead <= 0 or self._stream is None:
            self._marks.clear()
            return
        if _capturing(self._device):
            return
        mark = torch.cuda.Event()
        mark.record(torch.cuda.current_stream(self._device))
        self._marks.append(mark)
        while len(self._marks) > self.copy_ahead:
            self._marks.popleft().synchronize()

    def transfer(self, key: ExpertKey, nbytes: int) -> torch.Tensor:
        """Start moving ``key``'s slab to the device and return the slab.

        On CPU the copy is complete on return. On CUDA it may still be in
        flight; ``wait`` must order the compute stream before first use.
        """
        if self._stream is None:
            slab = torch.empty(nbytes, dtype=torch.uint8, device=self._device)
            self._store.load_slice(key, slab)
            return slab
        with torch.cuda.stream(self._stream):
            slab = torch.empty(nbytes, dtype=torch.uint8, device=self._device)
            self._store.load_slice(key, slab)
            event = torch.cuda.Event()
            event.record(self._stream)
        self._events[key] = event
        # INV-2: wait() orders the current compute stream, so record against
        # it. Also record the default stream, which may free the allocator.
        compute = torch.cuda.current_stream(self._device)
        slab.record_stream(compute)
        default = torch.cuda.default_stream(self._device)
        if compute != default:
            slab.record_stream(default)
        return slab

    def host_runs(
        self, keys: Sequence[ExpertKey]
    ) -> list[list[tuple[ExpertKey, torch.Tensor]]] | None:
        """``keys``' host slabs (pinned RAM store) grouped into runs that lie back to back in
        host memory, in ``keys`` order; None where the store has no such slabs (other sources,
        pageable memory, CPU compute)."""
        from poros.sss.source import RamSource

        source = getattr(self._store, "source", None)
        if self._stream is None or not isinstance(source, RamSource):
            return None
        memo = (tuple(keys[:1]), tuple(keys[-1:]), len(keys))
        cached = self._runs.get(memo, False)
        if cached is not False and [k for run in cached or [] for k, _ in run] == list(keys):
            self._runs.move_to_end(memo)
            return cached
        runs = self._runs[memo] = self._host_runs(source, keys)
        self._runs.move_to_end(memo)
        while len(self._runs) > _RUNS_KEPT:
            self._runs.popitem(last=False)
        return runs

    def _host_runs(self, source, keys):
        """``keys``' pinned host slabs grouped into runs: a slab joins the run before it when it
        starts where that run ends *in the same storage*. Two storages can be adjacent in
        virtual memory (a pinned chunk mapped right after a full one); ``transfer_run`` views a
        run through its first slab's storage, so a run must never cross into another."""
        runs: list[list[tuple[ExpertKey, torch.Tensor]]] = []
        end = storage = None
        for key in keys:
            slab = source._slab(key)
            if not slab.is_pinned():
                return None
            here = slab.untyped_storage().data_ptr()
            if end is not None and slab.data_ptr() == end and here == storage:
                runs[-1].append((key, slab))
            else:
                runs.append([(key, slab)])
            end, storage = slab.data_ptr() + slab.numel(), here
        return runs

    def source_runs(self, keys: Sequence[ExpertKey]
                    ) -> list[list[tuple[ExpertKey, None]]] | None:
        """``keys`` as one run for a streaming source with a host cache (the SSD store's
        ``store_options: {cache: ...}``: its slabs come through ``read_into``, not from host
        memory), so a layer's slabs land in one device buffer with one event instead of an
        allocation, an event and two stream records each; None for a host-RAM source
        (``host_runs``), an SSD store without the cache, or the CPU's compute."""
        if not self.streaming:
            return None
        return [[(key, None) for key in keys]]

    def transfer_run(self, run: list[tuple[ExpertKey, torch.Tensor | None]],
                     nbytes: Sequence[int] | None = None) -> list[torch.Tensor]:
        """Start one copy of a back-to-back run of host slabs into one device buffer; returns
        each key's slab, a view of that buffer (the same bytes ``transfer`` would move). A
        streaming source's run (``source_runs``: no host slabs) fills each view with the
        store's own ``load_slice`` on the copy stream, in ``run``'s order."""
        if run[0][1] is None:
            return self._transfer_source_run(run, nbytes)
        total = sum(slab.numel() for _, slab in run)
        first = run[0][1]
        host = torch.empty(0, dtype=torch.uint8).set_(
            first.untyped_storage(), first.storage_offset(), (total,))
        self._bound()
        with torch.cuda.stream(self._stream):
            buf = torch.empty(total, dtype=torch.uint8, device=self._device)
            buf.copy_(host, non_blocking=True)
            event = torch.cuda.Event()
            event.record(self._stream)
        compute = torch.cuda.current_stream(self._device)
        buf.record_stream(compute)
        default = torch.cuda.default_stream(self._device)
        if compute != default:
            buf.record_stream(default)
        # one call for the run's views (a slice each, as before): a layer's 256 slabs
        views = list(buf.split([slab.numel() for _, slab in run]))
        self._events.update(dict.fromkeys((key for key, _ in run), event))
        return views

    def _transfer_source_run(self, run, nbytes: Sequence[int]) -> list[torch.Tensor]:
        """``transfer_run`` for a streaming source: one device buffer, each key's view filled by
        ``load_slice`` (the source's ``read_into``, which copies on the current stream), one
        event for the run."""
        self._bound()
        with torch.cuda.stream(self._stream):
            buf = torch.empty(sum(nbytes), dtype=torch.uint8, device=self._device)
            views, start = [], 0
            for (key, _), n in zip(run, nbytes, strict=True):
                view = buf[start:start + n]
                self._store.load_slice(key, view)
                views.append(view)
                start += n
            event = torch.cuda.Event()
            event.record(self._stream)
        compute = torch.cuda.current_stream(self._device)
        buf.record_stream(compute)
        default = torch.cuda.default_stream(self._device)
        if compute != default:
            buf.record_stream(default)
        for key, _ in run:
            self._events[key] = event
        return views

    def wait(self, key: ExpertKey) -> None:
        """Order the compute stream after ``key``'s copy (no-op on CPU). A run's keys share one
        event: the stream waits on it once."""
        event = self._events.pop(key, None)
        if event is not None:
            stream = torch.cuda.current_stream(self._device)
            if self._waited != (event, stream):
                stream.wait_event(event)
                self._waited = (event, stream)

    def wait_keys(self, keys: Sequence[ExpertKey]) -> None:
        """``wait`` for each of ``keys`` in order, the current stream looked up once (a layer's
        keys share their run's event: one wait)."""
        events = self._events
        pending = [e for e in map(events.pop, keys, [None] * len(keys)) if e is not None]
        if not pending:
            return
        stream = torch.cuda.current_stream(self._device)
        for event in dict.fromkeys(pending):  # each distinct event once, in order
            if self._waited != (event, stream):
                stream.wait_event(event)
                self._waited = (event, stream)

    def discard(self, key: ExpertKey) -> None:
        """Drop the pending event of an evicted slice (no-op on CPU)."""
        self._events.pop(key, None)


class ExpertBlockManager(ExpertResidency):
    """Expert-slice residency under a byte capacity, on a static schedule.

    Args:
        store: Host-side owner of the immutable quantized expert slabs.
        streamed: Stream slices under ``capacity_bytes`` with LRU eviction.
            With ``streamed=False`` every slice is ensured up front and
            nothing is ever evicted -- the parity-reference configuration
            (G-TRAIN). Same code path with eviction disabled, not a fork.
        capacity_bytes: Device-resident budget. When streaming it must hold
            at least one layer's full slice set; when resident it must hold
            every slice.
        look_ahead: How many slices beyond a requested slice to keep in
            flight per layer, in static schedule order.
        device: Compute device. CPU is fully supported (synchronous copies).
        copy_ahead: Bulk copies the host may queue ahead of the compute
            stream on CUDA (``COPY_AHEAD_LOOPED``); 0, the default, no bound.
            ``COPY_AHEAD_ENV`` overrides a bound asked for; without a CUDA copy
            stream there is none. Decides when bytes move, never which.

    Eviction discipline: an ensure call never evicts slices of the layers
    it touches, so within a layer's forward an ensured slice cannot be
    evicted before use -- steps are single-threaded, so no other ensure can
    interleave between a layer's ensure and its compute. Eviction candidates
    are the least recently ensured slices of *other* layers. A slice becomes
    eligible again as soon as the ensure that made it resident returns
    ("released after forward use"); backward re-ensures in reverse layer
    order and gets bit-identical slabs.
    """

    def __init__(
        self,
        store: ExpertStore,
        *,
        streamed: bool = True,
        capacity_bytes: int,
        look_ahead: int,
        device: str | torch.device = "cpu",
        copy_ahead: int = 0,
    ) -> None:
        if look_ahead < 0:
            raise ValueError(f"look_ahead must be >= 0, got {look_ahead}")
        self._lock = threading.RLock()
        self._store = store
        self._streamed = bool(streamed)
        self._capacity = int(capacity_bytes)
        self._floor = self._capacity  # never shrink below the configured budget
        self._look_ahead = int(look_ahead)
        self._device = torch.device(device)
        self._engine = _TransferEngine(store, self._device, copy_ahead)
        # Resident slabs in LRU order (least recently ensured first).
        self._resident: OrderedDict[ExpertKey, torch.Tensor] = OrderedDict()
        self._resident_bytes = 0
        self._layer_keys: dict[int, int] = {}  # resident keys per layer (layer_resident)
        self._layer_bytes: dict[int, int] = {}  # resident bytes per layer (prefetch's room check)
        # A bulk run's keys (_bulk): their slabs are views of one device buffer, freed only when
        # the last goes, so they are evicted together and the accounting is the bytes held.
        self._run_of: dict[ExpertKey, tuple[ExpertKey, ...]] = {}
        # layers whose slices stay once resident (set_sticky); the others cycle through the rest
        self._sticky: frozenset[int] = frozenset()
        self._whole_nbytes: dict[int, int] = {}  # a whole layer's slab bytes (_nbytes)
        self._bytes_transferred = 0
        if not self._streamed:
            layout = store.layout
            self.ensure(
                [
                    (layer, expert)
                    for layer in range(layout.num_layers)
                    for expert in range(layout.experts_per_layer)
                ]
            )
            if self._resident_bytes > self._capacity:
                raise ValueError(
                    "streamed=False pins every expert slice: "
                    f"{self._resident_bytes} B needed > capacity_bytes="
                    f"{self._capacity}. Raise capacity_bytes or use streamed=True."
                )

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state.pop("_lock", None)  # a lock is per process: a copy makes its own
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.RLock()

    @property
    def copy_ahead(self) -> int:
        """The bulk copies the host may queue ahead of the compute stream (0: no bound)."""
        return self._engine.copy_ahead

    def set_copy_ahead(self, copy_ahead: int) -> None:
        """Bound the bulk copies queued ahead of the compute stream at ``copy_ahead`` (0: none),
        as the constructor's ``copy_ahead``: ``COPY_AHEAD_ENV`` overrides a bound asked for, and
        a residency without a CUDA copy stream runs unbounded (``copy_ahead`` reads 0)."""
        self._engine.set_copy_ahead(copy_ahead)

    @_locked
    def ensure(self, keys: Sequence[ExpertKey]) -> None:
        """Block until every requested key is resident on the compute device.

        Keys are committed in static schedule order (ascending layer, then
        ascending expert). Requested keys are guaranteed resident on return;
        each requested slice also keeps the next ``look_ahead`` slices of
        its layer in flight (best-effort under capacity). Never drops,
        substitutes, or approximates a requested key.
        """
        ordered = sorted(set(keys))
        if not ordered:
            return
        resident = self._resident
        if self._whole_layer_resident(ordered):
            # every key of one layer resident (a layer's call, the common case): each moves to
            # the LRU end in order and its copy is waited on, as _ensure_one does key by key; the
            # look-ahead's keys are this layer's own, already moved in this order
            move = resident.move_to_end
            for key in ordered:
                move(key)
            self._engine.wait_keys(ordered)
            return
        protected = {layer for layer, _ in ordered}
        self._bulk([k for k in ordered if k not in resident], protected, required=True)
        for key in ordered:
            self._ensure_one(key, protected, required=True)
        if self._look_ahead:
            experts_per_layer = self._store.layout.experts_per_layer
            for layer, expert in ordered:
                stop = min(expert + self._look_ahead, experts_per_layer - 1)
                for nxt in range(expert + 1, stop + 1):
                    self._ensure_one((layer, nxt), protected, required=False)

    @_locked
    def set_sticky(self, layers: Sequence[int]) -> None:
        """Keep these layers' slices once resident: eviction takes the other layers' first
        (a slice that is required, or an OOM, still takes any). Spread evenly over a pass, a
        streamed layer's copy runs while sticky layers compute, instead of a run of streamed
        layers waiting on the copy engine back to back. Decides when bytes move, never which."""
        self._sticky = frozenset(int(layer) for layer in layers)

    def _room(self, protected: set[int]) -> int:
        """Bytes free or held by layers outside ``protected`` and the sticky layers."""
        held = sum(n for layer, n in self._layer_bytes.items()
                   if layer not in protected and layer not in self._sticky)
        return self._capacity - self._resident_bytes + held

    def layer_resident(self, layer: int) -> bool:
        """Whether every expert slice of ``layer`` is resident (or in flight)."""
        return self._layer_keys.get(layer, 0) == self._store.layout.experts_per_layer

    @_locked
    def prefetch(self, keys: Sequence[ExpertKey], keep: Sequence[int] = ()) -> bool:
        """Start moving ``keys``' slabs to the device without waiting for them.

        Best effort under the budget, like look-ahead: a later ``ensure`` finds each key
        resident or in flight (its copy ordered before first use by ``resident_qbytes``).
        Never evicts a slice of ``keys``' layers or of the layers in ``keep`` (the one
        computing now). The cache decides when bytes move, never which: no value changes.
        Returns whether every key is now resident or in flight.
        """
        if not self._streamed:
            return all(k in self._resident for k in keys)
        ordered = sorted(set(keys))
        protected = {layer for layer, _ in ordered} | set(keep)
        resident = self._resident
        missing = [k for k in ordered if k not in resident]
        if missing and self._nbytes(missing) > self._room(protected):
            return False  # no room without evicting what must stay: nothing to try
        if self._bulk(missing, protected, required=False) and any(
                k not in resident for k in missing):
            return False  # no room for the run: the experts one by one would find none either
        if ordered and self._whole_layer_resident(ordered):
            move = resident.move_to_end  # each moves up, as _ensure_one moves a resident key
            for key in ordered:
                move(key)
            return True
        for key in ordered:
            self._ensure_one(key, protected, required=False)
        return all(k in resident for k in ordered)

    @_locked
    def prefetch_over(self, keys: Sequence[ExpertKey], keep: Sequence[int], extra: int) -> bool:
        """``prefetch`` with the budget ``extra`` bytes larger for this call alone
        (``boundary_room`` grants them). What it copies stays resident past the budget until
        later requests evict down to it, least recently used first: a pass that reaches those
        layers uses them, and the copies it would have waited on are already made. Decides when
        bytes move, never which."""
        saved = self._capacity
        self._capacity = saved + max(int(extra), 0)
        try:
            return self.prefetch(keys, keep)
        finally:
            self._capacity = saved

    @_locked
    def boundary_room(self) -> int:
        """Bytes ``prefetch_over`` may add when a backward pass ends, to start the next forward's
        first streamed layers while the optimizer steps and the next update begins (the copy
        engine waits there otherwise). Measured, never guessed: the room is what this run's own
        peak (``max_memory_allocated`` and ``max_memory_reserved``) already held above what is
        allocated now, less ``BOUNDARY_ALLOWANCE`` for the step's and the next forward's first
        transients, in whole layers, at most ``BOUNDARY_LAYERS``. None until the budget has
        held still through an update, and where a grant was followed by a higher peak, the
        grants shrink by what it rose (one layer more) for the rest of the run: so the copies
        fill only memory the run's peak already reached, and never raise it."""
        if self._engine._stream is None or not self._streamed:
            return 0
        dev = self._device
        layer = self._layer_nbytes()
        peak = int(torch.cuda.max_memory_allocated(dev))
        rpeak = int(torch.cuda.max_memory_reserved(dev))
        state = getattr(self, "_boundary", None)
        if state is None:
            state = self._boundary = {"mark": None, "cap": BOUNDARY_LAYERS, "granted": 0}
        mark = state["mark"]
        state["mark"] = (peak, rpeak, self._capacity)
        if mark is None or mark[2] != self._capacity:  # the budget moved: measure an update first
            state["granted"] = 0
            return 0
        rose = max(peak - mark[0], rpeak - mark[1])
        if rose > 0 and state["granted"]:
            state["cap"] = max(0, state["granted"] - 1 - (rose + layer - 1) // layer)
        room = peak - int(torch.cuda.memory_allocated(dev)) - BOUNDARY_ALLOWANCE
        # a layer left out: a grant that made every layer resident would never be evicted down
        missing = sum(not self.layer_resident(i) for i in range(self._store.layout.num_layers))
        n = max(0, min(state["cap"], room // layer, missing - 1)) if layer > 0 else 0
        state["granted"] = n
        return n * layer

    def _nbytes(self, keys: list[ExpertKey]) -> int:
        """The slab bytes of ``keys`` (sorted, distinct); a whole layer's are summed once."""
        layer = keys[0][0]
        if keys[-1][0] == layer and len(keys) == self._store.layout.experts_per_layer:
            total = self._whole_nbytes.get(layer)
            if total is None:
                total = self._whole_nbytes[layer] = sum(map(self._store.slice_nbytes, keys))
            return total
        return sum(map(self._store.slice_nbytes, keys))

    def _bulk(self, missing: list[ExpertKey], protected: set[int], *, required: bool) -> bool:
        """Make ``missing`` resident in as few copies as the host layout allows: one device
        buffer and one copy per run of slabs that lie back to back in pinned host memory (a
        layer's experts usually do), each key's slab a view of it -- instead of an allocation,
        a copy and two events per expert. A streaming source with a host cache (the SSD store's)
        takes the request as one run: one buffer and one event, each slab read into its view by
        the source (``source_runs``), and one eviction pass for all of it. Bytes, keys and
        accounting are ``_ensure_one``'s; anything it cannot do here (no room, an allocation
        failure) is left to ``_ensure_one``. Returns whether the slabs are bulk-copyable."""
        if len(missing) < 2:
            return False
        runs = self._engine.host_runs(missing)
        if runs is None and self._capacity >= 2 * self._layer_nbytes():
            # a streaming source's runs only for a cache of several layers: there each slab's
            # eviction scan and stream records set the pace; a one-layer cache (path efficient)
            # has little to scan, and one buffer a request would hold more VRAM reserved for no
            # time (Qwen3-30B-A3B with the host cache: 9.13 GiB against 8.35, 7.87 s against 7.82)
            runs = self._engine.source_runs(missing)
        if runs is None:
            return False
        for run in runs:
            if len(run) < 2:
                continue
            nbytes = [self._store.slice_nbytes(key) for key, _ in run]
            if any(slab is not None and n != slab.numel() for n, (_, slab) in zip(nbytes, run)):
                continue
            total = sum(nbytes)
            if self._streamed and not self._make_room(run[0][0], total, protected, False):
                continue
            try:
                views = self._engine.transfer_run(run, nbytes)
            except (torch.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                continue  # the per-expert path makes room or fails as before
            mates = tuple(key for key, _ in run)
            self._run_of.update(dict.fromkeys(mates, mates))
            self._resident.update(zip(mates, views))  # in run order, as one by one
            self._resident_bytes += total
            self._bytes_transferred += total
            layer = mates[0][0]
            if mates[-1][0] == layer and all(key[0] == layer for key in mates):
                self._layer_keys[layer] = self._layer_keys.get(layer, 0) + len(mates)
                self._layer_bytes[layer] = self._layer_bytes.get(layer, 0) + total
            else:
                for key, n in zip(mates, nbytes):
                    self._layer_keys[key[0]] = self._layer_keys.get(key[0], 0) + 1
                    self._layer_bytes[key[0]] = self._layer_bytes.get(key[0], 0) + n
        return True

    def _layer_nbytes(self) -> int:
        """One layer's expert slabs, in bytes (the largest layer's, for a store whose layers
        differ: ``max_layer_nbytes``)."""
        largest = getattr(self._store, "max_layer_nbytes", None)
        if largest is not None:
            return int(largest)
        return self._store.layout.experts_per_layer * self._store.slice_nbytes((0, 0))

    @_locked
    def resident_qbytes(self, key: ExpertKey) -> torch.Tensor:
        """The resident flat uint8 slab for ``key`` on the compute device.

        Raises ``KeyError`` if absent -- a programming error; call ``ensure``
        first. There is no silent fallback.
        """
        slab = self._resident.get(key)
        if slab is None:
            raise KeyError(
                f"expert slice {key} is not resident; call ensure() for it "
                "first (no silent fallback)"
            )
        self._engine.wait(key)
        return slab

    @_locked
    def resident_slabs(self, keys: Sequence[ExpertKey]) -> list[torch.Tensor]:
        """``resident_qbytes`` of each of ``keys``, in order, with one pass of waits."""
        resident = self._resident
        try:
            slabs = [resident[key] for key in keys]
        except KeyError:
            missing = next(k for k in keys if k not in resident)
            return [self.resident_qbytes(missing)]  # raises: not resident
        self._engine.wait_keys(keys)
        return slabs

    def _whole_layer_resident(self, ordered: list[ExpertKey]) -> bool:
        """Whether ``ordered`` (sorted, distinct) is one layer's every expert, all resident."""
        layer = ordered[0][0]
        return (ordered[-1][0] == layer and len(ordered) == self._store.layout.experts_per_layer
                and self._layer_keys.get(layer, 0) == len(ordered))

    @property
    def bytes_transferred(self) -> int:
        """Total host-to-device slab bytes moved since construction.

        Includes backward rematerializations; feeds G-BYTES.
        """
        return self._bytes_transferred

    def _ensure_one(self, key: ExpertKey, protected: set[int], *, required: bool) -> None:
        """Make ``key`` resident. Required slices are waited on; look-ahead
        slices are best-effort under capacity and may stay in flight."""
        slab = self._resident.get(key)
        if slab is not None:
            self._resident.move_to_end(key)
            if required:
                self._engine.wait(key)
            return
        nbytes = self._store.slice_nbytes(key)
        # a streaming source's look-ahead slice never evicts a request's run (one buffer: all of a
        # layer's slabs would go, read again from the disk, for one speculative slab)
        runs = required or not self._engine.streaming
        if self._streamed and not self._make_room(key, nbytes, protected, required, runs=runs):
            return  # look-ahead is best-effort: the window just shrinks
        try:
            slab = self._engine.transfer(key, nbytes)
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            # A residency grown into "unused" VRAM (sss.tune.grow_expert_cache) can meet a
            # later pass's larger transients: give slices of other layers back and shrink the
            # budget to what is resident, then retry once. The cache decides when bytes move,
            # never which, so no value changes (seen as a cuMemSetAccess OOM).
            if "out of memory" not in str(exc).lower() or not self._streamed:
                raise
            if not required:
                return
            self._shrink_for(nbytes * 8, protected)
            slab = self._engine.transfer(key, nbytes)
        self._resident[key] = slab
        self._resident_bytes += nbytes
        self._layer_keys[key[0]] = self._layer_keys.get(key[0], 0) + 1
        self._layer_bytes[key[0]] = self._layer_bytes.get(key[0], 0) + nbytes
        self._bytes_transferred += nbytes
        if required:
            self._engine.wait(key)

    @_locked
    def shrink_to_floor(self) -> int:
        """Give back everything above the configured budget: evict LRU slices down to it, drop
        the sticky set, and return the memory to the driver. Between passes only (no layer is
        protected). Decides when bytes move, never which. Returns the bytes freed."""
        self._sticky = frozenset()
        freed = 0
        floor = getattr(self, "_floor", 1)
        while self._resident and self._resident_bytes > floor:
            for mate in self._mates(next(iter(self._resident))):
                freed += self._evict(mate)
        self._capacity = floor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return freed

    def _shrink_for(self, nbytes: int, protected: set[int]) -> None:
        """Evict LRU slices of unprotected layers until ``nbytes`` are freed (or none are
        left), set the budget to what stays resident, and return the memory to the driver."""
        freed = 0
        while freed < nbytes:
            victim = next((k for k in self._resident if k[0] not in protected), None)
            if victim is None:
                break
            for mate in self._mates(victim):  # a bulk run's buffer goes whole: bytes really freed
                freed += self._evict(mate)
        self._capacity = max(self._resident_bytes, getattr(self, "_floor", 1))
        self.oom_shrinks = getattr(self, "oom_shrinks", 0) + 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _make_room(
        self, key: ExpertKey, nbytes: int, protected: set[int], required: bool, *,
        runs: bool = True,
    ) -> bool:
        """Evict LRU slices of other layers until ``key`` fits.

        Returns False when a best-effort look-ahead slice cannot fit without
        evicting a protected layer (then nothing is evicted); raises when a
        requested slice cannot -- capacity too small for a layer's working set
        is a hard error, never a silent skip. The victims are found in one pass
        over the LRU order (a protected run at its head is not rescanned per
        victim). ``runs=False``: no bulk run's slab is a victim (a best-effort slice).
        """
        need = self._resident_bytes + nbytes - self._capacity
        if need <= 0:
            return True
        victims: list[ExpertKey] = []
        chosen: set[ExpertKey] = set()
        freed = 0

        def take(k: ExpertKey) -> None:  # with its bulk run's mates: one buffer, freed whole
            nonlocal freed
            for mate in self._mates(k):
                if mate not in chosen:
                    chosen.add(mate)
                    victims.append(mate)
                    freed += self._resident[mate].numel()

        # the LRU order a layer's run of keys at a time (groupby walks the keys in C): a layer
        # passed over is skipped whole, not key by key (a cache of Qwen4-35B-A3B's layers holds
        # thousands of keys, most of them protected or sticky); the victims are the same
        for layer, keys in groupby(self._resident, key=itemgetter(0)):
            if freed >= need:
                break
            if layer in protected or layer in self._sticky:
                continue
            for k in keys:
                if freed >= need:
                    break
                if k in chosen or (not runs and k in self._run_of):
                    continue
                take(k)
        if freed < need and required and self._sticky:  # a required slice takes sticky ones too
            for layer, keys in groupby(self._resident, key=itemgetter(0)):
                if freed >= need:
                    break
                if layer in protected:
                    continue
                for k in keys:
                    if freed >= need:
                        break
                    if k not in chosen:
                        take(k)
        if freed < need:
            if not required:
                return False
            raise RuntimeError(
                f"ExpertBlockManager: cannot make expert slice {key} resident: "
                f"capacity_bytes={self._capacity} is exhausted by the layers of "
                f"the current request {sorted(protected)} "
                f"({self._resident_bytes} B resident, slice needs {nbytes} B). "
                "Raise capacity_bytes: a layer's full slice set must be resident at once."
            )
        self._evict_many(victims)
        return True

    def _mates(self, key: ExpertKey) -> tuple[ExpertKey, ...]:
        """``key`` and, for a bulk run's key, the run's other keys still resident."""
        run = self._run_of.get(key)
        return (key,) if run is None else tuple(k for k in run if k in self._resident)

    def _evict_many(self, victims: list[ExpertKey]) -> int:
        """``_evict`` each of ``victims`` in order; the bytes they held."""
        resident, run_of, events = self._resident, self._run_of, self._engine._events
        layer_keys, layer_bytes = self._layer_keys, self._layer_bytes
        freed = 0
        for victim in victims:
            n = resident.pop(victim).numel()
            run_of.pop(victim, None)
            layer_keys[victim[0]] -= 1
            layer_bytes[victim[0]] -= n
            events.pop(victim, None)  # the engine's discard
            freed += n
        self._resident_bytes -= freed
        return freed

    def _evict(self, victim: ExpertKey) -> int:
        """Drop ``victim``'s slab and its accounting; the bytes it held."""
        slab = self._resident.pop(victim)
        self._run_of.pop(victim, None)
        n = slab.numel()
        self._layer_keys[victim[0]] -= 1
        self._layer_bytes[victim[0]] -= n
        self._engine.discard(victim)
        self._resident_bytes -= n
        return n
