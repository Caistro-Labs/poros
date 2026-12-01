"""Block-major accumulation for a decoder that runs as visits (Inkling 2 Mini): visit-major.

A looped decoder runs its layers as a schedule of visits (poros.moe.inkling2.visits): the layers
before the loop once, the loop's layers once per pass with shared weights, the layers after
once, each visit one autograd boundary (``JITVisitFunction``) whose inputs are several tensors
(the partial residual, every block state so far, and in a loop pass after the first the previous
pass's messages). The sequential loop runs one micro-batch's forward and backward, then the
next's. Here each visit, in schedule order, runs for every micro-batch of the update before the
next visit runs, and in the backward each visit, in reverse order, recomputes for every
micro-batch: its attention block is loaded, its experts brought to the device and decoded once
for all of them (``EXPERT_DQ_CACHE.held``) instead of once each.

The update is the sequential loop's, bit for bit:

- Forward. A micro-batch's visit inputs are what its own forward assembles: the model's
  ``decode`` itself runs, the visits before replayed from the outputs already computed
  (``_Replay``), up to the visit due, which runs as ``JITVisitFunction.forward`` runs it (no
  grad, its random state kept, its inputs saved).
- Head. A micro-batch's loss is the sequential loop's own forward (the trainer's, or the
  caller's head for ``poros.Run``) with every visit replayed as a leaf, so the gradient it
  gives each visit output is the one the sequential graph's head gives it.
- Backward. A visit's backward is ``JITVisitFunction.backward`` itself. Autograd runs the
  sequential loop's graph in reverse creation order, so a visit output's gradient is the head's
  share first, then each later visit's in reverse schedule order (in a visit, its inputs in
  order), summed in the output's dtype: summed here in that order. Adapter gradients reach
  ``param.grad`` in the sequential loop's order, micro-batch by micro-batch and within one visit
  by visit in reverse (``_Fold``): a layer visited once a forward gives its micro-batches'
  gradients in that order as they come; a loop layer's later micro-batches' gradients from its
  later passes wait (in host RAM on a GPU) until the micro-batch before has added its last.
- Random states. Each visit draws from the keyed states (poros.core.sequential_rng.KeyedRng:
  update, micro-batch, layer and pass), the same in either loop.

What it holds beyond the sequential loop (``extra_bytes``): every micro-batch's visit outputs
until their backward instead of one micro-batch's, and their gradients in the backward; one
layer's decoded experts through a visit's micro-batches; the loop layers' waiting adapter
gradients (in host slabs on a GPU, ``waiting_host_bytes``). The trainer runs it where the device
bytes fit the room the run leaves and the waiting gradients the free host RAM
(poros.train.compute), else the sequential loop, and records which and why.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from poros.core.visits import JITVisitFunction, _rng_state

if TYPE_CHECKING:  # pragma: no cover
    from poros.core.sequential_rng import UpdateRng
    from poros.train.trainer import PorosTrainer

logger = logging.getLogger("poros.train.trainer")

Batch = Dict[str, torch.Tensor]
HeadFn = Callable[[torch.Tensor], torch.Tensor]
Slot = Tuple[int, int]  # a visit output: (the visit's position in the schedule, output index)


def runner_of(model: Any) -> Any:
    """A looped decoder's visit runner, or None."""
    if model is None or not getattr(model, "poros_visits", False):
        return None
    get_decoder = getattr(model, "get_decoder", None)
    return getattr(get_decoder(), "poros_visit_runner", None) if get_decoder else None


def runs(trainer: "PorosTrainer", micro_batches: int) -> bool:
    """Whether the trainer's next update, of ``micro_batches``, runs visit-major: a looped
    decoder with keyed random states, where the trainer's compute decided it
    (poros.train.compute ``visit_major_now``)."""
    if runner_of(trainer.model) is None or trainer.keyed_rng is None:
        return False
    return bool(trainer.compute.visit_major_now(trainer.model, micro_batches))


def _out_of_memory(exc: BaseException) -> bool:
    """Out of memory however torch says it: its own error, MemoryError, or a RuntimeError whose
    words say so (as poros.moe.card_check and the expert residency recognise one)."""
    if isinstance(exc, (torch.OutOfMemoryError, MemoryError)):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _set_rng_state(device: torch.device, state: Any) -> None:
    """Put back what ``poros.core.visits._rng_state`` read (CPU, and CUDA or MPS where kept)."""
    cpu, cuda, mps = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device=device)
    if mps is not None:
        torch.mps.set_rng_state(mps)


class _HeadReachesAdapters(Exception):
    """A micro-batch's loss has a gradient for an adapter other than through the visits."""


class _Ran(Exception):
    """The visit due ran: the replay of this micro-batch's forward stops there."""


class _Replay:
    """``VisitRunner.run`` while an update runs visit-major: the model's own ``decode`` calls it
    run by run, as in any forward; each visit before ``target`` gives the outputs it gave (or,
    for the head, ``leaves``), the visit at ``target`` runs, and the replay stops (``_Ran``)."""

    def __init__(self, micro_batches: int) -> None:
        self.g = 0
        self.target: Optional[int] = None  # None: the head's replay, every visit a leaf
        self.outs: List[Dict[int, Tuple[torch.Tensor, ...]]] = [{} for _ in range(micro_batches)]
        # per visit: its key, its input tensors, the random state it started from, and for each
        # input the visit output it is (None: the embedding)
        self.saved: List[Dict[int, Tuple[Any, List[torch.Tensor], Any, List[Optional[Slot]]]]] = [
            {} for _ in range(micro_batches)]
        self.leaves: Optional[List[Dict[int, Tuple[torch.Tensor, ...]]]] = None
        self._where: List[Dict[int, Slot]] = [{} for _ in range(micro_batches)]

    def run(self, runner: Any, model: Any, layers: Sequence[int], pass_idx: int,
            hidden: torch.Tensor, blocks: List[torch.Tensor], messages: Any,
            ctx: Any) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        from poros.moe.inkling2.visits import visit_tensors

        blocks = list(blocks)
        g = self.g
        for layer in layers:
            position = runner._position[(layer, pass_idx)]
            if position == self.target:
                key = runner.visit_key(model, layer, pass_idx, blocks, messages, ctx, True,
                                       micro=g)
                self._forward(runner, key, visit_tensors(hidden, blocks, messages))
                raise _Ran
            outs = (self.leaves if self.target is None else self.outs)[g][position]
            if model.layers[layer].is_block_boundary:  # as VisitRunner.run lays them out
                blocks.append(hidden)
            blocks.extend(outs[1:])
            hidden = outs[0]
        return hidden, blocks

    def _forward(self, runner: Any, key: Any, tensors: List[torch.Tensor]) -> None:
        """``JITVisitFunction.forward``'s work, without the graph: the random state, the load,
        the visit under no_grad; the inputs are saved by reference, as it saves them."""
        device = tensors[0].device
        state = _rng_state(device)
        runner.load_visit(key, device)
        with torch.no_grad():
            outs = tuple(runner.run_visit(key, tensors))
        if any(any(o is t for t in tensors) for o in outs):
            raise RuntimeError("[Poros visit] a visit returned one of its inputs as an output")
        where = self._where[self.g]
        sources = [where.get(id(t)) for t in tensors]
        for index, out in enumerate(outs):
            where[id(out)] = (key.position, index)
        self.outs[self.g][key.position] = outs
        self.saved[self.g][key.position] = (key, tensors, state, sources)
        runner.visits += 1


class _Saved:
    """What ``JITVisitFunction.backward`` reads of its ctx, for a visit run by ``_Replay``."""

    def __init__(self, host: Any, key: Any, device: torch.device, rng: Any,
                 tensors: List[torch.Tensor]) -> None:
        self.host, self.key, self.device, self.rng = host, key, device, rng
        self.saved_tensors = tuple(tensors)


_WAITING = object()
# Host RAM left free beside the loop layers' waiting gradients when visit-major is decided
# (poros.train.compute): the rest of the run's host memory moves a little after update 1.
HOST_MARGIN = 2 << 30


class _Fold:
    """Adapter gradients into ``param.grad`` in the sequential loop's order.

    The sequential loop adds a parameter's gradients micro-batch by micro-batch and, within one,
    visit by visit in reverse schedule order: ``param.grad`` is the first, then each next is
    added in place. ``order[id(param)]`` lists the visits that reach it (positions, last
    first). A gradient that comes before its turn waits, and is added when the ones before it
    are. With an ``arena`` (poros.core.boundary_offload.BoundaryOffload: on a GPU) a waiting
    gradient is copied into its host slabs (page-locked within the pin budget, else ordinary
    RAM, else it stays on the device); without one it waits where it is."""

    def __init__(self, micro_batches: int, order: Dict[int, List[int]],
                 arena: Any = None, kept: Sequence[int] = ()) -> None:
        self.micro_batches = micro_batches
        self.order = order
        # parameters whose gradient before the update is kept as it was (a failed update puts
        # it back): their first add makes a new tensor, the same sum, instead of adding in place
        self.kept = set(kept)
        self.next = dict.fromkeys(order, 0)
        self.waiting: Dict[int, Dict[Tuple[int, int], Any]] = {pid: {} for pid in order}
        self.arena = arena
        self.held = self.peak = 0  # bytes waiting now, and at most this update

    def add(self, g: int, position: int, params: Sequence[torch.nn.Parameter],
            grads: Sequence[Optional[torch.Tensor]]) -> None:
        for param, grad in zip(params, grads, strict=True):
            pid = id(param)
            seq = self.order[pid]
            n = len(seq)
            index = self.next[pid]
            if (g, position) != (index // n, seq[index % n]):
                self.waiting[pid][(g, position)] = self._away(grad)
                continue
            self._apply(param, grad)
            index += 1
            waiting = self.waiting[pid]
            while index < self.micro_batches * n:
                grad = waiting.pop((index // n, seq[index % n]), _WAITING)
                if grad is _WAITING:
                    break
                self._apply(param, self._back(grad, param))
                index += 1
            self.next[pid] = index

    def _apply(self, param: torch.nn.Parameter, grad: Optional[torch.Tensor]) -> None:
        if grad is None:  # the visit gave it none (allow_unused): nothing added
            return
        if param.grad is None:
            param.grad = grad
        elif id(param) in self.kept:
            self.kept.discard(id(param))
            param.grad = param.grad + grad
        else:
            param.grad.add_(grad)

    def _away(self, grad: Optional[torch.Tensor]) -> Any:
        if grad is None:
            return None
        size = grad.numel() * grad.element_size()
        self.held += size
        self.peak = max(self.peak, self.held)
        if self.arena is None:
            return grad
        from poros.core.boundary_offload import _Host

        buf = self.arena._buffer(size) if grad.is_contiguous() else None
        if buf is None:  # no host room granted: it waits on the device
            self.arena.stats["kept_on_device"] += 1
            return grad
        host = _Host(buf, grad.shape, grad.dtype, size)
        # on the current stream: ordered before the device memory is reused, and before the slab
        # is written again (the next update's bump pointer starts over after this one's reads)
        host.view().copy_(grad, non_blocking=True)
        self.arena.stats["offloaded"] += 1
        self.arena.stats["bytes_down"] += size
        return host

    def _back(self, grad: Any, param: torch.nn.Parameter) -> Optional[torch.Tensor]:
        if grad is None:
            return None
        if not isinstance(grad, torch.Tensor):  # in a host slab: back on the current stream
            self.held -= grad.nbytes
            return grad.view().to(param.device, non_blocking=True)
        self.held -= grad.numel() * grad.element_size()
        return grad

    def finish(self) -> None:
        """Every gradient added: fail closed where one is still waiting."""
        left = [pid for pid, seq in self.order.items()
                if self.next[pid] != self.micro_batches * len(seq) or self.waiting[pid]]
        if left:
            raise RuntimeError(
                f"[Poros visit-major] {len(left)} adapter parameters did not receive every "
                "micro-batch's gradients in order; the update stops before it is applied")


class _DryFold(_Fold):
    """``_Fold``'s order without the gradients: the sizes of the ones that wait, as they wait."""

    def __init__(self, micro_batches: int, order: Dict[int, List[int]]) -> None:
        super().__init__(micro_batches, order)
        self.sizes: List[int] = []

    def _apply(self, param: Any, grad: Any) -> None:
        return

    def _away(self, grad: Any) -> Any:
        self.sizes.append(grad.numel() * grad.element_size())
        return None

    def _back(self, grad: Any, param: Any) -> None:
        return None


def _visit_param_lists(runner: Any) -> Dict[int, List[torch.nn.Parameter]]:
    """Each visit's trainable parameters (``VisitRunner.visit_params``), by position: a loop
    pass after the first reads the messages too."""
    from types import SimpleNamespace

    text = runner.model
    out = {}
    for position, (layer, pass_idx) in enumerate(runner.schedule):
        messages = pass_idx > 0 and text.is_loop_run((layer,))
        key = SimpleNamespace(layer=layer, n_msg_blocks=0 if messages else None)
        out[position] = runner.visit_params(key)
    return out


def waiting_sizes(model: Any, micro_batches: int) -> List[int]:
    """The bytes of every adapter gradient that waits in an update of ``micro_batches`` (each
    visit giving each of its parameters one), in the order ``_Fold`` sets them aside."""
    runner = runner_of(model)
    if runner is None or micro_batches < 2:
        return []
    params = _visit_param_lists(runner)
    order: Dict[int, List[int]] = {}
    for position in sorted(params, reverse=True):
        for param in params[position]:
            order.setdefault(id(param), []).append(position)
    dry = _DryFold(micro_batches, order)
    for position in sorted(params, reverse=True):
        grads = [torch.empty(p.shape, dtype=p.dtype, device="meta") for p in params[position]]
        for g in range(micro_batches):
            dry.add(g, position, params[position], grads)
    return dry.sizes


def carved_bytes(sizes: Sequence[int]) -> int:
    """The host RAM ``BoundaryOffload``'s slabs lock to hold ``sizes`` in that order: its bump
    rule (each buffer aligned, a new slab where the next does not fit) in whole slabs, each a
    power of two that torch's host allocator locks exactly. A buffer larger than a slab is not
    carved (it waits on the device)."""
    from poros.core import boundary_offload as bo

    slabs = off = 0
    for n in sizes:
        if n > bo.SLAB_BYTES:
            continue
        if slabs == 0 or off + n > bo.SLAB_BYTES:
            slabs, off = slabs + 1, 0
        off += (n + bo._ALIGN - 1) // bo._ALIGN * bo._ALIGN
    return slabs * bo.SLAB_BYTES


def _visit_orders(runner: Any, keys: Dict[int, Any]) -> Dict[int, List[int]]:
    """For each trainable parameter a visit reaches, the visits that reach it, last first."""
    order: Dict[int, List[int]] = {}
    for position in sorted(keys, reverse=True):
        for param in runner.visit_params(keys[position]):
            order.setdefault(id(param), []).append(position)
    return order


def dataflow(model: Any, runner: Any) -> Tuple[List[List[Optional[int]]], set]:
    """The schedule's dataflow, from the model's own ``decode`` with markers for tensors: for
    each visit the visit whose output each of its inputs is (None: the embedding), and the visits
    whose outputs the head reads (the final block states and the last partial residual)."""

    class _Marker:
        def __init__(self, position: Optional[int]) -> None:
            self.position = position

    sources: List[List[Optional[int]]] = []

    class _Dry:
        def run(self, runner, model, layers, pass_idx, hidden, blocks, messages, ctx):
            from poros.moe.inkling2.visits import visit_tensors

            blocks = list(blocks)
            for layer in layers:
                position = runner._position[(layer, pass_idx)]
                assert position == len(sources)
                sources.append([t.position for t in visit_tensors(hidden, blocks, messages)])
                if model.layers[layer].is_block_boundary:
                    blocks.append(hidden)
                hidden = _Marker(position)
            return hidden, blocks

    text = runner.model
    saved, runner.lockstep = runner.lockstep, _Dry()
    try:
        hidden, blocks = text.decode(_Marker(None), None)
    finally:
        runner.lockstep = saved
    head = {t.position for t in [hidden, *blocks] if t.position is not None}
    return sources, head


def live_gradients(sources: List[List[Optional[int]]], head: set) -> int:
    """The most visit outputs one micro-batch's backward holds a gradient for at once: an
    output's gradient lives from its first share (the head's, or its last reader's) to its own
    visit's backward."""
    visits = len(sources)
    last = [visits if p in head else -1 for p in range(visits)]
    for reader, inputs in enumerate(sources):
        for p in inputs:
            if p is not None:
                last[p] = max(last[p], reader)
    return max((sum(1 for p in range(v + 1) if last[p] > v) for v in range(visits)), default=0)


def extra_bytes(model: Any, micro_batches: int, rows: int, length: int, dtype_bytes: int
                ) -> int:
    """Bytes of the device an update of ``micro_batches`` x ``rows`` x ``length`` holds run
    visit-major beyond the sequential loop: the other micro-batches' visit outputs (each
    visit's, and the embedding) and their gradients at the most at once, their masks (two
    ``[rows, 1, length, length]`` in the compute dtype) and distance table (int64
    ``[length, length]``, poros.moe.inkling2.modeling ``build_context``), and one layer's experts
    decoded through a visit's micro-batches (counted whole, which errs high). The expert-output
    reuse's entries are counted where it is decided (poros.train.compute)."""
    runner = runner_of(model)
    if runner is None:
        return 0
    text = model.get_decoder()
    sources, head = dataflow(text, runner)
    hidden = int(text.config.hidden_size)
    one = rows * length * hidden * dtype_bytes
    context = 2 * rows * length * length * dtype_bytes + length * length * 8
    per_micro = (len(sources) + 1 + live_gradients(sources, head)) * one + context
    cfg = text.config
    # decoded in the run's compute dtype (poros.moe.inkling2.released), as the hidden states
    experts = (int(cfg.n_routed_experts) * 3 * hidden * int(cfg.moe_intermediate_size)
               * dtype_bytes)
    return int(max(micro_batches - 1, 0) * per_micro + experts)


def held_gradient_bytes(model: Any, micro_batches: int) -> int:
    """Bytes of the adapter gradients that wait at the most (``_Fold``): for each later
    micro-batch, every pass but the first of each loop layer. Raw bytes; what their host slabs
    lock is ``waiting_host_bytes``."""
    return int(sum(waiting_sizes(model, micro_batches)))


def waiting_host_bytes(model: Any, micro_batches: int) -> int:
    """The host RAM the waiting gradients lock on a GPU: their sizes carved from
    ``BoundaryOffload``'s slabs in the order they wait (``carved_bytes``), the slabs reused by
    every later update."""
    return carved_bytes(waiting_sizes(model, micro_batches))


def reserve_waiting(trainer: "PorosTrainer", model: Any, micro_batches: int) -> int:
    """On a GPU, before visit-major is turned on: carve the waiting gradients' sizes from the
    trainer's slabs (``_arena``) in the order they wait, as an update will, so the slabs exist
    (within the pin budget, ``POROS_BOUNDARY_PIN``, the page-lock ceiling and
    ``POROS_BOUNDARY_HOST_MAX``, as each allows), then give the space back for the first update.
    Returns the bytes the slabs declined: those gradients wait on the device instead."""
    arena = _arena(trainer)
    sizes = waiting_sizes(model, micro_batches)
    if arena is None:
        return 0
    arena.begin_update()
    declined = sum(n for n in sizes if arena._buffer(n) is None)
    arena.begin_update()
    return int(declined)


def _arena(trainer: "PorosTrainer") -> Any:
    """The trainer's slabs for waiting gradients (on a GPU), made at the first update that needs
    them and reused: page-locked within the pin budget (``POROS_BOUNDARY_PIN``, else
    ``poros.sss.pinning``), else ordinary RAM up to ``POROS_BOUNDARY_HOST_MAX``
    (poros.core.boundary_offload)."""
    arena = getattr(trainer, "_visit_major_arena", None)
    if arena is None and trainer.device.type == "cuda":
        from poros.core.boundary_offload import make_boundary_offload

        arena = make_boundary_offload(True, trainer.device)
        trainer._visit_major_arena = arena
    return arena


def update(trainer: "PorosTrainer", batches: List[Batch], rng: "UpdateRng",
           head_fns: Optional[List[HeadFn]] = None) -> Optional[List[torch.Tensor]]:
    """One update's micro-batches, visit-major (the module docstring). Returns their losses
    (detached), or None where it does not run this update (one beyond the run's full shape
    turned it off before anything ran): the caller runs it sequentially."""
    from poros.train.block_major import _shape

    model = trainer.model
    runner = runner_of(model)
    shapes = [_shape(b) for b in batches]
    # sized on the update before, through its optimizer step; one beyond the full shape drops
    # the cache and this loop with it
    trainer.compute.cache_before_update(model, shapes)
    if not trainer.compute.visit_major_now(model, len(batches)):
        return None
    from poros.train.compute import VISIT_MAJOR_HEAD, VISIT_MAJOR_OUTSIDE

    # it walks the visits' adapters only: anything else that trains is the sequential loop's
    walked = {id(p) for ps in _visit_param_lists(runner).values() for p in ps}
    outside = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in walked]
    if outside:
        names = ", ".join(outside[:3]) + (f" and {len(outside) - 3} more" if len(outside) > 3
                                          else "")
        trainer.compute.visit_major_off(VISIT_MAJOR_OUTSIDE.format(names=names))
        return None
    witness = getattr(runner, "witness", None)
    mark = witness.mark() if witness is not None else None
    try:
        losses = _drive(trainer, runner, batches, rng, head_fns)
    except _HeadReachesAdapters:
        # found at the head, before any gradient was added: the update runs sequentially, as
        # every later one (the generators back where it started, the forwards given up)
        rng.rewind()
        trainer.release_visit_outputs()
        if witness is not None:
            witness.rewind(mark)
        trainer.compute.visit_major_off(VISIT_MAJOR_HEAD)
        return None
    except BaseException as exc:
        rng.rewind()  # the update failed: nothing to check on the way out
        trainer.release_visit_outputs()
        if _out_of_memory(exc):  # what it holds did not fit: the sequential loop from here
            from poros.train.compute import VISIT_MAJOR_OOM

            trainer.compute.visit_major_off(VISIT_MAJOR_OOM.format(error=type(exc).__name__))
        # every micro-batch's visit outputs, inputs and gradients live on in the traceback's
        # frames for as long as the error does (a caller that catches it and retries smaller
        # would run out again): let them go, as poros.moe.card_check does
        import traceback

        traceback.clear_frames(exc.__traceback__)
        raise
    trainer.release_visit_outputs()
    trainer._ran_loop(block_major=True)
    if trainer._sss_source is not None:
        trainer._sss_after_pass()  # one replayable schedule per update
    trainer.compute.cache_after_update(model, shapes)
    return losses


def _drive(trainer: "PorosTrainer", runner: Any, batches: List[Batch], rng: "UpdateRng",
           head_fns: Optional[List[HeadFn]]) -> List[torch.Tensor]:
    from poros.moe.store import EXPERT_DQ_CACHE

    G = len(batches)
    text = trainer.model.get_decoder()
    visits = len(runner.schedule)
    replay = _Replay(G)
    runner.release_outputs()  # a new forward: what an unfinished one kept goes
    # every adapter gradient as the update finds it: a failure puts them all back (none of the
    # update's partial sums stays), the fold leaving these tensors untouched
    params = list({id(p): p for ps in _visit_param_lists(runner).values() for p in ps}.values())
    before = [p.grad for p in params]
    runner.lockstep, runner.hold = replay, True
    done = False
    try:
        # the embedding and the masks of each micro-batch, as the model's forward makes them
        embeds, ctxs = [], []
        for batch in batches:
            embed = text.embed_tokens(batch["input_ids"])
            embeds.append(embed)
            ctxs.append(text.build_context(embed, batch.get("attention_mask"), None))

        # ---- Forward: each visit for every micro-batch ----
        # the generators as each micro-batch's last visit leaves them: its head starts there, as
        # in the sequential loop (a loss that draws, poros.Run's own, draws the same numbers)
        heads_from: List[Any] = [None] * G
        for position in range(visits):
            replay.target = position
            with EXPERT_DQ_CACHE.held():
                for g in range(G):
                    rng.set(g, 0)  # its keyed states (KeyedRng: the micro-batch)
                    replay.g = g
                    try:
                        text.decode(embeds[g], ctxs[g])
                    except _Ran:
                        if position == visits - 1:
                            heads_from[g] = _rng_state(embeds[g].device)
                        continue
                    raise RuntimeError(f"[Poros visit-major] visit {position} never ran")
            if position + 1 < visits:  # the last stays: the backward starts with it
                runner.release_after(position, 1)

        # ---- Head: each micro-batch's loss as its sequential loop computes it ----
        replay.target = None
        replay.leaves = [{p: tuple(o.detach().requires_grad_(True) for o in outs)
                          for p, outs in replay.outs[g].items()} for g in range(G)]
        losses: List[torch.Tensor] = []
        buffers: List[Dict[Slot, torch.Tensor]] = []
        for g, batch in enumerate(batches):
            rng.set(g, 0)
            _set_rng_state(embeds[g].device, heads_from[g])
            replay.g = g
            leaves = replay.leaves[g]
            slots = [(p, i) for p in sorted(leaves) for i in range(len(leaves[p]))]
            with torch.enable_grad():
                if head_fns is None:  # the classic loop's: its own forward's loss, / G
                    loss = trainer._forward_blockwise_adapter_model(batch)
                    scaled = loss / G
                elif (getattr(getattr(trainer, "head", None), "chunked_run", False)
                      and hasattr(head_fns[g], "from_hidden")):
                    # poros.Run's, on a chunked head: from the decoder's output
                    hidden = trainer.model.get_decoder()(
                        input_ids=batch["input_ids"],
                        attention_mask=batch.get("attention_mask")).last_hidden_state
                    loss = scaled = head_fns[g].from_hidden(hidden, normed=True)
                    del hidden
                else:  # poros.Run's: the caller's loss on the logits, already weighted
                    logits, _ = trainer._forward_train_logits(
                        {"input_ids": batch["input_ids"],
                         "attention_mask": batch.get("attention_mask")})
                    loss = scaled = head_fns[g](logits)
                    del logits
                # the adapters too: the sequential loop's backward would add a gradient that
                # reaches them from the loss directly, which this loop does not
                grads = torch.autograd.grad(scaled, [leaves[p][i] for p, i in slots] + params,
                                            allow_unused=True)
            if any(gr is not None for gr in grads[len(slots):]):
                raise _HeadReachesAdapters()
            grads = grads[:len(slots)]
            buffers.append({s: gr for s, gr in zip(slots, grads) if gr is not None})
            losses.append(loss.detach())
            replay.leaves[g] = {}
            del loss, scaled, grads
        replay.leaves = None

        # from here an adapter's gradient can be written (poros.Run reads it: a failure before
        # this left none of this update's), as the block-major driver says it (block_major.py)
        trainer._adapter_grads_began = True
        # ---- Backward: each visit, last first, for every micro-batch ----
        arena = _arena(trainer)
        if arena is not None:
            arena.begin_update()  # the slabs' bump pointer: every buffer of the last was read
        fold = _Fold(G, _visit_orders(runner, {p: e[0] for p, e in replay.saved[0].items()}),
                     arena, kept=[id(p) for p, g in zip(params, before) if g is not None])
        for position in reversed(range(visits)):
            with EXPERT_DQ_CACHE.held():
                for g in range(G):
                    rng.set(g, 0)
                    _backward(runner, replay, buffers[g], fold, g, position)
            runner.release_after(position, -1)
        fold.finish()
        if arena is not None and hasattr(trainer, "compute"):
            slabs = {k: arena.stats[k] for k in ("slabs", "slab_bytes", "pageable_slabs",
                                                 "kept_on_device", "host_full")}
            if trainer.compute.ran.get("visit_major_waiting") != slabs:
                # where the waiting gradients went: page-locked, ordinary RAM, or the device
                trainer.compute.note(visit_major_waiting=slabs)
        if fold.peak:
            logger.debug("visit-major: %d bytes of adapter gradients waited at most", fold.peak)
        # the generators as the sequential loop leaves them, and its check that every visit was
        # keyed: inside, so that a failure of it puts the gradients back too
        rng.finish()
        done = True
        return losses
    finally:
        runner.lockstep, runner.hold = None, False
        if not done:  # a failure part way: the blocks it loaded go (the kept ones stay), and
            runner.release_unkept()  # the adapters' gradients are what the update found
            for param, grad in zip(params, before):
                param.grad = grad


def _backward(runner: Any, replay: _Replay, buffer: Dict[Slot, torch.Tensor], fold: _Fold,
              g: int, position: int) -> None:
    """Micro-batch g's backward of the visit at ``position``: ``JITVisitFunction.backward`` on
    what its forward saved, with the gradient its outputs gathered (zeros where none came, as
    autograd materializes them); its adapter gradients to ``fold``, its inputs' gradients added
    to the outputs they are, in its inputs' order."""
    key, tensors, state, sources = replay.saved[g].pop(position)
    outs = replay.outs[g].pop(position)
    grad_outputs = []
    for index, out in enumerate(outs):
        grad = buffer.pop((position, index), None)
        grad_outputs.append(grad if grad is not None else
                            torch.zeros(out.shape, dtype=out.dtype, device=out.device))
    del outs
    params = runner.visit_params(key)
    before = [p.grad for p in params]
    for param in params:
        param.grad = None
    try:
        with torch.no_grad():
            result = JITVisitFunction.backward(
                _Saved(runner, key, tensors[0].device, state, tensors), *grad_outputs)
        got = [p.grad for p in params]
    finally:
        for param, grad in zip(params, before):
            param.grad = grad
    fold.add(g, position, params, got)
    for tensor, source, grad in zip(tensors, sources, result[2:], strict=True):
        if grad is None or source is None:  # the embedding: no visit made it
            continue
        if grad.dtype != tensor.dtype:  # as autograd casts a gradient to its input's dtype
            grad = grad.to(tensor.dtype)
        old = buffer.get(source)
        buffer[source] = grad if old is None else old + grad
