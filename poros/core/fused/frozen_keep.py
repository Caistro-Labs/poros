"""Values of block-major's forward pass kept for the rematerialization, and the frozen blocks that
take their room between two passes.

Block-major runs a layer's forward twice an update: once without gradients (the forward pass) and
again with them from the same saved input (the backward pass's rematerialization), so each frozen
GEMM runs twice on the same values. A fused Muse Glimmer layer may keep its frozen outputs (bf16,
``[tokens, width]``) from the first for the second instead: the same input, the same GEMM, so the
same bits, one GEMM fewer. With the down linear's output go small values that spare a few kernels
each: the LoRA's A products (the down one the SwiGLU's only other result) and the last norm's row
scales (its output only roots the gradient). The attention's output (fp32) and log-sum-exps may be
kept too. The LoRA terms and everything else are computed again.

``FrozenKeep`` holds them in one buffer of the size the run's plan grants. ``plan`` says, for the
tokens held at once, which values of which layers are kept: by seconds saved a byte (``mark``),
and within a rank from the last layer down, whose values wait the shortest. They lie in the
buffer from its start, layer after layer as the forward pass makes them; the backward frees them
from the last. So the buffer is full at the LM head and empty at block 0, and what the backward
frees takes the NF4 blocks it ends with (``hold``): the next forward finds them on the GPU, a copy
fewer each, and its values follow them as it passes them.

What the buffer has no room for may, in long rows, wait in page-locked host RAM: a layer's such
values are made in one of two slots, the layers taking turns, copied down as the next layer runs
(``send``) and back into it a layer ahead of their rematerialization (``fetch``): the copies cross
beside the compute, where a value costs as long to compute again as to copy. They take no more host
RAM than the inputs of the update's micro-batches that are not held at once would (``input``,
``rest``).

The driver opens ``scope(g, "keep")`` around micro-batch ``g``'s forward pass of a block and
``scope(g, "use")`` around its rematerialization. The fused compute asks ``take`` for a value, by
the module that owns it and its name there; where there is none it computes it, into ``dest``'s
room where the scope and the plan keep it. A layer graph (``layer_graphs``) writes and reads
static tensors instead (``capturing``). A value is read only by the route that made it: a layer run
eagerly may multiply a few rows by bitsandbytes' own 4-bit kernel where a graph multiplies by the
dequantized weight, in other bits, so a pass on the other route computes its own.
``POROS_FROZEN_KEEP=0`` keeps none.
"""

from __future__ import annotations

import contextlib
import functools
import os
import time
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import torch

ALIGN = 256  # every value's address, as the allocator's: cuBLAS chooses a product's kernel, and so
# its bits, by its operands' too
LONG = 1400  # tokens a row from which the attention's output saves more a byte than o's (_tiers)
SLACK = 1 << 16  # what a layer's alignment may take (some 20 micro-batches')
_ATTR = "_poros_keep"  # on a module that owns values: their Marks by name
Owner = Tuple[torch.nn.Module, str]


class Mark(NamedTuple):
    """A value a layer may keep."""

    layer: int
    rank: int  # what a byte saves falls with it (``_tiers``)
    width: int  # numbers a token
    dtype: torch.dtype
    work: int = 0  # its GEMM's multiply-adds a token
    padded: bool = False  # kept with the padding's rows

    @property
    def bytes(self) -> int:
        return self.width * (2 if self.dtype == torch.bfloat16 else 4)


_SCOPE: Optional[Tuple["FrozenKeep", int, str]] = None
#: inside a layer graph's capture: (whether it writes them, (owner's id, name) -> static tensor)
_CAPTURE: Optional[Tuple[bool, Dict[Tuple[int, str], torch.Tensor]]] = None


def enabled() -> bool:
    return os.environ.get("POROS_FROZEN_KEEP", "1").strip().lower() not in ("0", "false", "off",
                                                                          "no")


def mark(layers: List[torch.nn.Module], on: bool = True) -> None:
    """Say what a model's fused Muse Glimmer ``layers`` (every one, in order: a mark's layer is the
    driver's block) may keep, most seconds saved a byte first (a frozen GEMM's are its input width;
    the attention's at rows of about 2,000 tokens); not ``on``: nothing. The attention's are kept
    with the padding's rows (its backward scales a tile by all of them)."""
    from poros.core.fused_tiles import pad

    for m in (m for layer in layers for m in layer.modules()):
        vars(m).pop(_ATTR, None)
    if not on:
        return

    def own(module: torch.nn.Module, rank: int, width: int, dtype: torch.dtype = torch.float32,
            work: int = 0, padded: bool = False, what: str = "") -> None:
        vars(module).setdefault(_ATTR, {})[what] = Mark(i, rank, width, dtype, work, padded)

    def out(rank: int, *linears: Any) -> None:
        for m in linears:
            base, n = m.base_layer, int(m.base_layer.out_features)
            own(base, rank, n, torch.bfloat16, n * int(base.in_features))

    for i, layer in enumerate(layers):
        attn, mlp = layer.self_attn, layer.mlp
        out(0, mlp.down_proj)
        for group in ((attn.q_proj, attn.k_proj, attn.v_proj), (attn.gate_proj,), (attn.o_proj,),
                      (mlp.gate_proj, mlp.up_proj), (mlp.down_proj,)):  # their LoRA A products
            ranks = [m.lora_A[m.active_adapters[0]].weight.shape[0] for m in group]
            own(group[0], 0, sum(pad(int(r)) for r in ranks))
        own(layer.post_feedforward_layernorm, 0, 1)
        out(1, mlp.gate_proj, mlp.up_proj)
        out(2, attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj)  # as much a byte, but small
        width = int(attn.q_proj.base_layer.out_features)
        own(attn, 3, width, padded=True, what="out")
        own(attn, 3, width // int(attn.head_dim), padded=True, what="lse")
        out(4, attn.o_proj)


def owners(module: torch.nn.Module) -> List[Owner]:
    """The values the modules of ``module`` own, in module order."""
    return [(m, what) for m in module.modules() for what in vars(m).get(_ATTR, ())]


def mark_of(owner: Owner) -> Mark:
    return vars(owner[0])[_ATTR][owner[1]]


class FrozenKeep:
    """The kept values, by (owner, name, micro-batch), and the held blocks, in ``budget`` bytes."""

    long = LONG

    def __init__(self, budget: int, model: torch.nn.Module, block: int = 0) -> None:
        self.budget, self.block = int(budget), int(block)  # ``block``: the largest one's bytes
        # each with whether a replay made it, and whether it lies in a slot
        self.held: Dict[Tuple[int, str, int], Tuple[torch.Tensor, bool, bool]] = {}
        self.kept = self.used = 0  # this run's counts (receipts)
        marks = [mark_of(o) for o in owners(model)]
        self.ranks = 1 + max((m.rank for m in marks), default=-1)
        self.layers = 1 + max((m.layer for m in marks), default=-1)
        # a layer's bytes by rank: a token's, and a padded token's
        self.size = [[(0, 0)] * self.ranks for _ in range(self.layers)]
        self.share = [0.0] * self.ranks  # of a layer's frozen GEMMs
        work = sum(m.work for m in marks)
        for m in marks:
            a, b = self.size[m.layer][m.rank]
            self.size[m.layer][m.rank] = (a, b + m.bytes) if m.padded else (a + m.bytes, b)
            self.share[m.rank] += m.work / work
        self.first = [self.layers] * self.ranks  # the first layer of each rank kept
        self.buffer: Optional[torch.Tensor] = None
        self.top = 0  # the values' end in it
        self.starts: Dict[int, int] = {}  # a layer's first value
        self.blocks: List[int] = []  # held, in the order they came: the last ones of a backward
        self.slots = self.next = (0, -1)  # block 0's place and the last block with one
        self.costs = (0.0, 0.0)  # of a layer's copy and dequantization (``measure``)
        self.end = 0  # of the room the values have now: the lowest block held
        # the values that wait in host RAM: their two slots' bytes, those of an update's tokens it
        # may take (a token's block inputs), and the tokens of the update that wait outside this
        # pass, padded as their inputs are
        self.slot, self.input, self.rest = 0, 0, 0
        self.ring = torch.empty(0)
        self.sent: Dict[int, List[int]] = {}  # a layer's ranks that go there, by the plan
        self.away: Dict[int, Tuple[int, Any]] = {}  # a layer's copy there: its bytes and place
        self.filling, self.filled = -1, 0  # the layer whose slot is written, and its bytes so far
        self.filed: List[Tuple[int, str, int]] = []  # its values
        self.landed: List[Any] = [None, None]  # a slot's last copy, out or in
        # what a read is checked against (``pop``): the layer each slot's values are of, and the
        # first layer whose room in the buffer the backward has given away
        self.inside, self.given = [-1, -1], self.layers

    def _bytes(self, layer: int, rank: int, held: Tuple[int, int]) -> int:
        (a, b), (tokens, padded) = self.size[layer][rank], held
        return a * tokens + b * padded

    @staticmethod
    def _tiers(length: int) -> List[Tuple[int, ...]]:
        """The ranks in the order rows of ``length`` tokens keep them, those together that a layer
        keeps whole or not at all. In short rows the attention's are computed again: its kernel's
        time falls with the row's length (0.009 s for a GiB kept at 430 tokens on an RTX 4090, o's
        0.03), and their layer graphs, one for each set of values, are then of three kinds."""
        return [(0,), (1,), (2,), (3,), (4,)] if length >= LONG else [(0,), (1, 2, 4)]

    def need(self, tokens: int, length: int = LONG) -> int:
        """Bytes that hold every value of every layer for ``tokens`` at once."""
        return sum(SLACK + sum(self._bytes(i, r, (tokens, tokens))
                               for tier in self._tiers(length) for r in tier)
                   for i in range(self.layers))

    def slot_for(self, tokens: int, room: int) -> int:
        """The bytes of a slot for the values that go to host RAM: a layer's small ones (all but the
        MLP's outputs) for ``tokens`` at once, at most a fiftieth of the ``room``."""
        n = sum(self._bytes(0, r, (tokens, tokens)) for r in range(2, self.ranks)) + SLACK
        return min(n, room // 50) // ALIGN * ALIGN

    def plan(self, held: Tuple[int, int], length: int = LONG) -> int:
        """What a forward pass keeps that holds ``held`` at once (its layers' tokens, and those with
        the graphs' padding), its rows ``length`` tokens; returns its bytes. Where those reach a
        held block before the pass does, it is not in ``blocks`` any more (the caller releases
        it)."""
        used, room = 0, self.budget - self.layers * SLACK
        self.clear()  # a value the last pass left unread is never this one's
        self.first = [self.layers] * self.ranks
        for tier in self._tiers(length):
            for layer in reversed(range(self.layers)):
                n = sum(self._bytes(layer, rank, held) for rank in tier)
                if used + n > room:
                    break
                used += n
                for rank in tier:
                    self.first[rank] = layer
        end, w = 0, self.block
        ends = []  # where each layer's values end
        for layer in range(self.layers):
            end += sum(self._bytes(layer, r, held) for r in range(self.ranks)
                       if layer >= self.first[r]) + SLACK
            ends.append(end)
        self.blocks = [b for b in self.blocks if self._slot(b) >= ends[b]]
        self.end = min([self.budget] + [self._slot(b) for b in self.blocks])
        self.next, low = (0, -1), 0
        # block b's place: past what layer b keeps (the last one waits for its backward as it is)
        for b, e in enumerate(ends[:-1] if w else ()):
            low = max(low, -(-(e - b * w) // ALIGN) * ALIGN)
            if low + (b + 1) * w <= self.budget:
                self.next = (low, b)
        self._plan_sent(held, length)
        return used

    def _plan_sent(self, held: Tuple[int, int], length: int) -> None:
        """Which of the values without room go to host RAM: tier by tier, what a layer's slot and
        the host's share hold."""
        self.sent, slot = {}, {}
        left = min(self.input * self.rest, self.slot * self.layers)
        for tier in self._tiers(length) if left > 0 else ():
            for layer in reversed(range(self.layers)):
                n = sum(self._bytes(layer, rank, held) for rank in tier)
                used = slot.get(layer, SLACK)
                if layer < self.first[tier[0]] and used + n <= self.slot and n <= left:
                    slot[layer], left = used + n, left - n
                    self.sent.setdefault(layer, []).extend(tier)

    def _reset_slot(self) -> None:
        self.filling, self.filled, self.filed = -1, 0, []

    def _slot(self, block: int) -> int:
        return self.slots[0] + block * self.block

    def begin_backward(self) -> None:
        """The blocks' places, by the plan of the pass that ran (the next one's is about it)."""
        self.slots = self.next

    def hold(self, block: int) -> Optional[torch.Tensor]:
        """After ``block``'s backward: its values go, and where that leaves room for its weights
        until the next forward, the place they take."""
        self.given = block
        self.top = min([self.top] + [at for i, at in self.starts.items() if i >= block])
        self.starts = {i: at for i, at in self.starts.items() if i < block}
        at = self._slot(block)
        if block > self.slots[1] or at < self.top or self.buffer is None:
            return None
        self.blocks.append(block)
        return self.buffer[at:at + self.block]

    def passed(self, block: int) -> None:
        """The forward pass has run ``block``: its place is free."""
        if block in self.blocks:
            self.blocks.remove(block)
            self.end = min([self.budget] + [self._slot(b) for b in self.blocks])

    def room(self, module: torch.nn.Module, what: str, g: int, rows: int, replayed: bool = False
             ) -> Optional[torch.Tensor]:
        """Room for ``module``'s value ``what`` of micro-batch ``g``, [rows, width] (``replayed``: a
        graph computed it); None where the plan does not keep it."""
        m = vars(module).get(_ATTR, {}).get(what)
        if m is None or self.buffer is None:
            return None
        n = rows * m.bytes
        if m.layer < self.first[m.rank]:
            of, at = self.ring, self._in_slot(m, n)
        else:
            of, at = self.buffer, self.top if self.top + n <= self.end else -1
            if at >= 0:
                self.starts.setdefault(m.layer, at)
                self.top = at + -(-n // ALIGN) * ALIGN
        if at < 0:
            return None
        t = of[at:at + n].view(m.dtype).view(rows, m.width)
        self.held[(id(module), what, g)] = (t, replayed, of is self.ring)
        if of is self.ring:
            self.filed.append((id(module), what, g))
        self.kept += 1
        return t

    def _in_slot(self, m: Mark, n: int) -> int:
        """Where a value of ``n`` bytes that goes to host RAM lies in the slots (-1: nowhere)."""
        if m.rank not in self.sent.get(m.layer, ()):
            return -1
        side = m.layer % 2
        if self.filling != m.layer:
            self.filling, self.filled, self.filed = m.layer, 0, []
            self.inside[side] = m.layer
            if self.landed[side] is not None:  # what the slot held before is on its way
                torch.cuda.current_stream().wait_event(self.landed[side])
        at = self.filled
        if at + n > self.slot:
            return -1
        self.filled = at + -(-n // ALIGN) * ALIGN
        return side * self.slot + at

    def _side(self, layer: int, n: int) -> torch.Tensor:
        return self.ring[layer % 2 * self.slot:][:n]

    def send(self, layer: int, host: Any) -> None:
        """After ``layer``'s forward: its slot's values start for host RAM (``host``, a
        poros.core.boundary_offload.BoundaryOffload), but the last two layers', whose slots no
        later one takes. Where the host locks no more memory they are computed again."""
        n = self.filled if self.filling == layer else 0
        if n and layer < self.layers - 2:
            place = host.send(self._side(layer, n))
            if place is None:
                self.input = 0  # nor for the next updates'
                for key in self.filed:
                    del self.held[key]
                self._reset_slot()
                return
            self.away[layer], self.landed[layer % 2] = (n, place[0]), place[1]

    def fetch(self, layer: int, host: Any) -> None:
        """As the backward of the layer after ``layer`` starts: what waits for ``layer``'s comes
        back to its slot, whose last reader (two layers on) is queued."""
        n, place = self.away.pop(layer, (0, None))
        if n:
            self.landed[layer % 2] = host.fetch_into(place, self._side(layer, n))
            self.inside[layer % 2] = layer

    def pop(self, module: torch.nn.Module, what: str, g: int, replays: bool
            ) -> Optional[torch.Tensor]:
        """The value, once, for a pass that ``replays`` or not: the one its own route made. Raises
        where its bytes are another layer's by now."""
        t, replayed, slotted = self.held.pop((id(module), what, g), (None, replays, False))
        if t is None or replayed != replays:
            return None
        layer = vars(module)[_ATTR][what].layer
        if (self.inside[layer % 2] != layer) if slotted else layer >= self.given:
            raise RuntimeError(f"kept values: layer {layer}'s were written over before their read")
        self.used += 1
        return t

    def clear(self) -> None:
        """No value waits (the held blocks do: the next update's forward takes them)."""
        self.held.clear()
        self.starts.clear()
        self.away.clear()
        self.top, self.given = 0, self.layers
        self._reset_slot()

    def resize(self, budget: int, device: torch.device, slot: int = 0) -> None:
        """A buffer of ``budget`` bytes (none where the GPU has not that much left), of them two
        slots of ``slot`` for the values that wait in host RAM, between two updates, its blocks
        released."""
        self.clear()
        self.blocks, self.buffer, self.ring = [], None, torch.empty(0)
        self.budget = self.slot = 0
        torch.cuda.empty_cache()  # what the allocator holds unused goes to it
        try:
            whole = torch.empty(int(budget), dtype=torch.uint8, device=device)
        except torch.OutOfMemoryError:  # another process took it since
            return
        self.slot = slot // ALIGN * ALIGN if budget > 4 * slot else 0
        self.budget = (int(budget) - 2 * self.slot) // ALIGN * ALIGN
        self.buffer, self.ring = whole[:self.budget], whole[self.budget:]

    @contextlib.contextmanager
    def scope(self, g: int, mode: str) -> Iterator[None]:
        global _SCOPE
        was, _SCOPE = _SCOPE, (self, g, mode)
        try:
            yield
        finally:
            _SCOPE = was

    def measure(self, layer: torch.nn.Module, load: Callable[[], None]) -> None:
        """Time a block's copy to the GPU (``load``, of the block that is ``layer``) and a layer's
        dequantization there, in tokens of its frozen GEMMs: what a pass of fewer micro-batches
        costs (``spans``)."""
        from poros.core.nf4_cache import dequantized_weight

        bases = [m for m, what in owners(layer) if mark_of((m, what)).work]
        size = [m.in_features * m.out_features for m in bases]
        base = bases[size.index(max(size))]

        def seconds(f: Callable[[], Any]) -> float:
            torch.cuda.synchronize()
            start = time.perf_counter()
            f()
            torch.cuda.synchronize()
            return time.perf_counter() - start

        copy = seconds(load)
        weight = functools.partial(dequantized_weight, base.weight, base.weight.quant_state,
                                   torch.bfloat16)
        dequant = min(seconds(weight) for _ in range(3))
        w = weight()
        x = w.new_zeros(1024, base.in_features)
        token = min(seconds(lambda: x @ w.t()) for _ in range(3)) / 1024
        self.costs = (copy / token * max(size) / sum(size), dequant / token)

    def spans(self, tokens: List[int], length: int = LONG) -> List[range]:
        """The micro-batches (of ``tokens`` each, in rows of up to ``length``) that go forward,
        through the head and back together, in order: all of them, or fewer at a time where the
        values of fewer, which more of the buffer then holds, save more work than the weights'
        extra dequantizations and copies cost. A copy costs what the compute beside it does not
        cover (measured on an RTX 4090): a forward takes 1.25 times its frozen GEMMs, and copies no
        block held; a backward 1.8 times a forward's GEMMs and most of what it computes again, and
        copies a block and its inputs (a fifth of a block)."""
        copy, dequant = self.costs

        def gain(n: int) -> float:
            self.rest = sum(tokens) - n
            self.plan((n, n), length)
            kept = sum(w * (1 - f / self.layers) for w, f in zip(self.share, self.first))
            sent = sum(self._bytes(i, r, (n, n)) for i, ranks in self.sent.items() for r in ranks)
            kept += sum(self.share[r] for ranks in self.sent.values() for r in ranks) / self.layers
            streamed = 1 - (self.next[1] + 1) / self.layers
            back = 1.2 + sent / (self.layers * self.block or 1)  # copies beside a backward
            return self.layers * (kept * n - 2 * dequant - streamed * max(0.0, copy / 1.25 - n)
                                  - max(0.0, back * copy / (2.7 - 0.9 * kept) - n))

        blocks, self.blocks = self.blocks, []
        best = [(0.0, 0)]  # of the first micro-batches: the gain, and where their last span begins
        for end in range(1, len(tokens) + 1):
            best.append(max((best[at][0] + gain(sum(tokens[at:end])), at) for at in range(end)))
        self.blocks = blocks
        out, end = [], len(tokens)
        while end:
            out.append(range(best[end][1], end))
            end = best[end][1]
        return out[::-1]


@contextlib.contextmanager
def reopened(scope: Any) -> Iterator[None]:
    """The scope that was open when a rematerialization's backward was put off to ``autograd.grad``
    (``current``), open again for it."""
    global _SCOPE
    was, _SCOPE = _SCOPE, scope
    try:
        yield
    finally:
        _SCOPE = was


def current() -> Any:
    return _SCOPE


def _open(mode: str) -> bool:
    return _SCOPE is not None and _SCOPE[2] == mode


def take(module: torch.nn.Module, rows: int, what: str = "") -> Optional[torch.Tensor]:
    """``module``'s kept value ``what`` for an eager call on ``rows`` tokens (or a graph's capture),
    taken out of the store; None: the call computes it."""
    if _CAPTURE is not None:
        return None if _CAPTURE[0] else _CAPTURE[1].get((id(module), what))
    if not _open("use"):
        return None
    t = _SCOPE[0].pop(module, what, _SCOPE[1], False)  # type: ignore[index]
    return t if t is not None and t.shape[0] == rows else None


def dest(module: torch.nn.Module, rows: int, what: str = "") -> Optional[torch.Tensor]:
    """Where a call that computes ``module``'s value ``what`` ([rows, width]) writes it to keep it;
    None: nowhere."""
    if _CAPTURE is not None:
        return _CAPTURE[1].get((id(module), what)) if _CAPTURE[0] else None
    if not _open("keep"):
        return None
    return _SCOPE[0].room(module, what, _SCOPE[1], rows)  # type: ignore[index]


def put(module: torch.nn.Module, t: torch.Tensor, what: str = "") -> None:
    """``dest`` for a value computed elsewhere: copied there."""
    out = dest(module, t.shape[0], what)
    if out is not None:
        out.copy_(t)


@contextlib.contextmanager
def capturing(writes: bool, owned: List[Owner],
              tensors: Sequence[Optional[torch.Tensor]]) -> Iterator[None]:
    """A layer graph's capture: its values go to ``tensors``, one for each of ``owned``
    (``writes``), or come from those that are not None."""
    global _CAPTURE
    was, _CAPTURE = _CAPTURE, (writes, {(id(m), what): t for (m, what), t in zip(owned, tensors)
                                        if t is not None})
    try:
        yield
    finally:
        _CAPTURE = was


def offer(owned: List[Owner], statics: Callable[[], List[torch.Tensor]], tokens: int) -> None:
    """A forward pass's replay wrote ``statics`` ([rows, length, width] each): they are copied to
    where the scope and the plan keep them, a single row's first ``tokens`` positions alone where
    the padding's are not kept."""
    if _open("keep"):
        moves = []
        for (m, what), t in zip(owned, statics()):
            if t.shape[0] == 1 and not mark_of((m, what)).padded:
                t = t[:, :tokens]
            out = _SCOPE[0].room(m, what, _SCOPE[1],  # type: ignore[index]
                                 t.shape[0] * t.shape[1], True)
            if out is not None:
                moves.append((out, t.reshape(out.shape)))
        copy_all(moves)


def copy_all(moves: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Each ``(to, from)`` copied, a dtype's together: one launch, not one a tensor."""
    for dtype in {t.dtype for t, _ in moves}:
        to, of = zip(*(m for m in moves if m[0].dtype == dtype))
        torch._foreach_copy_(to, of)


def replays(owned: List[Owner]) -> List[Optional[torch.Tensor]]:
    """What a forward pass's replay kept of ``owned``, for the open scope's rematerialization to
    replay with, taken out of the store."""
    if not _open("use"):
        return [None] * len(owned)
    return [_SCOPE[0].pop(m, what, _SCOPE[1], True) for m, what in owned]  # type: ignore[index]
