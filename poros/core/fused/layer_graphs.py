"""Whole-layer CUDA graphs of a dense Qwen3.5 or Muse Glimmer decoder layer under the fused
compute.

At rows of a few hundred tokens a Qwen3.5 decoder layer's forward and backward are short GPU work
behind a long host: about 360 kernels for 8.8 ms of GPU time a forward and backward at one row
of 285 tokens of Qwen3.8-27B on an RTX 4090, and 18 to 23 ms of wall time, the host's Python and
launches (EPYC 7502). ``install`` routes such a layer's calls through graphs that replay it: one
graph pass instead of the launches.

One graph serves every layer of a kind (same class, attention type, parameter shapes and LoRA
scalings) at one shape (rows x length rounded up to 64 tokens, at most ``MAX_TOKENS``). It reads
static copies, not the layer's own tensors: before each replay the layer's parameters (LoRA
weights, norms, the convolution, ...) are copied into the kind's static tensors, and its NF4
weights dequantized into a static bf16 slab (bitsandbytes' own dequantization, as its forward
does where it dequantizes and multiplies). Inside the graph the frozen GEMMs read that slab
(``poros.core.fused.lora._frozen`` / ``_frozen_grad``). A forward that will run its backward
replays a captured instance whose saved state it keeps, so the up to ``INSTANCES`` layers of a
block can await their backwards at once (all graphs share one memory pool: ``_Inst`` says when
one may replay); the backward re-copies its layer's tensors before it replays. The graphs take
at most ``BUDGET_SHARE`` of the card (a run's kept blocks leave it free).

Values: inputs are padded with zeros to the graph's length; the layer is causal, so the real
positions see the same inputs, but the GEMMs run on more rows and may take other kernels, and
where bitsandbytes would run its own NF4 kernel the slab's GEMM is cuBLAS: results agree with the
unpadded eager layer to bf16 rounding of the frozen outputs, not bit for bit (a replay is the eager
layer on the padded input bit for bit; tests/gpu). A call a graph would serve that runs eagerly
instead (past the budget, no free instance, the graphs off after a capture ran out of memory)
runs on the padded input too: whether a call replays depends on memory, so it must never change a
value; runs stay deterministic and streamed equals resident. A call no graph serves (an attention
mask, LoRA dropout, longer rows, ...) runs the layer's
own forward, as it does on every path; the sequential path's checkpointed calls run on the
padded input eagerly. ``POROS_LAYER_GRAPHS=0`` keeps every layer eager and
unpadded.
"""

from __future__ import annotations

import contextlib
import logging
import os
import types
import weakref
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable

from poros.core import graph_key
from poros.core.fused import down_keep, frozen_keep

logger = logging.getLogger(__name__)

ENV = "POROS_LAYER_GRAPHS"
LAYERS = ("Qwen3_5DecoderLayer", "MuseGlimmerTextDecoderLayer")
#: Layers whose right-padded micro-batches run row by row through the graphs (``tag_rows``,
#: ``_by_rows``). Muse Glimmer's run masked and eager: its rows through the graphs met an illegal
#: memory access on an RTX 4090 (4 x 1 rows, blocks streamed), not yet found.
ROW_LAYERS = ("Qwen3_5DecoderLayer",)
CHUNK = 64
#: rows x padded length above which a layer runs eagerly (its kernels, not their launches, set
#: its time there: 4 rows of 285 tokens already run at the GPU's pace)
MAX_TOKENS = 1024
#: forward instances a kind and shape may hold awaiting their backwards (a block's layers)
INSTANCES = 4
_ORIG = "_poros_lg_orig_forward"
_NOPE = 1  # the width of a NoPE layer's stand-in rotary inputs
_KWARGS = frozenset(("use_cache", "output_attentions", "cache_position", "position_ids"))


#: the share of the card the graphs (their pool, inputs, copies and slab) may take; past it a
#: shape without graphs runs eagerly. A shape's graphs (a block's 3 + 1 instances and two no-grad
#: forwards) take about 1.5 GiB at the 27B's widths and 300 to 450 tokens (a quarter of a 24 GiB
#: card: 4 of the 10 shapes of its 1x4 comparison rows, 103 to 651 tokens; a third peaked at
#: 24,046 of the RTX 4090's 24,564 MiB)
BUDGET_SHARE = 0.25


class _St:
    kinds: Dict[tuple, "_Kind"] = {}
    slab: Dict[Any, torch.Tensor] = {}  # device -> the bf16 slab of dequantized weights
    holds: Dict[Any, tuple] = {}  # device -> the linears whose weights the slab holds now
    side: Dict[Any, Any] = {}  # device -> (the graphs' one memory pool, capture stream)
    used: Dict[Any, int] = {}  # device -> bytes the captures and copies reserved
    limit: Dict[int, int] = {}  # device index -> the most a run found room for (``limit``)
    visit = 0  # the block visit under way (``visiting``); 0: none
    visits = 0  # so far
    seq = 0  # captures so far: a graph's place in the pool's history
    pending: List["_Inst"] = []  # forwards replayed with grad, awaiting their backwards
    off: Optional[str] = None
    stats: Dict[str, int] = {}


@contextlib.contextmanager
def visiting() -> Iterator[None]:
    """A block's calls for an update's micro-batches, between which no parameter changes: a layer's
    are copied for the first of them alone."""
    _St.visits += 1
    was, _St.visit = _St.visit, _St.visits
    try:
        yield
    finally:
        _St.visit = was


def _count(key: str) -> None:
    _St.stats[key] = _St.stats.get(key, 0) + 1


def stats() -> Dict[str, int]:
    """Replays and eager calls by reason so far (for tests and receipts)."""
    return dict(_St.stats)


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def _is_4bit(p: torch.Tensor) -> bool:
    return type(p).__name__ == "Params4bit"


class _Kind:
    """The layers that share graphs: their tensors' static copies and dequantization slots."""

    def __init__(self, layer: nn.Module, device: torch.device) -> None:
        from poros.core import fused

        self.lins = [m for m in layer.modules() if fused._static_ok(m)]
        self.names = [n for n, p in layer.named_parameters() if not _is_4bit(p)]
        params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
        self.copies = [torch.empty_like(p) for p in params]
        self.train = [i for i, p in enumerate(params) if p.requires_grad]
        shapes = [tuple(m.base_layer.weight.quant_state.shape) for m in self.lins]
        need = sum(a * b for a, b in shapes)
        r0 = torch.cuda.memory_reserved(device)
        slab = _St.slab.get(device)
        if slab is None or slab.numel() < need:  # a kind keeps the slab its graphs read
            slab = _St.slab[device] = torch.empty(need, dtype=torch.bfloat16, device=device)
        self.slab = slab
        _St.used[device] = _St.used.get(device, 0) + torch.cuda.memory_reserved(device) - r0
        self.alive = True  # False once clear() dropped it
        self.shapes: Dict[tuple, List["_Inst"]] = {}
        self.nograd: Dict[tuple, "_Inst"] = {}
        self.whole: Dict[tuple, "_Inst"] = {}  # forward and backward in one graph (_Whole)
        # frozen_keep: what the layer may keep, and the buffers its no-grad graphs write it to and
        # its whole graphs read it from (every shape's at their front)
        self.marks = [frozen_keep.mark_of(o) for o in _owners(layer)]
        self.buffers: List[torch.Tensor] = []
        self.inputs: Dict[Tuple[str, int], torch.Tensor] = {}  # a no-grad or whole graph's
        self.shaped: Dict[Tuple[int, int], List[torch.Tensor]] = {}  # ``statics``' by shape
        self.visit: Any = None  # the block visit that filled ``copies`` (``_St.visit``)

    def views(self) -> List[torch.Tensor]:
        slab, out, at = self.slab, [], 0
        for m in self.lins:
            n, k = m.base_layer.weight.quant_state.shape
            out.append(slab[at:at + n * k].view(n, k))
            at += n * k
        return out

    def input(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """The static input ``name`` of a graph nothing of which outlives its replay (a no-grad
        forward, a whole layer), like ``t`` ([rows, length, width]) and holding its values: every
        such graph's is the front of one buffer."""
        key = (name, t.shape[2])
        buf = self.inputs.get(key)
        if buf is None or buf.numel() < t.numel():
            buf = self.inputs[key] = t.new_empty(max(t.numel(), MAX_TOKENS * t.shape[2]))
        return buf[:t.numel()].view(t.shape).copy_(t.detach())

    def statics(self, rows: int, length: int) -> List[torch.Tensor]:
        """The kept values' static tensors ([rows, length, width] each)."""
        if not self.buffers:
            self.buffers = [torch.empty(MAX_TOKENS, m.width, dtype=m.dtype, device=self.slab.device)
                            for m in self.marks]
        found = self.shaped.get((rows, length))
        if found is None:
            found = self.shaped[(rows, length)] = [t[:rows * length].view(rows, length, -1)
                                                  for t in self.buffers]
        return found

    def load(self, params: List[torch.Tensor], lins: List[nn.Module],
             device: torch.device) -> None:
        """Copy a layer's tensors into the copies and dequantize its weights into the slab,
        unless the slab holds them already (the same layer's last load: its NF4 weights are
        frozen, so the same bytes; a block of one layer replays it G times in a row)."""
        key = tuple(id(m) for m in lins)
        if not _St.visit or self.visit != (_St.visit, key):  # else its last call was this layer
            torch._foreach_copy_(self.copies, [p.detach() for p in params])
            self.visit = (_St.visit, key)
        if _St.holds.get(device) == key and self.slab is _St.slab.get(device):
            _count("slab kept")
            return
        _St.holds.pop(device, None)
        for m, out in zip(lins, self.views()):
            _dequant_into(m.base_layer.weight, out)
        if self.slab is _St.slab.get(device):  # not an older one, which a backward that waited
            _St.holds[device] = key  # through ``clear`` still reads: the next slab holds nothing


def _dequant_into(weight: torch.Tensor, out: torch.Tensor) -> None:
    """bitsandbytes' dequantize-then-``F.linear`` fallback's weight (``_dequant_linear_fallback``,
    0.50): the nested absmax rebuilt, then the 4-bit weight dequantized into ``out``."""
    from bitsandbytes.backends.cuda import ops

    qs = weight.quant_state
    absmax = qs.absmax
    if qs.nested:
        absmax_dq = torch.empty_like(qs.absmax, dtype=torch.float32)
        ops._dequantize_blockwise_impl(qs.absmax, qs.state2.absmax, qs.state2.code, 256,
                                       torch.float32, out=absmax_dq)
        absmax = absmax_dq + qs.offset
    ops._dequantize_4bit_impl(weight.view(-1, 1), absmax, qs.blocksize, qs.quant_type,
                              out.dtype, out=out)


class _Token:
    """Lives as long as the autograd node of one replayed forward."""


class _Inst:
    """One shape's graphs: a no-grad forward, or a forward and its backward. ``seq``: its place
    in the shared pool's history. A later capture never takes memory an earlier one still holds
    (a forward's saved state is kept for good: its backward is captured retaining it), but an
    earlier one's working memory may since hold a later one's saved state: so a graph replays
    only while no forward captured after it awaits its backward (``_last_pending``)."""

    def __init__(self) -> None:
        self.token: Optional[weakref.ref] = None
        self.down = self.down_in = self.reads = None  # down_keep: kept, static input, to read
        _St.seq += 1
        self.seq = _St.seq

    def busy(self) -> bool:
        return self.token is not None and self.token() is not None


def _last_pending() -> int:
    """The latest capture among the forwards awaiting their backwards (0: none)."""
    _St.pending = [i for i in _St.pending if i.busy()]
    return max((i.seq for i in _St.pending), default=0)


def budget_share(device: torch.device) -> int:
    return int(BUDGET_SHARE * torch.cuda.get_device_properties(device).total_memory)


def budget(device: torch.device) -> int:
    share = budget_share(device)
    return min(share, _St.limit.get(torch.device(device).index or 0, share))


def limit(device: Any, nbytes: int) -> None:
    """The graphs' budget on ``device`` is at most ``nbytes``: what a run has beside what it needs
    (poros.train.compute). A layer without a graph computes the replay's values bit for bit
    (``_padded_eager``), so how many there are changes the time an update takes, never a value."""
    _St.limit[torch.device(device).index or 0] = int(nbytes)


def left(device: Any) -> int:
    """Bytes of the budget no capture or copy has taken yet (0 where the graphs are off)."""
    at = torch.device(device).index or 0
    return max(0, held_back(device) - sum(n for d, n in _St.used.items() if (d.index or 0) == at))


def held_back(device: Any) -> int:
    """Bytes a run leaves free beside the graphs (poros.train.compute's kept blocks): their whole
    budget (0 where they are off), which update 1's peak counts only in part."""
    if _St.off is not None or not enabled():
        return 0
    return budget(device)


@contextlib.contextmanager
def _swapped(layer: nn.Module, kind: _Kind, device: torch.device) -> Iterator[None]:
    """The layer computing from the kind's copies and slab, bitsandbytes' own GEMM barred."""
    import bitsandbytes as bnb

    params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
    lins = kind.lins_of(layer)
    saved = [p.data for p in params]
    orig = bnb.matmul_4bit

    def barred(*args: Any, **kwargs: Any) -> Any:
        raise _Unfit("a frozen GEMM outside the fused linears")

    try:
        for p, s in zip(params, kind.copies):
            p.data = s
        for m, w in zip(lins, kind.views()):
            m.base_layer._poros_wslot = w
        bnb.matmul_4bit = barred
        yield
    finally:
        bnb.matmul_4bit = orig
        for p, d in zip(params, saved):
            p.data = d
        for m in lins:
            m.base_layer.__dict__.pop("_poros_wslot", None)


class _Unfit(RuntimeError):
    pass


def _side(device: torch.device) -> Tuple[Any, Any]:
    s = _St.side.get(device)
    if s is None:
        s = _St.side[device] = (torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=device))
    return s


def _unused(layer: nn.Module) -> bool:
    """Whether ``layer`` runs inside ``fused.output_unused`` (its output only roots a gradient)."""
    mlp = getattr(layer, "mlp", None)
    return any(m is not None and m.__dict__.get("_poros_output_unused", False)
               for m in (layer, mlp))


def _pe(cos: torch.Tensor, sin: torch.Tensor) -> Any:
    """What the layer is handed for a graph's ``cos`` and ``sin``: a NoPE layer (``_NOPE`` wide
    stand-ins) takes none."""
    return None if cos.shape[2] == _NOPE else (cos, sin)


def _call(layer: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # a graph serves every call of its shape: captured with the MLP's down GEMM even inside
    # ``fused.output_unused`` (which changes only an output no gradient reads)
    mlp = getattr(layer, "mlp", None)
    unused = _unused(mlp) if mlp is not None else False
    if unused:
        mlp._poros_output_unused = False
    try:
        out = getattr(layer, _ORIG)(x, position_embeddings=_pe(cos, sin), attention_mask=None)
    finally:
        if unused:
            mlp._poros_output_unused = True
    return out[0] if isinstance(out, tuple) else out


@contextlib.contextmanager
def _stale_streams_ok() -> Iterator[None]:
    """A capture while another call's autograd graph holds the layer's parameters (a right-padded
    micro-batch's earlier rows, ``_by_rows``): their AccumulateGrad nodes still name the default
    stream, which torch refuses inside a capture unless told to use the capturing stream there."""
    get = getattr(torch._C, "_override_stale_capture_stream", None)
    put = getattr(torch._C, "_set_override_stale_capture_stream", None)
    if get is None or put is None:
        yield
        return
    was = bool(get())
    put(True)
    try:
        yield
    finally:
        put(was)


def _unowned(t: torch.Tensor) -> torch.Tensor:
    """``t``, a graph's output, without its hold on the graphs' pool: a later capture may work in
    its memory, since a replay's caller copies the output before anything else replays."""
    make = getattr(torch._C, "_construct_storage_from_data_pointer", None)
    if make is None:  # this torch has none: each length keeps its outputs
        return t
    storage = t.untyped_storage()
    alias = make(storage.data_ptr(), t.device, storage.nbytes())
    return torch.empty(0, dtype=t.dtype, device=t.device).set_(
        alias, t.storage_offset(), t.shape, t.stride())


def _capture(layer: nn.Module, kind: _Kind, inputs: Tuple[torch.Tensor, ...],
             grad: bool, down: Optional[torch.Tensor] = None) -> _Inst:
    """A graph of ``layer``'s forward (and backward, ``grad``) on padded ``inputs``
    (x, cos, sin), warmed up first as torch's capture asks. Without ``grad`` it writes what may
    be kept (``frozen_keep``) to the kind's statics, and its MLP's down output, where that alone
    is kept (``down_keep``), is the graph's ``down``; with ``down`` (a kept one, for its shape) the
    MLP reads a static copy of it (``down_in``) instead of its GEMM."""
    device = inputs[0].device
    pool, side = _side(device)
    r0, a0 = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    inst = _Inst()
    _count("capture")
    kind.load(layer._poros_lg_params, kind.lins_of(layer), device)  # warm up on real values
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), _swapped(layer, kind, device), _stale_streams_ok():
        x, cos, sin = (t.detach().clone() if grad else kind.input(name, t)
                       for name, t in zip(("x", "cos", "sin"), inputs))
        inst.x, inst.cos, inst.sin = x, cos, sin
        inst.down_in = None if down is None else torch.empty_like(down)
        params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
        train = [params[i] for i in kind.train]
        if grad:
            x.requires_grad_(True)
            reads = [inst.down_in] if down is not None else []
            with torch.enable_grad():
                for _ in range(2):
                    with down_keep.capturing(list(reads)):
                        out = _call(layer, x, cos, sin)
                    torch.autograd.grad(out, [x, *train], torch.ones_like(out))
                del out
                inst.fwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(inst.fwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"), \
                        down_keep.capturing(list(reads)):
                    inst.out = _call(layer, x, cos, sin)
                inst.gout = torch.zeros_like(inst.out)
                inst.bwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(inst.bwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"):
                    inst.grads = torch.autograd.grad(inst.out, [x, *train], inst.gout,
                                                     retain_graph=True)
        else:
            with torch.no_grad(), frozen_keep.capturing(True, _owners(layer),
                                                           _static_of(kind, x)):
                for _ in range(2):
                    with down_keep.capturing([]):
                        _call(layer, x, cos, sin)
                inst.fwd = torch.cuda.CUDAGraph()
                rec: List[torch.Tensor] = []
                with torch.cuda.graph(inst.fwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"), \
                        down_keep.capturing(rec):
                    inst.out = _call(layer, x, cos, sin)
                inst.out, inst.down = _unowned(inst.out), rec[0] if rec else None
    torch.cuda.current_stream().wait_stream(side)
    # what stays: the pool's growth, or what the graphs hold from the general cache (their
    # inputs and outputs, saved state), whichever is more
    _St.used[device] = _St.used.get(device, 0) + max(
        torch.cuda.memory_reserved(device) - r0, torch.cuda.memory_allocated(device) - a0, 0)
    return inst


def _static_of(kind: _Kind, x: torch.Tensor, has: Optional[Tuple[bool, ...]] = None
               ) -> List[Optional[torch.Tensor]]:
    """``frozen_keep.capturing``'s tensors for a graph on ``x``: the kind's statics, zeroed (a
    warm-up reads finite values), all of them or those ``has`` names."""
    if not kind.marks or (has is not None and not any(has)):
        return []
    return [t.zero_().view(-1, t.shape[2]) if has is None or has[j] else None
            for j, t in enumerate(kind.statics(*x.shape[:2]))]


def _capture_whole(layer: nn.Module, kind: _Kind, inputs: Tuple[torch.Tensor, ...],
                   has: Tuple[bool, ...] = ()) -> _Inst:
    """One graph of ``layer``'s forward and backward on padded ``inputs`` (x, cos, sin) with the
    grad of its output a static input, inside ``fused.output_unused`` (the MLP's down GEMM
    skipped: no gradient reads the output). Nothing it computes outlives a replay but its
    gradients, so its working memory is the shared pool's for every graph captured later. The
    kept values ``has`` names it reads from the kind's statics (``frozen_keep``)."""
    device = inputs[0].device
    pool, side = _side(device)
    r0, a0 = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    inst = _Inst()
    _count("capture")
    kind.load(layer._poros_lg_params, kind.lins_of(layer), device)
    side.wait_stream(torch.cuda.current_stream())
    orig = getattr(layer, _ORIG)
    with torch.cuda.stream(side), _swapped(layer, kind, device), torch.enable_grad(), \
            _stale_streams_ok(), \
            frozen_keep.capturing(False, _owners(layer), _static_of(kind, inputs[0], has)):
        x, cos, sin = (kind.input(name, t) for name, t in zip(("x", "cos", "sin"), inputs))
        inst.x, inst.cos, inst.sin = x, cos, sin
        x.requires_grad_(True)
        params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
        train = [params[i] for i in kind.train]
        inst.gout = kind.input("gout", torch.zeros_like(x))

        def run() -> Tuple[torch.Tensor, ...]:
            out = orig(x, position_embeddings=_pe(cos, sin), attention_mask=None)
            out = out[0] if isinstance(out, tuple) else out
            return torch.autograd.grad(out, [x, *train], inst.gout)

        for _ in range(2):
            run()
        inst.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(inst.fwd, pool=pool, stream=side, capture_error_mode="thread_local"):
            inst.grads = run()
        inst.grads = tuple(_unowned(g) for g in inst.grads)
    torch.cuda.current_stream().wait_stream(side)
    _St.used[device] = _St.used.get(device, 0) + max(
        torch.cuda.memory_reserved(device) - r0, torch.cuda.memory_allocated(device) - a0, 0)
    return inst


class _Whole(torch.autograd.Function):
    """A recomputed layer whose output only roots the gradient (``fused.output_unused``): the
    forward returns zeros and the backward replays the layer's forward and backward at once
    (``_capture_whole``), or, where it may not replay (a forward captured after it awaits its
    backward), runs them eagerly (``_padded_eager``): the same values bit for bit."""

    @staticmethod
    def forward(ctx: Any, inst: _Inst, layer: nn.Module, kind: _Kind,
                kept: List[Optional[torch.Tensor]],
                x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                *params: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.inst, ctx.layer, ctx.kind, ctx.params = inst, layer, kind, params
        ctx.kept = kept  # the forward pass's values (frozen_keep)
        ctx.save_for_backward(x, cos, sin)
        return x.new_zeros(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor):  # type: ignore[override]
        inst, layer, kind = ctx.inst, ctx.layer, ctx.kind
        x, cos, sin = ctx.saved_tensors
        S = x.shape[1]
        train = [ctx.params[i] for i in kind.train]
        if _last_pending() > inst.seq:
            _count("eager:whole after a later forward")
            ctx.kept = []  # a graph's (frozen_keep): this route computes its own
            x = x.detach().requires_grad_(True)
            with torch.enable_grad():
                out = _padded_eager(layer, x, _pe(cos, sin), {})
                got = torch.autograd.grad(out[0] if isinstance(out, tuple) else out, [x, *train],
                                          grad, allow_unused=True)
            gx, gts = got[0], list(got[1:])
        else:
            kind.load(list(ctx.params), kind.lins_of(layer), grad.device)
            kept = [(static, t.view(x.shape[0], -1, t.shape[1])) for static, t in zip(
                kind.statics(*inst.x.shape[:2]) if any(t is not None for t in ctx.kept) else (),
                ctx.kept) if t is not None]
            _fill(inst, x, cos, sin, (inst.gout, grad), *kept)
            ctx.kept = kept = []
            inst.fwd.replay()
            gx, *gts = _copies([inst.grads[0][:, :S], *inst.grads[1:]])
        gp: List[Optional[torch.Tensor]] = [None] * len(ctx.params)
        for j, i in enumerate(kind.train):
            if ctx.needs_input_grad[7 + i]:
                gp[i] = gts[j]
        return (None, None, None, None, gx if ctx.needs_input_grad[4] else None, None, None, *gp)


def _fill(inst: _Inst, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
          *more: Tuple[torch.Tensor, torch.Tensor]) -> None:
    """A replay's inputs (and ``more``, (static, tensor) pairs): each [rows, S, ...] into its
    static, zeros after it."""
    rotary = () if cos.shape[2] == _NOPE else ((inst.cos, cos), (inst.sin, sin))
    pairs = ((inst.x, x), *rotary, *more)
    frozen_keep.copy_all([(static[:, :t.shape[1]], t) for static, t in pairs])
    tails = [static[:, t.shape[1]:] for static, t in pairs if static.shape[1] > t.shape[1]]
    if tails:
        torch._foreach_zero_(tails)


def _copies(tensors: List[torch.Tensor]) -> List[torch.Tensor]:
    """Copies of a replay's outputs, which the next replay writes over."""
    out = [torch.empty_like(t, memory_format=torch.contiguous_format) for t in tensors]
    frozen_keep.copy_all(list(zip(out, tensors)))
    return out


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, inst: _Inst, kind: _Kind, lins: List[nn.Module], n: int,
                x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                *params: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        kind.load(list(params), lins, x.device)
        _fill(inst, x, cos, sin)
        if inst.down_in is not None:
            inst.down_in.copy_(inst.reads)
        inst.reads = None
        inst.fwd.replay()
        ctx.inst, ctx.kind, ctx.lins, ctx.params, ctx.S = inst, kind, lins, params, x.shape[1]
        ctx.token = token = _Token()
        inst.token = weakref.ref(token)
        _St.pending.append(inst)
        return inst.out[:, :x.shape[1]].clone()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor):  # type: ignore[override]
        inst, kind, S = ctx.inst, ctx.kind, ctx.S
        if inst.token is None or inst.token() is not ctx.token:
            raise RuntimeError("layer graph: a backward found another forward's state")
        _last_pending()
        if any(i.seq > inst.seq for i in _St.pending if i is not inst):
            # backwards run latest first (a block's, reversed): a later forward's saved state
            # may lie in this graph's working memory
            raise RuntimeError("layer graph: a backward ran before a later forward's")
        kind.load(list(ctx.params), ctx.lins, grad.device)
        inst.gout[:, :S].copy_(grad)
        if inst.gout.shape[1] > S:  # a longer call of this shape wrote the tail
            inst.gout[:, S:].zero_()
        inst.bwd.replay()
        inst.token = None
        gx = inst.grads[0][:, :S].clone() if ctx.needs_input_grad[4] else None
        gp: List[Optional[torch.Tensor]] = [None] * len(ctx.params)
        for j, i in enumerate(kind.train):
            if ctx.needs_input_grad[7 + i]:
                gp[i] = inst.grads[1 + j].clone()
        return (None, None, None, None, gx, None, None, *gp)


def _eager(reason: str) -> None:
    if f"eager:{reason}" not in _St.stats:
        logger.debug("layer graphs: a call runs eagerly (%s)", reason)
    _count(f"eager:{reason}")


def _why_not(layer: nn.Module, x: torch.Tensor, pe: Any, mask: Any, past: Any,
             kwargs: Dict[str, Any]) -> Optional[str]:
    if not (x.is_cuda and x.dtype == torch.float32 and x.dim() == 3):
        return "input"
    if mask is not None or past is not None:
        return "mask or cache"
    if set(kwargs) - _KWARGS or kwargs.get("use_cache") or kwargs.get("output_attentions"):
        return "arguments"
    if not (isinstance(pe, tuple) and len(pe) == 2 and all(
            isinstance(t, torch.Tensor) and t.dim() == 3 and t.dtype == torch.float32
            and t.shape[1] == x.shape[1] and t.shape[0] in (1, x.shape[0]) for t in pe)):
        return "rotary"
    length = -(-x.shape[1] // CHUNK) * CHUNK
    if x.shape[0] * length > MAX_TOKENS:
        return "long"
    if torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled():
        return "capturing or autocast"
    return None


def _arithmetic(layer: nn.Module) -> tuple:
    """What chooses the kernels of ``layer``'s call and may change after its model is built, or
    between two runs of a process (``poros.core.graph_key``): torch's switches, attn32's products
    (precision), pinned frozen GEMMs, the full attention's implementation, and the linear
    attention's rule with its own products."""
    from poros.core.fused import attn32

    mods = layer._modules
    attn, gdn = mods.get("self_attn"), mods.get("linear_attn")
    rule = None if gdn is None else gdn.__dict__.get("_poros_linear_attn")
    if rule is not None:  # installed: its module is loaded (the reference's run never loads it)
        from poros.core import linear_attention

        rule = (*rule, linear_attention._ONE[0])
    return (*graph_key.process(), attn32.PRODUCTS[0], layer.__dict__.get("_poros_fixed", False),
            layer.__dict__.get("_poros_two_passes", False),
            getattr(getattr(attn, "config", None), "_attn_implementation", None), rule)


def _kind(layer: nn.Module, device: torch.device, make: bool = True) -> Any:
    """The kind whose graphs serve ``layer`` (None: none may). ``make=False``: whether one may,
    nothing allocated (its key where none exists yet)."""
    from poros.core import fused

    arithmetic = _arithmetic(layer)
    ref = layer.__dict__.get("_poros_lg_kind")  # weak: clear() then frees the kind and its slab
    kind = ref() if ref is not None else None  # once no forward awaits its backward
    if kind is not None and kind.alive and kind.arithmetic == arithmetic:
        return kind
    lins = [m for m in layer.modules() if fused._static_ok(m)]
    if not lins or any(fused._adapter(m) is None or m.base_layer.compute_dtype != torch.bfloat16
                       for m in lins):  # the slab and its GEMMs are bf16
        return None
    from poros.core.fused.lora import Lin

    ls = [Lin(m, m.active_adapters[0]) for m in lins]
    if any(lin.p > 0.0 for lin in ls):
        return None
    key = (type(layer).__name__, getattr(layer, "block_type", None), device, arithmetic,
           tuple((n, tuple(p.shape), p.dtype, p.requires_grad)
                 for n, p in layer.named_parameters() if not _is_4bit(p)),
           graph_key.settings(layer),
           tuple((tuple(m.base_layer.weight.quant_state.shape), lin.s, lin.r)
                 for m, lin in zip(lins, ls)))
    kind = _St.kinds.get(key)
    if kind is None:
        if not make:
            return key
        kind = _St.kinds[key] = _Kind(layer, device)
        kind.arithmetic = arithmetic
    layer._poros_lg_kind = weakref.ref(kind)
    layer._poros_lg_params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
    return kind


#: a mask's attribute ``tag_rows`` sets: its micro-batch's row lengths (right padding)
_ROWS = "_poros_lg_rows"
#: a 2-D padding mask's (and so its layer masks') attribute: its rows are one-row micro-batches
#: run as one (``poros.train.block_major._pack``)
MICRO_BATCHES = "_poros_lg_micro_batches"


def one_row_length(layer: nn.Module, n: int) -> int:
    """The tokens a one-row micro-batch of ``n`` tokens runs ``layer`` at: whole 64-token chunks
    where its graphs serve it (or ``_padded_eager``, their values; a NoPE layer's too), else
    ``n``."""
    L = -(-n // CHUNK) * CHUNK
    return L if (_ORIG in vars(layer) and L <= MAX_TOKENS and _kind(
        layer, next(layer.parameters()).device, make=False) is not None) else n


def installed_in(module: nn.Module) -> bool:
    """Whether ``module``'s decoder layers run through the graphs (``install``)."""
    layers = getattr(module, "layers", None)
    return bool(layers) and _ORIG in vars(layers[0])


def takes_rows(backbone: nn.Module) -> bool:
    """Whether ``backbone``'s layers get their micro-batches' row lengths (``tag_rows``): through
    the graphs, and causal where SDPA takes no mask as causal (eager would not)."""
    from poros.core.fused import attention

    return (enabled() and installed_in(backbone)
            and getattr(getattr(backbone, "config", None), "_attn_implementation", None)
            in ("sdpa", attention.LONG_NAME))


def tag_rows(masks: Any, attention_mask: Optional[torch.Tensor]) -> None:
    """Mark a micro-batch's layer masks (a tensor or a dict of them, as the layers receive them)
    with its rows' lengths where its 2-D padding mask ``attention_mask`` is right padding (each
    row's ones, then zeros): a layer called with such a mask then runs each row alone, unpadded
    and unmasked (``_by_rows``). One host read of the [rows, length] mask a micro-batch."""
    if not enabled() or attention_mask is None or attention_mask.dim() != 2:
        return
    found = masks.values() if isinstance(masks, dict) else (masks,)
    tensors = [t for t in found if isinstance(t, torch.Tensor)]
    if not tensors:
        return
    m = attention_mask.detach().to("cpu", torch.bool)
    n = m.sum(1)
    if int(n.min()) < 1 or not torch.equal(m, torch.arange(m.shape[1])[None, :] < n[:, None]):
        return
    rows = tuple(int(v) for v in n)
    one = bool(getattr(attention_mask, MICRO_BATCHES, False))
    for t in tensors:
        setattr(t, _ROWS, rows)
        setattr(t, MICRO_BATCHES, one)


def tag_whole(mask: Any, rows: int, length: int) -> None:
    """Mark a layer mask as one over ``rows`` whole rows of ``length`` (no padding)."""
    if isinstance(mask, torch.Tensor):
        setattr(mask, _ROWS, (length,) * rows)


def tokens(shape: Any, masks: Any) -> Tuple[int, int]:
    """The rows a layer runs a micro-batch of ``shape`` (rows, length, ...) at, its ``masks`` as the
    layer receives them (None: not known, or none): its tokens (a right-padded one's rows' own,
    ``tag_rows``), and those with the graphs' padding."""
    B, S = shape[:2]
    for mask in masks.values() if isinstance(masks, dict) else (masks,):
        rows = getattr(mask, _ROWS, None)
        if rows:  # run packed
            return sum(rows), sum(rows)
    L = -(-S // CHUNK) * CHUNK
    padded = B * L if B * L <= MAX_TOKENS else B * S
    return (S if B == 1 else padded), padded


def _by_rows(layer: nn.Module, x: torch.Tensor, pe: Any, rows: Tuple[int, ...],
             kwargs: Dict[str, Any]) -> torch.Tensor:
    """A right-padded micro-batch's layer call, one row at a time: row r's first ``rows[r]``
    positions through the layer alone (no mask: a causal layer's real positions never read the
    padding after them), the padding's outputs zeros. Each row is then the call a one-row
    micro-batch of its length makes (its graphs, its padding to whole chunks), whatever rows
    share its micro-batch."""
    cos, sin = pe
    S = int(x.shape[1])
    outs = []
    for r, n in enumerate(rows):
        c, s = ((t[r:r + 1] if t.shape[0] > 1 else t)[:, :n] for t in (cos, sin))
        kw = dict(kwargs)
        if kw.get("cache_position") is not None:
            kw["cache_position"] = kw["cache_position"][:n]
        y = layer.forward(x[r:r + 1, :n], position_embeddings=(c, s), attention_mask=None, **kw)
        y = y[0] if isinstance(y, tuple) else y
        outs.append(F.pad(y, (0, 0, 0, S - n)) if n < S else y)
    return torch.cat(outs, 0)


def _drops(layer: nn.Module) -> bool:
    """Whether a dropout of ``layer`` draws now: its rows one at a time would draw other masks."""
    return any(isinstance(m, nn.Dropout) and m.p > 0 and m.training for m in layer.modules())


def _forward(self: nn.Module, hidden_states: torch.Tensor,
             position_embeddings: Any = None, attention_mask: Any = None,
             past_key_values: Any = None, **kwargs: Any) -> torch.Tensor:
    rows = getattr(attention_mask, _ROWS, None) if attention_mask is not None else None
    if (rows is not None and type(self).__name__ in ROW_LAYERS and past_key_values is None
            and hidden_states.dim() == 3
            and len(rows) == hidden_states.shape[0] and max(rows) <= hidden_states.shape[1]
            and isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            and not _drops(self)):
        return _by_rows(self, hidden_states, position_embeddings, rows, kwargs)
    why = _why_not(self, hidden_states, position_embeddings, attention_mask, past_key_values,
                   kwargs)
    rotary = position_embeddings
    if why == "rotary" and position_embeddings is None and _nope_padded(self, hidden_states,
                                                                        attention_mask, kwargs):
        # a NoPE layer (no rotary: Muse Glimmer's full-attention layers): graphed with stand-ins
        # where its two passes are its own (fused.two_passes), but for the few rows bitsandbytes'
        # own kernel multiplies on every path; else it runs padded as a graphed one does, so every
        # layer's calls are whole chunks of rows
        L = -(-hidden_states.shape[1] // CHUNK) * CHUNK
        if not self.__dict__.get("_poros_two_passes") or _own_kernel(
                self, hidden_states.shape[0] * L):
            return _padded_eager(self, hidden_states, None, kwargs)
        rotary, why = (hidden_states[:1, :, :_NOPE].detach(),) * 2, None
    found = _kind(self, hidden_states.device, make=False) if why is None else None
    if why is None and found is None:
        why = "layer"
    if why is not None:
        _eager(why)
        return getattr(self, _ORIG)(hidden_states, position_embeddings=position_embeddings,
                                    attention_mask=attention_mask,
                                    past_key_values=past_key_values, **kwargs)
    from poros.core import rule_graphs

    if _St.off is not None or rule_graphs._saving_hooks():
        # graphs off, or saved-tensor hooks on (the sequential path's checkpoint: a forward
        # there awaits its recompute's backward, so instances would pile up): the replay's
        # values, eagerly, so the sequential path computes what block-major does
        if _St.off is None:
            _eager("saved-tensor hooks")
        return _padded_eager(self, hidden_states, position_embeddings, kwargs)
    if not isinstance(found, _Kind) and not _room(hidden_states.device):
        _eager("budget")  # no room for a first graph: none of its slab or copies either
        return _padded_eager(self, hidden_states, position_embeddings, kwargs)
    kind = _kind(self, hidden_states.device)
    assert kind is not None
    x = hidden_states
    cos, sin = rotary
    B, S = int(x.shape[0]), int(x.shape[1])
    L = -(-S // CHUNK) * CHUNK
    shape = (B, L, int(cos.shape[0]), int(cos.shape[2]), self.training)
    params = self._poros_lg_params
    grad = torch.is_grad_enabled() and (x.requires_grad or any(params[i].requires_grad
                                                               for i in kind.train))
    last = _last_pending()
    try:
        if not grad:
            inst = kind.nograd.get(shape)
            if inst is None or inst.seq < last:
                if not _room(x.device):
                    _eager("budget")
                    return _padded_eager(self, x, position_embeddings, kwargs)
                inst = kind.nograd[shape] = _capture(self, kind, _padded(x, cos, sin, L), False)
            kind.load(params, kind.lins_of(self), x.device)
            _fill(inst, x, cos, sin)
            inst.fwd.replay()
            _count("replay")
            if kind.marks:
                frozen_keep.offer(_owners(self), lambda: kind.statics(B, L), S)
            if inst.down is not None:
                down_keep.offer(self.mlp, inst.down)
            return inst.out[:, :S].clone()
        if _unused(self):  # the output only roots the gradient: one graph for both passes
            kept = frozen_keep.replays(_owners(self))
            has = tuple(t is not None for t in kept)
            inst = kind.whole.get((*shape, has))
            if inst is None:
                if not _room(x.device):
                    _eager("budget")
                    return _padded_eager(self, x, position_embeddings, kwargs)
                inst = kind.whole[(*shape, has)] = _capture_whole(
                    self, kind, _padded(x, cos, sin, L), has)
            _count("whole")
            return _Whole.apply(inst, self, kind, kept, x, cos, sin, *params)
        down = down_keep.taking(self.mlp, B * L) if hasattr(self, "mlp") else None
        insts = kind.shapes.setdefault((*shape, down is not None), [])
        # a free instance captured after every forward awaiting its backward
        inst = next((i for i in insts if not i.busy() and i.seq > last), None)
        if inst is None:
            if sum(i.busy() for i in insts) >= INSTANCES or not _room(x.device):
                _eager("instances" if sum(i.busy() for i in insts) >= INSTANCES else "budget")
                with down_keep.capturing([down] if down is not None else []):
                    return _padded_eager(self, x, position_embeddings, kwargs)
            inst = _capture(self, kind, _padded(x, cos, sin, L), True, down)
            insts[:] = [i for i in insts if i.busy()] + [inst]  # the stale free ones dropped
    except torch.OutOfMemoryError:
        _St.off = "capture out of memory"
        clear()
        logger.info("layer graphs off: a capture ran out of GPU memory; layers run eagerly")
        return _padded_eager(self, x, position_embeddings, kwargs)
    except _Unfit as exc:
        _St.off = str(exc)
        clear()
        logger.info("layer graphs off: %s", exc)
        return _padded_eager(self, x, position_embeddings, kwargs)
    _count("replay")
    inst.reads = down
    return _Replay.apply(inst, kind, kind.lins_of(self), len(params), x, cos, sin, *params)


def _padded_eager(layer: nn.Module, x: torch.Tensor, pe: Any, kwargs: Dict[str, Any]
                  ) -> torch.Tensor:
    """A call a graph would serve, run eagerly on its input padded as a graph's (zeros to whole
    64-token chunks): a replay's values bit for bit, so whether a call replays (the budget, the
    instances free, a capture's memory: all placement-dependent) never changes a value. ``pe``
    None: a NoPE layer's call (``_nope_padded``), which no graph serves and runs as it is."""
    from poros.core.fused.lora import like_a_graph

    S = x.shape[1]
    L = -(-S // CHUNK) * CHUNK
    if L > S:
        pad = (0, 0, 0, L - S)
        x, pe = F.pad(x, pad), None if pe is None else (F.pad(pe[0], pad), F.pad(pe[1], pad))
    with contextlib.nullcontext() if pe is None else like_a_graph():
        out = getattr(layer, _ORIG)(x, position_embeddings=pe, attention_mask=None, **kwargs)
    if L == S:
        return out
    return (out[0] if isinstance(out, tuple) else out)[:, :S]


def _nope_padded(layer: nn.Module, x: torch.Tensor, mask: Any, kwargs: Dict[str, Any]) -> bool:
    """Whether a call with no rotary runs padded (``_padded_eager``): a Muse Glimmer NoPE layer
    whose call passes every other check a graphed call does."""
    return (type(layer).__name__ == "MuseGlimmerTextDecoderLayer"
            and _why_not(layer, x, (x[:1, :, :1], x[:1, :, :1]), mask, None, kwargs) is None
            and _kind(layer, x.device, make=False) is not None)


def _own_kernel(layer: nn.Module, rows: int) -> bool:
    """Whether a linear of ``layer`` takes bitsandbytes' 4-bit kernel at ``rows`` rows, asked once
    a count (``nf4_cache.own_kernel``)."""
    from poros.core.nf4_cache import own_kernel

    known = layer.__dict__.setdefault("_poros_lg_own", {})
    if rows not in known:
        known[rows] = any(own_kernel(m.base_layer, rows) for m in _lins_of(None, layer))
    return known[rows]


def _owners(layer: nn.Module) -> List[frozen_keep.Owner]:
    """The values ``layer`` may keep (``frozen_keep.owners``), found once."""
    found = layer.__dict__.get("_poros_lg_owners")
    if found is None:
        found = layer._poros_lg_owners = (frozen_keep.owners(layer) if frozen_keep.enabled()
                                          else [])
    return found


def _room(device: torch.device) -> bool:
    """Whether a capture may go ahead: within the budget. Past it, shapes without graphs run
    eagerly; graphs are never dropped one by one (a later capture may hold memory an earlier one
    took, as a library's cached buffers)."""
    return _St.used.get(device, 0) < budget(device)


def _lins_of(self: _Kind, layer: nn.Module) -> List[nn.Module]:
    lins = layer.__dict__.get("_poros_lg_lins")
    if lins is None:
        from poros.core import fused

        lins = layer._poros_lg_lins = [m for m in layer.modules() if fused._static_ok(m)]
    return lins


_Kind.lins_of = _lins_of  # type: ignore[attr-defined]


def _padded(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
            L: int) -> Tuple[torch.Tensor, ...]:
    extra = L - x.shape[1]
    if extra == 0:
        return x.detach(), cos, sin
    return tuple(F.pad(t.detach(), (0, 0, 0, extra)) for t in (x, cos, sin))


def install(model: nn.Module) -> int:
    """Route ``model``'s dense Qwen3.5 decoder layers through the graphs; returns how many.
    A no-op without CUDA or with ``POROS_LAYER_GRAPHS=0``."""
    if not enabled() or not torch.cuda.is_available():
        return 0
    n = 0
    for mod in model.modules():
        if type(mod).__name__ in LAYERS and _ORIG not in vars(mod):
            setattr(mod, _ORIG, mod.forward)
            mod.forward = types.MethodType(_forward, mod)
            n += 1
    return n


def uninstall(model: nn.Module) -> None:
    for mod in model.modules():
        if _ORIG in vars(mod):
            orig = vars(mod).pop(_ORIG)
            if getattr(orig, "__func__", None) is getattr(type(mod), "forward", None):
                del mod.forward
            else:  # the forward it replaced (the fused compute's layer forward)
                mod.forward = orig
        for attr in ("_poros_lg_kind", "_poros_lg_params", "_poros_lg_lins",
                     "_poros_lg_owners", "_poros_lg_own"):
            mod.__dict__.pop(attr, None)


def clear_held_out() -> None:
    """``clear`` where only passes without gradients (a held-out score) captured any: once after
    such a pass, and never the graphs an update trained from."""
    if _St.kinds and not any(any(k.shapes.values()) or k.whole for k in _St.kinds.values()):
        clear()


def clear() -> None:
    """Drop every graph, static and slab (their memory goes back to the allocator)."""
    for kind in _St.kinds.values():
        kind.shapes.clear()
        kind.nograd.clear()
        kind.whole.clear()
        kind.alive = False
    _St.kinds.clear()
    _St.slab.clear()
    _St.holds.clear()
    _St.side.clear()
    _St.used.clear()
    _St.pending = []
