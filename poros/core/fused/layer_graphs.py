"""Whole-layer CUDA graphs of a dense Qwen3.5 decoder layer under the fused compute.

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

logger = logging.getLogger(__name__)

ENV = "POROS_LAYER_GRAPHS"
LAYERS = ("Qwen3_5DecoderLayer",)
CHUNK = 64
#: rows x padded length above which a layer runs eagerly (its kernels, not their launches, set
#: its time there: 4 rows of 285 tokens already run at the GPU's pace)
MAX_TOKENS = 1024
#: forward instances a kind and shape may hold awaiting their backwards (a block's layers)
INSTANCES = 4
_ORIG = "_poros_lg_orig_forward"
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
    seq = 0  # captures so far: a graph's place in the pool's history
    pending: List["_Inst"] = []  # forwards replayed with grad, awaiting their backwards
    off: Optional[str] = None
    stats: Dict[str, int] = {}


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

    def views(self) -> List[torch.Tensor]:
        slab, out, at = self.slab, [], 0
        for m in self.lins:
            n, k = m.base_layer.weight.quant_state.shape
            out.append(slab[at:at + n * k].view(n, k))
            at += n * k
        return out

    def load(self, params: List[torch.Tensor], lins: List[nn.Module],
             device: torch.device) -> None:
        """Copy a layer's tensors into the copies and dequantize its weights into the slab,
        unless the slab holds them already (the same layer's last load: its NF4 weights are
        frozen, so the same bytes; a block of one layer replays it G times in a row)."""
        torch._foreach_copy_(self.copies, [p.detach() for p in params])
        key = tuple(id(m) for m in lins)
        if _St.holds.get(device) == key and self.slab is _St.slab.get(device):
            _count("slab kept")
            return
        _St.holds.pop(device, None)
        for m, out in zip(lins, self.views()):
            _dequant_into(m.base_layer.weight, out)
        _St.holds[device] = key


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
        _St.seq += 1
        self.seq = _St.seq

    def busy(self) -> bool:
        return self.token is not None and self.token() is not None


def _last_pending() -> int:
    """The latest capture among the forwards awaiting their backwards (0: none)."""
    _St.pending = [i for i in _St.pending if i.busy()]
    return max((i.seq for i in _St.pending), default=0)


def budget(device: torch.device) -> int:
    return int(BUDGET_SHARE * torch.cuda.get_device_properties(device).total_memory)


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
    return mlp is not None and bool(mlp.__dict__.get("_poros_output_unused", False))


def _call(layer: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # a graph serves every call of its shape: captured with the MLP's down GEMM even inside
    # ``fused.output_unused`` (which changes only an output no gradient reads)
    mlp = getattr(layer, "mlp", None)
    unused = _unused(layer)
    if unused:
        mlp._poros_output_unused = False
    try:
        out = getattr(layer, _ORIG)(x, position_embeddings=(cos, sin), attention_mask=None)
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


def _capture(layer: nn.Module, kind: _Kind, inputs: Tuple[torch.Tensor, ...],
             grad: bool) -> _Inst:
    """A graph of ``layer``'s forward (and backward, ``grad``) on padded ``inputs``
    (x, cos, sin), warmed up first as torch's capture asks."""
    device = inputs[0].device
    pool, side = _side(device)
    r0, a0 = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    inst = _Inst()
    kind.load(layer._poros_lg_params, kind.lins_of(layer), device)  # warm up on real values
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), _swapped(layer, kind, device), _stale_streams_ok():
        x, cos, sin = (t.detach().clone() for t in inputs)
        inst.x, inst.cos, inst.sin = x, cos, sin
        params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
        train = [params[i] for i in kind.train]
        if grad:
            x.requires_grad_(True)
            with torch.enable_grad():
                for _ in range(2):
                    out = _call(layer, x, cos, sin)
                    torch.autograd.grad(out, [x, *train], torch.ones_like(out))
                del out
                inst.fwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(inst.fwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"):
                    inst.out = _call(layer, x, cos, sin)
                inst.gout = torch.zeros_like(inst.out)
                inst.bwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(inst.bwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"):
                    inst.grads = torch.autograd.grad(inst.out, [x, *train], inst.gout,
                                                     retain_graph=True)
        else:
            with torch.no_grad():
                for _ in range(2):
                    _call(layer, x, cos, sin)
                inst.fwd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(inst.fwd, pool=pool, stream=side,
                                      capture_error_mode="thread_local"):
                    inst.out = _call(layer, x, cos, sin)
    torch.cuda.current_stream().wait_stream(side)
    # what stays: the pool's growth, or what the graphs hold from the general cache (their
    # inputs and outputs, saved state), whichever is more
    _St.used[device] = _St.used.get(device, 0) + max(
        torch.cuda.memory_reserved(device) - r0, torch.cuda.memory_allocated(device) - a0, 0)
    return inst


def _capture_whole(layer: nn.Module, kind: _Kind, inputs: Tuple[torch.Tensor, ...]) -> _Inst:
    """One graph of ``layer``'s forward and backward on padded ``inputs`` (x, cos, sin) with the
    grad of its output a static input, inside ``fused.output_unused`` (the MLP's down GEMM
    skipped: no gradient reads the output). Nothing it computes outlives a replay but its
    gradients, so its working memory is the shared pool's for every graph captured later."""
    device = inputs[0].device
    pool, side = _side(device)
    r0, a0 = torch.cuda.memory_reserved(device), torch.cuda.memory_allocated(device)
    inst = _Inst()
    kind.load(layer._poros_lg_params, kind.lins_of(layer), device)
    side.wait_stream(torch.cuda.current_stream())
    orig = getattr(layer, _ORIG)
    with torch.cuda.stream(side), _swapped(layer, kind, device), torch.enable_grad(), \
            _stale_streams_ok():
        x, cos, sin = (t.detach().clone() for t in inputs)
        inst.x, inst.cos, inst.sin = x, cos, sin
        x.requires_grad_(True)
        params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
        train = [params[i] for i in kind.train]
        inst.gout = torch.zeros_like(x)

        def run() -> Tuple[torch.Tensor, ...]:
            out = orig(x, position_embeddings=(cos, sin), attention_mask=None)
            out = out[0] if isinstance(out, tuple) else out
            return torch.autograd.grad(out, [x, *train], inst.gout)

        for _ in range(2):
            run()
        inst.fwd = torch.cuda.CUDAGraph()
        with torch.cuda.graph(inst.fwd, pool=pool, stream=side, capture_error_mode="thread_local"):
            inst.grads = run()
    torch.cuda.current_stream().wait_stream(side)
    _St.used[device] = _St.used.get(device, 0) + max(
        torch.cuda.memory_reserved(device) - r0, torch.cuda.memory_allocated(device) - a0, 0)
    return inst


class _Whole(torch.autograd.Function):
    """A recomputed layer whose output only roots the gradient (``fused.output_unused``): the
    forward returns zeros and the backward replays the layer's forward and backward at once
    (``_capture_whole``), or, where it may not replay (a forward captured after it awaits its
    backward), runs them eagerly on the padded input: the same values bit for bit."""

    @staticmethod
    def forward(ctx: Any, inst: _Inst, layer: nn.Module, kind: _Kind, n: int,
                x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                *params: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.inst, ctx.layer, ctx.kind, ctx.params = inst, layer, kind, params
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
            L = inst.x.shape[1]
            xp, cp, sp = _padded(x, cos, sin, L)
            xp = xp.detach().requires_grad_(True)
            with torch.enable_grad():
                out = getattr(layer, _ORIG)(xp, position_embeddings=(cp, sp), attention_mask=None)
                out = out[0] if isinstance(out, tuple) else out
                gout = torch.zeros_like(out)
                gout[:, :S].copy_(grad)
                got = torch.autograd.grad(out, [xp, *train], gout, allow_unused=True)
            gx, gts = got[0][:, :S], list(got[1:])
        else:
            kind.load(list(ctx.params), kind.lins_of(layer), grad.device)
            _fill(inst, x, cos, sin)
            inst.gout[:, :S].copy_(grad)
            if inst.gout.shape[1] > S:
                inst.gout[:, S:].zero_()
            inst.fwd.replay()
            gx = inst.grads[0][:, :S].clone()
            gts = [g.clone() for g in inst.grads[1:]]
        gp: List[Optional[torch.Tensor]] = [None] * len(ctx.params)
        for j, i in enumerate(kind.train):
            if ctx.needs_input_grad[7 + i]:
                gp[i] = gts[j]
        return (None, None, None, None, gx if ctx.needs_input_grad[4] else None, None, None, *gp)


def _fill(inst: _Inst, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    S = x.shape[1]
    for static, t in ((inst.x, x), (inst.cos, cos), (inst.sin, sin)):
        static[:, :S].copy_(t)
        if static.shape[1] > S:
            static[:, S:].zero_()


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, inst: _Inst, kind: _Kind, lins: List[nn.Module], n: int,
                x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                *params: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        kind.load(list(params), lins, x.device)
        _fill(inst, x, cos, sin)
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


def _kind(layer: nn.Module, device: torch.device, make: bool = True) -> Any:
    """The kind whose graphs serve ``layer`` (None: none may). ``make=False``: whether one may,
    nothing allocated (its key where none exists yet)."""
    from poros.core import fused

    kind = layer.__dict__.get("_poros_lg_kind")
    if kind is not None and kind.alive:
        return kind
    lins = [m for m in layer.modules() if fused._static_ok(m)]
    if not lins or any(fused._adapter(m) is None or m.base_layer.compute_dtype != torch.bfloat16
                       for m in lins):  # the slab and its GEMMs are bf16
        return None
    from poros.core.fused.lora import Lin

    ls = [Lin(m, m.active_adapters[0]) for m in lins]
    if any(lin.p > 0.0 for lin in ls):
        return None
    key = (type(layer).__name__, getattr(layer, "block_type", None), device,
           tuple((n, tuple(p.shape), p.dtype, p.requires_grad)
                 for n, p in layer.named_parameters() if not _is_4bit(p)),
           tuple((tuple(m.base_layer.weight.quant_state.shape), lin.s, lin.r)
                 for m, lin in zip(lins, ls)))
    kind = _St.kinds.get(key)
    if kind is None:
        if not make:
            return key
        kind = _St.kinds[key] = _Kind(layer, device)
    layer._poros_lg_kind = kind
    layer._poros_lg_params = [p for _, p in layer.named_parameters() if not _is_4bit(p)]
    return kind


#: a mask's attribute ``tag_rows`` sets: its micro-batch's row lengths (right padding)
_ROWS = "_poros_lg_rows"


def installed_in(module: nn.Module) -> bool:
    """Whether ``module``'s decoder layers run through the graphs (``install``)."""
    layers = getattr(module, "layers", None)
    return bool(layers) and _ORIG in vars(layers[0])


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
    for t in tensors:
        setattr(t, _ROWS, rows)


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
    if (rows is not None and past_key_values is None and hidden_states.dim() == 3
            and len(rows) == hidden_states.shape[0] and max(rows) <= hidden_states.shape[1]
            and isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            and not _drops(self)):
        return _by_rows(self, hidden_states, position_embeddings, rows, kwargs)
    why = _why_not(self, hidden_states, position_embeddings, attention_mask, past_key_values,
                   kwargs)
    if why is None and _kind(self, hidden_states.device, make=False) is None:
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
    kind = _kind(self, hidden_states.device)
    assert kind is not None
    x = hidden_states
    cos, sin = position_embeddings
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
            return inst.out[:, :S].clone()
        if _unused(self):  # the output only roots the gradient: one graph for both passes
            inst = kind.whole.get(shape)
            if inst is None:
                if not _room(x.device):
                    _eager("budget")
                    return _padded_eager(self, x, position_embeddings, kwargs)
                inst = kind.whole[shape] = _capture_whole(self, kind, _padded(x, cos, sin, L))
            _count("whole")
            return _Whole.apply(inst, self, kind, len(params), x, cos, sin, *params)
        insts = kind.shapes.setdefault(shape, [])
        # a free instance captured after every forward awaiting its backward
        inst = next((i for i in insts if not i.busy() and i.seq > last), None)
        if inst is None:
            if sum(i.busy() for i in insts) >= INSTANCES or not _room(x.device):
                _eager("instances" if sum(i.busy() for i in insts) >= INSTANCES else "budget")
                return _padded_eager(self, x, position_embeddings, kwargs)
            inst = _capture(self, kind, _padded(x, cos, sin, L), True)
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
    return _Replay.apply(inst, kind, kind.lins_of(self), len(params), x, cos, sin, *params)


def _padded_eager(layer: nn.Module, x: torch.Tensor, pe: Any, kwargs: Dict[str, Any]
                  ) -> torch.Tensor:
    """A call a graph would serve, run eagerly on its input padded as a graph's (zeros to whole
    64-token chunks): a replay's values bit for bit, so whether a call replays (the budget, the
    instances free, a capture's memory: all placement-dependent) never changes a value."""
    cos, sin = pe
    S = x.shape[1]
    L = -(-S // CHUNK) * CHUNK
    if L == S:
        return getattr(layer, _ORIG)(x, position_embeddings=pe, attention_mask=None, **kwargs)
    xp, cp, sp = (F.pad(t, (0, 0, 0, L - S)) for t in (x, cos, sin))
    out = getattr(layer, _ORIG)(xp, position_embeddings=(cp, sp), attention_mask=None, **kwargs)
    return (out[0] if isinstance(out, tuple) else out)[:, :S]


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
        for attr in ("_poros_lg_kind", "_poros_lg_params", "_poros_lg_lins"):
            mod.__dict__.pop(attr, None)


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
