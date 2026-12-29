"""CUDA graphs of a Qwen4 decoder layer's dense parts in block-major training.

At rows of a few hundred tokens a Qwen4 decoder layer is short GPU work behind a long host: its
hyper-connections, attention or Gated DeltaNet, router, shared expert and LoRA adapters are about
250 kernels a forward and 500 a backward, launched one by one from Python (Qwen4-35B-A3B on an
RTX 4090 at four rows of ~300 tokens: 11 ms of host time a layer forward, 14 ms its
rematerialization and 20 ms its ``autograd.grad``, against a few ms of GPU work). The routed
experts stay eager: their rows, plan and resident slabs change with every call.

Inside a block-major update of several micro-batches (``scope``, ``MIN_MICRO_BATCHES``) a layer's
calls run as graphs:

- the forward pass (no grad): one graph of everything before the experts, up to the router's
  choice and the gated shared expert; the experts and the last hyper-connection add run eagerly
  on its outputs (``Qwen4ForwardVisit`` batches the experts at several micro-batches, as before).
- the backward: the rematerialization records nothing; its ``autograd.grad`` computes the
  experts' backward eagerly first (from the forward's kept expert inputs and output, as the
  batched backward visit does) and then replays one graph of the layer's dense rematerialization
  and backward with the experts' node standing in its place, returning their precomputed
  gradients. The node structure inside the graph is the eager layer's, node for node, so every
  gradient sums in the eager order.

A graph replays the eager layer's kernels on the same shapes, so its values are the eager
layer's bit for bit. It reads static copies: before a replay the layer's parameters are copied
into one template of its kind (its streamed weights and its adapters; a kind is every layer of
one structure), and its inputs into static inputs. Each replay checks on the device what the
reuse of the forward's experts assumes (the rematerialized expert inputs equal the forward's,
the experts' output gradient equals the one their backward used) and adds that to the update's
checks, read once before its step (``BatchState.verify``, fail closed).

A shape (rows, length, masks) is captured on its second call of a kind and pass in an update,
the first running eagerly (it compiles and warms the shape's kernels); graphs of shapes the
update does not run are dropped at its start. Calls with dropout, longer than ``MAX_TOKENS``, a
layer with per-layer embeddings, a block of several layers, ... run eagerly, as every call does
with ``POROS_QWEN4_LAYER_GRAPHS=0``. A capture that fails turns the graphs off for the process.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.autograd.function import once_differentiable

from poros.core import graph_key

logger = logging.getLogger(__name__)

__all__ = ["ENV", "active", "clear", "held_back", "scope", "stats"]

ENV = "POROS_QWEN4_LAYER_GRAPHS"
#: rows x length above which a layer runs eagerly: its kernels, not their launches, set its time
#: there, and its graphs' memory grows with it
MAX_TOKENS = 4096
#: micro-batches an update needs for its layers to run as graphs. At one (Qwen4-35B-A3B, four rows
#: of ~250 tokens, RTX 4090) the update is the GPU's and the expert copies', not the host's: graphs
#: measured 2.29 s an update against 2.04 eagerly at one expert cache size (their pool comes out
#: of the cache, and the eager backward overlaps a block's autograd.grad with the next block's
#: rematerialization instead); at four micro-batches of one row, 3.82 against 4.04
MIN_MICRO_BATCHES = 2
#: calls of a kind, shape and pass that run eagerly in an update before one is captured
EAGER_FIRST = 0
#: share of the card the graphs (their pool and static tensors) may hold; past it calls run eagerly
BUDGET_SHARE = 0.1
#: warm a kind and pass up eagerly on the capture stream before its first capture (memory the
#: warm-up takes there stays cached for that stream alone)
WARM = False
#: the least the graphs are taken to hold a token of a call, sizing the room left them
BYTES_PER_TOKEN = 256 * 1024


class _St:
    active: Optional["_Scope"] = None
    kinds: Dict[tuple, "_Kind"] = {}
    graphs: "OrderedDict[tuple, _Inst]" = OrderedDict()
    fixed: Dict[tuple, torch.Tensor] = {}
    seen: Dict[tuple, int] = {}
    side: Dict[Any, tuple] = {}  # device -> (pool, capture stream)
    pool: Dict[Any, int] = {}  # device -> bytes the graphs' pool reserved
    warmed: set = set()
    off: Optional[str] = None
    stats: Dict[str, int] = {}
    first: Optional[Tuple[int, int]] = None  # after update 1: (bytes held, its longest call)
    cap: Dict[Any, int] = {}  # device -> bytes left the graphs by the expert cache's sizing
    log: list = []  # the first captures: (pass, tokens, MiB reserved, MiB allocated)


def _dev(device: Any) -> torch.device:
    """``device`` with its index (the key the graphs' bookkeeping uses)."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return d


def _count(key: str) -> None:
    _St.stats[key] = _St.stats.get(key, 0) + 1


def stats() -> Dict[str, int]:
    return dict(_St.stats)


def enabled() -> bool:
    return os.environ.get(ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def active() -> bool:
    """Whether a block-major update runs its Qwen4 layers through the graphs now."""
    return _St.active is not None


def _subs(layer: torch.nn.Module) -> Dict[str, torch.nn.Module]:
    mlp = layer.mlp
    attn = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    out = {"attn_hyper_connection": layer.attn_hyper_connection, "attn": attn,
           "mlp_hyper_connection": layer.mlp_hyper_connection, "gate": mlp.gate,
           "shared_expert": mlp.shared_expert, "shared_expert_gate": mlp.shared_expert_gate}
    if layer.ple is not None:  # its n-gram table stays out (the rows come gathered)
        out["ple"] = layer.ple
    return out


def _own(name: str, sub: str) -> bool:
    return not (name == "ple" and sub.startswith("ple_embedding."))


def _tensors(mods: Dict[str, torch.nn.Module]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    for name, m in mods.items():
        out.extend(p for n, p in m.named_parameters() if _own(name, n))
        out.extend(b for n, b in m.named_buffers() if _own(name, n))
    return out


def _reset_casts(mods: Dict[str, torch.nn.Module]) -> None:
    """Every adapter's cached casts dropped: a capture records its casts from the template's
    factors (replays then cast the factors copied in), never a cast an earlier call made."""
    from poros.moe.adapters import LayerLoraLinear

    for m in mods.values():
        for sub in m.modules():
            if isinstance(sub, LayerLoraLinear):
                sub._casts = ((), None, None)
                if sub._shared is not None:
                    sub._shared._casts = ((), None, None)
                    sub._shared._pending = None


class _Kind:
    """The layers of one structure: a template of their dense submodules whose parameters every
    replay reads (the layer's own are copied in first)."""

    def __init__(self, layer: torch.nn.Module) -> None:
        self.gdn = layer.layer_type == "linear_attention"
        live = _subs(layer)
        memo = {id(live["ple"].ple_embedding): live["ple"].ple_embedding} if "ple" in live else {}
        self.t = {name: copy.deepcopy(m, memo) for name, m in live.items()}
        from poros.moe.adapters import LayerLoraLinear

        for m in self.t.values():  # a copied sibling group finds its copied members by id
            for sub in m.modules():
                if isinstance(sub, LayerLoraLinear) and sub._shared is not None:
                    g = sub._shared
                    g.index = {id(x): i for i, x in enumerate(g.members)}
        _reset_casts(self.t)
        self.tensors = _tensors(self.t)
        self.train = [i for i, p in enumerate(self.tensors) if p.requires_grad]
        self.holds: Any = None

    def load(self, layer: torch.nn.Module) -> None:
        """Copy ``layer``'s tensors into the template, unless it holds them: frozen weights are
        the same bytes at every load, so the last layer copied in and its adapters' versions
        say what it holds."""
        live = _live(layer)
        key = (id(layer), tuple((live[i]._version, live[i].data_ptr()) for i in self.train))
        if self.holds == key:
            _count("template kept")
            return
        with torch.no_grad():
            torch._foreach_copy_(self.tensors, [t.detach() for t in live])
        self.holds = key


def _live(layer: torch.nn.Module) -> List[torch.Tensor]:
    got = layer.__dict__.get("_poros_lg_tensors")
    if got is None:
        got = layer._poros_lg_tensors = _tensors(_subs(layer))
    return got


def _kind_key(layer: torch.nn.Module) -> Optional[tuple]:
    from poros.moe.adapters import LayerLoraLinear

    key = layer.__dict__.get("_poros_lg_key")
    if key is not None:
        return key
    mods = _subs(layer)
    # what a call reads beside its tensors (poros.core.graph_key), the kernels' switches with it
    parts: list = [layer.layer_type, graph_key.process(),
                   *(os.environ.get(f"POROS_QWEN4_{part}") for part in ("GDN", "ATTENTION", "HC"))]
    for name, m in mods.items():
        parts.append(name)
        parts.append(graph_key.settings(m))
        parts.append(tuple((n, tuple(p.shape), p.dtype, p.requires_grad)
                           for n, p in m.named_parameters() if _own(name, n)))
        parts.append(tuple((n, tuple(b.shape), b.dtype) for n, b in m.named_buffers()
                           if _own(name, n)))
        for n, sub in m.named_modules():
            if isinstance(sub, LayerLoraLinear):
                if not sub._fused or sub.merged:
                    return None  # dropout, or an adapter outside the fused linear
                parts.append((n, sub.rank, sub.scaling, sub._shared is not None))
    key = layer._poros_lg_key = tuple(parts)
    return key


class _Inst:
    """One kind, shape and pass's graph, its static inputs and its outputs."""

    def __init__(self) -> None:
        self.graph = torch.cuda.CUDAGraph()
        self.ins: Dict[str, torch.Tensor] = {}
        self.outs: Tuple[torch.Tensor, ...] = ()
        self.key: tuple = ()


def _side(device: torch.device) -> tuple:
    """The graphs' memory pool and capture stream, and a graph that holds the pool open: torch
    refuses a capture into a pool whose graphs all went (an update's dropped shapes) while
    tensors made in it live on."""
    s = _St.side.get(device)
    if s is None:
        pool, side = torch.cuda.graph_pool_handle(), torch.cuda.Stream(device=device)
        anchor = torch.cuda.CUDAGraph()
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            anchor.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                torch.zeros(1, device=device)
            finally:
                anchor.capture_end()
        torch.cuda.current_stream(device).wait_stream(side)
        s = _St.side[device] = (pool, side, anchor)
    return s


def _static(role: str, like: torch.Tensor) -> torch.Tensor:
    """The static tensor a graph reads ``role`` from at ``like``'s shape and dtype (shared by the
    graphs of a shape: replays run one at a time, each filling it first)."""
    key = (role, tuple(like.shape), like.dtype, like.device)
    t = _St.fixed.get(key)
    if t is None:
        t = _St.fixed[key] = torch.empty(like.shape, dtype=like.dtype, device=like.device)
    return t


def _fill(ins: Dict[str, torch.Tensor], values: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for role, v in values.items():
            ins[role].copy_(v)


# -- the layer's dense parts, as the eager layer computes them -----------------------------------


def _pre(mods: Dict[str, torch.nn.Module], gdn: bool, h: torch.Tensor, pos: Any,
         mask: Optional[torch.Tensor], conv: Optional[torch.Tensor],
         ple: Optional[torch.Tensor] = None):
    """``Qwen4MoeTextDecoderLayer.forward`` up to the MLP's input."""
    from poros.moe.qwen4.modeling import _hc_inject_add

    if "ple" in mods:
        h = h + mods["ple"](h, input_ids=None, conv_mask=conv, ple_embeddings=ple)
    sub_in, hyper_input, inject_w = mods["attn_hyper_connection"](h)
    if gdn:
        attn_out = mods["attn"](sub_in, attention_mask=conv)
    else:
        attn_out = mods["attn"](sub_in, position_embeddings=pos, attention_mask=mask,
                                conv_mask=conv)
    h2 = _hc_inject_add(hyper_input, attn_out, inject_w)
    return mods["mlp_hyper_connection"](h2)


def _routed_parts(mods: Dict[str, torch.nn.Module], gdn: bool, h: torch.Tensor, pos: Any,
                  mask: Optional[torch.Tensor], conv: Optional[torch.Tensor],
                  ple: Optional[torch.Tensor] = None):
    """A no-grad forward's parts around the experts: their input rows, the MLP's hyper input and
    injection weights, the router's weights and choice, and the gated shared expert."""
    mlp_in, hyper_input, inject_w = _pre(mods, gdn, h, pos, mask, conv, ple)
    x = mlp_in.view(-1, mlp_in.shape[-1])
    _, weights, index = mods["gate"](x)
    shared = mods["shared_expert"](x)
    gate = torch.sigmoid(mods["shared_expert_gate"](x))
    return x, hyper_input, inject_w, weights, index, gate * shared


class _Stub(torch.autograd.Function):
    """The experts' node inside the backward's graph (``Qwen4FusedFunction`` reusing the forward's
    output): their output and their precomputed gradients, read from static tensors, and a check
    that the gradient reaching them is the one their backward used."""

    @staticmethod
    def forward(ctx, hidden, index, weights, ins):  # type: ignore[override]
        ctx.ins = ins
        return ins["y"].clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):  # type: ignore[override]
        ins = ctx.ins
        ins["ok_gy"].copy_((grad_out == ins["gy"]).all())
        return ins["dx"].clone(), None, ins["dw"].clone(), None


def _whole(gdn: bool, mods: Dict[str, torch.nn.Module], ins: Dict[str, torch.Tensor],
           train: List[torch.Tensor]):
    """The layer's rematerialization and backward with the experts' node standing in
    (``ManagedMoeBlock.forward``'s order, node for node): the input's and the adapters'
    gradients, and the device check of the experts' reuse."""
    from poros.moe.qwen4.modeling import _hc_inject_add

    h = ins["h"]
    pos = (ins["cos"], ins["sin"]) if "cos" in ins else None
    with torch.enable_grad():
        mlp_in, hyper_input, inject_w = _pre(mods, gdn, h, pos, ins.get("mask"), ins.get("conv"),
                                             ins.get("ple"))
        batch, seq, hidden = mlp_in.shape
        x = mlp_in.view(-1, hidden)
        _, weights, index = mods["gate"](x)
        with torch.no_grad():
            ok = torch.stack([(x == ins["x"]).all(), (index == ins["index"]).all(),
                              (weights == ins["weights"]).all()]).all()
        y = _Stub.apply(x, index, weights, ins)
        shared = mods["shared_expert"](x)
        gate = torch.sigmoid(mods["shared_expert_gate"](x))
        y = y + gate * shared
        out = _hc_inject_add(hyper_input, y.reshape(batch, seq, hidden), inject_w)
        grads = torch.autograd.grad(out, [h, *train], ins["gout"], allow_unused=True)
    ok = ok & ins["ok_gy"]
    return (ok, *grads)


def _packed(outs: tuple) -> tuple:
    """``_whole``'s outputs with the adapters' gradients in one flat tensor (one copy out of a
    replay instead of one a parameter)."""
    ok, dh, *grads = outs
    if len(grads) > 1 and all(g is not None for g in grads) and len({g.dtype for g in grads}) == 1:
        return (ok, dh, torch.cat([g.reshape(-1) for g in grads]))
    return outs


# -- capture and replay --------------------------------------------------------------------------


def _capture(kind: _Kind, mode: str, inst: _Inst, run, layer) -> None:
    """Capture ``run`` (reading ``inst.ins``) into ``inst.graph`` on the side stream, in the
    graphs' one pool; its outputs are ``inst.outs``. The first capture of a kind and pass warms
    it up there first (torch's capture asks for it: lazily made state on the side stream)."""
    device = inst.ins["h"].device
    pool, side, _ = _side(device)
    r0 = torch.cuda.memory_reserved(device)
    for m, src in zip(kind.t.values(), _subs(layer).values()):
        m.train(src.training)
    side.wait_stream(torch.cuda.current_stream(device))
    a0 = torch.cuda.memory_allocated(device)
    with torch.cuda.stream(side):
        if WARM and (id(kind), mode) not in _St.warmed:
            run()
            _St.warmed.add((id(kind), mode))
        _reset_casts(kind.t)
        inst.graph.capture_begin(pool=pool, capture_error_mode="thread_local")
        try:
            outs = run()
        finally:
            inst.graph.capture_end()
    torch.cuda.current_stream(device).wait_stream(side)
    inst.outs = tuple(outs)
    grew = max(torch.cuda.memory_reserved(device) - r0, 0)
    _St.pool[device] = _St.pool.get(device, 0) + grew
    _count(f"capture:{mode}")
    if len(_St.log) < 12:
        took = torch.cuda.memory_allocated(device) - a0
        _St.log.append((mode, int(inst.ins["h"].shape[0] * inst.ins["h"].shape[1]),
                        round(grew / 2**20), round(took / 2**20)))


def _held(device: Any) -> int:
    """Bytes the graphs hold: their pool's growth and their static tensors."""
    return _St.pool.get(device, 0) + sum(t.numel() * t.element_size()
                                         for t in _St.fixed.values() if t.device == device)


def _room(device: torch.device) -> bool:
    """Whether a capture may go ahead: within the share of the card the graphs may take, and,
    once the expert cache is sized beside them (``held_back``), within what it left them."""
    budget = int(BUDGET_SHARE * torch.cuda.get_device_properties(device).total_memory)
    cap = _St.cap.get(device)
    return _held(device) < (budget if cap is None else min(budget, cap))


def _off(reason: str) -> None:
    _St.off = reason
    clear()
    logger.info("Qwen4 layer graphs off: %s; the layers run eagerly", reason)


def _ready(key: tuple, device: torch.device, mode: str) -> bool:
    """Whether a call of ``key`` (a kind, shape and pass) without a graph captures one now: not
    its first ``EAGER_FIRST`` calls in the update (they run eagerly, warming the shape's kernels),
    and within the budget."""
    n = _St.seen.get(key, 0)
    _St.seen[key] = n + 1
    if n < EAGER_FIRST:
        _count(f"eager:first {mode}")
        return False
    if not _room(device):
        _count(f"eager:budget {mode}")
        return False
    return True


def _new(key: tuple, values: Dict[str, torch.Tensor], make) -> Optional[_Inst]:
    """A graph of ``key`` captured on ``values`` by ``make`` (None: the capture failed and the
    graphs are off)."""
    inst = _Inst()
    inst.ins = {role: _static(role, v) for role, v in values.items()}
    _fill(inst.ins, values)
    try:
        make(inst)
    except torch.OutOfMemoryError:
        _off("a capture ran out of GPU memory")
        return None
    except Exception as exc:  # noqa: BLE001 -- the eager layer is always there
        _off(f"a capture failed ({type(exc).__name__}: {exc})")
        return None
    _St.graphs[key] = inst
    return inst


def _inputs(h: torch.Tensor, pos: Any, mask: Any, conv: Any, gdn: bool,
            ple: Any = None) -> Optional[dict]:
    values = {"h": h}
    if ple is not None:
        values["ple"] = ple
    if conv is not None:
        values["conv"] = conv
    if not gdn:
        if pos is None or not isinstance(pos, tuple) or len(pos) != 2:
            return None
        values["cos"], values["sin"] = pos
        if mask is not None:
            values["mask"] = mask
    if any(not isinstance(v, torch.Tensor) or not v.is_contiguous() or v.device != h.device
           for v in values.values()):
        return None
    return values


def _shape_key(values: Dict[str, torch.Tensor]) -> tuple:
    return tuple((r, tuple(v.shape), v.dtype) for r, v in sorted(values.items()))


def _why_not(layer, h: torch.Tensor) -> Optional[str]:
    if not (h.is_cuda and h.dim() == 3) or torch.cuda.is_current_stream_capturing():
        return "input"
    if h.shape[0] * h.shape[1] > MAX_TOKENS:
        return "long"
    ok = layer.__dict__.get("_poros_lg_ok")
    if ok is None:
        from poros.moe.qwen4.fused import _qwen4_batch_block, dropout_p

        mlp = getattr(layer, "mlp", None)
        ok = layer._poros_lg_ok = not (
            mlp is None or _qwen4_batch_block(layer) is None or mlp.remat_keyed
            or mlp.on_route is not None or dropout_p(mlp) or mlp.shared_expert is None
            or mlp.shared_expert_gate is None or _kind_key(layer) is None)
    if not ok:
        return "layer"
    if (layer.layer_type != "linear_attention"
            and h.shape[1] > layer.self_attn.indexer.token_budget):
        return "long"
    return None


def _kind(layer) -> _Kind:
    key = _kind_key(layer)
    kind = _St.kinds.get(key)
    if kind is None:
        kind = _St.kinds[key] = _Kind(layer)
    return kind


def forward(layer, hidden_states: torch.Tensor, position_embeddings: Any,
            attention_mask: Any, conv_mask: Any, ple_embeddings: Any = None
            ) -> Optional[torch.Tensor]:
    """``layer``'s call inside a block-major update: through its graphs, or eagerly through its
    parts (a no-grad call), or None: the caller runs the layer as it is."""
    scope = _St.active
    if scope is None or _St.off is not None:
        return None
    why = _why_not(layer, hidden_states)
    if why is not None:
        _count(f"eager:{why}")
        return None
    if layer.ple is not None and ple_embeddings is None:  # the rows looked up in the call
        _count("eager:per-layer embeddings")
        return None
    kind = _kind(layer)
    values = _inputs(hidden_states, position_embeddings, attention_mask, conv_mask, kind.gdn,
                     ple_embeddings)
    if values is None:
        _count("eager:inputs")
        return None
    if torch.is_grad_enabled():
        return _remat(scope, layer, kind, values)
    return _nograd(layer, kind, values, position_embeddings)


def _nograd(layer, kind: _Kind, values: Dict[str, torch.Tensor], pos: Any) -> torch.Tensor:
    from poros.moe.qwen4.modeling import _hc_inject_add

    h = values["h"]
    key = (id(kind), "fwd", _shape_key(values))
    inst = _St.graphs.get(key)
    if inst is not None:
        kind.load(layer)
        _fill(inst.ins, values)
        inst.graph.replay()
    elif _ready(key, h.device, "fwd"):

        def make(inst: _Inst) -> None:
            ins = inst.ins
            p = (ins["cos"], ins["sin"]) if "cos" in ins else None

            def run():
                with torch.no_grad():
                    return _routed_parts(kind.t, kind.gdn, ins["h"], p, ins.get("mask"),
                                         ins.get("conv"), ins.get("ple"))

            kind.load(layer)
            _capture(kind, "fwd", inst, run, layer)
            inst.graph.replay()

        inst = _new(key, values, make)
    if inst is None:  # eagerly, through the same parts
        parts = _routed_parts(_subs(layer), kind.gdn, h, pos, values.get("mask"),
                              values.get("conv"), values.get("ple"))
    else:
        _count("replay:fwd")
        parts = tuple(t.clone() for t in inst.outs)
    x, hyper_input, inject_w, weights, index, shared = parts
    batch, seq = h.shape[0], h.shape[1]
    mlp = layer.mlp
    hook = getattr(layer, "_poros_qwen4_mlp_hook", None)
    if hook is not None:  # a batched forward visit (poros.moe.qwen4.fused.Qwen4ForwardVisit)
        return hook(mlp, x.view(batch, seq, -1), hyper_input, inject_w,
                    routed=(weights, index, shared))
    y = mlp._routed(x, index, weights)
    cache = mlp._remat_cache
    if cache:
        cache[-1].inj = inject_w
    y = y + shared
    return _hc_inject_add(hyper_input, y.reshape(batch, seq, -1), inject_w)


class _Whole(torch.autograd.Function):
    """A rematerialized layer whose output only roots its block's ``autograd.grad``: the forward
    records its inputs; the backward runs the experts' backward eagerly, then replays the layer's
    dense rematerialization and backward (``_whole``)."""

    @staticmethod
    def forward(ctx, call, h, *params):  # type: ignore[override]
        ctx.call = call
        return h.new_empty(h.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):  # type: ignore[override]
        call, ctx.call = ctx.call, None
        return (None, *call.backward(grad))


def _bwd_values(values: Dict[str, torch.Tensor], entry, gout, dx, dw, gy) -> dict:
    out = dict(values)
    out.update(gout=gout, y=entry.out, dx=dx, dw=dw, gy=gy, x=entry.hidden, index=entry.index,
               weights=entry.weights)
    dev = values["h"].device
    return {r: v if v.device == dev else v.to(dev) for r, v in out.items()}


class _Call:
    """One rematerialized call awaiting its backward."""

    def __init__(self, layer, kind: _Kind, values: Dict[str, torch.Tensor], entry,
                 inst: _Inst, params: List[torch.Tensor]) -> None:
        self.layer, self.kind, self.values, self.entry = layer, kind, values, entry
        self.inst, self.params = inst, params

    def backward(self, grad: torch.Tensor):
        from poros.moe.fused import accumulate_adapter_grads
        from poros.moe.qwen4.fused import _hc_dsub_matching, build_plan, experts_backward

        layer, kind, entry, inst = self.layer, self.kind, self.entry, self.inst
        block = layer.mlp
        pending = block._pending.popleft() if block._pending else None
        if pending is not None and pending[1].shape == entry.hidden.shape:
            gy, dx, dw, seg = pending[1], pending[2], pending[3], pending[4]
            if seg:
                accumulate_adapter_grads(block.adapter, seg)
        else:  # the experts' backward, as Qwen4FusedFunction's (its output grad from the layer's)
            gy = _hc_dsub_matching(grad, entry.inj).reshape(entry.hidden.shape)
            plan = build_plan(entry.index, entry.weights, block.num_experts)
            with torch.no_grad():
                dx, dw, grads = experts_backward(entry.hidden, entry.weights, gy, plan, block)
            if grads:
                accumulate_adapter_grads(block.adapter, grads[0])
        values = _bwd_values(self.values, entry, grad, dx, dw, gy)
        live = _live(layer)
        if _St.graphs.get(inst.key) is inst:
            kind.load(layer)
            _fill(inst.ins, values)
            inst.graph.replay()
            _count("replay:bwd")
            ok, dh, *dparams = inst.outs
            dh = dh.clone()
            if len(dparams) == 1 and len(kind.train) != 1:  # packed (_packed): one copy out
                shapes = [live[i].shape for i in kind.train]
                flat = dparams[0].clone().split([n.numel() for n in shapes])
                dparams = [g.view(shape) for g, shape in zip(flat, shapes)]
            else:
                dparams = [None if g is None else g.clone() for g in dparams]
        else:  # the graph went away (the graphs turned off): the same nodes, eagerly
            _count("eager:bwd fallback")
            ins = dict(values)
            ins["h"] = values["h"].detach().requires_grad_(True)
            ins["ok_gy"] = torch.empty((), dtype=torch.bool, device=grad.device)
            mods = _subs(layer)
            ok, dh, *dparams = _whole(kind.gdn, mods, ins, [live[i] for i in kind.train])
        block._checks.append(ok.clone())
        by_param = {id(live[i]): g for i, g in zip(kind.train, dparams)}
        return (dh, *[by_param.get(id(p)) for p in self.params])


def _remat(scope: "_Scope", layer, kind: _Kind, values: Dict[str, torch.Tensor]):
    """A rematerialization in the block-major backward, through ``_Whole`` where the forward's
    expert call is kept for it and a graph of its shape exists (or is captured now); else None:
    the eager layer (which takes the kept call itself)."""
    block = layer.mlp
    queue = block._remat_cache or []
    entry = queue[0] if queue else None
    h = values["h"]
    if (entry is None or entry.out is None or block._checks is None or not scope.root(layer)
            or entry.hidden.shape[0] != h.shape[0] * h.shape[1] or not hasattr(entry, "inj")):
        _count("eager:remat")
        return None
    key = (id(kind), "bwd", _shape_key(values))
    inst = _St.graphs.get(key)
    if inst is None:
        if not _ready(key, h.device, "bwd"):
            return None
        zero = torch.zeros((), device=h.device)
        bwd = _bwd_values(values, entry, zero.new_zeros(h.shape, dtype=h.dtype),
                          zero.new_zeros(entry.hidden.shape, dtype=entry.hidden.dtype),
                          zero.new_zeros(entry.weights.shape, dtype=entry.weights.dtype),
                          zero.new_zeros(entry.hidden.shape, dtype=h.dtype))

        def make(inst: _Inst) -> None:
            inst.ins["h"].requires_grad_(True)
            inst.ins["ok_gy"] = _static("ok_gy", torch.empty((), dtype=torch.bool,
                                                             device=h.device))
            train = [kind.tensors[i] for i in kind.train]
            kind.load(layer)
            _capture(kind, "bwd", inst,
                     lambda: _packed(_whole(kind.gdn, kind.t, inst.ins, train)), layer)

        inst = _new(key, bwd, make)
        if inst is None:
            return None
    inst.key = key
    queue.pop(0)
    block._remat_cache = queue or None
    block.remat_hits += 1
    params = [p for p in _live(layer) if p.requires_grad]
    return _Whole.apply(_Call(layer, kind, values, entry, inst, params), h, *params)


# -- an update's scope ---------------------------------------------------------------------------


class _Scope:
    def __init__(self, roots: set) -> None:
        self.roots = roots

    def root(self, layer) -> bool:
        """Whether ``layer`` is the last of its block (its output roots the block's grad)."""
        return id(layer) in self.roots


@contextlib.contextmanager
def scope(trainer: Any, bm: Any, shapes: List[Tuple[int, int]]) -> Iterator[None]:
    """A block-major MoE update of a Qwen4 model: its layers run through the graphs inside.
    Graphs of shapes it does not run are dropped first."""
    dev = _dev(trainer.device)
    on = (enabled() and _St.off is None and dev.type == "cuda" and len(shapes) >= MIN_MICRO_BATCHES
          and not float(getattr(trainer.config, "lora_dropout", 0.0) or 0.0))
    roots: set = set()
    if on:  # each block's last layer: its output roots the block's grad
        for b in range(bm.num_blocks):
            mods = bm.get_block_modules(b)
            if mods and type(mods[-1]).__name__ == "Qwen4MoeTextDecoderLayer":
                roots.add(id(mods[-1]))
    if not roots:
        yield
        return
    from poros.moe.qwen4 import modeling

    tokens = {(r, n) for r, n in shapes}
    for key in [k for k in _St.graphs if not any(_matches(k, t) for t in tokens)]:
        del _St.graphs[key]
    kept = {id(t) for inst in _St.graphs.values() for t in inst.ins.values()}
    for key in [k for k, t in _St.fixed.items() if id(t) not in kept]:
        del _St.fixed[key]
    _St.seen.clear()
    from poros.moe.qwen4 import gdn_kernels  # its probe eagerly: inside a capture it would fail

    gdn_kernels.probe(dev, trainer.model.get_input_embeddings().weight.dtype)
    _St.active = _Scope(roots)
    modeling._LAYER_GRAPHS[0] = forward
    try:
        yield
    finally:
        _St.active = None
        modeling._LAYER_GRAPHS[0] = None
        if _St.first is None and _St.stats:
            longest = max((r * n for r, n in shapes), default=0)
            _St.first = (_held(dev), longest)
        if _St.stats and hasattr(trainer, "compute"):
            fixed = _held(dev) - _St.pool.get(dev, 0)
            trainer.compute.note(qwen4_layer_graphs={
                "pool_mib": round(_St.pool.get(dev, 0) / 2**20),
                "inputs_mib": round(fixed / 2**20),
                "cap_mib": None if dev not in _St.cap else round(_St.cap[dev] / 2**20),
                "off": _St.off, "calls": stats(), "captures": list(_St.log)})


def _matches(key: tuple, shape: Tuple[int, int]) -> bool:
    _, _, sk = key
    h = dict((r, s) for r, s, _ in sk).get("h")
    return h is not None and tuple(h[:2]) == tuple(shape)


def held_back(device: Any, full_tokens: int, act_room: float) -> int:
    """Bytes the graphs may hold beyond update 1's, to sit beside the expert cache sized now:
    its sizing leaves ``act_room`` for a layer's activations to grow to the run's full shape
    (``full_tokens`` rows x length a call). Where every call up to that shape runs as graphs, the
    activations grow in the graphs' pool instead of beside it: they may take that room and add
    nothing. Past ``MAX_TOKENS`` calls run eagerly beside the pool, so the pool's own growth to
    ``MAX_TOKENS`` (scaled from update 1's, at least ``BYTES_PER_TOKEN`` a token) is held back
    too. From here the graphs never hold more (``_room``)."""
    if _St.first is None or _St.off is not None or not enabled():
        return 0
    held, longest = _St.first
    dev = _dev(device)
    if int(full_tokens) <= MAX_TOKENS:
        _St.cap[dev] = held + max(int(act_room), 0)
        return 0
    want = BYTES_PER_TOKEN * MAX_TOKENS
    if held > 0 and longest > 0:
        want = max(want, int(held * MAX_TOKENS / min(longest, MAX_TOKENS)))
    _St.cap[dev] = max(want, held)
    return max(want - held, 0)


def clear() -> None:
    """Drop every graph, template and static (their memory goes back to the allocator)."""
    _St.graphs.clear()
    _St.kinds.clear()
    _St.fixed.clear()
    _St.seen.clear()
    _St.side.clear()
    _St.pool.clear()
    _St.warmed.clear()
    _St.log.clear()
