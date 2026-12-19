"""Inkling 2 Mini's fused expert compute (``moe_expert_compute: fused`` for this family, CUDA).

One layer call's routed experts in a constant number of kernel launches, none of whose sizes
waits on the GPU (``poros.moe.inkling2.fused_kernels``):

* the routing plan: one stable sort of the rows by expert (torch), then one kernel for each sorted
  row's token, place and routing weight, each expert's row range and the GEMM row tiles, in a
  table sized for any routing;
* the layer's decoded experts, all of them, through the store's decoder
  (``poros.moe.store.EXPERT_DQ_CACHE`` / ``decode_experts``: the NF4 kernel, or the released
  formats' kernel, each bit for bit its torch decoder), so nothing on the host needs to know which
  experts the router picked;
* forward: the gate/up adapter's rank-r rows, one gate/up GEMM with its adapter and the
  softcapped SwiGLU in the epilogue, the down adapter's rows, one down GEMM with its adapter and
  the routing weight, and a fixed-order sum of each token's rows
  (``poros.moe.kernels._lora_rows`` / ``_combine``, the other families' own);
* backward: the two adapters' input rows, one kernel through the down projection and the
  activation (recomputing g, u and h), the gate/up adapter's grad rows, one input-grad GEMM, the
  routing-weight grads written at their places, the fixed-order row sum, and the four adapter
  weight grads summed per expert over its rows (``poros.moe.kernels._wgrad``).

Its relation to the reference compute (``poros.moe.modules._experts_compute``) is the other
families' fused compute's (``poros.moe.fused``): the same math in other precisions (no bf16
rounding of the gate/up output before the activation, the down output and its adapter summed in
fp32), so values agree to bf16 rounding; streamed and resident experts give the same bits, and so
do two calls. ``check`` measures both on the card before a run uses it (``block_reason``), and a
card where it does not hold takes the reference compute, with the reason recorded.
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
import traceback
from dataclasses import dataclass
from typing import Any, Iterator, Optional, Sequence

import torch
from torch.autograd.function import once_differentiable

from poros.moe.fused import Masks, accumulate_adapter_grads, dropout_p

logger = logging.getLogger(__name__)

__all__ = ["InklingFusedFunction", "Plan", "attach_visit_schedule", "block_reason", "build_plan",
           "check", "experts_backward", "experts_forward", "visit_following"]

# Words of the run's record (``ran_compute`` / ``compute_reason``) where this compute does not run.
NOT_SOFTCAPPED = "its experts' activation is not the softcapped SwiGLU these kernels compute"
CLAMPED = "its experts clamp their SwiGLU, which these kernels do not"
NOT_BF16 = "the expert store does not decode to bf16"
OWN_GROUP = "the block brings its own group compute"
SHARED = "the block has shared experts, which these kernels do not compute"
NO_ADAPTER = "the block has no expert adapter"
ADAPTER_NOT_BF16 = "the expert adapter is not bf16"
CHECK_DIFFERS = "the fused expert kernels did not agree with the reference compute on this card"
CHECK_REPEAT = "the fused expert kernels gave different bits on a second call on this card"
CHECK_RAISED = "the fused expert kernels raised on this card"
# The card's check of the fused expert kernels ran out of GPU memory at setup
# (twice): the run stops rather than let the memory free then choose its compute.
CHECK_OUT_OF_MEMORY = ("Testing the fused expert kernels ran out of GPU memory on both attempts, "
                       "so this run stopped.")
CHECK_OUT_OF_MEMORY_FIX = ("Close other processes using this GPU and retry, or set "
                           "moe_expert_compute: reference.")

# The agreement the check and the tests ask for, the other families' fused compute's
# (tests/gpu/test_moe_fused.py): relative error (the norm of the difference over the norm of the
# reference) of the output, the input grad, the routing-weight grad and the four adapter grads,
# against the reference compute at no dropout, and against fp64 math with the drawn masks.
REFERENCE_TOL = 2e-2
FP64_TOL = 1e-2
# A bug confined to a few rows moves those whole-tensor norms only by about the square root of
# its share of the rows, so the check also bounds each row on its own: each token's row of the
# output, the input grad and the routing-weight grad, and each expert's slice of every adapter
# grad. A row's error is the norm of its difference over the larger of its own norm and
# ROW_FLOOR times the root-mean-square row norm of the reference tensor: a large row is judged
# against itself (bf16 rounding grows with it), a small row too (a rarely routed expert's
# gradient slice, wrong as a whole, shows as about 1 however small it is), and a row near zero
# against the floor, so its rounding cannot inflate the error. The whole-tensor errors measured
# on the RTX 4090 at the release's shapes were 0.004 to 0.0064 (bf16 rounding, spread over
# thousands of elements a row); 5e-2 leaves an eightfold margin and still fails a row that is 5%
# off. The record also keeps each tensor's largest row error over the root-mean-square row norm
# alone (``row_max_rms``), the measure before the floor, not judged.
#
# The routing-weight grad of a model routing to two experts or fewer a token is the exception,
# floored at the whole root-mean-square row norm (``row_floors``): each of its entries is one dot
# product of two hidden-wide vectors (the output grad and the expert's output row), whose
# rounding scales with those vectors' norms, not with the entry's own, which cancellation can make
# small, and a row of one or two entries cannot average that out. Measured on the CPU (the
# reference compute against fp64 math, which the fused compute stands close to:
# fixfused/rowerr.py), its largest row error at the 0.1 floor reached 0.072 and 0.117 at the
# tiny test model's shapes (hidden 64, top-2) and 0.026 at a top-4 toy's; at the release's
# shapes (top-8) 0.012, so a model routing to more experts keeps the 0.1 floor there too. At the
# whole root-mean-square norm the tiny model's are 0.013 and 0.017. A wrong routing-weight row at
# least as large as a typical one still shows as about 1.
ROW_TOL = 5e-2
ROW_FLOOR = 0.1
WIDE_FLOOR_TOP_K = 2  # top-k at or below which the routing-weight grad takes the whole RMS floor


def row_floors(top_k: int) -> dict:
    """Each tensor's row floor where it differs from ``ROW_FLOOR``, for a model routing to
    ``top_k`` experts a token."""
    return {"dw": 1.0} if top_k <= WIDE_FLOOR_TOP_K else {}

CHECK_TOKENS = 96  # tokens of the check's small calls
CHECK_EXTRA_EXPERTS = 4  # experts beyond top-k in the small calls' layer (the last routes no row)
CHECK_LAYER_TOKENS = 256  # tokens of the call over the block's own expert count, routed unevenly


# -- what the compute takes --------------------------------------------------------------------

def _caps(block) -> tuple[float, float] | None:
    """The activation's (gate cap, up cap), or None where it is not a softcapped SwiGLU with both
    caps."""
    from poros.moe.inkling2.modeling import SoftcappedSwiGLU

    act = getattr(block, "act_fn", None)
    if not isinstance(act, SoftcappedSwiGLU):
        return None
    cg, cu = act.gate_softcap.softcap, act.up_softcap.softcap
    if cg is None or cu is None:
        return None
    return float(cg), float(cu)


def _static_reason(block) -> str | None:
    if _caps(block) is None:
        return NOT_SOFTCAPPED
    if getattr(block, "swiglu_limit", None) is not None:
        return CLAMPED
    if getattr(block.store, "compute_dtype", None) != torch.bfloat16:
        return NOT_BF16
    if getattr(block, "expert_group", None) is not None:
        return OWN_GROUP
    if getattr(block, "shared_expert", None) is not None or getattr(
            block, "shared_experts", None) is not None:
        return SHARED
    adapter = block.adapter
    if adapter is None:
        return NO_ADAPTER
    if adapter.lora_A_gate_up.dtype != torch.bfloat16:
        return ADAPTER_NOT_BF16
    return None


def block_reason(block) -> str | None:
    """None if this compute runs the block's experts, else why not (in words). On a CUDA block it
    runs the card's check (``check``) once per process and configuration."""
    why = _static_reason(block)
    if why is not None:
        return why
    gate = getattr(block, "gate", None)
    device = gate.weight.device if gate is not None else None
    if device is None or device.type != "cuda":
        return None  # the call says where it cannot run (poros.moe.fused.supported)
    verdict = check(block)
    return None if verdict["path"] == "fused" else verdict["why"]


# -- the plan ------------------------------------------------------------------------------------

@dataclass
class Plan:
    """One call's routing as the kernels read it, built on the device (``build_plan``)."""

    tokens: int
    top_k: int
    rows: int
    max_tiles: int  # tile slots: the most tiles any routing of these rows can take
    row_tok: torch.Tensor  # [rows] int32: sorted row -> token
    dest: torch.Tensor  # [rows] int32: sorted row -> its unsorted index token * top_k + slot
    w_sorted: torch.Tensor  # [rows] fp32: sorted row -> its routing weight
    t_r0: torch.Tensor  # [max_tiles] int32: tile -> first sorted row (empty slots: r0 = r1)
    t_r1: torch.Tensor
    t_e: torch.Tensor  # tile -> expert (the decoded weights and the adapters are per expert)
    g_r0: torch.Tensor  # [experts] int32: expert -> first sorted row
    g_r1: torch.Tensor  # expert -> end sorted row
    segments: int = 1
    row_seg: Optional[torch.Tensor] = None

    @property
    def t_w(self) -> torch.Tensor:  # every expert is decoded: a tile's weights are its expert's
        return self.t_e


def _aligned(n: int) -> int:
    """``n`` int32 entries rounded up to 16 bytes: each table of a plan starts 16-byte aligned,
    as Triton specializes pointers by that alignment (the check and a run launch one binary)."""
    return (n + 3) // 4 * 4


def build_plan(top_k_index: torch.Tensor, top_k_weights: torch.Tensor, num_experts: int) -> Plan:
    """The plan of a call routed by ``top_k_index`` [tokens, top_k] with ``top_k_weights``: a
    stable sort and one kernel, nothing read back to the host."""
    from poros.moe import kernels as K
    from poros.moe.inkling2 import fused_kernels as FK

    tokens, top_k = (int(d) for d in top_k_index.shape)
    rows = tokens * top_k
    if rows >= 2**31:  # the kernels index rows in int32
        raise ValueError(f"{rows} routed rows: the expert kernels take fewer than 2**31")
    dev = top_k_index.device
    flat = top_k_index.reshape(-1).contiguous()
    with torch.no_grad():
        order = flat.argsort(stable=True)  # expert-major, token order within an expert
    max_tiles = K.cdiv(rows, K.GEMM_BM) + num_experts
    sizes = [_aligned(rows)] * 2 + [_aligned(max_tiles)] * 3 + [_aligned(num_experts)] * 2
    ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
    row_tok, dest, t_r0, t_r1, t_e, g_r0, g_r1 = ints.split(sizes)
    w_sorted = torch.empty(rows, dtype=torch.float32, device=dev)
    _launch(FK._plan, (1 + K.cdiv(rows, FK.PLAN_ROWS),),
            flat, order, top_k_weights.detach().reshape(-1).contiguous(), row_tok, dest, w_sorted,
            t_r0, t_r1, t_e, g_r0, g_r1, rows, num_experts, max_tiles, top_k, BM=K.GEMM_BM,
            BR=FK.PLAN_ROWS, BE=FK.PLAN_EXPERTS, BF=FK.PLAN_FILL, num_warps=4,
            enable_fp_fusion=False)
    return Plan(tokens=tokens, top_k=top_k, rows=rows, max_tiles=max_tiles,
                row_tok=row_tok[:rows], dest=dest[:rows], w_sorted=w_sorted,
                t_r0=t_r0[:max_tiles], t_r1=t_r1[:max_tiles], t_e=t_e[:max_tiles],
                g_r0=g_r0[:num_experts], g_r1=g_r1[:num_experts])


# -- launches ------------------------------------------------------------------------------------

_SEEN: Optional[dict] = None


@contextlib.contextmanager
def collect_binaries() -> Iterator[dict]:
    """Within: every compiled binary this compute launches, by its hash (what Triton's launch
    returns), with the kernel's name: a test checks a run's are the check's."""
    global _SEEN
    was, _SEEN = _SEEN, {}
    try:
        yield _SEEN
    finally:
        _SEEN = was


def _launch(kernel, grid, *args, **kw) -> None:
    from poros.moe import kernels as K

    compiled = K.launch(kernel, grid, *args, **kw)
    if _SEEN is not None and compiled is not None:
        _SEEN[getattr(compiled, "hash", None) or id(compiled)] = getattr(kernel, "__name__",
                                                                        str(kernel))


def _lora_rows(x, plan: Plan, m, k: int, r: int, strides, rp: int, gather: bool,
               keep: torch.Tensor | None = None, pscale: float = 1.0) -> torch.Tensor:
    """[rows, rp] fp32: each sorted row (x[row_tok] where ``gather``) times one adapter factor of
    its expert (``poros.moe.kernels._lora_rows``), through the dropout ``keep``."""
    from poros.moe import kernels as K

    out = torch.empty(plan.rows, rp, dtype=torch.float32, device=x.device)
    _launch(K._lora_rows, (plan.max_tiles,),
            x, plan.row_tok, m, out, keep if keep is not None else x, pscale, plan.t_r0,
            plan.t_r1, plan.t_e, plan.rows, k, r, *strides, RP=rp, BM=K.GEMM_BM, BK=K.GEMM_BK,
            GATHER=gather, DROP=keep is not None, enable_fp_fusion=True, num_warps=4)
    return out


def _combine(buf: torch.Tensor, plan: Plan, h: int, dtype: torch.dtype) -> torch.Tensor:
    """Each token's ``top_k`` rows summed in slot order (``poros.moe.kernels._combine``)."""
    from poros.moe import kernels as K

    out = torch.empty(plan.tokens, h, dtype=dtype, device=buf.device)
    _launch(K._combine, (K.cdiv(plan.tokens, K.COMB_BT), K.cdiv(h, K.COMB_BH)),
            buf, out, plan.tokens, h, KTOP=plan.top_k, BT=K.COMB_BT, BH=K.COMB_BH,
            enable_fp_fusion=True, num_warps=4)
    return out


_OFFSETS: dict = {}


def _group_offsets(device: torch.device, experts: int, stride: int) -> torch.Tensor:
    """[experts] int64 on ``device``: each expert's first element in an adapter grad (made once)."""
    key = (str(device), experts, stride)
    t = _OFFSETS.get(key)
    if t is None:
        t = _OFFSETS[key] = (torch.arange(experts, dtype=torch.int64) * stride).to(device)
    return t


def _wgrad(out: torch.Tensor, x, plan: Plan, w_sorted, y, n: int, r: int, s: float,
           transposed: bool, gather: bool, scale: bool, keep=None, pscale: float = 1.0) -> None:
    """One adapter weight grad of every expert into ``out`` [experts, ...]
    (``poros.moe.kernels._wgrad``, a group per expert: an expert with no rows gets s * 0)."""
    from poros.moe import kernels as K

    experts = out.shape[0]
    o_sn, o_sj = (1, n) if transposed else (r, 1)
    _launch(K._wgrad, (experts, K.cdiv(n, K.WG_BN)),
            x, plan.row_tok, w_sorted, y, out, keep if keep is not None else x, pscale,
            plan.g_r0, plan.g_r1, _group_offsets(out.device, experts, out.stride(0)), n, r, s,
            o_sn, o_sj, RP=y.shape[1], BM=K.WG_BM, BN=K.WG_BN, GATHER=gather, SCALE=scale,
            DROP=keep is not None, enable_fp_fusion=True, num_warps=4)


# -- the experts ---------------------------------------------------------------------------------

def _keys(block) -> list:
    return [(block.layer_idx, e) for e in range(block.num_experts)]


def _ensure(block) -> None:
    """Every expert of the layer resident (the plan does not tell the host which the router
    picked; a call of a few hundred tokens routes to nearly all of them). A streaming source's
    first pass hears them first, as ``poros.moe.fused._ensure`` does."""
    keys = _keys(block)
    if getattr(getattr(block.store, "source", None), "recording", False):
        from poros.moe.modules import _prefetch_hint

        _prefetch_hint(block, keys)
    block.residency.ensure(keys)


def _weights(block, name: str) -> torch.Tensor:
    """The layer's decoded ``name`` for every expert [experts, ...] (bf16): the store's decoder,
    through the visit's shared decode where its backward turns it on."""
    from poros.moe.store import EXPERT_DQ_CACHE

    return EXPERT_DQ_CACHE.get(block, _keys(block), name)


IN_GEMM_ENV = "POROS_INKLING_IN_GEMM"
_IN_GEMM_CODECS = {"nvfp4": 3, "mxfp8": 4}
_IN_GEMM: dict = {}  # (device, format, rank, drops): the probe's verdict, kept for the process


def _in_gemm(block, x: torch.Tensor, witnessed: bool) -> tuple:
    """``(codec, gu_start, d_start, slab pointers, (lut, e4m3, pow2))``: how this call's GEMMs
    read the layer's experts. 3 (NVFP4) or 4 (MXFP8): the released slabs where they lie, each
    weight tile decoded in registers inside the K loop (``fused_kernels._load_w_tile_nvfp4`` /
    ``_mxfp8``), with no decoded copy of the layer; where this card gives the decoded path's bits
    (``_in_gemm_on``). 0: the layer decoded to bf16 first (``_weights``), as before, for any other
    store, a witnessed call (the witness compares the decoded down weights), or
    ``POROS_INKLING_IN_GEMM=0``. Both give the same bits."""
    from poros.moe.inkling2.released import ReleasedExpertStore

    none = (0, 0, 0, None, (x, x, x))
    store = block.store
    if (witnessed or not isinstance(store, ReleasedExpertStore) or not x.is_cuda
            or x.dtype != torch.bfloat16
            or getattr(store, "compute_dtype", None) != torch.bfloat16):
        return none
    two_i, h = _shapes(block)
    if h % 64 or (two_i // 2) % 64:
        return none
    fmt = store.formats[block.layer_idx]
    codec = getattr(block, "in_gemm_codec", None)  # the probe's blocks say which they test
    if codec is None:
        codec = _IN_GEMM_CODECS[fmt] if _in_gemm_on(block, x.device, fmt) else 0
    if codec == 0:
        return none
    from poros.moe.inkling2 import released_kernels
    from poros.moe.kernels import slab_pointers

    offsets = store._layer_offsets[block.layer_idx]
    ptrs = slab_pointers(block.residency.resident_slabs(_keys(block)))
    return (codec, int(offsets["gate_up_proj"][0]), int(offsets["down_proj"][0]), ptrs,
            released_kernels.tables(x.device))


def _in_gemm_on(block, device: torch.device, fmt: str) -> bool:
    """Whether ``fmt`` experts decode inside the GEMMs on ``device``: not switched off
    (``POROS_INKLING_IN_GEMM=0``), and there the in-GEMM codec gives the decoded path's outputs
    and gradients bit for bit (``_in_gemm_probe``, once a process per device, format, rank and
    dropout)."""
    if os.environ.get(IN_GEMM_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    # the reference compute never decodes in a GEMM; nor does a run the torch decoder decodes
    # (POROS_RELEASED_DECODER=torch, or the kernel's fall back)
    if block.expert_compute != "fused" or block.store.decoder(device)["path"] == "torch":
        return False
    rank = int(block.adapter.rank)
    drops = float(getattr(getattr(block.adapter, "dropout", None), "p", 0.0) or 0.0)
    key = (str(device), fmt, rank, drops > 0)
    ok = _IN_GEMM.get(key)
    if ok is None:
        try:
            ok = _in_gemm_probe(device, fmt, rank, drops, block.act_fn)
            if not ok:
                logger.warning("Inkling 2 %s experts decode first on %s: decoding inside the "
                               "GEMMs did not give the same bits", fmt, device)
        except Exception as exc:  # noqa: BLE001 -- any failure: decode first, as before
            logger.warning("Inkling 2 in-GEMM decode probe (%s) raised %s: %s; experts decode "
                           "first", fmt, type(exc).__name__, exc)
            ok = False
        _IN_GEMM[key] = ok
    return ok


def in_gemm_verdicts() -> dict:
    """Every in-GEMM probe's verdict in this process, ``{"device format rank": bool}``."""
    return {f"{k[0]} {k[1]} r{k[2]}{' dropout' if k[3] else ''}": v for k, v in _IN_GEMM.items()}


def _in_gemm_probe(device: torch.device, fmt: str, rank: int, dropout: float, act) -> bool:
    """A small released layer (H 256, I 128, 8 experts, top-2, 100 tokens) in ``fmt``, its forward
    and backward through the decoded path (codec 0) and the in-GEMM codec: every output and
    gradient equal, bit for bit (``in_gemm_outputs``). The run's rank, dropout and activation, so
    the kernels compiled are the run's."""
    ref, got = in_gemm_outputs(device, fmt, rank, dropout, act)
    return all(a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
               for a, b in zip(ref, got, strict=True))


def in_gemm_outputs(device: torch.device, fmt: str, rank: int, dropout: float, act, *,
                    h: int = 256, ni: int = 128, experts: int = 8, top_k: int = 2,
                    tokens: int = 100, seed: int = 2026) -> tuple[list, list]:
    """One synthetic released layer's forward and backward (output, h, input grad, routing-weight
    grad, the four adapter grads, the backward's h) through the decoded path (codec 0) and the
    in-GEMM codec of ``fmt``: ``(codec 0's, in-GEMM's)``. Synthetic bytes: random codes and values,
    finite scales. The expert decode cache is off meanwhile (this layer is not the run's)."""
    import types

    from poros.moe.adapters import ExpertLoraAdapter
    from poros.moe.contracts import ExpertLayout
    from poros.moe.inkling2.released import ReleasedSlabArena
    from poros.moe.residency import ExpertBlockManager
    from poros.moe.store import EXPERT_DQ_CACHE

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    was = EXPERT_DQ_CACHE.enabled
    EXPERT_DQ_CACHE.enabled = False
    try:
        with torch.random.fork_rng(devices=[dev_idx]):
            g = torch.Generator(device="cpu").manual_seed(seed)
            layout = ExpertLayout(num_layers=1, experts_per_layer=experts, top_k=top_k,
                                  tensor_names=("gate_up_proj", "down_proj"))
            shapes = {"gate_up_proj": (2 * ni, h), "down_proj": (h, ni)}
            arena = ReleasedSlabArena(layout, shapes, [fmt])
            for e in range(experts):
                for name, (rows, cols) in shapes.items():
                    if fmt == "nvfp4":
                        parts = {
                            "factor": torch.tensor(0.0371, dtype=torch.float32),
                            "scale": (torch.rand(rows, cols // 16, generator=g) * 3.5 + 0.25
                                      ).to(torch.float8_e4m3fn),
                            "codes": torch.randint(0, 256, (rows, cols // 2), generator=g,
                                                   dtype=torch.uint8),
                        }
                    else:
                        parts = {
                            "values": (torch.randn(rows, cols, generator=g) * 2.0
                                       ).to(torch.float8_e4m3fn),
                            "scale": torch.randint(118, 124, (rows, cols // 32), generator=g,
                                                   dtype=torch.uint8),
                        }
                    arena.write_parts((0, e), name, parts)
            store = arena.build(torch.bfloat16)
            residency = ExpertBlockManager(
                store, streamed=False, capacity_bytes=store.slice_nbytes((0, 0)) * experts,
                look_ahead=0, device=device)
            adapter = ExpertLoraAdapter(experts, h, ni, rank=rank, alpha=2 * rank,
                                        dropout=dropout, dtype=torch.bfloat16, device=device)
            with torch.no_grad():
                for p in adapter.parameters():
                    p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(device, p.dtype))
            x = (torch.randn(tokens, h, generator=g) * 0.3).to(device, torch.bfloat16)
            probs = torch.softmax(torch.randn(tokens, experts, generator=g), dim=-1)
            top_w, top_i = torch.topk(probs, top_k, dim=-1)
            top_w = (top_w / top_w.sum(-1, keepdim=True)).to(device, torch.bfloat16)
            top_i = top_i.to(device)
            gy = (torch.randn(tokens, h, generator=g) * 0.2).to(device, torch.bfloat16)
            from poros.moe.modules import _rng_state

            state = _rng_state(device)
            outs = []
            for codec in (0, _IN_GEMM_CODECS[fmt]):
                blk = types.SimpleNamespace(
                    layer_idx=0, num_experts=experts, store=store, residency=residency,
                    adapter=adapter, act_fn=act, in_gemm_codec=codec)
                plan = build_plan(top_i, top_w, experts)
                states = [state] if dropout else None
                with torch.no_grad():
                    y, _, hb = experts_forward(x, plan, blk, states)
                    dx, dw, grads, hb2 = experts_backward(x, top_w, gy, plan, blk, states)
                outs.append([y, hb, dx, dw, *grads, hb2])
    finally:
        EXPERT_DQ_CACHE.enabled = was
    return outs[0], outs[1]


def _shapes(block) -> tuple[int, int]:
    two_i, h = block.store.tensor_shapes["gate_up_proj"]
    return int(two_i), int(h)


def _rank(block) -> tuple[int, int, float]:
    from poros.moe.fused import _rank_pad

    ad = block.adapter
    return int(ad.rank), _rank_pad(int(ad.rank)), float(ad.scaling)


COMPARE_EXPERTS = 8  # experts a chunk of ``_same_bits`` compares at once (about 42 MB of flags)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """A 0-d bool on the device: whether two decoded ``[experts, rows, cols]`` tensors hold the
    same bits, element for element (an exchange of two experts' slabs, of rows or of columns,
    and any changed bit all show), compared ``COMPARE_EXPERTS`` experts at a time so the flags
    stay small. Nothing is read back to the host."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return torch.zeros((), dtype=torch.bool, device=b.device)
    same = torch.ones((), dtype=torch.bool, device=b.device)
    ia, ib = a.view(torch.int16), b.view(torch.int16)
    for e0 in range(0, a.shape[0], COMPARE_EXPERTS):
        chunk = slice(e0, e0 + COMPARE_EXPERTS)
        same = same & (ia[chunk] == ib[chunk]).all()
    return same


def experts_forward(hidden: torch.Tensor, plan: Plan, block, states: Sequence | None = None,
                    visit: Any = None, downs: list | None = None):
    """(output [tokens, H] in ``hidden``'s dtype, the dropout masks or None, h [rows, I] bf16:
    the down GEMM's input) for one plan; ``states``: the random state the masks start from
    (``poros.moe.fused.Masks``; None: the live one); ``downs``: a list that gets the decoded
    down weights the call used (the tensor itself: nothing is read for it)."""
    from poros.moe import kernels as K
    from poros.moe.inkling2 import fused_kernels as FK

    _ensure(block)
    x = hidden.contiguous()
    two_i, h = _shapes(block)
    i = two_i // 2
    ad = block.adapter
    r, rp, s = _rank(block)
    cg, cu = _caps(block)
    p = dropout_p(block)
    masks = Masks(plan, p, h, i, x.device, states) if p else None
    kx, kh, ps = (masks.x, masks.h, masks.scale) if masks else (None, None, 1.0)
    codec, gu_start, d_start, ptrs, (lut, e4m3, pow2) = _in_gemm(block, x, downs is not None)
    a1 = _lora_rows(x, plan, ad.lora_A_gate_up, h, r, (r * h, h, 1), rp, True, kx, ps)
    hb = torch.empty(plan.rows, i, dtype=x.dtype, device=x.device)
    bn, wbn, ww = K.tiles(rp)
    wgu = ptrs if codec else _weights(block, "gate_up_proj")
    _launch(FK._gate_up_fwd, (plan.max_tiles, K.cdiv(i, bn)),
            x, plan.row_tok, wgu, a1, ad.lora_B_gate_up, hb, plan.t_r0, plan.t_r1, plan.t_e,
            plan.rows, h, i, r, s, cg, cu, gu_start, lut, e4m3, pow2, RP=rp, BM=K.GEMM_BM, BN=bn,
            BK=K.GEMM_BK, CODEC=codec, enable_fp_fusion=False, num_warps=K.GEMM_WARPS,
            num_stages=K.GEMM_STAGES)
    del wgu
    a2 = _lora_rows(hb, plan, ad.lora_A_down, i, r, (r * i, i, 1), rp, False, kh, ps)
    buf = torch.empty(plan.rows, h, dtype=torch.float32, device=x.device)
    wd = ptrs if codec else _weights(block, "down_proj")
    _launch(FK._down_fwd, (plan.max_tiles, K.cdiv(h, wbn)),
            hb, wd, a2, ad.lora_B_down, plan.w_sorted, plan.dest, buf, plan.t_r0, plan.t_r1,
            plan.t_e, plan.rows, h, i, r, s, d_start, lut, e4m3, pow2, RP=rp, BM=K.GEMM_BM,
            BN=wbn, BK=K.GEMM_BK, CODEC=codec, enable_fp_fusion=False, num_warps=ww,
            num_stages=K.GEMM_STAGES)
    if downs is not None:
        downs.append(wd)
    del wd
    out = _combine(buf, plan, h, hidden.dtype)
    _prefetch(block, +1, visit)
    return out, masks, hb


def experts_backward(hidden: torch.Tensor, top_k_weights: torch.Tensor, grad_out: torch.Tensor,
                     plan: Plan, block, states: Sequence | None = None, visit: Any = None,
                     downs: list | None = None):
    """(input grad [tokens, H], routing-weight grad [tokens, top_k], the adapter grads
    ``(dA_gate_up, dB_gate_up, dA_down, dB_down)`` as full ``[experts, ...]`` tensors in the
    adapter's dtype, h [rows, I] as the backward recomputed it)."""
    from poros.moe import kernels as K
    from poros.moe.inkling2 import fused_kernels as FK

    _ensure(block)
    x = hidden.contiguous()
    gy = grad_out.contiguous().to(x.dtype)
    two_i, h = _shapes(block)
    i = two_i // 2
    ad = block.adapter
    r, rp, s = _rank(block)
    cg, cu = _caps(block)
    p = dropout_p(block)
    masks = Masks(plan, p, h, i, x.device, states) if p else None
    kx, kh, ps = (masks.x, masks.h, masks.scale) if masks else (None, None, 1.0)
    a1 = _lora_rows(x, plan, ad.lora_A_gate_up, h, r, (r * h, h, 1), rp, True, kx, ps)
    c2 = _lora_rows(gy, plan, ad.lora_B_down, h, r, (h * r, 1, r), rp, True)
    bn, wbn, ww = K.tiles(rp)
    n_parts = K.cdiv(i, bn)
    hb = torch.empty(plan.rows, i, dtype=x.dtype, device=x.device)
    dgu = torch.empty(plan.rows, two_i, dtype=x.dtype, device=x.device)
    dw_part = torch.empty(n_parts, plan.rows, dtype=torch.float32, device=x.device)
    buf = torch.empty(plan.rows, h, dtype=torch.float32, device=x.device)
    codec, gu_start, d_start, ptrs, (lut, e4m3, pow2) = _in_gemm(block, x, downs is not None)
    if codec:
        wgu = wd = ptrs
    else:
        wgu, wd = _weights(block, "gate_up_proj"), _weights(block, "down_proj")
    _launch(FK._mid_bwd, (plan.max_tiles, n_parts),
            x, gy, plan.row_tok, wgu, wd, a1, c2, ad.lora_B_gate_up, ad.lora_A_down,
            plan.w_sorted, hb, dgu, dw_part, kh if kh is not None else x, ps, plan.t_r0,
            plan.t_r1, plan.t_e, plan.rows, h, i, r, s, cg, cu, gu_start, d_start, lut, e4m3,
            pow2, RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, DROP=kh is not None, CODEC=codec,
            enable_fp_fusion=False, num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES)
    if downs is not None:
        downs.append(wd)
    del wd
    c1 = _lora_rows(dgu, plan, ad.lora_B_gate_up, two_i, r, (two_i * r, 1, r), rp, False)
    _launch(FK._dx_rows, (plan.max_tiles, K.cdiv(h, wbn)),
            dgu, wgu, c1, ad.lora_A_gate_up, plan.dest, buf, kx if kx is not None else x, ps,
            plan.t_r0, plan.t_r1, plan.t_e, plan.rows, h, i, r, s, gu_start, lut, e4m3, pow2,
            RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, DROP=kx is not None, CODEC=codec,
            enable_fp_fusion=False, num_warps=ww, num_stages=K.GEMM_STAGES)
    del wgu
    dw = torch.empty(plan.rows, dtype=top_k_weights.dtype, device=x.device)
    _launch(FK._sum_parts_to, (K.cdiv(plan.rows, 1024),),
            dw_part, plan.dest, dw, plan.rows, P=n_parts, BLOCK=1024, enable_fp_fusion=False,
            num_warps=4)
    dx = _combine(buf, plan, h, hidden.dtype)
    a2 = _lora_rows(hb, plan, ad.lora_A_down, i, r, (r * i, i, 1), rp, False, kh, ps)
    params = (ad.lora_A_gate_up, ad.lora_B_gate_up, ad.lora_A_down, ad.lora_B_down)
    # every expert's slot is written (an expert without rows: s * 0), so none starts zeroed
    g_agu, g_bgu, g_ad, g_bd = (torch.empty_like(q, memory_format=torch.contiguous_format)
                                for q in params)
    _wgrad(g_agu, x, plan, plan.w_sorted, c1, h, r, s, True, True, False, kx, ps)
    _wgrad(g_bgu, dgu, plan, plan.w_sorted, a1, two_i, r, s, False, False, False)
    _wgrad(g_ad, hb, plan, plan.w_sorted, c2, i, r, s, True, False, True, kh, ps)
    _wgrad(g_bd, gy, plan, plan.w_sorted, a2, h, r, s, False, True, True)
    _prefetch(block, -1, visit)
    return dx, dw.view(plan.tokens, plan.top_k), (g_agu, g_bgu, g_ad, g_bd), hb


def _witnessed(h: torch.Tensor, same: torch.Tensor) -> torch.Tensor:
    """What the visit witness compares of one evaluation: h's bits, then whether its down weights
    were the recompute's (a 0-d bool), as one int16 vector."""
    return torch.cat([h.reshape(-1).view(torch.int16), same.reshape(1).to(torch.int16)])


class InklingFusedFunction(torch.autograd.Function):
    """Autograd boundary of this compute: saves the inputs (and, for a visit witness, the down
    GEMM's input h); backward reuses the forward's plan, recomputes what it needs and accumulates
    the adapter grads into ``param.grad`` (as ``poros.moe.modules._ManagedExpertFunction`` does).

    The visit witness of an asserted run (poros.moe.inkling2.witness) compares, in the backward,
    the h the gradients are computed from with the h of this evaluation (the visit's recompute),
    bit for bit, and the down weights the backward uses with the ones this evaluation used (h is
    computed before the down projection), the fused counterpart of the reference compute's
    rematerialized output. The backward's down weights are the very tensor this evaluation used
    (the visit's shared decode) at the same version wherever nothing changed them, and then
    nothing is read for them. If that tensor was written through torch since (its version moved),
    the witness reports a difference at once; any other tensor (decoded again, replaced) is
    compared with this evaluation's bit for bit on the device (``_same_bits``)."""

    @staticmethod
    def forward(ctx, hidden, top_k_index, top_k_weights, block):
        from poros.moe.modules import _rng_state

        ctx.block = block
        ctx.rng = _rng_state(hidden.device) if dropout_p(block) else None  # where masks start
        ctx.visit = getattr(block, "remat_key", None)
        ctx.witness_key = (ctx.visit if getattr(block, "visit_witness", None) is not None
                           else None)
        ctx.plan = None
        precomputed, block._remat_hit = block._remat_hit, None
        if hidden.shape[0] == 0:
            ctx.save_for_backward(hidden, top_k_index, top_k_weights)
            return hidden.clone()
        if precomputed is not None and ctx.witness_key is None:
            # verified by ManagedMoeBlock: this call's exact output (a witness needs this
            # evaluation's h, so a witnessed call computes it again: the same bits)
            ctx.save_for_backward(hidden, top_k_index, top_k_weights)
            return precomputed.clone()
        plan = build_plan(top_k_index, top_k_weights, block.num_experts)
        # a witnessed evaluation whose backward follows (the visit's recompute: any input that
        # needs a gradient, as autograd runs the backward then) keeps what the witness
        # compares: its h, and the down weights it used (a reference, with their version)
        kept = [] if ctx.witness_key is not None and any(ctx.needs_input_grad) else None
        out, _, hb = experts_forward(hidden, plan, block, visit=ctx.visit, downs=kept)
        ctx.plan = plan
        ctx.down = (kept[0], kept[0]._version) if kept else None
        if kept is not None:
            ctx.save_for_backward(hidden, top_k_index, top_k_weights, hb)
        else:
            ctx.save_for_backward(hidden, top_k_index, top_k_weights)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):  # type: ignore[override]
        from poros.moe.store import EXPERT_DQ_CACHE

        saved = ctx.saved_tensors
        hidden, top_k_index, top_k_weights = saved[:3]
        block = ctx.block
        if hidden.shape[0] == 0:
            return torch.zeros_like(hidden), None, torch.zeros_like(top_k_weights), None
        plan, ctx.plan = ctx.plan, None
        if plan is None:
            plan = build_plan(top_k_index, top_k_weights, block.num_experts)
        states = [ctx.rng] if ctx.rng is not None else None  # the forward's masks, drawn again
        witnessed = ctx.witness_key is not None
        used: list | None = [] if witnessed else None
        dx, dw, grads, hb = experts_backward(hidden, top_k_weights, grad_out, plan, block,
                                             states, visit=ctx.visit, downs=used)
        if witnessed:
            down, ctx.down = getattr(ctx, "down", None), None
            if down is None:  # nothing kept: a gap the witness reports
                kept_h, mine = torch.empty(0, dtype=torch.int16, device=hb.device), hb
            elif down[0]._version != down[1]:
                # the recompute's own down weights were written through torch since it used
                # them: that is the fault, whatever they hold now (a read of the written
                # storage would agree with itself); reported as a difference at once
                kept_h, mine = saved[3], hb[:0]
            elif used[0] is down[0]:
                kept_h, mine = saved[3], hb  # the same down weights, unchanged: nothing to read
            else:  # another tensor: compared with the recompute's bit for bit, on the device
                same = _same_bits(down[0], used[0])
                kept_h = _witnessed(saved[3], torch.ones_like(same))
                mine = _witnessed(hb, same)
            block.visit_witness.saw_remat(ctx.witness_key, kept_h, mine)
        if getattr(block, "remat_keyed", False):
            # the visit's backward shared its recompute's decoded experts with this backward,
            # their last use (poros.moe.inkling2.visits): freed before the rest of the visit's
            # backward, as the reference compute's rematerialization frees them
            EXPERT_DQ_CACHE.clear()
        accumulate_adapter_grads(block.adapter, grads)
        return dx, None, dw, None


# -- the next layers in a looped schedule ----------------------------------------------------------

def attach_visit_schedule(model, moe_layers: Sequence[int]) -> None:
    """Give each managed MoE block of a decoder that runs as visits the forward's visit schedule
    in MoE-layer ordinals, ``[(ordinal, pass), ...]``: the layers after a visit are the
    schedule's, not ``layer + 1`` (after the loop's last layer a pass goes back to its first)."""
    from poros.moe.modules import ManagedMoeBlock

    ordinal = {int(layer): i for i, layer in enumerate(moe_layers)}
    schedule = [(ordinal[layer], int(p)) for layers, p in model.get_decoder().segments()
                for layer in layers if layer in ordinal]
    for module in model.modules():
        if isinstance(module, ManagedMoeBlock):
            module.visit_schedule = schedule


def visit_following(block, visit: Any, step: int) -> list[int] | None:
    """The MoE layers the run computes after this visit (``step`` +1, a forward) or before it, in
    the order its backward reaches them (-1); None where the visit or the schedule is unknown."""
    schedule = getattr(block, "visit_schedule", None)
    if not schedule or visit is None:
        return None
    try:
        pos = schedule.index((block.layer_idx, int(visit[1])))
    except ValueError:
        return None
    later = schedule[pos + 1:] if step > 0 else schedule[:pos][::-1]
    return [layer for layer, _ in later]


def _prefetch(block, step: int, visit: Any) -> None:
    """The next visit's experts toward the device, once this call's kernels are queued
    (``poros.moe.modules.prefetch_neighbor``, in the schedule's order), so their copy runs beside
    the rest of this visit. Only the next visit's layer: a looped schedule comes back to a layer
    within a pass, so making room for layers further ahead evicts layers the run needs again
    before them. The next layer alone evicts what that visit's own load would. Without a known
    visit (an evaluation's forward) nothing: the next layer of a looped decoder is not
    ``layer + 1``."""
    following = visit_following(block, visit, step)
    if not following:
        return
    from poros.moe.modules import prefetch_neighbor

    prefetch_neighbor(block, step, following=following[:1])


# -- the card's check ------------------------------------------------------------------------------

_VERDICTS: dict = {}


def _check_key(block) -> tuple:
    two_i, h = _shapes(block)
    ad = block.adapter
    gate = block.gate
    device = gate.weight.device
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    top_k = int(getattr(gate, "top_k", None) or block.store.layout.top_k)
    # the configured dropout, not whether the adapter drops now: an evaluation (the adapter in
    # eval mode) runs the configuration the setup checked, whose no-dropout calls are its kernels
    drops = float(getattr(getattr(ad, "dropout", None), "p", 0.0) or 0.0) > 0
    # the adapter's scaling as it computes (alpha / rank in floating point: a fractional alpha
    # given through the Python API is not truncated to an integer, nor aliased with another)
    return (str(device), h, two_i // 2, top_k, int(ad.rank), float(ad.scaling), drops,
            *_caps(block), int(block.num_experts))


def check(block) -> dict:
    """Whether this compute runs ``block``'s configuration on its card: ``{"path": "fused" or
    "reference", "why": None or in words, "measured": {case: {"rel", "row_max"}}, "bounds"}``,
    kept for the process. The check (``_probe``) runs the very kernels a run launches -- the
    block's hidden and intermediate sizes, rank, top-k, expert count and dropout, synthetic
    weights and rows, over the cases of ``check_cases`` -- and asks of the output and every grad:
    the reference compute's values within ``REFERENCE_TOL`` (fp64 math with the drawn masks
    within ``FP64_TOL`` where the run drops) as whole tensors, every row within ``ROW_TOL``, and
    the same bits from a second call. A difference, or an error twice (memory freed between the
    tries), takes the reference compute."""
    key = _check_key(block)
    verdict = _VERDICTS.get(key)
    if verdict is None:
        verdict = _VERDICTS[key] = _choose(key, block.act_fn)
        # what the fused path decodes for a layer at this model's sizes (both projections of
        # every expert, bf16), whatever a batch routes to: a fact for the record's reader
        h, i, experts = key[1], key[2], key[9]
        verdict["decode_bytes_per_layer"] = int(experts) * (2 * i * h + h * i) * 2
        if verdict["path"] != "fused":
            logger.warning("Inkling 2 experts take the reference compute on %s: %s", key[0],
                           verdict["why"])
    return dict(verdict)


def verdicts() -> list[dict]:
    """Every check's verdict in this process."""
    return [dict(v) for v in _VERDICTS.values()]


def verdicts_for(blocks) -> list[dict]:
    """The verdicts of the configurations these blocks run (a run's record: the process may
    hold others, from another model or run). A block this compute does not take, or not on a
    card, has none."""
    found: dict = {}
    for block in blocks:
        if not getattr(block, "act_takes_up", False) or _static_reason(block) is not None:
            continue
        gate = getattr(block, "gate", None)
        if gate is None or gate.weight.device.type != "cuda":
            continue
        key = _check_key(block)
        if key in _VERDICTS and key not in found:
            found[key] = dict(_VERDICTS[key])
    return list(found.values())


def _choose(key: tuple, act) -> dict:
    from poros.core.card import capability, triton_reason

    device = torch.device(key[0])
    card = triton_reason(capability(device))
    if card is not None:
        return {"path": "reference", "why": card, "measured": {}}
    from poros.moe.card_check import is_out_of_memory

    last, last_error = "", None
    started = time.perf_counter()
    for attempt in range(2):
        try:
            verdict = _probe(key, act)
            # the check's own time at setup, every try (ran_compute.fused_expert_check.seconds)
            verdict["seconds"] = round(time.perf_counter() - started, 3)
            return verdict
        except Exception as exc:  # noqa: BLE001 - the reference compute takes over, said
            # only its words are kept: the frames of the failed attempt hold its tensors (a whole
            # layer of synthetic weights, 4 to 5 GB), so they are cleared before the retry, or
            # the memory the retry needs is still held by them
            last = f"{type(exc).__name__}: {exc}"
            traceback.clear_frames(exc.__traceback__)
            last_error = exc
        if attempt == 0:
            torch.cuda.empty_cache()
    if is_out_of_memory(last_error):
        # the last try ran out of memory (a first try's error of another kind does not count:
        # the last decides): what else holds the card now must not choose the compute, so
        # nothing is kept and the run stops with the out-of-memory error, its fix naming both
        # remedies; a later check (another run in this process) probes again
        from poros.core.errors import PorosOOMError

        err = PorosOOMError(CHECK_OUT_OF_MEMORY, remediation=CHECK_OUT_OF_MEMORY_FIX)
        err.reference_remedy = CHECK_OUT_OF_MEMORY_FIX  # the CLI's out-of-memory screen says it
        raise err from last_error
    return {"path": "reference", "measured": {}, "why": f"{CHECK_RAISED}: {last}",
            "seconds": round(time.perf_counter() - started, 3)}


class _CheckStore:
    """The check's experts: decoded bf16 weights handed out as a store's decoder would."""

    def __init__(self, weights: dict, top_k: int) -> None:
        from poros.moe.contracts import ExpertLayout

        self._weights = weights
        self.compute_dtype = torch.bfloat16
        self.tensor_shapes = {n: tuple(w.shape[1:]) for n, w in weights.items()}
        experts = weights["gate_up_proj"].shape[0]
        self.layout = ExpertLayout(num_layers=1, experts_per_layer=experts, top_k=top_k,
                                   tensor_names=tuple(weights))

    def dequantize_resident(self, keys, tensor_name, slabs):
        ids = [e for _, e in keys]
        weights = self._weights[tensor_name]
        if ids == list(range(weights.shape[0])):
            return weights  # the whole layer, as a decoder hands it over: no second copy
        return weights[ids].contiguous()


class _CheckResidency:
    def ensure(self, keys) -> None:
        pass

    def resident_qbytes(self, key) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8)


class _CheckBlock:
    """A one-layer block of synthetic experts, as both computes read one."""

    def __init__(self, store, adapter, act) -> None:
        self.layer_idx = 0
        self.num_experts = store.layout.experts_per_layer
        self.store, self.residency = store, _CheckResidency()
        self.adapter, self.act_fn = adapter, act
        self.act_takes_up = True
        self.swiglu_limit = None
        self.expert_batch = 0
        self.expert_grouping = "pow2"
        self.remat_keyed = False
        self.remat_key = None
        self.visit_witness = None
        self._remat_hit = None


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item()


def _rows(a: torch.Tensor, b: torch.Tensor):
    """(each row's difference norm, each row's reference norm, the reference's root-mean-square
    row norm): rows along the first dimension (a token's row of the output and its grads, an
    expert's slice of an adapter grad)."""
    a2 = a.float().reshape(a.shape[0], -1)
    b2 = b.float().reshape(b.shape[0], -1)
    rms = (b2.norm() / max(b2.shape[0], 1) ** 0.5).clamp_min(1e-30)
    return (a2 - b2).norm(dim=1), b2.norm(dim=1), rms


def _row_max(a: torch.Tensor, b: torch.Tensor, floor: float = ROW_FLOOR) -> float:
    """The largest row error of ``a`` against ``b``: each row's difference norm over the larger
    of its own reference norm and ``floor`` times the root-mean-square row norm (judged)."""
    diff, own, rms = _rows(a, b)
    return (diff / torch.maximum(own, floor * rms)).max().item()


def _row_max_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    """The largest row difference norm over the root-mean-square row norm (recorded only)."""
    diff, _, rms = _rows(a, b)
    return (diff.max() / rms).item()


def _measure(got: Sequence[torch.Tensor], want: Sequence[torch.Tensor],
             floors: dict | None = None) -> dict:
    """``{"rel": {name: whole-tensor error}, "row_max": {name: largest row error},
    "row_max_rms": {name: the same over the root-mean-square row norm}}``: one ``_rows`` pass a
    tensor gives all three, read back to the host once a call."""
    values = []
    for n, a, b in zip(_NAMES, got, want, strict=True):
        diff, own, rms = _rows(a, b)
        floor = (floors or {}).get(n, ROW_FLOOR)
        rel = diff.norm() / own.norm().clamp_min(1e-30)
        values.append(torch.stack([rel, (diff / torch.maximum(own, floor * rms)).max(),
                                   diff.max() / rms]))
    rows = torch.stack(values).tolist()
    return {kind: {n: r[j] for n, r in zip(_NAMES, rows)}
            for j, kind in enumerate(("rel", "row_max", "row_max_rms"))}


def _judge(measured: dict) -> str | None:
    """None where every case is within its bounds, else the first that is not, in words."""
    for case, m in measured.items():
        tol = FP64_TOL if case.endswith("fp64") else REFERENCE_TOL
        for kind, bound in (("rel", tol), ("row_max", ROW_TOL)):
            for n, v in m.get(kind, {}).items():
                if not v <= bound:
                    what = "relative error" if kind == "rel" else "largest row error"
                    return f"{CHECK_DIFFERS}: {case} {n} {what} {v:.3g} > {bound}"
    return None


def check_cases(key: tuple) -> list[tuple]:
    """The check's calls, ``(name, experts, tokens, routing, dropout, against)``: the block's own
    expert count routed unevenly, a layer where one expert takes every token and several take
    none, both against the reference compute with no dropout -- the kernels a no-dropout run and
    any evaluation (which never drops) launch -- and, where the run drops, a call with dropout
    against fp64 math with its masks (the dropout kernels)."""
    top_k, experts = key[3], key[9]
    cases = [("layer", experts, CHECK_LAYER_TOKENS, "uneven", 0.0, "reference"),
             ("one_expert", top_k + CHECK_EXTRA_EXPERTS, CHECK_TOKENS, "one", 0.0, "reference")]
    if key[6]:
        cases.append(("dropout_fp64", top_k + CHECK_EXTRA_EXPERTS, CHECK_TOKENS, "even", 0.25,
                      "fp64"))
    return cases


_NAMES = ("out", "dx", "dw", "dA_gate_up", "dB_gate_up", "dA_down", "dB_down")


def _autograd(function, block, x, idx, w, gy) -> list[torch.Tensor]:
    for q in block.adapter.parameters():
        q.grad = None
    xi = x.clone().requires_grad_(True)
    wi = w.clone().requires_grad_(True)
    out = function.apply(xi, idx, wi, block)
    out.backward(gy)
    return [out.detach(), xi.grad, wi.grad, *(q.grad.clone() for q in block.adapter.parameters())]


def _case(key: tuple, dropout: float, gen: torch.Generator, experts: int | None = None,
          tokens: int = CHECK_TOKENS, routing: str = "even"):
    """A synthetic layer and call (the check's, and the tests'): weights whose gate and up
    outputs reach past both caps, a trained adapter (B nonzero), ``tokens`` tokens routed to
    ``top_k`` experts each, the routing weights and an output grad. Drawn in bf16 (no fp32 copy
    of the weights). ``experts``: by default ``top_k + CHECK_EXTRA_EXPERTS``. ``routing``:
    "even", top-k of uniform scores over the first ``experts - 1`` (some experts take several
    row tiles, the last none); "uneven", top-k of a per-expert bias (normal, sd 1.5) plus Gumbel
    noise over the first ``experts - 1`` (row counts spread over several powers of two, as real
    routing's do; the last expert none); "one", expert 0 in every token, the rest drawn from
    experts 1 to ``top_k`` (the experts after those take none)."""
    from poros.moe.adapters import ExpertLoraAdapter

    device, h, i, top_k, rank, scaling = torch.device(key[0]), *key[1:6]
    experts = experts or top_k + CHECK_EXTRA_EXPERTS
    bf = torch.bfloat16

    def randn(*shape, scale=1.0, dtype=torch.float32):
        return torch.randn(*shape, generator=gen, device=device, dtype=dtype) * scale

    gate_up = torch.empty(experts, 2 * i, h, dtype=bf, device=device)
    gate_up[:, :i] = randn(experts, i, h, scale=0.08, dtype=bf)
    gate_up[:, i:] = randn(experts, i, h, scale=0.3, dtype=bf)
    weights = {"gate_up_proj": gate_up, "down_proj": randn(experts, h, i, scale=0.02, dtype=bf)}
    adapter = ExpertLoraAdapter(experts, h, i, rank=rank, alpha=1, dropout=dropout,
                                device=device)
    adapter.scaling = float(scaling)  # the block's own, as its key holds it
    with torch.no_grad():
        for q in adapter.parameters():
            q.copy_(randn(*q.shape, scale=0.02).to(q.dtype))
    x = randn(tokens, h).to(bf)
    idx = _routes(routing, tokens, experts, top_k, gen, device)
    w = torch.rand(tokens, top_k, generator=gen, device=device) + 0.1
    w = w / w.sum(-1, keepdim=True)
    gy = randn(tokens, h, scale=0.01).to(bf)
    return _CheckStore(weights, top_k), adapter, x, idx, w, gy


def _routes(routing: str, tokens: int, experts: int, top_k: int, gen: torch.Generator,
            device: torch.device) -> torch.Tensor:
    """[tokens, top_k] expert ids, distinct per token (``_case``'s ``routing``)."""
    if routing == "even":
        scores = torch.rand(tokens, experts - 1, generator=gen, device=device)
        return scores.topk(top_k, dim=-1).indices
    if routing == "uneven":
        bias = torch.randn(experts - 1, generator=gen, device=device) * 1.5
        u = torch.rand(tokens, experts - 1, generator=gen, device=device).clamp_min(1e-9)
        return (bias - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices
    if routing == "one":
        scores = torch.rand(tokens, top_k, generator=gen, device=device)
        rest = scores.topk(top_k - 1, dim=-1).indices + 1  # experts 1 .. top_k
        first = torch.zeros(tokens, 1, dtype=rest.dtype, device=device)  # top-1: this alone
        return torch.cat([first, rest], dim=1)
    raise ValueError(f"unknown routing {routing!r}")


def _fp64(block, x, idx, w, gy, masks=None, plan=None, p: float = 0.0) -> list[torch.Tensor]:
    """The experts' math in fp64 over the same decoded weights, with the dropout masks the fused
    call drew (sorted-row order, ``plan.dest`` their unsorted places; ``masks`` None: no
    dropout): per routed (token, slot)
    ``gate_up = x Wgu^T + s B(A(dropout(x)))``, ``h = softcapped SwiGLU``, ``y = h Wd^T +
    s B(A(dropout(h)))``, summed with the routing weights. The output and every grad."""
    ad = block.adapter
    s = float(ad.scaling)
    cg, cu = _caps(block)
    params = [q.detach().double().clone().requires_grad_(True) for q in ad.parameters()]
    x64 = x.double().clone().requires_grad_(True)
    w64 = w.double().clone().requires_grad_(True)
    if masks is None:
        rows, h, i = idx.numel(), x.shape[1], block.store.tensor_shapes["down_proj"][1]
        keep_x = torch.ones(rows, h, dtype=torch.bool, device=x.device)
        keep_h = torch.ones(rows, i, dtype=torch.bool, device=x.device)
    else:
        keep_x = torch.empty_like(masks.x)
        keep_h = torch.empty_like(masks.h)
        keep_x[plan.dest.long()], keep_h[plan.dest.long()] = masks.x, masks.h
    out = torch.zeros_like(x64)
    for e in range(block.num_experts):
        tok, slot = torch.where(idx == e)
        if not tok.numel():
            continue
        row = tok * idx.shape[1] + slot
        wgu = block.store._weights["gate_up_proj"][e].double()
        wd = block.store._weights["down_proj"][e].double()
        xe = x64[tok]
        xa = xe * keep_x[row].double() / (1.0 - p)
        g, u = (xe @ wgu.T + s * ((xa @ params[0][e].T) @ params[1][e].T)).chunk(2, dim=-1)
        hh = torch.tanh(g / cg) * cg * torch.sigmoid(g) * (torch.tanh(u / cu) * cu)
        ha = hh * keep_h[row].double() / (1.0 - p)
        y = hh @ wd.T + s * ((ha @ params[2][e].T) @ params[3][e].T)
        out = out.index_add(0, tok, y * w64[tok, slot, None])
    out.backward(gy.double())
    return [out.detach(), x64.grad, w64.grad, *(q.grad for q in params)]


def _probe(key: tuple, act) -> dict:
    from poros.moe.modules import _ManagedExpertFunction, _rng_state

    device = torch.device(key[0])
    cuda = [device.index if device.index is not None else torch.cuda.current_device()]
    measured: dict = {}
    bounds = {"rel": REFERENCE_TOL, "rel_fp64": FP64_TOL, "row_max": ROW_TOL,
              "row_floor": ROW_FLOOR, "row_floors": row_floors(key[3])}
    # under grad whatever the caller's mode: the calls run their backward
    with torch.random.fork_rng(devices=cuda), torch.cuda.device(device), torch.enable_grad():
        gen = torch.Generator(device=device).manual_seed(0)
        for name, experts, tokens, routing, p, against in check_cases(key):
            store, adapter, x, idx, w, gy = _case(key, p, gen, experts=experts, tokens=tokens,
                                                  routing=routing)
            block = _CheckBlock(store, adapter, act)
            if against == "reference":
                want = _autograd(_ManagedExpertFunction, block, x, idx, w, gy)
                got = _autograd(InklingFusedFunction, block, x, idx, w, gy)
                again = _autograd(InklingFusedFunction, block, x, idx, w, gy)
            else:
                adapter.train()
                runs = []
                for _ in range(2):
                    # the same masks twice: this card's generator and the CPU's only (a
                    # torch.manual_seed would reseed every card, which the fork does not restore)
                    torch.random.default_generator.manual_seed(1)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(1)
                    plan = build_plan(idx, w, block.num_experts)
                    state = _rng_state(device)
                    out, masks, _ = experts_forward(x, plan, block)
                    dx, dw, grads, _ = experts_backward(x, w, gy, plan, block, [state])
                    runs.append([out, dx, dw, *grads])
                got, again = runs
                want = _fp64(block, x, idx, w, gy, masks, plan, p)
            measured[name] = _measure(got, want, row_floors(key[3]))
            del store, adapter, block, want
            if not all(torch.equal(a, b) for a, b in zip(got, again)):
                return {"path": "reference", "why": f"{CHECK_REPEAT} ({name})",
                        "measured": measured, "bounds": bounds}
            del got, again
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()  # the check's layer (up to a whole layer of weights) is not kept
    why = _judge(measured)
    return {"path": "fused" if why is None else "reference", "why": why, "measured": measured,
            "bounds": bounds}
