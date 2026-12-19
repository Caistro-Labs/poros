"""Qwen4 MoE's fused expert compute (CUDA): ``poros.moe.inkling2.fused``'s layout with the SiLU
SwiGLU, the routing plan built on the device by segment, and two weight sources
(``poros.moe.qwen4.fused_kernels``): the resident Block-128x128 FP8 slabs, decoded inside the GEMMs,
or the NF4 slabs, decoded to bf16 once per layer.

Block-major batching (``Qwen4ForwardVisit``, ``batch_backward``) runs a visit's micro-batches
through one expert forward and one expert backward per layer, around the shared expert and the
4-stream Hyper-Connection injection; each micro-batch gets the bits of its own call.
"""

from __future__ import annotations

import logging
import os
import time
import traceback
import types
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Optional

import torch
from torch.autograd.function import once_differentiable

from poros.moe.batching import _cat, _states
from poros.moe.fused import (
    Masks,
    _combine,
    _lora_rows,
    _prefetch,
    _rank_pad,
    _shapes,
    accumulate_adapter_grads,
    dropout_p,
)
from poros.moe.inkling2.fused import _aligned, _ensure, _keys
from poros.moe.inkling2.fused import _weights as _weights_bf16
from poros.moe.modules import RematEntry, _rng_state

logger = logging.getLogger(__name__)

__all__ = [
    "Plan",
    "Qwen4ForwardVisit",
    "Qwen4FusedFunction",
    "batch_backward",
    "batch_end_backward",
    "batch_forward",
    "block_reason",
    "build_plan",
    "check",
    "experts_backward",
    "experts_forward",
    "is_qwen4_block",
]

DQ_ENV = "POROS_QWEN4_FUSED_DQ"

REFERENCE_TOL = 2e-2


def is_qwen4_block(block) -> bool:
    """True if ``block`` is a Qwen4 ``ManagedMoeBlock`` eligible for Qwen4 fused DQ kernels."""
    return bool(getattr(block, "qwen4_fused", False))


def _codec_info(block):
    """``(codec_id, gu_start, d_start)`` or None: 1, the FP8 slabs decoded inside the GEMMs; 2,
    the NF4 slabs decoded inside the GEMMs (``NF4_ENV``; where this card gives codec 0's bits,
    ``_nf4_in_gemm``); 0, the NF4 slabs decoded to bf16 first (``EXPERT_DQ_CACHE``)."""
    from poros.moe.qwen4.released import ReleasedExpertStore
    from poros.moe.store import MoeExpertStore

    store = getattr(block, "store", None)
    if store is None:
        return None
    two_i, h = (int(d) for d in store.tensor_shapes["gate_up_proj"])
    ni = two_i // 2
    if isinstance(store, ReleasedExpertStore):
        # Triton's FP8 (e4m3) GEMM needs sm_89+: on Ampere the generic path decodes the slabs
        if (store.formats[block.layer_idx] != "fp8_block128" or not torch.cuda.is_available()
                or torch.cuda.get_device_capability() < (8, 9)):
            return None
        if h % 128 != 0 or ni % 128 != 0:
            return None
        offsets = store._layer_offsets[block.layer_idx]
        return (1, offsets["gate_up_proj"][0], offsets["down_proj"][0])
    if type(store) is MoeExpertStore:
        if h % 64 != 0 or ni % 64 != 0:
            return None
        codec = getattr(block, "nf4_codec", None)  # the probe's blocks say which they test
        if codec is None:
            codec = 2 if _nf4_in_gemm() else 0
        if codec == 0:
            return (0, 0, 0)
        offsets = store._tensor_offsets
        return (2, int(offsets["gate_up_proj"][0]), int(offsets["down_proj"][0]))
    return None


NF4_ENV = "POROS_QWEN4_NF4_IN_GEMM"
_NF4_IN_GEMM: dict = {}


def _nf4_in_gemm() -> bool:
    """Whether NF4 experts decode inside the GEMMs (codec 2) here: not switched off
    (``POROS_QWEN4_NF4_IN_GEMM=0``), and on this card codec 2 gives codec 0's outputs and
    gradients bit for bit (``_nf4_probe``, once a process and device). Otherwise codec 0: the
    same bits, from a decoded copy of the layer."""
    if os.environ.get(NF4_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if not torch.cuda.is_available():
        return False
    device = torch.device("cuda", torch.cuda.current_device())
    ok = _NF4_IN_GEMM.get(device)
    if ok is None:
        try:
            ok = _nf4_probe(device)
        except Exception as exc:  # noqa: BLE001 -- any failure: decode first, as before
            logger.warning("Qwen4 NF4-in-GEMM probe raised %s: %s; experts decode first",
                           type(exc).__name__, exc)
            ok = False
        if not ok:
            logger.warning("Qwen4 NF4 experts decode first on %s: decoding inside the GEMMs did "
                           "not give the same bits", device)
        _NF4_IN_GEMM[device] = ok
    return ok


def _nf4_probe(device: torch.device) -> bool:
    """A small NF4 layer's forward and backward (H 256, I 128, 8 experts, rank 16), with the
    experts decoded first (codec 0) and inside the GEMMs (codec 2): every output equal, bit for
    bit. The expert decode cache is off meanwhile (the probe's layer is not the run's)."""
    from poros.moe.adapters import ExpertLoraAdapter
    from poros.moe.contracts import ExpertLayout
    from poros.moe.residency import ExpertBlockManager
    from poros.moe.store import EXPERT_DQ_CACHE, ExpertSlabArena

    h, ni, experts, top_k, tokens = 256, 128, 8, 2, 100
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    was = EXPERT_DQ_CACHE.enabled
    EXPERT_DQ_CACHE.enabled = False
    try:
        with torch.random.fork_rng(devices=[dev_idx]), torch.no_grad():
            g = torch.Generator(device="cpu").manual_seed(2026)
            layout = ExpertLayout(num_layers=1, experts_per_layer=experts, top_k=top_k,
                                  tensor_names=("gate_up_proj", "down_proj"))
            shapes = {"gate_up_proj": (2 * ni, h), "down_proj": (h, ni)}
            arena = ExpertSlabArena(layout, shapes)
            for e in range(experts):
                for name, sh in shapes.items():
                    arena.write((0, e), name, (torch.randn(sh, generator=g) * 0.04).bfloat16())
            store = arena.build(torch.bfloat16)
            residency = ExpertBlockManager(
                store, streamed=False, capacity_bytes=store.slice_nbytes((0, 0)) * experts,
                look_ahead=0, device=device)
            adapter = ExpertLoraAdapter(experts, h, ni, rank=16, alpha=32, dtype=torch.bfloat16,
                                        device=device)
            for p in (adapter.lora_B_gate_up, adapter.lora_B_down):
                p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(device, torch.bfloat16))
            x = (torch.randn(tokens, h, generator=g) * 0.3).to(device, torch.bfloat16)
            probs = torch.softmax(torch.randn(tokens, experts, generator=g), dim=-1)
            top_w, top_i = torch.topk(probs, top_k, dim=-1)
            top_w = (top_w / top_w.sum(-1, keepdim=True)).to(device, torch.bfloat16)
            top_i = top_i.to(device)
            gy = (torch.randn(tokens, h, generator=g) * 0.2).to(device, torch.bfloat16)
            outs = []
            for codec in (0, 2):
                blk = types.SimpleNamespace(
                    layer_idx=0, num_experts=experts, store=store, residency=residency,
                    adapter=adapter, nf4_codec=codec, swiglu_limit=None, act_takes_up=False)
                plan = build_plan(top_i, top_w, experts)
                y, _ = experts_forward(x, plan, blk)
                dx, dw, grads = experts_backward(x, top_w, gy, plan, blk)
                outs.append([y, dx, dw, *grads[0]])
    finally:
        EXPERT_DQ_CACHE.enabled = was
    return all(torch.equal(a, b) for a, b in zip(*outs, strict=True))


def _static_reason(block) -> str | None:
    if os.environ.get(DQ_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return f"{DQ_ENV}=0"
    if not is_qwen4_block(block):
        return "not a Qwen4 MoE block"
    if getattr(block, "swiglu_limit", None) is not None:
        return "clamped SwiGLU is not handled by Qwen4 DQ kernels"
    if getattr(block.store, "compute_dtype", None) != torch.bfloat16:
        return "the expert store does not decode to bf16"
    if getattr(block, "expert_group", None) is not None:
        return "the block brings its own group compute"
    if _codec_info(block) is None:
        return "expert store format or shape is unsupported by Qwen4 DQ kernels"
    ad = block.adapter
    if ad is not None:
        if ad.lora_A_gate_up.dtype != torch.bfloat16:
            return "the expert adapter is not bf16"
        if _rank_pad(int(ad.rank)) > 128:
            return f"padded LoRA rank {_rank_pad(int(ad.rank))} > 128"
    return None


def block_reason(block) -> str | None:
    """None if Qwen4 fused DQ kernels run this block, else why not."""
    why = _static_reason(block)
    if why is not None:
        return why
    gate = getattr(block, "gate", None)
    device = gate.weight.device if gate is not None else None
    if device is None or device.type != "cuda":
        return None
    verdict = check(block)
    return None if verdict["path"] == "fused" else verdict["why"]


# -- the plan, built on the device ---------------------------------------------------------------


@dataclass
class Plan:
    """One call's routing as the kernels read it (``build_plan``): nothing read back to the host."""

    tokens: int
    top_k: int
    rows: int
    max_tiles: int
    num_experts: int
    segments: int
    row_tok: torch.Tensor  # [rows] int32
    dest: torch.Tensor  # [rows] int32
    w_sorted: torch.Tensor  # [rows] fp32
    t_r0: torch.Tensor  # [max_tiles] int32
    t_r1: torch.Tensor  # [max_tiles] int32
    t_e: torch.Tensor  # [max_tiles] int32
    g_r0: torch.Tensor  # [num_experts * segments] int32
    g_r1: torch.Tensor  # [num_experts * segments] int32
    row_seg: Optional[torch.Tensor] = None

    @property
    def t_w(self) -> torch.Tensor:  # every expert is resident: a tile's weights are its expert's
        return self.t_e


def _segment_of_rows(
    segments: Sequence[int], top_k: int, rows: int, device: torch.device
) -> torch.Tensor:
    seg = torch.empty(rows, dtype=torch.int32, device=device)
    start = 0
    for s, n in enumerate(segments):
        seg[start : start + n * top_k] = s
        start += n * top_k
    return seg


def build_plan(
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    num_experts: int,
    segments: Sequence[int] | None = None,
) -> Plan:
    """The plan of a call routed by ``top_k_index`` (``segments``: its micro-batches' tokens): a
    stable sort and one kernel (``fused_kernels._plan_segmented``), no host sync."""
    from poros.moe import kernels as K
    from poros.moe.qwen4 import fused_kernels as FK

    tokens, top_k = (int(d) for d in top_k_index.shape)
    rows = tokens * top_k
    nseg = len(segments) if segments else 1
    if segments is not None and sum(segments) != tokens:
        raise ValueError(f"segments {list(segments)} do not sum to {tokens}")
    if rows >= 2**31:
        raise ValueError(f"{rows} routed rows exceeds int32")

    dev = top_k_index.device
    flat = top_k_index.reshape(-1).to(torch.int32).contiguous()
    with torch.no_grad():
        row_seg = None
        if nseg > 1:
            seg_of_row = _segment_of_rows(segments, top_k, rows, dev)
            sort_key = (flat * nseg + seg_of_row).contiguous()
            order = sort_key.argsort(stable=True)
            row_seg = seg_of_row[order]
        else:
            sort_key = flat
            order = sort_key.argsort(stable=True)

    max_tiles = K.cdiv(rows, K.GEMM_BM) + num_experts
    total_groups = num_experts * nseg
    sizes = [_aligned(rows)] * 2 + [_aligned(max_tiles)] * 3 + [_aligned(total_groups)] * 2
    ints = torch.empty(sum(sizes), dtype=torch.int32, device=dev)
    row_tok, dest, t_r0, t_r1, t_e, g_r0, g_r1 = ints.split(sizes)
    w_sorted = torch.empty(rows, dtype=torch.float32, device=dev)
    K.launch(FK._plan_segmented, (1 + K.cdiv(rows, FK.PLAN_ROWS),),
             sort_key, order, top_k_weights.detach().reshape(-1).contiguous(), row_tok, dest,
             w_sorted, t_r0, t_r1, t_e, g_r0, g_r1, rows, num_experts, max_tiles, top_k,
             NSEG=nseg, BM=K.GEMM_BM, BR=FK.PLAN_ROWS, BE=FK.PLAN_EXPERTS, BF=FK.PLAN_FILL,
             num_warps=4, enable_fp_fusion=False)
    return Plan(tokens=tokens, top_k=top_k, rows=rows, max_tiles=max_tiles,
                num_experts=num_experts, segments=nseg, row_tok=row_tok[:rows], dest=dest[:rows],
                w_sorted=w_sorted, t_r0=t_r0[:max_tiles], t_r1=t_r1[:max_tiles],
                t_e=t_e[:max_tiles], g_r0=g_r0[:total_groups], g_r1=g_r1[:total_groups],
                row_seg=row_seg)


# -- helpers -------------------------------------------------------------------------------------


def _resident(block) -> tuple[int, int, int, torch.Tensor | None]:
    """Every expert of the layer resident (``poros.moe.inkling2.fused._ensure``):
    ``(codec_id, gu_start, d_start, slab pointers)``, the pointers [E] int64 for in-GEMM decode
    (FP8 codec 1, NF4 codec 2), None for decoded bf16 weights (codec 0)."""
    codec_id, gu_start, d_start = _codec_info(block)
    _ensure(block)
    if codec_id == 0:
        return codec_id, gu_start, d_start, None
    keys = _keys(block)
    many = getattr(block.residency, "resident_slabs", None)
    slabs = (many(keys) if many is not None
             else [block.residency.resident_qbytes(k) for k in keys])
    return codec_id, gu_start, d_start, _pointers(block, slabs)


# the last pointer table made per (layer, device): (its pointers, the device tensor)
_POINTERS: dict = {}


def _pointers(block, slabs: list[torch.Tensor]) -> torch.Tensor:
    """``slab_pointers(slabs)``, the device table of the layer's slab addresses, made again only
    when an address changed: the table holds addresses alone, and the kernels only read it, so a
    table of the same addresses is the same table (a layer whose slabs stayed resident, or came
    back to the same memory)."""
    from poros.moe.kernels import slab_pointers

    ptrs = tuple(s.data_ptr() for s in slabs)
    key = (block.layer_idx, slabs[0].device)
    cached = _POINTERS.get(key)
    if cached is not None and cached[0] == ptrs:
        return cached[1]
    table = slab_pointers(slabs)
    _POINTERS[key] = (ptrs, table)
    return table


def _dq_tiles(rp: int, codec_id: int) -> tuple[int, int, int]:
    """Column tile sizes ``(bn, wbn, w_warps)``: ``poros.moe.kernels.tiles`` for NF4 (codec 0
    and codec 2)."""
    from poros.moe import kernels as K

    if codec_id in (0, 2):
        return tuple(K.tiles(rp))
    bn = 32 if rp >= 128 else K.GEMM_BN
    return bn, bn, K.GEMM_WARPS


_GROUP_OFFSETS: dict = {}


def _group_offsets(
    device: torch.device, experts: int, nseg: int, seg_stride: int, e_stride: int
) -> torch.Tensor:
    """``[experts * nseg]`` int64 on ``device``: group ``e * nseg + s`` -> ``out[s, e]`` offset."""
    key = (str(device), experts, nseg, seg_stride, e_stride)
    t = _GROUP_OFFSETS.get(key)
    if t is None:
        g = torch.arange(experts * nseg, dtype=torch.int64)
        e = g // nseg
        s = g % nseg
        t = _GROUP_OFFSETS[key] = (s * seg_stride + e * e_stride).to(device)
    return t


def _wgrad(out: torch.Tensor, x: torch.Tensor, plan: Plan, y: torch.Tensor, n: int, r: int,
           s: float, transposed: bool, gather: bool, scale: bool,
           keep: torch.Tensor | None = None, pscale: float = 1.0) -> None:
    """One adapter weight grad of every (expert, segment) group into ``out`` [segments, experts,
    ...] (``poros.moe.kernels._wgrad``; a group without rows gets s * 0)."""
    from poros.moe import kernels as K

    nseg, experts = out.shape[0], out.shape[1]
    o_sn, o_sj = (1, n) if transposed else (r, 1)
    g_off = _group_offsets(out.device, experts, nseg, out.stride(0), out.stride(1))
    K.launch(K._wgrad, (experts * nseg, K.cdiv(n, K.WG_BN)),
             x, plan.row_tok, plan.w_sorted, y, out, keep if keep is not None else x, pscale,
             plan.g_r0, plan.g_r1, g_off, n, r, s, o_sn, o_sj, RP=y.shape[1], BM=K.WG_BM,
             BN=K.WG_BN, GATHER=gather, SCALE=scale, DROP=keep is not None, enable_fp_fusion=True,
             num_warps=4)


# -- forward & backward --------------------------------------------------------------------------


def experts_forward(
    hidden: torch.Tensor,
    plan: Plan,
    block,
    states: Sequence | None = None,
) -> tuple[torch.Tensor, Masks | None]:
    """The routed experts' output [tokens, H] and the dropout masks (or None); ``states``: each
    segment's starting random state (``poros.moe.fused.Masks``)."""
    from poros.moe import kernels as K
    from poros.moe.qwen4 import fused_kernels as FK

    codec_id, gu_start, d_start, slab_ptrs = _resident(block)
    x = hidden.contiguous()
    two_i, h = _shapes(block)
    ni = two_i // 2
    ad = block.adapter
    lora = ad is not None
    r = int(ad.rank) if lora else 16
    rp = _rank_pad(r)
    s = float(ad.scaling) if lora else 0.0
    p = dropout_p(block)
    masks = Masks(plan, p, h, ni, x.device, states) if p else None
    kx, kh, ps = (masks.x, masks.h, masks.scale) if masks else (None, None, 1.0)
    dummy = x

    if codec_id == 2:
        from poros.moe import quant as Q

        code8, code4 = K._tables(x.device)
        gu_p, gu_b, gu_m = Q._section_sizes(two_i * h)
        gu_pa = Q._align4(gu_p)
        gu_a2 = gu_pa + Q._align4(gu_b)
        gu_off = gu_a2 + 4 * gu_m
        d_p, d_b, d_m = Q._section_sizes(h * ni)
        d_pa = Q._align4(d_p)
        d_a2 = d_pa + Q._align4(d_b)
        d_off = d_a2 + 4 * d_m
    else:
        code8 = code4 = dummy
        gu_pa = gu_a2 = gu_off = d_pa = d_a2 = d_off = 0

    a1 = (_lora_rows(x, plan, ad.lora_A_gate_up, h, r, (r * h, h, 1), rp, True, kx, ps)
          if lora else dummy)
    bn, wbn, w_warps = _dq_tiles(rp, codec_id)
    hb = torch.empty(plan.rows, ni, dtype=x.dtype, device=x.device)
    wgu = slab_ptrs if codec_id != 0 else _weights_bf16(block, "gate_up_proj")
    K.launch(FK._gate_up_fwd_q4, (plan.max_tiles, K.cdiv(ni, bn)),
             x, plan.row_tok, wgu, a1, ad.lora_B_gate_up if lora else dummy, hb, plan.t_r0,
             plan.t_r1, plan.t_e, plan.rows, h, ni, r, s, gu_start, gu_pa, gu_a2, gu_off, code8,
             code4, RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=codec_id, LORA=lora,
             enable_fp_fusion=(codec_id != 1), num_warps=K.GEMM_WARPS, num_stages=K.GEMM_STAGES)
    del wgu
    a2 = (_lora_rows(hb, plan, ad.lora_A_down, ni, r, (r * ni, ni, 1), rp, False, kh, ps)
          if lora else dummy)
    buf = torch.empty(plan.rows, h, dtype=torch.float32, device=x.device)
    wd = slab_ptrs if codec_id != 0 else _weights_bf16(block, "down_proj")
    K.launch(FK._down_fwd_q4, (plan.max_tiles, K.cdiv(h, wbn)),
             hb, wd, a2, ad.lora_B_down if lora else dummy, plan.w_sorted, plan.dest, buf,
             plan.t_r0, plan.t_r1, plan.t_e, plan.rows, h, ni, r, s, d_start, d_pa, d_a2, d_off,
             code8, code4, RP=rp, BM=K.GEMM_BM, BN=wbn, BK=K.GEMM_BK, CODEC=codec_id, LORA=lora,
             enable_fp_fusion=(codec_id != 1), num_warps=w_warps, num_stages=K.GEMM_STAGES)
    del wd
    out = _combine(buf, plan, h, hidden.dtype)
    _prefetch(block, +1)
    return out, masks


def experts_backward(
    hidden: torch.Tensor,
    top_k_weights: torch.Tensor,
    grad_out: torch.Tensor,
    plan: Plan,
    block,
    states: Sequence | None = None,
):
    """``(dx, dw, per_segment_adapter_grads)``: the input grad [tokens, H], the routing-weight
    grad [tokens, top_k] and per segment ``(dA_gate_up, dB_gate_up, dA_down, dB_down)`` (an empty
    list without an adapter)."""
    from poros.moe import kernels as K
    from poros.moe.qwen4 import fused_kernels as FK

    codec_id, gu_start, d_start, slab_ptrs = _resident(block)
    x = hidden.contiguous()
    gy = grad_out.contiguous().to(x.dtype)
    two_i, h = _shapes(block)
    ni = two_i // 2
    ad = block.adapter
    lora = ad is not None
    r = int(ad.rank) if lora else 16
    rp = _rank_pad(r)
    s = float(ad.scaling) if lora else 0.0
    p = dropout_p(block)
    masks = Masks(plan, p, h, ni, x.device, states) if p else None
    kx, kh, ps = (masks.x, masks.h, masks.scale) if masks else (None, None, 1.0)
    dummy = x

    if codec_id == 2:
        from poros.moe import quant as Q

        code8, code4 = K._tables(x.device)
        gu_p, gu_b, gu_m = Q._section_sizes(two_i * h)
        gu_pa = Q._align4(gu_p)
        gu_a2 = gu_pa + Q._align4(gu_b)
        gu_off = gu_a2 + 4 * gu_m
        d_p, d_b, d_m = Q._section_sizes(h * ni)
        d_pa = Q._align4(d_p)
        d_a2 = d_pa + Q._align4(d_b)
        d_off = d_a2 + 4 * d_m
    else:
        code8 = code4 = dummy
        gu_pa = gu_a2 = gu_off = d_pa = d_a2 = d_off = 0

    if lora:
        a1 = _lora_rows(x, plan, ad.lora_A_gate_up, h, r, (r * h, h, 1), rp, True, kx, ps)
        c2 = _lora_rows(gy, plan, ad.lora_B_down, h, r, (h * r, 1, r), rp, True)
    else:
        a1 = c2 = dummy

    bn, wbn, w_warps = _dq_tiles(rp, codec_id)
    n_parts = K.cdiv(ni, bn)
    hb = torch.empty(plan.rows, ni, dtype=x.dtype, device=x.device)
    dgu = torch.empty(plan.rows, two_i, dtype=x.dtype, device=x.device)
    dw_part = torch.empty(n_parts, plan.rows, dtype=torch.float32, device=x.device)
    buf = torch.empty(plan.rows, h, dtype=torch.float32, device=x.device)

    wgu = slab_ptrs if codec_id != 0 else _weights_bf16(block, "gate_up_proj")
    wd = dummy if codec_id != 0 else _weights_bf16(block, "down_proj")
    K.launch(FK._mid_bwd_q4, (plan.max_tiles, n_parts),
             x, gy, plan.row_tok, wgu, wd, a1, c2, ad.lora_B_gate_up if lora else dummy,
             ad.lora_A_down if lora else dummy, plan.w_sorted, hb, dgu, dw_part,
             kh if kh is not None else dummy, ps, plan.t_r0, plan.t_r1, plan.t_e, plan.rows, h,
             ni, r, s, gu_start, d_start, gu_pa, gu_a2, gu_off, d_pa, d_a2, d_off, code8, code4,
             RP=rp, BM=K.GEMM_BM, BN=bn, BK=K.GEMM_BK, CODEC=codec_id, LORA=lora,
             DROP=kh is not None, enable_fp_fusion=(codec_id != 1), num_warps=K.GEMM_WARPS,
             num_stages=K.GEMM_STAGES)
    del wd
    c1 = (_lora_rows(dgu, plan, ad.lora_B_gate_up, two_i, r, (two_i * r, 1, r), rp, False)
          if lora else dummy)
    K.launch(FK._dx_rows_q4, (plan.max_tiles, K.cdiv(h, wbn)),
             dgu, wgu, c1, ad.lora_A_gate_up if lora else dummy, plan.dest, buf,
             kx if kx is not None else dummy, ps, plan.t_r0, plan.t_r1, plan.t_e, plan.rows, h,
             ni, r, s, gu_start, gu_pa, gu_a2, gu_off, code8, code4, RP=rp, BM=K.GEMM_BM, BN=wbn,
             BK=K.GEMM_BK, CODEC=codec_id, LORA=lora, DROP=kx is not None,
             enable_fp_fusion=(codec_id != 1), num_warps=w_warps, num_stages=K.GEMM_STAGES)
    del wgu
    dw = torch.empty(plan.rows, dtype=top_k_weights.dtype, device=x.device)
    K.launch(FK._sum_parts_to, (K.cdiv(plan.rows, 1024),),
             dw_part, plan.dest, dw, plan.rows, P=n_parts, BLOCK=1024, enable_fp_fusion=False,
             num_warps=4)
    dx = _combine(buf, plan, h, hidden.dtype)
    grads: list[tuple[torch.Tensor, ...]] = []
    if lora:
        a2 = _lora_rows(hb, plan, ad.lora_A_down, ni, r, (r * ni, ni, 1), rp, False, kh, ps)
        nseg = plan.segments
        params = (ad.lora_A_gate_up, ad.lora_B_gate_up, ad.lora_A_down, ad.lora_B_down)
        g_agu, g_bgu, g_ad, g_bd = (
            torch.empty((nseg, *q.shape), dtype=q.dtype, device=q.device) for q in params
        )
        _wgrad(g_agu, x, plan, c1, h, r, s, True, True, False, kx, ps)
        _wgrad(g_bgu, dgu, plan, a1, two_i, r, s, False, False, False)
        _wgrad(g_ad, hb, plan, c2, ni, r, s, True, False, True, kh, ps)
        _wgrad(g_bd, gy, plan, a2, h, r, s, False, True, True)
        grads = [(g_agu[k], g_bgu[k], g_ad[k], g_bd[k]) for k in range(nseg)]
    _prefetch(block, -1)
    return dx, dw.view(plan.tokens, plan.top_k), grads


# -- autograd boundary ---------------------------------------------------------------------------


class Qwen4FusedFunction(torch.autograd.Function):
    """Autograd boundary for Qwen4 fused dequant-in-GEMM expert compute."""

    @staticmethod
    def forward(ctx, hidden, top_k_index, top_k_weights, block):
        ctx.block = block
        ctx.save_for_backward(hidden, top_k_index, top_k_weights)
        ctx.rng = _rng_state(hidden.device) if dropout_p(block) else None
        precomputed = block._remat_hit
        ctx.reused = precomputed is not None
        ctx.plan = None
        if precomputed is not None:
            block._remat_hit = None
            return precomputed.clone()
        if hidden.shape[0] == 0:
            return hidden.clone()
        plan = build_plan(top_k_index, top_k_weights, block.num_experts)
        out, _ = experts_forward(hidden, plan, block)
        ctx.plan = plan
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):  # type: ignore[override]
        hidden, top_k_index, top_k_weights = ctx.saved_tensors
        block = ctx.block
        if hidden.shape[0] == 0:
            return torch.zeros_like(hidden), None, torch.zeros_like(top_k_weights), None
        pending = block._pending.popleft() if block._pending else None
        if pending is not None and ctx.reused and pending[1].shape == grad_out.shape:
            checks = block._checks
            if checks is not None:
                checks.append((grad_out == pending[1]).all())
            same = checks is not None or torch.equal(grad_out, pending[1])
            if same:
                _, _, dx, dw, seg_grads = pending
                if seg_grads:
                    accumulate_adapter_grads(block.adapter, seg_grads)
                return dx, None, dw, None
        plan, ctx.plan = ctx.plan, None
        if plan is None:
            plan = build_plan(top_k_index, top_k_weights, block.num_experts)
        states = [ctx.rng] if ctx.rng is not None else None
        dx, dw, grads = experts_backward(hidden, top_k_weights, grad_out, plan, block, states)
        if grads:
            accumulate_adapter_grads(block.adapter, grads[0])
        return dx, None, dw, None


# -- Qwen4 block-major batching (shared_expert + 4-stream HC) ------------------------------------


def _hc_dsub_matching(dout: torch.Tensor, inject_w: torch.Tensor) -> torch.Tensor:
    """Exact ``d_sublayer_out`` matching ``poros.moe.qwen4.modeling._hc_inject_add`` backward."""
    hc_count = inject_w.shape[-1]
    hidden_size = dout.shape[-1] // hc_count
    if dout.is_cuda and os.environ.get("POROS_QWEN4_HC", "fused").strip().lower() == "fused":
        try:
            from poros.moe.qwen4 import hc_kernels

            return hc_kernels.hc_inject_dsub(dout, inject_w)
        except ImportError:
            pass
    return (dout.unflatten(-1, (hc_count, hidden_size)) * inject_w.unsqueeze(-1)).sum(dim=-2)


def _qwen4_batch_block(layer: torch.nn.Module):
    from poros.moe.modules import ManagedMoeBlock

    if os.environ.get("POROS_MOE_BATCH", "1") == "0":
        return None
    block = getattr(layer, "mlp", None)
    if (
        type(block) is not ManagedMoeBlock
        or not is_qwen4_block(block)
        or block.expert_compute != "fused"
        or not block.reuse_remat_output
        or block_reason(block) is not None
        or dropout_p(block)  # the deferred shared expert would draw before the experts' masks
    ):
        return None
    return block


def _run_batched_forward(block, entries: Sequence[RematEntry]) -> list[torch.Tensor]:
    hidden, index, weights, segments = _cat(entries)
    plan = build_plan(index, weights, block.num_experts, segments=segments)
    with torch.no_grad():
        out, masks = experts_forward(hidden, plan, block, _states(block, entries))
    if masks is not None:
        for entry, after in zip(entries, masks.after, strict=True):
            entry.rng_after = after
    return list(out.split(segments))


class Qwen4ForwardVisit:
    """Block-major batched forward visit for ``Qwen4MoeTextDecoderLayer`` (``G >= 2``)."""

    def __init__(self, state, layer: torch.nn.Module, block, micro_batches: int) -> None:
        self.state = state
        self.layer = layer
        self.block = block
        self.layer_class = type(layer)
        self.micro_batches = micro_batches
        self.checking = self.layer_class not in state.checked
        self.entries: list[RematEntry] = []
        self.hc_meta: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, int, int]]
        ] = []
        self.outs: list[torch.Tensor] = []

    @property
    def deferring(self) -> bool:
        return not self.checking and self.micro_batches > 1

    def _make_hook(self, entries_out: list, meta_out: list, outs_list: list, shadow: bool):
        block = self.block

        def _hook(
            mlp_block, mlp_in: torch.Tensor, hyper_input: torch.Tensor, inject_w: torch.Tensor,
            routed: tuple | None = None,
        ):
            # ``routed``: the router's weights and choice and the gated shared expert, computed
            # already (poros.moe.qwen4.layer_graphs)
            bs, seq, h = mlp_in.shape
            x_flat = mlp_in.view(-1, h)
            if routed is None:
                _, routing_weights, selected_experts = mlp_block.gate(x_flat)
            else:
                routing_weights, selected_experts, shared_gated = routed
            rng_state = _rng_state(x_flat.device)
            entry = RematEntry(
                x_flat, selected_experts, routing_weights, None, rng_state, rng_state
            )
            entry.inj = inject_w  # the backward's expert output grad (layer_graphs)
            entries_out.append(entry)
            if not shadow:
                slots = max(1, int(getattr(block, "remat_slots", 1)))
                queue = block._remat_cache if (slots > 1 and block._remat_cache) else []
                queue.append(entry)
                block._remat_cache = queue[-slots:]
            if routed is None:
                shared_gated = None
                if mlp_block.shared_expert is not None:
                    shared = mlp_block.shared_expert(x_flat)
                    gate = torch.sigmoid(mlp_block.shared_expert_gate(x_flat))
                    shared_gated = gate * shared
            meta_out.append((hyper_input, inject_w, shared_gated, (bs, seq, h)))
            placeholder = torch.empty_like(hyper_input)
            outs_list.append(placeholder)
            return placeholder

        return _hook

    def run(self, g: int, fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        if not self.deferring:
            out = fn()
            if self.checking and g == 0:
                self.state.checked[self.layer_class] = self._check(fn, out)
            return out
        self.layer._poros_qwen4_mlp_hook = self._make_hook(
            self.entries, self.hc_meta, self.outs, shadow=False
        )
        try:
            out = fn()
        finally:
            self.layer._poros_qwen4_mlp_hook = None
        return out

    def _check(self, fn: Callable[[], torch.Tensor], out: torch.Tensor) -> bool:
        from poros.moe.qwen4.modeling import _hc_inject_add

        shadow_entries: list[RematEntry] = []
        shadow_meta: list = []
        shadow_outs: list[torch.Tensor] = []
        self.layer._poros_qwen4_mlp_hook = self._make_hook(
            shadow_entries, shadow_meta, shadow_outs, shadow=True
        )
        try:
            deferred = fn()
        finally:
            self.layer._poros_qwen4_mlp_hook = None
        ok = len(shadow_entries) == 1 and deferred.shape == out.shape
        if ok:
            y = _run_batched_forward(self.block, shadow_entries)[0]
            hyper_input, inject_w, shared_gated, shape3 = shadow_meta[0]
            mlp_out = (y + shared_gated) if shared_gated is not None else y
            final = _hc_inject_add(hyper_input, mlp_out.reshape(*shape3), inject_w)
            ok = torch.equal(final, out)
        if not ok:
            logger.warning(
                "block-major MoE (Qwen4): %s deferred path differed from sequential; "
                "running per micro-batch",
                self.layer_class.__name__,
            )
        return ok

    def finish(self) -> None:
        from poros.moe.qwen4.modeling import _hc_inject_add

        if self.deferring and self.entries:
            if len(self.entries) != len(self.outs):
                raise RuntimeError("block-major MoE (Qwen4): deferred call count mismatch")
            ys = _run_batched_forward(self.block, self.entries)
            inject_ws: list[torch.Tensor] = []
            for entry, placeholder, y, meta in zip(
                self.entries, self.outs, ys, self.hc_meta, strict=True
            ):
                hyper_input, inject_w, shared_gated, shape3 = meta
                # Keep entry.out (needed by _HCInjectAddFn.backward for d_inject_w!)
                entry.out = y
                mlp_out = (y + shared_gated) if shared_gated is not None else y
                final = _hc_inject_add(hyper_input, mlp_out.reshape(*shape3), inject_w)
                placeholder.copy_(final)
                inject_ws.append(inject_w)
            self.block._qwen4_inject_w = inject_ws
            # Offload large remat tensors asynchronously via pinned host memory ONLY at long
            # contexts (>= 16K tokens/visit, i.e. S >= 2048 at G=8) where they would exceed 5 GB
            # VRAM; at S <= 1024 keeping them on GPU avoids 640 H2D/D2H transfers per update.
            total_tokens = sum(e.hidden.shape[0] for e in self.entries)
            if total_tokens >= 16384 and self.entries[0].hidden.is_cuda:
                from poros.moe.pinned import try_pin

                for entry in self.entries:
                    h_cpu = try_pin(torch.empty(entry.hidden.shape, dtype=entry.hidden.dtype))
                    h_cpu.copy_(entry.hidden, non_blocking=True)
                    entry.hidden = h_cpu
                    if entry.out is not None:
                        o_cpu = try_pin(torch.empty(entry.out.shape, dtype=entry.out.dtype))
                        o_cpu.copy_(entry.out, non_blocking=True)
                        entry.out = o_cpu
            self.hc_meta.clear()
            self.state.visits["forward"] += 1


def batch_forward(state, layer: torch.nn.Module, micro_batches: int) -> Qwen4ForwardVisit | None:
    block = _qwen4_batch_block(layer)
    if block is None or micro_batches < 1 or block.remat_slots != micro_batches:
        return None
    if state.checked.get(type(layer)) is False:
        return None
    return Qwen4ForwardVisit(state, layer, block, micro_batches)


def batch_backward(state, layer: torch.nn.Module, grads: Sequence[torch.Tensor]) -> None:
    block = _qwen4_batch_block(layer)
    if block is not None and len(grads) == 1:
        # one micro-batch, nothing to batch: its recompute's reuse of the forward's expert output
        # is checked on the device and read once for the update (``verify``, fail closed), as a
        # batched visit's is, instead of three host syncs a layer (torch.equal)
        block._checks = state.checks
        return
    if block is None or len(grads) < 2 or not state.checked.get(type(layer)):
        return
    entries = list(block._remat_cache or [])
    inject_ws = getattr(block, "_qwen4_inject_w", None)
    if (
        not inject_ws
        or len(entries) != len(grads)
        or len(inject_ws) != len(grads)
        or any(e.out is None for e in entries)
    ):
        return
    dev = grads[0].device
    for entry in entries:
        if entry.hidden.device != dev:
            entry.hidden = entry.hidden.to(dev, non_blocking=True)
        if entry.out is not None and entry.out.device != dev:
            entry.out = entry.out.to(dev, non_blocking=True)
    h = block.hidden_size
    gys = [
        _hc_dsub_matching(g, inj).reshape(-1, h) for g, inj in zip(grads, inject_ws, strict=True)
    ]
    if any(gy.shape != e.hidden.shape for gy, e in zip(gys, entries, strict=True)):
        return
    hidden, index, weights, segments = _cat(entries)
    plan = build_plan(index, weights, block.num_experts, segments=segments)
    with torch.no_grad():
        dx, dw, seg_grads = experts_backward(
            hidden, weights, torch.cat(gys), plan, block, _states(block, entries)
        )
    dxs, dws = dx.split(segments), dw.split(segments)
    block._pending = deque(
        (e.hidden, gy, dxs[g], dws[g], seg_grads[g] if seg_grads else ())
        for g, (e, gy) in enumerate(zip(entries, gys, strict=True))
    )
    block._checks = state.checks
    state.visits["backward"] += 1


def batch_end_backward(layer: torch.nn.Module) -> None:
    block = getattr(layer, "mlp", None)
    if block is not None and is_qwen4_block(block):
        block._pending = None
        block._checks = None
        block._qwen4_inject_w = None


# -- card probe ----------------------------------------------------------------------------------

_VERDICTS: dict = {}


def _check_key(block) -> tuple:
    two_i, h = _shapes(block)
    codec_id = _codec_info(block)[0]
    ad = block.adapter
    gate = block.gate
    device = gate.weight.device
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    top_k = int(getattr(gate, "top_k", None) or block.store.layout.top_k)
    r = int(ad.rank) if ad is not None else 0
    s = float(ad.scaling) if ad is not None else 0.0
    drops = bool(
        ad is not None and float(getattr(getattr(ad, "dropout", None), "p", 0.0) or 0.0) > 0
    )
    return (str(device), codec_id, h, two_i // 2, top_k, r, s, drops)


def check(block) -> dict:
    """Verify Qwen4 fused DQ kernels on this card once per process/config."""
    key = _check_key(block)
    verdict = _VERDICTS.get(key)
    if verdict is None:
        verdict = _VERDICTS[key] = _choose(key)
        if verdict["path"] != "fused":
            logger.warning("Qwen4 DQ experts falling back on %s: %s", key[0], verdict["why"])
    return dict(verdict)


def _choose(key: tuple) -> dict:
    from poros.core.card import capability, triton_reason

    device = torch.device(key[0])
    card = triton_reason(capability(device))
    if card is not None:
        return {"path": "reference", "why": card, "measured": {}}
    started = time.perf_counter()
    try:
        verdict = _probe(key)
        verdict["seconds"] = round(time.perf_counter() - started, 3)
        return verdict
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        traceback.clear_frames(exc.__traceback__)
        return {"path": "reference", "why": f"Qwen4 DQ probe raised: {msg}", "measured": {}}


def _probe(key: tuple) -> dict:
    """Tiny synthetic probe verifying forward, backward, and repeatability against reference."""

    dev_str, codec_id, _h_real, _ni_real, top_k, rank, scaling, _drops = key
    device = torch.device(dev_str)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    with torch.random.fork_rng(devices=[dev_idx]), torch.enable_grad():
        return _probe_impl(device, codec_id, top_k, rank, scaling)


def _probe_impl(device: torch.device, codec_id: int, top_k: int, rank: int, scaling: float) -> dict:
    from poros.moe.adapters import ExpertLoraAdapter
    from poros.moe.contracts import ExpertLayout
    from poros.moe.modules import _experts_compute
    from poros.moe.qwen4 import codec as q4_codec
    from poros.moe.qwen4 import released as q4_released
    from poros.moe.residency import ExpertBlockManager
    from poros.moe.store import ExpertSlabArena

    # Probe with aligned shape (H=256, NI=128) and E = max(top_k + 4, 8) so it runs in ~20ms
    h, ni = 256, 128
    experts = max(top_k + 4, 8)
    tokens = 64
    g = torch.Generator(device="cpu").manual_seed(2026)

    layout = ExpertLayout(
        num_layers=1,
        experts_per_layer=experts,
        top_k=top_k,
        tensor_names=("gate_up_proj", "down_proj"),
    )
    shapes = {"gate_up_proj": (2 * ni, h), "down_proj": (h, ni)}

    if codec_id == 1:
        arena = q4_released.ReleasedSlabArena(layout, shapes, formats=("fp8_block128",))
        for e in range(experts):
            for name, sh in shapes.items():
                w_bf16 = (torch.randn(sh, generator=g) * 0.04).to(torch.bfloat16)
                w_fp8, s_inv = q4_codec.quantize_fp8_block128(w_bf16)
                arena.write_parts((0, e), name, {"weight": w_fp8, "scale_inv": s_inv})
        store = arena.build(torch.bfloat16)
    else:
        arena = ExpertSlabArena(layout, shapes)
        for e in range(experts):
            for name, sh in shapes.items():
                w_bf16 = (torch.randn(sh, generator=g) * 0.04).to(torch.bfloat16)
                arena.write((0, e), name, w_bf16)
        store = arena.build(torch.bfloat16)

    residency = ExpertBlockManager(
        store,
        streamed=False,
        capacity_bytes=max(store.slice_nbytes((0, 0)) * experts * 2, 1024 * 1024),
        look_ahead=0,
        device=device,
    )
    adapter = None
    if rank > 0:
        alpha = max(1.0, scaling * rank)
        adapter = ExpertLoraAdapter(
            num_experts=experts,
            hidden_size=h,
            intermediate_size=ni,
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            dtype=torch.bfloat16,
            device=device,
        )
        with torch.no_grad():
            adapter.lora_B_gate_up.copy_(
                torch.randn(adapter.lora_B_gate_up.shape, generator=g).to(device, torch.bfloat16)
                * 0.02
            )
            adapter.lora_B_down.copy_(
                torch.randn(adapter.lora_B_down.shape, generator=g).to(device, torch.bfloat16)
                * 0.02
            )

    class _ProbeBlock:
        layer_idx = 0
        num_experts = experts
        act_fn = staticmethod(torch.nn.functional.silu)
        act_takes_up = False
        swiglu_limit = None
        expert_batch = 0
        expert_grouping = "pow2"
        qwen4_fused = True

    blk = _ProbeBlock()
    blk.store = store
    blk.residency = residency
    blk.adapter = adapter

    x = (torch.randn(tokens, h, generator=g) * 0.3).to(device, torch.bfloat16)
    logits = torch.randn(tokens, experts - 1, generator=g).to(device)
    probs = torch.softmax(logits, dim=-1)
    top_w, top_i = torch.topk(probs, top_k, dim=-1)
    top_w = (top_w / top_w.sum(-1, keepdim=True)).to(torch.bfloat16)
    grad_out = (torch.randn(tokens, h, generator=g) * 0.2).to(device, torch.bfloat16)

    # Reference forward & backward (always enable_grad: probe may be invoked inside no_grad)
    with torch.enable_grad():
        x_ref = x.clone().requires_grad_(True)
        w_ref = top_w.clone().requires_grad_(True)
        y_ref = _experts_compute(x_ref, top_i, w_ref, blk)
        params = list(adapter.parameters()) if adapter is not None else []
        ref_grads = torch.autograd.grad(
            y_ref, [x_ref, w_ref, *params], grad_outputs=grad_out, allow_unused=True
        )
    dx_ref, dw_ref = ref_grads[0], ref_grads[1]
    ad_ref = [
        torch.zeros_like(p) if gr is None else gr
        for p, gr in zip(params, ref_grads[2:], strict=True)
    ]

    # Fused DQ forward & backward (twice for repeatability)
    plan1 = build_plan(top_i, top_w, experts)
    y1, _ = experts_forward(x, plan1, blk)
    dx1, dw1, g1 = experts_backward(x, top_w, grad_out, plan1, blk)
    plan2 = build_plan(top_i, top_w, experts)
    y2, _ = experts_forward(x, plan2, blk)
    dx2, dw2, g2 = experts_backward(x, top_w, grad_out, plan2, blk)

    # Repeatability check
    rep_pairs = [(y1, y2), (dx1, dx2), (dw1, dw2)]
    if g1:
        rep_pairs.extend(zip(g1[0], g2[0], strict=True))
    for a, b in rep_pairs:
        if not torch.equal(a, b):
            return {
                "path": "reference",
                "why": "Qwen4 DQ kernels differed across repeated calls",
                "measured": {},
            }

    # Relative accuracy check
    def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30)).item())

    measured = {"y": _rel(y1, y_ref), "dx": _rel(dx1, dx_ref), "dw": _rel(dw1, dw_ref)}
    if g1:
        for name, a, b in zip(("dA_gu", "dB_gu", "dA_d", "dB_d"), g1[0], ad_ref, strict=True):
            measured[name] = _rel(a, b)
    worst = max(measured.values())
    if worst > REFERENCE_TOL:
        return {
            "path": "reference",
            "why": f"Qwen4 DQ max rel error {worst:.4e} > {REFERENCE_TOL}",
            "measured": measured,
        }
    return {"path": "fused", "why": None, "measured": measured}
