"""What a plan estimates where no receipt measured the config: a MoE model's host RAM
(``moe_host_ram``) and SSD step time, what a block-major path holds on top of the sequential
loop (``path_extra``, ``token_bytes``), and the upper bound a measured run of the same model
puts on another setting of it (``_upper``, from config.json's sizes). Torch-free."""

from __future__ import annotations  # noqa: I001

import dataclasses
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Sequence

from poros.core.arch_registry import registry_type
from poros.core.card import (
    _norm,
)
from poros.core.config import ssd_cache_bytes, train_path, trains_block_major
from poros.core.fused_tiles import dense_partial_bound
from poros.core.fused_tiles import pad as pad_rank
from poros.core.schemas import Figure, PlanGpu
from poros.moe.arch import LAYER_ROUTED, MOE_FAMILIES, sparse_layers
from poros.plan import cells as _cells  # the receipt set, read at call time
from poros.plan.receipts import (
    _CACHE_OVERHEAD,
    _LOAD_ORDER,
    Request,
    _cap_le,
    _card_free,
    _card_growth,
    _grows_request,
    _grows_to_card,
    _key_path,
    _key_value,
    holds_no_less,
    _text,
)

if TYPE_CHECKING:
    from poros.core.config import PorosConfig


# Streamed MoE load (poros.moe.load): host RSS peaks near the NF4 experts
# plus the dense weights plus one checkpoint shard. NF4 with double quant is
# 33/64 bytes per weight (4-bit codes and an 8-bit absmax code per 64
# weights). A shard is taken at 5 GB (4.66 GiB, what Hub checkpoints are
# usually cut at), or the whole bf16 checkpoint if smaller; the process adds
# 1.5 GiB. Check: the receipt's 30B-A3B load peaked at 22.04 GiB, with 13.93
# GiB of NF4 and 2.87 GiB of bf16 dense weights (a 5.2 GiB rest for its ~3.7
# GiB shards and the process); this estimates 22.9 GiB.
_SHARD_GIB, _PROCESS_GIB = 5e9 / 2**30, 1.5


_MOE_HOST_RECEIPT = "docs/validation/moe/moe_streamed_load_3090.json#/full_streamed_load"


_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def _moe_params(c: dict) -> tuple[int, int]:
    """(routed expert, everything else) parameter counts from a MOE_FAMILIES
    config.json, exact to the norms for qwen3_moe, qwen2_moe, olmoe and mixtral.
    Attention is counted as full q/k/v/o projections, which over-counts
    DeepSeek-V2's compressed (MLA) attention."""
    c = _text(c)
    experts = c.get("num_experts") or c.get("num_local_experts") or c["n_routed_experts"]
    sparse = len(sparse_layers(SimpleNamespace(**{**c, "num_experts": experts})))
    h, layers, heads = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"]
    head_dim = ((c.get("qk_nope_head_dim") or 0) + (c.get("qk_rope_head_dim") or 0)
                or c.get("head_dim") or h // heads)
    mid = c[MOE_FAMILIES[registry_type(c)]]
    shared = ((c.get("shared_expert_intermediate_size") or 0)
              + (c.get("n_shared_experts") or 0) * mid)
    dense = (c["vocab_size"] * h * (1 if c.get("tie_word_embeddings") else 2)
             + layers * 2 * h * head_dim * (heads + (c.get("num_key_value_heads") or heads))
             + (layers if c.get("enable_moe_block") else layers - sparse)
             * 3 * h * (c.get("intermediate_size") or 0)
             + sparse * h * (experts + 3 * shared))  # router, shared experts
    return sparse * experts * 3 * h * mid, dense


def _ceil1(v: float) -> float:
    """An estimate to 0.1 GiB, rounded up: the JSON never reads below what it bounds."""
    return math.ceil(round(v * 10, 6)) / 10


def moe_host_ram(model_config: dict, torch_dtype: str, *, store: str = "ram",
                 sss_ram: int = 4 << 30, sss_cache: int = 0,
                 expert_format: Optional[str] = None) -> Figure:
    """Peak host RAM of a streamed MoE run, from config.json alone.

    ``store="ssd"`` keeps the NF4 experts in a ``.sss`` file instead of RAM,
    which then holds the pinned read ring (at most ``sss_ram`` bytes) and the
    host cache (``sss_cache`` bytes, at most the experts'). ``expert_format``: the run's
    ``moe_expert_format``, for a family whose experts it may hold as released (_expert_bytes).
    """
    try:
        experts, dense = _moe_params(model_config)
        per = _expert_bytes(model_config, expert_format)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        return _unknown("GiB", f"config.json does not give the MoE sizes ({type(exc).__name__})")
    shard = min(_SHARD_GIB, (experts + dense) * 2 / 2**30)
    dense_part = (f"{dense / 1e9:.2f}B dense weights in {torch_dtype} + one "
                  f"{shard:.2f} GiB checkpoint shard + {_PROCESS_GIB} GiB for the process")
    if store == "ssd":
        # SsdSource sizes its ring to (max_depth + 2) slabs, capped by sss_ram.
        text = _text(model_config)
        slab = 3 * text["hidden_size"] * text[MOE_FAMILIES[registry_type(text)]] * per
        ring = min(sss_ram, _SSD_RING_SLABS * (-(-slab // 4096) * 4096))
        cache = min(int(sss_cache), int(experts * per) + 4096 * _SSD_RING_SLABS)
        weights = ring + cache + dense * _DTYPE_BYTES[torch_dtype]
        held = f" and the {cache / 2**30:.2f} GiB host cache (sss_cache)" if cache else ""
        return Figure(value=_ceil1(weights / 2**30 + shard + _PROCESS_GIB), unit="GiB",
                      source="estimated", receipt=_MOE_HOST_RECEIPT,
                      method=f"from config.json: the RAM-store estimate with its "
                      f"{experts * per / 2**30:.1f} GiB of experts replaced by the "
                      f"{ring / 2**30:.2f} GiB read ring ({_SSD_RING_SLABS} expert slabs, "
                      f"capped by sss_ram){held}: {dense_part}")
    weights = experts * per + dense * _DTYPE_BYTES[torch_dtype]
    return Figure(value=_ceil1(weights / 2**30 + shard + _PROCESS_GIB), unit="GiB",
                  source="estimated", receipt=_MOE_HOST_RECEIPT,
                  method=f"from config.json: {experts / 1e9:.2f}B expert weights in NF4 "
                  f"+ {dense_part}; "
                  "the receipt is the 30B-A3B load it reproduces within 4%")


def expert_state_bytes(model_config: dict, rank: int) -> int:
    """Bytes of the expert adapters' optimizer state a looped decoder's run moves to page-locked
    host RAM (poros.train.compute ``_state_to_host``): m, v and the remainder in bf16, 6 bytes a
    weight of every expert's adapter (A and B of gate_up and down: 2 x hidden + 3 x width a
    rank)."""
    c = _text(model_config)
    experts = c.get("num_experts") or c.get("num_local_experts") or c["n_routed_experts"]
    sparse = len(sparse_layers(SimpleNamespace(**{**c, "num_experts": experts})))
    width = 2 * int(c["hidden_size"]) + 3 * int(_expert_width(c))
    return 6 * rank * sparse * int(experts) * width


_PROBE_RECEIPT = "~/.cache/poros/sss_probe.json"


_SSD_RING_SLABS = 264  # poros.sss.ssd: 4 * max_depth (64) + 8 slabs


def moe_ssd_s_per_step(model_config: dict, cfg: "PorosConfig", probe, ram: Figure, *,
                       vram_cache_gib: Optional[float] = None) -> tuple[Figure, Optional[str]]:
    """Seconds per step with the experts on an SSD: compute + streamed bytes / B.

    Every MoE layer's experts are read by the forward and again by the MoE
    backward (the dense block rematerialization reuses the forward's expert
    output), minus the layer the one-layer cache still holds at the turn:
    ``2 - 1 / layers`` times the NF4 experts -- once an update on a block-major
    path (``efficient``, ``fast``: a layer runs every micro-batch while its
    experts are on the GPU), once a micro-batch on the sequential loop.
    Experts no token picks are not read, so this is an upper bound (RTX 4090,
    Qwen3-30B-A3B, 8 x 512 tokens: 1.95x the experts an update at mb8 x 1 and at
    mb1 x 8 block-major, docs/validation/sss/4090/). On ``path: fast`` the
    expert cache grown into free VRAM after update 1 (``vram_cache_gib``: its cap,
    or what a receipt of this config on this GPU grew) is read by neither pass;
    unsized, the figure is unknown (a guess there would be off by the cache).
    The host cache (``store_options: {cache: ...}``) serves the backward's first
    layers and the next pass's from RAM: up to twice its size fewer bytes from the
    disk each pass pair (measured: 20.5 GB an update against 29.4 at 4 GiB,
    efficient; none once the two caches hold every expert, fast). The reads overlap
    the compute only in part, so the two add, an upper bound (RTX 4090, Qwen3-30B-A3B, 8 x
    512: fast 3.2 s for 1.36 s of compute and 1.94 of reads; efficient 10.0 s for 2.5 and
    9.2 at the probed 3.2 GB/s; fast with a 4 GiB host cache 1.46 against 1.42 in RAM).
    """
    try:
        experts, _ = _moe_params(model_config)
        layers = len(sparse_layers(SimpleNamespace(**{
            **model_config, "num_experts": model_config.get("num_experts")
            or model_config.get("num_local_experts") or model_config["n_routed_experts"]})))
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        return (_unknown("s", f"config.json does not give the MoE sizes ({type(exc).__name__})"),
                None)
    passes = 2 - 1 / max(layers, 1)
    micro = 1 if trains_block_major(cfg) else cfg.gradient_accumulation_steps
    nf4 = experts * 33 / 64
    held = ""
    if train_path(cfg) == "fast":
        if vram_cache_gib is None:
            return (_unknown("s", "path fast grows its expert cache into this GPU's free VRAM "
                                  "after update 1, and no receipt of this config on this GPU "
                                  "says how large (moe_expert_cache_gib sets it)"), None)
        vram = min(max(float(vram_cache_gib), 0.0) * 2**30, nf4)
        reads, passes = 2 * (nf4 - vram), 2.0  # the cache holds the turn's layer too
        held = f", less the {vram / 2**30:.2f} GiB expert cache on the GPU"
    else:
        reads = passes * nf4
    host = min(ssd_cache_bytes(cfg.store_options), nf4)
    if host:
        held += f", less twice the {host / 2**30:.2f} GiB host cache"
    streamed = max(reads - 2 * host, 0.0) * micro
    disk = streamed / probe.bandwidth
    how = "O_DIRECT" if probe.direct else "buffered (O_DIRECT refused)"
    how_often = "an update, block-major" if micro == 1 else f"x {micro} micro-batches"
    method = (f"RAM-store s/step + {streamed / 1e9:.1f} GB streamed per step "
              f"({passes:.2f}x the NF4 experts {how_often}{held}) / "
              f"{probe.bandwidth / 1e9:.2f} GB/s probed = {disk:.1f} s; disk "
              f"{probe.b_ssd / 1e9:.2f} GB/s {how}, H2D "
              + ("not probed" if probe.b_h2d is None else f"{probe.b_h2d / 1e9:.2f} GB/s"))
    if ram.value is None:
        return Figure(value=round(disk, 1), unit="s", source="estimated",
                      receipt=_PROBE_RECEIPT,
                      method=method + "; no RAM-store receipt, so this is the disk floor"
                      ), "disk"
    bound = "disk" if disk > ram.value else "compute"
    return Figure(value=round(disk + ram.value, 1), unit="s", source="estimated",
                  receipt=ram.receipt or _PROBE_RECEIPT, method=method), bound


@dataclass
class PathExtra:
    """What block-major accumulation's path holds beyond the sequential loop at the same settings,
    in GiB, and how that was sized (path_extra)."""

    vram: float
    host: float
    what: str


# A block's input under NF4 block-major is fp32 (k-bit preparation makes the norms fp32).
_BOUNDARY_BYTES = 4


# fp32 tensors per hidden unit and per MLP unit a decoder layer keeps for its backward (bound).
_ACT_HIDDEN, _ACT_MLP = 8, 4


# Block inputs' worth of state block-major holds per micro-batch beyond the sequential loop: the
# gradient, the final hidden state and its gradient, the block's inputs in hand (bound); and on
# efficient, the next block's inputs on their way up.
_HELD_PER_MICRO_BATCH, _ON_THEIR_WAY = 5, 3


# What a looped decoder's expert-output reuse keeps per visit and token (poros.moe.modules.
# _keyed_remat_reuse): the MoE input and output in the compute dtype (bf16, counted at the
# boundary's fp32 to err high), and the routing's indices (int64) and weights, top-k each.
_REUSE_HIDDEN, _REUSE_PER_SLOT = 2 * _BOUNDARY_BYTES, 8 + 4


def visit_reuse_bytes(text: dict, shapes: Sequence[tuple[int, int]]) -> float:
    """Bytes a looped decoder's expert-output reuse holds through the largest of ``shapes``
    (rows, length): it keeps one entry per visit from a micro-batch's forward to its backward,
    so the sequential loop holds one micro-batch's. 0 for a decoder that is not looped, or one
    config.json does not size."""
    try:
        h, layers = int(text["hidden_size"]), int(text["num_hidden_layers"])
        visits = _visits(text, layers)
        top = int(text.get("num_experts_per_tok") or 1)
    except (KeyError, TypeError, ValueError):
        return 0.0
    if visits <= layers:
        return 0.0
    tokens = max((r * n for r, n in shapes), default=0)
    return float(visits * tokens * (_REUSE_HIDDEN * h + _REUSE_PER_SLOT * top))


# A host-RAM peak moves a few MB run to run; block-major's errs high by this much on top.
_HOST_SLACK = 1 << 28


# Bytes per element of the dropout walk's scratch draw at a LoRA dropout above 0 on a dense
# model (poros.core.sequential_rng): the input and its output in fp32 at most, and the mask.
_WALK_BYTES = 9


# What path_extra says a looped decoder's visit-major loop holds (poros.train.visit_major), and
# that the host RAM its waiting gradients need is checked when the run decides
# (poros.train.compute).
VISIT_MAJOR_WAITING_AT_RUN = ("its loop layers' waiting adapter gradients in host RAM, checked "
                              "against the RAM free when the run decides")
VISIT_MAJOR_ONE_PLAN = "nothing: one micro-batch an update trains sequentially"
VISIT_MAJOR_STATE = ("{gib:.2f} GiB of every micro-batch's visit outputs and their gradients in "
                     "VRAM (2 x {g} x {outputs} x {rows} x {length} x {h} x 4 B)")


def path_extra(cfg: "PorosConfig", model_config: Optional[dict], gpu: Optional[PlanGpu],
               entry: Optional[str]) -> Optional[PathExtra]:
    """What ``cfg``'s block-major path holds on top of the sequential loop at the same settings,
    from config.json; None where config.json does not give the sizes.

    Block-major keeps state for all G micro-batches of an update where the sequential loop keeps
    one's: each micro-batch's gradient between blocks, its final hidden state and attention
    mask, and the inputs of the block in hand. ``efficient`` also has the next block's inputs on
    their way up from host RAM, where all the others wait (G x blocks x rows x length x hidden x
    4 B); ``fast`` keeps them all in VRAM, with one block's dequantized NF4 weights (at most
    half of the card). Either holds the activations of the block's other layers for one
    micro-batch, where the sequential loop's per-layer checkpointing holds one layer's. On a MoE
    model, one layer's experts dequantized in bf16 too
    (the expert cache block-major keeps for a layer's visit); the expert residency it grows after
    update 1 takes only VRAM left free. Each term errs high, so the estimate does: checked against
    the RTX 4090 receipts in docs/validation/block-major-dropout/ (tests/test_plan_paths.py)."""
    path = train_path(cfg)
    if path == "sequential" or not model_config:
        return None
    try:
        t = _text(model_config)
        h, layers = int(t["hidden_size"]), int(t["num_hidden_layers"])
        heads = int(t["num_attention_heads"])
        kv = int(t.get("num_key_value_heads") or heads)
        hd = int(t.get("head_dim") or h // heads)
        mid = int(t.get("intermediate_size") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    rows, length, g = cfg.per_device_batch_size, cfg.max_seq_length, cfg.gradient_accumulation_steps
    size = (cfg.block_size or 4) if entry == "dense" else 1
    blocks = -(-layers // size)
    one = rows * length * h * _BOUNDARY_BYTES  # one block input of one micro-batch
    held = g * blocks * one  # every block input of an update
    per_update = (_HELD_PER_MICRO_BATCH + (_ON_THEIR_WAY if path == "efficient" else 0)) * g * one
    masks = g * rows * length * length * 4
    vram = float(per_update + masks)
    said = [f"{(per_update + masks) / 2**30:.2f} GiB for {g} micro-batches' state at once "
            f"({per_update // (g * one)} x {g} x {rows} x {length} x {h} x 4 B, and their "
            "attention masks)"]
    from poros.core import config as core_config

    # the loop's own terms only for the looped family, and only where the loop is switched on:
    # off (this release) its block-major path is refused before any run and planned as before
    # the loop existed; no other family's config is read for loop fields here
    visits = layers
    if (entry == "moe" and core_config.VISIT_MAJOR_ENABLED
            and core_config._looped(model_config)):
        try:
            visits = _visits(t, layers)
        except (KeyError, TypeError, ValueError):
            return None
    looped = visits > layers
    if looped and g < 2:
        # one micro-batch an update: a looped decoder takes the sequential loop on any path
        # (poros.train.compute), so the path holds nothing beyond it
        return PathExtra(vram=0.0, host=0.0, what=VISIT_MAJOR_ONE_PLAN)
    if looped:
        # a looped decoder trains visit-major on either path (poros.train.visit_major): every
        # micro-batch's visit outputs (each visit's and the embedding's) stay on the device
        # until their backward, and their gradients there, at most one an output (a bound). Its
        # loop layers' waiting adapter gradients (host RAM) are not counted here: the run takes
        # visit-major only where they fit the host RAM free then, else the sequential loop
        # (poros.train.compute). The host figure is the sequential loop's plus the slack every
        # block-major path adds (_HOST_SLACK)
        state = 2 * g * (visits + 1) * one
        vram += state
        said.append(VISIT_MAJOR_STATE.format(gib=state / 2**30, g=g, outputs=visits + 1,
                                             rows=rows, length=length, h=h))
        if g > 1:
            said.append(VISIT_MAJOR_WAITING_AT_RUN)
        host = float(_HOST_SLACK)
    elif path == "efficient":
        host = float(held) + _HOST_SLACK
        said.append(f"{held / 2**30:.2f} GiB of block inputs in host RAM ({g} x {blocks} blocks "
                    f"x {rows} x {length} x {h} x 4 B)")
    else:
        host = float(_HOST_SLACK)
        vram += held
        said.append(f"{held / 2**30:.2f} GiB of block inputs in VRAM ({g} x {blocks} blocks x "
                    f"{rows} x {length} x {h} x 4 B)")
    cache_mb = cfg.nf4_dequant_cache_mb
    if cache_mb or (cache_mb is None and path == "fast"):
        block = size * (h * hd * (2 * heads + 2 * kv) + 3 * h * mid) * 2  # bf16 copies
        cap = (gpu.total_gib * 2**30 / 2) if gpu is not None else block
        cache = min(block, cap) if cache_mb is None else cache_mb * 2**20
        vram += cache
        said.append(f"{cache / 2**30:.2f} GiB of one block's dequantized weights")
    if entry == "moe":  # one MoE layer's experts, dequantized once a pass for every micro-batch
        try:
            n = int(t.get("num_experts") or t.get("num_local_experts") or t["n_routed_experts"])
            # the family's word for the routed width (Inkling 2 Mini's official layout names it
            # moe_intermediate_size: _expert_width, as _sizes reads it)
            # decoded in bf16; a looped decoder's store decodes in the run's own dtype
            # (poros.moe.inkling2.released: its compute dtype), four bytes in an fp32 run
            width = 4 if (looped and cfg.torch_dtype == "float32") else 2
            experts = n * 3 * h * int(_expert_width(t)) * width
        except (KeyError, TypeError, ValueError):
            return None
        vram += experts
        said.append(f"{experts / 2**30:.2f} GiB of one MoE layer's experts, dequantized")
    if size > 1:
        sz = _sizes(model_config)
        # the block's layers by kind, against one's (the release's bound where the plan decides a
        # cap's path and tables as the release did: poros.plan.make.as_released)
        if sz is not None and entry == "dense" and not getattr(cfg, "_as_released", False):
            act = max(0.0, _block_bytes(sz, size, rows, length, path)
                      - _layer_max(sz, rows, length))
        else:
            act = (size - 1) * _layer_activations(rows, length, h, heads, mid)
        vram += act
        said.append(f"{act / 2**30:.2f} GiB for {size - 1} more layers' activations of one "
                    "micro-batch")
    if entry == "dense" and cfg.lora_dropout > 0:
        # the walk draws each new input size once on a scratch buffer, when a micro-batch is
        # fetched: transient, but counted (its widest input is the MLP's)
        walk = rows * length * max(h, mid) * _WALK_BYTES
        vram += walk
        said.append(f"{walk / 2**30:.2f} GiB for the dropout walk's widest scratch draw")
    return PathExtra(vram=vram / 2**30, host=host / 2**30, what="; ".join(said))


def _layer_activations(rows: int, length: int, h: int, heads: int, mid: int) -> float:
    """Bytes one decoder layer holds for its backward, one micro-batch, fp32: a bound of the
    tensors autograd keeps (the hidden-sized ones, the MLP's, and the math attention's scores
    and probabilities, which deterministic training runs)."""
    return rows * length * (_ACT_HIDDEN * h + _ACT_MLP * mid) * 4 + rows * heads * length**2 * 4 * 2


def layer_activation_bytes(text: dict, entry: str, shapes: Sequence[tuple[int, int]]) -> float:
    """``token_bytes``'s one layer's activations for the largest of ``shapes`` (0.0 where the
    config does not give the sizes)."""
    try:
        h, heads = int(text["hidden_size"]), int(text["num_attention_heads"])
        mid = int(text.get("intermediate_size") or 0)
        if entry == "moe":
            routed = int(text.get("num_experts_per_tok") or text.get("top_k_experts") or 0)
            width = text.get(MOE_FAMILIES.get(registry_type(text), ""), 0)
            mid = max(mid, routed * int(width or 0))
    except (KeyError, TypeError, ValueError):
        return 0.0
    return max((_layer_activations(r, n, h, heads, mid) for r, n in shapes), default=0.0)


def token_bytes(text: dict, *, path: str, entry: str, block_size: Optional[int],
                shapes: Sequence[tuple[int, int]], visit_reuse: bool = False) -> Optional[float]:
    """Bytes of VRAM a block-major update holds that grow with its micro-batches' ``shapes``
    (rows, padded length each): path_extra's per-micro-batch terms (block-major's state and the
    attention masks, and on ``fast`` every block input) plus one layer's activations for the
    largest micro-batch (a MoE layer's at its routed width), each a bound that errs high. The
    difference between two updates' figures is what the larger adds to a measured peak
    (``poros.train.compute``: the expert cache sized before an update at the run's full shape
    is seen). ``visit_reuse``: a looped decoder's expert-output reuse runs, and its entries count
    (``visit_reuse_bytes``). None where the config does not give the sizes."""
    try:
        h, layers = int(text["hidden_size"]), int(text["num_hidden_layers"])
        heads = int(text["num_attention_heads"])
        mid = int(text.get("intermediate_size") or 0)
        if entry == "moe":
            routed = int(text.get("num_experts_per_tok") or text.get("top_k_experts") or 0)
            width = text.get(MOE_FAMILIES.get(registry_type(text), ""), 0)
            mid = max(mid, routed * int(width or 0))
    except (KeyError, TypeError, ValueError):
        return None
    size = (block_size or 4) if entry == "dense" else 1
    tokens = sum(r * n for r, n in shapes)
    per = (_HELD_PER_MICRO_BATCH + (_ON_THEIR_WAY if path == "efficient" else 0)) * tokens
    held = -(-layers // size) * tokens if path == "fast" else 0
    masks = sum(r * n * n * 4 for r, n in shapes)
    act = max((_layer_activations(r, n, h, heads, mid) for r, n in shapes), default=0.0)
    reuse = visit_reuse_bytes(text, shapes) if visit_reuse else 0.0
    return float((per + held) * h * _BOUNDARY_BYTES + masks + size * act + reuse)


# -- upper bounds from a receipt at other settings ----------------------------------------------
# Every figure below is at least what a run uses: a receipt's own peak where it ran the config,
# else the lowest of the upper bounds each receipt of the model gives (_upper): its peak, scaled
# where it ran another compute or split by the largest ratio measured between the two, rounded
# up, plus what config.json says the config holds beyond it (_variable), where it holds more.
#
# The fused NF4 compute (poros.core.fused) against PEFT's modules, in pairs on one RTX 4090
# (block-major-dropout/receipts, block-major-dropout/rtx4090_72b, rtx4090-rc): fused over PEFT
# at most 1.274 allocated on one card (7B sequential, one row a micro-batch: 6.192 -> 7.888 GiB;
# 1.285 against the RTX 3090's 6.14) and 1.054 reserved (72B efficient block 1 1x8, tables
# offloaded: 10.02 -> 10.56); PEFT over fused at most 1.58 allocated and 2.00 reserved (0.5B fast
# 2x4: 3.118 / 9.115 against 1.974 / 4.561, one tree). The 0.5B's cells are now the release
# tree's (docs/validation/fused/rank_tiles/rtx4090), whose pairs sit inside both: fused over PEFT
# 1.24 / 0.78 (1x8), 1.22 / 0.61 (2x4), 1.20 / 0.78 (rank 64), 1.17 / 0.81 (rank 128).
_FUSED_OVER_PEFT = (1.30, 1.10)


_PEFT_OVER_FUSED = (1.60, 2.05)


# The fused MoE expert compute against the reference (Qwen3-30B-A3B, path fast, one tree,
# rtx4090-rc/receipts/q30rc_*: fused at a 9 GiB expert cache cap, the reference at 6, each cache
# full): less its cache, the reference holds 1.35x the fused compute's allocated peak (8x1:
# 10.63 against 7.88 GiB; 4x2: 11.25 against 8.68) and 1.50x its reserved (13.98 against 9.29;
# 14.95 against 10.32). A reference receipt bounds the fused compute as it is.
_MOE_FUSED_OVER_REF = (1.00, 1.00)


_MOE_REF_OVER_FUSED = (1.35, 1.50)


# MoE at another split (_split_le), cache cap 9 GiB, every pair of receipts (rtx4090-rc and
# moe/4090, three trees): at most 1.083 allocated (fast 4x2 17.68 GiB against 8x1 16.33, a later
# tree's; 16.88 on its own) and 1.133 reserved (fast 1x8 19.89 against 8x1 17.55, a later tree's;
# 18.15 on its own).
_MOE_SPLIT = (1.09, 1.14)


def _same_shapes(model: str) -> set[str]:
    """The receipt models whose config.json gives ``model``'s shapes, so the same memory
    (poros/plan/shapes.json, built from each model's Hub config.json): a receipt of one plans
    the other, and says so (as the catalog plans a same-shape entry by the model it matches)."""
    models = _cells.SHAPES["models"]
    sig = models.get(model, {}).get("signature")
    return {m for m, e in models.items() if sig is not None and m != model
            and e["signature"] == sig}


# A reserved peak grows by the allocator's rounding over the bytes it adds.
_RESERVED_SLACK = 1.10


@dataclass(frozen=True)
class _Sizes:
    """What config.json says of a model's sizes, as _variable reads them."""

    h: int
    layers: int
    heads: int
    hd: int
    mid: int  # a token's MLP width: the dense intermediate size, or a MoE's routed experts'
    vocab: int
    tables: int  # bytes of the embedding table and LM head on the GPU, fp32 (one if tied)
    per_rank: int  # LoRA parameters per unit of rank, every adapted projection
    layer_bf16: int  # bytes of one layer's weights dequantized
    experts_nf4: int  # bytes of every MoE expert in NF4 (33/64 bytes a weight); 0 for a dense
    expert_slabs: int = 0  # the SSD store's slabs: one per (layer, expert)
    # decoder-layer calls a forward makes: the layers, plus a looped decoder's extra passes over
    # its loop (Inkling 2 Mini: 24 layers, 48 visits); each saves its input for the backward
    visits: int = 0
    # which layers are linear attention (a Gated DeltaNet: Qwen3.5's layer_types), in order, and
    # the width its value heads span; () and 0 for a model with none
    linear: tuple = ()
    linear_width: int = 0
    # the LM head's logits are soft-capped (final_logit_softcapping): no chunked head takes them
    softcap: bool = False
    # each layer's weights by its type (linear or gated attention); () where every layer is
    # layer_bf16's
    layer_weights: tuple = ()


def _inkling2_released_bytes(layers: int) -> float:
    """Bytes a weight of Inkling 2 Mini's experts takes kept as released
    (poros.moe.inkling2.released): NVFP4 (codes, a scale per 16, a factor per expert: 9/16) on
    all but its last layers, MXFP8 (a value and a scale per 32: 33/32) on those; the release
    has 4 of 24 layers in MXFP8, counted here as one in six, rounded up."""
    mx = -(-layers // 6)
    return ((layers - mx) * 9 / 16 + mx * 33 / 32) / layers


#: Families whose experts a run may keep in their released format, and its bytes a weight.
_RELEASED_STORE = {"inkling2_loop": _inkling2_released_bytes,
                   "inkling2_loop_text": _inkling2_released_bytes}


def _expert_bytes(model_config: dict, expert_format: Optional[str]) -> float:
    """Bytes a routed expert weight takes as the run holds it: the format the run records
    (poros.moe.inkling2.formats or poros.moe.qwen4.formats: ``expert_format``, the run's
    ``moe_expert_format``, else env override, then what config.json says the checkpoint stores),
    the released bytes or NF4's 33/64; NF4's for every other family."""
    import os

    from poros.moe.inkling2.formats import RELEASED, from_config
    from poros.moe.qwen4 import formats as q4_formats

    t = _text(model_config)
    mt = registry_type(t)
    if mt in q4_formats.FAMILIES:
        asked = expert_format or os.environ.get("POROS_QWEN4_EXPERTS")
        if q4_formats.from_config(model_config, asked) == q4_formats.RELEASED:
            return 1.0 + 4.0 / (128 * 128)  # Block-128x128 FP8: 1 B + fp32 scale / 16384 elems
        return 33 / 64
    store = _RELEASED_STORE.get(mt)
    if store is None:
        return 33 / 64
    asked = expert_format or os.environ.get("POROS_INKLING_EXPERTS")
    if from_config(model_config, asked) == RELEASED:
        return store(int(t["num_hidden_layers"]))
    return 33 / 64


def _sizes(model_config: Optional[dict], expert_format: Optional[str] = None
           ) -> Optional[_Sizes]:
    """config.json's sizes; ``expert_format``: the run's ``moe_expert_format`` (a MoE family
    whose experts a run may hold in another format: _expert_bytes)."""
    if not model_config:
        return None
    try:
        t = _text(model_config)
        h, layers = int(t["hidden_size"]), int(t["num_hidden_layers"])
        heads = int(t["num_attention_heads"])
        kv = int(t.get("num_key_value_heads") or heads)
        hd = int(t.get("head_dim") or h // heads)
        vocab = int(t["vocab_size"])
        tied = bool(model_config.get("tie_word_embeddings", t.get("tie_word_embeddings", False)))
        mid = int(t.get("intermediate_size") or 0)
        attn = h * hd * (2 * heads + 2 * kv)
        attn_lora = (h + heads * hd) + 2 * (h + kv * hd) + (heads * hd + h)
        if registry_type(t) in GLIMMER_MODEL_TYPES:  # its attention's output gate, q_proj's size
            attn, attn_lora = attn + h * heads * hd, attn_lora + h + heads * hd
        n = t.get("num_experts") or t.get("num_local_experts") or t.get("n_routed_experts")
        experts = slabs = 0
        if n:  # a MoE: the routed experts' widths, every expert adapted
            emid = int(_expert_width(t))
            top = int(t.get("num_experts_per_tok") or 1)
            width = max(mid, top * emid)
            mlp, mlp_lora = int(n) * 3 * h * emid, int(n) * 3 * (h + emid)
            experts = int(layers * mlp * _expert_bytes(model_config, expert_format))
            slabs = layers * int(n)
        else:
            width, mlp, mlp_lora = mid, 3 * h * mid, 3 * (h + mid)
        visits = _visits(t, layers)  # a loop_config that does not read: unknown, as the rest
        kinds = t.get("layer_types")
        linear = (tuple(k == "linear_attention" for k in kinds)
                  if isinstance(kinds, list) and "linear_attention" in kinds else ())
        lw = 0
        full = attn  # a full-attention layer's weights; with a gated query, twice its q_proj
        if linear or t.get("attn_output_gate"):
            full += h * heads * hd
        delta = 0  # a Gated DeltaNet's: in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj
        if linear:
            nv = int(t["linear_num_value_heads"])
            lw = nv * max(int(t["linear_value_head_dim"]), int(t["linear_key_head_dim"]))
            kd = int(t["linear_num_key_heads"]) * int(t["linear_key_head_dim"])
            delta = h * (2 * kd + 3 * nv * int(t["linear_value_head_dim"]) + 2 * nv)
        from poros.core.compute import json_logit_softcap

        softcap = json_logit_softcap(model_config) is not None  # as the trainer reads it
    except (KeyError, TypeError, ValueError):
        return None
    return _Sizes(h=h, layers=layers, heads=heads, hd=hd, mid=width, vocab=vocab,
                  tables=(1 if tied else 2) * vocab * h * 4,
                  per_rank=layers * (attn_lora + mlp_lora), layer_bf16=(attn + mlp) * 2,
                  experts_nf4=experts, expert_slabs=slabs, visits=visits,
                  linear=linear, linear_width=lw, softcap=softcap,
                  layer_weights=tuple((delta if lin else full) + mlp
                                      for lin in (linear or (False,) * layers)))


# fp32 tensors of the value heads' width a Gated DeltaNet layer keeps per token for its
# backward beyond a standard layer's, through transformers' torch reference (no
# flash-linear-attention): measured on the CPU at Qwen3.8-27B's widths, 911.1 KB a token for the
# whole layer against the standard layer's 442.4 KB bound here, (911.1 - 442.4) KB / (4 B x
# 6,144) = 19.1, rounded up (longctx/act_cpu.py, inkling-101/LONGCONTEXT.md).
_LINEAR_ATTN_TENSORS = 20


# fp32 value-width tensors a Gated DeltaNet layer's backward holds beyond what it saved, calibrated
# on the 27B runs with no score matrix: 8,192 tokens, sequential block 1, deterministic false,
# 12.00 GiB allocated (8.8 such tensors); the memory-efficient kernel, 8,192 tokens, the same
# placement, 12.04; and 4,096 tokens, sequential block 4, the tables in host RAM, 10.04 (11.4).
# Rounded up.
_LINEAR_ATTN_BACKWARD = 12


def _layer_bytes(s: _Sizes, rows: int, length: int, linear: bool,
                 scores: Optional[int] = None) -> float:
    """One decoder layer's activations for its backward, one micro-batch (_layer_activations);
    a Gated DeltaNet layer has no score matrix and keeps its value-width tensors instead.
    ``scores``: bytes a head and query-key pair of the math attention takes at the layer's peak
    (None: _layer_activations' two fp32 copies)."""
    if not linear:
        if scores is None:
            return _layer_activations(rows, length, s.h, s.heads, s.mid)
        return (rows * length * (_ACT_HIDDEN * s.h + _ACT_MLP * s.mid) * 4
                + rows * s.heads * length**2 * scores)
    return rows * length * ((_ACT_HIDDEN * s.h + _ACT_MLP * s.mid) * 4
                            + _LINEAR_ATTN_TENSORS * 4 * s.linear_width)


def _block_bytes(s: _Sizes, block: int, rows: int, length: int, path: str,
                 scores: Optional[int] = None) -> float:
    """The most activations a block of ``block`` layers holds for its backward, one micro-batch:
    every layer of the block at once (a bound on any path), the largest block's; ``path``
    "per_layer": the sequential loop as measured at long rows, whose per-layer checkpointing
    recomputes one layer at a time, the largest layer's, with the block's other layers' inputs
    (fp32) kept for it (token_estimate alone: receipts of other trees bound it as a block)."""
    kinds = s.linear or (False,) * s.layers
    # a Gated DeltaNet layer's backward holds this beyond what it saved, one layer at a time
    extra = rows * length * _LINEAR_ATTN_BACKWARD * 4 * s.linear_width
    if path == "per_layer":
        one = max(_layer_bytes(s, rows, length, k, scores) + (extra if k else 0)
                  for k in set(kinds))
        return one + (block - 1) * rows * length * s.h * _BOUNDARY_BYTES
    return max(sum(_layer_bytes(s, rows, length, k, scores) for k in kinds[i:i + block])
               + (extra if any(kinds[i:i + block]) else 0)
               for i in range(0, len(kinds), block))


# -- a long-row estimate from config.json, calibrated on measured runs ----------------------------
# A receipt's peak scaled by another compute's ratio and grown term by term (_upper) bounds a long
# row far too high: at 4,096 tokens the 27B's bound was 2.3x what it measured, and every term it
# adds is summed though the head and a block's backward peak at different times. For families
# measured at long rows the plan also takes this estimate, the smaller of the two: what the run
# holds for good (the tables on the GPU, the adapters with their gradients and Adam state, two
# blocks' NF4 weights in flight), plus the larger of its two peaks -- a block's backward (its
# layers' activations, a full-attention layer's score matrices at their peak, one layer's weights
# dequantized, the state between blocks) and the head (its logits, its weight's bf16 copy, the
# state between blocks, and a small part fixed in length).
#
# Measured on an RTX 4090 (allocated peak, GiB; tree 97ecd703d, Qwen3.8-27B NF4, rank 16, 1 x 8,
# fused compute; inkling-101/LONGCONTEXT.md and LONGCONTEXT_BUILD_PLAN.md): efficient 512 tokens
# 18.29, efficient 2,048 21.97, sequential 1,024 18.46, sequential with the tables in host RAM
# 4,096 11.96, the same at block 1 with the saved inputs in host RAM 9.57, out of memory past
# 23.1 at efficient 4,096 with the tables in host RAM, and past 27.3 at sequential 8,192 block 1.
# This estimate is above every one: 19.05, 22.8, 20.0, 12.7, 10.4, 25.4 and 29.1; and the 8,192
# run with deterministic false, 12.00 measured, at 12.2 (no score matrix: math_attention). The
# check's own choices at 7ca8df446, every setting unset: 2,048 efficient with the tables in host
# RAM 12.49 (estimate 13.43), 4,096 sequential 11.96 (12.69), 8,192 sequential block 4 on the
# efficient kernel 15.77 (16.24), and 4,096 on 12 GB at block 1 9.65 (10.38).
#: Model types (registry_type) whose long rows were measured: the estimate applies to them alone.
TOKEN_MODEL_TYPES = ("qwen3_5", "qwen3_5_text")
# The math attention's bytes a head and query-key pair at its peak: the scores, the softmax and
# _safe_softmax's where in fp32 and its mask (measured: at 8,192 tokens it asked a third 6 GiB
# [24, T, T] fp32 with 21.3 GiB held), rounded up.
_SCORE_PEAK = 15
# The head's part fixed in length beyond its weight's copies (calibrated: the 4,096-token run at
# block 1 under 8 GB stopped in the head with 6.05 GiB held).
_HEAD_FIXED = int(0.3 * 2**30)


def token_estimate(s: _Sizes, *, path: str, block: int, rows: int, length: int,
                   grad_accum: int, rank: int, tables: bool, host_inputs: bool,
                   fused: bool, head_bf16: bool, math_attention: bool = True,
                   chunk_rows: Optional[int] = None,
                   head_weight_bytes: Optional[int] = None,
                   holds: Optional[int] = None) -> float:
    """Bytes of a dense NF4 run's allocated peak from config.json (the comment above): the run's
    ``path``, ``block`` size, micro-batch of ``rows`` x ``length``, ``grad_accum`` micro-batches,
    LoRA ``rank``, the ``tables`` on the GPU or not, the sequential loop's saved inputs in host RAM
    (``host_inputs``), the ``fused`` compute (its chunked head), an offloaded head crossing in bf16
    (``head_bf16``) or fp32; ``math_attention``: SDPA's math backend runs, which keeps the [heads,
    T, T] scores (False: a kernel that keeps none; measured, deterministic false at 8,192 tokens:
    12.00 GiB, which this puts at 12.3)."""
    blocks = -(-s.layers // block)
    one = rows * length * s.h * _BOUNDARY_BYTES
    weights = 2 * block * (s.layer_bf16 // 2) * 33 / 64
    held = (s.tables if tables else 0) + rank * s.per_rank * 20 + weights
    if path == "sequential":
        state = (2 if host_inputs else blocks) * one
    else:  # every micro-batch's final hidden state, its gradient, the block's inputs in and on
        # their way (the rest wait in host RAM on efficient), and their attention masks
        state = 4 * grad_accum * one + grad_accum * rows * length**2 * 4
        if path == "fast":
            state += blocks * grad_accum * one
    backward = (_block_bytes(s, block, rows, length,
                             "per_layer" if path == "sequential" else path,
                             scores=_SCORE_PEAK if math_attention else 0)
                + state
                + s.layer_bf16)
    head = head_charge(s, rows=rows, length=length, fused=fused, chunk_rows=chunk_rows,
                       tables=tables, head_bf16=head_bf16, head_weight_bytes=head_weight_bytes,
                       holds=holds) + state + _HEAD_FIXED
    return float(held + max(backward, head))


def head_charge(s: _Sizes, *, rows: int, length: int, fused: bool, chunk_rows: Optional[int],
                tables: bool, head_bf16: bool, head_weight_bytes: Optional[int] = None,
                holds: Optional[int] = None) -> float:
    """The bytes token_estimate charges the LM head for a micro-batch: what its code paths hold
    at once (``holds``: poros.core.compute.head_holds, where the caller read them), never less
    than the terms the calibration runs were fitted with: its logits' buffers (_head_bytes) and
    its weight as the fused head multiplies it (on the GPU, one fp32 table's bytes beside the
    table; in host RAM, its device copy, bf16 where exact; poros.Run's chunked head:
    ``head_weight_bytes``)."""
    head_copy = s.vocab * s.h * (head_weight_bytes or (4 if tables or not head_bf16 else 2))
    sized = _head_bytes(s, rows, length, fused, chunk_rows) + head_copy
    return float(max(sized, holds or 0))


# Muse Glimmer 1.5 on path efficient, one layer a block, from config.json. Its embedding stays the
# checkpoint's mapped table, so the GPU holds the bf16 head alone; what is left of the card after
# that, the adapters and one block's work goes to the layer graphs (up to their share of the card,
# where they fit; none where micro-batches run packed), then to one block's dequantized weights,
# the down linears' kept outputs and whole blocks, so the peak depends on the card. The runs it
# was fitted to, on an RTX 4090 and on it capped as smaller cards:
# docs/validation/int/4090/glimmer/memory.json (each at most its estimate;
# tests/test_plan_glimmer.py).
#: Model types (registry_type) the estimate applies to.
GLIMMER_MODEL_TYPES = ("muse_glimmer_text",)
#: The longest rows it was measured at.
GLIMMER_MAX_LENGTH = 2048
# A layer graph's saved state over one layer's activations (_layer_activations without its score
# matrices, which its attention does not keep), a 64-token shape: 2.73 GiB for 256 to 768 tokens.
# (An eager layer's backward holds as much more: the 2,048-token run on 8 GiB.)
_GRAPH_STATE = 1.2
_GLIMMER_MARGIN = 1.05
# With the tables on the GPU, beside what an update cannot do without: the most the allocator held
# above its allocated peak (1 x 8 at 8.0 GiB). At 7.5 two such runs ran out of memory in update 8
# with 0.3 and 0.6 GiB to spare; with the tables in host RAM 40 updates held there.
_GLIMMER_SLACK = 0.82 * 2**30
_UPDATE_ONE_CACHED = 1.2 * 2**30  # what update 1 reserved past its allocated peak
# poros.core.fused.layer_graphs' CHUNK, MAX_TOKENS and BUDGET_SHARE (it imports torch, the plan
# does not; tests/test_plan_glimmer.py holds them equal)
_GRAPH_CHUNK, _GRAPH_TOKENS, _GRAPH_SHARE = 64, 1024, 0.25
_KEEP_LONG = 1400  # poros.core.fused.frozen_keep.LONG
# poros.train.compute's GLIMMER_GRAPHS, and the card above which that share of it stays free
_GLIMMER_GRAPHS, _KEEP_CARD, _KEEP_FREE = 2 * 2**30, 20 * 2**30, 0.18
# poros.train.block_major.PACK_MAX_LENGTH and the most poros.core.fused.fixed_gemm.CHECK_ROWS
_PACK_MAX_LENGTH, _PACK_MAX_ROWS = 1024, 8192


def glimmer_packs(length: int, grad_accum: int) -> bool:
    """Whether a run's ``grad_accum`` one-row micro-batches of at most ``length`` tokens run as
    one (poros.train.block_major._packs, from what the plan can read)."""
    import os

    return (grad_accum > 1 and length <= _PACK_MAX_LENGTH
            and grad_accum * -(-length // _GRAPH_CHUNK) * _GRAPH_CHUNK <= _PACK_MAX_ROWS
            and os.environ.get("POROS_PACK_MICRO_BATCHES", "0").strip() == "1")


def glimmer_kept(s: _Sizes, rank: int, length: int) -> int:
    """Bytes a layer keeps for a token (poros.core.fused.frozen_keep's marks): its linears' frozen
    outputs in bf16, their LoRA A products, the last norm's scale, and in rows of LONG tokens or
    more the attention's output and its log-sum-exps."""
    q = s.heads * s.hd
    kv = (s.per_rank // s.layers - 3 * (s.h + s.mid) - 3 * (s.h + q) - 2 * s.h) // 2  # k's width
    pad = max(16, 1 << (rank - 1).bit_length())
    kept = 2 * (2 * q + 2 * kv + 2 * s.h + 2 * s.mid) + 8 * pad * 4 + 4
    return kept + (4 * (q + s.heads) if length >= _KEEP_LONG else 0)


def glimmer_estimate(s: _Sizes, *, rows: int, length: int, grad_accum: int, rank: int,
                     tables: bool, card: Optional[float], free: Optional[float],
                     headroom: float, two_passes: bool = True) -> float:
    """Bytes of Muse Glimmer's allocated peak (the comment above) for micro-batches of ``rows`` x
    ``length`` on a ``card`` of that many bytes, ``free`` of them free (None, no card named: all
    the run can use), of which what grows leaves the ``headroom``; ``tables``: the head on the GPU
    for the run, else for the head's pass alone; ``two_passes``: poros.core.compute
    .glimmer_two_passes (else the down linears' outputs alone are kept)."""
    from poros.core.compute import graphs_room, head_pass_bytes

    padded = -(-length // _GRAPH_CHUNK) * _GRAPH_CHUNK
    act = (_ACT_HIDDEN * s.h + _ACT_MLP * s.mid) * 4  # one layer's, a token
    head = s.vocab * s.h * 2
    block = s.layer_bf16 / 4  # NF4, half a byte a weight; its scales stay on the GPU (below)
    # the 4-bit scales of every layer; the adapters, their gradients and Adam's two moments
    held = (head if tables else 0) + s.layers * s.layer_bf16 / 128 + rank * s.per_rank * 16
    act *= _GRAPH_STATE
    # every micro-batch's last hidden state and its gradient; the head's pass beside the last block
    # (its upload in that block's place); a block's backward beside the two on their way, one MLP
    # weight dequantized
    held += 2 * grad_accum * rows * padded * s.h * 4
    need = held + max(head_pass_bytes(s.vocab, rows * length) + (block if tables else head),
                      3 * block + s.h * s.mid * 2 + act * rows * padded)
    graphs = share = 0.0
    if card is not None and free is not None:  # as the run sizes them (RunCompute.fit_graphs)
        share = min(_GRAPH_SHARE * card, graphs_room(free, need, s.layer_bf16))
    if rows == 1 and padded <= _GRAPH_TOKENS:  # their slab, a set of graphs a 64-token length
        n = padded // _GRAPH_CHUNK
        graphs = s.layer_bf16 + act * _GRAPH_CHUNK * n * (n + 1) / 2
        if two_passes:  # one working memory for them all, and the longest's kept values and inputs
            graphs = s.layer_bf16 + (act + glimmer_kept(s, rank, padded) + 8 * s.h) * padded
        if card is not None:  # the capture that crosses their share still runs
            graphs = min(graphs, share + act * padded) if share else 0.0
    # what grows into the room update 1 left (poros.train.compute._keep_dense_blocks): one block's
    # dequantized weights (a layer that replays reads the graphs' slab, not a second copy), the
    # forward pass's frozen outputs, then whole blocks. With the two passes all of it leaves
    # _KEEP_FREE of a large card, and the graphs theirs
    kept = glimmer_kept(s, rank, padded) if two_passes else 2 * s.h
    more = s.layers * kept * grad_accum * rows * padded
    if not (graphs and two_passes):
        more += s.layer_bf16
    if card is not None and free is not None:
        if two_passes:
            headroom = max(headroom, _KEEP_FREE * card if card > _KEEP_CARD else 0.0)
            share = min(share, _GLIMMER_GRAPHS) if graphs else 0.0
        spare = free - headroom - share - need - _UPDATE_ONE_CACHED
        more = min(more, max(0.0, spare)) + min(s.layers, max(0, (spare - more) // block)) * block
    if graphs and not two_passes:
        more = max(0.0, more - s.layer_bf16)
    return max((need + graphs + more) * _GLIMMER_MARGIN, need + (_GLIMMER_SLACK if tables else 0))


# A looped decoder (Inkling 2 Mini) through its sequential visit loop, from config.json: no
# receipt sizes it. Its eager attention keeps [heads, T, T+1] fp32 softmax and [heads, T, T] bf16
# probabilities per layer, builds [T, T] masks and distances for every forward, and its relative
# bias's gather takes a deterministic sort over a [heads, T, T] index in the backward; its loss
# takes the full soft-capped fp32 logits. Measured on an RTX 4090 (update 0's allocated peak, its
# expert cache one layer; tree 97ecd703d, released experts, rank 16, 1 x 8): 6.89 GiB at 512
# tokens, 7.92 at 1,024, 11.16 at 2,048, out of memory past 25.25 at 4,096 (19.18 held, 6.07
# asked in a visit's backward) and past 22.5 at 8,192 (in the forward). Fitted, not decomposed:
# a fixed part, the expert-output reuse and the visits' saved inputs (sized), and this many bytes
# a head and query-key pair: 6.95, 8.2, 12.07 and 25.4 GiB at those lengths, 74.7 at 8,192. The
# expert cache grows into what is left after update 1 (poros.train.compute), so it is no part.
#: Looped model types (registry_type) whose runs the fit above measured: Inkling 2 Mini's.
LOOPED_MODEL_TYPES = ("inkling2_loop", "inkling2_loop_text")
_LOOPED_FIXED = int(6.2 * 2**30)
_LOOPED_SCORES = 40


def looped_estimate(s: _Sizes, *, rows: int, length: int,
                    scores: bool = True) -> Optional[float]:
    """Bytes of a looped decoder's allocated peak at a micro-batch of ``rows`` x ``length`` (the
    comment above), or None for a decoder that is not looped. ``scores`` False: without the
    eager attention's [T, T] term (the fused attention holds none; that run is not measured)."""
    if s.visits <= s.layers:
        return None
    tokens = rows * length
    reuse = s.visits * tokens * (_REUSE_HIDDEN * s.h)
    inputs = s.visits * tokens * s.h * 2
    quadratic = _LOOPED_SCORES * s.heads * rows * length**2 if scores else 0
    return float(_LOOPED_FIXED + reuse + inputs + quadratic)


def _layer_max(s: _Sizes, rows: int, length: int) -> float:
    """The largest one layer's activations (_layer_bytes), of either kind the model has."""
    return max(_layer_bytes(s, rows, length, k) for k in set(s.linear or (False,)))


# The fused head's rows a chunk (poros.core.fused.head.CHUNK_ROWS): its fp32 logits, and their
# bf16 halves (counted at fp32), live one chunk at a time.
_HEAD_CHUNK_ROWS = 1024


#: The heads a receipt keys (receipts._key_value), each with the chunk it takes: the full logits,
#: the classic loop's fused head, poros.Run's chunked head.
_HEAD_CHUNKS = {"full": None, "chunked": None, "run-chunked": 512}
#: The same heads by what they hold, least first: poros.Run's 512-row chunks, the classic loop's
#: 1,024-row chunks (with their bf16 halves), every position's logits.
_HEAD_ORDER = {"run-chunked": 0, "chunked": 1, "full": 2}


def _head_more(s: "_Sizes", tokens: int, asks: str, took: str, *, asked_tables: bool,
               had_tables: bool, asked_path: str, had_path: str, asked_loss: bool,
               had_loss: bool) -> float:
    """Bytes the asked head holds at once over the receipt's (poros.core.compute.head_holds),
    each on its own placement, at ``tokens`` a micro-batch: the most over the table dtypes a run
    may load (a receipt does not say its own), never below zero. The full logits on the
    block-major path are taken as poros.Run's driver keeps them, on either side."""
    from poros.core.compute import head_holds

    def held(head, tables, path, loss, kept, t, b):
        return head_holds(head, vocab=s.vocab, hidden=s.h, tokens=tokens,
                          capped=bool(s.softcap), table_bf16=t, bf16_values=b,
                          offloaded=not tables, uploaded=not tables and path != "sequential",
                          loss_chunked=loss, kept_logits=kept).total

    more = 0.0
    for t, b in ((True, True), (False, True), (False, False)):
        more = max(more, held(asks, asked_tables, asked_path, asked_loss,
                              asked_path != "sequential", t, b)
                   - held(took, had_tables, had_path, had_loss, had_path != "sequential", t, b))
    return float(more)


def _head_held(s: "_Sizes", rows: int, length: int, head: str) -> float:
    """What a head keyed ``head`` holds for a micro-batch beyond its weight: its buffers as its
    code holds them (poros.core.compute.head_holds; a soft cap where config.json has one, a bf16
    model's split, which holds more), never less than _head_bytes."""
    from poros.core.compute import head_holds

    if head == "full":
        old = _head_bytes(s, rows, length, fused=False)
    else:
        old = _head_bytes(s, rows, length, fused=True, chunk_rows=_HEAD_CHUNKS[head])
    h = head_holds(head, vocab=s.vocab, hidden=s.h, tokens=rows * length, capped=bool(s.softcap),
                   bf16_values=True, offloaded=False, uploaded=False)
    return max(old, float(h.vocab + h.hidden))


def _head_bytes(s: _Sizes, rows: int, length: int, fused: bool,
                chunk_rows: Optional[int] = None) -> float:
    """One micro-batch's logits with their gradient and softmax in fp32; with ``fused`` (a dense
    model's fused compute, a head with no soft cap) one chunk's, and the hidden state's gradient
    in fp32 (poros.core.fused.head.HeadCrossEntropy)."""
    tokens = rows * length
    # poros.Run's chunked head (``chunk_rows``) applies a model's own soft cap a chunk at a
    # time; the classic loop's fused head takes no soft-capped logits
    if fused and (chunk_rows or not s.softcap) and not s.experts_nf4:
        chunk = chunk_rows or _HEAD_CHUNK_ROWS  # poros.Run's head: its own chunk
        return 2 * min(tokens, chunk) * s.vocab * 4 + tokens * s.h * 4
    return 3 * tokens * s.vocab * 4


#: A config saved by the official transformers class (model_type inkling2_loop_text) words
#: Inkling 2 Mini's expert width and loop by these names; the release's config.json uses
#: intermediate_size and loop_config. Absent ones take the class's defaults.
_OFFICIAL_LOOP = (("loop_layer_index_start", 6), ("loop_layer_index_end", 18),
                  ("loop_num_passes", 3))


def _expert_width(t: dict) -> Any:
    """A MoE text config's routed expert width, by its family's name for it (MOE_FAMILIES); an
    Inkling 2 Mini config in the official class's layout names it moe_intermediate_size."""
    kind = registry_type(t)
    width = t.get(MOE_FAMILIES[kind])
    if width is None and kind in _RELEASED_STORE:
        width = t["moe_intermediate_size"]
    if width is None:
        raise KeyError(MOE_FAMILIES[kind])
    return width


#: The families whose attention's q_proj also gives its output gate (twice the query width).
_GATED_QUERY = ("qwen3_5_moe", "qwen3_5_moe_text", "qwen4_moe", "qwen4_moe_text")


def _layer_linears(model_config: Optional[dict], targets: Any
                   ) -> Optional[list[tuple[str, int, int, int]]]:
    """(group, fan in, fan out, layers) of each non-expert linear a MoE run adapts
    (``poros.moe.arch.layer_targets`` of ``targets``), from config.json; group is the part
    of a layer it sits in: "full" or "linear" attention, "hc" or "mlp". None where config.json
    does not say."""
    from poros.moe.arch import layer_targets

    names = layer_targets(targets)
    if not names:  # the experts alone: no linear beside them, config.json or not
        return []
    if not model_config:
        return None
    try:
        t = _text(model_config)
        kind = registry_type(t)
        h, layers = int(t["hidden_size"]), int(t["num_hidden_layers"])
        heads = int(t["num_attention_heads"])
        kv = int(t.get("num_key_value_heads") or heads)
        hd = max(int(t.get("head_dim") or h // heads), int(t.get("global_head_dim") or 0))
        found: list[tuple[str, str, int, int, int]] = []

        def add(group: str, name: str, fan_in: int, fan_out: int, count: int) -> None:
            if count and any(f".{name}".endswith(f".{n.rsplit('.', 1)[-1]}") for n in names):
                found.append((group, name, fan_in, fan_out, count))

        kinds = t.get("layer_types")
        linear = sum(k == "linear_attention" for k in kinds) if isinstance(kinds, list) else 0
        full = layers - linear
        if t.get("kv_lora_rank"):  # DeepSeek-V2's low-rank attention
            nope, rope = int(t["qk_nope_head_dim"]), int(t["qk_rope_head_dim"])
            v, kvr, qr = int(t["v_head_dim"]), int(t["kv_lora_rank"]), t.get("q_lora_rank")
            if qr:
                add("full", "q_a_proj", h, int(qr), full)
                add("full", "q_b_proj", int(qr), heads * (nope + rope), full)
            else:
                add("full", "q_proj", h, heads * (nope + rope), full)
            add("full", "kv_a_proj_with_mqa", h, kvr + rope, full)
            add("full", "kv_b_proj", kvr, heads * (nope + v), full)
            add("full", "o_proj", heads * v, h, full)
        else:
            add("full", "q_proj", h, heads * hd * (2 if kind in _GATED_QUERY else 1), full)
            add("full", "k_proj", h, kv * hd, full)
            add("full", "v_proj", h, kv * hd, full)
            add("full", "o_proj", heads * hd, h, full)
        if linear:  # Gated DeltaNet
            kd = int(t["linear_key_head_dim"]) * int(t["linear_num_key_heads"])
            nv = int(t["linear_num_value_heads"])
            vd = int(t["linear_value_head_dim"]) * nv
            add("linear", "in_proj_qkv", h, 2 * kd + vd, linear)
            add("linear", "in_proj_z", h, vd, linear)
            add("linear", "in_proj_b", h, nv, linear)
            add("linear", "in_proj_a", h, nv, linear)
            add("linear", "out_proj", vd, h, linear)
        for _ in range(2 if t.get("hc_count") else 0):  # Qwen4's two hyper-connections a layer
            hc, low = int(t["hc_count"]), int(t["hc_lowrank"])
            add("hc", "input_mix_weight_down", hc * h, low, layers)
            add("hc", "input_mix_weight_up", low, hc * h, layers)
            add("hc", "block_inject_weight", hc * h, hc, layers)
        sparse = len(sparse_layers(SimpleNamespace(**{**t, "num_experts": int(
            t.get("num_experts") or t.get("num_local_experts") or t.get("n_routed_experts"))})))
        mid = int(t.get("intermediate_size") or 0)
        shared = int(t.get("shared_expert_intermediate_size") or 0) or (
            int(t.get("n_shared_experts") or 0) * int(t.get("moe_intermediate_size") or 0))
        dense = (layers - sparse) + (sparse if kind in LAYER_ROUTED else 0)  # a dense mlp
        for width, count in ((shared, sparse), (mid, dense)):
            if width:
                add("mlp", "gate_proj", h, width, count)
                add("mlp", "up_proj", h, width, count)
                add("mlp", "down_proj", width, h, count)
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return [(group, fan_in, fan_out, count) for group, _, fan_in, fan_out, count in found]


def layer_lora_per_rank(model_config: Optional[dict], targets: Any = None) -> Optional[int]:
    """LoRA parameters per unit of rank of a MoE run's non-expert adapters
    (``poros.moe.arch.layer_targets`` of the run's ``lora_target_modules``: unset, the
    attention, linear attention, hyper-connection, shared-expert and dense MLP linears;
    ``"experts"``, none), from config.json: each adapted linear's in + out, every layer. Exact
    for the families Poros adapts by name (tests/moe/test_layer_adapters.py counts them on built
    models); a bound for Gemma 4's mixed attention widths. None where config.json does not say."""
    found = _layer_linears(model_config, targets)
    return None if found is None else sum(n * (i + o) for _, i, o, n in found)


def layer_lora_inputs(model_config: Optional[dict], targets: Any = None) -> Optional[int]:
    """Elements a token of the widest layer's non-expert adapters keep for their backward: each
    adapted linear's input (``poros.moe.adapters.LayerLoraLinear``; counted once per linear, a
    bound where siblings share one), held while the layer's backward runs (one layer at a
    time). None where config.json does not say."""
    found = _layer_linears(model_config, targets)
    if found is None:
        return None
    attention = max((sum(i for g, i, _, _ in found if g == kind) for kind in ("full", "linear")),
                    default=0)
    return attention + sum(i for g, i, _, _ in found if g in ("hc", "mlp"))


def _visits(t: dict, layers: int) -> int:
    """Decoder-layer calls one forward makes, from config.json: a looped decoder's
    ``loop_config`` (core_start, core_end, num_passes; Inkling 2 Mini's release), or the
    official class's ``loop_layer_index_start``, ``loop_layer_index_end`` and
    ``loop_num_passes``, adds a call per extra pass for each loop layer; any other decoder calls
    each layer once. A field that is no number raises (``_sizes``: unknown)."""
    loop = t.get("loop_config")
    if isinstance(loop, dict):
        start, end = int(loop.get("core_start", 0)), int(loop.get("core_end", 0))
        passes = int(loop.get("num_passes", 1))
    elif any(name in t for name, _ in _OFFICIAL_LOOP):
        start, end, passes = (int(t.get(name, default)) for name, default in _OFFICIAL_LOOP)
    else:
        return layers
    return layers + max(passes - 1, 0) * max(end - start, 0)


@dataclass(frozen=True)
class _Knobs:
    """What of a run's settings its peak grows with, each ordered so more holds more."""

    rows: int  # a micro-batch's
    tokens: int  # rows a step: block-major holds every micro-batch's state between blocks
    length: int
    block: int  # layers held at once: their activations and dequantized weights
    blocks: int  # the block count: the sequential loop's saved block inputs, fast's held ones
    rank: int
    dropout: bool
    tables: bool  # the embedding table and LM head on the GPU (not offloaded)
    cache: int  # a MoE block-major run's expert cache, bytes
    reuse: int = 0  # a looped decoder's expert-output reuse, where it may run, bytes
    # the sequential loop's saved block inputs in host RAM (offload_suffix_inputs_to_cpu)
    host_inputs: bool = False


def _knobs(k: dict, path: str, s: Optional[_Sizes]) -> _Knobs:
    """A receipt's key, or a request's fields, on ``path``; the block count and the expert
    cache only with sizes (else 0: nothing is grown without them)."""
    block = k["block_size"] or 1
    cache = 0
    if s is not None and k["entry"] == "moe" and path != "sequential":
        cap = _key_value(k, "expert_cache")
        # unset: efficient keeps one layer's (path_extra's); fast grows it to what its card
        # leaves (_grows_to_card), compared only with a run of that rule on the same card, so
        # its size cancels; a cap holds at most every expert
        cache = (min(int(cap * 2**30), s.experts_nf4) if cap is not None
                 else s.experts_nf4 if path == "fast" else 0)
    # the sequential loop holds one micro-batch at a time: its rows a step do not count
    tokens = 0 if path == "sequential" else k["batch"] * k["grad_accum"]
    # a looped decoder's expert-output reuse runs only where the run has measured room for it,
    # never on efficient unless an expert cache is set (poros.train.compute): counted wherever
    # it may run
    reuse = 0
    if (s is not None and k["entry"] == "moe" and s.visits > s.layers
            and (path != "efficient" or _key_value(k, "expert_cache") is not None)):
        reuse = int(s.visits * k["batch"] * k["seq_len"] * _REUSE_HIDDEN * s.h)
    return _Knobs(rows=k["batch"], tokens=tokens, length=k["seq_len"],
                  # the sequential loop saves one input per block visit: a looped decoder's
                  # visits, not its layer count
                  block=block, blocks=-(-(s.visits or s.layers) // block) if s is not None else 0,
                  rank=k["lora_rank"], dropout=k["lora_dropout"] > 0,
                  tables=not _key_value(k, "offload"), cache=cache, reuse=reuse,
                  host_inputs=bool(_key_value(k, "host_inputs")) and path == "sequential")


def _join(a: _Knobs, b: _Knobs, *, as_released: bool = False) -> _Knobs:
    """The larger of each: a run that holds at least what either holds; where the tables and the
    saved block inputs are is ``a``'s own (the request's): they move bytes off the GPU, so the
    request's choice is what it holds, and the difference may be negative (_variable's ``low``
    keeps that a bound). ``as_released``: the larger of every one, the tables too (b7df188e1)."""
    j = _Knobs(*(max(x, y) for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b))))
    if as_released:
        return j
    return dataclasses.replace(j, tables=a.tables, host_inputs=a.host_inputs)


def _variable(kn: _Knobs, s: _Sizes, path: str, fused: bool = False, *,
              low_tables: bool = False, low_inputs: bool = False,
              as_released: bool = False) -> float:
    """Bytes of a run's peak that grow with its knobs, a bound of each term (each errs high): a
    block's layers' activations of one micro-batch and their dropout draws, a block's weights
    dequantized, one micro-batch's logits with their gradient and softmax in fp32, the adapters
    with their gradients and Adam state, the adapters' A products a block's layers keep for the
    backward ([tokens, rank] fp32 for each of a layer's seven projections, the rank padded as the
    fused kernels take it), with ``fused`` (a dense model's fused compute) the most one fused call
    holds in partials at that rank or a lower one (poros.core.fused_tiles.dense_partial_bound),
    the tables on the GPU, the expert cache, the state between blocks (the sequential loop:
    one micro-batch's saved block inputs; block-major: every micro-batch's, path_extra's
    terms), and a looped decoder's expert-output reuse where it may run.

    ``low_tables`` / ``low_inputs``: the figure for the receipt a bound is taken from, where the
    request moved that term: what it surely held at its peak, the tables in host RAM nothing (the
    request's side counts the offloaded head's device copy, one fp32 table, as at the head), the
    saved block inputs in host RAM none (the request's side: the one in hand and the one on its
    way). ``as_released``: the terms as b7df188e1 bounds them (every layer's activations as one
    layer's, every saved input on the GPU, nothing for an offloaded head): a run planned at a cap
    its rows may not reach is placed as the release placed it (poros.plan.make.rows_reach)."""
    act = (kn.block * _layer_activations(kn.rows, kn.length, s.h, s.heads, s.mid) if as_released
           else _block_bytes(s, kn.block, kn.rows, kn.length, "block"))
    drop = kn.block * kn.rows * kn.length * (2 * s.h + s.heads * s.hd + s.mid) * 4 \
        if kn.dropout else 0
    one = kn.length * s.h * _BOUNDARY_BYTES
    if path == "sequential":
        state = (kn.blocks if as_released or not kn.host_inputs else 0 if low_inputs else 2
                 ) * kn.rows * one
    else:
        state = ((_HELD_PER_MICRO_BATCH + (_ON_THEIR_WAY if path == "efficient" else 0))
                 * kn.tokens * one + kn.tokens * kn.length ** 2 * 4
                 + (kn.blocks * kn.tokens * one if path == "fast" else 0))
    tokens = kn.rows * kn.length
    a_products = kn.block * 7 * tokens * pad_rank(kn.rank) * 4
    partials = (dense_partial_bound(kn.rank, tokens, s.mid, s.h)
                if fused and not s.experts_nf4 else 0)
    # an offloaded head's device copy, fp32
    head_copy = 0 if low_tables or as_released else s.vocab * s.h * 4
    # the head unchunked: receipts from trees before the chunked head bound with it
    return float(act + drop + kn.block * s.layer_bf16 + 3 * kn.rows * kn.length * s.vocab * 4
                 + kn.rank * s.per_rank * 20 + a_products + partials
                 + (s.tables if kn.tables else head_copy) + _CACHE_OVERHEAD * kn.cache + state
                 + kn.reuse)


# Margins on an upper bound from a receipt at other settings: its peak moved up to 1% between
# runs of one config (another dataset, another accumulation on the sequential loop: 32B 10.96 /
# 11.02 GiB, 7B 6.19 / 6.24), and up to 5% across cards (Qwen3-30B-A3B sequential: 8.36 GiB on an
# RTX 3090, 8.78 on an L40S); a reserved peak up to 4% between repeats (72B efficient 8x1: 13.35
# and 13.80 GiB). A reserved peak is bounded only where the activations do not grow: the
# allocator's blocks for more of them grew far past their bytes (0.5B fast 1x8 2.25 GiB reserved,
# 2x4 4.56; with PEFT's modules 4.25 and 9.12).
_SAME_GPU, _CROSS_GPU, _RESERVED = 1.01, 1.06, 1.05


def _upper(name: str, req: Request, c: dict, s: Optional[_Sizes], gpu: Optional[PlanGpu],
           lift: Optional[float], *, as_released: bool = False
           ) -> Optional[tuple[float, str, str, bool]]:
    """(an upper bound of ``req``'s ``name`` peak in GiB, how, the receipt, whether it is the
    sequential loop's plus what ``req``'s path holds on top) from cell ``c``, or None where ``c``
    bounds nothing. ``lift``: what ``req``'s block-major path holds over the sequential loop at
    its settings (path_extra, GiB), so a sequential receipt bounds it; None where config.json
    does not size it."""
    k = c["key"]
    if not (name in c["fields"] and k["quantization"] == req.quantization
            and k["entry"] == req.entry
            and (k["model"] == req.model or k["model"] in _same_shapes(req.model))):
        return None
    # a receipt bounds a run of its own attention kernel and loss, or one that holds less: the
    # math backend's [T, T] scores bound the leaner kernels, the full logits the chunked loss
    if not (req.released or holds_no_less(k, vars(req), shape=False)):
        return None  # a leaner kernel's or loss's receipt bounds no heavier run
    if _key_value(k, "looped_attention") != req.looped_attention:  # eager and fused differ
        return None
    if _key_value(k, "state") == "host" and req.state != "host":  # it held its state elsewhere
        return None
    here = gpu is not None and _norm(k["gpu"]) == _norm(gpu.name)
    reserved = name == "peak_vram_reserved"
    path = _key_path(k)
    lifted = path == "sequential" and req.path != "sequential"
    if (reserved and not here) or (path != req.path and not lifted) or (lifted and lift is None):
        return None
    # an expert cache grown to its card (_grows_to_card) bounds, and is bounded by, only a run
    # that grows it by the same rule on the same card: elsewhere it is another size
    grows = _grows_request(req)
    if (_grows_to_card(k) or grows) and not (_grows_to_card(k) and grows and here):
        return None
    # on its card: a run with more free VRAM than the receipt's grows a larger cache
    growth = _card_growth(c, gpu, s) if _grows_to_card(k) else 0.0
    if growth is None:
        return None
    if (s is None and not lifted and req.path != "sequential"
            and (req.expert_cache, req.dequant_cache) != (_key_value(k, "expert_cache"),
                                                          _key_value(k, "dequant_cache"))):
        return None  # caches sized by config.json alone
    if (req.entry == "dense" and req.path != "sequential" and not lifted
            and not _cap_le(req.dequant_cache, _key_value(k, "dequant_cache"))):
        return None
    if reserved:  # its load path and self-check left at least as much cached
        load, asked = k["load_strategy"], req.load_strategy
        same_load = (_LOAD_ORDER[load] >= _LOAD_ORDER[asked]
                     if load in _LOAD_ORDER and asked in _LOAD_ORDER else load == asked)
        if not same_load or (req.selfcheck and k["selfcheck"] is not True):
            return None
    i, factor, said = int(reserved), 1.0, []
    if req.entry == "dense" and _key_value(k, "fused_compute") != req.fused_compute:
        r = (_FUSED_OVER_PEFT if req.fused_compute else _PEFT_OVER_FUSED)[i]
        factor *= r
        said.append(f"x {r}, its {'PEFT modules' if req.fused_compute else 'fused compute'} "
                    f"as the {'fused compute' if req.fused_compute else 'PEFT modules'}")
    if req.entry == "moe" and _key_value(k, "moe_compute") != req.moe_compute:
        r = (_MOE_FUSED_OVER_REF if req.moe_compute == "fused" else _MOE_REF_OVER_FUSED)[i]
        factor *= r
        said.append(f"x {r}, its {_key_value(k, 'moe_compute')} expert compute as the "
                    f"{req.moe_compute}")
    if req.entry == "moe" and (req.batch, req.grad_accum) != (k["batch"], k["grad_accum"]):
        factor *= _MOE_SPLIT[i]
        said.append(f"x {_MOE_SPLIT[i]}, its split {k['batch']}x{k['grad_accum']} as "
                    f"{req.batch}x{req.grad_accum}")
    have = _knobs(k, req.path if lifted else path, s)
    asked = _knobs(vars(req), req.path if lifted else path, s)
    if as_released:  # the release's knobs: no saved inputs in host RAM among them
        have, asked = (dataclasses.replace(x, host_inputs=False) for x in (have, asked))
    else:  # both sides in physical rows a pass: a pair's chosen and rejected are two
        if req.pair:
            asked = dataclasses.replace(asked, rows=2 * asked.rows, tokens=2 * asked.tokens)
        if _key_value(k, "pair"):
            have = dataclasses.replace(have, rows=2 * have.rows, tokens=2 * have.tokens)
    want = _join(asked, have, as_released=as_released)
    if lifted:  # the sequential loop keeps no expert cache: the request's is all to add
        have = dataclasses.replace(have, cache=0)
    grown = 0.0
    if want != have:
        if s is None:
            return None
        moved = [f.name for f in dataclasses.fields(_Knobs)
                 if getattr(want, f.name) != getattr(have, f.name)]
        if reserved and {"rows", "tokens", "length"} & set(moved):
            return None
        fused = req.entry == "dense" and req.fused_compute  # the compute the request runs
        grown = (_variable(want, s, path, fused, as_released=as_released)
                 - _variable(have, s, path, fused, low_tables=want.tables != have.tables,
                             low_inputs=want.host_inputs != have.host_inputs,
                             as_released=as_released)) / 2**30
        # the allocator's rounding grows a reserved peak over bytes added, never over bytes moved
        # off the GPU (the tables, the saved inputs): those come off as they are
        grown *= _RESERVED_SLACK if reserved and grown > 0 else 1
        said.append(f"+ {grown:.2f} GiB for {', '.join(moved)} (config.json)")
    took, asks = _key_value(k, "head"), req.head
    if not as_released and asks in _HEAD_CHUNKS and took in _HEAD_CHUNKS and asks != took:
        # another head than the receipt's. Where poros.Run's chunked head is one of the two (a
        # shape no calibration covers): what each holds at once on its own placement
        # (poros.core.compute.head_holds: its kernel, its table offloaded or not, uploaded on
        # block-major), at this run's rows, the order of the two being their bytes. Between the
        # classic loop's chunks and the full logits, whose receipts are the measured runs: the
        # chunks hold less, as those runs measured, and the full logits asked of a chunked
        # receipt add their difference. With no sizes the order is not known: no bound. (One
        # head on another placement is the path's and the tables' terms above.)
        if s is None:
            if "run-chunked" in (asks, took) or _HEAD_ORDER[asks] > _HEAD_ORDER[took]:
                return None
            more = 0.0
        elif "run-chunked" in (asks, took):
            more = _head_more(s, want.rows * want.length, asks, took,
                              asked_tables=asked.tables, had_tables=have.tables,
                              asked_path=req.path, had_path=path,
                              asked_loss=req.loss == "chunked",
                              had_loss=_key_value(k, "loss") == "chunked") / 2**30
        elif _HEAD_ORDER[asks] > _HEAD_ORDER[took]:
            more = (_head_held(s, want.rows, want.length, asks)
                    - _head_held(s, want.rows, want.length, took)) / 2**30
        else:
            more = 0.0
        if more > 0:
            if reserved:
                return None
            grown += more
            said.append(f"+ {more:.2f} GiB for the {asks} head of "
                        f"{want.rows * want.length:,} tokens over its {took} head")
    margin = _RESERVED if reserved else _SAME_GPU if here else _CROSS_GPU
    value = c["fields"][name]["value"] * factor * margin + grown
    said.append(f"x {margin}" + ("" if here else f", measured on {k['gpu']}"))
    if growth:
        value += growth
        said.append(f"+ {growth:.2f} GiB of expert cache {_card_free(gpu)} GiB free grows "
                    f"beyond its run's {c['fields']['vram_budget']['value']} GiB")
    if lifted:
        value += lift
        said.append(f"+ {lift:.2f} GiB the {req.path} path holds on top")
    whose = f" ({k['model']}'s, the same shapes)" if k["model"] != req.model else ""
    loop = ", the sequential loop's," if lifted else ""
    return (value, " ".join([f"{c['id']}'s peak{whose}{loop}", *said]),
            c["fields"][name]["receipt"], lifted)


def _nf4_host_floor(cfg: "PorosConfig", entry: Optional[str],
                    s: Optional[_Sizes]) -> Optional[float]:
    """A floor of a dense NF4 CUDA run's host RAM (GiB, rounded down): blockwise residency keeps
    the frozen decoder layers in host RAM between their visits, 33/64 bytes a weight in NF4 with
    its double-quantized scales (the layers config.json sizes; the tables and buffers come on
    top). None where it does not apply: a MoE run (its stores size it), blocks kept on the GPU
    (resident_blocks), or no config.json sizes."""
    if entry != "dense" or s is None or s.experts_nf4:
        return None
    if getattr(cfg, "resident_blocks", 0) or getattr(cfg, "store", "ram") == "ssd":
        return None  # kept on the GPU, or on the SSD (store: ssd)
    return math.floor(s.layers * (s.layer_bf16 // 2) * 33 / 64 / 2**30 * 100) / 100


def dense_store_bytes(s: _Sizes) -> int:
    """Disk a dense model's SSD store takes (poros.sss.dense): every decoder layer's weights in
    NF4, half a byte a weight in a 4 KiB-padded slab (each tensor 512-byte aligned), and their
    quantization states, a 64th of a byte a weight (33/64 bytes a weight over both files)."""
    return 4096 + sum(-(-(w // 2 + 8 * 512) // 4096) * 4096 + w // 64
                      for w in s.layer_weights or (s.layer_bf16 // 2,) * s.layers)


def dense_ssd_host_ram(cfg: "PorosConfig", s: _Sizes, ram: Figure) -> Figure:
    """Peak host RAM of a dense NF4 run on the SSD store: the RAM store's with its frozen layers
    (half a byte a weight: their quantization states stay on the GPU on either store) replaced
    by the read ring (at most ``sss_ram``) and the host cache
    (``store_options: {cache: ...}``); without a RAM-store figure, the ring, the cache, the
    tables where they are offloaded, one checkpoint shard and the process."""
    layers = s.layers * (s.layer_bf16 // 2) * 32 / 64
    slab = -(-(s.layer_bf16 // 4 + 8 * 512) // 4096) * 4096
    ring = min(cfg.sss_ram, _SSD_RING_SLABS * slab)
    cache = min(ssd_cache_bytes(cfg.store_options), int(layers))
    held = f" and the {cache / 2**30:.2f} GiB host cache" if cache else ""
    if ram.value is not None:
        value = max(ram.value - layers / 2**30, _PROCESS_GIB) + (ring + cache) / 2**30
        return Figure(value=_ceil1(value), unit="GiB", source="estimated", receipt=ram.receipt,
                      method=f"the RAM store's peak with its {layers / 2**30:.1f} GiB of frozen "
                      f"layers in NF4 replaced by the {ring / 2**30:.2f} GiB read ring "
                      f"(sss_ram){held}")
    tables = s.tables / 2 if cfg.offload_embeddings_and_head else 0  # kept bf16 in host RAM
    if tables:
        held += f", the {tables / 2**30:.2f} GiB tables (offload_embeddings_and_head)"
    value = (ring + cache + tables) / 2**30 + _SHARD_GIB + _PROCESS_GIB
    return Figure(value=_ceil1(value), unit="GiB", source="estimated", receipt="config.json",
                  method=f"the {ring / 2**30:.2f} GiB read ring (sss_ram){held}, one "
                  f"{_SHARD_GIB:.2f} GiB checkpoint shard and {_PROCESS_GIB} GiB for the process; "
                  "the frozen layers stay on the SSD")


def dense_ssd_s_per_step(cfg: "PorosConfig", s: _Sizes, probe, ram: Figure
                         ) -> tuple[Figure, Optional[str]]:
    """Seconds per step with a dense model's layers on an SSD: the RAM store's + the layers'
    NF4 bytes read twice (the forward, and the backward's recompute) / the probed bandwidth:
    once an update block-major, once a micro-batch on the sequential loop. The reads overlap
    the compute only in part, so the two add: an upper bound."""
    micro = 1 if trains_block_major(cfg) else cfg.gradient_accumulation_steps
    host = min(ssd_cache_bytes(cfg.store_options), dense_store_bytes(s))
    streamed = max(2 * s.layers * (s.layer_bf16 // 4) - 2 * host, 0) * micro
    disk = streamed / probe.bandwidth
    how = "an update, block-major" if micro == 1 else f"x {micro} micro-batches"
    method = (f"RAM-store s/step + {streamed / 1e9:.1f} GB streamed per step (the layers in NF4 "
              f"twice {how}) / {probe.bandwidth / 1e9:.2f} GB/s probed = {disk:.1f} s")
    if ram.value is None:
        return Figure(value=round(disk, 1), unit="s", source="estimated", receipt=_PROBE_RECEIPT,
                      method=method + "; no RAM-store receipt, so this is the disk floor"), "disk"
    bound = "disk" if disk > ram.value else "compute"
    return Figure(value=round(disk + ram.value, 1), unit="s", source="estimated",
                  receipt=ram.receipt or _PROBE_RECEIPT, method=method), bound


def _unknown(unit: str, why: str) -> Figure:
    return Figure(value=None, unit=unit, source="unknown", why=why)
