"""Block-major accumulation: an update's micro-batches through the frozen blocks block by block.

The sequential loop runs one micro-batch through every block, then the next. Block-major runs
block 0 for every micro-batch, then block 1, and so on, in the forward and again (blocks
reversed) in the backward, so each frozen block streams to the GPU once a pass for all of them
instead of once per micro-batch: 2·P bytes an update instead of 2·G·P. The ops are the
sequential loop's, micro-batch by micro-batch: the same no-grad block forward, the same
rematerializing backward from each block's saved input (``autograd.grad``), the same head loss
(``/ G``, or the caller's own), and adapter gradients summed in micro-batch order 0..G-1, so
the update is the sequential loop's bit for bit. Dropout too: every forward and recompute
starts from the random state the sequential loop gives it (``UpdateRng``: a dense model's walk
of that loop's stream, a MoE model's keyed states; poros.core.sequential_rng).

``rng_for`` says whether an update runs here (and gives its random states); ``update`` runs one.
The trainer's classic loop and ``poros.Run`` both take this one driver. Both loops give the same
update at any number of micro-batches, so which runs is a matter of speed: block-major, where it
can. At one micro-batch it streams what the sequential loop streams but skips the per-layer
recompute inside a block, and is no slower (Qwen2.5-7B NF4 on an RTX 4090, 512 tokens, one
micro-batch a step: 3.05 s a step against the sequential loop's 3.81 s at 8 rows, 0.64 against
0.65 s at 1; docs/validation/block-major-dropout), for a higher peak at these sizes.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional

import torch

from poros.core.blockwise import _collect_block_trainable_params
from poros.core.config import train_path
from poros.core.errors import PorosConfigError
from poros.core.sequential_rng import SequentialRng, UnknownDraw, UpdateRng, block_draws
from poros.moe.batching import BatchState

if TYPE_CHECKING:  # pragma: no cover
    from poros.train.trainer import PorosTrainer

logger = logging.getLogger("poros.train.trainer")

Batch = Dict[str, torch.Tensor]
HeadFn = Callable[[torch.Tensor], torch.Tensor]

# Blocks of work the host may have queued on the GPU past the one it is running. Unpaced, the
# host ran as far ahead as CUDA's launch queue let it (about 17 of a 72B update's 80 blocks),
# and every queued block held its weights (prefetch stream) and its inputs (record_stream) in
# memory the allocator could not hand out again until the GPU got there: 9 of the 24 GB it
# reserved for an 11 GB peak (path: efficient, RTX 4090). Two keep the GPU fed: a block is far
# more GPU time than host time to queue. Host-side waits only: the GPU runs the same work in
# the same order on the same streams.
_BLOCKS_AHEAD = 2
# Blocks before the end of the forward at which an offloaded LM head starts crossing: its
# page-locked copy (72B: 2.3 GiB, ~0.1 s on PCIe beside the blocks' own weights) is then done by
# the head phase. Started with the forward it would hold the forward's peak up too.
_HEAD_LEAD = 4
#: the longest rows whose micro-batches _pack runs as one (measured at 1,024 tokens; at 2,048 a
#: micro-batch's rows fill the GEMMs already, and one layer's saved activations would be G times)
PACK_MAX_LENGTH = 1024



def moe_batch(trainer) -> BatchState:
    """The trainer's MoE batching state (poros.moe.batching), made on first use."""
    state = trainer._moe_batch
    if state is None:
        state = trainer._moe_batch = BatchState()
    return state

def _shape(batch: Batch) -> tuple[int, int]:
    """A micro-batch's (rows, padded length)."""
    ids = batch.get("input_ids")
    if ids is None:
        ids = batch["inputs_embeds"]
    return int(ids.shape[0]), int(ids.shape[1])


def positions(batch: Batch) -> int:
    """The positions a micro-batch's forward runs (rows x length, padding included): each of its
    LoRA dropouts draws over this many times the layer's input width."""
    ids = batch.get("input_ids")
    if ids is not None:
        return int(ids.numel())
    embeds = batch["inputs_embeds"]
    return int(embeds.numel() // embeds.shape[-1])


def _blocks(trainer: "PorosTrainer") -> Optional[Any]:
    """The BlockManager block-major walks: the dense engine's, or the one a ``poros.moe`` model
    streams its dense blocks with; None where no block streams here."""
    if trainer.block_manager is not None:
        if trainer._sss_source is not None and trainer._metal:  # a Mac's SSD store: its own loop
            return None
        return trainer.block_manager
    return trainer._moe_block_manager()


def rng_for(trainer: "PorosTrainer", micro_batches: int) -> Optional[UpdateRng]:
    """The random states of an update of ``micro_batches`` run block-major here, or None where
    it runs sequentially: a sequential path, the Mac (its own loop), no streamed blocks, or a run
    block-major gave up on (``update``). The one place an
    update's loop is decided; both loops are exact at any ``micro_batches``, so a choice by it
    is one of speed alone."""
    cfg = trainer.config
    if (train_path(cfg) == "sequential" or trainer.device.type == "mps"
            or trainer._block_major_off):
        return None
    if getattr(trainer.model, "poros_visits", False):  # its own loop: poros.train.visit_major
        from poros.core import config as core_config

        if not core_config.VISIT_MAJOR_ENABLED:  # off in this release (poros.core.config)
            return None
        from poros.train import visit_major

        return trainer.keyed_rng if visit_major.runs(trainer, micro_batches) else None
    bm = _blocks(trainer)
    if bm is None:
        return None
    if trainer.keyed_rng is not None:
        return trainer.keyed_rng
    try:
        draws = _block_draws(trainer, bm)
    except UnknownDraw as exc:
        _give_up(trainer, exc)
        return None
    return SequentialRng(trainer.device, draws, trainer._rng_memo)


def _block_draws(trainer: "PorosTrainer", bm: Any) -> List[Any]:
    """``block_draws`` of every block, walked once a run (the blocks' modules and dropouts stay
    as they are between updates; 27B: a walk of ~10,000 modules, ~40 ms of host time an update
    with the GPU idle)."""
    key = (id(bm), bm.num_blocks, bool(getattr(trainer.model, "training", True)))
    memo = getattr(trainer, "_block_draws_memo", None)
    if memo is None or memo[0] != key:
        draws = [block_draws(bm.get_block_modules(b)) for b in range(bm.num_blocks)]
        memo = trainer._block_draws_memo = (key, draws)
    return memo[1]


def _give_up(trainer: "PorosTrainer", exc: UnknownDraw) -> None:
    trainer._block_major_off = True
    logger.warning("%s This update and the rest of the run train sequentially: the same update, "
                   "each block streamed once per micro-batch.", exc.info.message)


def update(trainer: "PorosTrainer", batches: List[Batch], rng: UpdateRng,
           head_fns: Optional[List[HeadFn]] = None) -> Optional[List[torch.Tensor]]:
    """One update's micro-batches, block-major. Returns their losses (detached; the caller sums
    them), or None where a draw the walk cannot follow stopped it before anything was applied:
    the generators are back where it started, and the caller runs it sequentially (as every
    later update, ``rng_for``); once a group of micro-batches has left gradients, the draw is
    raised. The generators then hold what the sequential loop leaves. A decoder that runs as
    visits takes its own visit-major order (poros.train.visit_major)."""
    if getattr(trainer.model, "poros_visits", False):
        from poros.train import visit_major

        return visit_major.update(trainer, batches, rng, head_fns)
    shapes = [_shape(b) for b in batches]
    trainer._packed_micro_batches = _packs(trainer, batches)
    if trainer._packed_micro_batches:  # the layers see one micro-batch of all their rows
        trainer.compute.note(packed_micro_batches=True)
        from poros.core.fused import layer_graphs

        layer_graphs.clear_held_out()  # no packed layer runs from a graph (1.2 GiB)
        shapes = [(sum(r for r, _ in shapes), max(n for _, n in shapes))]
    trainer.compute.dense_fits(shapes)  # a dense model's kept blocks
    losses: List[torch.Tensor] = []
    try:
        with _moe_scope(trainer, batches) as is_moe, _hf_checkpointing_off(trainer.model):
            for gs in _spans(trainer, batches, head_fns):
                if (keep := getattr(trainer, "_frozen_keep", None)) is not None:
                    keep.rest = sum(math.prod(s) for g, s in enumerate(shapes) if g not in gs)
                losses += _drive(trainer, batches[gs.start:gs.stop], rng, head_fns and
                                 head_fns[gs.start:gs.stop], is_moe, len(batches))
            if not is_moe:  # a dense model's: what stays on the GPU (poros.train.compute)
                trainer.compute.dense_update(shapes)
    except UnknownDraw as exc:
        rng.rewind()
        _land_head_upload(trainer)
        trainer.head.weight_device = None
        if losses:  # a group went back and left its gradients: broken, not run again
            trainer._block_major_off = True
            raise
        _give_up(trainer, exc)
        return None
    except BaseException:
        rng.rewind()  # nothing to check on the way out: the update failed
        _land_head_upload(trainer)
        raise
    finally:
        for kept in (getattr(trainer, name, None) for name in ("_frozen_keep", "_down_keep")):
            if kept is not None:
                kept.clear()
    rng.finish()
    trainer._ran_loop(block_major=True)
    return losses


def _accumulate(params: List[torch.Tensor], grads: Any) -> None:
    """Each gradient into its parameter's ``.grad``: the first one taken as it is, later ones
    added in place, the adds of matching dtype and device in one ``_foreach_add_`` (the same
    elementwise add as ``add_``: one launch for a block's adapters instead of one each)."""
    into: List[torch.Tensor] = []
    adds: List[torch.Tensor] = []
    for param, grad in zip(params, grads):
        if grad is None:
            continue
        grad = grad.detach()
        if param.grad is None:
            param.grad = grad
        elif param.grad.dtype == grad.dtype and param.grad.device == grad.device:
            into.append(param.grad)
            adds.append(grad)
        else:
            param.grad.add_(grad)
    if into:
        torch._foreach_add_(into, adds)


def _keeping() -> Any:
    """A block's rematerialization, whose backward follows at once: its linear-attention kernel
    calls keep their last window's forward for that backward (poros.core.linear_attention
    .keeping_forward; the same values, less work). Nothing where that module is not loaded."""
    import sys

    la = sys.modules.get("poros.core.linear_attention")
    return la.keeping_forward() if la is not None else contextlib.nullcontext()


def _land_head_upload(trainer: "PorosTrainer") -> None:
    """An update given up while the offloaded head's copy was in flight: let the copy land (the
    compute stream waits on it) before its device buffer can be freed and reused."""
    upload, trainer.head.upload_pending = trainer.head.upload_pending, None
    if upload is not None:
        try:
            trainer.head.end_upload(upload)
        except BaseException:  # noqa: BLE001 -- the update's own error is the one raised
            pass


@contextlib.contextmanager
def _hf_checkpointing_off(model: Any) -> Iterator[None]:
    """HF's per-layer gradient checkpointing off inside the update. PEFT's
    prepare_model_for_kbit_training turns it on, so every decoder layer called inside the
    block's own rematerialization would run forward a second time inside ``autograd.grad``
    (4 forwards per layer per micro-batch instead of 3; on 72B 17,920 4-bit matmuls an update).
    The block's recompute already holds what it needs: with it off a block's backward holds the
    activations of its layers for one micro-batch (block_size 1: one layer's). Kept on, the
    efficient path ran 26-30% slower at 7B and 32B
    (docs/validation/block-major-dropout/). Restored afterwards."""
    mods = model.__dict__.get("_poros_gc_modules")  # the modules that have the flag, found once
    if mods is None:
        mods = model._poros_gc_modules = [m for m in model.modules()
                                          if hasattr(m, "gradient_checkpointing")]
    flipped = [m for m in mods if getattr(m, "gradient_checkpointing", False) is True]
    for m in flipped:
        m.gradient_checkpointing = False
    try:
        yield
    finally:
        for m in flipped:
            m.gradient_checkpointing = True


@contextlib.contextmanager
def _moe_scope(trainer: "PorosTrainer", batches: List[Batch]) -> Iterator[bool]:
    """For a ``poros.moe`` model (yields True; a dense one: False, nothing set up): the driver
    walks the BlockManager its dense blocks stream with, so a block's dense weights move once a
    pass, and a MoE layer's experts are ensured once a pass for the union of the micro-batches'
    routes, each layer keeping one rematerializable output per micro-batch (forward order =
    backward order). Expert adapter grads accumulate in ``_ManagedExpertFunction.backward``, in
    micro-batch order. The head is the model's own HF loss, what its sequential loop runs."""
    if trainer.block_manager is not None:
        yield False
        if trainer._sss_source is not None:  # a dense model's SSD store: one schedule an update
            trainer._sss_after_pass()
        return
    from poros.moe.modules import ManagedMoeBlock
    from poros.moe.store import EXPERT_DQ_CACHE

    bm = trainer._moe_block_manager()
    model = trainer.model
    assert bm is not None and model is not None
    text = getattr(model.config, "get_text_config", lambda: model.config)()
    if getattr(text, "output_router_logits", False):
        raise PorosConfigError(
            "block-major accumulation does not train a MoE model's router aux loss "
            "(output_router_logits).",
            remediation="Set path: sequential for this model.",
        )
    if (trainer._prefetch_stream is None and trainer.config.enable_prefetch
            and trainer.device.type == "cuda"):
        trainer._prefetch_stream = torch.cuda.Stream(device=trainer.device)
    saved = (trainer.block_manager, trainer.block_trainable_params)
    trainer.block_manager = bm
    block_params, static = trainer._partition_trainable_parameters_by_block()
    if static:
        trainer.block_manager, trainer.block_trainable_params = saved
        raise RuntimeError("block-major MoE: trainable params outside the streamed blocks: "
                           + ", ".join(n for n, _ in static[:5]))
    trainer.block_trainable_params = block_params
    managed = [m for m in model.modules() if isinstance(m, ManagedMoeBlock)]
    shapes = [_shape(b) for b in batches]
    # sized on the update before, through its optimizer step; one beyond the full shape drops it
    trainer.compute.cache_before_update(model, shapes)
    for m in managed:
        m.remat_slots = len(batches)
    EXPERT_DQ_CACHE.enabled = True
    from poros.moe.qwen4 import layer_graphs

    try:
        with layer_graphs.scope(trainer, bm, shapes):
            yield True
    finally:
        EXPERT_DQ_CACHE.enabled = False
        EXPERT_DQ_CACHE.clear()
        moe_batch(trainer).reset()
        if not trainer._moe_dq_logged:
            trainer._moe_dq_logged = True
            # a diagnostic, not a warning: in the debug log, never on a run's screen
            logger.info("block-major MoE expert dequant cache after update 1: hits %d "
                        "misses %d", EXPERT_DQ_CACHE.hits, EXPERT_DQ_CACHE.misses)
        for m in managed:
            m.remat_slots = 1
            m._remat_cache = None
            m._fwd_counts = None
        trainer.block_manager, trainer.block_trainable_params = saved
        if trainer._sss_source is not None:
            trainer._sss_after_pass()  # one replayable schedule per update
        # Either store: size the device expert cache to what fits once update 1 and its
        # optimizer step are measured (poros.train.compute) -- otherwise every MoE layer's
        # experts are copied host->device again on every pass (py-spy: ~25% of a Qwen3-30B-A3B
        # update). Decides when bytes move, never which.
        trainer.compute.cache_after_update(model, shapes)


def _overlaps_backward(trainer: "PorosTrainer", G: int, is_moe: bool) -> bool:
    """Whether the backward runs a block's rematerialization while the block after it runs its
    ``autograd.grad`` (``_backward_overlapped``): one micro-batch of a MoE model on CUDA, with no
    dropout (nothing random in either), ``POROS_BACKWARD_OVERLAP`` not 0."""
    import os

    from poros.moe.qwen4 import layer_graphs

    # a Qwen4 layer's backward through its graphs is a short host walk: nothing to hide
    return (G == 1 and is_moe and trainer.device.type == "cuda" and not layer_graphs.active()
            and not float(getattr(trainer.config, "lora_dropout", 0.0) or 0.0)
            and not getattr(trainer.model, "poros_visits", False)
            and os.environ.get("POROS_BACKWARD_OVERLAP", "1").strip() != "0")


def _backward_overlapped(trainer, bm, num_blocks, boundary, attn, pos, grad_hidden, rng, _load,
                         _dec, _pace, offl, pending, host_b, cache_scope) -> None:
    """The backward of one micro-batch, a block's ``autograd.grad`` on a worker thread while the
    host rematerializes the block before it: the same ops on the same inputs (a block's
    rematerialization reads only its saved input and weights, never the block after it's
    gradient), queued from two threads on the same stream, so each kernel reads what it read
    before and writes the same bits; the gradients are taken, accumulated and the block released
    in block order, as before. A block's backward is the host's longest work, a Python-heavy
    walk of its graph, and the rematerialization the next longest: one hides most of the other.
    When work is queued changes, never what or in which order it reads."""
    from concurrent.futures import ThreadPoolExecutor

    pool = getattr(trainer, "_backward_pool", None)
    if pool is None:
        pool = trainer._backward_pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="poros-backward")
    dev = trainer.device

    def grad(out, inputs, grad_out):
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        return torch.autograd.grad(out, inputs, grad_outputs=grad_out, retain_graph=False,
                                   create_graph=False, allow_unused=True)

    prev = None  # (future, block id, its trainable params)

    def finish(item) -> None:
        future, block_id, params = item
        try:
            grads = future.result()
            grad_hidden[0] = grads[0]
            _accumulate(params, grads[1:])
            del grads
            boundary[0].pop()  # this block's input is consumed
            moe_batch(trainer).layer_done(bm.get_block_modules(block_id), -1)
        finally:
            moe_batch(trainer).end_backward(bm.get_block_modules(block_id))
            bm.release_block(block_id)
        _pace()

    try:
        for block_id in reversed(range(num_blocks)):
            params = _collect_block_trainable_params(trainer, block_id)
            _load(block_id, block_id - 1 if block_id > 0 else None)
            if offl is not None:
                if block_id in pending[0]:
                    boundary[0][block_id] = offl.ready(pending[0].pop(block_id))
                if block_id - 1 in host_b[0]:  # one block ahead, on its own stream
                    pending[0][block_id - 1] = offl.fetch(host_b[0].pop(block_id - 1))
            with cache_scope():
                moe_batch(trainer).backward(bm.get_block_modules(block_id), grad_hidden)
                trainer._record_remat_event("bm_backward", block_id)
                rng.set(0, block_id)  # the masks its forward drew
                with torch.enable_grad(), trainer._remat_scope(block_id):
                    remat_input = boundary[0][block_id].detach().requires_grad_(True)
                    remat_output = trainer._forward_block_layers(
                        block_id, remat_input, attn[0], pos[0], checkpoint=False,
                        dec=_dec(0, remat_input),
                    )
            if prev is not None:  # the block after this one: its gradient is this one's input
                item, prev = prev, None
                finish(item)
            prev = (pool.submit(grad, remat_output, [remat_input, *params], grad_hidden[0]),
                    block_id, params)
            del remat_output, remat_input
    finally:
        if prev is not None:
            finish(prev)


def _packs(trainer: "PorosTrainer", batches: List[Batch]) -> bool:
    """Whether an update's G micro-batches run the decoder layers as one (``_pack``): a Muse
    Glimmer's fused layers (each row runs as its micro-batch would alone, the adapters per
    micro-batch, the frozen GEMMs over all rows with a row's bits the same at any row count:
    ``poros.core.fused.fixed_gemm``), more than one micro-batch, nothing random in them (no
    dropout), micro-batches of one row each, not all of one length (their padding mask says they
    are micro-batches), rows of at most PACK_MAX_LENGTH tokens, all of them padded to the longest
    within the rows the fixed GEMMs were checked at (what the packed block inputs hold too), no
    positions of the caller's (they may start a document over within a row), no padding in a
    micro-batch's own mask (alone, it runs at another length), and no gradient of an
    earlier call pending (each micro-batch's is added to it in turn). On with
    ``POROS_PACK_MICRO_BATCHES=1`` (the same bits on every path, packed or not, the frozen GEMMs
    pinned: ``poros.core.fused.pin_gemms``): less VRAM, a little slower."""
    import os

    from poros.core.fused import GLIMMER_LAYERS, fixed_gemm, fixed_gemms, layer_graphs

    if os.environ.get("POROS_PACK_MICRO_BATCHES", "0").strip() != "1":
        return False  # first: a mask read below waits for the GPU
    cfg = trainer.config
    shapes, chunk = [_shape(b) for b in batches], layer_graphs.CHUNK
    longest = -(-max(n for _, n in shapes) // chunk) * chunk
    return (len(shapes) > 1 and trainer.device.type == "cuda"
            and all(r == 1 for r, _ in shapes) and len({n for _, n in shapes}) > 1
            and len(shapes) * longest <= max(fixed_gemm.CHECK_ROWS)
            and all(b.get("position_ids") is None for b in batches)
            and all(m is None or (m.dim() == 2 and bool(m.all()))
                    for m in (b.get("attention_mask") for b in batches))
            and all(p.grad is None for p in trainer.trainable_parameters)
            and not float(getattr(cfg, "lora_dropout", 0.0) or 0.0)
            and int(cfg.max_seq_length) <= PACK_MAX_LENGTH
            and fixed_gemms(trainer.model)
            and layer_graphs.takes_rows(trainer._get_decoder_backbone())
            and any(type(m).__name__ in GLIMMER_LAYERS
                    and "_poros_orig_forward" in vars(m) for m in trainer.model.modules()))


def _pack(trainer: "PorosTrainer", boundary: List[List[torch.Tensor]], attn: List[Any],
          pos: List[Any], is_moe: bool) -> Optional[Callable[[torch.Tensor, int], torch.Tensor]]:
    """Where ``_packs``: the micro-batches' embeddings, padding masks and positions as one
    right-padded micro-batch (their rows in order, each padded to the longest), in place in
    ``boundary[0]``, ``attn[0]``, ``pos[0]``; returns how to take micro-batch g's rows of a packed
    tensor. None where it does not pack (nothing changed)."""
    from poros.core.fused import layer_graphs

    if is_moe or not trainer._packed_micro_batches:
        return None
    G = len(boundary)
    hs = [b[0] for b in boundary]
    S = max(h.shape[1] for h in hs)
    starts = [0]
    for h in hs:
        starts.append(starts[-1] + h.shape[0])

    def padded(t: torch.Tensor, fill: Any) -> torch.Tensor:
        return torch.nn.functional.pad(t, (0, 0, 0, S - t.shape[1]) if t.dim() == 3
                                       else (0, S - t.shape[1]), value=fill)

    masks = [a if a is not None else torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
             for a, h in zip(attn, hs)]
    boundary[0] = [torch.cat([padded(h, 0.0) for h in hs])]
    attn[0] = torch.cat([padded(m, False) for m in masks])
    setattr(attn[0], layer_graphs.MICRO_BATCHES, True)  # its rows are micro-batches
    pos[0] = torch.cat([padded(p, 0) for p in pos])
    lengths = [h.shape[1] for h in hs]
    for g in range(1, G):
        boundary[g].clear()

    def rows(t: torch.Tensor, g: int) -> torch.Tensor:
        return t[starts[g]:starts[g + 1], :lengths[g]]

    return rows


def _spans(trainer: "PorosTrainer", batches: List[Batch],
           head_fns: Optional[List[HeadFn]] = None) -> List[range]:
    """The micro-batches that go forward, through the head and back together (``_drive``), in
    order: all of them, or a few at a time where the values kept for the rematerialization are then
    those of few (poros.core.fused.frozen_keep; nothing random in them, so a span is what the
    whole update runs of its micro-batches). A caller's own loss may draw random numbers, which
    stops an update: all of them, so no gradient is there yet when it does. All of them on path
    fast too, whose block inputs wait on the GPU, whichever go together."""
    cfg = getattr(trainer, "config", None)
    if (len(batches) < 2 or trainer._packed_micro_batches or getattr(cfg, "path", "") == "fast"
            or not all(getattr(head, "own_loss", False) for head in head_fns or ())
            or getattr(cfg, "offload_embeddings_and_head", False)
            or float(getattr(cfg, "lora_dropout", 0.0) or 0.0)):
        return [range(len(batches))]
    return trainer.compute.dense_spans([_shape(b) for b in batches])


def _drive(trainer: "PorosTrainer", batches: List[Batch], rng: UpdateRng,
           head_fns: Optional[List[HeadFn]], is_moe: bool, of: int) -> List[torch.Tensor]:
    """The update itself, or its part of ``batches`` (``of``: the update's micro-batches): every
    block's forward for all G of them, the head per micro-batch, then every block's
    rematerializing backward for all of them, blocks reversed.

    It prefetches the next block on the prefetch stream while the current one computes (INV-2
    is load_block_for_inference's record_stream), keeps HF's mask and rotary per micro-batch for
    every block, may keep each block's inputs in host RAM (``path: efficient``) and one block's
    dequantized NF4 weights for all its micro-batches (``nf4_dequant_cache_mb``).
    """
    from poros.core.fused import layer_graphs

    bm = trainer.block_manager
    assert bm is not None
    num_blocks = bm.num_blocks
    G = len(batches)
    dev = trainer.device
    prefetch = trainer._get_adapter_prefetch_stream()
    offload_head = bool(getattr(trainer.config, "offload_embeddings_and_head", False))
    cache = trainer._get_nf4_dequant_cache()
    cache_scope = cache.scope if cache is not None else contextlib.nullcontext
    # frozen outputs of the forward pass, for the rematerialization (poros.core.fused.frozen_keep;
    # sized after update 1 by RunCompute._keep_dense_blocks), or the down linears' alone (down_keep)
    keep = getattr(trainer, "_frozen_keep", None)
    kept = keep if keep is not None else getattr(trainer, "_down_keep", None)

    def _keep(g: int, mode: str) -> Any:
        return kept.scope(g, mode) if kept is not None else contextlib.nullcontext()

    boundary: List[List[torch.Tensor]] = [[] for _ in range(G)]
    # path: efficient: block inputs wait in pinned host RAM for the backward (one pool of
    # host slabs for the whole run, made by the first update that needs them and reused)
    offl = trainer._boundary_offload
    if offl is None and train_path(trainer.config) == "efficient":
        from poros.core.boundary_offload import make_boundary_offload

        offl = trainer._boundary_offload = make_boundary_offload(True, dev)
    if offl is not None:
        offl.begin_update()
    host_b: List[Dict[int, Any]] = [dict() for _ in range(G)]
    attn: List[Any] = [None] * G
    pos: List[Any] = [None] * G
    labels: List[Any] = [None] * G

    def _embed(g: int) -> None:
        rng.set(g, 0)
        h, attn[g], pos[g], labels[g] = trainer._build_inputs(batches[g])
        rng.check(g, 0, "the embedding")
        boundary[g].append(h.detach())

    # a dense model's later micro-batches are embedded while block 0 runs the ones before them:
    # each takes the host some milliseconds, the GPU idle where nothing runs yet
    together = is_moe or trainer._packed_micro_batches or not num_blocks
    for g in range(G if together else 1):
        _embed(g)

    # the micro-batches' rows as one right-padded micro-batch for the decoder layers (_packs): the
    # head still takes each micro-batch alone
    split = _pack(trainer, boundary, attn, pos, is_moe)
    L = 1 if split is not None else G  # what the layer passes walk

    # HF's mask/rotary for micro-batch g, built once and reused by every block in both passes:
    # create_causal_mask's padding check (padding_mask.all()) is a host sync, which per block x
    # micro-batch x pass was 1,280 syncs per 72B update. Keyed by everything it reads from the
    # hidden state.
    dec_cache: Dict[Any, Any] = {}

    def _dec(g: int, h: torch.Tensor) -> Any:
        key = (g, h.dtype, h.device, tuple(h.shape))
        d = dec_cache.get(key)
        if d is None:
            d = dec_cache[key] = trainer._prepare_decoder_attention(
                h, attn[g], pos[g], input_ids=None if split else batches[g].get("input_ids")
            )
        return d

    def _load(block_id: int, ahead: Optional[int]) -> None:
        """Make ``block_id`` usable on the default stream; start ``ahead``."""
        if prefetch is not None:
            torch.cuda.current_stream().wait_stream(prefetch)
        bm.load_block_for_inference(block_id, device=dev)  # no-op if prefetched
        if prefetch is not None and ahead is not None:
            bm.load_block_for_inference(ahead, device=dev, stream=prefetch)

    if keep is not None:  # what this forward keeps; a held block whose place that takes streams
        was = list(keep.blocks)
        keep.plan(tuple(map(sum, zip(*(
            layer_graphs.tokens(boundary[g][0].shape, _dec(g, boundary[g][0]).mask) if boundary[g]
            else layer_graphs.tokens(_shape(batches[g]), None) for g in range(L))))),
            max(_shape(b)[1] for b in batches))
        for block_id in set(was) - set(keep.blocks):
            bm.release_block(block_id)
    if prefetch is not None and num_blocks > 0:
        bm.load_block_for_inference(0, device=dev, stream=prefetch)

    queued: "collections.deque[torch.cuda.Event]" = collections.deque()

    def _pace() -> None:
        """After a block's work is queued: wait while more than _BLOCKS_AHEAD are."""
        if dev.type != "cuda":
            return
        done = torch.cuda.Event()
        done.record()
        queued.append(done)
        while len(queued) > _BLOCKS_AHEAD:
            queued.popleft().synchronize()

    head_upload = None
    # ---- Forward: each block once, all G micro-batches ----
    for block_id in range(num_blocks):
        _load(block_id, block_id + 1 if block_id + 1 < num_blocks else None)
        if offload_head and block_id == max(0, num_blocks - _HEAD_LEAD) and head_upload is None:
            # the head's weight crosses while the last blocks compute, and is freed after the
            # head phase
            head_upload = trainer.head.upload_pending = trainer.head.begin_upload()
        try:
            with cache_scope(), layer_graphs.visiting():
                # a MoE layer's experts once for all G (poros.moe.batching), added in by finish()
                visit = moe_batch(trainer).forward(bm.get_block_modules(block_id), G) \
                    if is_moe else None
                for g in range(L):
                    trainer._record_remat_event("bm_forward", block_id)
                    if not boundary[g]:
                        _embed(g)
                    rng.set(g, block_id)
                    with torch.no_grad(), _keep(g, "keep"):
                        run = functools.partial(
                            trainer._forward_block_layers,
                            block_id, boundary[g][block_id], attn[g], pos[g],
                            checkpoint=False, dec=_dec(g, boundary[g][block_id]),
                        )
                        out = run() if visit is None else visit.run(g, run)
                    rng.check(g, block_id + 1, f"block {block_id}")
                    boundary[g].append(out.detach())
                    if offl is not None and block_id < num_blocks - 1:
                        # this block's input is next needed by its backward
                        host_b[g][block_id] = offl.offload(boundary[g][block_id])
                        boundary[g][block_id] = None  # type: ignore[call-overload]
                if keep is not None and offl is not None:
                    keep.send(block_id, offl)
                if visit is not None:
                    with torch.no_grad():
                        visit.finish()
                if is_moe:  # the next block's experts start crossing while this one computes
                    moe_batch(trainer).layer_done(bm.get_block_modules(block_id), +1)
        finally:
            # keep the last block: the backward starts with it (unless the head is offloaded:
            # then it makes room for the head's weight)
            if block_id != num_blocks - 1 or offload_head:
                bm.release_block(block_id)
                if keep is not None:
                    keep.passed(block_id)
        _pace()

    # ---- Head per micro-batch: grad of its loss w.r.t. the final hidden ----
    if offload_head:
        if head_upload is None:  # no blocks: nothing to overlap
            head_upload = trainer.head.begin_upload()
        trainer.head.upload_pending = None
        trainer.head.weight_device = trainer.head.end_upload(head_upload)
        head_upload = None  # the copy is the trainer's alone, freed with it below
    losses: List[torch.Tensor] = []
    grad_hidden: List[torch.Tensor] = []
    packed_final = boundary[0][num_blocks].detach() if split is not None else None
    for g in range(G):
        rng.set(g, num_blocks)
        if packed_final is None:
            final_hidden = boundary[g][num_blocks].detach().requires_grad_(True)
        else:  # micro-batch g's rows of the packed output, as its own tensor
            final_hidden = split(packed_final, g).clone().requires_grad_(True)
        with torch.enable_grad():
            logits = None
            if head_fns is not None:
                # the caller's own loss for micro-batch g, already weighted by its share
                # (poros.Run: out.value * rows / batch rows); summed, not divided by G
                if (getattr(getattr(trainer, "head", None), "chunked_run", False)
                    and hasattr(head_fns[g], "from_hidden")):
                    # a chunked head (a chunked loss, or a run head chosen chunked): poros.Run's
                    # log probabilities from the hidden, never the logits
                    loss = head_fns[g].from_hidden(final_hidden, normed=False)
                else:
                    logits = trainer._logits_from_hidden(final_hidden)
                    loss = head_fns[g](logits)
                scaled = loss
            else:  # the sequential loop's loss, chosen in one place (poros.train.head)
                loss = trainer.head.loss(final_hidden, labels[g], normed=False)
                scaled = loss / of
            grad = torch.autograd.grad(scaled, final_hidden, retain_graph=False,
                                       create_graph=False)[0]
        del logits
        rng.check(g, num_blocks, "the head")
        if packed_final is None:
            grad_hidden.append(grad)
            boundary[g].pop()  # the final hidden is no longer needed
        else:  # into its rows of the packed grad, its bits (a -0 stays one)
            if not grad_hidden:
                grad_hidden.append(torch.zeros_like(packed_final))
            split(grad_hidden[0], g).copy_(grad)
        losses.append(loss.detach())
    if packed_final is not None:
        del packed_final
        boundary[0].pop()
    # off the GPU between uses: the head's copy is freed before the backward (whose blocks reuse
    # its memory); the next update's forward uploads it again
    trainer.head.weight_device = None

    # ---- Backward: blocks reversed, each once, micro-batches 0..G-1 ----
    # from here an adapter's gradient can be written (poros.Run reads it: a failure before this
    # left none of this update's)
    trainer._adapter_grads_began = True
    pending: List[Dict[int, torch.Tensor]] = [dict() for _ in range(G)]
    if _overlaps_backward(trainer, G, is_moe):
        _backward_overlapped(trainer, bm, num_blocks, boundary, attn, pos, grad_hidden, rng,
                             _load, _dec, _pace, offl, pending, host_b, cache_scope)
        num_blocks = 0  # every block's backward ran there
    if keep is not None:
        keep.begin_backward()
    for block_id in reversed(range(num_blocks)):
        trainable_params = _collect_block_trainable_params(trainer, block_id)
        _load(block_id, block_id - 1 if block_id > 0 else None)
        if offl is not None:
            # every micro-batch's input made ready before the next block's fetches are queued:
            # ready() waits for all the copy stream holds, so interleaved, micro-batch g's wait
            # took in the next block's fetches of 0..g-1 too, behind that block's weights on the
            # copy engine (2k rows: ~16 ms with the GPU idle, every streamed block)
            for g in range(G):
                if block_id in pending[g]:
                    boundary[g][block_id] = offl.ready(pending[g].pop(block_id))
            for g in range(G):
                if block_id - 1 in host_b[g]:  # one block ahead, on its own stream
                    pending[g][block_id - 1] = offl.fetch(host_b[g].pop(block_id - 1))
            if keep is not None:
                keep.fetch(block_id - 1, offl)
        try:
            with cache_scope(), layer_graphs.visiting():
                if is_moe:  # every micro-batch's expert backward in one call
                    moe_batch(trainer).backward(bm.get_block_modules(block_id), grad_hidden)
                for g in range(L):
                    trainer._record_remat_event("bm_backward", block_id)
                    rng.set(g, block_id)  # the masks its forward drew
                    with torch.enable_grad(), trainer._remat_scope(block_id), _keeping(), \
                            _keep(g, "use"):
                        remat_input = boundary[g][block_id].detach().requires_grad_(True)
                        remat_output = trainer._forward_block_layers(
                            block_id, remat_input, attn[g], pos[g], checkpoint=False,
                            dec=_dec(g, remat_input),
                        )
                    grads = torch.autograd.grad(
                        remat_output,
                        [remat_input, *trainable_params],
                        grad_outputs=grad_hidden[g],
                        retain_graph=False,
                        create_graph=False,
                        allow_unused=True,
                    )
                    grad_hidden[g] = grads[0]
                    _accumulate(trainable_params, grads[1:])
                    del remat_output, remat_input, grads
                    boundary[g].pop()  # this block's input is consumed
                if is_moe:
                    moe_batch(trainer).layer_done(bm.get_block_modules(block_id), -1)
        finally:
            if is_moe:
                moe_batch(trainer).end_backward(bm.get_block_modules(block_id))
            place = (keep.hold(block_id) if keep is not None and block_id not in getattr(
                bm, "resident_block_ids", ()) else None)
            if place is not None:  # the next forward finds it here
                bm.hold_block(block_id, place)
            else:
                bm.release_block(block_id)
        _pace()

    if is_moe:  # the batched expert visits' checks, read once (fail closed before the step)
        moe_batch(trainer).verify()
    if offl is not None and not trainer._boundary_offload_logged:
        from poros.sss import pinning

        trainer._boundary_offload_logged = True
        # where the block inputs went, kept for the run's receipt (block_inputs, beside
        # host_staging) and the debug log: a diagnostic, never a line on a run's screen
        trainer._boundary_offload_stats = dict(offl.stats)
        logger.info("path efficient after update 1: block inputs %s; pin budget %s",
                    offl.stats, pinning.staging())
    return losses
