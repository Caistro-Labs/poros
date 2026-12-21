"""Inkling 2 Mini's decoder as a chain of visits, streamed or resident, one number either way.

The decoder runs its layers as a schedule of visits (poros.moe.inkling2.modeling): the layers
before the loop once, the loop layers once per pass with shared weights, the layers after once.
Every visit, one layer in one pass, is one autograd boundary, ``poros.core.visits.
JITVisitFunction``, whose state is several tensors:

- the partial residual,
- every block state so far (the block attention residuals read all of them),
- in a loop pass after the first, the previous pass's message sources.

Its backward recomputes the visit from those saved inputs and returns a gradient for each of
them, so the gradient that flows through the block attention residuals and the messages reaches
the visits that produced them. A loop layer's adapters' gradients from every pass add up in
``param.grad``.

The boundaries are the same whether the weights stream or stay resident, and whatever the block
size: where gradients that fan out across visits are summed is fixed by the visits alone. So a
streamed run, a resident run and runs at any block size give the same numbers, bit for bit (a
plain autograd run of the same decoder sums those gradients in another order: it agrees to
rounding, tests/moe/test_inkling2.py).

Streaming: the dense engine's ``BlockManager`` holds the attention weights (the experts stream
through poros.moe's expert residency; the small resident pieces stay put). A visit loads its
layer's block; the block is released when the next visit to run, forward or backward, is in
another block, so consecutive visits of one block load it once.
"""

from __future__ import annotations

import contextlib
import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import nn

from poros.core.visits import run_visit
from poros.moe.inkling2.modeling import VisitContext

__all__ = ["VisitKey", "VisitRunner", "embedding_to_host", "install_visits",
           "install_visit_streaming"]


@dataclass(eq=False)
class VisitKey:
    """One visit: its layer, pass and place in the schedule, and its input tensors' layout."""

    layer: int
    pass_idx: int
    position: int  # its index in the forward's visit schedule
    n_blocks: int
    n_msg_blocks: Optional[int]  # None: no messages (the first pass, or outside the loop)
    first_appends_input: bool  # the layer is a block boundary: it appends its own input
    ctx: VisitContext = field(repr=False)
    # a backward will follow (the forward ran under grad): only then does the visit keep its
    # expert output for its recompute (an eval or reference forward keeps nothing)
    keeps_output: bool = False
    # the micro-batch of an update run visit-major (poros.train.visit_major), whose visits of
    # every micro-batch are under way at once; None: one forward at a time, as before
    micro: Optional[int] = None

    @property
    def tag(self) -> Tuple[int, ...]:
        """What the visit's kept expert output and its witness entry are keyed by: (layer,
        pass), and the micro-batch where several forwards are under way at once."""
        if self.micro is None:
            return (self.layer, self.pass_idx)
        return (self.layer, self.pass_idx, self.micro)


class VisitRunner:
    """Installed as ``Inkling2LoopTextModel.poros_visit_runner``; the host of the visits'
    ``JITVisitFunction`` boundaries. ``block_manager`` None: the weights are resident."""

    def __init__(self, text_model: nn.Module, block_manager: Any = None) -> None:
        self._model = weakref.ref(text_model)
        self.block_manager = block_manager
        self.schedule: List[Tuple[int, int]] = [
            (layer, p) for layers, p in text_model.segments() for layer in layers
        ]
        self._position = {visit: i for i, visit in enumerate(self.schedule)}
        self._layer_block: Dict[int, int] = {}
        if block_manager is not None:
            self._layer_block = {
                i: b.block_id for b in block_manager.blocks for i in b.layer_indices
            }
        self._params: Dict[Tuple[int, bool], List[nn.Parameter]] = {}
        self._managed: Dict[int, List[nn.Module]] = {}
        self._kept: set = set()  # blocks kept on the device (keep_blocks)
        self.visits = 0  # boundaries run forward (evidence for a test that they ran)
        # poros.moe.inkling2.witness.VisitWitness, where the run has one (None: none, as before)
        self.witness: Any = None
        self.loads = 0  # block loads asked for
        # an update run visit-major (poros.train.visit_major): ``run`` is its replay, and
        # ``hold`` leaves each block loaded until the driver releases it (``release_after``)
        self.lockstep: Any = None
        self.hold = False

    @property
    def model(self) -> nn.Module:
        model = self._model()
        if model is None:  # pragma: no cover - the runner lives on the model
            raise RuntimeError("the model this runner served is gone")
        return model

    def run(
        self,
        model: nn.Module,
        layers: Sequence[int],
        pass_idx: int,
        hidden: torch.Tensor,
        blocks: List[torch.Tensor],
        messages: Optional[Tuple[List[torch.Tensor], torch.Tensor]],
        ctx: VisitContext,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if self.lockstep is not None:  # an update run visit-major: its replay of this forward
            return self.lockstep.run(self, model, layers, pass_idx, hidden, blocks, messages,
                                     ctx)
        blocks = list(blocks)
        keeps = torch.is_grad_enabled()
        if layers and self._position[(layers[0], pass_idx)] == 0:
            self.release_outputs()  # a new forward: what an unfinished one kept goes
        for layer in layers:
            key = self.visit_key(model, layer, pass_idx, blocks, messages, ctx, keeps)
            tensors = visit_tensors(hidden, blocks, messages)
            outs = run_visit(self, key, tensors)
            self.visits += 1
            if key.first_appends_input:
                blocks.append(hidden)
            blocks.extend(outs[1:])
            hidden = outs[0]
        return hidden, blocks

    def visit_key(
        self,
        model: nn.Module,
        layer: int,
        pass_idx: int,
        blocks: Sequence[torch.Tensor],
        messages: Optional[Tuple[Sequence[torch.Tensor], torch.Tensor]],
        ctx: VisitContext,
        keeps: bool,
        micro: Optional[int] = None,
    ) -> VisitKey:
        """The visit of ``layer`` in ``pass_idx`` over these block states and messages."""
        return VisitKey(
            layer=layer,
            pass_idx=pass_idx,
            position=self._position[(layer, pass_idx)],
            n_blocks=len(blocks),
            n_msg_blocks=None if messages is None else len(messages[0]),
            first_appends_input=bool(model.layers[layer].is_block_boundary),
            ctx=ctx,
            keeps_output=keeps,
            micro=micro,
        )

    def release_after(self, position: int, step: int) -> None:
        """An update run visit-major ran the visit at ``position`` for all its micro-batches;
        the visit at ``position + step`` runs next (``step`` 1 in the forward, -1 in the
        backward): its block is released unless that one is in it too, or it is kept."""
        if self.block_manager is None:
            return
        block = self._block_at(position)
        if block is not None and block not in self._kept and self._block_at(
                position + step) != block:
            self.block_manager.release_block(block)

    def release_unkept(self) -> None:
        """Release every block not kept (an update run visit-major stopped part way)."""
        if self.block_manager is None:
            return
        for block in {self._layer_block[layer] for layer, _ in self.schedule} - self._kept:
            self.block_manager.release_block(block)

    # -- VisitHost ----------------------------------------------------------------------------

    def _block_at(self, position: int) -> Optional[int]:
        if not 0 <= position < len(self.schedule):
            return None
        return self._layer_block[self.schedule[position][0]]

    def load_visit(self, key: VisitKey, device: torch.device) -> None:
        if self.block_manager is not None:
            self.loads += 1
            self.block_manager.load_block_for_inference(self._layer_block[key.layer], device=device)

    def release_visit(self, key: VisitKey, backward: bool) -> None:
        if self.block_manager is None or self.hold:
            return
        block = self._layer_block[key.layer]
        if block in self._kept:
            return
        following = key.position + (-1 if backward else 1)
        if self._block_at(following) != block:
            self.block_manager.release_block(block)

    @contextlib.contextmanager
    def backward_scope(self, key: VisitKey) -> Iterator[None]:
        """A visit's backward decodes its layer's experts once: where its recompute computes the
        experts (the expert-output reuse off, or missing), the expert compute's own
        rematerialization routes the same rows to the same experts, so it reads the recompute's
        decoded weights (``EXPERT_DQ_CACHE``, the same tensors bit for bit). The
        rematerialization, their last use, empties the cache (poros.moe.modules), so they are
        not held through the rest of the visit's backward. Where the reuse supplies the
        recompute's output, nothing is decoded before the rematerialization, which decodes as
        it would without this."""
        from poros.moe.store import EXPERT_DQ_CACHE

        was = EXPERT_DQ_CACHE.enabled
        EXPERT_DQ_CACHE.enabled = True
        try:
            yield
        finally:
            EXPERT_DQ_CACHE.enabled = was
            if not was:
                EXPERT_DQ_CACHE.clear()

    def run_visit(self, key: VisitKey, tensors: Sequence[torch.Tensor]) -> Tuple[torch.Tensor, ...]:
        hidden = tensors[0]
        blocks = list(tensors[1 : 1 + key.n_blocks])
        messages = None
        if key.n_msg_blocks is not None:
            rest = tensors[1 + key.n_blocks :]
            messages = (list(rest[: key.n_msg_blocks]), rest[key.n_msg_blocks])
        # the layer's expert compute keeps its forward output for this visit's recompute, keyed
        # by the visit (poros.moe.modules._keyed_remat_reuse)
        managed = self._managed_blocks(key.layer) if key.keeps_output else []
        for block in managed:
            block.remat_key = key.tag
        try:
            hidden, appended = self.model.visit(
                (key.layer,), key.pass_idx, hidden, blocks, messages, key.ctx
            )
        finally:
            for block in managed:
                block.remat_key = None
        if key.first_appends_input:
            appended = appended[1:]  # the visit's own input: its caller appends it
        if self.witness is not None and (key.keeps_output or torch.is_grad_enabled()):
            # a training forward's outputs, kept; its backward's recompute, compared with them
            self.witness.saw(key, (hidden, *appended), recompute=torch.is_grad_enabled())
        return (hidden, *appended)

    def set_output_reuse(self, on: bool) -> None:
        """Turn the visits' expert-output reuse on or off (poros.moe.modules._keyed_remat_reuse):
        on, each visit keeps its expert output from a training forward for its recompute, two
        hidden states a visit until its backward; off, the recompute computes it again (the same
        values either way). Off drops what is kept."""
        for layer in range(len(self.model.layers)):
            for block in self._managed_blocks(layer):
                block.reuse_remat_output = bool(on)
        if not on:
            self.release_outputs()

    def release_outputs(self) -> None:
        """Drop every expert output the visits keep for their recomputes: a forward whose
        backward did not run (an exception between them) leaves its own until then. A backward
        takes each visit's as it recomputes it."""
        for layer in range(len(self.model.layers)):
            for block in self._managed_blocks(layer):
                block._remat_by_key.clear()
        if self.witness is not None:  # and the witness's references to the same forward
            self.witness.drop_kept()

    def _managed_blocks(self, layer: int) -> List[nn.Module]:
        blocks = self._managed.get(layer)
        if blocks is None:
            from poros.moe.modules import ManagedMoeBlock

            blocks = [m for m in self.model.layers[layer].modules()
                      if isinstance(m, ManagedMoeBlock)]
            self._managed[layer] = blocks
        return blocks

    def block_visits(self) -> Dict[int, int]:
        """How many visits a forward makes to each streamed block (a loop layer's block: one a
        pass)."""
        counts: Dict[int, int] = {}
        for layer, _ in self.schedule:
            block = self._layer_block[layer]
            counts[block] = counts.get(block, 0) + 1
        return counts

    def keep_blocks(self, block_ids: Sequence[int], device: torch.device) -> None:
        """Keep these blocks' weights on ``device`` until ``drop_kept``: a visit's load then
        finds them there and its release leaves them, so they are copied in once instead of at
        every visit. Their host copies stay, so dropping them is a release. The same tensors, so
        no value changes."""
        if self.block_manager is None:
            return
        for block_id in block_ids:
            self.block_manager.load_block_for_inference(block_id, device=device)
            self._kept.add(int(block_id))

    def kept_blocks(self) -> List[int]:
        return sorted(self._kept)

    def drop_kept(self) -> None:
        """Stop keeping the kept blocks: they leave the device, and stream as before."""
        kept, self._kept = self._kept, set()
        if self.block_manager is not None:
            for block_id in sorted(kept):
                self.block_manager.release_block(block_id)

    def visit_params(self, key: VisitKey) -> List[nn.Parameter]:
        cache = (key.layer, key.n_msg_blocks is not None)
        params = self._params.get(cache)
        if params is None:
            model = self.model
            params = [p for p in model.layers[key.layer].parameters() if p.requires_grad]
            if key.n_msg_blocks is not None:
                params += [p for p in model.message_input.parameters() if p.requires_grad]
            self._params[cache] = params
        return params


def visit_tensors(
    hidden: torch.Tensor,
    blocks: Sequence[torch.Tensor],
    messages: Optional[Tuple[Sequence[torch.Tensor], torch.Tensor]],
) -> List[torch.Tensor]:
    """A visit's input tensors, in its boundary's order: the partial residual, the block
    states, and in a loop pass after the first the message sources."""
    tensors = [hidden, *blocks]
    if messages is not None:
        tensors += [*messages[0], messages[1]]
    return tensors


def install_visits(model: nn.Module, block_manager: Any = None) -> VisitRunner:
    """Run ``model``'s decoder (an ``Inkling2LoopForCausalLM``) as visits, its weights resident
    unless ``block_manager`` streams them."""
    text_model = model.get_decoder()
    if text_model.poros_visit_runner is not None:
        raise RuntimeError("this model's decoder already runs as visits")
    runner = VisitRunner(text_model, block_manager)
    text_model.poros_visit_runner = runner
    return runner


def install_visit_streaming(
    model: nn.Module, block_size: int = 1, managed_filter: Any = None
) -> VisitRunner:
    """Stream ``model``'s decoder (adapters already attached): its managed weights leave the
    device until a visit loads them. ``managed_filter``: which parameters stream
    (poros.moe.prepare.dense_managed_filter: the attention weights)."""
    from poros.patch.hf import (
        _block_manager,
        _move_resident_to_compute_device,
        _resident_compute_device,
    )
    from poros.patch.hf.forward import _move_trainable_params_to_model_device

    text_model = model.get_decoder()
    if text_model.poros_visit_runner is not None and text_model.poros_visit_runner.block_manager:
        raise RuntimeError("this model's visits already stream")
    text_model.poros_visit_runner = None
    adapters = any(p.requires_grad for p in model.parameters())
    manager = _block_manager(model, max(1, int(block_size)), adapters, managed_filter)
    manager.offload_all_to_cpu()
    _move_resident_to_compute_device(model, manager, _resident_compute_device(model))
    _move_trainable_params_to_model_device(model)
    embedding_to_host(text_model)
    model._poros_block_manager = manager
    return install_visits(model, manager)


def embedding_to_host(text_model: nn.Module) -> int:
    """Keep a CUDA decoder's frozen embedding table (0.86 GiB, Inkling 2 Mini's) in host RAM:
    each forward gathers its rows there and copies only them up (``NormedEmbedding.forward``),
    the same values, so the expert cache grows into the table's bytes. Returns the device bytes
    freed (0: not on CUDA, trainable, or already there)."""
    embed = getattr(text_model, "embed_tokens", None)
    weight = getattr(embed, "weight", None)
    if weight is None or weight.device.type != "cuda" or weight.requires_grad:
        return 0
    freed = weight.numel() * weight.element_size()
    weight.data = weight.data.to("cpu")
    return freed
