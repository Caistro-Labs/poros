"""The trainer's compute: what it installs and what it records (``PorosTrainer.compute``).

``poros.core.compute.choose`` decides from the config and the machine, for the trainer and
its plan alike. Here the trainer applies the decision to the model that loaded -- the dense
fused compute (``install_dense``), a MoE model's expert compute (``moe_request``, then
``prepare_moe`` with ``"auto"`` where the model's layers decide) and its fused extras
(``install_moe``) -- and records, beside the settings (``fused_compute``,
``moe_expert_compute``: left as set), what ran (the config's ``ran_compute``, with the caches'
resolved sizes) and why a default took the slower compute (``compute_reason``), as ``ran_path``
and ``path_reason`` sit beside ``path``.

It also sizes a MoE model's device expert cache (``moe_expert_cache_gib``). Unset, ``path:
efficient`` set by name (the lowest-VRAM path) keeps one layer's experts; elsewhere block-major
(on either store, and on efficient where the path was left unset: ``grows_unset``), the SSD
store's sequential loop and a looped decoder's sequential loop (on either store) size it before
update 2 to what fits this GPU
(``poros.sss.tune.grow_expert_cache``): the VRAM this process could hold at setup, minus the run's
reserved peak through update 1 and its optimizer step (whose first step makes Adam's state;
``stepped``), minus what an update at the run's full shape would add where update 1 was smaller
(``poros.plan.estimate.token_bytes``, an estimate that errs high), minus a margin of ``max(3 GiB,
0.2 x budget)`` (0.1 where the allocator maps expandable segments:
poros.sss.tune.cache_headroom); it grows again, never shrinking, after the first update at the
full shape is measured. An update beyond the full shape (rows longer than any measured, from a
caller's loader) drops it to one layer for the rest of the run. The cache decides when bytes
move, never which, so no value depends on its size.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
from torch import nn

from poros.core.compute import (
    HEAD_BY_LOSS,  # noqa: F401
    HEAD_KEPT,  # noqa: F401
    HEAD_UNRECORDED,  # noqa: F401
    LINEAR_ATTENTION_PATH_RESUME_REFUSED,
    LINEAR_ATTENTION_PATH_RESUME_REMEDY,
)
from poros.core.config import expert_cache_grows_unset as grows_unset
from poros.core.config import moe_grouping, train_path, trains_block_major
from poros.core.errors import PorosConfigError
from poros.preflight.compute import _RANK_REMEDY

if TYPE_CHECKING:
    from poros.moe.prepare import MoeReport
    from poros.train.trainer import PorosTrainer

logger = logging.getLogger(__name__)

#: What a Muse Glimmer's layer graphs take beside its kept values, at any card: 1.5 GiB in a run of
#: 14 lengths up to 743 tokens on an RTX 4090 (one layer's dequantized weights are 0.9 of it).
GLIMMER_GRAPHS = 2 << 30
# Kept values leave KEEP_FREE of a card of more than KEEP_CARD bytes free: with a sixth an RTX 4090
# peaked at 20.1 GiB of nvidia-smi's (1 x 4, rows of every length up to 1,024 tokens).
KEEP_CARD, KEEP_FREE = 20 << 30, 0.18
# What a looped decoder's run records of its loop (ran_compute's visit_major and
# visit_major_reason; poros.train.visit_major), beside ran_path and path_reason.
VISIT_MAJOR_WAITS = "off until update 1 is measured"
#: A looped decoder with its expert copies bounded decides on update 2 (CACHE_WAITS_FOR_STATE).
WAITS_FOR_STATE = "off until update 2 is measured: the first update whose peak holds the " \
    "optimizer's state"
#: The same on a resume that restored the optimizer's moments.
WAITS_RESUMED = "off until a resumed update with the restored optimizer state is measured"
VISIT_MAJOR_ONE = "off: one micro-batch an update, nothing to share"
VISIT_MAJOR_NO_CUDA = "on: no GPU memory to size it against"
VISIT_MAJOR_ON = "on: it holds {need} more than the sequential loop, within {room}"
VISIT_MAJOR_NO_ROOM = "off: it holds {need} more than the sequential loop, beyond the {room} left"
VISIT_MAJOR_NO_HOST = ("off: its loop layers' waiting gradients need {need} of host RAM, beyond "
                       "the {free} free")
VISIT_MAJOR_OUTSIDE = "off: {names} train outside the visits, which visit-major does not walk"
VISIT_MAJOR_HEAD = ("off: the loss reaches the adapters other than through the visits (a term on "
                    "them directly), which visit-major does not add")
VISIT_MAJOR_OOM = "off: an update ran out of memory visit-major ({error})"
VISIT_MAJOR_BEYOND = ("off: an update beyond the run's full shape ({count} x {rows} rows x "
                      "{length} tokens) came, with no bound to size it beside")


# What a run records of its soft-capped head's loss (ran_compute's
# softcap_loss and softcap_loss_reason), and the refusal of chunked_softcap_loss where it cannot
# run.
SOFTCAP_LOSS_LOOPED = "looped decoders use chunked soft-capped loss automatically on CUDA"
SOFTCAP_LOSS_SET = "chunked_softcap_loss is set to true"
SOFTCAP_LOSS_HEAD_NOT_PLAIN = ("the LM head is not a bias-free linear layer, or this MoE model "
                               "does not expose a separate decoder")
SOFTCAP_LOSS_HEAD_TRAINED = "the LM head weight is not frozen"
SOFTCAP_LOSS_ROUTER_AUX = "this MoE model adds a router auxiliary loss (output_router_logits)"
SOFTCAP_LOSS_HEAD_NOT_FP32 = "this dense model's LM head is not in fp32"
SOFTCAP_LOSS_NO_FUSED = ("fused_compute is not active for this dense model (requires CUDA and "
                         "Triton)")
SOFTCAP_LOSS_REFUSED = "This run cannot use chunked_softcap_loss: {why}."
SOFTCAP_LOSS_REMEDY = ("Unset chunked_softcap_loss to start a new run with full logits. To resume "
                       "or evaluate a checkpoint, run where it trained with what the error names, "
                       "such as fused_compute on CUDA or an fp32 LM head.")
SOFTCAP_LOSS_KEPT = "kept from the checkpoint's run"
# Poros.Run's head (ran_compute's run_head_reason) and chunked_head refused
HEAD_NEEDS_DENSE_CUDA = "it requires a dense model on a CUDA GPU"
HEAD_REFUSED = "This run cannot use chunked_head: {why}."
HEAD_REMEDY = ("Unset chunked_head to start a new run. To resume or evaluate a checkpoint, run on "
               "a CUDA GPU with the same dense model and plain LM head.")
HEAD_NOT_PLAIN_HERE = ("the checkpoint's run used the chunked head, which this model's LM head "
                       "does not support")
HEAD_NOT_HERE = ("the checkpoint's run used the chunked head, which requires a dense model on a "
                 "CUDA GPU")
HEAD_RESUME_CLASH = ("This run trained with the {was} head; resume stopped because chunked_head "
                     "cannot be changed.")
HEAD_RESUME_FIX = "Unset chunked_head, or set chunked_head: {value}."
SOFTCAP_LOSS_RESUME_CLASH = ("This run trained with chunked_softcap_loss: {was}; resume stopped "
                             "because this setting cannot be changed.")
SOFTCAP_LOSS_RESUME_FIX = "Unset chunked_softcap_loss, or set chunked_softcap_loss: {was}."
# A resume's attention kernel, its checkpoint's (ran_compute's
# attention_reason).
ATTENTION_RESUMED = "kept from the checkpoint's run: {reason}"
ATTENTION_UNRECORDED = "checkpoint recorded no attention kernel"
# A looped decoder's resume or eval keeps the reference expert compute its
# checkpoint's run recorded (compute_reason).
EXPERTS_RESUMED = "kept moe_expert_compute: reference from the checkpoint's run"
ATTENTION_FREE_KEPT = ("deterministic is false and nothing pins math, so torch chooses the SDPA "
                       "kernel ({reason})")
# Said once at setup when, with memory_efficient_attention unset, the rule
# takes the memory-efficient kernel (other bits than the math backend's).
ATTENTION_SWITCHED = ("Attention will use the memory-efficient kernel instead of the math backend "
                      "({reason}), so this run will not be bitwise-equal to 1.0.0. Set "
                      "memory_efficient_attention: false to keep the math backend.")
# ran_compute's attention_unmasked: where the fused compute takes a full attention's calls with
# no mask (the "attention" key's kernel then runs only the masked ones)
ATTENTION_UNMASKED_ATTN32 = ("causal calls with no mask run poros.core.fused.attn32 (fp32 "
                             "accuracy on the tensor cores); calls with a mask run the attention "
                             "kernel recorded above")

# A resume's Gated DeltaNet mode, its checkpoint's; the line said when the kernel is installed
# (other bits than the reference's), which happens only where linear_attention: kernel or
# POROS_LINEAR_ATTENTION=kernel asks or the checkpoint being resumed or scored ran it; and the
# line said when such a checkpoint takes the kernel back out.
LINEAR_ATTENTION_RESUMED = "kept from the checkpoint's run: {reason}"
#: ran_compute's Gated DeltaNet keys (none serialized for an implicit reference)
LINEAR_ATTENTION_KEYS = ("linear_attention", "linear_attention_reason", "linear_attention_decided")
LINEAR_ATTENTION_WINDOWED_RESUME_REFUSED = ("Resume stopped because this checkpoint trained in "
                                            "windowed linear-attention mode, which cannot run "
                                            "here ({why}). Continuing another way would give "
                                            "different results.")
LINEAR_ATTENTION_WINDOWED_EVAL_REFERENCE = ("reference: this checkpoint trained on the windowed "
                                            "path ({recorded}), which cannot run here ({why}), so "
                                            "both base and adapted models are evaluated on the "
                                            "reference")
LINEAR_ATTENTION_UNRECORDED = "reference: checkpoint recorded no linear-attention mode"
LINEAR_ATTENTION_SWITCHED = ("Linear-attention layers will use the GPU kernel instead of the "
                             "standard implementation ({reason}), so results will differ. Poros "
                             "uses it on a CUDA GPU unless linear_attention=reference or "
                             "POROS_LINEAR_ATTENTION=reference is set, and when resuming or "
                             "evaluating a kernel checkpoint.")
LINEAR_ATTENTION_RESUME_REFUSED = ("Resume stopped because this checkpoint trained with the "
                                   "linear-attention kernel, which cannot run here ({why}). "
                                   "Continuing another way would give different results.")
LINEAR_ATTENTION_RESUME_REMEDY = ("Resume on a CUDA GPU that supports the recorded mode, or "
                                  "start a new run from this adapter on the standard "
                                  "implementation with --from and linear_attention and "
                                  "POROS_LINEAR_ATTENTION unset.")
# LINEAR_ATTENTION_PATH_RESUME_REFUSED and _REMEDY (imported above from poros.core.compute,
# where poros train's check before the load reads them too): a training resume of a kernel run
# on the other kind of path.
LINEAR_ATTENTION_LAYERS = ("reference: a linear-attention layer size is unsupported, so the run "
                           "uses the standard implementation ({why})")
LINEAR_ATTENTION_FIRST_CALL = ("{mode}: initial linear-attention call fell back to the standard "
                               "implementation ({why})")
LINEAR_ATTENTION_EVAL_REFERENCE = ("reference: this checkpoint trained on the kernel ({recorded}), "
                                   "which cannot run here ({why}), so both base and adapted models "
                                   "are evaluated on the reference")
LINEAR_ATTENTION_REVERTED = ("This checkpoint used {mode}, so linear-attention layers will "
                             "switch from the kernel to {mode} ({reason}).")

def _gib(n: float) -> str:
    return f"{n / 2**30:.2f} GiB"


# Fused_compute=True on a looped decoder (Inkling 2), whose attention, norms and
# softcapped loss the fused extras do not compute.
LOOPED_NO_EXTRAS = ("fused_compute=True cannot run on this looped decoder: fused attention, norm, "
                    "and loss kernels do not support it.")
LOOPED_NO_EXTRAS_FIX = "Unset fused_compute to run this model."
# The out-of-memory error's added fix for a looped decoder's run on its fused
# expert kernels: the other compute, another thing to try (not a lighter one: at some shapes the
# reference compute holds more).
#: A looped decoder's expert cache with its copies bounded (_bounded_loop) is sized on update 2,
#: measured through its step: update 1's peak came before its step made the optimizer's state
#: (Inkling 2 Mini, r16: 2.87 GiB). Sized on update 1, update 2 took a 16 GB run's reserved memory
#: to 14.94 of 14.96 GiB, where the sizing meant to leave 3 GiB free.
CACHE_WAITS_FOR_STATE = ("one layer until update 2 is measured: the first update whose peak "
                         "holds the optimizer's state")
#: The same wait on a resume that restored the optimizer's moments, whose
#: first update already holds them (RunCompute.state_restored).
CACHE_WAITS_RESUMED = ("one layer until a resumed update with the restored optimizer state is "
                       "measured")
LOOPED_FUSED_OOM = "Switch to moe_expert_compute: reference as another option."

# A resume or an eval of an Inkling 2 checkpoint whose run recorded the
# fused attention keeps it where POROS_INKLING_ATTENTION is unset (compute_reason).
ATTENTION_FUSED_RESUMED = "inkling attention: kept fused from the checkpoint's run"
# A resume refused for the other attention, and a resumed fused run whose
# card's check gives another path than its checkpoint's run took (said once, as a warning).
ATTENTION_RESUME_CLASH = ("Checkpoint {ckpt} trained with {was} Inkling attention, but "
                          "POROS_INKLING_ATTENTION is set to {setting}, so resume stopped.")
ATTENTION_RESUME_FIX = ("Unset POROS_INKLING_ATTENTION to resume with the recorded {was} "
                        "attention, or start a new run.")
ATTENTION_CHECK_CLASH = ("The pre-training check ran with {checked} Inkling attention, but {ckpt} "
                         "continues with {was} attention, so this resume stopped.")
ATTENTION_CHECK_FIX = ("Set POROS_INKLING_ATTENTION={was} before resuming, or load the checkpoint "
                       "via poros.Run.open or poros train --resume-from so the pre-training check "
                       "uses the checkpoint's attention.")
# An eval whose explicit setting is not the attention its checkpoint
# trained in (said once, and in the eval's record).
ATTENTION_EVAL_OTHER = ("This checkpoint trained with {was} Inkling attention, but "
                        "POROS_INKLING_ATTENTION={setting} is set, so this evaluation will use "
                        "{setting} attention. Unset POROS_INKLING_ATTENTION to match the "
                        "checkpoint.")
# Why a new run's Inkling 2 attention is what it is with
# POROS_INKLING_ATTENTION unset, on CUDA: fused (ran_compute's inkling_attention, mode_why), or
# eager because the card's check of the kernel did not pass at setup (compute_reason; {why}: the
# check's reason).
ATTENTION_DEFAULT_FUSED = ("inkling attention: fused by default because POROS_INKLING_ATTENTION is "
                           "unset and the setup kernel check passed")
ATTENTION_DEFAULT_EAGER = ("inkling attention: eager by default because POROS_INKLING_ATTENTION is "
                           "unset and the setup check did not pass ({why}); using the torch tiling "
                           "requires POROS_INKLING_ATTENTION=fused")
ATTENTION_PATH_CHANGED = ("inkling attention: the checkpoint's run used the {was} path, while this "
                          "GPU's check selected the {now} path ({why}); this run will continue "
                          "with the new path.")

class RunCompute:
    """One trainer's compute (see the module docstring)."""

    def __init__(self, trainer: "PorosTrainer") -> None:
        self._t = trainer
        self.ran: Dict[str, Any] = {}
        self.reasons: List[str] = []
        #: the VRAM this process could hold when training started (bytes; None: not measured)
        self.vram_budget: Optional[int] = None
        # the expert cache's sizing: the run's full update shape (count, rows, length), set by
        # update 1; whether the cache was sized, at the full shape, or dropped for good
        self._full: Optional[tuple[int, int, int]] = None
        # the longest row the run's data holds, where its loop said (``Run.rows_at_most``): the
        # full shape's length, if under max_seq_length (None: max_seq_length)
        self.data_length: Optional[int] = None
        self._pending: Optional[List[tuple[int, int]]] = None  # the update to size on next
        self._stepped = False  # an optimizer step ran since _pending's update: its peak is in
        # optimizer steps so far, and how many had run when _pending's update began (0: update 1,
        # whose peak came before the first step made the optimizer's state)
        self._steps = self._pending_steps = 0
        self._sized = self._sized_full = self._dropped = False
        # a dense model's streamed blocks kept on the GPU after update 1 (_keep_dense_blocks):
        # how many (None: not sized yet), update 1's micro-batch shapes until its step, and a
        # sequential update's passes so far
        self._dense_kept: Optional[int] = None
        self._dense_shapes: Optional[List[tuple[int, int]]] = None
        self._dense_passes: List[tuple[int, int]] = []
        # the longest row its data holds (data_longest; None: max_seq_length bounds it), and once
        # blocks are kept: the full shape they were sized beside, their ids, the room left over
        self._data_longest: Optional[int] = None
        self.glimmer_two_passes = False  # ``two_passes``' answer
        self._data_shortest = 0
        self._keep_expected = 0  # dense_spans: the kept values' room, before update 1 shows it
        self._dense_group: List[tuple[int, int]] = []  # update 1's micro-batches run together
        self._dense_full: List[tuple[int, int]] = []
        self._dense_ids: List[int] = []
        self._dense_spare = 0
        # a looped decoder's visit-major loop (poros.train.visit_major): decided (on a GPU, once
        # update 1 is measured), and the device bytes it holds beyond the sequential loop
        self._visit_major_decided = False
        self._visit_major_bytes = 0
        # what the sizings so far grew beside the expert cache, all of it still held: a looped
        # decoder's expert-output reuse and its kept attention blocks (moe_expert_cache_gib's
        # cap bounds them and the cache together, at every sizing)
        self._grown_reuse = self._grown_kept = 0
        #: a checkpoint's recorded attention kernel was taken (a resume, an eval, or a load
        #: before train()): it stays until a new run is declared (a start from an adapter)
        self.attention_pinned = False
        #: likewise poros.Run's head taken from a checkpoint's record (keep_checkpoint_run_head)
        self.run_head_pinned = False
        #: the Gated DeltaNet layers on the reference by no one's request (linear_attention and
        #: POROS_LINEAR_ATTENTION unset, and no checkpoint recording a mode): the decision is kept
        #: here (``ran``), and nothing of it is serialized (record, ran_compute), as on a run
        #: before the switch
        self.linear_attention_quiet = False
        #: linear_attention and POROS_LINEAR_ATTENTION set to different modes at setup: the
        #: refusal a new run raises (PorosTrainer.train with no resume); cleared once a checkpoint
        #: is taken (keep_checkpoint_linear_attention), whose recorded mode then runs
        self.linear_attention_clash: Optional[Exception] = None
        #: the rows the run's first pass held (poros.Run: seen before its forward), once known
        self._first_pass_rows: Optional[int] = None

    # -- what ran ---------------------------------------------------------------------------

    @property
    def fused_ran(self) -> bool:
        """Whether the fused compute ran (dense: the decoder layers; MoE: its extras)."""
        return bool(self.ran.get("fused_compute"))

    def record(self) -> Dict[str, Any]:
        """What computes this run, for its setup event: fused_compute as it ran, on a MoE model
        moe_expert_compute as it ran, and why a default took the slower compute (compute_reason,
        where it did)."""
        out: Dict[str, Any] = {"fused_compute": self.fused_ran}
        if "moe_expert_compute" in self.ran:
            out["moe_expert_compute"] = self.ran["moe_expert_compute"]
        if "expert_optimizer" in self.ran:
            out["expert_optimizer"] = self.ran["expert_optimizer"]
        if "released_decoder" in self.ran:
            out["released_decoder"] = self.ran["released_decoder"]
        if "released_in_gemm" in self.ran:
            out["released_in_gemm"] = self.ran["released_in_gemm"]
        if "optimizer_state" in self.ran:
            out["optimizer_state"] = self.ran["optimizer_state"]
        if "inkling_attention" in self.ran:
            out["inkling_attention"] = self.ran["inkling_attention"]
        if "linear_attention" in self.ran and not self.linear_attention_quiet:
            out["linear_attention"] = self.ran["linear_attention"]
            out["linear_attention_reason"] = self.ran.get("linear_attention_reason")
        if self._t.config.compute_reason:
            out["compute_reason"] = self._t.config.compute_reason
        return out

    def allocator_note(self) -> None:
        """Where the environment configures torch's allocator without expandable segments
        (PYTORCH_ALLOC_CONF or PYTORCH_CUDA_ALLOC_CONF), its setting is kept, and said: in the
        log and the run's records (compute_reason). Without them the allocator leaves the
        segments of transients of different sizes cached apart (7 to 8 GiB of 25 on
        Qwen4-35B-A3B at 4 rows a step on an RTX 4090), VRAM a grown expert cache cannot use."""
        import os

        t = self._t
        if t.device.type != "cuda" or t.config.cuda_expandable_segments:
            return
        from poros.core.compute import allocator_env_expandable

        if allocator_env_expandable() is not False:
            return
        name = next((n for n in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
                     if os.environ.get(n)), None)
        if name is None:  # WSL2 reads unset as off: its own reason, not the environment's
            return
        why = (f"expandable allocator segments off: {name}={os.environ[name]} configures torch's "
               "allocator, and is kept; add expandable_segments:True to it for less "
               "fragmented VRAM")
        logger.warning("%s", why)
        if why not in self.reasons:
            self.reasons.append(why)
        self.note()

    def note(self, **ran: Any) -> None:
        """Record what computes the run into the config (ran_compute, compute_reason)."""
        self.ran.update(ran)
        shown = dict(self.ran)
        if self.linear_attention_quiet:  # an implicit reference: no trace (linear_attention_quiet)
            for key in LINEAR_ATTENTION_KEYS:
                shown.pop(key, None)
        self._t.config.ran_compute = shown
        self._t.config.compute_reason = "; ".join(self.reasons) or None

    def record_cache(self, *, moe_expert_cache_bytes: Optional[int] = None,
                     nf4_dequant_cache_mb: Optional[int] = None,
                     reason: Optional[str] = None) -> None:
        """Record a cache's resolved size (the expert cache in GiB, as its setting is, and how it
        was sized)."""
        if moe_expert_cache_bytes is not None:
            self.note(moe_expert_cache_gib=round(moe_expert_cache_bytes / 2**30, 3),
                      moe_expert_cache_reason=reason)
        if nf4_dequant_cache_mb is not None and self.ran.get("nf4_dequant_cache_mb") \
                != int(nf4_dequant_cache_mb):
            self.note(nf4_dequant_cache_mb=int(nf4_dequant_cache_mb))

    # -- a dense model ----------------------------------------------------------------------

    def preflight(self, entry: str, model_json: Optional[dict] = None,
                  model_type: Optional[str] = None) -> None:
        """Before the download: what install_dense, prepare_moe and install_moe would refuse
        once the model loaded (``poros.preflight.compute.refuse``)."""
        from poros.preflight.compute import refuse

        refuse(self._t, entry, model_json, model_type)

    def install_dense(self) -> None:
        """fused_compute (None: where it applies, poros.core.compute): route the decoder layers'
        LoRA-over-NF4 compute through poros.core.fused, and record what ran and why the default
        did not take it."""
        from poros.core.compute import dense_fused

        t = self._t
        want = t.config.fused_compute
        cuda = t.device.type == "cuda"
        # the one decision the plan takes too, on the adapters the loader took
        decided = dense_fused(t.config, cuda=cuda,
                              adapter=((getattr(t, "_adapter_backend", None) or "none")
                                       if t.model is not None else "none"))
        why = decided.why  # as set (True) too: a refusal says why
        if decided.fused:
            from poros.core import fused

            why = fused.available(t.device)
        if not decided.fused or why is not None:
            if want:
                raise PorosConfigError(f"fused_compute=True cannot run here: {why}.",
                                       remediation="Set fused_compute: false (PEFT's modules).")
            if why is not None and cuda:  # a Mac or the CPU has nothing to route: no reason
                logger.info("fused compute off: %s", why)
                self.reasons.append(why)
            self.note(fused_compute=False)
            return
        from poros.core import fused

        counts = fused.install(t.model)
        ran = bool(counts["layers"] or counts["swiglu_mlps"] or counts["linears"])
        if cuda and fused.attn32_installed(t.model):  # the record says what runs those calls
            self.note(attention_unmasked="attn32",
                      attention_unmasked_reason=ATTENTION_UNMASKED_ATTN32)
        if ran and cuda:  # a dense Qwen3.5's layers replayed from CUDA graphs at short rows
            from poros.core.fused import layer_graphs

            self.two_passes()
            graphed = layer_graphs.install(t.model)
            if graphed:
                self.note(layer_graphs=graphed)
                self.fit_graphs()
        if ran and cuda and hasattr(t.model, "modules") and fused.fixed_gemms(t.model):
            self.note(frozen_gemms="pinned")
        if not ran:
            why = "; ".join(fused.refusals(t.model)) or "no LoRA layer the fused compute takes"
            if want:
                raise PorosConfigError(f"fused_compute=True cannot run here: {why}.",
                                       remediation=_RANK_REMEDY)
            logger.info("fused compute off: %s", why)
            self.reasons.append(why)
        self.note(fused_compute=ran)

    def two_passes(self) -> None:
        """Whether this run's Muse Glimmer layers take their own two passes (``fused.two_passes``:
        glimmer_layer, both passes' layer graphs, frozen_keep and the spans with it), decided here
        alone, before a pass runs: a run set as those proven (poros.core.compute
        .glimmer_two_passes), each block one decoder layer, all eight linears of every one LoRA'd
        alike. Every other run keeps the fused pieces and the kept down outputs (down_keep)."""
        from poros.core import fused
        from poros.core.compute import glimmer_two_passes

        t = self._t
        layers = fused.glimmer_layers(t.model) if hasattr(t.model, "modules") else []
        if not layers:
            return
        ranks = {fused.glimmer_ranks(m) for m in layers}
        self.glimmer_two_passes = (
            glimmer_two_passes(t.config) and t.block_manager is not None
            and t.block_manager.num_blocks == len(layers) and len(ranks) == 1
            and None not in ranks and not fused.fixed_gemms(t.model))
        fused.two_passes(layers, self.glimmer_two_passes)
        if not self.glimmer_two_passes:
            self._keep_expected = 0

    def fit_graphs(self) -> None:
        """Muse Glimmer's layer graphs' budget, at most what an update without them leaves of this
        GPU: what the run holds now (its tables, adapters and quantization states), the adapters'
        gradients and Adam's moments to come, and the larger of the head's pass and one layer's
        backward. An 8 GiB card has room for none (1 x 4 <= 1,024 ran out of memory in the head
        with them); the values are the same (``layer_graphs.limit``). Another model's graphs keep
        their share of the card."""
        from poros.core.compute import graphs_room, head_pass_bytes, pass_rows
        from poros.core.fused import layer_graphs
        from poros.plan.estimate import layer_activation_bytes
        from poros.sss.tune import vram_budget

        t, cfg = self._t, self._t.config
        layer_graphs.limit(t.device, layer_graphs.budget_share(t.device))
        weight = getattr(_lm_head_or_none(t), "weight", None)
        usable = vram_budget(t.device)
        text = getattr(t.model.config, "get_text_config", lambda: t.model.config)().to_dict()
        if (text.get("model_type") != "muse_glimmer_text" or usable is None
                or t.block_manager is None or not isinstance(weight, torch.Tensor)):
            return
        shape = (pass_rows(cfg), cfg.max_seq_length)
        slab = (self._block_dequant_mb() << 20) // max(1, cfg.block_size or 4)
        blocks = 3 * slab // 4 * (cfg.block_size or 4)  # 4-bit, the one that runs and two coming
        head = head_pass_bytes(int(weight.shape[0]), shape[0] * shape[1]) + blocks // 3
        if weight.device != t.device:  # offloaded: its copy for the pass
            head += weight.numel() * weight.element_size()
        moments = 3 * sum(p.numel() * p.element_size() for p in t.model.parameters()
                          if p.requires_grad)
        # every micro-batch's last hidden state and its gradient, as the plan counts them
        micro = 1 if train_path(cfg) == "sequential" else cfg.gradient_accumulation_steps
        states = 2 * micro * shape[0] * shape[1] * int(text["hidden_size"]) * 4
        need = torch.cuda.memory_allocated(t.device) + moments + states + max(
            head, blocks + slab // 3 + layer_activation_bytes(text, "dense", [shape]))
        room = graphs_room(usable, need, slab)
        layer_graphs.limit(t.device, room)
        if self.glimmer_two_passes:
            self._keep_expected = max(0, int(usable - need - self._keep_headroom()
                                             - min(room, GLIMMER_GRAPHS)))  # _keep_room's
        if room < layer_graphs.budget_share(t.device):
            self.note(layer_graphs_gib=round(room / 2**30, 2))

    def install_attention(self) -> None:
        """A dense model's attention kernel, decided once for the run
        (poros.core.compute.attention_choice from the config, the attention heads, whether the
        model runs SDPA and the GPU's total memory: the same for a config on a card every time,
        whatever else holds memory and in every arm, streamed or resident): the memory-efficient
        kernel installed (poros.core.fused.attention.install_long_sdpa) or the math backend left
        as it is. Recorded on CUDA as ran_compute's attention and attention_reason; a Mac or the
        CPU records nothing (no kernel to choose), and memory_efficient_attention: true there
        is refused. A resume or an eval of a run then takes the run's recorded kernel
        (``keep_checkpoint_attention``)."""
        from poros.core.compute import ATTENTION_NEEDS_CUDA

        t = self._t
        want = getattr(t.config, "memory_efficient_attention", None)
        if t.device.type != "cuda" or t.model is None:
            if want:
                raise PorosConfigError(f"{ATTENTION_NEEDS_CUDA}; this run is on {t.device}.",
                                       remediation="Leave memory_efficient_attention unset.")
            return
        choice = self._attention_choice()
        self._say_attention(choice)
        self.apply_attention(choice.kernel, choice.reason)

    def _attention_choice(self) -> Any:
        """poros.core.compute.attention_choice for this run as its config stands now; a
        memory_efficient_attention: true the model's attention cannot take is refused."""
        from poros.core.compute import attention_choice, attention_softcap
        from poros.core.fused import attention

        t = self._t
        text = getattr(t.model.config, "get_text_config", lambda: t.model.config)()
        heads = int(getattr(text, "num_attention_heads", 0) or 0)
        total = int(torch.cuda.get_device_properties(t.device).total_memory)
        sdpa = all(getattr(c, "_attn_implementation", None) in ("sdpa", attention.LONG_NAME)
                   for c in attention._configs(_base(t.model)))
        choice = attention_choice(t.config, heads=heads, total_bytes=total, sdpa=sdpa,
                                  rows=self.pass_rows(),
                                  dropout=float(getattr(text, "attention_dropout", 0.0) or 0.0),
                                  attn_softcap=attention_softcap(t.model.config))
        if getattr(t.config, "memory_efficient_attention", None) is True \
                and choice.kernel != "efficient":
            raise PorosConfigError(f"memory_efficient_attention: true cannot run here: "
                                   f"{choice.reason}.",
                                   remediation="Leave memory_efficient_attention unset.")
        return choice

    def _say_attention(self, choice: Any) -> None:
        if (choice.kernel == "efficient"
                and getattr(self._t.config, "memory_efficient_attention", None) is None):
            logger.warning(ATTENTION_SWITCHED.format(reason=choice.reason))  # a default's change

    def reconsider_attention(self) -> None:
        """train() at another max_seq_length than the load's (``seq_len=``): the kernel decided
        again for the length it trains at, before the first forward and before a resume takes
        its checkpoint's. Nothing where no kernel was decided (no CUDA, a MoE model), or where a
        checkpoint's kernel was taken already (``attention_pinned``: a ``load_checkpoint``
        before ``train()``), which stands."""
        if "attention" not in self.ran or self._t.model is None or self.attention_pinned:
            return  # a checkpoint's kernel stands: a run's kernel never moves mid-run
        choice = self._attention_choice()
        if (choice.kernel, choice.reason) == (self.ran.get("attention"),
                                              self.ran.get("attention_reason")):
            return
        if choice.kernel != self.ran.get("attention"):
            self._say_attention(choice)
        self.apply_attention(choice.kernel, choice.reason)

    def pass_rows(self) -> int:
        """Rows one pass holds, for the run's choices: the first pass's own where it has been
        seen (``first_pass``), else poros.core.compute.pass_rows of the config (the recipe
        named, or the data's shape as resolved)."""
        from poros.core.compute import pass_rows

        if self._first_pass_rows is not None:
            return self._first_pass_rows
        return pass_rows(self._t.config)

    def first_pass(self, rows: int) -> None:
        """poros.Run's first pass, training or scoring, holds ``rows`` (a slice: a pair's two
        rows included), seen before its forward. The run's rows a pass become the larger of
        those and the config's (``pass_rows``): a pair under recipe "auto" raises 1 to 2, while
        a smaller first slice (a 1-row eval, a warm-up) never lowers the config's count. Where
        that raises it, the attention kernel and the run head are decided again, once; then
        never again for rows (one choice a run). A choice a checkpoint pinned stands."""
        if self._first_pass_rows is not None:
            return
        decided = self.pass_rows()
        effective = max(decided, int(rows))  # only ever more rows: a 1-row eval or warm-up
        self._first_pass_rows = effective  # slice never undoes the config's decision
        if effective != decided:
            self.reconsider_attention()
            self.reconsider_run_head()

    def apply_attention(self, kernel: str, reason: str) -> None:
        """Install ``kernel`` ("efficient": the memory-efficient kernel; else the model's own
        SDPA) and record it. Before any row of the run: at setup, or by a resume taking its
        checkpoint's kernel (``keep_checkpoint_attention``)."""
        from poros.core.compute import ATTENTION_NOT_SDPA
        from poros.core.fused import attention

        model = _base(self._t.model)
        if kernel == "efficient":
            if not attention.install_long_sdpa(model) and not _long_sdpa_on(model):
                kernel, reason = "math", ATTENTION_NOT_SDPA
        else:
            attention.uninstall_long_sdpa(model)
        self.note(attention=kernel, attention_reason=reason)

    def keep_checkpoint_attention(self, saved: Optional[dict]) -> None:
        """A resume, or an eval of a run's checkpoint, runs the kernel the run recorded (its
        poros_config.json's ran_compute), so another card or setting at a restart cannot change
        a run's bits midway or score it on another kernel than it trained on. A checkpoint whose
        config records no kernel (written before this setting, by 1.0.0, or on a device that
        records none) ran the math backend: so does its resume or eval; so does one with no
        readable config at all (``saved`` None: an older or a bare checkpoint). Where torch
        picks here (deterministic false), a recorded efficient kernel (set by its run) is still
        followed;
        a math or missing record leaves torch's choice, nothing having pinned math there."""
        if self.ran.get("attention") is None:
            return  # no kernel decided here (no CUDA, a MoE model)
        saved = saved if isinstance(saved, dict) else {}  # no readable config: nothing recorded
        self.attention_pinned = True  # this checkpoint's run's kernel, or torch's, from now on
        from poros.core.compute import restored_attention

        was = saved.get("ran_compute") or {}
        recorded = was.get("attention")
        deterministic = bool(getattr(self._t.config, "deterministic", True))
        # the one rule the plan takes too; apply_attention below falls back to math where the
        # model takes no other attention, as restored_attention says
        kernel = restored_attention(recorded, self.ran.get("attention"),
                                    deterministic=deterministic, sdpa=True)
        if kernel is None:
            return  # torch picked there, or picks here: nothing to keep
        if recorded not in ("efficient", "math"):
            reason = ATTENTION_UNRECORDED
        else:
            reason = ATTENTION_RESUMED.format(reason=was.get("attention_reason") or recorded)
        if kernel == "torch":
            # nothing pins the math backend with determinism off: the model's own SDPA, and the
            # record says what runs (torch picks), not math
            reason = ATTENTION_FREE_KEPT.format(reason=reason)
        if self.ran.get("attention") == kernel:
            return
        self.apply_attention(kernel, reason)

    def keep_checkpoint_experts(self, saved: Optional[dict]) -> None:
        """A resume, or an eval of a run's checkpoint, of a looped decoder (Inkling 2) whose run
        recorded the reference expert compute keeps it where moe_expert_compute is unset: the
        fused kernels gives other bits, so a run that trained on the reference does not change
        compute midway (a checkpoint written before they were the default, or on a card whose
        check failed). One that recorded fused runs fused where this card's check passes; where
        it fails, the reference runs, as compute_reason says. No readable config: this
        trainer's own choice stands."""
        if not isinstance(saved, dict) or getattr(self._t.config, "moe_expert_compute", None):
            return
        was = (saved.get("ran_compute") or {}).get("moe_expert_compute")
        if was != "reference" or self.ran.get("moe_expert_compute") != "fused":
            return
        from poros.moe.modules import ManagedMoeBlock

        for module in self._t.model.modules():
            if isinstance(module, ManagedMoeBlock):
                module.expert_compute = "reference"
        self.reasons.append(EXPERTS_RESUMED)
        self.note(moe_expert_compute="reference")

    # -- poros.Run's LM head at long rows -----------------------------------------------------

    def install_run_head(self) -> None:
        """poros.Run's LM head on a dense CUDA model (``DeviceHead.run_head``), decided once a
        run (poros.core.compute.head_choice from the card's total memory, max_seq_length, the
        rows a pass and the vocabulary, or chunked_head where set): "chunked", the per-token log
        probabilities a chunk of rows at a time; "full", the logits as before. Recorded as
        ran_compute's run_head and run_head_reason. A head that is not a frozen linear without
        a bias computing in fp32 (a trained or LoRA head) stays on the full logits, said why;
        chunked_head: true there is refused. No CUDA, a MoE model or a Mac: nothing (the full
        logits; chunked_head: true is refused, at setup, before any training, unless the run's
        loss already runs in chunks, which chunks poros.Run's head too)."""
        t = self._t
        want = getattr(t.config, "chunked_head", None)
        if (t.model is None or getattr(t, "_metal", False) or t.device.type != "cuda"
                or getattr(t.model, "_poros_moe_store", None) is not None):
            # a MoE model's poros.Run head is chunked only by its chunked loss (a looped
            # decoder's, or chunked_softcap_loss); chunked_head: true elsewhere would be ignored
            if want and getattr(getattr(t, "head", None), "softcap_loss", None) is None:
                raise PorosConfigError(HEAD_REFUSED.format(why=HEAD_NEEDS_DENSE_CUDA),
                                       remediation=HEAD_REMEDY)
            return
        choice = self._run_head_choice()  # a chunked soft-capped loss decides it chunked
        self.apply_run_head(choice.kernel, choice.reason)

    def head_inputs(self, pinned: Optional[str] = None,
                    pinned_reason: Optional[str] = None) -> Any:
        """What decides poros.Run's head here (poros.core.compute.RunHeadInputs), read from the
        loaded model and the card: the plan reads the same from config.json for its card. A
        checkpoint's head (``pinned``) stands on any card, so its card is not read."""
        from poros.core.compute import RunHeadInputs

        t = self._t
        lm_head = _lm_head_or_none(t)
        weight = getattr(lm_head, "weight", None)
        return RunHeadInputs(
            dense_cuda=True,
            loss_chunked=getattr(t.head, "softcap_loss", None) is not None,
            linear_no_bias=isinstance(lm_head, nn.Linear) and lm_head.bias is None,
            frozen=isinstance(weight, torch.Tensor) and not weight.requires_grad,
            table_fp32=_fp32_head(t),
            vocab=int(weight.shape[0]) if isinstance(weight, torch.Tensor) else 0,
            total_bytes=(None if pinned is not None
                         else int(torch.cuda.get_device_properties(t.device).total_memory)),
            rows=self.pass_rows(), pinned=pinned, pinned_reason=pinned_reason,
            graphed=_graphed_model(t.model))

    def _run_head_choice(self) -> Any:
        from poros.core.compute import run_head_decision

        t = self._t
        choice = run_head_decision(t.config, self.head_inputs())
        if getattr(t.config, "chunked_head", None) is True and choice.kernel != "chunked":
            raise PorosConfigError(HEAD_REFUSED.format(why=choice.reason),
                                   remediation=HEAD_REMEDY)
        return choice

    def _plain_head(self) -> bool:
        """The LM head is a frozen linear without a bias computing in fp32: what the chunked run
        head computes (a trained or LoRA head, or another kind, stays on the full logits)."""
        t = self._t
        lm_head = _lm_head_or_none(t)
        weight = getattr(lm_head, "weight", None)
        return (isinstance(lm_head, nn.Linear) and lm_head.bias is None
                and isinstance(weight, torch.Tensor) and not weight.requires_grad
                and _fp32_head(t))

    def keep_checkpoint_run_head(self, saved: Optional[dict], *, resume: bool) -> None:
        """A resume, or an eval of a run's checkpoint, takes poros.Run's head as the run
        recorded it (its poros_config.json's ran_compute run_head); a checkpoint that recorded
        none (1.0.0, or any run before this choice) ran the full logits, and so does its resume
        or eval. A resume whose config sets chunked_head against the record is refused; a
        recorded chunked head this model cannot take here, or where no run head is chosen (no
        CUDA, a MoE model), is refused. The head then stays (``run_head_pinned``) until a new
        run is declared. A checkpoint with no readable config (an older or a bare one) recorded
        nothing: the full logits."""
        t = self._t
        was = ((saved if isinstance(saved, dict) else {}).get("ran_compute") or {}).get(
            "run_head")
        if "run_head" not in self.ran:  # no run head here: the full logits, as before
            if was == "chunked":
                raise PorosConfigError(HEAD_REFUSED.format(why=HEAD_NOT_HERE),
                                       remediation=HEAD_REMEDY)
            return
        from poros.core.compute import run_head_decision

        saved = saved if isinstance(saved, dict) else {}
        self.run_head_pinned = True
        kept = run_head_decision(t.config, self.head_inputs(
            pinned=was if was in ("chunked", "full") else "",
            pinned_reason=(saved.get("ran_compute") or {}).get("run_head_reason")))
        was, reason = kept.kernel, kept.reason
        if resume and "chunked_head" in t.config.model_fields_set \
                and t.config.chunked_head is not None \
                and bool(t.config.chunked_head) != (was == "chunked"):
            raise PorosConfigError(HEAD_RESUME_CLASH.format(was=was),
                                   remediation=HEAD_RESUME_FIX.format(
                                       value=str(was == "chunked").lower()))
        if was == "chunked" and not self._plain_head():
            raise PorosConfigError(HEAD_REFUSED.format(why=HEAD_NOT_PLAIN_HERE),
                                   remediation=HEAD_REMEDY)
        if (was, reason) != (self.ran.get("run_head"), self.ran.get("run_head_reason")):
            self.apply_run_head(was, reason)

    def apply_run_head(self, kernel: str, reason: str) -> None:
        """Set poros.Run's head and record it, before any row of the run."""
        self._t.head.run_head = kernel
        self.note(run_head=kernel, run_head_reason=reason)

    def reconsider_run_head(self) -> None:
        """train() at another max_seq_length than the load's: the run head decided again for
        the length it trains at, before any forward; one taken from a checkpoint
        (``run_head_pinned``) stands."""
        if ("run_head" not in self.ran or self._t.model is None or self.run_head_pinned
                or self._t.head.softcap_loss is not None):  # a chunked loss decides it
            return
        choice = self._run_head_choice()
        if (choice.kernel, choice.reason) != (self.ran.get("run_head"),
                                              self.ran.get("run_head_reason")):
            self.apply_run_head(choice.kernel, choice.reason)

    def keep_checkpoint_head_loss(self, saved: Optional[dict], *, resume: bool) -> None:
        """A resume, or an eval of a run's checkpoint, computes a soft-capped head's loss as the
        run did (its poros_config.json's ran_compute softcap_loss, or, with none recorded, the
        full logits): another chunked_softcap_loss at a restart cannot change the loss midway.
        A resume whose config sets chunked_softcap_loss against the record is refused. A looped
        decoder always takes the chunked loss; a head with no cap has nothing to keep. A
        checkpoint with no readable config recorded nothing: the full logits."""
        t = self._t
        if (t.model is None or getattr(t, "head", None) is None
                or getattr(t, "_metal", False)
                or getattr(t.model, "poros_visits", False)
                or t._final_logit_softcapping() is None):
            return
        saved = saved if isinstance(saved, dict) else {}  # no readable config: nothing recorded
        was = bool((saved.get("ran_compute") or {}).get("softcap_loss"))
        now = t.head.softcap_loss is not None
        if was == now:
            return
        if resume and "chunked_softcap_loss" in t.config.model_fields_set \
                and bool(t.config.chunked_softcap_loss) != was:
            raise PorosConfigError(SOFTCAP_LOSS_RESUME_CLASH.format(was=str(was).lower()),
                                   remediation=SOFTCAP_LOSS_RESUME_FIX.format(
                                       was=str(was).lower()))
        t.config.chunked_softcap_loss = was
        if was:
            why = softcap_loss_refusal(t.model, t._get_lm_head(), fused_ran=self.fused_ran,
                                       fp32_head=_fp32_head(t))
            if why is not None:
                raise PorosConfigError(SOFTCAP_LOSS_REFUSED.format(why=why),
                                       remediation=SOFTCAP_LOSS_REMEDY)
            t.head.softcap_loss = float(t._final_logit_softcapping())
        else:
            t.head.softcap_loss = None
        self.note(softcap_loss=was, softcap_loss_reason=SOFTCAP_LOSS_KEPT)

    def install_linear_attention(self) -> None:
        """A Qwen3.5 model's Gated DeltaNet layers, decided once for the run
        (poros.core.compute.linear_attention_choice from the model type, CUDA and the config's
        linear_attention, else POROS_LINEAR_ATTENTION): the transformers reference left as it is,
        or the kernel (or, asked for by name, the windowed path: bitwise where the row is a
        multiple of 64 tokens, else within about 1e-7) installed by poros.core.linear_attention
        at module level.
        Unset, the kernel on a CUDA GPU at every length (1.0.5), the reference without one. The
        kernel probes the card first and keeps the reference where the probe refuses. Recorded
        as ran_compute's linear_attention and linear_attention_reason; a model without Gated
        DeltaNet layers records nothing. A resume
        or an eval then takes the run's recorded mode (``keep_checkpoint_linear_attention``)."""
        from poros.core.arch_registry import registry_type
        from poros.core.compute import (
            linear_attention_choice,
            linear_attention_clash,
            linear_attention_forced,
        )

        t = self._t
        if t.model is None:
            return
        # the config's linear_attention, else the variable; a value none of the modes: refused
        # here too. The two set to different modes: the field for now, refused at a new run's
        # train(), or the checkpoint's mode where one is taken (said once there)
        forced = linear_attention_forced(t.config, fresh=False)
        self.linear_attention_clash = linear_attention_clash(t.config)
        choice = linear_attention_choice(
            t.config, model_type=registry_type(_base(t.model).config),
            cuda=t.device.type == "cuda", forced=forced)
        if choice is None:
            return
        if forced in ("kernel", "windowed") and choice.mode != forced:  # asked, not run: said
            logger.warning("linear attention: %s cannot run here, so this run will use the "
                           "reference (%s).", forced, choice.reason)
        # unset and on the reference: decided, kept, and serialized nowhere (an explicit request,
        # run or not, is recorded)
        self.linear_attention_quiet = forced is None and choice.mode == "reference"
        held = getattr(t.config, "_resumed_linear_attention", None)
        # (a bare checkpoint, with no poros_config.json, recorded nothing to decide from: the
        # setup decides, as keep_checkpoint_linear_attention leaves it)
        if (isinstance(held, dict) and not held.get("bare")
                and held.get("mode") not in ("kernel", "windowed")
                and choice.mode in ("kernel", "windowed")):
            # a resume known before the setup (poros train --resume-from, Run.open) whose
            # checkpoint ran the reference or recorded nothing: decided from it now, so nothing
            # of the kernel module is imported or probed for a mode the resume takes back out
            # (keep_checkpoint_linear_attention then records its reason), said as it says it
            was = "reference" if held.get("mode") == "reference" else ""
            reason = (LINEAR_ATTENTION_RESUMED.format(reason=held.get("reason") or was) if was
                      else LINEAR_ATTENTION_UNRECORDED)
            if choice.mode == "kernel":  # the switch back the setup would have said
                logger.warning(LINEAR_ATTENTION_REVERTED.format(mode="reference", reason=reason))
            self.note(linear_attention="reference", linear_attention_reason=choice.reason)
            self._reference_graphs()
            return
        self.apply_linear_attention(choice.mode, choice.reason)

    def apply_linear_attention(self, mode: str, reason: str) -> None:
        """Route the Gated DeltaNet layers through ``mode`` ("reference": the model's own
        forward) and record what runs. Before any row of the run: at setup, or by a resume or an
        eval taking its checkpoint's mode. The kernel where there is no CUDA GPU, or where the
        card's probe refuses it, keeps the reference (never the windowed path, which only the
        setting or the variable asks for), recorded and said; a model with no Gated DeltaNet
        module records the reference. One verdict per model: a model with a layer the kernel can
        never take stays on the reference, recorded and said before any row; the model's first
        call decides the rest (``linear_attention._ModelRule``), and nothing switches after it.
        A run that never left the reference touches nothing."""
        if mode == "windowed" and self._t.device.type != "cuda":  # measured on CUDA only
            from poros.core.compute import LINEAR_ATTENTION_WINDOWED_NO_CUDA

            logger.warning("linear attention: the windowed path cannot run here, so this run will "
                           "use the reference (%s).", LINEAR_ATTENTION_WINDOWED_NO_CUDA)
            mode, reason = "reference", LINEAR_ATTENTION_WINDOWED_NO_CUDA
        if mode == "reference" and self.ran.get("linear_attention") not in ("kernel",
                                                                             "windowed"):
            if self.linear_attention_quiet:  # kept, not serialized: nothing else is written
                self.ran.update(linear_attention=mode, linear_attention_reason=reason)
            else:
                self.note(linear_attention=mode, linear_attention_reason=reason)
            self._reference_graphs()
            return
        from poros.core import linear_attention

        if mode == "kernel":
            refused = self._linear_attention_kernel_refused()
            if refused is not None:
                logger.warning("linear attention: the kernel cannot run here, so this run will "
                               "use the reference (%s).", refused)
                mode, reason = "reference", refused
        model = _base(self._t.model)
        if mode == "reference":
            linear_attention.uninstall(model)
            self._reference_graphs()
        else:
            # the rule level where its blocks stream (the kernel: a blockwise loop recomputes a
            # block before its backward already, and the module level recomputed each layer again
            # inside it: 1.98 against 1.55 s an update, 16 of Qwen3.8-27B's layers, RTX 4090), or
            # for an active dropout inside a layer (the module level would draw new masks when
            # it recomputes the layer in its backward)
            blockwise = mode == "kernel" and getattr(self._t, "block_manager", None) is not None
            level = ("rule" if blockwise or _gdn_dropout(model) or self.ran.get("fused_compute")
                     else "module")  # fused: out_proj adds the residual (its grad)
            verdict = functools.partial(self._linear_attention_first_call, level)
            done = linear_attention.install(model, mode, level=level, device=self._t.device,
                                            on_verdict=verdict)
            if done["mode"] == "reference":  # a layer the kernel can never take
                reason = LINEAR_ATTENTION_LAYERS.format(why=done["why"])
                logger.warning("linear attention: %s", reason)
            elif done["mode"] != mode:
                reason = f"{done['mode']}: {done['why']}"
            if done["mode"] == "off":
                reason = f"reference: {done['why']}"
            mode = "reference" if done["mode"] in ("off", "reference") else done["mode"]
            logger.info("linear attention: %s (%s)", mode, reason)
        self.ran.pop("linear_attention_decided", None)  # another install's
        self.note(linear_attention=mode, linear_attention_reason=reason)
        if mode == "kernel":  # whether the model's first call has made its verdict yet
            self.note(linear_attention_decided=False)
            from poros.core.compute import LINEAR_ATTENTION_DEFAULT

            # the default says so in the debug log; a kernel asked for or kept, on the screen
            (logger.info if reason == LINEAR_ATTENTION_DEFAULT else logger.warning)(
                LINEAR_ATTENTION_SWITCHED.format(reason=reason))

    def _reference_graphs(self) -> None:
        """On CUDA, the reference rule replayed from CUDA graphs (the same kernels: the same
        values, poros.core.rule_graphs)."""
        if self._t.device.type == "cuda" and self._t.model is not None:
            from poros.core import rule_graphs

            if rule_graphs.install(_base(self._t.model)):
                logger.info("linear attention: the reference rule replays CUDA graphs")

    def install_precision(self) -> None:
        """config.precision on a dense model's kernels (after install_dense and
        install_linear_attention): "full" keeps both at fp32 accuracy; "fast" multiplies the
        linear-attention kernel and attn32 in one 16-bit product each (where they run).
        Recorded as ran_compute's precision, with what took it. A MoE model's expert optimizer
        with 8-bit moments took fast at its build, and recorded it then."""
        if getattr(getattr(self._t, "optimizer", None), "fp8", False):
            return
        want = getattr(self._t.config, "precision", "full") or "full"
        took = []
        if self._t.device.type == "cuda":
            if self.ran.get("linear_attention") == "kernel":
                from poros.core import linear_attention

                linear_attention.set_precision(want)
                took.append("linear attention")
            if self.ran.get("attention_unmasked") == "attn32":
                from poros.core.fused import attn32

                attn32.set_precision(want)
                took.append("full attention (attn32)")
        if want == "fast" and took:
            why = (f"{' and '.join(took)}: one 16-bit product a multiply, fp32 sums; "
                   "deterministic")
        elif want == "fast":
            want, why = "full", "precision fast asked, but no kernel that takes it runs here"
        else:
            why = None
            self.ran.pop("precision_reason", None)  # a fast run's, before a resume's full
        self.note(precision=want, **({"precision_reason": why} if why else {}))

    def keep_checkpoint_precision(self, saved: Optional[dict]) -> None:
        """A resume, or an eval, of a checkpoint runs the precision its run recorded
        (poros.preflight.resume.keep_precision), installed again on the mode it runs. No readable
        config (``saved`` None): this run's own stands."""
        if isinstance(saved, dict):
            from poros.preflight.resume import keep_precision

            keep_precision(self._t.config, (saved.get("ran_compute") or {}).get("precision"))
            self.install_precision()

    def keep_checkpoint_gemms(self, saved: Optional[dict]) -> None:
        """A resume, or an eval, of a checkpoint multiplies its frozen weights as its run did,
        pinned (POROS_PACK_MICRO_BATCHES) or not: they round otherwise. No readable config
        (``saved`` None): this run's own stands."""
        if not isinstance(saved, dict):
            return
        from poros.core import fused

        want = (saved.get("ran_compute") or {}).get("frozen_gemms") == "pinned"
        if fused.pin_gemms(self._t.model, want) != want:
            raise PorosConfigError(
                "This checkpoint's run used pinned GEMMs (POROS_PACK_MICRO_BATCHES=1), which this "
                "machine's cuBLASLt does not offer.", remediation="Resume it where it ran.")
        if want:
            self.note(frozen_gemms="pinned")
        elif self.ran.pop("frozen_gemms", None):  # the variable's, before this resume's
            self.note()
        self.two_passes()

    def _linear_attention_kernel_refused(self) -> Optional[str]:
        """Why the kernel cannot run on this device (no CUDA GPU, or the card's probe refuses
        it), else None."""
        from poros.core.compute import LINEAR_ATTENTION_NO_CUDA, LINEAR_ATTENTION_PROBE

        if self._t.device.type != "cuda":
            return LINEAR_ATTENTION_NO_CUDA  # decided without the kernel module
        from poros.core import linear_attention

        verdict = linear_attention.probe(self._t.device)
        if not verdict.get("ok"):
            return LINEAR_ATTENTION_PROBE.format(why=verdict.get("why"))
        return None

    def _linear_attention_first_call(self, level: str, path: str, why: str) -> None:
        """The model's one verdict, at its first call. The kernel: nothing to add. Not the
        kernel: every call of the run takes the reference rule, which at the module level is the
        windowed path's arithmetic and at the rule level the reference's; recorded and said."""
        if path == "kernel":
            self.note(linear_attention_decided=True)
            return
        self.ran.pop("linear_attention_decided", None)  # no longer the kernel
        mode = "windowed" if level == "module" else "reference"
        reason = LINEAR_ATTENTION_FIRST_CALL.format(mode=mode, why=why)
        logger.warning("linear attention: %s", reason)
        self.note(linear_attention=mode, linear_attention_reason=reason)

    def keep_checkpoint_linear_attention(self, saved: Optional[dict], *,
                                         resume: bool = False) -> None:
        """``_keep_checkpoint_linear_attention``, and where linear_attention and
        POROS_LINEAR_ATTENTION were set to different modes at setup: never a refusal (a run that
        continues from a checkpoint, or scores one, runs its recorded mode), said once
        (LINEAR_ATTENTION_CLASH_KEPT) on a model with linear-attention layers."""
        clash, self.linear_attention_clash = self.linear_attention_clash, None
        self._keep_checkpoint_linear_attention(saved, resume=resume)
        from poros.core.compute import LINEAR_ATTENTION_MOE_ONLY

        if (clash is not None and "linear_attention" in self.ran
                and self.ran.get("linear_attention_reason") != LINEAR_ATTENTION_MOE_ONLY):
            from poros.core.compute import (
                LINEAR_ATTENTION_CLASH_KEPT,
                LINEAR_ATTENTION_ENV,
                _env_mode,
            )

            logger.warning(LINEAR_ATTENTION_CLASH_KEPT.format(
                field=getattr(self._t.config, "linear_attention", None), env=LINEAR_ATTENTION_ENV,
                env_value=_env_mode(), mode=self.ran["linear_attention"]))

    def _keep_checkpoint_linear_attention(self, saved: Optional[dict], *,
                                          resume: bool = False) -> None:
        """A resume, or an eval of a run's checkpoint, runs the Gated DeltaNet mode the run
        recorded, so a restart on another card, length or setting cannot change a run's bits
        midway. A checkpoint that recorded none (every 1.0.0 one) ran the reference: so does its
        resume or eval. No readable config (``saved`` None), or a model without Gated DeltaNet
        layers: this trainer's own decision stands. A training ``resume`` of a kernel run where
        the kernel cannot run (no CUDA GPU, a probe that refuses the card) is refused
        (``PorosConfigError``): it would go on in other arithmetic; an eval scores both sides on
        the reference, recorded. So is a training ``resume`` of a kernel run whose checkpoint
        recorded a ``ran_path`` on one side of sequential and block-major while this start
        trains on the other (efficient and fast are one side); an eval is not."""
        from poros.core.compute import LINEAR_ATTENTION_MODES, LINEAR_ATTENTION_MOE_ONLY

        if not isinstance(saved, dict) or "linear_attention" not in self.ran:
            return
        if self.ran.get("linear_attention_reason") == LINEAR_ATTENTION_MOE_ONLY:
            return  # a MoE Qwen3.5: never routed, whatever a checkpoint says
        was = saved.get("ran_compute") or {}
        mode = was.get("linear_attention")
        if mode not in LINEAR_ATTENTION_MODES:
            mode, reason = "reference", LINEAR_ATTENTION_UNRECORDED
            if self.linear_attention_quiet:  # an unset run's checkpoint, or a 1.0.0 one: the
                self.ran.update(linear_attention=mode)  # reference, and still no trace
                return
        else:
            reason = LINEAR_ATTENTION_RESUMED.format(
                reason=was.get("linear_attention_reason") or mode)
            self.linear_attention_quiet = False  # a recorded mode: recorded again
        if mode in ("kernel", "windowed"):
            from poros.core.compute import LINEAR_ATTENTION_WINDOWED_NO_CUDA

            if mode == "kernel":
                refused = self._linear_attention_kernel_refused()
            else:  # the windowed path, as the kernel: only on a CUDA GPU
                refused = (LINEAR_ATTENTION_WINDOWED_NO_CUDA if self._t.device.type != "cuda"
                           else None)
            if refused is not None and resume:
                raise PorosConfigError(
                    (LINEAR_ATTENTION_RESUME_REFUSED if mode == "kernel"
                     else LINEAR_ATTENTION_WINDOWED_RESUME_REFUSED).format(why=refused),
                    remediation=LINEAR_ATTENTION_RESUME_REMEDY)
            ran = saved.get("ran_path") if mode == "kernel" and resume else None
            if ran in ("sequential", "efficient", "fast") and refused is None:
                # the path this start trains is final here: decided before the download, and
                # again at this length (PorosTrainer._fit_at_length) before this load
                now = train_path(self._t.config)
                if (ran != "sequential") != trains_block_major(self._t.config):
                    raise PorosConfigError(
                        LINEAR_ATTENTION_PATH_RESUME_REFUSED.format(ran=ran, now=now),
                        remediation=LINEAR_ATTENTION_PATH_RESUME_REMEDY.format(ran=ran))
            if refused is not None:  # an eval: both sides on the reference, said once
                reason = (LINEAR_ATTENTION_EVAL_REFERENCE if mode == "kernel"
                          else LINEAR_ATTENTION_WINDOWED_EVAL_REFERENCE).format(
                    recorded=was.get("linear_attention_reason") or mode, why=refused)
                if self.ran.get("linear_attention_reason") == reason:
                    return  # the base pass took it already; the adapter's load says nothing
                logger.warning("linear attention: %s", reason)
                # whatever setup installed (the kernel, or windowed by the variable) comes out
                self.apply_linear_attention("reference", reason)
                return
        if self.ran.get("linear_attention") == mode:
            # the same mode: why is now the checkpoint's provenance, not this setup's
            self.note(linear_attention_reason=reason)
        else:
            if self.ran.get("linear_attention") == "kernel":  # the setup line said kernel
                logger.warning(LINEAR_ATTENTION_REVERTED.format(mode=mode, reason=reason))
            self.apply_linear_attention(mode, reason)
        if (mode == "kernel" and resume and self.ran.get("linear_attention") == "kernel"
                and was.get("linear_attention_decided") is True):
            # the checkpoint's run had made its verdict: bound now, so its first call here cannot
            # choose another path. A run saved before its first call (or a checkpoint that does
            # not say) is restored undecided, as it was.
            from poros.core import linear_attention

            linear_attention.bind_kernel_verdict(_base(self._t.model), reason)
            self.note(linear_attention_decided=True)
        elif mode == "kernel" and resume and self.ran.get("linear_attention") == "kernel":
            # saved before its run's first call: undecided here too, whatever this run's rule had
            # decided since (a load into a used run is a fresh reopen)
            from poros.core import linear_attention

            linear_attention.reset_verdict(_base(self._t.model))
            self.note(linear_attention_decided=False)

    def auto_dequant_cache_mb(self) -> int:
        """nf4_dequant_cache_mb=None (auto): on the fast path, the largest block's dequantized
        4-bit weights (bf16), so a whole block's are kept, capped at half the device's memory;
        0 elsewhere (the efficient path, the sequential loop). (A quarter of a 24 GB
        card held 6 of a 72B block's 7.0 GB at block size 4: the rest were dequantized again
        for every micro-batch, 2,000 dequantizations an update where 560 would do.)"""
        if train_path(self._t.config) != "fast":
            return 0
        return self._block_dequant_mb()

    def _block_dequant_mb(self) -> int:
        """MiB of the largest block's dequantized 4-bit weights (bf16), at most half the
        device's memory; 0 where there are none (no CUDA, no bitsandbytes, no blocks)."""
        t = self._t
        bm = t.block_manager
        if bm is None or t.device.type != "cuda" or not torch.cuda.is_available():
            return 0
        try:
            import bitsandbytes as bnb
        except ImportError:
            return 0
        largest = 0
        for block in bm.blocks:
            n = 0
            for module in bm.get_block_modules(block.block_id):
                for m in module.modules():
                    if isinstance(m, bnb.nn.Linear4bit):
                        n += int(m.in_features) * int(m.out_features) * 2
            largest = max(largest, n)
        cap = torch.cuda.get_device_properties(t.device).total_memory // 2
        return int(min(largest, cap) >> 20) + 1 if largest else 0

    # -- a poros.moe model ------------------------------------------------------------------

    def moe_request(self) -> str:
        """The expert compute prepare_moe is asked for (poros.core.compute.choose on this
        device: ``auto`` where it picks fused, the model's layers deciding); a reason the default
        took the reference is recorded. An explicit ``fused`` this machine cannot run is
        refused."""
        from poros.core.compute import choose, triton_installed

        t = self._t
        cfg = t.config
        cuda, triton = t.device.type == "cuda", triton_installed()
        card = None
        if cuda:
            from poros.core.card import capability, triton_reason

            card = triton_reason(capability(t.device))
        if cfg.moe_expert_compute == "fused" and not (cuda and triton and card is None):
            raise PorosConfigError(
                "moe_expert_compute: fused needs a CUDA GPU with Triton installed"
                + ("" if cuda else f"; this run is on {t.device}")
                + (f"; {card}" if card else ""),
                remediation="Leave moe_expert_compute unset (the reference compute where fused "
                            "cannot run), or set it to reference.")
        if cfg.moe_expert_compute == "grouped" and cuda:  # pinned per host: said before the load
            from poros.moe import grouped

            try:
                grouped.activate()
            except (grouped.GroupedPinError, ImportError) as exc:
                raise PorosConfigError(
                    f"moe_expert_compute: grouped cannot run on this host: {exc}",
                    remediation="Leave moe_expert_compute unset (fused where it runs, else the "
                                "reference), or record a pin for this host with "
                                "scripts/moe_grouped_pin.py.") from exc
        choice = choose(cfg, entry="moe", cuda=cuda, triton=triton, gpu_reason=card)
        if choice.reason:
            self.reasons.append(choice.reason)
        return choice.moe_expert

    def prepare_moe(self, model: nn.Module, compute: str) -> "MoeReport":
        """prepare_moe on the loaded model, asked for ``compute``; records the expert compute
        that runs (and, where "auto" took the reference, why). An explicit fused the model's
        experts cannot take is a PorosConfigError."""
        from poros.moe.prepare import prepare_moe, streaming_config

        t = self._t
        config = t.config
        try:
            report = prepare_moe(
                model,
                streaming_config(
                    model.config,
                    # a plugin store's slabs are not NF4-sized: budget its own largest layer
                    # (and a store whose layers differ in size, Inkling 2's released experts)
                    store=None if (getattr(model, "_poros_store_plugin", None) is None
                                   and not hasattr(model._poros_moe_store, "max_layer_nbytes"))
                    else model._poros_moe_store,
                    lora_rank=config.lora_rank,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    seed=config.seed,
                    device=str(t.device),
                    expert_compute=compute,
                    expert_grouping=moe_grouping(config),
                    # block-major: one MoE layer per block, so its experts decode once for all G
                    dense_block_size=1 if trains_block_major(config) else None,
                    lora_target_modules=getattr(config, "lora_target_modules", None),
                ),
            )
        except ValueError as exc:  # an explicit fused the model's experts cannot take
            if "cannot run this model" not in str(exc):
                raise
            raise PorosConfigError(
                f"moe_expert_compute: fused: {exc}",
                remediation="Leave moe_expert_compute unset (the reference compute where fused "
                            "cannot run), or set it to reference.") from exc
        if report.expert_compute_reason:
            self.reasons.append(report.expert_compute_reason)
            logger.warning("moe_expert_compute: reference: %s", report.expert_compute_reason)
        self.note(moe_expert_compute=report.expert_compute)
        self._record_released_decoder(model)
        if compute in ("fused", "auto"):  # only then did prepare_moe consult the card's check
            self._record_fused_check(model)
        self._record_inkling_attention(model)
        return report

    def _record_fused_check(self, model: nn.Module) -> None:
        """Where a check on this card decided whether a family's own fused expert kernels run
        for this model's blocks (poros.moe.inkling2.fused.check: Inkling 2's softcapped
        experts), its verdicts, with the errors it measured against the reference compute, as
        ran_compute's fused_expert_check; not another model's or run's from the same process."""
        import sys

        module = sys.modules.get("poros.moe.inkling2.fused")
        found = module.verdicts_for(model.modules()) if module is not None else []
        if found:
            self.note(fused_expert_check=found[0] if len(found) == 1 else found)

    def _record_released_decoder(self, model: nn.Module) -> None:
        """A store of released expert bytes (Inkling 2 Mini's): which decoder turns them into
        weights on this device and why (poros.moe.inkling2.released.decoder: the Triton kernel
        where the card gives the torch decoder's bits, else the torch decoder; the same values),
        recorded as ran_compute's released_decoder. On CUDA this checks the kernel now, at
        setup, rather than at the first decode."""
        from poros.moe.inkling2.released import ReleasedExpertStore

        store = getattr(model, "_poros_moe_store", None)
        if isinstance(store, ReleasedExpertStore):
            self.note(released_decoder=store.decoder(self._t.device))
            store.on_decoder_switch(self._released_decoder_switched)
            self._record_in_gemm(model, store)

    def _record_in_gemm(self, model: nn.Module, store: Any) -> None:
        """Whether each released format's experts decode inside the fused GEMMs on this card
        (poros.moe.inkling2.fused._in_gemm_on: its probe, run now at setup), as ran_compute's
        released_in_gemm, ``{"nvfp4": bool, "mxfp8": bool}``."""
        if self._t.device.type != "cuda":
            return
        from poros.moe.inkling2 import fused as ink_fused
        from poros.moe.modules import ManagedMoeBlock

        seen: Dict[str, bool] = {}
        for module in model.modules():
            if not isinstance(module, ManagedMoeBlock) or module.store is not store:
                continue
            fmt = store.formats[module.layer_idx]
            if fmt not in seen and ink_fused._static_reason(module) is None:
                seen[fmt] = ink_fused._in_gemm_on(module, self._t.device, fmt)
        if seen:
            self.note(released_in_gemm=seen)

    def take_default_attention(self, choice: Dict[str, Any], texts: list) -> None:
        """The run's attention as decided once for its construction
        (``PorosTrainer._inkling_attention``), on the run's model before ``prepare_moe`` records
        it, so the model trains in the mode the plan and the check's arms were given: with the
        switch unset, fused on every text model where the decision is fused (from the default,
        whose first call must give the kernel: ``poros_attention_run["default"]``, or from the
        folder's history), or, where the default stayed eager on CUDA, the check's reason in
        compute_reason. A set switch, an eager decision otherwise, no CUDA: nothing."""
        from poros.moe.inkling2 import modeling

        if modeling.attention_setting() is not None:
            return
        decided = choice.get("default")
        if choice["mode"] == "fused":
            for text in texts:
                text.poros_attention = "fused"
                if decided:
                    text.poros_attention_run["default"] = True
            return
        if not decided or decided.get("verdict") is None:
            return
        reason = ATTENTION_DEFAULT_EAGER.format(why=decided["why"])
        if reason not in self.reasons:
            self.reasons.append(reason)
        self.note()

    def _record_inkling_attention(self, model: nn.Module) -> None:
        """An Inkling 2 model that runs the fused attention (POROS_INKLING_ATTENTION=fused, the
        mode its loaded checkpoint's run recorded, or a new run's default on CUDA, which adds
        ``mode_why``): recorded as ran_compute's
        inkling_attention, one dict owned by this run: ``mode``, then, once the model's first
        attention call has decided its one path (``modeling.model_verdict``: the card's check of
        every head size it has), the ``path`` (kernel or torch, kept for the whole run),
        ``why`` and the device, dtype and head sizes it was decided on; a torch path also in
        compute_reason. Eager, nothing is recorded."""
        texts = _text_models(model)
        if not texts or _attention_mode(model) != "fused":
            return
        # fused by default (take_default_attention), said in the record as long as it holds
        self._attention_by_default = any(t.poros_attention_run.get("default") for t in texts)
        self.note(inkling_attention={"mode": "fused", **self._attention_mode_why(),
                                     "path": "pending",
                                     "why": "checked at the first attention call"})
        for text in texts:
            text.poros_attention_run["decided"] = self._attention_decided
            if text.poros_attention_run.get("verdict") is not None:  # decided before this run
                self._attention_decided(text.poros_attention_run["verdict"])

    def _attention_decided(self, verdict: dict) -> None:
        """The model's one path, into the record; where the checkpoint this run loaded recorded
        another path (another card), that is kept as ``path_was`` and said once a run (an eval
        decides twice, for its base and its adapter: one warning)."""
        record = {"mode": "fused", **self._attention_mode_why(), **verdict}
        was = getattr(self, "_attention_path_was", None)
        if was is not None and was != verdict["path"]:
            record["path_was"] = was
            said = self.__dict__.setdefault("_attention_paths_said", set())
            if (was, verdict["path"]) not in said:
                said.add((was, verdict["path"]))
                logger.warning(ATTENTION_PATH_CHANGED.format(was=was, now=verdict["path"],
                                                             why=verdict["why"]))
        self._attention_path_was = None
        torch_reason = f"inkling attention: the torch tiling: {verdict['why']}"
        if verdict["path"] != "kernel" and torch_reason not in self.reasons:
            self.reasons.append(torch_reason)
        self.note(inkling_attention=record)

    def _attention_mode_why(self) -> Dict[str, str]:
        """``mode_why`` for the record where the fused attention was taken by default."""
        return ({"mode_why": ATTENTION_DEFAULT_FUSED}
                if getattr(self, "_attention_by_default", False) else {})

    def checkpoint_attention(self, ckpt: Any, *, resume: bool) -> Optional[Any]:
        """The attention a resume, or an eval of a run's checkpoint, of an Inkling 2 model takes:
        with POROS_INKLING_ATTENTION unset, the mode its checkpoint's run recorded
        (ran_compute's inkling_attention; none: the eager attention, which a checkpoint written
        before the switch existed ran); within fused, the path is whatever this card's check
        gives now. Set, a resume whose checkpoint recorded the other mode is refused here,
        before anything loads (a resume continues its run); an eval takes the setting. Returns
        what to call once the load has succeeded (None: nothing to take): the mode is the loaded
        model's, not the process's. Not asked for a new run from an adapter (``_weights_only``).
        No readable config: unset, the eager attention (no record), checked and taken as above;
        set, nothing changes."""
        import json
        from pathlib import Path

        from poros.moe.inkling2 import modeling

        model = self._t.model
        texts = _text_models(model)
        if not texts:
            return None
        setting = modeling.attention_setting()
        try:
            saved = json.loads((Path(ckpt) / "poros_config.json").read_text())
        except (OSError, ValueError):
            if setting is not None:
                return None  # set: the setting runs, as before
            saved = None  # unset: no record is the eager attention, checked and taken as one
        ran = saved.get("ran_compute") if isinstance(saved, dict) else None
        record = ran.get("inkling_attention") if isinstance(ran, dict) else None
        was = (record.get("mode") or "fused") if isinstance(record, dict) else "eager"
        path_was = record.get("path") if isinstance(record, dict) else None
        checked = ((getattr(self._t, "card_check", None) or {}).get("identity") or {}).get(
            "settings", {}).get("attention", "eager") if resume else None
        if checked is not None and getattr(self._t, "card_check", None) and (
                (setting or was) != checked):
            raise PorosConfigError(  # the on-card check ran the other attention
                ATTENTION_CHECK_CLASH.format(ckpt=ckpt, was=setting or was, checked=checked),
                remediation=ATTENTION_CHECK_FIX.format(was=setting or was))
        if setting is not None:
            if resume and setting != was:
                raise PorosConfigError(
                    ATTENTION_RESUME_CLASH.format(ckpt=ckpt, was=was, setting=setting),
                    remediation=ATTENTION_RESUME_FIX.format(was=was))
            # an eval with the other setting: the setting is honoured, and said (once an eval)
            note = ATTENTION_EVAL_OTHER.format(was=was, setting=setting) if setting != was else None

            def settled() -> None:
                if note is not None and getattr(self, "attention_eval_note", None) != note:
                    logger.warning(note)
                self.attention_eval_note = note
                if setting == was == "fused":  # the setting decides; the old path is compared
                    for text in texts:  # the next call decides again (the same check)
                        text.poros_attention_run["verdict"] = None
                    self._attention_path_was = (path_was if path_was in ("kernel", "torch")
                                                else None)

            return settled

        def take() -> None:
            self.attention_eval_note = None  # unset: the checkpoint's attention, nothing to say
            for text in texts:
                text.poros_attention = was
                text.poros_attention_run = {"verdict": None, "decided": None}
            # what an earlier load said of this model's attention no longer holds
            said = [r for r in self.reasons
                    if r == ATTENTION_FUSED_RESUMED or r.startswith("inkling attention")
                    or r.startswith(ATTENTION_DEFAULT_EAGER.split("{")[0])]
            self._attention_by_default = False  # the checkpoint's mode, not the default
            for reason in said:
                self.reasons.remove(reason)
            if was == "eager":
                if self.ran.pop("inkling_attention", None) is not None or said:
                    self.note()  # a fused record before this load: this model now runs eager
                return
            if ATTENTION_FUSED_RESUMED not in self.reasons:
                self.reasons.append(ATTENTION_FUSED_RESUMED)
            self._attention_path_was = path_was if path_was in ("kernel", "torch") else None
            self._record_inkling_attention(model)

        return take

    def _released_decoder_switched(self, verdict: dict) -> None:
        """The Triton decoder raised in the run and the torch decoder finishes it
        (poros.moe.inkling2.released.fall_back): recorded as what ran and, in compute_reason,
        why, so the run's records (config.resolved.json at its end, each checkpoint) say it."""
        self.reasons.append(f"released experts: {verdict['why']}")
        self.note(released_decoder=verdict)

    def install_moe(self) -> None:
        """With the fused expert compute running and fused_compute not false: the fused MoE
        path's extras (poros.core.fused.extras: attention through the memory-efficient SDPA
        kernel, RMSNorms in one kernel each way, the loss a chunk of rows at a time) and its head
        (``DeviceHead.moe_fused``), in every loop. The reference expert compute keeps
        transformers' modules. Records what ran."""
        t = self._t
        want = t.config.fused_compute
        if getattr(t.model, "poros_visits", False):
            # a decoder that runs as visits (Inkling 2) keeps its own attention, norms and
            # softcapped loss; its fused expert kernels are the experts' alone
            if want:
                raise PorosConfigError(LOOPED_NO_EXTRAS, remediation=LOOPED_NO_EXTRAS_FIX)
            self.note(fused_compute=False)
            return
        if t.device.type != "cuda" or self.ran.get("moe_expert_compute") != "fused":
            if want:
                raise PorosConfigError(
                    "fused_compute=True on a MoE model needs moe_expert_compute: fused on a CUDA "
                    "GPU.", remediation="Set moe_expert_compute: fused, or fused_compute: false.")
            self.note(fused_compute=False)
            return
        if want is False:
            self.note(fused_compute=False)
            return
        from poros.core.fused.extras import install_extras

        install_extras(t.model)
        self.note(fused_compute=True)
        lm_head = t._get_lm_head()
        text = getattr(t.model.config, "get_text_config", lambda: t.model.config)()
        t.head.moe_fused = (isinstance(lm_head, nn.Linear) and lm_head.bias is None
                            and not lm_head.weight.requires_grad
                            and t._final_logit_softcapping() is None
                            and not getattr(text, "output_router_logits", False)
                            and not getattr(t.config, "offload_embeddings_and_head", False)
                            and callable(getattr(t.model, "get_decoder", None)))

    def install_head_loss(self) -> None:
        """A soft-capped LM head's loss a chunk of rows at a time (``DeviceHead.softcap_loss``,
        poros.core.fused.head.softcap_ce_): always on a looped decoder (poros.moe.inkling2),
        new in this release; on any other soft-capped head only with ``chunked_softcap_loss``
        set, so a published run of one keeps its loss. Recorded (ran_compute's softcap_loss and
        softcap_loss_reason) wherever it was considered; a head with no cap, or a soft-capped
        one with the setting unset, records nothing. Not on a Mac (its own loop)."""
        t = self._t
        if t._metal or t.model is None:
            return
        from poros.core.compute import head_loss_chunked

        cap = t._final_logit_softcapping()
        looped = bool(getattr(t.model, "poros_visits", False))
        want = bool(getattr(t.config, "chunked_softcap_loss", False))
        if not head_loss_chunked(capped=cap is not None, looped=looped, want=want):
            return
        why = softcap_loss_refusal(t.model, t._get_lm_head(), fused_ran=self.fused_ran,
                                       fp32_head=_fp32_head(t))
        if why is not None:
            if want and not looped:
                raise PorosConfigError(SOFTCAP_LOSS_REFUSED.format(why=why),
                                       remediation=SOFTCAP_LOSS_REMEDY)
            self.note(softcap_loss=False, softcap_loss_reason=why)
            return
        t.head.softcap_loss = float(cap)
        self.note(softcap_loss=True,
                  softcap_loss_reason=SOFTCAP_LOSS_LOOPED if looped else SOFTCAP_LOSS_SET)

    def moe_cache_cap_bytes(self) -> Optional[int]:
        """moe_expert_cache_gib as bytes. Unset: 0 (one layer) on path efficient set by name,
        the lowest-VRAM path; None (no cap: what fits this GPU) elsewhere, a path left unset
        among it (grows_unset)."""
        gib = getattr(self._t.config, "moe_expert_cache_gib", None)
        if gib is None:
            return (0 if train_path(self._t.config) == "efficient"
                    and not grows_unset(self._t.config) else None)
        return int(float(gib) * (1 << 30))

    # -- the MoE expert cache ---------------------------------------------------------------

    def measure_budget(self) -> None:
        """When training starts: the VRAM this process may hold (poros.sss.tune.vram_budget),
        within which the expert cache is sized."""
        if self._t.device.type == "cuda":
            from poros.sss.tune import vram_budget

            self.vram_budget = vram_budget(self._t.device)

    def cache_prepared(self, capacity: int) -> None:
        """Record the expert cache prepare_moe gave the model (one layer's experts)."""
        set_cap = getattr(self._t.config, "moe_expert_cache_gib", None) is not None
        path = train_path(self._t.config)
        looped = getattr(getattr(self._t, "model", None), "poros_visits", False)
        reason = ("one layer: path efficient, the lowest-VRAM path"
                  if path == "efficient" and not set_cap and not grows_unset(self._t.config)
                  else "one layer: the sequential loop does not grow it"
                  if path == "sequential" and self._t.config.store != "ssd" and not looped
                  else CACHE_WAITS_FOR_STATE if _bounded_loop(getattr(self._t, "model", None))
                  else "one layer until update 1 is measured")
        self.record_cache(moe_expert_cache_bytes=capacity, reason=reason)
        waits = (WAITS_FOR_STATE if _bounded_loop(getattr(self._t, "model", None))
                 else "off until update 1 is measured")
        if _visit_runner(getattr(self._t, "model", None)) is not None:
            self.note(moe_visit_reuse=False, moe_visit_reuse_reason=(
                "off: path efficient, the lowest-VRAM path" if path == "efficient"
                and not set_cap else waits))
            if (_walks_visits(getattr(self._t, "model", None))
                    and trains_block_major(self._t.config) and self._t.device.type == "cuda"):
                self.note(visit_major=False, visit_major_reason=(
                    VISIT_MAJOR_WAITS if waits == VISIT_MAJOR_WAITS else waits))

    def cache_after_update(self, model: nn.Module, shapes: List[tuple[int, int]]) -> None:
        """A MoE update of micro-batches ``shapes`` (rows, length) ran: block-major on either
        store, or sequentially on the SSD store or for a looped decoder. Its peak is sized on
        before the next update (``cache_before_update``), once its optimizer step has allocated
        too (``stepped``: Adam's state is made at the first step). Update 1 sets the run's full
        shape."""
        cfg = self._t.config
        if self._full is None:
            # an update past it would drop the cache for the run (cache_before_update)
            length = min(cfg.max_seq_length, self.data_length or cfg.max_seq_length)
            self._full = (max(cfg.gradient_accumulation_steps, len(shapes)),
                          max([cfg.per_device_batch_size] + [r for r, _ in shapes]),
                          max([length] + [n for _, n in shapes]))
        self._pending, self._stepped = list(shapes), False
        self._pending_steps = self._steps
        if self._steps == 0:
            self._state_before_first_step(model, shapes)

    def _state_before_first_step(self, model: nn.Module, shapes: List[tuple[int, int]]) -> None:
        """Update 1's passes ran, its optimizer step not yet (the step makes Adam's state): a MoE
        model's ExpertAdamW keeps its bf16 moments and remainders in page-locked host RAM from
        the start (``ExpertAdamW.state_to_host``: the same stored bits; each step copies a
        parameter's up and back) only where they would not fit beside the run on the GPU: update
        1's allocated peak, plus the state's bytes, plus what an update at the run's full shape
        adds, plus the expert cache's headroom (``cache_headroom``), past the VRAM this process
        may hold. Where they fit they stay on the GPU (faster: Qwen4-35B-A3B on a full RTX 4090
        at four rows of 1,024 tokens, 1.85 s an update against 1.93 with them in host RAM). A
        looped decoder decides at its cache's sizing (``_state_to_host``); precision fast keeps
        8-bit moments on the GPU; ``POROS_OPTIMIZER_STATE=device`` keeps them there.
        Recorded as ran_compute's optimizer_state."""
        import os

        opt = getattr(self._t, "optimizer", None)
        dev = self._t.device
        if (dev.type != "cuda" or not torch.cuda.is_available() or _bounded_loop(model)
                or not hasattr(opt, "state_to_host") or getattr(opt, "host_state", False)
                or getattr(opt, "fp8", False) or getattr(model, "_poros_moe_store", None) is None
                or any(opt.state.values())):  # a resume's restored moments: kept where they are
            return
        if os.environ.get(OPTIMIZER_STATE_ENV, "").strip().lower() == "device":
            return
        hosted = [p for g in opt.param_groups for p in g["params"]  # what _hosts would move
                  if p.dtype == torch.bfloat16 and p.device.type == "cuda"]
        state = 3 * sum(p.numel() * p.element_size() for p in hosted)  # m, v, remainder
        if not state:
            return
        from poros.sss.tune import cache_headroom, vram_budget

        budget = min(int(self.vram_budget or vram_budget(dev) or 0), int(vram_budget(dev) or 0))
        if budget <= 0:
            return
        count, rows, length = self._full or (len(shapes), 1, 0)
        longer = 0.0
        if any(r < rows or n < length for r, n in shapes) or len(shapes) < count:
            from poros.plan.estimate import token_bytes

            text = getattr(model.config, "get_text_config", lambda: model.config)().to_dict()
            whole = token_bytes(text, path=train_path(self._t.config), entry="moe",
                                block_size=None, shapes=[(rows, length)] * count)
            this = token_bytes(text, path=train_path(self._t.config), entry="moe",
                               block_size=None, shapes=list(shapes))
            if whole is not None and this is not None:
                longer = max(whole - this, 0.0)
        peak = int(torch.cuda.max_memory_allocated(dev))
        expandable = getattr(self._t.config, "cuda_expandable_segments", False) is True
        margin = cache_headroom(budget, expandable)
        need = peak + state + int(longer) + margin
        if need <= budget:
            return
        opt.state_to_host()
        g = 2**30
        self.note(optimizer_state=(
            f"host: {state / g:.2f} GiB of the expert adapters' moments and remainders in "
            f"page-locked host RAM, copied up and back at each step: on the GPU they would take "
            f"the run past the {budget / g:.2f} GiB this process may hold ({peak / g:.2f} GiB "
            f"update 1's peak + {state / g:.2f} GiB + {longer / g:.2f} GiB for the run's longest "
            f"update + {margin / g:.2f} GiB headroom)"))
        logger.warning("Expert optimizer state in host RAM: %s", self.ran["optimizer_state"])

    def stepped(self) -> None:
        """The optimizer stepped: the update before it is measured through its step."""
        self._stepped = True
        self._steps += 1
        if self._dense_shapes is not None:  # a dense update 1, measured through its step
            shapes, self._dense_shapes = self._dense_shapes, None
            self._keep_dense_blocks(shapes)

    # -- a dense model's streamed blocks, kept on the GPU where they fit ---------------------

    def data_longest(self, tokens: Optional[int], shortest: int = 0) -> None:
        """The longest row (tokens) of every pass the run takes, where its data is known before
        update 1 (a recipe run's training and held-out rows, as built): kept blocks are sized
        beside an update at that length instead of max_seq_length (``_keep_dense_blocks``). A
        pass found longer gives blocks back first (``dense_fits``). ``shortest``: the shortest row
        (0: not known), for the layer graphs' share (``_keep_room``)."""
        self._data_longest, self._data_shortest = int(tokens) if tokens else None, int(shortest)

    def dense_fits(self, shapes: List[tuple[int, int]]) -> None:
        """An update (or a sequential pass) of micro-batches ``shapes`` runs next. Where one is
        longer or wider than the full shape the kept blocks were sized beside, or there are more
        of them, enough kept blocks are streamed again first to free what it adds (the dequant
        cache too, where they are not enough), the kept frozen outputs before them: the
        same values, only where the bytes live changes. Nothing where neither is kept."""
        keep, down = (getattr(self._t, name, None) for name in ("_frozen_keep", "_down_keep"))
        if not (self._dense_ids or (keep and keep.budget) or (down and down.budget)) \
                or not shapes or not self._dense_full:
            return
        (rows, length), count = self._dense_full[0], len(self._dense_full)
        if (len(shapes) <= count and max(r for r, _ in shapes) <= rows
                and max(n for _, n in shapes) <= length):
            return
        from poros.plan.estimate import token_bytes

        t, cfg = self._t, self._t.config
        full = [(max([rows] + [r for r, _ in shapes]), max([length] + [n for _, n in shapes]))] * (
            max(count, len(shapes)))
        text = getattr(t.model.config, "get_text_config", lambda: t.model.config)().to_dict()
        args = dict(path=train_path(cfg), entry="dense", block_size=cfg.block_size)
        now = token_bytes(text, shapes=full, **args)
        was = token_bytes(text, shapes=self._dense_full, **args)
        need = None if now is None or was is None else int(max(now - was, 0)) - self._dense_spare
        if keep and keep.budget and (need is None or need > 0):
            given = keep.budget if need is None else min(keep.budget, need)
            for block in keep.blocks:
                self._t.block_manager.release_block(block)
            keep.resize(keep.budget - given, self._t.device)  # the rest is computed again
            need = None if need is None else need - given
            self.note(frozen_kept_gib=round(keep.budget / 2**30, 2))
        if down and down.budget and (need is None or need > 0):
            down.budget, given = 0, down.budget  # those outputs are computed again from here
            need = None if need is None else need - given
            self.note(down_kept_gib=0)
        bm, back = t.block_manager, []
        while self._dense_ids and (need is None or need > 0):  # unknown: every one goes back
            block = self._dense_ids.pop()
            freed = bm.stream_again([block])
            back.append(block)
            if need is not None:
                need -= freed
        cache = getattr(t, "_nf4_dequant_cache", None)
        if (need is None or need > 0) and cache is not None and cache.max_bytes > 0:
            need = None if need is None else need - cache.max_bytes
            cache.max_bytes = 0  # its blocks dequantize a micro-batch at a time from here
        self._dense_full, self._dense_kept = full, len(self._dense_ids)
        self._dense_spare = max(0, -need) if need is not None else 0
        if t.device.type == "cuda":
            torch.cuda.empty_cache()
        why = (f"{len(back)} kept blocks streamed again before an update of {full[0][0]} x "
               f"{full[0][1]} tokens, longer than the {rows} x {length} they were kept beside")
        self.note(resident_blocks_kept=self._dense_kept, resident_blocks_reason=why)
        logger.warning("dense blocks: %s", why)

    def dense_pass(self, shape: tuple[int, int]) -> None:
        """A sequential pass of a dense model's micro-batch ``shape`` (rows, padded length) began:
        kept for ``dense_update`` at the end of its update's passes (``dense_fits`` first)."""
        self.dense_fits([shape])
        if self._dense_kept is None:
            self._dense_passes.append(shape)

    def dense_update(self, shapes: Optional[List[tuple[int, int]]] = None) -> None:
        """A dense model's update of micro-batches ``shapes`` (``dense_pass``'s where None) ran,
        its frozen blocks streamed: the first one sizes, once its optimizer step has run too
        (``stepped``), the blocks that stay on the GPU from then on (``_keep_dense_blocks``)."""
        shapes = list(shapes) if shapes is not None else self._dense_passes
        self._dense_passes = []
        if self._dense_kept is None and shapes:
            self._dense_kept, self._dense_shapes = 0, shapes

    def dense_spans(self, shapes: List[tuple[int, int]]) -> List[range]:
        """Which micro-batches of an update (``shapes``: rows, length) go forward and back together
        (``FrozenKeep.spans``): all of them, or, where the run keeps values for the
        rematerialization, those whose values pay. Update 1, which keeps none yet, already goes as
        the ones after it are expected to: host RAM then never holds the block inputs of more of
        them (8 x 2,048 tokens of Muse Glimmer 30B: 22 GiB, one at a time 2.8)."""
        t = self._t
        if self._keep_expected and self._dense_kept is None:
            room, self._keep_expected = self._keep_expected, 0
            keep = self._frozen_keep()
            if keep is not None:
                self._measure(keep)
                keep.budget, t._frozen_keep = room, keep
        keep = getattr(t, "_frozen_keep", None)
        if keep is None or not keep.budget:
            return [range(len(shapes))]
        from poros.core.fused.layer_graphs import tokens

        spans = keep.spans([tokens(shape, None)[1] for shape in shapes],
                           max(n for _, n in shapes))
        if not self._dense_group:
            self._dense_group = max(([shapes[g] for g in gs] for gs in spans),
                                    key=lambda group: sum(r * n for r, n in group))
        return spans

    def _measure(self, keep: Any) -> None:
        """``FrozenKeep.measure`` on the last block that streams."""
        bm, dev = self._t.block_manager, self._t.device
        last = max(set(range(bm.num_blocks)) - set(getattr(bm, "resident_block_ids", ())))
        keep.measure(bm.get_block_modules(last)[0], lambda: bm.load_block_for_inference(last, dev))
        bm.release_block(last)

    def _keep_room(self, longer: int) -> int:
        """``_dense_room`` for a model whose layers keep values for the rematerialization
        (poros.core.fused.frozen_keep: whatever room there is saves time, so on a large card it
        leaves KEEP_FREE, or the headroom a decided placement leaves where that is more).
        Its graphs come first (a layer without one waits for the host): what is left of
        GLIMMER_GRAPHS beside what update 1's peak has of them, or nothing where every row is past
        their length."""
        from poros.core.fused import layer_graphs

        dev = self._t.device
        graphed = self.ran.get("layer_graphs") and self._data_shortest <= layer_graphs.MAX_TOKENS
        layer_graphs.limit(dev, min(GLIMMER_GRAPHS, layer_graphs.budget(dev)) if graphed else 0)
        return self._dense_room(longer, self._keep_headroom(),
                                layer_graphs.left(dev) if graphed else 0)

    def _keep_headroom(self) -> int:
        """KEEP_FREE of a card of more than KEEP_CARD; a smaller one leaves what any run does."""
        card = torch.cuda.get_device_properties(self._t.device).total_memory
        return int(KEEP_FREE * card) if card > KEEP_CARD else 0

    def _dense_room(self, longer: int, headroom: int = 0, graphs: Optional[int] = None) -> int:
        """Bytes the run leaves free for kept blocks (``_keep_dense_blocks``): the budget (the
        lower of the one measured when training started and now) less the reserved peak so far,
        ``longer``, the headroom a decided placement leaves (poros.plan.make: the larger of
        HEADROOM_SHARE of the card and HEADROOM_MIN_GIB) and the layer graphs' budget."""
        from poros.plan.make import HEADROOM_MIN_GIB, HEADROOM_SHARE
        from poros.sss.tune import vram_budget

        dev = self._t.device
        budget = min(int(self.vram_budget or 0), int(vram_budget(dev) or 0))
        total = torch.cuda.get_device_properties(dev).total_memory
        headroom = max(headroom, HEADROOM_MIN_GIB * 2**30, HEADROOM_SHARE * total)
        if graphs is None:  # the layer graphs' budget (poros.core.fused.layer_graphs)
            from poros.core.fused import layer_graphs

            graphs = layer_graphs.held_back(dev) if self.ran.get("layer_graphs") else 0
        return int(budget - torch.cuda.max_memory_reserved(dev) - longer - headroom - graphs)

    def _keep_dense_blocks(self, shapes: List[tuple[int, int]]) -> None:
        """Keep as many of a dense model's streamed blocks on the GPU as the room update 1 left
        holds: the budget (the lower of the one measured when training started and now) less
        update 1's reserved peak, what an update at the run's full shape would add beside it
        (config.json's bound, ``token_bytes``) and the headroom a decided placement leaves
        (``poros.plan.make.headroom_gib``); spread evenly (``resident_block_ids``). A kept block
        is the same tensors, never copied again: when bytes move changes, never which, so no
        value does (``resident_blocks``). Recorded as ran_compute's resident_blocks_kept.
        ``POROS_KEEP_BLOCKS=0`` streams them all."""
        import os

        t = self._t
        bm = t.block_manager
        keep, t._frozen_keep = getattr(t, "_frozen_keep", None), None  # dense_spans'
        if (bm is None or t.device.type != "cuda" or getattr(t, "_metal", False)
                or getattr(bm, "ssd_store", None) is not None or self.vram_budget is None
                or os.environ.get("POROS_KEEP_BLOCKS", "1").strip() == "0"):
            return
        kept = set(getattr(bm, "resident_block_ids", ()))
        streamed = [b.block_id for b in bm.blocks if b.block_id not in kept]
        sizes = [sum(x.numel() * x.element_size() for x in bm._cpu_weight_store.get(b, {}).values())
                 for b in streamed]
        if not streamed or not all(sizes):
            return
        from poros.core.residency import resident_block_ids
        from poros.plan.estimate import token_bytes

        cfg = t.config
        # the longest pass the run takes: its data's longest row where known (data_longest),
        # else max_seq_length; a longer pass later gives blocks back first (dense_fits)
        length = min(cfg.max_seq_length, self._data_longest or cfg.max_seq_length)
        # the micro-batches as the layers see them: one of all their rows where block-major packs
        # them (poros.train.block_major._packs, which reports such shapes)
        packed = bool(getattr(t, "_packed_micro_batches", False))
        rows = cfg.per_device_batch_size * (cfg.gradient_accumulation_steps if packed else 1)
        full = [(max([rows] + [r for r, _ in shapes]), max([length] + [n for _, n in shapes]))] * (
            1 if packed else max(cfg.gradient_accumulation_steps, len(shapes)))
        text = getattr(t.model.config, "get_text_config", lambda: t.model.config)().to_dict()
        args = dict(path=train_path(cfg), entry="dense", block_size=cfg.block_size)
        # the micro-batches held at once: all of an update's, or the largest of its groups'
        ran = self._dense_group or shapes
        whole, this = (token_bytes(text, shapes=x, **args)
                       for x in (full[:len(ran)] if self._dense_group else full, ran))
        if whole is None or this is None:
            return
        keep = keep or self._frozen_keep()
        room = (self._dense_room if keep is None else self._keep_room)(int(max(whole - this, 0)))
        cache = ""
        if (train_path(cfg) == "efficient" and getattr(cfg, "nf4_dequant_cache_mb", 0) is None
                and not getattr(t, "_auto_cache_mb", None)):
            # first one block's dequantized weights for all its micro-batches (the fast path's
            # cache): each 4-bit weight is dequantized twice an update instead of three times a
            # micro-batch, where a kept block saves only its copies, which overlap the compute
            # (none where every row replays layer graphs, which have their own copy)
            from poros.core.fused import layer_graphs

            mb = 0 if (keep is not None and self.ran.get("layer_graphs")
                       and rows * length <= layer_graphs.MAX_TOKENS) else self._block_dequant_mb()
            if 0 < mb << 20 <= room:
                t._auto_cache_mb, room = mb, room - (mb << 20)
                cache = f"; one block's dequantized weights kept for its micro-batches ({mb} MiB)"
        hidden = int(text.get("hidden_size") or 0)
        room, last, kept = self._keep_frozen(keep, full, room, max(sizes), hidden)
        room, kept_down = self._keep_down(full, hidden, room)
        rest = streamed[:len(streamed) - last]
        n = min(len(rest), max(0, room) // max(sizes))
        ids = streamed[len(rest):] + [rest[i] for i in resident_block_ids(len(rest), n)]
        moved = bm.keep_resident(ids, t.device) if ids else 0
        self._dense_kept, self._dense_ids, self._dense_full = moved, list(ids[:moved]), full
        self._dense_spare = max(0, room) - n * max(sizes)
        said = (f"; its data's longest row is {length:,} tokens"
                if length < cfg.max_seq_length else "")
        why = (f"{moved} of {len(streamed)} streamed blocks kept on the GPU after update 1: "
               f"{max(0, room) / 2**30:.2f} GiB of room beside its peak, an update at the "
               f"full shape ({(whole - this) / 2**30:.2f} GiB more{said}) and the headroom{cache}"
               f"{kept}{kept_down}")
        self.note(resident_blocks_kept=moved, resident_blocks_reason=why)
        logger.info("dense blocks: %s", why)

    def _frozen_keep(self) -> Any:
        """The run's ``poros.core.fused.frozen_keep.FrozenKeep``, no room yet; None where nothing
        would be kept: only block-major keeps values, where ``two_passes`` says so."""
        from poros.core.fused import frozen_keep

        t = self._t
        if (not self.glimmer_two_passes or not frozen_keep.enabled()
                or train_path(t.config) == "sequential" or getattr(t, "_block_major_off", False)):
            return None
        return frozen_keep.FrozenKeep(0, t.model, t.block_manager.block_bytes())

    def _keep_down(self, full: List[tuple[int, int]], hidden: int, room: int) -> tuple[int, str]:
        """Before kept blocks (whose copies overlap the compute): room for the down linears'
        frozen outputs of an update at the run's full shape, rows padded to the layer graphs'
        64-token chunks, kept from the forward pass for the rematerialization
        (poros.core.fused.down_keep: one GEMM fewer a layer, the same bits); what does not fit is
        computed again. Returns the room left and the reason's words."""
        from poros.core.fused import down_keep

        t = self._t
        if train_path(t.config) == "sequential" or getattr(t, "_block_major_off", False):
            return room, ""  # only block-major's two passes keep them
        modules = getattr(t.model, "modules", None)
        mlps = sum(1 for m in modules() if getattr(m, "_poros_keep_down", False)
                   and "_poros_orig_forward" in vars(m)) if modules else 0  # the fused MLPs
        if not (mlps and hidden and down_keep.enabled()):
            return room, ""
        need = mlps * hidden * 2 * sum(r * -(-n // 64) * 64 for r, n in full)
        grant = min(need, max(0, room))
        if not grant:
            return room, ""
        t._down_keep = down_keep.DownKeep(grant)
        self.note(down_kept_gib=round(grant / 2**30, 2))
        return room - grant, (f"; first {grant / 2**30:.2f} GiB of {need / 2**30:.2f} for the down "
                              "linears' outputs kept for the rematerialization")

    def _keep_frozen(self, keep: Any, full: List[tuple[int, int]], room: int, block: int,
                     hidden: int) -> tuple[int, int, str]:
        """Before kept blocks (whose copies overlap the compute): room for ``keep``, at most the
        values of an update at the run's full shape, rows padded to the layer graphs' 64-token
        chunks; what does not fit is computed again, or in long rows waits in host RAM
        (``FrozenKeep.send``). First, as many of the last blocks (``block`` bytes each; copied
        twice in a row) as give host RAM back what the block inputs of a longer update than the
        first would take there: it holds no more than update 1 held. Returns the room left, those
        blocks' number and the reason's words."""
        if keep is None or room <= 0:
            return room, 0, ""
        t = self._t
        bm, offl = t.block_manager, t._boundary_offload
        if not keep.costs[0]:
            self._measure(keep)
        rows = [r * -(-n // 64) * 64 for r, n in full]
        last = 0
        if offl is not None:
            keep.budget, keep.input = room, hidden * 4 * bm.num_blocks
            # the most tokens held at once: shorter rows may go more at a time than the longest
            most = max(sum(r * -(-n * part // 512) * 64 for r, n in full[gs.start:gs.stop])
                       for part in range(1, 9) for gs in keep.spans(
                           [r * -(-n * part // 512) * 64 for r, n in full],
                           -(-max(n for _, n in full) * part // 8)))
            grows = offl.shrink(most * hidden * 4 * bm.num_blocks)
            last = min(-(-grows // block), room // block // 2, bm.num_blocks)
        need, room = keep.need(sum(rows), max(n for _, n in full)), room - last * block
        whole = min(need, room)
        keep.resize(whole, t.device, keep.slot_for(most, whole) if (
            offl and whole < need and max(n for _, n in full) >= keep.long) else 0)
        t._frozen_keep = keep
        self.note(frozen_kept_gib=round(keep.budget / 2**30, 2))
        return room - whole, last, (
            f"; first {last} last blocks for host RAM and {keep.budget / 2**30:.2f} GiB of "
            f"{need / 2**30:.2f} for the forward pass's frozen outputs, kept for the "
            "rematerialization, and the blocks the next one starts with")

    def state_restored(self) -> None:
        """A checkpoint's optimizer moments were loaded (a resume; the caller calls this only
        where the loaded state holds any: a checkpoint saved before the first step holds none):
        the next update's peak holds them beside its own transients, as an update after a step
        does, so it sizes what grows before the one after it. A bounded looped decoder's records
        that said it waits for update 2 (``CACHE_WAITS_FOR_STATE``, ``WAITS_FOR_STATE``) now
        name the first resumed update."""
        self._steps = max(self._steps, 1)
        if self.ran.get("moe_expert_cache_reason") == CACHE_WAITS_FOR_STATE:
            self.note(moe_expert_cache_reason=CACHE_WAITS_RESUMED)
        for key in ("moe_visit_reuse_reason", "visit_major_reason"):
            if self.ran.get(key) == WAITS_FOR_STATE:
                self.note(**{key: WAITS_RESUMED})

    def state_cleared(self) -> None:
        """A checkpoint was loaded whose optimizer holds no moments (one saved before the first
        step: poros.Run's save("start"), loaded fresh or into a run that has stepped since, a
        rewind). A bounded looped decoder's sizing goes back to a fresh run's: no steps counted,
        nothing pending, the run's full shape to be set again by its next update, and what grew
        given back -- the expert cache to its floor, the kept attention blocks and the visits'
        output reuse dropped, the visit-major loop undecided -- with the records saying it waits
        for update 2 again (``cache_prepared``). Update 1's peak would otherwise size them
        without the moments the next step makes. Where an update beyond the run's full shape
        had dropped the cache for the run (``_dropped``), it stays dropped and its records keep
        saying why. On CUDA the allocator then returns what it holds unused and the peak
        statistics restart, so the replay's sizing measures its own peak, as a fresh run's does.
        Other models' sizing is left as it was. When bytes move, never which: no value
        changes."""
        model = getattr(self._t, "model", None)
        if not _bounded_loop(model):
            return
        self._steps = self._pending_steps = 0
        self._pending, self._stepped = None, False
        self._sized = self._sized_full = False
        if not self._dropped:  # what grew goes back; the next update sets the full shape again
            self._full = None
            residency = _residency(model)
            if residency is not None and hasattr(residency, "shrink_to_floor"):
                residency.shrink_to_floor()
            runner = _visit_runner(model)
            if runner is not None:
                runner.drop_kept()
                runner.set_output_reuse(False)
            self._grown_reuse = self._grown_kept = 0
            if getattr(self._t, "_visit_major_arena", None) is not None:
                self._t._visit_major_arena = None
            self._visit_major_decided, self._visit_major_bytes = False, 0
            self.cache_prepared(int(getattr(residency, "_capacity", 0) or 0))
        device = self._t.device
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()  # the grown cache's segments, released before the reset
            torch.cuda.reset_peak_memory_stats(device)

    def cache_before_update(self, model: nn.Module, shapes: List[tuple[int, int]]) -> None:
        """Before a block-major MoE update of micro-batches ``shapes`` (rows, length). One beyond
        the run's full shape has no measured or estimated bound beside the cache, so the cache
        goes back to one layer for the rest of the run. Otherwise the update before it, measured
        through its optimizer step, sizes the cache (``_size``); one whose step has not run
        (``poros.Run``: another forward_backward before optim_step) waits for it."""
        pending = self._pending if self._stepped else None
        if pending is not None:
            self._pending = None
        if self._dropped or self._full is None:
            return
        count, rows, length = self._full
        if len(shapes) <= count and all(r <= rows and n <= length for r, n in shapes):
            if pending is not None:
                self._size(model, pending)
            return
        self._dropped = True
        residency = _residency(model)
        if residency is not None and hasattr(residency, "shrink_to_floor"):
            residency.shrink_to_floor()
        why = (f"one layer: an update beyond the run's full shape ({count} x {rows} rows x "
               f"{length} tokens) came, with no bound to size the cache beside")
        logger.warning("MoE expert cache: %s", why)
        self.record_cache(moe_expert_cache_bytes=getattr(residency, "_capacity", 0), reason=why)
        runner = _visit_runner(model)
        self._grown_reuse = self._grown_kept = 0  # what grew beside it goes too
        if runner is not None:  # the kept attention blocks go with the cache
            runner.drop_kept()
        if runner is not None and self.ran.get("moe_visit_reuse"):
            runner.set_output_reuse(False)
            self.note(moe_visit_reuse=False, moe_visit_reuse_reason=(
                f"off: an update beyond the run's full shape ({count} x {rows} rows x {length} "
                "tokens) came, with no bound to size it beside"))
        if (_walks_visits(model) and trains_block_major(self._t.config)
                and (self.ran.get("visit_major") or not self._visit_major_decided)):
            # its loop too, on or still to be decided: sequential, and its slabs go
            self.visit_major_off(VISIT_MAJOR_BEYOND.format(count=count, rows=rows,
                                                           length=length))

    # -- a looped decoder's loop ------------------------------------------------------------

    def visit_major_now(self, model: nn.Module, micro_batches: int) -> bool:
        """Whether a looped decoder's next update, of ``micro_batches``, runs visit-major
        (poros.train.visit_major) on a block-major path: where no GPU memory bounds it, at once;
        on a GPU, once update 1 and its optimizer step are measured and what it holds fits the
        room the run leaves (``_visit_major``, decided before the caches grow), else the
        sequential loop for the run. One micro-batch shares nothing: that update runs
        sequentially. Recorded as ran_compute's visit_major and visit_major_reason."""
        if not _walks_visits(model) or not trains_block_major(self._t.config):
            return False
        if self._t.device.type != "cuda":
            if not self._visit_major_decided:
                self._visit_major_decided = True
                self.note(visit_major=True, visit_major_reason=VISIT_MAJOR_NO_CUDA)
            return micro_batches >= 2 and bool(self.ran.get("visit_major"))
        # the update before, measured through its step, sizes what grows (as at an update's
        # first pass, cache_before_update): decided here, before the update chooses its loop
        if (self._stepped and self._pending is not None and not self._dropped
                and self._full is not None):
            pending, self._pending = self._pending, None
            self._size(model, pending)
        return micro_batches >= 2 and bool(self.ran.get("visit_major"))

    def visit_major_off(self, reason: str) -> None:
        """A looped decoder's visit-major loop off for the rest of the run, for ``reason``
        (recorded): its updates take the sequential loop, and its waiting gradients' host slabs
        go."""
        self._visit_major_decided, self._visit_major_bytes = True, 0
        if getattr(self._t, "_visit_major_arena", None) is not None:
            self._t._visit_major_arena = None
        self.note(visit_major=False, visit_major_reason=reason)

    def _visit_major(self, model: nn.Module, full: bool, shapes: List[tuple[int, int]]) -> int:
        """On a GPU, once: run visit-major where what it holds through the run's full shape
        (poros.train.visit_major.extra_bytes) fits the room the run leaves after update 1
        (poros.sss.tune.growth_room, beside what a longer update would add); recorded. Returns
        the device bytes it holds (0: off, or not decided yet)."""
        if self._visit_major_decided:
            # decided: the updates measured since ran it, so their peak holds its bytes already
            return 0
        if (not _walks_visits(model) or not trains_block_major(self._t.config)
                or self._t.device.type != "cuda"):
            return 0
        from poros.sss.tune import growth_room
        from poros.train.visit_major import extra_bytes

        count, rows, length = self._full
        if count < 2:
            self._visit_major_decided = True
            self.note(visit_major=False, visit_major_reason=VISIT_MAJOR_ONE)
            return 0
        longer = 0.0
        if not full:
            from poros.plan.estimate import token_bytes

            text = getattr(model.config, "get_text_config", lambda: model.config)().to_dict()
            path = train_path(self._t.config)
            whole = token_bytes(text, path=path, entry="moe", block_size=None,
                                shapes=[(rows, length)] * count)
            this = token_bytes(text, path=path, entry="moe", block_size=None, shapes=shapes)
            if whole is None or this is None:  # unsized: wait for an update at the full shape
                return 0
            longer = max(whole - this, 0.0)
        dtype = getattr(torch, str(self._t.config.torch_dtype), torch.bfloat16)
        need = extra_bytes(model, count, rows, length, torch.empty((), dtype=dtype).element_size())
        room = growth_room(self._t.device, budget=self.vram_budget, longer=int(longer))
        if room is None:
            return 0
        on = need <= room
        why = (VISIT_MAJOR_ON if on else VISIT_MAJOR_NO_ROOM).format(
            need=_gib(need), room=_gib(max(room, 0)))
        if on:  # the loop layers' gradients that wait for their turn, in pinned host RAM
            from poros.core.env import host_ram_free
            from poros.train.visit_major import HOST_MARGIN, waiting_host_bytes

            waiting = waiting_host_bytes(model, count)  # what their slabs lock, exactly
            free = host_ram_free()
            if free is not None and waiting + HOST_MARGIN > free * 2**30:
                on = False
                why = VISIT_MAJOR_NO_HOST.format(need=_gib(waiting), free=_gib(free * 2**30))
        if on:  # their slabs made now; what they decline waits on the device, counted there
            from poros.train.visit_major import reserve_waiting

            declined = reserve_waiting(self._t, model, count)
            if declined:
                need += declined
                on = need <= room
                why = (VISIT_MAJOR_ON if on else VISIT_MAJOR_NO_ROOM).format(
                    need=_gib(need), room=_gib(max(room, 0)))
            if not on:
                self._t._visit_major_arena = None  # the slabs go with it
        self._visit_major_decided, self._visit_major_bytes = True, need if on else 0
        self.note(visit_major=on, visit_major_reason=why)
        if on:
            logger.info("Looped decoder: visit-major from the next update (%s)", why)
        return self._visit_major_bytes

    def _visit_reuse(self, model: nn.Module, longer: int) -> int:
        """A looped decoder's expert-output reuse (VisitRunner.set_output_reuse): turned on where
        what it holds through the run's full shape (poros.plan.estimate.visit_reuse_bytes) fits
        the room the run leaves (poros.sss.tune.growth_room) and moe_expert_cache_gib's cap,
        which bounds all a run grows after update 1. Off, the run computes as without it, the
        same values. Returns the bytes it now holds beyond the measured peak (0: off, or already
        on and measured); recorded with why in ran_compute."""
        runner = _visit_runner(model)
        if runner is None or self.ran.get("moe_visit_reuse"):
            return 0
        if getattr(runner, "witness", None) is not None:
            # an asserted run's visit witness: with the reuse on, a visit's recompute would take
            # the forward's own expert output, which the witness could then not check
            self.note(moe_visit_reuse=False, moe_visit_reuse_reason=(
                "off: the visit witness is on (a family Poros has not validated), and it checks "
                "each recompute's expert compute, which the reuse would skip"))
            return 0
        from poros.plan.estimate import visit_reuse_bytes
        from poros.sss.tune import growth_room

        count, rows, length = self._full
        text = getattr(model.config, "get_text_config", lambda: model.config)().to_dict()
        need = int(visit_reuse_bytes(text, [(rows, length)]))
        if self.ran.get("visit_major"):  # visit-major: every micro-batch's entries at once
            need *= count
        room = growth_room(self._t.device, budget=self.vram_budget, longer=longer)
        cap = self.moe_cache_cap_bytes()
        if cap is not None:
            residency = _residency(model)
            floor = int(getattr(residency, "_capacity", 0) or 0)
            held = self._grown_reuse + self._grown_kept  # kept by an earlier sizing
            room = None if room is None else min(room, cap - floor - held)

        def gib(n: float) -> str:
            return f"{n / 2**30:.2f} GiB"

        if room is None:
            why = "off: no CUDA device to measure its room on"
        elif need <= 0 or need > room:
            why = (f"off: it holds {gib(need)} through the run's full shape, more than the "
                   f"{gib(max(room, 0))} the run leaves" if need > 0
                   else "off: config.json does not size it")
        else:
            why = f"on: it holds {gib(need)} through the run's full shape, within {gib(room)}"
        on = why.startswith("on")
        runner.set_output_reuse(on)
        self.note(moe_visit_reuse=on, moe_visit_reuse_reason=why)
        return need if on else 0

    def _state_to_host(self, model: nn.Module) -> int:
        """A looped decoder on CUDA (Inkling 2 Mini) whose expert cache cannot hold every
        expert: ExpertAdamW's bf16 moments and remainders move to page-locked host RAM
        (``ExpertAdamW.state_to_host``: each step copies a parameter's up and back; the same
        stored bits), so the cache grows into their bytes, which stream every update otherwise
        many times over. Returns the device bytes freed (0: not such a run, already moved,
        precision fast, or ``POROS_OPTIMIZER_STATE=device``). Recorded as ran_compute's
        optimizer_state."""
        import os

        opt = getattr(self._t, "optimizer", None)
        if (self._t.device.type != "cuda" or not _bounded_loop(model)
                or not hasattr(opt, "state_to_host")):
            return 0
        if os.environ.get(OPTIMIZER_STATE_ENV, "").strip().lower() == "device":
            self.note(optimizer_state=f"device: {OPTIMIZER_STATE_ENV}=device")
            return 0
        store = getattr(model, "_poros_moe_store", None)
        residency = _residency(model)
        if store is None or residency is None:
            return 0
        from poros.sss.tune import store_nbytes

        if store_nbytes(store) <= int(getattr(residency, "_capacity", 0) or 0):
            return 0
        freed = int(opt.state_to_host())
        if freed:
            torch.cuda.empty_cache()
            self.note(optimizer_state=(
                f"host: {freed / 2**30:.2f} GiB of the expert adapters' moments and remainders "
                "in page-locked host RAM, copied up and back at each step, so the expert cache "
                "holds more"))
        return freed

    def _size(self, model: nn.Module, shapes: List[tuple[int, int]]) -> None:
        """Size the expert cache to what fits (the module docstring) on the run's peak through an
        update of ``shapes``: after update 1, and again, larger only, after the first update at
        the run's full shape, if update 1 was smaller."""
        cfg = self._t.config
        if self._sized_full:
            return
        if self._pending_steps == 0 and _bounded_loop(model):
            # a looped decoder with its copies bounded (poros.moe.residency COPY_AHEAD_LOOPED)
            # sizes on update 2, the first whose peak holds the optimizer's state beside the
            # update's own transients: update 1's peak came before its step made the state
            return
        visit_major = 0
        if _walks_visits(model):  # a looped decoder's loop first (only where it is switched on):
            count, rows, length = self._full  # the largest of what it grows, a choice of loop
            full = len(shapes) >= count and all(r >= rows and n >= length for r, n in shapes)
            visit_major = self._visit_major(model, full, shapes)
        auto = grows_unset(cfg)
        if getattr(cfg, "moe_expert_cache_gib", None) is None and \
                train_path(cfg) == "efficient" and not auto:
            return  # one layer: recorded at prepare
        count, rows, length = self._full
        full = len(shapes) >= count and all(r >= rows and n >= length for r, n in shapes)
        if self._sized and not full:
            return
        longer = 0.0
        if not full:
            from poros.plan.estimate import token_bytes

            text = getattr(model.config, "get_text_config", lambda: model.config)().to_dict()
            whole = token_bytes(text, path=train_path(cfg), entry="moe", block_size=None,
                                shapes=[(rows, length)] * count)
            this = token_bytes(text, path=train_path(cfg), entry="moe", block_size=None,
                               shapes=shapes)
            if whole is None or this is None:  # unsized: wait for an update at the full shape
                self.record_cache(
                    moe_expert_cache_bytes=getattr(_residency(model), "_capacity", 0),
                    reason="one layer until an update at the run's full shape is measured "
                           "(config.json does not size a larger one)")
                return
            longer = max(whole - this, 0.0)
        from poros.moe.qwen4 import layer_graphs
        from poros.plan.estimate import layer_activation_bytes
        from poros.sss.tune import grow_expert_cache, keep_visit_blocks

        # a Qwen4 model's layer graphs: what they may grow to beyond update 1's, beside the room
        # left a layer's activations to grow to the full shape (theirs where they run as graphs)
        text = getattr(model.config, "get_text_config", lambda: model.config)().to_dict()
        act_room = 0.0 if full else (layer_activation_bytes(text, "moe", [(rows, length)])
                                     - layer_activation_bytes(text, "moe", shapes))
        longer += layer_graphs.held_back(self._t.device, rows * length, act_room)

        # a looped decoder's expert-output reuse first (it saves a visit's expert compute in
        # every backward), then its attention blocks (copied in at every visit, and small beside
        # the experts); the expert cache then leaves their bytes free
        # what the visit-major loop holds is left free, as a longer update's bytes are
        longer += visit_major
        # path left unset: the expert cache alone grows (efficient's other choices stand)
        reuse = 0 if auto else self._visit_reuse(model, int(longer))
        self._grown_reuse += reuse
        # moe_expert_cache_gib bounds all the run grows after update 1: the reuse and the kept
        # attention blocks come out of it, beside what the cache already holds; at a second
        # sizing, with what the first turned on or kept still held (only what is new here is
        # beyond the measured peak: ``longer``)
        cap = self.moe_cache_cap_bytes()
        floor = int(getattr(_residency(model), "_capacity", 0) or 0)
        # a looped decoder whose experts the cache cannot all hold: the optimizer's state to
        # host RAM first, its bytes taken off the measured peak (not where the cap leaves the
        # cache no room to grow)
        freed = (0 if cap is not None and cap - self._grown_reuse - self._grown_kept <= floor
                 else self._state_to_host(model))
        credit = {"credit": freed} if freed else {}
        kept = 0 if auto else keep_visit_blocks(
            model, self._t.device, budget=self.vram_budget, longer=int(longer) + reuse, **credit,
            max_bytes=None if cap is None
            else max(cap - floor - self._grown_reuse - self._grown_kept, 0))
        self._grown_kept += kept
        if kept:
            logger.info("Looped decoder: %.2f GiB of attention weights kept on the device",
                        kept / 2**30)
        # expandable segments' margin (poros.sss.tune.cache_headroom), a looped decoder's too:
        # the layer buffers its bounded copies leave on the copy stream are in the measured peak
        margin = ({"expandable": True}
                  if getattr(self._t.config, "cuda_expandable_segments", False) is True else {})
        fit = grow_expert_cache(
            model, self._t.device,
            None if cap is None else max(cap - self._grown_reuse - self._grown_kept, 0),
            budget=self.vram_budget, longer=int(longer) + reuse + kept, **credit, **margin)
        self._sized, self._sized_full = True, full
        if fit is not None:
            self.record_cache(moe_expert_cache_bytes=fit.capacity, reason=fit.reason())
            # block-major, or a sequential loop that grows it: said as what it is
            logger.warning("MoE expert cache %.2f GiB, sized on %s (%s)",
                           fit.capacity / 2**30,
                           "an update at the full shape" if full
                           else "update 2" if _bounded_loop(model) else "update 1", fit.reason())


#: ``POROS_OPTIMIZER_STATE=device`` keeps a looped decoder's optimizer state on the GPU (for
#: measurements): otherwise ``_state_to_host`` decides
OPTIMIZER_STATE_ENV = "POROS_OPTIMIZER_STATE"


def _visit_runner(model: Optional[nn.Module]) -> Any:
    """A looped decoder's visit runner (poros.moe.inkling2.visits), or None."""
    if model is None or not getattr(model, "poros_visits", False):
        return None
    get_decoder = getattr(model, "get_decoder", None)
    return getattr(get_decoder(), "poros_visit_runner", None) if get_decoder else None


def _walks_visits(model: Optional[nn.Module]) -> bool:
    """A looped decoder whose visit runner can run an update visit-major (its ``lockstep``
    replay, poros.train.visit_major)."""
    from poros.core import config as core_config

    # off in this release (poros.core.config.VISIT_MAJOR_ENABLED): nothing of it is sized or kept
    return core_config.VISIT_MAJOR_ENABLED and hasattr(_visit_runner(model), "lockstep")


def _bounded_loop(model: Optional[nn.Module]) -> bool:
    """Whether ``model`` is a looped decoder whose expert copies are bounded ahead of the compute
    (poros.moe.residency COPY_AHEAD_LOOPED): its expert cache is sized on update 2
    (CACHE_WAITS_FOR_STATE)."""
    if model is None or not getattr(model, "poros_visits", False):
        return False
    return int(getattr(_residency(model), "copy_ahead", 0) or 0) > 0


def _residency(model: nn.Module) -> Any:
    """A prepared MoE model's expert residency (one, shared by its layers), or None."""
    from poros.moe.modules import ManagedMoeBlock

    return next((m.residency for m in model.modules() if isinstance(m, ManagedMoeBlock)), None)


def _long_sdpa_on(model: nn.Module) -> bool:
    """Whether ``model``'s attention is routed through the long-row kernel already."""
    from poros.core.fused import attention

    return any(getattr(c, "_attn_implementation", None) == attention.LONG_NAME
               for c in attention._configs(model))


def _gdn_dropout(model: nn.Module) -> bool:
    """Whether a Gated DeltaNet layer of ``model`` holds a dropout that draws (p > 0)."""
    from poros.core import linear_attention

    return any(isinstance(m, nn.Dropout) and m.p > 0
               for layer in model.modules()
               if linear_attention._is_gated_linear_attention_module(layer)
               for m in layer.modules())


def _base(model: nn.Module) -> nn.Module:
    """A PEFT wrapper's base model, else ``model``."""
    base = getattr(model, "get_base_model", None)
    return base() if callable(base) else model


def softcap_loss_cap(model: nn.Module) -> Optional[float]:
    """The final logit soft cap a model's (text) config names, or None."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    from poros.core.compute import text_config_value

    cap = text_config_value(cfg, "final_logit_softcapping")  # its text config, as the head reads
    if cap is None:  # and, here as before, the wrapper's own
        cap = getattr(cfg, "final_logit_softcapping", None)
    return None if cap is None else float(cap)


def out_of_memory(trainer: Any, *, block_size: Optional[int], seq_len: Optional[int]) -> Any:
    """The out-of-memory error a training pass raises (``PorosOOMError``): its usual fix (on
    a MoE run, path=sequential and a shorter length: it takes no block_size; with adapters
    beside its experts, also lora_target_modules=experts, unless a resume or init_adapter fixed
    the adapter's shape), and for a looped decoder's run on the fused expert kernels also
    ``LOOPED_FUSED_OOM``."""
    from poros.core.config import train_path
    from poros.core.errors import OOM_MOE_LAYER_ADAPTERS, PorosOOMError
    from poros.moe.adapters import LayerLoraLinear

    # a MoE run takes no block_size: its hint names path=sequential and the length instead
    model = getattr(trainer, "model", None)
    moe = getattr(model, "_poros_moe_store", None) is not None
    err = PorosOOMError(block_size=None if moe else block_size, seq_len=seq_len,
                        moe_path=train_path(trainer.config) if moe else None,
                        resumed=bool(getattr(trainer, "_resumed", False)))
    # a resume, or a run from an adapter, keeps its adapter's shape: no other targets
    if (moe and not getattr(trainer, "_resumed", False)
            and not getattr(trainer.config, "init_adapter", None)
            and any(isinstance(m, LayerLoraLinear) for m in getattr(model, "modules", list)())):
        err.info.remediation = f"{err.info.remediation} {OOM_MOE_LAYER_ADAPTERS}"
    return with_reference_remedy(err, trainer)


def with_reference_remedy(err: Any, trainer: Any) -> Any:
    """``err`` (a ``PorosOOMError``) with ``LOOPED_FUSED_OOM`` after its own fix and marked for
    the CLI's out-of-memory screen (``reference_remedy``), for a looped decoder's run on the
    fused expert kernels; any other run's error as it is."""
    if looped_fused(trainer):
        err.info.remediation = f"{err.info.remediation} {LOOPED_FUSED_OOM}".strip()
        err.reference_remedy = LOOPED_FUSED_OOM  # the CLI's out-of-memory screen shows it too
    return err


def looped_fused(trainer: Any) -> bool:
    """Whether ``trainer``'s run is a looped decoder's (Inkling 2) on the fused expert kernels."""
    ran = getattr(getattr(trainer, "compute", None), "ran", None) or {}
    return bool(getattr(getattr(trainer, "model", None), "poros_visits", False)
                and ran.get("moe_expert_compute") == "fused")


def softcap_loss_refusal(model: nn.Module, lm_head: nn.Module, *, fused_ran: bool = True,
                         fp32_head: bool = True) -> Optional[str]:
    """Why the chunked soft-capped loss cannot run on ``model`` (one of the SOFTCAP_LOSS_*
    reasons), or None where it can: the one rule for the run (``install_head_loss``) and the
    on-card check of a carried family (poros.moe.card_check), which steps on the run's loss.
    ``fp32_head``: a dense head computes in fp32 (its table dtype), as the fused head needs."""
    moe = getattr(model, "_poros_moe_store", None) is not None
    text = getattr(model.config, "get_text_config", lambda: model.config)()
    return (SOFTCAP_LOSS_HEAD_NOT_PLAIN
            if not (isinstance(lm_head, nn.Linear) and lm_head.bias is None)
            or (moe and not callable(getattr(model, "get_decoder", None)))
            else SOFTCAP_LOSS_HEAD_TRAINED if lm_head.weight.requires_grad
            else SOFTCAP_LOSS_ROUTER_AUX if moe and getattr(text, "output_router_logits", False)
            else SOFTCAP_LOSS_NO_FUSED if not moe and not fused_ran
            # the dense fused head computes an fp32 table's head only (fused_dense_applies)
            else SOFTCAP_LOSS_HEAD_NOT_FP32 if not moe and not fp32_head
            else None)


def moe_softcap_loss(model: nn.Module, *, want: bool) -> Optional[float]:
    """The soft cap a MoE model's run computes its loss with a chunk of rows at a time (as
    ``install_head_loss`` decides it: a looped decoder always, another soft-capped head where
    ``chunked_softcap_loss`` is set, ``want``), or None: its own forward's loss."""
    cap = softcap_loss_cap(model)
    if cap is None or not (getattr(model, "poros_visits", False) or want):
        return None
    getter = getattr(model, "get_output_embeddings", None)
    lm_head = getter() if callable(getter) else None
    if lm_head is None or softcap_loss_refusal(model, lm_head) is not None:
        return None
    return cap


def _fp32_head(t: Any) -> bool:
    """Whether a trainer's LM head computes in fp32 (its table dtype), as the dense fused head
    needs (``DeviceHead.fused_dense_applies``)."""
    try:
        weight = getattr(t._get_lm_head(), "weight", None)
    except AttributeError:  # no head to find: nothing computes in fp32 there
        return False
    if not isinstance(weight, torch.Tensor):  # none, or not a plain weight (refused as such)
        return False
    dtype = t._table_dtype(weight) if hasattr(t, "_table_dtype") else weight.dtype
    return dtype == torch.float32


def _lm_head_or_none(t: Any) -> Any:
    """The trainer's LM head, or None where it has none to find (its lookup raises): taken as
    a head the chunked run head cannot compute, never an error out of setup."""
    try:
        return t._get_lm_head()
    except AttributeError:
        return None


def recorded_attention_mode(ckpt: Any) -> Optional[str]:
    """The Inkling 2 attention a checkpoint's run recorded (ran_compute's inkling_attention):
    "fused", or "eager" where it recorded none; None where its config cannot be read."""
    import json
    from pathlib import Path

    try:
        saved = json.loads((Path(ckpt) / "poros_config.json").read_text())
    except (OSError, ValueError):
        return None
    ran = saved.get("ran_compute") if isinstance(saved, dict) else None
    record = ran.get("inkling_attention") if isinstance(ran, dict) else None
    return (record.get("mode") or "fused") if isinstance(record, dict) else "eager"


def _text_models(model: Optional[nn.Module]) -> list:
    """An Inkling 2 model's text decoders (none for any other model)."""
    from poros.moe.inkling2 import modeling

    if model is None:
        return []
    return [m for m in model.modules() if isinstance(m, modeling.Inkling2LoopTextModel)]


def _attention_mode(model: nn.Module) -> str:
    """The attention an Inkling 2 model runs: its loaded checkpoint's, else the switch's."""
    from poros.moe.inkling2 import modeling

    for text in _text_models(model):
        if text.poros_attention is not None:
            return text.poros_attention
    return "fused" if modeling.fused_attention() else "eager"


def _graphed_model(model: Any) -> bool:
    """Whether the loaded model is a dense Qwen3.5 (poros.preflight.fit.graphed_model of its
    config, as the plan reads config.json)."""
    from poros.preflight.fit import graphed_model

    config = getattr(model, "config", None)
    try:
        return graphed_model(config.to_dict() if config is not None else None)
    except Exception:  # noqa: BLE001 -- a config without to_dict: not one
        return False
