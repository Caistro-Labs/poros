"""The on-card check a carried MoE family runs before ``--unvalidated`` trains it.

A family Poros carries code for (``poros.core.arch_registry.carried_moe_types``) but has not
validated trains on its user's assertion through its own MoE route. Before the run's own load,
this runs the family gate's streamed-against-resident comparison (``poros.moe.gates.gate_train``,
``scripts/moe_absolute_gate.py``) on the user's own device, on the model itself:

* the streamed arm: the model loaded as the run loads it (its expert format, its store),
  ``prepare_moe`` with the run's adapter and compute settings at one MoE layer's expert budget,
  so every layer switch evicts and every backward rematerializes;
* the resident arm: the same load and settings with every expert held (``streamed=False``).

Both take ``STEPS`` plain-SGD steps on the same fixed random tokens from the same seed; the
losses, the gradient norms and every adapter weight after the last step are compared bit for
bit (``_same_bits``: one dtype and shape, and the same bits, so -0.0 is not +0.0). The random
state is restored afterwards, so the run that follows is the run it would have been without
the check.

Both arms step on the run's own loss (``loss_fn``): the chunked soft-capped loss where the run
takes it (``poros.train.compute.moe_softcap_loss``: a looped decoder always), else the model's own
forward's; the record says which (``loss``).

What a pass proves, and only that: on this device, with these weights, this software and the
run's adapter and compute settings, holding the experts streamed (evicted and fetched again at
every layer switch) gives the same bits as holding them all resident, over two plain-SGD steps.
It does not cover the trainer's own path (its optimizer, ExpertAdamW; its keyed random states;
its loop and the speed settings it reuses or keeps), nor attention streaming (both arms stream
the dense layers as the run does), and it says nothing of whether the family's math is right:
both arms run the same model code.

A model whose resident arm does not fit the card cannot be compared whole, and is refused
before training (``NO_ROOM``, decided from config.json before anything loads; where config.json
cannot size it, an out-of-memory error in the check is the same refusal, ``NO_ROOM_UNSIZED``,
with everything the check allocated released). Nothing trains unchecked: a trainer built for
evaluation or export (``for_training=False``) runs no check and refuses an update
(``UNCHECKED``). Neither arm is the run: the run loads again after the check.

Once per run: a run folder's ``card_check.json`` that passed for the same ``identity`` (the
model and its weights' files, the device, the software and the settings the check ran with) is
reused by a resume or ``poros.Run.open``; anything different runs the check again.
"""

from __future__ import annotations

import gc
import json
import logging
import re
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

STEPS = 2
ROWS, LENGTH = 2, 128
LR = 2e-4  # the family gate's (scripts/moe_absolute_gate.py)
DATA_SEED = 4321

# Each is said once, where named.
#: Logged when the check starts.
RUNNING = ("Before training, Poros will compare streamed and resident runs of {model_type} bit for "
           "bit on this device for {steps} steps.")
#: The refusal when streamed and resident differ.
FAILED = ("On this device, the streamed and resident runs of unvalidated family {model_type} "
          "differed ({what}), so this run stopped before training.")
FAILED_FIX = "Switch to a validated model family, or report this check failure."
#: The refusal when the resident arm does not fit this card.
NO_ROOM = ("Unvalidated family {model_type} requires a resident GPU check of about {need:.1f} GiB "
           "before training, but this GPU has {free:.1f} GiB free, so this run stopped.")
NO_ROOM_FIX = "Run this model on a GPU with more memory."
#: The refusal when config.json cannot size the resident arm and it ran out of memory.
NO_ROOM_UNSIZED = ("Unvalidated family {model_type} requires a resident GPU check before training, "
                   "which ran out of memory on this GPU, so this run stopped.")
#: The refusal of an update by a trainer built without the check (evaluation, export).
UNCHECKED = ("This trainer was created for evaluation or export (for_training=False), so it "
             "skipped the pre-training check for unvalidated family {model_type} and stopped "
             "before updating weights.")
UNCHECKED_FIX = "Create the trainer with for_training=True (the default)."
#: The refusal when the model that loaded is a carried family the check was never decided for
#: (its config.json could not be read before the load).
NOT_SEEN = ("Because config.json could not be read before loading, the pre-training check for "
            "unvalidated family {model_type} never ran, so this run stopped.")
NOT_SEEN_FIX = "Ensure config.json is readable, then restart the run."
#: Logged when the check runs on a slice, the whole model's resident arm being too large.
SLICE_RUNNING = ("The full {model_type} model exceeds what this GPU can hold resident, so the "
                 "check will run on a checkpoint slice with the initial {layers} layers (including "
                 "the loop) and initial {experts} experts.")
#: The refusal when the run's folder has no room for the slice.
SLICE_NO_DISK = ("Writing the pre-training checkpoint slice to {where} needs about {need:.1f} GB, "
                 "but {free:.1f} GB is free there, so this run stopped.")
SLICE_NO_DISK_FIX = "Free disk space on that volume, or set a different output_dir."
#: Recorded (``loss``): which loss both arms stepped on.
LOSS_CHUNKED = "chunked soft-capped loss (both arms)"
LOSS_OWN = "model forward loss (both arms)"
#: In the reuse key (``identity``): how the arms' loss is chosen (``run_loss``). Not user copy.
LOSS_RULE = "run_loss: the run's own (chunked soft-capped where the run takes it)"

# The run's chunked_softcap_loss, for the arms (set by _compare_arms for its two arms)
_WANT_CHUNKED: ContextVar[bool] = ContextVar("poros_card_check_chunked", default=False)


def needed(config: Any) -> Optional[str]:
    """The model_type whose run takes the check: a carried MoE family this command asserted
    (flag, environment, ``register_architecture``); None for every other run, validated ones
    included, without reading anything when nothing is asserted."""
    from poros.core.arch_registry import asserted_moe_types, registry_type

    asserted = asserted_moe_types()
    if not asserted:
        return None
    from poros.plan.configs import read_model_config

    kind = registry_type(read_model_config(config.model_name_or_path, config.model_revision)
                         or {})
    return kind if kind in asserted else None


#: What the resident arm may use of the card's free memory: the rest (15%) is the margin, for
#: the allocator's fragmentation and what the fit below does not explain.
SAFETY = 0.85
#: Fitted to the resident peaks measured on an RTX 4090 (UNVALIDATED.md, ``MEASURED`` in
#: tests/moe/test_unvalidated_moe.py), real Inkling 2 Mini weights, one row a step, 4 steps:
#: each token of a step keeps this many bytes per vocabulary entry (about twenty fp32 copies of
#: a vocabulary-wide row: the logits and the loss's forward and backward; the measured rise from
#: 256 to 512 tokens, 4.08 GiB at 18 layers and 4.12 GiB at 24, barely depends on the layers);
VOCAB_BYTES_PER_TOKEN = 80
#: and this many bytes per hidden unit per visit (the visits' saved inputs: the rest of the rise,
#: 0.04 GiB per 256 tokens for 6 more visits);
HIDDEN_BYTES_PER_VISIT = 12
#: and this much beside (the router's rows, small buffers).
FIXED = int(0.1 * 2**30)
#: The check's adapters and their gradients, per LoRA element (the planner's count,
#: ``plan.estimate._Sizes.per_rank`` x rank; no optimizer state: the arms step plain SGD): the
#: expert adapters in bf16 (2 + 2 bytes), the layers' in fp32 (4 + 4) plus the bf16 copy each
#: computes with and its sibling group's stacked copies (5, measured up to 0.31x of 16).
EXPERT_ADAPTER_BYTES, ATTENTION_ADAPTER_BYTES = 4, 13


def resident_bytes(model_json: Optional[dict], expert_format: Optional[str],
                   layers: Optional[int] = None, experts: Optional[int] = None,
                   tokens: int = ROWS * LENGTH, rank: int = 16,
                   targets: Any = None) -> Optional[int]:
    """The resident arm's peak on the device, from config.json, for the whole model or a slice
    of it (its first ``layers`` layers and first ``experts`` experts), at ``tokens`` a step.
    Fitted to measured peaks (the constants above); the terms:

    * the packed weights held on the card: every kept expert in its stored format
      (``plan.estimate._sizes``, per expert of a layer), the attention in bf16 (as many kv
      heads as query heads: a bound), the embedding table and LM head in bf16 (the check loads
      in the run's ``torch_dtype``);
    * one layer's touched experts decoded to bf16 at a time: a visit's backward decodes its
      layer's experts once and the rematerialization frees them
      (``VisitRunner.backward_scope``, ``poros.moe.modules`` ``EXPERT_DQ_CACHE.clear()``);
    * the token-dependent term: ``tokens`` x (vocabulary x ``VOCAB_BYTES_PER_TOKEN`` +
      visits x hidden x ``HIDDEN_BYTES_PER_VISIT``);
    * the adapters and their gradients at ``rank``, for the kept layers and experts: every
      expert's, and the run's other adapters (``targets``, its ``lora_target_modules``:
      ``plan.estimate.layer_lora_per_rank``; a looped decoder's attention: the planner's
      adapter count, ``_Sizes.per_rank``, less its experts');
    * ``FIXED``.

    It replaced an assumption that every visit's decoded experts stay alive at once (45.5 GiB of
    a 68 GiB figure for the full model), which the code does not do and the measurements do not
    support. None where config.json does not say."""
    from poros.plan.estimate import _expert_width, _sizes

    s = _sizes(model_json, expert_format)
    if s is None or not s.experts_nf4:
        return None
    text = model_json.get("text_config") if isinstance(model_json.get("text_config"),
                                                       dict) else model_json
    total = int(text.get("n_routed_experts") or text.get("num_experts")
                or text.get("num_local_experts"))
    top = int(text.get("num_experts_per_tok") or 1)
    layers = s.layers if layers is None else layers
    experts = total if experts is None else experts
    held = s.experts_nf4 / (s.layers * total)  # one expert of one layer, as held
    decoded = 3 * s.h * int(_expert_width(text)) * 2  # one expert in bf16
    touched = min(experts, tokens * min(top, experts))
    visits = s.visits or s.layers  # a slice keeps the loop whole: the same extra visits
    visits = layers + max(visits - s.layers, 0) if layers < s.layers else visits
    attention = layers * s.h * s.hd * 4 * s.heads * 2
    packed = layers * experts * held + attention + s.tables // 2
    per_token = s.vocab * VOCAB_BYTES_PER_TOKEN + visits * s.h * HIDDEN_BYTES_PER_VISIT
    expert_lora = 3 * (s.h + int(_expert_width(text)))  # one expert's, per unit of rank
    attention_lora = s.per_rank // s.layers - total * expert_lora  # one layer's, per unit
    from poros.core.arch_registry import registry_type
    from poros.moe.carried import declares_visits

    if not declares_visits(registry_type(model_json)):  # the run's own non-expert adapters
        from poros.plan.estimate import layer_lora_per_rank

        attention_lora = (layer_lora_per_rank(model_json, targets) or 0) // s.layers
    adapters = rank * layers * (experts * expert_lora * EXPERT_ADAPTER_BYTES
                                + attention_lora * ATTENTION_ADAPTER_BYTES)
    return int(packed + touched * decoded + tokens * per_token + adapters + FIXED)


def decide(model_json: Optional[dict], expert_format: Optional[str],
           free: Optional[int], rank: int = 16, targets: Any = None
           ) -> tuple[str, Optional[tuple[int, int]], Optional[int]]:
    """(form, slice, planned bytes), before anything loads: ``whole`` where the whole model's
    resident arm fits ``SAFETY`` of the card's free memory (or nothing says: no card, or a size
    config.json does not give); else ``slice`` with (layers, experts), the largest slice that
    fits, longest prefix first (``poros.moe.inkling2.slice.prefixes``: the loop kept whole),
    then the most experts, never fewer than the experts a token takes plus one, so the router
    still chooses; else ``none``."""
    need = resident_bytes(model_json, expert_format, rank=rank, targets=targets)
    if need is None or free is None or need <= free * SAFETY:
        return "whole", None, need
    from poros.core.arch_registry import registry_type
    from poros.moe.inkling2 import formats
    from poros.moe.inkling2.slice import prefixes, text_of

    if registry_type(model_json) not in formats.FAMILIES:
        return "none", None, need
    text = text_of(model_json)
    total, top = int(text["n_routed_experts"]), int(text.get("num_experts_per_tok") or 1)
    for layers in prefixes(text):
        for experts in range(total, min(total, top + 1) - 1, -1):
            planned = resident_bytes(model_json, expert_format, layers, experts, rank=rank,
                                     targets=targets)
            if planned is not None and planned <= free * SAFETY:
                return "slice", (layers, experts), planned
    return "none", None, need


def _free_bytes(device: Any) -> Optional[int]:
    import torch

    if getattr(device, "type", str(device)) != "cuda" or not torch.cuda.is_available():
        return None
    return int(torch.cuda.mem_get_info(device)[0])


def _tokens(vocab: int, device: Any):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(DATA_SEED)
    return torch.randint(0, vocab, (ROWS, LENGTH), generator=gen).to(device)


def _vocab(model: Any) -> int:
    config = getattr(model.config, "text_config", None) or model.config
    sizes = [getattr(config, k, None) for k in ("unpadded_vocab_size", "vocab_size")]
    return int(next(v for v in sizes if v))


def _close(model: Any) -> None:
    """Close what an arm's load opened that a collection may not end at once: an SSD store's
    reader threads, ring and descriptors (``SsdSource.close``), joined."""
    store = getattr(model, "_poros_moe_store", None)
    for part in (getattr(store, "source", None), store):
        close = getattr(part, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # the next arm, or the run, reports a store it cannot read
                logger.warning("the check's store did not close: %s", type(exc).__name__)


def arm(load: Callable[[], Any], moe_config: Callable[[Any, bool], Any], streamed: bool,
        seed: int, device: Any) -> dict:
    """One arm: load, prepare (streamed or resident), STEPS steps; its numbers on the CPU. What
    it opened is closed and what it allocated is let go of, whatever ends it."""
    import torch

    from poros.moe.gates import _train_adapter_steps
    from poros.moe.prepare import prepare_moe

    torch.manual_seed(seed)  # both arms draw the same dropout masks
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = None
    try:
        model = load()
        prepare_moe(model, moe_config(model, streamed))
        model.train()
        loss_fn = run_loss(model, want=_WANT_CHUNKED.get())
        trace = _train_adapter_steps(model, _tokens(_vocab(model), device), steps=STEPS, lr=LR,
                                     loss_fn=loss_fn)
        return {"losses": [t.detach().cpu() for t in trace.losses],
                "norms": [t.detach().cpu() for t in trace.grad_norms],
                "adapters": {k: v.detach().cpu() for k, v in trace.final_adapters.items()},
                "loss": LOSS_OWN if loss_fn is None else LOSS_CHUNKED}
    finally:
        if model is not None:
            _close(model)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_loss(model: Any, *, want: bool) -> Optional[Callable[[Any, dict], Any]]:
    """The loss the run computes for ``model``, as the arms' ``loss_fn``: the chunked
    soft-capped one (DeviceHead.moe_loss's, on the decoder's final norm output) where the run
    takes it, else None (the model's own forward's loss)."""
    from poros.train.compute import moe_softcap_loss

    cap = moe_softcap_loss(model, want=want)
    if cap is None:
        return None

    def loss(m: Any, inputs: dict) -> Any:
        from poros.core.fused.head import head_loss
        from poros.core.tables import cast_to

        hidden = m.get_decoder()(input_ids=inputs["input_ids"],
                                 attention_mask=inputs.get("attention_mask")).last_hidden_state
        weight = m.get_output_embeddings().weight
        if weight.device != hidden.device:
            weight = cast_to(weight, hidden.device, weight.dtype)
        return head_loss(hidden.to(weight.dtype), weight, inputs["labels"], softcap=cap)

    return loss


def _same_bits(a: Any, b: Any) -> bool:
    """``a`` and ``b`` the same tensor bit for bit: one dtype and shape, equal as values (so a
    NaN still fails, as ``torch.equal`` fails it) and equal as integers of their width (so
    -0.0 against +0.0 fails too)."""
    import torch

    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
        return False
    if not a.is_floating_point():
        return True
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return torch.equal(a.detach().contiguous().reshape(-1).view(width),
                       b.detach().contiguous().reshape(-1).view(width))


def compare(s: dict, r: dict) -> dict:
    """Streamed ``s`` against resident ``r``, bit for bit (``_same_bits``); ``passed`` and what
    differed."""
    losses = len(s["losses"]) == len(r["losses"]) and all(
        _same_bits(a, b) for a, b in zip(s["losses"], r["losses"]))
    norms = len(s["norms"]) == len(r["norms"]) and all(
        _same_bits(a, b) for a, b in zip(s["norms"], r["norms"]))
    names = sorted(s["adapters"])
    adapters = names == sorted(r["adapters"]) and all(
        _same_bits(s["adapters"][n], r["adapters"][n]) for n in names)
    differs = [w for w, ok in (("losses", losses), ("gradient norms", norms),
                               ("adapter weights", adapters)) if not ok]
    return {"passed": not differs, "differs": differs, "loss": s.get("loss", LOSS_OWN),
            "losses_streamed": [float(x) for x in s["losses"]],
            "losses_resident": [float(x) for x in r["losses"]],
            "adapters_compared": len(names)}


def _files(model: str) -> Optional[list]:
    """A local checkpoint's files as (name, bytes, mtime_ns); None for a Hub id."""
    folder = Path(model)
    if not folder.is_dir():
        return None
    return sorted([f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in folder.iterdir()
                  if f.is_file() and f.suffix in (".safetensors", ".json"))


def _device(device: Any) -> dict:
    import torch

    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(device)
        return {"name": p.name, "total_memory": int(p.total_memory),
                "capability": f"{p.major}.{p.minor}", "cuda": torch.version.cuda}
    return {"name": str(device)}


def identity(config: Any, device: Any, model_type: str, expert_format: Optional[str],
             compute: str, attention: str = "eager") -> dict:
    """What a passed check vouches for, and what a resume compares before reusing it: the
    model, its revision and (a local folder) its weight and config files by name, size and
    modification time; the device (its name, memory, compute capability and CUDA version); the
    versions of poros, torch and transformers; and the settings the check ran with (expert
    format, store, expert compute and grouping, dtype, LoRA rank, alpha and dropout, seed), with
    the loss its arms step on: ``LOSS_RULE`` and ``chunked_softcap_loss``, so a record from a
    check that stepped on another loss (one written before ``loss`` was recorded) is not
    reused; and what else the arms load and stream with: the attention implementation, the
    dense layers' block size (``dense_block_size``: 1 where the run trains block-major) and the
    store's options. Not the SSD store's reader settings, measured from the disk at each start
    (its bandwidth and threads): they decide when bytes are read, never which. And a looped
    decoder's fused attention, where the arms ran it: an eager check's identity is as before, so
    a check made before the switch existed is still reused."""
    import torch
    import transformers

    import poros
    from poros.core.config import moe_grouping, trains_block_major
    from poros.moe.carried import declares_visits

    return {
        "model": str(config.model_name_or_path), "revision": config.model_revision,
        "files": _files(str(config.model_name_or_path)), "model_type": model_type,
        "device": _device(device),
        "versions": {"poros": poros.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "settings": {"expert_format": expert_format, "store": config.store,
                     "expert_compute": compute, "expert_grouping": moe_grouping(config),
                     "torch_dtype": config.torch_dtype, "lora_rank": config.lora_rank,
                     "lora_alpha": config.lora_alpha, "lora_dropout": config.lora_dropout,
                     "seed": config.seed, "loss": LOSS_RULE,
                     "chunked_softcap_loss": bool(getattr(config, "chunked_softcap_loss",
                                                          False)),
                     "attn_implementation": getattr(config, "attn_implementation", None),
                     # a config that names no path (a stand-in) trains sequentially
                     "dense_block_size": (1 if hasattr(config, "path")
                                          and trains_block_major(config) else None),
                     "store_options": json.loads(json.dumps(
                         dict(getattr(config, "store_options", None) or {}), sort_keys=True,
                         default=str)),
                     **({"attention": attention} if attention != "eager" else {}),
                     # what a family other than a looped decoder adapts beside its experts
                     **({} if declares_visits(model_type) else {
                         "lora_target_modules": getattr(config, "lora_target_modules", None)})},
    }


#: A Hub revision that names one snapshot for good: a full commit hash. A branch or a tag
#: (``main``, ``v1``) can move to other weights under the same name.
_COMMIT = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)  # either case: one hash


def reusable(config: Any, ident: dict) -> Optional[dict]:
    """The run folder's passed check for exactly ``ident``, or None (none, failed, unreadable,
    or anything in ``ident`` different). A Hub id is reused only at a revision that is a full
    commit hash: at none, or at a branch or tag, what it names can change."""
    if ident["files"] is None and not _COMMIT.match(str(ident["revision"] or "")):
        return None
    try:
        record = json.loads((Path(config.output_dir) / "card_check.json").read_text())
    except (OSError, ValueError):
        return None
    if isinstance(record, dict) and record.get("passed") is True \
            and record.get("loss") in (LOSS_CHUNKED, LOSS_OWN) \
            and record.get("identity") == json.loads(json.dumps(ident)):
        return record
    return None


#: The slice is cut into a new folder in the run's own folder, named from this and made for that
#: attempt alone (removed after the check; nothing else there is touched).
SLICE_FOLDER = "card_check_slice"
#: Set to 1 to keep the slice after the check.
KEEP_SLICE_ENV = "POROS_CARD_CHECK_KEEP_SLICE"


def slice_bytes(source: Any, layers: int, experts: int, ssd: bool = False) -> int:
    """The slice's size on the disk, from the checkpoint's own files (the safetensors headers):
    its experts' share of the expert tensors plus every other kept tensor. ``ssd``: the arms
    also build the slice's own expert store beside it (``store: ssd``), counted as the kept
    expert bytes again (a bound: the store holds them as released bytes, or NF4, never more)
    plus each (layer, expert) slab padded to the next 4 KiB and the file's header."""
    from poros.moe.inkling2.slice import _target, header, text_of
    from poros.sss.format import ALIGNMENT, HEADER_NBYTES

    source = Path(source)
    text = text_of(json.loads((source / "config.json").read_text()))
    share = experts / int(text["n_routed_experts"])
    total = expert_part = 0
    for shard in source.glob("*.safetensors"):
        for name, t in header(shard).items():
            spec = None if name == "__metadata__" else _target(name, layers)
            if spec is not None:
                nbytes = t["data_offsets"][1] - t["data_offsets"][0]
                kept = int(nbytes * share) + 1 if spec[1] else nbytes
                total += kept
                expert_part += kept if spec[1] else 0
    if ssd:
        total += expert_part + layers * experts * ALIGNMENT + HEADER_NBYTES
    return total


def _disk_free(path: Path) -> int:
    import shutil

    return shutil.disk_usage(str(path)).free


def _room_on_disk(folder: Path, need: int) -> None:
    from poros.core.errors import PorosDiskError

    probe = next((p for p in (folder, *folder.parents) if p.exists()), Path.home())
    free = _disk_free(probe)
    if need * 1.05 > free:
        raise PorosDiskError(SLICE_NO_DISK.format(need=need / 1e9, free=free / 1e9,
                                                  where=folder), remediation=SLICE_NO_DISK_FIX)


#: A retry after the resident arm ran out of memory keeps this share of the experts (and every
#: layer the failed attempt kept: the loop and both weight formats stay), never fewer than the
#: experts a token takes plus one, so the router still chooses.
RETRY_SHARE = 0.75


def _smaller(model_json: dict, cut_to: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """The one smaller slice a retry takes after ``cut_to`` (None: the whole model) ran out of
    memory; None where none is smaller, and where no slice can be cut: a family the slicer does
    not cut (``poros.moe.inkling2.formats.FAMILIES``), or a config.json without the sizes it
    reads (the refusal is then ``NO_ROOM_UNSIZED``)."""
    from poros.core.arch_registry import registry_type
    from poros.moe.inkling2 import formats
    from poros.moe.inkling2.slice import text_of

    if not isinstance(model_json, dict) or registry_type(model_json) not in formats.FAMILIES:
        return None
    text = text_of(model_json)
    try:
        total, top = int(text["n_routed_experts"]), int(text.get("num_experts_per_tok") or 1)
        layers, experts = cut_to or (int(text["num_hidden_layers"]), total)
    except (KeyError, TypeError, ValueError):
        return None
    fewer = max(min(total, top + 1), int(experts * RETRY_SHARE))
    return (layers, fewer) if fewer < experts else None


def is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is the device running out of memory, however torch says it: a
    ``MemoryError``; torch's own ``torch.OutOfMemoryError`` (``torch.cuda.OutOfMemoryError`` is
    one) by its type, whatever its words (a kernel's own allocation error may say only that an
    allocation failed); or a plain ``RuntimeError`` (a cuBLAS allocation, a kernel launch) whose
    words say "out of memory", as the expert residency recognises one (poros.moe.residency)."""
    import torch

    return isinstance(exc, (MemoryError, torch.OutOfMemoryError)) or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower())


def run(model_type: str, config: Any, device: Any, *, load: Callable[[], Any],
        moe_config: Callable[[Any, bool], Any], model_json: Optional[dict] = None,
        expert_format: Optional[str] = None, ident: Optional[dict] = None,
        source: Optional[Callable[[], Any]] = None,
        load_from: Optional[Callable[[Any], Any]] = None) -> dict:
    """The check, before the run's load. ``load()`` loads the model as the run does;
    ``moe_config(model, streamed)`` is the run's ``MoeConfig`` for it, streamed or resident.
    Where the whole model's resident arm cannot fit this card (``decide``, from config.json and
    the run's LoRA rank, before anything loads), the comparison runs on a slice of the user's own
    checkpoint: ``source()`` gives its local folder, ``load_from(folder)`` loads a folder as the
    run loads. Where the resident arm still runs out of memory, one smaller slice is tried
    (``_smaller``) before the refusal; both attempts are recorded (``attempts``).
    Raises ``PorosStepCheckError`` (E_STEP_CHECK) where nothing fits or the arms differ, and
    ``PorosDiskError`` where the run's folder has no room for the slice; returns the record
    (written to ``card_check.json`` in the run's folder, with ``ident``, what a resume
    compares)."""
    from poros.core.errors import PorosStepCheckError

    rank = int(getattr(config, "lora_rank", 16) or 16)
    targets = getattr(config, "lora_target_modules", None)
    free = _free_bytes(device)
    slicing = source is not None and load_from is not None and model_json is not None
    if not slicing:  # no way to cut a slice: whole or nothing
        need = resident_bytes(model_json, expert_format, rank=rank, targets=targets)
        fits = need is None or free is None or need <= free * SAFETY
        form, cut_to, planned = ("whole", None, need) if fits else ("none", None, need)
    else:
        form, cut_to, planned = decide(model_json, expert_format, free, rank=rank,
                                       targets=targets)
    record: dict[str, Any] = {"model_type": model_type, "device": str(device),
                              "steps": STEPS, "rows": ROWS, "length": LENGTH,
                              "tokens": ROWS * LENGTH, "lora_rank": rank, "free_bytes": free,
                              "identity": ident, "attempts": []}

    def said(form: str, planned: Optional[int]) -> None:
        record.update(form=form, resident_bytes_planned=planned,
                      # the arithmetic's prediction for the form that runs, beside what the
                      # resident arm measures (resident_peak_bytes_measured)
                      resident_peak_bytes_predicted=planned)

    said(form, planned)
    if form == "none":
        record.update(passed=False, differs=["no room"])
        _write(config, record)
        need = planned or 0
        raise PorosStepCheckError(
            NO_ROOM.format(model_type=model_type, need=need / 2**30, free=(free or 0) / 2**30),
            witness=record, remediation=NO_ROOM_FIX)
    while True:
        result = _attempt(model_type, config, device, form, cut_to, load, moe_config,
                          source, load_from)
        record["attempts"].append({"form": form, **({"slice": result["slice"]}
                                                    if "slice" in result else {}),
                                   "resident_peak_bytes_predicted": planned,
                                   **{k: v for k, v in result.items() if k in (
                                       "passed", "differs", "error", "seconds",
                                       "resident_peak_bytes_measured")}})
        record.pop("slice", None)
        record.pop("error", None)
        record.update(result)
        retry = (_smaller(model_json, cut_to) if result.get("error") and slicing
                 and len(record["attempts"]) == 1 else None)
        if retry is None:
            break
        form, cut_to = "slice", retry
        planned = resident_bytes(model_json, expert_format, *retry, rank=rank, targets=targets)
        said(form, planned)
    _write(config, record)
    if record.get("error"):
        raise PorosStepCheckError(NO_ROOM_UNSIZED.format(model_type=model_type),
                                  witness=record, remediation=NO_ROOM_FIX)
    if not record["passed"]:
        raise PorosStepCheckError(
            FAILED.format(model_type=model_type, what=", ".join(record["differs"])),
            witness=record, remediation=FAILED_FIX)
    return record


def _attempt(model_type: str, config: Any, device: Any, form: str,
             cut_to: Optional[tuple[int, int]], load: Callable[[], Any],
             moe_config: Callable[[Any, bool], Any], source: Optional[Callable[[], Any]],
             load_from: Optional[Callable[[Any], Any]]) -> dict:
    """One comparison: on the whole model, or on a slice cut for it, which is removed on every
    way out (a failure, a full disk, an interrupt) unless KEEP_SLICE_ENV keeps it."""
    import os
    import shutil
    import tempfile

    out: dict[str, Any] = {}
    folder = None
    arm_load = load
    try:
        if form == "slice":
            from poros.moe.inkling2 import slice as slicer

            here = Path(source())
            where = Path(config.output_dir) / SLICE_FOLDER
            layers, experts = cut_to
            # before anything is written: the slice, and its own SSD store where the run has one
            # measured where it is written: mkdtemp makes the slice's folder in where.parent
            _room_on_disk(where.parent,
                          slice_bytes(here, layers, experts, ssd=config.store == "ssd"))
            # a folder this attempt makes, never one that was there: a checkpoint or anything
            # else at a fixed name in the run's folder stays where it is
            where.parent.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix=SLICE_FOLDER + "-", dir=where.parent))
            out["slice"] = {"layers": layers, "experts": experts}
            out["slice"] = slicer.cut(here, folder, layers, experts)
            arm_load = lambda: load_from(folder)  # noqa: E731
            logger.warning(SLICE_RUNNING.format(model_type=model_type, layers=layers,
                                                experts=experts))
        out.update(_compare_arms(model_type, config, device, arm_load, moe_config))
    finally:
        if folder is not None:
            if os.environ.get(KEEP_SLICE_ENV) == "1":
                out["slice"]["kept_at"] = str(folder)
            else:
                shutil.rmtree(folder, ignore_errors=True)
    return out


def _compare_arms(model_type: str, config: Any, device: Any, load: Callable[[], Any],
                  moe_config: Callable[[Any, bool], Any]) -> dict:
    """Both arms, compared; or, where one ran out of memory, ``error`` with what it held
    released. The random state is restored either way."""
    import torch

    logger.warning(RUNNING.format(model_type=model_type, steps=STEPS))
    cuda = torch.cuda.is_available() and getattr(device, "type", str(device)) == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    started = time.perf_counter()
    out_of_memory = None
    peaks: dict[str, int] = {}
    token = _WANT_CHUNKED.set(bool(getattr(config, "chunked_softcap_loss", False)))
    try:
        streamed = arm(load, moe_config, True, config.seed, device)
        if cuda:  # each arm's own peak: the resident one is what the arithmetic predicts
            peaks["streamed_peak_bytes_measured"] = int(torch.cuda.max_memory_allocated(device))
            torch.cuda.reset_peak_memory_stats(device)
        resident = arm(load, moe_config, False, config.seed, device)
        if cuda:
            peaks["resident_peak_bytes_measured"] = int(torch.cuda.max_memory_allocated(device))
    except (torch.OutOfMemoryError, RuntimeError, MemoryError) as exc:
        # out of memory, however torch says it (is_out_of_memory); any other error is not
        # "no room"
        if not is_out_of_memory(exc):
            raise
        # what the failed load or step held lives on in the traceback's frames: let it go
        import traceback

        out_of_memory = type(exc).__name__
        traceback.clear_frames(exc.__traceback__)
    finally:
        _WANT_CHUNKED.reset(token)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    seconds = round(time.perf_counter() - started, 3)
    if out_of_memory is not None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {"passed": False, "differs": ["no room"], "error": out_of_memory,
                "seconds": seconds, **peaks}
    out = dict(compare(streamed, resident), seconds=seconds, **peaks)
    if cuda:
        out["peak_vram_bytes"] = max(peaks.values())
    return out


def _write(config: Any, record: dict) -> None:
    out = Path(config.output_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "card_check.json").write_text(json.dumps(record, indent=2) + "\n")
    except OSError as exc:  # the run's own writes report a full disk in its words
        logger.warning("card_check.json not written: %s", exc)
