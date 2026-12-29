"""Before the download, for ``PorosTrainer.from_pretrained`` (and so ``poros.Run``): the checks
in the order a run takes them. ``poros train``'s order, and why it differs, is
``poros.preflight.command``.

``on_cuda`` (CUDA only; a Mac takes ``poros.preflight.mac.before_download``):

1. the card (``poros.core.card.check``: the torch build, bf16);
2. CUDA's defaults for what the config left unset (``PorosConfig.apply_cuda_defaults``), and a
   block-major ``path`` you set that cannot train this model's update refused
   (``path_refusal``);
3. the architecture gate for a dense model config.json names (``arch.require``), before the fit,
   so an unvalidated model hears that, not a fit's remedy;
4. the fit (``fit.gate``): the path and the tables adapted, then the GPU and the host RAM.

``route``, after the trainer's determinism and seeds: what the compute refuses
(``compute.refuse``), the route (``"moe"``, ``"metal_moe"`` or ``"dense"``), a store only a MoE
model takes, and the architecture gate for the type config.json gives.

``moe_settings_refusal``: what the MoE path does not support, refused before its load.
"""

from __future__ import annotations

import contextlib
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any, Optional

from poros.core.errors import PorosConfigError

logger = logging.getLogger(__name__)


@dataclass
class Startup:
    """What ``on_cuda`` read and decided, for ``route``."""

    model_json: Optional[dict] = None  # config.json (read on CUDA)
    dense_mt: Optional[str] = None  # its model_type, where the dense gate already ran
    arch_checked: bool = False


def require_arch(model_type: str, mode: str) -> None:
    """The architecture gate (``arch.arch_refusal``), raised."""
    from poros.preflight.arch import arch_refusal

    err = arch_refusal(model_type, mode)
    if err is not None:
        raise err


def path_refusal_error(config: Any, model_json: Optional[dict]) -> Optional[PorosConfigError]:
    """A block-major ``path`` you set that cannot train this model's update (the reason
    ``sequential_reason`` finds), refused before the download; None otherwise."""
    from poros.core.config import path_refusal, sequential_reason, trains_block_major

    why = trains_block_major(config) and sequential_reason(config, model_json)
    if why:
        return PorosConfigError(path_refusal(config.path, why),
                                remediation="Set path: sequential, or leave path unset.")
    return None


def _the_loads_config(model_name_or_path: str, revision: Optional[str]) -> Optional[dict]:
    """config.json as this load reads it: the snapshot fetched for it already (poros train's
    decision at the load: streamed_load.held), else the model's file (read_model_config)."""
    from pathlib import Path

    from poros.plan.configs import read_config, read_model_config

    # nothing is held unless the streamed loader fetched it, so where it is not imported (a
    # torch-free process) none is
    loader = sys.modules.get("poros.train.streamed_load")
    snapshot = loader.held(model_name_or_path, revision) if loader is not None else None
    if snapshot is not None:
        return read_config(Path(snapshot) / "config.json")
    return read_model_config(model_name_or_path, revision)


def on_cuda(config: Any, device: Any, model_name_or_path: str, *, check_fit: bool = True,
            check_host_ram: bool = True, at_any_length: bool = False) -> Startup:
    """A CUDA run's checks before the download (the module docstring's 1-4). ``at_any_length``:
    the load leaves the fit at a length to train(), so only a run that fits at no length is
    refused here (``fit.at_no_length``)."""
    from poros.core import card
    from poros.core.arch_registry import moe_route_types, registry_type
    from poros.preflight import fit

    card.check(config, device)  # this card runs what the config asks, or a refusal
    model_json = _the_loads_config(model_name_or_path, config.model_revision)
    said = config.path_reason  # decided before here (poros train says that one itself)
    config.apply_cuda_defaults(model_json)
    err = path_refusal_error(config, model_json)
    if err is not None:  # a block-major path you set, refused before the download
        raise err
    if config.path_reason and config.path_reason != said:  # decided here, for a reason: once
        logger.warning("path: %s: %s", config.path, config.path_reason)
    # The architecture gate before the fit: an unvalidated dense model is told that,
    # not a fit's remedy (the arch gate in route, for the models config.json names).
    start = Startup(model_json=model_json)
    start.dense_mt = registry_type(model_json) if model_json else None
    if start.dense_mt is not None and start.dense_mt not in moe_route_types():
        require_arch(start.dense_mt, config.blockwise_arch_check)
        start.arch_checked = True
        # a dense run adapted to fit, as `poros train`'s gate adapts it, then its refusals
        fit.gate(config, start.dense_mt, model_json, check_fit=check_fit,
                 check_host_ram=check_host_ram, say=logger.warning)
        if at_any_length and (err := fit.at_no_length(config, start.dense_mt, model_json)):
            raise err
        if config.offload_embeddings_and_head is None:  # no CUDA GPU the plan could read: off
            config.decide_offload(False)
        store_room(config, model_json)  # store: ssd: room for the layers, before the download
    return start


def route(trainer: Any, model_name_or_path: str, start: Startup) -> str:
    """After the trainer's determinism and seeds, before the load: the compute's refusals, then
    where the model trains: ``"moe"`` (poros.moe), ``"metal_moe"`` (a Mac's expert layers, on the
    user's assertion) or ``"dense"``; a store only a MoE model takes is refused, and a dense
    model's architecture gated (a definitively resolved ``model_type`` only: anything
    unresolvable, offline, gated or trust_remote_code, falls through to the post-load gate)."""
    from poros import metal
    from poros.core.arch_registry import (
        asserted_moe_types,
        carried_moe_types,
        validated_arch_types,
    )
    from poros.preflight.arch import cheap_model_type

    config = trainer.config
    # Architecture gate BEFORE the weights download: config.json is a few KB and names
    # model_type; refusing an unvalidated arch after a 140 GB pull wastes the user's disk,
    # bandwidth, and hour.
    pre_mt = cheap_model_type(model_name_or_path, config.model_revision)
    trainer._routed_type = pre_mt  # the family this route decided on (a Mac's setup holds to it)
    if trainer._metal and pre_mt is not None:
        from poros.core.arch_registry import arch_status

        # A looped decoder whose visits the Mac's path runs (poros.metal.runs_visits) reaches
        # its visit setup where it is validated or its user asserts it (an unvalidated family's
        # consent); not asserted, it meets the not-validated refusal in every
        # blockwise_arch_check mode, as a carried family does off a Mac. Any other looped
        # decoder is refused here, whatever its status, in poros.metal.settle's words.
        if metal.refuses_looped(pre_mt):
            from poros.preflight.arch import LoopedOnAMacError, mac_looped, mac_looped_fix

            raise LoopedOnAMacError(f"{model_name_or_path} ({pre_mt}): {mac_looped(pre_mt)}.",
                                    remediation=mac_looped_fix(pre_mt))
        if (metal.declares_visits_of(pre_mt)
                and arch_status(pre_mt) not in ("user_asserted", "validated")):
            require_arch(pre_mt, "error")
    if config.moe_expert_format is not None and pre_mt is not None:
        from poros.moe.carried import CARRIED

        if pre_mt not in CARRIED:  # a setting this model would not use: said, not ignored
            raise PorosConfigError(
                f"moe_expert_format: {config.moe_expert_format} says how Inkling 2 Mini's "
                f"or Qwen4's experts are held; {model_name_or_path} ({pre_mt}) has no such choice.",
                remediation="Leave moe_expert_format unset.")
    # A MoE family Poros carries but has not validated takes its own route on its user's
    # assertion (poros.moe.card_check runs first), and is never sent down the dense one: not
    # asserted, it is refused in every blockwise_arch_check mode. Off a Mac only.
    carried = not trainer._metal and pre_mt in carried_moe_types()
    own = carried and pre_mt in asserted_moe_types()
    from poros.moe.carried import CARRIED

    if not trainer._metal and pre_mt in CARRIED and (own or pre_mt in validated_arch_types("moe")):
        # a family Poros carries its own code for (poros.moe.carried), asserted or validated: its
        # own rules (config, tensor names, one expert format) refuse here, before the download;
        # the assertion lifts its not being validated alone, and only an asserted run takes the
        # on-card check (poros.moe.card_check)
        from poros.preflight.arch import CarriedRefusedError, carried_refusal

        why = carried_refusal(model_name_or_path, pre_mt, config.model_revision)
        if why:
            raise CarriedRefusedError(f"{model_name_or_path} ({pre_mt}): {why}.")
    # What the compute refuses, refused here, before the download: never after the load.
    trainer.compute.preflight("moe" if pre_mt in validated_arch_types("moe") or own else "dense",
                              start.model_json, pre_mt)
    if pre_mt in validated_arch_types("moe") or own:
        # the asserted family this read found, carried to the load: the trainer does not read
        # config.json again to decide whether the check runs (a second read can fail)
        trainer._routed_asserted = pre_mt if own else None
        return "moe"
    if carried:
        require_arch(pre_mt, "error")
    if (trainer._metal and pre_mt is not None and pre_mt not in validated_arch_types()
            and metal.has_experts(model_name_or_path, config.model_revision)):
        # A family no one has validated still runs as what it is, on the user's assertion.
        require_arch(pre_mt, config.blockwise_arch_check)
        return "metal_moe"
    if config.store not in ("ram", "ssd") and not trainer._metal:
        raise PorosConfigError(
            f"store={config.store!r} is a plugin's MoE expert store; "
            f"{model_name_or_path} is not a MoE model this release routes to poros.moe.",
            remediation="Use store='ram' (the default) or store='ssd' for dense models.",
        )
    if (err := ssd_loader_refusal(config, trainer._metal)) is not None:
        raise err
    if pre_mt is not None and not (start.arch_checked and pre_mt == start.dense_mt):
        require_arch(pre_mt, config.blockwise_arch_check)
    if (said := tied_tables_note(config)) is not None:
        logger.warning(said)
    return "dense"


def _built_here(target: Any) -> bool:
    """Whether the .sss at ``target`` was built by this Poros and torch, the part of its reuse
    key read before the download (torch-free: its index): one from another release is rebuilt,
    and needs the room."""
    import json
    from importlib.metadata import PackageNotFoundError, version
    from pathlib import Path

    from poros import __version__

    try:
        built = json.loads(Path(f"{target}.idx").read_text())["meta"]["versions"]
        return built["poros"] == __version__ and built["torch"] == version("torch").split("+")[0]
    except (OSError, ValueError, KeyError, TypeError, PackageNotFoundError):
        return False


def ssd_loader_refusal(config: Any, metal: bool) -> Optional[PorosConfigError]:
    """A dense run on the SSD store with the standard loader, which writes no store."""
    if config.store == "ssd" and not metal and config.nf4_load_strategy == "gpu":
        return PorosConfigError(
            "store: ssd writes a dense model's layers to the SSD during the streamed NF4 load; "
            "nf4_load_strategy: gpu is the standard loader, which does not.",
            remediation="Leave nf4_load_strategy unset, or use store: ram.")
    return None


# The table modules a lora_target_modules entry can name (the last part of a module name).
_TABLES = ("embed_tokens", "lm_head", "wte", "embed_in", "embed_out", "word_embeddings")
# Where most families keep the first two, which a pattern has to match whole (PEFT's rule for a
# string). Another family's names a harmless pattern may match too: the load, which has the modules,
# refuses those (``PorosTrainer.table_adapters``).
_TABLE_PATHS = ("model.embed_tokens", "model.language_model.embed_tokens", "lm_head")


def named_tables(config: Any) -> list:
    """The embedding table or LM head ``lora_target_modules`` names, or as a pattern matches,
    before any model is here and any earlier run is cleared (``PorosTrainer.table_adapters``: the
    ones placed)."""
    targets = config.lora_target_modules
    if isinstance(targets, str):
        with contextlib.suppress(re.error):  # PEFT says what is wrong with it
            hit = dict.fromkeys(p.rsplit(".", 1)[-1] for p in _TABLE_PATHS
                                if re.fullmatch(targets, p))
            if hit:
                return list(hit)
    names = [targets] if isinstance(targets, str) else list(targets or ())
    return [n for n in names if str(n).split(".")[-1] in _TABLES]


def tables_refusal(names: list) -> PorosConfigError:
    """A new run's LoRA on the embedding table or LM head: the head's adapter is frozen with the
    head, and the embedding's output is detached before the first block, so neither would move."""
    return PorosConfigError(
        f"lora_target_modules puts an adapter on {' and '.join(names)}, which Poros does not "
        f"train: {'it' if len(names) == 1 else 'they'} would stay at "
        f"{'its' if len(names) == 1 else 'their'} starting values.",
        remediation=f"Remove {'it' if len(names) == 1 else 'them'} from lora_target_modules. "
        "Left unset, it adapts every linear layer of the decoder.",
        doc_url="docs/limitations.md")


def tied_tables_note(config: Any) -> Optional[str]:
    """A run whose LoRA targets the embedding table or the LM head of a model that ties the two
    (``tie_word_embeddings`` true in config.json, a few KB, read before the download): its merged
    export is refused, since the merged checkpoint would store one table for both.
    Said before the download; None otherwise (also when config.json cannot be read)."""
    hit = named_tables(config)
    if not hit:
        return None
    from poros.plan.configs import read_model_config

    try:
        raw = read_model_config(config.model_name_or_path, config.model_revision) or {}
    except Exception:  # unreadable here: the post-load warning has nothing to add either
        return None
    text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {}
    if raw.get("tie_word_embeddings") is not True and text.get("tie_word_embeddings") is not True:
        return None
    return (f"lora_target_modules names {hit[0]}, and {config.model_name_or_path} ties its LM "
            "head to its embedding table (tie_word_embeddings): a merged export of its adapter is "
            "refused (the merged checkpoint stores one table for both). To merge, train without "
            "the tables in lora_target_modules.")


def moe_settings_refusal(config: Any, metal: bool,
                         model_type: Optional[str] = None) -> Optional[PorosConfigError]:
    """What the MoE path does not support (a LoRA bias, the PEFT backend, a block size... ),
    refused before its load; None where it runs. ``model_type``, where the route read it: a
    looped decoder (Inkling 2 Mini) adapts its own attention and takes no lora_target_modules."""
    if config.torch_dtype == "float16":
        # The expert adapters are made in the store's dtype: fp16 ones would reach an optimizer
        # that updates bf16 and fp32 only (poros.train.expert_adamw), and the fused expert
        # kernels compute bf16. No MoE run in fp16 has been gated or certified.
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, and the MoE path does not train in "
            "torch_dtype float16: its experts and their adapters compute in bfloat16.",
            remediation="Set torch_dtype: bfloat16 (the default).",
        )
    from poros.core.checkpoints import MAX_LR, min_adam_epsilon

    if config.learning_rate > MAX_LR:
        # The expert adapters are bf16, so ExpertAdamW steps them, and it takes an lr up to 1:
        # above it a gradient its rule reads as zero would have moved a weight by more than a
        # rounding in fp32 AdamW (poros.train.expert_adamw, the rule's limits).
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, whose bf16 expert adapters ExpertAdamW "
            f"steps, and learning_rate {config.learning_rate:g} is above {MAX_LR:g}, the largest "
            "at which its rule and fp32 AdamW agree to within a rounding.",
            remediation=f"Set learning_rate to at most {MAX_LR:g} (a MoE recipe's is 2e-4).",
        )
    least = min_adam_epsilon(config.adam_beta2)
    if config.adam_epsilon < least:
        # The expert adapters are bf16, so ExpertAdamW steps them: under this eps its rule and
        # fp32 AdamW part by more than a rounding (poros.core.checkpoints.min_adam_epsilon).
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, whose bf16 expert adapters ExpertAdamW "
            f"steps, and adam_epsilon {config.adam_epsilon:g} is under {least:.3g}, the least at "
            f"which its rule and fp32 AdamW agree to within a rounding at adam_beta2 "
            f"{config.adam_beta2:g} (2**-39 / sqrt(1 - adam_beta2)).",
            remediation=f"Set adam_epsilon to at least {least:.3g} (the default 1e-8 is).",
        )
    from poros.moe.arch import EXPERTS_ONLY, layer_targets

    targets = config.lora_target_modules
    from poros.moe.carried import declares_visits

    if targets is not None and model_type is not None and declares_visits(model_type):
        return PorosConfigError(
            f"{config.model_name_or_path} ({model_type}) adapts its experts and its own "
            f"attention, and takes no lora_target_modules (got {targets!r}).",
            remediation="Remove lora_target_modules.")
    names = [targets] if isinstance(targets, str) else list(targets or ())
    if metal and targets is not None and layer_targets(targets):
        # the Mac's MoE route trains the experts alone (poros.metal.experts), unset or not
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, and on a Mac the MoE path trains its "
            f"experts alone in this release: lora_target_modules {targets!r} is refused there.",
            remediation="Leave lora_target_modules unset (or set it to experts) on a Mac.")
    tables = [n for n in names if n.rsplit(".", 1)[-1] in ("lm_head", "embed_tokens")]
    if tables:
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, and the MoE path adapts the decoder "
            f"layers' linears only, not {', '.join(tables)}.",
            remediation=MOE_TARGETS_FIX)
    from poros.moe.arch import LAYER_TARGETS, targets_of

    named = [n for n in names if n != EXPERTS_ONLY]  # names given: this model's own linears
    has = targets_of(config.model_name_or_path,
                     getattr(config, "model_revision", None)) if named else LAYER_TARGETS
    unknown = [n for n in named if n.rsplit(".", 1)[-1] not in has]
    if unknown and not tables:
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, and lora_target_modules names "
            f"{', '.join(map(repr, unknown))}, which no linear it adapts is called. Unset trains "
            f"the experts and {', '.join(has)}; experts trains the experts alone.",
            remediation="Leave lora_target_modules unset, set it to experts, or name some of "
                        "those linears.")
    unsupported = [
        f"{name}={getattr(config, name)!r}"
        for name, ok in (
            ("lora_bias", config.lora_bias == "none"),
            ("adapter_backend", config.adapter_backend != "peft"),
            ("block_size", config.block_size is None or metal),
            ("startup_parity_selfcheck", config.startup_parity_selfcheck == "off"),
        )
        if not ok
    ]
    if unsupported:
        return PorosConfigError(
            f"{config.model_name_or_path} is a MoE model, and the MoE path "
            f"does not support {', '.join(unsupported)}.",
            remediation="Remove these settings: MoE training quantizes the "
            "experts to NF4, streams them per expert and trains native LoRA on "
            "every expert projection and, unless lora_target_modules says otherwise, on the "
            "attention, linear-attention, hyper-connection and shared-expert linears.",
        )
    return None


#: What a MoE run's lora_target_modules may say (poros.moe.adapters.layer_targets).
MOE_TARGETS_FIX = ("Leave lora_target_modules unset (the experts, attention, linear attention, "
                   "hyper-connections and shared expert), set it to experts for the experts "
                   "alone, or list the layers' linears to adapt beside the experts (e.g. "
                   "[q_proj, k_proj, v_proj, o_proj]).")


def moe_on_cuda(config: Any, *, check_fit: bool = True, check_host_ram: bool = True,
                at_any_length: bool = False, attention: Optional[str] = None) -> None:
    """A MoE run's fit before its load: the path adapts whatever the checks, and each check runs
    on its own flag (``fit.gate``, entry ``moe``); ``at_any_length`` as ``on_cuda``'s;
    ``attention``: a looped decoder's decided attention, which the plan judges."""
    from poros.core.arch_registry import registry_type
    from poros.plan.configs import read_model_config
    from poros.preflight import fit

    model_config = read_model_config(config.model_name_or_path, config.model_revision)
    store_room(config, model_config)
    model_type = registry_type(model_config) if model_config else None
    fit.gate(config, model_type, model_config, entry="moe", check_fit=check_fit,
             check_host_ram=check_host_ram, say=logger.warning, attention=attention)
    if at_any_length and (err := fit.at_no_length(config, model_type, model_config, entry="moe",
                                                  attention=attention)):
        raise err


def store_room(config: Any, model_config: Optional[dict]) -> None:
    """The SSD store's .sss, sized from config.json before anything downloads: a store_path disk
    without room for every expert in NF4, laid out as the file is (its header, each slab padded
    to the next 4 KiB), is refused here (E_DISK), never after the download. A .sss already there
    is reused and needs none; an unreadable config.json is left to the load's own check."""
    import shutil

    from poros.core.errors import PorosDiskError
    from poros.plan.estimate import _sizes

    if config.store != "ssd" or not config.store_path:
        return
    from poros.moe.load import sss_file_path
    from poros.plan.estimate import dense_store_bytes
    from poros.sss.dense import dense_file_path
    from poros.sss.format import ALIGNMENT, HEADER_NBYTES

    target = sss_file_path(config.store_path, config.model_name_or_path)
    from poros.moe.inkling2.formats import expected

    sizes = _sizes(model_config, expected(config, model_config)[0])
    if sizes is not None and not sizes.experts_nf4:  # a dense model: its layers in NF4
        target = dense_file_path(config.store_path, config.model_name_or_path)
        need = dense_store_bytes(sizes)
        what = "frozen layers"
    else:
        what = "experts"
    if (target.exists() and _built_here(target)) or sizes is None:
        return
    if sizes.experts_nf4:
        slab = -(-sizes.experts_nf4 // sizes.expert_slabs)  # one (layer, expert) in NF4
        need = HEADER_NBYTES + sizes.expert_slabs * (-(-slab // ALIGNMENT) * ALIGNMENT)
    probe = target.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if need > free:
        raise PorosDiskError(
            f"The SSD store needs {need / 2**30:.1f} GiB at {target.parent} for "
            f"{config.model_name_or_path}'s {what} in NF4: {free / 2**30:.1f} GiB free.",
            remediation="Free some space there, or name another store_path (a local SSD).")
