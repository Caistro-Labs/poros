"""``make_plan``: a config's plan on a GPU, every figure measured, estimated (with its method)
or unknown (with why), and the fit verdict the preflight reads (``poros.preflight.fit``).
Torch-free."""

from __future__ import annotations  # noqa: I001

import dataclasses
from typing import TYPE_CHECKING, Any, Optional

from poros.core.card import (
    _norm,
    card_capability,
    card_refusal,
    fused_rank_reason,
)
from poros.core.arch_registry import registry_type
from poros.core.compute import RUN_HEAD_CHUNK  # noqa: F401 -- the run head's chunk, here too
from poros.core.compute import glimmer_two_passes, json_attention_softcap
from poros.core.config import ssd_cache_bytes, train_path, trains_block_major
from poros.core.env import under_agent
from poros.core.schemas import Figure, PlanGpu, PlanOutput, PlanStore
from poros.moe.arch import experts_silu
from poros.plan import cells as _cells  # the receipt set, read at call time
from poros.plan.estimate import (
    _CROSS_GPU,
    GLIMMER_MAX_LENGTH,
    GLIMMER_MODEL_TYPES,
    LOOPED_MODEL_TYPES,
    TOKEN_MODEL_TYPES,
    _ceil1,
    _nf4_host_floor,
    _same_shapes,
    _sizes,
    _text,
    _unknown,
    _upper,
    dense_ssd_host_ram,
    dense_ssd_s_per_step,
    dense_store_bytes,
    expert_state_bytes,
    glimmer_estimate,
    glimmer_packs,
    looped_estimate,
    moe_host_ram,
    moe_ssd_s_per_step,
    path_extra,
    token_estimate,
)
from poros.plan.receipts import (
    _BUDGET_MATCH,
    _OTHER_GPU,
    _RECEIPT_DEFAULTS,
    _RECEIPT_VALUES,
    EXCLUDES,
    PATH_NOTE,
    PATH_NOTE_GUIDE,
    PATH_NOTE_UNSIZED,
    Request,
    _card_free,
    _card_growth,
    _card_matches,
    _grows_request,
    _grows_to_card,
    _highest_of_repeats,
    _ignored,
    _no_path_run,
    _no_run,
    _one_layer,
    _sizes_to_free,
    bound,
    nearest,
    rope_head_dim,
)

if TYPE_CHECKING:
    from poros.core.config import PorosConfig


# A plan for a card (--gpu, by name or by memory) that no measured run ran on.
UNMEASURED_CARD = ("no measured run on this card: every figure is an estimate from runs on other "
                   "cards, and all {gib:g} GiB is taken as free (its driver keeps some of it)")


# The share of a card's extra free VRAM a grown expert cache takes: the rest goes to the headroom
# it leaves (poros.sss.tune: max(3 GiB, 0.2 x budget)).
_CACHE_SHARE = 0.8


def _fast_cache_gib(req: Optional[Request], gpu: Optional[PlanGpu], sizes) -> Optional[float]:
    """The VRAM expert cache, GiB, a MoE ``path: fast`` run holds once update 1 sized it: its cap
    (moe_expert_cache_gib), else what a receipt of this config on this GPU grew
    (``expert_cache_size``), moved by ``_CACHE_SHARE`` of the free VRAM this plan reads beyond
    or short of that run's budget, at most every expert; None where neither says."""
    if req is None or req.entry != "moe" or req.path != "fast":
        return None
    if req.expert_cache is not None:
        return float(req.expert_cache)
    if gpu is None:
        return None
    grown = [c for c in _cells.here(gpu.name)
             if {"expert_cache_size", "vram_budget"} <= set(c["fields"])
             and _norm(c["key"]["gpu"]) == _norm(gpu.name) and req.matches(c["key"])]
    if not grown:
        return None
    c = max(grown, key=lambda c: c["fields"]["vram_budget"]["value"])
    cache = c["fields"]["expert_cache_size"]["value"] + _CACHE_SHARE * (
        _card_free(gpu) - c["fields"]["vram_budget"]["value"])
    every = sizes.experts_nf4 / 2**30 if sizes is not None and sizes.experts_nf4 else None
    return max(0.0, cache if every is None else min(cache, every))


def make_plan(
    cfg: "PorosConfig",
    *,
    model_type: Optional[str],
    support: str,
    entry: Optional[str],
    gpu: Optional[PlanGpu],
    download: Optional[Figure] = None,
    model_config: Optional[dict] = None,
    host_free_gib: Optional[float] = None,
    probe=None,
    looped_attention: Optional[str] = None,
) -> PlanOutput:
    kw = dict(model_type=model_type, support=support, entry=entry, gpu=gpu, download=download,
              model_config=model_config, host_free_gib=host_free_gib, probe=probe,
              looped_attention=looped_attention)
    p = _make_plan(cfg, **kw)
    if getattr(cfg, "_state_host", False) or not _state_to_host_plan(cfg, p, entry, gpu,
                                                                     model_config):
        return p
    hosted = cfg.model_copy()
    hosted._state_host = True
    return _make_plan(hosted, **kw)


def expert_state_gib(cfg: "PorosConfig", model_config: Optional[dict]) -> Optional[float]:
    """GiB of a MoE model's expert adapters' ExpertAdamW state in bf16 (m, v and the remainder,
    each the adapters' size: rank x (2 hidden + 3 intermediate) per expert, every layer), from
    config.json; None where it does not say. Qwen4-35B-A3B at rank 16: 5.16 GiB."""
    text = (model_config or {}).get("text_config") or model_config or {}
    try:
        layers, experts = int(text["num_hidden_layers"]), int(text["num_experts"])
        h, i = int(text["hidden_size"]), int(text["moe_intermediate_size"])
    except (KeyError, TypeError, ValueError):
        return None
    return 3 * 2 * layers * experts * cfg.lora_rank * (2 * h + 3 * i) / 2**30


def _state_to_host_plan(cfg: "PorosConfig", p: PlanOutput, entry: Optional[str],
                        gpu: Optional[PlanGpu], model_config: Optional[dict]) -> bool:
    """Whether a MoE run keeps its expert adapters' ExpertAdamW state in host RAM, by the run's
    own rule (poros.train.compute._state_before_first_step) on the plan's figures: its allocated
    peak with the state on the GPU, plus the expert cache's headroom (poros.sss.tune.
    cache_headroom, expandable segments), past the GPU's free memory. Only where the run makes
    that decision: a non-looped MoE model's block-major path on a CUDA GPU at full precision, its
    expert cache not grown to the card."""
    from poros.core.config import _looped
    from poros.sss.tune import cache_headroom

    path = p.path or train_path(cfg)  # the path the plan took (an unset one, decided)
    if (entry != "moe" or gpu is None or gpu.unified or _looped(model_config)
            or path == "sequential" or getattr(cfg, "precision", "full") == "fast"
            # a cache grown to the card (receipts._grows_request): its figure is the grown
            # cache's, which shrinks where less is free, not what the state needs beside update 1
            or (path == "fast" and cfg.moe_expert_cache_gib is None)
            or expert_state_gib(cfg, model_config) is None):
        return False
    alloc = p.peak_vram_allocated.value
    free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
    if alloc is None or free is None:
        return False
    margin = cache_headroom(int(free * 2**30), expandable=True) / 2**30
    return alloc + margin > free


def _make_plan(
    cfg: "PorosConfig",
    *,
    model_type: Optional[str],
    support: str,
    entry: Optional[str],
    gpu: Optional[PlanGpu],
    download: Optional[Figure] = None,
    model_config: Optional[dict] = None,
    host_free_gib: Optional[float] = None,
    probe=None,
    looped_attention: Optional[str] = None,
) -> PlanOutput:
    if gpu is not None and gpu.unified:
        from poros.metal.plan import unified_plan

        return unified_plan(cfg, model_type=model_type, gpu=gpu, download=download,
                            host_free_gib=host_free_gib)
    twin = _cells.shape_twin(cfg.model_name_or_path, model_config)
    if twin is not None and any(  # this card's own certification run of it plans it here
            c["key"]["model"] == cfg.model_name_or_path and c.get("only_its_machine")
            for c in _cells.here(gpu.name if gpu else None)):
        twin = None
    if twin is not None:  # no receipt names it (a local folder, a fine-tune): its twin's plan it
        p = make_plan(cfg.model_copy(update={"model_name_or_path": twin}), model_type=model_type,
                      support=support, entry=entry, gpu=gpu, download=download,
                      model_config=model_config, host_free_gib=host_free_gib, probe=probe,
                      looped_attention=looped_attention)
        note = f"planned from the receipts of {twin}: {cfg.model_name_or_path} has its shapes"
        return p.model_copy(update={"model": cfg.model_name_or_path,
                                    "warnings": [*p.warnings, note]})
    cfg = cfg.model_copy()  # what a CUDA run of it trains: config.json says, or its model_type
    said = model_config or ({"model_type": model_type} if model_type else None)
    cfg.apply_cuda_defaults(said)
    from poros.core import config as core_config

    if (not core_config.VISIT_MAJOR_ENABLED and core_config._looped(said)
            and trains_block_major(cfg)):
        # a looped decoder's block-major path is refused before any run (sequential_reason:
        # its visit-major loop is off), so no figure of that loop is ever planned: it is planned
        # as the sequential loop, the one it can train (the train card refuses the setting first)
        cfg = cfg.model_copy(update={"path": "sequential"})
    if (entry == "dense" and gpu is not None and cfg.offload_embeddings_and_head is None
            and cfg.freeze_embeddings and cfg.freeze_lm_head
            and card_refusal(cfg, gpu) is None):  # a refused card: no table decision to plan
        # offload_embeddings_and_head left unset: decided as a run decides it (decide_offload)
        def tables(on: bool) -> PlanOutput:
            return make_plan(cfg.model_copy(update={"offload_embeddings_and_head": on}),
                             model_type=model_type, support=support, entry=entry, gpu=gpu,
                             download=download, model_config=model_config,
                             host_free_gib=host_free_gib, probe=probe,
                             looped_attention=looped_attention)

        release = as_released(cfg)
        if not release and not rows_reach(cfg):
            # a cap the rows may not reach: the tables go where the release puts them, on its
            # figures and rule; the plan is then this run's own at that placement
            decided = make_plan(released(cfg), model_type=model_type, support=support,
                                entry=entry, gpu=gpu, download=download,
                                model_config=model_config, host_free_gib=host_free_gib,
                                probe=probe, looped_attention=looped_attention)
            moved = decided.offload_reason is not None
            chosen = tables(moved)
            if moved:
                chosen = chosen.model_copy(update={
                    "offload_reason": decided.offload_reason, "warnings": [
                        *chosen.warnings, f"offload_embeddings_and_head: on, as a run decides "
                                          f"it: {decided.offload_reason}"]})
            if (decided.fits is False) != (chosen.fits is False):  # the release's verdict
                chosen = chosen.model_copy(update={
                    "fits": False if decided.fits is False else None,
                    "fit_basis": decided.fit_basis})
            return chosen
        from poros.preflight.fit import measured_short

        def roomy(p: PlanOutput, on: bool) -> bool:  # a measured run of the placement too
            return leaves_headroom(p) and not measured_short(
                cfg.model_copy(update={"offload_embeddings_and_head": on}), p, model_config)

        on_gpu = tables(False)
        if _is_glimmer(said) and gpu.total_gib <= GLIMMER_TABLES_CARD:
            off = tables(True)
            if off.host_fits is not False and not over_card(off):
                why = ("the check keeps the embedding table and LM head in host RAM to leave GPU "
                       "memory for training: this model was measured so on a GPU capped at 8 GB")
                return off.model_copy(update={"offload_reason": why, "warnings": [
                    *off.warnings, f"offload_embeddings_and_head: on, as a run decides it: {why}"]})
        if not over_card(on_gpu):
            if on_gpu.fits is True or release or roomy(on_gpu, False):
                return on_gpu
            # within the card but short of its headroom: in host RAM where that restores it
            off = tables(True)
            if (roomy(off, True) and off.host_fits is not False
                    and _holds_less(off, on_gpu)):
                # the estimate's own shortfall is said as before; a measured run's alone, as such
                by = "an estimate" if not leaves_headroom(on_gpu) else ("a measured run hit its "
                                                                        "card's ceiling or")
                cause = (f"with them on the GPU {by} leaves less than "
                         f"{headroom_gib(gpu):.1f} GiB of this GPU's memory")
                why = ("the check keeps the embedding table and LM head in host RAM to leave GPU "
                       f"memory for training: {cause}")
                return off.model_copy(update={"offload_reason": why, "warnings": [
                    *off.warnings, f"offload_embeddings_and_head: on, as a run decides it: {why}"]})
            return on_gpu
        off = tables(True)
        if off.fits is False and on_gpu.fits is not True and off.host_fits is not False:
            # the tables in host RAM hold less than on the GPU (only the head's upload, for a
            # pass, against both tables in fp32 for the run): past the card there, past it here
            return on_gpu.model_copy(update={"fits": False, "fit_basis": (
                f"with the embedding table and LM head in host RAM it would not fit "
                f"({off.fit_basis}), and on the GPU they hold more")})
        if off.host_fits is False or (over_card(off) and not _holds_less(off, on_gpu)):
            return on_gpu  # it holds no less there (the release's rule)
        if release:  # the release moved them here, an unknown figure in host RAM too
            pass
        elif off.peak_vram_allocated.value is None:
            return on_gpu  # nothing sizes it in host RAM
        elif on_gpu.fits is False and not (off.fits is True or not over_card(off)):
            # refused with them on the GPU by a measured run, and not shown within the card in
            # host RAM: the refusal stands (a lower estimate past the card never lifts a measured
            # verdict)
            return on_gpu
        # in host RAM it fits; or, where an estimate puts the run past the card either way, it
        # holds less there: the run least likely to stop at its first step (the same bits)
        cause = ("with them on the GPU the run is past this GPU's memory" if on_gpu.fits is False
                 else "with them on the GPU an estimate puts the run past this GPU's memory")
        why = ("the check keeps the embedding table and LM head in host RAM to leave GPU memory "
               f"for training: {cause}"
               + ("" if not over_card(off) else "; in host RAM the run holds less"))
        return off.model_copy(update={"offload_reason": why, "warnings": [
            *off.warnings, f"offload_embeddings_and_head: on, as a run decides it: {why}"]})
    path = train_path(cfg)
    silu = experts_silu(model_config, model_type)  # the fused MoE compute's own condition
    # a plan for this machine's GPU sees whether Triton is here; one for a named card assumes it
    triton = None if gpu is not None and gpu.source != "spec" else True
    # the card's capability: a rank whose fused kernels do not fit it plans the compute a run
    # there takes (PEFT's modules, or the reference experts)
    cap = card_capability(gpu)
    from poros.moe.carried import declares_visits

    fit = dict(cap=cap, rope_head_dim=rope_head_dim(model_config, model_type),
               # the run's resolved attention kernel and loss: a receipt is of the run that took
               # the same (legacy receipts: math attention, the loss each family took then)
               attention=attention_kernel(cfg, model_config, gpu) if entry == "dense" else "math",
               loss=softcap_loss(cfg, model_config),
               # the rows a pass the caller says its loop takes: a receipt stands for a run of
               # the same shape (cells._recipe_shape); the head below, once the compute is known
               pair=_run_shape(cfg, model_config, gpu)[1] if _told(cfg) else None,
               looped=bool(model_type) and declares_visits(model_type),
               # the mode the trainer's decision gave this start (poros train's, from the
               # checkpoint it opens and whether it replaces its folder), else the switch
               looped_attention=looped_attention_mode(looped_attention),
               state="host" if getattr(cfg, "_state_host", False) else "device")
    release = as_released(cfg)  # the release's receipts, matched by the fields it had
    peft = _peft_for(cfg, model_config, gpu, entry, triton)
    req = (Request.of(cfg, entry, silu_experts=silu, triton=triton, peft=peft, **fit)
           if entry else None)
    # The path's own receipts plan it; without one at these settings, the sequential loop's
    # figures at them plus what the path holds on top (path_extra), as estimates.
    seq_req = (Request.of(cfg.model_copy(update={"path": "sequential"}), entry, silu_experts=silu,
                          triton=triton, peft=peft, **fit)
               if entry and path != "sequential" else None)
    if model_config:  # the run's own config.json: what a receipt of this model's head was
        from poros.plan.receipts import note_capped

        note_capped(cfg.model_name_or_path, _softcap_of(model_config))
    if not release and _told(cfg):  # the head the run takes, as a receipt keys it (_head_key)
        req, seq_req = (dataclasses.replace(r, head=_head_key(cfg, model_config, gpu, r))
                        if r is not None else None for r in (req, seq_req))
    if release:  # the settings b7df188e1 had none of read as it ran them
        looped = softcap_loss(cfg.model_copy(update={"chunked_softcap_loss": False}),
                              model_config)
        req, seq_req = (dataclasses.replace(r, host_inputs=False, attention="math", loss=looped,
                                            released=True)
                        if r is not None else None for r in (req, seq_req))
    extra = path_extra(cfg, model_config, gpu, entry) if seq_req else None
    # Inkling 2 Mini's experts as the run will hold them, judged from what is in hand
    from poros.moe.inkling2.formats import expected

    expert_format, format_note = expected(cfg, model_config)
    sizes = _sizes(model_config, expert_format)
    adds = {"peak_vram_allocated": extra.vram, "peak_vram_reserved": extra.vram,
            "peak_host_ram": extra.host} if extra else {}
    via_seq: set[str] = set()  # figures the sequential loop's receipts stood in for
    unfused: set[str] = set()  # figures PEFT-module receipts stood in for (fused_compute)
    off_default = [f for f in _RECEIPT_DEFAULTS + (RELEASE_ONLY_DEFAULTS if release else ())
                   if getattr(cfg, f) not in _RECEIPT_VALUES.get(
                       f, (type(cfg).model_fields[f].default,))]
    # a MoE run's adapters beside its experts (poros.moe.adapters): every MoE receipt trained
    # the experts alone (lora_target_modules: experts since 1.0.5), so any value plans from them,
    # each memory figure plus what the run's other adapters hold (an estimate)
    layer_adapters: Optional[float] = 0.0
    if entry == "moe" and not fit["looped"]:
        off_default = [f for f in off_default if f != "lora_target_modules"]
        layer_adapters = _layer_adapter_gib(cfg, model_config)

    def cells(name: str, r: Optional[Request] = None) -> tuple[list[dict], list[dict]]:
        """(same config on any GPU, same config on this GPU) for one figure."""
        r = r or req
        same = [c for c in _cells.here(gpu.name if gpu else None)
                if r and not off_default and name in c["fields"]
                and r.matches(c["key"], ignore=_ignored(name, r.path))]
        return same, [c for c in same if gpu and _norm(c["key"]["gpu"]) == _norm(gpu.name)]

    def figure(name: str, unit: str) -> Figure:
        f = unfused_or(name, unit, req)
        if f.value is None and name == "peak_host_ram" and req and not req.offload:
            # a run with its tables offloaded holds them in host RAM: at least this one's
            g = unfused_or(name, unit, dataclasses.replace(req, offload=True))
            if g.value is not None:
                f = g.model_copy(update={"source": "estimated", "method": (
                    f"measured with offload_embeddings_and_head, which keeps the tables in host "
                    f"RAM{f' ({g.method})' if g.method else ''}")})
        if seq_req is None or f.value is not None:
            return f
        s = unfused_or(name, unit, seq_req)
        if s.value is None:
            return f
        via_seq.add(name)
        seq = f"the sequential loop's at these settings{f' ({s.method})' if s.method else ''}"
        if extra is None and unit == "GiB":  # unsized: the path holds more, so no memory figure
            return _unknown(unit, f"{_no_path_run(cfg.model_name_or_path, path)}, and "
                            "config.json, which sizes what it holds on top of the sequential "
                            "loop, was not read")
        if extra is None:  # no sizes: the sequential loop's speed, a guide deciding nothing
            return s.model_copy(update={"source": "estimated", "method": (
                f"{seq}; {_no_path_run(cfg.model_name_or_path, path)}")})
        if name == "s_per_step":  # each block streams once a step instead of once a micro-batch
            return s.model_copy(update={"source": "estimated", "method": (
                f"{seq}, as a guide: on the {path} path at block 4 every pair measured ran "
                "faster")})
        add = adds.get(name, 0.0)
        return s.model_copy(update={"source": "estimated", "value": round(s.value + add, 3),
                                    "method": f"{seq} + {add:.2f} GiB the {path} path holds "
                                              "on top"})

    def unfused_or(name: str, unit: str, r: Optional[Request]) -> Figure:
        """The figure for ``r``; for the fused compute with no receipt of it, PEFT's modules'
        receipt at the same settings, labelled an estimate (docs/validation/fused/ measures the
        two side by side)."""
        f = receipt_figure(name, unit, r)
        if f.value is not None or r is None or not r.fused_compute:
            return f
        g = receipt_figure(name, unit, dataclasses.replace(r, fused_compute=False))
        if g.value is None:
            return f
        unfused.add(name)
        return g.model_copy(update={"source": "estimated", "method": (
            f"measured with fused_compute off{f' ({g.method})' if g.method else ''}; no receipt "
            "of this config ran the fused compute, the default")})

    def receipt_figure(name: str, unit: str, r: Optional[Request] = None) -> Figure:
        same, here = cells(name, r)
        if name.startswith("peak_vram") and gpu and r is not None and _sizes_to_free(r):
            f = by_budget(name, r, same, here)
            if f is not None:
                return f
        grown = name.startswith("peak_vram") and here and _grows_request(r or req)
        if grown and not all(_card_matches(c, gpu) for c in here):
            return card_grown(name, unit, here)
        if here:  # measured more than once here: the highest
            return Figure(source="measured", **max(
                here, key=lambda c: c["fields"][name]["value"])["fields"][name])
        carried = [c for c in same
                   if not (name.startswith("peak_vram") and _grows_to_card(c["key"]))]
        if name in _OTHER_GPU and carried:
            c = max(carried, key=lambda c: c["fields"][name]["value"])
            method = _OTHER_GPU[name].format(gpu=c["key"]["gpu"], n=len(carried))
            return Figure(source="estimated", method=method, **c["fields"][name])
        if off_default:
            return _unknown(unit, f"every receipt ran {', '.join(off_default)} at the default")
        if under_agent():
            return _unknown(unit, _no_run(req, gpu))
        return _unknown(unit, "no measured run of this config"
                        + (" on this GPU" if same else ""))

    budgeted: list = []

    def by_budget(name: str, r: Request, same: list[dict], here: list[dict]
                  ) -> Optional[Figure]:
        """A run whose expert cache grows to the VRAM its card leaves (_sizes_to_free), from its
        receipts that record the VRAM their run could hold, held-back runs too: the one with the
        most, at most this card's free (_BUDGET_MATCH), measured for this card. With less free
        than every one: the least's peak, no smaller a cache than this run's, an estimate;
        measured where that cache was one layer (the least any of the model's runs held) and the
        peak is past the free VRAM: it holds no less. A card of another name with no receipt of
        its own: a held-back run so chosen, as an estimate carried across cards (_CROSS_GPU)."""
        if off_default:  # no receipt ran these settings: the base logic says so
            return None
        held = [c for c in _cells.HELD_BACK if name in c["fields"]
                and r.matches(c["key"], ignore=_ignored(name, r.path))]
        mine = [c for c in held if _norm(c["key"]["gpu"]) == _norm(gpu.name)]
        runs = [c for c in here + mine if "vram_budget" in c["fields"]]
        cross = not runs
        if cross:
            runs = [c for c in same + held if "vram_budget" in c["fields"]]
        if not runs:
            return None
        free = _card_free(gpu)
        budget = lambda c: c["fields"]["vram_budget"]["value"]  # noqa: E731
        under = [c for c in runs if budget(c) <= free + _BUDGET_MATCH]
        if under:
            top = max(map(budget, under))
            c = max((c for c in under if budget(c) == top),
                    key=lambda c: c["fields"][name]["value"])
            grows = " expands into the remaining memory" if free > top + _BUDGET_MATCH else ""
        else:
            c = min(runs, key=lambda c: (budget(c), -c["fields"][name]["value"]))
            grows = " stays no larger"
        f = c["fields"][name]
        said = f"peak from {c['id']} at a {budget(c)} GiB GPU budget" + (
            f": with {free} GiB free, the expert cache{grows}" if grows else "")
        if cross:  # another card's run: only a held-back one, its VRAM peaks as estimates
            if not c.get("memory_held_back"):
                return None
            budgeted.append((name, r))
            return Figure(source="estimated", value=round(f["value"] * _CROSS_GPU, 3),
                          unit=f["unit"], receipt=f["receipt"],
                          method=f"{said}; scaled by {_CROSS_GPU}x from {c['key']['gpu']}")
        if under and not (grows and c.get("memory_held_back")):
            return Figure(source="measured", **f)
        if under:
            return Figure(source="measured", **{**f, "method": said})
        if _one_layer(c) and f["value"] > free:
            return Figure(source="measured", **f)
        budgeted.append((name, r))  # vram: this run's own receipt, never a bound's
        return Figure(source="estimated", **{**f, "method": said})

    def card_grown(name: str, unit: str, here: list[dict]) -> Figure:
        """A run whose expert cache grows to this card, measured here with another free VRAM
        than this plan's: an estimate, never below the run's -- the receipt's peak where less is
        free (a smaller cache), plus what a larger cache adds where more is (_card_growth)."""
        sized = [(c, g) for c in here if (g := _card_growth(c, gpu, sizes)) is not None]
        if not sized:
            return _unknown(unit, "every receipt of this config grew its expert cache to a "
                                  "card with other free VRAM, and does not say how much")
        c, g = max(sized, key=lambda cg: cg[0]["fields"][name]["value"] + cg[1])
        f = c["fields"][name]
        budget = c["fields"]["vram_budget"]["value"]
        how = (f"+ {g:.2f} GiB for the larger expert cache {_card_free(gpu)} GiB free grows"
               if g else f"no less: with {_card_free(gpu)} GiB free its expert cache grows no "
                         "larger")
        return Figure(value=round(f["value"] + g, 3), unit=unit, source="estimated",
                      receipt=f["receipt"],
                      method=f"{c['id']}'s peak, whose expert cache grew to the "
                             f"{budget} GiB its run could hold, {how}")

    lift = extra.vram if extra else None

    def vram(name: str) -> Figure:
        """This GPU's receipt of this config, else the lowest upper bound any receipt of the
        model gives (_upper), else the sequential loop's figure, unsized."""
        exact = receipt_figure(name, "GiB", req)
        if exact.source == "measured" or req is None or off_default or (name, req) in budgeted:
            return exact
        bounds = [(*u, c["id"]) for c in _highest_of_repeats(
                      _cells.here(gpu.name if gpu else None), name)
                  if (u := _upper(name, req, c, sizes, gpu, lift,
                                  as_released=as_released(cfg)))]
        if not bounds:
            return figure(name, "GiB")
        value, method, receipt, lifted, bound_by[name] = min(bounds, key=lambda b: b[0])
        if lifted:
            via_seq.add(name)
        return Figure(value=round(value, 3), unit="GiB", source="estimated", method=method,
                      receipt=receipt)

    bound_by: dict = {}  # the cell each figure's upper bound is taken from
    alloc = vram("peak_vram_allocated")
    reserved = vram("peak_vram_reserved")
    # blocks kept on the GPU (resident_blocks): no receipt ran any, so each figure grows by their
    # NF4 bytes, an estimate; and what they and the run's other fixed state certainly hold is a
    # floor, which past the card refuses before the download (_resident_hold)
    hold = _resident_hold(cfg, entry, sizes)
    if hold is not None:
        alloc, reserved = (_with_resident(f, hold) for f in (alloc, reserved))
    # a family measured at long rows: the estimate calibrated on those runs, where it is lower
    # than the receipts' bound (poros.plan.estimate.token_estimate, looped_estimate)
    attention = looped_attention_mode(looped_attention)  # a looped decoder's, as given
    # (no calibration run kept resident blocks: with them, the receipts' figure, which counts
    # their weights, stands; the release's rules, which knew no Muse Glimmer, take its estimate)
    calibrated = (_calibrated(cfg, entry, model_config, sizes, req, path, extra, gpu,
                               attention)
                  if hold is None and (not as_released(cfg) or _is_glimmer(model_config))
                  else None)
    # the lower of the two; but a receipts' bound from a run whose head or rows a pass differ
    # from this run's bounds another shape: the estimate of this run's own stands (an exact
    # receipt of this config, measured, is never replaced)
    if calibrated is not None and alloc.source != "measured" and (
            alloc.value is None or calibrated.value is None  # no run measured these settings
            or calibrated.value < alloc.value
            or _receipt_shape(bound_by.get("peak_vram_allocated"))
            != _run_shape(cfg, model_config, gpu, req)):
        alloc = calibrated
        via_seq.discard("peak_vram_allocated")
    # adapters beside the experts: the experts alone's measured peak is still a floor (a figure
    # whose run trained this run's adapters beside them already holds them: _with_its_adapters)
    experts_alone = (alloc.value if layer_adapters != 0 and alloc.source == "measured"
                     and not _with_its_adapters(alloc, cfg) else None)
    if layer_adapters != 0:
        alloc, reserved = (f if _with_its_adapters(f, cfg) else
                           _with_layer_adapters(f, layer_adapters) for f in (alloc, reserved))
    # the expert optimizer state in host RAM (make_plan decided it, as the run does): a figure
    # measured with it there stands; any other held it on the GPU, and comes off by its bytes
    state_gib = (expert_state_gib(cfg, model_config) if getattr(cfg, "_state_host", False)
                 else None)
    if state_gib:
        alloc, reserved = (_state_moved(f, -state_gib) for f in (alloc, reserved))
    s_step = figure("s_per_step", "s")
    if not _with_its_adapters(s_step, cfg):
        s_step = _experts_alone(s_step, layer_adapters)
    load = figure("load_time", "s")
    steps = cfg.max_steps if cfg.max_steps > 0 else None
    if steps and s_step.value is not None and load.value is not None:
        total = Figure(value=round(load.value + steps * s_step.value, 1), unit="s",
                       source="estimated", receipt=s_step.receipt,
                       method=f"load_time + {steps} steps x s_per_step")
    elif s_step.value is None or load.value is None:
        total = _unknown("s", "needs a measured s_per_step and load_time")
    else:
        total = _unknown("s", "max_steps is not set (an epoch-based run)")

    same, here = cells("peak_vram_allocated", req)
    # the path's peak sized from the sequential loop's (path_extra), or any upper bound (_upper):
    # an estimate that decides the fit as a measured figure would, as it is never below the run's
    estimated = alloc.source == "estimated"
    lifted = "peak_vram_allocated" in via_seq
    fits, basis = None, alloc.why
    if gpu is None:
        basis = "no GPU detected"  # a command with --gpu says how to plan for a card
    elif lifted and extra is None:
        basis = (f"{_no_path_run(cfg.model_name_or_path, path)}, and config.json does not "
                 "size what it holds on top of the sequential loop's")
    elif alloc.value is not None:
        free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
        room = f"{free} GiB {'free' if gpu.free_gib is not None else 'total'}"
        if alloc.value > free and estimated:  # an estimate: it may not fit, it warns
            most = "least" if (alloc.method or "").endswith(GLIMMER_AT_LEAST) else "most"
            basis = f"allocated peak, at {most} {alloc.value} GiB, may not fit {room}"
        elif alloc.value > free:
            fits, basis = False, f"allocated peak {alloc.value} GiB > {room}"
        elif reserved.value is not None and reserved.value <= free:
            fits, basis = True, f"reserved peak {reserved.value} GiB <= {room}"
        elif here and not estimated and free >= 0.95 * gpu.total_gib:
            fits, basis = True, f"this config completed on this GPU ({here[0]['id']})"
        elif reserved.value is not None:  # an estimate of it, past the free memory
            basis = (f"allocated peak {alloc.value} GiB fits {room}, but the reserved peak, "
                     f"at most {reserved.value} GiB, may not")
        else:
            basis = (f"allocated peak {alloc.value} GiB fits {room}, but no "
                     "measured reserved peak on this GPU confirms it")
        if lifted:
            basis += f" (estimated: the sequential loop's at these settings, plus the {path} path)"
        elif estimated:
            basis += (" (estimated: fitted to this model's runs on an RTX 4090)"
                      if alloc.receipt == GLIMMER_RECEIPT else
                      " (estimated: an upper bound from receipts at other settings)")

    bounded, caveats = None, []
    if fits is None and gpu is not None and req and not off_default and hold is None and not (
            lifted and extra is None):
        bounded = bound(req, gpu)
        if bounded is not None:
            fits, basis = bounded.fits, f"bounded: {bounded.basis}"
            # The bounding receipt's caveats go with its verdict.
            caveats = [c for c in _cells.CELLS if c["id"] == bounded.receipt]

    # a card `poros train` refuses for this config (gpu.check: no native bf16): no figure fits it
    refused = card_refusal(cfg, gpu)
    if refused is not None:
        fits, basis = False, f"refused on this card: {refused}"
    elif hold is not None and gpu is not None and fits is not False:
        free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
        if hold.floor > free:
            fits, basis = False, hold.said(free, gpu.free_gib is not None)
    elif experts_alone is not None and gpu is not None and fits is not False:
        free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
        if experts_alone > free:
            fits, basis = False, (f"the experts alone peaked at {experts_alone} GiB allocated "
                                  f"(measured), over the {free} GiB here")

    grown_note = None
    if entry == "moe" and fits is not False and gpu is not None and not gpu.unified:
        alloc, reserved, grown_note = _grown_unset(cfg, alloc, reserved, gpu, sizes)

    def held(est: Figure) -> Figure:  # + the block inputs efficient keeps in host RAM
        if extra is None or not extra.host or est.value is None:  # unknown stays unknown
            return est
        return est.model_copy(update={"value": _ceil1(est.value + extra.host),
                                      "method": f"{est.method}; + {extra.host:.2f} GiB "
                                                f"the {path} path holds on top"})

    def state(est: Figure) -> Figure:  # + the expert optimizer state host RAM holds
        if state_gib:  # moved there by the run's rule (_state_to_host_plan; never a looped one)
            return _state_moved(est, state_gib)
        if est.value is None or not fit["looped"] or not model_config or (
                gpu is not None and gpu.unified) or cfg.precision == "fast" or \
                cfg.torch_dtype != "bfloat16" or cfg.moe_expert_cache_gib == 0:
            return est
        gib = expert_state_bytes(model_config, cfg.lora_rank) / 2**30
        how = f"+ {gib:.2f} GiB of the expert adapters' optimizer state in page-locked host RAM"
        return est.model_copy(update={"value": _ceil1(est.value + gib), "source": "estimated",
                                      "method": f"{est.method}; {how}"})

    host = _experts_alone(figure("peak_host_ram", "GiB"), layer_adapters)
    if host.value is None and entry == "moe" and model_config:
        host = held(moe_host_ram(model_config, cfg.torch_dtype,
                                 expert_format=expert_format))
    host = state(host)
    stores = []
    store = getattr(cfg, "store", "ram")
    if entry == "moe" and model_config and store == "ssd":
        stores.append(PlanStore(store="ram", peak_host_ram=host, s_per_step=s_step,
                                bound_by="compute" if s_step.value is not None else None))
        host = state(held(moe_host_ram(model_config, cfg.torch_dtype, store="ssd",
                                       sss_ram=cfg.sss_ram,
                                       sss_cache=ssd_cache_bytes(cfg.store_options),
                                       expert_format=expert_format)))
        if probe is not None:
            ram_s = s_step
            cache = _fast_cache_gib(req, gpu, sizes)
            if cache is None and path == "fast" and gpu is not None and req is not None:
                # no receipt grew it on this GPU: as a run sizes it after update 1 (sss.tune),
                # with efficient's reserved peak for update 1's (fast's measured lower: 7.85
                # GiB against 8.33-8.94, Qwen3-30B-A3B on an RTX 4090), so it errs small
                first = make_plan(cfg.model_copy(update={"path": "efficient"}),
                                  model_type=model_type, support=support, entry=entry, gpu=gpu,
                                  model_config=model_config, host_free_gib=host_free_gib,
                                  probe=probe,
                                  looped_attention=looped_attention).peak_vram_reserved.value
                if first is not None:
                    free = _card_free(gpu)
                    cache = max(0.0, free - max(3.0, 0.2 * free) - first)
                    if sizes is not None and sizes.experts_nf4:
                        cache = min(cache, sizes.experts_nf4 / 2**30)
            s_step, ssd_bound = moe_ssd_s_per_step(model_config, cfg, probe, ram_s,
                                                   vram_cache_gib=cache)
            if steps and s_step.value is not None and load.value is not None:
                total = Figure(value=round(load.value + steps * s_step.value, 1), unit="s",
                               source="estimated", receipt=s_step.receipt,
                               method=f"load_time + {steps} steps x s_per_step (ssd)")
            else:
                total = _unknown("s", "needs an ssd s_per_step and a measured load_time")
        else:
            ssd_bound = None
            s_step = _unknown("s", "the store directory was not probed")
            total = _unknown("s", "the store directory was not probed")
        stores.append(PlanStore(store="ssd", peak_host_ram=host, s_per_step=s_step,
                                bound_by=ssd_bound,
                                b_ssd=None if probe is None else probe.b_ssd,
                                b_h2d=None if probe is None else probe.b_h2d,
                                direct=None if probe is None else probe.direct,
                                disk_gib=_moe_store_gib(sizes)))
    elif entry == "dense" and store == "ssd" and sizes is not None and not (
            gpu is not None and gpu.unified):
        # the frozen layers on the SSD (poros.sss.dense): host RAM holds the read ring instead
        stores.append(PlanStore(store="ram", peak_host_ram=host, s_per_step=s_step,
                                bound_by="compute" if s_step.value is not None else None))
        # a RAM-store figure holds the path's own host RAM already; an estimate adds it
        host = (dense_ssd_host_ram(cfg, sizes, host) if host.value is not None
                else held(dense_ssd_host_ram(cfg, sizes, host)))
        ssd_bound = None
        if probe is not None:
            s_step, ssd_bound = dense_ssd_s_per_step(cfg, sizes, probe, s_step)
            total = (Figure(value=round(load.value + steps * s_step.value, 1), unit="s",
                            source="estimated", receipt=s_step.receipt,
                            method=f"load_time + {steps} steps x s_per_step (ssd)")
                     if steps and s_step.value is not None and load.value is not None
                     else _unknown("s", "needs an ssd s_per_step and a measured load_time"))
        else:
            s_step = _unknown("s", "the store directory was not probed")
            total = _unknown("s", "the store directory was not probed")
        stores.append(PlanStore(store="ssd", peak_host_ram=host, s_per_step=s_step,
                                bound_by=ssd_bound,
                                b_ssd=None if probe is None else probe.b_ssd,
                                b_h2d=None if probe is None else probe.b_h2d,
                                direct=None if probe is None else probe.direct,
                                disk_gib=_ceil1(dense_store_bytes(sizes) / 2**30)))
    elif store == "ssd" and entry in ("moe", "dense"):  # config.json not at hand: not the RAM's
        host = _unknown("GiB", "config.json does not size store ssd's host RAM")
        s_step = total = _unknown("s", "config.json does not size store ssd's step")
    host_fits, host_basis = None, host.why or "host RAM not read (planning for --gpu, or not Linux)"
    if "peak_host_ram" in via_seq and extra is None:
        host_basis = (f"{_no_path_run(cfg.model_name_or_path, path)}, and config.json does "
                      "not size it: the sequential loop's host RAM is only an estimate")
    elif host.value is not None and host_free_gib is not None:
        host_fits = host.value <= host_free_gib
        host_basis = (f"peak host RAM {host.value} GiB {'<=' if host_fits else '>'} "
                      f"{host_free_gib} GiB available")
    floor = _nf4_host_floor(cfg, entry, sizes)
    host_floor = None
    if host_fits is None and floor is not None and host_free_gib is not None \
            and floor > host_free_gib:
        # no receipt sizes this run's host RAM, but what it must hold is already more than there
        host_fits, host_floor = False, floor
        host_basis = (f"the frozen layers in NF4 alone take {floor} GiB of host RAM (config.json: "
                      f"the streamed base stays there), > {host_free_gib} GiB available")
    # the sequential loop's saved block inputs in host RAM: an estimate on top of the figure (or,
    # where none sizes it, of the frozen layers' floor). It places them and it warns; the verdict
    # above, the release's, is the only one that refuses
    parked, host_warning = (0.0 if release else parked_inputs_gib(cfg, req, sizes)), None
    glimmer, process, row = _glimmer_host(cfg, req, sizes, model_config)
    parked = glimmer or parked
    if (parked or process) and host_fits is not False and not (host.value is not None
                                                               and host.source == "measured"):
        # (a measured figure is a run with its inputs in host RAM already: nothing to add)
        base = host.value if host.value is not None else floor
        if base is not None:
            base += process
            at = ("the length its rows reach" if rows_reach(cfg) else HOST_ROW.format(row=row)
                  if row is not None
                  else f"the max_seq_length cap ({cfg.max_seq_length:,}): shorter rows park less")
            host = Figure(
                value=_ceil1(base + parked), unit="GiB", source="estimated",
                receipt=host.receipt or "config.json",
                method=(f"{host.method if host.value is not None else 'the frozen layers in NF4'}"
                        f"{f'; + {process:.1f} GiB for the process' if process else ''}"
                        f"; + {parked:.2f} GiB of saved block inputs in host RAM, at {at}"))
            if host_free_gib is not None and host.value > host_free_gib:
                host_fits = None  # it may not fit: a warning, never a refusal
                host_basis = INPUTS_PAST_HOST.format(gib=host.value, free=host_free_gib)
                host_warning = host_basis
                if row is not None:  # a Muse Glimmer's, its data read: held to its measured runs
                    host_fits, host_warning = False, None
                    room = (host_free_gib - HOST_HEADROOM_GIB - base) / (parked or 1)
                    fits_at = next((n for n in range(row // 256 * 256, 0, -256) if _glimmer_tokens(
                        cfg, n) <= room * _glimmer_tokens(cfg, row)), 0) if parked else 0
                    host_basis = HOST_NEED.format(
                        gib=round(host.value) if host.value - host_free_gib >= 1 else host.value,
                        free=host_free_gib) + (HOST_SHORTER.format(length=fits_at) if fits_at
                                               else "")
            elif host_free_gib is not None:
                host_basis = (f"peak host RAM {host.value} GiB <= {host_free_gib} GiB available "
                              "(an estimate)")

    warnings = [f"receipt {c['id']} ({k}): {v}" for c in caveats or here or same[:1]
                for k, v in c["host"].items()]
    if gpu is not None and gpu.source == "spec" and refused is None and not any(
            _norm(c["key"]["gpu"]) == _norm(gpu.name) for c in _cells.here(gpu.name)):
        # a card named or sized with --gpu that no measured run ran on: said once, plainly
        warnings.append(UNMEASURED_CARD.format(gib=gpu.total_gib))
    if req and req.load_strategy and cfg.nf4_load_strategy == "auto":
        warnings.append("nf4_load_strategy auto is planned as block_streamed; it falls "
                        "back to the gpu load if the streamed loader refuses the checkpoint")
    ceiling = getattr(probe, "pin_ceiling", None)
    if ceiling is not None:
        warnings.append(
            f"page-locked host memory is capped near {ceiling / 2**30:.2f} GiB on this host: "
            "Poros pins only up to it minus 0.5 GiB of headroom; the "
            "rest of the expert store and ring stays pageable (same bytes, synchronous "
            "copies, slower)")
    if store not in ("ram", "ssd"):
        warnings.append(f"store {store} comes from a plugin package: the host RAM and speed "
                        "figures are the built-in RAM store's NF4 estimates, not the plugin's")
    ssd_disk = next((x.disk_gib for x in stores if x.store == "ssd"), None)
    if ssd_disk is not None:
        warnings.append(f"store ssd: the .sss file takes about {ssd_disk} GiB at store_path, "
                        "built on the first run and reused by later runs of this model")
    if (alloc.value is None and gpu is not None and gpu.total_gib < 23
            and (alloc.why or "").startswith(GLIMMER_UNMEASURED.split("{")[0])):
        warnings.append(alloc.why)
    if host_warning:
        warnings.append(host_warning)
    elif host_fits is not False and store == "ram":
        warnings += [w for w in (_host_tight(host, req, host_free_gib, gpu),) if w]
    if format_note:
        warnings.append(format_note)
    if support == "user_asserted":
        warnings.append(f"{model_type} is user_asserted: runnable, no Poros parity guarantee")
    if refused is not None:
        warnings.append(f"refused on this card ({gpu.name}): {refused}; `poros train` refuses it "
                        "before the download (E_GPU_UNSUPPORTED)")
    if req is not None and cap is not None:  # the rank's kernels past this card: what runs instead
        if req.entry == "dense" and not req.fused_compute and \
                Request.of(cfg, entry, silu_experts=silu, triton=triton,
                           peft=peft).fused_compute:
            why = fused_rank_reason(cap, cfg.lora_rank, head_dim=fit["rope_head_dim"])
            warnings.append(f"{why} ({gpu.name}): planned on PEFT's modules, as a run there takes")
        if req.entry == "moe" and req.moe_compute == "reference" and \
                Request.of(cfg, entry, silu_experts=silu, triton=triton,
                           peft=peft).moe_compute == "fused":
            why = fused_rank_reason(cap, cfg.lora_rank, entry="moe")
            warnings.append(f"{why} ({gpu.name}): planned on the reference expert compute, as a "
                            "run there takes")
    if grown_note:
        warnings.append(grown_note)
    if via_seq and extra:
        warnings.append(PATH_NOTE.format(path=path, what=extra.what))
    elif via_seq and alloc.value is None:
        warnings.append(PATH_NOTE_UNSIZED.format(path=path))
    elif via_seq:  # a memory figure is shown (an upper bound from other runs): never "none here"
        names = {"s_per_step": "speed", "peak_host_ram": "host RAM", "load_time": "load time"}
        what = " and ".join(names[k] for k in names if k in via_seq) or "figures"
        warnings.append(PATH_NOTE_GUIDE.format(path=path, what=what))
    from poros.core.compute import linear_attention_hint

    # a dense Qwen3.5 model's linear attention at this length on a CUDA GPU: a note, never a figure
    hint = linear_attention_hint(cfg, model_type=model_type,
                                 cuda=gpu is not None and not gpu.unified)
    if hint is not None:
        warnings.append(hint)
    return PlanOutput(
        model=cfg.model_name_or_path, model_type=model_type, support=support, entry=entry,
        gpu=gpu, path=path, path_reason=cfg.path_reason, fits=fits, fit_basis=basis,
        host_ram_free_gib=host_free_gib,
        host_fits=host_fits, host_fit_basis=host_basis, host_floor_gib=host_floor,
        seq_len=cfg.max_seq_length, peak_vram_allocated=alloc, peak_vram_reserved=reserved,
        peak_host_ram=host,
        s_per_step=s_step, load_time=load, total_time=total,
        download=download or _unknown("GiB", "not computed"),
        excludes=EXCLUDES, warnings=warnings, store=store, stores=stores, bound=bounded,
        # the nearest receipt of the path, else of the sequential loop its estimate builds on
        nearest=(nearest(req, gpu) or (nearest(seq_req, gpu) if seq_req else None))
        if req and fits is None else None,
    )


def _grown_unset(cfg: "PorosConfig", alloc: Figure, reserved: Figure, gpu: PlanGpu,
                 sizes: Any) -> tuple[Figure, Figure, Optional[str]]:
    """A MoE run whose path was left unset (expert_cache_grows_unset): its peaks with the
    expert cache it grows after update 1, as the run sizes it (poros.sss.tune): what the card
    leaves free beyond the one-layer peak (the reserved one where known), less the margin of
    max(3 GiB, 0.2 x the free VRAM), at most every expert. The fit is the one-layer run's,
    decided before: the cache takes only what the run then measures free, so it never makes a run
    that fits one that does not. Unchanged (no note) where a figure is unknown."""
    from poros.core.config import expert_cache_grows_unset

    if (not expert_cache_grows_unset(cfg) or sizes is None or not sizes.experts_nf4
            or alloc.value is None):
        return alloc, reserved, None
    base = reserved.value if reserved.value is not None else alloc.value
    free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
    every = sizes.experts_nf4 / 2**30
    layer = every / max(sizes.layers, 1)  # the one layer the one-layer peak holds already
    cache = min(max(0.0, free - max(3.0, 0.2 * free) - base), max(every - layer, 0.0))
    if cache <= 0:
        return alloc, reserved, None
    said = (f"+ {cache:.2f} GiB of experts cached after update 1 (path left unset: the expert "
            "cache takes what the card leaves)")

    def grown(f: Figure) -> Figure:
        if f.value is None:
            return f
        return f.model_copy(update={"value": _ceil1(f.value + cache), "source": "estimated",
                                    "method": f"{f.method}; {said}" if f.method else said})

    note = (f"path left unset: the expert cache grows after update 1 into what this GPU leaves, "
            f"about {cache:.1f} GiB of {every:.1f} GiB of experts here (moe_expert_cache_gib caps "
            "it; path: efficient keeps one layer)")
    return grown(alloc), grown(reserved), note


def _moe_store_gib(sizes: Any) -> Optional[float]:
    """A MoE model's expert .sss on disk (GiB): every (layer, expert) slab 4 KiB-padded."""
    if sizes is None or not sizes.experts_nf4 or not sizes.expert_slabs:
        return None
    slab = -(-sizes.experts_nf4 // sizes.expert_slabs)
    return _ceil1((4096 + sizes.expert_slabs * (-(-slab // 4096) * 4096)) / 2**30)


#: The measured runs the long-row estimates are calibrated on (an RTX 4090's).
CALIBRATION_RECEIPT = "docs/validation/long_rows/rtx4090_calibration.json"
#: The card those runs ran on: the estimate is the same on any card, and says which one measured it.
CALIBRATION_CARD = "RTX 4090"
#: The saved block inputs in host RAM put an
#: estimate of the host RAM past what is available. A warning, never a refusal.
INPUTS_PAST_HOST = ("estimated peak host RAM with saved block inputs is {gib} GiB, above the "
                    "{free} GiB available; it may run out of host RAM")


#: The verdict on a Muse Glimmer run's estimate, and a length estimated within what is available.
HOST_NEED = ("this run needs about {gib} GiB of host RAM (estimated) and {free} GiB is free")
HOST_SHORTER = "; max_seq_length: {length} needs less; longer rows are cut"
HOST_ROW = "rows of up to {row:,} tokens"  # what it is estimated for, in the figure's method
#: What such a run holds in host RAM beside its frozen layers and saved inputs: over every
#: measured peak, 256 to 4,096 tokens (GLIMMER_RECEIPT, tests/test_plan_glimmer.py).
_GLIMMER_HOST_GIB = 3.7


#: Host RAM to spare at a run's peak, below which it warns: a Linux machine that runs out of RAM
#: stalls whole (measured: Qwen2.5-7B on a 15 GB laptop took it to 14.8 GB, and ssh stopped
#: answering).
HOST_HEADROOM_GIB = 1.0
HOST_TIGHT = ("{model} may run short of host RAM: {how} leaves under 1 GiB of the {free} GiB "
              "available, and a machine out of RAM stalls; --store ssd keeps the frozen weights "
              "on a local SSD instead")


def host_tight(p: PlanOutput) -> Optional[str]:
    """The plan's HOST_TIGHT warning, or None."""
    return next((w for w in getattr(p, "warnings", ()) if " may run short of host RAM: " in w),
                None)


def _host_tight(host: Figure, req: Any, free: Optional[float],
                gpu: Optional[PlanGpu]) -> Optional[str]:
    """HOST_TIGHT where a CUDA run's peak host RAM leaves under HOST_HEADROOM_GIB of what is
    available; with no figure for these settings, the most a measured run of this model (or one
    of its shape) held, said as that. Else None. A warning, never a refusal."""
    if free is None or gpu is None or gpu.unified or req is None:
        return None
    need, how = host.value, f"its {'measured' if host.source == 'measured' else 'estimated'} peak"
    if need is None:
        seen = [c["fields"]["peak_host_ram"]["value"] for c in _cells.CELLS
                if "peak_host_ram" in c["fields"]
                and c["key"]["model"] in {req.model, *_same_shapes(req.model)}]
        need, how = (max(seen), "the most a measured run of this model held") if seen else (
            None, "")
    if need is None or free - need >= HOST_HEADROOM_GIB:
        return None  # (the words name no planned figure: only the memory measured here)
    return HOST_TIGHT.format(model=req.model.split("/")[-1], how=how, free=free)


def rows_reach(cfg: "PorosConfig") -> bool:
    """Whether the length ``cfg`` plans at is one its rows are known to reach: poros train proved
    exactly that max_seq_length reached (PorosConfig._reached_length: a row its builder keeps,
    tokenized, fills it). Anything else is a cap: batches pad to their own longest row, which may
    be far shorter."""
    return getattr(cfg, "_reached_length", None) == cfg.max_seq_length


#: Settings b7df188e1 planned only at their default (_RECEIPT_DEFAULTS then): any other value
#: left every figure unknown. The release's plan (as_released) keeps that.
RELEASE_ONLY_DEFAULTS = ("offload_suffix_inputs_to_cpu",)


def as_released(cfg: "PorosConfig") -> bool:
    """Whether ``cfg`` is planned on the release's figures and rules (b7df188e1: no calibrated
    figure, the receipts' bounds as it took them, no headroom move): how the check decides the
    path and the tables of a run planned at a cap its rows may not reach (released)."""
    return bool(getattr(cfg, "_as_released", False))


def released(cfg: "PorosConfig") -> "PorosConfig":
    """A copy of ``cfg`` planned as the release planned it (as_released)."""
    c = cfg.model_copy()
    c._as_released = True
    return c


def parked_inputs_gib(cfg: "PorosConfig", req, sizes) -> float:
    """The sequential loop's saved block inputs (fp32), every block's, that a run with them in
    host RAM parks there, GiB, at ``cfg``'s length; 0 for any other run."""
    from poros.core.compute import pass_rows

    if req is None or not req.host_inputs or sizes is None:
        return 0.0
    # the rows a pass parks: a pair recipe's chosen and rejected both
    return (-(-sizes.layers // (req.block_size or 4)) * pass_rows(cfg)
            * cfg.max_seq_length * sizes.h * 4) / 2**30


#: The card (GiB) up to which a Muse Glimmer's tables wait in host RAM where that has room: 40
#: updates of the plain command held so at 7.5 and 8.0 GiB (an RTX 4090 capped). With them on the
#: GPU two runs of an earlier build ran out of memory at 7.5; one of 40 updates held in the 7.0 GiB
#: that a card of 8.0 with 0.4 in use leaves a run. The free memory a plan reads is some 0.2 GiB
#: more than its run gets: CUDA's context grows as the run loads its kernels.
GLIMMER_TABLES_CARD = 8.0


def _is_glimmer(model_config: Optional[dict]) -> bool:
    return bool(model_config) and _text(model_config).get("model_type") in GLIMMER_MODEL_TYPES


def _glimmer_row(cfg: "PorosConfig") -> Optional[int]:
    """The row a Muse Glimmer run's memory is sized by: the data's longest as the scan estimates
    it plus a tenth (it read 7% low on one of five files), at most the length trained at (a power
    of two, up to twice the rows'), or that length where the rows reach it. None: not read."""
    longest = getattr(cfg, "_longest_rows", None)
    if rows_reach(cfg):
        return cfg.max_seq_length
    return longest and min(cfg.max_seq_length, longest[0] + longest[0] // 10 + 1)


def _glimmer_tokens(cfg: "PorosConfig", length: int) -> int:
    """The most tokens an update of a Muse Glimmer run holds, its rows cut at ``length``: its
    micro-batches the data's longest rows, one in each (padded to it), as ``_glimmer_row`` reads
    them (scaled to ``max_seq_length`` where the longest is proven to fill it); all of ``length``
    where the data was not read. A recipe's update ends with its data (the classic loop's goes
    round)."""
    from poros.core.compute import pass_rows

    longest, micro = getattr(cfg, "_longest_rows", None), cfg.gradient_accumulation_steps
    if longest and _head_of(cfg) == "run":
        micro = min(micro, -(-len(longest) // cfg.per_device_batch_size))
    scale = max(1.1, cfg.max_seq_length / longest[0]) if longest and rows_reach(cfg) else 1.1
    rows = [min(length, int(longest[i % len(longest)] * scale) + 1) if longest else length
            for i in range(micro)]
    return pass_rows(cfg) * sum(rows)  # a pair's two pass together


def _glimmer_host(cfg: "PorosConfig", req, sizes, model_config
                  ) -> tuple[float, float, Optional[int]]:
    """What a Muse Glimmer run holds in host RAM beside its frozen layers, GiB: the inputs (fp32)
    of every block for each token of an update on path efficient (one layer a block, as measured),
    and the process with its offloaded tables; and the row they are sized by (``_glimmer_row``;
    None: the length trained at, a warning only). (0, 0, None) for any other run. The SSD store's
    own figure has all of it but a pair's second row."""
    from poros.core.compute import pass_rows

    ssd = getattr(cfg, "store", "ram") == "ssd"
    share = 1 - cfg.per_device_batch_size / pass_rows(cfg) if ssd else 1
    if req is None or sizes is None or not share or not _is_glimmer(model_config):
        return 0.0, 0.0, None
    process = 0.0 if ssd else _GLIMMER_HOST_GIB
    if req.offload and not ssd:  # the embedding and the head, bf16, beside them
        process += sizes.tables / 2 / 2**30
    row = _glimmer_row(cfg)
    if req.path == "sequential":  # one micro-batch's, on the GPU (parked_inputs_gib: or here)
        return 0.0, process, row
    if req.path != "efficient" or (req.block_size or 4) != 1:
        return 0.0, 0.0, None
    return (sizes.layers * _glimmer_tokens(cfg, row or cfg.max_seq_length) * share * sizes.h * 4
            ) / 2**30, process, row


#: The GPU memory a decided placement leaves free beyond its estimate: the larger of this share of
#: the card and HEADROOM_MIN_GIB. Measured (RTX 4090, Qwen3.8-27B): reserved exceeded allocated by
#: up to 2.48 GiB (sequential 4,096 with the tables in host RAM: 14.44 against 11.96), and with
#: the tables on the GPU at 4,096 the card ran at 98% (21.44 GiB allocated, 22.96 reserved,
#: nvidia-smi 24,074 of 24,564 MiB).
HEADROOM_SHARE, HEADROOM_MIN_GIB = 0.10, 2.0


def headroom_gib(gpu: Optional[PlanGpu]) -> float:
    """The headroom a decided placement leaves on ``gpu`` (HEADROOM_SHARE, HEADROOM_MIN_GIB)."""
    return max(HEADROOM_MIN_GIB, HEADROOM_SHARE * (gpu.total_gib if gpu is not None else 0.0))


def leaves_headroom(p: PlanOutput) -> bool:
    """Whether ``p`` fits with the headroom to spare: a measured run (or one no smaller's) says it
    fits, however tight it ran (it is the authority for its own cell); else an allocated estimate
    at most the free memory less headroom_gib, and no reserved figure past the free memory."""
    if p.fits is True:
        return True
    if p.fits is False or p.gpu is None or p.peak_vram_allocated.value is None:
        return False
    free = p.gpu.free_gib if p.gpu.free_gib is not None else p.gpu.total_gib
    reserved = p.peak_vram_reserved.value
    # the margin stands on a measured or calibrated figure only: an upper bound from receipts at
    # other settings errs high already, and a margin on top of it would move runs that hold
    margin = headroom_gib(p.gpu) if headroom_measured(p) else 0.0
    return (p.peak_vram_allocated.value <= free - margin
            and (reserved is None or reserved <= free))


def headroom_measured(p: PlanOutput) -> bool:
    """Whether ``p``'s allocated figure is one the headroom stands on: measured (a receipt of the
    cell), or the calibrated estimate of a family measured at long rows (CALIBRATION_RECEIPT)."""
    f = p.peak_vram_allocated
    return (getattr(f, "source", None) == "measured"
            or getattr(f, "receipt", None) == CALIBRATION_RECEIPT)


def math_attention_runs(cfg: "PorosConfig", model_config: Optional[dict] = None,
                        gpu: Optional[PlanGpu] = None) -> bool:
    """Whether SDPA's math backend, which keeps every [heads, T, T] score matrix, computes the
    run's full attention (attention_kernel)."""
    return attention_kernel(cfg, model_config, gpu) == "math"


def attention_kernel(cfg: "PorosConfig", model_config: Optional[dict] = None,
                     gpu: Optional[PlanGpu] = None) -> str:
    """The attention kernel a dense run takes: the run's own decision
    (poros.core.compute.attention_choice), from the same inputs it reads after the load -- the
    card's total memory, the length, rows a pass, the heads, deterministic,
    memory_efficient_attention and whether the model runs SDPA. With no heads to read,
    deterministic mode is taken as the math backend (an upper bound), else "torch". The one
    place the plan asks this. A resume's: the kernel its checkpoint ran (resumed_compute)."""
    own = _own_attention_kernel(cfg, model_config, gpu)
    if getattr(cfg, "_resumed_attention", None) is None:
        return own
    # a resume restores the kernel its checkpoint ran, as RunCompute.keep_checkpoint_attention
    # does (the same rule), whatever this card would choose
    from poros.core.compute import restored_attention

    kernel = restored_attention(
        cfg._resumed_attention or None, own, deterministic=bool(cfg.deterministic),
        sdpa=getattr(cfg, "attn_implementation", None) in (None, "sdpa"))
    return own if kernel is None else kernel


def _peft_for(cfg: "PorosConfig", model_config: Optional[dict], gpu: Optional[PlanGpu],
              entry: Optional[str], triton: Optional[bool]) -> Optional[bool]:
    """Whether the plan takes PEFT as there for ``cfg``'s fused compute: a named card assumes it
    (``triton`` True); this machine's card finds it (None: find_spec), and where a measured run
    matches every other field (poros.preflight.fit.measured_rows: the calibrated shapes), PEFT's
    import outcome as the loader meets it (peft_probe), so a PEFT that is found but does not
    import plans the PEFT-modules compute the run takes."""
    if triton is True or gpu is None or entry != "dense":
        return triton
    from poros.core.compute import triton_installed

    if cfg.fused_compute is False or not triton_installed():
        return False  # PEFT cannot change a compute that is not fused: nothing to probe
    from poros.preflight.fit import measured_rows

    if not measured_rows(cfg, gpu, entry, model_config):
        return None
    from poros.core.compute import peft_imports

    return peft_imports()


def resolved_request(cfg: "PorosConfig", model_config: Optional[dict],
                     gpu: Optional[PlanGpu], model_type: Optional[str] = None,
                     peft: Optional[bool] = None):
    """A dense run's request as make_plan resolves it for ``gpu``: its fused compute as this
    machine's Triton (a plan for a named card assumes it) and the card's capability decide, its
    attention kernel and loss. What the measured-run coverage compares (poros.preflight.fit)."""
    from poros.plan.receipts import Request

    triton = None if gpu is not None and gpu.source != "spec" else True
    return Request.of(cfg, "dense", triton=triton, peft=triton if peft is None else peft,
                      cap=card_capability(gpu),
                      rope_head_dim=rope_head_dim(model_config, model_type),
                      attention=attention_kernel(cfg, model_config, gpu),
                      loss=softcap_loss(cfg, model_config))


def _own_attention_kernel(cfg: "PorosConfig", model_config: Optional[dict] = None,
                          gpu: Optional[PlanGpu] = None) -> str:
    """attention_kernel's choice for a run that resumes nothing."""
    from poros.core.compute import attention_choice, pass_rows

    try:
        heads = int(_text(model_config)["num_attention_heads"]) if model_config else 0
    except (KeyError, TypeError, ValueError):
        heads = 0
    if not heads:
        return "math" if cfg.deterministic else "torch"
    total = int(gpu.total_gib * 2**30) if gpu is not None and gpu.total_gib else None
    return attention_choice(cfg, heads=heads, total_bytes=total, rows=pass_rows(cfg),
                            sdpa=getattr(cfg, "attn_implementation", None) in (None, "sdpa"),
                            dropout=float(_text(model_config).get("attention_dropout") or 0.0),
                            attn_softcap=json_attention_softcap(model_config)
                            ).kernel


def softcap_loss(cfg: "PorosConfig", model_config: Optional[dict]) -> str:
    """The loss a run's head takes: "chunked" (the soft-capped loss a chunk of rows at a time: a
    looped decoder always, another soft-capped head where chunked_softcap_loss is set) or "full"
    (the [tokens, vocabulary] logits and their cross-entropy, as every run before it)."""
    s = _sizes(model_config)
    if s is None:
        return "full"
    from poros.core.compute import head_loss_chunked

    ran = getattr(cfg, "_resumed_loss", None)  # a resume keeps the loss its checkpoint ran
    want = ran if ran is not None else bool(getattr(cfg, "chunked_softcap_loss", False))
    # the trainer's rule (RunCompute.install_head_loss): a looped decoder's head is capped
    looped = s.visits > s.layers
    return ("chunked" if looped or head_loss_chunked(capped=bool(s.softcap), looped=looped,
                                                     want=want) else "full")


#: The placements the calibration runs trained at, by model (the rows of CALIBRATION_RECEIPT with
#: an allocated peak; tests/test_plan_long_rows.py holds the two equal): (path, block_size,
#: tables in host RAM, saved inputs in host RAM, tokens, attention kernel).
MEASURED_PLACEMENTS = {
    "qwen3.8-27b": (
        ("efficient", 4, False, False, 512, "math"),
        ("sequential", 4, False, False, 1024, "math"),
        ("efficient", 4, False, False, 2048, "math"),
        ("sequential", 4, True, False, 4096, "math"),
        ("sequential", 1, True, True, 4096, "math"),
        ("sequential", 1, True, True, 8192, "torch"),
        ("sequential", 1, True, True, 8192, "efficient"),
        ("sequential", 4, True, False, 4096, "efficient"),
        ("efficient", 4, True, False, 2048, "math"),
        ("sequential", 4, True, False, 8192, "efficient"),
    ),
}
#: A quiet note where the check's figure is
#: the calibrated estimate at a placement no run measured.
NOT_MEASURED_HERE = "no measured run matches {placement}; memory usage is a calibrated estimate"


def placement_note(cfg: "PorosConfig", p: PlanOutput, model_config: Optional[dict] = None
                   ) -> Optional[str]:
    """NOT_MEASURED_HERE where ``p``'s figure is the calibrated estimate (CALIBRATION_RECEIPT) and
    no calibration run trained at ``cfg``'s placement; None otherwise."""
    if getattr(p.peak_vram_allocated, "receipt", None) != CALIBRATION_RECEIPT:
        return None
    kernel = ("math" if math_attention_runs(cfg, model_config, p.gpu)
              else "efficient" if cfg.deterministic else "torch")
    here = (cfg.path or "efficient", cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
            bool(cfg.offload_suffix_inputs_to_cpu), cfg.max_seq_length, kernel)
    name = cfg.model_name_or_path.lower()
    rows = next((v for k, v in MEASURED_PLACEMENTS.items() if k in name), ())
    if here in rows:
        return None
    placement = (f"{here[0]}, block {here[1]}, tables {'in host RAM' if here[2] else 'on the GPU'}"
                 f", saved inputs {'in host RAM' if here[3] else 'on the GPU'}, {here[4]} tokens, "
                 f"{kernel} attention")
    return NOT_MEASURED_HERE.format(placement=placement)


#: The switch the looped decoder's attention reads (poros.moe.inkling2.modeling.ATTENTION_ENV),
#: read here without importing the model.
_LOOPED_ATTENTION_ENV = "POROS_INKLING_ATTENTION"
# A looped decoder's estimate where its attention is fused (no [T, T]
# term, no measured run).
LOOPED_FUSED_HOW = ("estimated from config.json using eager calibration runs without attention's "
                    "[T, T] term, which fused attention does not hold; no fused-kernel run is "
                    "measured at this shape, so this figure warns instead of refusing and the run "
                    "may stop on the opening step")


def looped_attention_mode(given: Optional[str]) -> Optional[str]:
    """The attention a looped decoder's run takes, as the plan judges it: the decision it is
    given (``make_plan(looped_attention=...)``: poros train's, the trainer's own checks'), in
    preference to the environment; given none, the switch as the process reads it (the model's
    read-once value, ``modeling.attention_setting``, where the model is loaded in this process;
    else the environment, which that read will see); None: not decided (the plan warns)."""
    if given in ("eager", "fused"):
        return given
    import sys

    modeling = sys.modules.get("poros.moe.inkling2.modeling")
    if modeling is not None:
        try:
            return modeling.attention_setting()
        except ValueError:  # a value the run refuses: not decided here
            return None
    import os

    value = os.environ.get(_LOOPED_ATTENTION_ENV, "").strip().lower()
    return value if value in ("eager", "fused") else None


def _calibrated(cfg: "PorosConfig", entry: Optional[str], model_config: Optional[dict], sizes,
                req, path: Optional[str], extra,
                gpu: Optional[PlanGpu] = None,
                attention: Optional[str] = None) -> Optional[Figure]:
    """The allocated peak a family measured at long rows gives from config.json alone: a dense NF4
    run of TOKEN_MODEL_TYPES on the fused compute (token_estimate), or a looped decoder
    (looped_estimate, plus what a block-major path holds on top); None for any other run."""
    if sizes is None or not model_config or cfg.quantization != "nf4":
        return None
    from poros.core.compute import pass_rows

    # the rows a pass holds (a pair recipe's two): the run's attention choice reads the same
    rows, length = pass_rows(cfg), cfg.max_seq_length
    try:
        kind = registry_type(_text(model_config))
    except Exception:  # noqa: BLE001 -- no type: no calibration
        kind = None
    if sizes.visits > sizes.layers:  # a looped decoder, however it is routed
        if kind not in LOOPED_MODEL_TYPES:
            return None  # only Inkling 2 Mini's runs were measured: another looped model warns
        value = looped_estimate(sizes, rows=rows, length=length,
                                scores=attention != "fused")
        if path != "sequential" and extra is not None:
            value += extra.vram * 2**30
        how = ("from config.json, calibrated on measured runs of this looped decoder: its fixed "
               "part, expert-output reuse, saved visit inputs and attention's [T, T] terms; the "
               "expert cache grows into what is left")
        if attention == "fused":
            how = LOOPED_FUSED_HOW
    elif entry == "dense":
        try:
            kind = registry_type(_text(model_config))
        except Exception:  # noqa: BLE001 -- no type: no calibration
            return None
        if kind in GLIMMER_MODEL_TYPES:
            return _glimmer(cfg, sizes, req, path, rows, _glimmer_row(cfg) or length, gpu)
        if kind not in TOKEN_MODEL_TYPES or req is None or not req.fused_compute or path is None:
            return None
        bf16 = str(_text(model_config).get("dtype") or model_config.get("torch_dtype")
                   or model_config.get("dtype") or "") == "bfloat16"
        # the head the caller says its loop takes (_head_of): a chunk of rows at a time, or
        # every position's logits at once (poros.Run.forward_backward); a pair recipe two rows a
        # pass
        head = _effective_head(cfg, model_config, gpu, req)
        # poros.Run's head, chunked or full (its block-major driver keeps the full logits)
        ran = run_head_of(cfg, model_config, gpu) if _head_of(cfg) == "run" else None
        chunked_ran = ran is not None and head == "run-chunked"
        value = token_estimate(sizes, path=path, block=req.block_size or 4, rows=rows,
                               length=length, grad_accum=cfg.gradient_accumulation_steps,
                               rank=cfg.lora_rank, tables=not req.offload,
                               host_inputs=req.host_inputs, fused=head != "full",
                               chunk_rows=ran.chunk_rows if chunked_ran else None,
                               head_bf16=bf16,
                               head_weight_bytes=4 if chunked_ran else None,
                               # the calibrated shape (the classic loop's chunked head, one row
                               # a pass) keeps its fitted terms: its runs' peaks hold what that
                               # head held; any other shape is charged what its head holds
                               holds=(None if _fitted(cfg, head, rows)
                                      else _head_holds(cfg, model_config, sizes, head, ran, req,
                                                       path, rows * length)),
                               math_attention=math_attention_runs(cfg, model_config, gpu))
        how = (f"from config.json, calibrated on measured long rows of this family: what the run "
               f"holds for good and its larger of a block's backward and the head ({path}, "
               f"block {req.block_size or 4})")
    else:
        return None
    head, _ = _run_shape(cfg, model_config, gpu, req)
    pair = rows > 1  # the rows a pass (a pair's two, or a batch of two): calibrated on one
    if (head, pair) != ("chunked", False):
        # a shape no calibration run trained: its own estimate, never labelled calibrated (no
        # headroom margin: leaves_headroom), only placing and warning
        shape = " and ".join(([] if head == "chunked" else ["every position's logits at once"])
                             + ([f"{rows} rows a pass"] if pair else []))
        return Figure(value=round(value / 2**30, 3), unit="GiB", source="estimated",
                      receipt="config.json", method=UNMEASURED_SHAPE.format(shape=shape, how=how))
    how += f"; measured on an {CALIBRATION_CARD}, an estimate on any card"
    return Figure(value=round(value / 2**30, 3), unit="GiB", source="estimated", method=how,
                  receipt=CALIBRATION_RECEIPT)


#: The runs glimmer_estimate was fitted to.
GLIMMER_RECEIPT = "docs/validation/int/4090/glimmer/memory.json"


GLIMMER_AT_LEAST = "; at least: this run's rows were not measured"  # a figure's method ends so
#: A Muse Glimmer run past what its runs measured, where the least it holds is within the card.
GLIMMER_UNMEASURED = ("GPU memory {what} was measured only on a 24 GB card{rows}; with less, this "
                      "run may run out of it")


#: A fit the plan does not know is spoken of where its figure leaves less than this share of the
#: card.
CLOSE_SHARE = 0.15
GPU_CLOSE = ("the run comes close to this GPU's free memory, and its full peak is not measured on "
             "this GPU")


def gpu_unmeasured(p: PlanOutput) -> Optional[str]:
    """What a run is told of a GPU fit the plan does not know: GLIMMER_UNMEASURED, where the plan
    warns of it, or GPU_CLOSE. None for any other plan, known to fit, far from the card's memory,
    with no figure, or past the card (which has its own warning)."""
    start = GLIMMER_UNMEASURED.split("{")[0]
    said = next((w for w in getattr(p, "warnings", ()) if w.startswith(start)), None)
    if said or getattr(p, "fits", True) is not None or p.gpu is None or p.gpu.unified:
        return said
    free = p.gpu.free_gib if p.gpu.free_gib is not None else p.gpu.total_gib
    peak = p.peak_vram_allocated.value
    close = peak is not None and free - peak < CLOSE_SHARE * p.gpu.total_gib
    return GPU_CLOSE if close and not over_card(p) else None


def unmeasured_head(said: str) -> str:
    """The heading of a ``gpu_unmeasured`` note."""
    return "GPU memory" if said == GPU_CLOSE else "not measured on this card"


def _glimmer(cfg: "PorosConfig", sizes, req, path: Optional[str], rows: int, length: int,
             gpu: Optional[PlanGpu]) -> Optional[Figure]:
    """Muse Glimmer's allocated peak (glimmer_estimate) at the settings its runs measured: path
    efficient at one layer a block, or the sequential loop, on the fused compute, no dropout, no
    blocks set resident, rows of at most GLIMMER_MAX_LENGTH tokens. Longer rows, plain text (the
    classic loop), dropout and a larger block hold no less than such a run at the shorter length:
    what it cannot do without where that is past the card, else none (GLIMMER_UNMEASURED). None
    for any other run, which the plan says is not measured."""
    block = req.block_size or 4 if req is not None else 0
    if req is None or not req.fused_compute or path not in ("efficient", "sequential"):
        return None
    text, long = _head_of(cfg) != "run", length > GLIMMER_MAX_LENGTH
    measured = not (text or long or cfg.lora_dropout or path == "efficient" and block != 1)
    unmeasured = _unknown("GiB", GLIMMER_UNMEASURED.format(
        what="for plain text rows" if text else f"at {length:,} tokens",
        rows=" and for short rows" if text else "")) if text or long else None
    length = min(length, GLIMMER_MAX_LENGTH)
    card = free = None
    if gpu is not None:
        free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
        card, free = gpu.total_gib * 2**30, free * 2**30
    grad_accum = cfg.gradient_accumulation_steps if path == "efficient" else 1
    if rows == 1 and glimmer_packs(length, grad_accum):  # one micro-batch of all their rows
        rows, grad_accum = grad_accum, 1
    value = glimmer_estimate(sizes, rows=rows, length=length, rank=cfg.lora_rank, card=card,
                             grad_accum=grad_accum, tables=not req.offload,
                             free=free if measured or free is None else 0.0,  # nothing grows
                             headroom=headroom_gib(gpu) * 2**30,
                             two_passes=glimmer_two_passes(cfg, block))
    if path == "sequential":  # one micro-batch's saved inputs; the other layers of three blocks
        value += (-(-sizes.layers // block) * rows * length * sizes.h * 4
                  + 3 * (block - 1) * sizes.layer_bf16 / 4)
    if not measured and (free is None or value <= free):
        return unmeasured
    return Figure(value=round(value / 2**30, 3), unit="GiB", source="estimated",
                  receipt=GLIMMER_RECEIPT, method=(
                      "from config.json, fitted to this model's measured runs on an RTX 4090: the "
                      "LM head, the adapters and one block's work, and what the layer graphs and "
                      "the kept values take of this card; the embedding stays on the disk"
                      + ("" if measured else GLIMMER_AT_LEAST)))


def _fitted(cfg: "PorosConfig", head: str, rows: int) -> bool:
    """Whether the calibrated terms stand alone for ``cfg``'s head: the measured shape (the
    classic loop's chunks, one row a pass: ``rows`` the pass's rows) on the measured load (NF4
    with bf16 compute); any other shape or load is charged what its head holds (_head_holds)."""
    return (head == "chunked" and rows == 1  # one row a pass, as every calibration run had
            and cfg.quantization == "nf4" and str(cfg.torch_dtype) == "bfloat16")


def head_tables(cfg: "PorosConfig", model_config: Optional[dict]) -> tuple:
    """The (table_bf16, bf16_values) pairs the head may run with, as the run loads its table:
    in its torch_dtype (the load casts to it, streamed_load), kept in bf16 when that is
    bfloat16; its values bf16 ones then, or from an fp32 load of a checkpoint config.json says
    is bf16 (unsaid: either)."""
    load = str(getattr(cfg, "torch_dtype", None) or "bfloat16")
    if load == "bfloat16":
        return ((True, True),)
    declared = str(_text(model_config or {}).get("dtype") or (model_config or {}).get(
        "torch_dtype") or (model_config or {}).get("dtype") or "")
    if load == "float32" and declared == "bfloat16":
        return ((False, True),)
    # the declaration does not settle it (a float16 or float32 checkpoint may hold bf16 values:
    # the run's own equality check, DeviceHead.values_bf16, decides): both
    return ((False, True), (False, False))


def _head_holds(cfg: "PorosConfig", model_config: dict, sizes, head: str, ran, req,
                path: str, tokens: int) -> int:
    """What ``head`` holds at once on the run's path (poros.core.compute.head_holds, or the run
    head's own RunHead.holds): its table offloaded or resident (the request's), uploaded for a
    block-major update, its logits soft-capped (config.json), its table's dtype as the run loads
    it (head_tables; where that is not known, the larger)."""
    from poros.core.compute import head_holds

    kw = dict(vocab=sizes.vocab, hidden=sizes.h, tokens=tokens, capped=bool(sizes.softcap),
              offloaded=bool(req.offload), uploaded=bool(req.offload) and path != "sequential")
    tables = head_tables(cfg, model_config)
    if ran is not None:
        return max(ran.holds(table_bf16=t, bf16_values=b, block_major=path != "sequential",
                             **kw).total for t, b in tables)
    loss = softcap_loss(cfg, model_config) == "chunked"
    return max(head_holds(head, table_bf16=t, bf16_values=b, loss_chunked=loss, **kw).total
               for t, b in tables)


#: The method of an estimate for a run shape
#: the calibration runs did not train (they took the classic loop's chunked head, one row a pass).
UNMEASURED_SHAPE = ("estimate: no calibration run covered {shape}, so those bytes were added to "
                    "the calibrated base rather than directly calibrated ({how})")


def _head_of(cfg: "PorosConfig") -> str:
    """The LM head the loop ``cfg``'s caller says it runs takes (PorosConfig._head): "chunked"
    (the classic loop's fused head), "run" (poros.Run's, which poros.core.compute.head_choice
    decides: _effective_head), or "full". Where no caller said: a recipe set on the config trains
    through poros.Run ("run"); else the engine's own loop (PorosTrainer.train), "chunked"."""
    told = getattr(cfg, "_head", None)
    if told:
        return told
    return "run" if getattr(cfg, "recipe", None) not in (None, "auto", "classic") else "chunked"


#: How far a plan's card total (GiB, as nvidia-smi or a card's spec gives it, rounded) may be
#: from the card's exact bytes the run reads: a decision that flips within it takes the side
#: that holds more (the full logits).
_TOTAL_ROUNDING_GIB = 0.005


def _softcap_of(model_config: Optional[dict]) -> bool:
    """Whether config.json soft-caps the LM head's logits (final_logit_softcapping, in the text
    config or at the top), read directly: no other dimension needed."""
    from poros.core.compute import json_logit_softcap

    return bool(model_config) and json_logit_softcap(model_config) is not None


#: The output module's path in the model PEFT wraps, for a transformers class (no auto_map): a
#: causal LM's head is ``lm_head`` (GPT-NeoX's ``embed_out``), and so is a conditional-generation
#: class's in the transformers this release takes (5.20 to 5.22: its head moved to the top in
#: 4.52). A model's own code names its own.
_OUTPUT_BY_TYPE = {"gpt_neox": "embed_out"}
_TRANSFORMERS_HEADS = ("ForCausalLM", "ForConditionalGeneration")


def output_module(model_config: Optional[dict]) -> Optional[str]:
    """The path of the LM head in the model the run's adapter wraps, from config.json's
    architectures: ``lm_head`` for a transformers causal-LM or conditional-generation class
    (``embed_out`` for GPT-NeoX); None where it is not known here (no architectures, another
    kind of class, or the model's own code: its get_output_embeddings may be any module)."""
    if not model_config or model_config.get("auto_map"):
        return None
    archs = model_config.get("architectures") or []
    if not archs or not all(str(a).endswith(_TRANSFORMERS_HEADS) for a in archs):
        return None
    return _OUTPUT_BY_TYPE.get(str(model_config.get("model_type") or ""), "lm_head")


def head_targets(targets, model_config: Optional[dict] = None) -> bool:
    """Whether LoRA ``targets`` take the LM head, by PEFT's own rule on the head's path
    (output_module): a string is a regular expression the whole path must match; a list names
    modules by their path or its dotted tail. Where the path is not known here, any target
    given may name it (a model's own code may call its head anything): the plan then takes the
    full logits, which hold more."""
    import re

    path = output_module(model_config) if model_config is not None else "lm_head"
    if not targets or targets == "all-linear":
        return False  # unset is all-linear (the loader's), and PEFT's all-linear skips the head
    if path is None:
        return True  # its path not known: any target may be it, the side that holds more
    if isinstance(targets, str):
        try:
            return re.fullmatch(targets, path) is not None
        except re.error:
            return False
    return any(str(t) == path or path.endswith("." + str(t)) for t in targets)


def run_head_inputs(cfg: "PorosConfig", model_config: Optional[dict],
                    gpu: Optional[PlanGpu], total_bytes: Optional[int] = None):
    """poros.core.compute.RunHeadInputs as the plan can know them for ``gpu``: what the run reads
    from its loaded model (poros.train.compute.RunCompute.head_inputs), read here from config.json
    and the config: a dense CUDA run; a chunked soft-capped loss; a head linear without a bias
    (config.json names no head bias); frozen (freeze_lm_head, and no LoRA target taking it by
    PEFT's rule); its table computing in fp32 (NF4's k-bit preparation casts it, or an fp32
    model); the vocabulary; the card's total; the rows a pass (pass_rows: a Python first slice
    larger than the config can only raise them, which moves the run to the chunked head, holding
    less: the plan's are the side that holds more). A resume's checkpoint head reaches the plan
    as chunked_head (poros.preflight.resume.adopt_recorded)."""
    from poros.core.compute import RunHeadInputs, pass_rows
    from poros.preflight.fit import graphed_model

    s = _sizes(model_config)
    text = _text(model_config) if model_config else {}
    return RunHeadInputs(
        dense_cuda=bool(s is not None and not s.experts_nf4 and s.visits <= s.layers
                        and gpu is not None and not gpu.unified and gpu.total_gib),
        loss_chunked=softcap_loss(cfg, model_config) == "chunked",
        linear_no_bias=not bool((text or {}).get("lm_head_bias")
                                or (text or {}).get("head_bias")),
        frozen=bool(cfg.freeze_lm_head) and not head_targets(cfg.lora_target_modules,
                                                             model_config or {}),
        table_fp32=cfg.quantization == "nf4" or cfg.torch_dtype == "float32",
        vocab=int(s.vocab) if s is not None else 0,
        total_bytes=total_bytes if total_bytes is not None else (
            int(gpu.total_gib * 2**30) if gpu is not None and gpu.total_gib else None),
        rows=pass_rows(cfg),
        # a resume's head as its checkpoint ran it, where chunked_head leaves it to the record
        pinned=(getattr(cfg, "_resumed_head", None)
                if getattr(cfg, "chunked_head", None) is None else None),
        graphed=graphed_model(model_config))


def run_head_of(cfg: "PorosConfig", model_config: Optional[dict], gpu: Optional[PlanGpu]):
    """poros.Run's head on ``gpu`` (poros.core.compute.run_head_decision, the run's own decision
    from run_head_inputs). Where ``gpu``'s total is a rounded figure and the decision flips
    within that rounding of the exact bytes the run reads, the side that holds more: the full
    logits."""
    from poros.core.compute import run_head_decision

    def decided(total: Optional[int]):
        return run_head_decision(cfg, run_head_inputs(cfg, model_config, gpu, total))

    if gpu is None or not gpu.total_gib:
        return decided(None)
    low, high = (decided(int((gpu.total_gib + d) * 2**30))
                 for d in (-_TOTAL_ROUNDING_GIB, _TOTAL_ROUNDING_GIB))
    if low.kernel != high.kernel:  # on the line, within the card total's rounding
        return low if low.kernel == "full" else high
    return decided(int(gpu.total_gib * 2**30))


def run_head(cfg: "PorosConfig", model_config: Optional[dict],
             gpu: Optional[PlanGpu]) -> str:
    """The head poros.Run takes for ``cfg`` on ``gpu`` (run_head_of): "chunked" or "full"."""
    return run_head_of(cfg, model_config, gpu).kernel


def _effective_head(cfg: "PorosConfig", model_config: Optional[dict], gpu: Optional[PlanGpu],
                    r=None) -> str:
    """The head ``cfg``'s run computes, for its estimate: "chunked" (the classic loop's fused
    head on the fused compute of a dense model whose logits are not soft-capped, or a chunked
    soft-capped loss), "run-chunked" (poros.Run's chunked head, run_head), else "full"."""
    told = _head_of(cfg)
    if told == "run":
        return "run-chunked" if run_head(cfg, model_config, gpu) == "chunked" else "full"
    if told == "chunked":
        from poros.core.compute import classic_head

        loss = softcap_loss(cfg, model_config) == "chunked"
        if loss and (r is None or r.entry != "dense"):
            return "chunked"  # a looped decoder's chunked loss (its own head)
        fused = r.fused_compute if r is not None else True
        dense = r.entry == "dense" if r is not None else True
        # the trainer's rule (DeviceHead.fused_dense_applies): the head a plain linear without
        # a bias (no adapter on it, by PEFT's rule: run_head_inputs reads both as the run does;
        # an NF4 run's table computes in fp32)
        heads = run_head_inputs(cfg, model_config, gpu)
        return classic_head(fused=dense and fused, capped=_softcap_of(model_config),
                            loss_chunked=loss, plain=heads.linear_no_bias and heads.frozen)
    return "full"


def _head_key(cfg: "PorosConfig", model_config: Optional[dict], gpu: Optional[PlanGpu],
              r=None) -> str:
    """The head a receipt of ``cfg``'s run keys (receipts._key_value's "head"): a chunked
    soft-capped loss is keyed by the loss alone (Request.loss), its head "full", as every legacy
    soft-capped or looped receipt reads; else _effective_head."""
    if softcap_loss(cfg, model_config) == "chunked":
        return "full"
    return _effective_head(cfg, model_config, gpu, r)


def _told(cfg: "PorosConfig") -> bool:
    """Whether ``cfg``'s caller told the plan the loop it runs (tell_loop, tell_head, or a
    recipe set): only then does a receipt's head and rows a pass key the match."""
    return (getattr(cfg, "_head", None) is not None or getattr(cfg, "_loop", None) is not None
            or getattr(cfg, "recipe", None) not in (None, "auto", "classic"))


def _run_shape(cfg: "PorosConfig", model_config: Optional[dict] = None,
               gpu: Optional[PlanGpu] = None, r=None) -> tuple[str, bool]:
    """(the head ``cfg``'s run computes (_effective_head), a pair a pass) as its caller said."""
    from poros.core.compute import pass_rows

    return (_effective_head(cfg, model_config, gpu, r),
            pass_rows(cfg) > cfg.per_device_batch_size)


def _receipt_shape(cell_id: Optional[str]) -> tuple[str, bool]:
    """(the head's shape, a pair a pass) of the run cell ``cell_id`` measured: a recipe's
    certification run (its id "recipe-<key>-...") trained through poros.Run, every position's
    logits at once, a pair recipe two rows a pass; every other receipt the classic loop's head."""
    from poros.recipes import PAIRS
    from poros.recipes.presets import DEFINED

    if not cell_id or not cell_id.startswith("recipe-"):
        return "chunked", False
    keys = [r for r in DEFINED if cell_id.startswith(f"recipe-{r.key}-")]
    r = max(keys, key=lambda r: len(r.key), default=None)
    return "full", r is not None and r.loop in PAIRS


def over_card(p: PlanOutput) -> bool:
    """Whether ``p`` puts the run past the GPU's free memory: a measured peak or a run no
    larger's (``fits`` false, which refuses), or an estimate, an upper bound, past it (``fits``
    null: it may not fit, which warns)."""
    if p.fits is not None or p.gpu is None:
        return p.fits is False
    free = p.gpu.free_gib if p.gpu.free_gib is not None else p.gpu.total_gib
    return any(f.value is not None and f.value > free
               for f in (p.peak_vram_allocated, p.peak_vram_reserved))


def _holds_less(a: PlanOutput, b: PlanOutput) -> bool:
    """Whether plan ``a`` puts less on the GPU than ``b``: its reserved peak lower (its allocated
    peak where a reserved one is unknown), both figures known."""
    for name in ("peak_vram_reserved", "peak_vram_allocated"):
        x, y = getattr(a, name).value, getattr(b, name).value
        if x is not None and y is not None:
            return x < y
    return False


@dataclasses.dataclass(frozen=True)
class _Hold:
    """What a dense NF4 run's resident blocks hold on the GPU (GiB), and the floor of its VRAM:
    the resident layers' NF4 weights, the embedding table and LM head in fp32 where they are on
    the GPU (k-bit preparation's cast), and with every projection adapted the adapters' fp32
    weights, gradients and Adam's two moments. Each term is bytes the run holds for its whole
    training; activations, the streamed blocks and the logits come on top."""

    layers: int
    block: int
    per_block: float  # GiB a resident block's layers hold
    weights: float
    tables: float
    lora: float

    @property
    def floor(self) -> float:
        return self.weights + self.tables + self.lora

    def said(self, free: float, is_free: bool) -> str:
        fits = max(0, int((free - self.tables - self.lora) // self.per_block))
        return (f"at least {self.floor:.2f} GiB > {free} GiB {'free' if is_free else 'total'}: "
                f"{self.layers} resident layers hold {self.weights:.2f} GiB in NF4, the "
                f"embedding table and LM head {self.tables:.2f} GiB, the adapters' training state "
                f"{self.lora:.2f} GiB; resident_blocks={fits} or fewer leaves room"
                + ("" if not self.tables else ", or offload_embeddings_and_head=true"))


def _resident_hold(cfg: "PorosConfig", entry: Optional[str], s) -> Optional[_Hold]:
    """``_Hold`` for a dense run with resident_blocks set, else None."""
    blocks = getattr(cfg, "resident_blocks", 0) or 0
    if not blocks or entry != "dense" or s is None or s.experts_nf4:
        return None
    block = cfg.block_size or 4
    layers = min(blocks * block, s.layers)
    layer = (s.layer_bf16 // 2) * 33 / 64 / 2**30
    tables = 0.0 if cfg.offload_embeddings_and_head else s.tables / 2**30
    lora = cfg.lora_rank * s.per_rank * 16 / 2**30 if cfg.lora_target_modules is None else 0.0
    return _Hold(layers=layers, block=block, per_block=block * layer, weights=layers * layer,
                 tables=tables, lora=lora)


#: Bytes a MoE run's layer-adapter weight holds on the device: fp32 weight, gradient and AdamW's
#: two moments (16), the bf16 copy each adapter computes with (2), and its sibling group's
#: stacked A and block-diagonal B, measured at up to 0.31x the 16 on Qwen4-35B-A3B (3, rounded up).
LAYER_ADAPTER_BYTES = 21


def _layer_adapter_gib(cfg: "PorosConfig", model_config: Optional[dict]) -> Optional[float]:
    """GiB a MoE run's adapters beside its experts add to its peak (``lora_target_modules``,
    ``poros.moe.adapters``), from config.json: ``LAYER_ADAPTER_BYTES`` a weight
    (``plan.estimate.layer_lora_per_rank``), and each adapted
    linear's input one micro-batch keeps for the widest layer's backward (``layer_lora_inputs``),
    4 bytes an element: a bound (the adapters keep it in the run's dtype, once for siblings on
    one input; on Qwen4-35B-A3B at 1,024 tokens the bound is 0.99 GiB, the measured rise 0.95).
    0 for the experts alone; None where config.json does not say."""
    from poros.plan.estimate import layer_lora_inputs, layer_lora_per_rank

    weights = layer_lora_per_rank(model_config, cfg.lora_target_modules)
    inputs = layer_lora_inputs(model_config, cfg.lora_target_modules)
    if weights is None or inputs is None:
        return None
    tokens = cfg.per_device_batch_size * cfg.max_seq_length
    return (LAYER_ADAPTER_BYTES * cfg.lora_rank * weights + 4 * tokens * inputs) / 2**30


def _with_its_adapters(f: Figure, cfg: "PorosConfig") -> bool:
    """Whether ``f`` was measured on a run that trained the adapters this MoE run trains beside
    its experts: a receipt keyed ``targets: default`` (its run left lora_target_modules unset,
    as this one does). Such a figure holds them already; every other MoE receipt trained the
    experts alone (_with_layer_adapters)."""
    if f.source != "measured" or f.receipt is None or cfg.lora_target_modules is not None:
        return False
    return any(c["key"].get("targets") == "default"
               and any(v.get("receipt") == f.receipt for v in c["fields"].values())
               for c in _cells.CELLS)


def _state_moved(f: Figure, gib: float) -> Figure:
    """``f`` (GiB) with a MoE run's expert optimizer state moved in (``gib`` > 0, host RAM) or out
    (< 0, the GPU): an estimate, unless ``f`` was measured with the state where this run keeps it
    (a receipt keyed ``state: host`` matched it; host RAM receipts carry none such)."""
    if f.value is None or (f.source == "measured" and gib < 0):
        return f
    how = (f"{'+' if gib > 0 else '-'} {abs(gib):.2f} GiB of the expert adapters' optimizer state, "
           "kept in host RAM because on the GPU it would take the run past its memory")
    return f.model_copy(update={"value": round(max(f.value + gib, 0.0), 3), "source": "estimated",
                                "method": f"{f.method}; {how}" if f.method else how})


def _with_layer_adapters(f: Figure, gib: Optional[float]) -> Figure:
    """``f`` (a peak in GiB) plus a MoE run's adapters beside its experts: an estimate, as every
    MoE receipt trained the experts alone (unknown where config.json does not size them)."""
    if f.value is None:
        return f
    if gib is None:
        return _unknown("GiB", "config.json does not size the adapters beside the experts "
                        "(lora_target_modules), and every receipt trained the experts alone")
    how = (f"+ {gib:.2f} GiB for the adapters beside the experts (lora_target_modules; "
           "every receipt trained the experts alone)")
    return f.model_copy(update={"value": round(f.value + gib, 3), "source": "estimated",
                                "method": f"{f.method}; {how}" if f.method else how})


def _experts_alone(f: Figure, layer_adapters: Optional[float]) -> Figure:
    """``f`` measured with the experts alone, for a MoE run with adapters beside them: an
    estimate."""
    if layer_adapters == 0 or f.source != "measured":
        return f
    how = "measured with the experts alone; this run also adapts other layers"
    return f.model_copy(update={"source": "estimated",
                                "method": f"{f.method}; {how}" if f.method else how})


def _with_resident(f: Figure, hold: _Hold) -> Figure:
    """``f`` (a peak in GiB) plus the resident layers' weights: an estimate, as no receipt ran
    resident blocks."""
    if f.value is None:
        return f
    how = f"+ {hold.weights:.2f} GiB of {hold.layers} resident layers in NF4"
    return f.model_copy(update={"value": round(f.value + hold.weights, 3), "source": "estimated",
                                "method": f"{f.method}; {how}" if f.method else how})
