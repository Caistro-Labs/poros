"""Will this run fit: the path and the tables adapted before anything is refused, then the
refusals, from the run's plan (``poros.plan.make.make_plan``). One rule for ``poros train``'s gate,
``PorosTrainer.from_pretrained`` (dense and MoE) and ``poros.Run``:

1. ``decide_path_to_fit``: a ``path`` left to be decided whose plan is short of host RAM, or of
   the GPU, takes the path that fits (``path_that_fits_host``, ``path_that_fits_gpu``). Every path
   trains the same update, bit for bit, so adapting changes no value.
2. ``decide_offload_for_run``: ``offload_embeddings_and_head`` left unset, on a dense model on a
   CUDA GPU, as the plan decided it.
3. ``estimate_warning``: an estimate, an upper bound, still past the card warns (with the
   ``block_size`` the plan puts within it); an estimate never refuses.
4. ``vram_error``: a plan that says the run cannot fit the GPU refuses (``PorosVramError``, exit
   3, ``E_OOM_PREDICTED``), with what would fit (``what_would_fit``).
5. ``host_ram_error``: a peak host RAM past what is available refuses (``PorosHostRamError``);
   for a run on the RAM store whose SSD store would fit (a MoE model's experts, or a dense
   model's layers on CUDA), the remedy names that first
   (``ssd_alternative``). On a Mac (one pool, ``poros.preflight.mac``) the plan's verdict holds
   the whole pool: no host-RAM refusal, and memory other apps hold now warns
   (``mac.memory_warning``); a refusal names the length that would fit (``mac.would_fit``).

``check`` takes the five in that order and returns them (``Fit``); ``refuse`` raises what a run
refuses on its flags; ``gate`` is both, for the trainer. ``poros train``'s gate renders the same
``Fit`` (``poros.cli.commands.train._plan_gate``).

Torch-free.
"""

from __future__ import annotations  # noqa: I001

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

from poros.core.card import card_refusal
from poros.core.errors import PorosHostRamError, PorosVramError
from poros.core.schemas import PlanGpu, PlanOutput
from poros.plan.make import (
    GLIMMER_RECEIPT,
    HOST_NEED,
    gpu_unmeasured,
    unmeasured_head,
    _holds_less,
    headroom_gib,
    headroom_measured,
    host_tight,
    leaves_headroom,
    placement_note,
    make_plan,
    over_card,
    INPUTS_PAST_HOST,
    released,
    rows_reach,
)
from poros.preflight import mac
from poros.preflight.arch import support_of

if TYPE_CHECKING:
    from poros.core.config import PorosConfig

Planner = Callable[["PorosConfig"], PlanOutput]

logger = logging.getLogger(__name__)


def _within_card(q: PlanOutput) -> bool:
    """Evidence a path fits the card: a measured verdict, or an estimate within it. A path with no
    figure at all is not (a run moved there could stop at its first step)."""
    return q.fits is True or (q.fits is None and q.peak_vram_allocated.value is not None
                              and not over_card(q))


#: What the sequential loop costs a Muse Glimmer run moved to it (docs/validation/int/4090/glimmer).
GLIMMER_SEQUENTIAL = ("Not enough host RAM for the default path, by an estimate from your rows, so "
                      "this run uses sequential. The result is the same; a step takes up to 2.7 "
                      "times as long on short rows, 1.8 times on 2,048-token rows.")


def path_that_fits_host(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                        ) -> Optional[tuple[str, str]]:
    """Where a run leaves ``path`` to be decided and the path it would take does not fit host RAM,
    the one of ``fast`` and ``sequential`` that does (fitting the GPU too), with the reason, else
    None. ``plan`` plans a config as the caller does (make_plan with its model and machine)."""
    if cfg.path is not None and not cfg.path_decided:
        return None
    first = plan(cfg)
    if _unified(first):  # a Mac trains sequentially, as it is set or left: no path to move
        return None
    if first.host_fits is not False or first.path in (None, "sequential"):
        return None
    for alt in ("fast", "sequential"):
        p = plan(cfg.model_copy(update={"path": alt}))
        if p.host_fits is not False and _within_card(p):
            return alt, (GLIMMER_SEQUENTIAL if p.peak_vram_allocated.receipt == GLIMMER_RECEIPT
                         else f"the check turned down {first.path}: its block inputs are past the "
                              "host RAM available")
    return None


def path_that_fits_gpu(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                       ) -> Optional[tuple[str, str]]:
    """Where a run leaves ``path`` to be decided and the plan says the path it would take does not
    fit the GPU (``fits`` false: a measured peak or a run no larger's), or is past it by an
    estimate (an upper bound: it may not fit, and the run could stop at its first step), the
    path that does, with the reason, else None: one the plan says fits, else one whose estimate
    is within the card. Each path's plan has already placed the tables (make_plan: in host RAM
    first, where that fits). Every path trains the same update, bit for bit, so adapting changes
    no value. Never a block-major path for a run the plan put on the sequential loop for a
    reason."""
    if cfg.path is not None and not cfg.path_decided:
        return None
    # The cheapest move first: the tables in host RAM cost about a second an update, another
    # path far more. As asked, with the tables where they are (on the GPU where left unset); else
    # another path that a measured run (its own, or one no smaller's) says fits this card at
    # these settings with the tables on the GPU (a measured run is the authority for its own
    # cell); else the asked path with the tables in
    # host RAM; else another path with the tables where they were; else another path with them
    # in host RAM, then the sequential loop's saved inputs there.
    if cfg.offload_embeddings_and_head is None:
        on = cfg.model_copy(update={"offload_embeddings_and_head": False})
        first_on = plan(on)
        if first_on.path is None or _unified(first_on):
            return None
        roomy = _with_headroom(cfg, on, first_on, plan)
        if roomy is not False:
            return roomy
        if not _past(first_on):
            return None
        if not (first_on.path == "sequential" and first_on.path_reason):
            for alt in ("efficient", "sequential", "fast"):
                if alt == first_on.path:
                    continue
                q = plan(on.model_copy(update={"path": alt}))
                if q.fits is True and q.host_fits is not False:
                    return alt, (f"the check turned down {first_on.path}: "
                                 + ("it is past this GPU's memory" if first_on.fits is False
                                    else "an estimate puts it past this GPU's memory"))
        if not _past(plan(cfg)):  # the asked path, its tables in host RAM
            return None
        found = _path_that_fits(on, plan, first_on, with_inputs=False)
        if found is not None:
            return found
    else:  # the tables as you set them: the same order with the headroom first
        first = plan(cfg)
        if first.path is not None:
            roomy = _with_headroom(cfg, cfg, first, plan)
            if roomy is not False:
                return roomy
    return _path_that_fits(cfg, plan, plan(cfg), with_inputs=True)


def _with_headroom(cfg: "PorosConfig", on: "PorosConfig", first_on: PlanOutput,
                   plan: Callable[["PorosConfig"], PlanOutput]) -> "Optional[tuple] | bool":
    """The same order, each placement taken only where it leaves the headroom (leaves_headroom):
    as asked; else the asked path with the tables in host RAM (make_plan moves them where that
    restores the headroom); else another path with the tables on the GPU, then in host RAM.
    None: keep the path; (path, why): take it; False: no placement leaves the headroom (the
    order then runs without it)."""
    if leaves_headroom(first_on):
        return None
    if first_on.path == "sequential" and first_on.path_reason:
        return False
    for alt in ("efficient", "sequential", "fast"):  # a measured run's own placement first
        if alt == first_on.path or not _past(first_on):
            continue
        q = plan(on.model_copy(update={"path": alt}))
        if q.fits is True and q.host_fits is not False:
            return alt, (f"the check turned down {first_on.path}: "
                         + ("it is past this GPU's memory" if first_on.fits is False
                            else "an estimate puts it past this GPU's memory"))
    if leaves_headroom(plan(cfg)):
        return None
    for base in (on, cfg):
        for alt in ("efficient", "sequential", "fast"):
            if alt == first_on.path:
                continue
            q = plan(base.model_copy(update={"path": alt}))
            if leaves_headroom(q) and q.host_fits is not False:
                return alt, (f"the check turned down {first_on.path}: "
                             + ("it is past this GPU's memory" if _past(first_on)
                                else HEADROOM_SAID.format(gib=headroom_gib(first_on.gpu))))
    held = _inputs_to_host(cfg)  # last before block_size: the saved inputs in host RAM
    if held is not None:
        q = plan(held)
        if leaves_headroom(q) and not _host_short(q):
            if first_on.path == "sequential":
                return None  # the path stays; decide_inputs_to_fit moves the inputs
            return "sequential", (f"the check turned down {first_on.path}: "
                                  + ("it is past this GPU's memory" if _past(first_on)
                                     else HEADROOM_SAID.format(gib=headroom_gib(first_on.gpu))))
    return False


#: Why the check moved a run that fits but
#: leaves the GPU less than its headroom.
HEADROOM_SAID = "estimated free GPU memory is under {gib:.1f} GiB"


def _host_short(p: PlanOutput) -> bool:
    """Whether ``p`` is past the host RAM available: refused for it, or an estimate past it (the
    saved inputs in host RAM: it warns, and the check places nothing there)."""
    free = getattr(p, "host_ram_free_gib", None)
    need = getattr(getattr(p, "peak_host_ram", None), "value", None)
    return p.host_fits is False or (free is not None and need is not None and need > free)


def _past(p: PlanOutput) -> bool:
    return p.fits is False or (p.fits is None and over_card(p))


def _path_that_fits(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput],
                    first: PlanOutput, *, with_inputs: bool) -> Optional[tuple[str, str]]:
    """path_that_fits_gpu for ``cfg``'s placement of the tables (``first``: its plan);
    ``with_inputs``: the sequential loop with its saved inputs in host RAM is a last path."""
    short = first.fits is False
    if not _past(first) or first.path is None or _unified(first):
        return None
    alts = [a for a in ("efficient", "sequential", "fast") if a != first.path]
    if first.path == "sequential" and first.path_reason:
        return None  # block-major cannot train this run's update
    plans = [(a, plan(cfg.model_copy(update={"path": a}))) for a in alts]
    held = _inputs_to_host(cfg) if with_inputs else None
    if held is not None:  # last: the sequential loop with its saved inputs in host RAM
        held_plan = plan(held)
        if not _host_short(held_plan):  # the inputs past the host RAM: never placed there
            plans.append(("sequential", held_plan))
    # another path's evidence that it fits first, then one an estimate keeps within the card
    wants = [lambda q: q.fits is True, _within_card]
    for want in wants:
        for alt, p in plans:
            if want(p) and p.host_fits is not False:
                return alt, (f"the check turned down {first.path}: "
                             + ("it is past this GPU's memory" if short
                                else "an estimate puts it past this GPU's memory"))
    calibrated_past = (first.fits is None and headroom_measured(first)  # warned, not refused
                       and rows_reach(cfg))
    if calibrated_past:
        # a calibrated estimate past the card, no measured run's verdict: the leanest path an
        # estimate puts it on, which then warns, rather than a heavier placement
        open_ = [(alt, p) for alt, p in plans if p.fits is None and not _host_short(p)
                 and p.peak_vram_allocated.value is not None]
        if calibrated_past and first.peak_vram_allocated.value is not None:
            open_.append((None, first))
        if open_:
            alt, _ = min(open_, key=lambda ap: ap[1].peak_vram_allocated.value)
            if alt is not None:
                return alt, f"the check turned down {first.path}: it is past this GPU's memory"
    return None


#: Why the check kept the sequential loop's
#: saved block inputs in host RAM.
INPUTS_REASON = ("keeping the sequential loop's saved block inputs on the GPU would exceed GPU "
                 "memory, so they are kept in host RAM")
#: The same where the run fits with them on the GPU but leaves less than the
#: headroom (leaves_headroom), which moved them.
INPUTS_HEADROOM_REASON = ("keeping the sequential loop's saved block inputs on the GPU would leave "
                          "under {gib:.1f} GiB of GPU memory free, so they are kept in host RAM")


def _inputs_to_host(cfg: "PorosConfig") -> Optional["PorosConfig"]:
    """``cfg`` on the sequential loop with its saved block inputs in host RAM, where it left
    ``offload_suffix_inputs_to_cpu`` unset; else None."""
    if "offload_suffix_inputs_to_cpu" in cfg.model_fields_set:
        return None
    return cfg.model_copy(update={"path": "sequential", "offload_suffix_inputs_to_cpu": True})


def decide_inputs_to_fit(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                         ) -> Optional[str]:
    """A run on the sequential loop (set, decided, or resolved by the plan from a path left
    unset) that left ``offload_suffix_inputs_to_cpu`` unset, past the GPU
    with its saved block inputs there and not with them in host RAM: turned on, with its reason
    (``inputs_reason``), returned; else None. The same values: the inputs are copied exactly."""
    if cfg.path not in (None, "sequential"):
        return None
    held = _inputs_to_host(cfg)
    if held is None:
        return None
    first = plan(cfg)
    if _unified(first):  # a Mac refuses offload_suffix_inputs_to_cpu and inputs_reason set
        return None
    if first.path != "sequential":  # a path left unset counts as the loop the plan resolves
        return None
    short = headroom_measured(first) and not leaves_headroom(first)  # within, short of headroom
    if first.entry != "dense" or not (first.fits is False or over_card(first) or short):
        return None
    p = plan(held)
    if short and not _past(first) and not leaves_headroom(p):
        return None  # it holds as it is: the inputs move only to restore the headroom
    lower = (p.peak_vram_allocated.value is not None
             and first.peak_vram_allocated.value is not None
             and p.peak_vram_allocated.value < first.peak_vram_allocated.value)
    # within the card in host RAM; or, where the run is past it either way (it warns), the leaner
    # -- never in place of a measured run's refusal, which only a figure within the card lifts
    measured_no = first.fits is False
    if _host_short(p):  # the parked inputs past the host RAM available: they stay
        return None
    if p.fits is True or (p.fits is None and (not over_card(p)
                                              or (lower and not measured_no))):
        why = (INPUTS_HEADROOM_REASON.format(gib=headroom_gib(first.gpu))
               if short and not _past(first) else INPUTS_REASON) + _at_cap(cfg)
        cfg.decide_inputs(why)
        return why
    return None


def block_size_advice(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                      ) -> Optional[str]:
    """For a dense run whose plan is past the card by an estimate: the largest ``block_size``
    below the run's that the plan puts within the card, else the smallest one's plan where it
    holds less; None where no smaller block helps. Advice for a ``block_size`` you set, which the
    check keeps (one left unset it lowers itself, as a last step: lower_block)."""
    first = plan(cfg)
    if first.entry != "dense" or not over_card(first):
        return None
    least = None
    for b in range((cfg.block_size or 4) - 1, 0, -1):
        q = plan(cfg.model_copy(update={"block_size": b}))
        if q.fits is True or (q.fits is None and not over_card(q)):
            return f"block_size: {b} draws no such warning"
        least = (b, q)
    if least is not None and _holds_less(least[1], first):
        return f"block_size: {least[0]} holds less"
    return None


def estimate_warning(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                     ) -> Optional[str]:
    """After a run's path and tables were chosen to fit (decide_path_to_fit,
    decide_offload_for_run): where its estimate, an upper bound, is still past the card, what to
    warn, with the ``block_size`` advice (block_size_advice); else None. An estimate never
    refuses."""
    return _estimate(cfg, plan)[0]


#: b7df188e1's words after its estimate warning where it had block_size advice.
RELEASE_ADVICE = " {advice}; block_size is never changed for you"
#: The words of an estimate still past the card (estimate_warning).
ESTIMATE_PAST = ("{model}: an estimate puts it past this GPU's memory; the run may run out of GPU "
                 "memory at its first step")


def _estimate(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
              ) -> tuple[Optional[str], Optional[str]]:
    """(estimate_warning's words, the block_size advice in them) for ``cfg``."""
    p = plan(cfg)
    if p.fits is not None or not over_card(p):
        return None, None
    try:  # advice only: never the reason a warning fails
        advice = block_size_advice(cfg, plan)
    except Exception:
        advice = None
    said = ESTIMATE_PAST.format(model=cfg.model_name_or_path)
    if advice:
        said += ". " + block_words(cfg, advice)
    return said, advice


def block_words(cfg: "PorosConfig", advice: str) -> str:
    """A warning's block_size advice, as the check keeps the block_size: one you set
    (BLOCK_SIZE_YOURS), or one left unset at a cap the rows are not known to reach on a
    block-major path (BLOCK_SIZE_AT_CAP)."""
    unset = cfg.block_size is None and not rows_reach(cfg)
    return (BLOCK_SIZE_AT_CAP if unset else BLOCK_SIZE_YOURS).format(advice=advice)


SHORTEST_SEQ = 128  # the shortest max_seq_length the plan reads: what_would_fit halves down to it
#: The longest length the check does not refuse
#: here, at the run's other settings, adapted as a run left to decide would be.
LONGEST_LENGTH = "max_seq_length: {length} (the longest length this check accepts)"
#: Block_size 1 is the remedy at this length, and what it would hold.
BLOCK_ONE_HOLDS = "block_size: 1 (estimated peak at most {gib} GiB)"


def what_would_fit(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]) -> str:
    """For a run nothing fits (every path past the GPU): the settings, and the GPU, that would --
    the first of a shorter ``max_seq_length`` (halved down to 128) and, dense, ``block_size`` 1
    that the plan says fits, and, where a measured run puts a floor under some path at these
    settings, a GPU with more free memory (said with the memory this card has now, never the
    plan's figure)."""
    first = plan(cfg)
    tables = ([{"offload_embeddings_and_head": True}]
              if first.entry == "dense" and cfg.offload_embeddings_and_head is None else [{}])
    need = []  # (what the run needs at least, GiB allocated, the settings): a peak or a floor
    for a in ("efficient", "sequential", "fast"):
        for tb in [{}] + [x for x in tables if x]:
            upd = {"path": a, **tb}
            q = plan(cfg.model_copy(update=upd))
            low = (q.bound.peak_gib if q.bound is not None and q.bound.fits is False
                   else q.peak_vram_allocated.value
                   if q.peak_vram_allocated.source == "measured" else None)
            if low is not None:
                need.append((low, ", ".join(f"{k}: {v}" for k, v in upd.items())))
    said = []

    def adapted(upd: dict) -> Optional[PlanOutput]:
        """``cfg`` with ``upd``, as a run left to decide would adapt it (the path, then the
        sequential loop's saved inputs in host RAM): the first plan within the card, else None."""
        c = cfg.model_copy(update=upd)
        tries = [c]
        if cfg.path is None or cfg.path_decided:  # a path you set stays in the advice too
            tries += [c.model_copy(update={"path": a}) for a in ("efficient", "sequential")]
            held = _inputs_to_host(c)
            if held is not None:
                tries.append(held)
        for t in tries:
            q = plan(t)
            if _host_short(q):
                continue  # past the host RAM: no advice
            if q.fits is True or (q.fits is None and q.peak_vram_allocated.value is not None
                                  and not over_card(q)):
                return q
        return None

    if first.entry == "dense" and cfg.block_size != 1:
        q = adapted({"block_size": 1})
        if q is not None:
            gib = q.peak_vram_allocated.value
            said.append(BLOCK_ONE_HOLDS.format(gib=gib) if gib is not None
                        else "block_size: 1 is not refused")
    seq = cfg.max_seq_length
    while seq > SHORTEST_SEQ:
        seq //= 2
        if adapted({"max_seq_length": seq}) is not None:
            said.append(LONGEST_LENGTH.format(length=seq))
            break
    if first.entry == "dense" and getattr(cfg, "resident_blocks", 0):
        # resident blocks hold their layers on the GPU at any length: the first thing to try
        said.insert(0, "fewer resident_blocks (0 keeps none on the GPU)")
    if need:
        free = first.gpu.free_gib if first.gpu and first.gpu.free_gib is not None else None
        # what this card has, read here: never a planned figure
        here = (f"{free} GiB is free here" if free is not None
                else f"it has {first.gpu.total_gib} GiB" if first.gpu else "")
        said.append("a GPU with more free memory than this one" + (f": {here}" if here else ""))
    return "; ".join(said)


def path_to_fit(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                ) -> Optional[tuple[str, str]]:
    """The rule for ``path`` left to be decided: where the path the run would take is short of
    host RAM, or of the GPU, the one that fits (path_that_fits_host, path_that_fits_gpu), with its
    reason; None to keep it. Pure: ``decide_path_to_fit`` sets it on the config, and the CLI's
    sheets plan with it (``poros.cli.verbs.shared.auto_path``). At a cap its rows may not reach
    (rows_reach false): the release's decision on the release's figures (released), since another
    path can be far slower, never taken for a length the run may never see."""
    if not rows_reach(cfg):
        if cfg.path is not None and not cfg.path_decided:
            return None
        rel = lambda c: plan(released(c))  # noqa: E731
        return path_that_fits_host(cfg, rel) or _path_that_fits(cfg, rel, rel(cfg),
                                                                with_inputs=False)
    return path_that_fits_host(cfg, plan) or path_that_fits_gpu(cfg, plan)


def _unified(p: PlanOutput) -> bool:
    """Whether ``p`` plans for one pool of memory (a Mac): no setting the check moves on a GPU
    (the path, the saved inputs, the tables, block_size) is one a Mac's validator takes at any
    value but its own (poros.metal.validate), so the check moves none of them there."""
    return bool(getattr(p.gpu, "unified", False))


def decide_path_to_fit(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput]
                       ) -> Optional[tuple[str, str]]:
    """``path`` left to be decided: the path ``path_to_fit`` picks, set on ``cfg`` with its
    reason, and returned."""
    fits = path_to_fit(cfg, plan)
    if fits is not None:
        cfg.decide_path(*fits)
    return fits


def vram_error(cfg: "PorosConfig", plan: Callable[["PorosConfig"], PlanOutput],
               p: Optional[PlanOutput] = None) -> Optional["PorosVramError"]:
    """The refusal for a run its plan ``p`` (``plan(cfg)``) says cannot fit the GPU (``fits``
    false), after its path and tables were chosen to fit (decide_path_to_fit,
    decide_offload_for_run), with what would fit: one message for ``poros train``'s gate and
    PorosTrainer. None where it fits, may fit, or where the card itself is refused (gpu.check
    says that first, with its own code)."""
    p = p or plan(cfg)
    if p.fits is not False or p.gpu is None or card_refusal(cfg, p.gpu):
        return None
    try:  # no path fits: what settings or GPU would
        would = mac.would_fit(cfg, plan) if p.gpu.unified else what_would_fit(cfg, plan)
    except Exception:  # advice only: never the reason a refusal fails
        would = ""
    return PorosVramError(p.model, p.gpu.name, p.fit_basis, would,
                          any_path=(cfg.path is None or cfg.path_decided) and not p.gpu.unified)


def host_ram_error(p: PlanOutput, ssd_gib: Optional[float] = None, open_paths: tuple = (),
                   shorter: Optional[str] = None) -> Optional[PorosHostRamError]:
    """The refusal for a plan whose peak host RAM exceeds what is available; ``ssd_gib``: the SSD
    store's peak where it would fit (``ssd_alternative``), named first in the remedy. ``shorter``:
    a length that needs less, in the caller's words (None: the plan's own, where it has one)."""
    if p.host_fits is not False:
        return None
    need = p.peak_host_ram
    if need.value is None and p.host_floor_gib is not None:  # no figure: what it must hold
        return PorosHostRamError(p.model, p.host_floor_gib, p.host_ram_free_gib,
                                 "the frozen layers in NF4 alone, sized from config.json: "
                                 "blockwise residency keeps the streamed base in host RAM",
                                 at_least=True, ssd_gib=ssd_gib)
    basis = need.method or (f"measured on {p.gpu.name}" if p.gpu is not None else "measured")
    said, _, length = p.host_fit_basis.partition("; ")
    return PorosHostRamError(p.model, need.value, p.host_ram_free_gib, basis, ssd_gib=ssd_gib,
                             path=p.path, open_paths=open_paths,
                             need=said if said.startswith(HOST_NEED.split("{")[0]) else "",
                             shorter=length if shorter is None else shorter)


def open_paths(cfg: "PorosConfig", plan: Planner, p: PlanOutput) -> tuple:
    """For a run that set path: efficient by hand and is short of host RAM: the other paths the
    check refuses neither for host RAM nor the GPU, else (). A path left to the run was tried
    already (path_that_fits_host); none is named for it. Advice only."""
    if cfg.path != "efficient" or cfg.path_decided or p.host_fits is not False:
        return ()
    out = []
    for alt in ("fast", "sequential"):
        try:
            q = plan(cfg.model_copy(update={"path": alt}))
        except Exception:  # advice only: never the reason a refusal fails
            continue
        if q.host_fits is not False and q.fits is not False:
            out.append(alt)
    return tuple(out)


def ssd_alternative(cfg: "PorosConfig", plan: Planner, p: PlanOutput) -> Optional[float]:
    """For a run on the RAM store whose plan is short of host RAM: the peak host RAM its plan on
    the SSD store gives (the same settings; a MoE model's experts, or a dense model's frozen layers
    on CUDA, in a ``.sss`` file, poros.sss) where that fits what is available, else None. A remedy
    only: the store is never changed for you (it writes the weights to a disk you choose)."""
    if p.entry not in ("moe", "dense") or getattr(cfg, "store", "ram") != "ram" \
            or p.host_fits is not False or (p.gpu is not None and p.gpu.unified):
        return None
    ssd = cfg.model_copy(update={"store": "ssd", "store_path": cfg.store_path or "ssd"})
    q = plan(ssd)
    if q.host_fits is False and (moved := path_that_fits_host(ssd, plan)):  # as a start would
        q = plan(ssd.model_copy(update={"path": moved[0]}))
    if q.host_fits is not False and q.peak_host_ram.value is not None:
        return q.peak_host_ram.value
    return None


def run_planner(model_type: Optional[str], *, gpu: Optional[PlanGpu],
                model_config: Optional[dict], host_free_gib: Optional[float],
                entry: Optional[str] = None,
                attention: Optional[str] = None) -> Callable[["PorosConfig"], PlanOutput]:
    """How a run plans a config of its model on its machine (make_plan, the support and entry
    support_of gives; ``entry`` where the run has already routed the model): what
    decide_path_to_fit and decide_offload_for_run read."""
    support, routed = support_of(model_type)
    entry = entry or routed

    def plan(cfg: "PorosConfig") -> PlanOutput:
        return make_plan(cfg, model_type=model_type, support=support, entry=entry, gpu=gpu,
                         model_config=model_config, host_free_gib=host_free_gib,
                         looped_attention=attention)

    plan.model_config = model_config  # type: ignore[attr-defined]  # placement_note's heads
    plan.attention = attention  # type: ignore[attr-defined]  # a looped decoder's, as given
    return plan


def decide_offload_for_run(cfg: "PorosConfig", p: PlanOutput) -> Optional[str]:
    """``offload_embeddings_and_head`` left unset, on a dense model on a CUDA GPU: as the plan
    ``p`` decided it (make_plan, decide_offload). Returns the reason it was turned on, or None."""
    if (cfg.offload_embeddings_and_head is None and p.entry == "dense" and p.gpu is not None
            and not p.gpu.unified):
        cfg.decide_offload(p.offload_reason is not None, p.offload_reason)
        return p.offload_reason
    return None


def planner_here(model_type: Optional[str], model_config: Optional[dict], *,
                 entry: Optional[str] = None, attention: Optional[str] = None) -> Planner:
    """The run's planner on this machine: this GPU (``poros.core.card.detect_gpu``) and the host
    RAM free now; ``attention`` a looped decoder's decided attention (make_plan)."""
    from poros.core.card import detect_gpu
    from poros.core.env import host_ram_free

    return run_planner(model_type, gpu=detect_gpu(), host_free_gib=host_ram_free(),
                       model_config=model_config, entry=entry, attention=attention)


@dataclass
class Fit:
    """What ``check`` decided for a run, and what it would refuse."""

    plan: Planner  # the run's planner
    p: PlanOutput  # its plan of the config as it runs, before the tables were placed
    path: Optional[tuple[str, str]]  # (path, why): a path decided to fit
    offload: Optional[str]  # why the tables were put in host RAM
    warning: Optional[str]  # an estimate past the card
    vram: Optional[PorosVramError]  # the plan says it cannot fit the GPU
    host: Optional[PorosHostRamError]  # its peak host RAM is past what is available
    advice: Optional[str] = None  # the block_size advice in an estimate's warning, as said
    inputs: Optional[str] = None  # why the sequential loop's saved inputs went to host RAM
    block: Optional[str] = None  # why block_size, left unset, was lowered (lower_block)
    note: Optional[str] = None  # a calibrated figure at a placement no run measured (quiet)
    cap: Optional[str] = None  # the one warning of a run planned at a cap (CAP_WARNING, CAP_WOULD)
    host_warning: Optional[str] = None  # an estimate of host RAM past what is free (it warns)
    floor: Optional[str] = None  # the fields kept at the release's placement (release_floor)


def check(cfg: "PorosConfig", plan: Planner, *,
          as_runs: Optional[Callable[["PorosConfig"], "PorosConfig"]] = None,
          may_lower_block: bool = True) -> Fit:
    """Adapt ``cfg`` (its path, then its tables, then the sequential loop's saved inputs; last, a
    block_size it left unset, lower_block) to fit, then say what would still be refused, in that
    order. ``as_runs``: ``cfg`` as the plan should read it (``poros train``: a recipe whose rows
    fit one micro-batch runs every step as that one). ``may_lower_block``: False once the model is
    loaded (its blocks are built: a check at train time)."""
    as_runs = as_runs or (lambda c: c)
    graphed_block(cfg, plan)  # before anything: the block the run takes left unset
    asked = cfg.model_copy(deep=True)  # as given, before any decision: what lower_block retries
    given = asked.model_copy(deep=True)  # kept as given: a cap's run, checked as if reached
    found = _check(cfg, plan, as_runs)
    if may_lower_block:
        lowered = lower_block(cfg, asked, plan, as_runs, found)
        if lowered is not None:
            found, asked = lowered, cfg.model_copy(deep=True)
    release = _release_placement(given, plan, as_runs)
    _release_verdict(given, plan, as_runs, found, release)
    release_floor(cfg, given, plan, as_runs, found, release)
    if release_figure_floor(cfg, plan, as_runs, found):
        _release_verdict(given, plan, as_runs, found, release)  # on the figure that decides
        if (found.warning is None and found.vram is None and found.p.fits is None
                and over_card(found.p)):  # the release's figure past the card: its warning
            found.warning = ESTIMATE_PAST.format(model=cfg.model_name_or_path)
    _release_warning(given, found, release, plan, as_runs)
    if may_lower_block:
        _short_of_headroom(asked, plan, as_runs, found)
    if not rows_reach(asked) and found.vram is None:
        found.cap = _cap_warning(cfg, given, plan, as_runs, found,
                                 may_lower_block=may_lower_block)
    if found.p is not None and found.p.gpu is not None and not found.p.gpu.unified:
        found.note = placement_note(as_runs(cfg), found.p, getattr(plan, "model_config", None))
    return found


#: A reason's last clause where the check
#: planned at the max_seq_length cap, not at a length the data is known to reach.
CAP_CLAUSE = ("; sized for the max_seq_length cap of {length} tokens, which dataset rows may not "
              "reach; set {keep} to keep the default placement")
#: The one warning a run planned at a cap gets where the check lowered its
#: block_size or moved its saved inputs (the measured cost goes in the release notes, not here).
CAP_WARNING = ("{model}: sized for max_seq_length {length}, which dataset rows may not reach, so "
               "Poros {moved}; set {keep} to keep the default placement")
#: What CAP_WARNING and CAP_CLAUSE say of each move, and the setting that keeps the release's.
_MOVED = {"block": ("lowered block_size", "block_size: 4"),
          "inputs": ("moved the saved block inputs to host RAM",
                     "offload_suffix_inputs_to_cpu: false")}


#: The same run where its rows reach the cap, past the card or short of its
#: headroom by the calibrated figure at the release's placement, and what the check would set.
CAP_WOULD = ("{model}: using the default path and table placement at max_seq_length {length}, "
             "which dataset rows may not reach; if rows reach that length, this placement exceeds "
             "the GPU memory left for it, so set {settings}")
# (no planned figure in the words: what the check says names only memory measured here,
# tests/test_removed_commands_named.py)
#: The settings CAP_WOULD names, in the check's order.
_CAP_SETTINGS = ("offload_embeddings_and_head", "path", "offload_suffix_inputs_to_cpu",
                 "block_size")


def _cap_warning(cfg: "PorosConfig", given: "PorosConfig", plan: Planner,
                 as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit, *,
                 may_lower_block: bool = True) -> Optional[str]:
    """The one warning of a run planned at a cap (rows_reach false): CAP_WARNING where the check
    lowered its block_size or moved its saved inputs; CAP_WOULD where its own figure at the
    release's path and tables is past the card or short of the headroom, naming what the check
    would set for rows that reach the cap (the whole check on a copy that reaches it); joined
    where both; else None."""
    said = []
    length = f"{cfg.max_seq_length:,}"
    moves = [_MOVED[k] for k in ("block", "inputs") if getattr(found, k)]
    if moves:
        said.append(CAP_WARNING.format(model=cfg.model_name_or_path, length=length,
                                       moved=" and ".join(m for m, _ in moves),
                                       keep=" and ".join(k for _, k in moves)))
    p = found.p
    short = p is not None and p.gpu is not None and not p.gpu.unified and (
        over_card(p) or (headroom_measured(p) and not leaves_headroom(p)))
    if short and p.peak_vram_allocated.value is not None:
        reach = given.model_copy(deep=True)
        reach._reached_length = reach.max_seq_length  # as if its rows reached it
        undecided = reach.model_copy(deep=True)
        f = _check(reach, plan, as_runs)
        if may_lower_block:
            lower_block(reach, undecided, plan, as_runs, f)
        release_floor(reach, given, plan, as_runs, f)  # what the check would set
        differ = [(k, getattr(reach, k)) for k in _CAP_SETTINGS
                  if getattr(reach, k) != getattr(cfg, k) and getattr(reach, k) is not None]
        if differ:
            settings = ", ".join(f"{k}: {str(v).lower() if isinstance(v, bool) else v}"
                                 for k, v in differ)
            said.append(CAP_WOULD.format(model=cfg.model_name_or_path, length=length,
                                         settings=settings))
    return ". ".join(said) or None


def _at_cap(cfg: "PorosConfig", reason: str = "", move: str = "inputs") -> str:
    """``reason`` with CAP_CLAUSE where ``cfg`` plans at a cap (rows_reach false)."""
    if rows_reach(cfg):
        return reason
    return reason + CAP_CLAUSE.format(length=f"{cfg.max_seq_length:,}", keep=_MOVED[move][1])


#: A run with a block_size you set that fits but leaves the GPU less than its
#: headroom, and the block_size that would leave it.
HEADROOM_WARNING = ("{model}: estimated free GPU memory is under {gib:.1f} GiB; it may run out of "
                    "GPU memory on a later step")
BLOCK_WOULD = "block_size: {b} would leave enough GPU headroom"


def _short_of_headroom(asked: "PorosConfig", plan: Planner,
                       as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit) -> None:
    """A dense run within the card but short of its headroom, after every move the check makes,
    and no warning yet: warn; where you set block_size, naming the smaller block that leaves it
    (the check keeps yours)."""
    p = found.p
    if (found.warning or found.vram is not None or p is None or p.entry != "dense"
            or p.gpu is None or p.gpu.unified or p.peak_vram_allocated.value is None
            or leaves_headroom(p) or over_card(p)):
        return
    if asked.block_size is None or getattr(asked, "block_size_reason", None):
        found.warning = HEADROOM_WARNING.format(model=asked.model_name_or_path,
                                                gib=headroom_gib(p.gpu))
        return
    said = HEADROOM_WARNING.format(model=asked.model_name_or_path, gib=headroom_gib(p.gpu))
    for b in range(asked.block_size - 1, 0, -1):
        f = _check(asked.model_copy(deep=True, update={"block_size": b}), plan, as_runs)
        if f.vram is None and leaves_headroom(f.p):
            found.advice = BLOCK_WOULD.format(b=b)
            said += ". " + BLOCK_SIZE_YOURS.format(advice=found.advice)
            break
    found.warning = said


#: Why the check lowered a block_size left
#: unset, and what it costs.
BLOCK_SIZE_REASON = ("with block_size {was}, the run would either exceed GPU memory or leave under "
                     "{gib:.1f} GiB free, so Poros lowered it to {now}")
#: A warning's advice for a block_size you set, which the check keeps.
BLOCK_SIZE_YOURS = ("{advice}, but Poros kept the block_size this run was given; set that value "
                    "to switch")
#: The same for a block_size left unset at a cap the rows are not known to
#: reach, which the check keeps on a block-major path.
BLOCK_SIZE_AT_CAP = ("{advice}, but Poros kept block_size because dataset rows may not reach "
                     "max_seq_length; set that value to switch")
#: The block sizes the check steps down to, one at a time, from the default 4.
_SMALLER_BLOCKS = (2, 1)


#: 1.0.5: block_size left unset on a dense Qwen3.5 model is 1 on a CUDA GPU, where its decoder
#: layers run whole from layer graphs (poros.core.fused.layer_graphs: a one-layer block replays its
#: layer for every micro-batch, its dequantized weights kept). Measured on Qwen3.8-27B, RTX 4090,
#: path efficient, tables in host RAM, 30 updates, s an update: 1 x 4 rows at 1,024 tokens 3.48
#: at block 1, 4.29 at block 4; 4 x 1 3.79 at block 1 (a 1 GiB dequantized-weight cache), 3.90 at
#: block 2; 1 x 4 at 2,048 tokens 12.89 at block 1 (the cache), 13.95 at block 4. poros.Run's chat
#: and SFT rows (the loop those runs took) up to 2,048 tokens; not the classic loop or pairs (not
#: measured), the sequential loop, a Mac, or where the graphs are off (POROS_LAYER_GRAPHS=0).
GRAPHED_BLOCK = 1
#: The longest rows it was measured at: above, the graphs serve no layer (MAX_TOKENS) and the
#: block stays 4 (a Muse Glimmer's stays 1: LONG_BLOCK_REASON).
GRAPHED_MAX_LENGTH = 2048
GRAPHED_BLOCK_REASON = ("a dense Qwen3.5 or Muse Glimmer model runs faster one layer a block "
                        "than at 4 (measured up to 2,048 tokens); a micro-batch of at most 1,024 "
                        "tokens replays its layers from layer graphs")
SEQUENTIAL_BLOCK_REASON = ("a Muse Glimmer takes one layer a block on every path: the least a "
                           "backward can hold on the GPU")
LONG_BLOCK_REASON = ("a Muse Glimmer's rows above 2,048 tokens take one layer a block: that is how "
                     "they were measured, up to 4,096 tokens, and four layers a block hold more "
                     "GPU memory")
_GRAPHED_TYPES = ("qwen3_5", "qwen3_5_text")


def graphed_model(model_config: Optional[dict]) -> bool:
    """Whether config.json is a dense Qwen3.5 model's (Gated DeltaNet layers in its layer_types)
    or a Muse Glimmer's: the decoder layers poros.core.fused.layer_graphs replays."""
    t = (model_config or {}).get("text_config") or model_config or {}
    return (t.get("model_type") in _GRAPHED_TYPES
            and "linear_attention" in (t.get("layer_types") or ()) or _glimmer(model_config))


def _glimmer(model_config: Optional[dict]) -> bool:
    t = (model_config or {}).get("text_config") or model_config or {}
    return t.get("model_type") == "muse_glimmer_text"


def graphed_applies(settings: dict, model_config: Optional[dict], *, rows: bool) -> bool:
    """Whether a run of ``settings`` (its config fields, as set) on a CUDA GPU takes
    GRAPHED_BLOCK where block_size is left to Poros: a dense Qwen3.5 model, NF4, the fused
    compute and the layer graphs not off, off the sequential loop, at most GRAPHED_MAX_LENGTH
    tokens and ``rows`` poros.Run's chat or SFT rows (a Muse Glimmer: any length, loop and path).
    Torch-free: the planner imports none."""
    import os

    off = os.environ.get("POROS_LAYER_GRAPHS", "1").strip().lower() in ("0", "false", "off", "no")
    return (not off and graphed_model(model_config)
            and settings.get("quantization", "nf4") == "nf4"
            and settings.get("fused_compute") is not False
            and (_glimmer(model_config)
                 or rows and settings.get("path") != "sequential"
                 and int(settings.get("max_seq_length") or 0) <= GRAPHED_MAX_LENGTH))


def graphed_block(cfg: "PorosConfig", plan: Planner) -> Optional[str]:
    """``block_size`` left unset where ``graphed_applies`` (config.json: the planner's), on a
    CUDA GPU: set to GRAPHED_BLOCK, said in ``block_size_reason``; returns that reason, else
    None (nothing changed)."""
    if cfg.block_size is not None or not graphed_applies(
            {n: getattr(cfg, n) for n in ("quantization", "fused_compute", "path",
                                           "max_seq_length")},
            getattr(plan, "model_config", None), rows=_loop_kind(cfg) == "rows"):
        return None
    p = plan(cfg)
    if p.entry != "dense" or p.gpu is None or p.gpu.unified:
        return None
    cfg.block_size, cfg.block_size_reason = GRAPHED_BLOCK, (
        LONG_BLOCK_REASON if cfg.max_seq_length > GRAPHED_MAX_LENGTH
        else SEQUENTIAL_BLOCK_REASON if cfg.path == "sequential" else GRAPHED_BLOCK_REASON)
    return cfg.block_size_reason


def lower_block(cfg: "PorosConfig", asked: "PorosConfig", plan: Planner,
                as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit) -> Optional[Fit]:
    """The last step: a dense run that left ``block_size`` unset, still short of the headroom (or
    refused) after every cheaper move, runs the whole check again at block_size 2, then 1, and
    takes the first that leaves the headroom; where none does, the smallest that is not refused
    and holds less (it then warns). ``cfg`` takes that run's decisions and a ``block_size_reason``;
    None (nothing changed) where the run holds as asked, the size was set, or no smaller block
    helps. A block_size you set is never changed: a resume's is its checkpoint's."""
    # None, given or not (from_pretrained's default, YAML's null), is the default left to decide
    if (asked.block_size is not None
            or found.p is None or found.p.entry != "dense" or found.p.gpu is None
            or found.p.gpu.unified or found.host is not None):
        return None
    if found.vram is None and leaves_headroom(found.p):
        return None  # it holds as asked (with the cheaper moves): a smaller block only slows it
    if not rows_reach(asked) and found.p.path != "sequential":
        # a cap on a block-major path: a smaller block costs far more there (measured on the
        # 27B at 512-token rows, efficient: block 4 to 1 about 65% slower an update), for a
        # length the rows may never see; the cap's warning names it instead (CAP_WOULD)
        return None
    now = found.p.peak_vram_allocated.value
    if found.vram is None and now is None:
        return None  # no figure to improve on: the default stays
    best = None
    for b in _SMALLER_BLOCKS:
        c = asked.model_copy(deep=True, update={"block_size": b})
        f = _check(c, plan, as_runs)
        v = f.p.peak_vram_allocated.value
        if f.vram is not None or f.host is not None or v is None:
            continue  # refused there, or no figure: never a guess
        if leaves_headroom(f.p):
            best = (c, f)
            break
        if best is None or v < best[1].p.peak_vram_allocated.value:
            best = (c, f)
    if best is None:
        return None
    c, f = best
    was = 4
    if found.vram is None and f.p.peak_vram_allocated.value >= now:
        return None  # holds no less
    c.block_size_reason = _at_cap(c, BLOCK_SIZE_REASON.format(
        was=was, now=c.block_size, gib=headroom_gib(f.p.gpu)), move="block")
    for name in type(cfg).model_fields:
        if getattr(cfg, name) != getattr(c, name):
            setattr(cfg, name, getattr(c, name))
    cfg._path_decided = c._path_decided
    # what was set stays what the lowered run's own decisions set: a field only this copy left
    # to decide is not marked as yours (a later check may still decide it)
    cfg.__pydantic_fields_set__ = set(c.model_fields_set)
    f.block = c.block_size_reason
    return f


def _release_placement(given: "PorosConfig", plan: Planner,
                       as_runs: Callable[["PorosConfig"], "PorosConfig"]) -> tuple:
    """b7df188e1's placement of the settings a CUDA run was given: its check (its path and
    tables rules) on its plan (released: its figures and the receipts it could match). (the
    release's config with its decisions, its plan)."""
    c = released(given.model_copy(deep=True))
    c._reached_length = None  # the release's rules: no reached length
    decide_path_to_fit(c, plan)
    q = plan(as_runs(c))
    decide_offload_for_run(c, q)
    return c, q


#: A field kept where the release placed it,
#: because no measured run covers a leaner placement of this run's shape.
RELEASE_FLOOR = ("no measured run for this model, recipe, length, GPU, and load covers {leaner}, "
                 "so Poros kept the default placement: {value}")
#: The paths by how lean they are: a faster path holds more of the run on the GPU.
_PATH_LEAN = {"sequential": 0, "efficient": 1, "fast": 2}
#: Fields of a run's config that cannot change what it holds in memory, each with its reason:
#: coverage compares every other field with a measured run's. A field joins this
#: list only with such a reason.
MEMORY_FREE_FIELDS = {
    "model_name_or_path": "its shape is compared instead (_measured_shape)",
    "resolved_base_model_path": "where the base was found on this machine",
    "model_revision": "which revision: its shape is compared",
    "dataset": "which rows: their length is max_seq_length, reached (rows_reach)",
    "eval_dataset": "which rows are scored: a no-grad pass, under the training step's peak",
    "eval_split": "how many rows are held out to score: as eval_dataset",
    "eval_rows": "as eval_split",
    "eval_steps": "when the score is taken: as eval_dataset",
    "eval_checkpoints": "which checkpoints are scored: as eval_dataset",
    "init_adapter": "the adapter's starting values: the same shapes",
    "output_dir": "where it writes",
    "learning_rate": "a scalar of the update",
    "adam_beta1": "a scalar of the update",
    "adam_beta2": "a scalar of the update",
    "adam_epsilon": "a scalar of the update",
    "weight_decay": "a scalar of the update",
    "max_grad_norm": "a scalar of the update",
    "warmup_steps": "the schedule's shape",
    "lr_scheduler": "the schedule's shape",
    "num_epochs": "how long it trains",
    "max_steps": "how long it trains",
    "seed": "which random values",
    "template_date": "the date a chat template writes into the text",
    "lora_alpha": "the adapter's scale",
    "train_on": "which positions the loss counts: the same logits",
    "dpo_beta": "a scalar of the pair loss",
    "save_steps": "when it writes a checkpoint (host and disk)",
    "save_total_limit": "how many checkpoints it keeps on disk",
    "logging_steps": "when it says a line",
    "progress": "whether it draws a progress line",
    "push_to_hub": "an upload after training",
    "hub_model_id": "an upload after training",
    "blockwise_arch_check": "a refusal check before training",
    "memory_guard": "a Mac's guard (no CUDA card reads it)",
    "mac_long_rows": "a Mac's setting (no CUDA card reads it)",
    "store_path": "where the SSD store's file is: the same bytes",
    "store_package": "a MoE expert store's plugin (a dense model has none)",
    "sss_ram": "the SSD store's read ring: when bytes move, never a value",
    "recipe": "the loop is compared instead (its kind: classic, chat rows, pairs)",
    "loop": "as recipe",
    "path_reason": "words",
    "offload_reason": "words",
    "block_size_reason": "words",
    "inputs_reason": "words",
    "compute_reason": "words",
    "ran_path": "a record of what ran",
    "ran_compute": "a record of what ran (a resume's is read as its compute: resumed_compute)",
    "linear_attention": ("as POROS_LINEAR_ATTENTION, which is no field and so never compared: "
                         "where measured (the 27B, RTX 4090: 512, 2,048 and 4,096 tokens) the "
                         "kernel held no more than the reference"),
}
#: The placement fields: compared with the measured run's placement, not as settings.
PLACEMENT_FIELDS = ("path", "block_size", "offload_embeddings_and_head",
                    "offload_suffix_inputs_to_cpu")
#: The 27B's shape a measured run's model must have (a twin of the same shape alike): hidden
#: size, layers, heads, KV heads, head width, MLP width, vocabulary; its linear-attention layout
#: and widths.
MEASURED_SHAPE = (5120, 64, 24, 4, 256, 17408, 248320)
MEASURED_LINEAR = tuple((i + 1) % 4 != 0 for i in range(64))
MEASURED_LINEAR_WIDTHS = {"linear_num_key_heads": 16, "linear_num_value_heads": 48,
                          "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                          "linear_conv_kernel_dim": 4}


def measured_runs() -> dict:
    """poros/plan/measured_runs.json: the measured runs' settings and placements."""
    import json
    from pathlib import Path

    return json.loads((Path(__file__).resolve().parents[1] / "plan" / "measured_runs.json")
                      .read_text())


def _measured_shape(model_config: Optional[dict]) -> bool:
    """Whether config.json is the measured 27B's shape, its attention without dropout or a soft
    cap."""
    from poros.core.compute import json_attention_softcap
    from poros.plan.estimate import _sizes

    s = _sizes(model_config)
    t = (model_config or {}).get("text_config") or model_config or {}
    if s is None:
        return False
    kv = t.get("num_key_value_heads") or s.heads
    return ((s.h, s.layers, s.heads, int(kv), s.hd, s.mid, s.vocab) == MEASURED_SHAPE
            and tuple(s.linear) == MEASURED_LINEAR
            and all(t.get(k) == v for k, v in MEASURED_LINEAR_WIDTHS.items())
            and not float(t.get("attention_dropout") or 0.0)
            and json_attention_softcap(model_config) is None)


def _loop_kind(cfg: "PorosConfig") -> str:
    """The measured runs' kind of a run's loop: "classic", "pairs" (a pair a pass) or "rows"
    (poros.Run's chat or SFT rows), its head as the plan reads it (make._head_of: a recipe set
    without a told loop trains through poros.Run)."""
    from poros.core.compute import pass_rows
    from poros.plan.make import _head_of

    if pass_rows(cfg) > cfg.per_device_batch_size:
        return "pairs"
    return "classic" if _head_of(cfg) == "chunked" else "rows"


def _resolved(cfg: "PorosConfig", name: str):
    """A setting as the run will hold it, compared field by field: cuda_expandable_segments as
    the environment decides it where it configures torch's allocator (the trainer's own
    reading, poros.core.compute.allocator_env_expandable); every other as set (fused_compute is
    compared as the run resolves it instead: measured_placements, dense_fused). A field the run
    can still change after the plan (a driver refusing expandable segments) is checked again at
    the run's own load (poros.cli.commands.train._coverage_at_the_load)."""
    if name == "cuda_expandable_segments":
        from poros.core.compute import allocator_env_expandable

        said = allocator_env_expandable()
        if said is not None:
            return said
    return getattr(cfg, name)


def _settings_differ(cfg: "PorosConfig", run_settings: dict) -> list:
    """The fields of ``cfg`` (resolved) that are not the measured run's (its settings, every
    other field its default), outside MEMORY_FREE_FIELDS, the placement and the length."""
    from poros.core.config import PorosConfig

    ref = PorosConfig(model_name_or_path="x", dataset="x.jsonl", **run_settings)
    # fused_compute: compared as resolved (dense_fused), not as set
    skip = set(MEMORY_FREE_FIELDS) | set(PLACEMENT_FIELDS) | {"max_seq_length", "fused_compute"}
    return [n for n in type(cfg).model_fields
            if n not in skip and _resolved(cfg, n) != getattr(ref, n)]  # the run as it will be


def measured_rows(cfg: "PorosConfig", gpu: Optional[PlanGpu], entry: Optional[str],
                  model_config: Optional[dict], upper: bool = False) -> list:
    """The measured runs (measured_runs.json) whose every field but PEFT's outcome matches
    ``cfg`` on ``gpu``: its model of the measured shape, a dense entry, a card of the measured
    band, its rows reaching the length, its settings field by field (outside
    MEMORY_FREE_FIELDS), its LoRA targets no head, no resumed chunked loss, its loop's kind, its
    length, its attention kernel (``upper``: a math run's too for an efficient one, which holds
    less: its peak an upper bound). Cheap: nothing spawned, nothing imported."""
    from poros.plan.make import attention_kernel, head_targets

    try:
        if not _measured_shape(model_config):
            return []
    except Exception:  # noqa: BLE001 -- no sizes: not covered
        return []
    table = measured_runs()
    lo, hi = table["card_gib"]
    if (entry != "dense" or gpu is None or not (lo <= (gpu.total_gib or 0) < hi)
            or not rows_reach(cfg) or _settings_differ(cfg, table["settings"])
            or head_targets(cfg.lora_target_modules, model_config or {})
            or getattr(cfg, "_resumed_loss", None)):
        return []
    kernel = attention_kernel(cfg, model_config, gpu)
    kind = _loop_kind(cfg)
    return [r for r in table["runs"]
            if r["loop"] == kind and r["tokens"] == cfg.max_seq_length
            and (r["attention"] == kernel or (upper and (r["attention"], kernel) == ("math",
                                                                          "efficient")))]


def measured_placements(cfg: "PorosConfig", p: PlanOutput, model_config: Optional[dict]) -> list:
    """The placements measured runs took for ``cfg``'s shape (_covering_rows), each only where
    its run's measured peak leaves the headroom on ``p``'s card (_row_has_room). Each placement:
    (path, block_size, tables in host RAM, saved inputs in host RAM)."""
    return [_placement(r) for r in _covering_rows(cfg, p, model_config, upper=True)
            if _row_has_room(r, p.gpu)]


def measured_short(cfg: "PorosConfig", p: PlanOutput, model_config: Optional[dict]) -> bool:
    """Whether a measured run took ``p``'s own placement of ``cfg``'s shape and its measured
    peak leaves less than the headroom on ``p``'s card: that placement does not leave it."""
    took = (p.path, cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
            bool(cfg.offload_suffix_inputs_to_cpu))
    return any(_placement(r) == took and not _row_has_room(r, p.gpu)
               for r in _covering_rows(cfg, p, model_config))


def _placement(r: dict) -> tuple:
    return r["path"], r["block_size"], r["tables"] == "host", r["saved_inputs"] == "host"


def _row_has_room(r: dict, gpu: Optional[PlanGpu]) -> bool:
    """A measured run's allocated peak, as any measured figure: at most the free memory less
    the headroom (leaves_headroom), and a reserved peak it records at most the free memory. A
    run measured at a stated free memory trained under that limit: it has room wherever at least
    that much is free, and none below. A run at the card's ceiling (``at_ceiling``) is evidence
    only: it never has room. No card: no room."""
    if gpu is None or r.get("at_ceiling"):
        return False
    free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
    if r.get("free_gib") is not None:
        return free >= r["free_gib"]
    if r.get("reserved") is not None and r["reserved"] > free:
        return False  # the run held more than is free here
    return r["allocated"] <= free - headroom_gib(gpu)


def _covering_rows(cfg: "PorosConfig", p: PlanOutput, model_config: Optional[dict],
                   upper: bool = False) -> list:
    """The measured runs of ``cfg``'s shape (measured_rows), where its resolved fused compute
    and head are the measured runs' too: PEFT's import outcome probed last, only where a row
    matched."""
    from poros.core.arch_registry import registry_type

    rows = measured_rows(cfg, p.gpu, p.entry, model_config, upper)
    if not rows:
        return []  # no measured run of this shape: nothing to probe
    from poros.core.compute import peft_imports, triton_installed

    local = p.gpu.source != "spec"
    if cfg.fused_compute is False or (local and not triton_installed()):
        return []  # not fused whatever PEFT does: nothing to probe
    from poros.plan.make import _effective_head, resolved_request

    # PEFT's import outcome, as the loader meets it (once a process; the planner imports no
    # torch); a named card assumes it
    req = resolved_request(cfg, model_config, p.gpu,
                           registry_type((model_config or {}).get("text_config")
                                         or model_config or {}),
                           peft=peft_imports() if local else True)
    if not req.fused_compute:  # the measured runs' compute was fused (Triton, the card's rank)
        return []
    # their head was chunked: the classic loop's chunks, poros.Run's chunked head for the pair
    # and chat-row runs (their ran_compute's run_head); a soft cap or a short pass takes the full
    # logits
    want = "chunked" if _loop_kind(cfg) == "classic" else "run-chunked"
    if _effective_head(cfg, model_config, p.gpu, req) != want:
        return []
    return rows


def coverage_config(plan: Any) -> Optional[dict]:
    """The config.json a planner's coverage is judged on: its own (``model_config``), unless it
    was made without the files its run loads (``measured_config`` None: poros train's planner at
    the load where the loader's snapshot is not known), when no measured run covers it."""
    return getattr(plan, "measured_config", getattr(plan, "model_config", None))


def measured_covers(cfg: "PorosConfig", p: PlanOutput, model_config: Optional[dict]) -> bool:
    """Whether a measured run covers ``cfg``'s settings (measured_placements: any placement)."""
    return bool(measured_placements(cfg, p, model_config))


def release_floor(cfg: "PorosConfig", given: "PorosConfig", plan: Planner,
                  as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit,
                  release: Optional[tuple] = None) -> None:
    """One place, after the check decided: a placement field the check decided (path,
    the tables' place, the saved inputs' place, block_size) may sit on the release's safer side
    of b7df188e1's own decision for the settings given (a slower path, the tables or the inputs
    in host RAM, a smaller block), but leaner (a faster path, the tables on the GPU) only where
    a measured run covers the shape (measured_covers). Elsewhere it takes the release's value,
    said in its reason (RELEASE_FLOOR), and the plan is made again at it. A field you set is
    yours. (The release never put saved inputs in host RAM, and never planned a block larger
    than the one given or 4: those two are never leaner than its.)"""
    p = found.p
    if p is None or p.gpu is None or p.gpu.unified or found.vram is not None:
        return
    took = (p.path, cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
            bool(cfg.offload_suffix_inputs_to_cpu))
    if took in measured_placements(as_runs(cfg), p, coverage_config(plan)):
        cfg._measured_placement = took  # granted: the run's own load checks it again
        return  # a measured run of this shape took this very placement
    c, q = release if release is not None else _release_placement(given, plan, as_runs)
    said = []
    # a path left to decide: unset or null, or decided before the gate (the CUDA start's); a
    # path you set to one is yours. The tables likewise: unset or null, or turned on for a reason
    if ((given.path is None or given.path_decided) and p.path in _PATH_LEAN
            and q.path in _PATH_LEAN and _PATH_LEAN[p.path] > _PATH_LEAN[q.path]):
        reason = RELEASE_FLOOR.format(value=f"path {q.path}", leaner=f"path {p.path}")
        cfg.path, cfg.path_reason, cfg._path_decided = q.path, reason, True
        found.path = (q.path, reason)  # said where a decided path is said (tell, the gate)
        said.append(reason)
    if ((given.offload_embeddings_and_head is None or given.offload_reason)
            and c.offload_embeddings_and_head is True
            and cfg.offload_embeddings_and_head is False):
        reason = RELEASE_FLOOR.format(value="the tables in host RAM",
                                      leaner="the tables on the GPU")
        cfg.offload_embeddings_and_head, cfg.offload_reason = True, reason
        found.offload = reason
        said.append(reason)
    if said:
        found.p = plan(as_runs(cfg))
        found.floor = "; ".join(said)


def _release_warning(given: "PorosConfig", found: Fit, release: tuple, plan: Planner,
                     as_runs: Callable[["PorosConfig"], "PorosConfig"]) -> None:
    """At a cap (rows_reach false), b7df188e1's estimate warning is given where b7df188e1 gave
    it, whatever the cap's own figure: its own placement's figure (``release``'s plan) past the
    card as an estimate, in its own words (ESTIMATE_PAST). A refusal stands already
    (_release_verdict); nothing new is said."""
    p = found.p
    if (rows_reach(given) or p is None or p.gpu is None or p.gpu.unified
            or found.vram is not None or found.warning is not None):
        return
    c, q = release
    if q.fits is None and over_card(q) and q.peak_vram_allocated.value is not None:
        # b7df188e1's own words for it, its block_size advice with them (block_size_advice on
        # its placement and its figures)
        def theirs(x):
            return plan(released(x))

        try:
            advice = block_size_advice(as_runs(c), theirs)
        except Exception:  # noqa: BLE001 -- advice only, as the release took it
            advice = None
        found.warning = ESTIMATE_PAST.format(model=given.model_name_or_path) + (
            "." + RELEASE_ADVICE.format(advice=advice) if advice else "")
        found.advice = found.advice or advice  # the CLI says it, as b7df188e1's check did


def release_figure_floor(cfg: "PorosConfig", plan: Planner,
                         as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit) -> bool:
    """The figure: at a reached length no measured run covers, the figure the plan's
    verdict compares with the card is never below b7df188e1's for that request (its plan of the
    same settings, released): where the release's allocated peak is the higher, the plan takes
    the release's figures and fit as they are (its words: nothing new said), else its own. True
    where it took the release's."""
    p = found.p
    if (p is None or p.gpu is None or p.gpu.unified or not rows_reach(as_runs(cfg))
            or p.peak_vram_allocated.value is None):
        return False
    took = (p.path, cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
            bool(cfg.offload_suffix_inputs_to_cpu))
    if took in measured_placements(as_runs(cfg), p, coverage_config(plan)):
        return False  # a measured run covers it: its own figure
    rel = released(as_runs(cfg).model_copy(deep=True))
    rel._reached_length = None
    q = plan(rel)
    theirs = q.peak_vram_allocated.value
    if theirs is None or theirs <= p.peak_vram_allocated.value:
        return False
    found.p = p.model_copy(update={name: getattr(q, name) for name in (
        "peak_vram_allocated", "peak_vram_reserved", "fits", "fit_basis")})
    return True


def _release_verdict(given: "PorosConfig", plan: Planner,
                     as_runs: Callable[["PorosConfig"], "PorosConfig"], found: Fit,
                     release: Optional[tuple] = None) -> None:
    """The refusals of a CUDA run, of every family, are b7df188e1's for the settings it was
    given: its check (its path and tables rules) on its plan (released: its figures and the
    receipts it could match). At a cap that verdict stands, whatever a placement trial found;
    where the rows are known to reach the length the check may lift it only where its own final
    placement is known to fit both the GPU and the host RAM (an unknown figure is no fit), and
    never adds one. A trial changes placement and warnings, never the verdict."""
    p = found.p
    if p is None or p.gpu is None or p.gpu.unified:
        return
    c, q = release if release is not None else _release_placement(given, plan, as_runs)
    vram = vram_error(as_runs(c), plan, q)
    host = (host_ram_error(q, ssd_alternative(as_runs(c), plan, q), open_paths(as_runs(c), plan, q))
            if mac.host_ram_applies(q.gpu) else None)
    if rows_reach(given) and (vram is not None or host is not None):
        # lifted only where the run's own placement is known to fit: the GPU and the host RAM
        free = p.host_ram_free_gib
        gpu_fits = p.fits is True or (p.fits is None and p.peak_vram_allocated.value is not None
                                      and not over_card(p))
        host_fits = p.host_fits is True or (p.host_fits is None and free is not None
                                            and p.peak_host_ram.value is not None
                                            and p.peak_host_ram.value <= free)
        if gpu_fits and host_fits:
            found.vram = found.host = None
        else:  # the release's refusals stand, and only those
            found.vram = (found.vram or vram) if vram is not None else None
            found.host = (found.host or host) if host is not None else None
    elif rows_reach(given):  # the release refuses nothing: neither does the run
        found.vram = found.host = None
    else:
        found.vram, found.host = vram, host


def _check(cfg: "PorosConfig", plan: Planner,
           as_runs: Callable[["PorosConfig"], "PorosConfig"]) -> Fit:
    """check's moves short of block_size, on ``cfg``."""
    path = decide_path_to_fit(cfg, plan)
    inputs = decide_inputs_to_fit(cfg, plan)  # after the path: the loop's inputs in host RAM
    p = plan(as_runs(cfg))
    # what a refusal names as fitting plans the tables as the run would place them at those
    # settings: as they were before this run's own decision
    undecided = as_runs(cfg).model_copy()
    offload = decide_offload_for_run(cfg, p)  # the plan decided it as the run does
    # an estimate, an upper bound, still past the card after the path and the tables adapted: a
    # warning, with the block_size the plan puts within it (never a refusal)
    warning, advice = (_estimate(as_runs(cfg), plan) if p.fits is None and over_card(p)
                       else (None, None))
    if mac.host_ram_applies(p.gpu):  # host RAM apart from the GPU's: CUDA's refusal
        host = host_ram_error(p, ssd_alternative(as_runs(cfg), plan, p),
                              open_paths(as_runs(cfg), plan, p))
    else:  # one pool: the plan's verdict holds it; memory other apps hold now warns
        host, warning = None, warning or mac.memory_warning(p, guard=cfg.memory_guard)
    past_host = (p.host_fits is None and bool(p.host_fit_basis)
                 and p.host_fit_basis.startswith(INPUTS_PAST_HOST.split("{")[0]))
    return Fit(plan=plan, p=p, path=path, offload=offload, warning=warning,
               vram=vram_error(undecided, plan, p), host=host, advice=advice, inputs=inputs,
               host_warning=HOST_PAST.format(model=p.model, free=p.host_ram_free_gib)
               if past_host else host_tight(p))


#: An estimate of host RAM, with the saved
#: inputs parked there, past what is free. No planned figure: only the memory measured here.
HOST_PAST = ("{model}: storing saved block inputs in host RAM puts estimated usage above the "
             "{free} GiB available; it may run out of host RAM")


def refuse(fit: Fit, *, check_fit: bool = True, check_host_ram: bool = True) -> None:
    """Raise what a run refuses before the download, each on its own flag: the GPU fit
    (``check_fit``), then the host RAM (``check_host_ram``). False: ``--force``."""
    if check_fit and fit.vram is not None:
        raise fit.vram
    if check_host_ram and fit.host is not None:
        raise fit.host


def at_no_length(cfg: "PorosConfig", model_type: Optional[str], model_config: Optional[dict], *,
                 entry: Optional[str] = None,
                 attention: Optional[str] = None) -> Optional[PorosVramError]:
    """For a load that leaves the GPU fit to train() (PorosTrainer with no max_seq_length set):
    the refusal before the download for a run that fits this GPU at no length. Asked at
    ``SHORTEST_SEQ`` (a longer run holds no less), the path and tables adapted as the run's
    would be, on a copy: the load still plans at its own length. None where the plan says it
    fits or may fit there; train() asks again at the length it trains."""
    short = cfg.model_copy(deep=True, update={
        "max_seq_length": min(SHORTEST_SEQ, cfg.max_seq_length)})
    found = check(short, planner_here(model_type, model_config, entry=entry, attention=attention))
    err, p = found.vram, found.p
    if err is None or p.gpu is None:
        return err
    return PorosVramError(
        p.model, p.gpu.name,
        f"{err.basis}; that is at max_seq_length {short.max_seq_length}, the shortest the plan "
        "reads, so it fits at no length", err.would,
        any_path=(short.path is None or short.path_decided) and not p.gpu.unified,
        shortest=short.max_seq_length)


def gate(cfg: "PorosConfig", model_type: Optional[str], model_config: Optional[dict], *,
         entry: Optional[str] = None, check_fit: bool = True, check_host_ram: bool = True,
         say: Callable[..., None], attention: Optional[str] = None) -> Fit:
    """``check`` on this machine, each decision said once through ``say`` (a logger's warning),
    then ``refuse``: what PorosTrainer runs before the download (dense and MoE)."""
    said = cfg.offload_reason  # decided before here (poros train says that one itself)
    fit = check(cfg, planner_here(model_type, model_config, entry=entry, attention=attention))
    tell(fit, cfg, say, check_fit=check_fit, check_host_ram=check_host_ram, tables_said=said)
    refuse(fit, check_fit=check_fit, check_host_ram=check_host_ram)
    return fit


def tell(fit: Fit, cfg: "PorosConfig", say: Callable[..., None], *, check_fit: bool = True,
         check_host_ram: bool = True, tables_said: Optional[str] = None) -> None:
    """Each decision and warning of a check said once through ``say``: the path, the saved
    inputs, a lowered block_size, the cap's one warning, an estimate past the host RAM, the
    tables (where decided here), the GPU's warning; a quiet note to the debug log. The gate
    before the download and a check at train() alike."""
    if fit.path is not None:
        say("path: %s: %s", *fit.path)
    if getattr(fit, "inputs", None):
        say("saved inputs: host RAM: %s", fit.inputs)
    if getattr(fit, "block", None):
        say("block_size: %s", fit.block)
    if getattr(fit, "note", None):
        logger.info("%s", fit.note)  # a quiet note: the debug log, never a warning
    from poros.core.compute import LINEAR_ATTENTION_HINTS

    for hint in getattr(fit.p, "warnings", None) or ():  # a note, never a warning
        if hint in LINEAR_ATTENTION_HINTS:
            logger.info("linear attention: %s", hint)
    if getattr(fit, "cap", None):  # said once, apart from the GPU's warning
        say("%s", fit.cap)
    if (said := gpu_unmeasured(fit.p)) and check_fit and not fit.warning:
        say("%s: %s", unmeasured_head(said), said)
    if getattr(fit, "host_warning", None) and check_host_ram:
        say("may run out of host RAM: %s", fit.host_warning)
    if cfg.offload_reason and cfg.offload_reason != tables_said:  # decided here: once
        say("tables: host RAM: %s", cfg.offload_reason)
    if fit.warning and check_fit:
        say("%s: %s", mac.warning_head(fit.p, fit.warning), fit.warning)
