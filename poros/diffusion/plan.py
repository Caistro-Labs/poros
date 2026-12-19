"""The memory plan of a media run, made before step 1.

A probe runs step 1's forward and backward once, every block streamed and nothing kept, the
safest placement, and measures what each block holds: its weights and the activations it
saves for backward. The plan then predicts each placement's peak from those figures and the
optimizer's moments, and picks the fastest one that fits the budget less a headroom. The
out-of-memory fallback stays as a safety net. The probe's update is thrown away: its random
state is restored, so the run trains as it would without it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

GIB = 2**30
HEADROOM_MIN, HEADROOM_SHARE = 1 * GIB, 0.08  # the allocator's rounding and fragmentation
# Activations are measured per block and summed, the parts least certain: they are counted
# 10% larger. Measured: SDXL at 512 on a T4 peaked 1.7% over the unscaled prediction.
ACTIVATION_MARGIN = 1.10


def headroom(total: int) -> int:
    return int(max(HEADROOM_MIN, HEADROOM_SHARE * total))


def budget(device, cap_gib=None):
    """Bytes this process may hold on ``device`` (free plus its own, at most ``cap_gib``), and
    the card's total. On a Mac's GPU, the share of its one memory macOS lets the GPU hold. None
    on the CPU."""
    import torch

    from poros.sss.tune import vram_budget

    if device.type == "mps":
        from poros.metal import machine

        total = machine.gpu_working_set()
        return (min(total, int(cap_gib * GIB)) if cap_gib and total else total), total
    if device.type != "cuda":
        return None, None
    total = torch.cuda.get_device_properties(device).total_memory
    have = vram_budget(device) or total
    return (min(have, int(cap_gib * GIB)) if cap_gib else have), total


_UNCAPPED = {}  # device index: what puts its fraction before cap back (uncap)


def cap(device, cap_gib):
    """Hold this process to ``cap_gib`` on ``device``: the allocator refuses past it."""
    import torch

    if cap_gib and device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        index = torch.cuda.current_device() if device.index is None else device.index
        was = getattr(torch.cuda, "get_per_process_memory_fraction", lambda i: 1.0)(index)
        _UNCAPPED.setdefault(index, lambda: torch.cuda.set_per_process_memory_fraction(was, index))
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gib * GIB / total), index)


def uncap():
    """The fractions before cap, back: a process's next run is not held to this one's budget."""
    while _UNCAPPED:
        _UNCAPPED.popitem()[1]()


@dataclass
class Probe:
    """Measured in one streamed forward and backward of every run, nothing kept."""

    fixed: int  # allocated before it: boundary layers, adapters
    peak: int  # its peak allocated
    blocks: list[int]  # each block's device bytes
    activations: list[int]  # each block's saved activations, one run
    adapter: int  # every run's trainable bytes
    runs: int
    prefetch: int
    seconds: float
    kept: int = 0  # blocks it kept on the device; the rest streamed


@dataclass
class Plan:
    placement: str  # resident | checkpointed | streamed
    keep: int  # blocks kept on the device (all of them unless streamed)
    prefetch: int
    budget: int | None
    headroom: int
    predicted_peak: int | None
    reason: str
    candidates: dict = field(default_factory=dict)
    probe: dict | None = None
    seconds_per_step: dict | None = None

    def json(self):
        return asdict(self)


def _peaks(p: Probe, keep_ids):
    """Predicted peak allocated bytes of each placement."""
    from poros.core.residency import resident_block_ids

    weights, acts = sum(p.blocks), ACTIVATION_MARGIN * sum(p.activations)
    top_a = max(p.activations, default=0)
    held = set(resident_block_ids(len(p.blocks), p.kept))
    # the probe's kept blocks, and its loaded and read-ahead streamed ones
    buffers = sum(p.blocks[i] for i in held) + (1 + p.prefetch) * max(
        (w for i, w in enumerate(p.blocks) if i not in held), default=0)
    rest = max(0, p.peak - p.fixed - buffers - top_a)  # inputs, boundary outputs, gradients
    moments = 2 * p.adapter  # AdamW's two fp32 moments, absent in the probe
    base = p.fixed + ACTIVATION_MARGIN * rest + moments
    top_a *= ACTIVATION_MARGIN
    out = {"resident": base + weights + acts,  # several runs pass one after another
           "checkpointed": base + weights + top_a}
    for k, ids in keep_ids.items():
        kept = sum(p.blocks[i] for i in ids)
        streamed = max((w for i, w in enumerate(p.blocks) if i not in ids), default=0)
        out[f"streamed:{k}"] = base + kept + (1 + p.prefetch) * streamed + top_a
    return out


def choose(p: Probe, room_bytes: int, total: int, execution: str, keep):
    """The plan for ``execution`` (auto, resident, streamed or ssd) and ``keep`` (blocks, or
    "auto"): the fastest placement whose predicted peak fits ``room_bytes`` less the headroom."""
    from poros.core.residency import resident_block_ids

    n = len(p.blocks)
    spare = headroom(total)
    limit = room_bytes - spare
    counts = range(n, -1, -1) if keep == "auto" else [min(int(keep), n)]
    peaks = _peaks(p, {k: set(resident_block_ids(n, k)) for k in counts})
    plan = dict(prefetch=p.prefetch, budget=room_bytes, headroom=spare,
                candidates={k: int(v) for k, v in peaks.items()}, probe=asdict(p))
    # Streamed with every block kept recomputes each block in backward and gains nothing: where
    # the card holds the whole model and its activations, it runs resident (SDXL, two runs on a
    # 4090: 1.96 s a step against 0.91).
    order = {"auto": ["resident", "checkpointed"], "resident": ["resident", "checkpointed"],
             "streamed": ["resident"], "ssd": []}[execution]  # ssd: weights in the store
    if keep != "auto":
        order = []  # kept blocks name a streamed placement
    said = "the card holds every block, so nothing streams; " if execution == "streamed" else ""
    for name in order:
        if peaks[name] <= limit:
            return Plan(placement=name, keep=n, predicted_peak=int(peaks[name]),
                        reason=f"{said}{name}: predicted {peaks[name] / GIB:.2f} GiB of "
                               f"{room_bytes / GIB:.2f} GiB less {spare / GIB:.2f} headroom",
                        **plan)
    if execution == "resident":  # asked for: the safest resident one, and the fallback after
        return Plan(placement="checkpointed", keep=n, predicted_peak=int(peaks["checkpointed"]),
                    reason="resident was asked for; both resident placements are predicted "
                           "over the budget", **plan)
    fits = [k for k in counts if peaks[f"streamed:{k}"] <= limit]
    k = fits[0] if fits else counts[-1]
    why = (f"streamed, {k} of {n} blocks kept: predicted {peaks[f'streamed:{k}'] / GIB:.2f} GiB "
           f"of {room_bytes / GIB:.2f} GiB less {spare / GIB:.2f} headroom")
    if not fits:
        why += "; every placement is predicted over the budget, so the fewest blocks are kept"
    return Plan(placement="streamed", keep=k, predicted_peak=int(peaks[f"streamed:{k}"]),
                reason=why, **plan)


def fixed(execution: str, keep, prefetch: int, n_blocks: int, why: str) -> Plan:
    """A plan without a probe (off CUDA, or a placement named outright)."""
    placement = "streamed" if execution == "streamed" or keep != "auto" else "resident"
    k = n_blocks if placement == "resident" else (0 if keep == "auto" else min(int(keep),
                                                                              n_blocks))
    return Plan(placement=placement, keep=k, prefetch=prefetch, budget=None, headroom=0,
                predicted_peak=None, reason=why)
