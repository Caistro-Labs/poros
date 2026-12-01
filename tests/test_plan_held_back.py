"""Inkling 2 Mini with less of its card free (CPU): its expert cache grows into what the card
leaves, so a run measured with B GiB free plans a card with B or more free from that run's peaks
(poros.plan.make's by_budget, the held-back cells of docs/validation/int/4090/inkling2/small_card/);
with less free than every such run, the least one's peak is an estimate, measured where its cache
was one layer and the peak is past the free memory. A full card plans as before."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from poros.core import compute
from poros.core.config import PorosConfig
from poros.core.schemas import PlanGpu
from poros.plan import cells, make
from poros.preflight import fit as F
from tests import benchmark_logs

ROOT = Path(__file__).resolve().parents[1]
INK = json.loads((ROOT / "tests" / "metal" / "real_configs" / "inkling_2_mini.json").read_text())
MODEL = "thinkingmachines/Inkling-2-Mini"
RELEASE = {512: "inkling-2-mini-rtx4090-chats-512", 1024: "inkling-2-mini-rtx4090-chats-default"}


@pytest.fixture(autouse=True)
def _box(monkeypatch):
    """The card's machine has Triton (the fused compute) and 64 GiB of host RAM free; the looped
    decoder's attention switch unset and read afresh."""
    import sys

    from poros.core import env

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(env, "host_ram_free", lambda: 64.0)
    monkeypatch.delenv("POROS_INKLING_ATTENTION", raising=False)
    loaded = sys.modules.get("poros.moe.inkling2.modeling")
    if loaded is not None:
        monkeypatch.setattr(loaded, "_attention_setting", loaded._UNREAD)


def _cell(cid):
    return next(c for c in cells._ALL_CELLS if c["id"] == cid)


def _gpu(free, name="NVIDIA GeForce RTX 4090", total=23.52):
    return PlanGpu(name=name, total_gib=total, free_gib=free, source="nvidia-smi",
                   capability=(8, 9))


def _cfg(length, **kw):
    """poros train's plain command at ``--seq-len length``, its rows reaching it."""
    cfg = PorosConfig(model_name_or_path=MODEL, quantization="nf4", max_seq_length=length,
                      gradient_accumulation_steps=8, per_device_batch_size=1, lora_rank=16,
                      lora_alpha=32, lora_dropout=0.0, dataset="x.jsonl", **kw)
    cfg._reached_length = length
    cfg.tell_loop("classic")
    return cfg


def _check(free, length, gpu=None, **kw):
    plan = F.run_planner("inkling2_loop", gpu=gpu or _gpu(free), model_config=INK,
                         host_free_gib=56.0, attention="fused")
    return F.check(_cfg(length, **kw), plan)


def test_the_held_back_runs_are_read_by_no_other_plan():
    held = {c["id"] for c in cells.HELD_BACK}
    assert held == {f"{RELEASE[n]}-free{b}" for n in (512, 1024) for b in ("14.81", "10.81")}
    assert not held & {c["id"] for c in cells.CELLS + cells.CERTIFIED + cells.MAC_CELLS}


@pytest.mark.parametrize("length", [512, 1024])
@pytest.mark.parametrize("free", [23.5, 22.79])
def test_a_full_card_plans_as_before(free, length):
    """The release run's cell, its figures, measured, and the reason the base gave."""
    found = _check(free, length)
    p, c = found.p, _cell(RELEASE[length])
    assert found.vram is None and found.warning is None and p.fits is True
    for name in ("peak_vram_allocated", "peak_vram_reserved"):
        f = getattr(p, name)
        assert (f.value, f.source, f.receipt) == (c["fields"][name]["value"], "measured",
                                                 c["fields"][name]["receipt"])
    reserved = c["fields"]["peak_vram_reserved"]["value"]
    assert p.fit_basis == f"reserved peak {reserved} GiB <= {free} GiB free"


@pytest.mark.parametrize("length", [512, 1024])
@pytest.mark.parametrize("free, budget", [(14.81, "14.81"), (12.5, "10.81"), (10.81, "10.81")])
def test_a_card_with_less_free_plans_from_the_run_measured_with_the_most_it_has(
        free, budget, length):
    found = _check(free, length)
    p, c = found.p, _cell(f"{RELEASE[length]}-free{budget}")
    assert found.vram is None and p.fits is True
    for name in ("peak_vram_allocated", "peak_vram_reserved"):
        f = getattr(p, name)
        assert (f.value, f.source, f.receipt) == (c["fields"][name]["value"], "measured",
                                                 c["fields"][name]["receipt"])


@pytest.mark.parametrize("length", [512, 1024])
def test_less_free_than_every_run_warns_where_the_least_ones_peak_fits(length):
    """10.0 GiB free: the 10.81 GiB run's allocated peak (about 9.1 GiB) fits; this run was not
    measured here, so the plan warns as an estimate does and does not refuse."""
    found = _check(10.0, length)
    a = found.p.peak_vram_allocated
    c = _cell(f"{RELEASE[length]}-free10.81")
    assert found.vram is None and found.warning is not None
    assert (a.value, a.source) == (c["fields"]["peak_vram_allocated"]["value"], "estimated")
    assert a.value <= 10.0


@pytest.mark.parametrize("length", [512, 1024])
def test_less_free_than_the_one_layer_runs_peak_is_refused_before_the_download(length):
    """8.81 GiB free (a run there ran out of GPU memory in update 2): the 10.81 GiB run held one
    layer of experts, the least a run holds, at an allocated peak past 8.81: measured, refused."""
    found = _check(8.81, length)
    a = found.p.peak_vram_allocated
    assert found.vram is not None and found.p.fits is False
    assert a.source == "measured" and a.value > 8.81
    least = _cell(f"{RELEASE[length]}-free10.81")
    assert a.value == least["fields"]["peak_vram_allocated"]["value"]


@benchmark_logs.needs_logs
@pytest.mark.parametrize("cid", [f"{RELEASE[n]}-free10.81" for n in (512, 1024)])
def test_the_least_budgets_runs_grew_no_cache_beyond_one_layer(cid):
    """What makes their cache one layer, from the run's own sizing line: the VRAM it could hold
    less its reserved peak, longer updates and the margin left nothing to grow."""
    c = _cell(cid)
    rc = c["fields"]["expert_cache_size"]["receipt"].split("#")[0]
    reason = json.loads((benchmark_logs.root() / rc).read_text())["ran_compute"][
        "moe_expert_cache_reason"]
    held, peak, longer, margin = (float(x) for x in re.findall(r"([0-9.]+) GiB", reason))
    assert held - peak - longer - margin <= 0, reason
    assert c["fields"]["expert_cache_size"]["value"] == min(
        x["fields"]["expert_cache_size"]["value"] for x in cells.HELD_BACK)


def test_a_set_expert_cache_is_not_planned_from_the_held_back_runs():
    """moe_expert_cache_gib set: the cache is that size on every card, so no receipt's budget
    decides it (the request matches no cell of an unset cache), as before."""
    for free in (23.5, 14.81, 10.81, 8.81):
        p = _check(free, 512, moe_expert_cache_gib=2.0).p
        for name in ("peak_vram_allocated", "peak_vram_reserved"):
            assert "small_card" not in str(getattr(p, name).receipt)


@pytest.mark.parametrize("free", [23.5, 22.79, 14.81, 10.81, 8.81])
def test_the_fast_path_family_plans_as_without_the_rule(free, monkeypatch):
    """Qwen3-30B-A3B on the fast path (_grows_request's family): the same plan with the held-back
    runs and the rule taken away."""
    from poros.plan.configs import shipped_config

    mc = shipped_config("Qwen/Qwen3-30B-A3B-Instruct-2507")

    def plan():
        cfg = PorosConfig(model_name_or_path="Qwen/Qwen3-30B-A3B", quantization="nf4",
                          max_seq_length=512, per_device_batch_size=8,
                          gradient_accumulation_steps=1, lora_rank=16, lora_alpha=32,
                          lora_dropout=0.0, path="fast", dataset="x.jsonl")
        cfg._reached_length = 512
        cfg.tell_loop("classic")
        found = F.check(cfg, F.run_planner("qwen3_moe", gpu=_gpu(free), model_config=mc,
                                           host_free_gib=56.0))
        return (found.vram is None, found.warning, found.p.model_dump())

    now = plan()
    monkeypatch.setattr(cells, "HELD_BACK", [])
    monkeypatch.setattr(make, "_sizes_to_free", lambda r: False)
    assert plan() == now


def _other(label):
    """A card of another name than the measured runs' RTX 4090."""
    from poros.core.card import named_card

    if label.startswith("RTX"):
        name, total, free = {"RTX 4080": ("NVIDIA GeForce RTX 4080", 15.57, 15.5),
                             "RTX 3090": ("NVIDIA GeForce RTX 3090", 24.0, 23.5)}[label]
        return _gpu(free, name, total)
    return named_card(label)[1]


@pytest.mark.parametrize("card", ["RTX 4080", "16GB"])
@pytest.mark.parametrize("length", [512, 1024])
def test_a_card_of_another_name_with_about_15_gib_free_fits_on_the_14_81_run(card, length):
    """The RTX 4090 run measured with 14.81 GiB free, carried as an estimate (x 1.06), the card
    it ran on named; no refusal and no warning."""
    found = _check(None, length, gpu=_other(card))
    a, c = found.p.peak_vram_allocated, _cell(f"{RELEASE[length]}-free14.81")
    assert found.vram is None and found.warning is None and found.p.fits is not False
    assert a.source == "estimated" and a.receipt == c["fields"]["peak_vram_allocated"]["receipt"]
    assert a.value == round(c["fields"]["peak_vram_allocated"]["value"] * 1.06, 3)
    assert "from RTX 4090" in a.method and "at a 14.81 GiB GPU budget" in a.method


@pytest.mark.parametrize("length", [512, 1024])
def test_a_12_gb_card_of_another_name_is_not_refused(length):
    found = _check(None, length, gpu=_other("12GB"))
    a = found.p.peak_vram_allocated
    assert found.vram is None and a.source == "estimated"
    assert a.receipt == _cell(f"{RELEASE[length]}-free10.81")["fields"][
        "peak_vram_allocated"]["receipt"]


@pytest.mark.parametrize("length", [512, 1024])
def test_an_8_gb_card_of_another_name_is_refused_by_the_one_layer_run(length):
    found = _check(None, length, gpu=_other("8GB"))
    assert found.vram is not None and found.p.fits is False
    assert f"({RELEASE[512]}-free10.81)" in found.p.fit_basis


@pytest.mark.parametrize("length", [512, 1024])
def test_a_full_24_gb_card_of_another_name_plans_from_the_full_card_runs(length):
    """An RTX 3090 with 23.5 GiB free: the full-card runs carried across, as before the held-back
    runs (no held-back run, no refusal)."""
    found = _check(None, length, gpu=_other("RTX 3090"))
    a = found.p.peak_vram_allocated
    assert found.vram is None and a.source == "estimated"
    assert "small_card" not in str(a.receipt) and "free1" not in str(a.method)


@pytest.mark.parametrize("free, budget", [(16.0, "14.81"), (12.5, "10.81")])
def test_clearly_more_free_than_the_run_says_its_cache_grows_into_the_rest(free, budget):
    """The figure is the held-back run's, and its method says that run could hold less and that
    the cache grows into the rest here."""
    a = _check(free, 512).p.peak_vram_allocated
    assert a.source == "measured"
    assert a.method == (f"peak from {RELEASE[512]}-free{budget} at a {budget} GiB GPU budget: "
                        f"with {free} GiB free, the expert cache expands into the remaining memory")


@pytest.mark.parametrize("free", [14.81, 12.5, 10.81])
def test_the_full_card_run_bounds_no_run_with_less_free_on_its_card(free):
    """DPO pairs planned at a cap (no exact run of them): the full-card run, whose cache grew to
    22.79 GiB, is no floor of a run with less free on its card, so neither the plan nor the
    check says it does not fit from that run's peak."""
    cfg = PorosConfig(model_name_or_path=MODEL, quantization="nf4", max_seq_length=512,
                      gradient_accumulation_steps=8, per_device_batch_size=1, lora_rank=16,
                      lora_alpha=32, lora_dropout=0.0, dataset="x.jsonl")
    cfg.tell_loop("dpo")
    cfg._data_shape = "pairs"
    plan = F.run_planner("inkling2_loop", gpu=_gpu(free), model_config=INK, host_free_gib=64.0,
                         attention="fused")
    found = F.check(cfg, plan)
    assert found.vram is None and found.p.fits is not False
    assert RELEASE[512] not in found.p.fit_basis


@pytest.mark.parametrize("free, refused", [(12.0, False), (10.0, False), (8.81, True)])
def test_longer_rows_are_bounded_by_the_one_layer_run(free, refused):
    """2,048-token rows (no run measured them): the full-card run is no floor with less free; the
    one-layer run at 10.81 GiB is, and past the free memory it refuses before the download."""
    found = _check(free, 2048)
    assert (found.vram is not None) is refused
    assert all(f"({RELEASE[n]})" not in str(found.p.fit_basis) for n in RELEASE)
    if not refused:
        assert found.warning is not None


def _named(name, free):
    return _gpu(free, f"NVIDIA GeForce {name}", 11.99)


@pytest.mark.parametrize("card", ["RTX 4070", "RTX 3060"])
@pytest.mark.parametrize("length", [512, 1024])
def test_a_12_gb_card_of_another_name_warns_where_the_carried_reserved_peak_is_past_its_free(
        card, length):
    """The one-layer run's reserved peak carried as an estimate (x 1.06), as its allocated peak
    is: with 10.5 GiB free it is past the card's free memory, so the plan warns as the RTX 4090
    with 10.5 free does, and never refuses; with 11.5 free it fits."""
    c = _cell(f"{RELEASE[length]}-free10.81")
    found = _check(None, length, gpu=_named(card, 10.5))
    r = found.p.peak_vram_reserved
    assert found.vram is None and found.warning is not None and found.p.fits is None
    assert r.source == "estimated" and r.receipt == c["fields"]["peak_vram_reserved"]["receipt"]
    assert r.value == round(c["fields"]["peak_vram_reserved"]["value"] * 1.06, 3) > 10.5
    assert "from RTX 4090" in r.method
    found = _check(None, length, gpu=_named(card, 11.5))
    assert found.vram is None and found.warning is None and found.p.fits is True
    assert found.p.peak_vram_reserved.source == "estimated"


@pytest.mark.parametrize("length", [512, 1024])
def test_a_named_12_gb_card_fits_on_the_carried_reserved_peak(length):
    """--gpu 12GB, all 12.0 GiB taken as free: the carried reserved peak (about 11.4 GiB) fits."""
    found = _check(None, length, gpu=_other("12GB"))
    r = found.p.peak_vram_reserved
    assert found.vram is None and found.warning is None and found.p.fits is True
    assert r.source == "estimated" and r.value <= 12.0


@pytest.mark.parametrize("extra", [{"debug_memory": True},
                                   {"lora_target_modules": ["q_proj", "v_proj"]}])
@pytest.mark.parametrize("length", [512, 1024])
@pytest.mark.parametrize("free", [23.5, 22.79, 12.0])
def test_settings_off_their_defaults_plan_as_without_the_rule(free, length, extra, monkeypatch):
    """No receipt ran these settings: the held-back runs and the rule decide nothing, on a full
    card or one with less free."""
    def plan():
        found = _check(free, length, **extra)
        return (found.vram is None, found.warning, found.p.model_dump())

    now = plan()
    assert "small_card" not in str(now[2]["peak_vram_allocated"]["receipt"])
    monkeypatch.setattr(cells, "HELD_BACK", [])
    monkeypatch.setattr(make, "_sizes_to_free", lambda r: False)
    assert plan() == now


@pytest.mark.parametrize("free, said", [
    (10.9, ""), (10.5, ": with 10.5 GiB free, the expert cache stays no larger"),
    (11.5, ": with 11.5 GiB free, the expert cache expands into the remaining memory")])
def test_the_carried_method_says_how_the_cache_grows_only_where_it_does(free, said):
    p = _check(None, 512, gpu=_named("RTX 4070", free)).p
    for name in ("peak_vram_allocated", "peak_vram_reserved"):
        assert getattr(p, name).method == (
            f"peak from {RELEASE[512]}-free10.81 at a 10.81 GiB GPU budget{said}; scaled by "
            "1.06x from RTX 4090")
