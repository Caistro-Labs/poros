"""A plan that does not know whether a run fits the GPU, and puts it close to the card's memory,
says so before the run: in `poros train`, from Python and in --check's JSON; a note, never a
refusal."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from poros.core.config import PorosConfig
from poros.core.schemas import PlanGpu
from poros.plan.make import GPU_CLOSE, gpu_unmeasured, over_card
from poros.preflight import fit

CONFIG = json.loads((Path(__file__).parents[1] / "metal" / "real_configs"
                     / "qwen4_35b_a3b.json").read_text())


@pytest.fixture(autouse=True)
def triton(monkeypatch):
    """As on a card's own machine, whatever this one has: with Triton a run holds less."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)


def _found(rows, accum, free=23.5, model="Qwen/Qwen4-35B-A3B-FP8"):
    cfg = PorosConfig(model_name_or_path=model, max_seq_length=2048, lora_rank=16,
                      lora_dropout=0.0, per_device_batch_size=rows,
                      gradient_accumulation_steps=accum)
    cfg.tell_head("run")
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.99, free_gib=free,
                  source="nvidia-smi", capability=(8, 9))
    return cfg, fit.check(cfg, fit.run_planner(
        "qwen4_moe", gpu=gpu, host_free_gib=100.0, model_config=CONFIG))


def _said(monkeypatch, cfg, found):
    """What the gate prints, as (head, words), and what the trainer's logs."""
    from poros.cli import views
    from poros.cli.commands import train

    shown, logged = [], []
    monkeypatch.setattr(train, "_ui", lambda: (type("P", (), {"print": shown.append}), None, None))
    monkeypatch.setattr(views, "note", lambda head, said: (head, said))
    train._tell_fit(cfg, found, force=False)
    fit.tell(found, cfg, lambda words, *said: logged.append(words % said))
    return shown, logged


def _json(p):
    from poros.cli.verbs.train_run import plan_said

    return plan_said(SimpleNamespace(
        config={}, preset={}, shape="pairs", rows=60, steps=3, seq_len=2048, lr=1e-4, recipe="dpo",
        model="Qwen/Qwen4-35B-A3B-FP8", plan=p))


def test_an_unknown_fit_near_the_card_is_said_everywhere_and_refuses_nothing(monkeypatch):
    cfg, found = _found(2, 4, free=20.5)  # 18.8 GiB planned, beside a program that holds 3
    p = found.p
    assert p.fits is None and not over_card(p) and "confirms it" in p.fit_basis
    shown, logged = _said(monkeypatch, cfg, found)  # and neither raises
    assert ("GPU memory", GPU_CLOSE) in shown
    assert f"GPU memory: {GPU_CLOSE}" in logged
    assert GPU_CLOSE in _json(p)["warning"]
    fit.refuse(found)
    assert not re.search(r"\d", GPU_CLOSE)  # none of the plan's figures


@pytest.mark.parametrize("model,card,layers,hidden", [
    (m, card, n, h) for card in (24, 12, 8) for m, n, h in (
        ("Qwen/Qwen3-0.6B", 28, 1024), ("Qwen/Qwen3-4B", 36, 2560), ("Qwen/Qwen3-14B", 40, 5120))])
def test_a_plan_with_no_figure_says_nothing(monkeypatch, model, card, layers, hidden):
    from poros.cli.verbs.train_run import plan_said

    cfg = PorosConfig(model_name_or_path=model, max_seq_length=2048, lora_dropout=0.0)
    cfg.tell_head("run")
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090" if card == 24 else "card", total_gib=card,
                  free_gib=card - 0.5, source="nvidia-smi", capability=(8, 9))
    found = fit.check(cfg, fit.run_planner("qwen3", gpu=gpu, host_free_gib=100.0, model_config={
        "model_type": "qwen3", "num_hidden_layers": layers, "hidden_size": hidden,
        "vocab_size": 151936, "num_attention_heads": 16, "num_key_value_heads": 8}))
    p = found.p
    assert p.fits is None and p.peak_vram_allocated.value is None and gpu_unmeasured(p) is None
    shown, logged = _said(monkeypatch, cfg, found)
    assert not shown and not logged
    a = SimpleNamespace(config={}, preset={}, shape="pairs", rows=60, steps=3, seq_len=2048,
                        lr=1e-4, recipe="dpo", model=model, plan=p)
    assert "warning" not in plan_said(a)


def test_it_is_true_of_a_measured_figure_too():
    """Qwen2.5-72B on an RTX 5090: the allocated peak is a run's own, only the reserved is not."""
    from tests.test_plan_upper import CONFIGS

    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-72B", max_seq_length=512, lora_dropout=0.0,
                      path="sequential", fused_compute=False)
    gpu = PlanGpu(name="NVIDIA GeForce RTX 5090", total_gib=31.99, free_gib=22.0,
                  source="nvidia-smi", capability=(12, 0))
    p = fit.check(cfg, fit.run_planner("qwen2", gpu=gpu, host_free_gib=100.0,
                                       model_config=CONFIGS["Qwen/Qwen2.5-72B"])).p
    assert p.peak_vram_allocated.source == "measured" and p.fits is None
    assert gpu_unmeasured(p) == GPU_CLOSE and "estimate" not in GPU_CLOSE


@pytest.mark.parametrize("rows,accum,free", [(4, 2, 23.5), (2, 4, 14.0)])
def test_a_run_past_the_card_has_its_own_warning_alone(monkeypatch, rows, accum, free):
    cfg, found = _found(rows, accum, free)
    assert over_card(found.p) and gpu_unmeasured(found.p) is None
    shown, logged = _said(monkeypatch, cfg, found)
    heads = [head for head, _ in shown]
    assert "may not fit" in heads and "GPU memory" not in heads


def test_an_estimate_with_room_to_spare_says_nothing(monkeypatch):
    """The same run on the card alone leaves a fifth of it."""
    cfg, found = _found(2, 4)
    p = found.p
    assert p.fits is None and not over_card(p) and "confirms it" in p.fit_basis
    shown, logged = _said(monkeypatch, cfg, found)
    assert not any(GPU_CLOSE in text for text in [*logged, *(said for _, said in shown)])
    assert GPU_CLOSE not in _json(p).get("warning", "")


def test_a_known_fit_a_mac_and_no_card_say_nothing():
    p = _found(2, 4, free=20.5)[1].p
    assert gpu_unmeasured(p) == GPU_CLOSE
    mac = p.gpu.model_copy(update={"unified": True})
    for known in ({"fits": True}, {"fits": False}, {"gpu": None}, {"gpu": mac}):
        assert gpu_unmeasured(p.model_copy(update=known)) is None
