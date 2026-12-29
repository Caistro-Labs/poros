"""What a person or an agent is told of Muse Glimmer's memory before its 60 GB download, on a card
or a computer short of it: the real `poros agents train --check` on a stand-in machine, and the
words `poros train` says."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import checkout_env, hub_holding_configs

pytest.importorskip("torch")  # the check stops at "training needs PyTorch" without it

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
FIELDS = json.loads((Path(__file__).parents[1] / "metal" / "real_configs"
                     / "muse_glimmer_1_5_30b.json").read_text())


@pytest.fixture
def check(tmp_path, monkeypatch):
    """``check(card, ram, tokens, *flags)``: chat rows (or ``text``) of about ``tokens`` tokens on
    a card of ``card`` GiB in a computer with ``ram`` GiB of host RAM available."""
    hub_holding_configs(monkeypatch, tmp_path / "hub", MODEL,
                        more={MODEL: {"revision": "a" * 40, "fields": FIELDS}})

    def run(card, ram, tokens, *flags, text=False):
        code = ("import sys\n"
                "from poros.cli import context\n"
                "from poros.cli.schemas import PlanGpu\n"
                "import poros.core.compute as cc\n"
                "cc.triton_installed = lambda: True\n"
                "context.Context.gpu = property(lambda self: PlanGpu(name='NVIDIA GeForce RTX "
                f"{4090 if card > 20 else 4060}', total_gib={card}, free_gib={card - 0.4}, "
                "source='nvidia-smi', capability=(8, 9)))\n"
                f"context.Context.host_free_gib = property(lambda self: {ram})\n"
                "from poros.cli.ui import simulate\n"  # it would download, and nothing is asked
                "from poros.cli.verbs import shared\n"
                "from poros.preflight import disk\n"
                "simulate.enabled = lambda: False\n"
                "shared.download_confirm = lambda *a: '60 GB'\n"
                "disk.download_note = lambda *a, **k: None\n"
                "from poros.cli.main import cli; cli()")
        words = "word " * (tokens * 4 // 5)
        row = {"text": words} if text else {"messages": [
            {"role": "user", "content": "Go."}, {"role": "assistant", "content": words}]}
        (tmp_path / "d.jsonl").write_text((json.dumps(row) + "\n") * 60)
        proc = subprocess.run(
            [sys.executable, "-P", "-c", code, "agents", "train", MODEL, "--data", "d.jsonl",
             "--check", *flags], capture_output=True, text=True, stdin=subprocess.DEVNULL,
            cwd=tmp_path, env=checkout_env({**os.environ, "POROS_DEV_SIMULATE": "1",
                                            "POROS_HOME": str(tmp_path / "home")}))
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out.get("schema") == "poros.train_check.v1", out
        return out

    return run


def _asked(out):
    return next((q for q in out["questions"] if q["id"] == "wont_fit"), None)


@pytest.mark.parametrize("tokens,length,text", [(3900, "4096", False), (700, None, True),
                                                (3900, "4096", True)])
def test_a_card_too_small_at_2048_is_too_small_past_what_was_measured(check, tokens, length, text):
    """A 6 GB card was asked about at 2,048 tokens and told nothing at 4,096, or of plain text:
    what holds a shorter row holds no less of a longer one."""
    out = check(6, 62.0, tokens, *(("--seq-len", length) if length else ()), text=text)
    asked = _asked(out)
    assert out["fits"] is False and "may not fit" in asked["prompt"]
    assert "at least" in out["fit_basis"] and out["next"] == []


@pytest.mark.parametrize("text,said", [(False, "at 4,096 tokens"), (True, "plain text")])
def test_what_was_not_measured_on_a_smaller_card_is_said_once_before_the_download(check, text,
                                                                                  said):
    out = check(12, 62.0, 3900, "--seq-len", "4096", text=text)
    assert out["fits"] is None and _asked(out) is None
    warned = out["plan"]["warning"]
    download = next(q for q in out["questions"] if q["id"] == "download")["prompt"]
    assert download.startswith(f"{warned}. Download Muse-Glimmer-1.5-30B? 60 GB from")
    assert warned.count("GPU memory") == 1 and said in warned and "measured" in warned
    assert out["fit_basis"] == warned  # and not that the length was measured nowhere


def test_the_24_gb_card_it_was_measured_on_is_not_warned(check):
    out = check(24, 62.0, 3900, "--seq-len", "4096")
    assert "warning" not in out["plan"] and "24 GB card" in out["fit_basis"]


def test_the_estimate_says_what_it_was_fitted_to(check):
    out = check(24, 62.0, 700)
    assert "fitted to this model's runs" in out["fit_basis"]
    assert "other settings" not in out["fit_basis"]


def test_a_length_that_needs_less_host_ram_is_offered_before_force(check):
    """4,096-token rows on a computer with 28 GiB available: what is needed and what is there, a
    length to choose, and that it cuts rows. The command runs as written."""
    out = check(24, 28.0, 3900)
    asked = _asked(out)
    values = [c["value"] for c in asked["choices"]]
    assert values[-1] == "--force" and values[0].isdigit() and int(values[0]) < 4096
    assert f"--seq-len {values[0]} needs less; longer rows are cut" in asked["prompt"]
    assert "needs about 58 GiB of host RAM (estimated) and 28.0 GiB is free" in asked["prompt"]
    assert asked["choices"][0]["command"].endswith(f"--seq-len {values[0]}")
    assert "fits" not in asked["prompt"]
    again = check(24, 28.0, 3900, "--seq-len", values[0])
    assert _asked(again) is None and again["plan"]["host_ram_gib"] <= 28.0  # by the same estimate
    assert ("sequential" in asked["choices"][0]["note"]) is (again["plan"]["path"] == "sequential")


def test_no_advice_where_no_length_helps_and_the_ssd_store_where_it_does(check):
    """13 GiB available: no length helps ("What helps: estimated for rows of ..."), and --store
    ssd, which the check passes there, was not named."""
    asked = _asked(check(24, 13.0, 700))
    assert "What helps: estimated" not in asked["prompt"] and "ssd" in asked["prompt"]
    assert [c["value"] for c in asked["choices"]] == ["--force"]
    assert _asked(check(24, 13.0, 700, "--store", "ssd")) is None
    # an 8 GB card does not hold what sequential keeps on it: the check refuses the SSD there too
    assert "ssd" not in _asked(check(8, 13.0, 700))["prompt"]


def test_the_plan_tells_an_agent_the_path_why_and_the_host_ram(check):
    out = check(24, 28.0, 1900, "--seq-len", "2048")
    plan = out["plan"]
    assert plan["path"] == "sequential" and "sequential" in plan["path_reason"]
    assert 15 < plan["host_ram_gib"] < 17 and plan["host_ram_free_gib"] == 28.0
    plan = check(24, 62.0, 700)["plan"]
    assert plan["path"] == "efficient" and "path_reason" not in plan
    assert 20 < plan["host_ram_gib"] < 26


def test_the_move_to_sequential_reads_as_one_plain_note(check):
    from poros.cli.sheets.fit import plain
    from poros.preflight.fit import GLIMMER_SEQUENTIAL

    assert plain(GLIMMER_SEQUENTIAL) == GLIMMER_SEQUENTIAL  # nothing in brackets to lose
    for said in ("host RAM", "sequential", "same", "1.8 times", "2.7 times"):
        assert said in GLIMMER_SEQUENTIAL
    assert check(24, 28.0, 1900, "--seq-len", "2048")["plan"]["path_reason"] == GLIMMER_SEQUENTIAL


def _fit(card, ram, longest, length=4096, **settings):
    """``poros.preflight.fit.check`` of the default 1 x 8 on that machine, and its config."""
    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.plan.make import make_plan
    from poros.preflight import fit

    cfg = PorosConfig(model_name_or_path=MODEL, max_seq_length=length, block_size=1,
                      gradient_accumulation_steps=8, per_device_batch_size=1, lora_rank=16,
                      lora_dropout=0.0, **settings)
    cfg._head, cfg._longest_rows = "run", (longest,) * 64
    gpu = PlanGpu(name="card", total_gib=card, free_gib=card - 0.4, source="spec")

    def plan(c):
        return make_plan(c, model_type="muse_glimmer", support="validated", entry="dense",
                         gpu=gpu, model_config=FIELDS, host_free_gib=ram)

    return cfg, fit.check(cfg, plan)


def test_poros_train_says_the_note_and_the_refusal_in_the_same_words(monkeypatch):
    """The gate before the download, on a terminal and from Python."""
    from poros.cli import views
    from poros.cli.commands import train
    from poros.cli.sheets.fit import unfit_refusal
    from poros.preflight import fit

    shown, logged = [], []
    monkeypatch.setattr(train, "_ui", lambda: (type("P", (), {"print": shown.append}), None, None))
    monkeypatch.setattr(views, "note", lambda head, said: (head, said))
    cfg, found = _fit(12, 62.0, 3900)
    train._tell_fit(cfg, found, force=False)
    fit.tell(found, cfg, lambda words, *said: logged.append(words % said))
    (note,) = [said for head, said in shown if head == "not measured on this card"]
    assert "GPU memory at 4,096 tokens" in note and any(note in x for x in logged)

    cfg, found = _fit(24, 28.0, 3900)
    said = unfit_refusal(found, host=True)
    assert "needs about 58 GiB of host RAM (estimated) and 28.0 GiB is free" in said.reason
    assert "max_seq_length: 1024 needs less; longer rows are cut" in found.host.info.remediation
    cfg, found = _fit(24, 13.0, 700, length=1024)  # no length helps: none is spoken of
    assert "rows" not in found.host.advice[0] and "ssd" in found.host.advice[0]


@pytest.mark.parametrize("card,ram,ssd", [(24, 13.0, True), (8, 13.0, False)])
def test_the_start_card_names_the_ssd_only_where_the_check_passes_it(monkeypatch, card, ram, ssd):
    from types import SimpleNamespace

    from poros.cli.sheets import _store_rows
    from poros.cli.verbs import train

    monkeypatch.setattr(train, "_ssd_room", lambda a, ctx, p: 12.0 if ssd else None)
    a = SimpleNamespace(plan=_fit(card, ram, 700, length=1024)[1].p, config={})
    (row,) = _store_rows(a, {}, SimpleNamespace(unified=False))
    assert row.source.startswith("not enough host RAM") and ("SSD" in row.source) is ssd
