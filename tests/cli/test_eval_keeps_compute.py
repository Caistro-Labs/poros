"""`poros eval <run>` scores the base and the run's adapter on the compute the run trained with:
the checkpoint's attention kernel and soft-capped loss are applied to the engine before the base
is scored (``evaluate_pass.as_trained``), on both of its forms (the engine's own loop, and the
rows through the engine's pass). Torch-free: the engine and the scoring are stubbed, and the
order of the calls is what is checked."""

from __future__ import annotations

import types

import pytest

from poros.cli.verbs import evaluate as ev
from poros.cli.verbs import evaluate_pass as ep


class _Scored(Exception):
    pass


@pytest.fixture
def order(monkeypatch):
    said: list = []
    cfg = types.SimpleNamespace(model_name_or_path="org/model", dataset="d.jsonl",
                                output_dir=None, trust_remote_code=False, dpo_beta=0.1)
    engine = types.SimpleNamespace(keep_recorded_compute=lambda adapter, resume: said.append(
        ("kept", str(adapter), resume)))
    monkeypatch.setattr(ep, "settings", lambda r, adapter: (cfg, "chats"))
    monkeypatch.setattr(ev, "_ready", lambda cfg, ctx: None)
    monkeypatch.setattr(ev.shared, "refuse_planted", lambda name: None)
    monkeypatch.setattr(ep, "tokenizer", lambda cfg: types.SimpleNamespace(eos_token_id=0))
    monkeypatch.setattr("poros.ends.turn_end", lambda tok: None)
    monkeypatch.setattr(ep, "rows", lambda *a, **k: types.SimpleNamespace(
        data=types.SimpleNamespace(rows=1)))
    monkeypatch.setattr(ep, "loop_rows", lambda *a, **k: types.SimpleNamespace(rows=1))
    monkeypatch.setattr(ep, "read_loop_rows", lambda *a, **k: None)
    monkeypatch.setattr(ep, "engine", lambda cfg, out, say: engine)

    def scored(*a, **k):
        said.append(("scored",))
        raise _Scored

    monkeypatch.setattr(ep, "score", scored)
    monkeypatch.setattr(ep, "score_loop", scored)
    return said


@pytest.mark.parametrize("loop", [False, True], ids=["rows", "engine_loop"])
def test_the_runs_compute_is_applied_before_the_base_is_scored(order, monkeypatch, tmp_path,
                                                                loop):
    monkeypatch.setattr(ep, "on_engine_loop", lambda r: loop)
    run = types.SimpleNamespace(id="r1", output_dir=str(tmp_path))
    ctx = types.SimpleNamespace(unified=False)
    with pytest.raises(_Scored):
        ev.score(run, tmp_path / "checkpoint-4", ctx)
    assert order == [("kept", str(tmp_path / "checkpoint-4"), False), ("scored",)]


def test_the_eval_rebuilds_both_settings_from_the_run():
    assert "memory_efficient_attention" in ep.KEPT and "chunked_softcap_loss" in ep.KEPT


def test_the_eval_rebuilds_the_run_head_setting_too():
    """A run's explicit chunked_head reaches the eval's rebuilt config (KEPT), before
    as_trained applies the record; an unset one is not saved (the serializer drops it) and so
    stays unset."""
    assert "chunked_head" in ep.KEPT
