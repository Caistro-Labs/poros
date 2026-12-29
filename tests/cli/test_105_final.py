"""The 1.0.5 candidate's last review findings, one test each."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from poros.core.config import PorosConfig

REAL = Path(__file__).parents[1] / "metal" / "real_configs"


def test_pairs_eval_keeps_one_baseline_per_field(tmp_path):
    """DPO from an SFT run: the base's preferences and margin are the adapter-off pass's, never
    the parent's cached ones; both losses are against that reference; improved is over the
    base's margin, as the schema says."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from poros.cli.verbs import evaluate_pass as ep

    ref = tmp_path / "ref.pt"
    torch.save(torch.tensor([[-1.0, -5.0]] * 2), ref)  # the parent: chosen by 4
    base = ep.Side(seq=[(-3.0, -2.0)] * 2)  # the adapter off: the rejected one, by 1
    run = ep.Side(seq=[(-2.0, -2.5)] * 2)  # the run: chosen by 0.5
    rows = ep.Rows(data=types.SimpleNamespace(pairs=True), shape="pairs", source="trained",
                   total=2, path="p.jsonl", reference=ref)
    out = ep.numbers(base, run, rows, beta=0.1)
    assert (out["base"]["prefers"], out["base"]["margin"]) == (0, pytest.approx(-1.0))
    assert (out["trained"]["prefers"], out["trained"]["margin"]) == (2, pytest.approx(0.5))
    assert out["improved"] == 2  # 0.5 over the base's -1, though under the parent's 4
    for name, m in (("base", 0.1 * ((-3 + 1) - (-2 + 5))),
                    ("trained", 0.1 * ((-2 + 1) - (-2.5 + 5)))):
        assert out[name]["loss"] == pytest.approx(float(-F.logsigmoid(torch.tensor(m))))
    rows.reference = None  # no cached reference: the base is it, and its loss is log 2
    out = ep.numbers(base, run, rows, beta=0.1)
    assert out["base"]["loss"] == pytest.approx(0.6931, abs=1e-4) and out["improved"] == 2


def test_an_overwrite_clears_the_old_runs_cached_reference(tmp_path):
    """A replaced run's reference/ cache would be the new run's DPO reference, and its eval's."""
    from poros.cli.verbs.train_run import _clear_previous

    (tmp_path / "reference").mkdir()
    (tmp_path / "reference" / "0123456789abcdef.pt").write_bytes(b"old")
    _clear_previous(tmp_path)
    assert not (tmp_path / "reference").exists()


def test_a_saved_recipe_keeps_bracketed_target_modules():
    """lora_target_modules=[q_proj,v_proj], as train read it: two names, not a dropped string."""
    from poros.recipes import rules

    got = rules.from_run("Qwen/Qwen3-30B-A3B", {"lora_target_modules": "[q_proj,v_proj]"},
                         {"recipe": "SFT"}, [], "chats")
    assert got["settings"]["lora_target_modules"] == ["q_proj", "v_proj"]


def test_a_name_this_moe_model_lacks_is_refused_at_the_check(monkeypatch):
    """Mixtral has no gate_proj outside its experts: refused before the load, not at it; experts
    alone or unset never build the model to ask."""
    pytest.importorskip("transformers")
    from poros.moe import arch
    from poros.plan import configs
    from poros.preflight.start import moe_settings_refusal

    raw = json.loads((REAL / "mixtral_8x7b.json").read_text())
    monkeypatch.setattr(configs, "read_model_config", lambda *a, **k: raw)

    def cfg(targets):
        return PorosConfig(model_name_or_path="mistralai/Mixtral-8x7B-v0.1", dataset="synthetic",
                           lora_target_modules=targets)

    err = moe_settings_refusal(cfg("gate_proj"), False)
    assert err is not None and "'gate_proj'" in err.info.message
    assert moe_settings_refusal(cfg(["q_proj", "experts"]), False) is None
    monkeypatch.setattr(arch, "targets_of", lambda *a: pytest.fail("built a model"))
    for targets in (None, "experts", ["experts"]):
        assert moe_settings_refusal(cfg(targets), False) is None


def test_a_continue_out_of_memory_on_the_fast_path_offers_no_setting_it_refuses(monkeypatch):
    """`poros runs continue` refuses path=: its screen and its JSON hint say to free GPU memory
    or start a new sequential run from the adapter, never retry with path=sequential."""
    import typer

    from poros.cli import train_cmd
    from poros.core.errors import PorosOOMError

    seen = {}
    monkeypatch.setattr(train_cmd, "error_screen", lambda *a, **k: seen.update(k) or [])
    monkeypatch.setattr(train_cmd, "out", lambda lines: None)
    monkeypatch.setattr(train_cmd.term, "current_argv",
                        lambda: ["runs", "continue", "1215-0900-ab12", "--more", "10"])
    cfg = types.SimpleNamespace(block_size=None, max_seq_length=2048)
    st = types.SimpleNamespace(step=3, vram_peak_gb=20.0, card_gb=24.0)
    exc = PorosOOMError(seq_len=2048, moe_path="fast", resumed=True)
    with pytest.raises(typer.Exit):
        train_cmd._oom(exc, cfg, "poros train Qwen/Qwen3-30B-A3B --data c.jsonl path=fast", st,
                       lambda e: None)
    assert seen["fix"] is None  # before: Retry with path=sequential, which continue refuses
    from poros.core.errors import OOM_MOE_CONTINUED

    assert seen["context"][-1] == OOM_MOE_CONTINUED
    assert exc.info.remediation == OOM_MOE_CONTINUED and exc.info.fix == {}


def test_the_settings_list_offers_a_looped_decoder_no_target_modules():
    """Inkling 2 Mini takes no lora_target_modules (start.py refuses any): no row offers one."""
    from poros.cli import sheets

    def offered(model_type):
        a = types.SimpleNamespace(plan=types.SimpleNamespace(entry="moe", path=None,
                                                             model_type=model_type),
                                  preset={}, config={}, shape=None, steps=0)
        return {o.value for o in sheets._more_options({}, a)()}

    assert "lora_target_modules=" in offered("qwen3_moe")
    assert "lora_target_modules=" not in offered("inkling2_loop")
