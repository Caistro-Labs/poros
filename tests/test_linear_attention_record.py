"""The Gated DeltaNet record through a real checkpoint: what a run writes into
``poros_config.json``'s ``ran_compute`` and what a training resume reads back from it (whether
the kernel verdict was made), on a trainer with a tiny PEFT Qwen3.5 model."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

from poros.core import compute as core  # noqa: E402
from poros.core import linear_attention as la  # noqa: E402

ENV = core.LINEAR_ATTENTION_ENV


def _peft_qwen3_5():
    from peft import LoraConfig, get_peft_model
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    torch.manual_seed(0)
    cfg = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False)
    return get_peft_model(modeling.Qwen3_5ForCausalLM(cfg), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["in_proj_qkv", "q_proj"],
        bias="none", task_type="CAUSAL_LM"))


def _trainer(outdir, monkeypatch, device="cuda"):
    from tests.test_train_loop_cpu import _make_trainer

    tr = _make_trainer(torch, _peft_qwen3_5(), str(outdir))
    # the decision as on a card (the probe passes); the tensors stay on the CPU
    monkeypatch.setattr(tr, "device", torch.device(device))
    return tr


@pytest.fixture
def card(monkeypatch):
    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": True, "mode": "kernel",
                                                               "why": "probe passed"})
    monkeypatch.setattr(la, "supports_kernel", lambda *a, **kw: (True, "supported"))

    def run(*args, **kw):  # the reference's numbers, standing in for the kernel on the CPU
        kw.pop("window_size", None)
        return la.reference_chunk_gated_delta_rule(*args, **kw)

    monkeypatch.setattr(la, "_run_kernel_unchecked", run)


def _rule(tr):
    from poros.train.compute import _base

    return getattr(_base(tr.model), "_poros_linear_attn_rule", None)


def _first_call(tr):
    """The model's first Gated DeltaNet call, through its installed rule (the layers' weights
    stream: the rule is what decides)."""
    q, k, v = (torch.randn(1, 64, 4, 8) for _ in range(3))
    g, beta = -torch.rand(1, 64, 4) * 0.1, torch.rand(1, 64, 4)
    _rule(tr)(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)
    assert _rule(tr).path == "kernel"


def _saved(ckpt):
    return json.loads((ckpt / "poros_config.json").read_text())["ran_compute"]


def _save(tr, outdir):
    from pathlib import Path

    tr.device = torch.device("cpu")  # the save's RNG: this machine's
    return Path(tr._save_checkpoint())  # what the loop writes every save_steps


@pytest.mark.parametrize("decided", [True, False], ids=["decided", "saved_before_first_call"])
def test_the_verdict_flag_goes_through_a_real_checkpoint(tmp_path, monkeypatch, card, decided):
    monkeypatch.setenv(ENV, "kernel")
    tr = _trainer(tmp_path / "a", monkeypatch)
    tr.compute.install_linear_attention()
    if decided:
        _first_call(tr)
    ckpt = _save(tr, tmp_path / "a")
    saved = _saved(ckpt)
    assert saved["linear_attention"] == "kernel"
    assert saved["linear_attention_decided"] is decided
    monkeypatch.delenv(ENV)
    back = _trainer(tmp_path / "b", monkeypatch)
    back.compute.install_linear_attention()
    assert _rule(back) is not None and _rule(back).path is None  # unset: the kernel, undecided
    back.load_checkpoint(str(ckpt))  # a training resume
    assert back.config.ran_compute["linear_attention"] == "kernel"
    assert _rule(back).path == ("kernel" if decided else None)
    assert back.config.ran_compute["linear_attention_decided"] is decided


def test_an_unset_run_on_a_card_records_the_default_kernel(tmp_path, monkeypatch, card):
    """Variable unset on a card (1.0.5): the serialized ran_compute records the kernel and why
    (the default), as the record does, so a resume or an eval takes the same arithmetic."""
    from poros.core.compute import LINEAR_ATTENTION_DEFAULT

    monkeypatch.delenv(ENV, raising=False)
    tr = _trainer(tmp_path / "a", monkeypatch)
    tr.compute.install_linear_attention()
    saved = json.loads((_save(tr, tmp_path / "a") / "poros_config.json").read_text())
    assert saved["ran_compute"]["linear_attention"] == "kernel"
    assert saved["ran_compute"]["linear_attention_reason"] == LINEAR_ATTENTION_DEFAULT
    assert tr.compute.record()["linear_attention"] == "kernel"


@pytest.mark.parametrize("mode", ["kernel", "windowed", "reference", None],
                         ids=["kernel", "windowed", "reference", "unrecorded"])
def test_an_unset_resume_restores_a_recorded_mode_and_leaves_none_where_none_was(
        tmp_path, monkeypatch, card, mode):
    """A checkpoint that recorded a mode (kernel, windowed, an explicit reference), resumed
    with the variable unset: that mode, recorded again; one without the keys (a 1.0.0 to
    1.0.4 unset run's): the reference, recorded with why (the setup's default was the kernel)."""
    if mode is not None:
        monkeypatch.setenv(ENV, mode)
    tr = _trainer(tmp_path / "a", monkeypatch)
    tr.compute.install_linear_attention()
    ckpt = _save(tr, tmp_path / "a")
    if mode is None:  # as an unset run before 1.0.5 wrote it: no Gated DeltaNet key
        cfg = json.loads((ckpt / "poros_config.json").read_text())
        cfg["ran_compute"] = {k: v for k, v in (cfg.get("ran_compute") or {}).items()
                              if not k.startswith("linear_attention")}
        (ckpt / "poros_config.json").write_text(json.dumps(cfg))
    monkeypatch.delenv(ENV, raising=False)
    back = _trainer(tmp_path / "b", monkeypatch)
    back.compute.install_linear_attention()
    back.load_checkpoint(str(ckpt))  # a training resume
    kept = {k: v for k, v in (back.config.ran_compute or {}).items()
            if k.startswith("linear_attention")}
    if mode is None:
        from poros.train.compute import LINEAR_ATTENTION_UNRECORDED

        assert back.compute.ran["linear_attention"] == "reference" and _rule(back) is None
        assert kept["linear_attention"] == "reference"
        assert kept["linear_attention_reason"] == LINEAR_ATTENTION_UNRECORDED
    else:
        assert kept["linear_attention"] == mode
        from poros.train.compute import LINEAR_ATTENTION_RESUMED

        assert kept["linear_attention_reason"].startswith(LINEAR_ATTENTION_RESUMED.split("{")[0])


def test_a_load_into_a_used_run_matches_a_fresh_reopen(tmp_path, monkeypatch, card):
    """A checkpoint saved before any forward, loaded for training into a run whose rule has
    since decided the kernel: the same state as a fresh reopen of it (undecided, both in the
    live rule and in the record)."""
    monkeypatch.setenv(ENV, "kernel")
    tr = _trainer(tmp_path / "a", monkeypatch)
    tr.compute.install_linear_attention()
    ckpt = _save(tr, tmp_path / "a")  # before any forward
    assert _saved(ckpt)["linear_attention_decided"] is False
    used = _trainer(tmp_path / "b", monkeypatch)
    used.compute.install_linear_attention()
    _first_call(used)
    assert used.config.ran_compute["linear_attention_decided"] is True
    used.load_checkpoint(str(ckpt))
    fresh = _trainer(tmp_path / "c", monkeypatch)
    fresh.compute.install_linear_attention()
    fresh.load_checkpoint(str(ckpt))
    for one in (used, fresh):
        assert _rule(one).path is None
        assert one.config.ran_compute["linear_attention_decided"] is False
        assert one.config.ran_compute["linear_attention"] == "kernel"


def _peft_27b_layout():
    """A stand-in of Qwen3.8-27B's layout: three Gated DeltaNet layers to each full attention
    layer (the 27B's 48 of 64), at toy widths."""
    from peft import LoraConfig, get_peft_model
    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    torch.manual_seed(0)
    cfg = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"]
        + ["linear_attention"] * 3 + ["full_attention"], tie_word_embeddings=False)
    return get_peft_model(modeling.Qwen3_5ForCausalLM(cfg), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["in_proj_qkv", "q_proj"],
        bias="none", task_type="CAUSAL_LM"))


def test_an_unset_27b_shaped_run_writes_what_the_head_writes(tmp_path, monkeypatch, card):
    """The variable unset, a 27B-shaped stand-in on a card: its setup event's compute record,
    its ran_compute and its saved poros_config.json are byte for byte those of the same run
    without the switch (a8d784071: no install_linear_attention at setup), but for the 1.0.5
    default's own keys (the kernel, and why)."""
    from poros.train.compute import RunCompute
    from tests.test_train_loop_cpu import _make_trainer

    monkeypatch.delenv(ENV, raising=False)
    out = tmp_path / "run"

    def run(switch):
        import shutil

        shutil.rmtree(out, ignore_errors=True)
        tr = _make_trainer(torch, _peft_27b_layout(), str(out))
        monkeypatch.setattr(tr, "device", torch.device("cuda"))
        if switch:
            tr.compute.install_linear_attention()
        tr.compute.note(fused_compute_probe="kept")  # another choice noted after it, as setup does
        keys.update(k for k in tr.compute.record() if k.startswith("linear_attention"))

        def strip(d):
            return {k: v for k, v in (d or {}).items() if not k.startswith("linear_attention")}

        record = json.dumps(strip(tr.compute.record()), sort_keys=True)
        ran = json.dumps(strip(tr.config.ran_compute), sort_keys=True)
        saved = json.loads((_save(tr, out) / "poros_config.json").read_bytes())
        saved["ran_compute"] = strip(saved.get("ran_compute"))
        saved.pop("template_date")  # each run's own start, to the second
        return record, ran, json.dumps(saved, sort_keys=True)

    keys: set = set()
    with_switch = run(True)
    assert {"linear_attention", "linear_attention_reason"} <= keys
    monkeypatch.setattr(RunCompute, "install_linear_attention", lambda self: None)
    assert with_switch == run(False)
