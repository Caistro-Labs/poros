"""The config field ``linear_attention``: the same switch as POROS_LINEAR_ATTENTION, set by a
config file, a ``key=value`` clause or ``poros.Run.create(..., linear_attention=...)``. The field
wins where it is set, the variable where it is not; the two set to different modes are refused.
Unset, nothing changes: no new key in the records, no kernel module imported, nothing recorded.
A resume keeps its checkpoint's mode whatever the field says, and says so as for the variable.
CPU only: a card whose probe passes stands in, nothing launches."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from poros.core import compute as core
from poros.core.config import PorosConfig, recorded_config
from poros.core.errors import PorosConfigError

ROOT = Path(__file__).resolve().parents[1]
ENV = core.LINEAR_ATTENTION_ENV


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _cfg(**kw):
    return PorosConfig(model_name_or_path="x", dataset="x.jsonl", **kw)


# -- the field -----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", core.LINEAR_ATTENTION_MODES)
def test_the_field_takes_each_mode_and_records_it(mode):
    cfg = _cfg(linear_attention=mode)
    assert cfg.linear_attention == mode
    assert recorded_config(cfg)["linear_attention"] == mode
    assert PorosConfig(**recorded_config(cfg)).linear_attention == mode  # read back


def test_a_value_none_of_the_modes_is_refused_by_the_config():
    with pytest.raises(ValueError, match="linear_attention"):
        _cfg(linear_attention="kernal")


def test_unset_the_records_hold_no_new_key():
    """As the other settings added since 1.0.0 (chunked_head, memory_efficient_attention): left
    out of poros_config.json and config.resolved.json where unset, so a 1.0.0-style run's
    records are as they were."""
    said = recorded_config(_cfg())
    assert "linear_attention" not in said
    assert "chunked_head" not in said and "memory_efficient_attention" not in said
    assert "linear_attention" not in json.loads(_cfg().model_dump_json())


def test_the_schema_lists_the_field_with_its_modes():
    prop = PorosConfig.model_json_schema()["properties"]["linear_attention"]
    assert set(prop["anyOf"][0]["enum"]) == set(core.LINEAR_ATTENTION_MODES)
    assert prop["default"] is None and "POROS_LINEAR_ATTENTION" in prop["description"]


def test_a_key_value_clause_sets_it():
    """`poros train MODEL --data FILE linear_attention=kernel`: the verb passes any config field
    through (``_config_fields``), and the config reads it as the field."""
    from poros.cli.verbs import train

    sentence = types.SimpleNamespace(clauses={
        "data": types.SimpleNamespace(value="d.jsonl"),
        "linear_attention": types.SimpleNamespace(value="kernel")})
    fields = train._config_fields(sentence)
    assert fields == {"linear_attention": "kernel"}
    assert _cfg(**fields).linear_attention == "kernel"


def test_run_create_passes_it_to_the_config(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import poros

    took = {}

    def loaded(cls, model, config, *a, **k):
        took["config"] = config
        raise RuntimeError("stop before the load")

    monkeypatch.setattr(poros.Run, "_loaded", classmethod(loaded))
    with pytest.raises(RuntimeError, match="stop before the load"):
        poros.Run.create("Qwen/Qwen3.8-27B", output_dir=str(tmp_path / "out"),
                         linear_attention="kernel")
    assert took["config"].linear_attention == "kernel"


# -- the field and the variable ------------------------------------------------------------------


def test_the_field_is_the_mode_where_the_variable_is_unset():
    assert core.linear_attention_forced(_cfg(linear_attention="kernel")) == "kernel"
    assert core.linear_attention_forced(_cfg()) is None
    assert core.linear_attention_forced(None) is None
    assert core.linear_attention_forced(types.SimpleNamespace()) is None  # no such attribute


def test_the_variable_is_the_mode_where_the_field_is_unset(monkeypatch):
    monkeypatch.setenv(ENV, " Windowed ")
    assert core.linear_attention_forced(_cfg()) == "windowed"
    assert core.linear_attention_forced() == "windowed"


def test_both_set_to_the_same_mode_go_on(monkeypatch):
    monkeypatch.setenv(ENV, "KERNEL")
    assert core.linear_attention_forced(_cfg(linear_attention="kernel")) == "kernel"


def test_both_set_to_different_modes_are_refused_naming_both(monkeypatch):
    monkeypatch.setenv(ENV, "reference")
    with pytest.raises(PorosConfigError) as raised:
        core.linear_attention_forced(_cfg(linear_attention="kernel"))
    assert raised.value.info.message == core.LINEAR_ATTENTION_CLASH.format(
        field="kernel", env=ENV, env_value="reference")
    assert "linear_attention" in raised.value.info.message and ENV in raised.value.info.message
    assert raised.value.info.remediation == core.LINEAR_ATTENTION_CLASH_FIX.format(env=ENV)


def test_a_bad_variable_is_refused_whatever_the_field_says(monkeypatch):
    monkeypatch.setenv(ENV, "kernal")
    with pytest.raises(PorosConfigError) as raised:
        core.linear_attention_forced(_cfg(linear_attention="kernel"))
    assert raised.value.info.message == core.LINEAR_ATTENTION_MODE_UNKNOWN.format(
        env=ENV, value="kernal")


def test_the_choice_says_which_set_it():
    cuda = {"model_type": "qwen3_5", "cuda": True}
    by_field = core.linear_attention_choice(_cfg(linear_attention="kernel"), forced="kernel",
                                            **cuda)
    assert (by_field.mode, by_field.reason, by_field.forced) == (
        "kernel", core.LINEAR_ATTENTION_SET_FIELD.format(mode="kernel"), True)
    by_env = core.linear_attention_choice(_cfg(), forced="kernel", **cuda)
    assert by_env.reason == core.LINEAR_ATTENTION_SET.format(mode="kernel")  # as before
    unset = core.linear_attention_choice(_cfg(), forced=None, **cuda)  # 1.0.5: the default
    assert (unset.mode, unset.reason, unset.forced) == (
        "kernel", core.LINEAR_ATTENTION_DEFAULT, False)
    no_gpu = core.linear_attention_choice(_cfg(), forced=None, model_type="qwen3_5", cuda=False)
    assert (no_gpu.mode, no_gpu.reason, no_gpu.forced) == (
        "reference", core.LINEAR_ATTENTION_NO_CUDA, False)
    moe = core.linear_attention_choice(_cfg(linear_attention="kernel"), forced="kernel",
                                       model_type="qwen3_5_moe", cuda=True)
    assert moe.mode == "reference" and moe.reason == core.LINEAR_ATTENTION_MOE_ONLY


# -- poros train: the clash refused at the start -------------------------------------------------


def _train_yaml(tmp_path, monkeypatch, *, field):
    """`poros train run.yaml` on a CUDA host where every Hub read, architecture read and load is
    recorded (tests/cli/test_linear_attention_early.py's host)."""
    pytest.importorskip("torch")
    from typer.testing import CliRunner

    from poros.cli import main
    from tests.cli.test_linear_attention_early import _host

    calls = _host(monkeypatch, "qwen3_5")
    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "a fine row"}\n')
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"model_name_or_path: Qwen/Qwen3.8-27B\ndataset: {data}\n"
                   f"output_dir: {tmp_path / 'out'}\n"
                   + (f"linear_attention: {field}\n" if field else ""))
    return calls, CliRunner().invoke(main.app, ["train", str(cfg), "--json"])


def test_poros_train_refuses_the_clash_before_any_check_fetch_or_load(tmp_path, monkeypatch):
    monkeypatch.setenv(ENV, "reference")
    calls, res = _train_yaml(tmp_path, monkeypatch, field="kernel")
    assert res.exit_code == 2, res.output
    line = next(x for x in res.output.splitlines() if x.startswith('{"schema":"poros.error'))
    err = json.loads(line)["error"]
    assert err["code"] == "E_CONFIG"
    assert err["message"] == core.LINEAR_ATTENTION_CLASH.format(field="kernel", env=ENV,
                                                                env_value="reference")
    assert calls == [] and not (tmp_path / "out").exists()


@pytest.mark.parametrize("env", [None, "kernel"])
def test_poros_train_goes_on_with_the_field_alone_or_agreeing(tmp_path, monkeypatch,
                                                              recipe_configs_cached, env):
    if env:
        monkeypatch.setenv(ENV, env)
    calls, res = _train_yaml(tmp_path, monkeypatch, field="kernel")
    assert "from_pretrained" in calls, res.output
    resolved = json.loads((tmp_path / "out" / "config.resolved.json").read_text())
    assert resolved["linear_attention"] == "kernel"


def test_poros_train_unset_records_no_new_key(tmp_path, monkeypatch, recipe_configs_cached):
    calls, res = _train_yaml(tmp_path, monkeypatch, field=None)
    assert "from_pretrained" in calls, res.output
    resolved = json.loads((tmp_path / "out" / "config.resolved.json").read_text())
    assert "linear_attention" not in resolved


# -- the trainer ---------------------------------------------------------------------------------


def _qwen3_5():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    torch.manual_seed(0)
    config = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False)
    return modeling.Qwen3_5ForCausalLM(config)


@pytest.fixture
def card(monkeypatch):
    """A CUDA card whose kernel probe passes; nothing runs a forward on it."""
    pytest.importorskip("torch")
    from poros.core import linear_attention as la

    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": True, "mode": "kernel",
                                                               "why": "probe passed"})


def _trainer(field=None, device="cuda"):
    import torch

    from poros.train.compute import RunCompute

    t = types.SimpleNamespace(
        model=_qwen3_5(), device=torch.device(device),
        config=types.SimpleNamespace(ran_compute=None, compute_reason=None, path="efficient",
                                     max_seq_length=1024, linear_attention=field))
    t.compute = RunCompute(t)
    t.compute.install_linear_attention()
    return t


def test_the_field_installs_the_kernel_and_records_why(card):
    t = _trainer("kernel")
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert t.config.ran_compute["linear_attention_reason"] == (
        core.LINEAR_ATTENTION_SET_FIELD.format(mode="kernel"))
    assert t.compute.record()["linear_attention"] == "kernel"


def test_the_field_set_to_reference_is_recorded_as_asked(card):
    """An explicit request, run or not, is recorded (as the variable's is)."""
    t = _trainer("reference")
    assert t.config.ran_compute["linear_attention"] == "reference"


def _clash_kept(caplog):
    return [r for r in caplog.records if "continues from a checkpoint, so it keeps" in
            r.getMessage()]


def test_the_trainers_setup_holds_the_clash_and_takes_the_field(card, monkeypatch, caplog):
    """At setup the trainer cannot know whether a checkpoint follows: the two set to different
    modes take the field, and the refusal waits for a new run's train(); a checkpoint taken runs
    its own mode, the clash said once."""
    monkeypatch.setenv(ENV, "windowed")
    t = _trainer("kernel")
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert str(t.compute.linear_attention_clash).startswith(
        core.LINEAR_ATTENTION_CLASH.format(field="kernel", env=ENV, env_value="windowed"))
    with caplog.at_level(logging.WARNING):
        t.compute.keep_checkpoint_linear_attention({"ran_compute": {}}, resume=True)
    assert t.compute.linear_attention_clash is None  # a checkpoint taken: its mode, no refusal
    assert t.config.ran_compute["linear_attention"] == "reference"  # recorded none: reference
    assert [r.getMessage() for r in _clash_kept(caplog)] == [
        core.LINEAR_ATTENTION_CLASH_KEPT.format(field="kernel", env=ENV, env_value="windowed",
                                                mode="reference")]


def test_a_continuation_takes_the_field_and_a_fresh_start_is_refused(monkeypatch):
    """linear_attention_forced as a continuation (fresh=False): the field, as everywhere, never a
    refusal; the checkpoint's recorded mode then decides."""
    monkeypatch.setenv(ENV, "reference")
    assert core.linear_attention_forced(_cfg(linear_attention="kernel"),
                                        fresh=False) == "kernel"
    with pytest.raises(PorosConfigError):
        core.linear_attention_forced(_cfg(linear_attention="kernel"))


# -- a fresh start refused, a continuation never -------------------------------------------------


def _qwen2_trainer(outdir, field):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tests.test_train_loop_cpu import _make_trainer, _tiny_peft_qwen2

    torch.manual_seed(0)
    model, mc = _tiny_peft_qwen2(torch)
    tr = _make_trainer(torch, model, str(outdir), max_steps=1)
    tr.config.linear_attention = field
    tr.compute.install_linear_attention()
    return tr, mc


def test_a_bare_trainers_new_run_is_refused_and_its_resume_is_not(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    from tests.test_train_loop_cpu import _loader

    first, mc = _qwen2_trainer(tmp_path / "a", None)  # nothing set: a checkpoint to resume
    first.train(_loader(torch, mc.vocab_size), steps=1, seq_len=16)
    ckpt = first._save_checkpoint()
    monkeypatch.setenv(ENV, "reference")
    fresh, _ = _qwen2_trainer(tmp_path / "b", "kernel")
    with pytest.raises(PorosConfigError, match="linear_attention is kernel and"):
        fresh.train(_loader(torch, mc.vocab_size), steps=1, seq_len=16)
    again, _ = _qwen2_trainer(tmp_path / "a", "kernel")
    metrics = again.train(_loader(torch, mc.vocab_size), steps=2, seq_len=16,
                          resume_from=str(ckpt))
    assert metrics["total_steps"] >= 1  # trained on: not refused


def test_run_create_refuses_the_clash_before_the_load(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import poros

    loaded = []
    monkeypatch.setattr(poros.Run, "_loaded", classmethod(lambda *a, **k: loaded.append(1)))
    monkeypatch.setenv(ENV, "reference")
    with pytest.raises(PorosConfigError, match="linear_attention is kernel and"):
        poros.Run.create("Qwen/Qwen3.8-27B", output_dir=str(tmp_path / "out"),
                         linear_attention="kernel")
    assert loaded == [] and not (tmp_path / "out").exists()


def _kernel_run(tmp_path, monkeypatch, field="kernel"):
    """A real kernel run's checkpoint (its config recording ``field``; None: the variable asked
    for the kernel), on path efficient."""
    pytest.importorskip("peft")
    import torch

    from poros.core import linear_attention as la
    from tests.test_linear_attention_record import _peft_qwen3_5, _save
    from tests.test_train_loop_cpu import _make_trainer

    monkeypatch.setattr(la, "supports_kernel", lambda *a, **kw: (True, "supported"))
    tr = _make_trainer(torch, _peft_qwen3_5(), str(tmp_path / "a"))
    tr.config.linear_attention, tr.config.path = field, "efficient"
    monkeypatch.setattr(tr, "device", torch.device("cuda"))
    if field is None:
        monkeypatch.setenv(ENV, "kernel")
    tr.compute.install_linear_attention()
    monkeypatch.delenv(ENV, raising=False)
    assert tr.config.ran_compute["linear_attention"] == "kernel"
    tr._ran_loop(block_major=True)
    return _save(tr, tmp_path / "a")


def _reopened(config, monkeypatch):
    """What Run.open builds, on the tiny model instead of a download: a trainer of ``config``,
    set up as a card's (the probe passes)."""
    import torch

    from poros.train.trainer import PorosTrainer
    from tests.test_linear_attention_record import _peft_qwen3_5

    tr = PorosTrainer(config)
    tr.model = _peft_qwen3_5()
    tr.device = torch.device("cpu")
    tr._adapter_backend = "peft"
    tr._setup_blockwise_training()
    monkeypatch.setattr(tr, "device", torch.device("cuda"))
    tr.compute.install_linear_attention()
    return tr


def test_run_open_of_a_kernel_run_with_the_variable_set_to_reference_keeps_the_kernel(
        tmp_path, monkeypatch, card, caplog):
    import poros

    ckpt = _kernel_run(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV, "reference")
    built = {}

    def loaded(cls, model, config, tokenizer=None, *a, **k):
        built["engine"] = _reopened(config, monkeypatch)
        return cls(built["engine"], object())

    monkeypatch.setattr(poros.Run, "_loaded", classmethod(loaded))
    with caplog.at_level(logging.WARNING):
        run = poros.Run.open(ckpt)  # not refused
    engine = built["engine"]
    assert run.config.linear_attention == "kernel"  # the field, from the run's own record
    assert engine.config.ran_compute["linear_attention"] == "kernel"
    assert engine.compute.linear_attention_clash is None
    assert [r.getMessage() for r in _clash_kept(caplog)] == [
        core.LINEAR_ATTENTION_CLASH_KEPT.format(field="kernel", env=ENV, env_value="reference",
                                                mode="kernel")]  # said once


@pytest.mark.parametrize("env", [None, "kernel"])
def test_a_resume_with_the_field_set_to_reference_keeps_the_kernel(tmp_path, monkeypatch, card,
                                                                   caplog, env):
    """A training resume (load_checkpoint) of a kernel run with linear_attention: reference: the
    kernel, with the variable's warning where the setup took the reference; never refused, the
    variable set to the other mode too."""
    from poros.core.config import config_fields

    ckpt = _kernel_run(tmp_path, monkeypatch, field=None)
    if env:
        monkeypatch.setenv(ENV, env)
    saved = config_fields(json.loads((ckpt / "poros_config.json").read_text()))
    tr = _reopened(PorosConfig(**{**saved, "linear_attention": "reference"}), monkeypatch)
    with caplog.at_level(logging.WARNING):
        tr.load_checkpoint(str(ckpt))  # a training resume
    assert tr.config.ran_compute["linear_attention"] == "kernel"
    # the setup took the field's reference (the field wins): switched back, and said
    said = "will use the gpu kernel instead of the standard implementation"
    assert said in caplog.text.lower()
    assert len(_clash_kept(caplog)) == (1 if env else 0)
    assert tr.compute.linear_attention_clash is None


@pytest.mark.parametrize("field, recorded, said", [
    ("kernel", "reference", "will switch from the kernel to reference"),
    ("reference", "kernel", "will use the gpu kernel instead of the standard implementation")])
def test_a_resume_keeps_the_checkpoints_mode_and_says_so(card, caplog, field, recorded, said):
    """The field given and not the checkpoint's: the checkpoint's mode runs, with the warning
    the variable gets for the same."""
    t = _trainer(field)
    saved = {"ran_compute": {"linear_attention": recorded, "linear_attention_reason": "asked"}}
    with caplog.at_level(logging.WARNING):
        t.compute.keep_checkpoint_linear_attention(saved, resume=True)
    assert t.config.ran_compute["linear_attention"] == recorded
    assert said in caplog.text.lower()


def test_through_a_real_checkpoint_the_field_and_its_reason_are_recorded(tmp_path, monkeypatch,
                                                                         card):
    pytest.importorskip("peft")
    import torch

    from tests.test_linear_attention_record import _peft_qwen3_5, _save
    from tests.test_train_loop_cpu import _make_trainer

    tr = _make_trainer(torch, _peft_qwen3_5(), str(tmp_path / "a"))
    tr.config.linear_attention = "kernel"
    monkeypatch.setattr(tr, "device", torch.device("cuda"))
    tr.compute.install_linear_attention()
    saved = json.loads((_save(tr, tmp_path / "a") / "poros_config.json").read_text())
    assert saved["linear_attention"] == "kernel"
    assert saved["ran_compute"]["linear_attention"] == "kernel"
    assert saved["ran_compute"]["linear_attention_reason"] == (
        core.LINEAR_ATTENTION_SET_FIELD.format(mode="kernel"))


# Unset, a real PorosConfig on a dense Qwen3.5 trainer: nothing of the kernel module imported,
# nothing recorded, and its records without the new key.
_UNSET = r"""
import json, sys, types
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5 as c, modeling_qwen3_5 as m
from poros.core.config import PorosConfig, recorded_config
from poros.train.compute import RunCompute
cfg = c.Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
    linear_num_value_heads=4, layer_types=["linear_attention", "full_attention"],
    tie_word_embeddings=False)
config = PorosConfig(model_name_or_path="x", dataset="x.jsonl", path="efficient")
t = types.SimpleNamespace(model=m.Qwen3_5ForCausalLM(cfg), device=torch.device("cpu"),
                          config=config)
t.compute = RunCompute(t)
t.compute.install_linear_attention()
assert config.ran_compute is None, config.ran_compute
assert not [k for k in t.compute.record() if k.startswith("linear_attention")]
assert "linear_attention" not in recorded_config(config)
assert "poros.core.linear_attention" not in sys.modules
print("clean")
"""


def test_unset_a_fresh_process_imports_and_records_nothing():
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")  # the child imports it
    kept = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
    done = subprocess.run([sys.executable, "-c", _UNSET], capture_output=True, text=True,
                          env={**kept, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "clean"


# A resume known before the setup (poros train --resume-from, Run.open: resumed_compute) of a
# checkpoint that ran the reference or recorded nothing, with the field or the variable saying
# kernel: decided from the checkpoint at setup, so the kernel module is never imported or probed;
# the same record and the same warning as before.
_HELD = r"""
import json, logging, sys, types
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5 as c, modeling_qwen3_5 as m
from poros.preflight.resume import resumed_compute
from poros.train import compute as tc
said = []
logging.getLogger("poros").addHandler(type("H", (logging.Handler,), {
    "emit": lambda self, r: said.append(r.getMessage())})())
mc = c.Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
    linear_num_value_heads=4, layer_types=["linear_attention", "full_attention"],
    tie_word_embeddings=False)
field, saved = json.loads(sys.argv[1]), json.loads(sys.argv[2])
config = types.SimpleNamespace(ran_compute=None, compute_reason=None, path="efficient",
                               max_seq_length=1024, linear_attention=field)
resumed_compute(config, saved)
t = types.SimpleNamespace(model=m.Qwen3_5ForCausalLM(mc), device=torch.device("cuda"),
                          config=config)
t.compute = tc.RunCompute(t)
t.compute.install_linear_attention()
t.compute.keep_checkpoint_linear_attention(saved, resume=True)
assert "poros.core.linear_attention" not in sys.modules
print(json.dumps({"ran": config.ran_compute, "said": said}))
"""


@pytest.mark.parametrize("by", ["field", "variable"])
@pytest.mark.parametrize("recorded", ["reference", None])
def test_a_reference_or_unrecorded_resume_asked_for_the_kernel_never_loads_it(by, recorded):
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")  # the child imports it
    from poros.train import compute as tc

    saved = {"ran_compute": ({"linear_attention": "reference", "linear_attention_reason": "r0"}
                             if recorded else {"fused_compute": True})}
    kept = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
    env = {**kept, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1",
           **({ENV: "kernel"} if by == "variable" else {})}
    done = subprocess.run([sys.executable, "-c", _HELD, json.dumps(
        "kernel" if by == "field" else None), json.dumps(saved)], capture_output=True, text=True,
        env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    reason = (tc.LINEAR_ATTENTION_RESUMED.format(reason="r0") if recorded
              else tc.LINEAR_ATTENTION_UNRECORDED)
    assert out["ran"]["linear_attention"] == "reference"
    assert out["ran"]["linear_attention_reason"] == reason  # as the resume records it
    assert "linear_attention_decided" not in out["ran"]
    assert out["said"] == [tc.LINEAR_ATTENTION_REVERTED.format(mode="reference", reason=reason)]


def test_resumed_compute_carries_the_checkpoints_mode():
    from poros.preflight.resume import resumed_compute

    cfg = _cfg()
    resumed_compute(cfg, {"ran_compute": {"linear_attention": "kernel",
                                          "linear_attention_reason": "asked"}})
    assert cfg._resumed_linear_attention == {"mode": "kernel", "reason": "asked", "bare": False}
    resumed_compute(cfg, None)  # a bare checkpoint: none recorded
    assert cfg._resumed_linear_attention == {"mode": "", "reason": None, "bare": True}
    assert "_resumed_linear_attention" not in json.dumps(recorded_config(cfg))  # not saved
