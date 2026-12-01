"""The Inkling 2 attention's default with ``POROS_INKLING_ATTENTION`` unset (CPU stand-ins: a
CUDA device named, the card's check faked; the model on the CPU).

- A new training run on CUDA takes the fused attention where the card's check of the kernel
  passes, decided once at setup (``PorosTrainer._inkling_attention``), and its record says why
  (``mode_why``); where the check does not pass, the eager attention, the reason in
  compute_reason, never the torch tiling.
- Off CUDA (the CPU, a Mac's device), unset is eager with no check and records nothing: the
  records are those of the code before the default.
- ``eager`` forces eager, ``fused`` is as before (no default record).
- A resume keeps the mode its checkpoint recorded (none: eager), an eval takes the checkpoint's,
  a new run from an adapter takes the default, another family never reaches any of it.
- A model given the fused attention by default whose first call's check gives another path
  raises: nothing runs on the torch tiling.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tests.moe import hidden_card, require_tested_transformers  # noqa: E402

require_tested_transformers()

from poros.moe.inkling2 import attention_kernels, modeling  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402
from tests.moe.test_inkling2_attention_hook import (  # noqa: E402
    FUSED,
    _checkpoint,
    _frozen,
    _load,
    _mode,
    _trainer,
)

HEAD = tiny.CONFIG["head_dim"]


@pytest.fixture(autouse=True)
def _on_the_cpu():
    card = hidden_card()
    yield
    card.undo()


@pytest.fixture
def switch(monkeypatch):
    def set_(value):
        if value is None:
            monkeypatch.delenv(modeling.ATTENTION_ENV, raising=False)
        else:
            monkeypatch.setenv(modeling.ATTENTION_ENV, value)
        monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)

    yield set_
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)


@pytest.fixture
def card(monkeypatch):
    """The card's check, faked: ``card(passes)``; every call is listed in ``card.calls``.
    Passing, the model's calls run the torch tiling's math under the kernel's name (the CPU),
    and any call on the torch path is listed in ``card.torch_calls``."""
    attention_kernels.reset_probe_cache()
    state = SimpleNamespace(calls=[], torch_calls=[], passes=True)

    def probe(device, dtype=torch.bfloat16, head_dim=128, *, force=False):
        state.calls.append((str(device), dtype, int(head_dim)))
        if state.passes:
            return {"path": "kernel", "why": "verified"}
        return {"path": "torch", "why": "the kernel's output differs (test)"}

    real = attention_kernels.attend

    def attend(*args, path=None, **kwargs):
        if path == "torch":
            state.torch_calls.append(1)
        return real(*args, path="torch", **kwargs)

    monkeypatch.setattr(attention_kernels, "probe", probe)
    monkeypatch.setattr(attention_kernels, "attend", attend)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # a card, as far as asked
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def set_(passes):
        state.passes = passes
        return state

    set_.state = state
    yield set_
    attention_kernels.reset_probe_cache()


def _engine(tmp_path, device="cuda", for_training=True, _attention_start_known=False,
            _attention_checkpoint=None, replacing=False, decided=None, **config):
    """A trainer's setup as far as its attention: a config, a device, ``_for_training``, and
    what its construction was given (``AttentionStart``: start known, the opened checkpoint)."""
    from poros.train.trainer import AttentionStart

    cfg = SimpleNamespace(output_dir=str(tmp_path), torch_dtype="float32", ran_compute=None,
                          compute_reason=None, **config)
    return SimpleNamespace(config=cfg, device=torch.device(device), _for_training=for_training,
                           _attention_start=AttentionStart(
                               checkpoint=_attention_checkpoint,
                               start_known=_attention_start_known, replacing=replacing,
                               decided=decided))


def _choose(engine, model_type="inkling2_loop", dims=(HEAD,), checked=False):
    from poros.train.trainer import PorosTrainer

    return PorosTrainer._inkling_attention(engine, model_type, lambda: dims, checked=checked)


def _setup(engine, model, tmp_path, monkeypatch):
    """The run's model after ``_setup_moe``'s attention steps: the choice taken on its text
    models, then prepare_moe's record. Returns the run's trainer stand-in."""
    from poros.train.trainer import _inkling_text_models

    trainer = _trainer(model, tmp_path, monkeypatch)
    trainer.config.ran_compute, trainer.config.compute_reason = None, None
    texts = _inkling_text_models(model)
    choice = _choose(engine, dims=sorted({layer.self_attn.head_dim
                                          for t in texts for layer in t.layers}))
    trainer.compute.take_default_attention(choice, texts)
    trainer.compute._record_inkling_attention(model)
    return trainer, choice


def test_unset_on_cuda_with_a_passing_check_trains_fused_and_says_why(switch, card, tmp_path,
                                                                       monkeypatch):
    from poros.train.compute import ATTENTION_DEFAULT_FUSED

    switch(None)
    state = card(True)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    assert choice["mode"] == "fused" and choice["default"]["verdict"]["path"] == "kernel"
    assert state.calls == [("cuda", torch.float32, HEAD)]  # checked once, at setup
    assert _mode(m) == "fused"
    pending = trainer.config.ran_compute["inkling_attention"]
    assert pending["mode_why"] == ATTENTION_DEFAULT_FUSED and pending["path"] == "pending"
    m(input_ids=tiny.ids()).logits.sum()
    record = trainer.compute.record()["inkling_attention"]
    assert record["mode"] == "fused" and record["path"] == "kernel"
    assert record["mode_why"] == ATTENTION_DEFAULT_FUSED
    assert trainer.config.compute_reason is None and not state.torch_calls
    assert modeling.fused_attention() is False  # the process's switch is untouched


def test_the_choice_is_made_once_per_run(switch, card, tmp_path):
    """The check's arms and the run's model take one choice: a later ask does not check again,
    and a later change of the card's verdict does not move it."""
    switch(None)
    state = card(True)
    engine = _engine(tmp_path)
    first = _choose(engine)
    state.passes = False
    assert _choose(engine) is first and first["mode"] == "fused"
    assert len(state.calls) == 1


def test_unset_on_cuda_with_a_failing_check_trains_eager_with_the_reason(switch, card, tmp_path,
                                                                          monkeypatch):
    from poros.train.compute import ATTENTION_DEFAULT_EAGER

    switch(None)
    state = card(False)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    assert choice["mode"] == "eager"
    assert _mode(m) == "eager" and m.get_decoder().poros_attention is None
    assert trainer.config.compute_reason == ATTENTION_DEFAULT_EAGER.format(
        why="the kernel's output differs (test)")
    assert "inkling_attention" not in (trainer.config.ran_compute or {})
    m(input_ids=tiny.ids()).logits.sum()
    assert not state.torch_calls  # never the torch tiling
    assert "inkling_attention" not in trainer.compute.record()


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_unset_off_cuda_is_eager_checks_nothing_and_records_as_before(device, switch, card,
                                                                       tmp_path, monkeypatch):
    """The CPU, and a Mac's device (whose engine never reaches this setup: _setup_moe_on_metal
    returns first): eager, no check, and the same records as with no default at all."""
    switch(None)
    state = card(True)
    m, before = _frozen(), _frozen()
    trainer, choice = _setup(_engine(tmp_path, device=device), m, tmp_path, monkeypatch)
    assert choice == {"mode": "eager", "default": {"mode": "eager", "why": None,
                                                   "verdict": None}}
    assert not state.calls
    assert _mode(m) == "eager" and m.get_decoder().poros_attention is None
    # the code before the default: prepare_moe's record on an untouched model
    old = _trainer(before, tmp_path, monkeypatch)
    old.config.ran_compute, old.config.compute_reason = None, None
    old.compute._record_inkling_attention(before)
    assert (trainer.config.ran_compute, trainer.config.compute_reason) == (
        old.config.ran_compute, old.config.compute_reason) == (None, None)
    assert trainer.compute.record() == old.compute.record()
    assert m.get_decoder().poros_attention_run == before.get_decoder().poros_attention_run


@pytest.mark.parametrize("setting", ["eager", "fused"])
def test_a_set_switch_is_as_before(setting, switch, card, tmp_path, monkeypatch):
    """eager: eager; fused: the switch's fused, as before (no default, no mode_why)."""
    switch(setting)
    state = card(True)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    assert choice == {"mode": setting, "default": None} and not state.calls
    assert _mode(m) == setting and m.get_decoder().poros_attention is None
    assert "default" not in m.get_decoder().poros_attention_run
    record = (trainer.config.ran_compute or {}).get("inkling_attention")
    if setting == "eager":
        assert record is None and trainer.config.compute_reason is None
    else:
        assert record == {"mode": "fused", "path": "pending",
                          "why": "checked at the first attention call"}


def test_resuming_an_eager_checkpoint_stays_eager(switch, card, tmp_path, monkeypatch):
    """In its folder, opened elsewhere (Run.open, --resume-from), or one written by 1.0.0 (no
    record): eager, and the card is not checked."""
    from poros.core import checkpoints

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-4", None)
    assert _choose(_engine(folder))["mode"] == "eager"
    opened = _checkpoint(tmp_path / "old" / "checkpoint-2", None)
    empty = tmp_path / "new"
    empty.mkdir()
    assert _choose(_engine(empty, _attention_checkpoint=str(opened)))["mode"] == "eager"
    unreadable = tmp_path / "broken" / "checkpoint-2"
    unreadable.mkdir(parents=True)
    assert _choose(_engine(empty, _attention_checkpoint=str(unreadable)))["mode"] == "eager"
    assert not state.calls


def test_a_resume_load_of_an_eager_checkpoint_drops_the_default(switch, card, tmp_path,
                                                                 monkeypatch):
    """A model the default made fused (a resume whose checkpoint the setup did not see), then
    the eager checkpoint loaded: eager, nothing left of the default in its records."""
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    card(True)
    m = _frozen()
    trainer, _ = _setup(_engine(tmp_path / "new"), m, tmp_path, monkeypatch)
    assert _mode(m) == "fused"
    _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / "c", None)),
                                   load_optimizer=True, load_rng=True)
    assert _mode(m) == "eager"
    assert "inkling_attention" not in (trainer.config.ran_compute or {})
    assert trainer.config.compute_reason is None


def test_a_resume_load_after_a_failed_check_says_nothing_of_the_default(switch, card, tmp_path,
                                                                         monkeypatch):
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    card(False)
    m = _frozen()
    trainer, _ = _setup(_engine(tmp_path / "new"), m, tmp_path, monkeypatch)
    assert trainer.config.compute_reason
    _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / "c", None)),
                                   load_optimizer=True, load_rng=True)
    assert _mode(m) == "eager" and trainer.config.compute_reason is None


def test_resuming_a_fused_checkpoint_stays_fused(switch, card, tmp_path, monkeypatch):
    from poros.core import checkpoints
    from poros.train.compute import ATTENTION_FUSED_RESUMED

    switch(None)
    state = card(False)  # the setup's check is not consulted: the checkpoint decides
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    folder = tmp_path / "run"
    ckpt = _checkpoint(folder / "checkpoint-4", FUSED)
    engine = _engine(folder)
    assert _choose(engine) == {"mode": "fused", "default": None} and not state.calls
    config, rc = _load(_frozen(), ckpt, monkeypatch)
    assert ATTENTION_FUSED_RESUMED in config.compute_reason
    assert "mode_why" not in config.ran_compute["inkling_attention"]


def test_a_resume_of_a_default_fused_checkpoint_stays_fused(switch, card, tmp_path, monkeypatch):
    from poros.core import checkpoints
    from poros.train.compute import ATTENTION_DEFAULT_FUSED

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    record = {**FUSED, "mode_why": ATTENTION_DEFAULT_FUSED}
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-4", record)
    assert _choose(_engine(folder))["mode"] == "fused" and not state.calls
    m = _frozen()
    _load(m, folder / "checkpoint-4", monkeypatch)
    assert _mode(m) == "fused"


@pytest.mark.parametrize("recorded", [True, False])
def test_an_eval_takes_the_checkpoint_s_attention(recorded, switch, card, tmp_path,
                                                  monkeypatch):
    """An evaluation's engine takes no default (eager at setup, no check), then the adapter's
    checkpoint's attention before the base's pass."""
    from poros.cli.verbs import evaluate_pass as ep

    switch(None)
    state = card(True)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path, for_training=False), m, tmp_path, monkeypatch)
    assert choice["mode"] == "eager" and not state.calls and _mode(m) == "eager"
    ep.attention_of(trainer, _checkpoint(tmp_path / "c", FUSED if recorded else None))
    assert _mode(m) == ("fused" if recorded else "eager")
    assert "mode_why" not in (trainer.config.ran_compute or {}).get("inkling_attention", {})


def test_an_eval_of_an_eager_checkpoint_on_a_default_fused_model_is_eager(switch, card,
                                                                           tmp_path,
                                                                           monkeypatch):
    from poros.cli.verbs import evaluate_pass as ep

    switch(None)
    card(True)
    m = _frozen()
    trainer, _ = _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    ep.attention_of(trainer, _checkpoint(tmp_path / "c", None))
    assert _mode(m) == "eager"
    assert "inkling_attention" not in (trainer.config.ran_compute or {})


def test_a_new_run_from_an_adapter_takes_the_default(switch, card, tmp_path, monkeypatch):
    """``init_adapter`` names no checkpoint for the attention: the default decides, and the
    weights-only load of a fused or an eager adapter leaves it."""
    from poros.train.compute import ATTENTION_DEFAULT_FUSED

    switch(None)
    card(True)
    for name, record in (("fused", FUSED), ("eager", None)):
        m = _frozen()
        engine = _engine(tmp_path / f"new-{name}", init_adapter=str(tmp_path / name))
        trainer, choice = _setup(engine, m, tmp_path, monkeypatch)
        assert choice["mode"] == "fused"
        trainer._weights_only = True
        from poros.train.checkpointing import _Checkpointing

        _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / name, record)),
                                       load_optimizer=False, load_rng=False)
        assert _mode(m) == "fused"
        assert trainer.config.ran_compute["inkling_attention"]["mode_why"] == (
            ATTENTION_DEFAULT_FUSED)


def test_another_family_never_reaches_the_default(switch, card, tmp_path):
    switch(None)
    state = card(True)
    assert _choose(_engine(tmp_path), "qwen3_moe") == {"mode": "eager", "default": None}
    assert not state.calls


def test_another_family_s_model_takes_nothing(switch, card, tmp_path, monkeypatch):
    """A model with no looped decoder: take_default_attention is not called by _setup_moe (no
    text models), and given none, does nothing."""
    from poros.train.trainer import _inkling_text_models

    switch(None)
    card(True)
    model = torch.nn.Linear(2, 2)
    assert _inkling_text_models(model) == []
    trainer = _trainer(model, tmp_path, monkeypatch)
    trainer.compute.take_default_attention({"mode": "eager", "default": None}, [])
    trainer.compute._record_inkling_attention(model)
    assert trainer.config.ran_compute is None and trainer.config.compute_reason is None


def test_a_default_fused_model_never_runs_the_torch_tiling(switch, card, tmp_path, monkeypatch):
    """Fused by default at setup, then the first call's check gives the torch tiling (another
    dtype than the setup checked, say): the call raises, nothing ran on the torch tiling."""
    switch(None)
    state = card(True)
    m = _frozen()
    _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    state.passes = False
    attention_kernels.reset_probe_cache()
    with pytest.raises(ValueError, match="chosen by default"):
        m(input_ids=tiny.ids()).logits.sum()
    assert not state.torch_calls
    assert m.get_decoder().poros_attention_run["verdict"] is None


def test_the_check_before_the_load_probes_the_head_sizes_the_layers_use():
    """From the resolved layer_types, as the model builds its layers: a size no layer uses is
    never probed."""
    assert modeling.config_head_dims(None) == (128,)
    assert modeling.config_head_dims({"head_dim": 96, "swa_head_dim": 128}) == (96, 128)
    wrapped = {"model_type": "inkling2_loop", "text_config": {"head_dim": 64}}
    assert modeling.config_head_dims(wrapped) == (64, 128)
    all_sliding = {"num_hidden_layers": 24, "layer_types": ["hybrid_sliding"] * 24,
                   "head_dim": 512, "swa_head_dim": 128}
    assert modeling.config_head_dims(all_sliding) == (128,)
    m = tiny.model(torch.float32)
    built = sorted({layer.self_attn.head_dim for layer in m.get_decoder().layers})
    assert list(modeling.config_head_dims(dict(tiny.CONFIG))) == built


# -- an on-card check's attention: the run's start known before its setup, or not ---------------


def _checked(identity_mode):
    return {"passed": True, "identity": {"settings": {"attention": identity_mode}}}


def test_a_bare_trainer_s_check_stays_eager_and_its_outside_eager_resume_trains(
        switch, card, tmp_path, monkeypatch):
    """A bare PorosTrainer (no poros train, no poros.Run) whose run takes the on-card check, then
    ``train(resume_from=<an eager checkpoint outside output_dir>)``: as on a8d784071, the check
    runs eager (no card check of the kernel, nothing recorded), and the resume loads and trains
    eager."""
    switch(None)
    state = card(True)
    engine = _engine(tmp_path / "new")  # _attention_start_known never set
    choice = _choose(engine, checked=True)
    assert choice == {"mode": "eager", "default": None} and not state.calls
    m = _frozen()
    config, rc = _load(m, _checkpoint(tmp_path / "outside" / "checkpoint-4", None), monkeypatch,
                       card_check=_checked(choice["mode"]))
    assert _mode(m) == "eager"
    assert config.compute_reason is None and "inkling_attention" not in (config.ran_compute or {})
    m(input_ids=tiny.ids()).logits.sum()  # it trains
    assert not state.torch_calls


def test_a_bare_trainer_s_outside_fused_resume_is_refused_as_on_a8d784071(switch, card, tmp_path,
                                                                          monkeypatch):
    """The same bare trainer resuming a FUSED checkpoint outside output_dir: its check ran eager,
    so the resume is refused before anything loads (ATTENTION_CHECK_CLASH), as on a8d784071."""
    from poros.core.errors import PorosConfigError

    switch(None)
    card(True)
    choice = _choose(_engine(tmp_path / "new"), checked=True)
    m = _frozen()
    with pytest.raises(PorosConfigError, match="check ran with eager Inkling attention"):
        _load(m, _checkpoint(tmp_path / "outside" / "checkpoint-4", FUSED), monkeypatch,
              card_check=_checked(choice["mode"]))
    assert _mode(m) == "eager"


def test_a_known_start_s_check_takes_the_default(switch, card, tmp_path):
    """poros train and poros.Run mark the start as known: the asserted new run's check (and so
    the run) takes the fused default; a resume there keeps its checkpoint's mode."""
    switch(None)
    state = card(True)
    engine = _engine(tmp_path / "new", _attention_start_known=True)
    assert _choose(engine, checked=True)["mode"] == "fused" and len(state.calls) == 1
    opened = _checkpoint(tmp_path / "old" / "checkpoint-4", None)
    engine = _engine(tmp_path / "new2", _attention_start_known=True,
                     _attention_checkpoint=str(opened))
    assert _choose(engine, checked=True) == {"mode": "eager", "default": None}
    assert len(state.calls) == 1


def test_the_cli_s_load_sets_no_attention_field_a8d784071_did_not(tmp_path, monkeypatch):
    """poros train's _load sets nothing of the attention on the config (a8d784071 set
    _attention_checkpoint there; the checkpoint now goes to the trainer as an argument)."""
    from poros.cli import train_cmd
    from poros.cli.ui import simulate
    from poros.core.config import PorosConfig
    from tests.cli.test_live_card_first_frame import _load_args

    seen = []

    def load(model, **kw):
        seen.append(dict(kw["config"].__pydantic_private__))
        raise RuntimeError("stop")

    monkeypatch.setattr(simulate.SimTrainer, "from_pretrained", staticmethod(load))
    for resume_from in (None, str(tmp_path / "ckpt")):
        _, ready = _load_args(tmp_path)
        cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
                          output_dir=str(tmp_path), max_steps=6)
        fresh = dict(cfg.__pydantic_private__)
        train_cmd._load(cfg, ready, shown_run="", resume_from=resume_from,
                        friendly_error=lambda exc: None, plan_gate=None)
        assert seen[-1] == fresh  # nothing of the attention on the config


def _create_config(tmp_path, monkeypatch, with_given=False):
    """The config Run.create hands the engine (``Run._loaded``), captured before any load."""
    from poros.core.config import PorosConfig
    from poros.train import run as run_mod

    seen = []

    class Stop(Exception):
        pass

    given = []

    def from_pretrained(model, *, config, **kw):
        seen.append(config)
        given.append(kw.get("attention"))
        raise Stop

    monkeypatch.setattr(run_mod.PorosTrainer, "from_pretrained", staticmethod(from_pretrained))
    config = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path / "new"))
    with pytest.raises(Stop):
        run_mod.Run._loaded("m", config, tokenizer=object())
    return (seen[0], given[0]) if with_given else seen[0]


def test_run_create_does_not_mark_its_start_known(tmp_path, monkeypatch):
    """At create time nobody knows whether run.load() will bring an outside checkpoint: its
    engine is given no attention start (and its config carries none)."""
    config, given = _create_config(tmp_path, monkeypatch, with_given=True)
    assert given is None
    held = config.__pydantic_private__  # none of the looped attention's (the long-row check's
    # own _resumed_attention is the dense kernel's, not this)
    assert not {"_attention_checkpoint", "_attention_start_known", "_attention_handed",
                "_inkling_attention_mode", "_inkling_attention_choice"} & set(held)


def test_run_open_marks_its_start_known(tmp_path, monkeypatch):
    import json

    from poros.train import run as run_mod

    ckpt = _checkpoint(tmp_path / "run" / "checkpoint-4", None)
    saved = json.loads((ckpt / "poros_config.json").read_text())
    saved.update(model_name_or_path="m", output_dir=str(tmp_path / "run"))
    (ckpt / "poros_config.json").write_text(json.dumps(saved))
    seen = []

    class Stop(Exception):
        pass

    def loaded(name, config, tokenizer, attention=None):
        attention = attention or run_mod._OPEN_START.get()
        seen.append((attention.start_known, attention.checkpoint))
        raise Stop

    monkeypatch.setattr(run_mod, "_checkpoint_in", lambda path: ckpt)
    monkeypatch.setattr(run_mod.Run, "_loaded",
                        classmethod(lambda cls, *a, **k: loaded(*a, **k)))
    monkeypatch.setattr("poros.stores.recorded_store", lambda saved, given: (saved, None))
    with pytest.raises(Stop):
        run_mod.Run.open(ckpt)
    assert seen == [(True, str(ckpt))]


def test_run_create_with_a_check_keeps_eager_and_loads_an_outside_eager_checkpoint(
        switch, card, tmp_path, monkeypatch):
    """Run.create of an asserted (on-card checked) family: its check and its training eager,
    no card check of the kernel, as on a8d784071; then run.load(<an eager checkpoint outside
    output_dir>) loads and trains eager."""
    switch(None)
    state = card(True)
    config = _create_config(tmp_path, monkeypatch)
    engine = SimpleNamespace(config=config, device=torch.device("cuda"), _for_training=True)
    choice = _choose(engine, checked=True)  # no attention start given: not known
    assert choice == {"mode": "eager", "default": None} and not state.calls
    m = _frozen()
    _load(m, _checkpoint(tmp_path / "outside" / "checkpoint-4", None), monkeypatch,
          card_check=_checked(choice["mode"]))
    assert _mode(m) == "eager"
    m(input_ids=tiny.ids()).logits.sum()


def test_run_create_with_no_check_takes_the_fused_default(switch, card, tmp_path, monkeypatch):
    """A looped family with no on-card check (a validated one's stand-in): Run.create takes the
    default, the API included."""
    switch(None)
    state = card(True)
    config = _create_config(tmp_path, monkeypatch)
    engine = SimpleNamespace(config=config, device=torch.device("cuda"), _for_training=True)
    assert _choose(engine, checked=False)["mode"] == "fused" and len(state.calls) == 1


def test_the_cli_asserted_new_run_takes_the_fused_default(switch, card, tmp_path, monkeypatch):
    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)
    state = card(True)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr("poros.core.arch_registry.asserted_moe_types",
                        lambda: {"inkling2_loop"})
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"))
    got = decide_looped_attention_before_the_plan(cfg, "inkling2_loop")
    assert got["mode"] == "fused" and len(state.calls) == 1


def test_run_open_of_an_eager_checkpoint_checks_and_trains_eager(switch, card, tmp_path,
                                                                 monkeypatch):
    """Run.open names its checkpoint and marks the start known: an eager checkpoint's check runs
    eager (no card check of the kernel) and its resume trains eager."""
    switch(None)
    state = card(True)
    ckpt = _checkpoint(tmp_path / "old" / "checkpoint-4", None)
    engine = _engine(tmp_path / "old", _attention_start_known=True,
                     _attention_checkpoint=str(ckpt))
    choice = _choose(engine, checked=True)
    assert choice == {"mode": "eager", "default": None} and not state.calls
    m = _frozen()
    _load(m, ckpt, monkeypatch, card_check=_checked(choice["mode"]))
    assert _mode(m) == "eager"


def test_an_out_of_memory_in_the_setup_check_starts_eager_with_the_reason(switch, tmp_path,
                                                                           monkeypatch):
    """A nearly full card: the setup's check runs out of memory; the run starts eager, as on
    a8d784071, the reason in compute_reason, and nothing is cached."""
    from poros.train.compute import ATTENTION_DEFAULT_EAGER

    switch(None)
    attention_kernels.reset_probe_cache()

    def probe(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(attention_kernels, "probe", probe)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path), m, tmp_path, monkeypatch)
    assert choice["mode"] == "eager" and _mode(m) == "eager"
    why = modeling.ATTENTION_CHECK_OUT_OF_MEMORY.format(error="CUDA out of memory (test)")
    assert trainer.config.compute_reason == ATTENTION_DEFAULT_EAGER.format(why=why)
    assert not attention_kernels._PROBE_CACHE


# -- unreadable records, other families, the probe's memory, the fit check's order -------------


def test_an_outside_checkpoint_with_no_config_resumes_eager(switch, card, tmp_path, monkeypatch):
    """A complete checkpoint whose poros_config.json is missing: unset, it is the eager
    attention, taken as one at its load (a model the default made fused goes eager), and a
    check run in the fused attention refuses it before anything loads."""
    from poros.core.errors import PorosConfigError
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    card(True)
    m = _frozen()
    trainer, _ = _setup(_engine(tmp_path / "new", _attention_start_known=True), m, tmp_path,
                        monkeypatch)
    assert _mode(m) == "fused"
    ckpt = _checkpoint(tmp_path / "outside" / "checkpoint-4", None)
    (ckpt / "poros_config.json").unlink()
    _Checkpointing.load_checkpoint(trainer, str(ckpt), load_optimizer=True, load_rng=True)
    assert _mode(m) == "eager" and "inkling_attention" not in (trainer.config.ran_compute or {})
    m2 = _frozen()
    with pytest.raises(PorosConfigError, match="check ran with fused Inkling attention"):
        _load(m2, ckpt, monkeypatch, card_check=_checked("fused"))


def test_a_set_switch_with_no_checkpoint_config_changes_nothing(switch, card, tmp_path,
                                                                monkeypatch):
    switch("fused")
    m = _frozen()
    ckpt = _checkpoint(tmp_path / "c", None)
    (ckpt / "poros_config.json").unlink()
    config, rc = _load(m, ckpt, monkeypatch)
    assert _mode(m) == "fused" and config.compute_reason is None


def test_an_opened_checkpoint_comes_before_the_folder_s_history(switch, card, tmp_path,
                                                                monkeypatch):
    """An opened checkpoint whose record cannot be read is eager, whatever a fused checkpoint
    in output_dir recorded; readable, its own mode."""
    from poros.core import checkpoints

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-8", FUSED)
    unreadable = tmp_path / "broken" / "checkpoint-2"
    unreadable.mkdir(parents=True)
    engine = _engine(folder, _attention_checkpoint=str(unreadable))
    assert _choose(engine)["mode"] == "eager"
    eager = _checkpoint(tmp_path / "eager" / "checkpoint-2", None)
    engine = _engine(folder, _attention_checkpoint=str(eager))
    assert _choose(engine)["mode"] == "eager" and not state.calls


def test_another_family_never_reads_head_sizes(switch, card, tmp_path, monkeypatch):
    """A non-Inkling MoE family through the check: its head sizes are never asked (a per-layer
    list or a string text_config would not parse), the switch and the card never consulted."""
    switch(None)
    state = card(True)

    def odd():
        raise AssertionError("head sizes asked for another family")

    from poros.train.trainer import PorosTrainer

    engine = _engine(tmp_path, _attention_start_known=True)
    choice = PorosTrainer._inkling_attention(engine, "qwen3_moe", odd, checked=True)
    assert choice == {"mode": "eager", "default": None} and not state.calls
    assert getattr(engine, "_inkling_choice", None) is None


def test_another_family_s_on_card_check_runs_untouched(switch, card, tmp_path, monkeypatch):
    """``_check_on_card`` for a non-Inkling MoE config with odd head_dim fields: its identity
    is the eager one, as before, and nothing of the Inkling attention is read or kept."""
    from poros.core.config import PorosConfig
    from poros.moe import card_check
    from poros.train.trainer import PorosTrainer

    switch(None)
    state = card(True)
    odd = {"model_type": "qwen3_moe", "head_dim": [64, 128], "swa_head_dim": "x",
           "text_config": "not a dict"}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: odd)
    seen = {}

    def run(model_type, config, device, **kw):
        seen["ident"] = kw["ident"]
        return {"passed": True}

    monkeypatch.setattr(card_check, "_device", lambda device: "a card (stand-in)")
    monkeypatch.setattr(card_check, "reusable", lambda config, ident: None)
    monkeypatch.setattr(card_check, "run", run)
    trainer = PorosTrainer.__new__(PorosTrainer)
    trainer.config = PorosConfig(model_name_or_path="Org/Moe", output_dir=str(tmp_path))
    from poros.train.trainer import AttentionStart

    trainer._attention_start = AttentionStart(start_known=True)
    trainer.device = torch.device("cuda")
    trainer._for_training = True
    trainer._inkling_choice = None
    trainer._check_on_card("qwen3_moe", lambda *a: None, "reference", "nf4")
    want = card_check.identity(trainer.config, trainer.device, "qwen3_moe", "nf4", "reference")
    assert seen["ident"] == want and not state.calls
    assert trainer._inkling_choice is None


def test_the_setup_s_check_returns_its_scratch_before_the_card_check_samples(switch,
                                                                            monkeypatch):
    """The probe's CUDA scratch goes back to the driver (empty_cache) before default_attention
    returns, so the on-card check's sample of the driver's free memory sees it."""
    switch(None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    order = []
    monkeypatch.setattr(attention_kernels, "probe",
                        lambda *a, **k: order.append("probe") or {"path": "kernel", "why": "ok"})
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    got = modeling.default_attention("cuda", torch.bfloat16, [128])
    assert got["mode"] == "fused" and order == ["probe", "empty"]


def test_the_moe_setup_decides_the_attention_before_its_fit_check(switch, card, tmp_path,
                                                                   monkeypatch):
    """``_setup_moe`` on CUDA: the looped decoder's attention is decided before moe_on_cuda
    judges its memory, so the check sees the mode the run takes (eager after a failed check:
    the eager refusal applies); another family's fit check sees nothing."""
    import poros.preflight.start as start
    from poros.core.config import PorosConfig
    from poros.train.trainer import PorosTrainer

    switch(None)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr(start, "moe_settings_refusal", lambda *a: None)
    seen = []

    def fit(config, **kw):
        seen.append(kw.get("attention"))
        raise RuntimeError("stop")

    monkeypatch.setattr(start, "moe_on_cuda", fit)
    from poros.moe import card_check

    monkeypatch.setattr(card_check, "needed", lambda config: None)
    for passes, kind in ((False, "inkling2_loop"), (True, "inkling2_loop"), (True, "qwen3_moe")):
        card(passes)
        trainer = PorosTrainer.__new__(PorosTrainer)
        trainer.config = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path),
                                     store="ram")
        from poros.train.trainer import AttentionStart

        trainer._attention_start = AttentionStart(start_known=True)
        trainer._for_training = True
        trainer._metal, trainer.device, trainer._routed_type = False, torch.device("cuda"), kind
        trainer._routed_asserted = None
        trainer._inkling_choice = None
        trainer.compute = SimpleNamespace(moe_request=lambda: None)
        with pytest.raises(RuntimeError, match="stop"):
            trainer._setup_moe()
    assert seen == ["eager", "fused", None]


def test_poros_train_decides_before_its_plan_gate(switch, card, tmp_path, monkeypatch):
    """The function poros train calls before its plan gate returns the decision (handed to the
    trainer it builds) and keeps nothing on the config; another family: nothing read."""
    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)
    state = card(True)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    reads = []
    monkeypatch.setattr("poros.plan.configs.read_model_config",
                        lambda *a, **k: reads.append(1) or ink)
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"))
    assert decide_looped_attention_before_the_plan(cfg, "qwen3_moe") is None and not reads
    got = decide_looped_attention_before_the_plan(cfg, "inkling2_loop")
    assert got["mode"] == "fused" and len(state.calls) == 1
    fresh = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"))
    assert cfg.__pydantic_private__ == fresh.__pydantic_private__  # nothing kept on it


# -- the probe's cuBLAS workspace; a validated family end to end -------------------------------


@pytest.fixture
def determinism_kept(monkeypatch):
    """The process's determinism settings and CUBLAS_WORKSPACE_CONFIG, restored after."""
    import os

    det = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = getattr(torch.utils.deterministic, "fill_uninitialized_memory", None)
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    sdp = (torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
           torch.backends.cuda.math_sdp_enabled())
    env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(det, warn_only=warn)
    if fill is not None:
        torch.utils.deterministic.fill_uninitialized_memory = fill
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
    torch.backends.cuda.enable_flash_sdp(sdp[0])
    torch.backends.cuda.enable_mem_efficient_sdp(sdp[1])
    torch.backends.cuda.enable_math_sdp(sdp[2])
    if env is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = env


def _cublas_probe(monkeypatch, seen):
    """A stand-in for the card's check whose GEMMs need the deterministic workspace when
    deterministic algorithms are on (as CUDA's matmul does): without it, it fails as torch's
    error would, which the real probe records as a kernel failure ("torch")."""
    import os

    def probe(*a, **k):
        env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        seen.append((env, torch.are_deterministic_algorithms_enabled()))
        if torch.are_deterministic_algorithms_enabled() and env is None:
            return {"path": "torch", "why": "CUBLAS_WORKSPACE_CONFIG is not set (stand-in)"}
        return {"path": "kernel", "why": "ok"}

    attention_kernels.reset_probe_cache()
    monkeypatch.setattr(attention_kernels, "probe", probe)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


@pytest.mark.parametrize("deterministic,model_type,want", [
    (True, "inkling2_loop", ":4096:8"),
    (False, "inkling2_loop", None),
    (True, "qwen3_moe", None),
])
def test_poros_train_s_probe_runs_under_the_run_s_determinism(
        deterministic, model_type, want, switch, tmp_path, monkeypatch, determinism_kept):
    """poros train probes before from_pretrained's enforce_determinism: for a deterministic
    looped run the determinism settings (CUBLAS_WORKSPACE_CONFIG among them) are in place before
    the probe's first CUDA call; this path sets nothing for a non-deterministic config or
    another family. On 024abd603 nothing set them before this probe."""
    import os

    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)
    seen = []
    _cublas_probe(monkeypatch, seen)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr("poros.core.arch_registry.asserted_moe_types", lambda: set())
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"),
                      deterministic=deterministic)
    decide_looped_attention_before_the_plan(cfg, model_type)
    if model_type == "inkling2_loop":
        assert seen == [(want, deterministic)]
    else:
        assert not seen
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == want
    assert torch.are_deterministic_algorithms_enabled() is (want is not None)


def test_a_process_already_deterministic_gets_the_kernel_not_a_workspace_error(
        switch, tmp_path, monkeypatch, determinism_kept):
    """Deterministic algorithms already on, CUBLAS_WORKSPACE_CONFIG unset: the probe runs with
    the workspace set, so the workspace error is never recorded as a kernel failure."""
    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)
    torch.use_deterministic_algorithms(True)
    seen = []
    _cublas_probe(monkeypatch, seen)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr("poros.core.arch_registry.asserted_moe_types", lambda: set())
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"))
    got = decide_looped_attention_before_the_plan(cfg, "inkling2_loop")
    assert got["mode"] == "fused" and got["default"]["verdict"]["path"] == "kernel"


def test_a_verdict_never_crosses_a_change_of_determinism(determinism_kept):
    """The probe's cache is keyed by whether deterministic algorithms are on: a verdict taken
    before enforce_determinism is not reused after it (it checks again)."""
    attention_kernels.reset_probe_cache()
    attention_kernels.probe("cpu", torch.float32, 16)
    torch.use_deterministic_algorithms(True)
    attention_kernels.probe("cpu", torch.float32, 16)
    keys = set(attention_kernels._PROBE_CACHE)
    assert keys == {("cpu", torch.float32, 16, False), ("cpu", torch.float32, 16, True)}
    attention_kernels.reset_probe_cache()


def test_a_validated_family_s_bare_trainer_resumes_an_outside_eager_checkpoint_eager(
        switch, card, tmp_path, monkeypatch):
    """No on-card check (a validated looped family): a bare trainer takes the fused default at
    setup; train(resume_from=<an eager checkpoint outside output_dir>) then loads it, and the
    run goes on eager with nothing of the default left in its records."""
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    card(True)
    m = _frozen()
    trainer, choice = _setup(_engine(tmp_path / "new"), m, tmp_path, monkeypatch)
    assert choice["mode"] == "fused" and _mode(m) == "fused"
    _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / "outside" /
                                                            "checkpoint-4", None)),
                                   load_optimizer=True, load_rng=True)
    assert _mode(m) == "eager"
    assert "inkling_attention" not in (trainer.config.ran_compute or {})
    assert trainer.config.compute_reason is None
    m(input_ids=tiny.ids()).logits.sum()


# -- one decision per trainer construction, kept on nothing another can pick up ---------------


def _engine_on(config, *, for_training=True):
    return SimpleNamespace(config=config, device=torch.device("cuda"), _for_training=for_training)


def test_a_config_reused_for_a_second_trainer_reads_its_own_folder(switch, card, tmp_path,
                                                                     monkeypatch):
    """One PorosConfig: a bare trainer on an empty folder decides eager (its check, start not
    known); the same config pointed at a run folder holding a fused checkpoint gives a second
    trainer the fused mode its folder recorded, as on a8d784071; nothing is kept on the config.
    The same for a config reused across poros.Run instances (each builds its own trainer)."""
    from poros.core import checkpoints
    from poros.core.config import PorosConfig

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    cfg = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path / "empty"))
    fresh = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path / "empty"))
    assert _choose(_engine_on(cfg), checked=True)["mode"] == "eager"
    assert cfg.__pydantic_private__ == fresh.__pydantic_private__
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-4", FUSED)
    cfg.output_dir = str(folder)
    assert _choose(_engine_on(cfg), checked=True) == {"mode": "fused", "default": None}
    assert not state.calls


def test_one_config_for_training_then_eval_then_training_is_two_fresh_configs(
        switch, card, tmp_path, monkeypatch):
    """Train, then eval, then train on ONE config object, and a model_copy() of a decided config:
    each engine gives what a fresh config gives (an eval engine never reads or writes a
    default, nor a handed decision)."""
    from poros.core.config import PorosConfig

    switch(None)
    card(True)
    cfg = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path / "new"))
    assert _choose(_engine_on(cfg))["mode"] == "fused"
    assert _choose(_engine_on(cfg, for_training=False)) == {"mode": "eager", "default": None}
    assert _choose(_engine_on(cfg))["mode"] == "fused"
    copied = cfg.model_copy(deep=True)
    fresh = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path / "new"))
    assert copied.__pydantic_private__ == fresh.__pydantic_private__
    from poros.train.trainer import AttentionStart

    handed = {"mode": "fused", "default": {"mode": "fused", "why": "ok", "verdict": {}}}
    evaluation = SimpleNamespace(config=cfg, device=torch.device("cuda"), _for_training=False,
                                 _attention_start=AttentionStart(decided=handed))
    assert _choose(evaluation) == {"mode": "eager", "default": None}


def test_poros_train_gives_its_decision_to_the_trainer_as_an_argument(tmp_path, monkeypatch):
    """poros train's _load gives the one trainer it builds what the attention is decided from
    (AttentionStart: the decision, the --resume-from checkpoint, a known start, replacing), as
    an argument; the config carries nothing of it, before or after."""
    from poros.cli import train_cmd
    from poros.core.config import PorosConfig
    from poros.train import trainer as trainer_mod

    seen = []

    def from_pretrained(model, **kw):
        seen.append(kw.get("attention"))
        raise RuntimeError("stop")

    monkeypatch.setattr(trainer_mod.PorosTrainer, "from_pretrained", staticmethod(from_pretrained))
    decided = {"mode": "fused", "default": None}
    choice = SimpleNamespace(name="classic", label="classic", shape="text")
    for mt, resume_from, replaces in (("inkling2_loop", None, True), (None, "ck", False)):
        ready = train_cmd._Ready(choice, mt, None, False, False, "RTX 4090", 24.0, "",
                                 attention=decided if mt else None, replaces=replaces)
        cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path), max_steps=6)
        fresh = dict(cfg.__pydantic_private__)
        train_cmd._load(cfg, ready, shown_run="", resume_from=resume_from,
                        friendly_error=lambda exc: None, plan_gate=None)
        assert dict(cfg.__pydantic_private__) == fresh
    a, b = seen
    assert (a.decided, a.start_known, a.replacing, a.checkpoint) == (decided, True, True, None)
    # model type unknown before the download: still a known start, as with the files cached
    assert (b.decided, b.start_known, b.replacing, b.checkpoint) == (None, True, False, "ck")


@pytest.mark.parametrize("passes", [True, False])
def test_a_start_replacing_its_folder_decides_as_a_fresh_folder(passes, switch, card, tmp_path,
                                                                 monkeypatch):
    """poros train --overwrite of a folder holding a fused checkpoint: the decision ignores the
    folder's history, so the decision, the check's arms, the plan's figure and the mode that
    trains are one mode, the one a fresh folder gets."""
    from poros.core import checkpoints
    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)
    card(passes)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-4", FUSED)
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(folder))
    replaced = decide_looped_attention_before_the_plan(cfg, "inkling2_loop", replacing=True)
    attention_kernels.reset_probe_cache()
    fresh = decide_looped_attention_before_the_plan(
        PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "fresh")),
        "inkling2_loop")
    assert replaced["mode"] == fresh["mode"] == ("fused" if passes else "eager")
    assert replaced["default"] is not None
    # the mode that trains: the handed decision on the run's model
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    trainer.compute.take_default_attention(replaced, [m.get_decoder()])
    assert _mode(m) == replaced["mode"]


def test_a_fused_history_decision_is_the_mode_the_model_runs(switch, card, tmp_path,
                                                             monkeypatch):
    """A decision taken from the folder's history (fused) is the model's mode from setup, as the
    check's arms ran it, not the unset switch's eager."""
    switch(None)
    card(True)
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    trainer.compute.take_default_attention({"mode": "fused", "default": None},
                                           [m.get_decoder()])
    assert _mode(m) == "fused" and "default" not in m.get_decoder().poros_attention_run


def test_an_out_of_memory_check_empties_the_cache_after_its_handler(switch, monkeypatch):
    """The probe's tensors held by the error's traceback are dropped (the handler left) before
    the cache is emptied."""
    switch(None)
    order = []

    class Held:
        def __del__(self):
            order.append("freed")

    def probe(*a, **k):
        held = Held()  # noqa: F841 (held by this frame, so by the traceback)
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(attention_kernels, "probe", probe)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty"))
    got = modeling.default_attention("cuda", torch.bfloat16, [128])
    assert got["mode"] == "eager" and order == ["freed", "empty"]


def test_no_cuda_available_probes_nothing_and_touches_no_cuda(switch, tmp_path, monkeypatch):
    """CUDA not available (a CUDA-less machine, CUDA_VISIBLE_DEVICES=""): poros train's decision
    returns None for a looped and a non-looped config, and default_attention on a cuda device
    is eager with verdict None: no probe, no empty_cache, nothing kept."""
    from poros.core.config import PorosConfig
    from poros.train.trainer import decide_looped_attention_before_the_plan

    switch(None)

    def touched(*a, **k):
        raise AssertionError("torch.cuda touched")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("empty_cache", "current_device", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, touched)
    monkeypatch.setattr(attention_kernels, "probe", touched)
    monkeypatch.setattr("poros.plan.configs.read_model_config", touched)
    for mt in ("inkling2_loop", "qwen3_moe", "qwen2"):
        cfg = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path))
        assert decide_looped_attention_before_the_plan(cfg, mt) is None
        fresh = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path))
        assert cfg.__pydantic_private__ == fresh.__pydantic_private__
    assert modeling.default_attention("cuda", torch.bfloat16, [128]) == {
        "mode": "eager", "why": None, "verdict": None}


# -- poros train's order of process settings and the probe ------------------------------------


def _cuda_order(monkeypatch, card):
    """Stand-ins recording the order of poros train's CUDA-branch calls (_plan_on_cuda): the
    process settings, the card check (the probe) and the plan gate, with what it is given."""
    from poros.train import trainer as trainer_mod

    calls = []
    monkeypatch.setattr(trainer_mod, "enforce_determinism",
                        lambda **k: calls.append("enforce_determinism"))
    monkeypatch.setattr(trainer_mod, "apply_expandable_segments",
                        lambda cfg, device: calls.append("apply_expandable_segments"))
    state = card(True)
    real = attention_kernels.probe

    def probe(*a, **k):
        calls.append("probe")
        return real(*a, **k)

    monkeypatch.setattr(attention_kernels, "probe", probe)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr("poros.core.arch_registry.asserted_moe_types", lambda: set())

    def gate(c, mt, **kw):
        calls.append(("plan_gate", kw.get("attention")))

    return calls, gate, state


@pytest.mark.parametrize("deterministic", [True, False])
def test_poros_train_applies_the_process_settings_before_the_probe(
        deterministic, switch, card, tmp_path, monkeypatch):
    """A looped new run whose decision checks the card: the determinism asked for, then the
    allocator, before the probe; then the plan gate, given the decision, and the allocator
    again (a no-op once set). Nothing on the config."""
    from poros.cli import train_cmd
    from poros.core.config import PorosConfig

    switch(None)
    calls, gate, _ = _cuda_order(monkeypatch, card)
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"),
                      deterministic=deterministic)
    fresh = dict(cfg.__pydantic_private__)
    ok, decided, _ = train_cmd._plan_on_cuda(cfg, "inkling2_loop", resume_from=None,
                                          replaces=False, plan_gate=gate,
                                          friendly_error=lambda exc: None)
    assert ok and decided["mode"] == "fused"
    det = ["enforce_determinism"] if deterministic else []
    assert calls == det + ["apply_expandable_segments"] + det + [
        "probe", ("plan_gate", "fused"), "apply_expandable_segments"]
    assert dict(cfg.__pydantic_private__) == fresh


@pytest.mark.parametrize("known", ["switch-eager", "eager-checkpoint", "fused-checkpoint"])
def test_a_mode_known_without_a_probe_keeps_a8d784071_s_order(known, switch, card, tmp_path,
                                                              monkeypatch):
    """The mode known without a check (the switch, a readable --resume-from checkpoint): no
    process setting before the plan gate (a8d784071's order, so a refusal comes first and a
    later run in the process inherits nothing), and the plan gate is given the mode."""
    from poros.cli import train_cmd
    from poros.core.config import PorosConfig

    switch("eager" if known == "switch-eager" else None)
    calls, gate, state = _cuda_order(monkeypatch, card)
    ckpt = _checkpoint(tmp_path / "old" / "checkpoint-4",
                       FUSED if known == "fused-checkpoint" else None)
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"),
                      deterministic=True)
    ok, decided, _ = train_cmd._plan_on_cuda(
        cfg, "inkling2_loop", resume_from=None if known == "switch-eager" else str(ckpt),
        replaces=False, plan_gate=gate, friendly_error=lambda exc: None)
    want = "fused" if known == "fused-checkpoint" else "eager"
    assert ok and decided == {"mode": want, "default": None} and not state.calls
    assert calls == [("plan_gate", want), "apply_expandable_segments"]


@pytest.mark.parametrize("mt", ["qwen3_moe", "qwen2", None])
def test_a_non_looped_poros_train_keeps_a8d784071_s_order(mt, switch, card, tmp_path,
                                                          monkeypatch):
    """Any other model: the plan gate (given nothing), then the allocator, exactly as
    a8d784071; no determinism call, no decision, and nothing on its config."""
    from poros.cli import train_cmd
    from poros.core.config import PorosConfig

    switch(None)
    calls, gate, state = _cuda_order(monkeypatch, card)
    cfg = PorosConfig(model_name_or_path="m", output_dir=str(tmp_path), deterministic=True)
    fresh = dict(cfg.__pydantic_private__)
    assert train_cmd._plan_on_cuda(cfg, mt, resume_from=str(tmp_path / "c"), replaces=True,
                                   plan_gate=gate, friendly_error=lambda exc: None)[:2] == (
        True, None)
    assert calls == [("plan_gate", None), "apply_expandable_segments"] and not state.calls
    assert dict(cfg.__pydantic_private__) == fresh


def test_the_attention_helper_takes_head_sizes_as_a_list_or_a_callable(switch, card, tmp_path):
    """The GPU tests and the trainer's callers hand the head sizes either way (a list, as the
    first GPU tests did, or a callable): both give the same decision."""
    from poros.train.trainer import PorosTrainer

    switch(None)
    state = card(True)
    for dims in ([HEAD], lambda: [HEAD]):
        engine = _engine(tmp_path / str(len(state.calls)))
        assert PorosTrainer._inkling_attention(engine, "inkling2_loop", dims)["mode"] == "fused"
    assert len(state.calls) == 2


# -- the decision and its inputs are arguments; nothing on a config ---------------------------


def _fresh_private(tmp_path, **kw):
    from poros.core.config import PorosConfig

    return dict(PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path), **kw)
                .__pydantic_private__)


def test_a_refused_plan_leaves_the_config_as_a_fresh_one(switch, card, tmp_path, monkeypatch):
    """poros train decides fused, then its plan gate refuses (host RAM, say): the config, and
    its model_copy(), compare equal to a fresh one, so an asserted bare trainer built on it
    later checks and trains eager, as on a fresh config (c1989417c left _attention_handed)."""
    from poros.cli import train_cmd
    from poros.core.config import PorosConfig

    switch(None)
    calls, _, state = _cuda_order(monkeypatch, card)

    class Refused(Exception):
        pass

    def refuse(c, mt, **kw):
        raise Refused

    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "new"))
    with pytest.raises(Refused):
        train_cmd._plan_on_cuda(cfg, "inkling2_loop", resume_from=None, replaces=False,
                                plan_gate=refuse, friendly_error=lambda exc: None)
    assert state.calls  # it did decide (fused) before the refusal
    fresh = _fresh_private(tmp_path / "new")
    assert dict(cfg.__pydantic_private__) == fresh
    assert dict(cfg.model_copy(deep=True).__pydantic_private__) == fresh
    for config in (cfg, cfg.model_copy(deep=True)):
        engine = _engine_on(config)
        assert _choose(engine, checked=True) == {"mode": "eager", "default": None}


def test_a_copy_of_an_opened_run_s_config_starts_a_new_run_fresh(switch, card, tmp_path,
                                                                 monkeypatch):
    """Run.open on a fused checkpoint, its config copied and pointed at an empty folder, then a
    Run.create-style new run of the same asserted family: eager, as a fresh config gives
    (c1989417c's copy kept _attention_checkpoint and the new run checked and trained fused)."""
    import json

    from poros.train import run as run_mod

    switch(None)
    state = card(True)
    ckpt = _checkpoint(tmp_path / "run" / "checkpoint-4", FUSED)
    saved = json.loads((ckpt / "poros_config.json").read_text())
    saved.update(model_name_or_path="Org/Ink", output_dir=str(tmp_path / "run"))
    (ckpt / "poros_config.json").write_text(json.dumps(saved))
    opened = {}

    class Stop(Exception):
        pass

    def loaded(name, config, tokenizer, attention=None):
        opened["config"] = config
        opened["attention"] = attention or run_mod._OPEN_START.get()
        raise Stop

    monkeypatch.setattr(run_mod, "_checkpoint_in", lambda path: ckpt)
    monkeypatch.setattr(run_mod.Run, "_loaded",
                        classmethod(lambda cls, *a, **k: loaded(*a, **k)))
    monkeypatch.setattr("poros.stores.recorded_store", lambda saved, given: (saved, None))
    with pytest.raises(Stop):
        run_mod.Run.open(ckpt)
    assert opened["attention"].checkpoint == str(ckpt)  # an argument, not on the config
    copy = opened["config"].model_copy(deep=True)
    copy.output_dir = str(tmp_path / "empty")
    engine = _engine_on(copy)  # Run.create: no attention start given
    assert _choose(engine, checked=True) == {"mode": "eager", "default": None}
    assert not state.calls


@pytest.mark.parametrize("cached", [True, False])
def test_the_same_poros_train_command_gives_one_mode_cached_or_not(cached, switch, card,
                                                                    tmp_path, monkeypatch):
    """An asserted looped model, a new run replacing its folder (which holds a fused
    checkpoint): with its files cached, poros train decides before the plan gate and gives the
    trainer the decision; with its model type unknown before the download, the trainer decides,
    given a known start and the replacement by _load. Both: the default (fused here), the
    folder's history ignored. (c1989417c trained eager in the second case.)"""
    from poros.core import checkpoints
    from poros.core.config import PorosConfig
    from poros.train.trainer import AttentionStart, decide_looped_attention_before_the_plan

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr("poros.core.arch_registry.asserted_moe_types", lambda: {"inkling2_loop"})
    folder = tmp_path / "run"
    _checkpoint(folder / "checkpoint-4", None)  # an eager history the replacement ignores
    cfg = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(folder))
    decided = (decide_looped_attention_before_the_plan(cfg, "inkling2_loop", replacing=True)
               if cached else None)
    engine = SimpleNamespace(config=cfg, device=torch.device("cuda"), _for_training=True,
                             _attention_start=AttentionStart(start_known=True, replacing=True,
                                                             decided=decided))
    choice = _choose(engine, checked=True)
    assert choice["mode"] == "fused" and choice["default"] is not None
    assert len(state.calls) == 1


@pytest.mark.parametrize("case", ["base-eval-fused-folder", "older-eager-in-fused-folder",
                                  "export", "cpu-eval-of-a-cuda-folder"])
def test_an_engine_that_is_not_training_takes_nothing_at_setup(case, switch, card, tmp_path,
                                                               monkeypatch):
    """An evaluation or an export of a looped model, switch unset, its folder's newest
    checkpoint fused: its setup decides nothing and marks nothing (as a8d784071: the model runs
    the switch, eager, then whatever checkpoint it loads), records nothing; an older eager
    checkpoint it then loads stays eager (c1989417c marked the model fused at setup)."""
    from poros.core import checkpoints
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    state = card(True)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    folder = tmp_path / "run"
    older = _checkpoint(folder / "checkpoint-2", None)
    _checkpoint(folder / "checkpoint-4", FUSED)
    device = "cpu" if case == "cpu-eval-of-a-cuda-folder" else "cuda"
    m = _frozen()
    trainer = _trainer(m, folder, monkeypatch)
    trainer.config.ran_compute, trainer.config.compute_reason = None, None
    from poros.train.trainer import PorosTrainer

    engine = SimpleNamespace(config=trainer.config, device=torch.device(device),
                             _for_training=False, _routed_type="inkling2_loop")
    assert PorosTrainer._attention_models(engine, m) == []
    PorosTrainer._decide_looped_attention(engine)
    assert getattr(engine, "_inkling_choice", None) is None
    assert PorosTrainer._inkling_attention(engine, "inkling2_loop", [HEAD]) == {
        "mode": "eager", "default": None}
    trainer.compute._record_inkling_attention(m)  # prepare_moe's record: nothing, eager
    assert _mode(m) == "eager" and m.get_decoder().poros_attention is None
    assert trainer.config.ran_compute is None and not state.calls
    if case == "older-eager-in-fused-folder":
        _Checkpointing.load_checkpoint(trainer, str(older), load_optimizer=False,
                                       load_rng=False)
        assert _mode(m) == "eager"


def test_a_resume_s_length_check_judges_the_checkpoint_s_mode(switch, card, tmp_path,
                                                             monkeypatch):
    """A validated bare trainer chose fused at setup; train(resume_from=<an external eager
    checkpoint>, seq_len=8192) checks the length before the load: the check is given the
    checkpoint's eager mode (the one that will train), so the eager refusal applies."""
    from poros.train.trainer import PorosTrainer

    switch(None)
    card(True)
    engine = _engine(tmp_path / "new")
    assert _choose(engine)["mode"] == "fused"
    eager = _checkpoint(tmp_path / "outside" / "checkpoint-4", None)
    fused = _checkpoint(tmp_path / "outside2" / "checkpoint-4", FUSED)
    assert PorosTrainer._attention_for_checks(engine) == "fused"
    assert PorosTrainer._attention_for_checks(engine, str(eager)) == "eager"
    assert PorosTrainer._attention_for_checks(engine, str(fused)) == "fused"


def test_a_refusal_after_construction_leaves_the_config_as_a_fresh_one(switch, card, tmp_path,
                                                                      monkeypatch):
    """The setup decides (a trainer given a known start), then its fit check refuses: the
    config compares equal to a fresh one, private attributes included."""
    import poros.preflight.start as start
    from poros.core.config import PorosConfig
    from poros.moe import card_check
    from poros.train.trainer import AttentionStart, PorosTrainer

    switch(None)
    card(True)
    ink = {"model_type": "inkling2_loop", "text_config": dict(tiny.CONFIG)}
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: ink)
    monkeypatch.setattr(start, "moe_settings_refusal", lambda *a: None)
    monkeypatch.setattr(card_check, "needed", lambda config: None)

    class Refused(Exception):
        pass

    def refuse(config, **kw):
        assert kw["attention"] == "fused"
        raise Refused

    monkeypatch.setattr(start, "moe_on_cuda", refuse)
    trainer = PorosTrainer.__new__(PorosTrainer)
    trainer.config = PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path),
                                 store="ram")
    fresh = dict(PorosConfig(model_name_or_path="Org/Ink", output_dir=str(tmp_path),
                             store="ram").__pydantic_private__)
    trainer._attention_start = AttentionStart(start_known=True)
    trainer._for_training, trainer._inkling_choice = True, None
    trainer._metal, trainer.device, trainer._routed_type = False, torch.device("cuda"), (
        "inkling2_loop")
    trainer._routed_asserted = None
    trainer.compute = SimpleNamespace(moe_request=lambda: None)
    with pytest.raises(Refused):
        trainer._setup_moe()
    assert dict(trainer.config.__pydantic_private__) == fresh


def test_a_resume_of_a_killed_save_is_recovered_before_its_mode_is_read(switch, card, tmp_path):
    """A kill left checkpoint-9.tmp complete and checkpoint-9 absent, an earlier checkpoint
    records fused: train(resume_from=".../checkpoint-9") recovers the save before it reads the
    resume's mode (as its load does), so the length check judges fused, not an absent path's
    eager."""
    import inspect

    from poros.core import checkpoints
    from poros.train.trainer import PorosTrainer

    switch(None)
    card(True)
    folder = tmp_path / "run"
    for name in ("checkpoint-4", "checkpoint-9.tmp"):
        ckpt = _checkpoint(folder / name, FUSED)
        (ckpt / checkpoints.FORMAT_MARKER).write_text("1")
        (ckpt / checkpoints.COMPLETE_MARKER).write_text(name.split("-")[1].split(".")[0])
    engine = _engine(folder)
    assert _choose(engine)["mode"] == "fused"  # the folder's history
    target = folder / "checkpoint-9"
    assert PorosTrainer._attention_for_checks(engine, str(target)) == "eager"  # absent: eager
    checkpoints.recover_checkpoint_dirs(folder)  # what train() now runs first, for this mode
    assert target.is_dir()
    assert PorosTrainer._attention_for_checks(engine, str(target)) == "fused"
    src = inspect.getsource(PorosTrainer.train)
    assert src.index("recover_checkpoint_dirs") < src.index("self._fit_at_length(resume_from)")
