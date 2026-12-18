"""poros train's resume of a run that trained on the linear-attention kernel, before the pre-run
check and so before any download or load: with path unset, the path the checkpoint's run trained
on (its ran_path) is taken as set, with a reason (path_reason), so the check judges that path on
this card and refuses it rather than move it, and its refusal names the two ways on; a path set
on the other kind (sequential against efficient or fast) is refused there, in the trainer's own
words. Every other checkpoint (the reference, the windowed path, none recorded, a 1.0.0 one, one
saved before its first update) changes nothing. The trainer's check at its load stays."""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from poros.core import compute as core
from poros.core.config import PorosConfig, recorded_config
from poros.core.errors import PorosConfigError, PorosVramError
from poros.preflight.resume import adopt_kernel_path

ENV = core.LINEAR_ATTENTION_ENV
MODEL = "Qwen/Qwen3.8-27B"
ADOPTED = core.LINEAR_ATTENTION_PATH_ADOPTED
REFUSED = core.LINEAR_ATTENTION_PATH_RESUME_REFUSED


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _checkpoint(root: Path, *, mode="kernel", ran_path="efficient", data=None) -> Path:
    """A run folder's checkpoint-3 whose poros_config.json recorded ``mode`` (None: none, as an
    unset run's or a 1.0.0 one) and ``ran_path`` (None: saved before its first update)."""
    cfg = PorosConfig(model_name_or_path=MODEL, dataset=str(data or root / "train.jsonl"),
                      output_dir=str(root / "out"), path="efficient")
    said = recorded_config(cfg)
    said["ran_compute"] = {"fused_compute": True}
    if mode is not None:
        said["ran_compute"].update(linear_attention=mode, linear_attention_reason="asked")
    said["ran_path"] = ran_path
    if ran_path is None:
        said.pop("ran_path")
    ckpt = root / "out" / "checkpoint-3"
    ckpt.mkdir(parents=True)
    (ckpt / "poros_config.json").write_text(json.dumps(said))
    return ckpt


def _cfg(**kw):
    return PorosConfig(model_name_or_path=MODEL, dataset="x.jsonl", **kw)


# -- the step itself -----------------------------------------------------------------------------


@pytest.mark.parametrize("ran", ["efficient", "fast", "sequential"])
def test_path_unset_takes_the_recorded_path_with_a_reason(tmp_path, ran):
    cfg = _cfg()
    assert adopt_kernel_path(str(_checkpoint(tmp_path, ran_path=ran)), cfg) == ran
    assert cfg.path == ran and cfg.path_reason == ADOPTED.format(path=ran)
    assert ADOPTED.format(path=ran) == (f"kept path {ran} from the checkpoint because the "
                                        "kernel gives different results on sequential vs "
                                        "efficient or fast")
    assert not cfg.path_decided  # taken as set: the check judges it, never moves it
    assert cfg._kernel_path == ran
    assert recorded_config(cfg)["path_reason"] == ADOPTED.format(path=ran)


@pytest.mark.parametrize("ran, given", [("efficient", "sequential"), ("fast", "sequential"),
                                        ("sequential", "efficient"), ("sequential", "fast")])
def test_a_path_set_on_the_other_kind_is_refused_in_the_trainers_words(tmp_path, ran, given):
    cfg = _cfg(path=given)
    with pytest.raises(PorosConfigError) as raised:
        adopt_kernel_path(str(_checkpoint(tmp_path, ran_path=ran)), cfg)
    assert raised.value.info.message == REFUSED.format(ran=ran, now=given)
    assert raised.value.info.remediation == core.LINEAR_ATTENTION_PATH_RESUME_REMEDY.format(
        ran=ran)
    assert cfg.path == given and cfg.path_reason is None


@pytest.mark.parametrize("ran, given", [("efficient", "fast"), ("fast", "efficient"),
                                        ("efficient", "efficient"),
                                        ("sequential", "sequential")])
def test_a_path_set_on_the_same_kind_stays(tmp_path, ran, given):
    cfg = _cfg(path=given)
    assert adopt_kernel_path(str(_checkpoint(tmp_path, ran_path=ran)), cfg) is None
    assert (cfg.path, cfg.path_reason, cfg._kernel_path) == (given, None, None)


@pytest.mark.parametrize("mode, ran", [("reference", "efficient"), ("windowed", "efficient"),
                                       (None, "efficient"), ("kernel", None)])
@pytest.mark.parametrize("given", [None, "sequential"])
def test_every_other_checkpoint_changes_nothing(tmp_path, mode, ran, given):
    cfg = _cfg(**({"path": given} if given else {}))
    before = cfg.model_dump()
    assert adopt_kernel_path(str(_checkpoint(tmp_path, mode=mode, ran_path=ran)), cfg) is None
    assert cfg.model_dump() == before and cfg._kernel_path is None


def test_a_checkpoint_without_a_readable_record_and_a_new_run_change_nothing(tmp_path):
    cfg = _cfg()
    bare = tmp_path / "bare"
    bare.mkdir()
    assert adopt_kernel_path(str(bare), cfg) is None
    (bare / "poros_config.json").write_text("{not json")
    assert adopt_kernel_path(str(bare), cfg) is None
    (bare / "poros_config.json").write_text(json.dumps({"ran_path": "efficient",
                                                         "ran_compute": None}))
    assert adopt_kernel_path(str(bare), cfg) is None
    assert adopt_kernel_path(None, cfg) is None
    assert cfg.path is None


# -- through poros train --resume-from -----------------------------------------------------------


class _Gated(Exception):
    """The pre-run check was reached."""


gated_cfg: list = []  # the configs the pre-run check was given, newest last


def _resume(tmp_path, monkeypatch, *, mode="kernel", ran_path="efficient", path=None,
            path_flag=None, field=None):
    """`poros train run.yaml --resume-from <checkpoint>` on a CUDA host where every architecture
    read, Hub call and load is recorded; the pre-run check records what it was given."""
    pytest.importorskip("torch")
    from typer.testing import CliRunner

    from poros.cli import main
    from poros.cli.commands import train as cli_commands_train
    from poros.preflight import command
    from tests.cli.test_linear_attention_early import _host

    calls = _host(monkeypatch, "qwen3_5")
    gated: list = []

    def gate(cfg, mt, force, **kw):
        calls.append("plan_gate")
        gated.append((cfg.path, cfg.path_reason, cfg.path_decided))
        gated_cfg.append(cfg)
        raise _Gated

    monkeypatch.setattr(cli_commands_train, "_plan_gate", gate)
    # the checkpoint's own checks (its update rule, its data, its base) pass: a real resume's
    monkeypatch.setattr(command, "resume_refusal", lambda *a, **k: None)
    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "a fine row"}\n')
    ckpt = _checkpoint(tmp_path, mode=mode, ran_path=ran_path, data=data)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"model_name_or_path: {MODEL}\ndataset: {data}\n"
                   f"output_dir: {tmp_path / 'out'}\n" + (f"path: {path}\n" if path else "")
                   + (f"linear_attention: {field}\n" if field else ""))
    argv = ["train", str(cfg), "--resume-from", str(ckpt), "--json",
            *(["--path", path_flag] if path_flag else [])]
    res = CliRunner().invoke(main.app, argv)
    return calls, gated, res


def _error(res) -> dict:
    line = next(x for x in res.output.splitlines() if x.startswith('{"schema":"poros.error'))
    return json.loads(line)["error"]


@pytest.mark.parametrize("ran", ["efficient", "sequential"])
def test_the_check_judges_the_recorded_path(tmp_path, monkeypatch, recipe_configs_cached, ran):
    calls, gated, res = _resume(tmp_path, monkeypatch, ran_path=ran)
    assert gated == [(ran, ADOPTED.format(path=ran), False)], res.output
    assert "from_pretrained" not in calls  # the check came first
    resolved = json.loads((tmp_path / "out" / "config.resolved.json").read_text())
    assert (resolved["path"], resolved["path_reason"]) == (ran, ADOPTED.format(path=ran))


@pytest.mark.parametrize("how", ["config", "flag"])
def test_a_path_set_on_the_other_kind_is_refused_before_the_check(tmp_path, monkeypatch,
                                                                  recipe_configs_cached, how):
    kw = {"path": "sequential"} if how == "config" else {"path_flag": "sequential"}
    calls, gated, res = _resume(tmp_path, monkeypatch, **kw)
    assert res.exit_code == 2, res.output
    err = _error(res)
    assert err["code"] == "E_CONFIG"
    assert err["message"] == REFUSED.format(ran="efficient", now="sequential")
    assert "path=efficient" in err["hint"] and "--from" in err["hint"]
    assert gated == [] and "from_pretrained" not in calls
    assert "resolve_model_type" not in calls  # before the architecture is read


def test_a_resume_with_the_field_and_variable_different_is_not_refused(tmp_path, monkeypatch,
                                                                       recipe_configs_cached):
    """A resume runs its checkpoint's recorded mode whatever linear_attention and the variable
    say: no refusal at the start; it goes to the check on the recorded path."""
    monkeypatch.setenv(ENV, "reference")
    calls, gated, res = _resume(tmp_path, monkeypatch, field="kernel")
    assert gated == [("efficient", ADOPTED.format(path="efficient"), False)], res.output
    assert "linear_attention is set to" not in res.output


def test_a_path_set_on_the_same_kind_goes_to_the_check_as_set(tmp_path, monkeypatch,
                                                              recipe_configs_cached):
    calls, gated, res = _resume(tmp_path, monkeypatch, path_flag="fast")
    assert gated == [("fast", None, False)], res.output


@pytest.mark.parametrize("mode, ran", [("reference", "efficient"), ("windowed", "efficient"),
                                       (None, "efficient"), ("kernel", None)])
def test_every_other_checkpoint_goes_to_the_check_with_path_unset(tmp_path, monkeypatch,
                                                                  recipe_configs_cached, mode,
                                                                  ran):
    calls, gated, res = _resume(tmp_path, monkeypatch, mode=mode, ran_path=ran)
    assert gated == [(None, None, False)], res.output
    resolved = json.loads((tmp_path / "out" / "config.resolved.json").read_text())
    assert resolved.get("path") is None and resolved.get("path_reason") is None


# -- the check's memory refusal of that path -----------------------------------------------------


def _refused(monkeypatch, cfg, err):
    from poros.cli import contract
    from poros.cli.commands import train as cli_commands_train

    monkeypatch.setattr(cli_commands_train, "_ui", lambda: (types.SimpleNamespace(
        print=lambda lines: None), None, 100))
    said = []

    def refused(r):
        said.append(r)
        raise _Gated

    monkeypatch.setattr(contract, "refused", refused)
    p = types.SimpleNamespace(warnings=[], gpu=None)
    fit = types.SimpleNamespace(p=p, path=None, offload=None, inputs=None, block=None, cap=None,
                                host_warning=None, note=None, warning=None, vram=err, host=None)
    with pytest.raises(_Gated):
        cli_commands_train._tell_fit(cfg, fit, False)
    return said[0]


def test_the_memory_refusal_of_the_recorded_path_names_the_two_ways_on(monkeypatch):
    err = PorosVramError(MODEL, "RTX 4090", "past the card", "block_size: 1 is not refused")
    cfg = _cfg()
    cfg.path, cfg.path_reason, cfg._kernel_path = "efficient", ADOPTED.format(
        path="efficient"), "efficient"
    r = _refused(monkeypatch, cfg, err)
    assert r.code == "E_OOM_PREDICTED"
    assert r.fix.startswith(core.LINEAR_ATTENTION_PATH_ADOPTED_FIX.format(path="efficient"))
    assert "Free GPU memory" in r.fix and "--from" in r.fix
    assert "linear_attention=reference and POROS_LINEAR_ATTENTION unset" in r.fix
    assert "block_size: 1" in r.fix and "--force trains anyway" in r.fix  # the check's own


def test_any_other_runs_memory_refusal_is_as_it_was(monkeypatch):
    from poros.cli.sheets.fit import refusal_of

    err = PorosVramError(MODEL, "RTX 4090", "past the card", "block_size: 1 is not refused")
    r = _refused(monkeypatch, _cfg(path="efficient"), err)
    assert r.fix == refusal_of(err).fix


# -- a fast checkpoint past this GPU's memory: efficient, once ----------------------------------


def _gate_with(monkeypatch, refused_paths):
    """poros train's pre-run check (_plan_gate) on a simulated card whose check refuses each of
    ``refused_paths`` for GPU memory and passes any other; the checks made, in order."""
    from poros.cli import contract
    from poros.cli.commands import train as cli_commands_train
    from poros.preflight import fit as preflight_fit

    seen: list = []

    def check(at, here, as_runs=None, **kw):
        seen.append(at.path)
        err = (PorosVramError(MODEL, "RTX 4090", "past the card", "")
               if at.path in refused_paths else None)
        return types.SimpleNamespace(
            p=types.SimpleNamespace(warnings=[], gpu=None), path=None, offload=None, inputs=None,
            block=None, cap=None, host_warning=None, note=None, warning=None, vram=err, host=None)

    monkeypatch.setattr(preflight_fit, "check", check)
    monkeypatch.setattr(preflight_fit, "planner_here", lambda *a, **k: object())
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: None)
    monkeypatch.setattr(cli_commands_train, "_at_data_length",
                        lambda c, tokens_from=None: (c.model_copy(deep=True), "config"))
    monkeypatch.setattr(cli_commands_train, "_proof", lambda *a, **k: (None, None))
    monkeypatch.setattr(cli_commands_train, "_ui", lambda: (types.SimpleNamespace(
        print=lambda lines: None), None, 100))
    refused: list = []

    def refuse(r):
        refused.append(r)
        raise _Gated

    monkeypatch.setattr(contract, "refused", refuse)
    return seen, refused


def _adopted(tmp_path, ran):
    cfg = _cfg(max_seq_length=2048)
    adopt_kernel_path(str(_checkpoint(tmp_path, ran_path=ran)), cfg)
    return cfg


def test_fast_past_this_gpu_resumes_on_efficient(tmp_path, monkeypatch):
    from poros.cli.commands import train as cli_commands_train

    seen, refused = _gate_with(monkeypatch, {"fast"})
    cfg = _adopted(tmp_path, "fast")
    cli_commands_train._plan_gate(cfg, "qwen3_5", False)
    assert seen == ["fast", "efficient"] and refused == []
    assert cfg.path == "efficient" and not cfg.path_decided
    assert cfg.path_reason == core.LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT
    assert cfg._kernel_path == "efficient"


def test_fast_and_efficient_both_past_this_gpu_refuse_on_fast(tmp_path, monkeypatch):
    from poros.cli.commands import train as cli_commands_train

    seen, refused = _gate_with(monkeypatch, {"fast", "efficient"})
    cfg = _adopted(tmp_path, "fast")
    with pytest.raises(_Gated):
        cli_commands_train._plan_gate(cfg, "qwen3_5", False)
    assert seen == ["fast", "efficient"]
    assert cfg.path == "fast" and cfg.path_reason == ADOPTED.format(path="fast")
    assert refused[0].fix.startswith(core.LINEAR_ATTENTION_PATH_ADOPTED_FIX.format(path="fast"))


def test_efficient_past_this_gpu_never_tries_fast(tmp_path, monkeypatch):
    from poros.cli.commands import train as cli_commands_train

    seen, refused = _gate_with(monkeypatch, {"efficient"})
    cfg = _adopted(tmp_path, "efficient")
    with pytest.raises(_Gated):
        cli_commands_train._plan_gate(cfg, "qwen3_5", False)
    assert seen == ["efficient"] and cfg.path == "efficient"


@pytest.mark.parametrize("given", ["fast", None])
def test_any_other_runs_fast_refusal_is_not_moved(tmp_path, monkeypatch, given):
    """fast set by the person (no kernel checkpoint), or a resume of a checkpoint that recorded
    no kernel: refused as before, nothing tried."""
    from poros.cli.commands import train as cli_commands_train

    seen, refused = _gate_with(monkeypatch, {"fast"})
    cfg = _cfg(path="fast", max_seq_length=2048)
    if given is None:  # a reference checkpoint's resume with fast set
        adopt_kernel_path(str(_checkpoint(tmp_path, mode="reference", ran_path="fast")), cfg)
    with pytest.raises(_Gated):
        cli_commands_train._plan_gate(cfg, "qwen3_5", False)
    assert seen == ["fast"] and cfg.path == "fast"


@pytest.mark.parametrize("mode", ["kernel", "reference", None])
def test_no_resume_gets_the_linear_attention_note(tmp_path, monkeypatch, recipe_configs_cached,
                                                  mode):
    """poros train --resume-from of a kernel, reference or 1.0.0 (no mode recorded) checkpoint:
    the config the check plans carries the resume (resumed_compute), so the long-row note (for
    new runs) is not said."""
    calls, gated, res = _resume(tmp_path, monkeypatch, mode=mode)
    assert gated, res.output
    assert gated_cfg[-1]._resumed_linear_attention["mode"] == (mode or "")
    assert gated_cfg[-1].max_seq_length >= core.LINEAR_ATTENTION_HINT_MIN  # long enough for it
    assert core.linear_attention_hint(gated_cfg[-1], model_type="qwen3_5", cuda=True) is None


def test_efficient_starts_clean_of_fasts_own_fallbacks(tmp_path, monkeypatch):
    """The check refuses fast only after lowering block_size and moving the tables to host RAM;
    efficient passes at block 4 with nothing moved: the resume trains efficient with none of
    fast's fallbacks or their reasons."""
    from poros.cli.commands import train as cli_commands_train
    from poros.preflight import fit as preflight_fit

    seen, refused = _gate_with(monkeypatch, {"fast"})
    stub = preflight_fit.check

    def check(at, here, as_runs=None, **kw):
        if at.path == "fast":  # fast's own fallbacks, then refused
            assert at.block_size is None and at.offload_embeddings_and_head is None
            at.block_size, at.block_size_reason = 2, "fast: lowered"
            at.offload_embeddings_and_head, at.offload_reason = True, "fast: tables moved"
        else:  # efficient starts from the config as given
            assert (at.block_size, at.offload_embeddings_and_head) == (None, None)
            assert at.block_size_reason is None and at.offload_reason is None
        return stub(at, here, as_runs=as_runs, **kw)

    monkeypatch.setattr(preflight_fit, "check", check)
    cfg = _adopted(tmp_path, "fast")
    cli_commands_train._plan_gate(cfg, "qwen3_5", False)
    assert seen == ["fast", "efficient"] and refused == []
    assert cfg.path == "efficient"
    assert cfg.path_reason == core.LINEAR_ATTENTION_PATH_ADOPTED_EFFICIENT
    assert cfg.block_size in (None, 4) and not cfg.offload_embeddings_and_head
    assert cfg.block_size_reason is None and cfg.offload_reason is None
    assert "block_size" not in cfg.model_fields_set
    assert "offload_embeddings_and_head" not in cfg.model_fields_set
