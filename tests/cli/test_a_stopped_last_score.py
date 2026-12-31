"""A run stopped in its last score (Ctrl-C, or out of memory), by its commands on the tiny CPU
engine: every step is trained and its last checkpoint is there, but its finished adapter is not
yet in the run's folder. `poros runs continue` puts it there, and `poros export` and `poros eval`
give what an unbroken run gives, bit for bit: a first run and one continued with --more, on both
loops."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from poros import runs
from poros.cli import app
from poros.cli.context import Context
from tests.cli.test_engine_loop_held_out import _text, home, ml  # noqa: F401  (fixtures)

SETTINGS = {"save_steps": 0, "eval_steps": 0, "block_size": 2, "deterministic": True,
            "enable_prefetch": False, "blockwise_arch_check": "off", "per_device_batch_size": 1,
            "gradient_accumulation_steps": 2, "warmup_steps": 0, "lora_dropout": 0.1,
            "learning_rate": 1e-2}


def _chats(path, n):
    path.write_text("".join(json.dumps({"messages": [
        {"role": "user", "content": f"say {i}"},
        {"role": "assistant", "content": f"{i} {i}"}]}) + "\n" for i in range(n)))
    return path


def _pairs(path, n):
    path.write_text("".join(json.dumps({"prompt": f"pick {i}", "chosen": f"yes {i}",
                                        "rejected": f"no no {i}"}) + "\n" for i in range(n)))
    return path


@pytest.fixture
def say(home, monkeypatch, capsys):  # noqa: F811
    """``say(*words)``: a command's exit code and its JSON."""
    monkeypatch.setenv("POROS_OUTPUT", "json")
    monkeypatch.setattr("poros.train.run._load_tokenizer", lambda cfg: _tok())
    monkeypatch.setattr("poros.cli.verbs.shared.refuse_without_a_device", lambda *a, **k: None)
    ctx = Context(cwd=home[0], fixed_cached=frozenset(), fixed_interactive=False)

    def run(*words):
        capsys.readouterr()
        try:
            code = app.dispatch(list(words), ctx)
        except (Exception, SystemExit) as exc:  # typer's exit
            code = getattr(exc, "exit_code", getattr(exc, "code", None))
            assert code is not None, exc
        out = [x for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
        return code, json.loads(out[-1]) if out else {}

    return run


def _tok():
    from tests.test_run_api import Tok

    return Tok()


def _first(tmp, loop, **config):
    """A run's first training, as `poros train` starts it: its id."""
    from poros.cli.verbs import train_run
    from poros.cli.verbs.train import TrainAction
    from poros.core.config import PorosConfig

    if loop == "classic":
        data, held = _text(tmp / "notes.jsonl", 60), _text(tmp / "held.jsonl", 5, seed=100)
    elif loop == "sft":
        data, held = _chats(tmp / "chats.jsonl", 30), _chats(tmp / "held.jsonl", 5)
    else:
        data, held = _pairs(tmp / "pairs.jsonl", 30), _pairs(tmp / "held.jsonl", 5)
        config = {"recipe": loop, **config}
    rid = runs.new_id()
    folder = runs.create(rid, {"model": "org/tiny", "data": str(data), "steps": 7, "seq_len": 32,
                               "config": {**SETTINGS, "eval_dataset": str(held), **config}})
    saved = json.loads((folder / "action.json").read_text())
    a = TrainAction(**{k: v for k, v in saved.items() if k in TrainAction.model_fields})
    cfg = PorosConfig(**train_run.config_dict(a, str(folder)))
    try:
        train_run._train(a, cfg, rid, folder, resume_from=None)
    except (Exception, SystemExit) as exc:
        assert hasattr(exc, "exit_code") or hasattr(exc, "code"), exc
    return rid


def _stops(torch, monkeypatch, at, how):
    """The score after step index ``at`` is stopped, in a process that trained to it."""
    from poros.train.trainer import PorosTrainer

    forward = PorosTrainer._forward_eval_logits

    def stop(self, batch, **kw):
        if self.global_step != at or not self.history.losses:
            return forward(self, batch, **kw)
        raise KeyboardInterrupt if how == "ctrl-c" else torch.cuda.OutOfMemoryError("CUDA out")

    monkeypatch.setattr(PorosTrainer, "_forward_eval_logits", stop)


@pytest.mark.parametrize("loop", ["classic", "sft"])
@pytest.mark.parametrize("how", ["ctrl-c", "oom"])
@pytest.mark.parametrize("more", [False, True])
def test_a_run_stopped_in_its_last_score_ends_as_an_unbroken_one(
        home, say, monkeypatch, loop, how, more):  # noqa: F811
    import torch

    from poros.cli.train_cmd import _steps_left_none
    from poros.cli.verbs import runs_report

    tmp, _ = home
    got = {}
    for name in ("whole", "stopped"):
        with monkeypatch.context() as patch:
            if name == "stopped" and not more:
                _stops(torch, patch, 6, how)
            rid = _first(tmp, loop)
        if more:
            with monkeypatch.context() as patch:
                if name == "stopped":
                    _stops(torch, patch, 9, how)
                code, _said = say("runs", "continue", rid, "--more", "3", "--yes")
                assert (code == 0) is (name == "whole")
        folder, steps = runs.root() / rid, 10 if more else 7
        last = folder / f"checkpoint-{steps - 1}"
        cfg = SimpleNamespace(max_steps=steps, output_dir=str(folder))  # as a resume asks
        assert last.is_dir() and _steps_left_none(cfg, str(last)) == (
            steps if name == "whole" else None)
        if name == "stopped":
            assert runs.read(folder).state in ("failed", "cancelled")
            assert say("runs", "continue", rid, "--yes")[0] == 0
        assert runs.read(folder).state == "succeeded" and (folder / "README.md").is_file()
        assert _steps_left_none(cfg, str(last)) == steps  # nothing loads for it again
        out = tmp / f"export-{name}"
        assert say("export", rid, "--format", "adapter", "--output", str(out))[0] == 0
        code, scored = say("eval", rid)
        assert code == 0
        # its receipt is of its last step, and the run is a recipe
        receipt = json.loads((folder / "receipt.json").read_text())
        steps_said = [e for e in runs_report._events(folder) if e["event_type"] == "step"]
        assert receipt["final_loss"] == steps_said[-1]["data"]["loss"] and receipt["recipe"]
        assert receipt["s_per_step"] > 0 and (receipt["steps"] == steps or name == "whole")
        code, said = say("recipes", "save", rid, "--name", f"{name}-run")
        assert code == 0, said
        got[name] = ((out / "adapter_model.safetensors").read_bytes(), scored["trained"]["loss"])
    assert got["stopped"] == got["whole"]


@pytest.mark.parametrize("loop,scores", [("sft", True), ("dpo", False), ("ipo", False),
                                         ("classic", False)])
def test_a_failed_last_score_says_where_the_adapter_is_and_what_takes_that_score(
        home, say, monkeypatch, capsys, loop, scores):  # noqa: F811
    """No retry of the training is offered. The command is said only where `poros eval` takes the
    run's own score: it scores an IPO run by DPO's loss, and a DPO run's pairs evenly, its last
    batch short or not. As it is said, it gives that score."""
    import torch

    tmp, _ = home
    whole = runs.root() / _first(tmp, loop)
    with monkeypatch.context() as patch:
        _stops(torch, patch, 6, "oom")
        capsys.readouterr()
        rid = _first(tmp, loop)
    error = json.loads(capsys.readouterr().out.splitlines()[-1])["error"]
    saved = runs.root() / rid / "checkpoint-6"
    assert error["code"] == "E_OOM" and not error.get("remediation"), error
    assert error["hint"].startswith(
        f"Every step is trained and the adapter is saved in {saved}. A score runs one batch")
    head, _, command = error["hint"].partition(" To score it: poros ")
    assert "poros eval" not in head and bool(command) is scores
    if scores:
        code, said = say(*command.removeprefix("agents ").split())
        last = json.loads((whole / "checkpoint-6" / "eval.json").read_text())["eval_loss"]
        assert code == 0 and said["trained"]["loss"] == last


def _no_room(monkeypatch, refused):
    """The disk is full for the saves whose folder ``refused`` picks."""
    import errno

    from poros.train.trainer import PorosTrainer

    save = PorosTrainer.save

    def full(self, out, **kw):
        if refused(str(out)):
            raise OSError(errno.ENOSPC, "No space left on device")
        return save(self, out, **kw)

    monkeypatch.setattr(PorosTrainer, "save", full)


@pytest.mark.parametrize("save_steps", [0, 3])
def test_the_engines_loop_writes_the_finished_checkpoint_once(
        home, say, monkeypatch, save_steps):  # noqa: F811
    """A disk with room for one more checkpoint takes the run to its end."""
    written = []
    _no_room(monkeypatch, lambda out: out.endswith("checkpoint-6.tmp")
             and (written.append(out) or len(written) > 1))
    folder = runs.root() / _first(home[0], "classic", save_steps=save_steps)
    assert runs.read(folder).state == "succeeded" and len(written) == 1
    assert (folder / "checkpoint-6" / "eval.json").is_file()


def test_a_scored_checkpoint_stays_as_the_run_is_continued(home, say, monkeypatch):  # noqa: F811
    """One checkpoint kept, scored, and no room for the finished adapter: continued with room, the
    run trains nothing, and its checkpoint keeps its score."""
    with monkeypatch.context() as patch:
        _no_room(patch, lambda out: "checkpoint-" not in out)
        rid = _first(home[0], "classic", save_total_limit=1)
    folder = runs.root() / rid
    score = (folder / "checkpoint-6" / "eval.json").read_text()
    assert runs.read(folder).state == "failed"
    assert say("runs", "continue", rid, "--yes")[0] == 0
    assert (folder / "checkpoint-6" / "eval.json").read_text() == score
    out = home[0] / "best"
    assert say("export", f"poros://{rid}/weights/best", "--format", "adapter", "--output",
               str(out))[0] == 0
    assert (out / "adapter_model.safetensors").read_bytes() == (
        folder / "adapter_model.safetensors").read_bytes()


def test_a_disk_full_as_the_last_checkpoint_is_written_keeps_its_own_advice(
        home, say, monkeypatch, capsys):  # noqa: F811
    """An earlier attempt's checkpoint of that step is there: it is not said to be this run's."""
    from poros.core.errors import PorosDiskError
    from poros.train.trainer import PorosTrainer

    tmp, _ = home
    rid = _first(tmp, "sft", save_steps=2)
    folder = runs.root() / rid
    for step in (4, 6):
        (folder / f"checkpoint-{step}").rename(folder / f"kept-{step}")
    runs.update(folder, state="failed")
    save = PorosTrainer._save_checkpoint

    def full(self):
        if self.global_step == 6:
            (folder / "kept-6").rename(folder / "checkpoint-6")
            raise PorosDiskError("No room for the checkpoint.", remediation="Free some space.")
        return save(self)

    monkeypatch.setattr(PorosTrainer, "_save_checkpoint", full)
    code, said = say("runs", "continue", rid, "--yes")
    assert code != 0 and said["error"]["code"] == "E_DISK"
    assert said["error"]["hint"] == "Free some space."


def test_the_command_scores_every_held_out_row_and_a_mac_keeps_its_advice():
    from poros.cli.train_cmd import _last_score_failed
    from poros.core.errors import PorosOOMError

    def said(rows, recipe, next_cmd):
        exc = PorosOOMError(remediation="Close other apps.")
        exc.poros_saved = "Saved in X."
        assert _last_score_failed(exc, SimpleNamespace(_held_start={"rows": rows}), recipe,
                                  next_cmd, 7)
        return exc.info.remediation

    run = "Close other apps. To score it: poros eval r1 --checkpoint 7"
    assert said(100, "sft", "poros eval r1") == run
    assert said(101, "sft", "poros eval r1") == run + " --rows 101"
    assert said(5, "sft", None) == said(5, "kto", "poros eval r1") == "Close other apps."
    assert not _last_score_failed(PorosOOMError(), None, "sft", "poros eval r1", 7)


@pytest.mark.parametrize("marker,steps,held", [
    ("6", 7, True), ("9", 4, True), ("6", 10, False), ("", 7, False), ("six", 7, False),
    (None, 7, True)])
def test_a_finished_adapter_is_told_by_the_steps_it_holds(tmp_path, marker, steps, held):
    """Of the steps asked for, or of more: a resume to fewer steps never replaces it. One with no
    marker beside it (an older run's, a user's own) is left as it is."""
    from poros.cli.train_cmd import _adapter_saved
    from poros.core import checkpoints

    (tmp_path / "adapter_model.safetensors").write_bytes(b"x")
    (tmp_path / "adapter_config.json").write_text("{}")
    if marker is not None:
        (tmp_path / checkpoints.COMPLETE_MARKER).write_text(marker)
    assert _adapter_saved(SimpleNamespace(output_dir=str(tmp_path)), steps) is held
