"""A run's chat-template text renders at the run's own moment (``template_guard.run_date``), not at
today's: a template that writes the date into its prompt (``strftime_now``, as Muse Glimmer's
does) gives a run the same text after midnight and on its resume; a template without a date
renders exactly as before."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time

import pytest

pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from poros.core import template_guard  # noqa: E402
from poros.data import _chat_ids  # noqa: E402

DATED = ("{%- set today = strftime_now('%Y-%m-%d') -%}date {{ today }} "
         "{%- for m in messages %} {{ m['role'] }} {{ m['content'] }}{% endfor %}")
PLAIN = "{%- for m in messages %} {{ m['role'] }} {{ m['content'] }}{% endfor %}"
TURNS = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]


def _tok(template: str):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["date", "user", "assistant", "hi", "ok", "2026-12-21", "2026-12-22", "[UNK]"]
    inner = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    inner.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=inner, unk_token="[UNK]")
    tok.chat_template = template
    return tok


@pytest.fixture
def clock_at(monkeypatch):
    """transformers' clock (the one ``strftime_now`` reads) at a given moment."""
    from transformers.utils import chat_template_utils as ctu

    template_guard.pin_date(None)  # whatever an earlier test's run pinned

    def at(when: str) -> None:
        class Clock(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return dt.datetime.fromisoformat(when)

        monkeypatch.setattr(ctu, "datetime", Clock)

    yield at
    template_guard.pin_date(None)


def test_a_dated_template_renders_the_same_across_midnight(clock_at):
    tok = _tok(DATED)
    clock_at("2026-12-21T23:59:00+00:00")
    before_any_pin = _chat_ids(tok, TURNS, generation=False)  # transformers' clock, unpinned
    cfg = type("Cfg", (), {"template_date": "2026-12-21T23:59:00+00:00"})()  # started then
    template_guard.run_date(cfg)
    before = _chat_ids(tok, TURNS, generation=False)
    assert before == before_any_pin
    clock_at("2026-12-22T00:01:00+00:00")
    assert _chat_ids(tok, TURNS, generation=False) == before
    template_guard.run_date(cfg)  # the trainer's own call, after the rows are built
    assert template_guard.date_read()
    template_guard.pin_date(None)  # no run's moment: today's date, as transformers renders it
    assert _chat_ids(tok, TURNS, generation=False) != before


def test_a_resume_the_next_day_takes_the_runs_moment(clock_at, tmp_path):
    tok = _tok(DATED)
    first = type("Cfg", (), {"template_date": "2026-12-21T10:00:00+00:00"})()
    template_guard.run_date(first)
    want = _chat_ids(tok, TURNS, generation=False)
    clock_at("2026-12-22T09:00:00+00:00")
    resumed = type("Cfg", (), {"template_date": None})()  # the command line's, read again
    (tmp_path / "poros_config.json").write_text(json.dumps(
        {"template_date": first.template_date}))
    template_guard.run_date(resumed, tmp_path)
    assert resumed.template_date == first.template_date
    assert _chat_ids(tok, TURNS, generation=False) == want


def test_a_template_without_a_date_renders_as_before(clock_at):
    tok = _tok(PLAIN)
    template_guard.pin_date(None)
    before = _chat_ids(tok, TURNS, generation=False)
    template_guard.pin_date("2020-01-01T00:00:00+00:00")
    assert _chat_ids(tok, TURNS, generation=False) == before and not template_guard.date_read()


# -- the run's moment reaches every place that builds its rows -------------------------------------

DAY1, DAY2 = "2026-12-21T10:00:00+00:00", "2026-12-22T09:00:00+00:00"


@pytest.mark.usefixtures("cpu_only", "clock_at")
def test_train_resume_from_builds_an_epoch_runs_rows_at_the_checkpoints_date(tmp_path, monkeypatch):
    """``train(..., resume_from=)`` with ``max_steps`` unset counts its steps from the rows, so it
    builds them before the load: at the checkpoint's date all the same, also where a kill left the
    checkpoint under its ``.old`` name."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from tests.test_train_loop_cpu import _loader, _make_trainer, _tiny_peft_qwen2

    model, small = _tiny_peft_qwen2(torch)
    first = _make_trainer(torch, model, str(tmp_path / "a"), max_steps=1)
    first.config.template_date = DAY1
    first.train(_loader(torch, small.vocab_size, n=3), steps=1)
    first.save(str(tmp_path / "a" / "checkpoint-1"))
    (tmp_path / "a" / "checkpoint-1").rename(tmp_path / "a" / "checkpoint-1.old")

    model, _ = _tiny_peft_qwen2(torch)
    second = _make_trainer(torch, model, str(tmp_path / "a"), max_steps=-1)
    second.config.template_date = DAY2  # a trainer made the next day
    built_at = []
    monkeypatch.setattr(second, "_prepare_dataloader", lambda dataset, *a, **k: (
        built_at.append(template_guard._PINNED.isoformat()), dataset)[1])
    second.train(_loader(torch, small.vocab_size, n=3),
                 resume_from=str(tmp_path / "a" / "checkpoint-1"))
    assert built_at == [DAY1] and second.config.template_date == DAY1


def _rows(folder, data):
    from poros.train.datasets import _load_and_tokenize

    loader = _load_and_tokenize(dataset_name=str(data), model_name_or_path=str(folder),
                                max_seq_length=32, batch_size=1, seed=0)
    return loader.dataset[0]["input_ids"].tolist()


@pytest.mark.usefixtures("clock_at")
def test_a_new_run_the_next_day_never_trains_the_day_befores_cached_rows(tmp_path, monkeypatch):
    """The classic loop's rows go through datasets' disk cache, whose key does not name the date.
    It never answers today: each tokenizer load is staged in a folder of its own, whose path is in
    the key (poros.core.tokenizer). Should that change, the date has to go into the key."""
    datasets = pytest.importorskip("datasets")
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    tok = _tok(DATED)
    tok.add_special_tokens({"pad_token": "[UNK]", "eos_token": "[UNK]"})
    tok.save_pretrained(tmp_path / "tok")
    data = tmp_path / "chats.jsonl"
    data.write_text(json.dumps({"messages": TURNS}) + "\n")
    got = {}
    for day in (DAY1, DAY2):
        template_guard.pin_date(day)
        got[day] = _rows(tmp_path / "tok", data)
    words = tok.get_vocab()
    assert words["2026-12-21"] in got[DAY1] and words["2026-12-22"] in got[DAY2]


@pytest.mark.usefixtures("clock_at")
def test_eval_of_an_unfinished_run_takes_its_checkpoints_date(tmp_path):
    """config.resolved.json is written before the date is taken and again only when the run ends:
    a stopped run's date is in its checkpoint."""
    from poros.cli.verbs import evaluate_pass

    said = {"model_name_or_path": "m", "dataset": "chats.jsonl", "data_shape": "chats"}
    (tmp_path / "config.resolved.json").write_text(json.dumps(said))
    ckpt = tmp_path / "checkpoint-2"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({**said, "template_date": DAY1}))
    run = type("Run", (), {"id": "r", "output_dir": str(tmp_path)})()
    cfg, _ = evaluate_pass.settings(run, ckpt)
    assert cfg.template_date == DAY1 and template_guard._PINNED.isoformat() == DAY1


def test_a_date_that_does_not_parse_is_refused_with_the_config():
    """Before anything is deleted or loaded: --overwrite clears the old run after this."""
    from poros.core.config import PorosConfig

    for good in (DAY1, "2026-12-21", None):
        assert PorosConfig(template_date=good).template_date == good
    for bad in ("2026-02-29", 20261221, ""):
        with pytest.raises(ValueError, match="must be a date such as"):
            PorosConfig(template_date=bad)


@pytest.mark.parametrize("said,kept", [
    ("2026-12-21", "2026-12-21"), ("'2026-12-21'", "2026-12-21"),
    ("2026-12-21T09:00:00-06:00", "2026-12-21T09:00:00-06:00")])
def test_a_yaml_config_writes_the_date_as_the_message_shows_it(said, kept):
    """Unquoted, YAML makes it a date (or a moment) object."""
    import yaml

    from poros.core.config import PorosConfig

    cfg = PorosConfig(**yaml.safe_load(f"template_date: {said}"))
    assert cfg.template_date == kept
    template_guard.run_date(cfg)
    template_guard.pin_date(None)


def test_a_continue_adds_the_date_to_the_runs_record_and_changes_nothing_else(
        tmp_path, monkeypatch, clock_at):
    """A continue's own settings lack what its caller must say again (init_adapter, push_to_hub):
    the run's record keeps them."""
    from types import SimpleNamespace

    from poros.cli import train_cmd
    from poros.cli.verbs import train_run
    from poros.cli.verbs.train import TrainAction

    record = {"model": "m", "data": "d.jsonl", "steps": 2, "seq_len": 64, "rank": 8,
              "config": {"init_adapter": "/runs/first", "push_to_hub": True, "seed": 3},
              "command": "poros train m --data d.jsonl push_to_hub=True seed=3"}
    (tmp_path / "action.json").write_text(json.dumps(record))
    (tmp_path / "status.json").write_text("{}")

    def run(cfg, **k):
        template_guard.run_date(cfg)
        _chat_ids(_tok(DATED), TURNS, generation=False)
        return {}

    monkeypatch.setattr(train_cmd, "run", run)
    a = TrainAction(model="m", data="d.jsonl", steps=2, seq_len=64, rank=8, config={"seed": 3})
    train_run._train(a, SimpleNamespace(template_date=DAY1), "r", tmp_path, resume_from="x")
    said = json.loads((tmp_path / "action.json").read_text())
    assert said.pop("config") == {**record.pop("config"), "template_date": DAY1}
    assert said.pop("command") == f"{record.pop('command')} template_date={DAY1}"
    assert said == record


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="no tzset")
@pytest.mark.parametrize("zone", ["Etc/GMT+12", "Etc/GMT-14"])  # one of them is on another day
def test_an_unset_date_is_this_machines_clock_as_transformers_reads_it(zone, monkeypatch):
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        cfg = type("Cfg", (), {"template_date": None})()
        before = dt.datetime.now()
        template_guard.run_date(cfg)
        with template_guard.run_clock():
            from transformers.utils import chat_template_utils as ctu

            seen = ctu.datetime.now()
        assert before.replace(microsecond=0) <= seen.replace(tzinfo=None) <= dt.datetime.now()
        assert dt.datetime.fromisoformat(cfg.template_date) == seen
    finally:
        monkeypatch.undo()
        time.tzset()
        template_guard.pin_date(None)


@pytest.mark.parametrize("dated", [True, False])
def test_a_runs_first_record_and_its_repeat_command_carry_the_date(dated, tmp_path):
    """The settings file says the date from its first write (a run stopped before its end has no
    later one), and the command a run gives to repeat it names the date where its template read
    it: only there, so every other model's command is as it was."""
    from tests.conftest import checkout_env

    (tmp_path / "d.jsonl").write_text(json.dumps({"messages": TURNS}) + "\n")
    code = f"""
import sys
import poros.cli.train_cmd as tc
from poros.core import template_guard
from transformers.utils import chat_template_utils as ctu
write = tc._write_resolved
def seen(cfg, *a, **k):
    print("DATE", cfg.template_date, file=sys.stderr)
    with template_guard.run_clock():
        if {dated}: ctu.datetime.now()
    return write(cfg, *a, **k)
tc._write_resolved = seen
from poros.cli.main import cli
cli()
"""
    proc = subprocess.run(
        [sys.executable, "-P", "-c", code, "agents", "train", "Qwen/Qwen2.5-0.5B-Instruct",
         "--data", "d.jsonl", "--steps", "2", "--wait"], capture_output=True, text=True,
        cwd=tmp_path, stdin=subprocess.DEVNULL, env=checkout_env({
            **os.environ, "POROS_DEV_SIMULATE": "1", "POROS_DEV_SIMULATE_GPU": "RTX 4090:24.0",
            "HOME": str(tmp_path), "POROS_HOME": str(tmp_path / "poros")}))
    dates = [ln.split()[1] for ln in proc.stderr.splitlines() if ln.startswith("DATE")]
    assert proc.returncode == 0 and dates and len(set(dates)) == 1 and dates[0] != "None", \
        proc.stdout + proc.stderr[-800:]
    kept = [json.loads(p.read_text())["command"]
            for p in (tmp_path / "poros").rglob("action.json")]
    for command in (json.loads(proc.stdout)["command"], *kept):
        assert (f"template_date={dates[0]}" in command) is dated, command
    assert len(kept) == 1
