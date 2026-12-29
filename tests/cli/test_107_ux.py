"""What a user met on a walk through 1.0.7: a model named by part of its name or its alias, a
starter config its own train command takes, a quoted list of modules, a text file, and settings
named wrongly from Python."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros.cli.context import Context  # noqa: E402
from poros.cli.words import models as names  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from tests.cli import test_unvalidated as run  # noqa: E402
from tests.conftest import hub_holding_configs  # noqa: E402

say = run.say


def typer_run(*argv):
    from typer.testing import CliRunner

    from poros.cli import contract
    from poros.cli.main import app

    contract.reset()
    r = CliRunner().invoke(app, list(argv))
    contract.reset()
    return r.exit_code, r.output


GLIMMER = "meta-models/Muse-Glimmer-1.5-30B"
REAL = Path(__file__).parents[1] / "metal" / "real_configs"
CONFIG = {"thinkingmachines/Inkling-2-Mini": "inkling_2_mini.json",
          "Qwen/Qwen4-35B-A3B-FP8": "qwen4_35b_a3b.json"}
CHAT = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}


@pytest.fixture
def home(tmp_path, monkeypatch):
    import poros.core.env

    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 64.0)
    (tmp_path / "chats.jsonl").write_text((json.dumps(CHAT) + "\n") * 40)
    yield from run.home.__wrapped__(tmp_path, monkeypatch)


# -- a model by part of its name -------------------------------------------------------------------


@pytest.mark.parametrize("said, model", [
    (["glimmer"], GLIMMER), (["muse"], GLIMMER), (["Glimmer", "30b"], GLIMMER),
    (["inkling"], "thinkingmachines/Inkling-2-Mini"), (["qwen4"], "Qwen/Qwen4-35B-A3B-FP8")])
def test_one_match_or_an_alias_is_that_model(said, model, home, capsys, monkeypatch):
    if model in CONFIG:  # its config.json is read from the Hub, or here from this stand-in
        hub_holding_configs(monkeypatch, home / "hub", model, more={model: {
            "revision": "a" * 40, "fields": json.loads((REAL / CONFIG[model]).read_text())}})
    code, obj = say(["train", *said, "--data", "chats.jsonl", "--steps", "3"], home, capsys)
    assert code == 0 and f" {model} " in obj["command"], obj


def test_every_alias_that_is_one_models_names_it():
    for e in names.catalog():
        for a in e.aliases:
            alone = sum(a in x.aliases for x in names.catalog()) == 1
            assert (names.by_name(a) == e) is alone or names.by_name(a).short.lower() == a, a


def test_a_folder_here_by_the_same_word_is_asked_about(home, capsys):
    run._folder(home / "glimmer", {"model_type": "qwen3"})
    code, obj = say(["train", "glimmer", "--data", "chats.jsonl"], home, capsys)
    assert code == 2 and "a folder here is named glimmer" in obj["error"]["message"]


def test_check_takes_it_and_several_are_named():
    code, text = typer_run("check", "7b", "--json")
    assert code == 2 and "Qwen2.5-7B-Instruct" in text and "more than one" in text
    assert "more than one" not in typer_run("check", "glimmer", "--json")[1]


def _card(home, *words):
    from poros.cli import sheets
    from poros.cli.words.grammar import parse

    ctx = Context(cwd=home, fixed_cached=frozenset(), fixed_interactive=True)
    form = sheets.train_form(parse(["train", *words, "--data", "chats.jsonl"]), ctx)
    return form.build(form.values)


def test_the_train_card_opens_on_the_one_model_or_says_which(home, monkeypatch):
    monkeypatch.chdir(home)
    view = _card(home, "glimmer")
    assert view.fields[0].shown == "Muse-Glimmer-1.5-30B" and not view.error
    assert "Muse-Glimmer-1.5-30B" in view.command
    view = _card(home, "qwen", "7b")  # once a card that could not start, and said nothing
    both = ["Qwen2.5-7B", "Qwen2.5-7B-Instruct"]
    assert not view.ready and all(name in view.error for name in both)
    assert sorted(o.label for o in view.fields[0].options()) == both


@pytest.mark.parametrize("said", ["Muse-Glimmer-1.5-30B", "glimmer", GLIMMER])
def test_a_starter_config_names_the_model_in_full(said, tmp_path):
    code, text = typer_run("init", str(tmp_path / "g.yaml"), "-m", said)
    assert code == 0, text
    assert f'model_name_or_path: "{GLIMMER}"' in (tmp_path / "g.yaml").read_text()


@pytest.mark.parametrize("said, why", [("7b", "more than one"), ("nosuch", "nothing in the")])
def test_a_starter_config_is_not_written_for_no_one_model(said, why, tmp_path):
    code, text = typer_run("init", str(tmp_path / "g.yaml"), "-m", said, "--json")
    assert code == 2 and why in text and not (tmp_path / "g.yaml").exists()


# -- lora_target_modules, quoted -------------------------------------------------------------------


@pytest.mark.parametrize("said, names", [
    ('["q_proj","v_proj"]', ["q_proj", "v_proj"]), ("['q_proj', 'v_proj']", ["q_proj", "v_proj"]),
    ('"q_proj","v_proj"', ["q_proj", "v_proj"]), ('["lm_head"]', ["lm_head"]),
    ('"lm_head"', "lm_head"), ("q_proj,v_proj", ["q_proj", "v_proj"]),
    (r".*\.(q|v)_proj", r".*\.(q|v)_proj"), (r"(a|b){1,2}", r"(a|b){1,2}")])
def test_a_quoted_name_is_the_name(said, names):
    assert PorosConfig(lora_target_modules=said).lora_target_modules == names


TABLES = 'lora_target_modules=["q_proj","embed_tokens"]'


def test_a_quoted_table_is_refused_with_the_earlier_run_kept(home, capsys):
    old = home / "old" / "checkpoint-2"
    old.mkdir(parents=True)
    (old / "adapter_model.safetensors").write_bytes(b"trained")
    argv = ["train", GLIMMER, "--data", "chats.jsonl", TABLES, "--output", "old", "--overwrite",
            "--yes"]
    code, obj = say(argv, home, capsys)
    assert code == 2 and "puts an adapter on embed_tokens" in obj["error"]["message"], obj
    assert (old / "adapter_model.safetensors").read_bytes() == b"trained"
    code, obj = say([*argv[:4], "lora_target_modules=lm_head,embed_tokens", "--yes"], home, capsys)
    assert "they would stay at their starting values" in obj["error"]["message"]


def test_the_agents_check_says_it_too(home, capsys):
    from poros.cli.verbs import agents, train
    from poros.cli.words.grammar import parse

    assert agents  # the check is train's own steps, stopped before the run
    ctx = Context(cwd=home, fixed_cached=frozenset(), fixed_interactive=False)
    draft = train.resolve(parse(["train", GLIMMER, "--data", str(home / "chats.jsonl"), TABLES]),
                          ctx)
    with pytest.raises(Exception, match="puts an adapter on embed_tokens"):
        train.inspect(draft.action, ctx)


# -- a text file, and a parquet --------------------------------------------------------------------


def test_a_text_file_is_a_row_a_line_to_data_and_to_train(home, capsys):
    (home / "plain.txt").write_text("".join(f"line {i}\n\n" for i in range(50)))
    code, obj = say(["data", "plain.txt"], home, capsys)
    assert code == 0 and obj["rows"] == 50, obj
    code, obj = say(["train", GLIMMER, "--data", "plain.txt"], home, capsys)
    assert code == 0 and obj["metrics"]["total_steps"] == 7, obj  # 50 rows, 8 an update


def _parquet(path, rows):
    import pyarrow
    from pyarrow import parquet

    parquet.write_table(pyarrow.table({"text": [f"line {i}" for i in range(rows)]}), path)
    return path


def test_a_parquet_trains_its_epochs_and_data_says_so(home, capsys):
    _parquet(home / "x.parquet", 50)
    code, obj = say(["train", GLIMMER, "--data", "x.parquet", "--epochs", "2"], home, capsys)
    assert code == 0 and obj["metrics"]["total_steps"] == 14, obj  # 50 rows, 8 an update, twice
    assert " --steps 14" in obj["command"]
    code, obj = say(["data", "x.parquet"], home, capsys)
    assert "it trains as it is" in obj["error"]["message"]


def test_a_cut_parquet_is_refused_with_the_earlier_run_kept(home, capsys):
    whole = _parquet(home / "x.parquet", 50).read_bytes()
    (home / "x.parquet").write_bytes(whole[:-20])
    old = home / "old" / "checkpoint-2"
    old.mkdir(parents=True)
    (old / "adapter_model.safetensors").write_bytes(b"trained")
    code, obj = say(["train", GLIMMER, "--data", "x.parquet", "--steps", "1", "--output", "old",
                     "--overwrite", "--yes"], home, capsys)
    assert (old / "adapter_model.safetensors").exists(), "the earlier run was deleted"
    assert code == 6 and "x.parquet" in obj["error"]["message"], obj


# -- tool calls -----------------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["Let me look.", "", None])
def test_a_row_with_tool_calls_is_refused_not_trained_without_them(content, home, capsys):
    call = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}
    turns = [{"role": "user", "content": "weather?"},
             {"role": "assistant", "content": content, "tool_calls": [call]},
             {"role": "tool", "content": "4C"}, {"role": "assistant", "content": "It is 4C."}]
    (home / "tools.jsonl").write_text(json.dumps(CHAT) + "\n" + json.dumps({"messages": turns}))
    said = "row 2 has tool_calls, which do not train yet"
    code, obj = say(["data", "tools.jsonl"], home, capsys)
    assert any(said in p for p in obj["problems"]), obj
    code, obj = say(["train", GLIMMER, "--data", "tools.jsonl", "--steps", "1"], home, capsys)
    assert code == 6 and said in obj["error"]["message"], obj
    code, obj = say(["data", "tools.jsonl", "--fix"], home, capsys)  # left out, not stripped
    assert "4C" not in (home / "tools.clean.jsonl").read_text(), obj


@pytest.mark.parametrize("bad", ["tool_calls", "cut"])
def test_an_eval_file_is_read_before_the_earlier_run_is_cleared(bad, home, capsys):
    from poros.cli.verbs import train
    from poros.cli.words.grammar import parse

    if bad == "cut":
        data, held, said = "text.jsonl", _parquet(home / "held.parquet", 50), "cut short"
        held.write_bytes(held.read_bytes()[:-20])
        (home / data).write_text(json.dumps({"text": "some words"}))
    else:
        data, held, said = "chats.jsonl", home / "held.jsonl", "row 1 has tool_calls"
        turn = {"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f"}}]}
        held.write_text(json.dumps({"messages": [CHAT["messages"][0], turn]}))
    old = home / "old" / "checkpoint-2"
    old.mkdir(parents=True)
    (old / "adapter_model.safetensors").write_bytes(b"trained")
    argv = ["train", GLIMMER, "--data", data, "--eval", held.name, "--steps", "1"]
    code, obj = say([*argv, "--output", "old", "--overwrite", "--yes"], home, capsys)
    assert (old / "adapter_model.safetensors").exists(), "the earlier run was deleted"
    assert code == 6 and said in obj["error"]["message"], obj
    ctx = Context(cwd=home, fixed_cached=frozenset(), fixed_interactive=False)
    draft = train.resolve(parse(argv), ctx)  # as `poros agents train --check` reads it
    with pytest.raises(Exception, match=said):
        train.inspect(draft.action, ctx)


HOW = ["structs", "messages as JSON", "the chat as JSON", "calls as JSON", "calls as text"]


def _chats_table(path, calls, how):
    """Two chats, the second with ``calls``, in the ways a table holds them."""
    from datasets import Dataset, Features, Json, List, Value

    call = {"id": Value("string"), "function": {"name": Value("string"),
                                                "arguments": Value("string")}}
    said = {"structs": List(call), "calls as JSON": Json(), "calls as text": Value("string")}
    message = {"role": Value("string"), "content": Value("string"), "tool_calls": said.get(how)}
    kind = {"messages as JSON": List(Json()), "the chat as JSON": Json()}.get(how, List(message))
    calls = json.dumps(calls) if how == "calls as text" else calls  # "null" and "[]" too
    plain = [{"role": "user", "content": "q", "tool_calls": None},
             {"role": "assistant", "content": "a", "tool_calls": None}]
    rows = [{"messages": plain}, {"messages": [plain[0], {**plain[1], "tool_calls": calls}]}]
    Dataset.from_list(rows, features=Features({"messages": kind})).to_parquet(str(path))
    return str(path)


def _kept(home, capsys, *argv):
    """What `train --overwrite` says over an earlier run, and whether that run is still there."""
    old = home / "old" / "checkpoint-2"
    old.mkdir(parents=True, exist_ok=True)
    (old / "adapter_model.safetensors").write_bytes(b"trained")
    (home / "text.jsonl").write_text(json.dumps({"text": "some words"}))
    code, obj = say(["train", GLIMMER, "--steps", "1", "--output", "old", "--overwrite", "--yes",
                     *argv], home, capsys)
    return code, obj, (old / "adapter_model.safetensors").exists()


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("flag", ["--data", "--eval", "eval_dataset="])
def test_a_parquets_tool_calls_are_refused_with_the_earlier_run_kept(flag, how, home, capsys):
    argv = {"--data": ["--data", "t.parquet"], "--eval": ["--data", "text.jsonl", "--eval",
            "t.parquet"], "eval_dataset=": ["--data", "text.jsonl", "eval_dataset=t.parquet"]}[flag]
    call = [{"id": "a", "function": {"name": "f", "arguments": "{}"}}]
    _chats_table(home / "t.parquet", call, how)
    code, obj, kept = _kept(home, capsys, *argv)
    assert kept and code == 6 and "row 2 has tool_calls" in obj["error"]["message"], obj
    for none in (None, []):  # what a table fills in is no call
        _chats_table(home / "t.parquet", none, how)
        assert _kept(home, capsys, *argv)[0] == 0


@pytest.mark.parametrize("how", HOW)
def test_the_engines_own_loop_reads_a_tables_calls_as_the_check_does(how, tmp_path, monkeypatch):
    from datasets import load_dataset

    from poros.core.errors import PorosDataError
    from poros.train.datasets import format_example

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    for i, calls in enumerate((None, [], [{"id": "a", "function": {"name": "f"}}])):
        path = _chats_table(tmp_path / f"{i}.parquet", calls, how)
        row = load_dataset("parquet", data_files=path, split="train")[1]
        if calls:
            with pytest.raises(PorosDataError, match="tool_calls, which do not train yet"):
                format_example(row, None)
        else:
            assert format_example(row, None) == "user: q\nassistant: a"


@pytest.mark.parametrize("held", ["~/held.txt", "org/held-out"])
def test_an_eval_dataset_is_named_as_the_loop_reads_it(held, home, capsys, monkeypatch):
    """From the home folder, or a Hub id, whose rows are the loop's to read."""
    monkeypatch.setenv("HOME", str(home))
    (home / "held.txt").write_text("some words\n")
    code, obj, _ = _kept(home, capsys, "--data", "text.jsonl", f"eval_dataset={held}")
    assert code == 0, obj


@pytest.mark.parametrize("held", ["./missing.txt", "missing.jsonl", "~/missing.parquet"])
def test_a_missing_eval_dataset_is_said_with_the_earlier_run_kept(held, home, capsys):
    code, obj, kept = _kept(home, capsys, "--data", "text.jsonl", f"eval_dataset={held}")
    assert kept and code == 6 and "missing" in obj["error"]["message"], obj


def test_the_engines_own_loop_refuses_tool_calls_too():
    """A .parquet's, a folder's and a Hub dataset's chats; null ones (a table's filler) train."""
    from poros.core.errors import PorosDataError
    from poros.train.datasets import format_example

    turn = {"role": "assistant", "content": "x", "tool_calls": None}
    assert format_example({"messages": [turn]}, None) == "assistant: x"
    with pytest.raises(PorosDataError, match="tool_calls, which do not train yet"):
        format_example({"messages": [{**turn, "tool_calls": [{"function": {}}]}]}, None)


# -- what is the user's stays ----------------------------------------------------------------------


def test_an_overwrite_removes_only_what_poros_made(tmp_path):
    from poros.cli.verbs.train_run import _clear_previous

    ours = ["checkpoint-2/a", "checkpoint-4.tmp/a", "checkpoint-2.old/a", "events.jsonl",
            "reference/0123456789abcdef.pt"]
    theirs = ["checkpoint-notes/a", "checkpoint-best-2/a", "reference/paper.pdf", "reference/me.pt",
              "report.md"]
    for name in ours + theirs:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")
    _clear_previous(tmp_path)
    assert [n for n in ours + theirs if (tmp_path / n).exists()] == theirs


def test_a_merge_over_an_exported_adapter_is_refused(tmp_path):
    """transformers applies an adapter_config.json it finds beside a model: twice, over a merge."""
    run, out = tmp_path / "run", tmp_path / "deploy"
    for d in (run, out):
        d.mkdir()
        (d / "adapter_config.json").write_text("{}")
        (d / "adapter_model.safetensors").write_bytes(b"x")
    (run / "poros_config.json").write_text(json.dumps(
        {"model_name_or_path": "Qwen/Qwen2.5-0.5B", "quantization": "nf4"}))
    argv = ("export", str(run), "--format", "safetensors", "--output", str(out))
    for flags in ((), ("--overwrite",)):  # said first, not after the question
        code, text = typer_run(*argv, *flags)
        assert code == 2 and "transformers would apply to the merged model again" in text, text
    assert (out / "adapter_model.safetensors").read_bytes() == b"x"


# -- settings by the wrong name --------------------------------------------------------------------


@pytest.mark.parametrize("setting, said", [
    ("lora_rank", "Use rank=."), ("max_seq_length", "Use length=."), ("learning_rate", "Use lr=."),
    ("max_seq_len", "Did you mean length=?"), ("warmup_step", "Did you mean warmup_steps=?"),
    ("zzz", "lists every setting")])
def test_run_create_names_the_setting_meant(setting, said):
    import poros
    from poros.core.errors import PorosConfigError

    with pytest.raises(PorosConfigError, match=f"no setting {setting}") as exc:
        poros.Run.create("x/y", **{setting: 1})
    assert said in exc.value.info.remediation


def test_a_bad_date_is_said_once(home, capsys):
    code, obj = say(["train", GLIMMER, "--data", "chats.jsonl", "template_date=soon"], home, capsys)
    assert code == 2 and obj["error"]["message"].startswith("template_date: must be a date"), obj
    (home / "t.yaml").write_text("model_name_or_path: x/y\ntemplate_date: soon\n")
    text = typer_run("train", str(home / "t.yaml"), "--json")[1]
    assert "template_date: must be a date" in text and "Value error" not in text
