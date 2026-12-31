"""Chats of a .parquet, a folder or a Hub set, on the engine's own loop: ShareGPT's reach the
model's template by its own names, and no row trains text that is not its own."""

from __future__ import annotations

import io
import json
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("datasets")

from poros.core.errors import PorosDataError  # noqa: E402

#: As Qwen2.5's: a system prompt of its own, and a turn of a role it has not is left out in silence.
OWN = """{% if messages[0].role != 'system' %}<s>system
You are a helpful assistant.<e>{% endif %}{% for m in messages %}
{%- if m.role in ('system', 'user', 'assistant') %}<s>{{ m.role }}
{{ m.content }}<e>{% endif %}{% endfor %}"""
#: As Mistral's: it raises at a turn out of turn.
RAISES = OWN + """{% if messages[0].role == 'assistant' %}
{{- raise_exception('user first') }}{% endif %}"""
TABLES = ["parquet", "folder", "hub"]


def _tok(template):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="!")
    tok.chat_template = template
    return tok


@pytest.fixture
def trains(monkeypatch, tmp_path):
    """What the engine's own loop trains of ``rows``, held as ``kind``: each row's text, sorted."""
    from datasets import load_dataset

    from poros.core import dataset_spec, tokenizer
    from poros.preflight import resume
    from poros.train import datasets

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(resume, "_warned", set())
    made = iter(range(99))

    def run(rows, kind, template=OWN, **how):
        import pyarrow
        from pyarrow import parquet

        at = tmp_path / str(next(made))
        at.mkdir()
        path = at / ("t.parquet" if kind in ("parquet", "hub") else "a.jsonl")
        if path.suffix == ".parquet":
            parquet.write_table(pyarrow.Table.from_pylist(rows), path)
        else:
            path.write_text("\n".join(map(json.dumps, rows)))
        name = {"folder": str(at), "hub": "org/set"}.get(kind, str(path))
        if kind == "hub":
            monkeypatch.setattr(dataset_spec, "load_hub_dataset", lambda *a, **k: load_dataset(
                "parquet", data_files=str(path), split="train"))
        tok = _tok(template)
        monkeypatch.setattr(tokenizer, "load_tokenizer", lambda *a, **k: tok)
        return sorted(tok.decode(b["input_ids"][0]) for b in
                      datasets._load_hf_dataset_as_dataloader(
                          dataset_name=name, model_name_or_path="m", max_seq_length=4096,
                          batch_size=1, seed=0, **how))

    return run


def _chat(*turns, who="role", said="content"):
    return {"messages" if who == "role" else "conversations": [{who: r, said: c} for r, c in turns]}


SHAREGPT = [_chat(("human", "2+2?"), ("gpt", "4"), who="from", said="value"),
            _chat(("system", "Be brief."), ("human", "3+3?"), ("gpt", "6"), who="from",
                  said="value")]
CHATS = [_chat(("user", "2+2?"), ("assistant", "4")),
         _chat(("system", "Be brief."), ("user", "3+3?"), ("assistant", "6"))]


@pytest.mark.parametrize("template", [OWN, RAISES, None], ids=["own", "raises", "none"])
@pytest.mark.parametrize("kind", TABLES)
def test_sharegpt_rows_train_as_the_same_chats_do(kind, template, trains, caplog):
    """1.0.7 trained Qwen2.5's own system prompt alone for them: no question and no answer."""
    said = trains(SHAREGPT, kind, template)
    assert said == trains(CHATS, kind, template)
    assert all(w in "".join(said) for w in ("2+2?", "4", "Be brief.", "3+3?", "6"))
    assert "human" not in "".join(said)
    assert caplog.text.count("Every token of these chats trains, the questions too") == 1


@pytest.mark.parametrize("kind", TABLES)
def test_a_turn_the_template_leaves_out_is_refused_by_its_row(kind, trains):
    lost = _chat(("human", "q"), ("observation", "4 degrees"), ("gpt", "a"), who="from",
                 said="value")
    with pytest.raises(PorosDataError, match=r"row 2: .* cannot write this chat \(observation\)"):
        trains([SHAREGPT[0], lost], kind)
    first = _chat(("gpt", "hello"), ("human", "q"), who="from", said="value")
    with pytest.raises(PorosDataError, match=r"row 2: .* cannot write this chat \(TemplateError"):
        trains([SHAREGPT[0], first], kind, RAISES)
    # an ordinary chat its template raises at trains as plain lines, as before
    assert trains([_chat(("assistant", "hello"), ("user", "q"))], kind, RAISES) == [
        "assistant: hello\nuser: q"]


#: As Glimmer's and Llama 3.2's: marks in a turn's text are broken up, or escaped as JSON's.
ESCAPES = OWN.replace("{{ m.content }}", """{{ m.content | replace('<|', '< |')
| replace('"', '\\\\"') | replace('<image>', '< image>') }}""")


def test_a_turn_a_template_escapes_trains_and_a_dropped_one_never_does(trains):
    chats = [_chat(("user", '<image>\nWhat is <|endoftext|>?'), ("assistant", '{"temp": 4}')),
             _chat(("user", "今天天气怎么样？"), ("assistant", "今天天气很好。"))]
    assert len(trains(chats, "parquet", ESCAPES)) == 2
    for role, lost in (("developer", "明天会下雨。"), ("developer", "What is it?"), ("tool", "👍")):
        chat = {"messages": [*chats[0]["messages"], {"role": role, "content": lost}]}
        with pytest.raises(PorosDataError, match=rf"cannot write this chat \({role}\)"):
            trains([chat], "parquet", ESCAPES)  # its longest word is in another turn, too


def test_a_thought_a_template_leaves_out_is_no_lost_turn(trains):
    drops = OWN.replace("{{ m.content }}", "{{ m.content.split('</think>')[-1] }}")
    row = _chat(("user", "q"), ("assistant", "<think>\nhm\n</think>\n\nyes"))
    assert "yes" in trains([row], "parquet", drops)[0]


@pytest.mark.parametrize("kind", TABLES)
def test_a_tables_pairs_are_refused(kind, trains):
    for asked in ("prompt", "question", "instruction", "text"):
        with pytest.raises(PorosDataError, match="row 1 is a preference pair: .* from a .jsonl "
                                                 "file with prompt, chosen and rejected"):
            trains([{asked: "p", "chosen": "good", "rejected": "bad"}], kind)
    beside = {**CHATS[0], "chosen": "good", "rejected": "bad"}  # its messages train, as before
    assert trains([beside], kind) == trains(CHATS[:1], kind)


def test_a_single_file_and_text_are_as_they_were(trains, caplog):
    assert trains(SHAREGPT[:1], "jsonl", None) == ["human: 2+2?\ngpt: 4"]
    assert trains([{"prompt": "p", "chosen": "good", "rejected": "bad"}], "jsonl") == ["p good bad"]
    assert trains([{"text": "two words"}], "parquet") == ["two words"]
    assert "Every token of these chats" not in caplog.text


def test_the_notices_own_command_writes_what_trains_on_the_answers(trains, tmp_path):
    from datasets import load_dataset

    from poros import data

    said = []
    trains(SHAREGPT, "parquet", notice=said.append)  # a front end shows it itself
    command, = re.findall(r"load_dataset\(.*", said[0])
    at = tmp_path / "rows.jsonl"
    exec(command.replace("...", "'parquet', data_files=path").replace("'rows.jsonl'", "out"), {
        "load_dataset": load_dataset, "path": str(tmp_path / "0" / "t.parquet"), "out": str(at)})
    tok = _tok(OWN)
    assert data.chats(at, tok).fingerprint == data.chats(CHATS, tok).fingerprint


def test_a_held_out_file_is_scored_as_the_table_trains(trains, caplog):
    """A single .jsonl beside a table: 1.0.7 scored Qwen2.5's own system prompt alone."""
    held = trains(SHAREGPT, "jsonl", for_eval=True)
    assert held == trains(CHATS, "parquet", for_eval=True)
    assert "Every token of these chats" not in caplog.text
    with pytest.raises(PorosDataError, match="pairs train in a run of their own"):
        trains([{"prompt": "p", "chosen": "good", "rejected": "bad"}], "jsonl", for_eval=True)


def test_the_live_view_shows_the_notice_once(trains, monkeypatch, tmp_path, caplog):
    """Under --overwrite the data is read twice: the first read says nothing, and takes the eval
    file as one."""
    from poros.cli import train_cmd
    from poros.cli.ui.screens import TrainState
    from poros.cli.ui.train_view import TrainView
    from poros.core.config import PorosConfig
    from poros.train import loop

    read = []
    real = loop._load_hf_dataset_as_dataloader
    monkeypatch.setattr(loop, "_load_hf_dataset_as_dataloader",
                        lambda **how: read.append(how["for_eval"]) or real(**how))
    trains(SHAREGPT, "parquet", notice=bool)
    table = str(tmp_path / "0" / "t.parquet")
    cfg = PorosConfig(model_name_or_path="m", dataset=table, eval_dataset=table)
    ready = SimpleNamespace(choice=SimpleNamespace(name="classic", shape=None), sim=False,
                            mac=False, replaces=True, gpu="", card=24.0)
    with pytest.raises(InterruptedError):
        def began():
            raise InterruptedError

        train_cmd._load(cfg, ready, shown_run="", resume_from=None, friendly_error=pytest.fail,
                        plan_gate=None, began=began)
    assert read == [False, True] and "Every token" not in caplog.text
    out = io.StringIO()
    state = TrainState(model="m", gpu="", card_gb=24.0, output_dir="o", run="r")
    view = TrainView(state, stream=out)
    loop._Loop._prepare_dataloader(SimpleNamespace(
        config=cfg, _metal=False, reporter=view, _progress_enabled=bool), table, 64)
    assert " ".join(out.getvalue().split()).count("Every token of these chats trains") == 1
    assert "split='train'" in out.getvalue() and not caplog.text


@pytest.mark.parametrize("width", [24, 64, 200])
def test_the_notice_fits_the_screen_with_its_whole_command(width, trains, monkeypatch):
    from poros.cli.ui import components, train_view
    from poros.cli.ui.screens import TrainState

    said = []
    trains(CHATS, "parquet", notice=said.append)
    monkeypatch.setattr(train_view, "columns", lambda stream=None: width)
    out = io.StringIO()
    state = TrainState(model="m", gpu="", card_gb=24.0, output_dir="o", run="r")
    train_view.TrainView(state, stream=out).notice(said[0])
    rows = out.getvalue().splitlines()
    assert max(map(len, rows)) <= width
    shown = "".join(r.removeprefix(components.RAIL) for r in rows[1:])
    assert shown.replace(" ", "") == said[0].replace(" ", "")
