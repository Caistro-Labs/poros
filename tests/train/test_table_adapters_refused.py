"""A LoRA on the embedding table or the LM head trains nothing on any path (the head's adapter is
frozen with it, the embedding's output is detached before the first block): a new run that places
one stops before it trains. What an earlier release already trained still resumes, starts a new
run, and loads."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from poros.core.errors import PorosConfigError  # noqa: E402
from poros.train.trainer import PorosTrainer  # noqa: E402
from tests.test_train_loop_cpu import _loader, _make_trainer  # noqa: E402

pytestmark = pytest.mark.usefixtures("cpu_only")


def _qwen(tied=False):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied))


def _neox():
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    return GPTNeoXForCausalLM(GPTNeoXConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, tie_word_embeddings=False))


def _trainer(out, targets, make=_qwen, **over):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    model = get_peft_model(make(), LoraConfig(r=2, target_modules=targets,
                                              task_type="CAUSAL_LM"))
    trainer = _make_trainer(torch, model, str(out), max_steps=2)
    for name, value in over.items():
        setattr(trainer.config, name, value)
    return trainer


@pytest.mark.parametrize("path", ["sequential", "efficient", "fast"])
@pytest.mark.parametrize("make,targets,named", [
    (_qwen, ["q_proj", "embed_tokens"], "model.embed_tokens"),
    (_qwen, ["q_proj", "lm_head"], "lm_head"),
    (_qwen, r".*(q_proj|lm_head)", "lm_head"),  # a regular expression
    (_qwen, ["q_proj", "model.embed_tokens"], "model.embed_tokens"),  # a suffix
    (_neox, ["query_key_value", "embed_in"], "gpt_neox.embed_in"),
])
def test_a_table_beside_other_targets_is_refused_before_a_step(make, targets, named, path,
                                                               tmp_path):
    trainer = _trainer(tmp_path, targets, make)
    trainer.config.path = path
    before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    with pytest.raises(PorosConfigError, match="does not train") as said:
        trainer.train(_loader(torch, 64), steps=2)
    assert f"puts an adapter on {named}," in str(said.value)
    assert "Remove it from lora_target_modules" in said.value.info.remediation
    assert trainer.global_step == 0
    assert all(torch.equal(p, before[n]) for n, p in trainer.model.named_parameters())


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("targets", [["embed_tokens"], ["lm_head"]])
def test_a_table_alone_is_refused_by_name(targets, tied, tmp_path):
    with pytest.raises(PorosConfigError, match=targets[0]):
        _trainer(tmp_path, targets, lambda: _qwen(tied)).train(_loader(torch, 64), steps=2)


def test_every_other_target_trains(tmp_path):
    for i, targets in enumerate((["q_proj", "v_proj"], "all-linear")):
        assert _trainer(tmp_path / str(i), targets).train(_loader(torch, 64), steps=2)


@pytest.mark.parametrize("how", ["resume", "load, then train", "load its weights, then train",
                                 "init_adapter"])
def test_an_earlier_releases_run_goes_on(how, tmp_path, monkeypatch):
    """Its table adapter is there, at its starting values: a resume and a run started from it
    load it and train the rest."""
    targets, folder = ["q_proj", "embed_tokens", "lm_head"], tmp_path / "old" / "checkpoint-1"
    with monkeypatch.context() as m:
        m.setattr(PorosTrainer, "refuse_table_adapters", lambda self: None)  # as 1.0.6 trained
        old = _trainer(tmp_path / "old", targets)
        old.train(_loader(torch, 64), steps=1)
        old.save(str(folder))
    new = _trainer(tmp_path / ("old" if how == "resume" else "new"), targets,
                   **({"init_adapter": str(folder)} if how == "init_adapter" else {}))
    if how.startswith("load"):
        new.load_checkpoint(str(folder), load_optimizer="weights" not in how)
    out = new.train(_loader(torch, 64), steps=3,
                    **({"resume_from": str(folder)} if how == "resume" else {}))
    assert out["loss_history"]


def _cli(tmp_path, *words):
    from tests.conftest import checkout_env

    (tmp_path / "d.jsonl").write_text(json.dumps({"messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}) + "\n")
    proc = subprocess.run(
        [sys.executable, "-P", "-c", "from poros.cli.main import cli; cli()", "agents", "train",
         "Qwen/Qwen2.5-0.5B-Instruct", "--data", "d.jsonl", "--steps", "2", "--wait", *words],
        capture_output=True, text=True, cwd=tmp_path, stdin=subprocess.DEVNULL,
        env=checkout_env({**os.environ, "POROS_DEV_SIMULATE": "1",
                          "POROS_DEV_SIMULATE_GPU": "RTX 4090:24.0", "HOME": str(tmp_path),
                          "POROS_HOME": str(tmp_path / "poros")}))
    return proc.returncode, proc.stdout + proc.stderr


@pytest.mark.parametrize("words", [[], ["--recipe", "sft"]])
def test_the_command_line_says_it_before_a_download(words, tmp_path):
    for targets, refused in (("q_proj,lm_head", True), (".*(q_proj|lm_head)", True),
                             ("^(?!.*lm_head).*q_proj$", False)):
        code, said = _cli(tmp_path, *words, f"lora_target_modules={targets}")
        assert (code != 0) is refused, said[-900:]
        assert ("puts an adapter on lm_head," in said) is refused


def test_a_refused_pattern_leaves_the_run_it_would_have_replaced(tmp_path):
    code, said = _cli(tmp_path, "--output", "old")
    assert code == 0, said[-900:]
    (tmp_path / "old" / "checkpoint-1").mkdir(exist_ok=True)
    (tmp_path / "old" / "checkpoint-1" / "adapter_model.safetensors").write_bytes(b"trained")

    def files():
        return {p.relative_to(tmp_path): p.read_bytes()
                for p in (tmp_path / "old").rglob("*") if p.is_file()}

    before = files()
    code, said = _cli(tmp_path, "--output", "old", "--overwrite", "--yes",
                      "lora_target_modules=.*(q_proj|lm_head)")
    assert code != 0 and "puts an adapter on lm_head," in said, said[-900:]
    assert files() == before


@pytest.mark.parametrize("targets,named", [
    (r".*(q_proj|lm_head)", ["lm_head"]), (r"model\..*", ["embed_tokens"]),
    (".*", ["embed_tokens", "lm_head"]), (r"gpt_neox\.embed_in", [r"gpt_neox\.embed_in"]),
    (r".*_(?:proj|out)", []),  # another family's embed_out too: harmless here, the load's to say
    (r"model\.layers\..*", []), ("all-linear", []), ("experts", []), ("(", []), (None, []),
    (["q_proj", "model.embed_tokens"], ["model.embed_tokens"])])
def test_a_pattern_is_read_by_pefts_own_rule(targets, named):
    from types import SimpleNamespace

    from poros.preflight.start import named_tables

    assert named_tables(SimpleNamespace(lora_target_modules=targets)) == named


def test_a_loop_of_the_callers_own_is_told(tmp_path, caplog):
    """Run.from_trainer with a hand-written loop meets no refusal: the placement itself says it."""
    with caplog.at_level("WARNING"):
        _trainer(tmp_path / "a", ["q_proj", "v_proj"])
        assert "does not train" not in caplog.text
        _trainer(tmp_path / "b", ["q_proj", "lm_head"])
    assert "lm_head: its adapter does not train" in caplog.text
