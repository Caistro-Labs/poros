"""`poros train` refuses a POROS_LINEAR_ATTENTION value that is none of its modes at the start:
before the output, data and architecture checks, any Hub call and any load, with the error the
trainer gives at its load. Any model, with Gated DeltaNet layers or without."""

from __future__ import annotations

import json

import pytest

from poros.core.compute import (
    LINEAR_ATTENTION_ENV,
    LINEAR_ATTENTION_MODE_UNKNOWN,
    LINEAR_ATTENTION_MODE_UNKNOWN_FIX,
    LINEAR_ATTENTION_MODES,
    linear_attention_forced,
)
from poros.core.errors import PorosConfigError

torch = pytest.importorskip("torch")


class _Loaded(Exception):
    """The trainer was reached: every check before the load let the run through."""


def _host(monkeypatch, model_type):
    """A CUDA host where every Hub read, architecture read and load is recorded."""
    from poros.cli.commands import train as cli_commands_train
    from poros.preflight import arch as preflight_arch
    from poros.preflight import command
    from poros.train.trainer import PorosTrainer

    calls: list = []
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.get_device_capability", lambda device=None: (8, 9))
    monkeypatch.setattr("torch.cuda.get_device_name", lambda device=None: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr("torch.cuda.get_arch_list", lambda: ["sm_80", "sm_86", "sm_89"])
    monkeypatch.setattr(cli_commands_train, "_plan_gate", lambda cfg, mt, force: None)
    monkeypatch.setattr("poros.train.trainer.apply_expandable_segments", lambda *a, **k: None)

    def model_refusal(*a, **k):
        calls.append("model_refusal")
        return None

    def resolve(m):
        calls.append("resolve_model_type")
        return (model_type, "")

    def loaded(*a, **k):
        calls.append("from_pretrained")
        raise _Loaded

    def hub(name):
        def call(*a, **k):
            calls.append(name)
            raise AssertionError(f"the Hub was called: {name}")
        return call

    monkeypatch.setattr(command, "model_refusal", model_refusal)
    monkeypatch.setattr(preflight_arch, "resolve_model_type", resolve)
    monkeypatch.setattr(PorosTrainer, "from_pretrained", loaded)
    import huggingface_hub

    for name in ("hf_hub_download", "snapshot_download", "model_info"):
        monkeypatch.setattr(huggingface_hub, name, hub(name))
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", hub("HfApi.model_info"))
    return calls


def _train(tmp_path, model):
    from typer.testing import CliRunner

    from poros.cli import main

    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "a fine row"}\n')
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"model_name_or_path: {model}\ndataset: {data}\n"
                   f"output_dir: {tmp_path / 'out'}\n")
    return CliRunner().invoke(main.app, ["train", str(cfg), "--json"])


def _error(res) -> dict:
    line = next(x for x in res.output.splitlines() if x.startswith('{"schema":"poros.error'))
    return json.loads(line)["error"]


@pytest.mark.parametrize("model, model_type", [("Qwen/Qwen3.8-27B", "qwen3_5"),
                                               ("Qwen/Qwen2.5-0.5B", "qwen2")])
def test_a_misspelt_value_is_refused_before_any_check_fetch_or_load(tmp_path, monkeypatch,
                                                                    model, model_type):
    calls = _host(monkeypatch, model_type)
    monkeypatch.setenv(LINEAR_ATTENTION_ENV, "kernal")
    res = _train(tmp_path, model)
    assert res.exit_code == 2, res.output
    err = _error(res)
    assert err["code"] == "E_CONFIG"
    assert err["message"] == LINEAR_ATTENTION_MODE_UNKNOWN.format(env=LINEAR_ATTENTION_ENV,
                                                                  value="kernal")
    assert calls == []  # no architecture read, no Hub call, no load
    assert not (tmp_path / "out").exists()


def test_the_early_refusal_is_the_trainers_own_error(monkeypatch):
    """The same parser, so the same words, code and remedy at the start and at the load."""
    monkeypatch.setenv(LINEAR_ATTENTION_ENV, " Kernal ")
    with pytest.raises(PorosConfigError) as raised:
        linear_attention_forced()
    assert raised.value.info.message == LINEAR_ATTENTION_MODE_UNKNOWN.format(
        env=LINEAR_ATTENTION_ENV, value="kernal")
    assert raised.value.info.remediation == LINEAR_ATTENTION_MODE_UNKNOWN_FIX.format(
        env=LINEAR_ATTENTION_ENV, modes=", ".join(LINEAR_ATTENTION_MODES))


@pytest.mark.parametrize("value, mode", [(" KERNEL ", "kernel"), ("Windowed", "windowed"),
                                         ("\treference\n", "reference"), ("", None), ("  ", None)])
def test_a_good_value_in_any_case_or_spacing_passes(monkeypatch, value, mode):
    monkeypatch.setenv(LINEAR_ATTENTION_ENV, value)
    assert linear_attention_forced() == mode


def test_unset_returns_at_once(monkeypatch):
    monkeypatch.delenv(LINEAR_ATTENTION_ENV, raising=False)
    assert linear_attention_forced() is None


@pytest.mark.parametrize("value", [" KERNEL ", None])
def test_a_good_value_or_none_goes_on_to_the_checks_and_the_load(tmp_path, monkeypatch,
                                                                 recipe_configs_cached, value):
    calls = _host(monkeypatch, "qwen2")
    if value is None:
        monkeypatch.delenv(LINEAR_ATTENTION_ENV, raising=False)
    else:
        monkeypatch.setenv(LINEAR_ATTENTION_ENV, value)
    res = _train(tmp_path, "Qwen/Qwen2.5-0.5B")
    assert "from_pretrained" in calls, res.output
    assert "Unsupported linear-attention mode" not in res.output
