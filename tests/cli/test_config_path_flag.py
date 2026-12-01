"""`poros train CONFIG.yaml --path NAME` overrides the config's path, as --block-size overrides
block_size: the field's values and its validation, and said in the config form's help."""

from __future__ import annotations

import json

import pytest


class _Gated(Exception):
    """The pre-run check was reached."""


def _train(tmp_path, monkeypatch, *argv, path=None):
    pytest.importorskip("torch")
    from typer.testing import CliRunner

    from poros.cli import main
    from poros.cli.commands import train as cli_commands_train
    from tests.cli.test_linear_attention_early import _host

    calls = _host(monkeypatch, "qwen2")
    gated: list = []

    def gate(cfg, mt, force, **kw):
        gated.append((cfg.path, cfg.path_decided))
        raise _Gated

    monkeypatch.setattr(cli_commands_train, "_plan_gate", gate)
    data = tmp_path / "train.jsonl"
    data.write_text('{"text": "a fine row"}\n')
    cfg = tmp_path / "run.yaml"
    cfg.write_text(f"model_name_or_path: Qwen/Qwen2.5-0.5B\ndataset: {data}\n"
                   f"output_dir: {tmp_path / 'out'}\n" + (f"path: {path}\n" if path else ""))
    res = CliRunner().invoke(main.app, ["train", str(cfg), "--json", *argv])
    return calls, gated, res


@pytest.mark.parametrize("name", ["efficient", "fast", "sequential"])
def test_the_flag_sets_the_path_the_check_judges(tmp_path, monkeypatch, recipe_configs_cached,
                                                 name):
    calls, gated, res = _train(tmp_path, monkeypatch, "--path", name)
    assert gated == [(name, False)], res.output
    resolved = json.loads((tmp_path / "out" / "config.resolved.json").read_text())
    assert resolved["path"] == name


def test_the_flag_overrides_the_configs_path(tmp_path, monkeypatch, recipe_configs_cached):
    calls, gated, res = _train(tmp_path, monkeypatch, "--path", "sequential", path="fast")
    assert gated == [("sequential", False)], res.output


def test_without_the_flag_the_configs_path_stands(tmp_path, monkeypatch, recipe_configs_cached):
    calls, gated, res = _train(tmp_path, monkeypatch, path="fast")
    assert gated == [("fast", False)], res.output


@pytest.mark.parametrize("name", ["fastest", "fast+cache"])
def test_a_value_the_field_does_not_take_is_refused_before_anything(tmp_path, monkeypatch, name):
    calls, gated, res = _train(tmp_path, monkeypatch, "--path", name)
    assert res.exit_code == 2, res.output
    line = next(x for x in res.output.splitlines() if x.startswith('{"schema":"poros.error'))
    assert json.loads(line)["error"]["code"] == "E_CONFIG"
    assert "path" in json.loads(line)["error"]["message"]
    assert calls == [] and gated == []


def test_the_config_forms_help_says_it():
    from typer.testing import CliRunner

    from poros.cli import main
    from poros.cli.verbs import train

    block = train.__doc__.split("With a config file:")[1]
    assert "--path NAME" in block and "override path: efficient, fast, or sequential" in block
    page = CliRunner().invoke(main.app, ["train", "run.yaml", "--help"]).output
    assert "--path" in page
