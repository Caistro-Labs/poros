"""The 1.0.5 audit's user and agent findings, one test each."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from poros.core.config import PorosConfig
from tests.cli.test_output_over_start import world  # noqa: F401  (a finished run)
from tests.conftest import checkout_env

REAL = Path(__file__).parents[1] / "metal" / "real_configs"


def _cfg(**over) -> PorosConfig:
    return PorosConfig(**{"model_name_or_path": "m", "dataset": "synthetic", **over})


def _raw(name: str) -> dict:
    return json.loads((REAL / f"{name}.json").read_text())


@pytest.mark.parametrize("said, read", [
    ("q_proj,k_proj", ["q_proj", "k_proj"]), ("[q_proj, k_proj]", ["q_proj", "k_proj"]),
    ("[q_proj]", ["q_proj"]), ("q_proj", "q_proj"), ("experts", "experts"),
    ("x{1,2}", "x{1,2}"), ("[qk]_proj", "[qk]_proj")])  # a regex stays one pattern
def test_a_key_value_list_of_target_modules_is_a_list(said, read):
    """M1: lora_target_modules=q_proj,k_proj reached the config as one name."""
    from poros.cli.sheets.fit import _typed

    assert _cfg(lora_target_modules=said).lora_target_modules == read
    assert _typed("lora_target_modules", said) == read  # as train --check types it


def test_an_empty_precision_is_the_default():
    assert _cfg(precision=None).precision == _cfg(precision="").precision == "full"


def test_the_moe_refusal_names_this_models_linears_and_a_mac_its_experts(monkeypatch):
    """M2: the refusal listed all 19 names for any model, and on a Mac named linears it would
    refuse there next."""
    pytest.importorskip("transformers")
    from poros.plan import configs
    from poros.preflight.start import moe_settings_refusal

    monkeypatch.setattr(configs, "read_model_config", lambda *a, **k: _raw("mixtral_8x7b"))
    cfg = _cfg(model_name_or_path="mistralai/Mixtral-8x7B-v0.1", lora_target_modules="q_proj,bog")
    said = moe_settings_refusal(cfg, False).info.message
    assert "'bog'" in said and "q_proj, k_proj, v_proj, o_proj;" in said
    assert "in_proj_qkv" not in said and "kv_b_proj" not in said
    assert "on a Mac" in moe_settings_refusal(cfg, True).info.message


def test_the_settings_sheet_says_dtype_offers_precision_and_a_moes_layers():
    """M2c, M3: "precision" set torch_dtype, and a MoE's layers row offered all-linear alone."""
    from poros.cli import sheets
    from poros.cli.train_settings import setting

    assert setting("torch_dtype").label == "dtype"
    assert [v for v, _ in setting("precision").choices] == ["full", "fast"]
    a = types.SimpleNamespace(plan=types.SimpleNamespace(entry="moe", path=None), preset={},
                              config={})
    row = next(f for f in sheets._setting_rows({"lora_target_modules=": ""}, a)
               if f.key == "lora_target_modules=")
    assert [o.value for o in row.options()] == ["", "experts"]


def test_update_uses_uv_where_the_venv_has_no_pip(monkeypatch):
    """P6: a `uv venv` has no pip, and `python -m pip install` failed there."""
    import importlib.util

    from poros.cli.commands import update

    monkeypatch.setattr(sys, "prefix", "/home/me/project/.venv")
    found = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: None if name == "pip" else found(name, *a))
    assert update.upgrade_command() == ["uv", "pip", "install", "-U", "--python",
                                        sys.executable, "poros-train"]


def test_sharegpt_roles_are_a_users_and_an_assistants():
    """A chat row with role human and gpt was "no assistant turn"."""
    from poros.data import _as_turns

    said = _as_turns([{"role": "human", "content": "hi"}, {"role": "gpt", "content": "yo"}],
                     "user", 1)
    assert [t["role"] for t in said] == ["user", "assistant"]


def _poros(*args, cwd, stdout=subprocess.PIPE):
    return subprocess.run(
        [sys.executable, "-P", "-c", "from poros.cli.main import cli; cli()", *args],
        stdout=stdout, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, cwd=cwd, text=True,
        env=checkout_env({**os.environ, "POROS_HOME": str(cwd / "poros"),
                          "POROS_DEV_SIMULATE": "1"}))


@pytest.mark.skipif(sys.platform == "win32", reason="a pty")
def test_agents_answer_json_in_a_terminal_too(tmp_path):
    """P4: at a terminal (as an agent's tool may run it) it printed a table."""
    import pty

    (tmp_path / "d.jsonl").write_text(json.dumps({"messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}) + "\n")
    lead, follow = pty.openpty()
    with os.fdopen(lead, "rb", buffering=0) as screen:
        proc = _poros("agents", "data", "d.jsonl", cwd=tmp_path, stdout=follow)
        os.close(follow)
        out = b""
        try:
            while chunk := screen.read(4096):
                out += chunk
        except OSError:  # the pty closed: all of it is read
            pass
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.decode())["schema"] == "poros.data.v1"


def test_a_config_files_check_says_what_checks_it(tmp_path):
    """P7: "train has no --check; did you mean --help?"."""
    (tmp_path / "run.yaml").write_text("model_name_or_path: Qwen/Qwen2.5-0.5B-Instruct\n"
                                       "dataset: ./chats.jsonl\n")
    proc = _poros("agents", "train", "run.yaml", "--check", cwd=tmp_path)
    said = json.loads(proc.stdout)["error"]
    assert proc.returncode == 2 and "did you mean --help" not in said["message"]
    assert said["hint"] == ("poros agents train Qwen/Qwen2.5-0.5B-Instruct --data ./chats.jsonl "
                            "--check")


def test_help_says_an_example_once_and_no_flags_is_said(tmp_path):
    help_ = _poros("agents", "machine", "--help", cwd=tmp_path).stdout
    assert help_.count("    poros agents machine\n") == 1
    said = json.loads(_poros("agents", "arch", "some/model", "--gpu", cwd=tmp_path).stdout)
    assert said["error"]["message"] == "arch has no --gpu; arch takes no flags"


def test_eval_scores_dpo_against_the_reference_the_run_trained_against(tmp_path):
    """P2: a --from run's DPO reference is its parent's policy; eval took the base's."""
    torch = pytest.importorskip("torch")
    from poros.cli.verbs import evaluate_pass as ep

    base = ep.Side(seq=[(-10.0, -12.0), (-9.0, -8.0)])
    run = ep.Side(seq=[(-5.0, -15.0), (-7.0, -9.0)])
    torch.save(torch.tensor([[-6.0, -14.0], [-8.0, -9.0]]), tmp_path / "ref.pt")
    rows = ep.Rows(types.SimpleNamespace(pairs=True), "pairs", "held_out", 2, "p.jsonl",
                   reference=tmp_path / "ref.pt")
    said = ep.numbers(base, run, rows, 0.1)
    margin = 0.1 * torch.tensor([(-5 + 6) - (-15 + 14), (-7 + 8) - (-9 + 9)])
    assert said["trained"]["loss"] == pytest.approx(
        float(-torch.nn.functional.logsigmoid(margin).mean()))
    assert said["base"]["prefers"] == 1  # the adapter-off pass's own: one baseline per field


def test_a_checks_next_names_the_run_last_was_and_a_delete_says_its_id(world):  # noqa: F811
    """The next line of `--check --from last` said last, which names the new run once it starts;
    `checkpoint delete --run-id last` said "no run last" where list took it."""
    from tests.cli.test_output_over_start import _poros as simulated

    cwd, _ = world
    ran = json.loads(simulated(cwd, "agents", "run", "list").stdout)["runs"][0]["id"]
    said = simulated(cwd, "agents", "train", "--from", "last", "--data", "more.jsonl", "--check")
    nxt = json.loads(said.stdout)["next"][0].split()
    assert nxt[nxt.index("--from") + 1] == ran
    hit = json.loads(simulated(cwd, "agents", "checkpoint", "delete", "--run-id", "last"
                               ).stdout)["error"]
    assert hit["code"] == "E_NOT_FOUND" and f"last is run {ran}" in hit["message"]
    assert list((cwd / "out").glob("checkpoint-*"))  # nothing deleted
