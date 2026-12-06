"""The path an agent walks from a data file to an exported adapter, in the simulator, held to
what keeps it cheap and right: each result validates against its schema and stays under its byte
cap, no figure carries more digits than it means, and every command a result suggests is a real
`poros agents` command. CPU only, seconds."""

from __future__ import annotations

import json
import shlex

from poros.cli.verbs import agents
from tests.cli.test_agent_schemas import FAST, held
from tests.cli.test_agents import _poros, home  # noqa: F401 (a fixture)

CHAT = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _suggested(value, key=""):
    """Every command a result offers to run: its next, command and hint, and each choice's."""
    if isinstance(value, dict):
        return [c for k, v in value.items() for c in _suggested(v, k)]
    if isinstance(value, list):
        return [c for v in value for c in _suggested(v, key)]
    said = key in ("next", "command", "hint") and isinstance(value, str)
    return [value] if said and value.startswith("poros ") else []


def _floats(value):
    if isinstance(value, dict):
        return [f for v in value.values() for f in _floats(v)]
    if isinstance(value, list):
        return [f for v in value for f in _floats(v)]
    return [value] if isinstance(value, float) else []


def _step(*args, cap=2048) -> tuple[dict, int]:
    proc = _poros("agents", *args, env=FAST)
    out = held(proc.stdout, " ".join(args))
    size = len(proc.stdout.encode())
    assert size <= cap, (args, size)
    for command in _suggested(out):
        words = shlex.split(command)
        assert words[:2] == ["poros", "agents"], command
        agents._command(words[2:])  # a Refusal where no command answers to these words
    assert all(float(f"{f:.6g}") == f for f in _floats(out)), out
    return out, size


def test_the_golden_path_is_small_valid_and_suggests_only_real_commands(home):  # noqa: F811
    (home / "work" / "d.jsonl").write_text((json.dumps(CHAT) + "\n") * 50)
    guide = len(_poros("agents").stdout.encode())
    assert guide <= 4096
    sizes = [_step("machine")[1], _step("data", "d.jsonl")[1],
             _step("train", MODEL, "--data", "d.jsonl", "--check")[1]]
    trained, size = _step("train", MODEL, "--data", "d.jsonl", "--steps", "3")
    run = trained["run"]
    folder = home / "poros" / "runs" / run  # the simulator writes no weights: as a run leaves them
    (folder / "adapter_model.safetensors").write_bytes(b"f" * 100)
    (folder / "adapter_config.json").write_text("{}")
    sizes += [size, *(_step(*args)[1] for args in (
        ("run", "watch", run, "--wait", "30"), ("run", "watch", run, "--frame"), ("eval", run),
        ("export", run, "--output", "./adapter")))]
    assert guide + sum(sizes) <= 12 * 1024, sizes
    listed, _ = _step("recipes", cap=8192)
    _step("recipes", "show", listed["setups"][-1]["key"], cap=4096)
