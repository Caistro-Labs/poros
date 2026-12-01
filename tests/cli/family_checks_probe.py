"""The family checks a pinned config run makes before its load, in order, with what each returned:
for tests/cli/test_pinned_family_checks.py, which compares them with a8d784071's
(tests/data/family_checks_a8d784071.json).

For every family in the built-in registry, a stand-in Hub id whose default branch and pinned
revision hold a config.json each (a Hugging Face cache with both snapshots, offline): the pin the
same snapshot as the default branch, the default branch the family and the pin a qwen2, and the
reverse; each without and with --unvalidated. And an uncatalogued qwen2 whose label count passes
the bounded resolver's limit, pinned at the default branch's own snapshot, also with --detach. Each run is `poros train run.yaml --yes --json`
on the simulated RTX 4090 (POROS_DEV_SIMULATE), stopped once the family checks are done (after
command.arch_refusal). The recorded calls: preflight.arch.resolve_model_type, train_cmd's
_family_gate and _assert_family, command.unvalidated_refusal, preflight.arch.carried_refusal and
asserted_only, command.arch_refusal.

Run against another tree (how the reference was made):

    PYTHONPATH=<tree> python tests/cli/family_checks_probe.py OUT.json

It imports only what both trees have; it sets its own environment and puts everything back.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ID = "probe/pinned"
MAIN, OTHER = "a" * 40, "b" * 40


class _Stop(Exception):
    """The family checks are done: the run goes no further."""


def _said(value: Any) -> Any:
    """A call's result as plain data: a refusal by its code and message, anything else as is."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return [_said(v) for v in value]
    info = getattr(value, "info", None) or value
    code = getattr(info, "code", None) or getattr(value, "code", None)
    message = getattr(info, "message", None) or getattr(value, "message", None)
    if code is not None or message is not None:
        return {"refusal": code, "message": message}
    return type(value).__name__


def _snapshots(hub: Path, main: dict, pinned: dict | None) -> str:
    """The stand-in repo; returns the revision the config pins (MAIN where ``pinned`` is None)."""
    repo = hub / f"models--{ID.replace('/', '--')}"
    import shutil

    shutil.rmtree(repo, ignore_errors=True)
    for rev, raw in ((MAIN, main), (OTHER, pinned)):
        if raw is None:
            continue
        (repo / "snapshots" / rev).mkdir(parents=True)
        (repo / "snapshots" / rev / "config.json").write_text(json.dumps(raw))
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(MAIN)
    return MAIN if pinned is None else OTHER


def _config_of(kind: str) -> dict:
    return {"model_type": kind, "num_hidden_layers": 2, "hidden_size": 64,
            "num_attention_heads": 4, "vocab_size": 128}


def run() -> dict:
    """{scenario: [[call, args, result], ...] + the run's end}, for every built-in family."""
    from huggingface_hub import constants
    from typer.testing import CliRunner

    import poros.cli.train_cmd as train_cmd
    import poros.core.env
    import poros.plan.configs
    import poros.preflight.arch as preflight_arch
    from poros.cli import contract
    from poros.cli.main import app
    from poros.cli.schemas import Figure
    from poros.cli.ui import simulate
    from poros.core import arch_registry

    command = train_cmd.command
    calls: list = []
    saved: list = []

    def patch(owner: Any, name: str, value: Any) -> None:
        saved.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def recorded(owner: Any, name: str, *, stop: bool = False) -> None:
        real = getattr(owner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            entry = [name, _said([a if not hasattr(a, "model_dump") else "<config>"
                                  for a in args]), None]
            calls.append(entry)
            try:
                result = real(*args, **kwargs)
            except Exception as exc:  # a refusal raised: recorded, then on its way
                entry[2] = {"raised": _said(exc)}
                raise
            entry[2] = _said(result)
            if stop and result is None:
                raise _Stop
            return result

        patch(owner, name, call)

    env = {"POROS_OUTPUT": "json", "HF_HUB_OFFLINE": "1", "POROS_DEV_SIMULATE": "1",
           "POROS_DEV_SIMULATE_GPU": "RTX 4090:24.0", "POROS_DEV_SIMULATE_STEP": "0.001",
           "POROS_DEV_SIMULATE_LOAD": "0"}
    old_env = {k: os.environ.get(k) for k in [*env, "POROS_HOME", "HF_HUB_CACHE",
                                               "POROS_USER_ASSERTED_ARCHS"]}
    out: dict = {}
    with tempfile.TemporaryDirectory(prefix="family-checks-") as tmp:
        home, hub = Path(tmp), Path(tmp) / "hub"
        os.environ.update(env, POROS_HOME=str(home / "home"), HF_HUB_CACHE=str(hub))
        os.environ.pop("POROS_USER_ASSERTED_ARCHS", None)
        patch(constants, "HF_HUB_CACHE", str(hub))
        patch(sys, "platform", "linux")
        patch(poros.core.env, "host_ram_free", lambda: 64.0)
        patch(poros.plan.configs, "download_size", lambda cfg: Figure(
            value=None, unit="GiB", source="unknown", why="offline probe"))
        simulate._gpu.cache_clear()
        for owner, name in ((preflight_arch, "resolve_model_type"),
                            (train_cmd, "_family_gate"), (train_cmd, "_assert_family"),
                            (command, "unvalidated_refusal"),
                            (preflight_arch, "carried_refusal"),
                            (preflight_arch, "asserted_only")):
            recorded(owner, name)
        recorded(command, "arch_refusal", stop=True)
        try:
            kinds = sorted(arch_registry._BUILTIN_ARCHITECTURES)
            other = "qwen2"
            # an uncatalogued qwen2 whose label count passes the bound (the bounded resolver's
            # "unknown"), pinned at the default branch's own snapshot, with --detach too
            labels = {**_config_of(other), "num_labels": 10**6}
            for kind in [*kinds, "qwen2-too-many-labels"]:
                shapes = ({"same-sha": (labels, None)} if kind == "qwen2-too-many-labels" else {
                    "same-sha": (_config_of(kind), None),
                    "pin-qwen2": (_config_of(kind), _config_of(other)),
                    "default-qwen2": (_config_of(other), _config_of(kind))})
                for shape, (main, pinned) in shapes.items():
                    for flags in ([], ["--unvalidated"], ["--detach"]):
                        if flags == ["--detach"] and kind != "qwen2-too-many-labels":
                            continue
                        revision = _snapshots(hub, main, pinned)
                        config = home / "run.yaml"
                        config.write_text(json.dumps({
                            "model_name_or_path": ID, "model_revision": revision,
                            "dataset": "synthetic", "max_steps": 2,
                            "blockwise_arch_check": "error",
                            "output_dir": str(home / f"out-{len(out)}")}))
                        calls.clear()
                        old_cwd = os.getcwd()
                        os.chdir(home)
                        try:
                            said = CliRunner().invoke(app, ["train", str(config), "--yes",
                                                            "--json", *flags])
                        finally:
                            os.chdir(old_cwd)
                            contract.reset()
                        lines = [x for x in said.stdout.splitlines() if x.startswith("{")]
                        end = ("stopped after the family checks"
                               if isinstance(said.exception, _Stop) else
                               {"exit": said.exit_code,
                                "error": (json.loads(lines[-1]).get("error") or {}).get("code")
                                if lines else None})
                        out[f"{kind} {shape} {' '.join(flags) or 'no flag'}"] = [
                            *[list(c) for c in calls], ["end", end]]
        finally:
            for owner, name, value in reversed(saved):
                setattr(owner, name, value)
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            simulate._gpu.cache_clear()
    return out


def scrubbed() -> dict:
    """``run()`` with every temporary folder written <tmp>."""
    import re

    got = run()
    text = json.dumps(got)
    text = re.sub(r"/[^\"\s]*family-checks-[^/\"\s]*", "<tmp>", text)
    return json.loads(text)


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(scrubbed(), indent=1, sort_keys=True) + "\n")
