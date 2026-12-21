"""`poros update` and the daily look at PyPI: no test touches the network (the fetch is faked, and
the suite turns the check off: tests/conftest.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error

import pytest
from typer.testing import CliRunner

from poros import __version__, runs
from poros.cli import contract
from poros.cli.commands import update
from poros.cli.main import app
from tests.conftest import checkout_env

FETCH = update.latest_release
OFF = ("POROS_NO_UPDATE_CHECK", "CI", "HF_HUB_OFFLINE", "POROS_DEV_SIMULATE", "POROS_AGENT",
       "POROS_OUTPUT")


@pytest.fixture
def home(tmp_path, monkeypatch):
    for variable in OFF:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("POROS_HOME", str(tmp_path))
    asked = []

    def fetch():
        asked.append(1)
        return "99.0"

    monkeypatch.setattr(update, "latest_release", fetch)

    class Now:  # the thread, run where it is started
        def __init__(self, target, **_):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(update.threading, "Thread", Now)
    return asked


def test_the_suite_turns_the_check_off():
    assert os.environ["POROS_NO_UPDATE_CHECK"] == "1" and update.off()


def test_it_asks_once_a_day_and_keeps_the_answer(home):
    update.check_in_background()
    update.check_in_background()
    assert len(home) == 1 and update.cached()["latest"] == "99.0"
    update._keep(checked_at=time.time() - update.DAY - 1)
    update.check_in_background()
    assert len(home) == 2


@pytest.mark.parametrize("fails", [urllib.error.URLError("offline"), TimeoutError(), b"{not json",
                                   b'{"info": {}}', b'{"info": {"version": 3}}'])
def test_a_failed_check_is_silent_and_keeps_what_was_known(home, monkeypatch, fails):
    import io

    def answer(*_, **__):
        if isinstance(fails, Exception):
            raise fails
        return io.BytesIO(fails)

    monkeypatch.setattr(update, "latest_release", FETCH)  # the real one, its network faked
    monkeypatch.setattr("urllib.request.urlopen", answer)
    assert update.latest_release() is None
    update._keep(latest="1.0.0")
    update._check()
    assert update.cached()["latest"] == "1.0.0" and update._today(update.cached()["checked_at"])


@pytest.mark.parametrize("variable,value", [("POROS_NO_UPDATE_CHECK", "1"), ("CI", "true"),
                                            ("HF_HUB_OFFLINE", "1"), ("POROS_DEV_SIMULATE", "1")])
def test_each_switch_turns_it_off(home, monkeypatch, variable, value):
    assert not update.off()
    monkeypatch.setenv(variable, value)
    update.check_in_background()
    update._keep(latest="99.0")
    assert update.off() and home == [] and update.news() is None


def test_the_notice_is_said_once_a_day_and_never_in_json(home, monkeypatch, capsys):
    update._keep(latest="99.0")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    contract.force_json()
    update.notice()
    contract.reset()
    monkeypatch.setenv("POROS_AGENT", "1")
    update.notice()
    monkeypatch.delenv("POROS_AGENT")
    assert capsys.readouterr().err == ""
    update.notice()
    update.notice()
    said = capsys.readouterr().err
    assert said.count(f"Poros 99.0 is out (you have {__version__}): poros update") == 1


def test_no_notice_when_this_is_the_latest(home, monkeypatch, capsys):
    update._keep(latest=__version__)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    update.notice()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("prefix,command", [
    ("/h/.local/share/uv/tools/poros-train", ["uv", "tool", "upgrade", "poros-train"]),
    ("/h/.local/share/pipx/venvs/poros-train", ["pipx", "upgrade", "poros-train"]),
    ("/h/project/.venv", [sys.executable, "-P", "-m", "pip", "install", "-U", "poros-train"])])
def test_the_upgrade_follows_how_poros_was_installed(monkeypatch, prefix, command):
    import importlib.util

    monkeypatch.setattr(update.sys, "prefix", prefix)
    found = importlib.util.find_spec  # a venv with pip (one without: test_audit_105_ux)
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: object() if name == "pip" else found(name, *a))
    assert update.upgrade_command() == command


def test_versions_compare_as_numbers_and_a_pre_release_is_never_newer():
    assert update.newer("1.0.10", "1.0.9") and update.newer("1.1", "1.0.3")
    assert not update.newer("1.0", "1.0.0") and not update.newer("1.0.2", "1.0.3")
    assert not update.newer("1.1.0rc1", "1.0.3") and not update.newer("1.0.4", "1.0.4.dev0")


def _json(*args):
    out = CliRunner().invoke(app, ["update", *args, "--json"])
    return out.exit_code, json.loads(out.stdout.strip().splitlines()[-1])


def test_check_reports_and_changes_nothing(home, monkeypatch):
    monkeypatch.setattr(update, "_upgrade", lambda argv: pytest.fail("ran the upgrade"))
    code, out = _json("--check")
    assert code == 0 and out == {"schema": "poros.update.v1", "from": __version__, "to": "99.0",
                                 "command": " ".join(update.upgrade_command()), "ok": None,
                                 "note": None}


def test_already_the_latest_says_so_and_exits_0(home, monkeypatch):
    monkeypatch.setattr(update, "latest_release", lambda: __version__)
    monkeypatch.setattr(update, "_upgrade", lambda argv: pytest.fail("ran the upgrade"))
    code, out = _json("--yes")
    assert code == 0 and out["ok"] is True and out["to"] == __version__


def test_it_refuses_while_a_run_is_live(home, monkeypatch):
    live = runs.Run(id="r1", kind="run", state="running", model="m", name="r1", output_dir="o",
                    created_at=None, started_at=None, finished_at=None, step=1, total=9,
                    loss=None, error=None, folder="f")
    monkeypatch.setattr(runs, "all_runs", lambda: [live])
    monkeypatch.setattr(update, "_upgrade", lambda argv: pytest.fail("ran the upgrade"))
    code, out = _json("--yes")
    assert code == 2 and out["error"]["hint"] == "poros runs stop r1"


def test_it_upgrades_and_a_failure_names_the_command(home, monkeypatch):
    ran = []
    monkeypatch.setattr(update, "_upgrade", lambda argv: ran.append(argv) or 0)
    code, out = _json("--yes")
    assert code == 0 and out["ok"] is True and ran == [update.upgrade_command()]
    monkeypatch.setattr(update, "_upgrade", lambda argv: 1)
    code, out = _json("--yes")
    assert code == 5 and out["error"]["hint"] == " ".join(update.upgrade_command())


def test_a_person_is_asked_first(home, monkeypatch):
    asked = []
    monkeypatch.setattr(update.contract, "confirm", lambda action, yes: asked.append((action, yes)))
    monkeypatch.setattr(update, "_upgrade", lambda argv: 0)
    update.run(yes=False)
    assert asked == [(f"Update Poros {__version__} to 99.0?", False)]


def test_update_is_a_session_command():
    from poros.cli import app as words
    from poros.cli.ui.complete import command_tree

    assert "update" in command_tree() and words._typer_form(["update"])


def _agent(home, *args, cache=None, code="0"):
    """`poros agents ...` in a subprocess, PyPI faked to say 99.0 and the upgrade to exit
    ``code``."""
    if cache is not None:
        (home / "update.json").write_text(json.dumps(cache))
    fake = ("import poros.cli.commands.update as u\n"
            "u.latest_release = lambda: '99.0'\n"
            f"u._upgrade = lambda argv: {code}\n"
            "from poros.cli.main import cli; cli()")
    proc = subprocess.run([sys.executable, "-P", "-c", fake, "agents", *args],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          env=checkout_env({**os.environ, "POROS_HOME": str(home)}))
    return proc.returncode, json.loads(proc.stdout)


def test_an_agent_is_asked_then_updates_with_yes(tmp_path):
    code, asked = _agent(tmp_path, "update")
    assert code == 2 and asked["schema"] == "poros.needs_input.v1"
    (question,) = asked["questions"]
    assert question["choices"][0]["command"] == "poros agents update --yes"
    assert f"{__version__} to 99.0" in question["prompt"]
    code, done = _agent(tmp_path, "update", "--yes")
    assert code == 0 and done["schema"] == "poros.update.v1"
    assert (done["from"], done["to"], done["ok"]) == (__version__, "99.0", True)


def test_an_agents_version_says_the_latest_when_known(tmp_path):
    code, bare = _agent(tmp_path, "version")
    assert code == 0 and bare == {"schema": "poros.version.v1", "version": __version__}
    code, said = _agent(tmp_path, "version", cache={"checked_at": time.time(), "latest": "99.0"})
    assert said["latest"] == "99.0" and said["update_available"] is True


def test_no_notice_into_a_pipe(home, monkeypatch, capsys):
    """`poros runs | grep x`: stdout is a pipe though stderr is the terminal."""
    update._keep(latest="99.0")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    update.notice()
    assert capsys.readouterr().err == ""


def test_a_check_is_counted_before_pypi_answers(home, monkeypatch):
    """A command that exits before the answer still counts the day's check."""
    idle = type("Idle", (), {"start": lambda self: None})
    monkeypatch.setattr(update.threading, "Thread", lambda **_: idle())
    update.check_in_background()
    assert update._today(update.cached().get("checked_at"))


def test_an_update_in_the_session_says_to_start_again(monkeypatch):
    from poros.cli.schemas import UpdateOutput
    from poros.cli.ui import components as c

    monkeypatch.setattr(c, "in_session", True)
    lines = update.view(UpdateOutput(from_="1.0.3", to="1.0.4", command="pip", ok=True), 100)
    assert "quit and start poros again to use the new version" in str(lines)
