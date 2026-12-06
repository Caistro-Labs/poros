"""Poros on Omarchy: the theme's colors, the notification at a run's end, `poros omarchy bar`
and `poros omarchy install`, each against files laid out as Omarchy 4 and Omarchy 3 lay them
out (no Omarchy machine here), and each inert where Omarchy is not."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from poros import jobs, omarchy, runs
from poros.cli import theme
from poros.cli.commands.omarchy import PLUGIN, omarchy_app
from tests.cli.test_runs_live import _run

OMARCHY_4 = """mode = "dark"
accent = "#89b4fa"
muted = "#585b70"
foreground = "#cdd6f4"
red = "#f38ba8"
yellow = "#f9e2af"
green = "#a6e3a1"
"""
OMARCHY_3 = """accent = "#7aa2f7"
foreground = "#a9b1d6"
color1 = "#f7768e"
color2 = "#9ece6a"
color3 = "#e0af68"
color8 = "#444b6a"
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Omarchy, as far as Poros can tell: OMARCHY_PATH set, a home folder of its own with a
    POROS_HOME in it, and on PATH first an omarchy-notification-send that only writes down what
    it was asked to say (a real one is never reached)."""
    monkeypatch.setenv("OMARCHY_PATH", str(tmp_path / "omarchy"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("POROS_HOME", str(tmp_path / ".poros"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    _command(tmp_path, "omarchy-notification-send")
    return tmp_path


def _theme(home, where, text):
    path = home / where / "omarchy/current/theme/colors.toml"
    path.parent.mkdir(parents=True)
    path.write_text(text)


def _command(home, name, body="exit 0"):
    """An Omarchy command on PATH; this one writes its arguments to <name>.said."""
    path = home / "bin" / name
    path.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{home / name}.said"\n{body}\n')
    path.chmod(0o755)


def test_the_colors_are_the_current_themes_by_role(home):
    _theme(home, ".local/state", OMARCHY_4)
    assert omarchy.colors() == {"accent": "#89b4fa", "text": "#cdd6f4", "dim": "#585b70",
                                "ok": "#a6e3a1", "warn": "#f9e2af", "error": "#f38ba8"}


def test_an_omarchy_3_theme_gives_its_ansi_colors(home):
    _theme(home, ".config", OMARCHY_3)
    assert omarchy.colors() == {"accent": "#7aa2f7", "text": "#a9b1d6", "dim": "#444b6a",
                                "ok": "#9ece6a", "warn": "#e0af68", "error": "#f7768e"}


def test_off_omarchy_or_on_a_broken_theme_there_are_none(home, monkeypatch):
    assert omarchy.colors() == {}
    _theme(home, ".local/state", 'accent = "#89b4fa\n')  # not TOML
    _theme(home, ".config", 'accent = "blue"\n')  # no hex
    assert omarchy.colors() == {}
    (home / ".local/state/omarchy/current/theme/colors.toml").write_text(OMARCHY_4)
    monkeypatch.delenv("OMARCHY_PATH")  # its files, but not Omarchy's session
    assert omarchy.colors() == {}


def test_the_palette_takes_the_themes_colors_in_place_of_its_own(monkeypatch):
    dark = theme.palette()
    assert theme.ok() == f"color({dark['ok']})"
    monkeypatch.setattr(theme, "THEME", {"ok": "#a6e3a1"})
    assert theme.ok() == "#a6e3a1" and theme.palette()["accent"] == dark["accent"]


@pytest.mark.parametrize("on_omarchy", [True, False])
def test_the_cli_reads_the_theme_as_it_starts(home, monkeypatch, on_omarchy):
    _theme(home, ".local/state", OMARCHY_4)
    if not on_omarchy:
        monkeypatch.delenv("OMARCHY_PATH")
    said = subprocess.run(
        [sys.executable, "-c", "from poros import palette; from poros.cli.ui import style; "
                               "print(palette.ACCENT, style.ACCENT, style.ERROR, "
                               "style._nearest_256(style.ACCENT))"],
        capture_output=True, text=True, check=True, env=os.environ).stdout.split(maxsplit=1)
    if on_omarchy:  # the theme's accent and red; only the brand's orange is pinned to 208
        assert said == ["#89b4fa", "(137, 180, 250) (243, 139, 168) 111\n"]
    else:
        assert said == ["color(208)", "(255, 107, 53) (229, 72, 77) 208\n"]


def test_a_run_that_ends_says_so_on_the_desktop(home, monkeypatch):
    said = home / "omarchy-notification-send.said"
    folder = _run(home / ".poros")
    runs.update(folder, state="running")
    assert not said.exists()
    runs.update(folder, state="cancelled")
    assert said.read_text() == "Poros\n1027-1400-aaaa stopped\n"
    said.unlink()
    monkeypatch.delenv("OMARCHY_PATH")
    runs.update(folder, state="succeeded")
    assert not said.exists()  # off Omarchy: nothing


def test_a_job_that_ends_says_so_and_a_failing_sender_fails_nothing(home):
    _command(home, "omarchy-notification-send", "exit 1")
    job = home / "j-1"
    job.mkdir()
    jobs.write_status(job, state="running")
    assert not (home / "omarchy-notification-send.said").exists()
    jobs.write_status(job, state="failed")
    assert (home / "omarchy-notification-send.said").read_text() == "Poros\nj-1 failed\n"


def _bar() -> dict:
    out = CliRunner().invoke(omarchy_app, ["bar"])
    assert out.exit_code == 0 and len(out.output.splitlines()) == 1
    return json.loads(out.output)


def test_the_bar_shows_the_live_run_and_nothing_when_none_is(home):
    assert _bar() == {"text": ""}
    _run(home / ".poros")
    said = _bar()
    assert said["text"] == "▛▜ 4/10 · 2.70 · 6.0s" and said["class"] == "running"
    assert said["tooltip"].splitlines()[0].endswith("4/10  eta 6.0s")
    newer = home / ".poros/runs/1027-1500-bbbb"  # a newer run, ended
    newer.mkdir()
    (newer / "action.json").write_text(json.dumps({"model": "Qwen/Qwen3-8B", "steps": 5}))
    for state in ("succeeded", "queued"):  # ended, or waiting for the GPU the live one holds
        (newer / "status.json").write_text(json.dumps({
            "id": newer.name, "state": state, "created_at": "2026-10-27T19:00:00+00:00",
            "output_dir": str(newer)}))
        assert runs.all_runs()[0].id == newer.name
        assert _bar() == said


def test_install_writes_the_launcher_and_omarchy_4s_widget(home, monkeypatch):
    _command(home, "omarchy-shell")
    monkeypatch.setattr(sys, "argv", [str(home / "venv/bin/poros")])
    out = CliRunner().invoke(omarchy_app, ["install"])
    assert out.exit_code == 0, out.output
    assert f"omarchy plugin enable {PLUGIN}" in out.output
    desktop = (home / ".local/share/applications/poros.desktop").read_text()
    assert f"Exec={home}/venv/bin/poros\n" in desktop and "Terminal=true\n" in desktop
    plugin = home / ".config/omarchy/plugins" / PLUGIN
    manifest = json.loads((plugin / "manifest.json").read_text())
    # what omarchy-plugin-validate and the shell's registry hold a manifest to
    assert manifest["schemaVersion"] == 1 and manifest["id"] == plugin.name
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", manifest["id"])
    assert not manifest["id"].startswith("omarchy.") and manifest["kinds"] == ["bar-widget"]
    assert all(manifest[k] for k in ("name", "version", "description"))
    widget = (plugin / manifest["entryPoints"]["barWidget"]).read_text()
    assert f'command: ["{home}/venv/bin/poros", "omarchy", "bar"]' in widget
    assert f'root.bar.run("omarchy-launch-tui {home}/venv/bin/poros runs")' in widget
    assert "@" not in widget


def test_install_on_omarchy_3_prints_the_waybar_module(home):  # no omarchy-shell
    out = CliRunner().invoke(omarchy_app, ["install"])
    assert out.exit_code == 0, out.output
    assert not (home / ".config/omarchy/plugins").exists()
    assert (home / ".local/share/applications/poros.desktop").is_file()
    line = next(x for x in out.output.splitlines() if '"custom/poros"' in x and "{" in x)
    module = json.loads(line.split(":", 1)[1].strip().rstrip(","))
    assert module == {"exec": "poros omarchy bar", "return-type": "json", "interval": 10,
                      "on-click": "omarchy-launch-tui poros runs"}
