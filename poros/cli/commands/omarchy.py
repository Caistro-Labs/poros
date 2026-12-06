"""`poros omarchy`: Poros on Omarchy (omarchy.org). `bar` prints the newest live run as one
line of Waybar JSON, which Omarchy's bar reads as well as Waybar; `install` writes a launcher
entry and the bar widget, and prints what turns the widget on. Hidden from `poros --help`: it is
for Omarchy alone. The theme's colors and the notification at a run's end are poros.omarchy."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
from pathlib import Path

import typer

from poros import __version__

omarchy_app = typer.Typer(name="omarchy", hidden=True, no_args_is_help=True,
                          help="Poros on Omarchy: bar widget and launcher entry.")

PLUGIN = "caistro.poros"  # its folder under ~/.config/omarchy/plugins, and its id
DESKTOP = """[Desktop Entry]
Type=Application
Name=Poros
Comment=Fine-tune models bigger than your GPU
Exec={poros}
Icon=utilities-terminal
Terminal=true
Categories=Development;
"""
MANIFEST = {"schemaVersion": 1, "id": PLUGIN, "name": "Poros", "version": __version__,
            "description": "Shows the active Poros run: step, loss, and time left",
            "kinds": ["bar-widget"], "entryPoints": {"barWidget": "Widget.qml"},
            "barWidget": {"displayName": "Poros", "category": "Development",
                          "allowMultiple": False}}
# Omarchy 4's bar widget: `poros omarchy bar` every 10 seconds, shown while a run is live
WIDGET = """import QtQuick
import Quickshell.Io
import qs.Ui

BarWidget {
  id: root
  property var run: ({})

  visible: !!root.run.text
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Process {
    id: poll
    command: [@POROS@, "omarchy", "bar"]
    stdout: StdioCollector {
      waitForEnd: true
      onStreamFinished: {
        try { root.run = JSON.parse(text) } catch (e) { root.run = ({}) }
      }
    }
  }

  Timer {
    interval: 10000
    running: true
    repeat: true
    triggeredOnStart: true
    onTriggered: if (!poll.running) poll.running = true
  }

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    text: root.run.text || ""
    tooltipText: root.run.tooltip || ""
    onPressed: root.bar.run(@OPENS@)
  }
}
"""


@omarchy_app.command("bar")
def bar() -> None:
    """Print the newest active run (else newest queued) as one line of Waybar JSON; text is empty
    when none is live."""
    from poros import runs

    live = [r for r in runs.all_runs() if r.state not in runs.TERMINAL]
    if not live:
        typer.echo(json.dumps({"text": ""}))
        return
    from poros.cli.ui.agent_text import MARK
    from poros.cli.ui.components import duration
    from poros.cli.verbs import runs_live

    s = runs_live.snapshot(min(live, key=lambda r: r.state != "running"))  # a queued one waits
    said = [f"{MARK} {s.step}/{s.total}" if s.total else f"{MARK} {s.step}"]
    said += [f"{s.loss_smooth:.2f}"] if s.loss_smooth is not None else []
    said += [duration(s.eta_s)] if s.eta_s else []
    typer.echo(json.dumps({"text": " · ".join(said), "tooltip": "\n".join(s.card),
                           "class": s.state}))


@omarchy_app.command("install")
def install() -> None:
    """Install the Poros launcher entry and bar widget, and print how to enable the widget."""
    if "OMARCHY_PATH" not in os.environ:
        typer.echo("This is for Omarchy (omarchy.org); this session is not Omarchy.", err=True)
        raise typer.Exit(1)
    said = Path(sys.argv[0])  # this poros, by its path: an older one can be first on PATH
    poros = str(said.absolute()) if said.name == "poros" else "poros"
    opens = f"omarchy-launch-tui {shlex.quote(poros)} runs"
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    files = {data / "applications" / "poros.desktop": DESKTOP.format(poros=poros)}
    omarchy_4 = shutil.which("omarchy-shell")  # its bar takes widget plugins; Omarchy 3's is Waybar
    if omarchy_4:
        plugin = Path.home() / ".config" / "omarchy" / "plugins" / PLUGIN
        files[plugin / "manifest.json"] = json.dumps(MANIFEST, indent=2) + "\n"
        files[plugin / "Widget.qml"] = WIDGET.replace("@POROS@", json.dumps(poros)).replace(
            "@OPENS@", json.dumps(opens))
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        typer.echo(f"Wrote {path}")
    if omarchy_4:
        typer.echo("Enable the bar widget:\n"
                   f"  omarchy-shell shell rescanPlugins && omarchy plugin enable {PLUGIN}")
        return
    module = {"exec": f"{shlex.quote(poros)} omarchy bar", "return-type": "json",
              "interval": 10, "on-click": opens}
    typer.echo("Add this module to ~/.config/waybar/config.jsonc:\n"
               f'  "custom/poros": {json.dumps(module)},\n'
               'Then add "custom/poros" to "modules-right" and run omarchy-restart-waybar.')
