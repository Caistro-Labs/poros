"""`poros omarchy`: Poros on Omarchy (omarchy.org). `bar` prints the run the bar shows as one
line of Waybar JSON, which Omarchy's bar reads as well as Waybar, with what Omarchy 4's panel
draws beside it; `install` writes a launcher entry and, on Omarchy 4, the plugin
(poros/omarchy/plugin: the bar widget, its panel and their fonts), and prints what turns it on.
Hidden from `poros --help`: it is for Omarchy alone. The theme's colors and the notification at
a run's end are poros.omarchy."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

import typer

from poros import __version__

omarchy_app = typer.Typer(name="omarchy", hidden=True, no_args_is_help=True,
                          help="Poros on Omarchy: bar widget, panel and launcher entry.")

PLUGIN = "caistro.poros"  # its folder under ~/.config/omarchy/plugins, and its id
DESKTOP = """[Desktop Entry]
Type=Application
Name=Poros
Comment=Fine-tune models bigger than your GPU
Exec={poros}
Icon={icon}
Terminal=true
Categories=Development;
"""
# the launcher's icon: the Caistro arch (the CLI's own 13 by 10 grid) in Poros orange
ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges">'
        '<path fill="#FF6B35" fill-rule="evenodd" transform="translate(1.5 3)" '
        'd="M0 0H6V5H5V6H3V7H2V10H0Z M7 0H13V10H11V7H10V6H8V5H7Z"/></svg>\n')
MANIFEST = {"schemaVersion": 1, "id": PLUGIN, "name": "Poros", "version": __version__,
            "author": "Caistro Labs", "license": "Apache-2.0",
            "description": "Start, watch and stop Poros runs from the bar",
            "kinds": ["bar-widget"],
            "barWidget": {"displayName": "Poros", "category": "Development",
                          "allowMultiple": False, "defaultSection": "right"}}
FILES = Path(__file__).parents[2] / "omarchy" / "plugin"  # the widget, its panel and fonts
ON_PATH = 'property string poros: "poros"'  # the widget's poros until install names its own
SHOWN_S = 120  # how long the bar keeps a run that ended
RECENT = 4  # the ended runs the panel lists


@omarchy_app.command("bar")
def bar() -> None:
    """Print the run the bar shows as one line of Waybar JSON: the newest active run, else the
    newest queued, else one that ended in the last two minutes; text is empty when there is none.
    `run` (that run's figures and loss curve) and `recent` (the runs that ended) are the panel's."""
    from poros import runs

    every = runs.all_runs()
    live = [r for r in every if r.state not in runs.TERMINAL]
    ended = [r for r in every if r.state in runs.TERMINAL]
    shown = min(live, key=lambda r: r.state != "running") if live else next(  # a queued one waits
        (r for r in ended[:1] if _ago(r.finished_at) < SHOWN_S), None)
    said = _shown(shown) if shown else {"text": ""}
    said["recent"] = [{"id": r.id, "name": r.name, "model": r.model, "state": runs.ENDED[r.state],
                       "loss": r.loss} for r in ended[:RECENT + 1] if r is not shown][:RECENT]
    typer.echo(json.dumps(said))


def _shown(r) -> dict:
    from poros import runs
    from poros.cli.ui.components import duration
    from poros.cli.verbs import runs_live

    s = runs_live.snapshot(r)
    ended = runs.ENDED.get(s.state)
    said = [ended or (f"{s.step}/{s.total}" if s.total else str(s.step))]
    said += [f"{s.loss_smooth:.2f}"] if s.loss_smooth is not None else []
    eta = duration(s.eta_s) if s.eta_s and not ended else None
    said += [eta] if eta else []
    run = {"id": s.run, "name": s.name, "model": s.model, "state": s.state, "step": s.step,
           "total": s.total, "loss": s.loss_smooth, "eta": eta, "peak_gib": s.vram_peak_gib,
           "took": duration(s.elapsed_s) if ended and s.elapsed_s else None,
           "label": " · ".join(said), "losses": _losses(r.output_dir)}
    return {"text": run["label"], "tooltip": "\n".join(s.card), "class": s.state,
            "run": run}


def _ago(when: str | None) -> float:
    """Seconds since an ISO time; forever when there is none."""
    from datetime import datetime, timezone

    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(when)).total_seconds()
    except (TypeError, ValueError):
        return float("inf")


def _losses(folder: str, most: int = 48) -> list[float]:
    """The run's step losses as its record stands, a running mean over a tenth of them (three at
    least), in at most `most` points: the panel's curve."""
    from poros import runs
    from poros.cli.ui.agent_text import _buckets
    from poros.cli.verbs.runs_follow import parsed
    from poros.core.events import current

    events = current(parsed(runs.read_own(Path(folder) / "events.jsonl") or b""))
    xs = [e["data"]["loss"] for e in events if e.get("event_type") == "step"
          and isinstance(e.get("data", {}).get("loss"), (int, float))]
    k = max(3, len(xs) // 10)
    mean = [sum(xs[max(0, i - k + 1):i + 1]) / min(i + 1, k) for i in range(len(xs))]
    return [round(x, 4) for x in _buckets(mean, most)]


@omarchy_app.command("install")
def install() -> None:
    """Install the Poros launcher entry and, on Omarchy 4, the bar widget and its panel; print how
    to turn the widget on."""
    if "OMARCHY_PATH" not in os.environ:
        typer.echo("This is for Omarchy (omarchy.org); this session is not Omarchy.", err=True)
        raise typer.Exit(1)
    said = Path(sys.argv[0])  # this poros, by its path: an older one can be first on PATH
    poros = str(said.absolute()) if said.name == "poros" else "poros"
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    icon = data / "icons" / "hicolor" / "scalable" / "apps" / "poros.svg"
    files = {icon: ICON,
             data / "applications" / "poros.desktop": DESKTOP.format(poros=poros, icon=icon)}
    omarchy_4 = shutil.which("omarchy-shell")  # its bar takes widget plugins; Omarchy 3's is Waybar
    if omarchy_4:
        plugin = Path.home() / ".config" / "omarchy" / "plugins" / PLUGIN
        widget = (FILES / "Poros.qml").read_text().replace(
            ON_PATH, f"property string poros: {json.dumps(poros)}")
        # in a folder named for what it holds: the running shell keeps a file it has loaded, and a
        # folder's listing, until it restarts, so changed files go in a new folder it loads at once
        held = hashlib.sha256(widget.encode() + b"".join(
            p.read_bytes() for p in sorted(FILES.rglob("*")) if p.is_file())).hexdigest()[:8]
        folder = f"{__version__}-{held}"
        shutil.rmtree(plugin, ignore_errors=True)
        shutil.copytree(FILES, plugin / folder)
        manifest = {**MANIFEST, "entryPoints": {"barWidget": f"{folder}/Poros.qml"}}
        files[plugin / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
        files[plugin / folder / "Poros.qml"] = widget
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        typer.echo(f"Wrote {path}")
    if omarchy_4:
        section = MANIFEST["barWidget"]["defaultSection"]
        typer.echo("Enable the bar widget:\n  omarchy-shell shell rescanPlugins && "
                   f"omarchy plugin enable {PLUGIN} --section {section}")
        return
    module = {"exec": f"{shlex.quote(poros)} omarchy bar", "return-type": "json",
              "interval": 10, "on-click": f"omarchy-launch-tui {shlex.quote(poros)} runs"}
    typer.echo("Add this module to ~/.config/waybar/config.jsonc:\n"
               f'  "custom/poros": {json.dumps(module)},\n'
               'Then add "custom/poros" to "modules-right" and run omarchy-restart-waybar.')
