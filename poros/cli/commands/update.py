"""`poros update`, and the daily look at PyPI that says when a newer Poros is out.

At most once a day a command asks PyPI for the newest release on a daemon thread
(``check_in_background``), so no command waits on it, and keeps the answer in
``$POROS_HOME/update.json``. A person's command then ends with one dim line when that release is
newer than this one (``notice``), once a day. Off with POROS_NO_UPDATE_CHECK=1, in CI, with
HF_HUB_OFFLINE=1 and in the simulated CLI. Stdlib only, torch-free.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import typer

from poros import __version__, runs
from poros.cli import contract
from poros.cli.root import _JSON_OPTION, app
from poros.cli.schemas import UpdateOutput
from poros.cli.ui import components as c
from poros.cli.ui.text import Line, S
from poros.core.env import under_agent

URL = "https://pypi.org/pypi/poros-train/json"
DAY = 24 * 60 * 60


def off() -> bool:
    """The daily check and its line are off: asked to be, in CI, offline, or simulated."""
    from poros.cli.ui import simulate

    return (os.environ.get("POROS_NO_UPDATE_CHECK", "") not in ("", "0") or "CI" in os.environ
            or os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0") or simulate.enabled())


_RELEASE = re.compile(r"\d+(?:\.\d+)*")


def _parts(version: str) -> tuple[int, ...]:
    """1.0.3 as (1, 0, 3), trailing zeros dropped: 1.1 and 1.1.0 are one release."""
    parts = [int(p) for p in version.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def newer(latest: str, installed: str) -> bool:
    """Whether release ``latest`` is newer than ``installed``. A pre-release on PyPI never is; an
    installed one (1.0.4rc1, 1.0.4.dev0) counts as its release (1.0.4)."""
    mine = _RELEASE.match(installed)
    return bool(_RELEASE.fullmatch(latest) and mine) and _parts(latest) > _parts(mine[0])


def latest_release() -> Optional[str]:
    """The newest Poros on PyPI, or None when it can't be read (offline, slow, odd JSON)."""
    import urllib.request

    try:
        with urllib.request.urlopen(URL, timeout=2) as answer:
            version = json.load(answer)["info"]["version"]
    except Exception:
        return None
    return version if isinstance(version, str) else None


def _cache() -> Path:
    return runs.home() / "update.json"


def cached() -> dict:
    try:
        said = json.loads(_cache().read_text())
    except (OSError, ValueError):
        return {}
    return said if isinstance(said, dict) else {}


def _keep(**fields) -> None:
    try:
        runs.write_json(_cache(), {**cached(), **fields})
    except OSError:
        pass


def _today(at: object) -> bool:
    """Whether time ``at`` (seconds) was less than a day ago."""
    return isinstance(at, (int, float)) and 0 <= time.time() - at < DAY


def _check() -> None:
    latest = latest_release()
    _keep(checked_at=time.time(), **({"latest": latest} if latest else {}))


def check_in_background() -> None:
    """Asks PyPI on a daemon thread, unless it was asked in the last day."""
    if not off() and not _today(cached().get("checked_at")):
        _keep(checked_at=time.time())  # first: a command that ends before the answer counts too
        threading.Thread(target=_check, name="poros-update-check", daemon=True).start()


def known() -> dict:
    """``latest`` and ``update_available`` as the last check found them; empty when unknown."""
    latest = cached().get("latest")
    if not isinstance(latest, str):
        return {}
    return {"latest": latest, "update_available": newer(latest, __version__)}


def news() -> Optional[str]:
    """The line saying a newer Poros is out, at most once a day; None when there is none."""
    said = cached()
    latest = said.get("latest")
    if off() or not isinstance(latest, str) or not newer(latest, __version__) or _today(
            said.get("noticed_at")):
        return None
    _keep(noticed_at=time.time())
    return f"Poros {latest} is out (you have {__version__}): {c.command('poros update')}"


def notice() -> None:
    """After a person's command, on stderr: never in JSON, under an agent or into a file."""
    if contract.json_mode() or under_agent() or not (sys.stdout.isatty() and sys.stderr.isatty()):
        return
    said = news()
    if said:
        from poros.cli.ui import term

        term.err([[S(said, "dm")]])


def _installed_by() -> str:
    """How this Poros was installed: "uv tool", "pipx", "pip", or "uv" (a venv uv made, with no
    pip)."""
    home = Path(sys.prefix)
    where = (home.parent.parent.name, home.parent.name, home.name)
    if where == ("uv", "tools", "poros-train"):
        return "uv tool"
    if where == ("pipx", "venvs", "poros-train"):
        return "pipx"
    import importlib.util

    return "uv" if importlib.util.find_spec("pip") is None else "pip"


def upgrade_command() -> list[str]:
    """The upgrade for how this Poros was installed: a uv tool, a pipx venv, this Python's pip,
    else (a venv uv made, with no pip) uv's."""
    by = _installed_by()
    if by == "uv tool":
        return ["uv", "tool", "upgrade", "poros-train"]
    if by == "pipx":
        return ["pipx", "upgrade", "poros-train"]
    if by == "uv":  # a `uv venv` has no pip: uv installs into it
        return ["uv", "pip", "install", "-U", "--python", sys.executable, "poros-train"]
    return [sys.executable, "-P", "-m", "pip", "install", "-U", "poros-train"]


def install_command(packages: list[str], index: Optional[str] = None) -> list[str]:
    """The install of ``packages`` into the environment this Poros runs in, by the tool that
    installed it (``upgrade_command``'s): a uv tool's environment and a uv venv by uv's pip.
    ``index``: an extra package index, looked in first (PyTorch's, for a build of its own)."""
    extra = ["--extra-index-url", index] if index else []
    by = _installed_by()
    if by in ("uv tool", "uv"):  # uv, as pip: each package's newest from either index (uv would
        # take an old certifi from PyTorch's otherwise)
        best = ["--index-strategy", "unsafe-best-match"] if index else []
        return ["uv", "pip", "install", "--python", sys.executable, *extra, *best, *packages]
    if by == "pipx":
        return ["pipx", "runpip", "poros-train", "install", *extra, *packages]
    return [sys.executable, "-P", "-m", "pip", "install", *extra, *packages]


def stream(argv: list[str], title: str) -> int:
    """Runs ``argv``, its output shown line by line as it comes; its exit code."""
    from poros.cli.ui import live, screens, term  # noqa: F401 (loaded before pip replaces them)

    t = term.get()
    t.print([c.event(title, shlex.join(argv))])
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, text=True, errors="replace")
    except OSError:
        return 127
    with proc:
        for line in proc.stdout:
            t.print([c.rail(S(line.rstrip(), "dm"))])
    return proc.returncode


def _upgrade(argv: list[str]) -> int:
    return stream(argv, "Updating")


def run(*, yes: bool, check: bool = False) -> UpdateOutput:
    """`poros update`: PyPI's newest release, and with ``check`` false, the upgrade to it."""
    argv = upgrade_command()
    command = shlex.join(argv)
    latest = latest_release()
    if latest is None:
        contract.refuse("E_NETWORK", "Can't reach PyPI", f"no answer from {URL}",
                        context=["try again when online"])
    _keep(checked_at=time.time(), latest=latest, noticed_at=time.time())
    said = UpdateOutput(from_=__version__, to=latest, command=command)
    if newer(__version__, latest):  # a release PyPI does not have yet: never a downgrade
        said = said.model_copy(update={"command": "", "note": f"Poros {__version__} is newer "
                                       f"than PyPI's latest release, {latest}: nothing to do"})
    if check:
        return said
    if not newer(latest, __version__):
        return said.model_copy(update={"ok": True})
    try:
        busy = next((r for r in runs.all_runs() if r.state in ("running", "queued", "stopping")),
                    None)
    except OSError:
        busy = None
    if busy is not None:
        contract.refuse("E_USAGE", "Busy", f"run {busy.id} is {busy.state}: update when it ends, "
                        "or stop it first", fix=f"poros runs stop {busy.id}",
                        note="stops it after the step it is on")
    if not yes and under_agent():
        from poros.cli import questions

        questions.needs_input("update", [questions.confirmation(
            "update", f"Update Poros {__version__} to {latest}: runs {command}.", "--yes",
            "Update", command="poros agents update --yes")])
    contract.confirm(f"Update Poros {__version__} to {latest}?", yes)
    code = _upgrade(argv)
    if code:
        contract.refuse("E_DEPS", "Update failed", f"{command} exited with {code}", fix=command,
                        note="run it yourself to see why", docs="docs/install.md#updating")
    return said.model_copy(update={"ok": True})


def view(r: UpdateOutput, w: int) -> list[Line]:
    if r.ok is None:  # --check: the upgrade command only where there is one to run
        rows = (("installed", r.from_), ("latest", r.to),
                *((("command", r.command),) if newer(r.to, r.from_) else ()))
        return [c.rail(S(k.ljust(10), "dm"), S(v, "tx")) for k, v in rows]
    if r.note:
        return [c.event("Up to date", r.note)]
    if not newer(r.to, r.from_):
        return [c.event("Up to date", f"Poros {r.from_}", f"the latest release is {r.to}")]
    # in the session the old code stays loaded until it starts again
    again = "quit and start poros again to use the new version" if c.in_session else None
    return [c.event("Updated", f"Poros {r.from_} to {r.to}", again)]


@app.command()
def update(
    check: bool = typer.Option(False, "--check",
                               help="Show the installed and latest versions; change nothing."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Update without asking."),
    json_output: bool = _JSON_OPTION,
) -> None:
    """Update Poros to the latest release, the way it was installed."""
    result = run(yes=yes, check=check)
    if contract.json_mode():
        contract.emit(result)
        return
    from poros.cli.ui import term

    term.get().show(lambda w: view(result, w))
