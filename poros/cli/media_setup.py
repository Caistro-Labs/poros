"""The packages the media commands need beyond Poros itself, installed once before a run.

They are the ``media`` extra (pyproject.toml). A ``poros media`` command that trains, renders or
scores asks once, then installs what is missing into the environment Poros runs in, the way Poros
was installed (``poros.cli.commands.update.install_command``), before anything starts. A training
run's model download, with its size, is in the same question. An agent gets the question as
``poros.needs_input.v1`` with the command to run with ``--yes``. VoxCPM2's own environment is
``poros.media_env``. Torch-free.
"""

from __future__ import annotations

import importlib
import shlex
import sys
from pathlib import Path

# Measured on a fresh Python 3.12 venv with torch in place (Linux, Dec 17): 128 MB of wheels,
# 0.5 GB once installed (imageio-ffmpeg's FFmpeg and SciPy are most of it).
SIZE = "about 130 MB to download, 0.5 GB installed"


def _pyproject() -> list[str]:
    """The extra in a source checkout's pyproject.toml, which an older installed copy's metadata
    would not match."""
    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        import tomllib

        project = tomllib.loads(path.read_text())["project"]
    except (OSError, KeyError, ValueError, ImportError):
        return []
    if project.get("name") != "poros-train":
        return []
    return list(project.get("optional-dependencies", {}).get("media", []))


def requirements() -> list[str]:
    """The media extra, each requirement without its marker."""
    from importlib.metadata import PackageNotFoundError, requires

    from packaging.requirements import Requirement

    said = _pyproject()
    if not said:
        try:
            listed = requires("poros-train") or []
        except PackageNotFoundError:
            listed = []
        for line in listed:
            req = Requirement(line)
            if req.marker and req.marker.evaluate({"extra": "media"}) and not req.marker.evaluate(
                    {"extra": ""}):
                req.marker = None
                said.append(str(req))
    return said


def _satisfied(line: str) -> bool:
    from importlib.metadata import PackageNotFoundError, requires, version

    from packaging.requirements import Requirement

    req = Requirement(line)
    try:
        have = version(req.name)
    except PackageNotFoundError:
        return False
    if req.specifier and not req.specifier.contains(have, prereleases=True):
        return False
    for extra in req.extras:  # imageio[ffmpeg]: the packages the extra adds
        for dep in requires(req.name) or []:
            sub = Requirement(dep)
            if sub.marker and sub.marker.evaluate({"extra": extra}) and not sub.marker.evaluate(
                    {"extra": ""}):
                sub.marker = None
                if not _satisfied(str(sub)):
                    return False
    return True


def missing() -> list[str]:
    """The media requirements this environment does not meet, in the extra's order."""
    return [line for line in requirements() if not _satisfied(line)]


def _held() -> tuple[list[str], str | None]:
    """The installed torch, held, and the PyTorch index of its build when it has one of its own
    (2.14.1+cpu, +cu126): torchaudio and torchao come in the same build, and never move torch."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        release, _, build = version("torch").partition("+")
    except PackageNotFoundError:
        return [], None
    return [f"torch=={release}"], f"https://download.pytorch.org/whl/{build}" if build else None


def install_argv(packages: list[str] | None = None) -> list[str]:
    """The command that installs ``packages`` (the missing ones) beside Poros."""
    from poros.cli.commands.update import install_command

    need = missing() if packages is None else packages
    held, index = _held()
    return install_command([*need, *held], index) if need else []


def _loads() -> str:
    """What the installed packages fail to load with, in a new process; empty when they load."""
    import subprocess

    done = subprocess.run([sys.executable, "-P", "-c", "import torchaudio, diffusers, soundfile"],
                          capture_output=True, text=True)
    lines = (done.stderr or "").strip().splitlines()
    return (lines[-1] if lines else f"exit {done.returncode}") if done.returncode else ""


def again(flag: str = "--yes") -> str:
    """This command, as typed, with ``flag``: before a ``--`` that hands the rest to a stage."""
    from poros.cli import contract
    from poros.core.env import under_agent

    said = [a for a in contract._argv or [] if a != "--json"]
    if "--" in said:
        cut = said.index("--")
        said = [*said[:cut], flag, *said[cut:]]
    else:
        said.append(flag)
    return shlex.join(["poros", *(["agents"] if under_agent() else []), *said])


def _weights(model_id: str, size: int) -> str:
    """The download, as ``download_question`` says it: how big, where to, the disk free there."""
    import shutil

    from poros.cli.verbs.shared import hf_cache_shown
    from poros.metal.store import nearest_existing
    from poros.preflight.disk import disk_text

    hub = hf_cache_shown()
    free = shutil.disk_usage(nearest_existing(Path(hub).expanduser())).free / 1e9
    if size > free * 1e9:  # no yes makes it fit: refused before the question, as train does
        from poros.cli import contract

        contract.refuse("E_DISK", "Disk full", f"{model_id} is a {disk_text(size / 1e9)} "
                        f"download and {disk_text(free)} is free at the Hugging Face cache "
                        f"({hub})", context=["free space there, or point HF_HOME at a larger "
                                             "disk"])
    return (f"{model_id.split('/')[-1]}'s weights ({disk_text(size / 1e9)} to download from "
            f"Hugging Face into {hub}, {disk_text(free)} free)")


def ensure(yes: bool, what: str = "This command", *, voxcpm: bool = False,
           download: tuple[str, dict] | None = None) -> None:
    """Installs the missing media packages, and with ``voxcpm`` makes VoxCPM2's environment, after
    one yes, before anything runs; nothing when all is there. ``download``: the model id and
    training settings of a run whose weights are not on disk yet, asked in the same question,
    with their size (``poros.media.download_bytes``)."""
    from poros import media_env
    from poros.cli import contract
    from poros.core.env import under_agent

    need = missing()
    vox = voxcpm and media_env.chosen() is None
    size = 0
    if download and not yes:
        from poros import media as sdk

        size = sdk.download_bytes(download[0], **download[1])
    if not need and not vox and not size:
        return
    from packaging.requirements import Requirement

    argv = install_argv(need)
    names = ", ".join(Requirement(line).name for line in need)
    parts = [f"{len(need)} packages ({SIZE}): {names}, with {shlex.join(argv)}"] if need else []
    if vox:
        parts.append(f"VoxCPM2's own environment ({media_env.SIZE}) in {media_env.root()}")
    if size:
        parts.append(_weights(download[0], size))
    prompt = f"{what} needs {' and '.join(parts)}"
    does = " and ".join([*(["installs them into this Python"] if need or vox else []),
                         *(["downloads the weights"] if size else [])])
    if not yes:
        if under_agent():
            from poros.cli import questions

            questions.needs_input("media", [questions.confirmation(
                "install" if need or vox else "download", prompt + ".", "--yes", "Yes",
                command=again())])
        if contract.json_mode() or not (sys.stdin.isatty() and sys.stdout.isatty()):
            contract.refuse("E_CONFIRM_REQUIRED", "Needs a yes",
                            f"{prompt}. Run it again with --yes to go ahead.", fix=again())
        from poros.cli.ui import components as c
        from poros.cli.ui import term

        term.get().print([c.event("First use", prompt)])
        contract.confirm(f"Poros {does} now.", False)
    if need:
        from poros.cli.commands.update import stream

        code = stream(argv, "Installing")
        importlib.invalidate_caches()
        broken = "" if code or missing() else _loads()
        if code or missing() or broken:
            contract.refuse("E_DEPS", "Install failed",
                            f"{shlex.join(argv)} exited with {code}" if code else
                            f"still missing: {', '.join(missing())}" if not broken else
                            f"installed, but they do not load: {broken}", fix=shlex.join(argv),
                            note="run it yourself to see why", docs="docs/media.md#install")
    if vox:
        media_env.create()
