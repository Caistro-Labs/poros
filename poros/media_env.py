"""VoxCPM2's own Python environment, which Poros makes on first use and keeps in its data folder.

VoxCPM2 runs the upstream model, which needs Transformers 4, beside Poros's Transformers 5. Poros
makes a separate environment for it under ``$POROS_HOME/media/voxcpm2`` with the installer it
ships (``install_voxcpm2.sh``). It reuses this environment's PyTorch: measured on Linux (Dec 17),
113 MB of wheels and 0.5 GB on disk.
``POROS_VOXCPM_PYTHON`` names another interpreter instead.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SIZE = "about 110 MB to download, 0.5 GB installed"


def root() -> Path:
    from poros.runs import home

    return home() / "media" / "voxcpm2"


def _python() -> Path:
    return root() / "vox-env" / "bin" / "python"


def ready() -> bool:
    """The environment Poros made is complete."""
    return (root() / "ready.json").is_file() and _python().exists()


def chosen(interpreter=None) -> str | None:
    """The interpreter VoxCPM2 runs in, without making one: a named one, ``POROS_VOXCPM_PYTHON``,
    this Python when it holds VoxCPM2, or the one Poros made. None when there is none yet."""
    named = interpreter or os.environ.get("POROS_VOXCPM_PYTHON")
    if named:
        return str(Path(named).expanduser())
    if importlib.util.find_spec("voxcpm") is not None:
        return sys.executable
    return str(_python()) if ready() else None


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def create(out=None) -> str:
    """Makes the environment (once, under a lock) and returns its interpreter."""
    from filelock import FileLock

    from poros.core.errors import PorosConfigError
    from poros.diffusion.qualification import script_path

    where = root()
    where.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(where.parent / ".voxcpm2.lock")):
        if ready():
            return str(_python())
        shutil.rmtree(where, ignore_errors=True)  # an earlier attempt that did not finish
        where.mkdir()
        script = script_path("media_voice_qualification/install_voxcpm2.sh")
        # The installer runs `python`: this one, whatever else PATH names (a wrapper, not a link,
        # so that a venv's interpreter still finds its venv)
        shim = where / ".parent"
        shim.mkdir()
        (shim / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (shim / "python").chmod(0o755)
        env = {**os.environ, "PATH": os.pathsep.join((str(shim), os.environ.get("PATH", "")))}
        print(f"Making VoxCPM2's environment in {where} ({SIZE}, once)", file=out or sys.stderr,
              flush=True)
        try:
            done = subprocess.run(["bash", str(script), str(where), _device()], env=env,
                                  stdout=out or sys.stderr, stdin=subprocess.DEVNULL)
        except OSError as exc:
            raise PorosConfigError(f"Cannot run the VoxCPM2 installer: {exc}") from exc
        if done.returncode:
            raise PorosConfigError(
                f"Making VoxCPM2's environment in {where} failed with status {done.returncode}. "
                "The output above says why. The next VoxCPM2 command tries again.")
        (where / "ready.json").write_text(json.dumps(
            {"python": str(_python()), "parent": sys.executable, "made": time.time()}))
    return str(_python())


def python(interpreter=None) -> str:
    """The interpreter VoxCPM2 runs in, made first when there is none."""
    return chosen(interpreter) or create()
