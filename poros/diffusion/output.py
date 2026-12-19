"""Publish completed media runs under a process-released, per-output lock."""

import hashlib
import os
import shutil
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

from filelock import FileLock, Timeout


class StageOutputExists(FileExistsError):
    """The destination has a published run or an active writer."""


@contextmanager
def _private_workspace(target):
    # Names are bounded and keep sibling runs separate even when their names share a prefix.
    name = os.fsencode(target.name)
    key = hashlib.sha256(name).hexdigest()
    work = target.parent / f".poros-media-stage-{key}"
    marker = work / ".poros-media-owner-v1"
    if os.path.lexists(work):
        # Never follow a link or clear an unowned directory. A collision can still train
        # in a fresh temporary directory. The canonical lock also covers this fallback.
        owned = False
        if work.is_dir() and not work.is_symlink() and marker.is_file() and not marker.is_symlink():
            with marker.open("rb") as stream:
                owned = stream.read(len(name) + 1) == name
        if owned:
            shutil.rmtree(work)
        else:
            with tempfile.TemporaryDirectory(dir=target.parent, prefix=".poros-media-") as other:
                yield Path(other)
            return
    work.mkdir(mode=0o700)
    try:
        marker.write_bytes(name)
        yield work
    finally:
        shutil.rmtree(work)


@contextmanager
def stage_directory(target):
    """Publish a successful stage atomically. A retry reclaims this run's abandoned workspace."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(target.parent / f".{target.name}.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise StageOutputExists(f"Another process is writing {target}") from exc
    try:
        if os.path.lexists(target):
            raise StageOutputExists(f"Stage output already exists: {target}. Use a fresh run path.")
        with _private_workspace(target) as work:
            stage = work / "output"
            stage.mkdir()
            yield stage
            if os.path.lexists(target):
                raise StageOutputExists(
                    f"Stage output already exists: {target}. Use a fresh run path."
                )
            stage.rename(target)
            # Published: a later holder of this lock refuses on the target, so its file can go.
            with suppress(OSError):
                os.unlink(lock.lock_file)
    finally:
        lock.release()
