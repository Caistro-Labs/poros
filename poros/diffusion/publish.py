"""Publish a finished file at its output path without replacing anything already there."""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def publish(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """Hard-link src to dst; where the filesystem has no hard links (exFAT, FAT, some network
    shares), copy it to a file created exclusively. Either way an existing dst raises
    FileExistsError and is never touched."""
    try:
        os.link(src, dst)
        return
    except FileExistsError:
        raise
    except OSError:
        pass
    with open(src, "rb") as source, open(dst, "xb") as target:
        try:
            shutil.copyfileobj(source, target)
        except BaseException:
            target.close()
            Path(dst).unlink(missing_ok=True)
            raise
