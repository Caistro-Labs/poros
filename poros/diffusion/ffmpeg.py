"""The FFmpeg Poros runs: the one on PATH, else the one the media packages install (imageio-ffmpeg),
so video works on a machine with no system FFmpeg."""

from __future__ import annotations

import shutil

from poros.core.errors import PorosConfigError


def ffmpeg() -> str:
    """The FFmpeg on PATH, else imageio-ffmpeg's own build. Refused when there is neither."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:  # RuntimeError: its build is missing
        raise PorosConfigError(
            "Video needs FFmpeg. Install FFmpeg, or the media packages (imageio-ffmpeg)."
        ) from exc
