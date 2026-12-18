"""Video on a machine with no system FFmpeg: the media packages' own build (imageio-ffmpeg) runs."""

import shutil

import pytest

pytest.importorskip("imageio_ffmpeg")
torch = pytest.importorskip("torch")

from poros.core.errors import PorosConfigError  # noqa: E402


@pytest.fixture
def no_system_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))  # no ffmpeg or ffprobe on it
    monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)
    assert shutil.which("ffmpeg") is None and shutil.which("ffprobe") is None


def _clip(path, frames=9, fps=8):
    from PIL import Image

    from poros.diffusion.video import encode_mp4

    shades = [Image.new("RGB", (32, 32), (28 * i, 255 - 28 * i, 90)) for i in range(frames)]
    path.write_bytes(encode_mp4(shades, fps))
    return path


def test_video_decodes_and_encodes_without_a_system_ffmpeg(tmp_path, no_system_ffmpeg):
    from poros.diffusion.video import frames

    pixels = frames(_clip(tmp_path / "clip.mp4"), 16, 9, 8)
    assert pixels.shape == (9, 3, 16, 16)
    assert pixels[0].mean() != pixels[-1].mean()  # the frames, in order, not one repeated


def test_without_any_ffmpeg_the_refusal_names_the_fix(tmp_path, no_system_ffmpeg, monkeypatch):
    import imageio_ffmpeg

    from poros.diffusion.ffmpeg import ffmpeg

    def missing():
        raise RuntimeError("No ffmpeg exe could be found")

    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", missing)
    with pytest.raises(PorosConfigError, match="Install FFmpeg"):
        ffmpeg()


def test_ltx2_reads_stream_starts_without_ffprobe(tmp_path, no_system_ffmpeg):
    """The paired-clip check reads each stream's start from FFmpeg alone, as ffprobe gives it."""
    import subprocess

    from poros.core.errors import PorosDataError
    from poros.diffusion import direct_ltx as ltx
    from poros.diffusion.ffmpeg import ffmpeg

    def av(path, offset):
        subprocess.run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=32x32:rate=24",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "1",
                        "-c:v", "libx264", "-c:a", "aac", str(path)],
                       check=True)
        if offset:
            moved = path.with_name("moved.mp4")
            subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-itsoffset", str(offset),
                            "-i", str(path), "-map", "0:v", "-map", "1:a", "-c", "copy",
                            str(moved)], check=True)
            return moved
        return path

    cfg = ltx.Settings(frames=9, fps=24, width=32, height=32)
    streams = ltx._streams(av(tmp_path / "a.mp4", 0))
    starts = {s["codec_type"]: float(s["start_time"]) for s in streams}
    assert starts == {"video": 0.0, "audio": 0.0}
    ltx._check_streams(tmp_path / "a.mp4", cfg, paired=True)
    with pytest.raises(PorosDataError, match="Align the first audio and video"):
        ltx._check_streams(av(tmp_path / "b.mp4", 0.25), cfg, paired=True)
