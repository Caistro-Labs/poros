"""Timing calibration of the audiovisual scorer using manufactured events, independent of LTX."""

import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
SCORER = Path(__file__).resolve().parents[2] / "scripts" / "media" / "ltx_av_sync.py"
pytestmark = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                reason="AV evaluator uses ffmpeg and ffprobe")


def fixture_clip(tmp_path, clicks, *, audio_delay=0, include_audio=True, compressed=False):
    rate = 16000
    samples = np.zeros((rate, 2), dtype="<i2")
    for t in clicks:
        samples[round(t * rate)] = [26000, -26000]
    wav = tmp_path / "click.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(samples.tobytes())
    clip = tmp_path / ("fixture.mp4" if compressed else "fixture.mkv")
    # The square first appears on frame 10 at 0.400 seconds. No generative model is involved.
    source = "color=c=black:s=64x64:r=25:d=1,drawbox=x=24:y=24:w=16:h=16:color=white:t=fill"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", source + ":enable='gte(n,10)'"]
    if include_audio:
        command += ["-itsoffset", str(audio_delay), "-i", str(wav),
                    "-c:a", "aac" if compressed else "pcm_s16le"]
    subprocess.run([*command, "-threads", "1", "-c:v", "mpeg4", str(clip)], check=True)
    return clip


def evaluate(path, extra=()):
    run = subprocess.run([sys.executable, str(SCORER), str(path), "--contact-frame", "10",
                          "--max-offset-ms", "40", *extra], capture_output=True, text=True)
    assert run.returncode in (0, 1), run.stderr
    result = json.loads(run.stdout)
    assert result["passed"] == (run.returncode == 0)
    return result


@pytest.mark.parametrize("audio_time,delay,expected", [(0.4, 0, 0), (0.28, 0, -120),
                                                       (0.4, 0.12, 120)])
def test_uses_frame_and_audio_presentation_times(tmp_path, audio_time, delay, expected):
    result = evaluate(fixture_clip(tmp_path, [audio_time], audio_delay=delay))
    assert result["offset_ms"] == pytest.approx(expected, abs=1)
    assert result["passed"] == (expected == 0)


def test_compressed_mux_uses_decoded_audio_times(tmp_path):
    result = evaluate(fixture_clip(tmp_path, [0.4], compressed=True))
    assert result["passed"] and abs(result["offset_ms"]) <= 3


@pytest.mark.parametrize("clicks,audio,reason", [
    ([], False, "expected_one_audio_stream"),
    ([], True, "no_finite_audible_signal"),
    ([0.2, 0.4], True, "ambiguous_audio_transients"),
])
def test_absent_or_ambiguous_signal_cannot_pass(tmp_path, clicks, audio, reason):
    clip = fixture_clip(tmp_path, clicks, include_audio=audio)
    result = evaluate(clip)
    assert not result["passed"] and result["reason"] == reason
    if len(clicks) == 2:
        manual = evaluate(clip, ["--click-sample", "6400"])
        assert manual["passed"] and manual["method"] == "annotated_audio_sample"


def test_manual_annotation_on_silence_cannot_hide_a_late_click(tmp_path):
    clip = fixture_clip(tmp_path, [0.7])
    result = evaluate(clip, ["--click-sample", "6400"])
    assert not result["passed"] and result["reason"] == "no_attack_at_annotated_sample"
