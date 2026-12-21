"""Score a single visible cap contact and its acoustic click on a clip's presentation timeline.

Annotate the zero-based frame of first contact on the clip being scored. A positive offset
means the sound is late. Automatic detection assumes one isolated, sharp click; busy audio
can instead use an independently annotated zero-based sample in the decoded audio stream.
"""

import argparse
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np


def _run(command):
    result = subprocess.run(command, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip() or "Media decode failed")
    return result.stdout


def _isolated_click(attack, rate):
    peak = int(attack.argmax())
    strength = float(attack[peak])
    if strength < 0.001:
        return None, "no_distinct_click"
    # Reject sustained signals and competing attacks instead of selecting the one nearest contact.
    radius = max(1, round(rate * 0.05))
    competing = max(float(attack[:max(0, peak - radius)].max(initial=0)),
                    float(attack[peak + radius + 1:].max(initial=0)))
    if competing >= strength * 0.5:
        return None, "ambiguous_audio_transients"
    return peak, None


def score(clip, *, contact_frame, max_offset_ms, click_sample=None):
    if not math.isfinite(max_offset_ms) or max_offset_ms < 0:
        raise ValueError("The tolerance must be a finite, non-negative number of milliseconds")
    path = str(Path(clip).resolve())
    probe = json.loads(_run([
        "ffprobe", "-v", "error", "-show_streams", "-show_frames", "-show_entries",
        "stream=index,codec_type,time_base,sample_rate,channels:"
        "frame=stream_index,best_effort_timestamp,nb_samples", "-of", "json", path,
    ]))
    result = {"clip": str(clip), "contact_frame": contact_frame, "max_offset_ms": max_offset_ms,
              "method": "annotated_audio_sample" if click_sample is not None else "isolated_attack",
              "passed": False}
    timeline = {}
    streams = {}
    for kind in ("video", "audio"):
        matches = [s for s in probe.get("streams", []) if s["codec_type"] == kind]
        if len(matches) != 1:
            return {**result, "reason": f"expected_one_{kind}_stream", "stream_count": len(matches)}
        stream = streams[kind] = matches[0]
        frames = [f for f in probe.get("frames", []) if f["stream_index"] == stream["index"]]
        if not frames or any("best_effort_timestamp" not in f for f in frames):
            return {**result, "reason": f"missing_{kind}_timestamps"}
        time_base = Fraction(stream["time_base"])
        timeline[kind] = [(f["best_effort_timestamp"] * time_base, f) for f in frames]

    video = timeline["video"]
    if not 0 <= contact_frame < len(video):
        raise ValueError(f"Contact frame outside the {len(video)} displayed frames")
    video_time = video[contact_frame][0]
    audio = streams["audio"]
    rate, channels = int(audio["sample_rate"]), int(audio["channels"])
    pcm = _run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", f"0:{audio['index']}",
                "-c:a", "pcm_f32le", "-f", "f32le", "-"])
    samples = np.frombuffer(pcm, dtype="<f4").reshape(-1, channels)
    if not len(samples) or not np.isfinite(samples).all() or not np.any(samples):
        return {**result, "reason": "no_finite_audible_signal"}
    packets = timeline["audio"]
    if any(not f.get("nb_samples") for _, f in packets):
        return {**result, "reason": "missing_audio_sample_counts"}
    ends = np.cumsum([f["nb_samples"] for _, f in packets])
    if ends[-1] != len(samples):
        return {**result, "reason": "audio_timestamp_sample_count_mismatch"}
    # Keep channels independent: downmixing can erase an opposite-polarity stereo click.
    attack = np.max(np.abs(np.diff(samples, axis=0, prepend=np.zeros_like(samples[:1]))), axis=1)
    if click_sample is None:
        click_sample, reason = _isolated_click(attack, rate)
        if reason:
            return {**result, "reason": reason}
    elif not 0 <= click_sample < len(samples):
        raise ValueError(f"Click sample outside the {len(samples)} decoded samples")
    else:
        radius = max(1, round(rate * 0.002))
        local = attack[max(0, click_sample - radius): click_sample + radius + 1]
        if local.max() < 0.001:
            return {**result, "reason": "no_attack_at_annotated_sample"}
    packet = int(np.searchsorted(ends, click_sample, side="right"))
    start = int(ends[packet - 1]) if packet else 0
    audio_time = packets[packet][0] + Fraction(click_sample - start, rate)
    offset = float(1000 * (audio_time - video_time))
    return {**result, "click_sample": click_sample, "sample_rate": rate,
            "video_contact_pts_s": float(video_time), "audio_click_pts_s": float(audio_time),
            "offset_ms": offset, "passed": abs(offset) <= max_offset_ms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--contact-frame", required=True, type=int)
    parser.add_argument("--max-offset-ms", required=True, type=float)
    parser.add_argument("--click-sample", type=int, help="Optional independently annotated sample")
    args = parser.parse_args()
    try:
        result = score(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
