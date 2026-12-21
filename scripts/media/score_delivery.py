"""Compare timing and pitch against a recorded reading of the same text.

Input JSONL: {"id":"line1","human":"real.wav","base":"base.wav","adapted":"adapter.wav"}.
Paths are relative to the manifest. Install praat-parselmouth==0.4.7 and NumPy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import parselmouth


def measure(path):
    sound = parselmouth.Sound(str(path)).convert_to_mono()
    hz = sound.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500).selected_array[
        "frequency"
    ]
    voiced = hz[hz > 0]
    if not len(voiced):
        raise ValueError(f"No voiced frames in {path}")
    semitones = 12 * np.log2(voiced / 440)
    lo, median, hi = np.percentile(semitones, [10, 50, 90])
    return {
        "duration_seconds": sound.duration,
        "voiced_fraction": len(voiced) / len(hz),
        "pitch_median_semitones_re_A4": float(median),
        "pitch_range_p90_p10_semitones": float(hi - lo),
    }


def compare(manifest):
    results = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        measured = {
            arm: measure(manifest.parent / record[arm]) for arm in ("human", "base", "adapted")
        }
        error = {
            arm: {key: abs(value - measured["human"][key]) for key, value in measured[arm].items()}
            for arm in ("base", "adapted")
        }
        results.append({"id": record["id"], "measurements": measured, "absolute_error": error})
    if not results:
        raise ValueError("Provide at least one recording with both matched generations")
    return {
        "method": "Praat autocorrelation, 70–500 Hz, 10 ms step, no silence trimming",
        "praat_parselmouth": parselmouth.__version__,
        "rows": results,
        "mean_absolute_error": {
            arm: {
                key: float(np.mean([r["absolute_error"][arm][key] for r in results]))
                for key in results[0]["absolute_error"][arm]
            }
            for arm in ("base", "adapted")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.manifest), indent=2, allow_nan=False) + "\n")
