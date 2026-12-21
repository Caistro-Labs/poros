"""Compare the duration of slow and fast readings on matched scripts and seeds."""

import argparse
import json
import os
import tempfile
import wave
from pathlib import Path


def compare(run):
    report = {}
    controls = {}
    for arm in ("base", "adapted"):
        pairs = {}
        for row in json.loads((run / f"{arm}-samples.json").read_text()):
            ident, separator, speed = row["id"].rpartition("-")
            if not (ident and separator and speed in ("slow", "fast")):
                raise ValueError(f"Expected an id ending in -slow or -fast: {row['id']}")
            control = (row["seed"], row["text"])
            if control != controls.setdefault(ident, control):
                raise ValueError(f"Text or seed differs for {ident}")
            pair = pairs.setdefault(ident, {"text": row["text"], "seed": row["seed"]})
            if speed in pair or not row["instruction"].strip():
                raise ValueError(f"Duplicate or undirected reading: {arm} {row['id']}")
            with wave.open(str(run / row["wav"]), "rb") as audio:
                if audio.getnframes() == 0:
                    raise ValueError(f"Empty recording: {row['wav']}")
                pair[speed] = audio.getnframes() / audio.getframerate()
        if not pairs or any(not {"slow", "fast"} <= pair.keys() for pair in pairs.values()):
            raise ValueError(f"{arm} needs both directions for each script")
        for pair in pairs.values():
            pair["slow_minus_fast_seconds"] = round(pair["slow"] - pair["fast"], 6)
        report[arm] = {
            "lines": pairs,
            "correct": sum(p["slow"] > p["fast"] for p in pairs.values()),
            "total": len(pairs),
        }
    if report["base"]["lines"].keys() != report["adapted"]["lines"].keys():
        raise ValueError("Base and adapted scripts differ")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory with render receipts and PCM WAVs")
    parser.add_argument("--output", type=Path, help="Defaults to RUN/direction-scores.json")
    args = parser.parse_args()
    result = compare(args.run)
    destination = args.output or (args.run / "direction-scores.json")
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            json.dump(result, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
            tmp.close()
            os.replace(temp_path, destination)
        finally:
            temp_path.unlink(missing_ok=True)
    print(json.dumps({arm: stats["correct"] for arm, stats in result.items()}))


if __name__ == "__main__":
    main()
