"""Score matching human, base and adapted speech against the held-out transcripts and enrollment."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path


def matched_recordings(recordings, run):
    def read_manifest(name):
        return [
            json.loads(line)
            for line in (recordings / f"{name}.jsonl").read_text().splitlines()
            if line.strip()
        ]

    references = read_manifest("reference")
    if len(references) != 1:
        raise ValueError("Expected exactly one enrollment recording")
    reference = (recordings / references[0]["audio"]).resolve(strict=True)
    heldout = read_manifest("heldout")
    ids = {row["id"] for row in heldout}
    if not heldout or len(ids) != len(heldout):
        raise ValueError("Expected unique, nonempty held-out IDs")

    rendered = {}
    for arm in ("base", "adapted"):
        samples = json.loads((run / f"{arm}-samples.json").read_text())
        by_id = {row["id"]: row for row in samples}
        if len(by_id) != len(samples) or set(by_id) != ids:
            raise ValueError(f"{arm} render IDs differ from the held-out manifest")
        rendered[arm] = by_id

    items, pairs = [], []
    for row in heldout:
        ident = row["id"]
        files = {"human": (recordings / row["audio"]).resolve(strict=True)}
        for arm, lookup in rendered.items():
            sample = lookup[ident]
            if sample["text"] != row["text"]:
                raise ValueError(f"{arm} transcript differs for {ident}")
            files[arm] = (run / sample["wav"]).resolve(strict=True)
        if len(set(files.values())) != 3:
            raise ValueError(f"Expected distinct recordings for {ident}")
        pairs.append({"id": ident, **{k: str(v) for k, v in files.items()}})
        for arm, file in files.items():
            items.append({"id": ident, "arm": arm, "text": row["text"], "file": str(file)})
    return reference, items, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recordings", type=Path, help="Directory with heldout.jsonl and reference.jsonl"
    )
    parser.add_argument("run", type=Path, help="Completed speech run with both render receipts")
    parser.add_argument("--output", type=Path, help="Defaults to RUN/quality.json")
    parser.add_argument("--local-asr", type=Path)
    parser.add_argument("--local-speaker", type=Path)
    parser.add_argument(
        "--delivery", action="store_true", help="Also score timing and pitch with Praat"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    reference, items, pairs = matched_recordings(args.recordings, args.run)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "media"))
    if args.delivery:
        from score_delivery import compare
    import torch
    from score_speech import score

    torch.set_num_threads(args.threads)
    result = score(items, reference, args.local_asr, args.local_speaker)
    output = (args.output or args.run / "quality.json").resolve()
    result["reference"] = os.path.relpath(reference, output.parent)
    for row in result["rows"]:
        row["file"] = os.path.relpath(row["file"], output.parent)
    if args.delivery:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "pairs.jsonl"
            manifest.write_text("".join(json.dumps(pair) + "\n" for pair in pairs))
            result["delivery"] = compare(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        temporary = Path(tmp) / "quality.json"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(output)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
