"""Verify media, recording separation and SHA-256 metadata, then optionally pack a portable ZIP."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

from download import CLIP_FRAMES, SPLITS, start, stills


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    from PIL import Image

    seen = set()
    for split, scenes in SPLITS.items():
        require(not seen.intersection(scenes), f"Overlapping recordings in {split}")
        seen.update(scenes)
        images = read(root / f"image-{split}-metadata.jsonl")
        samples = read(root / f"image-{split}.jsonl")
        require([x["image"] for x in samples] == [x["image"] for x in images], "Image manifest")
        expected = {(s, f) for s in scenes for f in stills(s)}
        actual = {(int(r["scene"]), r["source_frame"]) for r in images}
        require(expected == actual and len(images) == len(actual), f"Unexpected {split} stills")
        for row in images + (read(root / f"negative-{split}.jsonl") if split != "train" else []):
            for field, mode in (("image", "RGB"), ("mask", "L")):
                with Image.open(root / row[field]) as media:
                    media.load()
                    require(media.size == (256, 256) and media.mode == mode, row[field])
            require(len(row["source_rgb_sha256"]) == 64, f"Missing source hash for {row['id']}")
        clips = read(root / f"video-{split}-metadata.jsonl")
        samples = read(root / f"video-{split}.jsonl")
        require([x["video"] for x in samples] == [x["video"] for x in clips], "Video manifest")
        require([int(r["scene"]) for r in clips] == list(scenes), f"Unexpected {split} clips")
        for clip in clips:
            first = start(int(clip["scene"]))
            expected_frames = list(range(first, first + CLIP_FRAMES))
            require(clip["source_frames"] == expected_frames, f"Source order: {clip['id']}")
            hashes = clip["source_rgb_sha256"]
            require(len(hashes) == CLIP_FRAMES and all(len(h) == 64 for h in hashes), clip["id"])
            info = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_read_frames,r_frame_rate",
                    "-of",
                    "json",
                    str(root / clip["video"]),
                ]
            )
            stream = json.loads(info)["streams"][0]
            require(
                (
                    stream["width"],
                    stream["height"],
                    stream["r_frame_rate"],
                    int(stream["nb_read_frames"]),
                )
                == (640, 480, "30/1", CLIP_FRAMES),
                clip["video"],
            )
    return True


def pack(root, output):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_relative_to(root.resolve()):
        raise ValueError("Write the archive outside the fixture folder.")
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with zipfile.ZipFile(tmp, "w") as archive:
            for item in sorted(root.rglob("*")):
                if not item.is_file() or "__pycache__" in item.parts:
                    continue
                name = (Path("sku") / item.relative_to(root)).as_posix()
                info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                archive.writestr(
                    info, item.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=4
                )
        with zipfile.ZipFile(tmp) as archive:
            require(archive.testzip() is None, "ZIP CRC verification failed")
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "file": output.name,
                "bytes": output.stat().st_size,
                "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    verify(args.fixture)
    if args.archive:
        pack(args.fixture, args.archive)
