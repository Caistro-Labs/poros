"""Download fixed research splits of LJ Speech and DAVIS for the media benchmark."""

import argparse
import csv
import io
import json
import os
import random
import subprocess
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SPEECH = "https://huggingface.co/datasets/flexthink/ljspeech/resolve/7367bcc33648be329bbef057cc97d0b83cadee11/"
VIDEO = "https://huggingface.co/datasets/emirkisa/DAVIS-2017-480p-mp4/resolve/872ccd3c5d4d9c98016798e7af0342b33ec6ab4d/"
CAPTIONS = {
    "bike-packing": "a cyclist pedals down a rocky trail",
    "bmx-bumps": "a BMX cyclist rides across a dirt track",
    "blackswan": "a black swan swims across a pond",
    "bear": "a brown bear walking through grass",
    "dog": "a dog runs across grass",
    "horsejump-high": "a rider on a horse jumps an obstacle",
    "camel": "a camel walking in the desert",
    "cows": "a cow walking through a field",
}


def download(pair):
    source, dest = pair
    if dest.exists():
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        subprocess.run(["curl", "-fsSL", "--retry", "3", source, "-o", tmp.name], check=True)
        os.link(tmp.name, dest)


def manifest(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SPEECH + "metadata.csv") as res:
        rows = list(csv.reader(io.StringIO(res.read().decode()), delimiter="|"))
    speech = [r for r in rows if len(r) == 3 and 35 <= len(r[2]) <= 150]
    random.Random(108).shuffle(speech)
    jobs = [(SPEECH + f"wavs/{r[0]}.wav", root / f"{r[0]}.wav") for r in speech[:70]]
    jobs.extend((VIDEO + f"{name}_raw_24fps.mp4", root / f"{name}.mp4") for name in CAPTIONS)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, jobs))
    for name, rows in (
        ("train", speech[:60]),
        ("val", speech[60:66]),
        ("test", speech[66:69]),
        ("reference", speech[69:70]),
    ):
        manifest(
            root / f"{name}.jsonl",
            [{"audio": r[0] + ".wav", "text": r[2], "speaker": "LJ"} for r in rows],
        )
    for split, clips in (("train", list(CAPTIONS)[:6]), ("val", list(CAPTIONS)[6:])):
        manifest(
            root / f"video-{split}.jsonl",
            [{"video": name + ".mp4", "caption": CAPTIONS[name]} for name in clips],
        )
        images = []
        for name in clips:
            for i, t in enumerate((0.3, 1.2, 2.1)):
                dest = root / f"{name}-{i}.png"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-ss",
                        str(t),
                        "-i",
                        str(root / f"{name}.mp4"),
                        "-frames:v",
                        "1",
                        "-threads",
                        "1",
                        str(dest),
                    ],
                    check=True,
                )
                if dest.is_file():
                    images.append({"image": dest.name, "caption": CAPTIONS[name]})
        manifest(root / f"image-{split}.jsonl", images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    main(parser.parse_args().directory)
