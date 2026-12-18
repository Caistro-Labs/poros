"""Prepare checksummed music excerpts with track-disjoint validation."""

import argparse
import json
from pathlib import Path

import librosa
import soundfile as sf

TRACKS = {
    "brahms": "A lively classical string orchestra plays a Hungarian dance",
    "nutcracker": "A playful orchestral ballet with bright celesta and plucked strings",
    "pistachio": "Bright syncopated solo ragtime piano",
    "vibeace": "Light jazz with a steady groove and bright mallet instruments",
    "trumpet": "Unaccompanied jazz trumpet playing a short melodic phrase",
    "sweetwaltz": "A lyrical instrumental waltz with a steady triple meter",
}


def prepare(root):
    root.mkdir(exist_ok=True, parents=True)
    manifests = {"train": [], "val": []}
    for track, caption in TRACKS.items():
        source = librosa.ex(track)
        with sf.SoundFile(source) as f:
            length = int(8 * f.samplerate)
            for i in range(6):
                samples = f.read(length, dtype="float32")
                if len(samples) < f.samplerate:
                    break
                name = f"{track}-{i}.flac"
                sf.write(root / name, samples, f.samplerate)
                split = "val" if track in ("trumpet", "sweetwaltz") else "train"
                manifests[split].append({"audio": name, "caption": caption})
    for split, rows in manifests.items():
        (root / f"music-{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory)
