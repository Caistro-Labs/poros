"""Fetch immutable upstream code, model weights and real LJSpeech evaluation clips."""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "ming": (
        "inclusionAI/Ming-3.0-tts",
        "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1",
        "inclusionAI/Ming-3.0-tts-0.5B",
        "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9",
    ),
    "voxcpm2": (
        "OpenBMB/VoxCPM",
        "300e4260b509066151d623dc9c0aa922cf82232b",
        "openbmb/VoxCPM2",
        "7936080b41163874f38610f46f438e2c0757f9fd",
    ),
}
CORPUS = "https://huggingface.co/datasets/flexthink/ljspeech/resolve/7367bcc33648be329bbef057cc97d0b83cadee11"
CLIPS = {
    "train": ["LJ039-0170", "LJ009-0207", "LJ021-0105", "LJ045-0172"],
    "reference": ["LJ008-0100"],
    "heldout": ["LJ040-0098", "LJ015-0016"],
}


def download(url, path, *, size=None, sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and size is not None and path.stat().st_size == size and sha:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == sha:
                return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as buffer:
        temporary = Path(buffer.name)
        try:
            with urlopen(url, timeout=90) as response:
                shutil.copyfileobj(response, buffer, length=1024 * 1024)
            buffer.flush()
            if size is not None and temporary.stat().st_size != size:
                raise ValueError(f"Unexpected length for {url}")
            if sha:
                with temporary.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                        raise ValueError(f"Checksum mismatch for {url}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def stage_data(root):
    data = root / "recordings"
    data.mkdir(parents=True, exist_ok=True)
    with urlopen(f"{CORPUS}/metadata.csv", timeout=60) as response:
        metadata = {
            r[0]: r[2]
            for r in csv.reader(io.StringIO(response.read().decode()), delimiter="|")
            if len(r) == 3
        }
    for split, names in CLIPS.items():
        rows = []
        for name in names:
            wav = data / f"{name}.wav"
            download(f"{CORPUS}/wavs/{name}.wav", wav)
            rows.append({"audio": str(wav.resolve()), "text": metadata[name], "id": name})
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def stage_manifests(root, corpus):
    """Resolve user-owned recordings without copying their audio or changing input files."""
    output = root / "recordings"
    output.mkdir(exist_ok=True)
    found_ids, audio_splits, text_splits = set(), {}, {}
    prepared = {}
    for split in CLIPS:
        manifest = corpus / f"{split}.jsonl"
        records = []
        for lineno, line in enumerate(manifest.read_text().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            source = (manifest.parent / row["audio"]).resolve(strict=True)
            ident = str(row.get("id", source.stem))
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", ident) or ident in found_ids:
                raise ValueError(f"{manifest}:{lineno}: expected a unique filename-safe id")
            found_ids.add(ident)
            transcript = row["text"].strip()
            if not transcript:
                raise ValueError(f"{manifest}:{lineno}: empty transcript")
            with source.open("rb") as f:
                checksum = hashlib.file_digest(f, "sha256").hexdigest()
            normalized = " ".join(transcript.casefold().split())
            if (
                audio_splits.setdefault(checksum, split) != split
                or text_splits.setdefault(normalized, split) != split
            ):
                raise ValueError(f"{manifest}:{lineno}: audio or transcript occurs across splits")
            records.append({"id": ident, "audio": str(source), "text": transcript})
        if not records or split == "reference" and len(records) != 1:
            raise ValueError(f"Expected recordings in {manifest} and exactly one reference")
        prepared[split] = records
    for split, records in prepared.items():
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        )


def stage_source(root, repo, revision):
    source = root / f"{repo.split('/')[-1]}-{revision}"
    if not source.is_dir():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            archive = Path(tmp) / "source.tar.gz"
            download(f"https://codeload.github.com/{repo}/tar.gz/{revision}", archive)
            with tarfile.open(archive) as bundle:
                bundle.extractall(tmp, filter="data")
            (Path(tmp) / source.name).replace(source)
    return source


def stage_model(root, repo, revision, metadata_only=False):
    base = root / f"{repo.split('/')[-1]}-{revision}"
    with urlopen(
        f"https://huggingface.co/api/models/{repo}/tree/{revision}", timeout=60
    ) as response:
        files = [
            row
            for row in json.load(response)
            if row["type"] == "file"
            and (not metadata_only or Path(row["path"]).suffix not in {".safetensors", ".pth"})
            and Path(row["path"]).suffix
            in {".json", ".txt", ".py", ".pth", ".safetensors", ".onnx"}
        ]

    def fetch(row):
        download(
            f"https://huggingface.co/{repo}/resolve/{revision}/{row['path']}",
            base / row["path"],
            size=row["size"],
            sha=row.get("lfs", {}).get("oid"),
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, files))
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("workdir", type=Path)
    parser.add_argument(
        "--skip-weights", action="store_true", help="Stage code and recordings only."
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="Fetch the tokenizer, model config, and speaker encoder without generator weights.",
    )
    parser.add_argument(
        "--corpus", type=Path, help="Use your own train.jsonl, heldout.jsonl and reference.jsonl."
    )
    args = parser.parse_args()
    root = args.workdir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_repo, source_sha, model_repo, model_sha = MODELS[args.family]
    if args.corpus is None:
        stage_data(root)
    else:
        stage_manifests(root, args.corpus)
    source = stage_source(root, source_repo, source_sha)
    base = (
        None
        if args.skip_weights
        else str(stage_model(root, model_repo, model_sha, args.metadata_only))
    )
    receipt = {
        "source": str(source),
        "base": base,
        "model": model_repo,
        "revision": model_sha,
        "source_revision": source_sha,
    }
    (root / f"{args.family}.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
