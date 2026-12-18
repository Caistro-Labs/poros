"""Stage immutable, unquantized portions of Ming's release for sequential CPU qualification."""

import argparse
import json
import shutil
import struct
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from stage import MODELS


def range_into(url, start, end, stream):
    # Distinct URL per range avoids intermediary caches that ignore Range.
    req = Request(f"{url}?voice_lab_bytes={start}-{end}", headers={"Range": f"bytes={start}-{end}"})
    with urlopen(req, timeout=120) as response:
        if (
            response.status != 206
            or response.headers["Content-Range"].split("/")[0] != f"bytes {start}-{end}"
        ):
            raise ValueError("The model host did not honor the requested byte range")
        before = stream.tell()
        shutil.copyfileobj(response, stream, length=1024 * 1024)
        if stream.tell() - before != end - start + 1:
            raise IOError("Incomplete model byte range")


def stage(part, destination):
    _, _, repo, revision = MODELS["ming"]
    url = f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors"
    with tempfile.TemporaryFile() as header:
        range_into(url, 0, 7, header)
        header.seek(0)
        size = struct.unpack("<Q", header.read(8))[0]
        if size > 10_000_000:
            raise ValueError("Unexpected safetensors header length")
        header.seek(0)
        range_into(url, 8, size + 7, header)
        header.seek(0)
        tensors = json.loads(header.read(size))
    prefixes = {
        "encoder": ("audio.encoder.",),
        "decoder": ("audio.decoder.",),
        "generator": ("model.", "linear_proj_audio.", "flowloss.", "spk_head.", "stop_head."),
    }
    if part == "embedding":
        prefixes[part] = ("model.model.embed_tokens.weight",)
    elif part == "generator-no-embedding":
        prefixes[part] = prefixes["generator"]
        del tensors["model.model.embed_tokens.weight"]
    entries = sorted(
        (v["data_offsets"], k, v) for k, v in tensors.items() if k.startswith(prefixes[part])
    )
    result, spans, local = {}, [], 0
    for (lo, hi), name, value in entries:
        result[name] = {**value, "data_offsets": [local, local + hi - lo]}
        if spans and spans[-1][1] == lo:
            spans[-1] = (spans[-1][0], hi)
        else:
            spans.append((lo, hi))
        local += hi - lo
    if not spans:
        raise ValueError(f"Missing weights for {part}")
    meta = json.dumps(result, separators=(",", ":")).encode()
    meta += b" " * ((-len(meta)) % 8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temp = Path(temporary) / "part.safetensors"
        with temp.open("wb") as out:
            out.write(struct.pack("<Q", len(meta)))
            out.write(meta)
            for begin, end in spans:
                range_into(url, size + 8 + begin, size + 8 + end - 1, out)
        temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "part", choices=("encoder", "generator", "decoder", "embedding", "generator-no-embedding")
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.part, args.output)
