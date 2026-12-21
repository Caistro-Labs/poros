"""Immutable caches of native visual latents and text embeddings shared between jobs."""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path

from filelock import FileLock

from poros.core.errors import PorosDataError
from poros.diffusion.data import file_digest, file_stamp
from poros.runs import write_json

# Bump when crop, decode, prompt embedding, VAE normalization or conditioning changes.
_SCHEMA = "poros.visual-features.v2"


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def _local_snapshot(root):
    # Include directory membership as well as file identity. Replacing an HF cache symlink,
    # changing a config or rewriting/restoring an mtime on a local weight invalidates the entry.
    # Scanning metadata avoids re-reading several billion parameters on every run.
    parts = [root / "model_index.json"]
    for component in ("vae", "tokenizer", "text_encoder", "transformer", "scheduler"):
        parts.extend(sorted(p for p in (root / component).rglob("*") if p.is_file()))
    return _hash([[str(p.relative_to(root)), file_stamp(p)] for p in parts])


def _verify(entry):
    path = entry / "value.safetensors"
    try:
        record = json.loads((entry / "index.json").read_bytes())
        if record["key"] != entry.name:
            raise ValueError("unexpected feature identity")
        if file_stamp(path) != record["stamp"] and file_digest(path) != record["sha256"]:
            raise ValueError("feature checksum mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PorosDataError(f"Invalid visual feature cache at {entry}: {exc}") from exc
    return path


def _contexts(cfg, family, base, weights, device, dtype):
    import torch

    device_id = (
        [
            device.type,
            torch.cuda.get_device_name(device),
            torch.version.cuda,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ]
        if device.type == "cuda"
        else ["cpu", torch.backends.cpu.get_cpu_capability()]
    )
    common = {
        "schema": _SCHEMA,
        "family": family,
        "base": base,
        "weights": weights,
        "dtype": str(dtype),
        "device": device_id,
        "threads": torch.get_num_threads(),
        "matmul": torch.get_float32_matmul_precision(),
        "versions": {p: version(p) for p in ("torch", "diffusers", "safetensors")},
    }
    pixels = {"shape": [cfg.height, cfg.width], "pillow": version("Pillow")}
    text = {
        "tokens": cfg.text_tokens,
        "transformers": version("transformers"),
        "tokenizers": version("tokenizers"),
    }
    if family == "wan":
        import imageio_ffmpeg

        ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
        pixels.update(
            frames=cfg.video_frames,
            fps=cfg.video_fps,
            imageio=version("imageio"),
            imageio_ffmpeg=version("imageio-ffmpeg"),
            decoder=[str(ffmpeg), file_stamp(ffmpeg)]
            if ffmpeg.is_file()
            else [str(ffmpeg), imageio_ffmpeg.get_ffmpeg_version()],
        )
        text["ftfy"] = version("ftfy")
    return {"latent": _hash([common, pixels]), "text": _hash([common, text])}


@contextmanager
def _pending_entry(entry):
    # The caller holds this entry's lock. A killed writer may have left a large
    # partial tensor, so reclaim only the staging path for this exact key.
    stage = entry.with_name(f".{entry.name}.partial")
    if stage.is_symlink():
        stage.unlink()
    elif stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    try:
        yield stage
        stage.rename(entry)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def _fill(kind, cfg, rows, scratch, writer, context, identities, check_inputs):
    # A run holds just one entry lock at a time. Unrelated jobs can make progress,
    # and an encoder is loaded only if this process actually has work for it.
    produced = 0
    seen = {}
    is_latent = kind == "latent"
    parent = (
        cfg.feature_cache.expanduser().resolve() / _SCHEMA / kind if cfg.feature_cache else None
    )
    with ExitStack() as stack:
        encode = None
        for i, (asset, caption) in enumerate(rows):
            value = asset if is_latent else caption
            output = scratch / (f"{i}.safetensors" if is_latent else f"text-{i}.safetensors")
            identity = identities[i][0 if is_latent else 1] if parent else value
            if identity in seen:
                output.symlink_to(seen[identity])
                continue
            if parent is None:
                if encode is None:
                    encode = stack.enter_context(writer(kind))
                encode(value, output)
                seen[identity] = output.resolve()
                produced += 1
                continue

            key = _hash([context, identity])
            shard = parent / key[:2]
            shard.mkdir(parents=True, exist_ok=True)
            entry = shard / key
            with FileLock(shard / (key + ".lock")):
                if entry.exists():
                    cached = _verify(entry)
                else:
                    if encode is None:
                        encode = stack.enter_context(writer(kind))
                    with _pending_entry(entry) as stage:
                        part = stage / "value.safetensors"
                        encode(value, part)
                        check_inputs(asset if is_latent else None)
                        write_json(
                            stage / "index.json",
                            {"key": key, "sha256": file_digest(part), "stamp": file_stamp(part)},
                        )
                    cached = entry / "value.safetensors"
                    produced += 1
                output.symlink_to(cached)
                seen[identity] = cached
    return produced


def features(
    cfg, family, root, base, revision, rows, count, scratch, device, dtype, writer, input_state
):
    """Build a private ordered row view over immutable, individually reusable features."""
    contexts = {"latent": None, "text": None}
    weights, key, stamps, identities = None, None, {}, []
    if cfg.feature_cache is not None:
        stamps, identities = input_state
        weights = _local_snapshot(root) if cfg.local_model else revision
        contexts = _contexts(cfg, family, base, weights, device, dtype)
        key = _hash([contexts, count, identities])

    def check_inputs(asset):
        if asset is not None and file_stamp(asset) != stamps[asset]:
            raise PorosDataError(f"Input media changed during feature preparation: {asset}")
        if cfg.local_model and _local_snapshot(root) != weights:
            raise PorosDataError("Local checkpoint changed during feature preparation")

    encodes = {
        kind: _fill(kind, cfg, rows, scratch, writer, context, identities, check_inputs)
        for kind, context in contexts.items()
    }
    if cfg.feature_cache is not None:
        check_inputs(None)
        if any(file_stamp(path) != stamp for path, stamp in stamps.items()):
            raise PorosDataError("Input media changed during feature preparation")
    return key, encodes
