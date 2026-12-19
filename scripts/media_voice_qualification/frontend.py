"""Qualify a recording cache against the released VoxCPM2 AudioVAE encoder on CPU."""

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from safetensors.torch import load_file, save_file


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def upstream_module(source):
    spec = importlib.util.spec_from_file_location(
        "voxcpm2_audio_vae", source / "src/voxcpm/modules/audiovae/audio_vae_v2.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def encoder_model(source, base):
    module = upstream_module(source)
    config = module.AudioVAEConfig(
        **json.loads((base / "config.json").read_text())["audio_vae_config"]
    )
    with torch.device("meta"):
        vae = module.AudioVAE(config=config)
    del vae.decoder
    saved = torch.load(base / "audiovae.pth", weights_only=True, map_location="cpu", mmap=True)
    saved = saved.get("state_dict", saved)
    encoder = {key: tensor for key, tensor in saved.items() if key.startswith("encoder.")}
    vae.load_state_dict(encoder, strict=True, assign=True)
    return vae.eval().requires_grad_(False)


def recording(vae, source):
    data, rate = sf.read(source, dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if rate != vae.sample_rate:
        wav = torchaudio.functional.resample(wav, rate, vae.sample_rate)
    return vae.encode(wav[None], vae.sample_rate).cpu().contiguous()


def cache_recording(vae, file, cache):
    path = cache / (digest(file) + ".safetensors")
    if path.exists():
        return load_file(str(path))["mu"]
    value = recording(vae, file)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / "mu.safetensors"
        save_file({"mu": value}, str(staged))
        os.replace(staged, path)
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    files = [
        args.manifest.parent / json.loads(row)["audio"]
        for row in args.manifest.read_text().splitlines()
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    vae = encoder_model(args.source, args.base)
    raw, cold, warm = [], [], []
    with torch.inference_mode(), tempfile.TemporaryDirectory(dir=args.output) as tmp:
        for repeat in range(5):
            cache = Path(tmp) / str(repeat)
            cache.mkdir()
            results = {}
            for name in (
                ("uncached", "cold", "warm") if repeat % 2 == 0 else ("cold", "warm", "uncached")
            ):
                start = time.perf_counter()
                results[name] = [
                    recording(vae, f) if name == "uncached" else cache_recording(vae, f, cache)
                    for f in files
                ]
                {"uncached": raw, "cold": cold, "warm": warm}[name].append(
                    time.perf_counter() - start
                )
            for ref, disk, reused in zip(
                results["uncached"], results["cold"], results["warm"], strict=True
            ):
                if (
                    not torch.equal(ref, disk)
                    or not torch.equal(ref, reused)
                    or not torch.isfinite(ref).all()
                ):
                    raise RuntimeError(
                        "Encoder targets must be finite and bit-identical across all three paths"
                    )
    report = {
        "scope": "frozen VoxCPM2 16 kHz AudioVAE frontend only",
        "threads": args.threads,
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "audio_files": [f.name for f in files],
        "audio_sha256": [digest(f) for f in files],
        "audio_seconds": sum(sf.info(f).duration for f in files),
        "codec_sha256": digest(args.base / "audiovae.pth"),
        "storage_path": str(args.output.resolve()),
        "repetitions": len(raw),
        "uncached_seconds": raw,
        "cold_seconds": cold,
        "warm_seconds": warm,
        "warm_median_speedup": statistics.median(raw) / statistics.median(warm),
        "bit_equal": True,
    }
    (args.output / "frontend.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
