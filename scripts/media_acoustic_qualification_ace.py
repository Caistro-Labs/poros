"""Qualify the official ACE-Step 1.5 music VAE preparation and cache replay on recordings.

Inputs are a downloaded ACE VAE directory, the pinned upstream training_v2/
preprocess_vae.py, and one or more music clips. The DiT, language model and
text encoder run in later stages and are outside this test.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import resource
import statistics
import time
from pathlib import Path

import soundfile as sf
import torch
from diffusers import AutoencoderOobleck
from safetensors.torch import load_file, save_file

CODE_REV = "ca1e85fe9430179831e6bc6be790c332190a3866"
CODE_SHA = "fbc825e9e4b6c10052f30e27f48b12a06d0d8ab3f65d746b9c28c81d5c0aac7b"
MODEL_REV = "19671f406d603126926c1b7e2adc169acbcade22"
VAE_SHA = "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0"
CONFIG_SHA = "14e019904df567f26df750317a70e2bd08f9f8f3c40ff4a24c97d1cd3f20ccd2"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_excerpt(path, seconds):
    from scipy.signal import resample_poly  # here, so --help works without SciPy
    rate = sf.info(path).samplerate
    array, _ = sf.read(path, frames=round(seconds * rate), always_2d=True, dtype="float32")
    gcd = math.gcd(rate, 48000)
    audio = torch.from_numpy(resample_poly(array.T, 48000 // gcd, rate // gcd, axis=-1).copy())
    if audio.shape[0] == 1:
        audio = audio.expand(2, -1)
    elif audio.shape[0] != 2:
        raise ValueError("ACE expects mono or stereo input")
    return audio.contiguous()[None]


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.output}")
    args.output.mkdir(exist_ok=True, parents=True)
    for path, expected in (
        (args.preprocess, CODE_SHA),
        (args.vae / "diffusion_pytorch_model.safetensors", VAE_SHA),
        (args.vae / "config.json", CONFIG_SHA),
    ):
        if digest(path) != expected:
            raise ValueError(f"File integrity check failed for {path}")
    spec = importlib.util.spec_from_file_location("ace_training_vae", args.preprocess)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    torch.set_num_threads(args.threads)
    vae = (
        AutoencoderOobleck.from_pretrained(args.vae, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    vae.to(args.device)
    inputs = [load_excerpt(path, args.seconds).to(args.device) for path in args.audio]

    def encode(idx):
        torch.manual_seed(args.seed + idx)
        return official.tiled_vae_encode(vae, inputs[idx], torch.float32).cpu().contiguous()

    reference = [encode(i) for i in range(len(inputs))]
    if not all(
        x.ndim == 3 and x.shape[-1] == 64 and torch.isfinite(x).all() and x.std() > 0
        for x in reference
    ):
        raise ValueError("Non-finite or malformed ACE VAE features")
    cache = args.output / "vae.safetensors"
    write_start = time.perf_counter()
    save_file({str(i): x for i, x in enumerate(reference)}, str(cache))
    write_seconds = time.perf_counter() - write_start
    measures = {"encode": [], "replay": []}
    for rep in range(args.repeats):
        for path in ("encode", "replay") if rep % 2 == 0 else ("replay", "encode"):
            begin = time.perf_counter()
            if path == "encode":
                result = [encode(i) for i in range(len(inputs))]
            else:
                stored = load_file(cache)
                result = [stored[str(i)].clone() for i in range(len(inputs))]
            measures[path].append(time.perf_counter() - begin)
            for gold, actual in zip(reference, result, strict=True):
                torch.testing.assert_close(gold, actual, atol=0, rtol=0)
    with torch.inference_mode():
        restored = vae.decode(reference[0].to(args.device).transpose(1, 2)).sample.detach().cpu()[0]
    if not torch.isfinite(restored).all() or restored.std() < 1e-7:
        raise ValueError("Invalid decoded waveform")
    sample_path = args.output / "recording-roundtrip.wav"
    sf.write(sample_path, restored.T.numpy(), 48000, subtype="FLOAT")
    report = {
        "schema": "poros.ace-vae-qualification.v1",
        "status": "passed",
        "source_revision": CODE_REV,
        "model_revision": MODEL_REV,
        "weights_sha256": VAE_SHA,
        "device": args.device,
        "threads": args.threads,
        "torch": str(torch.__version__),
        "seed": args.seed,
        "sample_rate": 48000,
        "source_manifest": [
            {
                "file": path.name,
                "sha256": digest(path),
                "seconds": x.shape[-1] / 48000,
                "waveform_shape": list(x.shape),
                "latent_shape": list(z.shape),
            }
            for path, x, z in zip(args.audio, inputs, reference, strict=True)
        ],
        "path_seconds": measures,
        "median_seconds": {k: statistics.median(v) for k, v in measures.items()},
        "scope": "warm VAE encode of preloaded audio versus warm CPU tensor-file open + clone",
        "cache_write_seconds": write_seconds,
        "cache_bytes": cache.stat().st_size,
        "cache_sha256": digest(cache),
        "cache_bit_exact": True,
        "vae_parameters": sum(p.numel() for p in vae.parameters()),
        "original_audio_reconstruction": sample_path.name,
        "reconstruction_sha256": digest(sample_path),
        "trainable_parameters": 0,
        "optimizer_updates": 0,
        "peak_rss_linux_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["median_seconds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocess", required=True, type=Path)
    parser.add_argument("--vae", required=True, type=Path)
    parser.add_argument("--audio", required=True, nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=1.28)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seconds < 0.1 or min(args.threads, args.repeats) < 1:
        parser.error("Clip length must be at least 0.1 s. Threads and repeats must be positive.")
    run(args)
