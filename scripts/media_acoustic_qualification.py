"""Train the Pocket TTS FlowLM from scratch on local transcribed speech and reload it.

Requires the pinned Kyutai source tree, torch>=2.5, transformers==5.22.2,
soundfile, scipy, PyYAML, safetensors, sentencepiece, einops and tokenizers.
Use the published Pocket Mimi with --pocket-weights if you have its trained
encoder. Otherwise the public standalone Mimi codec uses a training-only PCA
bridge. These codecs have different latent spaces. This is a qualification
run with a fresh generator, not a released Pocket inference checkpoint.
"""

import argparse
import gc
import hashlib
import json
import math
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SOURCE_REVISION = "e6d97d446bb145d0f188088e8f589753354ffe09"
MIMI_REVISION = "89091b3e466eb6a9d11e537bf26b144f194978f7"
TOKENIZER_REVISION = "00eac05ed3d16bdc3f6b5d598874019c34a89214"
TOKENIZER_SHA = "f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687"
MIMI_SHA = "bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e"
MIMI_CONFIG_SHA = "aca6f44b04f7bc2e7466b71597d2d51e463ed1cf3cd7025d8848595580546c36"
CODE_SHA = "6d21b4c2893fdaed7ac5888144417b2f1a4ac0119a0980b7cbe1d2234e1e205d"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_source(root):
    paths = [root / "pocket_tts/config/english.yaml", root / "training/configs/scratch.yaml"]
    for folder in ("pocket_tts", "training"):
        paths.extend((root / folder).rglob("*.py"))
    checksum = hashlib.sha256()
    for path in sorted(paths):
        checksum.update(str(path.relative_to(root)).encode() + b"\0")
        checksum.update(path.read_bytes())
    if checksum.hexdigest() != CODE_SHA:
        raise ValueError(f"Expected unmodified Kyutai training sources at {SOURCE_REVISION}")


def corpus(manifest, limit):
    paths = []
    for line in manifest.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            paths.append(((manifest.parent / row["audio"]).resolve(), row["text"].strip()))
        if len(paths) == limit:
            break
    if not paths or any(not text for _, text in paths):
        raise ValueError(f"Empty manifest or transcript in {manifest}")
    return paths


def waveform(path):
    from scipy.signal import resample_poly  # here, so --help works without SciPy
    signal, rate = sf.read(path, always_2d=True, dtype="float32")
    signal = signal.mean(axis=1)
    divisor = math.gcd(24000, rate)
    signal = resample_poly(signal, 24000 // divisor, rate // divisor)
    return torch.from_numpy(np.ascontiguousarray(signal))[None, None]


def load_codec(args, config):
    if args.pocket_weights:
        from pocket_tts.models.mimi import build_mimi
        from training.modules.utils import stamp_state_names

        codec = build_mimi(config.mimi)
        with safe_open(args.pocket_weights, framework="pt") as f:
            state = {k[5:]: f.get_tensor(k) for k in f.keys() if k.startswith("mimi.")}
        codec.load_state_dict(state, strict=True)
        if torch.count_nonzero(state["encoder.model.0.conv.weight"]) == 0:
            raise ValueError(
                "The supplied Pocket bundle has a zeroed encoder. "
                "Supply trained weights or use --open-mimi."
            )
        stamp_state_names(codec)
    else:
        from transformers import MimiModel

        codec = MimiModel.from_pretrained(str(args.open_mimi), local_files_only=True)
    return codec.eval().requires_grad_(False).to(args.device)


@torch.no_grad()
def acoustic(codec, wav, native):
    if native:
        return codec.encode_to_latent(wav)[0].cpu().contiguous()
    codes = codec.encode(wav, return_dict=True).audio_codes
    return codec.quantizer.decode(codes)[0].transpose(0, 1).cpu().contiguous()


def fresh_generator(config, source, device):
    from pocket_tts.models.flow_lm import FlowLMModel
    from training.args import load_args
    from training.modules.model import TrainableTTS
    from training.modules.samplers import build_flow
    from training.modules.utils import dit_init, gaussian_init

    options = load_args(source / "training/configs/scratch.yaml")
    flow = FlowLMModel.from_pydantic_config(
        config.flow_lm, 32, config.flow_lm.insert_bos_before_voice
    )
    flow.speaker_proj_weight = torch.nn.Parameter(
        torch.empty(config.flow_lm.transformer.d_model, 32)
    )
    torch.nn.init.trunc_normal_(flow.speaker_proj_weight, std=1 / math.sqrt(32))
    for module in (flow.transformer, flow.input_linear, flow.conditioner):
        gaussian_init(module)
    dit_init(flow.flow_net)
    return TrainableTTS(flow, build_flow(options.flow.type, **options.flow.kwargs), options).to(
        device
    )


def run(args):
    import sys

    verify_source(args.source)
    sys.path.insert(0, str(args.source.resolve()))
    from pocket_tts.modules.stateful_module import init_states
    from pocket_tts.utils.config import Config

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if digest(args.tokenizer) != TOKENIZER_SHA:
        raise ValueError("Tokenizer differs from the pinned Kyutai English tokenizer")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.output}")
    args.output.mkdir(exist_ok=True, parents=True)
    cfg = yaml.safe_load((args.source / "pocket_tts/config/english.yaml").read_text())
    cfg["flow_lm"]["lookup_table"]["tokenizer_path"] = str(args.tokenizer.resolve())
    cfg["flow_lm"]["transformer"]["num_layers"] = args.layers
    config = Config(**cfg)
    splits = {
        "train": corpus(args.train, args.train_rows),
        "valid": corpus(args.valid, 1),
        "reference": corpus(args.reference, 1),
    }
    fingerprints = {k: [digest(p) for p, _ in v] for k, v in splits.items()}
    all_hashes = sum(fingerprints.values(), [])
    if len(set(all_hashes)) != len(all_hashes):
        raise ValueError("Duplicate recording in training, held-out or reference sets")
    native = bool(args.pocket_weights)
    weights_path = args.pocket_weights if native else args.open_mimi / "model.safetensors"
    weights_sha = digest(weights_path)
    if not native and (
        weights_sha != MIMI_SHA or digest(args.open_mimi / "config.json") != MIMI_CONFIG_SHA
    ):
        raise ValueError(f"Expected the public Mimi weights and configuration at {MIMI_REVISION}")
    report = {
        "schema": "poros.pocket-acoustic-qualification.v1",
        "status": "started",
        "source_revision": SOURCE_REVISION,
        "torch": str(torch.__version__),
        "codec": "Pocket Mimi native" if native else "standalone kyutai/mimi with training-set PCA",
        "codec_revision": None if native else MIMI_REVISION,
        "codec_sha256": weights_sha,
        "tokenizer_revision": TOKENIZER_REVISION,
        "device": str(args.device),
        "threads": args.threads,
        "seed": args.seed,
        "layers": args.layers,
        "generator_width": 1024,
        "attention_heads": 16,
        "flow_head_width": 512,
        "flow_head_depth": 6,
        "acoustic_dims": 32,
        "sample_rate": 24000,
        "fps": 12.5,
        "generator_initialization": "random",
        "objective": "upstream LSD + EOS",
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "batch_size": 1,
        "quality_evaluated": False,
        "rows": {},
        "steps": [],
        "cache": {},
        "sample_frames_requested": args.sample_frames,
    }
    if torch.device(args.device).type == "cuda":
        report["gpu"] = torch.cuda.get_device_name(args.device)

    def progress(status):
        report["status"] = status
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(status, flush=True)

    progress("encoding")
    codec = load_codec(args, config)
    encoded = {}
    begin = time.perf_counter()
    for split, rows in splits.items():
        encoded[split] = []
        report["rows"][split] = []
        for (path, transcript), sha in zip(rows, fingerprints[split], strict=True):
            wav = waveform(path)
            latent = acoustic(codec, wav.to(args.device), native)
            if not torch.isfinite(latent).all() or latent.std() < 1e-7:
                raise ValueError(f"Degenerate codec features for {path.name}")
            report["rows"][split].append(
                {
                    "file": path.name,
                    "audio_sha256": sha,
                    "samples_24khz": wav.numel(),
                    "codec_shape": list(latent.shape),
                }
            )
            encoded[split].append(latent)
    report["cache"]["encoding_seconds"] = time.perf_counter() - begin
    data = torch.cat(encoded["train"])
    if native:
        center, basis = torch.zeros(32), torch.eye(32)
    else:
        if min(data.shape) < 33:
            raise ValueError(
                "The training set needs at least 33 codec frames for the 32-dimensional PCA"
            )
        center = data.mean(0)
        _, scales, vectors = torch.linalg.svd(data - center, full_matrices=False)
        basis = vectors[:32].T.contiguous()
        report["pca_training_variance_retained"] = float(
            scales[:32].square().sum() / scales.square().sum()
        )
    save_file({"center": center, "basis": basis}, str(args.output / "codec-bridge.safetensors"))
    features = {}
    for split, items in encoded.items():
        for i, item in enumerate(items):
            features[f"{split}.{i}"] = ((item - center) @ basis).contiguous()
    cache_file = args.output / "acoustics.safetensors"
    save_file(features, str(cache_file))
    del features, data, encoded
    report["cache"]["bytes"] = cache_file.stat().st_size
    report["cache"]["sha256"] = digest(cache_file)
    if args.cache_repeats:
        clips = splits["train"][:4]
        timings = {"encode_and_project": [], "file_replay": []}
        for rep in range(args.cache_repeats):
            order = list(timings) if rep % 2 == 0 else list(reversed(timings))
            for mode in order:
                start = time.perf_counter()
                if mode == "encode_and_project":
                    samples = [
                        (acoustic(codec, waveform(path).to(args.device), native) - center) @ basis
                        for path, _ in clips
                    ]
                else:
                    with safe_open(cache_file, framework="pt") as cache:
                        samples = [
                            cache.get_tensor(f"train.{i}").clone() for i in range(len(clips))
                        ]
                timings[mode].append(time.perf_counter() - start)
                with safe_open(cache_file, framework="pt") as cache:
                    for i, sample in enumerate(samples):
                        torch.testing.assert_close(
                            sample, cache.get_tensor(f"train.{i}"), atol=0, rtol=0
                        )
        report["cache"]["benchmark"] = {
            "scope": (
                "recording read, resample, frozen Mimi and PCA versus warm file open "
                "and clone on CPU, measured for encoder stages only"
            ),
            "recordings": [p.name for p, _ in clips],
            "path_seconds": timings,
            "median_seconds": {k: statistics.median(v) for k, v in timings.items()},
            "cache_bit_exact": True,
        }
    del codec
    gc.collect()
    progress("training")
    model = fresh_generator(config, args.source, args.device)
    params = list(model.parameters())
    report["trainable_parameters"] = sum(p.numel() for p in params if p.requires_grad)
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params, lr=args.lr, foreach=False)
    elif args.optimizer == "adafactor":
        optimizer = torch.optim.Adafactor(params, lr=args.lr, foreach=False)
    else:
        optimizer = torch.optim.SGD(params, lr=args.lr, foreach=False)
    tokenize = model.flow_lm.conditioner.tokenizer.encode
    tokens = {
        k: [torch.tensor(tokenize(t), device=args.device) for _, t in rows]
        for k, rows in splits.items()
    }
    with safe_open(cache_file, framework="pt") as cache:
        ref = cache.get_tensor("reference.0").to(args.device)[:62]

        def loss(split, idx, stats=False):
            latents = cache.get_tensor(f"{split}.{idx}").unsqueeze(0).to(args.device)
            mask = torch.ones(latents.shape[:2], dtype=torch.bool, device=args.device)
            return model(latents, mask, [tokens[split][idx]], ref[None], update_stats=stats)

        def validation():
            # Fix the diffusion noise together with the validation example for a paired loss probe.
            model.eval()
            devices = (
                [torch.device(args.device).index or 0]
                if torch.device(args.device).type == "cuda"
                else []
            )
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(args.seed + 1)
                value = float(loss("valid", 0)[0].detach())
            model.train()
            return value

        report["held_out_loss_before"] = validation()
        probe = model.flow_lm.out_eos.weight.detach().clone()
        for step in range(args.steps):
            begin = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            value, metrics = loss("train", step % len(splits["train"]), stats=True)
            if not torch.isfinite(value):
                raise ValueError(f"Non-finite loss on step {step}")
            value.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
            if torch.device(args.device).type == "cuda":
                torch.cuda.synchronize()
            report["steps"].append(
                {
                    "step": step + 1,
                    "loss": float(value.detach()),
                    "flow": float(metrics["flow_loss"]),
                    "eos": float(metrics["eos_loss"]),
                    "gradient_norm": float(norm),
                    "seconds": time.perf_counter() - begin,
                }
            )
            print(json.dumps(report["steps"][-1]), flush=True)
        report["held_out_loss_after"] = validation()
        report["eos_weight_delta_l2"] = float(
            (probe - model.flow_lm.out_eos.weight.detach()).norm()
        )
        if not report["eos_weight_delta_l2"] > 0:
            raise ValueError("Training produced no observed EOS weight update")
        optimizer.zero_grad(set_to_none=True)
        del optimizer, params, metrics, value, probe
        checkpoint = args.output / "generator.safetensors"
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
            str(checkpoint),
        )
        report["checkpoint_sha256"] = digest(checkpoint)
        report["checkpoint_bytes"] = checkpoint.stat().st_size
        progress("reloading")
        sample_tokens = [tokens["valid"][0]]

        @torch.no_grad()
        def generate(generator, threshold):
            torch.manual_seed(args.seed + 2)
            return (
                generator.eval()
                .generate(
                    sample_tokens, [ref], max_frames=args.sample_frames, eos_threshold=threshold
                )[0]
                .cpu()
            )

        expected = generate(model, float("inf"))
        model = None
        gc.collect()
        model = fresh_generator(config, args.source, args.device)
        model.load_state_dict(load_file(checkpoint), strict=True)
        actual = generate(model, float("inf"))
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        report["natural_eos_probe_frames"] = len(generate(model, -1.0))
    model = None
    gc.collect()
    progress("decoding")
    codec = load_codec(args, config)
    bridge = load_file(args.output / "codec-bridge.safetensors")
    raw = ((actual @ bridge["basis"].T) + bridge["center"]).to(args.device)[None]
    with torch.no_grad():
        if native:
            ratio = round(codec.encoder_frame_rate / codec.frame_rate)
            wav = codec.decode_from_latent(raw, init_states(codec, 1, (raw.shape[1] + 8) * ratio))[
                0, 0
            ]
        else:
            wav = codec.decoder(raw.transpose(1, 2).contiguous()).audio_values[0, 0]
    if not torch.isfinite(wav).all() or wav.std() < 1e-7:
        raise ValueError("Reloaded model produced invalid audio")
    wav_path = args.output / "fixed-length-sample.wav"
    sf.write(wav_path, wav.float().cpu().numpy(), 24000, subtype="FLOAT")
    report.update(
        {
            "checkpoint_replay_exact": True,
            "sample_seconds": len(wav) / 24000,
            "sample_sha256": digest(wav_path),
            "sample_rms": float(wav.square().mean().sqrt()),
            "sample_policy": "fixed frame count, EOS disabled for replay diagnostic",
            "peak_rss_linux_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    )
    if torch.device(args.device).type == "cuda":
        report["peak_torch_allocated_bytes"] = torch.cuda.max_memory_allocated()
    progress("passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help=f"Kyutai checkout at {SOURCE_REVISION}"
    )
    parser.add_argument("--tokenizer", required=True, type=Path)
    codec = parser.add_mutually_exclusive_group(required=True)
    codec.add_argument("--pocket-weights", type=Path)
    codec.add_argument(
        "--open-mimi", type=Path, help=f"Local kyutai/mimi snapshot at {MIMI_REVISION}"
    )
    for name in ("train", "valid", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--cache-repeats", type=int, default=0)
    parser.add_argument("--sample-frames", type=int, default=24)
    parser.add_argument("--layers", type=int, choices=(6, 24), default=6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--optimizer", choices=("sgd", "adamw", "adafactor"), default="sgd")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (
        min(args.steps, args.train_rows, args.threads) < 1
        or args.sample_frames < 8
        or args.cache_repeats < 0
    ):
        parser.error(
            "Steps, training rows and threads must be positive. "
            "Mimi requires at least 8 sample frames."
        )
    run(args)


if __name__ == "__main__":
    main()
