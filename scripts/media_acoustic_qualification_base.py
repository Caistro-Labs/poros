"""Prepare and qualify the released ACE-Step v1.5 Base conditioning, LoRA and replay."""

import argparse
import gc
import hashlib
import json
import math
import resource
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

CODE = "ca1e85fe9430179831e6bc6be790c332190a3866"
CODE_ARCHIVE_SHA = "b464c11f00af00e1e089a09f58a03962f803c080f116fd0517dbe5ec839706b3"
BASE = "e432212fec32b8965a14ffa57ae653438d6abd14"
SHARED = "19671f406d603126926c1b7e2adc169acbcade22"
FIELDS = (
    "target_latents",
    "attention_mask",
    "encoder_hidden_states",
    "encoder_attention_mask",
    "context_latents",
)


def digest(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def stage(root):
    from huggingface_hub import snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    src = root / f"ACE-Step-1.5-{CODE}"
    if not src.exists():
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            archive = Path(scratch) / "upstream.tar.gz"
            subprocess.run(
                [
                    "curl",
                    "-fLsS",
                    "--retry",
                    "3",
                    "-o",
                    str(archive),
                    f"https://codeload.github.com/ACE-Step/ACE-Step-1.5/tar.gz/{CODE}",
                ],
                check=True,
            )
            if digest(archive) != CODE_ARCHIVE_SHA:
                raise ValueError("Unexpected ACE upstream source archive digest")
            with tarfile.open(archive) as tar:
                tar.extractall(scratch, filter="data")
            (Path(scratch) / src.name).rename(src)
    ckpt = root / "checkpoints"
    snapshot_download(
        "ACE-Music/acestep-v15-base",
        revision=BASE,
        local_dir=ckpt / "acestep-v15-base",
        allow_patterns=["*.py", "model.safetensors", "config.json", "silence_latent.pt"],
        max_workers=2,
    )
    snapshot_download(
        "ACE-Music/Ace-Step1.5",
        revision=SHARED,
        local_dir=ckpt,
        allow_patterns=["Qwen3-Embedding-0.6B/*", "vae/*"],
        max_workers=2,
    )
    return src, ckpt


def labeled_files(manifest):
    rows = json.loads(manifest.read_text())
    seen_stems, seen_audio = set(), set()
    for row in rows:
        path = (manifest.parent / row["audio_path"]).resolve()
        checksum = digest(path)
        if path.stem in seen_stems or checksum in seen_audio:
            raise ValueError("Distinct training and validation files and stems are required")
        seen_audio.add(checksum)
        seen_stems.add(path.stem)
        if not row.get("caption") or row["split"] not in ("train", "valid"):
            raise ValueError("Each row needs a caption and train or valid split")
        if row.get("is_instrumental") is True:
            row["lyrics"] = "[Instrumental]"
        elif row.get("is_instrumental") is not False or not row.get("lyrics", "").strip():
            raise ValueError("Mark instrumental recordings or supply actual aligned song lyrics")
        row.update(audio_path=str(path), audio_sha256=checksum)
    if {r["split"] for r in rows} != {"train", "valid"}:
        raise ValueError("Include a distinct training and validation recording")
    return rows


def native_preprocess(rows, ckpt, cache, manifest, max_seconds, device, precision):
    from contextlib import nullcontext
    from unittest.mock import patch

    import soundfile as sf
    import torch
    import torchaudio
    from acestep.training.dataset_builder_modules import preprocess_audio
    from acestep.training_v2.preprocess import preprocess_audio_files

    decoder = "torchaudio"
    reader = nullcontext()
    try:
        torchaudio.load(rows[0]["audio_path"], num_frames=8)
    except (ImportError, RuntimeError, OSError) as error:
        if "torchcodec" not in str(error).lower():
            raise

        # New torchaudio releases require a matching TorchCodec/FFmpeg binary.
        # Preserve the native resampler and channel handling on soundfile PCM.
        def read_pcm(path, rate, limit):
            audio, sr = sf.read(path, dtype="float32", always_2d=True)
            wave = torch.from_numpy(audio.T.copy())
            if sr != rate:
                wave = torchaudio.transforms.Resample(sr, rate)(wave)
            wave = wave.expand(2, -1) if len(wave) == 1 else wave[:2]
            return wave[:, : int(limit * rate)].contiguous(), sr

        reader = patch.object(preprocess_audio, "load_audio_stereo", read_pcm)
        decoder = "soundfile with native torchaudio resampler"
    with reader:
        result = preprocess_audio_files(
            None,
            str(cache),
            str(ckpt),
            variant="base",
            max_duration=max_seconds,
            dataset_json=str(manifest),
            device=device,
            precision=precision,
        )
    return dict(result, pcm_decoder=decoder)


def check_output(path):
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Choose an empty run directory: {path}")


def qualify(args, ckpt, *, prepared=None, decoder_loader=None, rows=None):
    import importlib.metadata

    import soundfile as sf
    import torch
    from acestep.training.lora_checkpoint import load_lora_weights, save_lora_weights
    from acestep.training.path_safety import set_safe_root
    from acestep.training_v2.configs import LoRAConfigV2, TrainingConfigV2
    from acestep.training_v2.fixed_lora_module import FixedLoRAModule
    from acestep.training_v2.model_loader import load_decoder_for_training, load_vae

    cuda = prepared is None
    device = "cuda" if cuda else "cpu"
    if cuda and not torch.cuda.is_available():
        raise ValueError("This Base DiT run requires a CUDA GPU")
    dtype = (
        torch.bfloat16 if not cuda or torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    )
    precision = "bf16" if dtype == torch.bfloat16 else "fp16"
    output = args.output.resolve()
    check_output(output)
    output.mkdir(parents=True, exist_ok=True)
    set_safe_root(str(output))
    if rows is None:
        rows = labeled_files(args.manifest)
    manifest = output / "native-dataset.json"
    with manifest.open("x", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    config = json.loads((ckpt / "acestep-v15-base/config.json").read_text())
    report = {
        "schema": "poros.ace-base-qualification.v1",
        "model": "ACE-Music/acestep-v15-base",
        "base_revision": BASE,
        "conditioning_revision": SHARED,
        "source_revision": CODE,
        "device": torch.cuda.get_device_name() if cuda else "cpu",
        "precision": precision,
        "seed": args.seed,
        "layers": config["num_hidden_layers"],
        "width": config["hidden_size"],
        "rank": args.rank,
        "gpu_capability": list(torch.cuda.get_device_capability()) if cuda else None,
        "train_rows": [],
        "valid_rows": [],
        "steps": [],
        "quality_evaluated": False,
        "packages": {
            k: importlib.metadata.version(k)
            for k in ("torch", "torchaudio", "transformers", "diffusers", "peft", "huggingface_hub")
        },
    }

    def update(stage_name):
        report["stage"] = stage_name
        with (output / "report.json.tmp").open("w") as dest:
            json.dump(report, dest, indent=2)
        (output / "report.json.tmp").replace(output / "report.json")
        print(stage_name, flush=True)

    update("native_two_pass_preparation")
    if prepared is None:
        cache = output / "features"
        torch.manual_seed(args.seed)
        start = time.perf_counter()
        prep = native_preprocess(rows, ckpt, cache, manifest, args.max_seconds, device, precision)
        torch.cuda.synchronize()
        report["prepare_seconds"] = time.perf_counter() - start
        report["preprocessing"] = prep
        if prep.get("failed", 0):
            raise RuntimeError(f"Upstream preprocessing failed: {prep}")

    else:
        cache = prepared
        report["preprocessing"] = json.loads((cache / "cpu-phases.json").read_text())

    def batch(row, suffix=".pt"):
        blob = torch.load(
            cache / (Path(row["audio_path"]).stem + suffix), map_location="cpu", weights_only=True
        )
        tensors = {k: blob[k].unsqueeze(0) for k in FIELDS}
        if not all(torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError("Non-finite upstream two-pass feature")
        return tensors

    for row in rows:
        feat = cache / (Path(row["audio_path"]).stem + ".pt")
        tensors = batch(row)
        report[row["split"] + "_rows"].append(
            {
                "recording": Path(row["audio_path"]).name,
                "audio_sha256": row["audio_sha256"],
                "caption": row["caption"],
                "lyrics": row["lyrics"],
                "bpm": row.get("bpm"),
                "native_text_prompt": torch.load(feat, weights_only=True)["metadata"].get(
                    "native_text_prompt"
                ),
                "is_instrumental": row["is_instrumental"],
                "cache_bytes": feat.stat().st_size,
                "cache_sha256": digest(feat),
                "shapes": {k: list(v.shape) for k, v in tensors.items()},
            }
        )
    cache_times = []
    for _ in range(3):
        begin = time.perf_counter()
        for row in rows:
            features = batch(row)
            if not all(t.numel() for t in features.values()):
                raise ValueError("Empty feature tensor")
        cache_times.append(time.perf_counter() - begin)
    report["cache_replay"] = {
        "scope": "warm CPU file load plus shape and finiteness checks for all named rows",
        "seconds": cache_times,
        "median_seconds": statistics.median(cache_times),
    }
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"][0]
    fixed = batch(valid)
    tempo_file = cache / (Path(valid["audio_path"]).stem + ".tempo.pt")
    alt = None
    if tempo_file.exists():
        alt = batch(valid, suffix=".tempo.pt")
        for k in ("target_latents", "attention_mask", "context_latents"):
            torch.testing.assert_close(fixed[k], alt[k], rtol=0, atol=0)
        condition_delta = (
            (alt["encoder_hidden_states"] - fixed["encoder_hidden_states"]).float().norm()
        )
        if not condition_delta > 0:
            raise ValueError("The native condition encoder ignored the changed tempo")
        tempo_metadata = torch.load(tempo_file, weights_only=True)["metadata"]
        if tempo_metadata["lyrics"] != valid["lyrics"]:
            raise ValueError("Counterfactual must preserve the held-out lyrics")
        report["tempo_counterfactual"] = {
            "original_bpm": valid["bpm"],
            "changed_bpm": tempo_metadata["bpm"],
            "same_lyrics": True,
            "same_noise_seed": args.seed + 4,
            "condition_l2_change": float(condition_delta),
            "changed_text_prompt": tempo_metadata["native_text_prompt"],
        }
    update("base_adapter_training")

    def fresh_base():
        if decoder_loader is not None:
            return decoder_loader()
        return load_decoder_for_training(ckpt, "base", device, precision)

    torch.manual_seed(args.seed)
    base = fresh_base()
    options = TrainingConfigV2(
        timestep_mu=config["timestep_mu"],
        timestep_sigma=config["timestep_sigma"],
        data_proportion=config["data_proportion"],
        cfg_ratio=0.15,
    )
    adapter_config = LoRAConfigV2(r=args.rank, alpha=2 * args.rank, dropout=0.0)
    module = FixedLoRAModule(base, adapter_config, options, torch.device(device), dtype)
    trainable = [(n, p) for n, p in base.named_parameters() if p.requires_grad]
    if not trainable or any("lora_" not in n for n, _ in trainable):
        raise ValueError("Unexpected trainable parameter selection")
    for _, param in trainable:
        param.data = param.data.float()
    report["trainable_parameters"] = sum(p.numel() for _, p in trainable)
    report["all_parameters"] = sum(p.numel() for p in base.parameters())
    report["target_modules"] = adapter_config.target_modules

    def decoder_call(model, gpu, x, t):
        return model.decoder(
            hidden_states=x,
            timestep=t,
            timestep_r=t,
            attention_mask=gpu["attention_mask"],
            encoder_hidden_states=gpu["encoder_hidden_states"],
            encoder_attention_mask=gpu["encoder_attention_mask"],
            context_latents=gpu["context_latents"],
            use_cache=False,
        )[0]

    def gpu_batch(cpu):
        return {k: v.to(device, dtype=dtype) for k, v in cpu.items()}

    @torch.no_grad()
    def heldout(model):
        model.eval()
        gpu = gpu_batch(fixed)
        target = gpu["target_latents"]
        generator = torch.Generator(device=device).manual_seed(args.seed + 1)
        noise = torch.randn(target.shape, device=device, generator=generator, dtype=dtype)
        t = torch.full((1,), 0.5, dtype=dtype, device=device)
        prediction = decoder_call(model, gpu, 0.5 * (target + noise), t)
        mse = torch.nn.functional.mse_loss(prediction.float(), (noise - target).float())
        if not torch.isfinite(mse):
            raise ValueError("Non-finite held-out flow MSE")
        return float(mse), prediction.cpu()

    def sample(model, conditioning):
        model.eval()
        gpu = gpu_batch(conditioning)
        sample_shape = gpu["target_latents"].shape
        rng = torch.Generator(device=device).manual_seed(args.seed + 4)
        with torch.inference_mode():
            x = torch.randn(sample_shape, device=device, dtype=dtype, generator=rng)
            for step in range(args.sample_steps):
                t = torch.full((1,), 1 - step / args.sample_steps, device=device, dtype=dtype)
                x = x - decoder_call(model, gpu, x, t) / args.sample_steps
            return x.transpose(1, 2).contiguous().cpu()

    report["heldout_flow_mse_before"], initial = heldout(base)
    before_sample = sample(base, fixed)
    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=1e-4, foreach=False)
    report["lr"] = 1e-4
    torch.manual_seed(args.seed + 3)
    for step in range(args.steps):
        module.train()
        tick = time.perf_counter()
        cpu = batch(train[step % len(train)])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=dtype, enabled=not cuda):
            loss = module.training_step(cpu)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite training loss at step {step + 1}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        if cuda:
            torch.cuda.synchronize()
        report["steps"].append(
            {
                "step": step + 1,
                "loss": float(loss.detach()),
                "gradient_norm": float(norm),
                "seconds": time.perf_counter() - tick,
            }
        )
        update(f"optimizer_step_{step + 1}")
    report["heldout_flow_mse_after"], after = heldout(base)
    report["prediction_delta_l2"] = float((initial.float() - after.float()).norm())
    if not report["prediction_delta_l2"] > 0:
        raise ValueError("The AdamW updates did not change the held-out prediction")
    adapter = Path(save_lora_weights(base, str(output / "weights")))
    report["adapter_sha256"] = digest(adapter / "adapter_model.safetensors")
    report["adapter_bytes"] = (adapter / "adapter_model.safetensors").stat().st_size
    update("native_adapter_reload")
    del opt, params, trainable, param, loss, module, base
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    fresh = fresh_base()
    fresh = load_lora_weights(fresh, str(adapter))
    report["heldout_flow_mse_reloaded"], replay = heldout(fresh)
    report["reloaded_prediction_max_abs"] = float((after.float() - replay.float()).abs().max())
    torch.testing.assert_close(replay, after, rtol=1e-3, atol=1e-3)

    # Native conditional decoder with the Base model's unguided Euler ODE.
    # Each conditioning tensor is already present in the native two-pass cache.
    update("decoding_heldout_prompt")
    generated = sample(fresh, fixed)
    tempo_sample = sample(fresh, alt) if alt is not None else None
    del fresh
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    if cuda:
        vae = load_vae(ckpt, device, precision)
    else:
        from diffusers import AutoencoderOobleck

        vae = AutoencoderOobleck.from_pretrained(ckpt / "vae", torch_dtype=dtype).eval()
        del vae.encoder
    from acestep.core.generation.handler.vae_decode_chunks import VaeDecodeChunksMixin

    chunks = VaeDecodeChunksMixin()
    chunks.vae, chunks.disable_tqdm = vae, True

    def decode_latent(z):
        current = z.to(device, dtype)
        if cuda:
            return vae.decode(current).sample[0].float().cpu()
        return chunks._tiled_decode_inner(current, 32, 4, False)[0].float().cpu()

    with torch.inference_mode():
        out = decode_latent(generated)
        original = decode_latent(before_sample)
        if tempo_sample is not None:
            alt_wav = decode_latent(tempo_sample)
            if not torch.isfinite(alt_wav).all():
                raise ValueError("Non-finite changed-tempo WAV")
            alt_path = output / "adapted-tempo-counterfactual.wav"
            sf.write(alt_path, alt_wav.T.numpy(), 48000, subtype="FLOAT")
            report["tempo_counterfactual"]["sample_sha256"] = digest(alt_path)
            report["tempo_counterfactual"]["paired_waveform_rms_difference"] = float(
                (out - alt_wav).square().mean().sqrt()
            )
    if not torch.isfinite(original).all():
        raise ValueError("Non-finite baseline audio")
    baseline_wav = output / "base-heldout.wav"
    sf.write(baseline_wav, original.T.numpy(), 48000, subtype="FLOAT")
    if not torch.isfinite(out).all() or out.std() < 1e-7:
        raise ValueError("The reloaded adapter produced invalid decoded audio")
    wav = output / "generated-heldout.wav"
    sf.write(wav, out.T.numpy(), 48000, subtype="FLOAT")
    report.update(
        {
            "sample_sha256": digest(wav),
            "baseline_sample_sha256": digest(baseline_wav),
            "paired_waveform_rms_difference": float((out - original).square().mean().sqrt()),
            "sample_seconds": out.shape[1] / 48000,
            "sample_policy": (
                "cached held-out text and lyric conditioning, Euler, CFG 1, shift 1, random noise"
            ),
            "euler_steps": args.sample_steps,
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
            "peak_torch_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
            "peak_process_rss_linux_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    )
    update("passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--stage-only", action="store_true")
    parser.add_argument(
        "--manifest", type=Path, help="JSON list of labeled files with split train or valid"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--sample-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage_only:
        stage(args.assets.resolve())
        print("Staged ACE-Step v1.5 Base, Qwen embedding, VAE and trainer", flush=True)
        return
    if (
        args.manifest is None
        or args.output is None
        or not math.isfinite(args.max_seconds)
        or min(args.steps, args.rank, args.max_seconds, args.sample_steps) < 1
    ):
        parser.error(
            "Training requires a manifest, output path, positive steps and model dimensions"
        )
    try:
        check_output(args.output)
        if args.assets.resolve().is_relative_to(args.output.resolve()):
            raise ValueError("Keep the assets directory outside the training output")
        rows = labeled_files(args.manifest)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    src, ckpt = stage(args.assets.resolve())
    sys.path.insert(0, str(src))
    qualify(args, ckpt, rows=rows)


if __name__ == "__main__":
    main()
