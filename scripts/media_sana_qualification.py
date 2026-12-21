"""Train the complete random-initialized Sana 600M denoiser on captioned images.

The published DC-AE and Gemma are frozen. Save full training state, render matched
samples and check a fresh checkpoint reload against fixed held-out noise draws.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

REPO = "Efficient-Large-Model/Sana_600M_512px_diffusers"
REV = "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"
SIZE = 512


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(path):
    from poros.diffusion.data import read_manifest

    return [(p, caption, file_digest(p)) for p, caption in read_manifest(path, "image")]


def check_splits(train, val):
    if {r[2] for r in train} & {r[2] for r in val}:
        raise ValueError("Training and validation contain identical image bytes")


def shifted_sigma(unit):
    return 3 * unit / (1 + 2 * unit)


def flow_input(clean, noise, unit):
    # NVlabs/Sana's linear_flow schedule indexes [0, 999] then warps time.
    sigma = shifted_sigma((unit * 1000).floor().clamp(0, 999) / 1000)
    return clean * (1 - sigma) + noise * sigma, sigma.reshape(1) * 1000, noise - clean


def release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_snapshot(args):
    if args.snapshot is not None:
        return args.snapshot
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            REPO,
            revision=REV,
            allow_patterns=[
                "transformer/config.json",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
                "tokenizer/*",
                "text_encoder/config.json",
                "text_encoder/model.safetensors.index.json",
                "text_encoder/model-*.safetensors",
            ],
        )
    )


def load_vae(snapshot, device, dtype=None):
    import torch
    from diffusers import AutoencoderDC

    weights = snapshot / "vae"
    variant = None if (weights / "diffusion_pytorch_model.safetensors").is_file() else "fp16"
    return (
        AutoencoderDC.from_pretrained(weights, variant=variant, torch_dtype=dtype or torch.float32)
        .to(device)
        .eval()
        .requires_grad_(False)
    )


def feature_key(kind, signature, source):
    return digest(json.dumps([kind, signature, source], ensure_ascii=False).encode())


def cache_write(path, tensors):
    from safetensors.torch import save_file

    if any(not value.isfinite().all().item() for value in tensors.values()):
        raise FloatingPointError(f"Nonfinite frozen frontend output for {path.name}")
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    os.close(fd)
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def frontend_signature(snapshot, kind, options):
    # Fingerprint actual file contents, also for local snapshots and partial variants.
    folders = ["vae"] if kind == "latent" else ["text_encoder", "tokenizer"]
    h = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for folder in folders:
        for p in sorted((snapshot / folder).iterdir()):
            if p.is_file():
                h.update(str(p.relative_to(snapshot)).encode())
                h.update(file_digest(p).encode())
    return h.hexdigest()


def prepare(rows, snapshot, cache, device, event):
    import diffusers
    import torch
    import transformers
    from diffusers import SanaPipeline
    from transformers import AutoTokenizer, Gemma2Model

    from poros.diffusion.data import image_tensor

    cache.mkdir(parents=True, exist_ok=True)
    prefix = (
        inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    )
    # Gemma2 was trained in BF16; use FP32 on pre-Ampere GPUs to retain its range.
    encoder_dtype = torch.float32
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
        encoder_dtype = torch.bfloat16
    signatures = {
        "latent": frontend_signature(
            snapshot,
            "latent",
            [SIZE, "poros-exif-bicubic-fit-v1", "float32", diffusers.__version__],
        ),
        "text": frontend_signature(
            snapshot,
            "text",
            [
                prefix,
                300,
                "trim-active-v1",
                str(encoder_dtype),
                transformers.__version__,
                diffusers.__version__,
            ],
        ),
    }

    def path(kind, value):
        return cache / (feature_key(kind, signatures[kind], value) + ".safetensors")

    images = {r[2]: r[0] for r in rows}
    captions = sorted({r[1] for r in rows} | {""})
    missing = [(key, source) for key, source in images.items() if not path("latent", key).exists()]
    event("image_cache", misses=len(missing), hits=len(images) - len(missing))
    if missing:
        vae = load_vae(snapshot, device)
        with torch.inference_mode():
            for key, source in missing:
                z = vae.encode(image_tensor(source, SIZE).to(device), return_dict=False)[0]
                cache_write(path("latent", key), {"latent": z * float(vae.config.scaling_factor)})
        del vae, z
        release()
    missing = [s for s in captions if not path("text", s).exists()]
    event("text_cache", misses=len(missing), hits=len(captions) - len(missing))
    if missing:
        tokenizer = AutoTokenizer.from_pretrained(snapshot / "tokenizer")
        encoder = (
            Gemma2Model.from_pretrained(
                snapshot / "text_encoder",
                torch_dtype=encoder_dtype,
                device_map={"": str(device)},
                low_cpu_mem_usage=True,
            )
            .eval()
            .requires_grad_(False)
        )
        pipe = SanaPipeline(
            tokenizer=tokenizer, text_encoder=encoder, vae=None, transformer=None, scheduler=None
        )
        with torch.inference_mode():
            for caption in missing:
                emb, mask, _, _ = pipe.encode_prompt(
                    caption,
                    device=device,
                    do_classifier_free_guidance=False,
                    max_sequence_length=300,
                    complex_human_instruction=prefix if caption else None,
                )
                active = mask[0].bool()
                cache_write(path("text", caption), {"emb": emb[:, active], "mask": mask[:, active]})
        del pipe, encoder, emb, mask
        release()
    return (
        [(path("latent", key), path("text", caption)) for _, caption, key in rows],
        path("text", ""),
        signatures,
    )


@contextmanager
def init_dtype(dtype):
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def autocast(device, dtype):
    import torch

    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    if dtype == torch.bfloat16:
        return torch.autocast("cpu", dtype=dtype, cache_enabled=False)
    return nullcontext()


def predict(model, x, timestep, text, device):
    with autocast(device, model.dtype):
        return model(
            hidden_states=x,
            timestep=timestep,
            encoder_hidden_states=text["emb"].to(device),
            encoder_attention_mask=text["mask"].to(device),
            return_dict=False,
        )[0].float()


def flow_loss(model, row, device, seed, null_text=None):
    import torch
    from safetensors.torch import load_file

    rng = torch.Generator().manual_seed(seed)
    clean = load_file(row[0])["latent"].to(device)
    noise = torch.randn(clean.shape, generator=rng).to(device)
    unit = torch.randn((), generator=rng).sigmoid().to(device)
    x, t, target = flow_input(clean, noise, unit)
    text_path = (
        null_text
        if null_text is not None and torch.rand((), generator=rng).item() < 0.1
        else row[1]
    )
    estimate = predict(model, x, t, load_file(text_path), device)
    return torch.nn.functional.mse_loss(estimate, target)


def evaluate(model, rows, device, args):
    import torch

    model.eval()
    with torch.inference_mode():
        values = [
            float(flow_loss(model, row, device, args.seed + 1_000_000 + i * args.val_draws + draw))
            for i, row in enumerate(rows)
            for draw in range(args.val_draws)
        ]
    if not all(map(math.isfinite, values)):
        raise FloatingPointError("Nonfinite validation loss")
    return {"mean": sum(values) / len(values), "per_draw": values}


def sample(model, row, device, args):
    import torch
    from safetensors.torch import load_file

    text = load_file(row[1])
    shape = load_file(row[0])["latent"].shape
    x = torch.randn(shape, generator=torch.Generator().manual_seed(args.seed + 2_000_000)).to(
        device
    )
    grid = shifted_sigma(torch.linspace(1, 0, args.sample_steps + 1, device=device))
    model.eval()
    with torch.inference_mode():
        for s, n in zip(grid[:-1], grid[1:]):
            x = x + (n - s) * predict(model, x, s.reshape(1) * 1000, text, device)
    if not x.isfinite().all().item():
        raise FloatingPointError("Nonfinite generated latent")
    return x.cpu()


def shuffled_indices(count, seed, start_step, end_step):
    import torch

    step = start_step
    while step < end_step:
        epoch, offset = divmod(step, count)
        rng = torch.Generator().manual_seed(seed + epoch)
        take = min(count - offset, end_step - step)
        order = torch.randperm(count, generator=rng)
        yield from order[offset : offset + take].tolist()
        step += take


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def published_config(snapshot):
    from diffusers import SanaTransformer2DModel

    config = dict(SanaTransformer2DModel.load_config(snapshot / "transformer"))
    expected = {
        "num_layers": 28,
        "num_attention_heads": 36,
        "attention_head_dim": 32,
        "in_channels": 32,
        "out_channels": 32,
        "caption_channels": 2304,
        "sample_size": 16,
    }
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Expected published Sana 600M/512 denoiser config: {expected}")
    return config


def write_feature_index(directory, rows, pairs, null_text, signatures):
    files = {}

    def entry(path):
        if path not in files:
            files[path] = {"file": os.path.relpath(path, directory), "sha256": file_digest(path)}
        return files[path]

    spec = {
        "model": REPO,
        "revision": REV,
        "size": SIZE,
        "frontends": signatures,
        "latents": {},
        "texts": {"": entry(null_text)},
    }
    for (_, caption, source_hash), (latent_path, text_path) in zip(rows, pairs, strict=True):
        spec["latents"][source_hash] = entry(latent_path)
        spec["texts"][caption] = entry(text_path)
    write_json(directory / "prepared.json", spec)


def read_prepared(rows, directory):
    from safetensors.torch import load_file

    spec = json.loads((directory / "prepared.json").read_text())
    if spec["model"] != REPO or spec["revision"] != REV or spec["size"] != SIZE:
        raise ValueError("Prepared features originate from a different model or resolution")
    used = set()

    def feature(kind, key):
        entry = spec[kind][key]
        path = directory / entry["file"]
        if path not in used:
            if file_digest(path) != entry["sha256"]:
                raise ValueError(f"Prepared feature hash mismatch: {path.name}")
            data = load_file(path)
            if any(not value.isfinite().all().item() for value in data.values()):
                raise ValueError(f"Nonfinite prepared feature: {path.name}")
            if kind == "latents" and tuple(data["latent"].shape) != (1, 32, 16, 16):
                raise ValueError(f"Expected a 512px Sana latent: {path.name}")
            if kind == "texts" and (
                data["emb"].shape[:2] != data["mask"].shape or data["emb"].shape[-1] != 2304
            ):
                raise ValueError(f"Expected a masked Gemma embedding: {path.name}")
            used.add(path)
        return path

    pairs = [(feature("latents", key), feature("texts", caption)) for _, caption, key in rows]
    return (
        pairs,
        feature("texts", ""),
        {"prepared_sha256": file_digest(directory / "prepared.json")},
    )


class AdafactorInBackward:
    """Update each leaf after its complete gradient arrives on a single-device CPU run."""

    def __init__(self, model, lr):
        import torch

        self.squared_norm = 0.0
        self.optimizers = {}
        self.hooks = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            opt = torch.optim.Adafactor([param], lr=lr, foreach=False)
            self.optimizers[name] = opt

            def update(p, opt=opt):
                grad_norm = torch.linalg.vector_norm(p.grad, dtype=torch.float32).item()
                if not math.isfinite(grad_norm):
                    raise FloatingPointError("Nonfinite gradient in optimizer-in-backward")
                self.squared_norm += grad_norm * grad_norm
                opt.step()
                opt.zero_grad(set_to_none=True)

            self.hooks.append(param.register_post_accumulate_grad_hook(update))

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.optimizers.items()}

    def load_state_dict(self, state):
        if self.optimizers.keys() != state.keys():
            raise ValueError("Checkpoint parameters changed")
        for k, v in self.optimizers.items():
            v.load_state_dict(state[k])

    def close(self):
        for hook in self.hooks:
            hook.remove()


def run(args):
    import diffusers
    import torch
    import transformers
    from diffusers import SanaTransformer2DModel
    from PIL import Image

    from poros.train.reporting import host_ram_peak_gb

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested and unavailable")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(
            "Output directory must be new or empty; use --resume in a new output directory"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    def event(stage, **kv):
        data = json.dumps({"stage": stage, "unix_seconds": time.time(), **kv}, allow_nan=False)
        print(data, flush=True)
        with (args.output / "events.jsonl").open("a") as f:
            f.write(data + "\n")

    snapshot = get_snapshot(args)
    config = published_config(snapshot)
    train, val = read_rows(args.train), read_rows(args.validation)
    check_splits(train, val)
    val = val[: args.max_val]
    feature_directory = getattr(args, "prepared_features", None)
    if feature_directory:
        prepared, null_text, signatures = read_prepared(train + val, feature_directory)
        event("prepared_cache", image_rows=len(prepared), **signatures)
    else:
        prepared, null_text, signatures = prepare(
            train + val, snapshot, args.cache_dir, device, event
        )
    if getattr(args, "prepare_only", False):
        write_feature_index(args.output, train + val, prepared, null_text, signatures)
        event("prepared", train_rows=len(train), validation_rows=len(val))
        return
    cpu_bfloat16 = getattr(args, "cpu_bfloat16", False)
    if cpu_bfloat16 and device.type != "cpu":
        raise ValueError("--cpu-bfloat16 requires --device cpu")
    dtype = torch.bfloat16 if cpu_bfloat16 else torch.float32
    in_backward = getattr(args, "optimizer_in_backward", False)
    clip_norm = getattr(args, "clip_norm", None)
    if clip_norm is None:
        clip_norm = 0.0 if in_backward else 0.1
    if clip_norm < 0 or (in_backward and clip_norm):
        raise ValueError("Global clipping requires a resident optimizer and nonnegative norm")
    if in_backward and device.type != "cpu":
        raise ValueError("--optimizer-in-backward requires --device cpu")
    train_rows, val_rows = prepared[: len(train)], prepared[len(train) :]
    identity = {
        "train": [[key, text] for _, text, key in train],
        "validation": [[key, text] for _, text, key in val],
        "seed": args.seed,
        "lr": args.lr,
        "val_draws": args.val_draws,
        "sample_steps": args.sample_steps,
        "frontends": signatures,
        "parameter_dtype": str(dtype),
        "gradient_clip_norm": clip_norm or None,
        "optimizer_in_backward": in_backward,
        "config_sha256": file_digest(snapshot / "transformer" / "config.json"),
    }
    torch.manual_seed(args.seed)
    if args.resume is None:
        with torch.device(device), init_dtype(dtype):
            model = SanaTransformer2DModel.from_config(config)
    else:
        model = SanaTransformer2DModel.from_pretrained(
            args.resume / "denoiser", torch_dtype=dtype
        ).to(device)
    model.enable_gradient_checkpointing()
    opt = (
        AdafactorInBackward(model, args.lr)
        if in_backward
        else torch.optim.Adafactor(model.parameters(), lr=args.lr, foreach=False)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=128)
    start_step = 0
    if args.resume is not None:
        previous_identity = json.loads((args.resume / "identity.json").read_text())
        previous_identity.setdefault("parameter_dtype", "torch.float32")
        previous_identity.setdefault("gradient_clip_norm", 0.1)
        previous_identity.setdefault("optimizer_in_backward", False)
        if identity != previous_identity:
            raise ValueError("Cannot resume with different data, frontends or training parameters")
        state = torch.load(args.resume / "training.pt", map_location="cpu", weights_only=True)
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_step = state["step"]
        del state
    if args.steps <= start_step:
        raise ValueError("--steps must exceed the restored number of updates")
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    event("before", parameters=params, start_step=start_step, validation_rows=len(val))
    before = evaluate(model, val_rows, device, args)
    latents = {"before": sample(model, val_rows[0], device, args)} if args.sample_steps else {}
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    step = start_step
    for index in shuffled_indices(len(train_rows), args.seed, start_step, args.steps):
        for attempt in range(12):
            if in_backward:
                opt.squared_norm = 0.0
            else:
                opt.zero_grad(set_to_none=True)
            loss = flow_loss(
                model, train_rows[index], device, args.seed + 3_000_000 + step, null_text
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite training loss at update {step + 1}")
            scaler.scale(loss).backward()
            if in_backward:
                norm = torch.tensor(math.sqrt(opt.squared_norm))
                break
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), clip_norm or float("inf"), foreach=False
            )
            if not scaler.is_enabled() and not torch.isfinite(norm).item():
                raise FloatingPointError("Nonfinite gradients")
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
        else:
            raise FloatingPointError(f"Gradient overflow retries exhausted at update {step + 1}")
        step += 1
        event(
            "update",
            step=step,
            loss=loss.item(),
            grad_norm=norm.item(),
            scale=scaler.get_scale(),
            data_index=index,
        )
        if time.monotonic() - started >= args.time_limit_seconds:
            break
    elapsed = time.monotonic() - started
    host_peak = host_ram_peak_gb()
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    if in_backward:
        opt.close()
    else:
        opt.zero_grad(set_to_none=True)
    after = evaluate(model, val_rows, device, args)
    checkpoint = args.output / "checkpoint"
    stage = args.output / "checkpoint.partial"
    stage.mkdir()
    model.save_pretrained(stage / "denoiser", safe_serialization=True, max_shard_size="512MB")
    torch.save(
        {"step": step, "optimizer": opt.state_dict(), "scaler": scaler.state_dict()},
        stage / "training.pt",
    )
    write_json(stage / "identity.json", identity)
    stage.rename(checkpoint)
    del model, opt, loss, norm, scaler
    release()
    reloaded = SanaTransformer2DModel.from_pretrained(
        checkpoint / "denoiser", low_cpu_mem_usage=True, torch_dtype=dtype
    ).to(device)
    verified = evaluate(reloaded, val_rows, device, args)
    reload_delta = max(abs(a - b) for a, b in zip(verified["per_draw"], after["per_draw"]))
    if reload_delta > 1e-5:
        raise RuntimeError(f"Checkpoint reload changed validation MSE by {reload_delta}")
    if args.sample_steps:
        latents["after"] = sample(reloaded, val_rows[0], device, args)
    del reloaded
    release()
    if latents:
        vae = load_vae(snapshot, device, dtype=dtype)
        with torch.inference_mode():
            for name, z in latents.items():
                x = vae.decode(
                    z.to(device=device, dtype=vae.dtype) / float(vae.config.scaling_factor),
                    return_dict=False,
                )[0]
                if not x.isfinite().all().item():
                    raise FloatingPointError("Nonfinite decoded sample")
                rgb = (
                    ((x[0].float().clamp(-1, 1) + 1) * 127.5)
                    .round()
                    .byte()
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                Image.fromarray(rgb).save(args.output / f"{name}.png")
    receipt = {
        "method": "Full random-initialized Sana denoiser, frozen published DC-AE and Gemma 2",
        "model": REPO,
        "reference_revision": REV,
        "resolution": SIZE,
        "trainable_parameters": params,
        "optimizer": "torch.optim.Adafactor",
        "parameter_dtype": str(dtype),
        "gradient_clip_norm": clip_norm or None,
        "optimizer_in_backward": in_backward,
        "prepared_features": bool(feature_directory),
        "batch_size": 1,
        "learning_rate": args.lr,
        "start_step": start_step,
        "end_step": step,
        "requested_end_step": args.steps,
        "train_rows": len(train),
        "held_out_rows": len(val_rows),
        "validation_draws_per_row": args.val_draws,
        "held_out_mse_before": before,
        "held_out_mse_after": after,
        "reloaded_held_out_mse": verified,
        "reload_max_abs_delta": reload_delta,
        "sample_prompt": val[0][1],
        "sample_guidance": 1,
        "sample_euler_steps": args.sample_steps,
        "step_loop_seconds": elapsed,
        "updates_per_second": (step - start_step) / elapsed,
        "training_peak_allocated_bytes": peak,
        "host_rss_peak_through_training_bytes": round(host_peak * 1e9) if host_peak else None,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.processor(),
        "torch": str(torch.__version__),
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
    }
    write_json(args.output / "receipt.json", receipt)
    event(
        "complete",
        before=before["mean"],
        after=after["mean"],
        reload_delta=reload_delta,
        steps=step,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["train", "validation", "output"]:
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--cache-dir", type=Path, help="Reusable frozen features directory")
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write a source-verified prepared.json in the output directory and exit",
    )
    p.add_argument(
        "--snapshot",
        type=Path,
        help="Local pinned snapshot, otherwise fetch frozen frontends and denoiser config",
    )
    p.add_argument(
        "--resume", type=Path, help="Previous checkpoint directory. --steps is cumulative"
    )
    p.add_argument(
        "--prepared-features",
        type=Path,
        help="Directory with verified source/feature hashes in prepared.json",
    )
    p.add_argument(
        "--cpu-bfloat16",
        action="store_true",
        help="Use BF16 parameters, gradients and compute on a compatible CPU",
    )
    p.add_argument(
        "--optimizer-in-backward",
        action="store_true",
        help="Run Adafactor as each CPU gradient arrives, without global gradient clipping",
    )
    p.add_argument(
        "--clip-norm",
        type=float,
        help="Global gradient norm cap, zero to disable. Resident Adafactor defaults to 0.1",
    )
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument(
        "--sample-steps",
        type=int,
        default=10,
        help="Euler steps for paired before/after prompt. 0 disables image sampling",
    )
    p.add_argument("--val-draws", type=int, default=2)
    p.add_argument("--max-val", type=int, default=8)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument(
        "--time-limit-seconds",
        type=float,
        default=900,
        help="Update-loop budget in seconds, checked at step boundaries",
    )
    a = p.parse_args()
    if (
        min(a.steps, a.max_val, a.val_draws) < 1
        or a.sample_steps < 0
        or a.lr <= 0
        or a.time_limit_seconds <= 0
    ):
        p.error(
            "Provide positive counts, lr and time budget and a nonnegative number of sampling steps"
        )
    if a.cache_dir is None:
        a.cache_dir = a.output / "features"
    run(a)


if __name__ == "__main__":
    main()
