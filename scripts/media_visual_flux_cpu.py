"""Qualify all FLUX.2 Klein Base 4B layers from the pinned BF16 Hub tensor map on CPU.

Use 'prepare' from media_visual_pretrained_slice.py for VAE features and
media_visual_flux_text.py for native Qwen3 taps before running train and sample.
fetch supports resumable ranged requests and an optional shared-disk reserve.
"""

import argparse
import concurrent.futures as futures
import fcntl
import gc
import hashlib
import json
import os
import random
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLFlux2,
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps
from media_visual_pretrained_slice import component, range_bytes, train_arms
from media_visual_qualification import CHECKPOINTS, atomic_json, digest, finite, velocity
from peft import LoraConfig, set_peft_model_state_dict
from PIL import Image, ImageOps
from safetensors.torch import load_file

from poros.diffusion.stream import execution

MODEL, REVISION = CHECKPOINTS["flux"]
ROOT = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
SIZE = 7751109744
SHA256 = "e109674697ffa1a3983126e32512f5428a9442bd8df59f9c95566ee90a473bb6"


def fetch(args):
    dest = args.weights
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.is_file() and dest.stat().st_size == SIZE and digest(dest) == SHA256:
        print("Verified previously downloaded checkpoint", flush=True)
        return
    temp = dest.with_suffix(".partial")
    mark = dest.with_suffix(".ranges.json")
    with temp.open("ab+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.truncate(SIZE)
    block = 32 * 1024**2
    ranges = list(range(0, SIZE, block))
    complete = set(json.loads(mark.read_text())) if mark.exists() else set()
    url = ROOT + "/transformer/diffusion_pytorch_model.safetensors"
    with temp.open("r+b", buffering=0) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for i in range(0, len(ranges), args.workers):
            starts = [r for r in ranges[i : i + args.workers] if r not in complete]
            if not starts:
                continue
            needed = sum(min(SIZE - r, block) for r in starts)
            while shutil.disk_usage(dest.parent).free < args.reserve_gib * 1024**3 + needed:
                time.sleep(10)

            def part(r):
                data = range_bytes(url, r, min(SIZE, r + block))
                if os.pwrite(f.fileno(), data, r) != len(data):
                    raise OSError("Short checkpoint write")
                return r

            with futures.ThreadPoolExecutor(args.workers) as executor:
                for r in executor.map(part, starts):
                    complete.add(r)
            f.flush()
            os.fsync(f.fileno())
            atomic_json(mark, sorted(complete))
            print(f"Verified transfer ranges {len(complete)}/{len(ranges)}", flush=True)
    if digest(temp) != SHA256:
        raise ValueError("Checkpoint digest did not match its pinned publisher LFS SHA256")
    temp.replace(dest)
    mark.unlink(missing_ok=True)
    print(f"Downloaded full native checkpoint {SHA256}", flush=True)


def full_model(args):
    if args.weights.stat().st_size != SIZE or digest(args.weights) != SHA256:
        raise ValueError("Wrong published checkpoint")
    with urllib.request.urlopen(ROOT + "/transformer/config.json", timeout=60) as r:
        cfg = json.load(r)
    with init_empty_weights(include_buffers=False):
        net = Flux2Transformer2DModel.from_config(cfg)
    weights = load_file(str(args.weights))
    net.load_state_dict(weights, assign=True, strict=True)
    source = {
        "revision": REVISION,
        "sha256": SHA256,
        "tensors": len(weights),
        "native_parameters_loaded": sum(v.numel() for v in weights.values()),
        "dual_blocks": len(net.transformer_blocks),
        "single_blocks": len(net.single_transformer_blocks),
    }
    return net, source


@torch.no_grad()
def sample(args):
    receipt = json.loads((args.output / "full-result.json").read_text())
    if "streamed" not in receipt["arms"]:
        raise ValueError("Need completed full-checkpoint arm")
    index = receipt["features"]
    row = index["rows"]["test"][args.row]
    shape = tuple(row["latent_shape"])
    net, source = full_model(args)
    arm = args.output / "streamed"
    net.requires_grad_(False)
    net.add_adapter(LoraConfig.from_pretrained(arm))
    net.eval()
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    def txt(s):
        return load_file(
            str(args.text_features / (hashlib.sha256(s.encode()).hexdigest() + ".safetensors"))
        )["text"]

    prompt = args.prompt if args.prompt is not None else row["caption"]
    cond = torch.cat([txt(""), txt(prompt)], dim=0)
    config = json.load(
        urllib.request.urlopen(ROOT + "/scheduler/scheduler_config.json", timeout=60)
    )
    init = torch.randn(
        shape, generator=torch.Generator().manual_seed(args.sample_seed), dtype=torch.float32
    ).bfloat16()
    src_feature = args.output / row["feature"]
    if digest(src_feature) != row["latent_sha256"]:
        raise ValueError("Changed test latent")
    clean = load_file(str(src_feature))["clean"]
    latents = {}
    for label in ("base", "adapted"):
        if label == "adapted":
            set_peft_model_state_dict(net, load_file(str(arm / "adapter_model.safetensors")))
        schedule = FlowMatchEulerDiscreteScheduler.from_config(config)
        mu = compute_empirical_mu(shape[-1] * shape[-2], args.denoising_steps)
        ts, _ = retrieve_timesteps(
            schedule,
            args.denoising_steps,
            torch.device("cpu"),
            sigmas=np.linspace(1, 1 / args.denoising_steps, args.denoising_steps),
            mu=mu,
        )
        schedule.set_begin_index(0)
        x = init.clone()
        restoration_start = int((schedule.sigmas[:-1] - 0.5).abs().argmin())
        with execution(net, torch.device("cpu"), True):
            for i, t in enumerate(ts):
                if i == restoration_start:
                    sigma = schedule.sigmas[i].float()
                    noised = ((1 - sigma) * clean.float() + sigma * init.float()).to(init.dtype)
                    x = torch.cat([x, noised], dim=0)
                batch = x.shape[0]
                # One sweep through mmap-backed weights serves both classifier-free branches.
                v = velocity(
                    net,
                    "flux",
                    x.repeat(2, 1, 1, 1),
                    cond.repeat_interleave(batch, dim=0),
                    (t / 1000).expand(2 * batch),
                    False,
                )
                uncond, pos = v.chunk(2, dim=0)
                pred = uncond + args.guidance * (pos - uncond)
                x = schedule.step(pred, t, x, return_dict=False)[0].to(init.dtype)
                print(f"{label} denoise {i + 1}/{len(ts)}", flush=True)
        latents[label] = x.float().cpu()
    del net
    gc.collect()
    vae, _ = component(
        args,
        "vae",
        AutoencoderKLFlux2,
        lambda k: k.startswith(("decoder.", "post_quant_conv.", "bn.")),
    )
    where = args.output / "blind-samples"
    if args.prompt is not None or args.row != 0:
        prompt_id = hashlib.sha256(prompt.encode()).hexdigest()[:12]
        where = args.output / f"blind-samples-row{args.row}-{prompt_id}-seed{args.sample_seed}"
    where.mkdir(exist_ok=True)
    order = ["A", "B"]
    random.Random(args.blind_seed).shuffle(order)
    key = {}
    with Image.open(row["path"]) as original:
        reference = ImageOps.fit(
            original.convert("RGB"),
            (index["width"], index["height"]),
            method=Image.Resampling.LANCZOS,
        )
    reference.save(where / "heldout-reference.png")
    target = np.asarray(reference, dtype=np.float32)
    for (arm, samples), name in zip(latents.items(), order, strict=True):
        key[name] = {"arm": arm}
        for j, z in enumerate(samples.split(1)):
            z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
            z = Flux2KleinPipeline._unpatchify_latents(z + vae.bn.running_mean.view(1, -1, 1, 1))
            rgb = finite(vae.eval().decode(z, return_dict=False)[0][0].float(), "decoded RGB")
            rgb = ((rgb.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
            mode = "generated" if j == 0 else "restored"
            path = where / f"{mode}-{name}.png"
            Image.fromarray(rgb).save(path)
            key[name][mode] = {"sha256": digest(path)}
            if mode == "restored":
                mse = float(np.mean((rgb.astype(np.float32) - target) ** 2))
                key[name][mode]["psnr_db"] = 10 * np.log10(255**2 / max(mse, 1e-12))
    atomic_json(where / "key.json", key)
    atomic_json(
        where / "sample.json",
        {
            "source": source,
            "checkpoint": MODEL,
            "seed": args.sample_seed,
            "guidance": args.guidance,
            "denoising_steps": args.denoising_steps,
            "native_scheduler": config,
            "prompt": prompt,
            "test_caption": row["caption"],
            "test_source_sha256": row["sha256"],
            "geometry": list(shape),
            "heldout_restoration_start_sigma": float(schedule.sigmas[restoration_start]),
            "heldout_restoration_start_step": restoration_start,
            "blind_ids": ["A", "B"],
        },
    )


def main(args):
    args.model = "flux"
    if args.stage == "fetch":
        return fetch(args)
    meta = json.loads((args.text_features / "text.json").read_text())
    if (meta["repo"], meta["revision"], meta["layers"]) != (MODEL, REVISION, [9, 18, 27]):
        raise ValueError("Need the native Qwen3 hidden states from this base")
    if args.stage == "sample":
        return sample(args)
    features = json.loads((args.output / "features.json").read_text())
    if features["model"] != "flux":
        raise ValueError("Need FLUX VAE features")
    net, source = full_model(args)
    print(json.dumps(source), flush=True)
    train_arms(args, net, source, features, full=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "train", "sample"])
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--text-features", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reserve-gib", type=float, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=27)
    p.add_argument("--sample-seed", type=int, default=48231)
    p.add_argument("--blind-seed", type=int, default=1907)
    p.add_argument("--denoising-steps", type=int, default=16)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--row", type=int, default=0)
    p.add_argument("--prompt", help="Held-out prompt encoded by the text stage")
    a = p.parse_args()
    a.download_workers = a.workers
    torch.set_num_threads(a.threads)
    main(a)
