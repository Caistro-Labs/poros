"""Render a fixed held-out prompt with the same noise before and after LoRA training."""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import torch
from diffusers import AutoencoderKLFlux2, AutoencoderKLWan, Flux2KleinPipeline
from media_visual_qualification import (
    CHECKPOINTS,
    atomic_json,
    denoiser,
    digest,
    finite,
    get_files,
    velocity,
    visual_execution,
)
from PIL import Image
from safetensors.torch import load_file


@torch.no_grad()
def render(net, model, feature, empty, args, conditioned):
    clean, cond = [feature[k].to("cuda") for k in ("clean", "text")]
    empty = empty.to("cuda")
    gen = torch.Generator("cpu").manual_seed(args.seed)
    shape = list(clean.shape)
    if args.height is not None:
        shape[-2:] = [args.height // 16, args.width // 16]
    sample = torch.randn(shape, generator=gen, dtype=torch.float32).to(clean.device)
    sigmas = torch.linspace(1, 0, args.denoising_steps + 1)
    sigmas = args.shift * sigmas / (1 + (args.shift - 1) * sigmas)
    for i in range(args.denoising_steps):
        s = sigmas[i : i + 1].to(clean.device)
        if conditioned:
            sample[:, :, :1] = feature["first_frame"].to(clean.device).float()
        x = sample.to(clean.dtype)
        positive = velocity(net, model, x, cond, s, conditioned).float()
        if args.cfg != 1:
            negative = velocity(net, model, x, empty, s, conditioned).float()
            positive = negative + args.cfg * (positive - negative)
        sample = sample + (sigmas[i + 1] - sigmas[i]).item() * positive
    if conditioned:
        sample[:, :, :1] = feature["first_frame"].to(clean.device).float()
    return finite(sample, "generated latent").cpu()


def main():
    from peft import set_peft_model_state_dict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CHECKPOINTS)
    parser.add_argument("--output", type=Path, required=True, help="Qualification run directory")
    parser.add_argument("--arm", choices=["resident", "streamed"], default="streamed")
    parser.add_argument(
        "--placement",
        choices=["resident", "streamed"],
        help="Inference placement; defaults to the training arm",
    )
    parser.add_argument(
        "--resident-blocks",
        type=int,
        default=0,
        help="Blocks kept on GPU during streamed inference",
    )
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seed", type=int, default=48231)
    parser.add_argument("--denoising-steps", type=int, default=28)
    parser.add_argument("--cfg", type=float, default=4.0)
    parser.add_argument("--shift", type=float, default=3.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--prompt", help="New FLUX prompt previously encoded by the text stage")
    parser.add_argument("--text-features", type=Path, help="Native FLUX text stage directory")
    parser.add_argument("--height", type=int, help="FLUX text-to-image generation height")
    parser.add_argument("--width", type=int, help="FLUX text-to-image generation width")
    args = parser.parse_args()
    placement = args.placement or args.arm
    if args.resident_blocks < 0 or (args.resident_blocks and placement != "streamed"):
        parser.error("--resident-blocks requires streamed inference and a nonnegative count")
    if (args.prompt is None) != (args.text_features is None):
        parser.error("Provide both --prompt and --text-features")
    if (args.height is None) != (args.width is None):
        parser.error("Provide both --height and --width")
    if args.model != "flux" and (args.prompt is not None or args.height is not None):
        parser.error("Custom prompt and resolution apply to FLUX text-to-image")
    if args.height is not None and (
        min(args.height, args.width) < 16 or args.height % 16 or args.width % 16
    ):
        parser.error("FLUX dimensions must be positive multiples of 16")
    if min(args.denoising_steps, args.fps, args.shift) <= 0 or not math.isfinite(args.cfg):
        parser.error("Invalid sampler settings")
    arm = args.output / args.arm
    receipt = json.loads((arm / "receipt.json").read_text())
    cache = args.output / "features"
    if receipt["features_sha256"] != digest(cache / "index.json") or tuple(
        CHECKPOINTS[args.model]
    ) != (receipt["model"], receipt["revision"]):
        raise ValueError("Features or model do not match this adapter")
    index = json.loads((cache / "index.json").read_text())
    rows = index["rows"].get(args.split, [])
    if not 0 <= args.row < len(rows):
        parser.error(f"No prepared {args.split} row at index {args.row}")
    row = rows[args.row]
    empty = cache / "unconditional.safetensors"
    adapter = arm / "adapter_model.safetensors"
    if (
        digest(empty) != index["unconditional_sha256"]
        or digest(adapter) != receipt["adapter_sha256"]
    ):
        raise ValueError("Adapter or unconditional cache failed checksum")
    feature_path = cache / row["feature"]
    if digest(feature_path) != row["feature_sha256"]:
        raise ValueError("Held-out features failed checksum")
    feature = load_file(str(feature_path))
    empty = load_file(str(empty))["text"]
    prompt_feature_sha = None
    if args.prompt is not None:
        provenance = json.loads((args.text_features / "text.json").read_text())
        if (provenance["repo"], provenance["revision"]) != CHECKPOINTS[
            "flux"
        ] or args.prompt not in provenance["captions"]:
            raise ValueError("Prompt or checkpoint absent from text feature provenance")
        prompt_id = hashlib.sha256(args.prompt.encode()).hexdigest()
        cached_prompt = args.text_features / (prompt_id + ".safetensors")
        embedding = finite(load_file(str(cached_prompt))["text"], "held-out prompt")
        if embedding.shape != feature["text"].shape:
            raise ValueError(
                "Native prompt token or channel geometry differs from prepared features"
            )
        feature["text"] = embedding.to(feature["text"].dtype)
        prompt_feature_sha = digest(cached_prompt)
    args.rank = receipt["rank"]
    net = denoiser(args).eval()
    device = torch.device("cuda:0")
    streamed = placement == "streamed"
    frames = {}
    for label in ("base", "adapted"):
        if label == "adapted":
            set_peft_model_state_dict(net, load_file(str(adapter)), adapter_name="default")
        with visual_execution(net, device, streamed, args.resident_blocks):
            frames[label] = render(net, args.model, feature, empty, args, receipt["first_frame"])
    del net
    gc.collect()
    torch.cuda.empty_cache()
    root = get_files(args.model, ("vae",))
    cls = AutoencoderKLFlux2 if args.model == "flux" else AutoencoderKLWan
    vae = cls.from_pretrained(root / "vae", torch_dtype=torch.float32).eval().to(device)
    if index.get("vae_tiled"):
        vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )
    destination = arm / f"samples-{args.split}-{args.row}-seed-{args.seed}"
    if args.prompt is not None:
        destination = destination.with_name(destination.name + "-" + prompt_id[:12])
    if args.height is not None:
        destination = destination.with_name(destination.name + f"-{args.height}x{args.width}")
    if placement != args.arm or args.resident_blocks:
        destination = destination.with_name(
            destination.name + f"-{placement}-{args.resident_blocks}"
        )
    destination.mkdir(exist_ok=True)
    media = {}
    with torch.no_grad():
        for label, z in frames.items():
            z = z.to(device)
            if args.model == "flux":
                z = z * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
                z = Flux2KleinPipeline._unpatchify_latents(
                    z + vae.bn.running_mean.view(1, -1, 1, 1)
                )
            else:
                mean = z.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
                z = z * z.new_tensor(vae.config.latents_std).view_as(mean) + mean
            pixels = finite(vae.decode(z, return_dict=False)[0][0], "decoded sample")
            pixels = ((pixels.float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
            if args.model == "flux":
                path = destination / f"{label}.png"
                Image.fromarray(pixels.permute(1, 2, 0).numpy()).save(path)
            else:
                import imageio.v2 as iio

                path = destination / f"{label}.mp4"
                iio.mimwrite(
                    path, pixels.permute(1, 2, 3, 0).numpy(), fps=args.fps, macro_block_size=1
                )
            media[label] = {"name": path.name, "sha256": digest(path)}
    metadata = {
        "model": receipt["model"],
        "revision": receipt["revision"],
        "adapter_sha256": digest(adapter),
        "input_source_sha256": row["sha256"],
        "held_out_caption": row["caption"],
        "generation_prompt": args.prompt if args.prompt is not None else row["caption"],
        "prompt_feature_sha256": prompt_feature_sha,
        "height": args.height
        if args.height is not None
        else index.get("height", index.get("size")),
        "width": args.width if args.width is not None else index.get("width", index.get("size")),
        "training_arm": args.arm,
        "inference_placement": placement,
        "resident_blocks": args.resident_blocks,
        "split": args.split,
        "seed": args.seed,
        "denoising_steps": args.denoising_steps,
        "cfg": args.cfg,
        "flow_shift": args.shift,
        "solver": "first-order flow Euler",
        "first_frame_conditioned": receipt["first_frame"],
        "media": media,
    }
    atomic_json(destination / "samples.json", metadata)
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
