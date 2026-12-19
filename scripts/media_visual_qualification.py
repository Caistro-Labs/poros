"""Qualify the full FLUX.2 Klein Base 4B or Wan2.2 TI2V 5B denoiser on real media.

Run each stage in a fresh process. Each arm uses the same frozen, on-disk
conditioning, deterministic row/noise schedule, adapter initialization and optimizer.
The default Wan task is text-to-video. --first-frame enables image-to-video on
the same checkpoint by replacing the first latent and masking its prediction loss.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors.torch import load_file, save_file

CHECKPOINTS = {
    "flux": ("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d"),
    "wan": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", "b8fff7315c768468a5333511427288870b2e9635"),
}


def atomic_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def media_rows(manifest, kind, count):
    rows = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        path = manifest.parent / entry[kind]
        caption = entry["caption"].strip()
        if not caption:
            raise ValueError(f"Empty caption in {manifest}")
        rows.append({"path": str(path.resolve()), "caption": caption, "sha256": digest(path)})
        if len(rows) == count:
            break
    if not rows:
        raise ValueError(f"No {kind} rows in {manifest}")
    return rows


def pixels(row, args):
    def resized(image):
        image = ImageOps.fit(
            ImageOps.exif_transpose(image).convert("RGB"), (args.width, args.height),
            method=Image.Resampling.LANCZOS,
        )
        return (
            torch.from_numpy(np.asarray(image).copy())
            .permute(2, 0, 1)
            .float()
            .div_(127.5)
            .sub_(1.0)
        )

    if args.model == "flux":
        with Image.open(row["path"]) as im:
            return resized(im)[None]

    import imageio.v3 as iio

    frames = []
    fps = getattr(args, "fps", None)
    decode = {"output_params": ["-vf", f"fps={fps}"]} if fps else {}
    for frame in iio.imiter(row["path"], plugin="FFMPEG", **decode):
        frames.append(resized(Image.fromarray(frame)))
        if len(frames) == args.frames:
            break
    if len(frames) != args.frames:
        raise ValueError(
            f"Need {args.frames} successive frames in {row['path']}"
            f"{f' at {fps} fps' if fps else ''}, read {len(frames)}"
        )
    return torch.stack(frames, dim=1)[None]


def get_files(model, folders):
    from huggingface_hub import snapshot_download

    repo, revision = CHECKPOINTS[model]
    folder = snapshot_download(
        repo_id=repo, revision=revision, allow_patterns=[f"{f}/*" for f in folders]
    )
    return Path(folder)


def finite(tensor, name):
    if not torch.isfinite(tensor).all().item():
        raise FloatingPointError(f"Nonfinite tensor in {name}")
    return tensor


def encode_pixels(vae, family, pixels, dtype):
    latent = vae.encode(pixels).latent_dist.mode()
    if family == "flux":
        from diffusers import Flux2KleinPipeline

        latent = Flux2KleinPipeline._patchify_latents(latent)
        latent = (latent - vae.bn.running_mean.view(1, -1, 1, 1)) / torch.sqrt(
            vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
        )
        return {"clean": finite(latent.to(dtype), "VAE").cpu().contiguous()}
    mean = latent.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = latent.new_tensor(vae.config.latents_std).view_as(mean)
    # The condition is encoded from the first RGB frame alone, without future-frame leakage.
    first = vae.encode(pixels[:, :, :1]).latent_dist.mode()
    return {
        "clean": finite(((latent - mean) / std).to(dtype), "VAE").cpu().contiguous(),
        "first_frame": finite(((first - mean) / std).to(dtype), "first frame").cpu().contiguous(),
    }


def encode_text(encoder, tokenizer, family, prompt, device, text_tokens):
    if family == "flux":
        from diffusers import Flux2KleinPipeline

        emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(
            encoder, tokenizer, prompt, device=device, max_sequence_length=text_tokens
        )
    else:
        from types import SimpleNamespace

        from diffusers import WanPipeline

        component = SimpleNamespace(tokenizer=tokenizer, text_encoder=encoder)
        emb = WanPipeline._get_t5_prompt_embeds(
            component, prompt, device=device, dtype=encoder.dtype, max_sequence_length=text_tokens
        )
    return finite(emb, "text encoder").cpu().contiguous()


def prepare(args, cache):
    from diffusers import AutoencoderKLFlux2, AutoencoderKLWan
    from transformers import AutoTokenizer, Qwen3ForCausalLM, UMT5EncoderModel

    if not args.train or not args.val:
        raise ValueError("prepare needs --train and --val JSONL manifests")
    media = "image" if args.model == "flux" else "video"
    rows = {
        "train": media_rows(args.train, media, args.train_rows),
        "val": media_rows(args.val, media, args.val_rows),
    }
    if args.test:
        rows["test"] = media_rows(args.test, media, args.test_rows)
    seen_media = set()
    for split, group in rows.items():
        hashes = {row["sha256"] for row in group}
        if seen_media & hashes:
            raise ValueError(f"Media in {split} overlaps an earlier split by content")
        seen_media.update(hashes)
    model_id, revision = CHECKPOINTS[args.model]
    metadata = {
        "model": model_id,
        "revision": revision,
        "height": args.height,
        "width": args.width,
        "resize_crop": "PIL ImageOps.fit Lanczos proportional center crop",
        "frames": args.frames if media == "video" else 1,
        "max_text_tokens": args.text_tokens,
        "rows": rows,
        "manifest_sha256": [digest(path) for path in (args.train, args.val, args.test) if path],
        "posterior": "mode",
        "vae_dtype": "float32",
        "text_dtype": "float16",
    }
    root = get_files(args.model, ("vae", "text_encoder", "tokenizer"))
    device = torch.device("cuda")
    vae_cls = AutoencoderKLFlux2 if media == "image" else AutoencoderKLWan
    print(f"Loading {vae_cls.__name__}", flush=True)
    vae = vae_cls.from_pretrained(root / "vae", torch_dtype=torch.float32).eval().to(device)
    metadata["vae_tiled"] = media == "video" and max(args.width, args.height) > 512
    if metadata["vae_tiled"]:
        vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )
    features = {}
    with torch.no_grad():
        for split, group in rows.items():
            for i, row in enumerate(group):
                sample = pixels(row, args).to(device)
                features[split, i] = encode_pixels(vae, args.model, sample, torch.float16)

    del vae, sample
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
    encoder_cls = Qwen3ForCausalLM if media == "image" else UMT5EncoderModel
    print(f"Loading {encoder_cls.__name__}", flush=True)
    encoder = encoder_cls.from_pretrained(
        root / "text_encoder", torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True
    ).eval()

    @torch.no_grad()
    def encode(prompt):
        return encode_text(encoder, tokenizer, args.model, prompt, device, args.text_tokens)

    empty_path = cache / "unconditional.safetensors"
    save_file({"text": encode("")}, str(empty_path))
    metadata["unconditional_sha256"] = digest(empty_path)
    seen = {}
    for split, group in rows.items():
        for i, row in enumerate(group):
            prompt = row["caption"]
            if prompt not in seen:
                seen[prompt] = encode(prompt)
            value = features[split, i]
            value["text"] = seen[prompt]
            name = f"{split}-{i:05}.safetensors"
            save_file({k: v.contiguous() for k, v in value.items()}, str(cache / name))
            row["feature"] = name
            row["feature_sha256"] = digest(cache / name)
    atomic_json(cache / "index.json", metadata)
    print(f"Prepared {len(features)} examples for {model_id}", flush=True)


@contextmanager
def training_math(strict):
    """Make the resident/streamed parity diagnostic reproducible from the CLI."""
    if not strict:
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    matmul = torch.backends.cuda.matmul
    old_fp16, old_tf32 = matmul.allow_fp16_reduced_precision_reduction, matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_cache = torch.is_autocast_cache_enabled()
    old_algos = torch.get_deterministic_debug_mode()
    old_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.set_autocast_cache_enabled(False)
        matmul.allow_fp16_reduced_precision_reduction = False
        matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.set_deterministic_debug_mode(old_algos)
        torch.set_autocast_cache_enabled(old_cache)
        matmul.allow_fp16_reduced_precision_reduction = old_fp16
        matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn
        if old_workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_workspace


def visual_execution(model, device, streamed, resident_blocks=0):
    """Stage weights from their published mappings and retain native FP32 exceptions."""
    from poros.diffusion.stream import execution

    dtype = getattr(model, "_poros_transfer_dtype", None)
    keep = set(getattr(model, "_keep_in_fp32_modules", None) or ())
    if dtype is not None and not streamed:
        for name, p in model.named_parameters():
            if not p.requires_grad:
                target = torch.float32 if keep.intersection(name.split(".")) else dtype
                p.data = p.detach().to(device=device, dtype=target)
    return execution(
        model,
        device,
        streamed,
        stage_dtype=dtype,
        resident_modules=keep,
        resident_blocks=resident_blocks,
    )


def denoiser(args, *, root=None, dtype=torch.float16):
    from accelerate import init_empty_weights
    from diffusers import Flux2Transformer2DModel, WanTransformer3DModel
    from peft import LoraConfig
    from safetensors import safe_open

    model_cls = Flux2Transformer2DModel if args.model == "flux" else WanTransformer3DModel
    root = (root or get_files(args.model, ("transformer",))) / "transformer"
    with init_empty_weights(include_buffers=False):
        net = model_cls.from_config(model_cls.load_config(root))
    tensors = {}
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as weights:
            for name in weights.keys():
                tensors[name] = weights.get_tensor(name)
    net.load_state_dict(tensors, assign=True, strict=True)
    del tensors
    net.requires_grad_(False)
    net._poros_transfer_dtype = dtype
    fp32 = set(getattr(net, "_keep_in_fp32_modules", None) or ())
    for name, parameter in net.named_parameters():
        # FP32 normalization and modulation tensors stay resident. Frozen stage matrices
        # retain their original source mapping until a forward or backward needs them.
        if fp32.intersection(name.split(".")):
            parameter.data = parameter.detach().float()
        elif not name.startswith(("transformer_blocks.", "single_transformer_blocks.", "blocks.")):
            parameter.data = parameter.detach().to(dtype)
    targets = ["to_q", "to_k", "to_v", "to_out.0"]
    if args.model == "flux":
        targets.extend(
            ["to_qkv_mlp_proj"]
            + [
                f"single_transformer_blocks.{i}.attn.to_out"
                for i in range(len(net.single_transformer_blocks))
            ]
        )
    else:
        targets.extend(["ffn.net.0.proj", "ffn.net.2"])
    net.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            target_modules=targets,
            lora_dropout=0.0,
            init_lora_weights="gaussian",
        )
    )
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net


def velocity(net, model, xt, text, sigma, first_frame):
    with torch.autocast(xt.device.type, torch.float16, enabled=xt.device.type == "cuda"):
        if model == "flux":
            from diffusers import Flux2KleinPipeline as pipe

            b, c, h, w = xt.shape
            pred = net(
                hidden_states=pipe._pack_latents(xt),
                timestep=sigma,
                guidance=None,
                encoder_hidden_states=text,
                img_ids=pipe._prepare_latent_ids(xt).to(xt.device),
                txt_ids=pipe._prepare_text_ids(text).to(xt.device),
                return_dict=False,
            )[0]
            return pred.transpose(1, 2).reshape(b, c, h, w)
        b, _, f, h, w = xt.shape
        t = (1000 * sigma).expand(b, f, h // 2, w // 2).clone()
        if first_frame:
            t[:, :1] = 0
        return net(
            hidden_states=xt,
            timestep=t.reshape(b, -1),
            encoder_hidden_states=text,
            return_dict=False,
        )[0]


def objective(net, model, features, seed, first_frame, device="cuda"):
    clean, text = (features[k].to(device) for k in ("clean", "text"))
    gen = torch.Generator("cpu").manual_seed(seed)
    # Uniform continuous flow-time baseline, shared by both arms. Avoid a zero-noise endpoint.
    sigma = torch.rand(1, generator=gen).clamp_(0.001, 0.999).to(device)
    noise = torch.randn(clean.shape, generator=gen, dtype=torch.float32).to(clean)
    xt = (1 - sigma.to(clean)) * clean + sigma.to(clean) * noise
    target = noise - clean
    if first_frame:
        xt[:, :, :1] = features["first_frame"].to(clean)
    pred = velocity(net, model, xt, text, sigma, first_frame)
    if first_frame:
        pred, target = pred[:, :, 1:], target[:, :, 1:]
    return finite(torch.nn.functional.mse_loss(pred.float(), target.float()), "flow loss")


def adapter_state(model):
    from peft import get_peft_model_state_dict

    return {
        k: t.detach().cpu().contiguous().clone()
        for k, t in get_peft_model_state_dict(model, save_embedding_layers=False).items()
    }


def arm(args, arm_dir):
    import importlib.metadata
    import resource

    from peft import set_peft_model_state_dict

    cache = args.output / "features"
    index = json.loads((cache / "index.json").read_text())
    model_id, revision = CHECKPOINTS[args.model]
    if (index["model"], index["revision"]) != (model_id, revision):
        raise ValueError("Feature cache belongs to another checkpoint")
    if args.first_frame and (args.model != "wan" or index["frames"] < 5):
        raise ValueError("First-frame conditioning needs Wan with at least five frames")
    data = {}
    for split, group in index["rows"].items():
        data[split] = []
        for row in group:
            path = cache / row["feature"]
            if digest(path) != row["feature_sha256"]:
                raise ValueError(f"Feature hash mismatch in {path}")
            data[split].append(load_file(str(path)))
    torch.manual_seed(args.seed)
    print("Loading full denoiser", flush=True)
    load_started = time.perf_counter()
    model = denoiser(args)
    model_build_seconds = time.perf_counter() - load_started
    # Keep LoRA initialization independent of any upstream model-construction RNG.
    initial = adapter_state(model)
    initial_hash = hashlib.sha256()
    for name in sorted(initial):
        initial_hash.update(name.encode())
        initial_hash.update(memoryview(initial[name].numpy()).cast("B"))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    device = torch.device("cuda:0")
    streamed = args.stage == "streamed"
    model.train()
    resident_blocks = getattr(args, "resident_blocks", 0)
    result = {
        "model": model_id,
        "revision": revision,
        "stage": args.stage,
        "features_sha256": digest(cache / "index.json"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "adapter_parameters": sum(p.numel() for p in params),
        "rank": args.rank,
        "initial_adapter_sha256": initial_hash.hexdigest(),
        "model_build_seconds": model_build_seconds,
        "strict_math": getattr(args, "strict_math", False),
        "weight_loading": "cast on transfer from published mmap"
        if getattr(model, "_poros_transfer_dtype", None)
        else "precision-specific disk cache",
        "loss_scale": args.loss_scale,
        "lr": args.lr,
        "seed": args.seed,
        "steps": args.steps,
        "first_frame": args.first_frame,
        "first_frame_source": "separately encoded initial RGB frame" if args.first_frame else None,
        "height": index.get("height", index.get("size")),
        "width": index.get("width", index.get("size")),
        "frames": index["frames"],
        "max_text_tokens": index["max_text_tokens"],
        "schedule": "continuous uniform flow, velocity noise minus clean",
        "train_rows": len(data["train"]),
        "val_rows": len(data["val"]),
        "gpu": torch.cuda.get_device_name(),
        "versions": {
            p: importlib.metadata.version(p) for p in ("torch", "diffusers", "peft", "transformers")
        },
        "optimizer": "AdamW",
        "trainable_dtype": "float32",
        "base_dtype": "float16 with model-declared fp32 exceptions",
        "steps_log": [],
    }

    def evaluate():
        with torch.no_grad():
            return [
                objective(model, args.model, x, args.seed + 100000 + i, args.first_frame).item()
                for i, x in enumerate(data["val"])
            ]

    # Align rematerialization granularity with the native Diffusers block checkpoint switch.
    if not streamed:
        model.enable_gradient_checkpointing()
    torch.cuda.reset_peak_memory_stats()
    print(f"Running {args.stage} with {len(params)} trainable tensors", flush=True)
    with visual_execution(model, device, streamed, resident_blocks) as manager:
        result["held_out_base_mse"] = evaluate()
        for step in range(args.steps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = objective(
                model,
                args.model,
                data["train"][step % len(data["train"])],
                args.seed + step + 1,
                args.first_frame,
            )
            # FP32 master adapters, with scaled gradients through the frozen FP16 base.
            (loss * args.loss_scale).backward()
            for param in params:
                if param.grad is not None:
                    param.grad.div_(args.loss_scale)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                params, max_norm=1.0, error_if_nonfinite=True
            ).item()
            if grad_norm == 0:
                raise RuntimeError("No gradient reached the adapter")
            optimizer.step()
            torch.cuda.synchronize()
            log = {
                "step": step + 1,
                "flow_mse": loss.item(),
                "grad_norm": grad_norm,
                "seconds": time.perf_counter() - start,
            }
            print(json.dumps(log), flush=True)
            result["steps_log"].append(log)
        result["held_out_adapter_mse"] = evaluate()
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        result["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        if manager:
            result["resident_block_ids"] = sorted(manager.resident_block_ids)
            result["block_count"] = manager.num_blocks
            result["host_to_device_bytes"] = manager.h2d_bytes_total
    state = adapter_state(model)
    delta = max((v - initial[k]).abs().max().item() for k, v in state.items())
    if not math.isfinite(delta) or delta == 0:
        raise RuntimeError("Adapter update did not change weights")
    result["adapter_max_update"] = delta
    model.peft_config["default"].save_pretrained(arm_dir)
    path = arm_dir / "adapter_model.safetensors"
    save_file(state, str(path))
    result["adapter_sha256"] = digest(path)
    # Restore into a clean adapter over the same exact base; validate names through
    # PEFT and require its held-out predictions to match the just-trained model.
    model.delete_adapters("default")
    from peft import LoraConfig

    model.add_adapter(LoraConfig.from_pretrained(arm_dir))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    set_peft_model_state_dict(model, load_file(str(path)), adapter_name="default")
    restored = adapter_state(model)
    if state.keys() != restored.keys() or any(
        not torch.equal(v, restored[k]) for k, v in state.items()
    ):
        raise RuntimeError("Reloaded adapter tensors differ")
    with visual_execution(model, device, streamed, resident_blocks):
        result["held_out_reload_mse"] = evaluate()
    if not np.allclose(
        result["held_out_adapter_mse"], result["held_out_reload_mse"], rtol=1e-5, atol=1e-7
    ):
        raise RuntimeError("Reload changed held-out losses")
    result["process_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    atomic_json(arm_dir / "receipt.json", result)
    print(json.dumps(result), flush=True)


def compare(args):
    arms = [
        json.loads((args.output / s / "receipt.json").read_text()) for s in ("resident", "streamed")
    ]
    a, b = arms
    if a.get("strict_math", False) != b.get("strict_math", False):
        raise ValueError("The arms used different training math profiles")
    for key in (
        "model",
        "revision",
        "features_sha256",
        "initial_adapter_sha256",
        "loss_scale",
        "steps",
        "seed",
        "lr",
        "rank",
        "first_frame",
        "versions",
        "max_text_tokens",
        "frames",
        "height",
        "width",
        "gpu",
        "schedule",
        "parameters",
        "adapter_parameters",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Mismatched arms: {key}")
    weights = [
        load_file(str(args.output / s / "adapter_model.safetensors"))
        for s in ("resident", "streamed")
    ]
    if weights[0].keys() != weights[1].keys():
        raise ValueError("Mismatched exported tensor names")
    max_delta = max((t - weights[1][k]).abs().max().item() for k, t in weights[0].items())
    total_a, total_b = [sum(row["seconds"] for row in arm["steps_log"]) for arm in arms]
    result = {
        "resident_over_streamed_training_time": total_a / total_b,
        "streamed_over_resident_peak_allocated": b["peak_allocated_bytes"]
        / a["peak_allocated_bytes"],
        "max_abs_adapter_difference": max_delta,
        "max_abs_held_out_mse_difference": max(
            abs(x - y)
            for x, y in zip(a["held_out_adapter_mse"], b["held_out_adapter_mse"], strict=True)
        ),
        "arms": arms,
    }
    result["parity_tolerances"] = {
        "adapter_max_abs": args.adapter_atol,
        "held_out_mse_max_abs": args.loss_atol,
    }
    base_diff = max(
        abs(x - y) for x, y in zip(a["held_out_base_mse"], b["held_out_base_mse"], strict=True)
    )
    result["max_abs_base_mse_difference"] = base_diff
    result["parity_passed"] = (
        max_delta <= args.adapter_atol
        and max(base_diff, result["max_abs_held_out_mse_difference"]) <= args.loss_atol
    )
    atomic_json(args.output / "comparison.json", result)
    print(json.dumps(result), flush=True)
    if not result["parity_passed"]:
        raise RuntimeError(
            "Resident and streamed arms exceed parity tolerances; see comparison.json"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(CHECKPOINTS))
    parser.add_argument("stage", choices=["prepare", "resident", "streamed", "compare"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--test", type=Path, help="Independent holdout for rendering and scoring")
    parser.add_argument("--test-rows", type=int, default=2)
    parser.add_argument("--train-rows", type=int, default=4)
    parser.add_argument("--val-rows", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--height", type=int, help="Output height; defaults to --size")
    parser.add_argument("--width", type=int, help="Output width; defaults to --size")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--text-tokens", type=int, default=64)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument(
        "--resident-blocks",
        type=int,
        default=0,
        help="Keep this many streamed blocks on the GPU between passes",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss-scale", type=float, default=32)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument(
        "--adapter-atol",
        type=float,
        default=1e-6,
        help="Maximum absolute FP32 adapter delta between arms",
    )
    parser.add_argument(
        "--loss-atol",
        type=float,
        default=1e-4,
        help="Maximum absolute held-out flow MSE delta between arms",
    )
    parser.add_argument("--first-frame", action="store_true")
    parser.add_argument(
        "--strict-math",
        action="store_true",
        help="Deterministic parity diagnostic using math attention and full-precision reductions",
    )
    args = parser.parse_args()
    if (
        min(
            args.train_rows,
            args.test_rows,
            args.val_rows,
            args.steps,
            args.rank,
            args.lr,
            args.loss_scale,
            args.text_tokens,
        )
        <= 0
    ):
        parser.error("Counts, loss scale and learning rate must be positive")
    if args.resident_blocks < 0 or (args.resident_blocks and args.stage != "streamed"):
        parser.error("Use a nonnegative --resident-blocks count with the streamed arm")
    args.height = args.size if args.height is None else args.height
    args.width = args.size if args.width is None else args.width
    if (
        any(v <= 0 or v % 32 for v in (args.height, args.width))
        or args.frames <= 0
        or (args.frames - 1) % 4
    ):
        parser.error(
            "Height and width must be positive multiples of 32 and frame count must be 4n+1"
        )
    if args.adapter_atol < 0 or args.loss_atol < 0:
        parser.error("Comparison tolerances must be nonnegative")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "compare":
        compare(args)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this qualification")
    torch.set_num_threads(2)
    from media_visual_output import stage_directory

    target = args.output / ("features" if args.stage == "prepare" else args.stage)
    with stage_directory(target) as destination:
        run_stage(args, destination)


def run_stage(args, destination):
    start = time.perf_counter()
    failure_path = args.output / (args.stage + "-failure.json")
    failure_path.unlink(missing_ok=True)
    try:
        if args.stage == "prepare":
            prepare(args, destination)
        else:
            with training_math(args.strict_math):
                arm(args, destination)
    except Exception as exc:
        details = {
            "model": CHECKPOINTS[args.model][0],
            "revision": CHECKPOINTS[args.model][1],
            "stage": args.stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "wall_seconds": time.perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "gpu": torch.cuda.get_device_name(),
        }
        index = args.output / "features" / "index.json"
        settings = json.loads(index.read_text()) if index.is_file() else vars(args)
        details["geometry"] = {k: settings.get(k) for k in ("height", "width", "frames")}
        atomic_json(failure_path, details)
        raise


if __name__ == "__main__":
    main()
