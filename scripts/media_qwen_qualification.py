"""Run a Qwen-Image-2512 LoRA optimizer update on real image/caption features.

prepare uses the published VAE and prompt encoder. streamed evaluates the full
60-block velocity objective and reloads the saved adapter. block compares native
and streamed updates only on block zero, using a local feature-denoising objective.
"""

import argparse
import gc
import hashlib
import json
import math
import resource
import time
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from functools import lru_cache
from pathlib import Path

import torch
from media_visual_output import stage_directory
from media_visual_qualification import adapter_state, atomic_json, digest, finite, media_rows
from safetensors import safe_open
from safetensors.torch import load_file, save_file

MODEL = "Qwen/Qwen-Image-2512"
REVISION = "25468b98e3276ca6700de15c6628e51b7de54a26"


def fetch(root, patterns):
    from huggingface_hub import snapshot_download

    root = Path(root).resolve()
    if (
        root.name == REVISION
        and root.parent.name == "snapshots"
        and root.parent.parent.name == "models--" + MODEL.replace("/", "--")
    ):
        # Preserve the Hugging Face content-addressed shard cache when the input is its snapshot.
        destination = {"cache_dir": root.parent.parent.parent}
    else:
        destination = {"local_dir": root}
    return Path(snapshot_download(MODEL, revision=REVISION, allow_patterns=patterns, **destination))


def caption_features(pipe, caption, device):
    text, mask = pipe.encode_prompt(caption, device=device)
    if mask is None:  # Diffusers can omit the all-valid mask on unpadded prompts.
        mask = torch.ones(text.shape[:2], dtype=torch.bool, device=text.device)
    return finite(text, "Qwen prompt").cpu().contiguous(), mask.cpu().contiguous()


@torch.inference_mode()
def prepare(args, cache):
    from diffusers import AutoencoderKLQwenImage, QwenImagePipeline
    from transformers import Qwen2_5_VLModel

    from poros.core.tokenizer import load_tokenizer
    from poros.diffusion.data import image_tensor

    device = torch.device(args.device)
    rows = {
        "train": media_rows(args.train, "image", args.train_rows),
        "val": media_rows(args.val, "image", args.val_rows),
    }
    if {r["sha256"] for r in rows["train"]} & {r["sha256"] for r in rows["val"]}:
        raise ValueError("Training and held-out images overlap by content")
    bounded = args.range_dir is not None
    encoder_files = (
        ["text_encoder/config.json", "text_encoder/model.safetensors.index.json"]
        if bounded
        else ["text_encoder/*"]
    )
    root = fetch(args.model_dir, ["vae/*", "tokenizer/*", *encoder_files])
    print("Encoding images with the published Qwen VAE", flush=True)
    vae = (
        AutoencoderKLQwenImage.from_pretrained(root / "vae", torch_dtype=torch.float32)
        .eval()
        .to(device)
    )
    mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=device).view_as(mean)
    latents = {}
    for split, group in rows.items():
        for i, row in enumerate(group):
            pixels = image_tensor(Path(row["path"]), args.size).unsqueeze(2).to(device)
            z = vae.encode(pixels).latent_dist.mode()
            clean = finite(((z - mean) / std).squeeze(2), "normalized VAE latent").float().cpu()
            latents[split, i] = clean.contiguous()
    del vae, z, clean, pixels
    gc.collect()
    torch.cuda.empty_cache()
    print("Encoding the Qwen pipeline's templated captions", flush=True)
    tokenizer = load_tokenizer(root / "tokenizer")
    if bounded:
        from media_qwen_ranges import CheckpointRanges, encode_bounded

        directory = args.range_dir / REVISION
        directory.mkdir(parents=True, exist_ok=True)
        source = CheckpointRanges(
            MODEL, REVISION, "text_encoder", root / "text_encoder/model.safetensors.index.json"
        )
        features = encode_bounded(
            root,
            source,
            tokenizer,
            [row["caption"] for group in rows.values() for row in group] + [" "],
            directory,
        )
        encode = features.__getitem__
    else:
        # The pipeline reads the last hidden state. The generation-only vocabulary head is unused.
        encoder = Qwen2_5_VLModel.from_pretrained(
            root / "text_encoder",
            torch_dtype=torch.float16,
            device_map="auto",
            max_memory={0: "9GiB", "cpu": "5GiB"} if device.type == "cuda" else {"cpu": "5GiB"},
            offload_folder=str(args.output / "encoder-offload"),
            attn_implementation="sdpa",
        ).eval()
        pipe = QwenImagePipeline(
            transformer=None, vae=None, scheduler=None, tokenizer=tokenizer, text_encoder=encoder
        )

        @lru_cache(maxsize=8)
        def encode(caption):
            return caption_features(pipe, caption, device)

    negative_path = cache / "negative.safetensors"
    negative_text, negative_mask = encode(" ")
    save_file({"text": negative_text, "mask": negative_mask}, negative_path)
    for split, group in rows.items():
        for i, row in enumerate(group):
            text, mask = encode(row["caption"])
            name = f"{split}-{i}.safetensors"
            save_file(
                {
                    "clean": latents[split, i],
                    "text": text,
                    "mask": mask,
                },
                str(cache / name),
            )
            row.update(feature=name, feature_sha256=digest(cache / name))
    atomic_json(
        cache / "index.json",
        dict(
            model=MODEL,
            revision=REVISION,
            rows=rows,
            size=args.size,
            negative_sha256=digest(negative_path),
            vae_posterior="mode",
            prompt="QwenImagePipeline.encode_prompt",
            vae_dtype="float32",
            text_dtype="float16",
            text_loading="bounded CPU language tower" if bounded else "Transformers auto placement",
        ),
    )


class _BlockOutput(torch.nn.Module):
    """Expose block zero's image features through the normal Diffusers forward."""

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states


def expose_block_output(net):
    net.norm_out = _BlockOutput()
    net.proj_out = torch.nn.Identity()


def denoiser(args, partial):
    from accelerate import init_empty_weights
    from diffusers import QwenImageTransformer2DModel
    from peft import LoraConfig

    base = (
        fetch(args.model_dir, ["transformer/config.json", "transformer/*.index.json"])
        / "transformer"
    )
    config = QwenImageTransformer2DModel.load_config(base)
    if (
        config["num_layers"] != 60
        or config["attention_head_dim"] * config["num_attention_heads"] != 3072
    ):
        raise ValueError("Unexpected Qwen-Image-2512 architecture")
    with init_empty_weights(include_buffers=False):
        net = QwenImageTransformer2DModel.from_config(
            config, **({"num_layers": 1} if partial else {})
        )
    if partial:
        expose_block_output(net)
    index = json.loads((base / "diffusion_pytorch_model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    selected = set(net.state_dict())
    if not partial and (
        set(index) != selected or sum(p.numel() for p in net.parameters()) != 20430401088
    ):
        raise ValueError(
            "Published tensor names or parameter count differ from the full configured model"
        )
    groups = defaultdict(list)
    for key in selected:
        groups[index[key]].append(key)
    if partial and args.range_dir is not None:
        from media_qwen_ranges import CheckpointRanges, block_subset

        directory = args.range_dir / REVISION
        directory.mkdir(parents=True, exist_ok=True)
        source = CheckpointRanges(
            MODEL, REVISION, "transformer", base / "diffusion_pytorch_model.safetensors.index.json"
        )
        files = {block_subset(source, selected, directory): sorted(selected)}
    else:
        fetch(args.model_dir, [f"transformer/{name}" for name in groups])
        files = {base / shard: keys for shard, keys in groups.items()}
    precision = getattr(args, "precision", "auto")
    if precision == "auto":
        # The published BF16 checkpoint overflows FP16 on the full-width block probe.
        # Older CUDA cards can retain the BF16 exponent range by computing in FP32.
        use_bf16 = args.device == "cpu" or torch.cuda.get_device_capability()[0] >= 8
        compute_dtype = torch.bfloat16 if use_bf16 else torch.float32
    else:
        compute_dtype = getattr(torch, precision)

    state = {}
    for path, keys in files.items():
        with safe_open(path, framework="pt", device="cpu") as weights:
            for key in keys:
                value = weights.get_tensor(key)
                # Keep the original block mmap and convert only the small boundary projections.
                state[key] = (
                    value if key.startswith("transformer_blocks.") else value.to(compute_dtype)
                )
    net.load_state_dict(state, strict=True, assign=True)
    net.requires_grad_(False)
    net.add_adapter(
        LoraConfig(r=args.rank, lora_alpha=args.rank, target_modules=["to_q", "add_q_proj"])
    )
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net


def velocity_prediction(net, xt, text, mask, sigma):
    from diffusers import QwenImagePipeline

    b, c, h, w = xt.shape
    dtype = net.img_in.weight.dtype
    packed = QwenImagePipeline._pack_latents(xt, b, c, h, w).to(dtype)
    with torch.autocast(
        xt.device.type, dtype=dtype, cache_enabled=False, enabled=dtype != torch.float32
    ):
        output = net(
            hidden_states=packed,
            encoder_hidden_states=text.to(dtype),
            encoder_hidden_states_mask=mask,
            timestep=sigma,
            img_shapes=[[(1, h // 2, w // 2)] for _ in range(b)],
            txt_seq_lens=mask.sum(-1).tolist(),
            return_dict=False,
        )[0]
    return finite(output.float(), "Qwen prediction")


def predict(net, row, seed, clean=False):
    from diffusers import QwenImagePipeline

    device = net.img_in.weight.device
    z = row["clean"].to(device)
    b, c, h, w = z.shape
    gen = torch.Generator().manual_seed(seed)
    sigma = torch.rand((b,), generator=gen).clamp_(0.001, 0.999).to(z)
    noise = torch.randn(z.shape, generator=gen).to(z)
    xt = z if clean else (1 - sigma.reshape(b, 1, 1, 1)) * z + sigma.reshape(b, 1, 1, 1) * noise
    output = velocity_prediction(net, xt, row["text"].to(device), row["mask"].to(device), sigma)
    return output, QwenImagePipeline._pack_latents(noise - z, b, c, h, w)


def load_data(args):
    cache = args.output / "features"
    index = json.loads((cache / "index.json").read_text())
    if (index["model"], index["revision"]) != (MODEL, REVISION):
        raise ValueError("Feature provenance differs from the pinned Qwen checkpoint")
    rows = {}
    for split, group in index["rows"].items():
        rows[split] = []
        for row in group:
            path = cache / row["feature"]
            if digest(path) != row["feature_sha256"]:
                raise ValueError(f"Feature checksum failed for {path}")
            rows[split].append(load_file(path))
    return rows, index, digest(cache / "index.json")


def run(args, partial, streamed):
    mode = ("block-streamed" if streamed else "block-resident") if partial else "streamed"
    with stage_directory(args.output / mode) as out:
        return train_arm(args, partial, streamed, mode, out)


def train_arm(args, partial, streamed, mode, out):
    from diffusers import QwenImagePipeline
    from peft import LoraConfig

    from poros.diffusion.stream import execution

    data, index, feature_hash = load_data(args)
    torch.manual_seed(args.seed)
    net = denoiser(args, partial)
    dtype = net.img_in.weight.dtype
    if not streamed:
        # This branch is only used for the one-block reference that fits on a T4.
        for block in net.transformer_blocks:
            for p in block.parameters():
                if not p.requires_grad:
                    p.data = p.data.to(dtype)
    stages = len(net.transformer_blocks)
    named_trainable = [(name, p) for name, p in net.named_parameters() if p.requires_grad]
    trainable = [p for _, p in named_trainable]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    initial = adapter_state(net)
    receipt = dict(
        model=MODEL,
        revision=REVISION,
        mode=mode,
        blocks=stages,
        objective="block-zero feature denoising" if partial else "full flow velocity MSE",
        seed=args.seed,
        rank=args.rank,
        learning_rate=args.lr,
        loss_scale=args.loss_scale,
        compute_dtype=str(dtype),
        size=index["size"],
        parameter_count=sum(p.numel() for p in net.parameters()),
        train_rows=len(data["train"]),
        val_rows=len(data["val"]),
        feature_index_sha256=feature_hash,
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        trainable_parameters=sum(p.numel() for p in trainable),
        steps=[],
    )
    targets = {}

    def loss(split, i, seed):
        row = data[split][i]
        pred, target = predict(net, row, seed)
        if partial:
            target = targets[split, i, seed]
        return finite(torch.nn.functional.mse_loss(pred, target), "Qwen objective")

    @torch.no_grad()
    def held():
        return [loss("val", i, args.seed + 100000 + i).item() for i in range(len(data["val"]))]

    def execute():
        return execution(net, device, streamed, stage_dtype=dtype)

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    print(f"Running {mode} with {stages} real pretrained blocks", flush=True)
    with execute() as manager:
        if partial:
            schedule = [("val", i, args.seed + 100000 + i) for i in range(len(data["val"]))]
            schedule += [
                ("train", n % len(data["train"]), args.seed + 1 + n) for n in range(args.steps)
            ]
            with torch.no_grad():
                for split, i, seed in schedule:
                    targets[split, i, seed] = predict(net, data[split][i], seed, clean=True)[0]
        receipt["held_out_base_mse"] = held()
        for n in range(args.steps):
            if cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            value = loss("train", n % len(data["train"]), args.seed + n + 1)
            (value * args.loss_scale).backward()
            for p in trainable:
                if p.grad is None:
                    raise RuntimeError("Missing adapter gradient")
                p.grad.div_(args.loss_scale)
            gradient_hash = None
            if partial:
                digest_grads = hashlib.sha256()
                for name, p in named_trainable:
                    digest_grads.update(name.encode())
                    digest_grads.update(
                        memoryview(p.grad.detach().float().cpu().contiguous().numpy()).cast("B")
                    )
                gradient_hash = digest_grads.hexdigest()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True).item()
            if norm == 0:
                raise RuntimeError("No adapter gradient")
            optimizer.step()
            if cuda:
                torch.cuda.synchronize(device)
            row = dict(
                step=n + 1, loss=value.item(), grad_norm=norm, seconds=time.perf_counter() - start
            )
            if partial:
                row["unclipped_gradient_sha256"] = gradient_hash
            receipt["steps"].append(row)
            print(json.dumps(row), flush=True)
        receipt["held_out_adapter_mse"] = held()
        receipt["host_to_device_bytes"] = manager.h2d_bytes_total if manager else 0
    state = adapter_state(net)
    delta = max((p - initial[k]).abs().max().item() for k, p in state.items())
    if not math.isfinite(delta) or delta == 0:
        raise RuntimeError("The optimizer did not change the adapter")
    receipt["max_adapter_update"] = delta
    net.peft_config["default"].save_pretrained(out)
    adapter = out / "adapter_model.safetensors"
    save_file(state, adapter)
    native_dir = out / "diffusers_adapter"
    QwenImagePipeline.save_lora_weights(native_dir, transformer_lora_layers=state)
    net.delete_adapters("default")
    net.add_adapter(LoraConfig.from_pretrained(out))
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    # Diffusers uses the base dtype when it creates a new adapter. Load via its
    # native pipeline into fresh FP32 slots so small optimizer updates survive.
    pipe = QwenImagePipeline(
        transformer=net, vae=None, tokenizer=None, scheduler=None, text_encoder=None
    )
    pipe.load_lora_weights(
        native_dir,
        weight_name="pytorch_lora_weights.safetensors",
        local_files_only=True,
        adapter_name="default",
        hotswap=True,
    )
    torch.testing.assert_close(adapter_state(net), state, atol=0, rtol=0)
    with execute():
        receipt["held_out_reload_mse"] = held()
    torch.testing.assert_close(
        receipt["held_out_reload_mse"], receipt["held_out_adapter_mse"], atol=0, rtol=0
    )
    receipt.update(
        adapter_sha256=digest(adapter),
        diffusers_adapter_sha256=digest(native_dir / "pytorch_lora_weights.safetensors"),
        reload_api="QwenImagePipeline.load_lora_weights",
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    atomic_json(out / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    return receipt, state


@torch.inference_mode()
def render_pair(
    net,
    vae,
    scheduler,
    row,
    device,
    size,
    steps,
    seed,
    negative=None,
    cfg=1.0,
    *,
    paired_batch=False,
    resident_blocks=0,
    stats=None,
):
    from diffusers import QwenImagePipeline
    from peft.tuners.lora import LoraLayer
    from PIL import Image

    from poros.diffusion.parallel import route_adapters
    from poros.diffusion.stream import execution

    dtype = net.img_in.weight.dtype
    pipe = QwenImagePipeline(
        transformer=net, vae=vae, scheduler=scheduler, tokenizer=None, text_encoder=None
    )
    # Diffusers 0.36 sizes rotary positions from the mask's valid length. Supply
    # the matching number of embeddings when replaying a padded feature cache.
    def prompt_inputs(feature):
        text, mask = feature["text"], feature["mask"]
        if text.ndim != 3 or text.shape[0] != 1 or mask.shape != text.shape[:2]:
            raise ValueError("Expected one prompt and its matching token mask")
        valid = mask[0].bool()
        if not valid.any():
            raise ValueError("Prompt has no valid tokens")
        return text[:, valid].to(device=device, dtype=dtype), mask[:, valid].to(device)

    prompts = {}
    prompts["prompt_embeds"], prompts["prompt_embeds_mask"] = prompt_inputs(row)
    if negative is not None:
        prompts["negative_prompt_embeds"], prompts["negative_prompt_embeds_mask"] = prompt_inputs(
            negative
        )
    layers = [m for m in net.modules() if isinstance(m, LoraLayer)]
    if paired_batch and any(layer.active_adapters != ["default"] for layer in layers):
        raise ValueError("Paired sampling requires the single trained default adapter")
    # PEFT enable/disable also changes adapter requires_grad flags.
    enabled = [(m, not m.disable_adapters) for m in layers]
    grad_flags = [
        (p, p.requires_grad)
        for m in layers
        for k, p in m.named_parameters()
        if k.startswith("lora_")
    ]
    calls = Counter()

    def count_batch(module, args, kwargs):
        calls[int(kwargs["hidden_states"].shape[0])] += 1

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    groups = [("base", "adapted")] if paired_batch else [("base",), ("adapted",)]
    images = {}
    source_bytes = 0
    sync()
    start = time.perf_counter()
    with ExitStack() as stack:
        stack.callback(net.register_forward_pre_hook(count_batch, with_kwargs=True).remove)
        try:
            for group in groups:
                if group == ("base",):
                    net.disable_adapters()
                else:
                    net.enable_adapters()
                routing = (
                    route_adapters(net, ["__base__", "default"], allow_base=True)
                    if paired_batch
                    else nullcontext()
                )
                generators = [torch.Generator("cpu").manual_seed(seed) for _ in group]
                with (
                    execution(
                        net, device, True, stage_dtype=dtype, resident_blocks=resident_blocks
                    ) as manager,
                    routing,
                ):
                    decoded = pipe(
                        **prompts,
                        height=size,
                        width=size,
                        num_inference_steps=steps,
                        true_cfg_scale=cfg,
                        num_images_per_prompt=len(group),
                        generator=generators if paired_batch else generators[0],
                        output_type="np",
                    ).images
                    source_bytes += manager.h2d_bytes_total
                for arm, image in zip(group, decoded, strict=True):
                    if not torch.isfinite(torch.as_tensor(image)).all():
                        raise ValueError("Nonfinite image from Qwen decoder")
                    images[arm] = Image.fromarray((image.clip(0, 1) * 255).round().astype("uint8"))
        finally:
            for layer, was_enabled in enabled:
                if was_enabled == layer.disable_adapters:
                    layer.enable_adapters(was_enabled)
            for parameter, required in grad_flags:
                if parameter.requires_grad != required:
                    parameter.requires_grad_(required)
    sync()
    if stats is not None:
        stats.update(
            paired_batch=paired_batch,
            resident_blocks=resident_blocks,
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            compute_dtype=str(dtype),
            true_cfg_active=cfg > 1 and negative is not None,
            pipeline_calls=len(groups),
            denoiser_forwards=sum(calls.values()),
            denoiser_calls_by_batch_size=dict(sorted(calls.items())),
            sampling_host_to_device_bytes=source_bytes,
            seconds_including_staging_and_decode=time.perf_counter() - start,
        )
    return images


def sample(args):
    from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
    from peft import set_peft_model_state_dict

    rows, index, feature_hash = load_data(args)
    arm = args.output / "streamed"
    receipt = json.loads((arm / "receipt.json").read_text())
    adapter = arm / "adapter_model.safetensors"
    if (
        (receipt["model"], receipt["revision"]) != (MODEL, REVISION)
        or receipt["feature_index_sha256"] != feature_hash
        or receipt["adapter_sha256"] != digest(adapter)
    ):
        raise ValueError(
            "The checkpoint, adapter or prepared dataset differs from its training receipt"
        )
    if not 0 <= args.row < len(rows["val"]):
        raise ValueError("Select a prepared held-out row")
    negative = None
    if args.cfg > 1:
        empty = args.output / "features/negative.safetensors"
        if not empty.is_file() or digest(empty) != index.get("negative_sha256"):
            raise ValueError(
                "Run prepare to cache a native negative prompt for classifier-free guidance"
            )
        negative = load_file(empty)
    device = torch.device(args.device)
    args.rank = receipt["rank"]
    net = denoiser(args, partial=False).eval()
    state = load_file(adapter)
    set_peft_model_state_dict(net, state)
    torch.testing.assert_close(adapter_state(net), state, atol=0, rtol=0)
    root = fetch(args.model_dir, ["scheduler/*", "vae/*"])
    vae = (
        AutoencoderKLQwenImage.from_pretrained(root / "vae", torch_dtype=torch.float32)
        .eval()
        .to(device)
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(root / "scheduler")
    stats = {}
    images = render_pair(
        net,
        vae,
        scheduler,
        rows["val"][args.row],
        device,
        index["size"],
        args.denoising_steps,
        args.seed,
        negative,
        args.cfg,
        paired_batch=args.paired_batch,
        resident_blocks=args.resident_blocks,
        stats=stats,
    )
    suffix = ("-paired" if args.paired_batch else "") + (
        f"-keep-{args.resident_blocks}" if args.resident_blocks else ""
    )
    sample_tag = f"samples-val-{args.row}-seed-{args.seed}-steps-{args.denoising_steps}"
    output = arm / f"{sample_tag}-cfg-{args.cfg:g}{suffix}"
    output.mkdir(parents=True, exist_ok=True)
    media = {}
    for name, image in images.items():
        path = output / (name + ".png")
        image.save(path)
        media[name] = {"name": path.name, "sha256": digest(path)}
    row = index["rows"]["val"][args.row]
    atomic_json(
        output / "samples.json",
        dict(
            model=MODEL,
            revision=REVISION,
            adapter_sha256=digest(adapter),
            input_source_sha256=row.get("sha256") or row["image_sha256"],
            generation_prompt=row["caption"],
            seed=args.seed,
            cfg=args.cfg,
            denoising_steps=args.denoising_steps,
            size=index["size"],
            media=media,
            **stats,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "streamed", "block", "sample"])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--range-dir",
        type=Path,
        help="Stage only selected published tensors for prompt preparation and block qualification",
    )
    parser.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0")
    parser.add_argument(
        "--precision",
        choices=("auto", "bfloat16", "float32", "float16"),
        default="auto",
        help="Denoiser arithmetic. Auto selects native BF16 or FP32 on older CUDA GPUs.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--train-rows", type=int, default=2)
    parser.add_argument("--val-rows", type=int, default=1)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--rank", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=129)
    parser.add_argument("--loss-scale", type=float, default=1.0)
    parser.add_argument("--row", type=int, default=0, help="Held-out row to render")
    parser.add_argument("--denoising-steps", type=int, default=30)
    parser.add_argument(
        "--cfg", type=float, default=4, help="True classifier-free guidance for rendering"
    )
    parser.add_argument(
        "--paired-batch",
        action="store_true",
        help="Render base and adapter in one per-example routed denoiser batch",
    )
    parser.add_argument(
        "--resident-blocks",
        type=int,
        default=0,
        help="Frozen denoiser blocks to retain between sampling steps",
    )
    args = parser.parse_args()
    if args.resident_blocks not in range(61) or (
        (args.resident_blocks or args.paired_batch) and args.stage != "sample"
    ):
        parser.error("--paired-batch and --resident-blocks 0..60 apply to sample")
    if args.device == "cuda:0" and not torch.cuda.is_available():
        parser.error("The requested CUDA device is unavailable")
    if (
        min(
            args.size,
            args.train_rows,
            args.val_rows,
            args.rank,
            args.steps,
            args.lr,
            args.loss_scale,
            args.denoising_steps,
        )
        <= 0
        or not all(math.isfinite(x) for x in (args.lr, args.loss_scale))
        or not math.isfinite(args.cfg)
        or args.cfg < 1
        or args.size % 16
    ):
        parser.error("Use positive counts, rank and learning rate and a size divisible by 16")
    if args.stage == "prepare":
        if not (args.train and args.val):
            parser.error("prepare requires --train and --val JSONL manifests")
        with stage_directory(args.output / "features") as cache:
            prepare(args, cache)
    elif args.stage == "sample":
        sample(args)
    elif args.stage == "streamed":
        run(args, partial=False, streamed=True)
    else:
        with (
            stage_directory(args.output / "block-resident") as resident,
            stage_directory(args.output / "block-streamed") as streamed,
        ):
            native, a = train_arm(args, True, False, "block-resident", resident)
            gc.collect()
            torch.cuda.empty_cache()
            staged, b = train_arm(args, True, True, "block-streamed", streamed)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            for expected, actual in zip(native["steps"], staged["steps"], strict=True):
                if expected["unclipped_gradient_sha256"] != actual["unclipped_gradient_sha256"]:
                    raise RuntimeError("Native and streamed block gradients differ")
                torch.testing.assert_close(actual["loss"], expected["loss"], atol=0, rtol=0)
            for key in ("held_out_base_mse", "held_out_adapter_mse", "held_out_reload_mse"):
                torch.testing.assert_close(native[key], staged[key], atol=0, rtol=0)
        atomic_json(
            args.output / "block-parity.json",
            {
                "adapter_bitwise_equal": True,
                "unclipped_gradients_bitwise_equal": True,
                "held_out_mse_bitwise_equal": True,
                "resident": native,
                "streamed": staged,
            },
        )


if __name__ == "__main__":
    main()
