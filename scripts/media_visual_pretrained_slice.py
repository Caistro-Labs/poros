"""Run matched CPU LoRA updates through one full-width, pretrained FLUX or Wan block.

This verifies a denoising subnetwork and the real VAE on disjoint recordings.
It omits later transformer blocks and uses explicit zero text conditioning by
default. It has a separate result schema from a full-checkpoint qualification.
"""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import struct
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import (
    AutoencoderKLFlux2,
    AutoencoderKLWan,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
    WanTransformer3DModel,
)
from media_visual_qualification import (
    CHECKPOINTS,
    adapter_state,
    atomic_json,
    digest,
    finite,
    media_rows,
    objective,
    pixels,
)
from peft import LoraConfig, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from poros.diffusion.stream import execution
from poros.train.reporting import host_ram_gb, host_ram_peak_gb


def range_bytes(url, start, stop):
    req = urllib.request.Request(
        f"{url}?poros-range={start}-{stop}", headers={"Range": f"bytes={start}-{stop - 1}"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=90) as res:
                if res.status != 206 or not res.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-"
                ):
                    raise ValueError("Hub did not honor the byte range")
                data = res.read(stop - start)
                if len(data) != stop - start:
                    raise OSError("Incomplete byte range")
                return data
        except (OSError, urllib.error.HTTPError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def component(args, name, module_cls, select, config_overrides=None):
    model, rev = CHECKPOINTS[args.model]
    root = f"https://huggingface.co/{model}/resolve/{rev}/{name}/"
    with urllib.request.urlopen(root + "config.json", timeout=60) as r:
        cfg = json.load(r)
    cfg.update(config_overrides or {})
    with init_empty_weights(include_buffers=False):
        native = module_cls.from_config(cfg)
    required = {k for k in native.state_dict() if select(k)}
    if name == "vae":
        filenames = ["diffusion_pytorch_model.safetensors"]
    elif args.model == "flux":
        filenames = ["diffusion_pytorch_model.safetensors"]
    else:
        with urllib.request.urlopen(
            root + "diffusion_pytorch_model.safetensors.index.json", timeout=60
        ) as r:
            index = json.load(r)["weight_map"]
        filenames = sorted({index[k] for k in required})
    groups = []
    entries = []
    total = 0
    for filename in filenames:
        url = root + filename
        header = range_bytes(url, 0, 262144)
        length = struct.unpack("<Q", header[:8])[0]
        if length > len(header) - 8:
            header = range_bytes(url, 0, length + 8)
        data = json.loads(header[8 : 8 + length])
        for key, info in sorted(
            ((k, v) for k, v in data.items() if k in required),
            key=lambda item: item[1]["data_offsets"][0],
        ):
            begin, end = info["data_offsets"]
            origin = 8 + length + begin
            if groups and groups[-1][0] == url and groups[-1][2] == origin:
                groups[-1][2] += end - begin
            else:
                groups.append([url, origin, origin + end - begin, total])
            entries.append((key, info, total))
            total += end - begin
    if {k for k, _, _ in entries} != required:
        raise ValueError("Missing published tensors")
    print(f"Loading native {name} components: {len(entries)} tensors / {total} bytes", flush=True)
    pieces = []
    for url, start, stop, offset in groups:
        for source in range(start, stop, 8 * 1024 * 1024):
            pieces.append(
                (url, source, min(stop, source + 8 * 1024 * 1024), offset + source - start)
            )
    args.scratch.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.scratch, prefix="poros-visual-") as tmp:
        tmp.truncate(total)

        def read(piece):
            url, lo, hi, pos = piece
            block = range_bytes(url, lo, hi)
            if os.pwrite(tmp.fileno(), block, pos) != len(block):
                raise OSError("Short checkpoint write")

        with ThreadPoolExecutor(args.download_workers) as pool:
            for _ in pool.map(read, pieces):
                pass
        tmp.flush()
        mapped = torch.from_file(tmp.name, size=total, dtype=torch.uint8)
    lookup = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
    }
    tensors = {}
    for key, info, pos in entries:
        start, end = info["data_offsets"]
        val = mapped[pos : pos + end - start].view(lookup[info["dtype"]]).reshape(info["shape"])
        if val.is_floating_point():
            val = val.to(torch.float32 if name == "vae" else torch.bfloat16)
        tensors[key] = val
    check = native.load_state_dict(tensors, assign=True, strict=False)
    if check.unexpected_keys or required.intersection(check.missing_keys):
        raise RuntimeError("Published tensor names did not bind to the native class")
    return native, {
        "source_revision": rev,
        "tensors": len(entries),
        "source_bytes": total,
        "native_parameters_loaded": sum(v.numel() for v in tensors.values()),
    }


def prepare(args):
    vae_cls = AutoencoderKLFlux2 if args.model == "flux" else AutoencoderKLWan
    vae, details = component(
        args, "vae", vae_cls, lambda name: name.startswith(("encoder.", "quant_conv.", "bn."))
    )
    vae.eval()
    if args.model == "wan" and max(args.height, args.width) > 256:
        vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )
    media = "image" if args.model == "flux" else "video"
    index = {
        "model": args.model,
        "height": args.height,
        "width": args.width,
        "frames": args.frames if media == "video" else 1,
        "vae": details,
        "rows": {},
    }
    with torch.no_grad():
        for split in ("train", "val", "test"):
            candidates = media_rows(args.fixture / f"{media}-{split}.jsonl", media, 10**6)
            # Select across recordings because the same recording's stills are contiguous.
            ids = [
                round(i * (len(candidates) - 1) / max(1, min(args.examples, len(candidates)) - 1))
                for i in range(min(args.examples, len(candidates)))
            ]
            group = [candidates[i] for i in ids]
            for i, row in enumerate(group):
                pixel = pixels(row, args)
                latent = vae.encode(pixel).latent_dist.mode()
                if args.model == "flux":
                    z = Flux2KleinPipeline._patchify_latents(latent)
                    z = (z - vae.bn.running_mean.view(1, -1, 1, 1)) / torch.sqrt(
                        vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps
                    )
                    vec = {"clean": z}
                else:
                    mean = latent.new_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
                    std = latent.new_tensor(vae.config.latents_std).view_as(mean)
                    vec = {
                        "clean": (latent - mean) / std,
                        "first_frame": (vae.encode(pixel[:, :, :1]).latent_dist.mode() - mean)
                        / std,
                    }
                dest = args.output / f"{split}-{i}.safetensors"
                save_file(
                    {k: finite(v, k).to(torch.bfloat16).contiguous() for k, v in vec.items()},
                    str(dest),
                )
                row.update(
                    feature=dest.name,
                    latent_sha256=digest(dest),
                    latent_shape=list(vec["clean"].shape),
                )
            index["rows"][split] = group
    hashes = [{r["sha256"] for r in group} for group in index["rows"].values()]
    if any(hashes[i] & hashes[j] for i in range(3) for j in range(i)):
        raise ValueError("Content overlap across data splits")
    atomic_json(args.output / "features.json", index)


def train(args):
    index = json.loads((args.output / "features.json").read_text())
    if index["model"] != args.model:
        raise ValueError("Different checkpoint in features")
    cls = Flux2Transformer2DModel if args.model == "flux" else WanTransformer3DModel
    cfg = {"num_layers": 1}
    if args.model == "flux":
        cfg["num_single_layers"] = 0
    net, source = component(args, "transformer", cls, lambda _: True, cfg)
    train_arms(args, net, source, index, full=False)


def train_arms(args, net, source, index, full):
    # An optional lock shares a CPU between independent qualification workers.
    # Remote weight staging completes before a worker takes the lock.
    lock_path = os.environ.get("POROS_BENCH_CPU_LOCK")
    if lock_path:
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return _run_arms(args, net, source, index, full)
    return _run_arms(args, net, source, index, full)


def _run_arms(args, net, source, index, full):
    net.requires_grad_(False)
    torch.manual_seed(args.seed)
    targets = ["to_q", "to_k", "to_v", "to_out.0"]
    if full:
        targets += ["to_qkv_mlp_proj"] + [
            f"single_transformer_blocks.{i}.attn.to_out"
            for i in range(len(net.single_transformer_blocks))
        ]

    net.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            lora_dropout=0.0,
            target_modules=targets,
        )
    )
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    initial = adapter_state(net)
    dim = net.config.joint_attention_dim if args.model == "flux" else net.config.text_dim
    data = {}
    for split, rows in index["rows"].items():
        data[split] = []
        for row in rows:
            path = args.output / row["feature"]
            if digest(path) != row["latent_sha256"]:
                raise ValueError("Changed features")
            x = load_file(str(path))
            x["text"] = torch.zeros(1, 1, dim, dtype=torch.bfloat16)
            if args.text_features:
                caption_key = hashlib.sha256(row["caption"].encode()).hexdigest()
                x["text"] = load_file(str(args.text_features / f"{caption_key}.safetensors"))[
                    "text"
                ].to(torch.bfloat16)
            data[split].append(x)
    i2v = args.model == "wan"

    def eval_rows(split):
        with torch.no_grad():
            return [
                objective(net, args.model, x, args.seed + 10000 + i, i2v, "cpu").item()
                for i, x in enumerate(data[split])
            ]

    result = {
        "schema": "poros.full_flux_cpu.v1" if full else "poros.pretrained_visual_block.v1",
        "model": CHECKPOINTS[args.model][0],
        "cpu": True,
        "dtype": "bfloat16 frozen, float32 adapter",
        "full_denoiser": full,
        "depth": "all native double and single transformer blocks"
        if full
        else (
            "first native transformer block plus pretrained input, conditioning, and output "
            "modules; later blocks omitted"
        ),
        "text_condition": "all-zero placeholder, no text encoder"
        if not args.text_features
        else "external cached full prompt embeddings",
        "source": source,
        "rank": args.rank,
        "lr": args.lr,
        "features": index,
        "arms": {},
    }
    for arm in ("resident", "streamed"):
        streamed = arm == "streamed"
        net.disable_gradient_checkpointing() if streamed else net.enable_gradient_checkpointing()
        set_peft_model_state_dict(net, initial)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=args.lr)
        with execution(net, torch.device("cpu"), streamed):
            base = eval_rows("val")
            base_test = eval_rows("test")
            logs = []
            for i in range(args.steps):
                before = resource.getrusage(resource.RUSAGE_SELF)
                start = time.monotonic()
                opt.zero_grad(set_to_none=True)
                loss = objective(
                    net,
                    args.model,
                    data["train"][i % len(data["train"])],
                    args.seed + i + 1,
                    i2v,
                    "cpu",
                )
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad], 1, error_if_nonfinite=True
                ).item()
                if not norm:
                    raise RuntimeError("Zero LoRA gradient")
                opt.step()
                after = resource.getrusage(resource.RUSAGE_SELF)
                logs.append(
                    {
                        "loss": loss.item(),
                        "grad_norm": norm,
                        "seconds": time.monotonic() - start,
                        "end_process_rss_gb": host_ram_gb(),
                        "lifetime_process_rss_peak_gb": host_ram_peak_gb(),
                        "major_page_faults": after.ru_majflt - before.ru_majflt,
                        "minor_page_faults": after.ru_minflt - before.ru_minflt,
                    }
                )
                print(arm, "step", i + 1, logs[-1], flush=True)
            val = eval_rows("val")
            test = eval_rows("test")
        state = adapter_state(net)
        change = max((v - initial[k]).abs().max().item() for k, v in state.items())
        if change == 0:
            raise RuntimeError("No adapter update")
        dest = args.output / arm
        dest.mkdir(exist_ok=True)
        net.peft_config["default"].save_pretrained(dest)
        save_file(state, str(dest / "adapter_model.safetensors"))
        set_peft_model_state_dict(net, initial)
        set_peft_model_state_dict(net, load_file(str(dest / "adapter_model.safetensors")))
        restored = adapter_state(net)
        if state.keys() != restored.keys() or any(
            not torch.equal(v, restored[k]) for k, v in state.items()
        ):
            raise RuntimeError("PEFT tensor reload mismatch")
        with execution(net, torch.device("cpu"), streamed):
            reload_val = eval_rows("val")
        if reload_val != val:
            raise RuntimeError("Held-out reload mismatch")
        result["arms"][arm] = {
            "base_val_mse": base,
            "base_test_mse": base_test,
            "adapter_val_mse": val,
            "adapter_test_mse": test,
            "reload_val_mse": reload_val,
            "steps": logs,
            "adapter_max_update": change,
            "adapter_params": sum(v.numel() for v in state.values()),
        }
        atomic_json(args.output / ("full-result.json" if full else "block-result.json"), result)
        print(arm, json.dumps(result["arms"][arm]), flush=True)
    states = [
        load_file(str(args.output / arm / "adapter_model.safetensors"))
        for arm in ("resident", "streamed")
    ]
    result["max_abs_adapter_difference"] = max(
        (v - states[1][k]).abs().max().item() for k, v in states[0].items()
    )
    result["parity_passed"] = result["max_abs_adapter_difference"] <= 1e-6
    atomic_json(args.output / ("full-result.json" if full else "block-result.json"), result)
    if not result["parity_passed"]:
        raise RuntimeError("Block adapter parity failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CHECKPOINTS)
    parser.add_argument("stage", choices=("prepare", "train"))
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scratch", type=Path, required=True, help="Temporary disk-backed tensor map"
    )
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--examples", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument(
        "--text-features",
        type=Path,
        help="Caption-SHA256 named safetensors with pretrained text hidden states",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    if args.stage == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
