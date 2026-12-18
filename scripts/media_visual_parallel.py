"""Train independent FLUX or Qwen-Image adapters on one shared frozen checkpoint."""

import argparse
import copy
import json
import math
import re
import statistics
import time
from pathlib import Path

import torch
from media_visual_qualification import (
    CHECKPOINTS,
    atomic_json,
    denoiser,
    digest,
    finite,
    velocity,
    visual_execution,
)
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from poros.diffusion.parallel import route_adapters


def model_source(family):
    if family == "qwen-image":
        from media_qwen_qualification import MODEL, REVISION

        return MODEL, REVISION
    return CHECKPOINTS["flux"]


def read_jobs(path, family="flux"):
    specs = json.loads(path.read_text())
    if not isinstance(specs, list) or len(specs) < 2:
        raise ValueError("Supply at least two jobs")
    jobs = {}
    geometry = None
    for spec in specs:
        name = spec["name"]
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", name) or name in jobs or name == "default":
            raise ValueError("Use unique lowercase adapter names; default is reserved")
        cache = (path.parent / spec["features"]).resolve()
        index = json.loads((cache / "index.json").read_text())
        if (index["model"], index["revision"]) != model_source(family):
            raise ValueError("All jobs must use the same pinned model revision")
        signature = (
            (index["size"],)
            if family == "qwen-image"
            else (index["height"], index["width"], index["max_text_tokens"])
        )
        if geometry is None:
            geometry = signature
        if geometry != signature:
            raise ValueError("Jobs in one batch must share image and prompt token dimensions")
        job = {
            "name": name,
            "seed": int(spec["seed"]),
            "feature_index_sha256": digest(cache / "index.json"),
        }
        for split in ("train", "val"):
            rows = index["rows"][split]
            selected = spec.get(split + "_indices", list(range(len(rows))))
            if not selected or any(type(i) is not int or i < 0 or i >= len(rows) for i in selected):
                raise ValueError(f"Invalid {split} rows for {name}")
            job[split] = []
            job[split + "_ids"] = []
            for i in selected:
                row = rows[i]
                f = cache / row["feature"]
                if digest(f) != row["feature_sha256"]:
                    raise ValueError(f"Changed cached input for {name}")
                job[split].append(load_file(f))
                job[split + "_ids"].append(row.get("sha256") or row["image_sha256"])
        if set(job["train_ids"]) & set(job["val_ids"]):
            raise ValueError(f"Training and validation overlap for {name}")
        jobs[name] = job
    return jobs


def flow_example(row, seed, device):
    clean = row["clean"].to(device)
    g = torch.Generator("cpu").manual_seed(seed)
    sigma = torch.rand(1, generator=g).clamp_(0.001, 0.999).to(device)
    noise = torch.randn(clean.shape, generator=g).to(clean)
    xt = (1 - sigma.to(clean)) * clean + sigma.to(clean) * noise
    return xt, row["text"].to(device), sigma, noise - clean


def losses(net, names, jobs, split, n, device, family="flux"):
    values = []
    masks = []
    for name in names:
        job = jobs[name]
        row = job[split][n % len(job[split])]
        if family == "qwen-image":
            masks.append(row["mask"].to(device))
        values.append(
            flow_example(row, job["seed"] + (100000 if split == "val" else 1) + n, device)
        )
    xs, embeddings, times, targets = zip(*values, strict=True)
    xt, sigma, target = torch.cat(xs), torch.cat(times), torch.cat(targets)
    if family == "qwen-image":
        from diffusers import QwenImagePipeline
        from media_qwen_qualification import velocity_prediction

        width = max(t.shape[1] for t in embeddings)
        text = torch.cat(
            [torch.nn.functional.pad(t, (0, 0, 0, width - t.shape[1])) for t in embeddings]
        )
        mask = torch.cat([torch.nn.functional.pad(m, (0, width - m.shape[1])) for m in masks])
        pred = velocity_prediction(net, xt, text, mask, sigma)
        target = QwenImagePipeline._pack_latents(target, *target.shape)
    else:
        pred = velocity(net, "flux", xt, torch.cat(embeddings), sigma, False)
    return finite((pred.float() - target.float()).square().flatten(1).mean(1), "per-job flow loss")


def weights(net, name):
    return {
        k: v.detach().cpu().contiguous().clone()
        for k, v in get_peft_model_state_dict(net, adapter_name=name).items()
    }


def train(args, net, jobs, mode, device, initial):
    names = list(jobs)
    family = getattr(args, "model", "flux")
    for name in names:
        set_peft_model_state_dict(net, initial[name], adapter_name=name)
    parameters = {
        name: [
            p
            for k, p in net.named_parameters()
            if p.requires_grad and f".{name}." in k.split("lora_")[-1]
        ]
        for name in names
    }
    if not all(parameters.values()) or sum(map(len, parameters.values())) != sum(
        p.requires_grad for p in net.parameters()
    ):
        raise RuntimeError("Each trainable tensor must belong to exactly one optimizer")
    opts = {name: torch.optim.AdamW(ps, lr=args.lr) for name, ps in parameters.items()}
    net.train()
    if args.placement == "resident":
        net.enable_gradient_checkpointing()
    size = (
        min(len(names), getattr(args, "jobs_per_batch", None) or len(names))
        if mode == "packed"
        else 1
    )
    batches = [names[i : i + size] for i in range(0, len(names), size)]

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def validation():
        # Match evaluation batching across the two arms. Ragged validation sets
        # contribute only their own rows, with separate prompts and noise seeds.
        width = min(len(names), getattr(args, "jobs_per_batch", None) or len(names))
        with torch.no_grad():
            scores = {name: [] for name in names}
            for i in range(max(len(jobs[name]["val"]) for name in names)):
                active = [name for name in names if i < len(jobs[name]["val"])]
                for offset in range(0, len(active), width):
                    group = active[offset : offset + width]
                    with route_adapters(net, group):
                        values = losses(net, group, jobs, "val", i, device, family).tolist()
                    for name, value in zip(group, values, strict=True):
                        scores[name].append(value)
            return scores

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    routing = getattr(args, "routing", "peft")
    routing_calls = {"batched_layer_calls": 0, "native_layer_calls": 0}
    history = {name: [] for name in names}
    prefix = args.output / mode
    prefix.mkdir(parents=True)
    with visual_execution(
        net, device, args.placement == "streamed", args.resident_blocks
    ) as manager:
        base = validation()
        transfers_before = manager.h2d_bytes_total if manager else 0
        for n in range(args.steps):
            sync()
            start = time.perf_counter()
            for group in batches:
                for name in group:
                    opts[name].zero_grad(set_to_none=True)
                with route_adapters(net, group, batched=routing == "batched") as calls:
                    loss = losses(net, group, jobs, "train", n, device, family)
                    loss.sum().backward()
                if calls is not None:
                    for kind, count in calls.items():
                        routing_calls[kind] += count
                for name, value in zip(group, loss.detach().cpu().tolist(), strict=True):
                    norm = torch.nn.utils.clip_grad_norm_(
                        parameters[name], 1, error_if_nonfinite=True
                    ).item()
                    if norm == 0:
                        raise RuntimeError(f"No gradient for {name}")
                    opts[name].step()
                    history[name].append({"loss": value, "grad_norm": norm})
            sync()
            times.append(time.perf_counter() - start)
            print(json.dumps({"mode": mode, "round": n + 1, "seconds": times[-1]}), flush=True)
        train_bytes = manager.h2d_bytes_total - transfers_before if manager else None
        after = validation()
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    states = {}
    exports = {}
    for name in names:
        state = weights(net, name)
        if not any(not torch.equal(v, initial[name][k]) for k, v in state.items()):
            raise RuntimeError(f"{name} did not change")
        dest = prefix / name
        dest.mkdir()
        net.peft_config[name].save_pretrained(dest)
        file = dest / "adapter_model.safetensors"
        save_file(state, str(file))
        exports[name] = digest(file)
        states[name] = state
        net.delete_adapters(name)
        net.add_adapter(LoraConfig.from_pretrained(dest), adapter_name=name)
        for layer in net.modules():
            if hasattr(layer, "lora_A") and name in layer.lora_A:
                layer.lora_A[name].float()
                layer.lora_B[name].float()
        set_peft_model_state_dict(net, load_file(file), adapter_name=name)
        torch.testing.assert_close(weights(net, name), state, atol=0, rtol=0)
    net.set_adapters(names)
    with visual_execution(net, device, args.placement == "streamed", args.resident_blocks):
        reload = validation()
    torch.testing.assert_close(reload, after, atol=0, rtol=0)
    result = {
        "mode": mode,
        "routing": routing,
        "training_routing_layer_calls": routing_calls if routing == "batched" else None,
        "placement": args.placement,
        "resident_blocks": args.resident_blocks,
        "jobs": len(names),
        "rounds": args.steps,
        "jobs_per_batch": size,
        "per_job": history,
        "before": base,
        "after": after,
        "reloaded": reload,
        "seconds_per_round": times,
        "total_adapter_updates_per_second": len(names) * len(times) / sum(times),
        "warm_adapter_updates_per_second": len(names) / statistics.median(times[1:])
        if len(times) > 1
        else None,
        "peak_allocated_bytes": peak,
        "peak_reserved_bytes": reserved,
        "training_host_to_device_bytes": train_bytes,
        "adapter_sha256": exports,
    }
    atomic_json(prefix / "receipt.json", result)
    return result, states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["flux", "qwen-image"], default="flux")
    p.add_argument("--model-dir", type=Path, help="Qwen-Image checkpoint directory")
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--placement", choices=["resident", "streamed"], default="resident")
    p.add_argument("--resident-blocks", type=int, default=0)
    p.add_argument("--mode", choices=["serial", "packed", "compare"], default="packed")
    p.add_argument(
        "--routing",
        choices=["peft", "batched"],
        default="peft",
        help="Use PEFT routing or batched LoRA matrix products for compatible training layers",
    )
    p.add_argument("--packed-first", action="store_true")
    p.add_argument(
        "--jobs-per-batch", type=int, help="Maximum number of independently routed jobs per forward"
    )
    p.add_argument("--vram-gib", type=float, help="Hard per-process PyTorch allocator limit in GiB")
    args = p.parse_args()
    if (
        min(args.steps, args.rank) <= 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or args.resident_blocks < 0
    ):
        p.error("Expected positive steps, learning rate and rank, and nonnegative resident blocks")
    if args.resident_blocks and args.placement == "resident":
        p.error("--resident-blocks applies to streamed placement")
    if not torch.cuda.is_available():
        p.error("A CUDA device is required")
    if args.jobs_per_batch is not None and args.jobs_per_batch < 1:
        p.error("--jobs-per-batch must be positive")
    if args.vram_gib is not None:
        total = torch.cuda.get_device_properties(0).total_memory
        if not math.isfinite(args.vram_gib) or not 0 < args.vram_gib * 2**30 <= total:
            p.error("--vram-gib must fit the physical device")
        torch.cuda.set_per_process_memory_fraction(args.vram_gib * 2**30 / total, 0)
    if args.model == "qwen-image" and args.model_dir is None:
        p.error("Qwen-Image requires a --model-dir for the pinned checkpoint")
    jobs = read_jobs(args.jobs, args.model)
    modes = (
        (["packed", "serial"] if args.packed_first else ["serial", "packed"])
        if args.mode == "compare"
        else [args.mode]
    )
    if any((args.output / mode).exists() for mode in modes):
        p.error("Choose a fresh output directory to preserve existing adapters")
    if args.model == "qwen-image":
        from media_qwen_qualification import denoiser as qwen_denoiser

        args.device, args.precision, args.range_dir = "cuda:0", "auto", None
        net = qwen_denoiser(args, partial=False)
        net._poros_transfer_dtype = net.img_in.weight.dtype
    else:
        net = denoiser(args)
    config = copy.deepcopy(net.peft_config["default"])
    net.delete_adapters("default")
    initial = {}
    for name, job in jobs.items():
        torch.manual_seed(job["seed"])
        net.add_adapter(copy.deepcopy(config), adapter_name=name)
    net.set_adapters(list(jobs))
    for p_ in net.parameters():
        if p_.requires_grad:
            p_.data = p_.data.float()
    for name in jobs:
        initial[name] = weights(net, name)
    result = {
        "source": model_source(args.model),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "job_manifest_sha256": digest(args.jobs),
        "jobs": {
            k: {a: b for a, b in j.items() if a not in ("train", "val")} for k, j in jobs.items()
        },
        "allocator_limit_gib": args.vram_gib,
        "rank": args.rank,
        "lr": args.lr,
        "arms": {},
    }
    final = {}
    for mode in modes:
        result["arms"][mode], final[mode] = train(
            args, net, jobs, mode, torch.device("cuda:0"), initial
        )
    if len(modes) == 2:
        a, b = result["arms"]["serial"], result["arms"]["packed"]
        result["packed_over_serial_total_throughput"] = (
            b["total_adapter_updates_per_second"] / a["total_adapter_updates_per_second"]
        )
        if args.steps > 1:
            result["packed_over_serial_warm_throughput"] = (
                b["warm_adapter_updates_per_second"] / a["warm_adapter_updates_per_second"]
            )
        result["per_job_max_abs_adapter_difference"] = {
            name: max(
                (v - final["serial"][name][k]).abs().max().item()
                for k, v in final["packed"][name].items()
            )
            for name in jobs
        }
    atomic_json(args.output / "parallel.json", result)


if __name__ == "__main__":
    main()
