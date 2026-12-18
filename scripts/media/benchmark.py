"""Train matched resident and Poros adapters in fresh processes and compare the final tensors."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from safetensors import safe_open


def delta(first, second):
    largest = 0.0
    changed = 0
    total = 0
    with safe_open(first, "pt") as a, safe_open(second, "pt") as b:
        if set(a.keys()) != set(b.keys()):
            raise ValueError("Adapters have different keys")
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            largest = max(largest, (x.float() - y.float()).abs().max().item())
            changed += (x != y).sum().item()
            total += x.numel()
    return {"max_abs_difference": largest, "changed_values": changed, "total_values": total}


def main(args):
    from poros.diffusion.recipe import Recipe

    recipe = Recipe.read(args.recipe)
    cfg = recipe.model_dump(mode="json")
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = recipe.device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this runtime has no GPU")
    caps = torch.cuda.get_device_capability() if gpu else None
    report = {
        "architecture": platform.machine(),
        "device": torch.cuda.get_device_name() if gpu else platform.processor(),
        "capability": caps,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "versions": {k: importlib.metadata.version(k) for k in ("diffusers", "peft", "accelerate")},
        "data_manifest_sha256": hashlib.sha256(recipe.data.read_bytes()).hexdigest(),
        "recipe": cfg,
        "arms": [],
        "comparisons": [],
    }
    output = args.output / "comparison.json"

    def save():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2))
        os.replace(temp, output)

    arms = [("resident", "reference"), ("streamed", "reference")]
    if args.triton and recipe.media == "music" and recipe.music_target == "codec_heads":
        report["triton_skipped"] = "Trainable music output heads use the reference loss"
    elif args.triton and caps and caps[0] >= 8:
        arms.extend([("resident", "triton"), ("streamed", "triton")])
    elif args.triton:
        report["triton_skipped"] = (
            "The Poros Triton launch path requires a CUDA GPU of compute capability 8.0 or newer"
        )
    cells = [
        (f"{execution}-{kernel}", {"execution": execution, "kernel": kernel})
        for execution, kernel in arms
    ]
    if args.compare_hidden_cache:
        if recipe.media != "music" or recipe.music_target != "codec_heads":
            raise ValueError("--compare-hidden-cache requires a music codec_heads recipe")
        cells = [
            ("uncached", {"cache_music_hidden": False, "kernel": "reference"}),
            ("cached", {"cache_music_hidden": True, "kernel": "reference"}),
        ]
    reference_name = cells[0][0]
    for rep in range(args.repeats):
        control = None
        successes = []
        for name, overrides in cells[rep % len(cells) :] + cells[: rep % len(cells)]:
            tag = f"{rep}-{name}"
            folder = (args.output / tag).resolve()
            path = args.output / f"{tag}.yaml"
            path.write_text(yaml.safe_dump({**cfg, **overrides, "output": str(folder)}))
            start = time.perf_counter()
            env = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
            with (args.output / f"{tag}.log").open("w") as log:
                ret = subprocess.run(
                    ["poros", "agents", "media", "train", str(path)],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            row = {
                "arm": tag,
                "exit_code": ret.returncode,
                "wall_seconds": time.perf_counter() - start,
            }
            if ret.returncode == 0:
                row["metrics"] = json.loads((folder / "receipt.json").read_text())
                weights = folder / "adapter" / "adapter_model.safetensors"
                successes.append((tag, weights))
                if name == reference_name:
                    control = weights
            report["arms"].append(row)
            save()
        if control is not None:
            for tag, weights in successes:
                report["comparisons"].append({"arm": tag, **delta(control, weights)})
        save()
    print(output)
    return int(any(row["exit_code"] != 0 for row in report["arms"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--triton", action="store_true")
    modes.add_argument("--compare-hidden-cache", action="store_true")
    sys.exit(main(parser.parse_args()))
