"""Measure adapter throughput across batch sizes and block placement on the current GPU."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

from media_visual_qualification import atomic_json, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["flux", "qwen-image"], default="flux")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vram-gib", type=float, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--routing", choices=["peft", "batched"], default="peft")
    parser.add_argument(
        "--objective", choices=["warm-updates-per-second", "jobs-per-hour"],
        default="warm-updates-per-second",
        help="Rank completed candidates by warm update speed or exported jobs per elapsed hour",
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, help="Default: one and all jobs")
    parser.add_argument(
        "--placements",
        nargs="+",
        default=["resident", "0"],
        help="resident or the number of frozen blocks to retain while streaming",
    )
    args = parser.parse_args()
    import torch

    if not torch.cuda.is_available():
        parser.error("A CUDA device is required")
    if (
        not math.isfinite(args.vram_gib)
        or not 0 < args.vram_gib <= torch.cuda.get_device_properties(0).total_memory / 2**30
    ):
        parser.error("--vram-gib must fit the physical GPU")
    if args.steps < 2 or args.rank < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("Use at least two rounds, positive rank and positive learning rate")
    if args.model == "qwen-image" and args.model_dir is None:
        parser.error("Qwen-Image requires --model-dir")
    job_count = len(json.loads(args.jobs.read_text()))
    sizes = list(dict.fromkeys(args.batch_sizes or [1, job_count]))
    if job_count < 2 or any(n < 1 or n > job_count for n in sizes):
        parser.error("--batch-sizes must fit the job manifest and at least two jobs are required")
    placements = list(dict.fromkeys(args.placements))
    depth = 60 if args.model == "qwen-image" else 25
    if any(
        p != "resident" and (not p.isdecimal() or str(int(p)) != p or int(p) > depth)
        for p in placements
    ):
        parser.error(f"Choose resident or a block count from 0 through {depth}")
    args.output.mkdir(parents=True, exist_ok=False)
    trials = []
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "model": args.model,
        "allocator_limit_gib": args.vram_gib,
        "jobs": job_count,
        "job_manifest_sha256": digest(args.jobs),
        "rank": args.rank,
        "lr": args.lr,
        "routing": args.routing,
        "objective": args.objective,
        "rounds_per_job": args.steps,
        "trials": trials,
        "fastest_completed": None,
    }
    worker = Path(__file__).with_name("media_visual_parallel.py")
    for placement in placements:
        for size in sizes:
            tag = f"keep-{placement}-batch-{size}"
            dest = args.output / tag
            log = args.output / (tag + ".log")
            cmd = [
                sys.executable,
                "-u",
                str(worker),
                "--model",
                args.model,
                "--jobs",
                str(args.jobs),
                "--output",
                str(dest),
                "--mode",
                "packed",
                "--routing",
                args.routing,
                "--jobs-per-batch",
                str(size),
                "--vram-gib",
                str(args.vram_gib),
                "--rank",
                str(args.rank),
                "--steps",
                str(args.steps),
                "--lr",
                str(args.lr),
            ]
            if args.model_dir is not None:
                cmd += ["--model-dir", str(args.model_dir)]
            if placement == "resident":
                cmd += ["--placement", "resident"]
            else:
                cmd += ["--placement", "streamed", "--resident-blocks", placement]
            print(f"Measuring {tag}", flush=True)
            start = time.perf_counter()
            with log.open("w") as out:
                proc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=False)
            wall_seconds = time.perf_counter() - start
            trial = {
                "id": tag,
                "jobs_per_batch": size,
                "placement": placement,
                "seconds_including_load_validation_export": wall_seconds,
                "log": log.name,
                "exit_code": proc.returncode,
            }
            if proc.returncode == 0:
                receipt = dest / "packed/receipt.json"
                arm = json.loads(receipt.read_text())
                if arm["jobs"] != job_count or arm["mode"] != "packed":
                    raise ValueError(f"{receipt} does not cover all {job_count} packed jobs")
                trial.update(
                    status="completed",
                    receipt=str(receipt.relative_to(args.output)),
                    receipt_sha256=digest(receipt),
                    warm_updates_per_second=arm["warm_adapter_updates_per_second"],
                    updates_per_second=arm["total_adapter_updates_per_second"],
                    jobs_per_hour=3600 * job_count / wall_seconds,
                    peak_allocated_bytes=arm["peak_allocated_bytes"],
                    peak_reserved_bytes=arm["peak_reserved_bytes"],
                    training_host_to_device_bytes=arm["training_host_to_device_bytes"],
                )
            else:
                lines = log.read_text(errors="replace").splitlines()
                last = next((s for s in reversed(lines) if s.strip()), "")
                is_oom = (
                    last.startswith(("torch.OutOfMemoryError:", "torch.cuda.OutOfMemoryError:"))
                    and "out of memory" in last.lower()
                )
                trial.update(status="out_of_memory" if is_oom else "error", detail=last)
            trials.append(trial)
            complete = [x for x in trials if x["status"] == "completed"]
            if complete:
                metric = (
                    "jobs_per_hour" if args.objective == "jobs-per-hour"
                    else "warm_updates_per_second"
                )
                report["fastest_completed"] = max(
                    complete, key=lambda x: x[metric]
                )["id"]
            atomic_json(args.output / "capacity.json", report)
            if trial["status"] == "error":
                raise SystemExit(f"{tag} failed. See {log}")
    print(json.dumps(report), flush=True)
    if report["fastest_completed"] is None:
        raise SystemExit("Every measured candidate exceeded the memory limit")


if __name__ == "__main__":
    main()
