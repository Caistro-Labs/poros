"""Benchmark eager_reference against fused tiled attention kernels (forward + backward).

Prints one JSON line per (T, mode) case with median latency (of 5 timed iterations after 2
warm-ups) and peak allocated device bytes. Out-of-memory errors on a path are recorded in
that case's JSON record rather than aborting the run.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from typing import Any

# Enable deterministic GEMMs before initializing the device runtime so eager gather
# backward runs in the same deterministic configuration as training.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from poros.moe.inkling2.attention_kernels import (  # noqa: E402
    eager_reference,
    probe,
    triton_attend,
)

DEFAULT_SEQS = (512, 1024, 2048, 4096, 8192)
BATCH = 1
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
REL_EXTENT = 1024
SLIDING_WINDOW = 1024


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _make_inputs(seq: int, dtype: torch.dtype, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(0)
    q = (torch.randn((BATCH, HEADS, seq, HEAD_DIM), generator=gen, device=device,
                      dtype=dtype) * 0.5).requires_grad_(True)
    k = (torch.randn((BATCH, KV_HEADS, seq, HEAD_DIM), generator=gen, device=device,
                      dtype=dtype) * 0.5).requires_grad_(True)
    v = (torch.randn((BATCH, KV_HEADS, seq, HEAD_DIM), generator=gen, device=device,
                      dtype=dtype) * 0.5).requires_grad_(True)
    # Match the transposed layout produced by the relative-position and sink projections.
    bias = (
        torch.randn((BATCH, seq, HEADS, REL_EXTENT), generator=gen, device=device, dtype=dtype)
        * 0.25
    ).transpose(1, 2).detach().requires_grad_(True)
    sinks = (
        torch.randn((BATCH, seq, HEADS), generator=gen, device=device, dtype=dtype) * 0.5
    ).transpose(1, 2).unsqueeze(-1).detach().requires_grad_(True)
    dout = torch.randn((BATCH, HEADS, seq, HEAD_DIM), generator=gen, device=device,
                       dtype=dtype) * 0.5
    return q, k, v, bias, sinks, dout


def _clear_grads(tensors: tuple[torch.Tensor, ...]) -> None:
    for t in tensors:
        t.grad = None


def _measure(
    fn,
    seq: int,
    window: int | None,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    scaling = HEAD_DIM**-0.5
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    inputs = None
    try:
        q, k, v, bias, sinks, dout = _make_inputs(seq, dtype, device)
        inputs = (q, k, v, bias, sinks)
        torch.cuda.synchronize(device)
        base_bytes = torch.cuda.memory_allocated(device)

        for _ in range(warmup):
            _clear_grads(inputs)
            out = fn(q, k, v, bias, sinks, scaling, window, None)
            out.backward(dout)
            del out
            torch.cuda.synchronize(device)

        _clear_grads(inputs)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        times_ms: list[float] = []
        for _ in range(iters):
            _clear_grads(inputs)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = fn(q, k, v, bias, sinks, scaling, window, None)
            out.backward(dout)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
            del out

        peak_bytes = torch.cuda.max_memory_allocated(device)
        return {
            "status": "ok",
            "median_ms": round(statistics.median(times_ms), 4),
            "times_ms": [round(x, 4) for x in times_ms],
            "peak_bytes": peak_bytes,
            "peak_extra_bytes": max(0, peak_bytes - base_bytes),
        }
    except BaseException as exc:
        if _is_oom(exc):
            first_line = str(exc).splitlines()[0] if str(exc) else "out of memory"
            return {"status": "oom", "error": first_line}
        raise
    finally:
        inputs = None
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seqs",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEQS),
        help="sequence lengths to benchmark",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="tensor dtype for inputs and outputs",
    )
    parser.add_argument("--warmup", type=int, default=2, help="warm-up iterations per case")
    parser.add_argument("--iters", type=int, default=5, help="timed iterations per case")
    parser.add_argument(
        "--non-deterministic",
        action="store_true",
        help="disable deterministic algorithms mode",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("a GPU is required to run this benchmark")

    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    if not args.non_deterministic:
        torch.use_deterministic_algorithms(True)

    probe_rec = probe(device, dtype, HEAD_DIM, force=True)

    for seq in args.seqs:
        for mode, window in (("global", None), ("sliding", SLIDING_WINDOW)):
            eager_res = _measure(
                eager_reference, seq, window, dtype, device, args.warmup, args.iters
            )
            kernel_res = _measure(
                triton_attend, seq, window, dtype, device, args.warmup, args.iters
            )
            speedup = None
            mem_ratio = None
            if eager_res["status"] == "ok" and kernel_res["status"] == "ok":
                if kernel_res["median_ms"] > 0:
                    speedup = round(eager_res["median_ms"] / kernel_res["median_ms"], 3)
                if kernel_res["peak_bytes"] > 0:
                    mem_ratio = round(eager_res["peak_bytes"] / kernel_res["peak_bytes"], 3)

            record = {
                "t": seq,
                "mode": mode,
                "window": window,
                "batch": BATCH,
                "heads": HEADS,
                "kv_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "rel_extent": REL_EXTENT,
                "dtype": str(dtype).replace("torch.", ""),
                "probe": probe_rec,
                "eager": eager_res,
                "kernel": kernel_res,
                "speedup": speedup,
                "memory_ratio": mem_ratio,
            }
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
