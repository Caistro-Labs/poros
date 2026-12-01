"""Benchmark gated linear attention (forward + backward) and emit one JSON line per case."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from typing import Any, Callable

import torch

from poros.core import linear_attention as la


def _load_reference() -> Callable[..., Any]:
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            torch_chunk_gated_delta_rule,
        )

        return torch_chunk_gated_delta_rule
    except Exception:
        return la.reference_chunk_gated_delta_rule


def _load_optional_baseline() -> Callable[..., Any] | None:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        return chunk_gated_delta_rule
    except Exception:
        return None


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _bench_one(
    name: str,
    fn: Callable[..., Any],
    *,
    B: int,
    T: int,
    H: int,
    D: int,
    W: int,
    dtype_name: str,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, Any]:
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    record: dict[str, Any] = {
        "method": name,
        "T": T,
        "B": B,
        "H": H,
        "D": D,
        "W": W,
        "dtype": dtype_name,
    }

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    try:
        gen = torch.Generator(device=device).manual_seed(0)
        q = torch.randn((B, T, H, D), generator=gen, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn((B, T, H, D), generator=gen, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn((B, T, H, D), generator=gen, device=device, dtype=dtype, requires_grad=True)
        g = (
            -torch.rand((B, T, H), generator=gen, device=device, dtype=torch.float32) * 0.1
        ).detach().requires_grad_(True)
        beta = torch.rand(
            (B, T, H), generator=gen, device=device, dtype=dtype, requires_grad=True
        )
        grad_out = torch.randn((B, T, H, D), generator=gen, device=device, dtype=dtype)
        inputs = (q, k, v, g, beta)

        def _step() -> tuple[int, int]:
            for t in inputs:
                t.grad = None
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            out, _ = fn(q, k, v, g, beta)
            torch.cuda.synchronize(device)
            retained = torch.cuda.memory_allocated(device) - base
            out.backward(grad_out)
            torch.cuda.synchronize(device)
            peak_total = torch.cuda.max_memory_allocated(device)
            del out
            return retained, peak_total

        for _ in range(warmup):
            _step()

        retained_fwd, peak_alloc = _step()

        times_ms: list[float] = []
        peak_max = peak_alloc
        for _ in range(iters):
            for t in inputs:
                t.grad = None
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            out, _ = fn(q, k, v, g, beta)
            out.backward(grad_out)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)
            peak_max = max(peak_max, torch.cuda.max_memory_allocated(device))
            del out

        med_ms = statistics.median(times_ms)
        record.update(
            {
                "status": "ok",
                "median_ms": round(med_ms, 4),
                "ms_per_token": round(med_ms / T, 6),
                "times_ms": [round(x, 4) for x in times_ms],
                "peak_allocated_bytes": int(peak_max),
                "peak_bytes_per_token": round(peak_max / T, 1),
                "retained_fwd_bytes": int(retained_fwd),
                "retained_fwd_bytes_per_token": round(retained_fwd / T, 1),
            }
        )
    except Exception as exc:
        if _is_oom(exc):
            record.update({"status": "oom", "error": str(exc)})
        else:
            record.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark gated linear attention methods.")
    parser.add_argument(
        "--seq-lens",
        default="512,1024,2048,4096,8192,16384",
        help="Comma-separated sequence lengths.",
    )
    parser.add_argument("--heads", type=int, default=48)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=la.DEFAULT_WINDOW_SIZE)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument(
        "--methods",
        default="reference,stage1,stage2,external",
        help="Comma-separated methods to run (external runs only if importable).",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No GPU device available.")

    device = torch.device("cuda")
    ref_fn = _load_reference()
    ext_fn = _load_optional_baseline()
    probe_rec = la.probe(device)

    all_methods: dict[str, Callable[..., Any] | None] = {
        "reference": lambda q, k, v, g, b: ref_fn(
            q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True
        ),
        "stage1": lambda q, k, v, g, b: la.windowed_chunk_gated_delta_rule(
            q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True, window_size=args.window_size
        ),
        "stage2": lambda q, k, v, g, b: la.kernel_chunk_gated_delta_rule(
            q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True, window_size=args.window_size
        ),
        "external": (
            (lambda q, k, v, g, b: ext_fn(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True))
            if ext_fn is not None
            else None
        ),
    }

    requested = [m.strip() for m in args.methods.split(",") if m.strip()]
    seq_lens = [int(x.strip()) for x in args.seq_lens.split(",") if x.strip()]

    for method in requested:
        if method not in all_methods:
            raise SystemExit(f"Unknown method: {method}")
        fn = all_methods[method]
        if fn is None:
            continue
        if method == "stage2" and not probe_rec["ok"]:
            print(
                json.dumps(
                    {
                        "method": "stage2",
                        "status": "probe_failed",
                        "why": probe_rec["why"],
                    }
                ),
                flush=True,
            )
            continue
        for T in seq_lens:
            rec = _bench_one(
                method,
                fn,
                B=args.batch_size,
                T=T,
                H=args.heads,
                D=args.head_dim,
                W=args.window_size,
                dtype_name=args.dtype,
                warmup=args.warmup,
                iters=args.iters,
                device=device,
            )
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
