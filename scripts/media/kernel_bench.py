"""Time matched eager and Poros noising operations with seeded CUDA tensors."""

import argparse
import json
import statistics
from pathlib import Path

import torch


def measure(reference, fused, repeats):
    base = reference()
    result = fused()
    differences = [(a - b).abs().max().item() for a, b in zip(base, result, strict=True)]
    for a, b in zip(base, result, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    for _ in range(10):
        reference()
        fused()
    torch.cuda.synchronize()
    timings = {"eager": [], "poros": []}
    for trial in range(6):
        order = [("eager", reference), ("poros", fused)]
        if trial % 2:
            order.reverse()
        for name, fn in order:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end) * 1000 / repeats)
    med = {k: statistics.median(v) for k, v in timings.items()}
    return {
        "trials_us_per_call": timings,
        "median_us_per_call": med,
        "speedup": med["eager"] / med["poros"],
        "max_absolute_differences": differences,
    }


@torch.inference_mode()
def main():
    from diffusers import DDPMScheduler

    from poros.diffusion.flow import terms
    from poros.diffusion.noise import training_pair

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.repeats < 1:
        parser.error("A CUDA GPU and at least one timed call are required")
    gen = torch.Generator(device="cuda").manual_seed(2468)
    sched = DDPMScheduler(num_train_timesteps=1000, prediction_type="v_prediction")
    sched.alphas_cumprod = sched.alphas_cumprod.to("cuda")
    data = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "float32",
        "calls_per_trial": args.repeats,
        "seed": 2468,
        "cases": {},
    }
    for name, shape in [
        ("f5_speech", (4, 1024, 100)),
        ("ddpm_image", (8, 4, 64, 64)),
        ("ddpm_video", (1, 4, 49, 60, 104)),
    ]:
        x, n = (torch.randn(shape, generator=gen, device="cuda") for _ in range(2))
        if name == "f5_speech":
            time = torch.rand(shape[0], generator=gen, device="cuda")
            mask = torch.rand(shape[:2], generator=gen, device="cuda") < 0.7

            def call(fused):
                return terms(x, n, time, mask, fused)
        else:
            steps = torch.randint(0, 1000, (shape[0],), generator=gen, device="cuda")

            def call(fused):
                return training_pair(sched, x, n, steps, fused)

        results = measure(lambda: call(False), lambda: call(True), args.repeats)
        data["cases"][name] = {"shape": shape, **results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v["speedup"] for k, v in data["cases"].items()}))


if __name__ == "__main__":
    main()
