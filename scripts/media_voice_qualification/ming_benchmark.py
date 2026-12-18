"""Compare real Ming native training with online and cached encoder posteriors."""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from ming import acoustic_blocks, seed
from ming_cpu import configure, generator, load_part, network, sample_posterior
from safetensors.torch import load_file, save_file


def main(args):
    from sft.data import TTSDataset, load_audio
    from sft.model import DenseSFT

    torch.set_num_threads(args.threads)
    net, cfg = generator(args)
    other, _ = network(args)
    vae = other.audio
    del vae.decoder, other
    load_part(vae.encoder, args.base / "encoder.safetensors", "audio.encoder.")
    net.audio = vae
    seed(41)
    configure(net)
    ds = TTSDataset([args.prepared / "train.jsonl"], net.tokenizer, cfg)
    trainer = DenseSFT(net, str(args.base), speaker_dropout=0.0)
    online_encode = trainer.encode
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    initial = {n: p.detach().clone() for n, p in params.items()}
    runs = []
    rate = cfg.audio_tokenizer_config.sample_rate
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        directory = Path(temp)
        start = time.perf_counter()
        for row in ds.rows:
            waveform = load_audio(row["audio"], rate)
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                h, _ = vae.encoder(waveform[None])
            save_file({"posterior": h.contiguous()}, str(directory / (row["id"] + ".safetensors")))
        prepare = time.perf_counter() - start
        orders = [
            ["online", "cached", "cached_streamed"],
            ["cached", "cached_streamed", "online"],
            ["cached_streamed", "online", "cached"],
        ]
        for trial, order in enumerate([orders[0]] + orders):
            for method in order:
                with torch.no_grad():
                    for name, param in params.items():
                        param.copy_(initial[name])
                seed(42)
                optim = torch.optim.AdamW(params.values(), lr=2e-4)
                trainer.train()
                trainer.encode = (
                    online_encode
                    if method == "online"
                    else lambda h: sample_posterior(h)[0].clone()
                )
                losses = []
                with acoustic_blocks(net, torch.device("cpu"), method == "cached_streamed"):
                    started = time.perf_counter()
                    for step in range(args.steps):
                        row = dict(ds.rows[step % len(ds)])
                        row["_waveform"] = (
                            load_audio(row["audio"], rate)
                            if method == "online"
                            else load_file(str(directory / (row["id"] + ".safetensors")))[
                                "posterior"
                            ]
                        )
                        optim.zero_grad(set_to_none=True)
                        with torch.autocast("cpu", dtype=torch.bfloat16):
                            loss = trainer([row])["loss"]
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            params.values(), 1.0, error_if_nonfinite=True
                        )
                        optim.step()
                        losses.append(float(loss.detach()))
                    elapsed = time.perf_counter() - started
                digest = hashlib.sha256()
                for n, p in sorted(params.items()):
                    digest.update(n.encode())
                    digest.update(p.detach().contiguous().view(torch.uint8).numpy().tobytes())
                record = {
                    "trial": trial,
                    "method": method,
                    "training_seconds": elapsed,
                    "adapter_tensors_sha256": digest.hexdigest(),
                    "losses": losses,
                }
                print(json.dumps(record), flush=True)
                runs.append(record)
    if len({r["adapter_tensors_sha256"] for r in runs}) != 1 or any(
        r["losses"] != runs[0]["losses"] for r in runs
    ):
        raise ValueError("Compared methods produced different updates")
    medians = {
        method: statistics.median(
            r["training_seconds"] for r in runs if r["trial"] and r["method"] == method
        )
        for method in orders[0]
    }
    result = {
        "model": "inclusionAI/Ming-3.0-tts-0.5B",
        "revision": "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9",
        "source_revision": "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1",
        "threads": args.threads,
        "torch": str(torch.__version__),
        "device": "cpu",
        "autocast": "bfloat16",
        "steps_per_trial": args.steps,
        "train_ids": [r["id"] for r in ds.rows],
        "cache_prepare_seconds": prepare,
        "median_training_seconds": medians,
        "runs": runs,
        "scope": (
            "Timers include target I/O, forward, backward and the optimizer. "
            "Model load, enrollment and cache construction are outside the timers. "
            "Trial zero warms all methods."
        ),
        "all_updates_equal": True,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("prepared", type=Path, help="Output of ming_cpu.py prepare")
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    if args.steps < 1 or args.threads < 1:
        p.error("Steps and threads must be positive")
    sys.path.insert(0, str(args.source.resolve()))
    main(args)
