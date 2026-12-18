"""Qualify real Ming 0.5B LoRA training and clean-process speech generation."""

import argparse
import contextlib
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def runtime(source, run, device):
    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    if not native_bf16:
        # Upstream hardcodes bf16 throughout the pipeline. Keep its equations and use
        # fp32 end to end on pre-Ampere cards. The original checkout remains pristine.
        clone = run / "source-fp32"
        if not clone.exists():
            with tempfile.TemporaryDirectory(dir=run) as tmp:
                edited = Path(tmp) / "source"
                shutil.copytree(source, edited, ignore=shutil.ignore_patterns("__pycache__"))
                for name in ("modeling_bailingmm.py", "ming_tts.py", "sft/model.py"):
                    file = edited / name
                    file.write_text(file.read_text().replace("torch.bfloat16", "torch.float32"))
                edited.rename(clone)
        source = clone
    sys.path.insert(0, str(source))
    return native_bf16


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextlib.contextmanager
def acoustic_blocks(net, device, enabled):
    if not enabled:
        yield {}
        return
    from poros.diffusion.stream import execution

    with contextlib.ExitStack() as stack:
        stacks = {"audio_aggregator": net.linear_proj_audio, "flow_dit": net.flowloss.cfm.model}
        managers = {
            name: stack.enter_context(execution(module, device, True))
            for name, module in stacks.items()
        }
        yield {name: len(manager.blocks) for name, manager in managers.items()}


def install_cache(network, cache):
    """Cache deterministic posterior parameters. Upstream samples each visit."""
    from safetensors.torch import load_file, save_file

    encoder = network.audio.encoder
    original = encoder.forward
    counts = {"hits": 0, "misses": 0}
    cache.mkdir()

    def forward(waveform):
        cpu = waveform.detach().contiguous().cpu()
        raw = cpu.view(torch.uint8).numpy()
        digest = hashlib.sha256(str((cpu.shape, cpu.dtype)).encode())
        digest.update(memoryview(raw))
        path = cache / (digest.hexdigest() + ".safetensors")
        if path.exists():
            counts["hits"] += 1
            h = load_file(str(path))["posterior"].to(waveform.device)
        else:
            counts["misses"] += 1
            h, _ = original(waveform)
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                staged = Path(temporary) / "posterior"
                save_file({"posterior": h.detach().cpu().contiguous()}, str(staged))
                staged.replace(path)
        return h, waveform.unsqueeze(1)

    encoder.forward = forward
    return counts


def synthesize(base, run, rows, ref, device, arm):
    import soundfile as sf
    from ming_tts import MingTTS

    pipeline = MingTTS(str(base), device=str(device), text_normalization=False)
    report = []
    for i, row in enumerate(rows):
        seed(2026 + i)
        output = run / f"{arm}-{row['id']}.wav"
        pipeline.synthesize(
            task="TTS",
            language_id="English",
            text=row["text"],
            prompt_wav_path=ref["audio"],
            prompt_text=ref["text"],
            use_spk_emb=True,
            raw_text=True,
            max_decode_steps=200,
            output_path=str(output),
        )
        audio, sr = sf.read(output)
        if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max() <= 1e-5:
            raise ValueError(f"Invalid generated speech: {output}")
        report.append(
            {
                "id": row["id"],
                "text": row["text"],
                "wav": output.name,
                "seconds": len(audio) / sr,
                "sample_rate": sr,
            }
        )
    (run / f"{arm}-samples.json").write_text(json.dumps(report, indent=2))


def train(args, meta, run, device, native_bf16):
    from safetensors.torch import save_file
    from sft.data import TTSDataset
    from sft.model import DenseSFT, configure_training, load_network

    seed(41)
    # Initialize streamed runs in host memory. Only non-managed leaves move to CUDA
    # after both acoustic stacks have been parked by the block managers.
    network, directory = load_network(meta["base"], "cpu" if args.streamed else device)
    if args.streamed and native_bf16:
        network.audio.to(torch.bfloat16)
    config = {
        "mode": "lora",
        "train_heads": [],
        "gradient_checkpointing": True,
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
        },
    }
    configure_training(network, config)
    trainer = DenseSFT(network, directory, speaker_dropout=0.0)
    records = args.workdir / "recordings"
    for split in ("train", "heldout"):
        rows = [
            dict(r, language="English", task="TTS") for r in read_rows(records / f"{split}.jsonl")
        ]
        (run / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    train_set, heldout = [
        TTSDataset([run / f"{s}.jsonl"], network.tokenizer, network.config)
        for s in ("train", "heldout")
    ]
    adapter = {n: p for n, p in network.named_parameters() if p.requires_grad}
    if not adapter or any("lora_" not in n for n in adapter):
        raise RuntimeError("Expected only LoRA parameters to be trainable")
    init = {n: p.detach().cpu().clone() for n, p in adapter.items()}
    counts = install_cache(network, run / "posteriors") if args.cache else None

    def autocast():
        return (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if native_bf16
            else contextlib.nullcontext()
        )

    @torch.no_grad()
    def evaluate():
        trainer.eval()
        values = []
        for i in range(len(heldout)):
            seed(900 + i)
            with autocast():
                values.append(float(trainer([heldout[i]])["loss"]))
        return values

    with acoustic_blocks(network, device, args.streamed) as staged:
        if args.streamed:
            network.to(device)
        before = evaluate()
        seed(42)
        trainer.train()
        optimizer = torch.optim.AdamW(adapter.values(), lr=args.lr)
        started = time.perf_counter()
        steps = []
        for index in range(args.steps):
            row = train_set[index % len(train_set)]
            synchronize(device)
            tic = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                losses = trainer([row])
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(adapter.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            synchronize(device)
            steps.append(
                {
                    "step": index + 1,
                    "id": row["id"],
                    "loss": float(loss.detach()),
                    "grad_norm": float(norm),
                    "seconds": time.perf_counter() - tic,
                }
            )
            print(json.dumps(steps[-1]), flush=True)
        wall = time.perf_counter() - started
        state = {n: p.detach().cpu().contiguous() for n, p in adapter.items()}
        change = math.sqrt(
            sum(float((t - init[n]).double().square().sum()) for n, t in state.items())
        )
        if not math.isfinite(change) or change <= 0:
            raise RuntimeError("LoRA checkpoint matches initialization")
        after = evaluate()
    if not np.isfinite(before + after).all():
        raise ValueError("Nonfinite held-out losses")
    save_file(state, str(run / "adapter.safetensors"))
    (run / "adapter-config.json").write_text(json.dumps(config))
    report = {
        "model": meta["model"],
        "source_revision": meta["source_revision"],
        "revision": meta["revision"],
        "trainer": "upstream DenseSFT",
        "poros_streamed_blocks": staged,
        "cache": counts,
        "dtype": "bf16" if native_bf16 else "fp32",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "trainable": sum(t.numel() for t in state.values()),
        "adapter_delta_l2": change,
        "heldout_ids": [heldout.rows[i]["id"] for i in range(len(heldout))],
        "heldout_before": before,
        "heldout_after": after,
        "training_wall_seconds": wall,
        "steps": steps,
    }
    (run / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def export(base, run):
    from safetensors.torch import load_file
    from sft.checkpoint import restore_parameters
    from sft.export import export_network
    from sft.model import configure_training, load_network

    net, directory = load_network(str(base), "cpu")
    configure_training(net, json.loads((run / "adapter-config.json").read_text()))
    restore_parameters(net, load_file(str(run / "adapter.safetensors")))
    # BF16 is the precision of the released base; use it for the portable export.
    export_network(net, directory, run / "merged")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workdir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--streamed",
        action="store_true",
        help="Use Poros to stage both acoustic transformer stacks.",
    )
    p.add_argument("--cache", action="store_true")
    p.add_argument("--phase", choices=("all", "train", "export", "base", "adapted"), default="all")
    args = p.parse_args()
    args.workdir, run = args.workdir.resolve(), args.output.resolve()
    if args.steps <= 0 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error("steps and learning rate must be positive")
    if args.phase == "all":
        run.mkdir(parents=True, exist_ok=False)
        for phase in ("train", "export", "base", "adapted"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--phase", phase], check=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.workdir / "ming.json").read_text())
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA device unavailable")
    bf16 = runtime(Path(meta["source"]), run, device)
    if args.phase == "train":
        train(args, meta, run, device, bf16)
    elif args.phase == "export":
        export(meta["base"], run)
    else:
        rows = args.workdir / "recordings"
        synthesize(
            meta["base"] if args.phase == "base" else run / "merged",
            run,
            read_rows(rows / "heldout.jsonl"),
            read_rows(rows / "reference.jsonl")[0],
            device,
            args.phase,
        )


if __name__ == "__main__":
    main()
