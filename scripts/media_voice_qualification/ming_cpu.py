"""Run the released Ming speech pipeline one frozen component at a time on CPU.

Prepare -> train -> base/adapted (clean processes) -> decode. BF16 mmap weights,
native posterior resampling, native flow/stop objective and native AR sampler.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from ming import acoustic_blocks, read_rows, seed
from safetensors.torch import load_file, save_file


def load_part(module, filename, prefix):
    tensors = load_file(str(filename))
    state = {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}
    module.load_state_dict(state, strict=True, assign=True)
    module.eval().requires_grad_(False)
    return module


def network(args):
    from accelerate import init_empty_weights
    from configuration_bailingmm import BailingMMConfig
    from modeling_bailingmm import BailingMMNativeForConditionalGeneration

    cfg = BailingMMConfig.from_pretrained(str(args.base))
    with init_empty_weights(include_buffers=False):
        net = BailingMMNativeForConditionalGeneration(cfg)
    return net, cfg


def prepare(args):
    from sft.data import load_audio
    from spkemb_extractor import SpkembExtractor

    net, cfg = network(args)
    vae = net.audio
    del vae.decoder, net
    load_part(vae.encoder, args.base / "encoder.safetensors", "audio.encoder.")
    sr = cfg.audio_tokenizer_config.sample_rate
    align = vae.encoder.hop_size * max(1, vae.encoder.patch_size) * cfg.ditar_config["patch_size"]
    spk = SpkembExtractor(str(args.base / "campplus.onnx"))
    for split in ("train", "heldout", "reference"):
        prepared = []
        for row in read_rows(args.recordings / f"{split}.jsonl"):
            wav = load_audio(row["audio"], sr)[None]
            if split == "reference":
                speaker_wav = load_audio(row["audio"], 16000)[None]
                wav = torch.nn.functional.pad(wav, ((-wav.shape[1]) % align, 0))
            else:
                speaker_wav = torchaudio.functional.resample(wav, sr, 16000)
            speaker = spk(speaker_wav).reshape(192).numpy()
            embedding = args.output / f"{row['id']}.npy"
            np.save(embedding, speaker)
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                posterior, _ = vae.encoder(wav)
            if not torch.isfinite(posterior).all() or not np.isfinite(speaker).all():
                raise FloatingPointError("Nonfinite acoustic posterior or speaker embedding")
            save_file(
                {"posterior": posterior.cpu().contiguous()},
                str(args.output / f"{row['id']}.safetensors"),
            )
            prepared.append(
                dict(row, task="TTS", language="English", speaker_embedding=str(embedding))
            )
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in prepared))


def generator(args):
    from transformers import AutoTokenizer

    net, cfg = network(args)
    del net.audio
    # DenseSFT expects to keep audio in eval mode. Cached posteriors are consumed
    # by encode below and yield fresh draws from the released distribution.
    net.audio = torch.nn.Identity()
    tensors = load_file(str(args.base / "generator.safetensors"))
    if (
        "model.model.embed_tokens.weight" not in tensors
        and (args.base / "embedding.safetensors").exists()
    ):
        tensors.update(load_file(str(args.base / "embedding.safetensors")))
    missing, unexpected = net.load_state_dict(tensors, strict=False, assign=True)
    if set(missing) != {"model.lm_head.weight"} or unexpected:
        raise ValueError((missing, unexpected))
    net.model.tie_weights()
    net.tokenizer = AutoTokenizer.from_pretrained(str(args.base))
    net.requires_grad_(False).eval()
    return net, cfg


def sample_posterior(params):
    from diffusers.models.autoencoders.autoencoder_oobleck import (
        OobleckDiagonalGaussianDistribution,
    )

    return OobleckDiagonalGaussianDistribution(params.transpose(1, 2)).sample().transpose(1, 2)


def supervised(args, net, cfg):
    from sft.data import TTSDataset
    from sft.model import DenseSFT

    trainer = DenseSFT(net, str(args.base), speaker_dropout=0)
    trainer.encode = lambda posterior: sample_posterior(posterior)[0].clone()
    out = {}
    for split in ("train", "heldout"):
        ds = TTSDataset([args.output / f"{split}.jsonl"], net.tokenizer, cfg)
        rows = []
        for row in ds.rows:
            row = dict(row)
            row["_waveform"] = load_file(str(args.output / f"{row['id']}.safetensors"))["posterior"]
            rows.append(row)
        out[split] = rows
    return trainer, out


def configure(net):
    from sft.model import configure_training

    config = {
        "mode": "lora",
        "train_heads": [],
        "gradient_checkpointing": False,
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "layers_to_transform": [23],
        },
    }
    configure_training(net, config)
    return config


def generate_latents(args, net, arm):
    import tts_tasks

    ref = read_rows(args.output / "reference.jsonl")[0]
    speaker = torch.from_numpy(np.load(ref["speaker_embedding"])).reshape(1, 192)
    saved = load_file(str(args.output / f"{ref['id']}.safetensors"))["posterior"]
    report = []
    for index, row in enumerate(read_rows(args.output / "heldout.jsonl")):
        sampling_seed = int(row.get("seed", 2026 + index))
        seed(sampling_seed)
        prompt = sample_posterior(saved)
        request = tts_tasks.build_task_generation_kwargs(
            "TTS",
            text=row["text"],
            language_id=row.get("language", "English"),
            instruction=row.get("instruction"),
        )
        tic = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            patches = []
            for part, stopped in net.sample(
                prompt=request["prompt"],
                text=request["text"],
                instruction=request["instruction"],
                spk_emb=[speaker],
                prompt_text=ref["text"],
                prompt_latent=prompt,
                max_decode_steps=130,
            ):
                patches.append(part)
        values = torch.cat(patches, dim=1)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Nonfinite generated speech latents")
        save_file(
            {"latents": values.contiguous()}, str(args.output / f"{arm}-{row['id']}.safetensors")
        )
        report.append(
            {
                "id": row["id"],
                "text": row["text"],
                "instruction": request["instruction"],
                "seed": sampling_seed,
                "generated_patches": len(patches),
                "predicted_stop": stopped,
                "latent_seconds": time.perf_counter() - tic,
            }
        )
    (args.output / f"{arm}.json").write_text(json.dumps(report, indent=2))


def generate_or_train(args):
    net, cfg = generator(args)
    if args.phase == "base":
        generate_latents(args, net, "base")
        return
    if args.phase == "adapted":
        from peft import PeftModel

        net.model = PeftModel.from_pretrained(net.model, args.output / "peft")
        trained = load_file(str(args.output / "adapter.safetensors"))
        named = dict(net.named_parameters())
        if not all(
            key in named and torch.equal(named[key], value) for key, value in trained.items()
        ):
            raise ValueError("Reloaded PEFT model differs from the trained adapter")
        net.eval()
        generate_latents(args, net, "adapted")
        return
    seed(41)
    config = configure(net)
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in n for n in params):
        raise ValueError("Unexpected trainable set")
    initial = {n: p.detach().clone() for n, p in params.items()}
    trainer, sets = supervised(args, net, cfg)

    def loss(row):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            return trainer([row])["loss"]

    @torch.no_grad()
    def evaluate():
        trainer.eval()
        values = []
        for i, row in enumerate(sets["heldout"]):
            seed(900 + i)
            values.append(float(loss(row)))
        return values

    with acoustic_blocks(net, torch.device("cpu"), args.streamed) as staged:
        before = evaluate()
        seed(42)
        trainer.train()
        optim = torch.optim.AdamW(params.values(), lr=args.lr)
        logs = []
        for i in range(args.steps):
            row = sets["train"][i % len(sets["train"])]
            tic = time.perf_counter()
            optim.zero_grad(set_to_none=True)
            total = loss(row)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optim.step()
            logs.append(
                {
                    "step": i + 1,
                    "id": row["id"],
                    "loss": float(total.detach()),
                    "grad_norm": float(norm),
                    "seconds": time.perf_counter() - tic,
                }
            )
            print(json.dumps(logs[-1]), flush=True)
        after = evaluate()
    delta = math.sqrt(
        sum(float((v.detach() - initial[k]).double().square().sum()) for k, v in params.items())
    )
    if not math.isfinite(delta) or delta == 0 or not np.isfinite(before + after).all():
        raise FloatingPointError("Invalid adapter or heldout loss")
    # Preserve native PEFT names for a full model reload independent of this CPU runner.
    net.model.save_pretrained(args.output / "peft")
    save_file(
        {n: p.detach().contiguous() for n, p in params.items()},
        str(args.output / "adapter.safetensors"),
    )
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "model": "inclusionAI/Ming-3.0-tts-0.5B",
                "revision": "ffd36ab5764c39c7e5565dfed66a3aeeced58ab9",
                "source_revision": "c88c023ea6ccc08fd1e7a1d289cb6246c21deff1",
                "device": "cpu",
                "dtype": "bf16",
                "threads": args.threads,
                "poros_streamed_blocks": staged,
                "trainable": sum(p.numel() for p in params.values()),
                "config": config,
                "adapter_delta_l2": delta,
                "steps": logs,
                "heldout_before": before,
                "heldout_after": after,
                "heldout_ids": [r["id"] for r in sets["heldout"]],
            },
            indent=2,
        )
        + "\n"
    )


def decode(args):
    net, cfg = network(args)
    vae = net.audio
    del vae.encoder, net
    load_part(vae.decoder, args.base / "decoder.safetensors", "audio.decoder.")
    for arm in ("base", "adapted"):
        report = json.loads((args.output / f"{arm}.json").read_text())
        for row in report:
            path = args.output / f"{arm}-{row['id']}"
            latent = load_file(str(path.with_suffix(".safetensors")))["latents"]
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                waveform = (
                    vae.decode(latent, use_cache=False, last_chunk=True)[0]
                    .float()
                    .flatten()
                    .numpy()
                )
            if (
                not waveform.size
                or not np.isfinite(waveform).all()
                or np.abs(waveform).max() < 1e-5
            ):
                raise FloatingPointError("Invalid speech waveform")
            sr = cfg.audio_tokenizer_config.sample_rate
            sf.write(path.with_suffix(".wav"), waveform, sr)
            row.update(
                wav=path.with_suffix(".wav").name, sample_rate=sr, seconds=len(waveform) / sr
            )
        (args.output / f"{arm}-samples.json").write_text(json.dumps(report, indent=2) + "\n")


def run_all(args):
    from ming_shard import stage

    if any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory for a new qualification")
    with tempfile.TemporaryDirectory(dir=args.base.parent) as tmp:
        work = Path(tmp)
        for path in args.base.iterdir():
            if path.is_file() and path.suffix != ".safetensors":
                (work / path.name).symlink_to(path.resolve())
        for component, phases in (
            ("encoder", ["prepare"]),
            ("generator", ["train", "base", "adapted"]),
            ("decoder", ["decode"]),
        ):
            weights = work / (component + ".safetensors")
            stage(component, weights)
            for phase in phases:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        phase,
                        str(args.source),
                        str(work),
                        str(args.recordings),
                        str(args.output),
                        "--steps",
                        str(args.steps),
                        "--lr",
                        str(args.lr),
                        "--threads",
                        str(args.threads),
                        *(["--streamed"] if args.streamed else []),
                    ],
                    check=True,
                )
            weights.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("all", "prepare", "train", "base", "adapted", "decode"))
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--streamed",
        action="store_true",
        help="Stage both frozen acoustic stacks through Poros BlockManager.",
    )
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1 or args.threads < 1 or args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("Steps, threads and learning rate must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.source.resolve()))
    torch.set_num_threads(args.threads)
    if args.phase == "all":
        run_all(args)
    elif args.phase == "prepare":
        prepare(args)
    elif args.phase == "decode":
        decode(args)
    else:
        generate_or_train(args)
