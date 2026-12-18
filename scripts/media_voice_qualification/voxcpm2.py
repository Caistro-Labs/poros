"""Train a native VoxCPM2 projection adapter, export it and synthesize matched lines."""

import argparse
import contextlib
import hashlib
import inspect
import json
import math
import subprocess
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from safetensors.torch import load_file, save_file
except (ImportError, OSError) as exc:
    if "--media-job" in sys.argv:
        print(f"VoxCPM2 runtime dependency: {exc}", file=sys.stderr)
        raise SystemExit(5) from exc
    raise


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def released_base(meta, run, dtype, max_length=512):
    """Short clips fit a 512-position KV cache; share all immutable weights with staging."""
    base = Path(meta["base"]).resolve()
    view = run / "base-runtime"
    view.mkdir(exist_ok=True)
    config = json.loads((base / "config.json").read_text())
    config.update(dtype=dtype, max_length=min(config.get("max_length", max_length), max_length))
    (view / "config.json").write_text(json.dumps(config))
    for file in base.iterdir():
        target = view / file.name
        if file.is_file() and file.name != "config.json" and not target.exists():
            target.symlink_to(file)
    return view


def mmap_cpu_model(base, lora, *, inference=False):
    from accelerate import init_empty_weights
    from transformers import LlamaTokenizerFast
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEV2

    config = VoxCPMConfig.model_validate_json((base / "config.json").read_text())
    tokenizer = LlamaTokenizerFast.from_pretrained(str(base))
    with init_empty_weights(include_buffers=False):
        vae = AudioVAEV2(config=config.audio_vae_config)
        net = VoxCPM2Model(config, tokenizer, vae, device="cpu")
    state = load_file(str(base / "model.safetensors"))
    if (base / "audiovae.safetensors").is_file():
        codec = load_file(str(base / "audiovae.safetensors"))
    else:
        codec = torch.load(base / "audiovae.pth", weights_only=True, map_location="cpu", mmap=True)
    state.update({"audio_vae." + k: v for k, v in codec.get("state_dict", codec).items()})
    net.load_state_dict(state, strict=True, assign=True)
    net.requires_grad_(False)
    net.lora_config = lora
    net._apply_lora()
    if inference:
        # Upstream inference converts both parameters and runtime buffers (RoPE,
        # KV caches and LoRA scaling) while keeping the waveform codec float32.
        for name, module in net.named_children():
            if name != "audio_vae":
                module.to(dtype=getattr(torch, config.dtype))
    return net


@contextlib.contextmanager
def stage_blocks(net, device, enabled):
    if not enabled:
        yield {}
        return
    from poros.diffusion.stream import execution

    # The upstream MiniCPM stacks call their ModuleLists "layers". Both
    # registrations point to the same ModuleList, so Poros's wrappers are seen
    # by the untouched upstream forward and restored on leaving this scope.
    stacks = {
        "base_lm": net.base_lm,
        "residual_lm": net.residual_lm,
        "audio_encoder": net.feat_encoder.encoder,
        "flow_dit": net.feat_decoder.estimator.decoder,
    }
    with contextlib.ExitStack() as paths:
        counts = {}
        for name, model in stacks.items():
            holder = torch.nn.Module()
            holder.blocks = model.layers
            manager = paths.enter_context(execution(holder, device, True))
            counts[name] = len(manager.blocks)
        yield counts


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train(
    run,
    meta,
    recordings,
    steps,
    cache,
    device,
    dtype,
    streamed,
    *,
    rank=8,
    learning_rate=1e-4,
    seed=42,
    max_length=512,
    on_step=None,
):
    from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model
    from voxcpm.training.packers import AudioFeatureProcessingPacker

    torch.manual_seed(seed)
    base = released_base(meta, run, dtype, max_length)
    lora = LoRAConfig(
        enable_proj=True,
        r=rank,
        alpha=2 * rank,
        target_proj_modules=["lm_to_dit_proj", "res_to_dit_proj"],
    )
    if device.type == "cpu":
        net = mmap_cpu_model(base, lora)
    else:
        net = VoxCPM2Model.from_local(
            str(base), training=True, optimize=False, lora_config=lora, device=str(device)
        )
        if not streamed:
            net.to(device)
    # Train only the language-to-acoustic projections. The entire acoustic head
    # still participates in the native loss and backward pass to their outputs.
    vae = net.audio_vae.eval()
    pack = AudioFeatureProcessingPacker(1, net.config.max_length, net.patch_size, net.feat_dim, vae)
    params = {k: t for k, t in net.named_parameters() if t.requires_grad}
    if not params or any("lora_" not in k for k in params):
        raise RuntimeError("Unexpected VoxCPM2 trainable parameter set")
    initial = {k: t.detach().cpu().clone() for k, t in params.items()}
    counts = {"hits": 0, "misses": 0}
    directory = run / "features"
    directory.mkdir()
    references = rows(recordings / "reference.jsonl")
    ref_audio = references[0]["audio"] if references else None

    def waveform(path):
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        if not len(data) or not np.isfinite(data).all():
            raise ValueError(f"Empty or nonfinite audio in {path}")
        return torchaudio.functional.resample(
            torch.from_numpy(data.mean(1)), sr, vae.sample_rate
        ).to(device)[None]

    hashes = {}

    def process(r):
        # No stochastic masks or crops in this upstream packer path. Include the
        # target text and the reference bytes in the identity of the packed row.
        if cache:
            h = hashlib.sha256(r["text"].encode())
            for audio_file in filter(None, (r["audio"], ref_audio)):
                stamp = Path(audio_file).stat()
                key = (audio_file, stamp.st_size, stamp.st_mtime_ns)
                if key not in hashes:
                    with open(audio_file, "rb") as f:
                        hashes[key] = hashlib.file_digest(f, "sha256").digest()
                h.update(hashes[key])
            path = directory / (h.hexdigest() + ".safetensors")
            if path.exists():
                counts["hits"] += 1
                return load_file(str(path), device=str(device))
        audio = waveform(r["audio"])
        reference = waveform(ref_audio) if ref_audio else None
        tokens = net.text_tokenizer(r["text"])
        positions = len(tokens) + 2 + math.ceil(audio.size(-1) / pack.patch_len)
        if reference is not None:
            positions += 2 + math.ceil(reference.size(-1) / pack.patch_len)
        if positions > net.config.max_length:
            raise ValueError(
                f"{r['id']} exceeds {net.config.max_length} positions. "
                "Split the clip or increase max_length."
            )
        sample = pack(
            audio,
            torch.tensor([tokens], device=device),
            torch.ones(1, dtype=torch.long, device=device),
            torch.zeros(1, dtype=torch.long, device=device),
            [False],
            ref_audio_tokens=reference,
        )
        batch = {
            name: sample[name]
            for name in (
                "text_tokens",
                "text_mask",
                "audio_feats",
                "audio_mask",
                "loss_mask",
                "position_ids",
                "labels",
            )
        }
        if cache:
            counts["misses"] += 1
            save_file({k: t.cpu().contiguous() for k, t in batch.items()}, str(path) + ".part")
            Path(str(path) + ".part").replace(path)
        return batch

    def loss(r, progress):
        batch = process(r)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == "bfloat16"):
            out = net(**batch, progress=progress)
        return out["loss/diff"] + out["loss/stop"]

    dev = rows(recordings / "heldout.jsonl")

    @torch.no_grad()
    def evaluate():
        net.eval()
        values = []
        for i, r in enumerate(dev):
            torch.manual_seed(2020 + i)
            values.append(float(loss(r, 1.0)))
        return values

    train_data = rows(recordings / "train.jsonl")
    with stage_blocks(net, device, streamed) as staged:
        if streamed:
            net.to(device)
        before = evaluate()
        net.train()
        vae.eval()
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(params.values(), lr=learning_rate)
        log = []
        start = time.perf_counter()
        for i in range(steps):
            r = train_data[i % len(train_data)]
            sync(device)
            tic = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            total = loss(r, i / steps)
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite training loss")
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            sync(device)
            log.append(
                {
                    "step": i + 1,
                    "id": r["id"],
                    "loss": float(total.detach()),
                    "grad_norm": float(norm),
                    "seconds": time.perf_counter() - tic,
                }
            )
            if on_step is not None:
                on_step(log[-1])
            print(json.dumps(log[-1]), flush=True)
        wall = time.perf_counter() - start
        state = {k: v.detach().cpu().contiguous() for k, v in params.items()}
        delta = math.sqrt(
            sum(float((v - initial[k]).double().square().sum()) for k, v in state.items())
        )
        after = evaluate()
    if not math.isfinite(delta) or delta <= 0 or not np.isfinite(before + after).all():
        raise ValueError("Invalid parameter update or evaluation")
    dest = run / "adapter"
    dest.mkdir()
    save_file(state, str(dest / "lora_weights.safetensors"))
    (dest / "lora_config.json").write_text(
        json.dumps({"base_model": meta["model"], "lora_config": lora.model_dump()})
    )
    report = {
        "model": meta["model"],
        "revision": meta["revision"],
        "source_revision": meta["source_revision"],
        "trainer": "upstream VoxCPM2Model native diffusion and stop losses",
        "scope": "LoRA on both LM-to-DiT projections",
        "cache": counts if cache else None,
        "dtype": dtype,
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "poros_streamed_blocks": staged,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
        "trainable": sum(v.numel() for v in state.values()),
        "adapter_delta_l2": delta,
        "heldout_before": before,
        "heldout_after": after,
        "heldout_ids": [r["id"] for r in dev],
        "steps": log,
        "training_wall_seconds": wall,
    }
    (run / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def inference_model(base, adapter, adapted, device):
    from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

    lora = LoRAConfig(**json.loads((adapter / "lora_config.json").read_text())["lora_config"])
    if device.type == "cpu":
        model = mmap_cpu_model(base, lora, inference=True).eval()
    else:
        model = VoxCPM2Model.from_local(
            str(base), device=str(device), optimize=False, lora_config=lora
        )
    if adapted:
        loaded, skipped = model.load_lora_weights(str(adapter))
        expected = load_file(str(adapter / "lora_weights.safetensors"))
        named = dict(model.named_parameters())
        if (
            skipped
            or set(loaded) != set(expected)
            or not all(
                torch.equal(named[k].detach().cpu(), value.to(named[k].dtype))
                for k, value in expected.items()
            )
        ):
            raise ValueError("Inference adapter reload mismatch")
    else:
        model.set_lora_enabled(False)
    return model


def generate(model, target, prompt_cache, steps, seed, max_frames=None):
    # PyPI 2.0.3 consumes the process-local RNG. Newer native code also accepts a seed.
    torch.manual_seed(seed)
    supports_seed = "seed" in inspect.signature(model._generate_with_prompt_cache).parameters
    used = 1 + len(model.text_tokenizer(target))
    if prompt_cache:
        used += 2 + len(prompt_cache["ref_audio_feat"])
    available = model.config.max_length - used
    if available < 3:
        raise ValueError("Script and reference exceed the VoxCPM2 context window")
    wav, _, _ = model.generate_with_prompt_cache(
        target_text=target,
        prompt_cache=prompt_cache,
        max_len=min(max_frames, available) if max_frames else available,
        inference_timesteps=steps,
        retry_badcase=False,
        **({"seed": seed} if supports_seed else {}),
    )
    audio = wav.float().reshape(-1).cpu().numpy()
    if not len(audio) or not np.isfinite(audio).all() or np.abs(audio).max() <= 1e-5:
        raise ValueError("Invalid generated speech")
    return audio


def synthesize(run, recordings, arm, device):
    model = inference_model(run / "base-runtime", run / "adapter", arm == "adapted", device)
    ref = rows(recordings / "reference.jsonl")[0]["audio"]
    prompt = model.build_prompt_cache(reference_wav_path=ref)
    report = []
    for i, row in enumerate(rows(recordings / "heldout.jsonl")):
        instruction = row.get("instruction", "").strip()
        target = f"({instruction}){row['text']}" if instruction else row["text"]
        sampling_seed = int(row.get("seed", 2020 + i))
        audio = generate(model, target, prompt, 10, sampling_seed, max_frames=200)
        out = run / f"{arm}-{row['id']}.wav"
        sr = model.sample_rate
        sf.write(out, audio, sr)
        report.append(
            {
                "id": row["id"],
                "text": row["text"],
                "instruction": instruction,
                "seed": sampling_seed,
                "wav": out.name,
                "seconds": len(audio) / sr,
                "sample_rate": sr,
            }
        )
    (run / f"{arm}-samples.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workdir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--streamed",
        action="store_true",
        help="Stage both language stacks and both acoustic stacks with Poros.",
    )
    p.add_argument("--cache", action="store_true")
    p.add_argument("--phase", choices=("all", "train", "base", "adapted"), default="all")
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if args.steps < 1 or args.threads < 1:
        p.error("Positive step and thread counts are required.")
    torch.set_num_threads(args.threads)
    run = args.output.resolve()
    if args.phase == "all":
        run.mkdir(parents=True, exist_ok=False)
        for phase in ("train", "base", "adapted"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--phase", phase], check=True)
        return
    run.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.workdir / "voxcpm2.json").read_text())
    sys.path.insert(0, str(Path(meta["source"]) / "src"))
    device = torch.device("cpu" if args.device == "cpu" else "cuda:0")
    dtype = (
        "bfloat16"
        if device.type == "cpu" or torch.cuda.get_device_capability(device)[0] >= 8
        else "float32"
    )
    if args.phase == "train":
        train(
            run,
            meta,
            args.workdir / "recordings",
            args.steps,
            args.cache,
            device,
            dtype,
            args.streamed,
        )
    else:
        synthesize(run, args.workdir / "recordings", args.phase, device)


def public_job(spec_path):
    """Worker entry point in an isolated VoxCPM Python environment."""
    from importlib.metadata import version

    from huggingface_hub import snapshot_download

    job = json.loads(Path(spec_path).read_text())
    device = torch.device(job["device"] or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA unavailable in the VoxCPM interpreter. Select CPU or install CUDA torch."
        )
    torch.set_num_threads(job["threads"])
    dtype = "bfloat16" if device.type == "cpu" or torch.cuda.is_bf16_supported() else "float32"
    meta = dict(job["source"])
    meta["source_revision"] = "voxcpm==" + version("voxcpm")
    if meta["base"] is None:
        meta["base"] = snapshot_download(
            meta["model"],
            revision=meta["revision"],
            allow_patterns=job["files"],  # poros.diffusion.direct_vox.FILES
        )
    run = Path(job["work"])
    if job["phase"] == "train":
        from poros.core.events import EventWriter, PorosEvent

        events = EventWriter(run)
        events.emit(PorosEvent(event_type="setup", data={"media": "voice", "model": "voxcpm2"}))

        def step_event(entry):
            events.emit(
                PorosEvent(
                    event_type="step",
                    step=entry["step"] - 1,
                    data={
                        "loss": entry["loss"],
                        "grad_norm": entry["grad_norm"],
                        "lr": job["learning_rate"],
                        "s_per_step": entry["seconds"],
                    },
                )
            )

        train(
            run,
            meta,
            Path(job["recordings"]),
            job["steps"],
            job["cache"],
            device,
            dtype,
            job["execution"] == "streamed",
            rank=job["rank"],
            learning_rate=job["learning_rate"],
            seed=job["seed"],
            max_length=job["max_length"],
            on_step=step_event,
        )
    else:
        base = released_base(meta, run, dtype, job["max_length"])
        model = inference_model(base, Path(job["adapter"]), not job["base"], device)
        cache = (
            model.build_prompt_cache(reference_wav_path=job["reference_audio"])
            if job["reference_audio"]
            else None
        )
        target = f"({job['direction']}){job['prompt']}" if job["direction"] else job["prompt"]
        audio = generate(model, target, cache, job["steps"], job["seed"])
        sf.write(run / "sample.wav", audio, model.sample_rate)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--media-job":
        try:
            public_job(sys.argv[2])
        except ImportError as exc:
            print(f"VoxCPM2 runtime dependency: {exc}", file=sys.stderr)
            raise SystemExit(5) from exc
    else:
        main()
