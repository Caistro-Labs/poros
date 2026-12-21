"""LTX-2 LoRA on synchronized clips using the native joint audio/video transformer."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import tempfile
import time
import wave
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from poros.core.errors import PorosConfigError, PorosDataError, PorosStepCheckError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion.data import read_splits
from poros.diffusion.ffmpeg import ffmpeg
from poros.diffusion.output import StageOutputExists, stage_directory
from poros.diffusion.publish import publish
from poros.diffusion.recipe import settings_error
from poros.diffusion.stream import placements, train_placed
from poros.runs import write_json

BASE = "Lightricks/LTX-2"
REVISION = "64f65d09e0b76c96202b5bc09997673184cf9b5d"
# The files LTX2Pipeline loads. Diffusers alone would also fetch the Gemma text encoder's second
# copy (text_encoder/diffusion_pytorch_model-*, 51.6 GB: Transformers opens model-*) and the
# latent upsampler (1 GB), which no component names.
_PARTS = ("transformer", "vae", "audio_vae", "connectors", "vocoder")
FILES = ["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/config.json",
         "text_encoder/model*", *(f"{p}/config.json" for p in _PARTS),
         *(f"{p}/diffusion_pytorch_model*" for p in _PARTS)]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    local_model: Path | None = None
    validation_data: Path | None = None
    device: Literal["cpu", "cuda"] = "cuda"
    train_dtype: Literal["bf16", "fp32"] = "bf16"
    execution: Literal["auto", "streamed", "resident"] = "auto"
    audio_mode: Literal["joint", "audio-to-video"] = "joint"
    steps: int = Field(default=100, gt=0)
    learning_rate: float = Field(default=1e-4, gt=0)
    rank: int = Field(default=8, gt=0)
    seed: int = Field(default=42, ge=0, lt=2**32)
    width: int = Field(default=768, ge=32, multiple_of=32)
    height: int = Field(default=512, ge=32, multiple_of=32)
    frames: int = Field(default=49, gt=1)
    fps: int = Field(default=24, ge=1, le=120)
    max_sequence_length: int = Field(default=1024, ge=1, le=1024)

    @model_validator(mode="before")
    @classmethod
    def platform_defaults(cls, values):
        if isinstance(values, dict) and values.get("device") == "cpu":
            return {"train_dtype": "fp32", **values}
        return values

    @model_validator(mode="after")
    def valid_window(self):
        if (self.frames - 1) % 8:
            raise ValueError("LTX-2 clips require 8k+1 frames")
        return self


def _device(name):
    from poros.diffusion import accel

    accel.mac_only(name, "LTX-2")
    if name == "cuda" and not torch.cuda.is_available():
        raise PorosConfigError("LTX-2 requested CUDA on a machine without an available CUDA device")
    return torch.device(name)


def _pipeline(cfg):
    try:
        from diffusers import LTX2Pipeline
        from peft import LoraConfig  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        raise PorosConfigError(
            "Install poros-train[media] to use LTX-2 with Diffusers 0.38, Gemma3 and PEFT."
        ) from exc
    dtype = torch.float32 if cfg.train_dtype == "fp32" else torch.bfloat16
    if cfg.local_model is not None:
        if not (cfg.local_model / "model_index.json").is_file():
            raise PorosConfigError(
                "local_model must be a complete Diffusers LTX-2 pipeline directory"
            )
        return LTX2Pipeline.from_pretrained(
            str(cfg.local_model), torch_dtype=dtype, local_files_only=True
        )
    from huggingface_hub import snapshot_download

    root = snapshot_download(BASE, revision=REVISION, allow_patterns=FILES)
    return LTX2Pipeline.from_pretrained(root, torch_dtype=dtype, local_files_only=True)


def _ffmpeg(*args, input_bytes=None):
    cmd = [
        ffmpeg(),
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        *map(str, args),
    ]
    result = subprocess.run(cmd, input=input_bytes, capture_output=True)
    if result.returncode:
        raise PorosDataError(
            f"FFmpeg could not process the media: {result.stderr.decode(errors='replace')[-1000:]}"
        )
    return result.stdout


def _streams(source):
    """Each stream's codec_type, start_time and duration, as ffprobe reports them. Without
    ffprobe (FFmpeg from imageio-ffmpeg alone): the first video and audio streams' first decoded
    frame gives the start, in microseconds (framecrc), and the duration is N/A, as ffprobe gives
    it for some files: the decodes after this check count the frames and samples."""
    probe = shutil.which("ffprobe")
    if probe:
        result = subprocess.run(
            [probe, "-v", "error", "-show_entries", "stream=codec_type,start_time,duration",
             "-of", "json", str(source)],
            capture_output=True,
        )
        if result.returncode:
            raise PorosDataError(f"Cannot inspect media streams in {source}")
        return json.loads(result.stdout)["streams"]
    streams = []
    for kind in ("video", "audio"):
        result = subprocess.run(
            [ffmpeg(), "-nostdin", "-v", "error", "-copyts", "-i", str(source), "-map",
             f"0:{kind[0]}:0?", f"-frames:{kind[0]}", "1", "-enc_time_base", "1:1000000",
             "-f", "framecrc", "-"],
            capture_output=True,
        )
        first = [line.split(",") for line in result.stdout.decode().splitlines()
                 if line.strip() and not line.startswith("#")]
        if first:  # none: no such stream, refused below by name
            streams.append({"codec_type": kind, "start_time": f"{int(first[0][2]) / 1e6:.6f}",
                            "duration": "N/A"})
    return streams


def _check_streams(source, cfg, *, paired):
    if not Path(source).is_file():
        raise PorosDataError(f"Media file does not exist: {source}")
    streams = _streams(source)
    first = {}
    for item in streams:
        first.setdefault(item["codec_type"], item)
    required = ("video", "audio") if paired else ("audio",)
    for kind in required:
        if kind not in first:
            raise PorosDataError(f"Missing {kind} stream in {source}")
        duration = first[kind].get("duration", "N/A")
        if duration != "N/A" and float(duration) + 1e-5 < cfg.frames / cfg.fps:
            raise PorosDataError(f"Need {cfg.frames / cfg.fps:.3f}s of {kind} in {source}")
    if paired:
        starts = [first[k].get("start_time", "N/A") for k in required]
        if "N/A" in starts or abs(float(starts[0]) - float(starts[1])) > 0.001:
            raise PorosDataError(
                f"Align the first audio and video presentation timestamps in {source}"
            )


def _waveform(source, cfg, rate):
    duration = cfg.frames / cfg.fps
    raw = _ffmpeg(
        "-i",
        source,
        "-map",
        "0:a:0",
        "-af",
        f"aresample={rate}:async=1:first_pts=0",
        "-t",
        str(duration),
        "-ac",
        "2",
        "-ar",
        str(rate),
        "-f",
        "f32le",
        "pipe:1",
    )
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    if abs(len(samples) - round(duration * rate)) > 1 or not np.isfinite(samples).all():
        raise PorosDataError(f"Need {duration:.3f}s of finite, synchronized audio in {source}")
    return torch.from_numpy(samples.T.copy())


def _video(source, cfg):
    filters = (
        f"fps={cfg.fps}:start_time=0,scale={cfg.width}:{cfg.height}:"
        f"force_original_aspect_ratio=increase,crop={cfg.width}:{cfg.height}"
    )
    raw = _ffmpeg(
        "-i",
        source,
        "-map",
        "0:v:0",
        "-vf",
        filters,
        "-frames:v",
        cfg.frames,
        "-pix_fmt",
        "rgb24",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    )
    if len(raw) != cfg.frames * cfg.width * cfg.height * 3:
        raise PorosDataError(f"Need {cfg.frames} video frames at {cfg.fps} fps in {source}")
    frames = torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).reshape(
        cfg.frames, cfg.height, cfg.width, 3
    )
    return frames.permute(3, 0, 1, 2).unsqueeze(0).float().div_(127.5).sub_(1)


def _audio_latent(pipe, waveform):
    from transformers.audio_utils import mel_filter_bank

    # The upstream LTX-2 audio encoder takes stereo log-magnitude Slaney mel, 1024-point FFT.
    rate, hop, bins = (
        pipe.audio_sampling_rate,
        pipe.audio_hop_length,
        pipe.audio_vae.config.mel_bins,
    )
    fb = mel_filter_bank(513, bins, 0.0, rate / 2, rate, norm="slaney", mel_scale="slaney")
    magnitude = torch.stft(
        waveform, 1024, hop_length=hop, window=torch.hann_window(1024), return_complex=True
    ).abs()
    mel = (magnitude.transpose(1, 2) @ torch.from_numpy(fb).float()).clamp_min_(1e-5).log_()
    mel = mel.unsqueeze(0).to(pipe.audio_vae.device, pipe.audio_vae.dtype)
    return pipe.audio_vae.encode(mel).latent_dist.mode()


def _audio_tokens(pipe, latent):
    return pipe._normalize_audio_latents(
        pipe._pack_audio_latents(latent), pipe.audio_vae.latents_mean, pipe.audio_vae.latents_std
    )


@torch.no_grad()
def _features(pipe, source, caption, cfg):
    # Keep frozen encoders on CPU. Each row is encoded once into an on-disk feature file.
    raw_video = _video(source, cfg).to(pipe.vae.dtype)
    latent = pipe.vae.encode(raw_video).latent_dist.mode()
    video = pipe._normalize_latents(
        latent, pipe.vae.latents_mean, pipe.vae.latents_std, pipe.vae.config.scaling_factor
    )
    audio = _audio_latent(pipe, _waveform(source, cfg, pipe.audio_sampling_rate))
    embeds, mask, _, _ = pipe.encode_prompt(
        caption,
        do_classifier_free_guidance=False,
        max_sequence_length=cfg.max_sequence_length,
        device="cpu",
    )
    vtext, atext, mask = pipe.connectors(embeds, mask, padding_side=pipe.tokenizer.padding_side)
    return dict(
        video=pipe._pack_latents(
            video, pipe.transformer_spatial_patch_size, pipe.transformer_temporal_patch_size
        ),
        audio=_audio_tokens(pipe, audio),
        video_text=vtext,
        audio_text=atext,
        mask=mask,
        shape=torch.tensor(latent.shape[2:]),
    )


def _joint_loss(model, row, cfg, generator):
    device, dtype = model.proj_in.weight.device, model.proj_in.weight.dtype
    video, audio = (row[name].to(device).float() for name in ("video", "audio"))
    sigma = torch.rand(1, device=device, generator=generator)
    eps = torch.randn(video.shape, device=device, generator=generator)
    is_joint = cfg.audio_mode == "joint"
    a_eps = torch.randn(audio.shape, device=device, generator=generator) if is_joint else None
    a_input = audio.lerp(a_eps, sigma) if is_joint else audio
    time = sigma * 1000
    audio_time = time if is_joint else torch.zeros_like(time)
    frames, height, width = row["shape"].tolist()
    pv, pa = model(
        hidden_states=video.lerp(eps, sigma).to(dtype),
        audio_hidden_states=a_input.to(dtype),
        encoder_hidden_states=row["video_text"].to(device, dtype),
        audio_encoder_hidden_states=row["audio_text"].to(device, dtype),
        encoder_attention_mask=row["mask"].to(device),
        audio_encoder_attention_mask=row["mask"].to(device),
        timestep=time,
        sigma=time,
        audio_timestep=audio_time,
        audio_sigma=audio_time,
        num_frames=frames,
        height=height,
        width=width,
        audio_num_frames=audio.shape[1],
        fps=cfg.fps,
        isolate_modalities=False,
        return_dict=False,
    )
    video_loss = torch.nn.functional.mse_loss(pv.float(), eps - video)
    audio_loss = torch.nn.functional.mse_loss(pa.float(), a_eps - audio) if is_joint else None
    return video_loss, audio_loss


def train(family, *, data: Path, output: Path, **settings):
    try:
        cfg = Settings(**settings)
    except ValidationError as exc:
        raise settings_error(exc, "dataset-to-adapter-with-flux-wan-voxcpm2-and-ltx-2") from None
    if cfg.local_model is not None:
        cfg.local_model = cfg.local_model.resolve()
    device = _device(cfg.device)
    rows, held = read_splits(data, cfg.validation_data, "video")
    for path in dict.fromkeys(source for source, _ in rows + held):
        _check_streams(path, cfg, paired=True)
    try:
        with stage_directory(output) as stage:
            result = _train(cfg, device, rows, held, stage)
            from poros.media import _mark_run

            _mark_run(stage, family)
        return result
    except StageOutputExists as exc:
        raise PorosConfigError(str(exc)) from exc


@torch.no_grad()
def _evaluate(transformer, cfg, device, feature_files):
    from safetensors.torch import load_file

    # Recreate the same sigma and noise for each before/after pair without consuming training RNG.
    generator = torch.Generator(device=device).manual_seed(cfg.seed + 100000)
    totals = {}
    transformer.eval()
    try:
        for filename in feature_files:
            video, audio = _joint_loss(transformer, load_file(filename), cfg, generator)
            losses = {"video_loss": video, "loss": video}
            if audio is not None:
                losses.update(audio_loss=audio, loss=video + audio)
            for name, value in losses.items():
                number = value.item()
                if not math.isfinite(number):
                    raise PorosStepCheckError(f"Non-finite held-out LTX-2 {name}")
                totals[name] = totals.get(name, 0.0) + number
    finally:
        transformer.train()
    return {key: total / len(feature_files) for key, total in totals.items()}


def _train(cfg, device, rows, held, output):
    from peft import LoraConfig, get_peft_model_state_dict
    from safetensors.torch import load_file, save_file

    started = time.perf_counter()
    pipe = _pipeline(cfg)
    pipe.transformer.train().requires_grad_(False)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.seed)
        pipe.transformer.add_adapter(
            LoraConfig(
                r=cfg.rank, lora_alpha=cfg.rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"]
            )
        )
    trainables = [p for p in pipe.transformer.parameters() if p.requires_grad]
    for p in trainables:
        p.data = p.data.float()
    writer = EventWriter(output)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    shuffle = random.Random(cfg.seed)
    order = list(range(len(rows)))
    with tempfile.TemporaryDirectory(dir=output) as directory:
        work = Path(directory)
        for i, (source, caption) in enumerate(rows + held):
            features = _features(pipe, source, caption, cfg)
            save_file(
                {k: v.contiguous().clone() for k, v in features.items()}, work / f"{i}.safetensors"
            )
            del features
        # LoRA updates and export only need the transformer once all paired features exist.
        for component in ("text_encoder", "connectors", "vae", "audio_vae", "vocoder"):
            setattr(pipe, component, None)
        prepared = time.perf_counter()
        opt = torch.optim.AdamW(trainables, lr=cfg.learning_rate)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        validation = {}
        held_files = [work / f"{len(rows) + i}.safetensors" for i in range(len(held))]
        def run(manager, updated):
            nonlocal losses
            rng.manual_seed(cfg.seed)  # a retry after an early out-of-memory starts the same
            shuffle.seed(cfg.seed)
            order.sort()
            if held_files:
                before = _evaluate(pipe.transformer, cfg, device, held_files)
                validation.update({f"held_out_{k}_before": v for k, v in before.items()})
            start_bytes = manager.h2d_bytes_total if manager else 0
            start_training = time.perf_counter()
            for i in range(cfg.steps):
                position = i % len(order)
                if position == 0:
                    shuffle.shuffle(order)
                row = load_file(work / f"{order[position]}.safetensors")
                opt.zero_grad(set_to_none=True)
                video_loss, audio_loss = _joint_loss(pipe.transformer, row, cfg, rng)
                loss = video_loss + audio_loss if audio_loss is not None else video_loss
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(trainables, 1.0)
                if not torch.isfinite(loss) or not torch.isfinite(norm):
                    raise PorosStepCheckError(f"Non-finite LTX-2 update at step {i + 1}")
                opt.step()
                updated.append(i)
                losses = {
                    "loss": loss.item(),
                    "video_loss": video_loss.item(),
                    "audio_loss": audio_loss.item() if audio_loss is not None else None,
                }
                writer.emit(PorosEvent(event_type="step", step=i, data=losses))  # from 0
            staged = [block.weight_size_bytes for block in manager.blocks] if manager else []
            transferred = manager.h2d_bytes_total - start_bytes if manager else 0
            elapsed = time.perf_counter() - start_training
            if held_files:
                after = _evaluate(pipe.transformer, cfg, device, held_files)
                validation.update({f"held_out_{k}_after": v for k, v in after.items()})
            return staged, transferred, elapsed

        losses = {}
        placement, (staged, transferred, elapsed) = train_placed(
            pipe.transformer, device, cfg.execution, run)
        adapter = work / "adapter"
        state = {
            k: v.detach().cpu().contiguous()
            for k, v in get_peft_model_state_dict(pipe.transformer).items()
        }
        pipe.save_lora_weights(adapter, transformer_lora_layers=state)
        write_json(
            adapter / "ltx.json",
            {
                "base": str(cfg.local_model or BASE),
                "revision": None if cfg.local_model else REVISION,
                "settings": cfg.model_dump(mode="json"),
                "placement": placement,
            },
        )
        adapter.rename(output / "adapter")
    metrics = dict(
        **losses,
        **validation,
        steps=cfg.steps,
        train_clips=len(rows),
        validation_rows=len(held),
        staged_base_bytes=sum(staged),
        largest_stage_bytes=max(staged, default=0),
        h2d_bytes=transferred,
        prepare_seconds=prepared - started,
        training_seconds=elapsed,
        steps_per_second=cfg.steps / elapsed,
        trainable_parameters=sum(p.numel() for p in trainables),
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    )
    write_json(
        output / "receipt.json",
        {
            "media": "video",
            "base": str(cfg.local_model or BASE),
            "revision": None if cfg.local_model else REVISION,
            **cfg.model_dump(mode="json"),
            **metrics,
            "placement": placement,
        },
    )
    return metrics


@contextmanager
def _fixed_audio(model, tokens):
    # Upstream A2V uses clean acoustic tokens, audio sigma=0, and working A→V attention.
    # Pin every transformer invocation, including both branches of classifier-free guidance.
    def pin(_module, args, kw):
        incoming = kw["audio_hidden_states"]
        kw["audio_hidden_states"] = tokens.to(incoming).expand(incoming.shape[0], -1, -1)
        kw["audio_timestep"] = torch.zeros_like(kw["timestep"])
        kw["audio_sigma"] = kw["audio_timestep"]
        return args, kw

    hook = model.register_forward_pre_hook(pin, with_kwargs=True)
    try:
        yield
    finally:
        hook.remove()


def _mux(output, frames, cfg, waveform, rate, reference):
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise PorosConfigError("LTX-2 samples require an .mp4 output")
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = np.asarray(frames)
    if frames.shape != (cfg.frames, cfg.height, cfg.width, 3) or not np.isfinite(frames).all():
        raise PorosDataError("LTX-2 produced invalid video frames")
    pixels = (frames.clip(0, 1) * 255).round().astype(np.uint8)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory)
        audio_source = reference
        if audio_source is None:
            samples = waveform.detach().float().cpu()
            if (
                samples.ndim != 2
                or samples.shape[0] != 2
                or not samples.numel()
                or not samples.isfinite().all()
            ):
                raise PorosDataError("LTX-2 produced invalid stereo audio")
            pcm = samples.T.clamp(-1, 1).mul(32767).round().to(torch.int16).numpy().astype("<i2")
            audio_source = work / "generated.wav"
            with wave.open(str(audio_source), "wb") as wav:
                wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm.tobytes())
        temp_output = work / "sample.mp4"
        _ffmpeg(
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{cfg.width}x{cfg.height}",
            "-r",
            cfg.fps,
            "-i",
            "pipe:0",
            "-i",
            audio_source,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            str(cfg.frames / cfg.fps),
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-af",
            "aresample=async=1:first_pts=0",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            temp_output,
            input_bytes=pixels.tobytes(),
        )
        publish(temp_output, output)


@torch.no_grad()
def sample(family, run: Path, *, prompt, output: Path, seed, steps, device, base, **conditioning):
    if output.suffix.lower() != ".mp4":
        raise PorosConfigError("LTX-2 samples require an .mp4 output")
    reference = conditioning.pop("reference_audio", None)
    unexpected = sorted(k for k, v in conditioning.items() if v is not None)
    if unexpected:
        raise PorosConfigError(f"LTX-2 does not accept {', '.join(unexpected)}")
    cfg = Settings(**json.loads((run / "adapter" / "ltx.json").read_text())["settings"])
    if cfg.audio_mode == "audio-to-video" and reference is None:
        raise PorosConfigError("Supply reference_audio for this audio-to-video adapter")
    reference_wave = None
    if reference is not None:
        _check_streams(reference, cfg, paired=False)
        rate = 16000  # Pinned LTX-2 encoder rate.
        if cfg.local_model:
            codec = json.loads((cfg.local_model / "audio_vae" / "config.json").read_text())
            rate = codec.get("sample_rate", rate)
        reference_wave = _waveform(reference, cfg, rate)
    dev = _device(device or cfg.device)
    if dev.type == "cpu" and cfg.device != "cpu":
        cfg = cfg.model_copy(update={"train_dtype": "fp32"})
    pipe = _pipeline(cfg)
    if not base:
        pipe.load_lora_weights(
            str(run / "adapter"),
            weight_name="pytorch_lora_weights.safetensors",
            local_files_only=True,
        )
    raw_audio = None
    context = nullcontext()
    if reference is not None:
        raw_audio = _audio_latent(pipe, reference_wave)
        context = _fixed_audio(pipe.transformer, _audio_tokens(pipe, raw_audio))
    if dev.type == "cuda" and placements(pipe.transformer, dev, cfg.execution)[0] == "streamed":
        pipe.enable_sequential_cpu_offload(device=dev)
    else:
        pipe.to(dev)
    with context:
        frames, audio = pipe(
            prompt=prompt,
            width=cfg.width,
            height=cfg.height,
            num_frames=cfg.frames,
            frame_rate=float(cfg.fps),
            num_inference_steps=steps,
            audio_latents=raw_audio.to(dev) if raw_audio is not None else None,
            max_sequence_length=cfg.max_sequence_length,
            output_type="np",
            generator=torch.Generator(device=dev).manual_seed(seed),
            return_dict=False,
        )
    _mux(output, frames[0], cfg, audio[0], pipe.vocoder.config.output_sampling_rate, reference)
    return "video"
