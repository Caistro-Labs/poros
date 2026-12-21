"""Train a U-Net attention adapter and reload it into its original diffusion pipeline."""

from __future__ import annotations

import json
import math
import resource
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub.constants import HF_HUB_OFFLINE
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file

from poros.core.errors import PorosConfigError, PorosDataError, PorosStepCheckError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion import accel
from poros.diffusion.data import audio_tensor, image_tensor, read_splits
from poros.diffusion.noise import training_pair
from poros.diffusion.publish import publish
from poros.diffusion.recipe import Recipe
from poros.diffusion.resume import Resume, stamped
from poros.diffusion.stream import execution, placements, train_placed
from poros.runs import write_json


def host_peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


def _device(name):
    return accel.device(name, "This recipe requests CUDA. For a CPU run set device: cpu.")


def _pipeline(recipe, source, revision, training=False):
    from diffusers import AudioLDMPipeline, StableDiffusionPipeline

    cls = AudioLDMPipeline if recipe.media == "audio" else StableDiffusionPipeline
    if recipe.local_model:
        index = recipe.local_model / "model_index.json"
        if not index.is_file() or json.loads(index.read_text()).get("_class_name") != cls.__name__:
            raise PorosConfigError(f"{recipe.local_model} must be a {cls.__name__} snapshot")
    extras = (
        {"safety_checker": None, "feature_extractor": None, "requires_safety_checker": False}
        if recipe.media == "video" or (training and recipe.media == "image")
        else {}
    )
    local = bool(recipe.local_model) or HF_HUB_OFFLINE
    if recipe.media == "video" and recipe.train_dtype == "bf16":
        extras["torch_dtype"] = torch.bfloat16
    pipe = cls.from_pretrained(source, revision=revision, local_files_only=local, **extras)
    if recipe.media == "video":
        from poros.diffusion.video import pipeline

        pipe = pipeline(pipe, recipe)
    pipe.set_progress_bar_config(disable=True)
    if recipe.media == "audio" and (
        pipe.vocoder.config.sampling_rate != 16000
        or pipe.vocoder.config.model_in_dim != 64
        or math.prod(pipe.vocoder.config.upsample_rates) != 160
    ):
        raise PorosConfigError("The audio recipe requires AudioLDM's 16 kHz, 64-bin frontend")
    return pipe


def _adapter(unet, rank, dtype=torch.float32, temporal=False):
    unet.to(dtype=dtype).requires_grad_(False)
    targets = (
        r".*\.motion_modules\..*\.to_(q|k|v|out\.0)$"
        if temporal
        else ["to_q", "to_k", "to_v", "to_out.0"]
    )
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, bias="none", target_modules=targets))
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # retain small updates and optimizer moments in fp32


@torch.no_grad()
def _encode(pipe, recipe, rows, cache, device):
    pipe.vae.eval().to(device)
    pipe.text_encoder.eval().to(device)
    for i, (asset, caption) in enumerate(rows):
        try:
            with accel.mac_oom():
                if recipe.media == "video":
                    from poros.diffusion.video import encode

                    mean, std = encode(pipe, asset, recipe, device)
                    cond, _ = pipe.encode_prompt(caption, device, 1, False)
                    save_file(
                        {"mean": mean, "std": std, "condition": cond.cpu().contiguous()},
                        cache / f"{i}.safetensors",
                    )
                    continue
                if recipe.media == "audio":
                    pixels = audio_tensor(asset, recipe.audio_frames)
                    cond = pipe._encode_prompt(caption, device, 1, False)
                else:
                    pixels = image_tensor(asset, recipe.image_size)
                    cond, _ = pipe.encode_prompt(caption, device, 1, False)
        except torch.OutOfMemoryError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            raise PorosDataError(f"Cannot encode {asset}: {exc}") from exc
        dist = pipe.vae.encode(pixels.to(device)).latent_dist
        # Cache posterior statistics, not one VAE draw. Repeated rows get fresh samples.
        save_file(
            {
                "mean": dist.mean.cpu().contiguous(),
                "std": dist.std.cpu().contiguous(),
                "condition": cond.cpu().contiguous(),
            },
            cache / f"{i}.safetensors",
        )
    pipe.vae.to("cpu")
    pipe.text_encoder.to("cpu")


def _loss(pipe, recipe, scheduler, cache_file, device, generator):
    latent = load_file(cache_file, device=str(device))
    if recipe.media == "music":
        from poros.diffusion.music import loss

        return loss(
            pipe,
            latent,
            fused=recipe.kernel == "triton",
            heads_only=recipe.music_target == "codec_heads",
        )
    mean, std = latent["mean"], latent["std"]
    draw = torch.randn(mean.shape, device=device, generator=generator)
    clean = (mean + std * draw) * pipe.vae.config.scaling_factor
    noise = torch.randn(clean.shape, device=device, generator=generator)
    t = torch.randint(
        scheduler.config.num_train_timesteps, (1,), device=device, generator=generator
    )
    noisy, target = training_pair(scheduler, clean, noise, t, recipe.kernel == "triton")
    noisy = noisy.to(pipe.unet.dtype)
    cond = latent["condition"].to(pipe.unet.dtype)
    if recipe.media == "video":
        cond = cond.repeat_interleave(clean.shape[2], dim=0)
    kwargs = (
        {"encoder_hidden_states": None, "class_labels": cond}
        if recipe.media == "audio"
        else {"encoder_hidden_states": cond}
    )
    return F.mse_loss(pipe.unet(noisy, t, **kwargs).sample.float(), target.float())


@torch.no_grad()
def _evaluate(pipe, recipe, scheduler, cache, first, count, device):
    # Keep the draw, noise and timestep fixed between the initial and final held-out passes.
    gen = torch.Generator(device=device).manual_seed(recipe.seed + 1)
    net = pipe.decoder if recipe.media == "music" else pipe.unet
    training = net.training
    net.eval()
    try:
        vals = [
            _loss(pipe, recipe, scheduler, cache / f"{i}.safetensors", device, gen).item()
            for i in range(first, first + count)
        ]
        if not all(math.isfinite(v) for v in vals):
            raise PorosStepCheckError("Non-finite held-out diffusion loss")
        return sum(vals) / count
    finally:
        net.train(training)


def train(recipe: Recipe):
    if recipe.cache_music_hidden and (
        recipe.media != "music" or recipe.music_target != "codec_heads"
    ):
        raise PorosConfigError("Hidden caching requires media: music and music_target: codec_heads")
    if (
        recipe.media == "music"
        and recipe.music_target == "codec_heads"
        and recipe.kernel == "triton"
    ):
        raise PorosConfigError("Trainable codec output heads use kernel: reference")
    device = _device(recipe.device)
    if recipe.kernel == "triton" and device.type != "cuda":
        raise PorosConfigError("The Triton diffusion kernel requires CUDA")
    dtype = torch.bfloat16 if recipe.train_dtype == "bf16" else torch.float32
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise PorosConfigError("This CUDA device cannot train with bf16. Set train_dtype: fp32.")
    from poros.diffusion.output import StageOutputExists, stage_directory

    try:  # a failed run leaves no directory behind
        with stage_directory(recipe.output) as out:
            if recipe.media == "voice":
                from poros.diffusion.voice import train as voice_train

                metrics = voice_train(recipe, device, out)
            else:
                metrics = _train(recipe, device, dtype, out)
    except StageOutputExists as exc:
        raise PorosConfigError(str(exc)) from exc
    Resume(recipe.output, None, 0).clear()
    return metrics


def _train(recipe, device, dtype, out):
    rows, held = read_splits(recipe.data, recipe.validation_data, recipe.media)
    events = EventWriter(out)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(recipe.seed)
    source, revision = recipe.source()
    if recipe.media == "music":
        from poros.diffusion import music

        pipe = music.load(recipe, dtype)
        net = pipe.decoder
        scheduler = None
    else:
        pipe = _pipeline(recipe, source, revision, training=True)
        from diffusers import DDPMScheduler

        scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        if scheduler.config.prediction_type not in ("epsilon", "v_prediction"):
            raise PorosConfigError(f"Unsupported target {scheduler.config.prediction_type}")
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)
        _adapter(pipe.unet, recipe.rank, dtype, temporal=recipe.media == "video")
        net = pipe.unet
    # MusicGen's config sets a dropout of 0.1. Training with it raises the held-out loss.
    net.train(recipe.media != "music")
    events.emit(PorosEvent(event_type="setup", data={"rows": len(rows), "media": recipe.media}))
    with tempfile.TemporaryDirectory(dir=out, prefix=".latents-") as tmp:
        cache = Path(tmp)
        counts = None
        token_count = 0
        if recipe.media == "music":
            counts = music.encode(pipe, recipe, rows + held, cache, device)
        else:
            _encode(pipe, recipe, rows + held, cache, device)
        if recipe.cache_music_hidden:
            music.cache_hidden(
                net, sorted(cache.glob("*.safetensors")), device,
                placements(net, device, recipe.execution)[0] == "streamed"
            )
        cache_bytes = sum(p.stat().st_size for p in cache.glob("*.safetensors"))
        active = net.lm_heads if recipe.cache_music_hidden else net
        trained = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
        params = [p for _, p in trained]
        opt = torch.optim.AdamW(params, lr=recipe.learning_rate)
        # A resume point beside the output (checkpoint_every): the same recipe and rows go on
        # from the step it saved, with its optimizer, data order and noise where they were.
        resume = Resume(recipe.output, {"recipe": recipe.model_dump(mode="json"),
                                        "rows": stamped(rows), "held": stamped(held)},
                        recipe.checkpoint_every)
        point = resume.load()
        if point is not None:
            with torch.no_grad():
                for name, param in trained:
                    param.copy_(point["adapter"][name])

        def run(manager, updated):
            order_gen = torch.Generator().manual_seed(recipe.seed)
            noise_gen = torch.Generator(device=device).manual_seed(recipe.seed)
            done = {"validation": {}, "tokens": 0}
            first, order = 0, None
            if point is not None:  # once placed: the moments load onto the parameters' device
                opt.load_state_dict(point["optimizer"])
                order_gen.set_state(point["order_gen"])
                noise_gen.set_state(point["noise_gen"])
                first, order = point["step"], point["order"]
                done = {**point["done"], "tokens": 0}  # this process's codec tokens
            if held and not first:
                done["validation"]["held_out_loss_before"] = _evaluate(
                    pipe, recipe, scheduler, cache, len(rows), len(held), device
                )
            loop_start = time.perf_counter()
            last = done.pop("last", 0.0)  # a point saved after the final update trains no more
            for step in range(first, recipe.steps):
                last = 0.0
                for micro in range(recipe.gradient_accumulation):
                    index = step * recipe.gradient_accumulation + micro
                    if index % len(rows) == 0:
                        order = torch.randperm(len(rows), generator=order_gen).tolist()
                    row_idx = order[index % len(rows)]
                    if counts is not None:
                        done["tokens"] += counts[row_idx]
                    loss = _loss(
                        pipe, recipe, scheduler, cache / f"{row_idx}.safetensors", device, noise_gen
                    )
                    (loss / recipe.gradient_accumulation).backward()
                    last += loss.item() / recipe.gradient_accumulation
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(loss) or not torch.isfinite(norm):
                    raise PorosStepCheckError(f"Non-finite diffusion update at step {step + 1}")
                opt.step()
                opt.zero_grad(set_to_none=True)
                updated.append(step)
                events.emit(
                    PorosEvent(
                        event_type="step", step=step, data={"loss": last, "grad_norm": norm.item()}
                    )
                )
                if resume.due(step):
                    resume.save(step, order=order, done={**done, "last": last},
                                optimizer=opt.state_dict(),
                                adapter={n: p.detach() for n, p in trained},
                                order_gen=order_gen.get_state(), noise_gen=noise_gen.get_state())
            accel.synchronize(device)
            done["elapsed"], done["last"] = time.perf_counter() - loop_start, last
            done["first"] = first
            if held:
                done["validation"]["held_out_loss_after"] = _evaluate(
                    pipe, recipe, scheduler, cache, len(rows), len(held), device
                )
            done["sizes"] = [b.weight_size_bytes for b in manager.blocks] if manager else []
            done["h2d"] = manager.h2d_bytes_total if manager else 0
            return done

        # Cached hidden states train only the heads: they stay on the card.
        placement, done = train_placed(
            active, device, "resident" if recipe.cache_music_hidden else recipe.execution,
            accel.mac_oom_body(run))
        validation, elapsed, last = done["validation"], done["elapsed"], done["last"]
        ran = recipe.steps - done["first"]  # this process's updates
        sizes, h2d, token_count = done["sizes"], done["h2d"], done["tokens"]
    # Publish the adapter and the exact recipe together. The receipt marks a completed run.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        adapter = Path(tmp) / "adapter"
        adapter.mkdir()
        weights = get_peft_model_state_dict(net)
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in weights.items()},
            adapter / "adapter_model.safetensors",
        )
        net.peft_config["default"].save_pretrained(adapter)
        write_json(
            adapter / "recipe.json",
            {"recipe": recipe.model_dump(mode="json"), "base": source, "revision": revision},
        )
        adapter.rename(out / "adapter")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics = {
        **validation,
        "cache_bytes": cache_bytes,
        "trainable_parameters": sum(p.numel() for p in params),
        "host_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "loss": last,
        "steps": recipe.steps,
        "steps_per_second": ran / elapsed,
        "training_seconds": elapsed,
        "total_seconds": time.perf_counter() - started,
        "staged_base_bytes": sum(sizes),
        "largest_stage_bytes": max(sizes, default=0),
        "h2d_bytes": h2d,
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        **accel.mac_peak(device),
    }
    if recipe.media == "music":
        metrics["codec_tokens_per_second"] = token_count / elapsed
    elif recipe.media == "audio":
        metrics["audio_seconds_per_second"] = (
            ran * recipe.gradient_accumulation * recipe.audio_frames / 100 / elapsed
        )
    elif recipe.media == "video":
        metrics["frames_per_second"] = (
            ran * recipe.gradient_accumulation * recipe.video_frames / elapsed
        )
    else:
        metrics["images_per_second"] = ran * recipe.gradient_accumulation / elapsed
    write_json(
        out / "receipt.json",
        {
            "media": recipe.media,
            "base": source,
            "revision": revision,
            "execution": recipe.execution,
            "placement": placement,
            "kernel": recipe.kernel,
            "device": device.type,  # on a Mac, cuda runs on mps
            "train_dtype": recipe.train_dtype,
            **metrics,
        },
    )
    return metrics


@torch.no_grad()
def sample(
    run: Path,
    prompt: str,
    output: Path,
    seed: int,
    steps: int,
    device_name: str | None,
    base=False,
    reference_audio=None,
    reference_text=None,
):
    import soundfile as sf

    adapter = run / "adapter"
    try:
        saved = json.loads((adapter / "recipe.json").read_bytes())
        recipe = Recipe.model_validate(saved["recipe"])
        source, revision = saved["base"], saved["revision"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PorosConfigError(f"No readable diffusion adapter recipe in {adapter}") from exc
    device = _device(device_name or recipe.device)
    suffix = {"audio": ".wav", "image": ".png", "video": ".mp4", "voice": ".wav", "music": ".wav"}[
        recipe.media
    ]
    if output.suffix.lower() != suffix:
        raise PorosConfigError(f"{recipe.media} output must end in {suffix}")
    if output.exists():
        raise PorosConfigError(f"Output already exists: {output}")
    if recipe.media in ("voice", "music"):
        if recipe.media == "music":
            from poros.diffusion import music

            dtype = torch.bfloat16 if recipe.train_dtype == "bf16" else torch.float32
            model = music.load(recipe, dtype)
            if not base:
                weights = load_file(adapter / "adapter_model.safetensors")
                if weights.keys() != get_peft_model_state_dict(model.decoder).keys():
                    raise PorosConfigError("Music adapter keys differ from the decoder")
                set_peft_model_state_dict(model.decoder, weights)
            wav = music.generate(model, recipe, device, prompt, seed)
            sample_rate = 32000
        else:
            from poros.diffusion.voice import synthesize

            wav = synthesize(
                recipe, run, prompt, reference_audio, reference_text, device, steps, seed, base
            )
            sample_rate = 24000
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent) as stream:
            sf.write(stream, wav, sample_rate, format="WAV", subtype="PCM_16")
            stream.flush()
            publish(stream.name, output)
        return recipe.media
    pipe = _pipeline(recipe, source, revision)
    dtype = (
        torch.bfloat16
        if recipe.media == "video" and recipe.train_dtype == "bf16"
        else torch.float32
    )
    _adapter(pipe.unet, recipe.rank, dtype, temporal=recipe.media == "video")
    weights = load_file(adapter / "adapter_model.safetensors")
    if weights.keys() != get_peft_model_state_dict(pipe.unet).keys():
        raise PorosConfigError("Adapter weights do not match the base U-Net")
    if not base:
        set_peft_model_state_dict(pipe.unet, weights)
    pipe.unet.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    with execution(pipe.unet, device,
                   placements(pipe.unet, device, recipe.execution)[0] == "streamed"):
        for name, component in pipe.components.items():
            if name != "unet" and isinstance(component, torch.nn.Module):
                component.to(device)
        kwargs = (
            {"audio_length_in_s": recipe.audio_frames / 100}
            if recipe.media == "audio"
            else {"height": recipe.image_size, "width": recipe.image_size}
        )
        if recipe.media == "video":
            kwargs["num_frames"] = recipe.video_frames
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            result = pipe(prompt, generator=gen, num_inference_steps=steps, **kwargs)
    if recipe.media == "image" and any(result.nsfw_content_detected or []):
        raise PorosConfigError("The base pipeline filtered this image. Try a new prompt or seed.")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent) as stream:
            if recipe.media == "audio":
                sf.write(stream, result.audios[0], 16000, format="WAV", subtype="PCM_16")
            elif recipe.media == "video":
                from poros.diffusion.video import encode_mp4

                stream.write(encode_mp4(result.frames[0], recipe.video_fps))
            else:
                result.images[0].save(stream, format="PNG")
            stream.flush()
            publish(stream.name, output)  # publish a whole file without replacing another writer
    except FileExistsError as exc:
        raise PorosConfigError(f"Output already exists: {output}") from exc
    return recipe.media
