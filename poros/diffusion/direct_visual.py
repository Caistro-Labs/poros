"""Dataset-to-PEFT adapters for FLUX.2 Klein Base and first-frame-conditioned Wan 2.2."""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from poros.core.errors import PorosConfigError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion.data import fingerprint_rows, read_manifest
from poros.diffusion.publish import publish
from poros.diffusion.qualification import runner
from poros.diffusion.recipe import settings_error
from poros.diffusion.stream import train_placed
from poros.runs import write_json


@lru_cache(maxsize=2)
def _lab(name):
    """Load the same kernels and reservation helper used by the installed lab stages."""
    script = Path(runner("flux", "prepare")[1]).with_name(name + ".py")
    spec = importlib.util.spec_from_file_location("_poros_" + name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    device: Literal["cpu", "cuda"] = "cuda"
    execution: Literal["auto", "streamed", "resident"] = "auto"
    resident_blocks: int = Field(0, ge=0)
    steps: int = Field(100, gt=0)
    rank: int = Field(8, gt=0)
    learning_rate: float = Field(1e-4, gt=0)
    seed: int = Field(42, ge=0, lt=2**32)
    height: int = Field(512, gt=0, multiple_of=32)
    width: int = Field(512, gt=0, multiple_of=32)
    text_tokens: int = Field(512, gt=0, le=512)
    video_frames: int = Field(49, ge=5)
    video_fps: int = Field(30, gt=0, le=120)
    feature_cache: Path | None = None
    validation_data: Path | None = None
    local_model: Path | None = None
    checkpoint: str | None = None
    revision: str | None = None


def _settings(family, settings):
    if family not in ("flux", "wan"):
        raise PorosConfigError(f"Unsupported visual family {family!r}")
    if family == "flux" and {"video_frames", "video_fps"} & settings.keys():
        raise PorosConfigError("video_frames and video_fps apply to Wan")
    if family == "wan":
        settings = {"height": 480, "width": 832, **settings}
    try:
        cfg = _Settings.model_validate(settings)
    except ValidationError as exc:
        raise settings_error(exc, "dataset-to-adapter-with-flux-wan-voxcpm2-and-ltx-2",
                             _Settings.model_fields) from None
    if cfg.resident_blocks and cfg.execution == "resident":
        raise PorosConfigError("resident_blocks requires streamed execution")
    if cfg.video_frames % 4 != 1:
        raise PorosConfigError("Wan needs a 4n+1 video_frames count (at least five)")
    if cfg.local_model and (cfg.checkpoint or cfg.revision):
        raise PorosConfigError("Choose a local_model directory or a Hub checkpoint and revision")
    if cfg.checkpoint and not cfg.revision:
        raise PorosConfigError("Supply a revision for the chosen Hub checkpoint")
    return cfg


def _device(name, family):
    import torch

    from poros.diffusion import accel

    if name not in ("cpu", "cuda"):
        raise PorosConfigError("Choose a cpu or cuda device")
    accel.mac_only(name, {"flux": "FLUX.2 Klein Base", "wan": "Wan 2.2 TI2V"}.get(family, family))
    if name == "cuda" and not torch.cuda.is_available():
        raise PorosConfigError("CUDA is unavailable. Choose device='cpu' for CPU training.")
    return torch.device(name)


# The files a run fetches from its Hub snapshot.
_FILES = dict(
    allow_patterns=["model_index.json", "transformer/*", "vae/*", "scheduler/*",
                    "text_encoder/*", "tokenizer/*"],
    ignore_patterns=["*.bin", "*.msgpack", "*.h5"],
)


def _pins():
    """The lab engine's pinned checkpoints, read from its source: importing it needs the media
    packages, and the download question comes before they are installed."""
    import ast

    script = Path(runner("flux", "prepare")[1]).with_name("media_visual_qualification.py")
    for node in ast.parse(script.read_text()).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == [
                "CHECKPOINTS"]:
            return ast.literal_eval(node.value)
    raise PorosConfigError(f"{script} names no CHECKPOINTS")


def download_bytes(family, settings):
    """Bytes of the snapshot files a run fetches and the cache lacks, at the revision it uses."""
    from huggingface_hub import snapshot_download

    cfg = _settings(family, settings)
    official, pinned = _pins()[family]
    files = snapshot_download(cfg.checkpoint or official, revision=cfg.revision or pinned,
                              dry_run=True, **_FILES)
    return sum(f.file_size for f in files if f.will_download)


def _snapshot(family, cfg, engine):
    if cfg.local_model:
        root = cfg.local_model.expanduser().resolve()
        if not root.is_dir():
            raise PorosConfigError(f"Local Diffusers snapshot does not exist: {root}")
        base, revision = str(root), None
    else:
        from huggingface_hub import constants, snapshot_download

        official, pinned = engine.CHECKPOINTS[family]
        base = cfg.checkpoint or official
        root = Path(
            snapshot_download(
                base,
                revision=cfg.revision or pinned,
                local_files_only=constants.HF_HUB_OFFLINE,
                **_FILES,
            )
        )
        revision = root.name  # Save the resolved Hub commit, even for a branch override.
    try:
        metadata = json.loads((root / "model_index.json").read_text())
        model_class = metadata["_class_name"]
    except (OSError, ValueError, KeyError) as exc:
        raise PorosConfigError(f"Missing readable Diffusers model_index.json in {root}") from exc
    classes = {"flux": ("Flux2KleinPipeline",), "wan": ("WanPipeline", "WanImageToVideoPipeline")}
    if model_class not in classes[family]:
        raise PorosConfigError(
            f"{family} requires a compatible Diffusers snapshot, got {model_class}"
        )
    if family == "flux" and metadata.get("is_distilled", False):
        raise PorosConfigError("FLUX training requires a Klein Base (non-distilled) checkpoint")
    if family == "wan" and metadata.get("expand_timesteps") is not True:
        raise PorosConfigError("Wan requires a TI2V snapshot with expand_timesteps enabled")
    return root, base, revision


def _tile_vae(vae, family, cfg):
    if family == "wan" and max(cfg.height, cfg.width) > 512:
        vae.enable_tiling(
            tile_sample_min_height=128,
            tile_sample_min_width=128,
            tile_sample_stride_height=96,
            tile_sample_stride_width=96,
        )


def _text_components(family, root, dtype):
    from transformers import Qwen3ForCausalLM, UMT5EncoderModel

    from poros.core.tokenizer import load_tokenizer

    cls = Qwen3ForCausalLM if family == "flux" else UMT5EncoderModel
    encoder = cls.from_pretrained(root / "text_encoder", torch_dtype=dtype).eval()
    return encoder, load_tokenizer(root / "tokenizer")


def _sample_conditioning(family, root, dtype, device, prompt, text_tokens, engine):
    import torch

    encoder, tokenizer = _text_components(family, root, dtype)
    if device.type == "cuda":
        from accelerate import cpu_offload

        cpu_offload(encoder, execution_device=device)
    with torch.no_grad():
        return {
            key: engine.encode_text(encoder, tokenizer, family, text, device, text_tokens).to(
                device
            )
            for key, text in (("prompt_embeds", prompt), ("negative_prompt_embeds", ""))
        }


@contextmanager
def _feature_writer(kind, family, cfg, root, engine, device, dtype):
    import torch
    from safetensors.torch import save_file

    with torch.no_grad():
        if kind == "latent":
            from diffusers import AutoencoderKLFlux2, AutoencoderKLWan

            geometry = SimpleNamespace(
                model=family,
                height=cfg.height,
                width=cfg.width,
                frames=cfg.video_frames,
                fps=cfg.video_fps,
            )
            cls = AutoencoderKLFlux2 if family == "flux" else AutoencoderKLWan
            vae = cls.from_pretrained(root / "vae", torch_dtype=torch.float32).eval().to(device)
            _tile_vae(vae, family, cfg)

            def write(asset, path):
                pixels = engine.pixels({"path": str(asset)}, geometry)
                save_file(engine.encode_pixels(vae, family, pixels.to(device), dtype), path)
        else:
            from poros.core.tokenizer import load_tokenizer
            from poros.diffusion import plan as plans
            from poros.diffusion.families import _file_bytes, _mapped

            # As the family trainer: an encoder larger than the denoiser's own weights or the
            # budget streams to the GPU from its mapped files instead of moving there whole.
            room, total = plans.budget(device, None)
            big = room is not None and _file_bytes(root / "text_encoder") > min(
                room - plans.headroom(total), _file_bytes(root / "transformer"))
            name = "Qwen3ForCausalLM" if family == "flux" else "UMT5EncoderModel"
            encoder = _mapped(root / "text_encoder", name, dtype, device) if big else None
            if encoder is None:
                encoder = _text_components(family, root, dtype)[0].to(device)
            tokenizer = load_tokenizer(root / "tokenizer")

            def write(caption, path):
                text = engine.encode_text(
                    encoder, tokenizer, family, caption, device, cfg.text_tokens
                )
                save_file({"text": text}, path)

        yield write


def _optimize(family, cfg, root, cache, count, held, engine, device, dtype, stage):
    import torch
    from safetensors.torch import load_file

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg.seed)
        net = engine.denoiser(SimpleNamespace(model=family, rank=cfg.rank), root=root, dtype=dtype)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
    events = EventWriter(stage)
    events.emit(PorosEvent(event_type="setup", data={"rows": count, "model_id": family}))

    def loss(row, seed):
        features = load_file(cache / f"{row}.safetensors")
        features.update(load_file(cache / f"text-{row}.safetensors"))
        return engine.objective(net, family, features, seed, family == "wan", device)

    @torch.no_grad()
    def evaluate():
        net.eval()
        try:
            return sum(loss(count + i, cfg.seed + 100000 + i).item() for i in range(held)) / held
        finally:
            net.train()

    metrics = {
        "steps": cfg.steps,
        "train_rows": count,
        "validation_rows": held,
        "trainable_parameters": sum(p.numel() for p in params),
    }
    net.train()
    def run(manager, updated):
        if held:
            metrics["held_out_loss_before"] = evaluate()
        started = time.perf_counter()
        for step in range(cfg.steps):
            optimizer.zero_grad(set_to_none=True)
            value = loss(step % count, cfg.seed + step + 1)
            scale = 32 if device.type == "cuda" else 1
            (value * scale).backward()
            for parameter in params:
                if parameter.grad is not None:
                    parameter.grad.div_(scale)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            if norm == 0:
                raise RuntimeError("No gradient reached the visual adapter")
            optimizer.step()
            updated.append(step)
            metrics["loss"] = value.item()
            events.emit(
                PorosEvent(
                    event_type="step", step=step, data={"loss": metrics["loss"], "grad_norm": norm}
                )
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics["training_seconds"] = time.perf_counter() - started
        if held:
            metrics["held_out_loss_after"] = evaluate()
        metrics["h2d_bytes"] = manager.h2d_bytes_total if manager else 0

    # Resident blocks only exist streamed.
    setting = "streamed" if cfg.resident_blocks else cfg.execution
    placement, _ = train_placed(
        net, device, setting, run,
        context=lambda n, d, streamed: engine.visual_execution(n, d, streamed, cfg.resident_blocks))
    metrics["steps_per_second"] = cfg.steps / metrics["training_seconds"]
    return net, metrics, placement


def train(family, *, data: Path, output: Path, **settings) -> dict:
    import resource
    import sys

    import torch
    from safetensors.torch import save_file

    from poros.diffusion.visual_cache import features
    from poros.media import _mark_run

    started = time.perf_counter()
    cfg = _settings(family, settings)
    device = _device(cfg.device, family)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    media = "image" if family == "flux" else "video"
    if family == "wan":
        import ftfy  # noqa: F401 -- native I2V prompt normalization needs this at sampling time
        import imageio.v3  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
        from diffusers import WanImageToVideoPipeline  # noqa: F401
    else:
        from diffusers import Flux2KleinPipeline  # noqa: F401

    engine = _lab("media_visual_qualification")
    rows = read_manifest(Path(data), media)
    held = read_manifest(cfg.validation_data, media) if cfg.validation_data else []
    if cfg.feature_cache and cfg.feature_cache.expanduser().resolve().is_relative_to(
        Path(output).resolve()
    ):
        raise PorosConfigError("Place the reusable feature_cache outside the run output directory")
    input_state = fingerprint_rows(rows + held, len(rows)) if held or cfg.feature_cache else None
    with _lab("media_visual_output").stage_directory(Path(output)) as stage:
        root, base, revision = _snapshot(family, cfg, engine)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with tempfile.TemporaryDirectory(dir=stage) as tmp:

            def writer(kind):
                return _feature_writer(kind, family, cfg, root, engine, device, dtype)

            cache = Path(tmp)
            cache_key, encodes = features(
                cfg,
                family,
                root,
                base,
                revision,
                rows + held,
                len(rows),
                cache,
                device,
                dtype,
                writer,
                input_state,
            )
            net, metrics, placement = _optimize(
                family, cfg, root, cache, len(rows), len(held), engine, device, dtype, stage
            )
            metrics["feature_cache_hit"] = int(not any(encodes.values()))
            metrics["vae_encodes"] = encodes["latent"]
            metrics["text_encodes"] = encodes["text"]
            feature_files = list(cache.glob("*.safetensors"))
            metrics["cache_bytes"] = sum(p.stat().st_size for p in feature_files)
            metrics["unique_feature_bytes"] = sum(
                p.stat().st_size for p in {f.resolve() for f in feature_files}
            )
        adapter = stage / "adapter"
        adapter.mkdir()
        net.peft_config["default"].base_model_name_or_path = base
        net.peft_config["default"].revision = revision
        net.peft_config["default"].save_pretrained(adapter)
        weights = adapter / "adapter_model.safetensors"
        save_file(engine.adapter_state(net), weights)
        metadata = {
            "model_id": family,
            "media": media,
            "base": base,
            "revision": revision,
            "settings": cfg.model_dump(mode="json"),
            "adapter_sha256": engine.digest(weights),
            "feature_cache_key": cache_key,
            "placement": placement,
        }
        write_json(adapter / "recipe.json", metadata)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metrics.update(
            total_seconds=time.perf_counter() - started,
            host_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        )
        if device.type == "cuda":
            metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        write_json(stage / "receipt.json", {**metadata, "metrics": metrics})
        _mark_run(stage, family)
    return metrics


def _place_sampler(pipe, device, execution):
    import torch

    if execution == "auto" and device.type == "cuda":  # whole models when the largest one fits
        largest = max(sum(p.numel() * p.element_size() for p in m.parameters())
                      for m in pipe.components.values() if isinstance(m, torch.nn.Module))
        execution = "resident" if largest < 0.8 * torch.cuda.mem_get_info(device)[0] else "streamed"
    if device.type == "cpu":
        pipe.to(device)
    elif execution == "streamed":
        # Accelerate stages each submodule, including both attention stacks and both encoders.
        pipe.enable_sequential_cpu_offload(device=device)
    else:
        pipe.enable_model_cpu_offload(device=device)


def sample(
    family,
    run: Path,
    *,
    prompt,
    output: Path,
    seed,
    steps,
    device,
    base,
    first_frame=None,
    **conditioning,
) -> str:
    if conditioning:
        raise PorosConfigError(
            f"{family} does not accept sampling options: {', '.join(sorted(conditioning))}"
        )
    if family == "flux" and first_frame is not None:
        raise PorosConfigError("first_frame applies to Wan")
    if family == "wan" and (not first_frame or not Path(first_frame).is_file()):
        raise PorosConfigError("Wan sampling requires a readable first_frame image")

    import torch
    from diffusers import Flux2KleinPipeline, WanImageToVideoPipeline
    from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
    from PIL import Image, ImageOps
    from safetensors.torch import load_file

    adapter = Path(run) / "adapter"
    saved = json.loads((adapter / "recipe.json").read_text())
    if saved["model_id"] != family:
        raise PorosConfigError(f"Requested {family}, but this run contains {saved['model_id']}")
    cfg = _Settings.model_validate(saved["settings"])
    device = _device(device or cfg.device, family)
    output = Path(output)
    suffix = ".png" if family == "flux" else ".mp4"
    if output.suffix.lower() != suffix or os.path.lexists(output):
        raise PorosConfigError(f"Choose a new {suffix} output path")
    if not prompt.strip() or steps < 1 or not 0 <= seed < 2**32:
        raise PorosConfigError("Give a prompt, positive steps and a 32-bit unsigned seed")
    kwargs = {}
    if family == "wan":
        with Image.open(first_frame) as frame:
            kwargs["image"] = ImageOps.fit(  # a phone photo's EXIF turn, applied
                ImageOps.exif_transpose(frame).convert("RGB"), (cfg.width, cfg.height),
                method=Image.Resampling.LANCZOS,
            )
        kwargs["num_frames"] = cfg.video_frames
    cls = Flux2KleinPipeline if family == "flux" else WanImageToVideoPipeline
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    engine = _lab("media_visual_qualification")
    if not base:
        weight_path = adapter / "adapter_model.safetensors"
        if engine.digest(weight_path) != saved["adapter_sha256"]:
            raise PorosConfigError("Visual adapter checksum differs from its recipe")
    model_id, revision = saved["base"], saved["revision"]
    if cfg.local_model is not None:
        # Training wrote the resolved path even when local_model was supplied relative to the cwd.
        if revision is not None or not Path(model_id).is_absolute():
            raise PorosConfigError("Invalid local checkpoint in the visual adapter recipe")
        source_cfg = cfg.model_copy(update={"local_model": Path(model_id)})
    else:
        expected = cfg.checkpoint or engine.CHECKPOINTS[family][0]
        if (
            model_id != expected
            or not isinstance(revision, str)
            or not re.fullmatch("[0-9a-f]{40}", revision)
        ):
            raise PorosConfigError(
                "Expected the pinned Hub checkpoint in the visual adapter recipe"
            )
        if cfg.revision and re.fullmatch("[0-9a-f]{40}", cfg.revision) and cfg.revision != revision:
            raise PorosConfigError("Hub checkpoint revision differs from its visual adapter recipe")
        source_cfg = cfg.model_copy(update={"checkpoint": model_id, "revision": revision})
    root, _, resolved = _snapshot(family, source_cfg, engine)
    if resolved != revision:
        raise PorosConfigError(
            "Resolved checkpoint revision differs from its visual adapter recipe"
        )
    # Diffusers would otherwise resolve the Hub ID again with a different set of files.
    components = {}
    if cfg.execution != "resident":
        # Finish conditioning before loading the denoiser so both weights never occupy host RAM.
        kwargs.update(
            _sample_conditioning(family, root, dtype, device, prompt, cfg.text_tokens, engine)
        )
        components = {"text_encoder": None, "tokenizer": None}
        gc.collect()
    else:
        kwargs["prompt"] = prompt
    pipe = cls.from_pretrained(
        str(root),
        **components,
        local_files_only=True,
        torch_dtype={"default": dtype, "vae": torch.float32} if family == "wan" else dtype,
    )
    if not base:
        config = LoraConfig.from_pretrained(adapter)
        pipe.transformer.add_adapter(config)
        weights = load_file(weight_path)
        if (
            weights.keys()
            != get_peft_model_state_dict(pipe.transformer, save_embedding_layers=False).keys()
        ):
            raise PorosConfigError("Adapter keys differ from this denoiser")
        set_peft_model_state_dict(pipe.transformer, weights)
    _tile_vae(pipe.vae, family, cfg)
    _place_sampler(pipe, device, cfg.execution)
    pipe.set_progress_bar_config(disable=True)
    result = pipe(
        height=cfg.height,
        width=cfg.width,
        num_inference_steps=steps,
        generator=torch.Generator("cpu").manual_seed(seed),
        max_sequence_length=cfg.text_tokens,
        output_type="pil",
        **kwargs,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        rendered = Path(tmp) / output.name
        if family == "flux":
            result.images[0].save(rendered, format="PNG")
        else:
            from poros.diffusion.video import encode_mp4

            rendered.write_bytes(encode_mp4(result.frames[0], cfg.video_fps))
        publish(rendered, output)
    return saved["media"]
