"""One LoRA trainer for most Diffusers image and video pipelines.

The pipeline itself encodes each caption: one call per caption stops at the denoiser and keeps
the exact arguments it would pass (text embeddings, masks, position ids, size conditioning).
Training then swaps in the noised latent and timestep. Only the latent layout differs per
family: how the VAE output is normalized and packed for the denoiser.

Text encoders and the denoiser never share host memory: the encoders run first beside an empty
denoiser, then leave before the denoiser loads. Sampling works the same way.
"""

from __future__ import annotations

import inspect
import json
import logging
import os
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from poros.core.errors import PorosConfigError, PorosDataError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion import accel
from poros.diffusion.data import image_tensor, read_splits
from poros.diffusion.publish import publish
from poros.diffusion.recipe import settings_error
from poros.runs import write_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Family:
    name: str
    media: Literal["image", "video"]
    checkpoint: str
    pipelines: tuple[str, ...]


FAMILIES = {
    "sdxl": Family("Stable Diffusion XL", "image", "stabilityai/stable-diffusion-xl-base-1.0",
                   ("StableDiffusionXLPipeline",)),
    "sd3": Family("Stable Diffusion 3.5", "image", "stabilityai/stable-diffusion-3.5-medium",
                  ("StableDiffusion3Pipeline",)),
    "flux1": Family("FLUX.1", "image", "black-forest-labs/FLUX.1-dev", ("FluxPipeline",)),
    "chroma": Family("Chroma", "image", "lodestones/Chroma1-HD", ("ChromaPipeline",)),
    "qwen-image": Family("Qwen-Image", "image", "Qwen/Qwen-Image-2512", ("QwenImagePipeline",)),
    "pixart-sigma": Family("PixArt-Sigma", "image", "PixArt-alpha/PixArt-Sigma-XL-2-1024-MS",
                           ("PixArtSigmaPipeline", "PixArtAlphaPipeline")),
    "sana": Family("Sana", "image", "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
                   ("SanaPipeline",)),
    "wan-t2v": Family("Wan 2.1 text to video", "video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
                      ("WanPipeline",)),
    "ltx-video": Family("LTX-Video", "video", "Lightricks/LTX-Video", ("LTXPipeline",)),
    "cogvideox": Family("CogVideoX", "video", "zai-org/CogVideoX-2b", ("CogVideoXPipeline",)),
    "hunyuan-video": Family("HunyuanVideo", "video", "hunyuanvideo-community/HunyuanVideo",
                            ("HunyuanVideoPipeline",)),
}
_DDPM = ("DDPMScheduler", "DDIMScheduler", "CogVideoXDDIMScheduler", "CogVideoXDPMScheduler")


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    device: Literal["cpu", "cuda", "mps"] = "cuda"
    execution: Literal["auto", "streamed", "resident", "ssd"] = "auto"
    store_path: Path | None = None  # ssd: where the store is kept (default ~/.poros/sss)
    keep_blocks: Literal["auto"] | Annotated[int, Field(ge=0)] = "auto"
    prefetch: int = Field(1, ge=0, le=8)
    vram_budget: float | None = Field(None, gt=0)
    cuda_graphs: bool = True  # resident, one run: each step replays a captured CUDA graph
    steps: int = Field(100, gt=0)
    checkpoint_every: int = Field(0, ge=0)  # 0: no resume point
    rank: int = Field(16, gt=0)
    learning_rate: float = Field(1e-4, gt=0)
    seed: int = Field(42, ge=0, lt=2**32)
    size: int | None = Field(None, ge=32, le=2048, multiple_of=16)  # None: _native_size
    frames: int = Field(17, ge=1)
    fps: int = Field(16, gt=0, le=60)
    validation_data: Path | None = None
    local_model: Path | None = None
    checkpoint: str | None = None
    revision: str | None = None


def _settings(family, settings):
    try:
        cfg = _Settings.model_validate(settings)
    except ValidationError as exc:
        raise settings_error(exc, "image-and-video-models", _Settings.model_fields) from None
    if FAMILIES[family].media == "image" and {"frames", "fps"} & settings.keys():
        raise PorosConfigError("frames and fps apply to video models")
    if cfg.local_model and (cfg.checkpoint or cfg.revision):
        raise PorosConfigError("Choose a local_model directory or a Hub checkpoint, not both")
    return cfg


def _device(name):
    return accel.device(name)


def _dtype(device):
    import torch

    if device.type == "cpu":
        return torch.float32
    if device.type == "mps":
        return torch.bfloat16
    # A card without bf16 units (compute capability 7.5: T4, RTX 20) runs the frozen base in
    # fp16, its losses scaled (``train``); emulated bf16 is slow and lacks kernels there.
    return (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16)


def _hub(repo, get):
    from huggingface_hub.errors import GatedRepoError

    try:
        return get()
    except GatedRepoError:  # the CLI names it E_HUB_AUTH
        raise
    except OSError as exc:  # the Hub's other errors are OSErrors: missing or offline
        raise PorosConfigError(f"Cannot get {repo}: {exc}. Or pass local_model.") from exc


def _source(family, cfg, device=None, fetch=True):
    """The local folder or Hub snapshot, its pinned commit, and the bytes the pipeline's files
    still need to download. ``fetch``: download them; else only the index and the denoiser's
    config arrive (a few KB), enough to plan memory before the weights are asked for. On a
    Mac (``device`` mps) a pipeline too large for it is refused before its weights download."""
    from huggingface_hub import constants, hf_hub_download

    repo = cfg.checkpoint or FAMILIES[family].checkpoint
    if cfg.local_model:
        root, revision = cfg.local_model.expanduser().resolve(), None
    else:  # the index first: a wrong pipeline is refused before its weights download
        root = Path(_hub(repo, lambda: hf_hub_download(repo, "model_index.json",
                                                       revision=cfg.revision,
                                                       local_files_only=constants.HF_HUB_OFFLINE)
                         )).parent
        revision = root.name
    try:
        index = json.loads((root / "model_index.json").read_text())
        cls = index["_class_name"]
    except (OSError, ValueError, KeyError) as exc:
        raise PorosConfigError(f"{root} is not a Diffusers pipeline folder") from exc
    if cls not in FAMILIES[family].pipelines:
        raise PorosConfigError(
            f"{family} trains {', '.join(FAMILIES[family].pipelines)}, not {cls}. "
            f"Supported families: {', '.join(FAMILIES)}"
        )
    if (index.get("transformer_2") or [None])[0]:
        raise PorosConfigError(f"{root} has two denoisers, as Wan 2.2 A14B does. Poros trains "
                               "one denoiser. Choose a snapshot with one.")
    if device is not None and device.type == "mps":
        hub = not cfg.local_model and not constants.HF_HUB_OFFLINE
        accel.check_size(root, FAMILIES[family].name, 2,
                         "transformer" if "transformer" in index else "unet",
                         *((repo, revision) if hub else ()))
    pending = 0
    if not cfg.local_model and not constants.HF_HUB_OFFLINE:
        from huggingface_hub import snapshot_download

        name = "transformer" if "transformer" in index else "unet"
        _hub(repo, lambda: hf_hub_download(repo, f"{name}/config.json", revision=revision))
        listing = _hub(repo, lambda: snapshot_download(repo, revision=revision, dry_run=True))
        variant = _variant([f.filename for f in listing], index)
        pending = _pending(repo, revision, variant)
        if fetch and pending:
            from diffusers import DiffusionPipeline

            # Only the files this pipeline loads, at the same commit. Offline, the cache holds them.
            root = Path(_hub(repo, lambda: DiffusionPipeline.download(repo, revision=revision,
                                                                      variant=variant)))
    if not (root / _denoiser_name(root)).is_dir():  # an interrupted download, read offline
        raise PorosConfigError(f"{root} has no denoiser folder. Download the model again "
                               "online, or pass a complete local_model.")
    return root, revision, pending


def _variant(files, index):
    """The weights variant the pipeline loads (``files``: its folder's paths, ``index``: its
    model_index): None where each component ships default weights, else the fp16 or bf16 one a
    component ships alone. Diffusers then takes that variant wherever a component has it."""
    parts = {}
    for path in files:
        part, _, name = str(path).rpartition("/")
        parts.setdefault(part, []).append(name)
    found = (accel.loaded(parts.get(k, []))[1] for k, v in index.items()
             if isinstance(v, list) and v[0])
    return next((v for v in found if v), None)


def _local_variant(root):
    return _variant([p.relative_to(root).as_posix() for p in root.glob("*/*")],
                    json.loads((root / "model_index.json").read_text()))


def _pending(repo, revision, variant=None, **passed):
    """Bytes of the files ``DiffusionPipeline.download`` would fetch that are not on disk yet,
    as the Hub reports them: its own file choice (components, ``variant``, formats), run as a
    dry run that downloads nothing; ``passed`` components (None) are not fetched. Before
    Diffusers is installed (the first run's one question): each component's weights as
    ``accel.loaded`` picks them, and their configs."""
    try:
        import diffusers.pipelines.pipeline_utils as pipelines
        from diffusers import DiffusionPipeline
    except ImportError:
        from huggingface_hub import hf_hub_download, snapshot_download

        index = json.loads(Path(hf_hub_download(repo, "model_index.json", revision=revision))
                           .read_text())
        files = snapshot_download(repo, revision=revision, dry_run=True)
        parts = {k: [] for k, v in index.items() if isinstance(v, list) and v[0]
                 and k not in passed}
        for f in files:
            part, _, name = f.filename.rpartition("/")
            if part in parts:
                parts[part].append(name)
        loads = {f"{part}/{name}" for part, names in parts.items()
                 for name in accel.loaded(names, variant)[0] + [n for n in names if n.endswith(
                     (".json", ".txt", ".model"))]}
        return sum(f.file_size for f in files if f.will_download and f.filename in loads)

    real, seen = pipelines.snapshot_download, {}

    def dry(*args, **kwargs):
        seen["files"] = real(*args, **{**kwargs, "dry_run": True})
        raise _Captured

    pipelines.snapshot_download = dry
    try:
        _hub(repo, lambda: DiffusionPipeline.download(repo, revision=revision, variant=variant,
                                                      **passed))
    except _Captured:
        pass
    finally:
        pipelines.snapshot_download = real
    return sum(f.file_size for f in seen.get("files", ()) if f.will_download)


# The trainer itself beside the denoiser in host RAM: torch, CUDA, the pipeline's code and its
# small modules (measured: about 2.5 GB resident before any weights on a Colab T4).
HOST_BASE = 3 * 2**30
SSD_RING = 4 * 2**30  # poros.sss.ssd's default read ring


def _host_ram(family, cfg, weights):
    """The execution host RAM allows: the denoiser's ``weights`` beside the trainer, else (auto
    or ssd) its blocks on an SSD store, else a refusal naming what it needs. Nothing large has
    downloaded yet. The encode stage maps any text encoder the RAM cannot hold (``_mapped``)."""
    import psutil

    have = psutil.virtual_memory().available
    if cfg.execution != "ssd" and weights + HOST_BASE <= have:
        return cfg.execution
    if cfg.execution in ("auto", "ssd") and HOST_BASE + SSD_RING <= have:
        return "ssd"
    need = HOST_BASE + (SSD_RING if cfg.execution in ("auto", "ssd") else weights)
    raise PorosConfigError(
        f"{family} needs about {need / 1e9:.1f} GB of free host RAM "
        + ("with its blocks on an SSD store" if cfg.execution in ("auto", "ssd") else
           f"to hold its {weights / 1e9:.1f} GB denoiser beside the trainer")
        + f"; {have / 1e9:.1f} GB is free.",
        remediation="Close other programs" + ("." if cfg.execution in ("auto", "ssd") else
                                              ", or set --placement ssd to keep the denoiser's "
                                              "blocks on disk."))


def _native_size(root):
    """The square size a checkpoint renders at by default, as its pipeline defaults to it: its
    denoiser config's sample size times the VAE's downscale (1024 for SDXL, PixArt-Sigma
    1024-MS, SD 3.5, Sana 1600M 1024px; 512 for Stable Diffusion 1.5). SDXL and PixArt-Sigma
    1024 garble at 512. 512 where the config states none: transformers trained at several
    sizes (FLUX, Chroma, Qwen-Image, video)."""
    try:
        sample = json.loads((root / _denoiser_name(root) / "config.json").read_text()
                            ).get("sample_size")
        vae = json.loads((root / "vae" / "config.json").read_text())
    except (OSError, ValueError):
        return 512
    levels = vae.get("block_out_channels") or vae.get("encoder_block_out_channels")
    if not isinstance(sample, int) or not levels:
        return 512
    return min(2048, max(32, sample * 2 ** (len(levels) - 1) // 16 * 16))


def _denoiser_name(root):
    return "transformer" if (root / "transformer").is_dir() else "unet"


def _denoiser(root, dtype, empty=False):
    import diffusers
    from accelerate import init_empty_weights

    name = _denoiser_name(root)
    library, cls = json.loads((root / "model_index.json").read_text())[name]
    cls = getattr(diffusers, cls)
    if not empty:
        variant = accel.loaded([p.name for p in (root / name).iterdir()])[1]
        return cls.from_pretrained(root / name, torch_dtype=dtype, local_files_only=True,
                                   variant=variant)
    with init_empty_weights():
        return cls.from_config(cls.load_config(root / name)).to(dtype)


_SAFETENSORS = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}


def _mapped(folder, name, dtype, device):
    """A Transformers text encoder that runs on ``device`` a layer at a time, its weights read
    from the pages of its safetensors files (mapped copy-on-write), never loaded into process
    memory: each layer's tensors are cast to ``dtype`` and copied up when it runs, as a full
    load casts them, so the embeddings are the same. An encoder larger than the host's RAM
    still runs. None where the files do not hold the module's floating-point tensors."""
    import mmap
    import struct

    import torch
    import transformers
    from accelerate import init_empty_weights
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook

    tensors, maps = {}, []
    for file in sorted(folder.glob("*.safetensors")):
        with open(file, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
            maps.append(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY))
        for key, info in header.items():
            kind = getattr(torch, _SAFETENSORS.get(info.get("dtype"), ""), None)
            if kind is not None and info["data_offsets"][1] > info["data_offsets"][0]:
                start, end = info["data_offsets"]
                tensors[key] = torch.frombuffer(maps[-1], dtype=kind, count=(end - start)
                                                // kind.itemsize, offset=8 + size + start
                                                ).view(info["shape"])
    config = transformers.AutoConfig.from_pretrained(folder)
    with init_empty_weights():
        model = getattr(transformers, name)._from_config(config, dtype=dtype)
    model.tie_weights()
    weights, named = {}, {}
    for key, param in model.named_parameters(remove_duplicate=False):
        named.setdefault(id(param), []).append(key)
    for keys in named.values():  # tied weights: one tensor under each of its names
        found = next((tensors[k] for k in keys if k in tensors), None)
        if found is None or found.shape != model.get_parameter(keys[0]).shape:
            return None
        weights.update(dict.fromkeys(keys, found))
    add_hook_to_module(model, AlignDevicesHook(io_same_device=True), append=True)
    attach_align_device_hook(model, execution_device=device, offload=True, weights_map=weights)
    model._poros_maps = maps  # the mappings live as long as the module
    return model.eval()


def _file_bytes(folder):
    return sum(f.stat().st_size for f in folder.glob("*.safetensors"))


def _pipeline(root, dtype, *, encoders, room=None, device=None):
    """The pipeline with an empty denoiser and its encoders on the host (``encoders``), or the
    pipeline with its denoiser and no text encoders. A text encoder whose files exceed ``room``
    bytes streams to ``device`` from them (``_mapped``) instead of being read into memory."""
    from diffusers import DiffusionPipeline

    index = json.loads((root / "model_index.json").read_text())
    if encoders:
        swap = {_denoiser_name(root): _denoiser(root, dtype, empty=True)}
        for key, value in index.items():
            if (room is not None and key.startswith("text_encoder") and isinstance(value, list)
                    and value[0] == "transformers" and _file_bytes(root / key) > room):
                model = _mapped(root / key, value[1], dtype, device)
                if model is not None:
                    swap[key] = model
    else:
        swap = {k: None for k, v in index.items() if k.startswith("text_encoder") and v[0]}
    pipe = DiffusionPipeline.from_pretrained(root, torch_dtype=dtype, local_files_only=True,
                                             variant=_local_variant(root), **swap)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _nbytes(module):
    return sum(p.numel() * p.element_size() for p in module.parameters())


def _text_on(pipe, device, room):
    """Put the text encoders where the pipeline runs: whole on ``device``, smallest first,
    while they fit ``room`` bytes; any other one streams there a layer at a time from host
    memory (Accelerate's hooks). The same weights and operations either way, so the same
    embeddings. Returns the encoders streamed."""
    from types import SimpleNamespace

    import torch
    from accelerate import cpu_offload

    encoders = sorted(((n, m) for n, m in pipe.components.items()
                       if n.startswith("text_encoder") and isinstance(m, torch.nn.Module)),
                      key=lambda item: _nbytes(item[1]))
    streamed = []
    for name, module in encoders:
        if hasattr(module, "_hf_hook"):  # streamed from its files already (_mapped)
            streamed.append(name)
        elif device.type != "cuda" or _nbytes(module) <= room:  # a Mac: one memory
            module.to(device)
            room -= _nbytes(module)
        else:
            cpu_offload(module, execution_device=device)
            streamed.append(name)
    for module in pipe.components.values():  # where the pipeline runs, for the others too
        if isinstance(module, torch.nn.Module) and not hasattr(module, "_hf_hook"):
            module._hf_hook = SimpleNamespace(execution_device=device)
    return streamed


def _pixels(path, family, cfg):
    if FAMILIES[family].media == "image":
        return image_tensor(path, cfg.size)
    from poros.diffusion.video import frames

    return frames(path, cfg.size, cfg.frames, cfg.fps).permute(1, 0, 2, 3).unsqueeze(0)


def _posterior(vae, pixels):
    """Mean and spread of the VAE latent. Each training step draws a fresh sample."""
    import torch

    if pixels.ndim == 4 and type(vae).__name__ == "AutoencoderKLQwenImage":
        pixels = pixels.unsqueeze(2)  # a one-frame video VAE
    out = vae.encode(pixels.to(vae.dtype))
    dist = getattr(out, "latent_dist", None)
    if dist is None:
        return out.latent, torch.zeros_like(out.latent)
    return dist.mean, dist.std


def _layout(pipe, z):
    """Normalize a VAE latent and pack it the way this pipeline's denoiser reads it (an affine
    map: a scale and shift per channel, then a fixed reordering)."""
    import torch

    cfg, name = pipe.vae.config, type(pipe).__name__
    if name == "LTXPipeline":
        z = pipe._normalize_latents(z, pipe.vae.latents_mean, pipe.vae.latents_std,
                                    cfg.scaling_factor)
        return pipe._pack_latents(z, pipe.transformer_spatial_patch_size,
                                  pipe.transformer_temporal_patch_size)
    mean, std = cfg.get("latents_mean"), cfg.get("latents_std")
    if mean is not None and std is not None:
        shape = (1, -1) + (1,) * (z.ndim - 2)
        z = (z - torch.tensor(mean).view(shape)) / torch.tensor(std).view(shape)
        if name == "QwenImagePipeline":  # [B, C, 1, H, W], packed 2x2 into tokens
            return pipe._pack_latents(z, *z.shape[:2], *z.shape[-2:])
        return z
    z = (z - (cfg.get("shift_factor") or 0.0)) * cfg.scaling_factor
    if name in ("FluxPipeline", "ChromaPipeline"):
        return pipe._pack_latents(z, *z.shape)
    if name == "CogVideoXPipeline":
        return z.permute(0, 2, 1, 3, 4)
    return z


class _Captured(Exception):
    pass


def _until_denoiser(pipe, call):
    """Run the pipeline up to its first denoiser call. Return that call's arguments and what
    ``encode_prompt`` returned on the way."""
    seen = {}
    encode = pipe.encode_prompt

    def remember(*args, **kwargs):
        seen["encoded"] = encode(*args, **kwargs)
        return seen["encoded"]

    def stop(module, args, kwargs):
        seen["arguments"] = _bind(module, args, kwargs)
        raise _Captured

    pipe.encode_prompt = remember
    net = pipe.transformer if getattr(pipe, "transformer", None) is not None else pipe.unet
    accepted = inspect.signature(type(pipe).__call__).parameters
    handle = net.register_forward_pre_hook(stop, with_kwargs=True)
    try:
        pipe(**{k: v for k, v in call.items() if k in accepted})
    except _Captured:
        pass
    finally:
        handle.remove()
        pipe.encode_prompt = encode
    if "arguments" not in seen:
        raise PorosConfigError(f"{type(pipe).__name__} never called its denoiser")
    return seen["arguments"], seen.get("encoded")


def _call(family, cfg, prompt, steps, seed, **extra):
    import torch

    call = {"prompt": prompt, "height": cfg.size, "width": cfg.size, "num_inference_steps": steps,
            "use_resolution_binning": False, "generator": torch.Generator("cpu").manual_seed(seed),
            **extra}
    if FAMILIES[family].media == "video":
        call.update(num_frames=cfg.frames, frame_rate=cfg.fps)  # pipelines without it drop it
    return call


def _bind(module, args, kwargs):
    bound = inspect.signature(module.forward).bind(*args, **kwargs).arguments
    for name, param in inspect.signature(module.forward).parameters.items():
        if param.kind is param.VAR_KEYWORD:
            bound.update(bound.pop(name, {}))
    return bound


def _to(value, device):
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(_to(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    return value


def _objective(pipe):
    from diffusers import DDPMScheduler

    sched = pipe.scheduler
    kind = type(sched).__name__
    if kind.startswith("FlowMatch") or sched.config.get("prediction_type") == "flow_prediction":
        return "flow", sched
    if kind not in _DDPM:
        sched = DDPMScheduler.from_config(sched.config)
    if sched.config.prediction_type not in ("epsilon", "v_prediction"):
        raise PorosConfigError(f"Unsupported prediction type {sched.config.prediction_type}")
    return sched.config.prediction_type, sched


def _loss(net, objective, sched, row, seed, device):
    """One flow-matching or DDPM loss on a cached row, with all randomness from ``seed``."""
    import torch

    gen = torch.Generator("cpu").manual_seed(seed)
    mean, std, args = row["mean"], row["std"], dict(row["arguments"])
    clean = (mean + std * torch.randn(mean.shape, generator=gen)).to(device)
    noise = torch.randn(clean.shape, generator=gen).to(device)
    first = next(iter(inspect.signature(net.forward).parameters))
    stamp = args["timestep"]
    if objective == "flow":
        sigma = torch.rand((), generator=gen).clamp(0.001, 0.999).item()
        noisy, target = (1 - sigma) * clean + sigma * noise, noise - clean
        # The pipeline passed the timestep of sigma 1. Scale it the same way for this sigma.
        timestep = stamp.float() * sigma if isinstance(stamp, torch.Tensor) else stamp * sigma
    else:
        step = torch.randint(sched.config.num_train_timesteps, (1,), generator=gen)
        noisy = sched.add_noise(clean, noise, step.to(device))
        target = noise if objective == "epsilon" else sched.get_velocity(clean, noise,
                                                                         step.to(device))
        timestep = (torch.full_like(stamp, step.item()) if isinstance(stamp, torch.Tensor)
                    else step.item())
    if noisy.shape != args[first].shape:
        raise PorosConfigError(f"The {tuple(noisy.shape)} latent does not match the denoiser's "
                               f"{tuple(args[first].shape)} input: unsupported pipeline layout")
    args.update({first: noisy.to(args[first].dtype), "timestep": timestep})
    out = net(**_to(args, device))
    pred = (out[0] if isinstance(out, tuple) else out.sample).float()
    if pred.shape[1] == 2 * target.shape[1] and pred.shape[2:] == target.shape[2:]:
        pred = pred.chunk(2, dim=1)[0]  # learned-variance heads (PixArt): keep the prediction
    return torch.nn.functional.mse_loss(pred, target.float())


def _features(root, rows, family, cfg, device, dtype, folder, room):
    """Encode every image or clip and caption once, in the denoiser's latent layout, into
    ``folder`` (row i in ``i.pt``). The VAE runs alone first, then the text encoders (``_text_on``
    within ``room`` bytes), so the encode stage holds one model at a time; every encoder leaves
    before the denoiser loads. Returns the pipeline class, the training objective and each
    stage's peak and the text encoders streamed."""
    import torch

    cuda = device.type == "cuda"
    pipe = _pipeline(root, dtype, encoders=True, room=room if cuda else None, device=device)
    peaks = {}
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    pipe.vae.to(device, torch.float32)  # half-precision VAEs can overflow on encode
    if FAMILIES[family].media == "video" and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()  # a clip's encode otherwise outgrows the training peak
    posteriors = []
    with torch.no_grad():
        for asset, _ in rows:  # one image or clip at a time
            try:
                with accel.mac_oom():
                    mean, std = _posterior(pipe.vae, _pixels(asset, family, cfg).to(device))
            except torch.OutOfMemoryError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                raise PorosDataError(f"Cannot encode {asset}: {exc}") from exc
            posteriors.append((mean.float().cpu(), std.float().cpu()))
    pipe.vae.to("cpu")
    if cuda:
        peaks["encode_pixels_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    streamed = _text_on(pipe, device, room)
    with torch.no_grad():
        for i, ((_, caption), (mean, std)) in enumerate(zip(rows, posteriors, strict=True)):
            laid = _layout(pipe, mean)
            # Two steps: a one-step schedule stretched to a terminal sigma (LTX-Video) is 0/0.
            arguments, _ = _until_denoiser(pipe, _call(family, cfg, caption, 2, 0,
                                                       guidance_scale=1.0, output_type="latent"))
            # The map is affine, so the spread is the image of mean + std less that of the mean.
            torch.save({"mean": laid, "std": _layout(pipe, mean + std) - laid,
                        "arguments": _to(arguments, "cpu")}, folder / f"{i}.pt")
    if cuda:
        peaks["encode_text_cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    kind = type(pipe)
    objective = _objective(pipe)
    del pipe
    if cuda:
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return kind, objective, peaks, streamed


# A Mac's resident step held up to this many bytes per latent position: SDXL at 512 (64x64)
# peaked at 11.0 GB of the 16 GB M4's 12.7 GB GPU working set.
MAC_POSITION_BYTES = 3_000_000


def _mac_recompute(shape, room, execution):
    """On a Mac, why every block is recomputed (gradient checkpointing), or None: a latent of
    more than 64x64 positions that, held resident, would outgrow the GPU's ``room`` bytes. A Mac
    swaps rather than running out of memory, so no fallback after an out-of-memory error comes."""
    if len(shape) == 3:  # packed tokens (FLUX.1, Chroma, Qwen-Image, LTX-Video), not a grid
        return None
    side = shape[-2:]
    positions = side[0] * side[1]
    if execution == "auto" and positions > 64 * 64 and positions * MAC_POSITION_BYTES > room:
        return (f"a Mac: its {side[0]}x{side[1]} latent held resident would outgrow the GPU's "
                f"{room / 1e9:.1f} GB and swap, so every block is recomputed (execution "
                "resident keeps them)")
    return None


# What runs sharing one base may set apart; every other setting is the same for all of them.
RUN_KEYS = ("data", "output", "validation_data", "seed", "learning_rate", "rank")


def _runs(family, settings, data, output, runs):
    """Each run's settings, data and output. Several runs share the base model, its placement,
    precision and step schedule; each has its own data, seed, learning rate and rank."""
    if runs is None:
        runs = [{"data": data, "output": output}]
    elif data is not None or output is not None:
        raise PorosConfigError("Give data and output inside each run, not beside runs")
    if not runs:
        raise PorosConfigError("Give at least one run")
    out = []
    for run in runs:
        extra = set(run) - set(RUN_KEYS)
        if extra:
            raise PorosConfigError(f"A run sets {', '.join(sorted(extra))}. Each run sets only "
                                   f"{', '.join(RUN_KEYS)}; set the rest once for every run.")
        if run.get("data") is None or run.get("output") is None:
            raise PorosConfigError("Each run needs data and output")
        cfg = _settings(family, {**settings, **{k: v for k, v in run.items()
                                               if k not in ("data", "output")}})
        out.append((cfg, Path(run["data"]), Path(run["output"])))
    names = [o.resolve() for _, _, o in out]
    if len(set(names)) != len(names):
        raise PorosConfigError("Each run needs its own output")
    if len(out) > 1 and out[0][0].checkpoint_every:
        raise PorosConfigError("checkpoint_every applies to one run at a time")
    return out


def _slots(net):
    """Where each trainable tensor sits: (module, attribute) by name."""
    out = {}
    for name, _ in net.named_parameters():
        owner, _, attr = name.rpartition(".")
        module = net.get_submodule(owner)
        if module._parameters.get(attr) is not None and module._parameters[attr].requires_grad:
            out[name] = (module, attr)
    return out


def _adapter_for(net, lora, seed, name):
    """The adapter injection draws with ``seed``, as a run alone draws it, in fp32."""
    import torch
    from peft import inject_adapter_in_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    with torch.random.fork_rng(devices=[]), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PEFT's notes on a second adapter, removed below
        torch.manual_seed(seed)  # the same seed, the same starting adapter
        inject_adapter_in_model(lora, net, adapter_name=name)
    tensors = {}
    for full, p in net.named_parameters():
        if f".{name}." in full:
            tensors[full.replace(f".{name}.", ".default.")] = torch.nn.Parameter(p.data.float())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for module in net.modules():
            if isinstance(module, BaseTunerLayer) and name in module.lora_A:
                module.delete_adapter(name)
    net.peft_config.pop(name, None)
    return tensors


def train(family, *, data: Path | None = None, output: Path | None = None, runs=None,
          check=False, **settings) -> dict:
    """Train one adapter, or several on one copy of the base (``runs``: each a dict of
    RUN_KEYS). ``check``: encode, probe and return the plan, training nothing."""
    import gc

    from poros.diffusion.plan import uncap

    try:
        return _train(family, data, output, runs, check, settings)
    finally:  # the base and its page-locked copies go now, not at some later collection
        gc.collect()
        uncap()  # vram_budget holds this call only


def _train(family, data, output, runs, check, settings):
    import gc
    import resource
    import sys
    from contextlib import ExitStack

    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from peft.utils import get_peft_model_state_dict

    from poros.diffusion import plan as plans
    from poros.diffusion.multirun import Lockstep
    from poros.diffusion.output import stage_directory
    from poros.diffusion.stream import block_bytes, execution, train_placed
    from poros.media import _mark_run

    started = time.perf_counter()
    jobs = _runs(family, settings, data, output, runs)
    cfg = jobs[0][0]
    device = _device(cfg.device)
    dtype = _dtype(device)
    if device.type == "mps" and cfg.execution == "ssd":
        raise PorosConfigError("--placement ssd streams blocks to an NVIDIA GPU. A Mac's CPU and "
                               "GPU share one memory, so choose auto or resident there.")
    if device.type == "cuda":  # less fragmentation, so the plan's allocated bytes hold
        from poros.train.trainer import _expandable_segments

        _expandable_segments(True, device)
    plans.cap(device, cfg.vram_budget)
    splits = [read_splits(d, c.validation_data, FAMILIES[family].media) for c, d, _ in jobs]
    # Host RAM before any weights download: where the denoiser can live, or a refusal.
    root, revision, pending = _source(family, cfg, device, fetch=False)
    weights = _nbytes(_denoiser(root, dtype, empty=True))
    if device.type == "cuda" and (fits := _host_ram(family, cfg, weights)) != cfg.execution:
        logger.warning("%s: the free host RAM cannot hold its %.1f GB denoiser beside the "
                       "trainer, so its blocks go to an SSD store", family, weights / 1e9)
        jobs = [(c.model_copy(update={"execution": fits}), d, o) for c, d, o in jobs]
        cfg = jobs[0][0]
    if check and pending:  # nothing downloads for a check: what it would fetch, and where
        return {"plan": None, "download_bytes": pending, "execution": cfg.execution,
                "denoiser_bytes": weights, "runs": len(jobs),
                "reason": "the weights are not downloaded yet; a probe needs them"}
    if pending:
        root, revision, _ = _source(family, cfg)
    if cfg.size is None:  # the checkpoint's own size, kept in the recipe for sampling
        jobs = [(c.model_copy(update={"size": _native_size(root)}), d, o) for c, d, o in jobs]
        cfg = jobs[0][0]
    with ExitStack() as stack:
        stages = [] if check else [stack.enter_context(stage_directory(o)) for _, _, o in jobs]
        near = jobs[0][2].parent  # beside the output, not on a small /tmp
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(
            dir=stages[0] if stages else near if near.is_dir() else None, prefix=".features-")))
        everything = [row for rows, held in splits for row in rows + held]
        room, total = plans.budget(device, cfg.vram_budget)
        # The encoders' room: no more than the denoiser's own weights, the budget, nor the
        # host RAM beside the trainer (a larger one streams from its files).
        import psutil

        text_room = min(weights, room - plans.headroom(total) if room else weights,
                        psutil.virtual_memory().available - HOST_BASE)
        kind, (objective, sched), encoded, streamed = _features(
            root, everything, family, cfg, device, dtype, folder, text_room)
        gc.collect()
        store = None
        if cfg.execution == "ssd":
            net, store = _ssd_denoiser(root, dtype, cfg.store_path, revision)
            stack.callback(store.close)
        else:
            net = _denoiser(root, dtype)
        net.requires_grad_(False)
        lora = LoraConfig(r=cfg.rank, lora_alpha=cfg.rank, init_lora_weights="gaussian",
                          target_modules=["to_q", "to_k", "to_v", "to_out.0"])
        with torch.random.fork_rng(devices=[]):  # the same seed, the same starting adapter
            torch.manual_seed(cfg.seed)
            inject_adapter_in_model(lora, net)
        slots = _slots(net)
        tensors = [{n: m._parameters[a] for n, (m, a) in slots.items()}]
        for c, _, _ in jobs[1:]:
            tensors.append(_adapter_for(net, LoraConfig(
                r=c.rank, lora_alpha=c.rank, init_lora_weights="gaussian",
                target_modules=lora.target_modules), c.seed, "poros_run"))
        for p in tensors[0].values():
            p.data = p.data.float()  # small updates and optimizer moments stay in fp32

        def use(r):  # run r's adapter in the model
            for name, (module, attr) in slots.items():
                module._parameters[attr] = tensors[r][name]

        n = len(jobs)
        optimizers = [torch.optim.AdamW(t.values(), lr=c.learning_rate)
                      for t, (c, _, _) in zip(tensors, jobs, strict=True)]
        # fp16 (no bf16 on the card): each run's loss scaled so small gradients survive
        scalers = [torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
                   for _ in jobs]
        offsets, at = [], 0
        for rows, held in splits:
            offsets.append(at)
            at += len(rows) + len(held)

        def row(r, i):
            return torch.load(folder / f"{offsets[r] + i}.pt", weights_only=True)

        metrics = [{"steps": c.steps, "train_rows": len(rows), "validation_rows": len(held),
                    "trainable_parameters": sum(p.numel() for p in tensors[r].values()),
                    **{k: v for k, v in encoded.items()}}
                   for r, (c, (rows, held)) in enumerate(zip([j[0] for j in jobs], splits,
                                                             strict=True))]
        lockstep = Lockstep(n, use) if n > 1 else None

        stepper = {"net": net}  # the denoiser a training step calls (graphs.Graphed)

        def passes(step, manager, scale=True):
            """Every run's forward and backward at ``step``; their losses. Streamed blocks: the
            runs pass each block in lockstep, so it loads once for all of them, and backward
            runs once over all their losses. Resident: one run after another, each with its
            adapter in place, so only one run's activations are held at a time."""
            calls = [lambda r=r: _loss(stepper["net"], objective, sched,
                                       row(r, step % len(splits[r][0])),
                                       jobs[r][0].seed + step + 1, device) for r in range(n)]
            scaled = [g.scale if scale else (lambda v: v) for g in scalers]
            if lockstep and manager is not None and len(manager.resident_block_ids) < blocks:
                values = lockstep.run(calls, device)
                torch.autograd.backward([f(v) for f, v in zip(scaled, values, strict=True)])
                return values
            values = []
            for r in range(n):
                use(r)
                values.append(calls[r]())
                scaled[r](values[-1]).backward()
            return values

        def evaluate(r, manager):
            use(r)
            if manager is not None:
                manager.runs = 1
            net.eval()
            rows, held = splits[r]
            with torch.no_grad():
                values = [_loss(net, objective, sched, row(r, len(rows) + i),
                                jobs[r][0].seed + 100000 + i, device).item()
                          for i in range(len(held))]
            net.train()
            if manager is not None:
                manager.runs = n
            return sum(values) / len(values)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        net.train()
        for t in tensors[1:]:
            for p in t.values():
                p.data = p.data.to(device)
        # A resume point beside the output: the same settings and rows continue where it stopped.
        # Parameters are named before streaming wraps the blocks. The placement is not in it:
        # free host RAM at launch can turn auto into ssd.
        from poros.diffusion.resume import stamped

        resume = jobs[0][2].with_name(f".{jobs[0][2].name}.resume.pt")
        identity = {"settings": cfg.model_dump(mode="json", exclude={"execution"}),
                    "rows": [[stamped(rows), stamped(held)] for rows, held in splits]}
        first, point = 0, None
        if n == 1 and resume.exists():
            point = torch.load(resume, weights_only=True)
            if point["identity"] != identity:
                raise PorosConfigError(f"{resume} belongs to a run with other settings or data. "
                                       "Delete it, or choose another output.")
            if set(point["adapter"]) != set(tensors[0]):
                raise PorosConfigError(f"{resume} holds another adapter layout")
            for name, param in tensors[0].items():
                param.data.copy_(point["adapter"][name])
            first, metrics[0] = point["step"], {**metrics[0], **point["metrics"]}
        kept = dict(stage_dtype=dtype, resident_modules=net._keep_in_fp32_modules or (),
                    prefetch=cfg.prefetch, runs=n, store=store)
        streamed_setting = "streamed" if store is not None else cfg.execution
        blocks = _block_count(net)

        def probe(keep):
            """Step 1's forward and backward with ``keep`` blocks kept, the rest streamed."""
            with execution(net, device, True, **{**kept, "resident_blocks": keep}) as manager:
                manager.saved = {}
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base = torch.cuda.memory_allocated(device)
                clock = time.perf_counter()
                # A recompute runs its block to the end (no early stop), so each block's saved
                # activations are measured whole.
                with torch.random.fork_rng(devices=[device]), \
                        torch.utils.checkpoint.set_checkpoint_early_stop(False):
                    passes(first, manager, scale=False)
                torch.cuda.synchronize(device)
                found = plans.Probe(
                    fixed=base, peak=torch.cuda.max_memory_allocated(device),
                    blocks=block_bytes(manager),
                    activations=[manager.saved.get(i, 0) for i in range(manager.num_blocks)],
                    adapter=sum(p.numel() * 4 for t in tensors for p in t.values()),
                    runs=n, prefetch=cfg.prefetch, seconds=time.perf_counter() - clock,
                    kept=keep)
            for t in tensors:
                for p in t.values():
                    p.grad = None
            net.to("cpu")
            torch.cuda.empty_cache()
            return found

        if device.type == "cuda" and cfg.execution != "resident" and (
                cfg.execution == "auto" or cfg.keep_blocks == "auto"):
            # Weights that fill under half the room are probed kept, one copy each and no
            # page-locking; anything larger streams in the probe, the safest placement.
            found = probe(blocks if store is None and 2 * weights < room else 0)
            chosen = plans.choose(found, room, total, "ssd" if store is not None
                                  else streamed_setting, cfg.keep_blocks)
            same = chosen.placement != "resident" and chosen.keep == found.kept
            chosen.seconds_per_step = {
                "seconds": found.seconds, "measured": same,
                "basis": "one step of this placement before step 1 (its first-call warm-up "
                         "included)" if same else "an estimate: the probe's step, with "
                         f"{found.kept} blocks kept and recomputed, not this placement"}
        else:
            chosen = plans.fixed(streamed_setting, cfg.keep_blocks, cfg.prefetch, blocks,
                                 "a Mac: CPU and GPU share one memory, its size checked before "
                                 "download, so every block stays resident" if device.type == "mps"
                                 else "off CUDA, every block resident" if device.type != "cuda"
                                 else f"execution {cfg.execution} and keep_blocks "
                                      f"{cfg.keep_blocks} set")
            if device.type == "mps":
                chosen.budget = room
                if why := _mac_recompute(row(0, 0)["mean"].shape, room, cfg.execution):
                    chosen.placement, chosen.reason = "checkpointed", why
        if check:
            return {"plan": chosen.json(), "runs": n, "download_bytes": 0, "size": cfg.size,
                    "execution": cfg.execution, "denoiser_bytes": weights,
                    "encode": {**encoded, "text_encoders_streamed": streamed},
                    "per_run_trainable_bytes": [sum(p.numel() * 4 for p in t.values())
                                                for t in tensors]}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def run(manager, updated):
            if point:  # once placed: the moments load onto the parameters' device
                optimizers[0].load_state_dict(point["optimizer"])
                if point.get("scaler"):
                    scalers[0].load_state_dict(point["scaler"])
            for r in range(n):
                if splits[r][1] and not first:
                    metrics[r]["held_out_loss_before"] = evaluate(r, manager)
            use(0)
            if manager is None and n == 1 and device.type == "cuda" and cfg.cuda_graphs:
                from poros.diffusion.graphs import Graphed

                stepper["net"] = Graphed(net)
            events = [EventWriter(stage) for stage in stages]
            clock = time.perf_counter()
            for step in range(first, cfg.steps):
                for o in optimizers:
                    o.zero_grad(set_to_none=True)
                values = passes(step, manager)
                for r, loss in enumerate(values):
                    if not torch.isfinite(loss):
                        raise PorosDataError(f"Non-finite loss at step {step}")
                for r, (loss, o) in enumerate(zip(values, optimizers, strict=True)):
                    scalers[r].unscale_(o)
                    norm = torch.nn.utils.clip_grad_norm_(list(tensors[r].values()), 1.0).item()
                    scalers[r].step(o)  # fp16: skipped where a gradient overflowed
                    scalers[r].update()
                    metrics[r]["loss"] = loss.item()
                    events[r].emit(PorosEvent(event_type="step", step=step,
                                              data={"loss": metrics[r]["loss"],
                                                    "grad_norm": norm}))
                updated.append(step)
                if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0:
                    torch.save({"identity": identity, "step": step + 1, "metrics": metrics[0],
                                "adapter": {k: p.detach() for k, p in tensors[0].items()},
                                "optimizer": optimizers[0].state_dict(),
                                "scaler": scalers[0].state_dict()},
                               resume.with_suffix(".tmp"))
                    resume.with_suffix(".tmp").replace(resume)
            accel.synchronize(device)
            seconds = time.perf_counter() - clock  # this process's steps
            graphed = stepper["net"] is not net and not stepper["net"].refused
            stepper["net"] = net  # its graphs go with it
            for r in range(n):
                metrics[r]["training_seconds"] = seconds
                metrics[r]["cuda_graphs"] = int(graphed)
                if splits[r][1]:
                    metrics[r]["held_out_loss_after"] = evaluate(r, manager)
                metrics[r]["h2d_bytes"] = manager.h2d_bytes_total if manager else 0

        def placed(manager, updated):
            try:
                return run(manager, updated)
            finally:
                stepper["net"] = net  # a failed placement's graphs go with it

        placement, _ = train_placed(net, device, cfg.execution, accel.mac_oom_body(placed),
                                    order=[("checkpointed", False, {})]
                                    if device.type == "mps" and chosen.placement == "checkpointed"
                                    else _order(chosen, blocks, store is not None), **kept)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        held = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        mac = accel.mac_peak(device)
        for r, ((c, _, _), stage) in enumerate(zip(jobs, stages, strict=True)):
            use(r)
            adapter = stage / "adapter"
            state = get_peft_model_state_dict(net)
            if hasattr(kind, "save_lora_weights"):  # loads with pipe.load_lora_weights
                kind.save_lora_weights(adapter, **{f"{_denoiser_name(root)}_lora_layers": state})
            else:
                from safetensors.torch import save_file

                adapter.mkdir()
                LoraConfig(r=c.rank, lora_alpha=c.rank, init_lora_weights="gaussian",
                           target_modules=lora.target_modules).save_pretrained(adapter)
                save_file({k: v.contiguous() for k, v in state.items()},
                          adapter / "adapter_model.safetensors")
            m = metrics[r]
            m.update(steps_per_second=(c.steps - first) / m["training_seconds"],
                     total_seconds=time.perf_counter() - started,
                     host_peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                     **mac)
            if peak is not None:
                m["cuda_peak_allocated_bytes"] = peak
                m["cuda_peak_reserved_bytes"] = held
                m["encode_cuda_peak_allocated_bytes"] = max(
                    encoded["encode_pixels_cuda_peak_allocated_bytes"],
                    encoded["encode_text_cuda_peak_allocated_bytes"])
            recipe = {"model_id": family, "media": FAMILIES[family].media,
                      "pipeline": kind.__name__, "objective": objective, "placement": placement,
                      "base": str(root) if c.local_model else c.checkpoint
                      or FAMILIES[family].checkpoint, "revision": revision,
                      "settings": c.model_dump(mode="json")}
            write_json(adapter / "recipe.json", recipe)
            shared = {"runs": n, "index": r, "outputs": [str(o) for _, _, o in jobs]} if n > 1 \
                else None
            write_json(stage / "receipt.json", {**recipe, "device": device.type,
                                                "plan": chosen.json(),
                                                "text_encoders_streamed": streamed,
                                                "kept_blocks": chosen.keep if placement ==
                                                chosen.placement else None,
                                                "multi_run": shared, "metrics": m})
            _mark_run(stage, family)
    resume.unlink(missing_ok=True)
    return metrics[0] if runs is None else {"runs": metrics}  # runs given: a list, of one too


def _ssd_denoiser(root, dtype, store_path, revision):
    """The denoiser with its blocks' frozen weights in an SSD store (poros.sss.dense: one slab a
    block) and only the rest in host memory, so a denoiser larger than the host's RAM trains.
    The store is built once from the checkpoint's files, a tensor at a time, and reused while
    the checkpoint, its revision and the precision match. Modules the model keeps in fp32
    stay in host memory, as they stay resident when streamed."""
    import re

    import diffusers
    import torch
    from accelerate import init_empty_weights
    from safetensors import safe_open

    from poros.diffusion.stream import denoiser_blocks
    from poros.sss.dense import DenseStore
    from poros.stores import default_store_dir

    sub = _denoiser_name(root)
    cls = getattr(diffusers, json.loads((root / "model_index.json").read_text())[sub][1])
    with init_empty_weights():  # buffers as built, in the precision a full load leaves them
        net = cls.from_config(cls.load_config(root / sub))
    fp32 = set(net._keep_in_fp32_modules or ())
    owner, layers = {}, []
    for prefix, block in denoiser_blocks(net):
        entries = []
        for name, param in block.named_parameters():
            if not fp32 & set(name.split(".")):
                owner[f"{prefix}.{name}"] = param
                entries.append((f"{prefix}.{name}", dtype, tuple(param.shape)))
        layers.append(entries)
    folder = root / sub
    # the files a full load takes (_denoiser): one variant where a snapshot holds several
    files = sorted(folder / n for n in accel.loaded([p.name for p in folder.iterdir()])[0])
    if not files:
        raise PorosConfigError(f"{folder} has no safetensors files to build an SSD store from")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", str(root).strip("/"))[-120:]
    store = DenseStore(Path(store_path or default_store_dir()) / f"{slug}.media.dense.sss")
    meta = {"checkpoint": str(folder), "revision": revision, "dtype": str(dtype),
            "files": [[f.name, f.stat().st_size] for f in files]}
    reused = store.prepare(meta, layers)
    rest, seen = {}, set()
    try:
        for file in files:
            with safe_open(file, "pt") as f:
                for key in f.keys():
                    if key in owner:
                        seen.add(key)
                        if not reused:
                            store.write(key, f.get_tensor(key).to(dtype))
                    else:
                        rest[key] = f.get_tensor(key)
        if seen != set(owner):
            raise PorosConfigError(f"{folder} lacks {len(set(owner) - seen)} of the blocks' "
                                   "weights")
        if not reused:
            store.commit()
    except BaseException:
        store.abort()
        raise
    for key, tensor in rest.items():  # everything outside the store, as a full load casts it
        keep = fp32 & set(key.split(".")) or not tensor.is_floating_point()
        rest[key] = tensor if keep else tensor.to(dtype)
    net.load_state_dict(rest, strict=False, assign=True)
    store.open()
    for key, param in owner.items():
        owner_module, _, attr = key.rpartition(".")
        module = net.get_submodule(owner_module)
        module._parameters[attr] = torch.nn.Parameter(torch.empty(0, dtype=dtype),
                                                      requires_grad=False)
        store.bind(key, module._parameters[attr])
    if any(t.is_meta for t in (*net.parameters(), *net.buffers())):
        raise PorosConfigError(f"{folder} lacks some of the denoiser's weights")
    return net, store


def _block_count(net):
    from poros.diffusion.stream import denoiser_blocks

    return len(denoiser_blocks(net))


def _order(chosen, blocks, ssd=False):
    """The placements to try, the plan's first, then the safer ones: (name, streamed, options).
    Resident runs the model as it is; anything else runs through the block engine. From an SSD
    store, every placement streams from it (named ssd)."""
    if ssd:
        return [("ssd", True, dict(resident_blocks=k))
                for k in dict.fromkeys([chosen.keep, 0])]
    resident = ("resident", False, {})
    checkpointed = ("checkpointed", True, dict(resident_blocks=blocks))
    streamed = [("streamed", True, dict(resident_blocks=k))
                for k in dict.fromkeys([chosen.keep if chosen.placement == "streamed" else 0, 0])]
    return {"resident": [resident, checkpointed, *streamed],
            "checkpointed": [checkpointed, *streamed], "streamed": streamed}[chosen.placement]


def sample(family, run: Path, *, prompt, output: Path, seed, steps, device, base,
           **conditioning) -> str:
    import gc

    import torch

    from poros.diffusion import plan as plans

    if conditioning:
        raise PorosConfigError(f"{family} takes no options: {', '.join(sorted(conditioning))}")
    adapter = Path(run) / "adapter"
    saved = json.loads((adapter / "recipe.json").read_text())
    if saved["model_id"] != family:
        raise PorosConfigError(f"Requested {family}, but this run contains {saved['model_id']}")
    cfg = _Settings.model_validate(saved["settings"])
    if cfg.local_model:
        cfg = cfg.model_copy(update={"local_model": Path(saved["base"])})
    else:
        cfg = cfg.model_copy(update={"checkpoint": saved["base"], "revision": saved["revision"]})
    media = FAMILIES[family].media
    suffix = ".png" if media == "image" else ".mp4"
    output = Path(output)
    if output.suffix.lower() != suffix or os.path.lexists(output):
        raise PorosConfigError(f"Choose a new {suffix} output path")
    device = _device(device or cfg.device)
    dtype = _dtype(device)
    root, _, _ = _source(family, cfg, device)
    call = _call(family, cfg, prompt, steps, seed, output_type="pil")
    room, total = plans.budget(device, None)
    with torch.no_grad():  # the prompt is encoded before the denoiser loads
        room = room - plans.headroom(total) if room else None
        pipe = _pipeline(root, dtype, encoders=True, room=room, device=device)
        _text_on(pipe, device, room or 0)
        # Its own generator: the render draws the seed's first noise, as Diffusers does
        _, encoded = _until_denoiser(pipe, {**call, "generator": torch.Generator("cpu")})
        del pipe
    gc.collect()
    pipe = _pipeline(root, dtype, encoders=False)
    pipe.encode_prompt = lambda *args, **kwargs: encoded
    if not base:
        if (adapter / "pytorch_lora_weights.safetensors").is_file():
            pipe.load_lora_weights(adapter, weight_name="pytorch_lora_weights.safetensors")
        else:
            from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
            from safetensors.torch import load_file

            net = getattr(pipe, _denoiser_name(root))
            inject_adapter_in_model(LoraConfig.from_pretrained(adapter), net)
            set_peft_model_state_dict(net, load_file(adapter / "adapter_model.safetensors"))
    if device.type in ("cpu", "mps"):  # a Mac's GPU and CPU share one memory: no offload
        pipe.to(device)
    elif max(sum(p.numel() * p.element_size() for p in m.parameters())
             for m in pipe.components.values() if isinstance(m, torch.nn.Module)) \
            < 0.8 * torch.cuda.mem_get_info(device)[0]:
        pipe.enable_model_cpu_offload(device=device)  # each model fits: move whole models
    else:
        pipe.enable_sequential_cpu_offload(device=device)  # stream the largest one in parts
    result = pipe(**{k: v for k, v in call.items()
                     if k in inspect.signature(type(pipe).__call__).parameters})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        rendered = Path(tmp) / output.name
        if media == "image":
            result.images[0].save(rendered, format="PNG")
        else:
            from poros.diffusion.video import encode_mp4

            rendered.write_bytes(encode_mp4(result.frames[0], cfg.fps))
        publish(rendered, output)
    return media
