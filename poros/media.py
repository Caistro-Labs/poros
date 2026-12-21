"""Train media adapters, run experimental stages, or stream blocks in a custom PyTorch loop."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from poros.core.errors import PorosConfigError, PorosDatasetNotFoundError
from poros.diffusion.asr import FAMILIES as ASR
from poros.diffusion.families import FAMILIES
from poros.diffusion.publish import publish
from poros.diffusion.qualification import RECIPES, runner
from poros.diffusion.recipe import BASES, Recipe


@dataclass(frozen=True)
class MediaModel:
    id: str
    name: str
    modality: Literal["audio", "visual"]
    task: str
    recipe: str | None = None
    extension_stages: tuple[str, ...] = ()
    backend: str | None = None
    checkpoint: str | None = None
    output_kind: str | None = None

    @property
    def workflow(self) -> Literal["adapter", "lab", "extension"]:
        if self.recipe or self.backend:
            return "adapter"
        return "extension" if self.extension_stages else "lab"

    @property
    def base(self) -> str | None:
        return BASES[self.recipe][0] if self.recipe else self.checkpoint

    @property
    def stages(self) -> tuple[str, ...]:
        return self.extension_stages or tuple(RECIPES.get(self.id, ()))


_MODELS = (
    MediaModel("f5-tts", "F5-TTS", "audio", "Voice cloning", "voice"),
    MediaModel("musicgen-small", "MusicGen Small", "audio", "Music", "music"),
    MediaModel("audioldm", "AudioLDM", "audio", "Sound effects", "audio"),
    MediaModel("ming", "Ming 0.5B", "audio", "Directed speech"),
    MediaModel("voxcpm2", "VoxCPM2", "audio", "Directed speech", backend="direct_vox",
               checkpoint="openbmb/VoxCPM2", output_kind="voice"),
    MediaModel("pocket-tts", "Pocket TTS", "audio", "Speech generation"),
    *(MediaModel(key, f.name, "audio", "Text to speech" if f.kind == "tts" else
                 "Speech recognition", backend="asr", checkpoint=f.checkpoint,
                 output_kind="voice" if f.kind == "tts" else "text") for key, f in ASR.items()),
    MediaModel("ace-step", "ACE-Step", "audio", "Song adaptation"),
    MediaModel("sd15", "Stable Diffusion 1.5", "visual", "Image generation", "image"),
    MediaModel("animatediff", "AnimateDiff", "visual", "Video motion", "video"),
    MediaModel("flux", "FLUX.2 Klein Base 4B", "visual", "Product images", backend="direct_visual",
               checkpoint="black-forest-labs/FLUX.2-klein-base-4B", output_kind="image"),
    MediaModel("wan", "Wan 2.2 TI2V 5B", "visual", "Image to video", backend="direct_visual",
               checkpoint="Wan-AI/Wan2.2-TI2V-5B-Diffusers", output_kind="video"),
    MediaModel("ltx-2", "LTX-2", "visual", "Audio and video", backend="direct_ltx",
               checkpoint="Lightricks/LTX-2", output_kind="video"),
    *(MediaModel(key, f.name, "visual", "Video generation" if f.media == "video"
                 else "Image generation", backend="families", checkpoint=f.checkpoint,
                 output_kind=f.media) for key, f in FAMILIES.items()),
)
_BY_ID = {m.id: m for m in _MODELS}


def models(modality: str | None = None) -> tuple[MediaModel, ...]:
    """Discover the installed families and their exact stages, without loading torch."""
    if modality not in (None, "audio", "visual"):
        raise PorosConfigError("Choose audio or visual")
    from poros._media_plugins import installed

    media_models = list(_MODELS)
    entries = installed()
    for (kind, name), stages in sorted(entries.items()):
        if name in _BY_ID or name in RECIPES:
            continue  # Installed packages cannot shadow a built-in ID.
        other = "visual" if kind == "audio" else "audio"
        if (other, name) in entries or any(len(providers) != 1 for providers in stages.values()):
            continue  # An ambiguous extension cannot disable discovery for unrelated families.
        media_models.append(
            MediaModel(
                name, name, kind, "Installed extension", extension_stages=tuple(sorted(stages))
            )
        )
    return tuple(m for m in media_models if modality is None or modality == m.modality)


def model(model_id: str) -> MediaModel:
    """Look up the model ID used by the CLI and agent catalog."""
    if model_id in _BY_ID:
        return _BY_ID[model_id]
    for item in models():
        if item.id == model_id:
            return item
    from poros._media_plugins import installed

    if any(name == model_id for _, name in installed()):
        raise PorosConfigError(f"Conflicting installed stage providers for {model_id!r}")
    raise PorosConfigError(f"Unknown media model {model_id!r}. See poros.media.models().")


class MediaDependencyError(ImportError):
    """The optional media software stack could not be imported."""


def _mark_run(directory: Path, family: str) -> None:
    """Include the sampler's descriptor in the backend's atomic directory publication."""
    from poros.runs import write_json

    write_json(directory / "poros-media.json", {"schema": "poros.media-run.v1", "family": family})


def _native(family, action, /, *args, **kwargs):
    if "family" in kwargs:
        raise PorosConfigError("family is not a setting. Name the model as the first argument.")
    try:
        backend = import_module(f"poros.diffusion.{family.backend}")
        return getattr(backend, action)(family.id, *args, **kwargs)
    except ImportError as exc:
        raise MediaDependencyError(f"{family.name} needs {_install_hint()}. {exc}") from exc


def _runtime(media=None):
    try:
        import diffusers  # noqa: F401

        if media == "voice":
            import vocos  # noqa: F401
        from poros.diffusion import run

        return run
    except ImportError as exc:
        raise MediaDependencyError(f"Media training needs {_install_hint()}: {exc}") from exc


def _install_hint() -> str:
    """What installs the missing media packages: a `poros media` command does it on first use."""
    try:
        import shlex

        from poros.cli.media_setup import install_argv

        argv = install_argv()
    except Exception:  # an odd install: the extra says the same
        argv = []
    said = shlex.join(argv) if argv else "pip install 'poros-train[media]'"
    return f"the media packages. A poros media command installs them, or run {said}"


# Trained, reloaded and rendered on compute capability 7.5 (a Colab T4, no bf16): the image
# families in fp16 with scaled losses, the rest in fp32. Every other model needs bf16 (8.0+).
RUNS_ON_TURING = ("sdxl", "sana", "sd15", "musicgen-small", "whisper")


def _gpu_gate(model_id: str, device: str | None) -> None:
    """Refuse a CUDA card this model has not trained on, before anything downloads."""
    try:
        import torch
    except ImportError:  # no GPU to gate: the run names the missing media packages
        return
    if device == "cpu" or not torch.cuda.is_available():
        return
    have = torch.cuda.get_device_capability()
    if have >= (8, 0) or (have >= (7, 5) and model_id in RUNS_ON_TURING):
        return
    from poros.core.errors import PorosGpuUnsupportedError

    name = torch.cuda.get_device_name()
    raise PorosGpuUnsupportedError(
        f"{model_id} needs a GPU with bf16 (compute capability 8.0 or newer); this {name} is "
        f"{have[0]}.{have[1]}." + (f" On 7.5 Poros trains {', '.join(RUNS_ON_TURING)}."
                                   if have >= (7, 5) else ""),
        remediation="Use an Ampere or newer GPU (A100, L4, RTX 30 or 40 series)"
        + (", or one of those models." if have >= (7, 5) else "."),
        doc_url="docs/media.md#image-and-video-models")


def _refusals(model_id: str, settings: dict) -> None:
    """What refuses a training call before anything installs or downloads for it."""
    _gpu_gate(model_id, settings.get("device"))
    backend = model(model_id).backend
    if backend and backend != "families" and {"runs", "check"} & settings.keys():
        raise PorosConfigError(f"{model_id} trains one run at a time, with no check")


def train(model_id: str | Recipe, *, data=None, output=None, **settings) -> dict:
    """Train a dataset adapter in a new run directory and return its metrics."""
    if isinstance(model_id, Recipe):
        if data is not None or output is not None or settings:
            raise PorosConfigError("Pass the configured Recipe on its own")
        cfg = model_id
        _gpu_gate(next(m.id for m in _MODELS if m.recipe == cfg.media), cfg.device)
    else:
        family = model(model_id)
        _refusals(model_id, settings)
        if family.backend:
            runs = settings.pop("runs", None)
            check = settings.get("check", False)
            jobs = [{**r} for r in runs] if runs is not None else [{"data": data,
                                                                    "output": output}]
            for job in jobs:
                if job.get("data") is None or job.get("output") is None:
                    raise PorosConfigError("Give a JSONL manifest and a new output directory")
                job["data"] = Path(job["data"]).expanduser().resolve()
                job["output"] = Path(job["output"]).expanduser().absolute()
                if not job["data"].is_file():
                    raise PorosDatasetNotFoundError(f"Manifest does not exist: {job['data']}")
                if not check and (job["output"].exists() or job["output"].is_symlink()):
                    raise PorosConfigError(f"Output already exists: {job['output']}",
                                           remediation="Choose a new output folder.")
            if runs is not None:
                return _native(family, "train", runs=jobs, **settings)
            return _native(family, "train", **jobs[0], **settings)
        if family.recipe is None:
            raise PorosConfigError(
                f"{model_id} uses run_stage(). Choose from {', '.join(family.stages)}"
            )
        cfg = Recipe.of(media=family.recipe, data=data, output=output, **settings)
    # Absolute paths also let a new Python process reload a local base from another directory.
    cfg = cfg.model_copy(
        update={k: v.expanduser().resolve() for k, v in cfg if isinstance(v, Path)}
    )
    return _runtime(cfg.media).train(cfg)


def download_bytes(model_id: str, **settings) -> int:
    """Bytes ``train(model_id, ...)`` would still download, as the Hub reports them (0 with
    ``local_model``, offline, or once they are on disk). Nothing downloads. A Diffusers pipeline
    counts the files it loads; any other model, its weights and configs."""
    from huggingface_hub import constants

    family = model(model_id)
    if settings.get("local_model") or constants.HF_HUB_OFFLINE:
        return 0
    if family.backend == "families":
        from poros.diffusion.families import _settings, _source

        options = {k: v for k, v in settings.items() if k not in ("runs", "check")}
        cfg = _settings(model_id, options)
        device = None
        if sys.platform == "darwin":  # a pipeline too large for the Mac: refused, not asked
            from poros.diffusion.accel import device as resolve

            device = resolve(cfg.device)
        return _source(model_id, cfg, device, fetch=False)[2]
    if family.backend == "direct_visual":
        from poros.diffusion.direct_visual import download_bytes as visual

        return visual(model_id, settings)
    repo, revision = (BASES[family.recipe] if family.recipe else
                      (settings.get("checkpoint") or family.checkpoint, settings.get("revision")))
    if family.backend in ("direct_ltx", "direct_vox"):  # each pins its own commit
        repo, revision = family.checkpoint, import_module(
            f"poros.diffusion.{family.backend}").REVISION
    from huggingface_hub import snapshot_download

    if family.recipe in ("image", "audio"):
        from poros.diffusion.families import _pending

        return _pending(repo, revision)  # the files its Diffusers pipeline loads
    if family.recipe == "video":  # Stable Diffusion 1.5 without its safety checker, and the
        from poros.diffusion.families import _pending  # AnimateDiff motion adapter in fp16
        from poros.diffusion.video import MOTION_ID, MOTION_REVISION

        motion = snapshot_download(MOTION_ID, revision=MOTION_REVISION, dry_run=True,
                                   allow_patterns=["config.json", "*.fp16.safetensors"])
        return _pending(repo, revision, safety_checker=None, feature_extractor=None) + sum(
            f.file_size for f in motion if f.will_download)

    if family.backend in ("direct_ltx", "direct_vox"):
        FILES = import_module(f"poros.diffusion.{family.backend}").FILES  # noqa: N806

        files = snapshot_download(repo, revision=revision, dry_run=True, allow_patterns=FILES)
        return sum(f.file_size for f in files if f.will_download)
    files = snapshot_download(repo, revision=revision, dry_run=True)
    weights = ([f for f in files if f.filename.endswith(".safetensors")]
               or [f for f in files if f.filename.endswith((".bin", ".pt", ".pth"))])
    small = [f for f in files if f.filename.endswith((".json", ".txt", ".model"))]
    return sum(f.file_size for f in weights + small if f.will_download)


def sample(
    run: str | Path,
    *,
    prompt: str,
    output: str | Path,
    seed: int = 42,
    steps: int = 25,
    device: str | None = None,
    base: bool = False,
    reference_audio: str | Path | None = None,
    reference_text: str | None = None,
    first_frame: str | Path | None = None,
    direction: str | None = None,
    **conditioning,
) -> str:
    """Reload an adapter, write its WAV, PNG or MP4, and return the media kind."""
    if not isinstance(prompt, str) or not prompt.strip() or steps < 1 or not 0 <= seed < 2**32:
        raise PorosConfigError("Give a non-empty prompt, positive steps and a 32-bit unsigned seed")
    if device not in (None, "cpu", "cuda", "mps"):
        raise PorosConfigError("Choose cpu, cuda or mps")
    run = Path(run).expanduser()
    output = Path(output).expanduser()
    if not run.is_dir():
        raise PorosConfigError(f"No run at {run}",
                               remediation="Give the output folder a media train published.")
    marker = run / "poros-media.json"
    if marker.exists():
        try:
            meta = json.loads(marker.read_bytes())
            family = _BY_ID[meta["family"]]
            if meta["schema"] != "poros.media-run.v1" or not family.backend:
                raise ValueError("unsupported run format")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise PorosConfigError(f"Invalid media run descriptor in {run}") from exc
        if output.exists() or output.is_symlink():
            raise PorosConfigError(f"Output already exists: {output}",
                                   remediation="Choose a new -o file.")
        for name, value in (("first_frame", first_frame), ("direction", direction),
                            ("reference_audio", reference_audio),
                            ("reference_text", reference_text)):
            if value is not None:
                conditioning[name] = value
        output.parent.mkdir(parents=True, exist_ok=True)
        # Render privately. Publishing with a hard link also protects two concurrent samplers.
        with TemporaryDirectory(dir=output.parent) as tmp:
            rendered = Path(tmp) / output.name
            kind = _native(family, "sample", run, prompt=prompt, output=rendered, seed=seed,
                           steps=steps, device=device, base=base, **conditioning)
            try:
                publish(rendered, output)
            except FileExistsError as exc:
                raise PorosConfigError(f"Output already exists: {output}") from exc
        return kind
    if first_frame is not None or direction is not None or conditioning:
        raise PorosConfigError("These conditioning options require a compatible media family")
    return _runtime().sample(
        Path(run),
        prompt,
        Path(output),
        seed,
        steps,
        device,
        base,
        Path(reference_audio) if reference_audio is not None else None,
        reference_text,
    )


def transcribe(run: str | Path, audio: str | Path, *, output: str | Path | None = None,
               base: bool = False, device: str | None = None) -> dict:
    """Transcribe one recording with a speech-recognition run, or score a manifest of
    recordings and their words: `wer_base` and `wer_adapter`."""
    run = Path(run).expanduser()
    try:
        family = _BY_ID[json.loads((run / "poros-media.json").read_bytes())["family"]]
    except (KeyError, ValueError, OSError) as exc:
        raise PorosConfigError(f"No media run in {run}") from exc
    if family.output_kind != "text":
        raise PorosConfigError(f"{family.name} does not transcribe. Use poros.media.sample().")
    if output is not None and (Path(output).exists() or Path(output).is_symlink()):
        raise PorosConfigError(f"Output already exists: {output}")
    return _native(family, "transcribe", run, Path(audio).expanduser(), output=output, base=base,
                   device=device)


def repair(sample: str | Path, *, criteria, retry=None, output: str | Path | None = None) -> dict:
    """Score a saved sample, optionally render one revised candidate and apply the same criteria.

    Criteria and retry recipes accept dictionaries or JSON file paths. Paths inside a JSON file
    resolve relative to that file. An already accepted sample skips rendering.
    """
    from poros.diffusion.repair import repair as evaluate_and_retry

    return evaluate_and_retry(sample, criteria=criteria, retry=retry, output=output)


def run_stage(
    family: str, stage: str, args: Sequence[str] = (), *, interpreter=None, stdout=None
) -> int:
    """Run an installed lab stage in its own process. Return its shell exit status."""
    if isinstance(args, (str, bytes)):
        raise TypeError("Pass stage arguments as a sequence of strings")
    if family in RECIPES:
        command = runner(family, stage, interpreter)
    else:
        item = model(family)
        if stage not in item.extension_stages:
            raise PorosConfigError(f"{family} has no installed stage {stage!r}")
        command = [
            str(interpreter or sys.executable),
            "-P",
            "-m",
            "poros._media_plugins",
            item.modality,
            family,
            stage,
        ]
    result = subprocess.run([*command, *args], stdout=stdout)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def stream_blocks(
    module, block_paths: Sequence[str], *, device, resident_blocks: int = 0, stage_dtype=None
):
    """Stream explicitly named, disjoint frozen stages in the caller's PyTorch training loop.

    Supply a CPU module, freeze its base and attach trainable adapters first. The caller owns
    data, conditioning, objective, optimizer and export. Keep backward inside the context.
    """
    import torch

    from poros.diffusion.stream import execution

    if isinstance(block_paths, (str, bytes)):
        raise TypeError("Pass block paths as a sequence of module names")
    return execution(
        module,
        torch.device(device),
        True,
        stage_dtype=stage_dtype,
        resident_blocks=resident_blocks,
        block_paths=tuple(block_paths),
    )
