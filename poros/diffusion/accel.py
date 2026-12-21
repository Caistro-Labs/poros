"""Where a media run computes: CUDA, a Mac's GPU (``mps``) or the CPU.

On a Mac the default device, ``cuda``, runs on the Mac's GPU, as ``poros train`` does for LLMs.
CPU and GPU share one memory there, so streaming frees nothing: a model too large for it is
refused before it loads.
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
from contextlib import contextmanager
from math import prod
from pathlib import Path

from poros.core.errors import PorosConfigError

_CUDA = "CUDA is unavailable. Choose device='cpu' for CPU training."
# A component's weights as Diffusers loads them by default: no variant such as .fp16.
_WEIGHTS = re.compile(r"[a-z_]+(-\d{5}-of-\d{5})?\.safetensors")
_VARIANT = re.compile(r"[a-z_]+\.(fp16|bf16)(-\d{5}-of-\d{5})?\.safetensors")


def loaded(names, variant=None):
    """Of one component's file names, the weights a pipeline loads and their variant: those of
    ``variant`` where it has them, else the default ones, else the fp16 or bf16 files a component
    ships alone (as some community checkpoints ship every component), with that variant's name."""
    def of(kind):
        return [n for n in names if (m := _VARIANT.fullmatch(n)) and m[1] == kind]

    if variant and of(variant):
        return of(variant), variant
    default = [n for n in names if _WEIGHTS.fullmatch(n)]
    if default:
        return default, None
    return next(((of(v), v) for v in ("fp16", "bf16") if of(v)), ([], None))


def device(name, unavailable=_CUDA):
    import torch

    if name == "mps" or (name == "cuda" and sys.platform == "darwin"
                         and not torch.cuda.is_available()):
        if not torch.backends.mps.is_available():
            raise PorosConfigError("torch finds no MPS device: MPS is an Apple silicon Mac's GPU, "
                                   "and a virtual machine has none. Choose device='cpu'.")
        if not {"PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"} & set(
                os.environ):  # as LLM training sets them: an out-of-memory error, not swap
            from poros import metal

            high, low = metal.watermarks()
            os.environ.update(PYTORCH_MPS_HIGH_WATERMARK_RATIO=high,
                              PYTORCH_MPS_LOW_WATERMARK_RATIO=low)
        return torch.device("mps")
    if name == "cuda" and not torch.cuda.is_available():
        raise PorosConfigError(unavailable)
    return torch.device(name)


def mac_only(name, model):
    """Refuse a trainer written for CUDA when it would run on a Mac's GPU."""
    if name == "cuda" and sys.platform == "darwin":  # torch is asked only where it decides
        import torch

        name = "cuda" if torch.cuda.is_available() else "mps"
    if name == "mps":
        raise PorosConfigError(
            f"{model} does not train on a Mac's GPU: its trainer is written for NVIDIA GPUs. "
            "Set device to cpu to run it on this Mac's CPU, which is slow. On a Mac's GPU, "
            "train Stable Diffusion 1.5, SDXL, Sana, MusicGen, AudioLDM, Whisper or wav2vec 2.0.")


@contextmanager
def mac_oom(fix="Use a smaller size, rank or batch, or a smaller model."):
    """A Mac's GPU reports out of memory as a plain RuntimeError, whose words advise lifting the
    limit, which can freeze the Mac. Raise torch's OutOfMemoryError instead, so placement falls
    back as on CUDA, with words a person can act on."""
    import torch

    try:
        yield
    except torch.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        if "MPS backend out of memory" not in str(exc):
            raise
        detail = str(exc).split(". ")[0]
        raise torch.OutOfMemoryError(f"This Mac's GPU ran out of memory: {detail}. {fix}") from exc


def mac_oom_body(body):
    """``body`` under ``mac_oom``: a trainer's placed loop."""
    def run(*args):
        with mac_oom():
            return body(*args)
    return run


def synchronize(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def mac_peak(device):
    """On a Mac's GPU, this process's peak footprint, GPU memory included. ``{}`` elsewhere."""
    if device.type != "mps":
        return {}
    from poros.metal import machine

    return {"mac_peak_footprint_bytes": machine.footprint()}


def _params(header):
    return sum(prod(v["shape"]) for k, v in header.items() if k != "__metadata__")


def _local(root, component):
    total = 0
    folder = Path(root) / component
    for name in loaded([p.name for p in folder.glob("*.safetensors")])[0]:
        with open(folder / name, "rb") as f:
            total += _params(json.loads(f.read(struct.unpack("<Q", f.read(8))[0])))
    return total


def check_size(root, name, element_size, denoiser, repo=None, revision=None):
    """On a Mac, refuse a pipeline whose encoders or denoiser leave less than a quarter of the
    GPU's memory free: the rule ``execution: auto`` keeps on CUDA, with no streaming after it.
    With ``repo``, it reads the weights' headers on the Hub, before they download."""
    from poros.metal import machine

    limit = machine.gpu_working_set()
    if not limit:
        return
    index = json.loads((Path(root) / "model_index.json").read_text())
    names = [k for k, v in index.items() if isinstance(v, list) and v[0]]
    if repo:
        from huggingface_hub import HfApi

        api = HfApi()
        params, files = dict.fromkeys(names, 0), {}
        for file in api.list_repo_files(repo, revision=revision):
            part, _, base = file.rpartition("/")
            files.setdefault(part, []).append(base)
        for part in params:
            for base in loaded(files.get(part, []))[0]:
                meta = api.parse_safetensors_file_metadata(repo, f"{part}/{base}",
                                                           revision=revision)
                params[part] += sum(meta.parameter_count.values())
    else:
        params = {k: _local(root, k) for k in names if (Path(root) / k).is_dir()}
    stages = {"denoiser needs": params.pop(denoiser, 0) * element_size,
              "text encoders and VAE need": sum(params.values()) * element_size}
    stage, need = max(stages.items(), key=lambda kv: kv[1])
    if need > 0.75 * limit:
        raise PorosConfigError(
            f"{name} is too large for this Mac: its {stage} {need / 1e9:.1f} GB, and the GPU holds "
            f"{limit / 1e9:.1f} GB with a quarter kept free. CPU and GPU share one memory on a "
            "Mac, so streaming does not help. Choose a smaller model such as sdxl or sana, or "
            "train on an NVIDIA GPU.")
