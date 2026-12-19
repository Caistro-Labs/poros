"""Discover and run the experimental media recipes installed with Poros."""

from __future__ import annotations

import sys
import sysconfig
from pathlib import Path

_VISUAL = "media_visual_qualification.py"
_SAMPLE = "media_visual_samples.py"
_VOICE = "media_voice_qualification"
RECIPES = {
    model: {
        **{
            stage: (_VISUAL, model, stage)
            for stage in ("prepare", "resident", "streamed", "compare")
        },
        "sample": (_SAMPLE, model),
        "block": ("media_visual_pretrained_slice.py", model),
    }
    for model in ("flux", "wan")
}
RECIPES["flux"]["parallel"] = ("media_visual_parallel.py",)
RECIPES["flux"]["capacity"] = ("media_visual_capacity.py",)
RECIPES["wan"]["motion"] = ("media/ycb_sku/motion.py",)
RECIPES["flux"].update(cpu=("media_visual_flux_cpu.py",), text=("media_visual_flux_text.py",))
RECIPES.update(
    {
        "qwen-image": {
            s: ("media_qwen_qualification.py", s)
            for s in ("prepare", "block", "streamed", "sample")
        },
        "kernels": {"benchmark": ("media/kernel_bench.py",)},
        "ltx-2": {"sync": ("media/ltx_av_sync.py",)},
        "sana": {"train": ("media_sana_qualification.py",)},
        "pocket-tts": {
            "train": ("media_acoustic_qualification.py",),
            "sample": ("media_acoustic_qualification_replay.py",),
        },
        "ace-step": {
            "stage": ("media_acoustic_qualification_base.py", "--stage-only"),
            "train": ("media_acoustic_qualification_base.py",),
            "vae": ("media_acoustic_qualification_ace.py",),
            "score": ("media/score_song.py",),
            "cpu": ("media_acoustic_qualification_cpu.py",),
        },
        "ming": {
            "stage": (f"{_VOICE}/stage.py", "ming"),
            "score": (f"{_VOICE}/score.py",),
            "direction": (f"{_VOICE}/direction.py",),
            "train": (f"{_VOICE}/ming.py",),
            "cpu": (f"{_VOICE}/ming_cpu.py",),
            "benchmark": (f"{_VOICE}/ming_benchmark.py",),
        },
        "voxcpm2": {
            "stage": (f"{_VOICE}/stage.py", "voxcpm2"),
            "score": (f"{_VOICE}/score.py",),
            "direction": (f"{_VOICE}/direction.py",),
            "train": (f"{_VOICE}/voxcpm2.py",),
            "frontend": (f"{_VOICE}/frontend.py",),
            "acoustic": (f"{_VOICE}/vox_acoustic.py",),
        },
    }
)


RECIPES["qwen-image"]["parallel"] = ("media_visual_parallel.py", "--model", "qwen-image")


RECIPES["qwen-image"]["capacity"] = ("media_visual_capacity.py", "--model", "qwen-image")


def runner(family: str, stage: str, interpreter: Path | None = None) -> list[str]:
    from poros.core.errors import PorosConfigError

    stages = RECIPES.get(family)
    if not stages:
        raise PorosConfigError(
            f"Unknown model {family!r}. Choose from {', '.join(sorted(RECIPES))}"
        )
    if stage not in stages:
        raise PorosConfigError(f"{family} supports these stages: {', '.join(stages)}")
    name, *arguments = stages[stage]
    return [str(interpreter or sys.executable), str(script_path(name)), *arguments]


def script_path(name: str) -> Path:
    from poros.core.errors import PorosConfigError

    # Editable installs use checkout sources. Wheels install the same files in their data scheme.
    source = Path(__file__).resolve().parents[2] / "scripts"
    installed = Path(sysconfig.get_path("data")) / "share/poros/qualification"
    # pip install --user puts the wheel's data files under the user base
    user_data = sysconfig.get_path("data", sysconfig.get_preferred_scheme("user"))
    user = Path(user_data) / "share/poros/qualification"
    for folder in (source, installed, user):
        script = folder / name
        if script.is_file():
            return script
    raise PorosConfigError(f"Missing installed lab runner {name}. Reinstall the Poros wheel.")
