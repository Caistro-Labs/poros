from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from poros.core.errors import PorosConfigError

BASES = {
    "music": ("facebook/musicgen-small", "4c8334b02c6ec4e8664a91979669a501ec497792"),
    "voice": ("SWivid/F5-TTS", "84e5a410d9cead4de2f847e7c9369a6440bdfaca"),
    "video": (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    ),
    "audio": ("cvssp/audioldm-s-full-v2", "feeb3d14203495a4b6ac0893cbdedb2159b4819c"),
    "image": (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
    ),
}


def settings_error(exc, section, known=()):
    """A settings refusal in plain words that names the docs section listing the settings, and
    for a name it does not know, the setting of ``known`` it is closest to."""
    from difflib import get_close_matches

    def unknown(name):
        near = get_close_matches(name, list(known), n=1, cutoff=0.5)
        return f"{name} is not a setting" + (f"; this model's is {near[0]}" if near else "")

    said = "; ".join(
        unknown(".".join(map(str, e["loc"]))) if e["type"] == "extra_forbidden"
        else f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}" for e in exc.errors())
    return PorosConfigError(f"Invalid settings: {said}",
                            remediation="See the settings table in the docs.",
                            doc_url=f"docs/media.md#{section}")


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    media: Literal["audio", "image", "video", "voice", "music"]
    data: Path
    output: Path
    validation_data: Path | None = None
    local_model: Path | None = None
    local_motion: Path | None = None
    local_vocoder: Path | None = None
    voice_feature_cache: Path | None = None
    music_target: Literal["attention", "codec_heads"] = "attention"
    cache_music_hidden: bool = False
    music_seconds: float = Field(default=8.0, ge=0.25, le=30.0)
    video_frames: int = Field(default=16, ge=2, le=32)
    video_fps: int = Field(default=8, ge=1, le=60)
    gradient_accumulation: int = Field(default=1, ge=1)
    device: Literal["cuda", "cpu", "mps"] = "cuda"
    execution: Literal["auto", "streamed", "resident"] = "auto"
    train_dtype: Literal["fp32", "bf16"] = "fp32"
    kernel: Literal["reference", "triton"] = "reference"
    steps: int = Field(default=100, gt=0)
    checkpoint_every: int = Field(default=0, ge=0)  # 0: no resume point
    rank: int = Field(default=8, gt=0)
    learning_rate: float = Field(default=1e-4, gt=0)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    image_size: int = Field(default=512, ge=64, multiple_of=32)
    audio_frames: int = Field(default=512, ge=32, multiple_of=32)

    @model_validator(mode="after")
    def validate_voice_cache(self):
        if self.voice_feature_cache is not None and self.media != "voice":
            raise ValueError("voice_feature_cache requires a voice recipe")
        if self.voice_feature_cache and self.voice_feature_cache.resolve().is_relative_to(
                self.output.resolve()):  # the run folder is published whole at the end
            raise ValueError("Place voice_feature_cache outside the run output directory")
        return self

    @classmethod
    def of(cls, **fields):
        try:
            return cls(**fields)
        except ValidationError as exc:
            raise settings_error(exc, "custom-runs", cls.model_fields) from None

    @classmethod
    def read(cls, path: Path):
        try:
            model = cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise PorosConfigError(f"Cannot read diffusion recipe {path}: {exc}",
                                   doc_url="docs/media.md#custom-runs") from None
        for key in (
            "data",
            "output",
            "local_model",
            "validation_data",
            "local_motion",
            "local_vocoder",
            "voice_feature_cache",
        ):
            value = getattr(model, key)
            if value is not None:
                setattr(model, key, (path.parent / value).resolve())
        if model.local_model and not model.local_model.is_dir():
            raise PorosConfigError(f"Local Diffusers pipeline does not exist: {model.local_model}")
        return model

    def source(self):
        return (str(self.local_model), None) if self.local_model else BASES[self.media]
