"""Local caption manifests and the two reference encoders' input formats."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from poros.core.errors import PorosDataError


def read_manifest(path: Path, media: str) -> list[tuple[Path, str]]:
    asset_key, text_key = ("audio", "text") if media == "voice" else (media, "caption")
    if media == "music":
        asset_key = "audio"
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not all(
                        isinstance(row.get(k), str) and row[k].strip()
                        for k in (asset_key, text_key)
                    ):
                        raise ValueError(f"expected non-empty {asset_key} and {text_key} strings")
                    asset = path.parent / row[asset_key]
                    if not asset.is_file():
                        raise ValueError(f"file does not exist: {asset}")
                    rows.append((asset, row[text_key]))
                except ValueError as exc:
                    raise PorosDataError(f"{path}:{line_no}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise PorosDataError(f"Cannot read {path}: {exc}") from exc
    if not rows:
        raise PorosDataError(f"{path} has no captioned {media} rows")
    return rows


def file_stamp(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint_rows(rows, count):
    stamps, contents = {}, {}
    for asset, _ in rows:
        if asset not in stamps:
            stamps[asset] = file_stamp(asset)
            contents[asset] = file_digest(asset)
            if stamps[asset] != file_stamp(asset):
                raise PorosDataError(f"Media changed while hashing: {asset}")
    keys = [[contents[asset], caption] for asset, caption in rows]
    if {r[0] for r in keys[:count]} & {r[0] for r in keys[count:]}:
        raise PorosDataError("The validation manifest contains training media by content")
    return stamps, keys


def read_splits(training: Path, validation: Path | None, media: str):
    """Load manifest rows and reject byte-identical assets across training and validation."""
    rows = read_manifest(training.expanduser().resolve(), media)
    if validation is None:
        return rows, []
    held = read_manifest(validation.expanduser().resolve(), media)
    try:
        fingerprint_rows(rows + held, len(rows))
    except OSError as exc:
        raise PorosDataError(f"Cannot verify training and validation media: {exc}") from exc
    return rows, held


def image_tensor(path: Path, size: int):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        crop = ImageOps.fit(rgb, (size, size), method=Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(crop)).permute(2, 0, 1)
    return pixels.float().div_(127.5).sub_(1).unsqueeze(0)


@lru_cache(maxsize=1)
def _audio_frontend():
    import torchaudio

    # AudioLDM's TacotronSTFT uses magnitude, a Slaney-normalized mel bank and natural log.
    return torchaudio.transforms.MelSpectrogram(
        16000,
        n_fft=1024,
        win_length=1024,
        hop_length=160,
        n_mels=64,
        f_min=0,
        f_max=8000,
        power=1,
        norm="slaney",
        mel_scale="slaney",
    )


def audio_tensor(path: Path, frames: int):
    import numpy as np
    import soundfile as sf
    import torch
    import torch.nn.functional as F
    import torchaudio.functional as AF

    with sf.SoundFile(path) as f:
        # Read only the training window, including a resampling filter margin.
        samples = f.read(
            frames=int(np.ceil(frames * 0.01 * f.samplerate)) + 256, dtype="float32", always_2d=True
        )
        if not len(samples) or not np.isfinite(samples).all():
            raise PorosDataError(f"Empty or non-finite audio in {path}")
        wav = AF.resample(torch.from_numpy(samples[:, 0].copy()), f.samplerate, 16000)
    wav = wav[: frames * 160]
    wav = wav - wav.mean()
    wav = wav * (0.5 / wav.abs().max().clamp_min(1e-8))
    wav = F.pad(wav, (0, frames * 160 - wav.numel()))
    mel = _audio_frontend()(wav)[:, :frames].clamp_min_(1e-5).log_()
    return mel.T.contiguous()[None, None]
