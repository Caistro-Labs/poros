"""F5 acoustic features and their optional content-addressed disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from filelock import FileLock
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from poros.core.errors import PorosDataError

# Bump whenever the waveform normalization, resampling or F5 mel calculation changes.
_FRONTEND = "f5-v1-vocos-24khz-mono-rms01-fft1024-hop256-mel100-v1"


def recording_mel(model, audio):
    import soundfile as sf
    import torchaudio.functional as af

    name = getattr(audio, "name", audio) if hasattr(audio, "read") else audio
    try:
        with sf.SoundFile(audio) as source:
            if not 0.3 <= source.frames / source.samplerate <= 30:
                raise PorosDataError(
                    f"Segment speech into transcribed clips of 0.3 to 30 seconds: {name}"
                )
            wav = source.read(dtype="float32", always_2d=True)
            sr = source.samplerate
    except sf.SoundFileError as exc:
        raise PorosDataError(f"Cannot read recording {name}: {exc}") from exc
    wav = af.resample(torch.from_numpy(wav).mean(1), sr, 24000)
    rms = wav.square().mean().sqrt()
    if not torch.isfinite(rms) or rms < 1e-5:
        raise PorosDataError(f"Silent or non-finite recording: {name}")
    wav = wav * (0.1 / rms.clamp(max=0.1))
    return model.mel_spec(wav[None]).transpose(1, 2).contiguous()


def _frontend_key(model):
    import soundfile as sf
    import torchaudio

    settings = [
        _FRONTEND,
        model.mel_spec.n_fft,
        model.mel_spec.win_length,
        model.mel_spec.hop_length,
        model.mel_spec.n_mel_channels,
        model.mel_spec.target_sample_rate,
        torch.__version__,
        torchaudio.__version__,
        sf.__version__,
        sf.__libsndfile_version__,
        torch.backends.cpu.get_cpu_capability(),
        torch.get_num_threads(),
        torch.get_float32_matmul_precision(),
    ]
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


def _checksum(tensor):
    return hashlib.sha256(memoryview(tensor.numpy()).cast("B")).hexdigest()


def _valid(path, frontend, audio_hash):
    try:
        with safe_open(path, framework="pt", device="cpu") as entry:
            metadata = entry.metadata() or {}
            if (
                metadata.get("frontend") != frontend
                or metadata.get("audio") != audio_hash
                or entry.keys() != ["mel"]
            ):
                return False
            feature = entry.get_slice("mel")
            shape = feature.get_shape()
            if (
                feature.get_dtype() != "F32"
                or len(shape) != 3
                or shape[0] != 1
                or shape[2] != 100
                or not 0 < shape[1] <= 2813
            ):
                return False
            return metadata.get("sha256") == _checksum(entry.get_tensor("mel"))
    except (FileNotFoundError, SafetensorError):
        return False


def _stamp(audio):
    stat = os.fstat(audio.fileno())
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _cached_mel(model, source, cache, frontend):
    # Hash and decode through one open file so a path rename cannot mix two recordings.
    with source.open("rb") as audio:
        stamp = _stamp(audio)
        key = hashlib.file_digest(audio, "sha256").hexdigest()
        directory = cache / frontend / key[:2]
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{key}.safetensors"
        with FileLock(str(target) + ".lock"):
            hit = _valid(target, frontend, key)
            if not hit:
                audio.seek(0)
                feature = recording_mel(model, audio)
            if _stamp(audio) != stamp:
                raise PorosDataError(f"Recording changed during feature preparation: {source}")
            if not hit:
                metadata = {"frontend": frontend, "audio": key, "sha256": _checksum(feature)}
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    staged = Path(tmp) / "features.safetensors"
                    save_file({"mel": feature}, staged, metadata=metadata)
                    os.replace(staged, target)
    return target, hit


def prepare_mels(model, recordings, scratch, cache=None):
    """Return one feature path per manifest row in order and the number of reused rows."""
    paths = []
    hits = 0
    frontend = _frontend_key(model) if cache is not None else None
    for index, source in enumerate(recordings):
        if cache is None:
            target = scratch / f"{index}.st"
            save_file({"mel": recording_mel(model, source)}, target)
        else:
            target, hit = _cached_mel(model, source, cache, frontend)
            hits += hit
        paths.append(target)
    return paths, hits
