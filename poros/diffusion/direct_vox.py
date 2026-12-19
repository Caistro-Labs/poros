"""Public VoxCPM2 dataset adapter backed by the native OpenBMB model and packer."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from poros.core.errors import PorosConfigError
from poros.diffusion.data import read_splits
from poros.diffusion.qualification import runner

MODEL = "openbmb/VoxCPM2"
REVISION = "7936080b41163874f38610f46f438e2c0757f9fd"
FILES = ["*.json", "tokenizer.model", "*.txt", "model.safetensors", "audiovae.*"]  # it fetches


class _Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    device: Literal["cpu", "cuda"] = "cuda"
    execution: Literal["streamed", "resident"] = "streamed"
    steps: int = Field(100, gt=0)
    seed: int = Field(42, ge=0, lt=2**32)
    rank: int = Field(8, gt=0)
    learning_rate: float = Field(1e-4, gt=0, validation_alias=AliasChoices("learning_rate", "lr"))
    cache: bool = True
    max_length: int = Field(512, ge=8)
    threads: int = Field(2, ge=1)
    local_model: Path | None = None
    validation_data: Path | None = None
    reference_audio: Path | None = None
    interpreter: Path | None = None


def _source(local):
    if local:
        path = Path(local).expanduser().resolve()
        if not (path / "config.json").is_file():
            raise PorosConfigError(f"VoxCPM2 checkpoint needs a config.json in {path}")
        return {"model": MODEL, "revision": None, "base": str(path)}
    return {"model": MODEL, "revision": REVISION, "base": None}


def _reference(path):
    if path is None:
        return None
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise PorosConfigError(f"Reference audio does not exist: {path}")
    return str(path)


def _rows(rows, split):
    return [
        {"audio": str(path), "text": transcript, "id": f"{split}-{index}"}
        for index, (path, transcript) in enumerate(rows, 1)
    ]


@contextmanager
def _destination(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(output.parent / f".{output.name}.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise PorosConfigError(f"Another process is writing {output}") from exc
    try:
        if os.path.lexists(output):
            raise PorosConfigError(f"Output already exists: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
            yield Path(tmp)
    finally:
        lock.release()


def _worker(job, tmp, interpreter):
    from poros import media_env
    from poros.diffusion import accel

    accel.mac_only(job.get("device"), "VoxCPM2")  # once the data checks pass, before any launch
    python = media_env.python(interpreter)  # made on first use: Poros's own VoxCPM2 environment
    command = runner("voxcpm2", "train", Path(python).expanduser())
    spec = tmp / "job.json"
    spec.write_text(json.dumps({**job, "files": FILES}), encoding="utf-8")
    env = dict(os.environ)
    # Only expose Poros itself. The worker resolves all native dependencies in
    # its own venv, including its compatible Transformers and PyTorch versions.
    imports = tmp / "worker-imports"
    imports.mkdir()
    (imports / "poros").symlink_to(Path(__file__).resolve().parents[1], target_is_directory=True)
    env["PYTHONPATH"] = str(imports)
    try:
        result = subprocess.run(
            [command[0], "-P", *command[1:], "--media-job", str(spec)], env=env, stdout=2
        )
    except OSError as exc:
        raise PorosConfigError(f"Cannot start VoxCPM2 interpreter {python}: {exc}") from exc
    if result.returncode == 5:
        from poros.media import MediaDependencyError

        raise MediaDependencyError(
            f"VoxCPM2 runtime is incomplete in {python}. Remove {media_env.root()} and Poros "
            "makes it again, or set POROS_VOXCPM_PYTHON to another interpreter."
        )
    if result.returncode:
        raise PorosConfigError(
            f"VoxCPM2 {job['phase']} exited with status {result.returncode}. See worker stderr."
        )


def train(family, *, data: Path, output: Path, **settings) -> dict:
    try:
        cfg = _Options(**settings)
    except ValidationError as exc:
        from poros.diffusion.recipe import settings_error

        raise settings_error(exc, "dataset-to-adapter-with-flux-wan-voxcpm2-and-ltx-2",
                             _Options.model_fields) from None
    rows, held = read_splits(Path(data), cfg.validation_data, "voice")
    if held:
        import logging

        logging.getLogger(__name__).warning(
            "VoxCPM2 scores no held-out loss: validation_data is kept with the run, not scored")
    train_rows = _rows(rows, "train")
    dev = _rows(held, "heldout")
    ref = _reference(cfg.reference_audio)
    source = _source(cfg.local_model or os.environ.get("POROS_VOXCPM_MODEL"))
    output = Path(output).expanduser().absolute()
    with _destination(output) as tmp:
        recordings, work = tmp / "recordings", tmp / "run"
        recordings.mkdir()
        work.mkdir()
        for split, items in (
            ("train", train_rows),
            ("heldout", dev),
            ("reference", [{"audio": ref}] if ref else []),
        ):
            with (recordings / f"{split}.jsonl").open("w", encoding="utf-8") as stream:
                for item in items:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        options = cfg.model_dump(
            exclude={"interpreter", "local_model", "validation_data", "reference_audio"}
        )
        _worker(
            dict(
                phase="train", work=str(work), source=source, recordings=str(recordings), **options
            ),
            tmp,
            cfg.interpreter,
        )
        report = json.loads((work / "training.json").read_text())
        history = report["steps"]
        elapsed = report["training_wall_seconds"]
        metrics = {
            "loss": history[-1]["loss"],
            "steps": len(history),
            "steps_per_second": len(history) / elapsed,
            "trainable": report["trainable"],
            "peak_allocated_bytes": report["peak_allocated_bytes"],
            "adapter_delta_l2": report["adapter_delta_l2"],
        }
        for name in ("lora_config.json", "lora_weights.safetensors"):
            if not (work / "adapter" / name).is_file():
                raise PorosConfigError(f"VoxCPM2 did not export {name}")
        (work / "receipt.json").write_text(
            json.dumps(
                {
                    "model_id": "voxcpm2",
                    "source": source,
                    "config": options,
                    "rows": len(train_rows),
                    "validation_rows": len(dev),
                    # VoxCPM2's own trainer scores no held-out loss: the rows stay with the run
                    "held_out": "not scored: the VoxCPM2 trainer reports no held-out loss; "
                                "render them with poros media sample" if dev else None,
                    "training_log": "training.json",
                    "adapter": "adapter",
                    **metrics,
                },
                indent=2,
            )
            + "\n"
        )
        shutil.rmtree(work / "base-runtime")
        shutil.rmtree(work / "features")
        from poros.media import _mark_run

        _mark_run(work, family)
        work.rename(output)
    return metrics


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
    reference_audio=None,
    direction=None,
    local_model=None,
    interpreter=None,
    **conditioning,
) -> str:
    unsupported = [name for name, value in conditioning.items() if value is not None]
    if unsupported:
        raise PorosConfigError(f"Unsupported VoxCPM2 sample conditioning: {', '.join(unsupported)}")
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or (direction is not None and not isinstance(direction, str))
    ):
        raise PorosConfigError("VoxCPM2 needs a non-empty script and an optional text direction")
    if Path(output).suffix.lower() != ".wav":
        raise PorosConfigError("Choose a .wav output for VoxCPM2 speech")
    if device not in (None, "cpu", "cuda") or steps < 1 or not 0 <= seed < 2**32:
        raise PorosConfigError("Choose cpu or cuda, positive steps and a 32-bit unsigned seed")
    run = Path(run).expanduser().resolve()
    try:
        receipt = json.loads((run / "receipt.json").read_text())
        if receipt["model_id"] != "voxcpm2":
            raise ValueError("expected a VoxCPM2 run")
        source = receipt["source"]
        original = source["base"]
        if source["model"] != MODEL or (
            original is None and not re.fullmatch(r"[a-f0-9]{40}", source["revision"])
        ):
            raise ValueError("invalid VoxCPM2 checkpoint identity")
        options = receipt["config"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PorosConfigError(f"Invalid VoxCPM2 receipt in {run}: {exc}") from exc
    checkpoint = local_model or os.environ.get("POROS_VOXCPM_MODEL") or original
    if checkpoint:
        source = _source(checkpoint)
    ref = _reference(reference_audio)
    output = Path(output).expanduser().absolute()
    with _destination(output) as tmp:
        _worker(
            dict(
                phase="sample",
                work=str(tmp),
                source=source,
                adapter=str(run / "adapter"),
                prompt=prompt.strip(),
                direction=(direction or "").strip(),
                base=base,
                steps=steps,
                seed=seed,
                device=device,
                threads=options["threads"],
                max_length=options["max_length"],
                reference_audio=ref,
            ),
            tmp,
            interpreter,
        )
        (tmp / "sample.wav").rename(output)
    return "voice"
