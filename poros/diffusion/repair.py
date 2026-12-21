"""Evaluate one generated sample and, on a miss, test one new render against the same rule."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from poros.core.errors import PorosConfigError
from poros.diffusion.publish import publish
from poros.diffusion.qualification import script_path


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


class Labels(_Spec):
    kind: Literal["labels"]
    targets: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)


class Speech(_Spec):
    kind: Literal["speech"]
    transcript: str = Field(min_length=1)
    reference: Path
    max_wer: float = Field(ge=0)
    min_speaker_cosine: float = Field(ge=-1, le=1)
    local_asr: Path | None = None
    local_speaker: Path | None = None


class Motion(_Spec):
    kind: Literal["camera_motion"]
    reference: Path
    min_trajectory_cosine: float = Field(ge=-1, le=1)
    max_relative_rmse: float = Field(ge=0)


Criterion = Annotated[Labels | Speech | Motion, Field(discriminator="kind")]


class Retry(_Spec):
    run: Path
    prompt: str = Field(min_length=1)
    seed: int = Field(42, ge=0, lt=2**32)
    steps: int = Field(25, gt=0)
    device: Literal["cpu", "cuda"] | None = None
    base: bool = False
    first_frame: Path | None = None
    reference_audio: Path | None = None
    reference_text: str | None = None
    direction: str | None = None


def _read(value, adapter):
    directory = Path.cwd()
    try:
        if isinstance(value, (str, Path)):
            source = Path(value).expanduser().resolve()
            directory = source.parent
            value = json.loads(source.read_bytes())
        spec = adapter.validate_python(value)
    except (OSError, ValueError) as exc:
        raise PorosConfigError(f"Invalid media repair specification: {exc}") from exc
    for field in type(spec).model_fields:
        path = getattr(spec, field)
        if isinstance(path, Path):
            setattr(spec, field, (directory / path.expanduser()).resolve())
    return spec


def _words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _labels(path, rule):
    from PIL import Image, ImageOps

    targets = {target: _words(target) for target in rule.targets}
    if not all(targets.values()):
        raise PorosConfigError("Every OCR target needs at least one letter or digit")
    transcripts = []
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        scale = min(800, max(600, max(image.size))) / max(image.size)
        image = image.resize(
            tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.LANCZOS
        )
        for angle in (0, 90, 180, 270):
            buf = io.BytesIO()
            image.rotate(angle, expand=True).save(buf, "PNG")
            out = subprocess.run(
                ["tesseract", "stdin", "stdout", "--psm", "11"],
                input=buf.getvalue(),
                capture_output=True,
                check=True,
                timeout=30,
            )
            transcripts.append(out.stdout.decode(errors="replace").strip())
    # Permit OCR to collapse punctuation or spaces, but never match inside a larger word.
    spans = set()
    longest = max(len("".join(w)) for w in targets.values())
    for text in transcripts:
        words = _words(text)
        for start in range(len(words)):
            span = ""
            for index in range(start, len(words)):
                word = words[index]
                span += word
                if len(span) > longest:
                    break
                spans.add(span)
    missing = [target for target, words in targets.items() if "".join(words) not in spans]
    return not missing, {
        "missing": missing,
        "ocr_by_rotation": dict(zip((0, 90, 180, 270), transcripts)),
    }


def _worker(script, *arguments):
    python = os.environ.get("POROS_MEDIA_EVAL_PYTHON") or sys.executable
    return subprocess.run(
        [python, str(script_path(script)), *map(str, arguments)],
        capture_output=True,
        text=True,
        check=True,
    )


def _speech(path, rule):
    with TemporaryDirectory() as tmp:
        manifest, result = Path(tmp) / "samples.jsonl", Path(tmp) / "scores.json"
        manifest.write_text(
            json.dumps({"arm": "candidate", "text": rule.transcript, "file": str(path)}) + "\n"
        )
        options = []
        for flag, folder in (
            ("--local-asr", rule.local_asr),
            ("--local-speaker", rule.local_speaker),
        ):
            if folder is not None:
                options.extend([flag, folder])
        _worker("media/score_speech.py", manifest, rule.reference, result, *options)
        report = json.loads(result.read_text())
    score = report["summary"]["candidate"]
    return (
        score["corpus_wer"] <= rule.max_wer
        and score["speaker_cosine_mean"] >= rule.min_speaker_cosine,
        {**score, "transcription": report["rows"][0]["transcription"]},
    )


def _evaluate(path, rule):
    try:
        if isinstance(rule, Labels):
            passed, details = _labels(path, rule)
        elif isinstance(rule, Speech):
            passed, details = _speech(path, rule)
        else:
            worker = _worker("media/ycb_sku/motion.py", rule.reference, path)
            details = json.loads(worker.stdout)["result"]
            if details["status"] == "insufficient_reference_motion":
                raise PorosConfigError("Choose a reference clip with measurable camera motion")
            passed = (
                details["status"] == "measured"
                and details["trajectory_cosine"] >= rule.min_trajectory_cosine
                and details["relative_trajectory_rmse"] <= rule.max_relative_rmse
            )
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
    except subprocess.CalledProcessError as exc:
        reason = (
            exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else exc.stderr
        )
        raise PorosConfigError(
            f"{rule.kind} evaluator failed: {(reason or str(exc))[-1400:]}"
        ) from exc
    except (ImportError, FileNotFoundError) as exc:
        from poros.media import MediaDependencyError

        raise MediaDependencyError(f"{rule.kind} evaluation needs its local tools: {exc}") from exc
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise PorosConfigError(f"Could not evaluate {path}: {exc}") from exc
    return {"file": str(path), "sha256": digest, "passed": passed, "measurements": details}


def repair(sample, *, criteria, retry=None, output=None):
    from poros import media

    rule = _read(criteria, TypeAdapter(Criterion))
    path = Path(sample).expanduser().resolve()
    if not path.is_file():
        raise PorosConfigError(f"Missing input sample: {path}")
    if (retry is None) != (output is None):
        raise PorosConfigError("Supply both a retry recipe and a new output path")
    recipe = _read(retry, TypeAdapter(Retry)) if retry is not None else None
    for name in ("reference", "local_asr", "local_speaker"):
        item = getattr(rule, name, None)
        if item is not None and not (item.is_file() if name == "reference" else item.is_dir()):
            raise PorosConfigError(f"Invalid {name} for {rule.kind}: {item}")
    if isinstance(rule, Speech) and not _words(rule.transcript):
        raise PorosConfigError("The speech transcript must contain words")
    if getattr(rule, "reference", None) is not None and path.samefile(rule.reference):
        raise PorosConfigError("Use an independent reference for evaluation")
    if recipe is not None:
        output = Path(output).expanduser().absolute()
        suffix = {"labels": ".png", "speech": ".wav", "camera_motion": ".mp4"}[rule.kind]
        if output.suffix.lower() != suffix or os.path.lexists(output):
            raise PorosConfigError(f"Choose a new {suffix} output path")
        if isinstance(rule, Speech) and recipe.prompt != rule.transcript:
            raise PorosConfigError("Use the evaluation transcript as the speech retry prompt")
    before = _evaluate(path, rule)
    attempt = None
    if recipe is not None and not before["passed"]:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            rendered = Path(tmp) / output.name
            media.sample(output=rendered, **recipe.model_dump(exclude_none=True))
            attempt = _evaluate(rendered, rule)
            try:
                publish(rendered, output)
            except FileExistsError as exc:
                raise PorosConfigError(f"Retry output already exists: {output}") from exc
            attempt["file"] = str(output)
    accepted = (attempt or before)["passed"]
    guidance = {
        "labels": (
            "Inspect missing text and OCR. Try a larger front-facing label in the prompt "
            "or train a new adapter on legible label views."
        ),
        "speech": (
            "Compare the transcript and speaker score. Check the enrollment take and "
            "transcript before changing the voice recipe."
        ),
        "camera_motion": (
            "Inspect the reference and generated camera paths. Revise the motion prompt "
            "or train on clips with the requested movement."
        ),
    }
    return {
        "schema": "poros.media-repair.v1",
        "status": "accepted" if accepted else "needs_retry",
        "criteria": rule.model_dump(mode="json", exclude_none=True),
        "before": before,
        "after": attempt,
        "retry": recipe.model_dump(mode="json", exclude_none=True) if attempt else None,
        "next": [] if accepted else [guidance[rule.kind]],
    }
