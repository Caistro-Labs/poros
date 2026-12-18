"""One repair attempt preserves its source and scores both sides against one rule."""

import json
import shutil
from pathlib import Path

import pytest

from poros import media
from poros.core.errors import PorosConfigError
from poros.diffusion import repair as backend


def test_failed_label_can_be_retried_once_with_relative_recipe(tmp_path, monkeypatch):
    original = tmp_path / "before.png"
    original.write_bytes(b"old")
    folder = tmp_path / "specs"
    folder.mkdir()
    rule = folder / "labels.json"
    rule.write_text('{"kind":"labels","targets":["ORIGINAL"]}')
    retry = folder / "retry.json"
    retry.write_text('{"run":"adapter","prompt":"Front label","seed":19,"steps":6}')
    new = tmp_path / "after.png"
    calls = []

    def check(path, _):
        accepted = path.read_bytes() == b"new"
        return accepted, {"missing": [] if accepted else ["ORIGINAL"]}

    def render(**args):
        calls.append(args)
        args["output"].write_bytes(b"new")

    monkeypatch.setattr(backend, "_labels", check)
    monkeypatch.setattr(media, "sample", render)
    result = media.repair(original, criteria=rule, retry=retry, output=new)
    assert result["status"] == "accepted"
    assert not result["before"]["passed"] and result["after"]["passed"]
    assert result["before"]["sha256"] != result["after"]["sha256"]
    assert result["retry"]["run"] == str(folder / "adapter")
    assert len(calls) == 1 and calls[0]["seed"] == 19 and calls[0]["steps"] == 6
    assert original.read_bytes() == b"old" and new.read_bytes() == b"new"
    other = tmp_path / "already-passed.png"
    result = media.repair(new, criteria=rule, retry=retry, output=other)
    assert result["after"] is None and not other.exists() and len(calls) == 1
    with pytest.raises(PorosConfigError, match="new .png"):
        media.repair(original, criteria=rule, retry=retry, output=new)


def test_failed_retry_and_concurrent_writer(tmp_path, monkeypatch):
    original = tmp_path / "old.png"
    original.write_bytes(b"source")
    output = tmp_path / "retry.png"
    criteria = {"kind": "labels", "targets": ["SKU"]}
    recipe = {"run": str(tmp_path / "adapter"), "prompt": "new"}
    monkeypatch.setattr(backend, "_labels", lambda *_: (False, {"missing": ["SKU"]}))
    monkeypatch.setattr(media, "sample", lambda **k: k["output"].write_bytes(b"candidate"))
    result = media.repair(original, criteria=criteria, retry=recipe, output=output)
    assert result["status"] == "needs_retry" and result["after"]["measurements"]["missing"] == [
        "SKU"
    ]
    concurrent = tmp_path / "raced.png"

    def race(**args):
        concurrent.write_bytes(b"other writer")
        args["output"].write_bytes(b"candidate")

    monkeypatch.setattr(media, "sample", race)
    with pytest.raises(PorosConfigError, match="already exists"):
        media.repair(original, criteria=criteria, retry=recipe, output=concurrent)
    assert concurrent.read_bytes() == b"other writer"


def test_invalid_rules_refused_before_render(tmp_path, monkeypatch):
    clip = tmp_path / "voice.wav"
    clip.touch()
    reference = tmp_path / "ref.wav"
    reference.touch()
    monkeypatch.setattr(media, "sample", lambda **_: pytest.fail("unexpected render"))
    rule = {
        "kind": "speech",
        "reference": reference,
        "transcript": "Good morning.",
        "max_wer": 0,
        "min_speaker_cosine": 0.9,
    }
    with pytest.raises(PorosConfigError, match="evaluation transcript"):
        media.repair(
            clip, criteria=rule, retry={"run": ".", "prompt": "Hi"}, output=tmp_path / "out.wav"
        )
    with pytest.raises(PorosConfigError, match="independent"):
        media.repair(clip, criteria={**rule, "reference": clip})
    with pytest.raises(PorosConfigError, match="Invalid media repair"):
        media.repair(clip, criteria={**rule, "max_wer": float("nan")})
    with pytest.raises(PorosConfigError, match="both"):
        media.repair(clip, criteria=rule, output=tmp_path / "out.wav")


def test_ocr_detects_words_and_rejects_an_embedded_substring(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw, ImageFont

    if not shutil.which("tesseract"):
        pytest.skip("Tesseract OCR is unavailable")
    # A scalable bundled Pillow font keeps this fixture independent of system font paths.
    try:
        font = ImageFont.load_default(size=60)
    except TypeError:
        pytest.skip("This Pillow release lacks a scalable default font")
    path = tmp_path / "label.png"
    image = Image.new("RGB", (600, 130), "white")
    ImageDraw.Draw(image).text((25, 22), "ORIGINAL", fill="black", font=font)
    image.save(path)
    result = media.repair(path, criteria={"kind": "labels", "targets": ["Original", "RIG"]})
    assert result["before"]["measurements"]["missing"] == ["RIG"]
    assert Path(result["before"]["file"]) == path and result["after"] is None
    assert json.loads(json.dumps(result))["status"] == "needs_retry"


def test_agent_schema_exposes_rules_and_retry_options():
    from poros.cli.schemas import result_schema

    schema = result_schema("media-repair")
    criteria = schema["properties"]["criteria"]["discriminator"]["mapping"]
    assert set(criteria) == {"labels", "speech", "camera_motion"}
    assert set(schema["$defs"]["Retry"]["required"]) == {"run", "prompt"}
