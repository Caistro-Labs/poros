"""Self-hosted jobs preserve completed stages and reject bad inputs before downloads."""

import json
import sys

import pytest

from tests.diffusion.tiny_models import script


def test_concurrent_writers_and_retries_preserve_stage_output(tmp_path, monkeypatch):
    stage_directory = script(monkeypatch, "media_visual_output").stage_directory

    target = tmp_path / "run" / "streamed"
    with pytest.raises(RuntimeError, match="failed optimizer"):
        with stage_directory(target) as work:
            (work / "adapter").write_bytes(b"partial")
            assert not target.exists()
            with pytest.raises(FileExistsError, match="Another process"):
                with stage_directory(target):
                    pytest.fail("Two writers acquired the same stage")
            raise RuntimeError("failed optimizer")
    assert not target.exists()
    with stage_directory(target) as work:
        (work / "adapter").write_bytes(b"trained")
    with pytest.raises(FileExistsError, match="already exists"):
        with stage_directory(target):
            pytest.fail("An earlier export would have been overwritten")
    assert (target / "adapter").read_bytes() == b"trained"
    with stage_directory(target.with_name("resident")) as work:
        (work / "adapter").write_bytes(b"another arm")


@pytest.mark.parametrize("case", ["missing-options", "bad-manifest", "output-in-use", "nan"])
def test_invalid_song_inputs_fail_before_model_download(tmp_path, monkeypatch, case):
    ace = script(monkeypatch, "media_acoustic_qualification_base")

    monkeypatch.setattr(ace, "stage", lambda *_: pytest.fail("Downloaded before validation"))
    assets = tmp_path / "assets"
    args = ["ace", "--assets", str(assets)]
    if case != "missing-options":
        manifest = tmp_path / "manifest.json"
        manifest.write_text("[]")
        output = tmp_path / "output"
        args += ["--manifest", str(manifest), "--output", str(output)]
        if case == "output-in-use":
            output.mkdir()
            (output / "adapter").write_bytes(b"trained")
        if case == "nan":
            args += ["--max-seconds", "NaN"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        ace.main()
    assert exc.value.code == 2
    assert not assets.exists()


def test_song_manifest_validated_once_and_forwarded_to_training(tmp_path, monkeypatch):
    ace = script(monkeypatch, "media_acoustic_qualification_base")

    manifest = tmp_path / "songs.json"
    rows = []
    for split in ("train", "valid"):
        path = tmp_path / (split + ".wav")
        path.write_bytes(split.encode())
        rows.append(dict(audio_path=path.name, split=split, caption="Drums", is_instrumental=True))
    manifest.write_text(json.dumps(rows))
    assets = tmp_path / "assets"
    monkeypatch.setattr(sys, "argv", [
        "ace", "--assets", str(assets), "--manifest", str(manifest),
        "--output", str(tmp_path / "run"),
    ])
    monkeypatch.setattr(ace, "stage", lambda root: (root, root))
    validated = []
    monkeypatch.setattr(ace, "qualify", lambda args, root, *, rows: validated.extend(rows))
    ace.main()
    assert [row["split"] for row in validated] == ["train", "valid"]
    assert all(len(row["audio_sha256"]) == 64 for row in validated)


def test_staging_collision_keeps_unowned_directory(tmp_path):
    from poros.diffusion.output import stage_directory

    target = tmp_path / "output"
    with pytest.raises(RuntimeError, match="scratch address"):
        with stage_directory(target) as stage:
            private = stage.parent
            raise RuntimeError("scratch address")
    private.mkdir()
    (private / "data").write_bytes(b"user data")
    with stage_directory(target) as stage:
        assert stage.parent != private
        (stage / "adapter").write_bytes(b"trained")
    assert (private / "data").read_bytes() == b"user data"
    assert (target / "adapter").read_bytes() == b"trained"


def test_published_stage_leaves_no_lock_file(tmp_path):
    from poros.diffusion.output import stage_directory

    with stage_directory(tmp_path / "run") as stage:
        (stage / "adapter").write_bytes(b"trained")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run"]
