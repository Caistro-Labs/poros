import json

import pytest

from poros.core.errors import PorosDataError
from poros.diffusion.data import read_manifest, read_splits


def test_manifest_paths_are_relative_to_the_manifest(tmp_path):
    f = tmp_path / "local clip.wav"
    f.touch()
    manifest = tmp_path / "set.jsonl"
    manifest.write_text(json.dumps({"audio": f.name, "caption": "a chime"}) + "\n")
    assert read_manifest(manifest, "audio") == [(f, "a chime")]
    with pytest.raises(PorosDataError, match="set.jsonl:1"):
        read_manifest(manifest, "image")


def test_silent_stereo_clip_survives_padding_and_resampling(tmp_path):
    sf = pytest.importorskip("soundfile")
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from poros.diffusion.data import audio_tensor

    f = tmp_path / "silence.wav"
    sf.write(f, torch.zeros(800, 2).numpy(), 8000)
    mel = audio_tensor(f, 32)
    assert mel.shape == (1, 1, 32, 64)
    assert torch.isfinite(mel).all()
    assert torch.allclose(mel, torch.full_like(mel, -11.512925))


@pytest.mark.parametrize(("kind", "asset_key", "text_key"), [
    ("image", "image", "caption"), ("video", "video", "caption"), ("audio", "audio", "caption"),
    ("music", "audio", "caption"), ("voice", "audio", "text"),
])
def test_copied_validation_media_rejected_before_model_load(tmp_path, kind, asset_key, text_key):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from poros.diffusion import run
    from poros.diffusion.recipe import Recipe

    manifests = []
    for name in ("train", "held"):
        asset = tmp_path / name
        asset.write_bytes(b"identical recording at a different path")
        manifest = tmp_path / f"{name}.jsonl"
        manifest.write_text(json.dumps({asset_key: name, text_key: f"{name} caption"}))
        manifests.append(manifest)
    recipe = Recipe(media=kind, data=manifests[0], validation_data=manifests[1],
                    output=tmp_path / "run", device="cpu")
    with pytest.raises(PorosDataError, match="training media by content"):
        run.train(recipe)
    assert not recipe.output.exists()


def test_validation_hashing_is_optional_and_uses_file_content(tmp_path, monkeypatch):
    from poros.diffusion import data

    training = tmp_path / "training.jsonl"
    validation = tmp_path / "validation.jsonl"
    for path, name, content in [(training, "train.wav", b"ab"), (validation, "held.wav", b"cd")]:
        (tmp_path / name).write_bytes(content)
        path.write_text(json.dumps({"audio": name, "text": "same transcript"}))
    rows, held = read_splits(training, validation, "voice")
    assert len(rows) == len(held) == 1
    monkeypatch.setattr(data, "fingerprint_rows", lambda *a: pytest.fail("unexpected file hashing"))
    assert read_splits(training, None, "voice") == (rows, [])


def test_out_of_memory_while_encoding_is_not_a_data_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from poros.diffusion import run
    from poros.diffusion.recipe import Recipe

    def full(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(run, "image_tensor", full)
    pipe = SimpleNamespace(vae=torch.nn.Identity(), text_encoder=torch.nn.Identity())
    recipe = Recipe(media="image", data=tmp_path / "rows.jsonl", output=tmp_path / "run")
    with pytest.raises(torch.OutOfMemoryError):
        run._encode(pipe, recipe, [(tmp_path / "a.png", "a cube")], tmp_path, torch.device("cpu"))
