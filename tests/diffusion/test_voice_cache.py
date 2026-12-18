from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest


def test_recipe_resolves_optional_voice_cache(tmp_path):
    from poros.core.errors import PorosConfigError
    from poros.diffusion.recipe import Recipe

    recipe = tmp_path / "train.yaml"
    basic = "media: voice\ndata: train.jsonl\noutput: run\n"
    recipe.write_text(basic)
    assert Recipe.read(recipe).voice_feature_cache is None
    recipe.write_text(basic + "voice_feature_cache: features\n")
    assert Recipe.read(recipe).voice_feature_cache == tmp_path / "features"
    recipe.write_text(recipe.read_text().replace("media: voice", "media: image"))
    with pytest.raises(PorosConfigError, match="requires a voice recipe"):
        Recipe.read(recipe)
    recipe.write_text(basic + "voice_feature_cache: run/mels\n")  # published with the run
    with pytest.raises(PorosConfigError, match="outside the run output"):
        Recipe.read(recipe)


@pytest.fixture
def frontend():
    pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    pytest.importorskip("soundfile")
    pytest.importorskip("safetensors")
    pytest.importorskip("x_transformers")
    from poros.diffusion.f5.modules import MelSpec

    return SimpleNamespace(mel_spec=MelSpec())


def write_tone(path, hz):
    import numpy as np
    import soundfile as sf

    samples = np.arange(8000) / 16000
    wave = np.stack([np.sin(2 * np.pi * hz * samples), np.cos(2 * np.pi * hz * samples)], axis=1)
    sf.write(path, 0.02 * wave, 16000)


def test_partial_overlap_reuses_only_matching_audio_and_preserves_rng(tmp_path, frontend):
    import random
    import shutil

    import torch
    from safetensors.torch import load_file

    from poros.diffusion.voice_features import prepare_mels

    a, b, alias, c = [tmp_path / f"{key}.wav" for key in ("a", "b", "alias", "c")]
    write_tone(a, 220)
    write_tone(b, 330)
    write_tone(c, 440)
    shutil.copyfile(b, alias)
    cache = tmp_path / "cache"
    random_before, torch_before = random.getstate(), torch.get_rng_state()
    native, hits = prepare_mels(frontend, [a, b, c], tmp_path)
    assert hits == 0
    cold, hits = prepare_mels(frontend, [a, b], tmp_path, cache)
    assert hits == 0
    warm, hits = prepare_mels(frontend, [alias, c, a], tmp_path, cache)
    assert hits == 2
    assert warm[0] == cold[1] and warm[2] == cold[0]
    for index, path in zip([1, 2, 0], warm, strict=True):
        assert torch.equal(load_file(native[index])["mel"], load_file(path)["mel"])
    assert random_before == random.getstate()
    assert torch.equal(torch_before, torch.get_rng_state())


def test_source_and_frontend_changes_invalidate_cache(tmp_path, frontend, monkeypatch):
    from poros.diffusion import voice_features

    source = tmp_path / "recording.wav"
    cache = tmp_path / "cache"
    write_tone(source, 240)
    original, hits = voice_features.prepare_mels(frontend, [source], tmp_path, cache)
    assert hits == 0
    write_tone(source, 250)
    changed, hits = voice_features.prepare_mels(frontend, [source], tmp_path, cache)
    assert hits == 0 and changed != original
    monkeypatch.setattr(voice_features, "_FRONTEND", "changed-implementation")
    revised, hits = voice_features.prepare_mels(frontend, [source], tmp_path, cache)
    assert hits == 0 and revised != changed
    frontend.mel_spec.win_length = 512
    revised_again, hits = voice_features.prepare_mels(frontend, [source], tmp_path, cache)
    assert hits == 0 and revised_again != revised


@pytest.mark.parametrize("damage", ["truncate", "payload"])
def test_damaged_cached_entry_is_recomputed(tmp_path, frontend, damage):
    import torch
    from safetensors.torch import load_file

    from poros.diffusion.voice_features import prepare_mels

    source = tmp_path / "clip.wav"
    cache = tmp_path / "cache"
    write_tone(source, 310)
    paths, _ = prepare_mels(frontend, [source], tmp_path, cache)
    target = paths[0]
    expected = load_file(target)["mel"].clone()
    if damage == "truncate":
        target.write_bytes(b"bad")
    else:
        with target.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)[0]
            stream.seek(-1, 2)
            stream.write(bytes([byte ^ 1]))
    paths, hits = prepare_mels(frontend, [source], tmp_path, cache)
    assert hits == 0 and paths == [target]
    assert torch.equal(load_file(target)["mel"], expected)
    assert prepare_mels(frontend, [source], tmp_path, cache)[1] == 1


def test_concurrent_preparation_publishes_one_entry(tmp_path, frontend):
    from poros.diffusion.voice_features import prepare_mels

    source = tmp_path / "shared.wav"
    write_tone(source, 290)
    workers = 4
    barrier = Barrier(workers)

    def prepare(_):
        barrier.wait(timeout=30)
        return prepare_mels(frontend, [source], tmp_path, tmp_path / "cache")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(prepare, range(workers)))
    assert len({paths[0] for paths, _ in results}) == 1
    assert sum(hits for _, hits in results) == workers - 1
