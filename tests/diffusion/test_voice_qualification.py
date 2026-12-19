import json
from types import SimpleNamespace

import pytest

from tests.diffusion.tiny_models import SCRIPTS, script

VOICE = SCRIPTS / "media_voice_qualification"


def test_ming_cache_replays_posterior_without_freezing_the_random_draw(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("numpy")
    pytest.importorskip("safetensors")
    install_cache = script(monkeypatch, "ming", VOICE).install_cache

    class Encoder:
        def forward(self, waveform):
            return torch.stack([waveform, waveform * 2], dim=-1), waveform.unsqueeze(1)

    encoder = Encoder()
    network = SimpleNamespace(audio=SimpleNamespace(encoder=encoder))
    wave = torch.arange(8, dtype=torch.float32)[None]
    expected, original = encoder.forward(wave)
    results = install_cache(network, tmp_path / "moments")
    for _ in range(2):
        moments, recording = encoder.forward(wave)
        assert torch.equal(expected, moments)
        assert torch.equal(original, recording)
    assert results == {"hits": 1, "misses": 1}
    generator = torch.Generator().manual_seed(41)
    first = moments + torch.randn(moments.shape, generator=generator)
    second = moments + torch.randn(moments.shape, generator=generator)
    assert not torch.equal(first, second)
    encoder.forward(wave + 1)
    assert results == {"hits": 1, "misses": 2}


def test_fixture_holds_out_both_recordings_and_book_prefixes(monkeypatch):
    CLIPS = script(monkeypatch, "stage", VOICE).CLIPS

    groups = [{name.split("-")[0] for name in CLIPS[split]} for split in CLIPS]
    assert sum(map(len, groups)) == len(set.union(*groups))


def test_custom_corpus_checks_content_even_when_copies_have_different_names(tmp_path, monkeypatch):
    stage_manifests = script(monkeypatch, "stage", VOICE).stage_manifests

    corpus, output = tmp_path / "corpus", tmp_path / "out"
    corpus.mkdir()
    output.mkdir()
    for split in ("train", "heldout", "reference"):
        (corpus / f"{split}.wav").write_bytes(split.encode())
        (corpus / f"{split}.jsonl").write_text(
            json.dumps({"audio": f"{split}.wav", "text": f"Line from {split}."}) + "\n"
        )
    stage_manifests(output, corpus)
    assert json.loads((output / "recordings/train.jsonl").read_text())["audio"] == str(
        corpus / "train.wav"
    )
    (corpus / "heldout.wav").write_bytes((corpus / "train.wav").read_bytes())
    with pytest.raises(ValueError, match="across splits"):
        stage_manifests(output, corpus)


def test_speech_scorer_requires_paired_prompts_before_loading_models(tmp_path, monkeypatch):
    matched_recordings = script(monkeypatch, "score", VOICE).matched_recordings

    recordings, run = tmp_path / "recordings", tmp_path / "run"
    recordings.mkdir()
    run.mkdir()
    for name in ("reference", "heldout"):
        (recordings / f"{name}.wav").touch()
        (recordings / f"{name}.jsonl").write_text(
            json.dumps({"audio": f"{name}.wav", "id": name, "text": "Read aloud."})
        )
    for arm in ("base", "adapted"):
        (run / f"{arm}.wav").touch()
        (run / f"{arm}-samples.json").write_text(
            json.dumps([{"wav": f"{arm}.wav", "id": "heldout", "text": "Read aloud."}])
        )

    reference, items, pairs = matched_recordings(recordings, run)
    assert reference == recordings / "reference.wav"
    assert [r["arm"] for r in items] == ["human", "base", "adapted"]
    assert pairs[0]["adapted"] == str(run / "adapted.wav")

    receipt = run / "adapted-samples.json"
    receipt.write_text(json.dumps([{"wav": "adapted.wav", "id": "heldout", "text": "Other."}]))
    with pytest.raises(ValueError, match="transcript differs"):
        matched_recordings(recordings, run)
    receipt.write_text("[]")
    with pytest.raises(ValueError, match="render IDs differ"):
        matched_recordings(recordings, run)


def test_directed_readings_are_paired_by_seed_text_and_waveform(tmp_path, monkeypatch):
    import wave

    compare = script(monkeypatch, "direction", VOICE).compare

    rows = []
    for speed, frames in (("slow", 2000), ("fast", 1000)):
        path = tmp_path / f"{speed}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 1000, 0, "NONE", ""))
            wav.writeframes(bytes(frames * 2))
        rows.append({"id": f"line-{speed}", "wav": path.name, "text": "Same words.", "seed": 42,
                     "instruction": f"Read {speed}."})
    for arm in ("base", "adapted"):
        (tmp_path / f"{arm}-samples.json").write_text(json.dumps(rows))
    scores = compare(tmp_path)
    assert scores["base"]["lines"]["line"]["slow_minus_fast_seconds"] == 1
    assert scores["adapted"]["correct"] == scores["adapted"]["total"] == 1
    rows[1]["seed"] = 43
    (tmp_path / "adapted-samples.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="seed differs"):
        compare(tmp_path)
