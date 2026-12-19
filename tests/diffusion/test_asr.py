"""Speech recognition LoRA on the Hub's reduced Whisper and wav2vec 2.0: train with a held-out
word error rate, reload to transcribe, score a manifest, refuse sampling."""

import json

import pytest

pytest.importorskip("peft")
pytest.importorskip("torchaudio")
sf = pytest.importorskip("soundfile")

from poros import media  # noqa: E402
from poros.core.errors import PorosConfigError, PorosDataError  # noqa: E402
from poros.diffusion.asr import wer  # noqa: E402

# The reduced random Whisper has no generation config; whisper-tiny.en is the smallest real one.
TINY = {"whisper": "openai/whisper-tiny.en",
        "wav2vec2": "hf-internal-testing/tiny-random-Wav2Vec2ForCTC"}


def test_word_error_rate_counts_edits_over_reference_words():
    assert wer(["the cat sat"], ["The cat, sat."]) == 0
    assert wer(["the cat sat", "a dog"], ["the hat", "a dog ran"]) == 3 / 5
    assert wer(["दिन"], ["दीन"]) == 1  # a vowel sign is part of the word
    assert wer(["Smith's “home”—again"], ["smith's home again"]) == 0


def _cached(repo, **kwargs):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, ignore_patterns=["*.h5", "*.msgpack"], **kwargs)
    except Exception as exc:  # offline without the cached copy
        pytest.skip(f"{repo} is not cached: {exc}")


def _tone(path, seconds, hz=220):
    import numpy as np

    samples = np.arange(int(seconds * 16000)) / 16000
    sf.write(path, (0.2 * np.sin(2 * np.pi * hz * samples)).astype("float32"), 16000)


def test_ctc_targets_hold_only_vocabulary_characters():
    from types import SimpleNamespace

    from transformers import AutoProcessor

    from poros.diffusion.asr import _labels

    proc = AutoProcessor.from_pretrained(_cached("facebook/wav2vec2-base-960h",
                                                 allow_patterns=["*.json", "*.txt"]))
    model = SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=None), device="cpu")
    labels = _labels(proc, "ctc", ["Leave the light on.", "Room 101, Dr. Smith's"], model)
    ids = [i for i in labels.flatten().tolist() if i >= 0]
    assert proc.tokenizer.unk_token_id not in ids
    assert proc.batch_decode(labels.clamp(min=0)[:1])[0].startswith("LEAVE THE LIGHT ON")
    hyphen = _labels(proc, "ctc", ["Twenty-one"], model)  # two words, as WER counts them
    assert proc.batch_decode(hyphen)[0] == "TWENTY ONE"
    with pytest.raises(PorosDataError, match="as words"):
        _labels(proc, "ctc", ["Leave it on.", "101"], model)


def test_pytorch_only_checkpoint_downloads_its_weights(tmp_path, monkeypatch):
    import huggingface_hub
    import torch

    from poros.diffusion.asr import _load, _Settings

    root, calls = _cached(TINY["wav2vec2"]), []
    without = tmp_path / "abc123"  # what the Hub gives with *.bin skipped: no weights
    without.mkdir()

    def download(repo, revision=None, ignore_patterns=(), local_files_only=False):
        calls.append(revision)
        return str(without) if "*.bin" in ignore_patterns else root

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    _, model, _ = _load("wav2vec2", _Settings(checkpoint=TINY["wav2vec2"]), torch.device("cpu"))
    assert calls == [None, "abc123"] and model.lm_head.weight.numel() > 0


def test_whisper_refuses_long_training_audio_and_transcribes_it_whole(tmp_path):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from poros.diffusion.asr import _decode, _features

    _tone(tmp_path / "long.wav", 31)
    (tmp_path / "train.jsonl").write_text(json.dumps({"audio": "long.wav", "text": "a tone"}))
    with pytest.raises(PorosDataError, match="30 s or less"):
        media.train("whisper", data=tmp_path / "train.jsonl", output=tmp_path / "run",
                    device="cpu")
    assert not (tmp_path / "run").exists()
    root = _cached(TINY["whisper"])
    proc = AutoProcessor.from_pretrained(root)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(root, torch_dtype=torch.float32)
    feats = _features(proc, "seq2seq", [tmp_path / "long.wav"], model)
    assert feats["input_features"].shape[-1] > 3000 and "attention_mask" in feats
    assert isinstance(_decode(proc, "seq2seq", model, feats, None)[0], str)


def test_whisper_language_must_suit_the_checkpoint(tmp_path):
    _tone(tmp_path / "0.wav", 0.5)
    (tmp_path / "train.jsonl").write_text(json.dumps({"audio": "0.wav", "text": "a tone"}))
    with pytest.raises(PorosConfigError, match="English only"):
        media.train("whisper", data=tmp_path / "train.jsonl", output=tmp_path / "run",
                    local_model=_cached(TINY["whisper"]), device="cpu", language="sw")


def test_wav2vec2_masks_repeat_with_the_seed(tmp_path):
    import numpy as np

    root = _cached(TINY["wav2vec2"])
    for i in range(2):
        _tone(tmp_path / f"{i}.wav", 0.5, 220 + 110 * i)
    (tmp_path / "train.jsonl").write_text("".join(
        json.dumps({"audio": f"{i}.wav", "text": f"tone {i}"}) + "\n" for i in range(2)))
    weights = []
    for name in ("a", "b"):
        np.random.seed(len(weights))  # another process's NumPy state
        media.train("wav2vec2", data=tmp_path / "train.jsonl", output=tmp_path / name,
                    local_model=root, device="cpu", steps=2, batch_size=2)
        weights.append((tmp_path / name / "adapter" / "adapter_model.safetensors").read_bytes())
    assert weights[0] == weights[1]


@pytest.mark.parametrize("family", TINY)
def test_trains_reloads_and_scores(tmp_path, family):
    import numpy as np
    from huggingface_hub import snapshot_download

    try:
        root = snapshot_download(TINY[family], ignore_patterns=["*.h5", "*.msgpack"])
    except Exception as exc:  # offline without the cached copy
        pytest.skip(f"{TINY[family]} is not cached: {exc}")
    rows = []
    for i, hz in enumerate((220, 330, 440)):
        tone = 0.2 * np.sin(2 * np.pi * hz * np.arange(8000) / 16000).astype("float32")
        sf.write(tmp_path / f"{i}.wav", tone, 16000)
        rows.append(json.dumps({"audio": f"{i}.wav", "text": f"tone number {i}"}) + "\n")
    (tmp_path / "train.jsonl").write_text("".join(rows[:2]))
    (tmp_path / "held.jsonl").write_text(rows[2])
    metrics = media.train(family, data=tmp_path / "train.jsonl", output=tmp_path / "run",
                          validation_data=tmp_path / "held.jsonl", local_model=root,
                          device="cpu", steps=2, batch_size=2)
    assert metrics["trainable_parameters"] > 0 and metrics["steps"] == 2
    assert {"held_out_wer_before", "held_out_wer_after"} <= metrics.keys()
    one = media.transcribe(tmp_path / "run", tmp_path / "2.wav", output=tmp_path / "2.txt",
                           device="cpu")
    assert isinstance(one["text"], str) and (tmp_path / "2.txt").read_text() == one["text"] + "\n"
    scored = media.transcribe(tmp_path / "run", tmp_path / "held.jsonl", device="cpu")
    assert scored["rows"] == 1 and scored["wer_adapter"] >= 0 and scored["wer_base"] >= 0
    with pytest.raises(PorosConfigError, match="transcribes speech"):
        media.sample(tmp_path / "run", prompt="tone", output=tmp_path / "x.wav")


def test_an_interrupted_speech_run_resumes_to_the_same_adapter(tmp_path, monkeypatch):
    import torch

    root = _cached(TINY["wav2vec2"])  # SpecAugment and dropout draw from NumPy and torch
    for i in range(2):
        _tone(tmp_path / f"{i}.wav", 0.5, 220 + 110 * i)
    (tmp_path / "train.jsonl").write_text("".join(
        json.dumps({"audio": f"{i}.wav", "text": f"tone {i}"}) + "\n" for i in range(2)))
    options = dict(data=tmp_path / "train.jsonl", local_model=root, device="cpu", steps=4,
                   batch_size=2, checkpoint_every=2)
    media.train("wav2vec2", output=tmp_path / "a" / "run", **options)
    step, calls = torch.nn.utils.clip_grad_norm_, []

    def stop_at_step_four(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return step(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", stop_at_step_four)
    with pytest.raises(KeyboardInterrupt):
        media.train("wav2vec2", output=tmp_path / "b" / "run", **options)
    assert (tmp_path / "b" / ".run.resume.pt").exists()
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", step)
    import numpy as np

    np.random.seed(5)  # a new process's NumPy state
    media.train("wav2vec2", output=tmp_path / "b" / "run", **options)
    weights = "run/adapter/adapter_model.safetensors"
    assert (tmp_path / "a" / weights).read_bytes() == (tmp_path / "b" / weights).read_bytes()
    assert not (tmp_path / "b" / ".run.resume.pt").exists()


def test_out_of_memory_halves_the_micro_batch_and_keeps_the_update(tmp_path, monkeypatch):
    """Whisper small at batch_size 8 in fp32 ran out of memory on a 16 GB T4: the update now
    accumulates smaller micro-batches into the same gradient."""
    import torch
    from safetensors.torch import load_file

    from poros.diffusion import asr

    root = _cached(TINY["whisper"])
    for i in range(2):
        _tone(tmp_path / f"{i}.wav", 0.5, 220 + 110 * i)
    (tmp_path / "train.jsonl").write_text("".join(
        json.dumps({"audio": f"{i}.wav", "text": ["tone", "a much longer tone of two parts"][i]})
        + "\n" for i in range(2)))  # unequal lengths: the halves weigh by their tokens
    options = dict(data=tmp_path / "train.jsonl", local_model=root, device="cpu", steps=2,
                   batch_size=2)
    whole = media.train("whisper", output=tmp_path / "a", **options)
    features = asr._features

    def short_of_memory(proc, kind, paths, model):
        if len(paths) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return features(proc, kind, paths, model)

    monkeypatch.setattr(asr, "_features", short_of_memory)
    halved = media.train("whisper", output=tmp_path / "b", **options)
    assert "micro_batch_size" not in whole and halved["micro_batch_size"] == 1
    assert halved["loss"] == pytest.approx(whole["loss"], rel=1e-6)
    a, b = (load_file(tmp_path / n / "adapter" / "adapter_model.safetensors") for n in "ab")
    # Under half an AdamW step (lr 1e-4): its first steps turn rounding on near-zero gradients
    # into gaps up to ~2e-5; weighting the halves by rows instead of tokens gave 4e-4.
    assert all(torch.allclose(a[k], b[k], atol=5e-5) for k in a)


def test_out_of_memory_at_one_row_is_raised(tmp_path, monkeypatch):
    import torch

    from poros.diffusion import asr

    root = _cached(TINY["whisper"])
    _tone(tmp_path / "0.wav", 0.5)
    (tmp_path / "train.jsonl").write_text(json.dumps({"audio": "0.wav", "text": "tone"}) + "\n")

    def short_of_memory(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(asr, "_features", short_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        media.train("whisper", data=tmp_path / "train.jsonl", output=tmp_path / "run",
                    local_model=root, device="cpu", steps=1, batch_size=2)


def test_a_resumed_run_keeps_the_halved_micro_batch(tmp_path, monkeypatch):
    """Out of memory halved the micro-batch before the resume point: the resumed run trains at
    the size its saved metrics record, as the uninterrupted run does (PR 9 review)."""
    import torch

    from poros.diffusion import asr

    root = _cached(TINY["wav2vec2"])
    for i in range(2):
        _tone(tmp_path / f"{i}.wav", 0.5, 220 + 110 * i)
    (tmp_path / "train.jsonl").write_text("".join(
        json.dumps({"audio": f"{i}.wav", "text": f"tone {i}"}) + "\n" for i in range(2)))
    features, step, calls, sizes = asr._features, torch.nn.utils.clip_grad_norm_, [], []

    def short_of_memory(proc, kind, paths, model):
        if len(paths) > 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return features(proc, kind, paths, model)

    def stop_at_step_four(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise KeyboardInterrupt
        return step(*args, **kwargs)

    options = dict(data=tmp_path / "train.jsonl", output=tmp_path / "run", local_model=root,
                   device="cpu", steps=4, batch_size=2, checkpoint_every=2)
    monkeypatch.setattr(asr, "_features", short_of_memory)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", stop_at_step_four)
    with pytest.raises(KeyboardInterrupt):
        media.train("wav2vec2", **options)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", step)
    monkeypatch.setattr(asr, "_features", lambda proc, kind, paths, model: (
        sizes.append(len(paths)), features(proc, kind, paths, model))[1])
    assert media.train("wav2vec2", **options)["micro_batch_size"] == 1
    assert sizes and set(sizes) == {1}


def test_a_card_with_only_emulated_bf16_loads_in_fp32(tmp_path, monkeypatch):
    """A T4 (7.5) reports bf16 through emulation: speech models load in fp32 there, as the
    image trainer's check already does (PR 9 review)."""
    import torch
    import transformers

    from poros.diffusion import asr

    seen = []
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True:
                        including_emulation)
    monkeypatch.setattr(transformers.AutoModelForCTC, "from_pretrained", lambda *a, **k: (
        seen.append(k["torch_dtype"]), torch.nn.Linear(1, 1))[1])
    monkeypatch.setattr(torch.nn.Linear, "to", lambda self, *a, **k: self)
    asr._load("wav2vec2", asr._Settings(local_model=_cached(TINY["wav2vec2"])),
              torch.device("cuda"))
    assert seen == [torch.float32]
