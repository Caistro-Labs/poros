import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")


def test_delayed_codebooks_have_one_target_per_frame_without_future_inputs():
    from poros.diffusion.music import teacher_forcing

    codes = torch.arange(24).reshape(2, 3, 4)
    inputs, labels = teacher_forcing(codes, 99)
    inputs = inputs.reshape(2, 3, -1)
    assert (labels != -100).sum() == codes.numel()
    for i in range(3):
        assert torch.equal(labels[:, i : i + 4, i], codes[:, i])
    assert (inputs[:, :, 0] == 99).all()
    expected = labels.transpose(1, 2)[:, :, :-1]
    assert torch.equal(inputs[:, :, 1:], expected.masked_fill(expected == -100, 99))


def test_poros_aligned_heads_match_reference_loss_and_hidden_gradients():
    from poros.core.fused.head import aligned_head_loss
    from poros.diffusion.music import teacher_forcing

    gen = torch.Generator().manual_seed(44)
    _, labels = teacher_forcing(torch.randint(32, (2, 4, 27), generator=gen), 32)
    h = torch.randn(2, 30, 16, generator=gen, requires_grad=True)
    weights = torch.randn(4, 32, 16, generator=gen)
    native, poros = [], []
    for i, w in enumerate(weights):
        native.append(
            torch.nn.functional.cross_entropy((h @ w.T).reshape(-1, 32), labels[:, :, i].flatten())
        )
        poros.append(aligned_head_loss(h, w, labels[:, :, i]))
    a, b = torch.stack(native).mean(), torch.stack(poros).mean()
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.autograd.grad(a, h)[0], torch.autograd.grad(b, h)[0])


def test_cached_codec_heads_match_online_hidden_states(tmp_path):
    from types import SimpleNamespace

    from safetensors.torch import load_file, save_file
    from transformers import MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenForCausalLM

    from poros.diffusion.music import cache_hidden, loss

    torch.manual_seed(8)
    config = MusicgenDecoderConfig(
        vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=2, num_attention_heads=4,
        num_codebooks=4, pad_token_id=64, bos_token_id=64,
    )
    decoder = MusicgenForCausalLM(config).eval()
    decoder.model.requires_grad_(False)
    model = SimpleNamespace(decoder=decoder)
    row = {"condition": torch.randn(1, 3, 32), "codes": torch.randint(64, (1, 4, 12))}
    path = tmp_path / "clip.safetensors"
    save_file(row, path)
    a = loss(model, row, heads_only=True)
    weights = decoder.lm_heads[0].weight
    grad_a = torch.autograd.grad(a, weights)[0]
    cache_hidden(decoder, [path], torch.device("cpu"), streamed=False)
    cached = load_file(path)
    assert set(cached) == {"hidden", "labels"}
    b = loss(model, cached, heads_only=True)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(grad_a, torch.autograd.grad(b, weights)[0], rtol=0, atol=0)


def _music_recipe(tmp_path, monkeypatch, modes):
    from types import SimpleNamespace

    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import save_file
    from transformers import MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenForCausalLM

    from poros.diffusion import music
    from poros.diffusion.recipe import Recipe

    def load(r, dtype):  # MusicGen's decoder at test size, with the checkpoint's dropout
        config = MusicgenDecoderConfig(
            vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=2,
            num_attention_heads=4, num_codebooks=4, pad_token_id=64, bos_token_id=64,
            dropout=0.1,
        )
        decoder = MusicgenForCausalLM(config).requires_grad_(False).eval()
        inject_adapter_in_model(LoraConfig(r=4, lora_alpha=4, target_modules=[
            "q_proj", "k_proj", "v_proj", "out_proj"]), decoder)
        return SimpleNamespace(decoder=decoder)

    def encode(model, r, rows, cache, device):
        gen = torch.Generator().manual_seed(3)
        for i in range(len(rows)):
            save_file({"codes": torch.randint(64, (1, 4, 12), generator=gen),
                       "condition": torch.randn(1, 3, 32, generator=gen)},
                      cache / f"{i}.safetensors")
        return [48] * len(rows)

    loss = music.loss
    monkeypatch.setattr(music, "load", load)
    monkeypatch.setattr(music, "encode", encode)
    monkeypatch.setattr(music, "loss", lambda model, row, **kw: (
        modes.append(model.decoder.training), loss(model, row, **kw))[1])
    for name in ("train", "held"):
        (tmp_path / f"{name}.wav").write_bytes(name.encode())
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps({"audio": f"{name}.wav", "caption": f"{name} tune"}))
    return Recipe(media="music", data=tmp_path / "train.jsonl", output=tmp_path / "run",
                  validation_data=tmp_path / "held.jsonl", device="cpu", steps=2)


def test_music_attention_trains_without_the_checkpoint_dropout(tmp_path, monkeypatch):
    from poros.core.errors import PorosDataError
    from poros.diffusion import music, run

    modes = []
    recipe = _music_recipe(tmp_path, monkeypatch, modes)
    encode = music.encode

    def broken(*args):
        raise PorosDataError("Cannot read music clip")

    monkeypatch.setattr(music, "encode", broken)
    with pytest.raises(PorosDataError):
        run.train(recipe)
    assert not recipe.output.exists() and not list(tmp_path.glob(".poros-media-stage-*"))
    monkeypatch.setattr(music, "encode", encode)
    run.train(recipe)  # the failed run left nothing in the way
    assert len(modes) == 4 and not any(modes)  # before, two updates, after: all in eval mode
    assert (recipe.output / "receipt.json").is_file()


def test_unreadable_recordings_are_data_errors(tmp_path):
    from types import SimpleNamespace

    from poros.core.errors import PorosDataError
    from poros.diffusion import music
    from poros.diffusion.recipe import Recipe
    from poros.diffusion.voice_features import recording_mel

    pytest.importorskip("torchaudio")
    bad = tmp_path / "cut.wav"
    bad.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    recipe = Recipe(media="music", data=bad, output=tmp_path / "run")
    model = SimpleNamespace(audio_encoder=torch.nn.Identity(), text_encoder=torch.nn.Identity())
    with pytest.raises(PorosDataError, match="cut.wav"):
        music.encode(model, recipe, [(bad, "a tune")], tmp_path, torch.device("cpu"))
    with pytest.raises(PorosDataError, match="cut.wav"):
        recording_mel(None, bad)


def test_an_interrupted_recipe_run_resumes_to_the_same_adapter(tmp_path, monkeypatch):
    from poros.diffusion import music, run

    modes = []
    (tmp_path / "a").mkdir()
    whole = _music_recipe(tmp_path / "a", monkeypatch, modes).model_copy(
        update={"steps": 4, "checkpoint_every": 2})
    run.train(whole)
    cut = whole.model_copy(update={"output": tmp_path / "b" / "run"})
    loss, calls = music.loss, []

    def stop_at_step_four(model, row, **kw):
        calls.append(1)
        if len(calls) == 5:  # the held-out pass, then steps 1 to 3; the fourth step stops
            raise KeyboardInterrupt
        return loss(model, row, **kw)

    monkeypatch.setattr(music, "loss", stop_at_step_four)
    with pytest.raises(KeyboardInterrupt):
        run.train(cut)
    resume = tmp_path / "b" / ".run.resume.pt"
    assert resume.exists() and not cut.output.exists()
    monkeypatch.setattr(music, "loss", loss)
    run.train(cut)
    weights = "adapter/adapter_model.safetensors"
    assert (whole.output / weights).read_bytes() == (cut.output / weights).read_bytes()
    assert not resume.exists()


def test_a_resume_point_saved_after_the_last_update_still_publishes(tmp_path, monkeypatch):
    """steps divisible by checkpoint_every: the last update saves a point, and a failure after it
    (the held-out pass) must not leave a run that cannot finish (PR 9 review)."""
    from poros.diffusion import music, run

    modes = []
    (tmp_path / "a").mkdir()
    whole = _music_recipe(tmp_path / "a", monkeypatch, modes).model_copy(
        update={"steps": 4, "checkpoint_every": 2})
    run.train(whole)
    cut = whole.model_copy(update={"output": tmp_path / "b" / "run"})
    loss, calls = music.loss, []

    def stop_after_the_last_update(model, row, **kw):
        calls.append(1)
        if len(calls) == 6:  # the held-out pass, steps 1 to 4, then the held-out pass after
            raise KeyboardInterrupt
        return loss(model, row, **kw)

    monkeypatch.setattr(music, "loss", stop_after_the_last_update)
    with pytest.raises(KeyboardInterrupt):
        run.train(cut)
    assert (tmp_path / "b" / ".run.resume.pt").exists()
    monkeypatch.setattr(music, "loss", loss)
    run.train(cut)
    weights = "adapter/adapter_model.safetensors"
    assert (whole.output / weights).read_bytes() == (cut.output / weights).read_bytes()


def test_a_replaced_asset_no_longer_matches_its_resume_point(tmp_path):
    from poros.diffusion.resume import stamped

    clip = tmp_path / "a.wav"
    clip.write_bytes(b"one")
    before = stamped([(clip, "a tune")])
    clip.write_bytes(b"other content")
    assert stamped([(clip, "a tune")]) != before


def test_a_row_moved_between_training_and_held_out_no_longer_matches_its_resume_point(
        tmp_path, monkeypatch):
    """Rows A, B to train and C, D held out, interrupted, then C moved to training: the rows in
    order are the same, the run is not (PR 9 review: it resumed, then indexed past its order)."""
    from poros.core.errors import PorosConfigError
    from poros.diffusion import music, run

    recipe = _music_recipe(tmp_path, monkeypatch, []).model_copy(
        update={"steps": 4, "checkpoint_every": 2})

    for clip in "abcd":
        (tmp_path / f"{clip}.wav").write_bytes(clip.encode())

    def manifest(name, clips):
        (tmp_path / name).write_text("".join(
            json.dumps({"audio": f"{c}.wav", "caption": f"{c} tune"}) + "\n" for c in clips))

    manifest("train.jsonl", "ab")
    manifest("held.jsonl", "cd")
    loss, calls = music.loss, []

    def stop_in_step_three(model, row, **kw):
        calls.append(1)
        if len(calls) == 5:  # two held-out rows, steps 1 and 2, then step 3
            raise KeyboardInterrupt
        return loss(model, row, **kw)

    monkeypatch.setattr(music, "loss", stop_in_step_three)
    with pytest.raises(KeyboardInterrupt):
        run.train(recipe)
    assert (tmp_path / ".run.resume.pt").exists()
    monkeypatch.setattr(music, "loss", loss)
    manifest("train.jsonl", "abc")
    manifest("held.jsonl", "d")
    with pytest.raises(PorosConfigError, match="other settings or data"):
        run.train(recipe)


def test_a_resume_point_restores_a_macs_gpu_random_state(tmp_path, monkeypatch):
    """F5 draws its masks, noise and timesteps on the training device: on a Mac, the MPS
    generator's state is saved and set back with the rest (PR 9 review)."""
    from poros.diffusion.resume import Resume

    state, set_to = torch.tensor([1, 2, 3], dtype=torch.uint8), []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: state.clone())
    monkeypatch.setattr(torch.mps, "set_rng_state", set_to.append)
    point = Resume(tmp_path / "run", {}, 1)
    point.save(0)
    point.load()
    assert len(set_to) == 1 and torch.equal(set_to[0], state)
