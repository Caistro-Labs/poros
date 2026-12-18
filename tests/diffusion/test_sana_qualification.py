"""Fixed flow targets and checkpoint continuity for full-denoiser training."""

import json
from argparse import Namespace

import pytest

from tests.diffusion.tiny_models import load_script

sana = load_script("media_sana_qualification")


def test_disjoint_encoded_images_and_frontend_identity(tmp_path):
    for name in ("one", "two"):
        (tmp_path / name).write_bytes(b"same source")
        (tmp_path / (name + ".jsonl")).write_text(json.dumps({"image": name, "caption": name}))
    with pytest.raises(ValueError, match="identical image bytes"):
        sana.check_splits(
            sana.read_rows(tmp_path / "one.jsonl"), sana.read_rows(tmp_path / "two.jsonl")
        )
    (tmp_path / "vae").mkdir()
    weights = tmp_path / "vae" / "weights"
    weights.write_bytes(b"original")
    before = sana.frontend_signature(tmp_path, "latent", ["v1"])
    weights.write_bytes(b"changed!")
    assert before != sana.frontend_signature(tmp_path, "latent", ["v1"])
    assert before != sana.frontend_signature(tmp_path, "latent", ["v2"])


def test_sana_shift_velocity_and_reconstruction():
    torch = pytest.importorskip("torch")
    clean, noise = torch.tensor([2.0]), torch.tensor([-1.0])
    x, time, target = sana.flow_input(clean, noise, torch.tensor(0.5004))
    torch.testing.assert_close(time, torch.tensor([750.0]))
    torch.testing.assert_close(x, torch.tensor([-0.25]))
    torch.testing.assert_close(target, noise - clean)
    torch.testing.assert_close(x - time / 1000 * target, clean)


def test_resume_continues_existing_shuffle():
    pytest.importorskip("torch")
    uninterrupted = list(sana.shuffled_indices(7, 11, 0, 19))
    assert sorted(uninterrupted[:7]) == sorted(uninterrupted[7:14]) == list(range(7))
    assert uninterrupted[5:] == list(sana.shuffled_indices(7, 11, 5, 19))


@pytest.mark.parametrize("bf16", [False, True])
def test_small_sana_full_optimizer_resume(tmp_path, monkeypatch, bf16):
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from safetensors.torch import load_file

    # Run the production flow loop against a smaller instance of the same model class.
    config = dict(
        in_channels=4, out_channels=4, attention_head_dim=8, num_attention_heads=2, num_layers=1,
        num_cross_attention_heads=2, cross_attention_head_dim=8, cross_attention_dim=16,
        caption_channels=12, sample_size=4,
    )
    (tmp_path / "transformer").mkdir()
    (tmp_path / "transformer" / "config.json").write_text(json.dumps(config))
    for split in ["train", "val"]:
        (tmp_path / split).write_bytes(split.encode())
        (tmp_path / (split + ".jsonl")).write_text(json.dumps({"image": split, "caption": split}))
    monkeypatch.setattr(sana, "published_config", lambda snapshot: config)

    def features(rows, snapshot, cache, device, event):
        rng = torch.Generator().manual_seed(17)
        result = []
        for p, _, _ in rows:
            latent = p.with_suffix(".latent")
            text = p.with_suffix(".text")
            sana.cache_write(latent, {"latent": torch.randn(1, 4, 4, 4, generator=rng)})
            emb = torch.randn(1, 3, 12, generator=rng)
            sana.cache_write(text, {"emb": emb, "mask": torch.ones(1, 3, dtype=torch.long)})
            result.append((latent, text))
        return result, result[0][1], {"test": "same"}

    monkeypatch.setattr(sana, "prepare", features)
    args = Namespace(
        train=tmp_path / "train.jsonl", validation=tmp_path / "val.jsonl", output=tmp_path / "one",
        cache_dir=tmp_path, snapshot=tmp_path, resume=None, device="cpu", cpu_bfloat16=bf16,
        optimizer_in_backward=bf16, lr=0.005, seed=188, max_val=1, val_draws=2, sample_steps=0,
        steps=1, time_limit_seconds=60,
    )
    sana.run(args)
    args.steps = 2
    args.output = tmp_path / "resumed"
    args.resume = tmp_path / "one" / "checkpoint"
    sana.run(args)
    args.output = tmp_path / "whole"
    args.resume = None
    sana.run(args)

    def load_weights(name):
        return load_file(next((tmp_path / name / "checkpoint" / "denoiser").glob("*.safetensors")))

    resumed, whole = load_weights("resumed"), load_weights("whole")
    for key in resumed:
        torch.testing.assert_close(resumed[key], whole[key], atol=5e-7, rtol=2e-6)
    names = ("one", "resumed", "whole")
    receipts = [json.loads((tmp_path / n / "receipt.json").read_text()) for n in names]
    first, continued, full = receipts
    assert continued["held_out_mse_before"]["per_draw"] == pytest.approx(
        first["held_out_mse_after"]["per_draw"], abs=1e-6
    )
    assert continued["held_out_mse_after"]["per_draw"] == pytest.approx(
        full["reloaded_held_out_mse"]["per_draw"], abs=1e-6
    )
    assert all(r["reload_max_abs_delta"] < 1e-6 for r in receipts)
    before, after = first["held_out_mse_before"]["per_draw"], full["held_out_mse_after"]["per_draw"]
    assert any(a != b for a, b in zip(before, after))


def test_adafactor_in_backward_matches_unclipped_optimizer():
    import copy

    torch = pytest.importorskip("torch")
    torch.manual_seed(314)
    reference = torch.nn.Sequential(torch.nn.Linear(5, 7), torch.nn.Tanh(), torch.nn.Linear(7, 2))
    streamed = copy.deepcopy(reference)
    opt = torch.optim.Adafactor(reference.parameters(), lr=0.005, foreach=False)
    hooks = sana.AdafactorInBackward(streamed, 0.005)
    try:
        for _ in range(3):
            x = torch.randn(3, 5)
            y = torch.randn(3, 2)
            opt.zero_grad(set_to_none=True)
            (reference(x) - y).square().mean().backward()
            opt.step()
            (streamed(x) - y).square().mean().backward()
        assert all(p.grad is None for p in streamed.parameters())
        for p1, p2 in zip(reference.parameters(), streamed.parameters()):
            torch.testing.assert_close(p1, p2, rtol=0, atol=0)
    finally:
        hooks.close()


def test_cached_index_checks_both_source_and_feature_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    p = tmp_path / "latents"
    c = tmp_path / "text"
    n = tmp_path / "empty"
    save_file({"latent": torch.zeros(1, 32, 16, 16)}, p)
    for path in [c, n]:
        save_file({"emb": torch.ones(1, 2, 2304), "mask": torch.ones(1, 2, dtype=torch.long)}, path)
    output = tmp_path / "index"
    output.mkdir()
    rows = [(p, "caption", "source-sha")]
    sana.write_feature_index(output, rows, [(p, c)], n, {"text": "pinned", "latent": "pinned"})
    pairs, empty, _ = sana.read_prepared(rows, output)
    assert pairs[0][0].resolve() == p and empty.resolve() == n
    p.write_bytes(b"wrong features")
    with pytest.raises(ValueError, match="hash mismatch"):
        sana.read_prepared(rows, output)
