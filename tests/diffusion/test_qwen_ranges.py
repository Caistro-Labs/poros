"""Bounded checkpoint reads preserve native tensor and text-tower values."""

import json
from types import SimpleNamespace

import pytest

from tests.diffusion.tiny_models import script

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("requests")  # the range reader fetches over HTTP


def local_reader(monkeypatch, tmp_path, entries):
    from safetensors.torch import save_file

    module = script(monkeypatch, "media_qwen_ranges")
    name = "part.safetensors"
    source = tmp_path / name
    save_file(entries, source)
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"weight_map": {k: name for k in entries}}))
    reader = module.CheckpointRanges("test/model", "revision", "component", index)
    accesses = []

    def read(shard, start, stop, write):
        assert shard == name
        accesses.append((start, stop))
        with source.open("rb") as f:
            f.seek(start)
            write(0, f.read(stop - start))

    monkeypatch.setattr(reader, "read", read)
    return reader, accesses, module


def test_partial_shard_skips_unselected_bytes_and_recovers_bad_cache(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    weights = {k: torch.arange(64).float() + i for i, k in enumerate(["first", "gap", "last"])}
    source, reads, module = local_reader(monkeypatch, tmp_path, weights)
    _, lo, hi, _ = source.tensor("gap")
    reads.clear()
    path = module.block_subset(source, ["first", "last"], tmp_path)
    torch.testing.assert_close(
        load_file(path), {k: weights[k] for k in ("first", "last")}, rtol=0, atol=0
    )
    assert all(stop <= lo or start >= hi for start, stop in reads)
    reads.clear()
    assert module.block_subset(source, ["last", "first"], tmp_path) == path
    assert not reads
    path.write_bytes(b"damaged")
    module.block_subset(source, ["first", "last"], tmp_path)
    assert reads
    assert torch.equal(load_file(path)["first"], weights["first"])


def test_bounded_text_tower_matches_native_cpu_f16_with_padding(tmp_path, monkeypatch):
    pytest.importorskip("diffusers")
    pytest.importorskip("accelerate")
    from transformers import Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )
    )
    text_dir = tmp_path / "text_encoder"
    text_dir.mkdir()
    config.to_json_file(text_dir / "config.json", use_diff=False)
    config.text_config._attn_implementation = "sdpa"
    native = Qwen2_5_VLTextModel(config.text_config).eval()
    source, _, module = local_reader(
        monkeypatch, tmp_path, {"model." + k: v.bfloat16() for k, v in native.state_dict().items()}
    )
    for p in native.parameters():
        p.data = p.data.bfloat16().half()
    ids = torch.arange(40).repeat(2, 1)
    mask = torch.ones_like(ids)
    mask[1, -3:] = 0
    ids[1, -3:] = 0

    class Tokenizer:
        padding_side = "left"

        def __call__(self, texts, **kwargs):
            assert self.padding_side == "right" and len(texts) == 2
            return SimpleNamespace(input_ids=ids, attention_mask=mask)

    tok = Tokenizer()
    with torch.inference_mode():
        expected = native(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    out = module.encode_bounded(tmp_path, source, tok, ["one", "two", "one"], tmp_path)
    assert tok.padding_side == "left"
    for i, (caption, length) in enumerate([("one", 40), ("two", 37)]):
        hidden, attention = out[caption]
        torch.testing.assert_close(hidden, expected[i : i + 1, 34:length], rtol=0, atol=0)
        assert attention.all() and attention.shape == hidden.shape[:2]
