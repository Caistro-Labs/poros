"""CPU unit and parity tests for carried Qwen4 MoE (``poros.moe.qwen4``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from poros.core.arch_registry import validated_arch_types  # noqa: E402
from poros.moe import carried  # noqa: E402
from poros.moe.load import load_moe_streamed  # noqa: E402
from poros.moe.prepare import MoeConfig, prepare_moe  # noqa: E402
from poros.moe.qwen4 import codec, formats  # noqa: E402
from poros.moe.qwen4 import export as q4_export  # noqa: E402
from poros.moe.qwen4 import slice as q4_slice  # noqa: E402
from tests.moe.qwen4_tiny import write_tiny_checkpoint  # noqa: E402


def test_qwen4_carried_and_registry() -> None:
    assert "qwen4_moe" in carried.CARRIED
    assert "qwen4_moe_text" in carried.CARRIED
    assert not carried.declares_visits("qwen4_moe")
    assert not carried.declares_visits("qwen4_moe_text")
    assert "qwen4_moe" in validated_arch_types("moe")
    assert "qwen4_moe_text" in validated_arch_types("moe")


def test_qwen4_bf16_streamed_load_and_ple_mmap_parity(tmp_path: Path) -> None:
    ckpt, _cfg, ref_model = write_tiny_checkpoint(tmp_path / "bf16_ckpt", quantized_fp8=False)
    loaded = load_moe_streamed(str(ckpt), dtype=torch.bfloat16)
    assert loaded._poros_expert_format == formats.NF4
    # Layer 1 PLE must be backed by zero-VRAM SafetensorsMmapPleStore, not nn.Embedding
    ple_emb = loaded.model.layers[1].ple.ple_embedding
    assert ple_emb.ngram_embedding is None
    assert ple_emb.ple_store is not None

    # Verify PLE mmap lookup equals in-memory nn.Embedding bit for bit
    torch.manual_seed(7)
    ids = torch.randint(3, 250, (2, 12))
    out_mmap = ple_emb(ids, dtype=torch.bfloat16, device=torch.device("cpu"))
    out_ref = ref_model.model.layers[1].ple.ple_embedding(
        ids, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    assert torch.equal(out_mmap, out_ref)
    ple_emb.ple_store.close()


@pytest.mark.parametrize("quantized_fp8", [False, True])
def test_qwen4_streamed_equals_resident_bitwise(tmp_path: Path, quantized_fp8: bool) -> None:
    ckpt, _cfg, _ref = write_tiny_checkpoint(
        tmp_path / ("fp8_ckpt" if quantized_fp8 else "bf16_ckpt"),
        quantized_fp8=quantized_fp8,
    )

    def _run(streamed: bool):
        torch.manual_seed(123)
        m = load_moe_streamed(str(ckpt), dtype=torch.bfloat16)
        cfg = MoeConfig(
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
            streamed=streamed,
            expert_compute="reference",
            seed=123,
        )
        prepare_moe(m, cfg)
        ids = torch.randint(3, 250, (1, 16))
        labels = ids.clone()
        opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        losses = []
        for _ in range(2):
            opt.zero_grad()
            out = m(input_ids=ids, labels=labels)
            out.loss.backward()
            opt.step()
            losses.append(out.loss.detach().clone())
        adapters = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
        m.model.layers[1].ple.ple_embedding.ple_store.close()
        return losses, adapters

    s_losses, s_adapters = _run(streamed=True)
    r_losses, r_adapters = _run(streamed=False)
    for sl, rl in zip(s_losses, r_losses, strict=True):
        assert torch.equal(sl.reshape(-1).view(torch.uint8), rl.reshape(-1).view(torch.uint8))
    assert set(s_adapters) == set(r_adapters) and len(s_adapters) > 0
    for name in s_adapters:
        assert torch.equal(
            s_adapters[name].reshape(-1).view(torch.uint8),
            r_adapters[name].reshape(-1).view(torch.uint8),
        ), f"adapter mismatch on {name}"


def test_qwen4_block_major_equals_sequential_bitwise(tmp_path: Path) -> None:
    """Verify PorosTrainer block-major (efficient) == sequential bit-for-bit on Qwen4."""
    from poros.train.trainer import PorosTrainer

    ckpt, _cfg, _ref = write_tiny_checkpoint(tmp_path / "bm_ckpt", quantized_fp8=False)

    torch.manual_seed(99)
    rows = [
        {"input_ids": torch.randint(3, 250, (16,)), "labels": torch.randint(3, 250, (16,))}
        for _ in range(8)
    ]

    class _TinyDS(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return rows[i]

    def _train(path: str, out_dir: Path):
        trainer = PorosTrainer.from_pretrained(
            str(ckpt),
            output_dir=str(out_dir),
            max_steps=2,
            max_seq_length=16,
            per_device_batch_size=1,
            gradient_accumulation_steps=2,
            lora_rank=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
            learning_rate=1e-3,
            path=path,
            moe_expert_compute="reference",
            seed=42,
            logging_steps=1,
            save_steps=999,
            progress=False,
        )
        result = trainer.train(_TinyDS())
        adapters = {
            n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad
        }
        losses = [float(result["final_loss"])] if "final_loss" in result else []
        trainer.model.model.layers[1].ple.ple_embedding.ple_store.close()
        return losses, adapters

    seq_losses, seq_adapters = _train("sequential", tmp_path / "run_seq")
    eff_losses, eff_adapters = _train("efficient", tmp_path / "run_eff")
    assert len(seq_losses) == len(eff_losses) == 1
    for sl, el in zip(seq_losses, eff_losses, strict=True):
        assert sl == el, f"loss mismatch: {sl} vs {el}"
    assert set(seq_adapters) == set(eff_adapters) and len(seq_adapters) > 0
    for name in seq_adapters:
        assert torch.equal(
            seq_adapters[name].reshape(-1).view(torch.uint8),
            eff_adapters[name].reshape(-1).view(torch.uint8),
        ), f"block-major vs sequential adapter mismatch on {name}"


def test_qwen4_fp8_codec_and_slice_and_export(tmp_path: Path) -> None:
    ckpt, _cfg, _ref = write_tiny_checkpoint(tmp_path / "fp8_src", quantized_fp8=True)

    # 1. Slice checkpoint: 4 layers -> 4 layers, 8 experts -> 4 experts
    sliced = q4_slice.cut(ckpt, tmp_path / "fp8_sliced", layers=4, experts=4)
    m_slice = load_moe_streamed(str(sliced), dtype=torch.bfloat16)
    assert m_slice.config.num_experts == 4
    assert m_slice._poros_expert_format == formats.NF4  # the default: half FP8's host RAM
    m_slice.model.layers[1].ple.ple_embedding.ple_store.close()
    assert formats.decide(formats.QUANTIZED, None) == formats.NF4
    assert formats.decide(formats.QUANTIZED, formats.RELEASED) == formats.RELEASED
    assert formats.from_config({"quantization_config": {"quant_method": "fp8"}}) == formats.NF4

    # 2. Train 1 step on the FP8 bytes (asked) and export merged checkpoint on CPU
    m = load_moe_streamed(str(ckpt), dtype=torch.bfloat16, expert_format=formats.RELEASED)
    assert m._poros_expert_format == formats.RELEASED
    prepare_moe(
        m, MoeConfig(lora_rank=4, lora_alpha=8.0, streamed=False, expert_compute="reference")
    )
    ids = torch.randint(3, 250, (1, 12))
    out = m(input_ids=ids, labels=ids.clone())
    out.loss.backward()
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad and p.grad is not None:
                p.sub_(0.05 * p.grad)
    adapter = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    m.model.layers[1].ple.ple_embedding.ple_store.close()

    merged_dir = tmp_path / "merged"
    q4_export.export_merged(
        str(ckpt),
        adapter,
        str(merged_dir),
        scaling=2.0,
        dtype=torch.bfloat16,
        expert_codec=formats.RELEASED,
    )
    assert (merged_dir / "config.json").is_file()
    assert (merged_dir / "model.safetensors.index.json").is_file()
    assert "quantization_config" not in (merged_dir / "config.json").read_text()
    # Codec round-trip sanity
    w = torch.randn(128, 256, dtype=torch.bfloat16)
    q, s = codec.quantize_fp8_block128(w)
    dec = codec.decode_fp8_block128(q, s, dtype=torch.bfloat16)
    assert dec.shape == (128, 256) and dec.dtype == torch.bfloat16


def test_qwen4_export_refuses_what_would_harm_the_base_or_mix_models(tmp_path: Path) -> None:
    """The merge refuses an output folder that is the base itself and an adapter that does not
    match the checkpoint's expert layers, and an overwrite replaces the earlier export's files."""
    ckpt, _cfg, _ref = write_tiny_checkpoint(tmp_path / "src", quantized_fp8=True)
    m = load_moe_streamed(str(ckpt), dtype=torch.bfloat16, expert_format=formats.RELEASED)
    prepare_moe(
        m, MoeConfig(lora_rank=4, lora_alpha=8.0, streamed=False, expert_compute="reference")
    )
    adapter = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    m.model.layers[1].ple.ple_embedding.ple_store.close()
    kw = dict(scaling=2.0, dtype=torch.bfloat16, expert_codec=formats.RELEASED)
    (Path(ckpt) / "tokenizer-compat").mkdir(exist_ok=True)  # a folder, as the release ships
    (Path(ckpt) / "tokenizer-compat" / "vocab.json").write_text("{}")
    before = (Path(ckpt) / "config.json").read_bytes()
    with pytest.raises(ValueError, match="^Output folder .* is the base checkpoint\\."):
        q4_export.export_merged(str(ckpt), adapter, str(ckpt), **kw)
    assert (Path(ckpt) / "config.json").read_bytes() == before  # the base untouched
    short = dict(adapter)
    short.pop(sorted(short)[0])
    with pytest.raises(ValueError, match="^Adapter does not match"):
        q4_export.export_merged(str(ckpt), short, str(tmp_path / "out"), **kw)
    extra = {**adapter, "model.layers.0.self_attn.q_proj.lora_A": torch.zeros(1)}
    with pytest.raises(ValueError, match="does not match"):
        q4_export.export_merged(str(ckpt), extra, str(tmp_path / "out"), **kw)
    out = tmp_path / "out"
    q4_export.export_merged(str(ckpt), adapter, str(out), **kw)
    first = {p.name: p.read_bytes() for p in out.glob("*.safetensors")}
    moved = {k: v + 0.01 for k, v in adapter.items()}  # a fresh adapter's B is zero: shift it
    q4_export.export_merged(str(ckpt), moved, str(out), **kw)
    second = {p.name: p.read_bytes() for p in out.glob("*.safetensors")}
    assert set(first) == set(second) and first != second  # replaced, not kept from the first
    assert (out / "tokenizer-compat" / "vocab.json").is_file()  # the folder replaced whole
    # a shard only the earlier export's index named goes; a file of the user's stays
    index = json.loads((out / "model.safetensors.index.json").read_text())
    index["weight_map"]["old.tensor"] = "model-merged-experts-9999.safetensors"
    (out / "model.safetensors.index.json").write_text(json.dumps(index))
    (out / "model-merged-experts-9999.safetensors").write_bytes(b"stale")
    (out / "notes.txt").write_text("mine")
    q4_export.export_merged(str(ckpt), moved, str(out), **kw)
    assert not (out / "model-merged-experts-9999.safetensors").exists()
    assert (out / "notes.txt").read_text() == "mine"
    assert not (tmp_path / "out.partial").exists()


def test_qwen4_fp8_export_holds_no_fp8_and_decodes_the_embedding_table(tmp_path: Path) -> None:
    """A merged export drops the base's quantization_config, so nothing in it may stay FP8: the
    per-layer embedding table (FP8 with one scalar scale) is written decoded, and no scale tensor
    is left; a loader reads the export's values as they are."""
    from safetensors import safe_open

    ckpt, _cfg, _ref = write_tiny_checkpoint(tmp_path / "src", quantized_fp8=True)
    m = load_moe_streamed(str(ckpt), dtype=torch.bfloat16, expert_format=formats.RELEASED)
    prepare_moe(
        m, MoeConfig(lora_rank=4, lora_alpha=8.0, streamed=False, expert_compute="reference")
    )
    adapter = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    m.model.layers[1].ple.ple_embedding.ple_store.close()
    out = tmp_path / "out"
    q4_export.export_merged(str(ckpt), adapter, str(out), scaling=2.0, dtype=torch.bfloat16,
                            expert_codec=formats.RELEASED)
    assert "quantization_config" not in json.loads((out / "config.json").read_text())
    exported, base = {}, {}
    for folder, into in ((out, exported), (Path(ckpt), base)):
        for shard in folder.glob("*.safetensors"):
            with safe_open(str(shard), framework="pt") as f:
                for name in f.keys():
                    into[name] = f.get_tensor(name)
    assert not [n for n, t in exported.items() if t.dtype in (torch.float8_e4m3fn,
                                                              torch.float8_e5m2)]
    assert not [n for n in exported if n.endswith(("weight_scale", "weight_scale_inv"))]
    ple = [n for n in base if codec.parse_ple_shard(n) is not None]
    assert ple
    for name in ple:
        scale = base[name.rsplit(".shard_", 1)[0] + ".weight_scale"].float().reshape(())
        want = (base[name].float() * scale).to(torch.bfloat16)
        assert torch.equal(exported[name], want), name


def test_qwen4_indexer_groups_keep_a_real_token_beside_padding() -> None:
    """A padding position shares the last real token's slot; it must not zero that token's key."""
    from poros.moe.qwen4.modeling import _prepare_compression_groups

    torch.manual_seed(0)
    states = torch.randn(1, 5, 3)
    counts = torch.tensor([[0, 1, 2, 3, 4, 4]])  # four real tokens, then one padding position
    groups, _ = _prepare_compression_groups(states, counts, group_size=4)
    assert torch.equal(groups[0, 0], states[0, :4])


def test_qwen4_bf16_export_leaves_the_draft_head_experts_alone(tmp_path: Path) -> None:
    """``mtp.layers.0`` experts are the draft head's, not layer 0's: the merge leaves them as is."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    ckpt, _cfg, _ref = write_tiny_checkpoint(tmp_path / "src")
    mtp = {"mtp.layers.0.mlp.experts.gate_up_proj": torch.randn(2, 8, 4).to(torch.bfloat16)}
    save_file(mtp, str(Path(ckpt) / "mtp.safetensors"))
    index = json.loads((Path(ckpt) / "model.safetensors.index.json").read_text())
    index["weight_map"].update(dict.fromkeys(mtp, "mtp.safetensors"))
    (Path(ckpt) / "model.safetensors.index.json").write_text(json.dumps(index))
    m = load_moe_streamed(str(ckpt), dtype=torch.bfloat16)
    prepare_moe(
        m, MoeConfig(lora_rank=4, lora_alpha=8.0, streamed=False, expert_compute="reference")
    )
    moved = {n: p.detach().clone() + 0.01 for n, p in m.named_parameters() if p.requires_grad}
    m.model.layers[1].ple.ple_embedding.ple_store.close()
    out = tmp_path / "out"
    q4_export.export_merged(str(ckpt), moved, str(out), scaling=2.0, dtype=torch.bfloat16,
                            expert_codec=formats.NF4)
    where = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    name = "mtp.layers.0.mlp.experts.gate_up_proj"
    with safe_open(str(out / where[name]), framework="pt") as f:
        assert torch.equal(f.get_tensor(name), mtp[name])


def test_poros_arch_describes_qwen4_in_plain_words():
    """`poros arch` on Qwen4: what trains and what is left behind, naming the checkpoint its
    evidence ran (the FP8 one), with no internal jargon."""
    from poros.core.arch_registry import architectures

    for t in ("qwen4_moe", "qwen4_moe_text"):
        notes = architectures()[t].notes
        assert "Qwen4-35B-A3B-FP8 (whole)" in notes and "engram" not in notes and "QSA" not in notes
