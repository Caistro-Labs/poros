"""A Qwen4 decoder layer's dense parts replayed from CUDA graphs in block-major training
(poros.moe.qwen4.layer_graphs) train the eager layers' update: losses, adapters and the
optimizer's whole state, bit for bit, at several rows a micro-batch (padded rows), several
micro-batches an update, and the experts' adapters alone (CUDA)."""

from __future__ import annotations

import pytest

from tests.moe import require_tested_transformers

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")
require_tested_transformers()
if not torch.cuda.is_available():
    pytest.skip("the layer graphs run on CUDA", allow_module_level=True)

from tests.moe import qwen4_tiny  # noqa: E402

LAYERS = 8  # 6 Gated DeltaNet (one with per-layer embeddings) and 2 attention layers


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    real = qwen4_tiny.tiny_config

    def eight(**kw):
        cfg = real(**kw)
        t = cfg.text_config
        t.layer_types = [t.layer_types[i % t.num_hidden_layers] for i in range(LAYERS)]
        t.num_hidden_layers = LAYERS
        return cfg

    qwen4_tiny.tiny_config = eight
    try:
        path, _, _ = qwen4_tiny.write_tiny_checkpoint(
            tmp_path_factory.mktemp("qwen4_layer_graphs"), quantized_fp8=True)
    finally:
        qwen4_tiny.tiny_config = real
    return path


def _loader(batch: int):
    """Rows of several lengths, right-padded within a micro-batch (as the trainer's collator)."""
    g = torch.Generator().manual_seed(7)
    rows = [torch.randint(3, 250, (n,), generator=g)
            for n in (16, 11, 13, 9, 16, 12, 10, 14, 15, 8, 16, 13)]

    def collate(items):
        n = max(len(x) for x in items)
        ids = torch.zeros(len(items), n, dtype=torch.long)
        labels = torch.full((len(items), n), -100, dtype=torch.long)
        mask = torch.zeros(len(items), n, dtype=torch.long)
        for i, x in enumerate(items):
            ids[i, :len(x)], labels[i, :len(x)], mask[i, :len(x)] = x, x, 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    return torch.utils.data.DataLoader(rows, batch_size=batch, collate_fn=collate)


def _run(checkpoint, out, monkeypatch, on: bool, **kw):
    from poros.moe.qwen4 import layer_graphs
    from poros.train.trainer import PorosTrainer

    monkeypatch.setenv(layer_graphs.ENV, "1" if on else "0")
    monkeypatch.setattr(layer_graphs, "MIN_MICRO_BATCHES", 1)  # the 2x1 case too
    layer_graphs.clear()
    layer_graphs._St.off = None
    layer_graphs._St.stats.clear()
    layer_graphs._St.first = None
    layer_graphs._St.cap.clear()
    trainer = PorosTrainer.from_pretrained(
        str(checkpoint), output_dir=str(out), max_steps=3, max_seq_length=16, lora_rank=4,
        lora_alpha=8.0, lora_dropout=0.0, learning_rate=1e-3, warmup_steps=0,
        moe_expert_compute="fused", seed=42, save_steps=0, progress=False, **kw)
    trainer.train(_loader(kw.get("per_device_batch_size", 1)))
    named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    params = {n: p.detach().clone() for n, p in named}
    state = {f"{n}.{k}": v.detach().clone() for n, p in named
             for k, v in trainer.optimizer.state[p].items()
             if isinstance(v, torch.Tensor)}
    stats = layer_graphs.stats()
    assert layer_graphs._St.off is None, layer_graphs._St.off
    trainer.model.model.layers[1].ple.ple_embedding.ple_store.close()
    layer_graphs.clear()
    return trainer.history.losses, params, state, stats


@pytest.mark.parametrize("shape", [
    {"per_device_batch_size": 2, "gradient_accumulation_steps": 1},
    {"per_device_batch_size": 1, "gradient_accumulation_steps": 3},
    {"per_device_batch_size": 1, "gradient_accumulation_steps": 3,
     "lora_target_modules": "experts"},
], ids=["2x1", "1x3", "experts-1x3"])
def test_layer_graphs_train_the_eager_bits(checkpoint, tmp_path, monkeypatch, shape):
    on = _run(checkpoint, tmp_path / "on", monkeypatch, True, **shape)
    off = _run(checkpoint, tmp_path / "off", monkeypatch, False, **shape)
    seq = _run(checkpoint, tmp_path / "seq", monkeypatch, True, path="sequential", **shape)
    assert on[3].get("replay:fwd", 0) > 0 and on[3].get("replay:bwd", 0) > 0, on[3]
    assert not off[3] and not seq[3]
    for other in (off, seq):
        assert on[0] == other[0]
        assert on[1].keys() == other[1].keys() and on[2].keys() == other[2].keys()
        for name in on[1]:
            assert torch.equal(on[1][name], other[1][name]), name
        for name in on[2]:
            assert torch.equal(on[2][name], other[2][name]), name


def test_the_gdn_probe_runs_before_any_capture(checkpoint, tmp_path, monkeypatch):
    """A fresh process whose first Gated DeltaNet call is a graph's capture: the kernels' probe
    runs eagerly first (inside a capture it fails, and its False would hold for the process: the
    reference rule, other arithmetic than a run or a resume that probed eagerly)."""
    from poros.moe.qwen4 import gdn_kernels

    monkeypatch.setattr(gdn_kernels, "_PROBE_CACHE", {})
    on = _run(checkpoint, tmp_path / "on", monkeypatch, True, per_device_batch_size=1,
              gradient_accumulation_steps=3)
    assert on[3].get("replay:fwd", 0) > 0, on[3]
    assert gdn_kernels._PROBE_CACHE and all(gdn_kernels._PROBE_CACHE.values()), \
        gdn_kernels._PROBE_CACHE


def test_lora_dropout_trains_block_major_as_sequential(checkpoint, tmp_path):
    """LoRA dropout on the experts and the shared expert, three micro-batches an update: the
    block-major update is the sequential loop's bit for bit (a deferred expert call would draw
    the shared expert's masks before the experts', its recompute after them)."""
    from poros.train.trainer import PorosTrainer

    def run(out, path):
        trainer = PorosTrainer.from_pretrained(
            str(checkpoint), output_dir=str(out), max_steps=3, max_seq_length=16, lora_rank=4,
            lora_alpha=8.0, lora_dropout=0.1, learning_rate=1e-3, warmup_steps=0,
            moe_expert_compute="fused", seed=42, save_steps=0, progress=False, path=path,
            per_device_batch_size=1, gradient_accumulation_steps=3)
        trainer.train(_loader(1))
        params = {n: p.detach().clone() for n, p in trainer.model.named_parameters()
                  if p.requires_grad}
        trainer.model.model.layers[1].ple.ple_embedding.ple_store.close()
        return trainer.history.losses, params

    bm, seq = run(tmp_path / "bm", "efficient"), run(tmp_path / "seq", "sequential")
    assert bm[0] == seq[0]
    assert bm[1].keys() == seq[1].keys() and bm[1]
    for name in bm[1]:
        assert torch.equal(bm[1][name], seq[1][name]), name
