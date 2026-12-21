"""A one-micro-batch MoE backward that runs each block's ``autograd.grad`` on a worker thread
while the host rematerializes the block before it (poros.train.block_major._backward_overlapped)
trains the same update as the backward block by block: losses, adapters and ExpertAdamW's whole
state, bit for bit (CUDA)."""

from __future__ import annotations

import pytest

from tests.moe import require_tested_transformers

pytestmark = pytest.mark.gpu  # CUDA only: the GPU lane (-m gpu) runs it
torch = pytest.importorskip("torch")
require_tested_transformers()
if not torch.cuda.is_available():
    pytest.skip("the overlapped backward runs on CUDA", allow_module_level=True)

from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

from poros.train import block_major  # noqa: E402
from poros.train.trainer import PorosTrainer  # noqa: E402

VOCAB = 64


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=8, num_experts_per_tok=4,
    )
    path = tmp_path_factory.mktemp("qwen3_moe_overlap")
    Qwen3MoeForCausalLM(config).to(torch.bfloat16).save_pretrained(path)
    return path


def _loader():
    g = torch.Generator().manual_seed(1)
    rows = []
    for _ in range(6):
        x = torch.randint(0, VOCAB, (16,), generator=g)
        rows.append({"input_ids": x, "labels": x.clone(), "attention_mask": torch.ones_like(x)})
    return torch.utils.data.DataLoader(rows, batch_size=2)


def _run(checkpoint, tmp_path, monkeypatch, overlap: str):
    monkeypatch.setenv("POROS_BACKWARD_OVERLAP", overlap)
    calls = []
    real = block_major._backward_overlapped
    monkeypatch.setattr(block_major, "_backward_overlapped",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    trainer = PorosTrainer.from_pretrained(
        str(checkpoint), output_dir=str(tmp_path), max_steps=3, save_steps=0, progress=False,
        per_device_batch_size=2, gradient_accumulation_steps=1, lora_dropout=0.0,
        learning_rate=1e-3, warmup_steps=0)
    trainer.train(_loader())
    named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    params = {n: p.detach().clone() for n, p in named}
    state = {f"{n}.{k}": v.detach().clone() for n, p in named
             for k, v in trainer.optimizer.state[p].items()}
    return trainer.history.losses, params, state, len(calls)


def test_overlapped_backward_trains_the_same_bits(checkpoint, tmp_path, monkeypatch):
    on = _run(checkpoint, tmp_path / "on", monkeypatch, "1")
    off = _run(checkpoint, tmp_path / "off", monkeypatch, "0")
    assert on[3] == 3 and off[3] == 0  # every update overlapped, and none
    assert on[0] == off[0]
    assert on[1].keys() == off[1].keys() and on[2].keys() == off[2].keys()
    for name in on[1]:
        assert torch.equal(on[1][name], off[1][name]), name
    for name in on[2]:
        assert torch.equal(on[2][name], off[2][name]), name
