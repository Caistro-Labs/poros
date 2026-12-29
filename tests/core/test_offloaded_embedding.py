"""An offloaded embedding table (``offload_embeddings_and_head``): its rows are gathered in host
RAM, and whatever the embedding module computes on them runs on the run's device, as it does with
the table there. A lookup or one multiply gives the same bits on either device; an embedding that
normalizes its rows (a mean and a power) rounds differently on the CPU."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from poros.train.forward import _Forward  # noqa: E402
from poros.train.head import _Head  # noqa: E402


class _Trainer(_Forward, _Head):
    """The two mixins ``_build_inputs`` reads, with no trainer behind them."""


class _Normed(torch.nn.Embedding):
    """Muse Glimmer's kind: an RMS norm in the embedding's own forward."""

    ran_on = None

    def forward(self, input_ids):
        self.ran_on = self.weight.device.type
        x = super().forward(input_ids)
        return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)


def _inputs(embed, device, *, offload):
    t = _Trainer.__new__(_Trainer)
    t.model = torch.nn.Module()
    t.model.get_input_embeddings = lambda: embed
    t.config = SimpleNamespace(offload_embeddings_and_head=offload)
    t.device = torch.device(device)
    t._compact_tables = {id(embed.weight): torch.float32}  # as k-bit preparation computes it
    t._get_position_embeddings = lambda: None
    ids = torch.randint(0, embed.num_embeddings, (2, 257),
                        generator=torch.Generator().manual_seed(0))
    return t._build_inputs({"input_ids": ids})[0]


def _table(dtype=torch.bfloat16, rows=512, dim=1024):
    embed = _Normed(rows, dim)
    embed.weight = torch.nn.Parameter(
        torch.randn(rows, dim, generator=torch.Generator().manual_seed(1)).to(dtype),
        requires_grad=False)
    return embed


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_an_offloaded_embeddings_own_arithmetic_runs_on_the_device(dtype):
    embed = _table(dtype)
    out = _inputs(embed, "meta", offload=True)  # any device but the table's
    assert embed.ran_on == "meta" and out.device.type == "meta" and out.dtype == torch.float32
    assert embed.weight.device.type == "cpu" and embed.weight.dtype == dtype


@pytest.mark.gpu
def test_an_offloaded_normed_embedding_gives_the_same_bits():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    away = _inputs(_table(), "cuda:0", offload=True)
    here = _inputs(_table().cuda(), "cuda:0", offload=False)
    assert torch.equal(away, here)
