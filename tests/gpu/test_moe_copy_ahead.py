"""The expert residency's bound on bulk copies queued ahead of the compute stream (CUDA;
poros.moe.residency ``copy_ahead``): with the compute stream slower than the host, an unbounded
residency's copy stream maps a new layer buffer for every layer the host runs ahead (the evicted
ones wait on the compute stream), and a bounded one holds about its bound's buffers; and a looped
decoder trains to the same bits with the bound on, tighter, or off."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the copy stream is the CUDA path", allow_module_level=True)

from poros.moe.contracts import ExpertLayout  # noqa: E402
from poros.moe.residency import COPY_AHEAD_ENV, ExpertBlockManager, _TransferEngine  # noqa: E402
from poros.moe.store import ExpertSlabArena  # noqa: E402

LAYERS, EXPERTS = 24, 4
SHAPES = {"gate_up_proj": (2048, 1024), "down_proj": (1024, 1024)}  # 12 MiB an expert in bf16


def _store():
    layout = ExpertLayout(num_layers=LAYERS, experts_per_layer=EXPERTS, top_k=2,
                          tensor_names=tuple(SHAPES))
    arena = ExpertSlabArena(layout, SHAPES)
    for layer in range(LAYERS):
        for e in range(EXPERTS):
            for name, shape in SHAPES.items():
                arena.write((layer, e), name, torch.full(shape, float(layer),
                                                         dtype=torch.bfloat16))
    return arena.build(torch.bfloat16)


def _copy_pool(res) -> int:
    """Bytes the allocator holds for the residency's copy stream."""
    stream = res._engine._stream.cuda_stream
    return sum(s["total_size"] for s in torch.cuda.memory_snapshot() if s["stream"] == stream)


def _run(store, copy_ahead: int) -> tuple[int, int]:
    """Three passes over every layer with a one-layer cache, the compute stream slowed per layer
    (``torch.cuda._sleep``) so the host runs ahead; the copy stream's pool after them, and one
    layer's bytes."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    per_layer = EXPERTS * store.slice_nbytes((0, 0))
    res = ExpertBlockManager(store, streamed=True, capacity_bytes=per_layer, look_ahead=0,
                             device="cuda", copy_ahead=copy_ahead)
    total = torch.zeros((), device="cuda", dtype=torch.int64)
    for _ in range(3):
        for layer in range(LAYERS):
            keys = [(layer, e) for e in range(EXPERTS)]
            res.ensure(keys)
            for key in keys:
                total += res.resident_qbytes(key)[:1024].sum()
            torch.cuda._sleep(20_000_000)  # about 10 ms of compute a layer
    torch.cuda.synchronize()
    pool = _copy_pool(res)
    assert int(total.item()) > 0
    return pool, per_layer


@pytest.mark.skipif(os.environ.get("CUDA_LAUNCH_BLOCKING", "0") not in ("", "0"),
                    reason="launch blocking runs each layer's work before the host queues the "
                           "next: no overlap to bound")
def test_a_bounded_residency_holds_about_its_bound_s_buffers(monkeypatch):
    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)
    store = _store()
    assert store.source is not None
    unbounded, per_layer = _run(store, 0)
    bounded, _ = _run(store, 2)
    # the bound's buffers, the one being filled and the one the cache keeps, with room for the
    # allocator's rounding
    assert bounded <= (2 + 2) * per_layer + (64 << 20), (bounded / per_layer, unbounded / per_layer)
    # the test can see the pile-up: without the bound the host ran well past it
    assert unbounded >= bounded + 4 * per_layer, (bounded / per_layer, unbounded / per_layer)


def test_the_bound_waits_only_beyond_it(monkeypatch):
    """Within the bound the host never waits; the marks kept never pass it."""
    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)
    store = _store()
    per_layer = EXPERTS * store.slice_nbytes((0, 0))
    res = ExpertBlockManager(store, streamed=True, capacity_bytes=per_layer, look_ahead=0,
                             device="cuda", copy_ahead=3)
    seen = []
    real = _TransferEngine._bound

    def bound(self):
        real(self)
        seen.append(len(self._marks))

    monkeypatch.setattr(_TransferEngine, "_bound", bound)
    for layer in range(8):
        res.ensure([(layer, e) for e in range(EXPERTS)])
    assert seen and max(seen) <= 3 and seen[:3] == [1, 2, 3]


@pytest.mark.parametrize("said", ["0", "1"])
def test_a_looped_decoder_trains_to_the_same_bits_bounded_or_not(monkeypatch, tmp_path, said):
    pytest.importorskip("triton")
    from tests.gpu.test_inkling2_fused import _same, _train
    from tests.moe import inkling2_tiny as tiny

    path = tmp_path / "tiny"
    path.mkdir()
    tiny.write_released(path)
    calls = {"bounded": 0}
    real = _TransferEngine._bound

    def bound(self):
        if self.copy_ahead > 0:
            calls["bounded"] += 1
        real(self)

    monkeypatch.setattr(_TransferEngine, "_bound", bound)
    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)
    looped = _train(path, True, "fused")  # prepare_moe's bound, COPY_AHEAD_LOOPED
    assert calls["bounded"] > 0
    calls["bounded"] = 0
    monkeypatch.setenv(COPY_AHEAD_ENV, said)  # off, or tighter
    other = _train(path, True, "fused")
    assert (calls["bounded"] > 0) == (said != "0")
    assert _same(looped, other)
