"""The residency's whole-layer fast paths keep its decisions: ``ensure`` of a resident layer, the
batched waits (``wait_keys``) and ``resident_slabs`` leave the same LRU order, bytes and slabs as
the key-by-key path, and a bulk run's views (``split``) are the slices it took before."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from poros.moe.contracts import ExpertLayout  # noqa: E402
from poros.moe.residency import ExpertBlockManager  # noqa: E402
from poros.moe.store import ExpertSlabArena  # noqa: E402

LAYERS, EXPERTS = 6, 8


def _residency(capacity_layers, look_ahead=1):
    layout = ExpertLayout(num_layers=LAYERS, experts_per_layer=EXPERTS, top_k=1,
                          tensor_names=("gate_up_proj", "down_proj"))
    shapes = {"gate_up_proj": (8, 64), "down_proj": (64, 4)}
    arena = ExpertSlabArena(layout, shapes)
    for layer in range(LAYERS):
        for e in range(EXPERTS):
            for name, shape in shapes.items():
                arena.write((layer, e), name, torch.full(shape, float(layer * EXPERTS + e)))
    store = arena.build(torch.float32)
    per_layer = EXPERTS * store.slice_nbytes((0, 0))
    return store, ExpertBlockManager(store, streamed=True, look_ahead=look_ahead,
                                     capacity_bytes=int(capacity_layers * per_layer))


def _walk(res, slow: bool, monkeypatch):
    """A forward and a backward pass of whole-layer calls, with prefetches between them."""
    if slow:
        monkeypatch.setattr(res, "_whole_layer_resident", lambda ordered: False)
    seen = []
    order = list(range(LAYERS)) + list(reversed(range(LAYERS)))
    for i, layer in enumerate(order):
        keys = [(layer, e) for e in range(EXPERTS)]
        res.ensure(keys)
        res.ensure(keys)  # again, resident now: the fast path where allowed
        slabs = res.resident_slabs(keys)
        assert all(torch.equal(s, res.resident_qbytes(k)) for s, k in zip(slabs, keys))
        nxt = order[i + 1] if i + 1 < len(order) else None
        if nxt is not None:
            res.prefetch([(nxt, e) for e in range(EXPERTS)], keep=[layer])
        seen.append((list(res._resident), res.bytes_transferred, res._resident_bytes))
    return seen


@pytest.mark.parametrize("capacity_layers", [1, 2.5, 4])
def test_fast_paths_keep_the_key_by_key_decisions(monkeypatch, capacity_layers):
    _, fast = _residency(capacity_layers)
    _, slow = _residency(capacity_layers)
    with monkeypatch.context() as m:
        slow_seen = _walk(slow, True, m)
    assert _walk(fast, False, monkeypatch) == slow_seen


def test_resident_slabs_refuses_a_missing_key():
    _, res = _residency(2)
    with pytest.raises(KeyError, match="not resident"):
        res.resident_slabs([(0, 0)])


def test_wait_keys_waits_each_pending_key_once():
    _, res = _residency(2)
    eng = res._engine
    waited = []

    class _Event:
        pass

    a, b = _Event(), _Event()
    eng._events.update({(0, 0): a, (0, 1): a, (0, 2): b})
    monkeypatch_stream = type("S", (), {"wait_event": lambda self, e: waited.append(e)})()
    orig = torch.cuda.current_stream
    try:
        torch.cuda.current_stream = lambda device=None: monkeypatch_stream
        eng.wait_keys([(0, 0), (0, 1), (0, 2), (0, 3)])
    finally:
        torch.cuda.current_stream = orig
    assert waited == [a, b] and not eng._events


def test_split_views_are_the_slices():
    buf = torch.arange(40, dtype=torch.uint8)
    sizes = [8, 8, 16, 8]
    views = list(buf.split(sizes))
    start = 0
    for v, n in zip(views, sizes):
        assert v.data_ptr() == buf[start:start + n].data_ptr() and v.numel() == n
        start += n
