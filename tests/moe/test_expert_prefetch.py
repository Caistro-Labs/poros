"""The expert residency's prefetch (CPU): ``layer_resident`` follows every load and eviction, a
prefetch says whether it made its layer resident, it never evicts the layers it is told to keep, and
``prefetch_neighbor`` takes the layers ahead in order until one finds no room."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from poros.moe.contracts import ExpertLayout  # noqa: E402
from poros.moe.modules import prefetch_neighbor  # noqa: E402
from poros.moe.residency import ExpertBlockManager  # noqa: E402
from poros.moe.store import ExpertSlabArena  # noqa: E402


def _residency(layers=6, experts=2, capacity_layers=3):
    layout = ExpertLayout(num_layers=layers, experts_per_layer=experts, top_k=1,
                          tensor_names=("gate_up_proj", "down_proj"))
    shapes = {"gate_up_proj": (8, 64), "down_proj": (64, 4)}
    arena = ExpertSlabArena(layout, shapes)
    for layer in range(layers):
        for e in range(experts):
            for name, shape in shapes.items():
                arena.write((layer, e), name, torch.full(shape, float(layer)))
    store = arena.build(torch.float32)
    per_layer = experts * store.slice_nbytes((0, 0))
    res = ExpertBlockManager(store, streamed=True, capacity_bytes=capacity_layers * per_layer,
                             look_ahead=0)
    return store, res


def _keys(layer, experts=2):
    return [(layer, e) for e in range(experts)]


def test_prefetch_reports_and_keeps():
    _, res = _residency()
    for layer in range(3):
        res.ensure(_keys(layer))
    assert [res.layer_resident(layer) for layer in range(6)] == [True] * 3 + [False] * 3
    # no layer outside keep + the target's own: no room
    assert res.prefetch(_keys(3), keep=[0, 1, 2]) is False
    assert not res.layer_resident(3)
    assert res.prefetch(_keys(3), keep=[1, 2]) is True  # layer 0 makes room
    assert [res.layer_resident(layer) for layer in range(6)] == [False, True, True, True, False,
                                                                  False]


def test_prefetch_neighbor_takes_layers_ahead_until_no_room():
    store, res = _residency()
    for layer in range(3):
        res.ensure(_keys(layer))
    res.ensure(_keys(0))  # layer 0 most recently used, as after a backward pass
    block = types.SimpleNamespace(layer_idx=1, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, +1)  # layer 0 may go for layer 3; layer 4 then finds no room
    assert [res.layer_resident(layer) for layer in range(6)] == [False, True, True, True, False,
                                                                  False]



def test_a_layer_done_for_its_pass_makes_room_for_the_next_in_a_one_layer_cache():
    """``path: efficient``'s one-layer cache: while a layer computes, the next cannot come without
    evicting it; once the pass is done with it (``done``), the next layer's copy starts, forward
    and backward, and the bytes moved are the same: each layer once a pass."""
    store, res = _residency(layers=4, capacity_layers=1)
    res.ensure(_keys(0))
    block = types.SimpleNamespace(layer_idx=0, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, +1)  # still in use: no room
    assert [res.layer_resident(layer) for layer in range(4)] == [True, False, False, False]
    moved = res.bytes_transferred
    for layer in range(4):  # a forward pass
        res.ensure(_keys(layer))
        prefetch_neighbor(types.SimpleNamespace(layer_idx=layer, num_experts=2, store=store,
                                                residency=res), +1, done=True)
    assert [res.layer_resident(layer) for layer in range(4)] == [False, False, False, True]
    for layer in reversed(range(4)):  # its backward: the last layer is still there
        res.ensure(_keys(layer))
        prefetch_neighbor(types.SimpleNamespace(layer_idx=layer, num_experts=2, store=store,
                                                residency=res), -1, done=True)
    assert [res.layer_resident(layer) for layer in range(4)] == [True, False, False, False]
    per_layer = 2 * store.slice_nbytes((0, 0))
    assert res.bytes_transferred - moved == 3 * per_layer + 3 * per_layer  # 1-3, then 2-0


def test_a_done_layer_goes_least_recently_used_first_in_a_larger_cache():
    store, res = _residency(layers=6, capacity_layers=3)
    for layer in range(3):
        res.ensure(_keys(layer))
    block = types.SimpleNamespace(layer_idx=2, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, +1)  # in use: layers 0 and 1 go, for 3 and 4
    assert [res.layer_resident(layer) for layer in range(6)] == [False, False, True, True, True,
                                                                  False]
    prefetch_neighbor(block, +1, done=True)  # done: it goes too, last, for 5
    assert [res.layer_resident(layer) for layer in range(6)] == [False, False, False, True, True,
                                                                  True]

def test_sticky_layers_spread_and_leave_room_to_stream():
    from poros.sss.tune import sticky_layers

    keep = sticky_layers(48, 29)
    assert len(keep) == 26 and keep == sorted(set(keep))
    assert max(b - a for a, b in zip(keep, keep[1:])) <= 2  # never two streamed layers in a row
    assert sticky_layers(3, 2) == []  # a cache of fewer layers than it streams keeps none
    assert sticky_layers(3, 6) == [0, 1, 2]  # every layer fits


def test_sticky_layers_keep_a_loop_s_layers_first():
    """A looped decoder (24 layers, 6-17 run three times a forward): the loop layers are kept
    first, spread among themselves while not all fit, then the room left spreads over the rest.
    Without ``prefer`` the spread is the one every other model gets."""
    from poros.sss.tune import sticky_layers

    loop = range(6, 18)
    assert sticky_layers(24, 6, prefer=loop) == [9, 13, 17]
    assert sticky_layers(24, 12, prefer=loop) == [7, 8, 9, 11, 12, 13, 15, 16, 17]
    assert sticky_layers(24, 15, prefer=loop) == list(loop)
    keep = sticky_layers(24, 18, prefer=loop)
    assert len(keep) == 15 and set(loop) <= set(keep) and keep == sorted(keep)
    assert sticky_layers(24, 24, prefer=loop) == list(range(24))
    assert sticky_layers(24, 3, prefer=loop) == []
    def before(num_layers, layers_in_cache, streaming=3):  # the rule before ``prefer``
        if layers_in_cache >= num_layers:
            return list(range(num_layers))
        keep = max(0, layers_in_cache - streaming)
        return [layer for layer in range(num_layers)
                if (layer + 1) * keep // num_layers > layer * keep // num_layers]

    for layers in (3, 24, 48, 94):  # no preference: the even spread, as before
        for cache in range(layers + 3):
            assert sticky_layers(layers, cache) == before(layers, cache)
            assert sticky_layers(layers, cache, prefer=None) == before(layers, cache)
            assert sticky_layers(layers, cache, prefer=[]) == before(layers, cache)
    assert sticky_layers(24, 12) == [2, 5, 7, 10, 13, 15, 18, 21, 23]


def test_eviction_keeps_sticky_layers_unless_required():
    _, res = _residency(layers=4, capacity_layers=3)
    res.set_sticky([0])
    for layer in range(4):
        res.ensure(_keys(layer))
    assert {k[0] for k in res._resident} == {0, 2, 3}  # layer 1 went, not sticky layer 0
    assert res.prefetch(_keys(1), keep=[2, 3]) is False  # a prefetch never takes a sticky layer
    res.ensure(_keys(1))  # but a required one does, after the other layers (here: none left)
    assert res.layer_resident(1) and sum(res.layer_resident(layer) for layer in range(4)) == 3


class _Streaming:
    """A streaming source over a RAM store's slabs that can hand over only ``ready_keys`` without
    a disk read; every read is recorded (the SSD store's ``ready`` seam)."""

    def __init__(self, ram, ready_keys):
        self.ram, self.ready_keys, self.reads = ram, set(ready_keys), []

    def ready(self, key):
        return key in self.ready_keys

    def read_into(self, key, dst):
        self.reads.append(key)
        self.ram.read_into(key, dst)


def test_prefetch_neighbor_from_a_streaming_source_takes_only_what_it_can_hand_over():
    """From the SSD store only slabs it holds or has landed are started ahead, never one that
    would wait on the disk; a layer it cannot hand over whole ends the walk (here layer 4, whose
    expert 1 is still on the disk: its expert 0 starts, layer 5 does not)."""
    store, res = _residency(capacity_layers=6)
    ready = [*_keys(2), *_keys(3), (4, 0), *_keys(5)]
    src = _Streaming(store.source, ready)
    store._source = src
    res.ensure(_keys(1))
    block = types.SimpleNamespace(layer_idx=1, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, +1)
    assert src.reads == [*_keys(1), *_keys(2), *_keys(3), (4, 0)]
    assert [res.layer_resident(layer) for layer in range(6)] == [False, True, True, True, False,
                                                                  False]
    for key in src.reads:  # the bytes the store holds
        assert torch.equal(res.resident_qbytes(key), store.source.ram._slab(key))


def test_prefetch_neighbor_skips_a_source_that_cannot_say_what_it_holds():
    store, res = _residency(capacity_layers=6)
    reads = []
    store._source = types.SimpleNamespace(read_into=lambda key, dst: reads.append(key))
    block = types.SimpleNamespace(layer_idx=1, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, +1)
    assert reads == []


def test_a_backward_s_end_starts_the_next_forward_s_layers_in_the_room_granted():
    """At the backward's last layer (0, done) the next forward's first streamed layers start
    crossing in the room ``boundary_room`` grants beyond the budget; the forward then uses them
    and evicts back down to the budget, each layer copied once a pass, as before."""
    store, res = _residency(layers=6, capacity_layers=3)
    per_layer = 2 * store.slice_nbytes((0, 0))
    for layer in reversed(range(6)):  # a backward pass: 2, 1, 0 left resident
        res.ensure(_keys(layer))
    res.boundary_room = lambda: 2 * per_layer
    block = types.SimpleNamespace(layer_idx=0, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, -1, done=True)
    assert [res.layer_resident(layer) for layer in range(6)] == [True] * 5 + [False]
    assert res._capacity == 3 * per_layer and res._resident_bytes == 5 * per_layer
    moved = res.bytes_transferred
    for layer in range(6):  # the next forward: only layer 5 still to copy (once 0-2 are done)
        res.ensure(_keys(layer))
        if layer < 2:
            assert res.bytes_transferred == moved
        prefetch_neighbor(types.SimpleNamespace(layer_idx=layer, num_experts=2, store=store,
                                                residency=res), +1, done=True)
    assert res.bytes_transferred - moved == per_layer
    assert res._resident_bytes <= res._capacity
    for key in _keys(5):
        assert torch.equal(res.resident_qbytes(key), store.source._slab(key))


def test_no_room_granted_starts_nothing(monkeypatch):
    store, res = _residency(layers=6, capacity_layers=3)
    for layer in reversed(range(6)):
        res.ensure(_keys(layer))
    moved = res.bytes_transferred
    block = types.SimpleNamespace(layer_idx=0, num_experts=2, store=store, residency=res)
    prefetch_neighbor(block, -1, done=True)  # CPU: boundary_room grants nothing
    res.boundary_room = lambda: 10 * 2 * store.slice_nbytes((0, 0))
    monkeypatch.setenv("POROS_MOE_BOUNDARY_PREFETCH", "0")
    prefetch_neighbor(block, -1, done=True)  # turned off
    assert res.bytes_transferred == moved


def test_boundary_room_is_what_the_measured_peak_held_and_shrinks_when_it_rose(monkeypatch):
    from poros.moe import residency as rmod

    store, res = _residency(layers=40, capacity_layers=3)
    layer = res._layer_nbytes()
    res._engine._stream = object()  # as on CUDA
    stats = {"alloc": 10 * layer, "peak": 20 * layer, "rpeak": 22 * layer}
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: stats["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: stats["peak"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: stats["rpeak"])
    monkeypatch.setattr(rmod, "BOUNDARY_ALLOWANCE", layer)
    assert res.boundary_room() == 0  # the first end: measured, nothing granted
    assert res.boundary_room() == rmod.BOUNDARY_LAYERS * layer  # 20 - 10 - 1 layers, capped
    stats["alloc"] = 16 * layer
    assert res.boundary_room() == 3 * layer  # 20 - 16 - 1
    stats["peak"] += layer // 2  # the peak rose after a grant of 3: at most 3 - 1 - 1 from now
    stats["alloc"] = 10 * layer
    assert res.boundary_room() == 1 * layer
    res._capacity += layer  # the budget moved: measure again first
    assert res.boundary_room() == 0
    assert res.boundary_room() == 1 * layer


def test_the_boundary_grant_leaves_a_layer_out(monkeypatch):
    """A cache that holds all but two layers: the grant at a backward's end makes at most one
    more resident, so the next forward still misses a layer and evicts back down to the budget
    (a grant that made every layer resident would hold the run over its budget for good)."""
    from poros.moe import residency as rmod

    store, res = _residency(layers=6, capacity_layers=4)
    layer = res._layer_nbytes()
    for i in range(4):
        res.ensure(_keys(i))
    res._engine._stream = object()  # as on CUDA
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: 40 * layer)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda d=None: 40 * layer)
    monkeypatch.setattr(rmod, "BOUNDARY_ALLOWANCE", layer)
    assert res.boundary_room() == 0  # the first end: measured
    assert res.boundary_room() == 1 * layer
