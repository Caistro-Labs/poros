"""A dense model's streamed blocks kept on the GPU after update 1 (RunCompute._keep_dense_blocks):
how many, which, and when; the room (RunCompute._dense_room) is faked here."""

from __future__ import annotations

import contextlib
import types

import pytest

torch = pytest.importorskip("torch")


class _Blocks:
    def __init__(self, n: int, nbytes: int) -> None:
        self.blocks, self.num_blocks = [types.SimpleNamespace(block_id=b) for b in range(n)], n
        self._cpu_weight_store = {b: {"w": torch.empty(nbytes, dtype=torch.uint8)}
                                  for b in range(n)}
        self.ssd_store = None
        self.kept: list = []

    def block_bytes(self):
        return self._cpu_weight_store[0]["w"].numel()

    def release_block(self, block):
        pass

    def get_block_modules(self, block):
        return [None]

    def keep_resident(self, ids, device):
        self.kept.append(list(ids))
        return len(ids)

    def stream_again(self, ids):
        self.back = getattr(self, "back", []) + list(ids)
        return len(ids) * self._cpu_weight_store[0]["w"].numel()


def _compute(monkeypatch, room: int, blocks: int = 8, nbytes: int = 100):
    from poros.core.fused import frozen_keep
    from poros.train.compute import RunCompute

    resize = frozen_keep.FrozenKeep.resize  # the buffer on the CPU here
    monkeypatch.setattr(frozen_keep.FrozenKeep, "resize",
                        lambda self, n, device, slot=0: resize(self, n, torch.device("cpu"), slot))

    seen = {}

    def dense_room(self, longer):
        seen["longer"] = longer
        return room

    monkeypatch.setattr(frozen_keep.FrozenKeep, "measure",
                        lambda self, *a: setattr(self, "costs", (2470.0, 216.0)))
    monkeypatch.setattr(RunCompute, "_dense_room", dense_room)
    monkeypatch.setattr(RunCompute, "_keep_room", dense_room)
    text = {"hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2,
            "intermediate_size": 16}
    config = types.SimpleNamespace(to_dict=lambda: text)
    cfg = types.SimpleNamespace(path="efficient", per_device_batch_size=1,
                                gradient_accumulation_steps=4, max_seq_length=64, block_size=1,
                                ran_compute=None, compute_reason=None, nf4_dequant_cache_mb=0)
    t = types.SimpleNamespace(device=torch.device("cuda"), _metal=False, config=cfg,
                              _boundary_offload=None,
                              model=types.SimpleNamespace(config=config, modules=lambda: iter(())),
                              block_manager=_Blocks(blocks, nbytes))
    c = RunCompute(t)
    c.vram_budget = 1 << 30
    return c, t, seen


def test_update_one_sizes_the_kept_blocks_after_its_step(monkeypatch):
    c, t, seen = _compute(monkeypatch, room=350)
    c.dense_update([(1, 32)] * 4)
    assert t.block_manager.kept == []  # not before the optimizer step
    c.stepped()
    assert t.block_manager.kept == [[1, 4, 7]]  # 3 of 8, spread evenly
    assert t.config.ran_compute["resident_blocks_kept"] == 3
    assert seen["longer"] > 0  # an update at the full shape (4 x 64 tokens) holds more
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    assert t.block_manager.kept == [[1, 4, 7]]  # sized once


def test_a_sequential_update_sizes_from_its_passes(monkeypatch):
    c, t, _ = _compute(monkeypatch, room=10_000)
    for _ in range(4):
        c.dense_pass((1, 64))
    c.dense_update()
    c.stepped()
    assert t.block_manager.kept == [list(range(8))]


def test_a_first_update_of_fewer_micro_batches_leaves_room_for_the_rest(monkeypatch):
    """One row, then four (a small data set, or poros.Run's caller): each later one's block inputs
    stay on the GPU (path fast), so the kept blocks are sized beside all of them."""
    longer = []
    for n in (1, 4):
        c, t, seen = _compute(monkeypatch, room=350)
        t.config.path = "fast"
        c.dense_update([(1, 64)] * n)
        c.stepped()
        longer.append(seen["longer"])
        assert c._dense_full == [(1, 64)] * 4
    assert longer[0] > longer[1] == 0


@pytest.mark.parametrize("why", ["no room", "switched off", "no budget"])
def test_nothing_kept(monkeypatch, why):
    c, t, _ = _compute(monkeypatch, room=-5 if why == "no room" else 10_000)
    if why == "switched off":
        monkeypatch.setenv("POROS_KEEP_BLOCKS", "0")
    if why == "no budget":
        c.vram_budget = None
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    assert t.block_manager.kept in ([], [[]])
    assert not (t.config.ran_compute or {}).get("resident_blocks_kept")


def test_the_efficient_path_takes_one_blocks_dequantized_weights_first(monkeypatch):
    """nf4_dequant_cache_mb unset on the efficient path: one block's dequantized weights for all
    its micro-batches come out of the room first, then the blocks."""
    from poros.train.compute import RunCompute

    c, t, _ = _compute(monkeypatch, room=(1 << 20) + 350)
    t.config.nf4_dequant_cache_mb = None
    t._auto_cache_mb = 0
    monkeypatch.setattr(RunCompute, "_block_dequant_mb", lambda self: 1)
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    assert t._auto_cache_mb == 1 and t.block_manager.kept == [[1, 4, 7]]
    assert "dequantized weights" in t.config.ran_compute["resident_blocks_reason"]


def test_the_full_shape_is_the_datas_longest_row_where_it_is_known(monkeypatch):
    """A recipe run's data says its longest row (data_longest): the kept blocks are sized beside
    an update at that length, not at max_seq_length's; never past max_seq_length."""
    longer, why = {}, {}
    for longest in (None, 40, 500):
        c, t, seen = _compute(monkeypatch, room=350)
        c.data_longest(longest)
        c.dense_update([(1, 32)] * 4)
        c.stepped()
        longer[longest], why[longest] = seen["longer"], t.config.ran_compute[
            "resident_blocks_reason"]
    assert 0 < longer[40] < longer[None] == longer[500]
    assert "longest row is 40 tokens" in why[40] and "longest" not in why[500]


def test_a_pass_longer_than_the_kept_blocks_were_sized_beside_streams_them_again(monkeypatch):
    c, t, _ = _compute(monkeypatch, room=350)
    c.data_longest(32)
    c.dense_update([(1, 32)] * 4)
    c.stepped()
    assert t.block_manager.kept == [[1, 4, 7]]
    c.dense_fits([(1, 32)] * 4)  # no longer: nothing moves
    assert getattr(t.block_manager, "back", []) == []
    c.dense_pass((1, 64))  # a sequential pass past the data's longest row
    back = t.block_manager.back
    assert back and back == [7, 4, 1][:len(back)]  # the last kept first
    assert t.config.ran_compute["resident_blocks_kept"] == 3 - len(back)
    assert "streamed again" in t.config.ran_compute["resident_blocks_reason"]
    before = list(back)
    c.dense_fits([(1, 64)] * 4)  # sized beside it now: nothing more moves
    assert t.block_manager.back == before


# -- the forward pass's values kept for the rematerialization (poros.core.fused.frozen_keep) -------


def _glimmer(layers=4, hidden=8, mid=16):
    """A module tree with a Muse Glimmer layer's names, marked as the fused install marks it."""
    from poros.core.fused import frozen_keep

    def lora(k, n):
        m = torch.nn.Module()
        m.base_layer, m.active_adapters = torch.nn.Linear(k, n, bias=False), ["default"]
        m.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(k, 16, bias=False)})
        return m

    out = torch.nn.ModuleList()
    for _ in range(layers):
        m = torch.nn.Module()
        m.self_attn, m.mlp = torch.nn.Module(), torch.nn.Module()
        a, f = m.self_attn, m.mlp
        a.head_dim = 4
        a.q_proj, a.k_proj, a.v_proj = lora(hidden, 8), lora(hidden, 4), lora(hidden, 4)
        a.gate_proj, a.o_proj = lora(hidden, 8), lora(8, hidden)
        f.gate_proj, f.up_proj, f.down_proj = (lora(hidden, mid), lora(hidden, mid),
                                               lora(mid, hidden))
        m.post_feedforward_layernorm = torch.nn.Module()
        out.append(m)
    frozen_keep.mark(list(out))
    return out


def _with_layers(monkeypatch, room, nbytes):
    c, t, _ = _compute(monkeypatch, room=room, nbytes=nbytes)
    layers = _glimmer()
    t.model.modules = layers.modules
    c.glimmer_two_passes = True  # RunCompute.two_passes' answer
    return c, t


# a token's bytes by rank: the down linear's, the eight A products and the last norm's scale; the
# MLP's gate and up; the attention's linears'; the attention's; o's
SIZE = [2 * 8 + 4 * 8 * 16 + 4, 2 * 2 * 16, 2 * (2 * 8 + 2 * 4), 4 * (8 + 2), 2 * 8]


def test_the_plan_keeps_rank_by_rank_from_the_last_layer_down():
    from poros.core.fused import frozen_keep

    layers = _glimmer()
    keep, spare = frozen_keep.FrozenKeep(0, layers), 4 * frozen_keep.SLACK
    assert keep.size == [[(SIZE[0], 0), (SIZE[1], 0), (SIZE[2], 0), (0, SIZE[3]),
                          (SIZE[4], 0)]] * 4
    assert keep.need(10) == 10 * 4 * sum(SIZE) + spare
    assert keep.plan((10, 64)) == 0 and keep.first == [4] * 5
    keep.budget = 10 * (4 * SIZE[0] + SIZE[1]) + 9 + spare
    assert keep.plan((10, 64)) == keep.budget - 9 - spare and keep.first == [0, 3, 4, 4, 4]
    keep.budget = 10 * 4 * sum(SIZE[:3]) + 64 * SIZE[3] + spare
    keep.plan((10, 64))
    assert keep.first == [0, 0, 0, 3, 4]  # the attention's with the padding's rows
    keep.plan((10, 64), 100)  # short rows: o's with the others, the attention's computed again
    assert keep.first == [0, 0, 0, 4, 0]
    assert keep.need(10, 100) == 10 * 4 * (sum(SIZE) - SIZE[3]) + spare


def test_values_and_held_blocks_share_the_buffer():
    """The forward's values from the start of the buffer, the blocks a backward ends with (not the
    last, which waits for it from the forward) where they were: a block's place is never written
    before the next forward has passed the block."""
    from poros.core.fused import frozen_keep

    layers, w = _glimmer(), 120_000
    keep = frozen_keep.FrozenKeep(0, layers, block=w)
    keep.resize(320_000 + 4 * frozen_keep.SLACK, torch.device("cpu"))
    owner = [m.mlp.gate_proj.base_layer for m in layers]
    left = {}

    def forward(tokens):
        was = list(keep.blocks)
        keep.plan((tokens, tokens))
        for b in range(4):
            if b in keep.blocks:
                assert bool((left[b] == b).all())
            with keep.scope(0, "keep"):
                frozen_keep.put(owner[b], torch.full((tokens, 16), float(b), dtype=torch.bfloat16))
            keep.passed(b)
        assert keep.blocks == []
        return was

    def backward(tokens):
        keep.begin_backward()
        for b in reversed(range(4)):
            with keep.scope(0, "use"):
                t = frozen_keep.take(owner[b], tokens)
                assert t.shape == (tokens, 16) and bool((t == b).all())
            left[b] = keep.hold(b)
            if left[b] is not None:
                left[b].fill_(b)
        keep.clear()

    for tokens, held in ((3, []), (7, [2, 1, 0]), (108, [2, 1, 0]), (3, None)):
        was = forward(tokens)
        assert held is None or was == held
        backward(tokens)
    assert frozen_keep.take(owner[0], 1) is None


class _Host:
    """BoundaryOffload's ``send`` and ``fetch_into``, at once; ``refuses`` from its nth copy on."""

    def __init__(self, refuses=99):
        self.sent, self.refuses = [], refuses

    def send(self, t):
        if len(self.sent) >= self.refuses:
            return None
        self.sent.append(t.clone())
        return self.sent[-1], None

    def fetch_into(self, place, out):
        out.copy_(place)


@pytest.mark.parametrize("refuses", [0, 1, 99])
def test_values_without_room_wait_in_host_ram(refuses):
    """What the buffer does not hold goes down after its layer's forward and comes back before its
    rematerialization, through two slots: each value read is the one kept, and none is where the
    host's share or the host itself says no."""
    from poros.core.fused import frozen_keep

    layers, tokens = _glimmer(6), 50
    names = [("q_proj", 8), ("k_proj", 4), ("v_proj", 4), ("gate_proj", 8), ("o_proj", 8)]
    keep, host = frozen_keep.FrozenKeep(0, layers), _Host(refuses)

    def up(n):
        return -(-n // frozen_keep.ALIGN) * frozen_keep.ALIGN

    gpu = up(6 * tokens * sum(SIZE[:2]) + 6 * frozen_keep.SLACK)
    slot = up(tokens * sum(SIZE[2:]) + frozen_keep.SLACK)
    keep.resize(gpu + 2 * slot, torch.device("cpu"), slot)
    assert (keep.budget, keep.slot) == (gpu, slot)
    keep.resize(gpu + 2 * slot + 99, torch.device("cpu"), slot + 7)  # every address stays aligned
    assert (keep.budget, keep.slot) == (gpu, slot)
    keep.input = 1 << 20
    keep.plan((tokens, tokens))
    assert keep.sent == {}  # all the update's rows at once: the host holds their inputs already
    keep.rest = tokens
    keep.plan((tokens, tokens))
    assert keep.sent == {i: [2, 3, 4] for i in range(6)} and keep.first == [0, 0, 6, 6, 6]
    assert keep.need(tokens) > gpu

    def value(layer, i, width):
        return torch.full((tokens, width), float(8 * layer + i), dtype=torch.bfloat16)

    for i, layer in enumerate(layers):
        with keep.scope(0, "keep"):
            for j, (name, width) in enumerate(names):
                frozen_keep.put(getattr(layer.self_attn, name).base_layer, value(i, j, width))
        keep.send(i, host)
    assert len(host.sent) == min(refuses, 4)  # the last two layers' stay in their slots
    keep.begin_backward()
    for i in reversed(range(6)):
        keep.fetch(i - 1, host)
        with keep.scope(0, "use"):
            for j, (name, width) in enumerate(names):
                t = frozen_keep.take(getattr(layers[i].self_attn, name).base_layer, tokens)
                if i < min(refuses, 4) or i > 3:
                    assert torch.equal(t, value(i, j, width))
                else:
                    assert t is None
    assert (keep.input == 0) == (refuses < 4)


def _slotted(layers=6, tokens=50):
    """A store whose o outputs alone wait in host RAM, and a layer's pass over its own."""
    from poros.core.fused import frozen_keep

    modules = _glimmer(layers)
    keep, slot = frozen_keep.FrozenKeep(0, modules), 1 << 17
    keep.resize(3 * slot, torch.device("cpu"), 0)
    keep.slot, keep.budget = slot, slot
    keep.buffer, keep.ring = torch.empty(slot, dtype=torch.uint8), torch.empty(
        2 * slot, dtype=torch.uint8)
    keep.input, keep.rest = 1 << 20, tokens
    keep.plan((tokens, tokens))
    assert keep.first == [6] * 5 and 4 in keep.sent[0]

    def o(i, mode, value=None):
        base = modules[i].self_attn.o_proj.base_layer
        with keep.scope(0, mode):
            if value is None:
                return frozen_keep.take(base, tokens)
            frozen_keep.put(base, torch.full((tokens, 8), float(value), dtype=torch.bfloat16))

    return keep, o


def test_a_value_is_read_by_the_layer_it_was_kept_for_or_the_run_stops():
    """A driver that counts blocks otherwise than the marks count layers would read another layer's
    values, of the same shape: nothing would say so but the gradients."""
    keep, o = _slotted()
    host = _Host(99)
    for i in range(6):
        o(i, "keep", i)
        keep.send(i + 1, host)  # its number is one off: nothing goes to the host
    with pytest.raises(RuntimeError, match="layer 3"):
        o(3, "use")  # layer 5 wrote over it
    keep, o = _slotted()
    for i in range(6):
        o(i, "keep", i)
        keep.send(i, host)
    keep.begin_backward()
    assert float(o(5, "use")[0, 0]) == 5
    with pytest.raises(RuntimeError, match="layer 3"):
        o(3, "use")  # never fetched
    keep, o = _slotted()
    keep.resize(1 << 20, torch.device("cpu"))
    keep.plan((50, 50))
    for i in range(6):
        o(i, "keep", i)
    keep.hold(4)
    assert float(o(3, "use")[0, 0]) == 3
    with pytest.raises(RuntimeError, match="layer 4"):
        o(4, "use")  # past its backward: the room is a block's now


def test_a_value_nobody_read_is_gone_with_its_pass():
    """The next group of micro-batches counts from 0 again: one it did not keep itself must not be
    the last group's."""
    keep, o = _slotted()
    keep.resize(1 << 20, torch.device("cpu"))
    keep.plan((50, 50))
    for i in range(6):
        o(i, "keep", i)
    keep.begin_backward()
    for i in reversed(range(1, 6)):
        assert float(o(i, "use")[0, 0]) == i
        keep.hold(i)
    keep.plan((50, 50))  # layer 0's was never asked for
    assert o(0, "use") is None and not keep.held and keep.top == 0
    o(5, "keep", 5)
    assert float(o(5, "use")[0, 0]) == 5  # and the backward's rooms are its own again


def test_every_wrong_read_of_a_model_with_lora_on_its_last_layers_stops():
    """What the driver did before it asked which runs keep values: 6 marked layers, its own numbers
    4 on. The first value another layer wrote over raises; the ones before it are right."""
    keep, o = _slotted()
    host, right = _Host(99), []
    for i in range(6):
        o(i, "keep", i)
        keep.send(i + 4, host)
    keep.begin_backward()
    with pytest.raises(RuntimeError, match="layer 3"):
        for i in reversed(range(6)):
            keep.fetch(i + 3, host)
            assert float(o(i, "use")[0, 0]) == i
            right.append(i)
    assert right == [5, 4]


def test_a_refused_copy_leaves_nothing_for_the_next_span():
    """POROS_PIN_BUDGET=0, or a container's low memlock limit: the span after the refused one has
    nothing to send and must not look for what the refused one held."""
    keep, o = _slotted()
    keep.sent, host = {0: [4]}, _Host(0)  # an early layer's alone
    for _ in range(3):  # spans
        for i in range(6):
            o(i, "keep", i)
            keep.send(i, host)
        assert not keep.held
        keep.plan((50, 50))
        assert keep.sent == {}


def test_fewer_micro_batches_at_a_time_where_their_values_then_fit():
    """Muse Glimmer 30B's widths: long rows go one at a time where the budget holds one's values
    and not all of them; short ones (whose copies would wait), an ample budget or none do not."""
    from poros.core.fused import frozen_keep

    keep = frozen_keep.FrozenKeep(0, _glimmer())
    keep.layers, gib = 52, 2**30
    keep.size = [[(13380, 0), (79872, 0), (17408, 0), (0, 16512), (13312, 0)]] * 52
    keep.share, keep.block = [0.275, 0.549, 0.12, 0.0, 0.056], 244 << 20
    fast, slow = (2470.0, 216.0), (7400.0, 216.0)  # a block's copy on PCIe 4.0 x16, and x4
    for budget, tokens, costs, spans in (
            (8, [1725] * 4, fast, [1, 1, 1, 1]), (0, [1725] * 4, fast, [4]),
            (8, [408] * 4, fast, [4]), (80, [1725] * 4, fast, [4]), (8, [1725], fast, [1]),
            (8, [2000, 2000, 300, 300], fast, [1, 3]), (8, [1725] * 4, slow, [4])):
        keep.budget, keep.costs = budget * gib, costs
        got = keep.spans(tokens)
        assert [g for s in got for g in s] == list(range(len(tokens)))  # in order
        assert [len(s) for s in got] == spans, (budget, tokens)


def test_update_1_runs_as_the_ones_that_keep_values_will(monkeypatch):
    """Before the kept values have their room, the micro-batches already go forward and back in the
    groups they are expected to then (so host RAM never holds more of their block inputs), keeping
    nothing; no room to come, all together."""
    from poros.train.compute import RunCompute

    c, t = _with_layers(monkeypatch, room=600_000, nbytes=5_000)
    monkeypatch.setattr(RunCompute, "_measure", lambda self, keep: setattr(keep, "costs", (1, 1)))
    shapes = [(1, 128)] * 4
    assert c.dense_spans(shapes) == [range(4)] and getattr(t, "_frozen_keep", None) is None
    c._keep_expected = 600_000
    assert c.dense_spans(shapes) == [range(g, g + 1) for g in range(4)]
    assert t._frozen_keep.buffer is None and c._dense_group == [(1, 128)]
    c.dense_update(shapes)
    c.stepped()
    assert t._frozen_keep.buffer.numel() == t._frozen_keep.budget > 0
    assert c.dense_spans(shapes) == [range(g, g + 1) for g in range(4)]


def test_a_larger_update_takes_the_kept_values_room_back_first(monkeypatch):
    """No block kept, all the room granted to the forward pass's values: a longer update gets what
    it adds from their budget."""
    c, t = _with_layers(monkeypatch, room=20_480, nbytes=50_000)
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    granted = t._frozen_keep.budget
    assert granted == t._frozen_keep.buffer.numel() == 20_480 and c._dense_kept == 0
    c.dense_fits([(1, 64)] * 4)  # no longer: nothing moves
    assert t._frozen_keep.budget == granted
    c.dense_fits([(1, 4096)] * 4)
    assert t._frozen_keep.budget == 0 and t.config.ran_compute["frozen_kept_gib"] == 0


def test_the_last_blocks_stay_for_what_longer_updates_add_to_host_ram(monkeypatch):
    """Block inputs wait in host RAM: what the longest update's take past what update 1 locked, as
    many of the last blocks give back by staying on the GPU, before the values get their room."""
    from poros.core.fused import frozen_keep

    c, t = _with_layers(monkeypatch, room=1_000_000, nbytes=5_000)
    whole = 4 * 64 * 8 * 4 * 8  # micro-batches x tokens x hidden x 4 bytes x blocks
    t._boundary_offload = types.SimpleNamespace(shrink=lambda n: n - (whole - 11_000))
    c.dense_update([(1, 32)] * 4)
    c.stepped()
    assert t.block_manager.kept[0][:3] == [5, 6, 7]  # 11,000 bytes, in blocks of 5,000
    assert t._frozen_keep.budget == 4 * 4 * 64 * (sum(SIZE) - SIZE[3]) + 4 * frozen_keep.SLACK


def test_no_more_last_blocks_than_the_model_has(monkeypatch):
    """A large card, long rows after a short update 1: more to give back than eight blocks hold."""
    c, t = _with_layers(monkeypatch, room=1_000_000, nbytes=5_000)
    t._boundary_offload = types.SimpleNamespace(shrink=lambda n: 11 * 5_000)
    c.dense_update([(1, 32)] * 4)
    c.stepped()
    assert c._dense_kept == 8 and "first 8 last blocks" in t.config.ran_compute[
        "resident_blocks_reason"]


@pytest.mark.parametrize("why", ["sequential", "block-major off", "not proven", "off"])
def test_no_room_for_values_nothing_will_keep(monkeypatch, why):
    """Only block-major's two passes keep them, and only where the run takes the ones proven to
    (RunCompute.two_passes): elsewhere the room is the blocks'."""
    c, t = _with_layers(monkeypatch, room=20_000, nbytes=5_000)
    if why == "not proven":
        c.glimmer_two_passes = False
    if why == "sequential":
        t.config.path = "sequential"
    if why == "off":
        monkeypatch.setenv("POROS_FROZEN_KEEP", "0")
    t._block_major_off = why == "block-major off"
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    assert getattr(t, "_frozen_keep", None) is None and c._dense_kept == 4
    assert "frozen_kept_gib" not in t.config.ran_compute


def test_an_interrupted_update_and_close_let_the_kept_values_go(monkeypatch):
    """Gigabytes of the GPU's memory: gone when an update fails half way, and with close()."""
    from poros.core.fused import frozen_keep
    from poros.train import block_major, trainer

    layers = _glimmer()
    keep = frozen_keep.FrozenKeep(1 << 20, layers)
    keep.resize(1 << 20, torch.device("cpu"))
    keep.held[(0, "out", 0)] = torch.zeros(4)

    def stopped(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(block_major, "_drive", stopped)
    monkeypatch.setattr(block_major, "_packs", lambda *a: False)
    monkeypatch.setattr(block_major, "_land_head_upload", lambda t: None)
    monkeypatch.setattr(block_major, "_moe_scope", lambda *a: contextlib.nullcontext(False))
    monkeypatch.setattr(block_major, "_hf_checkpointing_off", lambda m: contextlib.nullcontext())
    t = types.SimpleNamespace(model=object(), _frozen_keep=keep,
                              compute=types.SimpleNamespace(dense_fits=lambda s: None))
    rng = types.SimpleNamespace(rewind=lambda: None, finish=lambda: None)
    with pytest.raises(KeyboardInterrupt):
        block_major.update(t, [{"input_ids": torch.zeros(1, 4)}], rng)
    assert not keep.held and keep.top == 0
    assert "_frozen_keep" in trainer.PorosTrainer._CLOSE_NONE


# -- the down linears' kept outputs (Muse Glimmer: poros.core.fused.down_keep) ---------------------


def _with_mlps(monkeypatch, room, nbytes, **mlp):
    c, t, _ = _compute(monkeypatch, room=room, nbytes=nbytes)
    mlps = [types.SimpleNamespace(**{"_poros_keep_down": True, "_poros_orig_forward": 1, **mlp})
            for _ in range(4)]
    for m in mlps:
        for k in [k for k, v in vars(m).items() if v is None]:
            delattr(m, k)
    t.model.modules = lambda: iter(mlps)
    return c, t


def test_a_larger_update_takes_the_down_outputs_room_back_first(monkeypatch):
    """No block kept, all the room granted to the down outputs (Muse Glimmer at 2,048 tokens): a
    longer update still gets what it adds, from their budget."""
    c, t = _with_mlps(monkeypatch, room=20_000, nbytes=5_000)
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    granted = t._down_keep.budget
    assert granted == 4 * 8 * 2 * 256 and c._dense_kept == 0
    c.dense_fits([(1, 64)] * 4)  # no longer: nothing moves
    assert t._down_keep.budget == granted
    c.dense_fits([(1, 4096)] * 4)
    assert t._down_keep.budget == 0 and t.config.ran_compute["down_kept_gib"] == 0


@pytest.mark.parametrize("why", ["sequential", "block-major off", "not fused"])
def test_no_room_for_down_outputs_nothing_will_keep(monkeypatch, why):
    """Only block-major's two passes keep them, and only the fused MLP: elsewhere the room is the
    blocks'."""
    c, t = _with_mlps(monkeypatch, room=20_000, nbytes=5_000,
                      **({"_poros_orig_forward": None} if why == "not fused" else {}))
    if why == "sequential":
        t.config.path = "sequential"
    t._block_major_off = why == "block-major off"
    c.dense_update([(1, 64)] * 4)
    c.stepped()
    assert getattr(t, "_down_keep", None) is None and c._dense_kept == 4
    assert "down_kept_gib" not in t.config.ran_compute


def test_an_interrupted_update_and_close_let_the_down_outputs_go(monkeypatch):
    """Gigabytes of the GPU's memory: gone when an update fails half way, and with close()."""
    from poros.core.fused import down_keep
    from poros.train import block_major, trainer

    keep = down_keep.DownKeep(1 << 20)
    keep.put(torch.nn.Module(), 0, torch.zeros(4))

    def stopped(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(block_major, "_drive", stopped)
    monkeypatch.setattr(block_major, "_packs", lambda *a: False)
    monkeypatch.setattr(block_major, "_land_head_upload", lambda t: None)
    monkeypatch.setattr(block_major, "_moe_scope", lambda *a: contextlib.nullcontext(False))
    monkeypatch.setattr(block_major, "_hf_checkpointing_off", lambda m: contextlib.nullcontext())
    t = types.SimpleNamespace(model=object(), _down_keep=keep,
                              compute=types.SimpleNamespace(dense_fits=lambda s: None))
    rng = types.SimpleNamespace(rewind=lambda: None, finish=lambda: None)
    with pytest.raises(KeyboardInterrupt):
        block_major.update(t, [{"input_ids": torch.zeros(1, 4)}], rng)
    assert not keep.held and keep.bytes == 0
    assert "_down_keep" in trainer.PorosTrainer._CLOSE_NONE


# -- which runs take Muse Glimmer's own two passes (RunCompute.two_passes) -------------------------


def _decided(refuse: str = "", **settings):
    """The decision for a run of four Muse Glimmer layers with ``settings``; ``refuse``: what of
    the model is unlike the runs it is proven for."""
    import bitsandbytes as bnb

    from poros.core import fused
    from poros.core.config import PorosConfig
    from poros.train.compute import RunCompute

    layers = _glimmer()
    for layer in layers:
        layer.__class__ = type("MuseGlimmerTextDecoderLayer", (torch.nn.Module,), {})
        layer._poros_orig_forward = layer.mlp._poros_orig_forward = None
        for m in [m for m in layer.modules() if hasattr(m, "base_layer")]:
            base = m.base_layer
            m.base_layer = bnb.nn.Linear4bit(base.in_features, base.out_features, bias=False,
                                             compute_dtype=torch.bfloat16, device="meta")
    last = layers[-1]
    if refuse == "a layer without LoRA":
        last.mlp.down_proj = last.mlp.down_proj.base_layer
    if refuse == "another rank in one layer":
        last.self_attn.q_proj.lora_A["default"] = torch.nn.Linear(8, 32, bias=False)
    if refuse == "fp16 linears":
        last.mlp.down_proj.base_layer.compute_dtype = torch.float16
    if refuse == "pinned GEMMs":
        layers[0]._poros_fixed = True
    cfg = PorosConfig(model_name_or_path="m", **{"block_size": 1, "lora_dropout": 0.0, **settings})
    t = types.SimpleNamespace(
        model=layers, config=cfg, device=torch.device("cuda"),
        block_manager=types.SimpleNamespace(num_blocks=2 if refuse == "blocks" else 4))
    c = RunCompute(t)
    c._keep_expected = 1
    c.two_passes()
    assert (c._keep_expected == 1) is c.glimmer_two_passes
    return c.glimmer_two_passes, layers, fused


def _lora_modules(monkeypatch):
    monkeypatch.setattr("poros.core.fused._static_ok", lambda m: hasattr(m, "base_layer"))
    monkeypatch.setattr("poros.core.fused._adapter", lambda m: "default" if hasattr(
        m, "base_layer") else None)


def test_the_two_passes_run_where_they_are_proven(monkeypatch):
    from poros.core.fused import frozen_keep

    _lora_modules(monkeypatch)
    on, layers, fused = _decided()
    assert on and all(m._poros_two_passes and not m.mlp._poros_keep_down for m in layers)
    assert [frozen_keep.mark_of(o).layer for o in frozen_keep.owners(layers[3])] == [3] * 16
    fused.two_passes(list(layers), False)
    assert not frozen_keep.owners(layers) and layers[0].mlp._poros_keep_down


@pytest.mark.parametrize("refuse,settings", [
    ("a layer without LoRA", {}), ("another rank in one layer", {}), ("fp16 linears", {}),
    ("pinned GEMMs", {}), ("blocks", {}), ("", {"block_size": 2}), ("", {"lora_dropout": 0.05}),
    ("", {"resident_blocks": 4}), ("", {"torch_dtype": "float16"}), ("", {"precision": "fast"}),
    ("", {"store": "ssd", "store_path": "/ssd"}),
    ("", {"lora_target_modules": ["q_proj", "v_proj"]}),
    ("", {"lora_target_modules": r".*self_attn\..*_proj"})])
def test_every_other_run_keeps_the_down_outputs_alone(monkeypatch, refuse, settings):
    from poros.core.fused import frozen_keep

    _lora_modules(monkeypatch)
    on, layers, fused = _decided(refuse, **settings)
    assert on is False and not frozen_keep.owners(layers)
    assert all(not m._poros_two_passes and m.mlp._poros_keep_down for m in layers)


@pytest.mark.parametrize("own", [True, False])
def test_a_callers_loss_runs_an_update_whole(own):
    """It may draw random numbers, which stops the update for the sequential loop: before any
    group of its micro-batches has gone back and left its gradients to be counted twice."""
    from poros import losses
    from poros.train import block_major, run

    def mine(lp, batch):
        return losses.cross_entropy(lp, batch)

    heads = [run._Head(None, None, [0], 1.0, losses.get("cross_entropy") if own else mine, {}, [])
             for _ in range(4)]
    spans = [range(g, g + 1) for g in range(4)]
    t = types.SimpleNamespace(config=None, _packed_micro_batches=False,
                              compute=types.SimpleNamespace(dense_spans=lambda shapes: spans))
    batches = [{"input_ids": torch.zeros(1, 8)}] * 4
    assert block_major._spans(t, batches, heads) == (spans if own else [range(4)])
    assert block_major._spans(t, batches) == spans  # the classic loop's


def test_a_bitsandbytes_without_the_4_bit_kernel_has_none(monkeypatch):
    """0.46 to 0.49, which the package allows."""
    import sys

    from poros.core.nf4_cache import own_kernel

    cuda = pytest.importorskip("bitsandbytes.backends.cuda")
    without = types.ModuleType("bitsandbytes.backends.cuda.ops")
    monkeypatch.setitem(sys.modules, without.__name__, without)
    monkeypatch.setattr(cuda, "ops", without, raising=False)
    assert own_kernel(None, 64) is False


def test_path_fast_takes_an_update_whole():
    """Its micro-batches' block inputs all wait on the GPU, so the kept values are sized beside
    those of the whole update, and a later one of more rows gives room back first."""
    from poros.train import block_major

    spans = [range(g, g + 1) for g in range(4)]
    for path, want in (("efficient", spans), ("fast", [range(4)])):
        t = types.SimpleNamespace(
            config=types.SimpleNamespace(path=path, lora_dropout=0.0), _packed_micro_batches=False,
            compute=types.SimpleNamespace(dense_spans=lambda shapes: spans))
        assert block_major._spans(t, [{"input_ids": torch.zeros(1, 8)}] * 4) == want


@pytest.mark.parametrize("spans_done", [0, 1])
def test_a_draw_after_a_group_went_back_breaks_the_update(monkeypatch, spans_done):
    """Its gradients are there: the update is not run again on top of them, whatever the loss is
    called; before that it runs again sequentially. Either way the next one is sequential."""
    from poros.core.sequential_rng import UnknownDraw
    from poros.train import block_major

    ran = []

    def drive(trainer, batches, *a, **k):
        if len(ran) == spans_done:
            raise UnknownDraw("a test's")
        ran.append(batches)
        return [torch.zeros(())]

    monkeypatch.setattr(block_major, "_drive", drive)
    monkeypatch.setattr(block_major, "_packs", lambda *a: False)
    monkeypatch.setattr(block_major, "_spans", lambda *a: [range(0, 1), range(1, 2)])
    monkeypatch.setattr(block_major, "_land_head_upload", lambda t: None)
    monkeypatch.setattr(block_major, "_moe_scope", lambda *a: contextlib.nullcontext(False))
    monkeypatch.setattr(block_major, "_hf_checkpointing_off", lambda m: contextlib.nullcontext())
    t = types.SimpleNamespace(model=object(), head=types.SimpleNamespace(weight_device=1),
                              compute=types.SimpleNamespace(dense_fits=lambda s: None))
    rewound = []
    rng = types.SimpleNamespace(rewind=lambda: rewound.append(1), finish=lambda: None)
    batches = [{"input_ids": torch.zeros(1, 4)}] * 2
    if spans_done:
        with pytest.raises(UnknownDraw):
            block_major.update(t, batches, rng)
    else:
        assert block_major.update(t, batches, rng) is None
    assert rewound == [1] and t._block_major_off


def test_a_checkpoint_that_changes_the_answer_leaves_nothing_to_read():
    """run.load of a checkpoint of precision fast after some steps: the room the two passes had
    stays taken, but no layer keeps a value there any more, so none can be read."""
    from poros.core import fused
    from poros.core.fused import frozen_keep

    keep, o = _slotted()
    keep.resize(1 << 20, torch.device("cpu"))
    keep.plan((50, 50))
    o(5, "keep", 5)
    assert o(5, "use") is not None
    modules = _glimmer(2)
    fused.two_passes(list(modules), False)
    with keep.scope(0, "keep"):
        m = modules[1].self_attn.o_proj.base_layer
        assert frozen_keep.dest(m, 50) is None
    with keep.scope(0, "use"):
        assert frozen_keep.take(m, 50) is None
