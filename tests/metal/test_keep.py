"""What a dense run keeps on the device (poros.metal.keep), and the head read once an update
(poros.metal.chunked._OneReadLogprob), on the CPU: a tiny random Muse Glimmer through the Mac path.
Where bytes and products come from may change; what the run computes may not."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("accelerate")

from poros import metal  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from poros.metal import chunked, keep, longrow, pack, table  # noqa: E402
from poros.metal.head import ChunkedHead, FileRows  # noqa: E402
from poros.metal.nf4 import Nf4Linear  # noqa: E402
from tests.metal import families as fam  # noqa: E402
from tests.metal import test_families as tf  # noqa: E402

one_thread = tf.one_thread
GLIMMER = "meta-models/Muse-Glimmer-1.5-30B"
M4 = table.REFERENCE


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return tf._checkpoint(tmp_path_factory.mktemp("glimmer"), "muse_glimmer", tied=False)


ROOMS = {}  # a tiny run's room, by its config: the plan's for the real model


@pytest.fixture(autouse=True)
def rooms(monkeypatch):
    real = table.keep_gb
    monkeypatch.setattr(table, "keep_gb", lambda cfg, here: (
        ROOMS[id(cfg)] / 1e9 if id(cfg) in ROOMS else real(cfg, here)))
    monkeypatch.setattr(metal, "device_class", lambda: M4)
    yield
    ROOMS.clear()


def _trainer(tiny, out, room, *, store="ssd"):
    trainer = tf._trainer(tiny, out, dropout=0.05, mac_long_rows=None)
    if store == "ssd":  # a tiny run of the drive's source, whose store the RAM one packed
        from poros.metal.source import FileLayers

        trainer.block_manager.source = FileLayers(
            next((tiny.root / "store").glob("*/model.sss")), trainer.device)
    if room is not None:
        ROOMS[id(trainer.config)] = room
        keep.install(trainer)
    return trainer


def _step(tiny, trainer):
    """Loss and gradients of one micro-batch, from the same adapter and random state."""
    gen = torch.Generator().manual_seed(5)
    lora = tf._lora(trainer)
    with torch.no_grad():
        for param in lora.values():
            param.copy_(0.03 * torch.randn(param.shape, generator=gen, dtype=param.dtype))
            param.grad = None
    ids = tf._ids(tiny)
    torch.manual_seed(1)
    loss = trainer._forward_blockwise_adapter_model({"input_ids": ids, "labels": ids.clone()})
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in lora.items()}


def _same(a, b) -> bool:
    return torch.equal(a[0], b[0]) and all(torch.equal(a[1][n], b[1][n]) for n in a[1])


@pytest.fixture
def decodes(monkeypatch):
    seen, real = [], Nf4Linear.decoded
    monkeypatch.setattr(Nf4Linear, "decoded", lambda self: seen.append(self) or real(self))
    return seen


def test_kept_products_and_layers_change_no_bit(tiny, tmp_path, decodes):
    plain = _trainer(tiny, tmp_path / "a", None)
    want = _step(tiny, plain)
    matrices = sum(map(len, plain.block_manager._linears))
    assert len(decodes) == 3 * matrices  # the forward, the recompute, the backward
    for room in (0, 4000, 10**9):
        decodes.clear()
        trainer = _trainer(tiny, tmp_path / f"r{room}", room)
        assert _same(_step(tiny, trainer), want)
        said = trainer.compute.ran["mac_kept"]
        assert len(decodes) == 3 * matrices - said["products"]
        assert not any(m.kept is not None for ms in trainer.block_manager._linears for m in ms)
    assert said["products"] == matrices and said["layers"] == [0, 1, 2, 3]
    assert sorted(trainer.block_manager.source.kept) == [0, 1, 2, 3]
    ram = _trainer(tiny, tmp_path / "ram", 10**9, store="ram")
    assert _same(_step(tiny, ram), want) and "layers" not in ram.compute.ran["mac_kept"]


def test_a_product_kept_from_another_input_is_not_taken(tiny, tmp_path):
    """Two forward passes, then the backward of the first."""
    trainer = _trainer(tiny, tmp_path / "a", None)
    want = _step(tiny, trainer)
    trainer = _trainer(tiny, tmp_path / "b", 10**9)
    trainer._witness.remove()  # it holds one forward pass at a time itself
    ids = tf._ids(tiny)
    _step(tiny, trainer)
    for p in tf._lora(trainer).values():
        p.grad = None
    torch.manual_seed(1)
    first = trainer._forward_blockwise_adapter_model({"input_ids": ids, "labels": ids.clone()})
    state = torch.get_rng_state()
    other = ids.flip(1)
    trainer._forward_blockwise_adapter_model({"input_ids": other, "labels": other.clone()})
    torch.set_rng_state(state)
    first.backward()
    assert _same((first.detach(), {n: p.grad for n, p in tf._lora(trainer).items()}), want)


def test_what_is_kept_is_sized_at_the_length_the_run_has(tiny, tmp_path, monkeypatch):
    """train(seq_len=) comes after the load. A longer pass than that keeps no product."""
    trainer = _trainer(tiny, tmp_path / "a", 10**9)
    monkeypatch.setattr(table, "keep_gb", lambda cfg, here: 1e-9 * (
        cfg.max_seq_length == 32) * sum(2 * 32 * m.out_features for ms in
                                        trainer.block_manager._linears for m in ms))
    trainer.config.max_seq_length = 32
    _step(tiny, trainer)
    said = trainer.compute.ran["mac_kept"]
    assert said["products"] == said["of"] and said["layers"] == []
    linear = trainer.block_manager._linears[0][0]
    trainer.model.train()
    linear.slab, x = trainer.block_manager.source.acquire(0), torch.ones(33, linear.in_features)
    with torch.no_grad():
        for tokens, kept in ((33, False), (32, True)):
            linear.matmul(x[:tokens].to(torch.bfloat16))
            assert (linear.kept is not None) is kept


def test_a_longer_run_after_a_pass_sizes_what_it_keeps_again(tiny, tmp_path, monkeypatch):
    """evaluate(), then train(seq_len=): the first pass's layers filled the longer one's room."""
    trainer = _trainer(tiny, tmp_path / "a", 10**9)
    ids = tf._ids(tiny)
    trainer._evaluate_batches([{"input_ids": ids, "labels": ids}])
    source = trainer.block_manager.source
    assert sorted(source.kept) == [0, 1, 2, 3]
    monkeypatch.setattr(table, "keep_gb", lambda cfg, here: 1e-9 * 2 * 32 * max(
        m.out_features for m in trainer.block_manager._linears[0]) * (cfg.max_seq_length == 32))
    rows = torch.utils.data.DataLoader([{"input_ids": x, "labels": x} for x in ids.repeat(1, 2)])
    trainer.train(rows, steps=1, seq_len=32)
    said = trainer.compute.ran["mac_kept"]
    assert not source.kept and said["layers"] == [] and 0 < said["products"] < said["of"]
    assert {m.keeps for ms in trainer.block_manager._linears for m in ms} == {0, 32}
    keep.resize(trainer)  # no longer than it was sized for: nothing to do
    assert trainer.block_manager.at_first_use is None


def test_pairs_a_script_hands_over_are_counted_as_the_pass_holds_them(tiny, tmp_path, monkeypatch):
    trainer, asked = _trainer(tiny, tmp_path / "a", 10**9), []
    monkeypatch.setattr(table, "keep_gb", lambda cfg, here: asked.append(
        longrow.rows_per_pass(cfg)) or 1.0)
    trainer.compute.first_pass(2)
    ids = tf._ids(tiny).repeat(2, 1)
    trainer._evaluate_batches([{"input_ids": ids, "labels": ids}])
    assert asked == [2]
    assert {m.keeps for ms in trainer.block_manager._linears for m in ms} == {2 * 16}


def test_an_evaluation_keeps_nothing(tiny, tmp_path):
    trainer = _trainer(tiny, tmp_path / "a", 10**9)
    trainer.model.eval()
    with torch.no_grad():
        trainer._forward_eval_logits({"input_ids": tf._ids(tiny)})
    assert not any(m.kept is not None for ms in trainer.block_manager._linears for m in ms)


def test_the_memory_guard_starts_before_the_held_out_rows_first_score(tiny, tmp_path, monkeypatch):
    trainer, seen = _trainer(tiny, tmp_path / "a", None, store="ram"), []
    monkeypatch.setattr(trainer, "_start_watchdog", lambda since=None: seen.append("guard"))
    monkeypatch.setattr(trainer, "_score_held_out", lambda rows, step: seen.append(step))
    rows = torch.utils.data.DataLoader([{"input_ids": x, "labels": x} for x in tf._ids(tiny)])
    trainer.train(rows, steps=1, eval_dataset=rows)
    assert seen == ["guard", 0, 0]


def test_held_out_rows_read_each_layer_once_a_group_and_score_the_same(tiny, tmp_path):
    rows = [{"input_ids": x, "labels": x.clone()} for x in (tf._ids(tiny), tf._ids(tiny).flip(1))]
    seen = {}
    for room in (None, 0):
        trainer = _trainer(tiny, tmp_path / f"r{room}", room)
        seen[room] = trainer._evaluate_batches(rows), trainer.block_manager.source.stats["reads"]
    layers = trainer.block_manager.num_layers
    assert seen[None][0] == seen[0][0] and seen[None][1] == 2 * seen[0][1] == 2 * layers


def test_layers_are_kept_at_the_first_block_and_a_fallback_is_recorded(tiny, tmp_path, monkeypatch):
    """After a resume has read its checkpoint, never beside it."""
    trainer = _trainer(tiny, tmp_path / "a", 10**9)
    source = trainer.block_manager.source
    assert "mac_kept" not in trainer.compute.ran and not source.kept
    monkeypatch.setattr(source, "keep", lambda layers: setattr(source, "fallback_reason", "full")
                        or [])
    _step(tiny, trainer)
    assert trainer.compute.ran["mac_kept"]["layers"] == []
    assert trainer.compute.ran["mac_kept"]["fallback"] == "full"


def test_the_widest_inputs_products_are_kept_first():
    def layer():
        return [SimpleNamespace(in_features=i, out_features=o) for i, o in ((8, 24), (24, 8))]

    layers = [layer(), layer()]
    kept, held = keep.products(layers, 10, 2 * 10 * 8 * 2)
    assert [id(m) for m in kept] == [id(layers[0][1]), id(layers[1][1])] and held == 320


def test_kept_layers_are_spread_and_never_the_ones_the_order_turns_at():
    assert keep.spread(0, 52) == []
    for count in range(1, 51):
        got = keep.spread(count, 52)
        assert len(set(got)) == count and min(got) > 0 and max(got) < 51
    gaps = [b - a for a, b in zip(keep.spread(10, 52), keep.spread(10, 52)[1:])]
    assert max(gaps) - min(gaps) <= 1
    assert keep.spread(51, 52) == list(range(1, 51)) and keep.spread(52, 52) == list(range(52))


# -- the head, read once --------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [None, 3.0])
def test_one_read_gives_the_plain_loss_and_gradient(cap, monkeypatch):
    monkeypatch.setattr("poros.metal.head.READ_ROWS", 7)
    gen = torch.Generator().manual_seed(2)
    rows = torch.randn(40, 12, generator=gen).to(torch.bfloat16)
    hidden = torch.randn(2, 9, 12, generator=gen)
    target = torch.randint(0, 40, (2, 9), generator=gen)
    target[1, 4:] = chunked.IGNORE
    weight = torch.randn(2, 9, generator=gen)

    def plain(h):
        z = h @ rows.float().T
        z = z if cap is None else torch.tanh(z / cap) * cap
        lp = z.log_softmax(-1).gather(-1, target.clamp_min(0)[..., None])[..., 0]
        return lp * (target >= 0)

    got, want = (x.clone().requires_grad_(True) for x in (hidden, hidden))
    a = chunked.logprobs(got, target, ChunkedHead(rows, one_read=True), cap, 4)
    b = plain(want)
    (a * weight).sum().backward()
    (b * weight).sum().backward()
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(got.grad, want.grad, atol=1e-5)


def test_an_update_reads_the_head_once(tiny, tmp_path, monkeypatch):
    trainer = _trainer(tiny, tmp_path / "a", None)
    head = trainer._get_lm_head()
    assert head.one_read and trainer.compute.ran["mac_long_rows"]["loss"] == "chunked"
    file = pack.SssFile.open(next((tiny.root / "store").glob("*/model.sss")))
    head.rows = FileRows(file, (pack.HEAD_BLOCK, 0))
    read, real = [], FileRows.__getitem__
    monkeypatch.setattr(FileRows, "__getitem__",
                        lambda self, i: read.append(i) or real(self, i))
    _step(tiny, trainer)
    assert [(i.start, i.stop) for i in read] == [(0, fam.SMALL_VOCAB)]


# -- the plan --------------------------------------------------------------------------------------


@pytest.fixture
def real(tmp_path):
    import shutil
    from pathlib import Path

    folder = tmp_path / "glimmer"
    folder.mkdir()
    shutil.copy(Path(__file__).parent / "real_configs" / "muse_glimmer_1_5_30b.json",
                folder / "config.json")
    return lambda **over: PorosConfig(model_name_or_path=str(folder), store_path=str(tmp_path),
                                      **{"store": "ssd", "max_seq_length": 128, **over})


def test_the_room_is_what_the_run_leaves(real):
    at = {s: table.keep_gb(real(max_seq_length=s), M4) for s in (128, 256, 512, 1024)}
    assert at[128] > at[256] > at[512] > at[1024] > 0
    assert table.keep_gb(real(lora_rank=64), M4) < at[128]
    assert table.keep_gb(real(), "apple-m1-8gpu-8gb") == 0  # it streams every layer
    # a preference pair is two rows a pass: the second row's inputs and activations are counted
    pair = {s: table.keep_gb(real(max_seq_length=s, recipe="dpo"), M4) for s in (256, 1024)}
    row = 256 * table._SIZES[GLIMMER].per_token
    assert row <= at[256] - pair[256] < 2 * row and pair[1024] == 0
    # the most a run was seen to hold on the 16 GB M4 with swap settled: what its plan adds up to
    need = table.held(GLIMMER, "ssd")[0] + 128 * table._SIZES[GLIMMER].per_token
    assert 9.5 < need + at[128] < 11.5
    # 24 GB: every product and most layers
    assert table.keep_gb(real(), "apple-m4-10gpu-24gb") > 0.83 + 40 * table._SIZES[GLIMMER].slab


def test_the_mac_takes_the_date_the_run_writes_itself():
    metal.validate(PorosConfig(model_name_or_path="Qwen/Qwen2.5-0.5B",
                               template_date="2026-12-21T12:00:00+00:00"))


def test_a_skeleton_writes_no_memory_and_leaves_the_setting(monkeypatch):
    flag = torch.utils.deterministic
    monkeypatch.setattr(flag, "fill_uninitialized_memory", True)
    seen = []
    real = pack.AutoModelForCausalLM.from_config
    monkeypatch.setattr(pack.AutoModelForCausalLM, "from_config", lambda *a, **k: (
        seen.append(flag.fill_uninitialized_memory), real(*a, **k))[1])
    pack.skeleton(fam.config("qwen2", vocab=fam.SMALL_VOCAB))
    assert seen == [False] and flag.fill_uninitialized_memory is True
