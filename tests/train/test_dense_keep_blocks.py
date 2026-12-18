"""A dense model's streamed blocks kept on the GPU after update 1 (RunCompute._keep_dense_blocks):
how many, which, and when; the room (RunCompute._dense_room) is faked here."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")


class _Blocks:
    def __init__(self, n: int, nbytes: int) -> None:
        self.blocks = [types.SimpleNamespace(block_id=b) for b in range(n)]
        self._cpu_weight_store = {b: {"w": torch.empty(nbytes, dtype=torch.uint8)}
                                  for b in range(n)}
        self.ssd_store = None
        self.kept: list = []

    def keep_resident(self, ids, device):
        self.kept.append(list(ids))
        return len(ids)

    def stream_again(self, ids):
        self.back = getattr(self, "back", []) + list(ids)
        return len(ids) * self._cpu_weight_store[0]["w"].numel()


def _compute(monkeypatch, room: int, blocks: int = 8, nbytes: int = 100):
    from poros.train.compute import RunCompute

    seen = {}

    def dense_room(self, longer):
        seen["longer"] = longer
        return room

    monkeypatch.setattr(RunCompute, "_dense_room", dense_room)
    text = {"hidden_size": 8, "num_hidden_layers": 4, "num_attention_heads": 2,
            "intermediate_size": 16}
    config = types.SimpleNamespace(to_dict=lambda: text)
    cfg = types.SimpleNamespace(path="efficient", per_device_batch_size=1,
                                gradient_accumulation_steps=4, max_seq_length=64, block_size=1,
                                ran_compute=None, compute_reason=None, nf4_dequant_cache_mb=0)
    t = types.SimpleNamespace(device=torch.device("cuda"), _metal=False, config=cfg,
                              model=types.SimpleNamespace(config=config),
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
