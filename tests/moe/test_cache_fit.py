"""The MoE device expert cache is sized to this GPU (poros.train.compute.RunCompute): before update
2, from the VRAM the process could hold at setup, the run's peak through update 1 and its optimizer
step, what an update at the run's full shape would add (poros.plan.estimate.token_bytes) and a
margin; again after the first full-shape update; dropped to one layer by an update beyond the full
shape; one layer on path efficient. A looped decoder's sequential loop sizes it on the RAM store
too; every other model's sequential loop there does not.
CPU: grow_expert_cache and the residency are stand-ins (the CUDA sizing is tests/gpu/)."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from poros.plan.estimate import token_bytes  # noqa: E402
from poros.sss.tune import CacheFit, grown_capacity  # noqa: E402

GIB = 1 << 30
QWEN3_30B = {"model_type": "qwen3_moe", "hidden_size": 2048, "num_hidden_layers": 48,
             "num_attention_heads": 32, "intermediate_size": 6144, "num_experts": 128,
             "num_experts_per_tok": 8, "moe_intermediate_size": 768}


def test_token_bytes_grows_with_the_update_and_errs_high_against_the_4090_receipt():
    full = token_bytes(QWEN3_30B, path="fast", entry="moe", block_size=None,
                       shapes=[(8, 512)])
    half = token_bytes(QWEN3_30B, path="fast", entry="moe", block_size=None,
                       shapes=[(4, 512)])
    short = token_bytes(QWEN3_30B, path="fast", entry="moe", block_size=None,
                        shapes=[(8, 256)])
    assert full > half > 0 and full > short > 0
    # fast holds every block input (48 layers x 4096 tokens x 2048 x 4 B) on top of efficient
    efficient = token_bytes(QWEN3_30B, path="efficient", entry="moe", block_size=None,
                            shapes=[(8, 512)])
    assert full - efficient == pytest.approx(48 * 4096 * 2048 * 4 - 3 * 4096 * 2048 * 4)
    # the real 30B at mb8 x 512 on the RTX 4090 (docs/validation/moe/4090, q30g_c9): update 1's
    # allocated peak 7.48 GiB over 5.10 GiB at rest, 2.38 GiB that grow with the tokens; the
    # bound is above it
    assert full / GIB > 2.38
    assert token_bytes({"hidden_size": 8}, path="fast", entry="moe", block_size=None,
                       shapes=[(1, 4)]) is None


def test_the_fit_and_its_reason():
    assert grown_capacity(GIB, 23 * GIB, 8 * GIB, 100 * GIB, headroom=7 * GIB) == 9 * GIB
    fit = CacheFit(capacity=9 * GIB, budget=23 * GIB, peak=8 * GIB, longer=0,
                   headroom=7 * GIB, needed=15 * GIB, cap=None)
    assert fit.reason().startswith("sized to this GPU: 23.00 GiB this process may hold - 8.00 GiB")
    whole = CacheFit(capacity=15 * GIB, budget=48 * GIB, peak=8 * GIB, longer=GIB,
                     headroom=14 * GIB, needed=15 * GIB, cap=None)
    assert whole.reason().startswith("every expert (15.00 GiB) is cached") and "1.00 GiB for" in \
        whole.reason()
    capped = CacheFit(capacity=4 * GIB, budget=23 * GIB, peak=8 * GIB, longer=0,
                      headroom=7 * GIB, needed=15 * GIB, cap=4 * GIB)
    assert capped.reason().startswith("moe_expert_cache_gib caps it")


class _Residency:
    def __init__(self):
        self._capacity = self._floor = GIB
        self.shrunk = 0

    def shrink_to_floor(self):
        self.shrunk += 1
        self._capacity = self._floor
        return 0


def _compute(monkeypatch, **cfg):
    """A RunCompute over a stand-in trainer and model; grow_expert_cache records its calls."""
    from poros.moe import modules
    from poros.train import compute as compute_mod

    residency = _Residency()

    class Block(torch.nn.Module):
        pass

    block = Block()
    block.residency = residency
    monkeypatch.setattr(modules, "ManagedMoeBlock", Block)
    model = torch.nn.Sequential(block)
    model.config = types.SimpleNamespace(to_dict=lambda: dict(QWEN3_30B))
    calls = []

    def grow(model, device, max_bytes=None, *, budget=None, longer=0, expandable=False):
        calls.append({"max_bytes": max_bytes, "budget": budget, "longer": longer})
        residency._capacity = 9 * GIB
        return CacheFit(capacity=9 * GIB, budget=budget or 0, peak=8 * GIB, longer=longer,
                        headroom=7 * GIB, needed=15 * GIB, cap=max_bytes)

    import poros.sss.tune as tune

    monkeypatch.setattr(tune, "grow_expert_cache", grow)
    from poros.core.config import PorosConfig

    config = PorosConfig(model_name_or_path="x", dataset="synthetic", max_seq_length=512,
                         per_device_batch_size=8, gradient_accumulation_steps=1, **cfg)
    trainer = types.SimpleNamespace(config=config, device=torch.device("cuda"))
    rc = compute_mod.RunCompute(trainer)
    rc.vram_budget = 23 * GIB
    return rc, model, residency, calls


def _update(rc, model, shapes):
    """One block-major update's hooks: before it runs, after it ran, and its optimizer step."""
    rc.cache_before_update(model, shapes)
    rc.cache_after_update(model, shapes)
    rc.stepped()


def test_fast_sizes_before_update_2_on_update_1_at_the_full_shape_once(monkeypatch):
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    rc.cache_prepared(GIB)
    assert rc.ran["moe_expert_cache_reason"] == "one layer until update 1 is measured"
    _update(rc, model, [(8, 512)])
    assert calls == []  # update 1's optimizer step has not run yet: sized before update 2
    for _ in range(3):
        _update(rc, model, [(8, 512)])
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": 0}]
    assert rc.ran["moe_expert_cache_gib"] == 9.0
    assert rc.ran["moe_expert_cache_reason"].startswith("sized to this GPU")
    assert rc._t.config.ran_compute["moe_expert_cache_gib"] == 9.0
    assert residency.shrunk == 0


def test_a_short_update_1_leaves_room_for_the_full_shape_then_sizes_again(monkeypatch):
    rc, model, _, calls = _compute(monkeypatch, path="fast")
    _update(rc, model, [(8, 200)])
    _update(rc, model, [(8, 300)])  # sized on update 1, with room for the full shape
    full = token_bytes(QWEN3_30B, path="fast", entry="moe", block_size=None, shapes=[(8, 512)])
    short = token_bytes(QWEN3_30B, path="fast", entry="moe", block_size=None, shapes=[(8, 200)])
    assert len(calls) == 1 and calls[0]["longer"] == int(full - short) > 0
    _update(rc, model, [(8, 512)])  # update 2 was short too: nothing new to size on
    assert len(calls) == 1
    _update(rc, model, [(8, 512)])  # update 3, at the full shape, measured: sized on it
    assert len(calls) == 2 and calls[1]["longer"] == 0
    _update(rc, model, [(8, 512)])
    assert len(calls) == 2


def test_an_update_beyond_the_full_shape_drops_the_cache_for_the_run(monkeypatch):
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1 and residency.shrunk == 0
    _update(rc, model, [(8, 700)])  # a caller's loader past max_seq_length
    assert residency.shrunk == 1 and rc.ran["moe_expert_cache_gib"] == 1.0
    assert "beyond the run's full shape" in rc.ran["moe_expert_cache_reason"]
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1  # never sized again


def test_efficient_keeps_one_layer_and_a_set_cap_is_passed(monkeypatch):
    rc, model, _, calls = _compute(monkeypatch, path="efficient")
    rc.cache_prepared(GIB)
    for _ in range(3):
        _update(rc, model, [(8, 512)])
    assert calls == [] and rc.ran["moe_expert_cache_reason"].startswith("one layer: path effic")
    rc, model, _, calls = _compute(monkeypatch, path="efficient", moe_expert_cache_gib=4)
    for _ in range(2):
        _update(rc, model, [(8, 512)])
    assert calls[0]["max_bytes"] == 4 * GIB


def test_an_update_whose_step_has_not_run_waits_for_it(monkeypatch):
    """poros.Run: two forward_backward calls before optim_step. The second must not size on the
    first, whose peak does not yet hold the optimizer step's state (Adam's, made at step 1)."""
    rc, model, _, calls = _compute(monkeypatch, path="fast")
    rc.cache_before_update(model, [(8, 512)])
    rc.cache_after_update(model, [(8, 512)])
    rc.cache_before_update(model, [(8, 512)])  # no step between
    rc.cache_after_update(model, [(8, 512)])
    assert calls == []
    rc.stepped()
    rc.cache_before_update(model, [(8, 512)])
    assert len(calls) == 1


def test_the_ssd_stores_sequential_loop_sizes_after_update_1s_step(monkeypatch, tmp_path):
    """The SSD store sized its cache at the end of the first pass, before update 1's optimizer
    step made Adam's state, with no room for it; now it sizes as the RAM store does: on the first
    pass of update 2, the peak through update 1 and its step measured."""
    from poros.train.trainer import PorosTrainer

    rc, model, _, calls = _compute(monkeypatch, path="sequential", store="ssd",
                                   store_path=str(tmp_path))
    order = []
    param = torch.nn.Parameter(torch.ones(2))
    fake = types.SimpleNamespace(
        _sss_source=object(), block_manager=None, model=model, compute=rc, keyed_rng=None,
        _sss_pass_shapes=[], before_pass=lambda g: None,
        _forward_blockwise_adapter_model=lambda batch: (param * 2).sum(),
        _sss_after_pass=lambda: order.append("pass"), _ran_loop=lambda block_major: None,
        release_visit_outputs=lambda: None,
        optimizer=torch.optim.SGD([param], lr=0.1), config=rc._t.config,
        trainable_parameters=[], history=types.SimpleNamespace(grad_norms=[]), _witness=None,
        _lr_scheduler=None,
        global_step=0)
    # the pass hooks the classic loop shares with poros.Run, bound to the fake
    fake.sss_pass_begins = lambda b: PorosTrainer.sss_pass_begins(fake, b)
    fake.sss_pass_ends = lambda: PorosTrainer.sss_pass_ends(fake)
    batch = {"input_ids": torch.ones(8, 512, dtype=torch.long)}
    for update in range(2):
        for g in range(2):
            PorosTrainer._sequential_pass(fake, batch, g, 2)
            order.append(("sized", len(calls)))
        PorosTrainer.end_passes(fake)
        PorosTrainer._adapter_optimizer_step(fake)
        order.append("step")
    # nothing sized through update 1 and its step; sized once, at update 2's first pass
    assert order == ["pass", ("sized", 0), "pass", ("sized", 0), "step",
                     "pass", ("sized", 1), "pass", ("sized", 1), "step"]
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": 0}]
    assert rc.ran["moe_expert_cache_reason"].startswith("sized to this GPU")


def _sequential_updates(rc, model, calls, updates=2):
    """``updates`` updates of two sequential passes on the RAM store through the trainer's pass
    hooks, bound to a stand-in trainer; how many sizings had run after each pass, and the steps."""
    from poros.train.trainer import PorosTrainer

    order = []
    param = torch.nn.Parameter(torch.ones(2))
    fake = types.SimpleNamespace(
        _sss_source=None, block_manager=None, model=model, compute=rc, keyed_rng=None,
        _sss_pass_shapes=[], before_pass=lambda g: None,
        _forward_blockwise_adapter_model=lambda batch: (param * 2).sum(),
        _sss_after_pass=lambda: None, _ran_loop=lambda block_major: None,
        release_visit_outputs=lambda: None,
        optimizer=torch.optim.SGD([param], lr=0.1), config=rc._t.config,
        trainable_parameters=[], history=types.SimpleNamespace(grad_norms=[]), _witness=None,
        _lr_scheduler=None, global_step=0)
    fake.sss_pass_begins = lambda b: PorosTrainer.sss_pass_begins(fake, b)
    fake.sss_pass_ends = lambda: PorosTrainer.sss_pass_ends(fake)
    batch = {"input_ids": torch.ones(8, 512, dtype=torch.long)}
    for _ in range(updates):
        for g in range(2):
            PorosTrainer._sequential_pass(fake, batch, g, 2)
            order.append(("sized", len(calls)))
        PorosTrainer.end_passes(fake)
        PorosTrainer._adapter_optimizer_step(fake)
        order.append("step")
    return order


@pytest.mark.parametrize("path", ["fast", "sequential"])
def test_a_looped_decoder_s_sequential_loop_sizes_on_the_ram_store(monkeypatch, path):
    """A looped decoder (poros_visits) trains only in the sequential loop, where its loop layers'
    experts are needed at every pass: on the RAM store its cache is sized as the SSD store's is,
    on update 2's first pass, the peak through update 1 and its step measured."""
    rc, model, _, calls = _compute(monkeypatch, path=path)
    model.poros_visits = True
    rc._t.model = model
    rc.cache_prepared(GIB)
    assert rc.ran["moe_expert_cache_reason"] == "one layer until update 1 is measured"
    order = _sequential_updates(rc, model, calls)
    assert order == [("sized", 0), ("sized", 0), "step", ("sized", 1), ("sized", 1), "step"]
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": 0}]
    assert rc.ran["moe_expert_cache_reason"].startswith("sized to this GPU")


@pytest.mark.parametrize("path", ["fast", "sequential"])
def test_a_bounded_looped_decoder_sizes_on_update_2_whose_peak_holds_the_optimizer_state(
        monkeypatch, path):
    """A looped decoder whose expert copies are bounded (poros.moe.residency COPY_AHEAD_LOOPED)
    sizes its cache on update 2, measured through its step: update 1's peak came before its step
    made the optimizer's state, which update 2's transients then sit beside (Inkling 2 Mini at
    16 GB free: sized on update 1, update 2 took reserved memory to 14.94 of 14.96 GiB). An
    unbounded looped decoder sizes on update 1 as before."""
    from poros.train.compute import CACHE_WAITS_FOR_STATE

    rc, model, residency, calls = _compute(monkeypatch, path=path)
    model.poros_visits = True
    residency.copy_ahead = 2
    rc._t.model = model
    rc.cache_prepared(GIB)
    assert rc.ran["moe_expert_cache_reason"] == CACHE_WAITS_FOR_STATE
    order = _sequential_updates(rc, model, calls, updates=3)
    assert order == [("sized", 0), ("sized", 0), "step", ("sized", 0), ("sized", 0), "step",
                     ("sized", 1), ("sized", 1), "step"]
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": 0}]
    assert rc.ran["moe_expert_cache_reason"].startswith("sized to this GPU")
    # block-major hooks too: nothing on update 1 through its step, sized before update 3
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    model.poros_visits = True
    residency.copy_ahead = 2
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert calls == []
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1
    # unbounded (the environment's 0): sized on update 1, as released
    rc, model, residency, calls = _compute(monkeypatch, path=path)
    model.poros_visits = True
    residency.copy_ahead = 0
    rc._t.model = model
    rc.cache_prepared(GIB)
    assert rc.ran["moe_expert_cache_reason"] == "one layer until update 1 is measured"
    assert _sequential_updates(rc, model, calls) == [("sized", 0), ("sized", 0), "step",
                                                      ("sized", 1), ("sized", 1), "step"]


def test_a_bounded_looped_resume_with_its_optimizer_state_sizes_the_second_update(monkeypatch):
    """A resume restores the optimizer's state before its first update, whose peak then holds it
    beside the update's transients: with two updates left, the second is sized (not neither)."""
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    model.poros_visits = True
    residency.copy_ahead = 2
    rc.state_restored()
    _update(rc, model, [(8, 512)])
    assert calls == []
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1
    # a fresh run with the same two updates sizes neither (update 1 has no state beside it)
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    model.poros_visits = True
    residency.copy_ahead = 2
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert calls == []


def test_a_looped_decoder_keeps_its_optimizer_state_on_the_gpu_where_the_cache_cannot_grow(
        monkeypatch):
    """The optimizer's state goes to host RAM only to make room for the cache to grow: with
    moe_expert_cache_gib 0 (no growth) it stays on the GPU; unset, it moves."""
    from poros.train.compute import RunCompute

    for cap, moved in ((0, []), (None, [True])):
        rc, model, residency, calls = _compute(monkeypatch, path="fast",
                                               moe_expert_cache_gib=cap)
        model.poros_visits = True
        residency.copy_ahead = 2
        seen = []
        monkeypatch.setattr(RunCompute, "_state_to_host",
                            lambda self, m, seen=seen: seen.append(True) or 0)
        for _ in range(3):
            _update(rc, model, [(8, 512)])
        assert len(calls) == 1 and seen == moved


def test_a_restored_state_renames_the_wait_for_update_2_to_the_first_resumed_update(
        monkeypatch):
    """A bounded looped decoder records at setup that its cache, reuse and loop wait for update 2;
    once a resume restores the optimizer's moments, the first resumed update already holds them,
    and the records say so (they could otherwise end a one-update resume stale)."""
    from poros.train.compute import (
        CACHE_WAITS_FOR_STATE,
        CACHE_WAITS_RESUMED,
        WAITS_FOR_STATE,
        WAITS_RESUMED,
    )

    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    model.poros_visits = True
    residency.copy_ahead = 2
    rc._t.model = model
    rc.cache_prepared(GIB)
    rc.note(moe_visit_reuse_reason=WAITS_FOR_STATE, visit_major_reason=WAITS_FOR_STATE)
    assert rc.ran["moe_expert_cache_reason"] == CACHE_WAITS_FOR_STATE
    rc.state_restored()
    assert rc.ran["moe_expert_cache_reason"] == CACHE_WAITS_RESUMED
    assert rc.ran["moe_visit_reuse_reason"] == rc.ran["visit_major_reason"] == WAITS_RESUMED
    assert rc._t.config.ran_compute["moe_expert_cache_reason"] == CACHE_WAITS_RESUMED
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1 and rc.ran["moe_expert_cache_reason"].startswith("sized to this GPU")
    # an unbounded run's records are left as they were
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    rc._t.model = model
    rc.cache_prepared(GIB)
    rc.state_restored()
    assert rc.ran["moe_expert_cache_reason"] == "one layer until update 1 is measured"


def _cuda_calls(monkeypatch):
    """torch.cuda's allocator calls state_cleared makes, recorded in order (CUDA stood in)."""
    made = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: made.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats",
                        lambda device=None: made.append(("reset_peak_memory_stats", device)))
    return made


def _bounded(monkeypatch, bound=2, **cfg):
    rc, model, residency, calls = _compute(monkeypatch, **cfg)
    model.poros_visits = True
    residency.copy_ahead = bound
    rc._t.model = model
    return rc, model, residency, calls


def test_a_cleared_state_frees_the_allocator_then_restarts_its_peak_on_cuda_only(monkeypatch):
    """A rewind to a start without moments, on CUDA: what the grown cache held is returned to
    the device (empty_cache), then the peak statistics restart, in that order, so the replay
    sizes on its own peak as a fresh run does; nothing for an unbounded run or off CUDA."""
    rc, model, residency, calls = _bounded(monkeypatch, path="fast")
    made = _cuda_calls(monkeypatch)
    rc.state_cleared()
    assert made == ["empty_cache", ("reset_peak_memory_stats", torch.device("cuda"))]
    assert residency.shrunk == 1
    rc, model, residency, calls = _bounded(monkeypatch, bound=0, path="fast")
    made = _cuda_calls(monkeypatch)
    rc.state_cleared()
    assert made == [] and residency.shrunk == 0
    rc, model, residency, calls = _bounded(monkeypatch, path="fast")
    rc._t.device = torch.device("cpu")
    made = _cuda_calls(monkeypatch)
    rc.state_cleared()
    assert made == [] and residency.shrunk == 1


def test_a_cleared_state_takes_the_full_shape_again_from_the_next_update(monkeypatch):
    """After load(start) a longer first batch sets the run's full shape, as opening the same
    checkpoint fresh does, instead of being taken as beyond the old one (no growth for the
    run)."""
    rc, model, residency, calls = _bounded(monkeypatch, path="fast")
    for _ in range(3):
        _update(rc, model, [(8, 512)])
    assert rc._full == (1, 8, 512) and len(calls) == 1
    rc.state_cleared()
    assert rc._full is None
    for _ in range(3):
        _update(rc, model, [(8, 700)])
    assert not rc._dropped and rc._full == (1, 8, 700) and len(calls) == 2


def test_a_cache_dropped_for_the_run_stays_dropped_and_says_why_after_a_cleared_state(
        monkeypatch):
    """An update beyond the run's full shape had dropped the cache for the run: a rewind keeps
    that, and its record keeps saying why the cache stays at its floor."""
    rc, model, residency, calls = _bounded(monkeypatch, path="fast")
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 700)])
    assert rc._dropped
    why = rc.ran["moe_expert_cache_reason"]
    assert "beyond the run's full shape" in why
    rc.state_cleared()
    assert rc._dropped and rc._full == (1, 8, 512)
    assert rc.ran["moe_expert_cache_reason"] == why and rc._steps == 0
    for _ in range(3):
        _update(rc, model, [(8, 512)])
    assert calls == []


def test_a_bounded_residency_of_another_family_still_sizes_on_update_1(monkeypatch):
    """The bound set for a measurement on another family (the environment) leaves its sizing as
    released: on update 1, measured through its step."""
    rc, model, residency, calls = _compute(monkeypatch, path="fast")
    residency.copy_ahead = 2
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert len(calls) == 1


def test_other_models_sequential_loop_on_the_ram_store_keeps_one_layer(monkeypatch):
    """Every other MoE model's sequential loop on the RAM store does not size it, as before; nor
    does a looped decoder's on path efficient."""
    rc, model, _, calls = _compute(monkeypatch, path="sequential")
    rc._t.model = model
    rc.cache_prepared(GIB)
    assert rc.ran["moe_expert_cache_reason"] == "one layer: the sequential loop does not grow it"
    assert _sequential_updates(rc, model, calls, updates=3)[-2] == ("sized", 0) and calls == []
    rc, model, _, calls = _compute(monkeypatch, path="efficient")
    model.poros_visits = True
    _sequential_updates(rc, model, calls, updates=3)
    assert calls == []


def test_a_looped_decoder_s_kept_attention_is_left_free_by_the_expert_cache(monkeypatch):
    """Where a looped decoder's attention blocks are kept on the device (sized first), the expert
    cache's sizing leaves their bytes free as it does an update's growth."""
    import poros.sss.tune as tune

    rc, model, _, calls = _compute(monkeypatch, path="fast")
    asked = []

    def keep(model, device, *, budget=None, longer=0, max_bytes=None):
        asked.append((budget, longer, max_bytes))
        return 2 * GIB

    monkeypatch.setattr(tune, "keep_visit_blocks", keep)
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert asked == [(23 * GIB, 0, None)]
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": 2 * GIB}]


def test_the_attention_blocks_kept_are_the_most_visited_that_fit():
    from poros.sss.tune import visit_blocks_to_keep

    # (block, bytes, visits a forward): blocks 2 and 3 are a loop's, run three times
    blocks = [(0, 10, 1), (1, 10, 1), (2, 12, 3), (3, 10, 3), (4, 10, 1)]
    assert visit_blocks_to_keep(blocks, 100) == [0, 1, 2, 3, 4]
    assert visit_blocks_to_keep(blocks, 22) == [2, 3]
    assert visit_blocks_to_keep(blocks, 21) == [2]  # 3 no longer fits; nor does any other
    assert visit_blocks_to_keep(blocks, 32) == [0, 2, 3]
    assert visit_blocks_to_keep(blocks, 9) == []
    assert visit_blocks_to_keep(blocks, -5) == []


def test_the_room_for_attention_blocks_is_the_expert_cache_s(monkeypatch):
    """keep_visit_blocks on a stand-in CUDA device: room is the budget less the reserved peak,
    the growth of a longer update and the margin (max(3 GiB, 0.2 x budget))."""
    import poros.sss.tune as tune

    class Runner:
        kept = None
        block_manager = types.SimpleNamespace(blocks=[
            types.SimpleNamespace(block_id=i, weight_size_bytes=GIB) for i in range(4)])

        def kept_blocks(self):
            return []

        def block_visits(self):
            return {0: 1, 1: 3, 2: 3, 3: 1}

        def keep_blocks(self, ids, device):  # one block a call: what this sizing kept
            self.kept = (self.kept or []) + list(ids)

    runner = Runner()
    model = types.SimpleNamespace(poros_visits=True, get_decoder=lambda: types.SimpleNamespace(
        poros_visit_runner=runner))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 12 * GIB)
    monkeypatch.setattr(tune, "vram_budget", lambda device: 22 * GIB)
    # 20 GiB budget: margin 4 GiB, room 20 - 12 - 1 - 4 = 3 GiB: the two loop blocks, then one
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, longer=GIB) == 3 * GIB
    assert runner.kept == [0, 1, 2]
    runner.kept = None
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, longer=3 * GIB) == GIB
    assert runner.kept == [1]
    # what moe_expert_cache_gib's cap leaves bounds it too
    runner.kept = None
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, longer=GIB,
                                  max_bytes=2 * GIB) == 2 * GIB
    assert runner.kept == [1, 2]
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, max_bytes=0) == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB) == 0


# -- a looped decoder's expert-output reuse ------------------------------------------------------

INKLING_TEXT = {"model_type": "inkling2_loop_text", "hidden_size": 2304, "num_hidden_layers": 24,
                "num_attention_heads": 32, "intermediate_size": 1152, "n_routed_experts": 128,
                "num_experts_per_tok": 8, "moe_intermediate_size": 1152, "vocab_size": 200064,
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}


def _looped(monkeypatch, room, **cfg):
    """``_compute`` on a stand-in looped decoder whose runner records the reuse switch, with
    ``room`` bytes left by the run (poros.sss.tune.growth_room; None: no CUDA)."""
    import poros.sss.tune as tune

    rc, model, residency, calls = _compute(monkeypatch, **cfg)
    switched = []
    runner = types.SimpleNamespace(set_output_reuse=switched.append, dropped=[])
    runner.drop_kept = lambda: runner.dropped.append(True)
    model.poros_visits = True
    model.get_decoder = lambda: types.SimpleNamespace(poros_visit_runner=runner)
    model.config = types.SimpleNamespace(to_dict=lambda: dict(INKLING_TEXT))
    monkeypatch.setattr(tune, "growth_room", lambda device, budget=None, longer=0: room)
    monkeypatch.setattr(tune, "keep_visit_blocks", lambda *a, **k: 0)
    rc._t.model = model
    rc.cache_prepared(GIB)
    return rc, model, residency, calls, switched


def test_the_visit_reuse_turns_on_where_the_measured_room_holds_it(monkeypatch):
    from poros.plan.estimate import visit_reuse_bytes

    need = int(visit_reuse_bytes(INKLING_TEXT, [(8, 512)]))
    assert need == 48 * 8 * 512 * (8 * 2304 + 12 * 8)  # two states a visit, and the routing
    rc, model, _, calls, switched = _looped(monkeypatch, need, path="fast")
    assert rc.ran["moe_visit_reuse"] is False
    assert rc.ran["moe_visit_reuse_reason"] == "off until update 1 is measured"
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert switched == [True] and rc.ran["moe_visit_reuse"] is True
    assert rc.ran["moe_visit_reuse_reason"].startswith("on: it holds")
    # the expert cache leaves its bytes free, as an update's growth
    assert calls == [{"max_bytes": None, "budget": 23 * GIB, "longer": need}]
    _update(rc, model, [(8, 700)])  # beyond the full shape: no bound beside it, off
    assert switched == [True, False] and rc.ran["moe_visit_reuse"] is False
    assert "beyond the run's full shape" in rc.ran["moe_visit_reuse_reason"]


def test_the_visit_reuse_stays_off_without_room_on_efficient_or_beyond_a_cap(monkeypatch):
    rc, model, _, calls, switched = _looped(monkeypatch, 100 << 20, path="fast")
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert switched == [False] and rc.ran["moe_visit_reuse"] is False
    assert "more than the 0.10 GiB the run leaves" in rc.ran["moe_visit_reuse_reason"]
    assert calls[0]["longer"] == 0
    rc, model, _, calls, switched = _looped(monkeypatch, 100 * GIB, path="efficient")
    for _ in range(3):
        _update(rc, model, [(8, 512)])
    assert switched == [] and calls == []
    assert rc.ran["moe_visit_reuse_reason"] == "off: path efficient, the lowest-VRAM path"
    # a cap of 2 GiB bounds all the run grows: the reuse's 3.4 GiB does not fit beside it
    rc, model, _, calls, switched = _looped(monkeypatch, 100 * GIB, path="efficient",
                                            moe_expert_cache_gib=2)
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert switched == [False] and calls[0]["max_bytes"] == 2 * GIB
    rc, model, _, calls, switched = _looped(monkeypatch, None, path="fast")  # no CUDA
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    assert switched == [False] and rc.ran["moe_visit_reuse_reason"].startswith("off: no CUDA")


def test_kept_attention_blocks_obey_the_cap_and_go_with_the_cache(monkeypatch):
    """moe_expert_cache_gib bounds all a run grows after update 1: the kept attention blocks get
    what the cap leaves beside the cache's one layer, the cache what they leave; an update beyond
    the full shape drops the blocks with the cache."""
    import poros.sss.tune as tune

    rc, model, residency, calls, switched = _looped(monkeypatch, 100 * GIB, path="fast",
                                                    moe_expert_cache_gib=4)
    asked = []

    def keep(model, device, *, budget=None, longer=0, max_bytes=None):
        asked.append(max_bytes)
        return GIB

    monkeypatch.setattr(tune, "keep_visit_blocks", keep)
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])
    # the reuse (3.4 GiB) does not fit the 3 GiB the cap leaves beside the cache's one layer
    assert switched == [False]
    assert asked == [3 * GIB]  # 4 GiB cap, less the cache's one layer
    assert calls == [{"max_bytes": 3 * GIB, "budget": 23 * GIB, "longer": GIB}]
    runner = model.get_decoder().poros_visit_runner
    assert runner.dropped == []
    _update(rc, model, [(8, 700)])  # beyond the full shape
    assert residency.shrunk == 1 and runner.dropped == [True]


def test_a_second_sizing_counts_what_the_first_still_holds_against_the_cap(monkeypatch):
    """A short update 1, then one at the full shape: the second sizing's cap leaves free the
    reuse the first turned on and the attention blocks it kept, both still on the device, not
    only what it adds itself."""
    import poros.sss.tune as tune
    from poros.plan.estimate import visit_reuse_bytes

    need = int(visit_reuse_bytes(INKLING_TEXT, [(8, 512)]))
    cap = 20 * GIB
    rc, model, residency, calls, switched = _looped(monkeypatch, 100 * GIB, path="fast",
                                                    moe_expert_cache_gib=20)
    asked = []

    def keep(model, device, *, budget=None, longer=0, max_bytes=None):
        asked.append(max_bytes)
        return GIB

    monkeypatch.setattr(tune, "keep_visit_blocks", keep)
    _update(rc, model, [(8, 200)])
    _update(rc, model, [(8, 200)])  # sized on the short update 1
    assert switched == [True]
    assert asked == [cap - GIB - need] and calls[0]["max_bytes"] == cap - need - GIB
    _update(rc, model, [(8, 512)])
    _update(rc, model, [(8, 512)])  # sized again, at the full shape
    assert len(calls) == 2 and switched == [True]
    assert asked[1] == cap - 9 * GIB - need - GIB  # the cache, the reuse, the first blocks
    assert calls[1]["max_bytes"] == cap - need - 2 * GIB  # both blocks and the reuse
    assert calls[1]["longer"] == GIB  # only what is new is beyond the measured peak


def test_out_of_memory_keeping_a_block_keeps_the_ones_before_and_returns_their_bytes(
        monkeypatch):
    """The measured room held the blocks, and the allocator still ran out part way: the blocks
    kept before stay, the one that failed is let go of and streams, and only the kept bytes are
    returned for the expert cache to leave free."""
    import poros.sss.tune as tune

    released = []

    class Runner:
        kept = []
        block_manager = types.SimpleNamespace(
            blocks=[types.SimpleNamespace(block_id=i, weight_size_bytes=GIB) for i in range(4)],
            release_block=released.append)

        def kept_blocks(self):
            return []

        def block_visits(self):
            return {0: 1, 1: 3, 2: 3, 3: 1}

        def keep_blocks(self, ids, device):
            if 2 in ids:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            self.kept += list(ids)

    runner = Runner()
    model = types.SimpleNamespace(poros_visits=True, get_decoder=lambda: types.SimpleNamespace(
        poros_visit_runner=runner))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 12 * GIB)
    monkeypatch.setattr(tune, "vram_budget", lambda device: 22 * GIB)
    # room for 0, 1 and 2 (as above): 2 runs out
    assert tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, longer=GIB) == 2 * GIB
    assert runner.kept == [0, 1] and released == [2]


def test_a_second_keep_never_takes_a_block_already_kept(monkeypatch):
    """The real keep_visit_blocks, twice, on a runner that remembers what it keeps: the second
    call picks only blocks not kept yet, and no block or byte is counted twice."""
    import poros.sss.tune as tune

    class Runner:
        block_manager = types.SimpleNamespace(
            blocks=[types.SimpleNamespace(block_id=i, weight_size_bytes=GIB) for i in range(4)],
            release_block=lambda block_id: None)

        def __init__(self):
            self.kept, self.calls = [], []

        def kept_blocks(self):
            return sorted(self.kept)

        def block_visits(self):
            return {0: 1, 1: 3, 2: 3, 3: 1}

        def keep_blocks(self, ids, device):
            self.calls.append(list(ids))
            self.kept += list(ids)

    runner = Runner()
    model = types.SimpleNamespace(poros_visits=True, get_decoder=lambda: types.SimpleNamespace(
        poros_visit_runner=runner))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device=None: 4 * GIB)
    monkeypatch.setattr(tune, "vram_budget", lambda device: 22 * GIB)
    first = tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, max_bytes=2 * GIB)
    second = tune.keep_visit_blocks(model, "cuda", budget=20 * GIB, max_bytes=2 * GIB)
    assert (first, second) == (2 * GIB, 2 * GIB)
    assert sorted(runner.kept) == [0, 1, 2, 3] and len(runner.kept) == 4  # each once
    assert first + second == sum(b.weight_size_bytes for b in Runner.block_manager.blocks)


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_another_family_s_updates_after_sizing_do_no_loop_work(monkeypatch, path):
    """A MoE model that does not run as visits: once the cache is sized at the full shape, each
    later update returns at once, as before the looped decoder's loop existed, and nothing of
    that loop is asked; on efficient with no cap set, nothing is sized. The sizing is as before."""
    from poros.train import compute as compute_mod

    asked = []
    real = compute_mod.RunCompute._visit_major

    def counting(self, *a, **k):
        asked.append(a)
        return real(self, *a, **k)

    monkeypatch.setattr(compute_mod.RunCompute, "_visit_major", counting)
    rc, model, _, calls = _compute(monkeypatch, path=path)
    for _ in range(5):
        _update(rc, model, [(8, 512)])
    assert asked == []
    assert calls == ([] if path == "efficient" else
                     [{"max_bytes": None, "budget": 23 * GIB, "longer": 0}])


def test_expert_optimizer_state_starts_in_host_ram_only_where_it_would_not_fit(monkeypatch):
    """Before update 1's step makes Adam's state: a MoE run's bf16 moments and remainders go to
    host RAM from the start only where update 1's peak, the state, the run's longest update and the
    cache headroom are past the VRAM the process may hold; else they stay on the GPU. Decided once,
    before the first step only."""
    import poros.sss.tune as tune

    class Opt:
        fp8 = False

        def __init__(self):
            self.host_state = False
            self.moved = 0
            p = type("P", (), {"dtype": torch.bfloat16, "device": torch.device("cuda"),
                               "numel": lambda self: GIB // 2, "element_size": lambda self: 2})()
            self.param_groups = [{"params": [p]}]
            self.state = {}

        def state_to_host(self):
            self.host_state = True
            self.moved += 1
            return 0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for budget, peak, moved in ((23 * GIB, 12 * GIB, 0), (12 * GIB, 7 * GIB, 1),
                                (16 * GIB, 10 * GIB + GIB // 2, 1), (16 * GIB, 9 * GIB, 0)):
        rc, model, _, _ = _compute(monkeypatch, path="efficient")
        model._poros_moe_store = object()
        rc.vram_budget = budget
        rc._t.optimizer = opt = Opt()
        monkeypatch.setattr(tune, "vram_budget", lambda dev, b=budget: b)
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None, p=peak: p)
        for _ in range(3):
            _update(rc, model, [(8, 512)])
        # 3 GiB of state (1 GiB of bf16 adapters, 3 copies) and 3 GiB of headroom
        assert opt.moved == moved, (budget, peak)
        assert ("optimizer_state" in rc.ran) == bool(moved)
        if moved:
            assert rc.ran["optimizer_state"].startswith("host: 3.00 GiB")
