"""A looped decoder's block-major order, visit-major (poros.train.visit_major), on the tiny
Inkling 2 Mini.

THE LOOP IS OFF IN THIS RELEASE (poros.core.config.VISIT_MAJOR_ENABLED, the one switch;
tests/moe/test_inkling2_visit_major_gate.py proves the gate). These tests switch it on
(``_visit_major_on``) so the code stays tested for the release that turns it on.

With it on, each visit runs for every micro-batch of an update before the next visit, and the
update is the sequential loop's, bit for bit (losses, every update's gradients, the adapters and
the optimizer state after them), streamed or resident, fp32 or bf16, keyed dropout, padded rows,
and a repeat run the same. A visit's attention block and experts are brought in and decoded once
for all the micro-batches instead of once each (counted)."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")
from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

from poros.core.sequential_rng import KeyedRng  # noqa: E402
from poros.train import visit_major  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402
from tests.moe.test_inkling2 import (  # noqa: E402
    _copies,
    _counting_decodes,
    _managed,
    _optimizer,
    _prepared,
)


@pytest.fixture(autouse=True)
def _visit_major_on(monkeypatch):
    """The loop under test, which this release ships switched off."""
    import poros.core.config

    monkeypatch.setattr(poros.core.config, "VISIT_MAJOR_ENABLED", True)


class _Engine:
    """What the visit-major driver reads of a trainer: the model, its device and its loss."""

    def __init__(self, m):
        self.model, self.device = m, torch.device("cpu")

    def _forward_blockwise_adapter_model(self, batch):
        return self.model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"),
                          labels=batch["labels"]).loss


def _batches(G, rows=2, length=16, pad=True, update=0):
    out = []
    for g in range(G):
        ids = tiny.ids(rows, length, seed=100 * update + g)
        mask = torch.ones_like(ids)
        if pad:  # a padded row: its last positions masked, as a collator pads it
            mask[0, -(3 + g):] = 0
        out.append({"input_ids": ids, "attention_mask": mask, "labels": ids})
    return out


def _train(m, visit_major_order, G=3, updates=2, pad=True, reuse=False, arena=None):
    """``updates`` updates of G micro-batches, keyed as the trainer keys a MoE run: the
    sequential loop's (``(loss / G).backward()`` a micro-batch) or visit-major. Returns each
    update's losses and gradients, then the adapters and optimizer state."""
    m.train()
    if reuse:
        m.get_decoder().poros_visit_runner.set_output_reuse(True)
    rng = KeyedRng(1234, torch.device("cpu"))
    rng.install(KeyedRng.layers_of(m))
    named = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    opt = _optimizer(named)
    runner = m.get_decoder().poros_visit_runner
    engine = _Engine(m)
    engine._visit_major_arena = arena  # the waiting gradients' host slabs (a GPU run's)
    out = []
    for update in range(updates):
        batches = _batches(G, pad=pad, update=update)
        rng.begin(update + 1)
        if visit_major_order:
            losses = visit_major._drive(engine, runner, batches, rng, None)
        else:
            losses = []
            for g, batch in enumerate(batches):
                rng.start(g)
                loss = engine._forward_blockwise_adapter_model(batch)
                (loss / G).backward()
                losses.append(loss.detach())
        rng.end()
        out += losses + [p.grad.clone() for _, p in named]
        opt.step()
        opt.zero_grad(set_to_none=True)
    state = [t.clone() for _, p in named for t in opt.state[p].values()
             if isinstance(t, torch.Tensor)]
    return out + [p.detach().clone() for _, p in named] + state


def _same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert x.dtype == y.dtype and torch.equal(x, y)


ARMS = {"resident": (False, 1), "streamed_1": (True, 1), "streamed_3": (True, 3)}


@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_visit_major_trains_the_sequential_update_bitwise(arm, dtype, cpu_bf16_backward):
    """A loop of two residual blocks (a pass takes a block state from the one before), 3
    micro-batches of 2 rows, one padded, keyed dropout 0.1: two updates visit-major end where
    the sequential loop's do, every tensor equal, and a repeat run gives the same bits."""
    streamed, block = ARMS[arm]
    want = _train(_prepared(dtype, streamed, block, dropout=0.1, shape="two_blocks_8"), False)
    for _ in range(2):
        got = _train(_prepared(dtype, streamed, block, dropout=0.1, shape="two_blocks_8"), True)
        _same(got, want)


@pytest.mark.parametrize("shape", ["one_block", "two_blocks_9"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_visit_major_is_exact_on_the_other_loop_shapes(shape, dtype, cpu_bf16_backward):
    """One residual block in the loop, and a loop with no layer after it; streamed."""
    want = _train(_prepared(dtype, True, 1, dropout=0.1, shape=shape), False)
    _same(_train(_prepared(dtype, True, 1, dropout=0.1, shape=shape), True), want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_visit_major_with_the_expert_output_reuse_is_exact(dtype, cpu_bf16_backward):
    """The visits' expert-output reuse on (a roomy run's): each micro-batch's visit finds its own
    kept output in its recompute (keyed by the micro-batch too), every one of them, and the
    update is the sequential loop's with the reuse on."""
    want = _train(_prepared(dtype, True, 1, dropout=0.1, shape="two_blocks_8"), False,
                  reuse=True)
    m = _prepared(dtype, True, 1, dropout=0.1, shape="two_blocks_8")
    got = _train(m, True, reuse=True)
    _same(got, want)
    visits = len(m.get_decoder().poros_visit_runner.schedule)
    assert sum(b.remat_hits for b in _managed(m)) == 2 * 3 * visits  # updates x G x visits
    assert all(not b._remat_by_key for b in _managed(m))


def test_unpadded_rows_and_one_micro_batch_are_exact():
    want = _train(_prepared(torch.float32, True, 1, dropout=0.1), False, G=1, pad=False)
    _same(_train(_prepared(torch.float32, True, 1, dropout=0.1), True, G=1, pad=False), want)


def test_the_loop_layers_later_micro_batches_wait_their_turn(monkeypatch):
    """Adapter gradients reach param.grad in the sequential loop's order: a loop layer's
    gradients from its later passes, for every micro-batch after the first, wait until the
    micro-batch before has added its last (then the update is exact). Added as they come, the
    update differs."""
    real = visit_major._Fold.add
    waited = []

    def counting(self, g, position, params, grads):
        real(self, g, position, params, grads)
        waited.append(sum(len(w) for w in self.waiting.values()))

    monkeypatch.setattr(visit_major._Fold, "add", counting)
    m = _prepared(torch.float32, False, dropout=0.1)
    want = _train(_prepared(torch.float32, False, dropout=0.1), False, updates=1)
    _same(_train(m, True, updates=1), want)
    loop = sum(1 for i in (2, 3) for p in m.get_decoder().layers[i].parameters()
               if p.requires_grad)
    # the two loop layers' adapters: two later passes each, two micro-batches after the first
    assert loop > 0 and max(waited) == 2 * 2 * loop

    def in_arrival_order(self, g, position, params, grads):
        for param, grad in zip(params, grads):
            self._apply(param, grad)
            self.next[id(param)] += 1

    monkeypatch.setattr(visit_major._Fold, "add", in_arrival_order)
    got = _train(_prepared(torch.float32, False, dropout=0.1), True, updates=1)
    assert not all(torch.equal(x, y) for x, y in zip(got, want))


def test_a_visit_s_block_and_experts_come_in_once_for_every_micro_batch(monkeypatch):
    """Streamed at block 1 (16 visits a forward), 3 micro-batches: the sequential loop copies
    each visit's attention block in at its forward and its backward for every micro-batch
    (3 x 2 x 16), visit-major once for all of them (2 x 16, less the last forward visit's,
    which stays for its backward); a visit's experts decode once for all the micro-batches."""
    counts = {}
    for order in (False, True):
        m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
        runner = m.get_decoder().poros_visit_runner
        copies = _copies(runner)
        decodes = _counting_decodes(monkeypatch)
        _train(m, order, updates=1)
        counts[order] = (copies["n"], decodes["n"])
        manager = runner.block_manager
        assert not any(p.data.numel() for b in range(manager.num_blocks)
                       for _, p in manager.get_block_named_parameters(b))  # all released
    assert counts[False][0] == 3 * 2 * 16 and counts[True][0] == 2 * 16 - 1
    # every visit, forward and backward, decodes each expert it routes to at most once
    experts = _managed(m)[0].num_experts
    assert counts[True][1] <= 2 * 16 * experts * 2 < counts[False][1]


def test_the_visit_witness_sees_every_visit_of_every_micro_batch(monkeypatch, tmp_path):
    """An asserted run's visit witness (poros.moe.inkling2.witness), visit-major: each micro-
    batch's visits are kept apart and compared with their recomputes, all of them, and the
    step passes; a recompute that differs is caught, naming its visit."""
    from poros.moe.inkling2.witness import VisitWitness

    def witnessed():
        m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
        runner = m.get_decoder().poros_visit_runner
        remats = sum(len(runner._managed_blocks(layer)) for layer, _ in runner.schedule)
        witness = runner.witness = VisitWitness(lambda: None, str(tmp_path),
                                                visits_per_forward=len(runner.schedule),
                                                remats_per_forward=remats)
        for block in _managed(m):
            block.visit_witness = witness
        return m, witness, len(runner.schedule) + remats

    m, witness, per_forward = witnessed()
    _train(m, True, updates=1)
    assert len(witness._flags) == 3 * per_forward
    witness.check(0, 1.0)
    assert witness.last_compared == 3 * per_forward and witness.mismatches == 0

    from poros.core.errors import PorosStepCheckError

    m, witness, _ = witnessed()
    text = m.get_decoder()
    real = type(text).visit
    recomputes = []

    def flipped(self, layers, pass_idx, hidden, blocks, messages, ctx):
        hidden, appended = real(self, layers, pass_idx, hidden, blocks, messages, ctx)
        if torch.is_grad_enabled() and (tuple(layers), pass_idx) == ((3,), 1):
            recomputes.append(1)
            if len(recomputes) == 3:  # micro-batch 2's recompute, the last of the visit's
                hidden = hidden + 1
        return hidden, appended

    monkeypatch.setattr(type(text), "visit", flipped)
    _train(m, True, updates=1)
    monkeypatch.undo()
    with pytest.raises(PorosStepCheckError) as caught:
        witness.check(0, 1.0)
    assert caught.value.witness["first_visit"] == {"layer": 3, "pass": 1}
    assert caught.value.witness["mismatches"] == 1


def test_a_failure_part_way_leaves_nothing_behind(monkeypatch):
    """A visit's backward raises part way: the runner is back to one forward at a time, its
    blocks released, the decode cache neither held nor full, no expert output kept, and every
    adapter's gradient is what it was before the update (none), though later visits had added
    theirs."""
    from poros.moe.store import EXPERT_DQ_CACHE

    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    m.train()
    m.get_decoder().poros_visit_runner.set_output_reuse(True)
    runner = m.get_decoder().poros_visit_runner
    rng = KeyedRng(1234, torch.device("cpu"))
    rng.install(KeyedRng.layers_of(m))
    real = visit_major._backward
    real_visit = type(runner).run_visit
    seen = []

    def snapshot(runner, replay, buffer, fold, g, position):
        if (position, g) == (5, 1):  # the adapters' gradients before this visit's backward
            seen.append([None if p.grad is None else p.grad.clone() for p in m.parameters()
                         if p.requires_grad])
        return real(runner, replay, buffer, fold, g, position)

    def failing(self, key, tensors):
        if torch.is_grad_enabled() and (key.position, key.micro) == (5, 1):
            raise RuntimeError("boom")  # in the recompute: the gradients set aside
        return real_visit(self, key, tensors)

    monkeypatch.setattr(visit_major, "_backward", snapshot)
    monkeypatch.setattr(type(runner), "run_visit", failing)
    rng.begin(1)
    with pytest.raises(RuntimeError, match="boom"):
        visit_major._drive(_Engine(m), runner, _batches(3), rng, None)
    assert runner.lockstep is None and runner.hold is False
    assert not EXPERT_DQ_CACHE._held and not EXPERT_DQ_CACHE.enabled
    assert not EXPERT_DQ_CACHE._store and not EXPERT_DQ_CACHE._whole
    manager = runner.block_manager
    assert not any(p.data.numel() for b in range(manager.num_blocks)
                   for _, p in manager.get_block_named_parameters(b))
    # later visits had added theirs before the failure; none of it stays
    assert any(g is not None for g in seen[0])
    assert all(p.grad is None for p in m.parameters() if p.requires_grad)
    runner.release_outputs()  # what the trainer's failure path runs
    assert all(not b._remat_by_key for b in _managed(m))


def test_the_dataflow_and_what_it_holds_are_the_schedule_s():
    """The schedule's dataflow from the model's own decode: the tiny loop of one block (6
    layers, layers 2-3 three times: 10 visits). The bytes counted grow with the micro-batches
    beyond the first; the loop layers' waiting gradients are two passes of two layers' adapters
    for each micro-batch after the first."""
    m = _prepared(torch.float32, False, dropout=0.0)
    runner = m.get_decoder().poros_visit_runner
    sources, head = visit_major.dataflow(m.get_decoder(), runner)
    assert len(sources) == 10 == len(runner.schedule)
    assert sources[0] == [None]  # the embedding
    assert sources[1] == [0, None]  # layer 0 appended its input (the embedding) as a block
    assert 9 in head  # the last partial residual
    live = visit_major.live_gradients(sources, head)
    assert 1 <= live <= 11
    one = 2 * 16 * m.config.hidden_size * 4
    context = 2 * 2 * 16 * 16 * 4 + 16 * 16 * 8  # two masks, one distance table
    base = visit_major.extra_bytes(m, 1, 2, 16, 4)
    assert visit_major.extra_bytes(m, 3, 2, 16, 4) - base == 2 * ((10 + 1 + live) * one + context)
    # what the masks and table are, as the model builds them
    embed = torch.zeros(2, 16, m.config.hidden_size)
    ctx = m.get_decoder().build_context(embed, torch.ones(2, 16, dtype=torch.long), None)
    assert ctx.full_distance is ctx.sliding_distance
    assert sum(t.numel() * t.element_size() for t in (ctx.full_mask, ctx.sliding_mask,
                                                      ctx.full_distance)) == context
    loop = sum(p.numel() * p.element_size() for i in (2, 3)
               for p in m.get_decoder().layers[i].parameters() if p.requires_grad)
    assert loop > 0 and visit_major.held_gradient_bytes(m, 3) == 2 * 2 * loop
    assert visit_major.held_gradient_bytes(m, 1) == 0


# -- through the trainer -------------------------------------------------------------------


@pytest.fixture
def validated(monkeypatch):
    import poros.core.arch_registry as registry

    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


def _padded_loader(n, seq=16):
    rows = []
    for i, x in enumerate(tiny.ids(n, seq)):
        mask = torch.ones_like(x)
        mask[seq - 1 - i % 4:] = 0
        rows.append({"input_ids": x, "labels": x.clone(), "attention_mask": mask})
    return torch.utils.data.DataLoader(rows, batch_size=1)


def _trained(base, out, **overrides):
    from poros.train.trainer import PorosTrainer

    knobs = dict(output_dir=str(out), max_steps=2, save_steps=0, progress=False,
                 torch_dtype="float32", gradient_accumulation_steps=3, lora_dropout=0.1,
                 learning_rate=1e-2, warmup_steps=0)
    trainer = PorosTrainer.from_pretrained(str(base), **{**knobs, **overrides})
    trainer.train(_padded_loader(6))
    return trainer


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_the_trainer_runs_a_block_major_path_visit_major_and_records_it(validated, tmp_path,
                                                                         path):
    """path fast or efficient on a looped decoder trains visit-major (here on the CPU, where no
    GPU memory bounds it), says so in ran_path and ran_compute, and ends where path sequential
    does: losses, adapters and optimizer state, bit for bit."""
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    seq = _trained(base, tmp_path / "seq", path="sequential")
    bm = _trained(base, tmp_path / path, path=path)
    assert seq.ran_path == "sequential" and "visit_major" not in seq.compute.ran
    assert bm.ran_path == path
    assert bm.compute.ran["visit_major"] is True
    assert bm.compute.ran["visit_major_reason"] == "on: no GPU memory to size it against"
    assert bm.history.losses == seq.history.losses
    a, b = dict(seq.model.named_parameters()), dict(bm.model.named_parameters())
    trained = [n for n, p in a.items() if p.requires_grad]
    assert trained
    for name in trained:
        assert torch.equal(a[name], b[name]), name
        sa, sb = seq.optimizer.state[a[name]], bm.optimizer.state[b[name]]
        assert sa.keys() == sb.keys()
        for key in sa:
            assert torch.equal(sa[key], sb[key]), (name, key)


def test_a_block_major_path_is_selectable_and_unset_stays_sequential():
    """A looped decoder's block-major paths train (visit-major) where set: not refused before
    the download. Left unset on a GPU, the path is sequential, for a reason the run records,
    until visit-major is timed against it on a GPU."""
    from poros.core.config import LOOPED_DEFAULT_SEQUENTIAL, PorosConfig
    from poros.preflight.start import path_refusal_error

    released = {"model_type": "inkling2_loop", "text_config": {}}
    unset = PorosConfig(model_name_or_path="x")
    unset.apply_cuda_defaults(released)
    assert unset.path == "sequential" and unset.path_reason == LOOPED_DEFAULT_SEQUENTIAL
    for path in ("fast", "efficient"):
        assert path_refusal_error(PorosConfig(model_name_or_path="x", path=path),
                                  released) is None
    other = PorosConfig(model_name_or_path="x")
    other.apply_cuda_defaults({"model_type": "qwen3_moe"})
    assert other.path == "efficient" and other.path_reason is None


# -- the decision on a GPU (its memory queries stood in) -----------------------------------


def _compute_on_a_gpu(monkeypatch, m, room, G=3, rows=2, length=16, path="fast", bounded=False):
    """A RunCompute deciding for ``m`` on a GPU whose memory queries are stood in. ``bounded``:
    ``m``'s expert copies stay bounded as prepare_moe leaves a looped decoder (its caches and
    loop then wait for update 2: test_with_its_copies_bounded_it_waits_for_update_2); else
    unbounded, deciding on update 1 as these tests ask."""
    import types

    import poros.sss.tune as tune
    from poros.core.config import PorosConfig
    from poros.train.compute import RunCompute

    monkeypatch.setattr(tune, "growth_room", lambda device, budget=None, longer=0: room)
    monkeypatch.setattr(tune, "keep_visit_blocks", lambda *a, **k: 0)
    monkeypatch.setattr(tune, "grow_expert_cache", lambda *a, **k: None)
    # the waiting gradients' slabs (poros.core.boundary_offload) on this CPU: no streams to make
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: None)
    config = PorosConfig(model_name_or_path="x", dataset="synthetic", path=path,
                         max_seq_length=length, per_device_batch_size=rows,
                         gradient_accumulation_steps=G, torch_dtype="float32")
    from poros.moe.residency import COPY_AHEAD_ENV

    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)  # whatever the shell sets
    if not bounded:
        from poros.train.compute import _residency

        _residency(m).set_copy_ahead(0)
    rc = RunCompute(types.SimpleNamespace(config=config, device=torch.device("cuda"), model=m))
    rc.vram_budget = 1 << 40
    rc.cache_prepared(0)
    return rc


def test_on_a_gpu_it_waits_for_update_1_then_runs_where_it_fits(monkeypatch):
    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    rc = _compute_on_a_gpu(monkeypatch, m, room=need)
    assert rc.ran["visit_major"] is False
    assert rc.ran["visit_major_reason"] == "off until update 1 is measured"
    assert rc.visit_major_now(m, 3) is False  # update 1: the sequential loop, measured
    rc.cache_after_update(m, [(2, 16)] * 3)
    assert rc.visit_major_now(m, 3) is False  # its optimizer step has not run
    rc.stepped()
    assert rc.visit_major_now(m, 3) is True  # decided before update 2 chooses its loop
    assert rc.ran["visit_major_reason"].startswith("on: it holds")
    assert rc.visit_major_now(m, 1) is False  # one micro-batch: nothing to share
    rc.cache_before_update(m, [(2, 32)] * 3)  # beyond the full shape: sequential from here
    assert rc.visit_major_now(m, 3) is False
    assert "beyond the run's full shape" in rc.ran["visit_major_reason"]


def test_with_its_copies_bounded_it_waits_for_update_2(monkeypatch):
    """As prepare_moe leaves a looped decoder, its expert copies bounded (poros.moe.residency
    COPY_AHEAD_LOOPED): the loop, like the caches, is decided on update 2, the first update whose
    peak holds the optimizer's state."""
    from poros.moe.residency import COPY_AHEAD_ENV, COPY_AHEAD_LOOPED
    from poros.train.compute import CACHE_WAITS_FOR_STATE, WAITS_FOR_STATE, _residency

    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)
    m = _prepared(torch.float32, False, dropout=0.0)
    assert _residency(m).copy_ahead == 0  # on this CPU: no copy stream, no bound
    _residency(m)._engine._stream = object()  # stands in for a CUDA copy stream
    _residency(m).set_copy_ahead(COPY_AHEAD_LOOPED)
    assert _residency(m).copy_ahead == COPY_AHEAD_LOOPED
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    rc = _compute_on_a_gpu(monkeypatch, m, room=need, bounded=True)
    assert rc.ran["moe_expert_cache_reason"] == CACHE_WAITS_FOR_STATE
    rc.cache_after_update(m, [(2, 16)] * 3)  # update 1
    rc.stepped()
    assert rc.visit_major_now(m, 3) is False  # update 2: still the sequential loop, measured
    assert rc.ran["visit_major_reason"] == WAITS_FOR_STATE
    rc.cache_after_update(m, [(2, 16)] * 3)
    rc.stepped()
    assert rc.visit_major_now(m, 3) is True  # decided before update 3 chooses its loop
    assert rc.ran["visit_major_reason"].startswith("on: it holds")


def test_on_a_gpu_without_room_it_trains_sequentially_and_says_why(monkeypatch):
    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    rc = _compute_on_a_gpu(monkeypatch, m, room=need - 1)
    rc.cache_after_update(m, [(2, 16)] * 3)
    rc.stepped()
    assert rc.visit_major_now(m, 3) is False
    assert rc.ran["visit_major"] is False
    assert rc.ran["visit_major_reason"].startswith("off: it holds")
    rc = _compute_on_a_gpu(monkeypatch, _prepared(torch.float32, False, dropout=0.0), room=1 << 40,
                           G=1)
    rc.cache_after_update(m, [(2, 16)])
    rc.stepped()
    assert rc.visit_major_now(m, 1) is False
    assert rc.ran["visit_major_reason"] == "off: one micro-batch an update, nothing to share"


@pytest.mark.parametrize("short", [0, 1])
def test_its_bytes_are_left_free_by_the_reuse_and_the_reuse_counts_every_micro_batch(
        monkeypatch, short):
    """Visit-major on: the expert-output reuse holds an entry per visit of every micro-batch, so
    its bytes count G times, beside what the loop itself holds: with room for exactly that it
    goes on, with a byte less it stays off."""
    import poros.sss.tune as tune
    from poros.plan.estimate import visit_reuse_bytes

    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    reuse = int(visit_reuse_bytes(m.config.to_dict(), [(2, 16)]))
    total = need + 3 * reuse - short
    asked = []
    rc = _compute_on_a_gpu(monkeypatch, m, room=total)
    monkeypatch.setattr(tune, "growth_room",
                        lambda device, budget=None, longer=0: asked.append(longer)
                        or total - longer)
    rc.cache_after_update(m, [(2, 16)] * 3)
    rc.stepped()
    assert rc.visit_major_now(m, 3) is True
    assert asked[:2] == [0, need]  # the loop's room, then the reuse's beside the loop's bytes
    assert rc.ran["moe_visit_reuse"] is (short == 0)


def test_poros_run_s_own_head_trains_visit_major_bitwise(validated, tmp_path, monkeypatch):
    """poros.Run on path fast: a batch of three chats of different lengths (padded) goes through
    as three micro-batches, visit-major, each with the caller's loss on its logits; the outputs,
    the adapters and the optimizer state after two steps are path sequential's, bit for bit."""
    import poros.core.card
    from poros import data as pdata
    from poros.train.run import Run
    from tests.conftest import as_linux
    from tests.moe.test_run_moe import Tok

    as_linux(monkeypatch, poros.core.card)
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    rows = [{"messages": [{"role": "user", "content": "q" * (1 + i)},
                          {"role": "assistant", "content": f"a{i} " * (2 + i)}]}
            for i in range(3)]
    runs = {}
    for path in ("sequential", "fast"):
        run = Run.create(str(base), rank=8, lr=1e-2, length=32, output_dir=str(tmp_path / path),
                         save_steps=0, progress=False, warmup_steps=0, tokenizer=Tok(),
                         path=path, torch_dtype="float32", lora_dropout=0.1,
                         per_device_batch_size=1)
        data = pdata.chats(rows, Tok(), batch_size=3, length=32)
        losses = []
        for step in range(2):
            losses.append(run.forward_backward(data.batch(step)).loss)
            run.optim_step()
        runs[path] = (run, losses)
    seq, fast = runs["sequential"][0]._engine, runs["fast"][0]._engine
    assert seq.ran_path == "sequential" and fast.ran_path == "fast"
    assert fast.compute.ran["visit_major"] is True
    assert runs["fast"][1] == runs["sequential"][1]
    a, b = dict(seq.model.named_parameters()), dict(fast.model.named_parameters())
    for name, param in a.items():
        if param.requires_grad:
            assert torch.equal(param, b[name]), name
            for key, value in seq.optimizer.state[param].items():
                assert torch.equal(value, fast.optimizer.state[b[name]][key]), (name, key)


def _bounded_run(validated, tmp_path, monkeypatch, path):
    """A poros.Run of the tiny looped checkpoint on this CPU, its copies taken as bounded (as on
    CUDA, where the residency has a copy stream): the expert cache's sizing calls recorded."""
    import poros.core.card
    import poros.sss.tune as tune
    import poros.train.compute as compute_mod
    from poros.train.run import Run
    from tests.conftest import as_linux
    from tests.moe.test_run_moe import Tok

    as_linux(monkeypatch, poros.core.card)
    monkeypatch.setattr(compute_mod, "_bounded_loop",
                        lambda model: bool(getattr(model, "poros_visits", False)))
    calls = []
    monkeypatch.setattr(tune, "grow_expert_cache",
                        lambda *a, **k: calls.append(1) and None)
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    run = Run.create(str(base), rank=8, lr=1e-2, length=32, output_dir=str(tmp_path / "run"),
                     save_steps=0, progress=False, warmup_steps=0, tokenizer=Tok(), path=path,
                     torch_dtype="float32", per_device_batch_size=1)
    return run, calls


def _step(run, i):
    from poros import data as pdata
    from tests.moe.test_run_moe import Tok

    rows = [{"messages": [{"role": "user", "content": "q" * (1 + j)},
                          {"role": "assistant", "content": f"a{j} " * (2 + j)}]}
            for j in range(3)]
    run.forward_backward(pdata.chats(rows, Tok(), batch_size=3, length=32).batch(i))
    run.optim_step()


@pytest.mark.parametrize("path", ["fast", "sequential"])
def test_a_rewind_to_a_start_without_moments_sizes_as_a_fresh_run(
        validated, tmp_path, monkeypatch, path):
    """run.save("start"), an update, then run.load(start) on the same run: the optimizer holds
    no moments again, so a bounded looped decoder's sizing goes back to a fresh run's
    (RunCompute.state_cleared): the first replayed update does not size, the second does
    (before update 3), and the record says it waits for update 2 again."""
    from poros.train.compute import CACHE_WAITS_FOR_STATE

    run, calls = _bounded_run(validated, tmp_path, monkeypatch, path)
    compute = run._engine.compute
    start = run.save("start")
    _step(run, 0)
    _step(run, 1)
    _step(run, 2)  # sized before update 3
    assert calls and compute._steps == 3
    calls.clear()
    run.load(start)
    assert compute._steps == 0 and compute._pending is None and not compute._sized
    assert compute.ran["moe_expert_cache_reason"] == CACHE_WAITS_FOR_STATE
    _step(run, 0)
    _step(run, 1)
    assert calls == []  # the first replayed update's peak held no moments
    _step(run, 2)
    assert calls  # sized before update 3, on update 2


@pytest.mark.parametrize("path", ["fast", "sequential"])
def test_a_rewind_to_a_stepped_checkpoint_keeps_its_moments_counted(
        validated, tmp_path, monkeypatch, path):
    """run.load of a checkpoint saved after a step, on the same run: its moments are restored, so
    the next update's peak holds them and the sizing state is kept (RunCompute.state_restored)."""
    from poros.train.compute import CACHE_WAITS_FOR_STATE

    run, calls = _bounded_run(validated, tmp_path, monkeypatch, path)
    compute = run._engine.compute
    _step(run, 0)
    one = run.save("one")
    _step(run, 1)
    run.load(one)
    assert compute._steps >= 1
    assert compute.ran["moe_expert_cache_reason"] != CACHE_WAITS_FOR_STATE
    calls.clear()
    _step(run, 1)
    _step(run, 2)
    assert calls  # the replayed update 2, whose peak held the moments, sized the next


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_the_plan_counts_the_visit_major_state_on_either_path(path):
    """What a block-major path holds beyond the sequential loop (poros.plan.estimate.path_extra),
    Inkling 2 Mini's release config, 1 x 8 at 512 tokens, rank 16: every micro-batch's 48 visit
    outputs and the embedding, with a gradient each (a bound), in VRAM on either path, where
    another model's efficient path keeps its block inputs in host RAM. The loop layers' waiting
    adapter gradients are not in the plan's host figure: the run checks the host RAM free when it
    decides (the test below). The same config without its loop is planned as before."""
    from poros.core.config import PorosConfig
    from poros.plan.estimate import _HOST_SLACK, path_extra
    from tests.moe.test_visit_reuse_plan import MODEL, TEXT

    cfg = PorosConfig(model_name_or_path="x", path=path, max_seq_length=512,
                      per_device_batch_size=1, gradient_accumulation_steps=8, lora_rank=16)
    plain_model = {**MODEL, "text_config": {k: v for k, v in TEXT.items() if k != "loop_config"}}
    looped, plain = path_extra(cfg, MODEL, None, "moe"), path_extra(cfg, plain_model, None, "moe")
    one = 512 * 2304 * 4
    state = 2 * 8 * 49 * one
    held = 8 * 24 * one  # the plain model's block inputs (fast: in VRAM; efficient: host RAM)
    grown = state - (held if path == "fast" else 0)
    assert looped.vram * 2**30 - plain.vram * 2**30 == pytest.approx(grown, abs=1)
    assert looped.host * 2**30 == pytest.approx(_HOST_SLACK, abs=1)
    assert "visit outputs" in looped.what and "visit outputs" not in plain.what
    from poros.plan.estimate import VISIT_MAJOR_WAITING_AT_RUN

    assert VISIT_MAJOR_WAITING_AT_RUN in looped.what
    # one layer's experts decoded (128 x 3 x 2304 x 1152 x 2 B), counted with either word for
    # the experts' width: the release's config.json, or the official layout's
    decoded = 128 * 3 * 2304 * 1152 * 2
    assert f"{decoded / 2**30:.2f} GiB of one MoE layer's experts" in looped.what
    official = {**MODEL, "text_config": {k: v for k, v in TEXT.items()
                                         if k != "intermediate_size"}}
    again = path_extra(cfg, official, None, "moe")
    assert again is not None
    assert f"{decoded / 2**30:.2f} GiB of one MoE layer's experts" in again.what


def test_on_a_gpu_without_host_ram_for_the_waiting_gradients_it_trains_sequentially(monkeypatch):
    """Room on the device, but the loop layers' waiting gradients (and the margin) beyond the
    host RAM free: the sequential loop, and why; with enough free, visit-major."""
    import poros.core.env

    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    waiting = visit_major.waiting_host_bytes(m, 3)
    assert waiting > 0
    for spare, on in ((-1, False), (0, True)):
        free = (waiting + visit_major.HOST_MARGIN + spare) / 2**30
        monkeypatch.setattr(poros.core.env, "host_ram_free", lambda free=free: free)
        rc = _compute_on_a_gpu(monkeypatch, m, room=need)
        rc.cache_after_update(m, [(2, 16)] * 3)
        rc.stepped()
        assert rc.visit_major_now(m, 3) is on
        assert rc.ran["visit_major_reason"].startswith("on" if on else "off: its loop layers'")


def _cpu_arena(monkeypatch, slab):
    """poros.core.boundary_offload's host slabs, here on the CPU (no streams to make; slabs of
    ``slab`` bytes; page-locking is refused without CUDA, so they are ordinary RAM, the
    fallback a host that refuses to page-lock takes)."""
    from poros.core import boundary_offload as bo

    monkeypatch.setattr(bo, "SLAB_BYTES", slab)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: None)
    monkeypatch.setenv("POROS_BOUNDARY_HOST_MAX", "1G")
    return bo.BoundaryOffload(torch.device("cpu"))


def _slab_bytes(arena):
    from poros.core import boundary_offload as bo

    return (arena.stats["slabs"] + arena.stats["pageable_slabs"]) * bo.SLAB_BYTES


def test_the_counted_host_bytes_are_what_the_slabs_lock(monkeypatch):
    """``carved_bytes`` is the slabs' own rule: sizes carved in order from slabs of 4 KiB (each
    buffer aligned, a new slab where the next does not fit, one larger than a slab not carved)
    lock exactly what it counts, in whole slabs, never a power of two per buffer."""
    arena = _cpu_arena(monkeypatch, 4096)
    sizes = [1000, 3000, 100, 4096, 513, 512, 5000, 2048, 2049, 7, 4000]
    carved = [arena._buffer(n) is not None for n in sizes]
    assert carved == [n <= 4096 for n in sizes]
    assert _slab_bytes(arena) == visit_major.carved_bytes(sizes) == 6 * 4096


def test_waiting_gradients_in_host_slabs_change_no_bit_and_lock_what_was_counted(monkeypatch):
    """The waiting gradients copied into the slabs (small ones here, so many), as on a GPU:
    two updates end where the sequential loop does, bit for bit; the slabs hold exactly the
    bytes counted before the run (``waiting_host_bytes``), reused by the second update."""
    arena = _cpu_arena(monkeypatch, 64 << 10)
    want = _train(_prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8"), False)
    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    got = _train(m, True, arena=arena)
    _same(got, want)
    assert arena.stats["offloaded"] == 2 * len(visit_major.waiting_sizes(m, 3)) > 0
    assert arena.stats["kept_on_device"] == 0
    assert _slab_bytes(arena) == visit_major.waiting_host_bytes(m, 3)
    assert visit_major.waiting_host_bytes(m, 3) > visit_major.held_gradient_bytes(m, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_failed_update_puts_back_every_gradient_it_found(monkeypatch, dtype,
                                                           cpu_bf16_backward):
    """Gradients already there (an earlier call of the same update, as poros.Run's), then a
    visit-major update that fails in the middle of its backward, after other visits' gradients
    were added: every adapter gradient is again the tensor it was, with the bits it had, and
    those that had none have none. The same update without the failure adds to them exactly
    as the sequential loop does."""
    def update(fail):
        m = _prepared(dtype, True, 1, dropout=0.1, shape="two_blocks_8")
        m.train()
        params = [p for p in m.parameters() if p.requires_grad]
        gen = torch.Generator().manual_seed(7)
        for i, p in enumerate(params):  # some had a gradient, some not
            if i % 3:
                p.grad = torch.randn(p.shape, generator=gen).to(p.dtype)
        found = [(p.grad, None if p.grad is None else p.grad.clone()) for p in params]
        runner = m.get_decoder().poros_visit_runner
        rng = KeyedRng(1234, torch.device("cpu"))
        rng.install(KeyedRng.layers_of(m))
        real = type(runner).run_visit

        def failing(self, key, tensors):
            if fail and torch.is_grad_enabled() and (key.position, key.micro) == (7, 2):
                raise RuntimeError("boom")
            return real(self, key, tensors)

        monkeypatch.setattr(type(runner), "run_visit", failing)
        rng.begin(1)
        if fail:
            with pytest.raises(RuntimeError, match="boom"):
                visit_major._drive(_Engine(m), runner, _batches(3), rng, None)
        else:
            visit_major._drive(_Engine(m), runner, _batches(3), rng, None)
            rng.end()
        monkeypatch.undo()
        return m, params, found

    m, params, found = update(fail=True)
    for p, (obj, bits) in zip(params, found, strict=True):
        assert p.grad is obj
        assert (bits is None and p.grad is None) or torch.equal(p.grad, bits)
    # without the failure: the found gradients untouched, the sums the sequential loop's
    m, params, found = update(fail=False)
    for p, (obj, bits) in zip(params, found, strict=True):
        assert bits is None or (torch.equal(obj, bits) and p.grad is not obj)
    seq = _prepared(dtype, True, 1, dropout=0.1, shape="two_blocks_8")
    seq.train()
    sp = [p for p in seq.parameters() if p.requires_grad]
    for p, (_, bits) in zip(sp, found, strict=True):
        p.grad = None if bits is None else bits.clone()
    rng = KeyedRng(1234, torch.device("cpu"))
    rng.install(KeyedRng.layers_of(seq))
    rng.begin(1)
    for g, batch in enumerate(_batches(3)):
        rng.start(g)
        (_Engine(seq)._forward_blockwise_adapter_model(batch) / 3).backward()
    rng.end()
    for a, b in zip(params, sp, strict=True):
        assert torch.equal(a.grad, b.grad)


def test_a_failed_update_keeps_nothing_alive_through_its_error(monkeypatch):
    """An out-of-memory error in the middle of a visit-major update's backward, caught and kept
    (as a poros.Run caller retrying smaller keeps it): none of the visit outputs the update
    made is still referenced, though the error and its traceback are."""
    import gc
    import types
    import weakref

    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    m.train()
    runner = m.get_decoder().poros_visit_runner
    rng = KeyedRng(1234, torch.device("cpu"))
    rng.install(KeyedRng.layers_of(m))
    made = []
    real_forward = visit_major._Replay._forward

    def recording(self, runner, key, tensors):
        real_forward(self, runner, key, tensors)
        made.extend(weakref.ref(t) for t in self.outs[self.g][key.position])

    real_visit = type(runner).run_visit

    def failing(self, key, tensors):
        if torch.is_grad_enabled() and (key.position, key.micro) == (7, 1):
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real_visit(self, key, tensors)

    monkeypatch.setattr(visit_major._Replay, "_forward", recording)
    monkeypatch.setattr(type(runner), "run_visit", failing)
    compute = types.SimpleNamespace(cache_before_update=lambda model, shapes: None,
                                    visit_major_now=lambda model, g: True,
                                    cache_after_update=lambda model, shapes: None,
                                    visit_major_off=lambda reason: None)
    trainer = _Engine(m)
    trainer.compute, trainer._sss_source = compute, None
    trainer.release_visit_outputs = runner.release_outputs
    trainer._ran_loop = lambda block_major: None
    rng.begin(1)
    with pytest.raises(RuntimeError, match="out of memory") as caught:
        visit_major.update(trainer, _batches(3), rng)
    gc.collect()
    assert caught.value.__traceback__ is not None and len(made) == 3 * 16
    assert [r for r in made if r() is not None] == []


def _updating(m):
    """A stand-in trainer for ``visit_major.update``: the model's own loss and logits, keyed
    states, and a compute that is on until it is told off (``off`` holds the reasons)."""
    import types

    runner = m.get_decoder().poros_visit_runner
    rng = KeyedRng(1234, torch.device("cpu"))
    rng.install(KeyedRng.layers_of(m))
    off = []
    compute = types.SimpleNamespace(cache_before_update=lambda model, shapes: None,
                                    visit_major_now=lambda model, g: not off,
                                    cache_after_update=lambda model, shapes: None,
                                    visit_major_off=off.append)
    trainer = _Engine(m)
    trainer.compute, trainer._sss_source, trainer.keyed_rng = compute, None, rng
    trainer.release_visit_outputs = runner.release_outputs
    trainer._ran_loop = lambda block_major: None
    trainer._forward_train_logits = lambda b: (m(input_ids=b["input_ids"],
                                                 attention_mask=b.get("attention_mask")).logits,
                                               None)
    return trainer, rng, off


def test_a_loss_with_a_direct_term_on_the_adapters_runs_sequentially():
    """poros.Run's own loss with a penalty on an adapter itself: the sequential loop's backward
    adds that term's gradient, which visit-major does not. Found at the head, before any
    gradient is added: the update returns None (the caller runs it sequentially), no gradient
    is touched, the witness's counts are as before, and the loop is off for the run, said why."""
    from poros.moe.inkling2.witness import VisitWitness
    from poros.train.compute import VISIT_MAJOR_HEAD

    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    m.train()
    runner = m.get_decoder().poros_visit_runner
    runner.witness = VisitWitness(lambda: None, "/nonexistent",
                                  visits_per_forward=len(runner.schedule))
    trainer, rng, off = _updating(m)
    adapter = next(p for n, p in m.named_parameters() if p.requires_grad and "lora_A" in n)

    def head(logits):
        return logits.float().mean() + 1e-3 * (adapter.float() ** 2).sum()

    before = runner.witness.mark()
    rng.begin(1)
    assert visit_major.update(trainer, _batches(3), rng, [head] * 3) is None
    assert off == [VISIT_MAJOR_HEAD]
    assert all(p.grad is None for p in m.parameters() if p.requires_grad)
    assert runner.witness.mark() == before and not runner.witness._kept
    assert runner.lockstep is None and all(not b._remat_by_key for b in _managed(m))
    # the same loss without the penalty runs visit-major
    trainer, rng, off = _updating(_prepared(torch.float32, True, 1, dropout=0.1,
                                            shape="two_blocks_8"))
    rng.begin(1)
    assert visit_major.update(trainer, _batches(3), rng,
                              [lambda logits: logits.float().mean()] * 3) is not None
    assert off == []


def test_a_parameter_that_trains_outside_the_visits_runs_sequentially():
    """A trainable parameter no visit owns (here the final block residual's query): visit-major
    would never compute its gradient, so the update runs sequentially, said why."""
    m = _prepared(torch.float32, False, dropout=0.0)
    m.get_decoder().final_input.query.requires_grad_(True)
    trainer, rng, off = _updating(m)
    rng.begin(1)
    assert visit_major.update(trainer, _batches(3), rng) is None
    assert len(off) == 1 and "final_input.query" in off[0]
    assert off[0].startswith("off: ")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_loss_that_draws_draws_what_the_sequential_loop_draws(dtype, cpu_bf16_backward):
    """poros.Run's own loss weighting each token by ``torch.rand_like``: each micro-batch's head
    draws from the generators as its own last visit left them, as in the sequential loop, so
    the weights, the losses and every gradient are the same bits (keyed dropout 0.1)."""
    def head(logits):
        return (logits.float() * torch.rand_like(logits.float())).mean()

    def run(order):
        m = _prepared(dtype, True, 1, dropout=0.1, shape="two_blocks_8")
        m.train()
        trainer, rng, _ = _updating(m)
        rng.begin(1)
        if order:
            losses = visit_major._drive(trainer, m.get_decoder().poros_visit_runner,
                                        _batches(3), rng, [head] * 3)
        else:
            losses = []
            for g, b in enumerate(_batches(3)):
                rng.start(g)
                value = head(trainer._forward_train_logits(b)[0])
                value.backward()
                losses.append(value.detach())
        rng.end()
        return losses + [p.grad for p in m.parameters() if p.requires_grad]

    _same(run(True), run(False))


def test_an_update_whose_keys_fail_their_check_puts_back_its_gradients(monkeypatch):
    """The keyed states' closing check (KeyedRng.end, a visit the keys never reached) fails
    after the backward: the update's gradients go, the ones it found stay, as for any failure
    of the update, so a caller that catches it cannot step on them."""
    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    for p in params[::2]:
        p.grad = torch.ones_like(p)
    found = [p.grad for p in params]
    trainer, rng, _ = _updating(m)

    def unkeyed():
        raise RuntimeError("[Poros keyed random states] the forward never reached the key")

    monkeypatch.setattr(rng, "finish", unkeyed)
    rng.begin(1)
    with pytest.raises(RuntimeError, match="never reached the key"):
        visit_major.update(trainer, _batches(3), rng)
    for p, grad in zip(params, found, strict=True):
        assert p.grad is grad
        assert grad is None or torch.equal(grad, torch.ones_like(grad))


@pytest.mark.parametrize("env", [{"POROS_BOUNDARY_PIN": "0"}, {"POROS_BOUNDARY_HOST_MAX": "0"}])
def test_waiting_gradients_the_slabs_decline_are_counted_on_the_gpu(monkeypatch, env):
    """No page-locked allowance for the slabs (POROS_BOUNDARY_PIN=0), or no ordinary RAM where
    page-locking is refused (POROS_BOUNDARY_HOST_MAX=0): the waiting gradients would stay on the
    GPU. The decision reserves the slabs first and counts what they decline against the GPU's
    room: with room for the loop alone it stays off, with room for both too it goes on."""
    import poros.core.env

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: None)
    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 1000.0)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    waiting = visit_major.held_gradient_bytes(m, 3)
    for room, on in ((need, False), (need + waiting, True)):
        rc = _compute_on_a_gpu(monkeypatch, m, room=room)
        rc.cache_after_update(m, [(2, 16)] * 3)
        rc.stepped()
        assert rc.visit_major_now(m, 3) is on
        assert rc.ran["visit_major_reason"].startswith("on: it holds" if on else "off: it holds")
        assert (rc._t._visit_major_arena is not None) is on


@pytest.mark.parametrize("dtype_bytes", [2, 4])
def test_the_decoded_layer_is_counted_in_the_run_s_dtype(dtype_bytes):
    """The store decodes a layer's experts in the run's compute dtype: an fp32 run's decoded
    layer is four bytes a weight, in what the decision counts and in the plan."""
    from poros.core.config import PorosConfig
    from poros.plan.estimate import path_extra
    from tests.moe.test_visit_reuse_plan import MODEL

    m = _prepared(torch.float32, False, dropout=0.0)
    c = m.config
    decoded = c.n_routed_experts * 3 * c.hidden_size * c.moe_intermediate_size * dtype_bytes
    assert visit_major.extra_bytes(m, 1, 2, 16, dtype_bytes) == decoded
    dtype = {2: "bfloat16", 4: "float32"}[dtype_bytes]
    cfg = PorosConfig(model_name_or_path="x", path="fast", max_seq_length=512,
                      per_device_batch_size=1, gradient_accumulation_steps=8, torch_dtype=dtype)
    release = 128 * 3 * 2304 * 1152 * dtype_bytes
    assert f"{release / 2**30:.2f} GiB of one MoE layer's experts" in path_extra(
        cfg, MODEL, None, "moe").what


@pytest.mark.parametrize("error", ["CUDA out of memory. Tried to allocate 2.00 GiB", "boom"])
def test_an_update_that_runs_out_of_memory_turns_visit_major_off(monkeypatch, error):
    """Out of memory part way through a visit-major update: the error is raised as before, and
    the run's later updates (a caller's retry) take the sequential loop, said why. Any other
    error leaves the choice as it was."""
    m = _prepared(torch.float32, True, 1, dropout=0.1, shape="two_blocks_8")
    m.train()
    runner = m.get_decoder().poros_visit_runner
    real = type(runner).run_visit

    def failing(self, key, tensors):
        if torch.is_grad_enabled() and (key.position, key.micro) == (7, 1):
            raise RuntimeError(error)
        return real(self, key, tensors)

    monkeypatch.setattr(type(runner), "run_visit", failing)
    trainer, rng, off = _updating(m)
    rng.begin(1)
    with pytest.raises(RuntimeError, match=error.split(".")[0]):
        visit_major.update(trainer, _batches(3), rng)
    if error == "boom":
        assert off == []
    else:
        assert off == ["off: an update ran out of memory visit-major (RuntimeError)"]


def test_its_bytes_are_left_free_once_not_again_at_the_full_shape(monkeypatch):
    """Decided on a short update 1, visit-major's bytes are left free when the caches grow; at
    the first update at the run's full shape the caches are sized again on a peak that update
    measured visit-major, which holds those bytes already: they are not left free twice."""
    import poros.sss.tune as tune

    m = _prepared(torch.float32, False, dropout=0.0)
    need = visit_major.extra_bytes(m, 3, 2, 16, 4)
    rc = _compute_on_a_gpu(monkeypatch, m, room=1 << 40)
    grown = []
    monkeypatch.setattr(tune, "grow_expert_cache",
                        lambda model, device, cap, *, budget=None, longer=0, **_:
                        grown.append(longer))
    rc.cache_after_update(m, [(2, 8)] * 3)  # update 1, shorter than the run's 16 tokens
    rc._full = (3, 2, 16)
    rc.stepped()
    assert rc.visit_major_now(m, 3) is True
    assert len(grown) == 1 and grown[0] >= need
    rc.cache_after_update(m, [(2, 16)] * 3)  # the first update at the full shape, visit-major
    rc.stepped()
    assert rc.visit_major_now(m, 3) is True
    assert len(grown) == 2 and grown[1] < need


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_the_plan_adds_nothing_where_one_micro_batch_trains_sequentially(path):
    """One micro-batch an update: a looped decoder's block-major path takes the sequential loop
    (VISIT_MAJOR_ONE), so the plan adds nothing on top of it; with two it counts the loop."""
    from poros.core.config import PorosConfig
    from poros.plan.estimate import VISIT_MAJOR_ONE_PLAN, path_extra
    from tests.moe.test_visit_reuse_plan import MODEL

    def extra(g):
        return path_extra(PorosConfig(model_name_or_path="x", path=path, max_seq_length=512,
                                      per_device_batch_size=8 // g,
                                      gradient_accumulation_steps=g), MODEL, None, "moe")

    one = extra(1)
    assert (one.vram, one.host, one.what) == (0.0, 0.0, VISIT_MAJOR_ONE_PLAN)
    assert extra(2).vram > 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_an_update_beyond_the_full_shape_turns_it_off_on_either_device(monkeypatch, device):
    """An update beyond the run's full shape: visit-major off for the run, said why, its slabs
    gone. Off a GPU it had been on from the start; on a GPU (memory queries stood in) it was
    still waiting for update 1's measurement."""
    import types

    from poros.core.config import PorosConfig
    from poros.train.compute import RunCompute

    m = _prepared(torch.float32, False, dropout=0.0)
    if device == "cuda":
        rc = _compute_on_a_gpu(monkeypatch, m, room=1 << 40)
        rc._t._visit_major_arena = object()
    else:
        config = PorosConfig(model_name_or_path="x", dataset="synthetic", path="fast",
                             max_seq_length=16, per_device_batch_size=2,
                             gradient_accumulation_steps=3, torch_dtype="float32")
        rc = RunCompute(types.SimpleNamespace(config=config, device=torch.device("cpu"),
                                              model=m))
        assert rc.visit_major_now(m, 3) is True
    rc.cache_after_update(m, [(2, 16)] * 3)
    rc.cache_before_update(m, [(2, 32)] * 3)  # beyond the full shape, before update 2
    assert rc.visit_major_now(m, 3) is False
    assert "beyond the run's full shape" in rc.ran["visit_major_reason"]
    assert getattr(rc._t, "_visit_major_arena", None) is None


def _looped_run(base, out, monkeypatch):
    import poros.core.card
    from poros.train.run import Run
    from tests.conftest import as_linux
    from tests.moe.test_run_moe import Tok

    as_linux(monkeypatch, poros.core.card)
    return Run.create(str(base), rank=8, lr=1e-2, length=32, output_dir=str(out), save_steps=0,
                      progress=False, warmup_steps=0, tokenizer=Tok(), path="fast",
                      torch_dtype="float32", lora_dropout=0.1, per_device_batch_size=1)


def _chats(n0):
    from poros import data as pdata
    from tests.moe.test_run_moe import Tok

    rows = [{"messages": [{"role": "user", "content": "q" * (1 + i)},
                          {"role": "assistant", "content": f"a{i} " * (2 + i)}]}
            for i in range(n0, n0 + 3)]
    return pdata.chats(rows, Tok(), batch_size=3, length=32).batch(0)


def _adapter_bytes(run):
    return {n: p.detach().clone() for n, p in run._engine.model.named_parameters()
            if p.requires_grad}


def test_a_detached_loss_in_a_later_call_s_last_head_keeps_the_call_before(validated, tmp_path,
                                                                           monkeypatch):
    """poros.Run, visit-major: a second call whose loss returns a detached value in its last
    head only (every head before it returns, then that head's gradient fails), still before the
    driver's backward writes any adapter gradient (its marker, _adapter_grads_began, not set).
    The update is not dropped: the first call steps alone, the same bytes as a one-call
    update."""
    heads = []

    def detached(lp, sub, **_):
        from poros import losses

        out = losses.get("cross_entropy")(lp, sub)
        heads.append(1)
        if len(heads) < 3:  # the call's first two heads, as any loss
            return out
        return type(out)(out.value.detach(), out.metrics)

    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    run = _looped_run(base, tmp_path / "a", monkeypatch)
    run.forward_backward(_chats(0))
    with pytest.raises(RuntimeError):
        run.forward_backward(_chats(10), loss=detached)
    assert len(heads) == 3  # every head returned, the last one's value detached
    assert not run._engine._adapter_grads_began and not run._broken
    run.optim_step()
    alone = _looped_run(base, tmp_path / "alone", monkeypatch)
    alone.forward_backward(_chats(0))
    alone.optim_step()
    a, b = _adapter_bytes(run), _adapter_bytes(alone)
    assert a and all(torch.equal(a[n], b[n]) for n in a)


def test_a_call_that_stops_in_the_visit_major_backward_drops_the_update(validated, tmp_path,
                                                                       monkeypatch):
    """The driver's backward began (its marker set), then the call stopped: poros.Run drops the
    update rather than step on what is left, as on the block-major and sequential paths."""
    from poros.core.errors import PorosStepCheckError

    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    run = _looped_run(base, tmp_path / "a", monkeypatch)
    run.forward_backward(_chats(0))
    real, seen = visit_major._backward, []

    def stopping(*args):
        seen.append(1)
        if len(seen) == 5:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(visit_major, "_backward", stopping)
    with pytest.raises(KeyboardInterrupt):
        run.forward_backward(_chats(10))
    assert run._engine._adapter_grads_began and run._broken
    with pytest.raises(PorosStepCheckError):
        run.optim_step()
