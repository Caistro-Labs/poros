"""Inkling 2 Mini's fused expert compute, what the CPU can check (the kernels' values, its
contract with the reference compute and its training run on CUDA: tests/gpu/test_inkling2_fused.py).

* ``moe_expert_compute: fused`` takes the family's softcapped experts (their own kernels), and says
  why not where a block is not one they compute;
* a card's check decides, once per configuration; a check that fails or raises takes the
  reference compute, and the run records the verdict;
* the next layers a looped decoder's experts prefetch are the visit schedule's, not layer + 1;
* block-major batching (whose kernels compute SiLU experts) leaves these blocks alone, and the
  fused extras (attention, norms, loss) are not installed on a looped decoder.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

from poros.moe.inkling2 import fused as F  # noqa: E402
from poros.moe.modules import ManagedMoeBlock  # noqa: E402
from poros.moe.prepare import MoeConfig, prepare_moe  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402

# tiny's schedule: layers 0-1, the loop 2-3 three times, then 4-5
SCHEDULE = [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (2, 2), (3, 2), (4, 0), (5, 0)]


@pytest.fixture(autouse=True)
def fresh_verdicts(monkeypatch):
    monkeypatch.setattr(F, "_VERDICTS", {})


def _blocks(dtype=torch.bfloat16):
    m = tiny.model(dtype)
    prepare_moe(m, MoeConfig(streamed=False, look_ahead=0))
    return m, [b for b in m.modules() if isinstance(b, ManagedMoeBlock)]


# -- the next layers ------------------------------------------------------------------------------


def test_a_looped_decoder_s_blocks_carry_its_visit_schedule():
    _, blocks = _blocks()
    assert all(b.visit_schedule == SCHEDULE for b in blocks)
    assert F.visit_following(blocks[3], (3, 0), +1) == [2, 3, 2, 3, 4, 5]  # back to the loop
    assert F.visit_following(blocks[3], (3, 2), +1) == [4, 5]
    assert F.visit_following(blocks[2], (2, 1), -1) == [3, 2, 1, 0]  # the backward's order
    assert F.visit_following(blocks[2], None, +1) is None  # no visit known: none


def _residency(layers=6, experts=2, capacity_layers=3):
    from poros.moe.contracts import ExpertLayout
    from poros.moe.residency import ExpertBlockManager
    from poros.moe.store import ExpertSlabArena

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


def test_after_the_loop_s_last_layer_a_pass_prefetches_the_loop_s_first():
    """Layer 3 ends the loop's first pass: the next visit is layer 2 (the second pass), so that
    is the layer whose experts start toward the device, and no other (the cache has room for
    more: layer 3 + 1 = 4, and 5, would be the wrong ones)."""
    store, res = _residency()
    res.ensure([(3, 0), (3, 1)])
    block = SimpleNamespace(layer_idx=3, num_experts=2, store=store, residency=res,
                            visit_schedule=SCHEDULE)
    F._prefetch(block, +1, (3, 0))
    assert [res.layer_resident(layer) for layer in range(6)] == [False, False, True, True, False,
                                                                  False]
    F._prefetch(block, -1, (3, 1))  # its backward goes to (2, 1), then (3, 0)
    assert [res.layer_resident(layer) for layer in range(6)] == [False, False, True, True, False,
                                                                  False]
    block.layer_idx = 5
    F._prefetch(block, -1, (5, 0))  # the last layer's backward: layer 4 next
    assert res.layer_resident(4)


def test_without_a_visit_nothing_is_prefetched():
    store, res = _residency()
    res.ensure([(3, 0), (3, 1)])
    block = SimpleNamespace(layer_idx=3, num_experts=2, store=store, residency=res,
                            visit_schedule=SCHEDULE)
    F._prefetch(block, +1, None)
    assert [res.layer_resident(layer) for layer in range(6)] == [False] * 3 + [True] + [False] * 2


# -- which blocks it takes ------------------------------------------------------------------------


def test_fused_takes_the_family_s_softcapped_experts():
    from poros.moe.fused import block_reason, model_reason

    m, blocks = _blocks()
    assert model_reason(m) is None  # on the CPU no check runs: the call says where it cannot
    block = blocks[0]
    assert block_reason(block) is None
    block.swiglu_limit = 7.0
    assert block_reason(block) == F.CLAMPED
    block.swiglu_limit = None
    adapter, block.adapter = block.adapter, None
    assert block_reason(block) == F.NO_ADAPTER
    block.adapter = adapter
    act, block.act_fn = block.act_fn, torch.nn.SiLU()
    assert block_reason(block) == F.NOT_SOFTCAPPED
    block.act_fn = act
    _, fp32 = _blocks(torch.float32)
    assert block_reason(fp32[0]) == F.NOT_BF16


def _cuda_block(rank=4):
    """A block as the check reads one, on a CUDA card as far as the check sees."""
    from poros.moe.adapters import ExpertLoraAdapter
    from poros.moe.contracts import ExpertLayout
    from poros.moe.inkling2.config import Inkling2LoopTextConfig
    from poros.moe.inkling2.modeling import SoftcappedSwiGLU

    store = SimpleNamespace(
        compute_dtype=torch.bfloat16, tensor_shapes={"gate_up_proj": (64, 64)},
        layout=ExpertLayout(num_layers=1, experts_per_layer=8, top_k=2,
                            tensor_names=("gate_up_proj", "down_proj")))
    return SimpleNamespace(
        act_fn=SoftcappedSwiGLU(Inkling2LoopTextConfig()), act_takes_up=True, swiglu_limit=None,
        store=store, adapter=ExpertLoraAdapter(8, 64, 32, rank=rank, alpha=8),
        gate=SimpleNamespace(weight=SimpleNamespace(device=torch.device("cuda", 0)), top_k=2),
        layer_idx=0, num_experts=8)


def _card(monkeypatch, probe):
    import poros.core.card as card

    monkeypatch.setattr(card, "capability", lambda device=None: (8, 9))
    monkeypatch.setattr(F, "_probe", probe)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_a_check_that_passes_runs_fused_and_is_kept(monkeypatch):
    from poros.moe.fused import block_reason

    calls = []

    def probe(key, act):
        calls.append(key)
        return {"path": "fused", "why": None, "measured": {"reference": {"out": 0.004}}}

    _card(monkeypatch, probe)
    block = _cuda_block()
    assert block_reason(block) is None and F.block_reason(block) is None
    assert len(calls) == 1  # kept for the process
    assert calls[0] == ("cuda:0", 64, 32, 2, 4, 2.0, False, 4.0, 25.0, 8)


def test_an_evaluation_after_training_reuses_the_setup_s_verdict(monkeypatch):
    """With LoRA dropout, the adapter in eval mode is the same configuration as in training:
    the check that ran at setup answers, nothing is probed again."""
    from poros.moe.adapters import ExpertLoraAdapter

    calls = []
    _card(monkeypatch, lambda key, act: calls.append(key) or {"path": "fused", "why": None})
    block = _cuda_block()
    block.adapter = ExpertLoraAdapter(8, 64, 32, rank=4, alpha=8, dropout=0.1)
    assert F.block_reason(block) is None
    block.adapter.eval()
    assert F.block_reason(block) is None
    assert len(calls) == 1 and calls[0][6] is True


def test_the_check_records_the_bytes_the_fused_path_decodes_a_layer(monkeypatch):
    _card(monkeypatch, lambda key, act: {"path": "fused", "why": None})
    verdict = F.check(_cuda_block())  # 8 experts, hidden 64, intermediate 32
    assert verdict["decode_bytes_per_layer"] == 8 * (2 * 32 * 64 + 64 * 32) * 2
    # at the release's sizes: 128 x (2,304 x 2,304 + 2,304 x 1,152) x 2 bytes, 1.90 GiB
    assert 128 * (2 * 1152 * 2304 + 2304 * 1152) * 2 == 2_038_431_744


def test_a_check_that_differs_or_raises_takes_the_reference_and_says_why(monkeypatch):
    from poros.moe.fused import block_reason

    differs = {"path": "reference", "why": f"{F.CHECK_DIFFERS}: dx relative error 0.3 > 0.02",
               "measured": {}}
    _card(monkeypatch, lambda key, act: dict(differs))
    assert block_reason(_cuda_block()) == differs["why"]

    tries = []

    def raising(key, act):
        tries.append(key)
        raise RuntimeError("compile failed")

    _card(monkeypatch, raising)
    why = block_reason(_cuda_block(rank=8))
    assert len(tries) == 2  # once more after freeing memory, then the reference
    assert why == f"{F.CHECK_RAISED}: RuntimeError: compile failed"


def _grads(seed=0, tokens=2000, experts=128):
    """Seven tensors shaped as the check's: out, dx [tokens, H], dw [tokens, top_k], the four
    adapter grads [experts, ...]."""
    g = torch.Generator().manual_seed(seed)
    shapes = [(tokens, 64), (tokens, 64), (tokens, 8), (experts, 16, 64), (experts, 64, 16),
              (experts, 16, 32), (experts, 64, 16)]
    return [torch.randn(*shape, generator=g) for shape in shapes]


def _rounded(want, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [t * (1 + 0.004 * torch.randn(t.shape, generator=g)) for t in want]


def test_the_check_measures_each_tensor_in_one_pass_and_records_its_time(monkeypatch):
    want = _grads()
    got = _rounded(want)
    single = {n: (F._rel(a, b), F._row_max(a, b), F._row_max_rms(a, b))
              for n, a, b in zip(F._NAMES, got, want)}
    passes, real = [], F._rows
    monkeypatch.setattr(F, "_rows", lambda a, b: passes.append(1) or real(a, b))
    measured = F._measure(got, want)
    assert len(passes) == len(F._NAMES)  # one pass a tensor for all three figures
    for n, (rel, row, rms) in single.items():
        assert measured["rel"][n] == pytest.approx(rel, rel=1e-5)
        assert measured["row_max"][n] == pytest.approx(row, rel=1e-6)
        assert measured["row_max_rms"][n] == pytest.approx(rms, rel=1e-6)
    _card(monkeypatch, lambda key, act: {"path": "fused", "why": None})
    assert F._choose(("cuda:0", 64, 32, 2, 4, 2.0, False, 4.0, 25.0, 8), None)["seconds"] >= 0


def test_bf16_sized_errors_pass_the_check_s_bounds():
    want = _grads()
    measured = {"layer": F._measure(_rounded(want), want)}
    assert F._judge(measured) is None
    assert max(measured["layer"]["row_max"].values()) < F.ROW_TOL


@pytest.mark.parametrize("name, row, scale", [
    ("out", 1234, 1.5),  # one token's row 50% off: 1.1% of the whole tensor
    ("dx", 7, 0.9),
    ("dw", 1999, 1.5),
    ("dA_down", 77, 1.15),  # one expert's adapter grad 15% off: 1.3% of the whole tensor
    ("dB_gate_up", 0, 0.85),
])
def test_one_wrong_row_fails_the_check_where_the_whole_tensor_passes(name, row, scale):
    want = _grads()
    got = _rounded(want)
    i = F._NAMES.index(name)
    got[i] = got[i].clone()
    got[i][row] *= scale
    measured = {"layer": F._measure(got, want)}
    assert measured["layer"]["rel"][name] < F.REFERENCE_TOL  # the whole-tensor bound alone passes
    why = F._judge(measured)
    assert why is not None and why.startswith(F.CHECK_DIFFERS)
    assert f"layer {name} largest row error" in why


def test_a_small_row_wholly_wrong_fails_the_check():
    """A rarely routed expert's adapter grad, a fiftieth of the typical slice, wrong as a whole
    (its sign flipped): against the root-mean-square norm alone that is 4% off and would pass;
    against its own norm it is 200% off and fails."""
    want = _grads()
    i = F._NAMES.index("dA_gate_up")
    want[i] = want[i].clone()
    want[i][42] *= 0.02
    got = _rounded(want)
    got[i] = got[i].clone()
    got[i][42] = -want[i][42]
    measured = {"layer": F._measure(got, want)}
    assert measured["layer"]["row_max_rms"]["dA_gate_up"] < F.ROW_TOL  # the old measure misses it
    assert "layer dA_gate_up largest row error" in F._judge(measured)


def test_a_large_correct_row_passes_the_check():
    """A token whose row is fifteen times the typical one, 0.5% off (bf16-sized rounding): about
    7.5% of the root-mean-square norm (which the old measure would fail), 0.5% of its own."""
    want = _grads()
    i = F._NAMES.index("out")
    want[i] = want[i].clone()
    want[i][3] *= 15.0
    got = _rounded(want)
    got[i] = got[i].clone()
    got[i][3] = want[i][3] * 1.005
    measured = {"layer": F._measure(got, want)}
    assert measured["layer"]["row_max_rms"]["out"] > F.ROW_TOL
    assert measured["layer"]["row_max"]["out"] < 0.01
    assert F._judge(measured) is None


@pytest.mark.parametrize("hidden, inter, top_k, experts", [(64, 32, 2, 8), (256, 128, 4, 16)])
def test_the_reference_s_own_rounding_passes_the_check_at_small_shapes(hidden, inter, top_k,
                                                                       experts):
    """The tiny test model's and a toy's shapes, each check case: the reference compute against
    fp64 math of the same weights (the fused compute sits close to the fp64 side) is within every
    bound, the routing-weight grad's rows included (a row there is top-k entries, each a dot
    product whose rounding scales with its vectors, not with itself)."""
    from poros.moe.inkling2.config import Inkling2LoopTextConfig
    from poros.moe.inkling2.modeling import SoftcappedSwiGLU
    from poros.moe.modules import _ManagedExpertFunction

    act = SoftcappedSwiGLU(Inkling2LoopTextConfig())
    key = ("cpu", hidden, inter, top_k, 16, 2.0, False, 4.0, 25.0, experts)
    gen = torch.Generator().manual_seed(0)
    measured = {}
    for name, n_exp, tokens, routing, _, _ in F.check_cases(key):
        store, adapter, x, idx, w, gy = F._case(key, 0.0, gen, experts=n_exp, tokens=tokens,
                                                routing=routing)
        block = F._CheckBlock(store, adapter, act)
        measured[name] = F._measure(F._autograd(_ManagedExpertFunction, block, x, idx, w, gy),
                                    F._fp64(block, x, idx, w, gy), F.row_floors(top_k))
    assert F._judge(measured) is None, measured


def test_the_routing_weight_grad_s_wide_floor_is_for_top_2_or_fewer_only():
    assert F.row_floors(1) == F.row_floors(2) == {"dw": 1.0}
    assert F.row_floors(4) == F.row_floors(8) == {}
    # a top-8 dw row whose entries are 2% of the typical row and wholly wrong: the 0.1 floor
    # catches it, the wide one would not
    want = _grads()
    got = _rounded(want)
    i = F._NAMES.index("dw")
    want[i] = want[i].clone()
    want[i][9] *= 0.02
    got[i] = got[i].clone()
    got[i][9] = -want[i][9]
    assert "layer dw largest row error" in F._judge({"layer": F._measure(got, want,
                                                                          F.row_floors(8))})
    assert F._judge({"layer": F._measure(got, want, F.row_floors(2))}) is None


def test_a_wrong_routing_weight_row_still_fails():
    want = _grads()
    got = _rounded(want)
    i = F._NAMES.index("dw")
    got[i] = got[i].clone()
    got[i][10] = want[i][10] * 1.5  # one token's routing-weight grads 50% off
    assert "layer dw largest row error" in F._judge({"layer": F._measure(got, want)})


def test_an_fp64_case_is_held_to_its_own_bound():
    want = _grads()
    got = [t * 1.015 for t in want]  # 1.5%: within the reference bound, past the fp64 one
    assert F._judge({"layer": F._measure(got, want)}) is None
    assert "dropout_fp64 out relative error" in F._judge({"dropout_fp64": F._measure(got, want)})


def test_the_check_runs_the_layer_s_own_expert_count_one_crowded_expert_and_eval_s_kernels():
    key = ("cuda:0", 2304, 1152, 8, 16, 2.0, True, 4.0, 25.0, 128)
    cases = F.check_cases(key)
    assert [c[0] for c in cases] == ["layer", "one_expert", "dropout_fp64"]
    assert cases[0][1:4] == (128, F.CHECK_LAYER_TOKENS, "uneven")
    # a run that drops still has its no-dropout kernels checked: an evaluation launches those
    assert [c[4] for c in cases] == [0.0, 0.0, 0.25]
    assert [c[0] for c in F.check_cases(key[:6] + (False,) + key[7:])] == ["layer", "one_expert"]


def test_the_check_s_routings():
    gen = torch.Generator().manual_seed(0)
    cpu = torch.device("cpu")
    for routing, experts, tokens in (("one", 12, 96), ("uneven", 128, 256), ("even", 12, 96)):
        idx = F._routes(routing, tokens, experts, 8, gen, cpu)
        assert idx.shape == (tokens, 8)
        assert all(len(set(r)) == 8 for r in idx.tolist())  # distinct experts per token
        counts = torch.bincount(idx.reshape(-1), minlength=experts)
        assert counts[-1] == 0
        if routing == "one":
            assert counts[0] == tokens and (counts[9:] == 0).all()
        if routing == "uneven":
            hit = counts[counts > 0].float()
            assert hit.max() > 4 * hit.median() and (counts == 0).sum() >= 1


def test_the_probe_runs_its_cases_and_records_both_errors(monkeypatch):
    """The check's own code on the CPU at tiny sizes, the fused function stood in by the
    reference one (the kernels are CUDA's): every case runs, both errors are recorded for every
    tensor, identical computes pass, and a compute one row off in one case fails it."""
    import contextlib

    from poros.moe.inkling2.config import Inkling2LoopTextConfig
    from poros.moe.inkling2.modeling import SoftcappedSwiGLU
    from poros.moe.modules import _ManagedExpertFunction

    real_fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices=(), **kw: real_fork(devices=[]))
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    class StandIn(_ManagedExpertFunction):  # the reference compute, under the fused one's name
        pass

    monkeypatch.setattr(F, "InklingFusedFunction", StandIn)
    act = SoftcappedSwiGLU(Inkling2LoopTextConfig())
    key = ("cpu", 64, 32, 2, 4, 2.0, False, 4.0, 25.0, 8)
    with torch.no_grad():  # as from an evaluation's forward: the check still runs its backward
        verdict = F._probe(key, act)
    assert verdict["path"] == "fused", verdict["why"]
    assert set(verdict["measured"]) == {"layer", "one_expert"}
    for m in verdict["measured"].values():
        assert set(m["rel"]) == set(m["row_max"]) == set(m["row_max_rms"]) == set(F._NAMES)
        assert max(m["rel"].values()) == max(m["row_max"].values()) == 0.0
    assert verdict["bounds"] == {"rel": F.REFERENCE_TOL, "rel_fp64": F.FP64_TOL,
                                 "row_max": F.ROW_TOL, "row_floor": F.ROW_FLOOR,
                                 "row_floors": {"dw": 1.0}}  # top-2

    real_autograd, calls = F._autograd, {"n": 0}

    def autograd(fn, block, x, idx, w, gy):
        got = real_autograd(fn, block, x, idx, w, gy)
        if fn is StandIn:
            calls["n"] += 1
            if calls["n"] in (3, 4):  # both fused calls of the second case: token 5 15% off
                got[0] = got[0].clone()
                got[0][5] *= 1.15
        return got

    monkeypatch.setattr(F, "_autograd", autograd)
    verdict = F._probe(key, act)
    assert verdict["path"] == "reference"
    assert verdict["measured"]["one_expert"]["rel"]["out"] < F.REFERENCE_TOL
    assert verdict["why"].startswith(f"{F.CHECK_DIFFERS}: one_expert out largest row error")


@pytest.mark.parametrize("second", ["compile failed", "CUDA out of memory again"])
def test_a_retry_runs_with_nothing_of_the_failed_attempt_held(monkeypatch, second):
    """The first attempt raises out of memory holding a large tensor in its frame; by the retry
    that tensor is gone. A retry that fails otherwise gives the reference verdict with only the
    error's words; one that runs out of memory again stops the run (E_OOM)."""
    import gc
    import weakref

    from poros.core.errors import PorosOOMError

    class Held:  # stands in for the attempt's synthetic layer
        pass

    seen = []

    def probe(key, act):
        if not seen:
            layer = Held()
            seen.append(weakref.ref(layer))
            raise RuntimeError("CUDA out of memory")
        seen.append(seen[0]())
        raise RuntimeError(second)

    _card(monkeypatch, probe)
    gc.disable()  # what frees it must be the clearing, not a collection
    try:
        if "memory" in second:
            with pytest.raises(PorosOOMError):
                F._choose(("cuda:0", 64, 32, 2, 4, 2.0, False, 4.0, 25.0, 8), None)
            verdict = None
        else:
            verdict = F._choose(("cuda:0", 64, 32, 2, 4, 2.0, False, 4.0, 25.0, 8), None)
    finally:
        gc.enable()
    assert seen[1] is None
    if verdict is not None:
        seconds = verdict.pop("seconds")
        assert verdict == {"path": "reference", "measured": {},
                           "why": f"{F.CHECK_RAISED}: RuntimeError: {second}"}
        assert seconds >= 0


def _down(seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(8, 64, 32, generator=g).to(torch.bfloat16)


def test_the_down_weights_compare_bit_for_bit():
    wd = _down()
    assert bool(F._same_bits(wd, wd.clone()))
    for index, bit in ((0, 0x0001), (12345, 0x0040), (wd.numel() - 1, 0x4000)):
        flipped = wd.clone()
        flipped.view(-1).view(torch.int16)[index] ^= bit
        assert not bool(F._same_bits(wd, flipped))
    assert not bool(F._same_bits(wd, wd[:4]))  # another shape


def test_faults_that_keep_every_sum_are_caught():
    """Faults a sum-based digest misses: one bit flipped in every expert where half have it set
    (a flat sum cancels it), two experts' slabs exchanged, and two experts whose rows differ only
    by exchanging two unequal columns, exchanged (every per-row sum kept)."""
    wd = _down()
    first = wd.view(torch.int16)[:, 0, 0].clone()
    first[:4] |= 0x0040
    first[4:] &= ~0x0040
    base = wd.clone()
    base.view(torch.int16)[:, 0, 0] = first
    every = base.clone()
    every.view(torch.int16)[:, 0, 0] ^= 0x0040
    assert int(every.view(torch.int16).sum(dtype=torch.int64)) == int(
        base.view(torch.int16).sum(dtype=torch.int64))
    assert not bool(F._same_bits(base, every))
    swapped = wd.clone()
    swapped[[2, 5]] = wd[[5, 2]]
    assert not bool(F._same_bits(wd, swapped))
    cols = wd.clone()
    cols[5] = cols[2]
    cols[5, 7, [3, 9]] = cols[2, 7, [9, 3]]  # expert 5: expert 2 with two columns of row 7 swapped
    assert not torch.equal(cols[5, 7], cols[2, 7])
    exchanged = cols.clone()
    exchanged[[2, 5]] = cols[[5, 2]]
    rows = lambda t: t.view(torch.int16).sum(dim=-1, dtype=torch.int64)  # noqa: E731
    assert torch.equal(rows(exchanged), rows(cols))  # a per-row digest would miss it
    assert not bool(F._same_bits(cols, exchanged))


def test_the_bit_compare_works_a_few_experts_at_a_time(monkeypatch):
    monkeypatch.setattr(F, "COMPARE_EXPERTS", 3)
    wd = _down()
    late = wd.clone()
    late.view(torch.int16)[7, 63, 31] ^= 0x0002  # in the last, partial chunk
    assert bool(F._same_bits(wd, wd.clone())) and not bool(F._same_bits(wd, late))


def test_the_dropout_case_seeds_only_the_checked_card(monkeypatch):
    """The check's dropout call draws its masks twice from one seed: it seeds the CPU generator
    and the checked card's, never every card (``torch.manual_seed``)."""
    import contextlib

    from poros.moe.inkling2.config import Inkling2LoopTextConfig
    from poros.moe.inkling2.modeling import SoftcappedSwiGLU
    from poros.moe.modules import _ManagedExpertFunction

    real_fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices=(), **kw: real_fork(devices=[]))
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class StandIn(_ManagedExpertFunction):
        pass

    monkeypatch.setattr(F, "InklingFusedFunction", StandIn)
    seeded = []
    monkeypatch.setattr(torch, "manual_seed", lambda seed: pytest.fail("every card reseeded"))
    monkeypatch.setattr(torch.cuda, "manual_seed", lambda seed: seeded.append(seed))
    zero = torch.zeros(3, 2)
    monkeypatch.setattr(F, "build_plan", lambda *a: None)
    monkeypatch.setattr(F, "experts_forward", lambda *a, **k: (zero, None, None))
    monkeypatch.setattr(F, "experts_backward", lambda *a, **k: (zero, zero, [zero] * 4, None))
    monkeypatch.setattr(F, "_fp64", lambda *a: [zero] * 7)
    key = ("cpu", 64, 32, 2, 4, 2.0, True, 4.0, 25.0, 8)
    verdict = F._probe(key, SoftcappedSwiGLU(Inkling2LoopTextConfig()))
    assert "dropout_fp64" in verdict["measured"]
    assert seeded == []  # a CPU check seeds no card; on a card, that card's alone


def test_a_top_1_model_s_crowded_expert_routing_takes_every_token():
    idx = F._routes("one", 96, 5, 1, torch.Generator().manual_seed(0), torch.device("cpu"))
    assert idx.shape == (96, 1) and bool((idx == 0).all())


def test_the_check_s_key_holds_the_adapter_s_scaling_as_it_computes():
    from poros.moe.adapters import ExpertLoraAdapter

    block = _cuda_block()
    block.adapter = ExpertLoraAdapter(8, 64, 32, rank=4, alpha=0.5)  # the Python API allows it
    key = F._check_key(block)
    assert key[5] == 0.125
    store, adapter, *_ = F._case(("cpu", *key[1:]), 0.0, torch.Generator().manual_seed(0))
    assert adapter.scaling == 0.125  # the probe's adapter computes as the block's


def _witnessed_call(monkeypatch, backward_down, backward_h=None, hidden_grad=True,
                    weights_grad=False):
    """One witnessed InklingFusedFunction call with the kernels stood in (CPU): the forward
    uses ``wd`` as its down weights, the backward ``backward_down(wd)`` and ``backward_h(h)``;
    returns (whether the witness's two operands were equal, how many bit compares ran)."""
    from types import SimpleNamespace

    g = torch.Generator().manual_seed(3)
    h = torch.randn(12, 4, generator=g).to(torch.bfloat16)
    wd = torch.randn(8, 5, 4, generator=g).to(torch.bfloat16)
    monkeypatch.setattr(F, "build_plan", lambda *a: None)
    monkeypatch.setattr(F, "dropout_p", lambda block: 0.0)
    digests, real = [], F._same_bits
    monkeypatch.setattr(F, "_same_bits", lambda a, b: digests.append(1) or real(a, b))

    def forward(hidden, plan, block, states=None, visit=None, downs=None):
        if downs is not None:
            downs.append(wd)
        return hidden * 2, None, h

    def backward(hidden, w, gy, plan, block, states=None, visit=None, downs=None):
        if downs is not None:
            downs.append(backward_down(wd))
        return gy * 2, torch.ones_like(w), [], (backward_h or (lambda t: t))(h)

    monkeypatch.setattr(F, "experts_forward", forward)
    monkeypatch.setattr(F, "experts_backward", backward)
    monkeypatch.setattr(F, "accumulate_adapter_grads", lambda adapter, grads: None)
    compared = []
    witness = SimpleNamespace(saw_remat=lambda key, a, b: compared.append(torch.equal(a, b)))
    block = SimpleNamespace(remat_key=(0, 0), visit_witness=witness, _remat_hit=None,
                            num_experts=3, remat_keyed=False, adapter=None)
    x = torch.randn(6, 4, requires_grad=hidden_grad)
    w = torch.rand(6, 2, requires_grad=weights_grad)
    F.InklingFusedFunction.apply(x, torch.zeros(6, 2, dtype=torch.long), w, block).sum().backward()
    return compared == [True], len(digests)


def _flip_one(wd):
    out = wd.clone()
    out.view(torch.int16)[3, 2, 1] ^= 0x0040
    return out


def _swap_two(wd):
    out = wd.clone()
    out[[2, 5]] = wd[[5, 2]]
    return out


def _flip_every(wd):
    out = wd.clone()  # bit 6 of every expert's first weight
    out.view(torch.int16)[:, 0, 0] ^= 0x0040
    return out


def _exchange_columns(wd):
    out = wd.clone()  # expert 1's row 2 with two of its columns exchanged
    out[1, 2, [0, 3]] = wd[1, 2, [3, 0]]
    return out


@pytest.mark.parametrize("hidden_grad, weights_grad", [(True, False), (False, True)])
def test_a_witnessed_call_keeps_its_operand_whichever_input_needs_a_gradient(
        monkeypatch, hidden_grad, weights_grad):
    """A witnessed call whose backward runs (here because the routing weights need a gradient
    and the hidden input does not, or the other way round) compares its recompute's h with the
    backward's: equal ones pass, a changed one is caught."""
    assert _witnessed_call(monkeypatch, lambda wd: wd, None, hidden_grad, weights_grad)[0]

    def flip(h):
        out = h.clone()
        out.view(torch.int16)[0, 0] ^= 0x0040
        return out

    assert not _witnessed_call(monkeypatch, lambda wd: wd, flip, hidden_grad, weights_grad)[0]


def test_the_same_down_weights_cost_the_witness_no_read(monkeypatch):
    """The backward using the very tensor its recompute used, unchanged: equal, and nothing
    compared or read for the down weights."""
    assert _witnessed_call(monkeypatch, lambda wd: wd) == (True, 0)


@pytest.mark.parametrize("fault", [_flip_one, _swap_two, _flip_every, _exchange_columns])
def test_other_down_weights_in_the_backward_are_caught(monkeypatch, fault):
    """A down tensor other than the recompute's (a flipped bit, two experts' slabs exchanged,
    one bit flipped in every expert, two columns of a row exchanged) is compared with it bit
    for bit and caught; an equal copy passes."""
    equal, compared = _witnessed_call(monkeypatch, fault)
    assert not equal and compared == 1
    assert _witnessed_call(monkeypatch, lambda wd: wd.clone()) == (True, 1)


def test_a_down_tensor_written_in_place_through_torch_is_reported_at_once(monkeypatch):
    def write(wd):
        wd.view(torch.int16)[0, 0, 0] ^= 0x0001  # the same tensor, its version moved on
        return wd

    equal, taken = _witnessed_call(monkeypatch, write)
    assert not equal and taken == 0  # the version moved on: reported at once, nothing read


def _oom():
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.90 GiB")


def _probe_sequence(*outcomes):
    """A stand-in probe that raises or returns ``outcomes`` in turn, and counts its calls."""
    calls = []

    def probe(key, act):
        calls.append(key)
        out = outcomes[min(len(calls), len(outcomes)) - 1]
        if isinstance(out, BaseException):
            raise out
        return dict(out)

    return probe, calls


FUSED = {"path": "fused", "why": None, "measured": {}}


@pytest.mark.parametrize("error", [_oom(), RuntimeError("CUDA error: out of memory"),
                                   MemoryError(), torch.cuda.OutOfMemoryError(""),
                                   torch.cuda.OutOfMemoryError("allocation failed")])
def test_a_check_out_of_memory_twice_stops_the_run_and_keeps_no_verdict(monkeypatch, error):
    """Out of memory on both tries (torch's own error, the plain RuntimeError form, or a
    MemoryError): E_OOM naming both remedies, from the last error; nothing cached, so a later
    check (another run in this process, the card now free) probes again and takes fused."""
    from poros.core.errors import PorosOOMError

    probe, calls = _probe_sequence(error, error)
    _card(monkeypatch, probe)
    block = _cuda_block()
    with pytest.raises(PorosOOMError) as err:
        F.block_reason(block)
    assert err.value.code == "E_OOM" and len(calls) == 2
    assert err.value.info.remediation == F.CHECK_OUT_OF_MEMORY_FIX
    assert err.value.reference_remedy == F.CHECK_OUT_OF_MEMORY_FIX
    assert err.value.__cause__ is error
    assert F._VERDICTS == {}
    probe, calls = _probe_sequence(FUSED)
    _card(monkeypatch, probe)
    assert F.block_reason(block) is None and len(calls) == 1


def test_out_of_memory_is_torch_s_type_or_the_plain_error_s_words():
    from poros.moe.card_check import is_out_of_memory

    assert is_out_of_memory(torch.cuda.OutOfMemoryError(""))  # by type, whatever its words
    assert is_out_of_memory(torch.OutOfMemoryError("allocation failed"))
    assert is_out_of_memory(RuntimeError("CUDA error: out of memory"))
    assert is_out_of_memory(MemoryError())
    assert not is_out_of_memory(RuntimeError("allocation failed"))  # plain, without the words
    assert not is_out_of_memory(ValueError("out of memory"))
    assert not is_out_of_memory(None)


def test_the_on_card_step_check_takes_a_wordless_typed_error_as_no_room(tmp_path):
    from poros.core.config import PorosConfig
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    def load():
        raise torch.cuda.OutOfMemoryError("")

    config = PorosConfig(model_name_or_path=str(tmp_path), output_dir=str(tmp_path / "run"))
    with pytest.raises(PorosStepCheckError) as err:
        card_check.run("inkling2_loop", config, torch.device("cpu"), load=load,
                       moe_config=lambda m, s: None, model_json=None)
    assert err.value.witness["differs"] == ["no room"]


def test_a_check_out_of_memory_once_retries_and_takes_fused(monkeypatch):
    probe, calls = _probe_sequence(_oom(), FUSED)
    _card(monkeypatch, probe)
    assert F.check(_cuda_block())["path"] == "fused" and len(calls) == 2


@pytest.mark.parametrize("first, last, stops", [
    (_oom(), RuntimeError("compile failed"), False),  # the last error decides: reference
    (RuntimeError("compile failed"), _oom(), True),   # the last error decides: E_OOM
])
def test_mixed_failures_are_decided_by_the_last(monkeypatch, first, last, stops):
    from poros.core.errors import PorosOOMError

    probe, _ = _probe_sequence(first, last)
    _card(monkeypatch, probe)
    if stops:
        with pytest.raises(PorosOOMError):
            F.check(_cuda_block())
        assert F._VERDICTS == {}
    else:
        verdict = F.check(_cuda_block())
        assert verdict["path"] == "reference"
        assert verdict["why"] == f"{F.CHECK_RAISED}: RuntimeError: compile failed"
        assert len(F._VERDICTS) == 1  # cached, as any non-memory failure is


def test_an_explicit_fused_request_meets_the_same_out_of_memory_error(monkeypatch):
    """prepare_moe's explicit fused asks the same block_reason (poros.moe.fused), which raises
    the check's out-of-memory error rather than a refusal."""
    from poros.core.errors import PorosOOMError
    from poros.moe.fused import block_reason

    probe, _ = _probe_sequence(_oom(), _oom())
    _card(monkeypatch, probe)
    with pytest.raises(PorosOOMError):
        block_reason(_cuda_block())


def test_an_explicit_reference_request_never_runs_the_check(monkeypatch):
    import poros.moe.fused as moe_fused

    monkeypatch.setattr(moe_fused, "model_reason",
                        lambda model: pytest.fail("the check ran for an explicit reference"))
    m = tiny.model(torch.bfloat16)
    report = prepare_moe(m, MoeConfig(streamed=False, look_ahead=0, expert_compute="reference"))
    assert report.expert_compute == "reference"


def test_the_run_records_the_check(monkeypatch):
    from poros.train.compute import RunCompute

    verdict = {"path": "reference", "why": F.CHECK_REPEAT, "measured": {}}
    _card(monkeypatch, lambda key, act: dict(verdict))
    block = _cuda_block()
    F.check(block)
    config = SimpleNamespace(ran_compute=None, compute_reason=None)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cpu")))
    rc._record_fused_check(SimpleNamespace(modules=lambda: [block]))
    recorded = dict(config.ran_compute["fused_expert_check"])
    assert recorded.pop("seconds") >= 0 and recorded.pop("decode_bytes_per_layer") > 0
    assert recorded == verdict


def test_a_run_records_its_own_model_s_check_not_another_s(monkeypatch):
    """A check from an earlier model in the same process (another rank here) is not this run's:
    a model whose blocks have no verdict of their own records none."""
    from poros.train.compute import RunCompute

    _card(monkeypatch, lambda key, act: {"path": "fused", "why": None})
    F.check(_cuda_block(rank=8))
    config = SimpleNamespace(ran_compute=None, compute_reason=None)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cpu")))
    rc._record_fused_check(SimpleNamespace(modules=lambda: [_cuda_block(rank=4)]))
    assert config.ran_compute is None
    m, _ = _blocks()  # nor does a model on the CPU, whose blocks no check ran for
    rc._record_fused_check(m)
    assert config.ran_compute is None


@pytest.mark.parametrize("asked, records", [("reference", False), ("auto", True),
                                             ("fused", True)])
def test_a_setup_records_the_check_only_where_it_consulted_it(monkeypatch, asked, records):
    """A verdict for this very configuration from an earlier setup in the process is recorded
    only by a setup that asked for fused or auto (prepare_moe consults the check); one that asked
    for the reference never consulted it."""
    import poros.moe.prepare as prepare
    from poros.train.compute import RunCompute

    _card(monkeypatch, lambda key, act: {"path": "fused", "why": None})
    block = _cuda_block()
    F.check(block)
    model = SimpleNamespace(config=SimpleNamespace(), modules=lambda: [block],
                            _poros_moe_store=None)
    monkeypatch.setattr(prepare, "prepare_moe", lambda m, c: SimpleNamespace(
        expert_compute="fused" if asked != "reference" else "reference",
        expert_compute_reason=None))
    monkeypatch.setattr(prepare, "streaming_config", lambda *a, **k: None)
    config = SimpleNamespace(ran_compute=None, compute_reason=None, lora_rank=4, lora_alpha=8,
                             lora_dropout=0.0, seed=0, moe_expert_grouping=None,
                             moe_expert_compute=None, path=None, block_major=None)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cuda")))
    monkeypatch.setattr(rc, "_record_released_decoder", lambda m: None)
    rc.prepare_moe(model, asked)
    assert ("fused_expert_check" in (config.ran_compute or {})) is records


def test_no_check_no_record(monkeypatch):
    from poros.train.compute import RunCompute

    monkeypatch.delitem(sys.modules, "poros.moe.inkling2.fused")
    config = SimpleNamespace(ran_compute=None, compute_reason=None)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cpu")))
    rc._record_fused_check(SimpleNamespace(modules=lambda: []))
    assert config.ran_compute is None


# -- a resume keeps the recorded compute ----------------------------------------------------------


def _compute_for(model, config):
    from poros.train.compute import RunCompute

    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cuda"), model=model))
    rc.note(moe_expert_compute="fused")
    for block in model.modules():
        if isinstance(block, ManagedMoeBlock):
            block.expert_compute = "fused"
    return rc


@pytest.mark.parametrize("was, setting, keeps", [
    ("reference", None, "reference"),  # the run trained on the reference: its resume does too
    ("fused", None, "fused"),
    ("reference", "fused", "fused"),  # an explicit setting is the resume's own
    (None, None, "fused"),  # nothing recorded: this trainer's choice stands
])
def test_a_resume_keeps_the_reference_compute_its_run_recorded(was, setting, keeps):
    from poros.train.compute import EXPERTS_RESUMED

    m, blocks = _blocks()
    config = SimpleNamespace(moe_expert_compute=setting, ran_compute=None, compute_reason=None)
    rc = _compute_for(m, config)
    rc.keep_checkpoint_experts({"ran_compute": {"moe_expert_compute": was}} if was else {})
    assert {b.expert_compute for b in blocks} == {keeps}
    assert config.ran_compute["moe_expert_compute"] == keeps
    assert (config.compute_reason == EXPERTS_RESUMED) is (keeps != "fused")


def test_loading_a_looped_decoder_s_checkpoint_consults_its_recorded_compute(tmp_path):
    """``load_checkpoint`` hands a looped decoder's checkpoint config to
    ``keep_checkpoint_experts`` before it loads the adapter (a stand-in trainer: the load stops
    at the missing adapter, after the call)."""
    import json

    from poros.train.checkpointing import _Checkpointing

    ckpt = tmp_path / "checkpoint-0"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps(
        {"ran_compute": {"moe_expert_compute": "reference"}}))
    seen = []
    stand_in = SimpleNamespace(
        model=SimpleNamespace(poros_visits=True), block_manager=None, optimizer=None,
        _adapter_backend="native",
        compute=SimpleNamespace(keep_checkpoint_experts=seen.append))
    with pytest.raises(Exception):  # noqa: B017 - the stand-in has no adapter to load
        _Checkpointing.load_checkpoint(stand_in, str(ckpt), load_optimizer=False,
                                        load_rng=False)
    assert seen == [{"ran_compute": {"moe_expert_compute": "reference"}}]


@pytest.mark.parametrize("weights_only, consulted", [(False, True), (True, False)])
def test_a_new_run_from_an_adapter_takes_its_own_compute(tmp_path, weights_only, consulted):
    """A resume or an eval consults the checkpoint's recorded compute; a load of its weights
    only (a new run started from its adapter) does not: its compute is its own settings' and
    its card's (a reference checkpoint started on a card that runs fused runs fused, and a
    fused one started with moe_expert_compute: reference runs reference)."""
    import json

    from poros.train.checkpointing import _Checkpointing

    ckpt = tmp_path / "checkpoint-0"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps(
        {"ran_compute": {"moe_expert_compute": "reference"}}))
    seen = []
    stand_in = SimpleNamespace(
        model=SimpleNamespace(poros_visits=True), block_manager=None, optimizer=None,
        _adapter_backend="native", _weights_only=weights_only,
        compute=SimpleNamespace(keep_checkpoint_experts=seen.append))
    with pytest.raises(Exception):  # noqa: B017 - the stand-in has no adapter to load
        _Checkpointing.load_checkpoint(stand_in, str(ckpt), load_optimizer=False,
                                       load_rng=False)
    assert bool(seen) is consulted


def test_starting_from_an_adapter_loads_its_weights_only(tmp_path, monkeypatch):
    import poros.preflight.resume as resume
    from poros.train.checkpointing import _Checkpointing

    monkeypatch.setattr(resume, "require_start", lambda config: (tmp_path, None, {}))
    during = []
    stand_in = SimpleNamespace(
        config=SimpleNamespace(init_adapter=str(tmp_path), lora_alpha=32),
        compute=SimpleNamespace(ran={}), _weights_only=False)
    stand_in.load_checkpoint = lambda start, **kw: during.append(stand_in._weights_only)
    assert _Checkpointing.start_from_adapter(stand_in) == tmp_path
    assert during == [True] and stand_in._weights_only is False


@pytest.mark.parametrize("looped, compute, adds", [(True, "fused", True),
                                                   (True, "reference", False),
                                                   (False, "fused", False)])
def test_out_of_memory_names_the_reference_for_a_looped_run_on_fused_experts(looped, compute,
                                                                             adds):
    from poros.train.compute import LOOPED_FUSED_OOM, out_of_memory

    trainer = SimpleNamespace(model=SimpleNamespace(poros_visits=looped),
                              compute=SimpleNamespace(ran={"moe_expert_compute": compute}))
    err = out_of_memory(trainer, block_size=4, seq_len=512)
    plain = out_of_memory(SimpleNamespace(), block_size=4, seq_len=512)
    assert err.code == "E_OOM" and err.info.fix == plain.info.fix
    assert (LOOPED_FUSED_OOM in err.info.remediation) is adds
    assert err.info.remediation.startswith(plain.info.remediation)


def _oom_screen(monkeypatch, exc):
    """The CLI's out-of-memory screen for ``exc``: its context lines (the screen is captured, no
    terminal, so no retry menu)."""
    import poros.cli.train_cmd as train_cmd
    from poros.cli.ui.screens import TrainState

    seen = {}

    def screen(title, reason, width, context=None, fix=None, docs=None):
        seen.update(title=title, reason=reason, context=list(context or []), fix=fix)
        return []

    monkeypatch.setattr(train_cmd, "error_screen", screen)
    monkeypatch.setattr(train_cmd, "out", lambda lines: None)
    monkeypatch.setattr(train_cmd.sys, "platform", "linux")
    monkeypatch.setattr(train_cmd.contract, "json_mode", lambda: False)
    monkeypatch.setattr(train_cmd.sys.stdin, "isatty", lambda: False, raising=False)
    cfg = SimpleNamespace(block_size=4, max_seq_length=512)
    st = TrainState(model="m", step=3, card_gb=24.0)
    st.vram_peak_gb = 20.0
    import typer

    with pytest.raises(typer.Exit):
        train_cmd._oom(exc, cfg, "run.yaml", st, lambda e: None)
    return seen


@pytest.mark.parametrize("looped, compute", [(True, "fused"), (True, "reference"),
                                             (False, "fused")])
def test_the_cli_out_of_memory_screen_shows_the_reference_remedy_only_for_fused_loops(
        monkeypatch, looped, compute):
    from poros.core.errors import PorosOOMError
    from poros.train.compute import LOOPED_FUSED_OOM, out_of_memory

    trainer = SimpleNamespace(model=SimpleNamespace(poros_visits=looped),
                              compute=SimpleNamespace(ran={"moe_expert_compute": compute}))
    got = _oom_screen(monkeypatch, out_of_memory(trainer, block_size=4, seq_len=512))
    before = _oom_screen(monkeypatch, PorosOOMError(block_size=4, seq_len=512))  # as it was
    if looped and compute == "fused":
        assert got["context"] == before["context"] + [LOOPED_FUSED_OOM]
    else:
        assert got == before  # every other run: the screen exactly as before
    assert got["fix"] == before["fix"]


def _scoring_error(looped, compute, caller="train"):
    from poros.core.errors import PorosOOMError
    from poros.train.evals import scoring_out_of_memory

    engine = SimpleNamespace(
        model=SimpleNamespace(poros_visits=looped),
        compute=SimpleNamespace(ran={"moe_expert_compute": compute}),
        _raise_if_mps_oom=lambda exc: None, _release_retained_forward_blocks=lambda: None)
    with pytest.raises(PorosOOMError) as err:
        with scoring_out_of_memory(engine, 1, 512, caller):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    return err.value


@pytest.mark.parametrize("caller", ["train", "run"])
def test_scoring_out_of_memory_names_the_reference_for_fused_loops_only(monkeypatch, caller):
    """The held-out scoring's own error keeps its row and length advice; a looped run on the
    fused kernels gets the reference remedy after it, and the screen line; every other run's
    error and screen exactly as before."""
    from poros.train.compute import LOOPED_FUSED_OOM

    plain = _scoring_error(False, "fused", caller)
    for looped, compute in ((True, "reference"), (False, "fused")):
        other = _scoring_error(looped, compute, caller)
        assert other.info == plain.info and not hasattr(other, "reference_remedy")
        assert _oom_screen(monkeypatch, other) == _oom_screen(monkeypatch, plain)
    fused = _scoring_error(True, "fused", caller)
    assert fused.info.remediation == f"{plain.info.remediation} {LOOPED_FUSED_OOM}"
    assert fused.info.message == plain.info.message and fused.info.fix == plain.info.fix
    assert _oom_screen(monkeypatch, fused)["context"][-1] == LOOPED_FUSED_OOM


class _OOMRun:
    """A poros.Run stand-in whose forward runs out of CUDA memory."""

    _next, _micro, _guard, _stepped = 0, 0, None, False  # as a new Run, off a Mac

    def __init__(self, tmp_path, looped, compute):
        self.dir = tmp_path
        self._engine = SimpleNamespace(
            model=SimpleNamespace(poros_visits=looped), config=SimpleNamespace(block_size=4),
            compute=SimpleNamespace(ran={"moe_expert_compute": compute}),
            _watchdog=None, _start_watchdog=lambda since=None: None)

    def forward(self, batch):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")


@pytest.mark.parametrize("looped, compute", [(True, "fused"), (True, "reference"),
                                             (False, "fused")])
def test_a_dpo_reference_pass_out_of_memory_names_the_reference_for_fused_loops(
        tmp_path, looped, compute):
    from poros.core.errors import PorosOOMError
    from poros.train.compute import LOOPED_FUSED_OOM
    from poros.train.run import Run

    data = SimpleNamespace(fingerprint="f", rows=1,
                           ordered=lambda: [SimpleNamespace(length=512, ids=[0])])
    run = _OOMRun(tmp_path, looped, compute)
    if looped and compute == "fused":
        with pytest.raises(PorosOOMError) as err:
            Run.reference(run, data)
        assert LOOPED_FUSED_OOM in err.value.info.remediation
        assert isinstance(err.value.__cause__, torch.cuda.OutOfMemoryError)
    else:  # any other run: CUDA's own error, untranslated, as before
        with pytest.raises(torch.cuda.OutOfMemoryError):
            Run.reference(run, data)


@pytest.mark.parametrize("looped, compute", [(True, "fused"), (True, "reference"),
                                             (False, "fused")])
def test_a_run_s_forward_out_of_memory_names_the_reference_for_fused_loops(looped, compute):
    """``poros.Run.forward`` (a caller's own pass without gradients): for a looped run on the
    fused kernels the same out-of-memory error as training's; any other run's CUDA error as it
    was."""
    from poros.core.errors import PorosOOMError
    from poros.train.compute import LOOPED_FUSED_OOM
    from poros.train.run import Run

    def scored(batch, fn, loss_args):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    run = SimpleNamespace(_scored_pass=scored, _engine=_oom_engine(looped, compute),
                          _next=0, _micro=0, _guard=None, _stepped=False)  # as a new Run
    batch = SimpleNamespace(length=512)
    if looped and compute == "fused":
        with pytest.raises(PorosOOMError) as err:
            Run.forward(run, batch)
        assert LOOPED_FUSED_OOM in err.value.info.remediation
    else:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            Run.forward(run, batch)


def _oom_engine(looped, compute):
    return SimpleNamespace(
        model=SimpleNamespace(poros_visits=looped, training=False, eval=lambda: None,
                              train=lambda: None),
        compute=SimpleNamespace(ran={"moe_expert_compute": compute}),
        config=SimpleNamespace(block_size=4, max_seq_length=64, per_device_batch_size=1),
        device=torch.device("cpu"), _raise_if_mps_oom=lambda exc: None,
        _release_retained_forward_blocks=lambda: None,
        _start_watchdog=lambda since=None: None,
        _stop_watchdog=lambda: None, _watchdog=None)


@pytest.mark.parametrize("looped, compute", [(True, "fused"), (True, "reference"),
                                             (False, "fused")])
def test_eval_answers_out_of_memory_names_the_reference_for_fused_loops(looped, compute):
    """``poros eval <run> --show N``: an answer's token pass that runs out of memory. A looped
    run on the fused kernels gets the training error with the remedy; any other run's CUDA error
    goes on as it was."""
    from poros.cli.verbs.evaluate_pass import answers
    from poros.core.errors import PorosOOMError
    from poros.train.compute import LOOPED_FUSED_OOM

    trainer = _oom_engine(looped, compute)

    def logits(feed):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    trainer._forward_eval_logits = logits
    asked = [SimpleNamespace(prompt=[1, 2, 3], pad=0, stops=set())]
    if looped and compute == "fused":
        with pytest.raises(PorosOOMError) as err:
            answers(trainer, asked, end=None)
        assert LOOPED_FUSED_OOM in err.value.info.remediation
        assert isinstance(err.value.__cause__, torch.cuda.OutOfMemoryError)
    else:
        with pytest.raises(torch.cuda.OutOfMemoryError):
            answers(trainer, asked, end=None)


def test_run_evaluate_ends_with_the_scoring_error_not_the_training_one():
    """``poros.Run.evaluate`` scores through ``_scored_pass`` inside the scoring handler, not
    through ``Run.forward``: a looped run on the fused kernels gets the scoring error (rows and
    length advice, then the remedy), and the handler's cleanup runs."""
    from poros.core.errors import PorosOOMError
    from poros.train.compute import LOOPED_FUSED_OOM
    from poros.train.run import Run

    engine = _oom_engine(True, "fused")
    released = []
    engine._release_retained_forward_blocks = lambda: released.append(1)

    def scored(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    run = SimpleNamespace(_engine=engine, device=engine.device, _scored_pass=scored,
                          _next=0, _micro=0, _guard=None, _stepped=False,
                          forward=lambda *a, **k: pytest.fail("evaluate went through forward"))
    class Batch:  # one row of 64 tokens
        length = 64

        def __len__(self):
            return 1

    data = SimpleNamespace(ordered=lambda: [Batch()])
    with pytest.raises(PorosOOMError) as err:
        Run.evaluate(run, data)
    assert err.value.info.message == "GPU out of memory while scoring the held-out rows."
    assert err.value.info.remediation.endswith(LOOPED_FUSED_OOM) and released == [1]


# -- what it leaves alone -------------------------------------------------------------------------


def test_block_major_batching_leaves_the_softcapped_blocks_alone():
    from poros.moe.batching import _block_of

    m, blocks = _blocks()
    layer = m.get_decoder().layers[0]
    blocks[0].expert_compute = "fused"
    blocks[0].reuse_remat_output = True
    assert _block_of([layer]) is None


@pytest.mark.parametrize("want", [None, False, True])
def test_a_looped_decoder_takes_no_fused_extras(want):
    from poros.core.errors import PorosConfigError
    from poros.train.compute import LOOPED_NO_EXTRAS, RunCompute

    config = SimpleNamespace(fused_compute=want, ran_compute=None, compute_reason=None)
    model = SimpleNamespace(poros_visits=True)
    rc = RunCompute(SimpleNamespace(config=config, device=torch.device("cuda"), model=model))
    rc.note(moe_expert_compute="fused")
    if want:
        with pytest.raises(PorosConfigError, match=LOOPED_NO_EXTRAS[:20]):
            rc.install_moe()
        return
    rc.install_moe()  # nothing installed: a SimpleNamespace model would fail any install
    assert config.ran_compute["fused_compute"] is False


def test_in_gemm_decode_only_under_the_fused_compute_and_the_kernel_decoder(monkeypatch, caplog):
    """The experts decode inside the GEMMs only where the fused compute runs them and the
    released decoder is the kernel (not ``POROS_RELEASED_DECODER=torch``, nor its fall back); a
    probe that raises says so once, not also that the bits differ."""
    import logging

    path = {"path": "kernel"}
    blk = SimpleNamespace(adapter=SimpleNamespace(rank=16, dropout=None), act_fn=None,
                          expert_compute="fused", store=SimpleNamespace(decoder=lambda d: path))
    dev = torch.device("cuda", 0)
    monkeypatch.setattr(F, "_IN_GEMM", {})
    monkeypatch.setattr(F, "_in_gemm_probe", lambda *a: True)
    assert F._in_gemm_on(blk, dev, "nvfp4")
    path["path"] = "torch"
    assert not F._in_gemm_on(blk, dev, "nvfp4")
    path["path"], blk.expert_compute = "kernel", "reference"
    assert not F._in_gemm_on(blk, dev, "nvfp4")

    def raises(*a):
        raise RuntimeError("no kernel")

    blk.expert_compute = "fused"
    monkeypatch.setattr(F, "_in_gemm_probe", raises)
    with caplog.at_level(logging.WARNING, logger=F.logger.name):
        assert not F._in_gemm_on(blk, dev, "mxfp8")
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and "raised RuntimeError" in said[0]
