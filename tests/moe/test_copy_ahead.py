"""The expert residency's bound on bulk copies queued ahead of the compute stream
(poros.moe.residency ``copy_ahead``, ``COPY_AHEAD_LOOPED``, ``COPY_AHEAD_ENV``): asked for by
``prepare_moe`` for a looped decoder alone; in force only where the residency has a CUDA copy
stream (none on the CPU or a Mac: there it reads 0 and nothing waits for update 2); the environment
read only where a bound was asked for. CPU: a stand-in object for the copy stream where a test needs
one (the waits themselves are tests/gpu/)."""

from __future__ import annotations

import types

import pytest

from tests.moe import hidden_card, require_tested_transformers

torch = pytest.importorskip("torch")
require_tested_transformers()

from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM  # noqa: E402

import poros.moe.residency as residency_mod  # noqa: E402
from poros.moe.prepare import MoeConfig, prepare_moe, streaming_config  # noqa: E402
from poros.moe.residency import (  # noqa: E402
    COPY_AHEAD_ENV,
    COPY_AHEAD_LOOPED,
    ExpertBlockManager,
    copy_ahead_bound,
)
from tests.moe import inkling2_tiny as tiny  # noqa: E402

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    """On the CPU, a card present or not, and with no bound said in the environment."""
    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)
    card = hidden_card()
    yield
    card.undo()


def _qwen3():
    return Qwen3MoeForCausalLM(Qwen3MoeConfig(
        vocab_size=64, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        num_experts=8, num_experts_per_tok=4)).to(torch.bfloat16)


def _looped():
    return tiny.model(torch.bfloat16, **tiny.SHAPES["one_block"])


def _residency(model):
    from poros.moe.modules import ManagedMoeBlock

    return next(m.residency for m in model.modules() if isinstance(m, ManagedMoeBlock))


def _manager(device="cpu", **kw):
    from poros.moe.contracts import ExpertLayout
    from poros.moe.store import ExpertSlabArena

    layout = ExpertLayout(num_layers=2, experts_per_layer=2, top_k=1,
                          tensor_names=("gate_up_proj", "down_proj"))
    shapes = {"gate_up_proj": (8, 16), "down_proj": (16, 4)}
    arena = ExpertSlabArena(layout, shapes)
    for layer in range(2):
        for e in range(2):
            for name, shape in shapes.items():
                arena.write((layer, e), name, torch.zeros(shape))
    store = arena.build(torch.float32)
    return ExpertBlockManager(store, streamed=True, capacity_bytes=2 * store.slice_nbytes((0, 0)),
                              look_ahead=0, device=device, **kw)


def _with_a_copy_stream(res, asked):
    """``res`` as on a CUDA device: its engine given a stand-in copy stream, then asked for
    ``asked``."""
    res._engine._stream = object()
    res.set_copy_ahead(asked)
    return res


def test_the_looped_bound_is_two():
    assert COPY_AHEAD_LOOPED == 2


def _asked(monkeypatch):
    asked = []
    real = ExpertBlockManager.set_copy_ahead

    def spy(self, copy_ahead):
        asked.append(copy_ahead)
        real(self, copy_ahead)

    monkeypatch.setattr(ExpertBlockManager, "set_copy_ahead", spy)
    return asked


@pytest.mark.parametrize("streamed", [True, False])
def test_prepare_asks_a_looped_decoder_alone_for_the_bound(monkeypatch, streamed):
    asked = _asked(monkeypatch)
    for build, want in ((_qwen3, []), (_looped, [COPY_AHEAD_LOOPED])):
        asked.clear()
        model = build()
        prepare_moe(model, streaming_config(model.config) if streamed
                    else MoeConfig(streamed=False, look_ahead=0))
        assert asked == want
        assert _residency(model).copy_ahead == 0  # this CPU: no copy stream, no bound


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_no_copy_stream_no_bound(device):
    """On the CPU and a Mac (a stand-in mps device: the engine makes a copy stream on CUDA
    only) the bound asked for reads 0, the variable set or not."""
    assert _manager(device, copy_ahead=2).copy_ahead == 0
    res = _manager(device)
    res.set_copy_ahead(COPY_AHEAD_LOOPED)
    assert res.copy_ahead == 0 and res._engine._stream is None


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_no_copy_stream_nothing_waits_for_update_2(monkeypatch, device):
    """A looped decoder prepared where there is no copy stream records its cache as waiting for
    update 1, as released, and sizes on update 1."""
    from poros.core.config import PorosConfig
    from poros.train.compute import CACHE_WAITS_FOR_STATE, WAITS_FOR_STATE, RunCompute

    model = _looped()
    prepare_moe(model, streaming_config(model.config))
    if device == "mps":  # its residency as a Mac's: the engine without a copy stream
        _residency(model).set_copy_ahead(COPY_AHEAD_LOOPED)
    config = PorosConfig(model_name_or_path="x", dataset="synthetic", path="sequential",
                         max_seq_length=16, per_device_batch_size=1,
                         gradient_accumulation_steps=1)
    rc = RunCompute(types.SimpleNamespace(config=config, device=torch.device(device),
                                          model=model))
    rc.cache_prepared(GIB)
    said = [v for k, v in rc.ran.items() if k.endswith("_reason")]
    assert rc.ran["moe_expert_cache_reason"] == "one layer until update 1 is measured"
    assert CACHE_WAITS_FOR_STATE not in said and WAITS_FOR_STATE not in said


def test_with_a_copy_stream_the_bound_asked_for_is_kept():
    assert _with_a_copy_stream(_manager(), COPY_AHEAD_LOOPED).copy_ahead == COPY_AHEAD_LOOPED
    assert _with_a_copy_stream(_manager(), 0).copy_ahead == 0


@pytest.mark.parametrize("said, asked, runs", [
    ("4", 0, 0),  # none asked for: the variable is not read
    ("4", 2, 4),
    ("1", 2, 1),
    ("0", 2, 0),  # turns the looped bound off
    (" 3 ", 2, 3),
    ("-2", 2, 0),
    ("lots", 2, 2),  # not a whole number: what the caller asked
    ("", 2, 2),
])
def test_the_environment_overrides_a_bound_asked_for_only(monkeypatch, said, asked, runs):
    monkeypatch.setenv(COPY_AHEAD_ENV, said)
    assert copy_ahead_bound(asked) == runs
    assert _with_a_copy_stream(_manager(), asked).copy_ahead == runs


def test_the_variable_leaves_every_other_family_as_released(monkeypatch):
    monkeypatch.setenv(COPY_AHEAD_ENV, "5")
    asked = _asked(monkeypatch)
    other = _qwen3()
    prepare_moe(other, streaming_config(other.config))
    assert asked == []
    res = _with_a_copy_stream(_residency(other), 0)  # as on CUDA, asked for none
    assert res.copy_ahead == 0


def _fail(*a, **k):
    raise AssertionError("no CUDA event is made here")


def test_the_bound_returns_at_once_without_a_copy_stream(monkeypatch):
    res = _manager()
    res._engine.copy_ahead = 2  # forced: an engine never decides this without a stream
    monkeypatch.setattr(torch.cuda, "Event", _fail)
    res._engine._bound()
    assert len(res._engine._marks) == 0


def test_the_bound_records_nothing_while_a_cuda_graph_is_captured(monkeypatch):
    res = _with_a_copy_stream(_manager(), COPY_AHEAD_LOOPED)
    seen = []
    monkeypatch.setattr(residency_mod, "_capturing", lambda device: seen.append(device) or True)
    monkeypatch.setattr(torch.cuda, "Event", _fail)
    for _ in range(4):
        res._engine._bound()
    assert len(res._engine._marks) == 0 and len(seen) == 4


@pytest.mark.parametrize("build, want", [(_qwen3, []), (_looped, [COPY_AHEAD_LOOPED])])
def test_a_gate_s_recording_residency_takes_the_bound_a_run_takes(monkeypatch, build, want):
    """poros.moe.gates' recording wrapper passes the bound through to the residency it wraps: a
    gate's looped residency is asked for COPY_AHEAD_LOOPED as a run's is, any other family's for
    none; with a copy stream (a stand-in here) the wrapper reads the wrapped residency's bound."""
    from poros.moe.gates import GateRecorder, instrumented_backends
    from poros.moe.prepare import default_backends

    asked = _asked(monkeypatch)
    bundle, handles = instrumented_backends(default_backends(), GateRecorder())
    model = build()
    prepare_moe(model, streaming_config(model.config), backends=bundle)
    wrapper, = handles.residencies
    assert asked == want
    assert wrapper.copy_ahead == wrapper._inner.copy_ahead == 0  # this CPU: no copy stream
    wrapper._inner._engine._stream = object()  # as on CUDA
    if want:
        wrapper.set_copy_ahead(COPY_AHEAD_LOOPED)
    assert wrapper.copy_ahead == wrapper._inner.copy_ahead == (want[0] if want else 0)
    # the cache's sizing and a rewind reach the wrapped residency as a run's
    floor = wrapper._inner._capacity
    assert wrapper._capacity == floor
    wrapper._capacity = 3 * floor
    assert wrapper._inner._capacity == 3 * floor
    wrapper.set_sticky([0])
    assert wrapper._inner._sticky == {0}
    wrapper.shrink_to_floor()
    assert wrapper._inner._capacity == floor and wrapper._inner._sticky == frozenset()
