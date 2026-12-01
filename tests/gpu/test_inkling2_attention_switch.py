"""No mid-run fallback (CUDA): a run's attention path is decided once and never changes.

- On the kernel path, a kernel error in the forward or the backward raises
  (``AttentionKernelError``, or an out-of-memory error as it came): the update stops, leaves no
  gradient, nothing runs on the torch tiling, and the card's verdict does not change.
- On a model: a kernel failure in a training forward stops the update before any gradient
  exists, and the torch tiling never runs.
- A call the kernel cannot take on the kernel path raises; the torch tiling runs only where
  the check refused the kernel (``path="torch"``).
- Head sizes 96 and 128 (one block size) are checked apart.
- The check compares the kernels with the torch tiling at the kernels' own tile sizes, over
  several tiles.
- POROS_INKLING_ATTENTION unset, a new run: the kernel by default where the card's check passes
  at setup (recorded with why), else eager with the reason; never the torch tiling.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("kernel tests require a GPU", allow_module_level=True)
pytest.importorskip("triton")

from poros.moe.inkling2 import attention_kernels as ak  # noqa: E402

DEV = torch.device("cuda")
SCALING = 128**-0.5


@pytest.fixture
def fresh():
    ak.reset_probe_cache()
    yield
    ak.reset_probe_cache()


def _forbid_torch_tiling(monkeypatch):
    """From here on, anything that runs the torch tiling fails the test (after the card's
    check, whose oracle is the torch tiling)."""

    def refuse(*args, **kwargs):
        raise AssertionError("the torch tiling ran")

    monkeypatch.setattr(ak, "torch_tiled_attend", refuse)
    monkeypatch.setattr(ak, "_torch_tiled_backward", refuse)


def _inputs(seq=70, dim=128, dtype=torch.bfloat16, seed=3):
    g = torch.Generator(device=DEV).manual_seed(seed)
    r = lambda *s: torch.randn(s, generator=g, device=DEV, dtype=dtype) * 0.5  # noqa: E731
    return [r(1, 6, seq, dim), r(1, 2, seq, dim), r(1, 2, seq, dim), r(1, 6, seq, 16) * 0.5,
            r(1, 6, seq, 1), r(1, 6, seq, dim)]


def _leaves(ins):
    return [t.detach().clone().requires_grad_(True) for t in ins[:5]]


def _raise(exc):
    def boom(*args, **kwargs):
        raise exc

    return boom


@pytest.mark.parametrize("where", ["_triton_forward", "_triton_backward"])
def test_a_kernel_error_stops_the_update_and_switches_nothing(where, fresh, monkeypatch):
    ins = _inputs()
    assert ak.probe(DEV, torch.bfloat16, 128)["path"] == "kernel"
    _forbid_torch_tiling(monkeypatch)
    monkeypatch.setattr(ak, where, _raise(RuntimeError("injected fault")))
    leaves = _leaves(ins)
    with pytest.raises(ak.AttentionKernelError, match="injected fault") as raised:
        out = ak.attend(*leaves, SCALING, None, None, path="kernel")
        out.backward(ins[5])
    assert ("backward" if where == "_triton_backward" else "forward") in str(raised.value)
    assert getattr(raised.value, ak.KERNEL_FAILED_MARK)
    assert all(t.grad is None for t in leaves)  # no gradient left behind
    assert ak.probe(DEV, torch.bfloat16, 128)["path"] == "kernel"  # nothing switched


@pytest.mark.parametrize("error", [
    torch.OutOfMemoryError("CUDA out of memory (test)"),
    RuntimeError("Triton Error [CUDA]: out of memory"),
    RuntimeError("CUDA driver error: CUDA_ERROR_OUT_OF_MEMORY"),
], ids=["torch", "launcher", "driver"])
@pytest.mark.parametrize("where", ["_triton_forward", "_triton_backward"])
def test_out_of_memory_raises_as_it_came(where, error, fresh, monkeypatch):
    """The run's own out-of-memory handling sees the error it knows: CUDA's own as it came; a
    launch's plain RuntimeError as CUDA's own, marked as the kernel's, caused by the original
    (never by itself)."""
    ins = _inputs()
    assert ak.probe(DEV, torch.bfloat16, 128)["path"] == "kernel"
    _forbid_torch_tiling(monkeypatch)
    monkeypatch.setattr(ak, where, _raise(error))
    leaves = _leaves(ins)
    with pytest.raises(torch.OutOfMemoryError) as raised:
        ak.attend(*leaves, SCALING, None, None, path="kernel").backward(ins[5])
    if isinstance(error, torch.OutOfMemoryError):
        assert raised.value is error
    else:
        assert raised.value.__cause__ is error
    assert raised.value.__cause__ is not raised.value  # never chained to itself
    assert getattr(raised.value, ak.KERNEL_FAILED_MARK)  # poros.Run drops the update on it
    assert not isinstance(raised.value, ak.AttentionKernelError)
    assert all(t.grad is None for t in leaves)
    assert ak.probe(DEV, torch.bfloat16, 128)["path"] == "kernel"


def test_a_kernel_failure_in_a_model_stops_the_update_with_no_gradient(fresh, monkeypatch):
    """The tiny looped model on the kernel path: an injected kernel failure in a training
    forward raises before any gradient exists; the torch tiling never runs."""
    from poros.moe.inkling2 import modeling
    from tests.moe import inkling2_tiny as tiny

    monkeypatch.setenv(modeling.ATTENTION_ENV, "fused")
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)
    m = tiny.model(torch.bfloat16).to(DEV)
    ids = tiny.ids().to(DEV)
    m(input_ids=ids, labels=ids).loss.backward()  # the check passes, the kernel trains
    assert m.get_decoder().poros_attention_run["verdict"]["path"] == "kernel"
    m.zero_grad(set_to_none=True)
    _forbid_torch_tiling(monkeypatch)
    monkeypatch.setattr(ak, "_triton_forward", _raise(RuntimeError("injected fault")))
    with pytest.raises(ak.AttentionKernelError):
        m(input_ids=ids, labels=ids).loss.backward()
    assert all(p.grad is None for p in m.parameters())
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)


def test_the_torch_tiling_runs_only_where_the_check_refused_the_kernel(fresh, monkeypatch):
    ins = _inputs(seq=9)
    called = []
    real = ak.torch_tiled_attend
    monkeypatch.setattr(ak, "torch_tiled_attend",
                        lambda *a, **k: called.append(1) or real(*a, **k))
    ak.attend(*_leaves(ins), SCALING, None, None, path="torch").backward(ins[5])
    assert called
    mixed = _leaves(ins)
    mixed[3] = mixed[3].detach().float().requires_grad_(True)  # bias in fp32, the rest bf16
    with pytest.raises(ValueError, match="cannot take this call"):
        ak.attend(*mixed, SCALING, None, None, path="kernel")
    assert len(called) == 1


def test_head_sizes_of_one_block_size_are_checked_apart(fresh):
    for dim in (96, 128):
        assert ak.probe(DEV, torch.bfloat16, dim)["path"] == "kernel"
    keys = {k for k in ak._PROBE_CACHE if k[1] == torch.bfloat16}
    assert {k[2] for k in keys} == {96, 128}


def test_the_check_compares_at_the_kernels_tiles_over_several_tiles(fresh, monkeypatch):
    seen = []
    real = ak.torch_tiled_attend

    def recording(q, *args, block_m=ak.TORCH_BLOCK_M, block_n=ak.TORCH_BLOCK_N, **kw):
        seen.append((q.shape[2], block_m, block_n))
        return real(q, *args, block_m=block_m, block_n=block_n, **kw)

    monkeypatch.setattr(ak, "torch_tiled_attend", recording)
    assert ak.probe(DEV, torch.bfloat16, 128, force=True)["path"] == "kernel"
    bm, bn = ak._fwd_config(128, True)[:2]
    assert seen and all((m, n) == (bm, bn) for _, m, n in seen)
    assert max(t for t, _, _ in seen) > 2 * bn  # at least three key tiles


@pytest.mark.parametrize("error", [
    torch.OutOfMemoryError("CUDA out of memory (test)"),
    RuntimeError("CUDA driver error: CUDA_ERROR_OUT_OF_MEMORY"),
], ids=["torch", "driver"])
def test_a_cold_probe_s_out_of_memory_raises_as_cuda_s_own_marked(error, fresh, monkeypatch):
    """The card's check runs at a model's first call: a launcher's out-of-memory error there is
    raised as CUDA's own, marked, caused by the original, and nothing is cached (the next call
    checks again)."""
    monkeypatch.setattr(ak, "triton_attend", _raise(error))
    with pytest.raises(torch.OutOfMemoryError) as raised:
        ak.probe(DEV, torch.bfloat16, 128)
    assert getattr(raised.value, ak.KERNEL_FAILED_MARK)
    assert raised.value.__cause__ is not raised.value
    if not isinstance(error, torch.OutOfMemoryError):
        assert raised.value.__cause__ is error
    assert not ak._PROBE_CACHE


def _default_run(tmp_path, monkeypatch):
    """A new training run's setup with POROS_INKLING_ATTENTION unset, on this card: the choice
    (``PorosTrainer._inkling_attention``, the card's check at setup) taken on the tiny model
    (bf16), then prepare_moe's record. Returns (model, run compute, choice)."""
    from types import SimpleNamespace

    from poros.moe.inkling2 import modeling
    from poros.train.compute import RunCompute
    from poros.train.trainer import PorosTrainer, _inkling_text_models
    from tests.moe import inkling2_tiny as tiny

    monkeypatch.delenv(modeling.ATTENTION_ENV, raising=False)
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)
    m = tiny.model(torch.bfloat16).to(DEV)
    config = SimpleNamespace(output_dir=str(tmp_path), torch_dtype="bfloat16", ran_compute=None,
                             compute_reason=None)
    engine = SimpleNamespace(config=config, device=DEV, _for_training=True)
    texts = _inkling_text_models(m)
    dims = sorted({layer.self_attn.head_dim for t in texts for layer in t.layers})
    choice = PorosTrainer._inkling_attention(engine, "inkling2_loop", lambda: dims)
    rc = RunCompute(SimpleNamespace(config=config, device=DEV, model=m))
    rc.take_default_attention(choice, texts)
    rc._record_inkling_attention(m)
    return m, rc, choice


def test_unset_a_new_run_takes_the_kernel_by_default(fresh, monkeypatch, tmp_path):
    """Unset, on a card whose check passes: fused, decided at setup; the model trains on the
    kernel, never the torch tiling; the record says the default chose it."""
    from poros.moe.inkling2 import modeling
    from poros.train.compute import ATTENTION_DEFAULT_FUSED
    from tests.moe import inkling2_tiny as tiny

    m, rc, choice = _default_run(tmp_path, monkeypatch)
    assert choice["mode"] == "fused" and choice["default"]["verdict"]["path"] == "kernel"
    _forbid_torch_tiling(monkeypatch)
    ids = tiny.ids().to(DEV)
    m(input_ids=ids, labels=ids).loss.backward()
    record = rc.record()["inkling_attention"]
    assert record["path"] == "kernel" and record["mode_why"] == ATTENTION_DEFAULT_FUSED
    assert rc.record().get("compute_reason") is None
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)


def test_unset_a_card_whose_check_fails_trains_eager(fresh, monkeypatch, tmp_path):
    """Unset, the card's check refusing the kernel: eager, the reason in compute_reason; the
    torch tiling never runs after the check."""
    from poros.moe.inkling2 import modeling
    from poros.train.compute import ATTENTION_DEFAULT_EAGER
    from tests.moe import inkling2_tiny as tiny

    monkeypatch.setattr(ak, "probe", lambda *a, **k: {"path": "torch", "why": "refused (test)"})
    m, rc, choice = _default_run(tmp_path, monkeypatch)
    assert choice["mode"] == "eager"
    _forbid_torch_tiling(monkeypatch)
    monkeypatch.setattr(ak, "attend", _raise(AssertionError("the fused attention ran")))
    ids = tiny.ids().to(DEV)
    m(input_ids=ids, labels=ids).loss.backward()
    assert "inkling_attention" not in rc.record()
    assert rc.record()["compute_reason"] == ATTENTION_DEFAULT_EAGER.format(why="refused (test)")
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)
