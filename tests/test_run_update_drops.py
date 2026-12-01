"""poros.Run drops an update it cannot apply as computed, whatever the caller catches: a
forward_backward stopped after its backward began, and every stop optim_step raises (a
non-finite loss or gradient norm, a trainer built without the check its family needs). A
dropped update leaves no gradient, no result and no pass shape behind; a retried optim_step
never steps on what is left. CPU, a tiny Qwen2."""

from __future__ import annotations

import pytest

from poros.train.batch import Batch, Datum
from tests.test_run_api import _run


@pytest.fixture
def ml():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    return torch


def _batch(start):
    return Batch([Datum.from_sequence(list(range(start, start + 16)))])


def _adapters(run):
    return {n: p.detach().clone() for n, p in run._engine.model.named_parameters()
            if p.requires_grad}


def _same(a, b):
    import torch

    return a.keys() == b.keys() and all(torch.equal(a[n], b[n]) for n in a)


def _dropped(run, before):
    """Nothing of the update is left, and nothing of it was applied."""
    engine = run._engine
    assert run._pending == [] and run.step == 0
    assert all(p.grad is None for p in engine.model.parameters())
    assert _same(_adapters(run), before)
    with pytest.raises(RuntimeError, match="no forward_backward"):
        run.optim_step()  # a retry: nothing to step on
    assert run.step == 0 and _same(_adapters(run), before)


def _clean(ml, folder, *starts):
    run = _run(ml, folder)
    for start in starts:
        run.forward_backward(_batch(start))
    run.optim_step()
    return _adapters(run)


def test_an_interrupt_after_a_backward_drops_the_update(ml, tmp_path):
    """The second call's backward ran, then it stopped before its result was kept: its
    gradient is in the parameters with no result for it, so optim_step drops the update."""
    from poros.core.errors import PorosStepCheckError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    engine, calls = run._engine, []
    real = engine.sss_pass_ends

    def ends():
        calls.append(1)
        real()
        if len(calls) == 2:  # the second call, after its backward
            raise KeyboardInterrupt

    engine.sss_pass_ends = ends
    run.forward_backward(_batch(10))
    with pytest.raises(KeyboardInterrupt):
        run.forward_backward(_batch(40))  # the caller catches it
    with pytest.raises(PorosStepCheckError) as err:
        run.optim_step()
    assert err.value.code == "E_STEP_CHECK"
    _dropped(run, before)
    run.forward_backward(_batch(70))  # the next update starts clean
    run.optim_step()
    assert _same(_adapters(run), _clean(ml, tmp_path / "clean", 70))


def test_a_failure_before_any_backward_still_lets_the_earlier_calls_step(ml, tmp_path):
    """As before: a call that stopped before its backward added nothing, and the update of
    the calls before it is applied (a validated run's caller may go on)."""
    run = _run(ml, tmp_path / "a")

    def fails(lp, sub, **_):
        raise ValueError("a loss that fails")

    run.forward_backward(_batch(10))
    with pytest.raises(ValueError):
        run.forward_backward(_batch(40), loss=fails)
    run.optim_step()
    assert run.step == 1
    assert _same(_adapters(run), _clean(ml, tmp_path / "clean", 10))


@pytest.mark.parametrize("what", ["loss", "grad_norm"])
def test_a_nonfinite_stop_drops_the_update_and_a_retry_does_not_step(ml, tmp_path, what):
    from poros.core.errors import PorosStepCheckError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    if what == "loss":
        def nan(lp, sub, **_):
            from poros import losses

            out = losses.get("cross_entropy")(lp, sub)
            return type(out)(out.value * float("nan"), out.metrics)

        run.forward_backward(_batch(10), loss=nan)
    else:
        param = next(p for n, p in run._engine.model.named_parameters() if "lora_B" in n)
        handle = param.register_hook(lambda g: g * float("inf"))
        run.forward_backward(_batch(10))
        handle.remove()
    with pytest.raises(PorosStepCheckError) as err:
        run.optim_step()
    assert what in err.value.witness
    _dropped(run, before)


def test_a_trainer_built_without_the_check_drops_the_update(ml, tmp_path):
    """A carried family's trainer built for evaluation or export (``_card_check_due``) takes no
    update: the refused one leaves no gradient or result behind."""
    from poros.core.errors import PorosStepCheckError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    run._engine._card_check_due = "inkling2_loop"
    run.forward_backward(_batch(10))
    with pytest.raises(PorosStepCheckError):
        run.optim_step()
    _dropped(run, before)


def test_a_dropped_pass_leaves_no_shape_to_size_the_cache_on(ml, tmp_path):
    """A pass that ran out of memory after its shape was kept (an SSD store's, a looped
    decoder's): the next update's sizing never sees it."""
    import torch

    from poros.core.errors import PorosOOMError

    run = _run(ml, tmp_path / "a")
    engine = run._engine
    engine.sss_pass_begins = lambda feed: engine._sss_pass_shapes.append((1, 16))

    def out_of_memory(*a, **k):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    engine._forward_train_logits = out_of_memory
    with pytest.raises(PorosOOMError):
        run.forward_backward(_batch(10))
    assert engine._sss_pass_shapes == []
    engine._sss_pass_shapes.append((1, 4096))  # and an intentional discard drops one too
    run.discard()
    assert engine._sss_pass_shapes == []


@pytest.mark.parametrize("stop", ["interrupt", "out of memory"])
def test_a_stop_after_the_backward_before_the_result_is_kept_drops_the_update(ml, tmp_path,
                                                                            monkeypatch, stop):
    """Every backward of the second call ran, then joining its slices' results stopped: its
    gradient has no result, so the update is dropped (an interrupt: at optim_step; out of
    memory: at once, as any out-of-memory error in a call)."""
    import torch

    import poros.train.run as run_mod
    from poros.core.errors import PorosOOMError, PorosStepCheckError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    real, calls = run_mod._join, []

    def join(parts, batch):
        calls.append(1)
        if len(calls) == 2:
            if stop == "interrupt":
                raise KeyboardInterrupt
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(parts, batch)

    monkeypatch.setattr(run_mod, "_join", join)
    run.forward_backward(_batch(10))
    if stop == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            run.forward_backward(_batch(40))
        with pytest.raises(PorosStepCheckError):
            run.optim_step()
    else:
        with pytest.raises(PorosOOMError):
            run.forward_backward(_batch(40))
    _dropped(run, before)


def _block_major_run(ml, folder):
    from tests.test_block_major_dropout import _run as block_major_run

    return block_major_run(ml, folder, block_major=True, dropout=0.0)


def _two_rows(start):
    return Batch([Datum.from_sequence(list(range(start, start + 16))),
                  Datum.from_sequence(list(range(start + 3, start + 19)))])


def test_a_block_major_loss_that_fails_at_its_first_head_keeps_the_calls_before(ml, tmp_path):
    """Block-major as the sequential loop: a loss that raises at the first micro-batch's head,
    before the driver's backward, adds no gradient, so the call before steps alone, the same
    bytes as a one-call update."""
    def fails(lp, sub, **_):
        raise ValueError("a loss that fails")

    run = _block_major_run(ml, tmp_path / "a")
    run.forward_backward(_two_rows(10))
    assert run._engine._block_major_ran  # the driver ran it
    with pytest.raises(ValueError):
        run.forward_backward(_two_rows(40), loss=fails)
    run.optim_step()
    assert run.step == 1
    alone = _block_major_run(ml, tmp_path / "alone")
    alone.forward_backward(_two_rows(10))
    alone.optim_step()
    assert _same(_adapters(run), _adapters(alone))


def test_a_mac_out_of_memory_error_drops_the_update_as_cuda_s_does(ml, tmp_path):
    """On a Mac the allocator's out-of-memory error is a plain RuntimeError: it drops the
    update at once, as CUDA's does, so a caller can catch it and go on with a smaller batch."""
    from poros.core.errors import PorosOOMError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    engine, calls = run._engine, []
    real = engine.sss_pass_ends

    def ends():
        calls.append(1)
        real()
        if len(calls) == 2:  # the second call, after its backward
            raise RuntimeError("MPS backend out of memory")

    def mps_oom(exc):  # what poros.metal.watchdog says of the Mac's error
        if "out of memory" in str(exc):
            raise PorosOOMError("This Mac ran out of memory")

    engine.sss_pass_ends = ends
    engine._raise_if_mps_oom = mps_oom
    run.forward_backward(_batch(10))
    with pytest.raises(PorosOOMError):
        run.forward_backward(_batch(40))
    assert run._pending == [] and not run._broken
    assert all(p.grad is None for p in engine.model.parameters())
    assert _same(_adapters(run), before)
    run.forward_backward(_batch(70))  # a smaller batch, say: it steps cleanly
    run.optim_step()
    assert _same(_adapters(run), _clean(ml, tmp_path / "clean", 70))


def test_a_typed_mac_out_of_memory_error_drops_the_update_too(ml, tmp_path):
    """On a Mac a typed out-of-memory error (torch.OutOfMemoryError) is said as the Mac's own
    error: the update is dropped before that, so nothing of it, the call before included, is
    left for an optim_step."""
    import torch

    from poros.core.errors import PorosOOMError

    run = _run(ml, tmp_path / "a")
    before = _adapters(run)
    engine, calls = run._engine, []
    real = engine.sss_pass_ends

    def ends():
        calls.append(1)
        real()
        if len(calls) == 2:
            raise torch.OutOfMemoryError("MPS backend out of memory")

    def mps_oom(exc):  # the Mac's: poros.metal.watchdog.oom_error clears the gradients
        engine.optimizer.zero_grad(set_to_none=True)
        raise PorosOOMError("This Mac ran out of memory")

    engine.sss_pass_ends = ends
    engine._raise_if_mps_oom = mps_oom
    run.forward_backward(_batch(10))
    with pytest.raises(PorosOOMError):
        run.forward_backward(_batch(40))
    _dropped(run, before)


def test_a_block_major_head_whose_gradient_fails_keeps_the_calls_before(ml, tmp_path):
    """A loss that returns a detached value: every head returns, and the driver's gradient of
    the heads fails, still before its backward writes any adapter's gradient. The call before
    steps alone, the same bytes as a one-call update."""
    def detached(lp, sub, **_):
        from poros import losses

        out = losses.get("cross_entropy")(lp, sub)
        return type(out)(out.value.detach(), out.metrics)

    run = _block_major_run(ml, tmp_path / "a")
    run.forward_backward(_two_rows(10))
    with pytest.raises(RuntimeError):
        run.forward_backward(_two_rows(40), loss=detached)
    assert not run._broken
    run.optim_step()
    alone = _block_major_run(ml, tmp_path / "alone")
    alone.forward_backward(_two_rows(10))
    alone.optim_step()
    assert _same(_adapters(run), _adapters(alone))


def test_a_block_major_stop_after_the_driver_s_backward_drops_the_update(ml, tmp_path,
                                                                        monkeypatch):
    """The driver's backward ran (its marker set), then the call stopped: the update is
    dropped, as on the sequential path."""
    import poros.train.run as run_mod
    from poros.core.errors import PorosStepCheckError

    run = _block_major_run(ml, tmp_path / "a")
    before = _adapters(run)
    real, calls = run_mod._join, []

    def join(parts, batch):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(parts, batch)

    monkeypatch.setattr(run_mod, "_join", join)
    run.forward_backward(_two_rows(10))
    with pytest.raises(KeyboardInterrupt):
        run.forward_backward(_two_rows(40))
    assert run._engine._adapter_grads_began and run._broken
    with pytest.raises(PorosStepCheckError):
        run.optim_step()
    _dropped(run, before)
