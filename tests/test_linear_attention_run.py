"""A compute kernel's own failure during a run (an error it marks ``poros_kernel_failed``) drops
the update in progress: ``poros.Run`` discards it in ``forward_backward`` and in the scoring
pass before the error goes on, so a script that catches it cannot apply a failed update; an
unmarked error keeps today's behaviour; the classic loop ends the run with no step."""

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


def _marked(message="the Gated DeltaNet kernel failed"):
    exc = RuntimeError(message)
    exc.poros_kernel_failed = True
    return exc


def _batch():
    return Batch([Datum.from_sequence(list(range(30, 46)))])


def _fail_on(engine, monkeypatch, name, call, error):
    """``engine.<name>`` raises ``error`` on its ``call``-th call (1-based)."""
    real, calls = getattr(engine, name), []

    def wrapped(*a, **kw):
        calls.append(1)
        if len(calls) == call:
            raise error
        return real(*a, **kw)

    monkeypatch.setattr(engine, name, wrapped)


def _grads(run):
    return [p.grad for p in run._engine.model.parameters() if p.requires_grad]


@pytest.mark.parametrize("error", [_marked(), "oom"], ids=["own_failure", "marked_oom"])
def test_a_marked_failure_in_forward_backward_drops_the_whole_update(ml, tmp_path, monkeypatch,
                                                                    error):
    torch = ml
    if error == "oom":  # a launcher's out of memory, as a plain RuntimeError, marked
        error = RuntimeError("CUDA error: out of memory")
        error.poros_kernel_failed = True
    run = _run(torch, tmp_path)
    run.forward_backward(_batch())  # an earlier micro-batch of the same update
    assert run._pending and any(g is not None for g in _grads(run))
    _fail_on(run._engine, monkeypatch, "_forward_train_logits", 1, error)
    with pytest.raises(RuntimeError) as raised:
        run.forward_backward(_batch())
    assert raised.value is error
    assert run._pending == [] and all(g is None for g in _grads(run))


def test_an_unmarked_error_in_forward_backward_keeps_todays_behaviour(ml, tmp_path,
                                                                      monkeypatch):
    torch = ml
    run = _run(torch, tmp_path)
    run.forward_backward(_batch())
    pending = list(run._pending)
    _fail_on(run._engine, monkeypatch, "_forward_train_logits", 1, RuntimeError("other"))
    with pytest.raises(RuntimeError, match="other"):
        run.forward_backward(_batch())
    assert run._pending == pending  # not discarded: the caller may go on, as before
    assert any(g is not None for g in _grads(run))


@pytest.mark.parametrize("marked", [True, False])
def test_a_marked_failure_in_the_scoring_pass_drops_the_pending_update(ml, tmp_path,
                                                                       monkeypatch, marked):
    torch = ml
    run = _run(torch, tmp_path)
    run.forward_backward(_batch())
    pending = list(run._pending)
    error = _marked() if marked else RuntimeError("other")
    _fail_on(run._engine, monkeypatch, "_forward_eval_logits", 1, error)
    with pytest.raises(RuntimeError):
        run.forward(_batch())
    if marked:
        assert run._pending == [] and all(g is None for g in _grads(run))
    else:
        assert run._pending == pending


def test_the_classic_loop_ends_the_run_with_no_step(ml, tmp_path, monkeypatch):
    torch = ml
    from tests.test_train_loop_cpu import _loader, _make_trainer, _tiny_peft_qwen2

    torch.manual_seed(0)
    model, cfg = _tiny_peft_qwen2(torch)
    tr = _make_trainer(torch, model, str(tmp_path))
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    _fail_on(tr, monkeypatch, "_forward_train_logits", 1, _marked())
    with pytest.raises(RuntimeError, match="kernel failed"):
        tr.train(_loader(torch, cfg.vocab_size), steps=2, seq_len=16)
    assert tr.history.losses == []
    after = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    assert all(torch.equal(before[n], after[n]) for n in before)


def test_a_launchers_out_of_memory_reaches_run_as_its_ordinary_out_of_memory(ml, tmp_path,
                                                                            monkeypatch):
    """The kernel turns a launcher's plain-RuntimeError out of memory into CUDA's own: Run
    answers it with its ordinary out-of-memory error, the update dropped."""
    torch = ml
    from poros.core import linear_attention as la
    from poros.core.errors import PorosOOMError

    run = _run(torch, tmp_path)
    run.forward_backward(_batch())
    launcher = RuntimeError("triton: out of memory in the launcher")
    _fail_on(run._engine, monkeypatch, "_forward_train_logits", 1,
             la._as_kernel_failure(launcher))
    with pytest.raises(PorosOOMError):
        run.forward_backward(_batch())
    assert run._pending == [] and all(g is None for g in _grads(run))


@pytest.mark.parametrize("marked", [True, False], ids=["kernel_failure", "unmarked"])
def test_the_classic_loop_drops_the_first_micro_batchs_gradients_on_a_kernel_failure(
        ml, tmp_path, monkeypatch, marked):
    """Two accumulation micro-batches, the Gated DeltaNet kernel's own failure on the second:
    the first one's gradients go with the update, so a caller that catches the error and steps
    anyway applies nothing. An unmarked error leaves them as before."""
    torch = ml
    from poros.core import linear_attention as la
    from tests.test_train_loop_cpu import _loader, _make_trainer, _tiny_peft_qwen2

    torch.manual_seed(0)
    model, cfg = _tiny_peft_qwen2(torch)
    tr = _make_trainer(torch, model, str(tmp_path), grad_accum=2)
    error = la._kernel_failed("injected on the second micro-batch") if marked else \
        RuntimeError("other")
    _fail_on(tr, monkeypatch, "_forward_train_logits", 2, error)
    with pytest.raises(type(error)):
        tr.train(_loader(torch, cfg.vocab_size), steps=1, seq_len=16)
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    if marked:
        assert all(g is None for g in grads)
    else:
        assert any(g is not None for g in grads)
