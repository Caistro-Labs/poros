"""A fused attention kernel failure stops the update in progress, wherever it comes from.

- ``poros.Run.forward_backward`` drops the update in progress on any error a kernel marked as
  its own failure (``poros_kernel_failed``: ``AttentionKernelError``, and a kernel launch's
  out-of-memory error, which the kernel raises as CUDA's own). Any unmarked error keeps
  today's behaviour (the update stays; the caller may go on).
- ``poros.Run.forward`` (the scoring pass) between a ``forward_backward`` and ``optim_step``
  drops the pending update on the kernel's errors too, and on nothing else.
- The classic loop takes its ordinary out-of-memory path for a kernel launch's out-of-memory
  error.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from poros.core.errors import PorosOOMError  # noqa: E402
from poros.moe.inkling2 import attention_kernels as ak  # noqa: E402
from poros.moe.inkling2.attention_kernels import AttentionKernelError  # noqa: E402
from tests.test_run_api import _chats, _run  # noqa: E402


def _grads(run):
    return [p.grad for p in run._engine.model.parameters() if p.requires_grad]


def _kernel_oom():
    """What the kernel raises for a launch's out-of-memory error (a plain RuntimeError): CUDA's
    own, marked as a kernel failure."""
    original = RuntimeError("CUDA driver error: CUDA_ERROR_OUT_OF_MEMORY (test)")
    try:
        raise ak._marked(ak._kernel_oom(original)) from original
    except torch.OutOfMemoryError as exc:
        return exc


def _kernel_error():
    return ak._marked(AttentionKernelError("the kernel failed (test)"))


@pytest.mark.parametrize("error,raised,dropped", [
    (_kernel_error(), AttentionKernelError, True),
    (_kernel_oom(), PorosOOMError, True),
    (RuntimeError("something else (test)"), RuntimeError, False),
    (AttentionKernelError("unmarked (test)"), AttentionKernelError, False),
], ids=["kernel", "kernel-oom", "other", "unmarked"])
def test_a_kernel_failure_drops_the_pending_update(error, raised, dropped, tmp_path,
                                                   monkeypatch):
    run = _run(torch, tmp_path)
    data = _chats()
    run.forward_backward(data.batch(0))
    assert len(run._pending) == 1 and any(g is not None for g in _grads(run))

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(run._engine, "_forward_train_logits", failing)
    with pytest.raises(raised):
        run.forward_backward(data.batch(1))
    if dropped:
        assert run._pending == [] and all(g is None for g in _grads(run))
    else:
        assert len(run._pending) == 1 and any(g is not None for g in _grads(run))


@pytest.mark.parametrize("error,dropped", [
    (_kernel_error(), True),
    (_kernel_oom(), True),
    (RuntimeError("something else (test)"), False),
], ids=["kernel", "kernel-oom", "other"])
def test_a_kernel_failure_in_the_scoring_pass_drops_the_pending_update(error, dropped,
                                                                       tmp_path, monkeypatch):
    run = _run(torch, tmp_path)
    data = _chats()
    run.forward_backward(data.batch(0))

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(run._engine, "_forward_eval_logits", failing)
    with pytest.raises(type(error)):
        run.forward(data.batch(1))
    if dropped:
        assert run._pending == [] and all(g is None for g in _grads(run))
    else:
        assert len(run._pending) == 1 and any(g is not None for g in _grads(run))
    assert run._engine.model.training  # the scoring pass still puts the model back


def test_the_classic_loop_takes_its_out_of_memory_path_for_a_kernel_oom(tmp_path, monkeypatch):
    from tests.train.test_start_from_adapter import _rows, _trainer

    tr = _trainer(tmp_path / "a")
    error = _kernel_oom()
    assert error.__cause__ is not error and getattr(error, ak.KERNEL_FAILED_MARK)

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(tr, "_sequential_pass", failing)
    with pytest.raises(PorosOOMError) as stopped:
        tr.train(str(_rows(tmp_path / "a.jsonl")), steps=1)
    assert stopped.value.__cause__ is error


@pytest.mark.parametrize("marked", [True, False])
def test_a_marked_failure_on_a_later_micro_batch_leaves_no_gradient(marked, tmp_path,
                                                                    monkeypatch):
    """The classic loop, two micro-batches an update: the first runs, the second's kernel fails.
    A failure the kernel marked takes the first micro-batch's gradients with it (a caller that
    goes on with ``Run.from_trainer`` would otherwise add them to its next update: neither a new
    Run nor anything before its first ``forward_backward`` zeroes them). An unmarked error keeps
    today's behaviour."""
    from tests.train.test_start_from_adapter import _rows, _trainer

    tr = _trainer(tmp_path / "a", gradient_accumulation_steps=2)
    real = tr._sequential_pass
    calls = []

    def second_fails(batch, g, G):
        calls.append(g)
        if len(calls) == 2:
            raise _kernel_error() if marked else RuntimeError("something else (test)")
        return real(batch, g, G)

    monkeypatch.setattr(tr, "_sequential_pass", second_fails)
    with pytest.raises(AttentionKernelError if marked else RuntimeError):
        tr.train(str(_rows(tmp_path / "a.jsonl")), steps=1)
    grads = [p.grad for p in tr.model.parameters() if p.requires_grad]
    if marked:
        assert all(g is None for g in grads)
    else:
        assert any(g is not None for g in grads)
