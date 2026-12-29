"""The Mac's memory guard over a whole run: the passes before its first update (held-out rows, a
preference reference) and between updates, in poros.Run and in the trainer's own loop. Tiny runs
through the Mac path on the CPU, the guard real, this machine's swap a number the test sets."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("accelerate")

from poros import data as pdata  # noqa: E402
from poros.core import checkpoints  # noqa: E402
from poros.core.errors import PorosOOMError  # noqa: E402
from poros.metal import machine, watchdog  # noqa: E402
from tests.metal import test_keep as tk  # noqa: E402
from tests.metal import test_mac_path as mp  # noqa: E402

checkpoint, tiny = mp.checkpoint, tk.tiny
GB = 10**9


@pytest.fixture
def swap(monkeypatch):
    """This machine's swap in use, which a test sets. A guard left running ends no test session."""
    used = [5 * GB]
    monkeypatch.setattr(watchdog, "this_memory", lambda: watchdog.REFERENCE_MEMORY)
    monkeypatch.setattr(watchdog, "INTERVAL_S", 0.002)
    monkeypatch.setattr(watchdog, "_boot_free", lambda: 10**12)
    monkeypatch.setattr(machine, "swap_used", lambda: used[0])
    monkeypatch.setattr(machine, "pressure", lambda: 1)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(os, "_exit", lambda code: None)
    return used


def _on_a_mac(engine, monkeypatch) -> list:
    """The guard ``engine`` starts on mps, though its tensors are on the CPU; every guard made."""
    real, made = type(engine)._start_watchdog, []

    def start(*args):
        cpu = engine.device
        engine.device = torch.device("mps")
        try:
            real(engine, *args)
        finally:
            engine.device = cpu
        made.append(engine._watchdog)

    monkeypatch.setattr(engine, "_start_watchdog", start)
    return made


def _trip_at(engine, monkeypatch, swap, row: int) -> list:
    """Swap grows by 3 GB while scored row ``row`` runs, and the guard has seen it by its end."""
    real, seen = engine._forward_eval_logits, []

    def scored(*args, **kwargs):
        seen.append(len(seen))
        out = real(*args, **kwargs)
        if len(seen) == row:
            swap[0] += 3 * GB
            mp._wait_for(engine._watchdog.fired.is_set)
        return out

    monkeypatch.setattr(engine, "_forward_eval_logits", scored)
    return seen


def _rows(engine, pairs: bool = False, n: int = 4):
    gen = torch.Generator().manual_seed(3)
    make = lambda: pdata.Datum.from_sequence(  # noqa: E731
        torch.randint(0, engine.model.config.vocab_size, (9,), generator=gen).tolist())
    return pdata.Data([(make(), make()) if pairs else make() for _ in range(n)], batch_size=1,
                      seed=0, pad_id=0, pairs=pairs)


def _loader(engine, n: int = 4):
    ids = torch.randint(0, engine.model.config.vocab_size, (n, 16),
                        generator=torch.Generator().manual_seed(3))
    return torch.utils.data.DataLoader([{"input_ids": x, "labels": x} for x in ids])


def test_swap_that_fell_back_between_two_passes_is_not_counted_twice(checkpoint, tmp_path, swap,
                                                                     monkeypatch):
    run = mp._run_of(checkpoint, tmp_path)
    made, engine = _on_a_mac(run._engine, monkeypatch), run._engine
    real = engine._forward_eval_logits

    def scored(*args, **kwargs):  # 1.2 GB up, and down again
        swap[0] = 5 * GB + 12 * GB // 10
        mp._wait_for(lambda: engine._watchdog.swap_growth >= 12 * GB // 10)
        out, swap[0] = real(*args, **kwargs), 5 * GB
        return out

    monkeypatch.setattr(engine, "_forward_eval_logits", scored)
    for _ in range(3):
        run.evaluate(_rows(engine, n=1))
    mp._drive(run, 2)
    assert len(made) == 4 and made[-1].swap_growth == 12 * GB // 10 and not made[-1].fired.is_set()


@pytest.mark.parametrize("name", ["evaluate", "reference"])
def test_a_stop_in_a_pass_before_the_first_update_comes_at_the_next_row(checkpoint, tmp_path, swap,
                                                                        monkeypatch, name):
    run = mp._run_of(checkpoint, tmp_path)
    _on_a_mac(run._engine, monkeypatch)
    seen = _trip_at(run._engine, monkeypatch, swap, row=1)
    with pytest.raises(PorosOOMError, match="Swap grew by 3.0 GB at step 0") as stopped:
        getattr(run, name)(_rows(run._engine, pairs=name == "reference"))
    assert len(seen) == 1 and not run._engine._watchdog.live
    assert not checkpoints.list_checkpoints(tmp_path)
    said = stopped.value.info.remediation
    assert "start the run again" in said and "runs continue" not in said
    assert run._engine.model.training  # as it was
    run._engine._forward_eval_logits = type(run._engine)._forward_eval_logits.__get__(run._engine)
    run.evaluate(_rows(run._engine))  # memory freed as told: that swap is no longer this run's
    mp._drive(run, 1)


def test_a_stop_while_scoring_between_updates_keeps_them_and_resumes_to_the_same_bytes(
        checkpoint, tmp_path, swap, monkeypatch):
    def drive(run, n, rows):
        vocab = run._engine.model.config.vocab_size
        for step in run.steps(n):
            run.forward_backward(mp._batch(vocab, step))
            run.optim_step()
            run.evaluate(rows)

    whole = mp._run_of(checkpoint, tmp_path / "whole", save_steps=0)
    drive(whole, 4, _rows(whole._engine))
    first = mp._run_of(checkpoint, tmp_path / "parts", save_steps=0)
    _on_a_mac(first._engine, monkeypatch)
    _trip_at(first._engine, monkeypatch, swap, row=6)  # the second of update 2's
    with pytest.raises(PorosOOMError) as stopped:
        drive(first, 4, _rows(first._engine))
    assert "poros runs continue" in stopped.value.info.remediation
    (step, path), = checkpoints.list_checkpoints(tmp_path / "parts")
    assert step == 1
    second = mp._run_of(checkpoint, tmp_path / "parts", save_steps=0)
    second.load(path)
    drive(second, 4, _rows(second._engine))
    assert mp._finals(second._engine) == mp._finals(whole._engine)


def test_a_stop_met_by_a_forward_pass_between_updates_keeps_them(checkpoint, tmp_path, swap,
                                                                 monkeypatch):
    run = mp._run_of(checkpoint, tmp_path, save_steps=0)
    _on_a_mac(run._engine, monkeypatch)
    batch = mp._batch(run._engine.model.config.vocab_size, 0)
    with pytest.raises(PorosOOMError) as stopped:
        for step in run.steps(4):
            run.forward_backward(batch)
            run.optim_step()
            if step == 1:
                swap[0] += 3 * GB
                mp._wait_for(run._engine._watchdog.fired.is_set)
            run.forward(batch)
    assert "poros runs continue" in stopped.value.info.remediation
    assert [step for step, _ in checkpoints.list_checkpoints(tmp_path)] == [1]


def test_a_stop_a_notebook_was_told_of_never_ends_its_process(checkpoint, tmp_path, swap,
                                                              monkeypatch):
    """The cell's error keeps ``steps`` suspended, so nothing else ends the guard."""
    run = mp._run_of(checkpoint, tmp_path, save_steps=0)
    _on_a_mac(run._engine, monkeypatch)
    batch = mp._batch(run._engine.model.config.vocab_size, 0)
    steps = run.steps(4)
    for _ in range(2):
        next(steps)
        run.forward_backward(batch)
        run.optim_step()
    _trip_at(run._engine, monkeypatch, swap, row=1)
    with pytest.raises(PorosOOMError):
        run.evaluate(_rows(run._engine))
    assert not run._engine._watchdog.live
    assert [step for step, _ in checkpoints.list_checkpoints(tmp_path)] == [1]
    with pytest.raises(PorosOOMError):  # going on all the same stops at the next step
        next(steps)


def test_an_update_whose_gradients_a_stop_cleared_is_not_applied(checkpoint, tmp_path, swap,
                                                                 monkeypatch):
    run = mp._run_of(checkpoint, tmp_path)
    engine = run._engine
    _on_a_mac(engine, monkeypatch)
    _trip_at(engine, monkeypatch, swap, row=1)
    run.forward_backward(mp._batch(engine.model.config.vocab_size, 0))
    with pytest.raises(PorosOOMError):
        run.evaluate(_rows(engine))
    assert run._pending == [] and run._micro == 0
    with pytest.raises(RuntimeError, match="forward_backward"):
        run.optim_step()
    assert not engine.history.losses


@pytest.mark.parametrize("row", [1, 4])
def test_the_trainers_loop_stops_in_its_first_scoring(checkpoint, tmp_path, swap, monkeypatch, row):
    """One step asked: no later step's check would have seen it."""
    trainer = mp._trainer(checkpoint, tmp_path)
    _on_a_mac(trainer, monkeypatch)
    seen = _trip_at(trainer, monkeypatch, swap, row=row)
    with pytest.raises(PorosOOMError) as stopped:
        trainer.train(_loader(trainer), steps=1, eval_dataset=_loader(trainer))
    assert len(seen) == row and not trainer.history.losses
    assert not checkpoints.list_checkpoints(tmp_path)
    assert "start the run again" in stopped.value.info.remediation


def test_the_trainers_loop_keeps_its_updates_when_a_later_scoring_stops(checkpoint, tmp_path, swap,
                                                                        monkeypatch):
    trainer = mp._trainer(checkpoint, tmp_path, eval_steps=1, save_steps=0)
    _on_a_mac(trainer, monkeypatch)
    _trip_at(trainer, monkeypatch, swap, row=6)  # the second of the first score after an update
    with pytest.raises(PorosOOMError) as stopped:
        trainer.train(_loader(trainer, 16), steps=3, eval_dataset=_loader(trainer))
    assert [step for step, _ in checkpoints.list_checkpoints(tmp_path)] == [1]
    assert trainer.global_step == 1 and "poros runs continue" in stopped.value.info.remediation


def test_a_run_trained_whole_ends_whatever_its_last_scoring_sees(checkpoint, tmp_path, swap,
                                                                 monkeypatch):
    trainer = mp._trainer(checkpoint, tmp_path, save_steps=0)
    _on_a_mac(trainer, monkeypatch)
    real, seen = trainer._forward_eval_logits, []

    def scored(*args, **kwargs):
        seen.append(trainer._watchdog.live)
        return real(*args, **kwargs)

    monkeypatch.setattr(trainer, "_forward_eval_logits", scored)
    assert "eval_loss" in trainer.train(_loader(trainer), steps=1, eval_dataset=_loader(trainer))
    assert seen == [True] * 4 + [False] * 4  # as poros.Run's loop, whose guard ends with its steps


def test_a_layer_at_a_time_scoring_stops_between_layers(tiny, tmp_path, swap, monkeypatch):
    trainer = tk._trainer(tiny, tmp_path, 0)
    _on_a_mac(trainer, monkeypatch)
    manager, loads = trainer.block_manager, []
    real = manager.load_block_for_inference

    def load(block, *args, **kwargs):
        loads.append(block)
        real(block, *args, **kwargs)
        if block == 1:
            swap[0] += 3 * GB
            mp._wait_for(trainer._watchdog.fired.is_set)

    monkeypatch.setattr(manager, "load_block_for_inference", load)
    trainer._start_watchdog()
    ids = tk.tf._ids(tiny)
    with pytest.raises(PorosOOMError):
        trainer._evaluate_batches([{"input_ids": ids, "labels": ids}] * 3)
    assert loads == [0, 1]
    trainer._stop_watchdog()


@pytest.mark.parametrize("saved", [True, False])
def test_a_step_that_never_ends_is_told_what_it_can_go_on_from(swap, monkeypatch, capsys, saved):
    monkeypatch.setattr(watchdog, "STEP_WAIT_S", 0.01)
    exits = []
    monkeypatch.setattr(os, "_exit", exits.append)
    monkeypatch.setattr(machine, "pressure", lambda: watchdog.CRITICAL)
    watchdog.Watchdog(saved=lambda: saved)
    mp._wait_for(lambda: exits)
    said = capsys.readouterr().err
    assert ("poros runs continue" in said, "start the run again" in said) == (saved, not saved)
