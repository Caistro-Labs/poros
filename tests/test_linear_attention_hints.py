"""The pre-run check's one note on linear attention, in the plan's notes (its warnings, in the
plan's JSON) and said by poros train's check: on a dense Qwen3.5 model on a CUDA GPU, the kernel
suggested at rows of 2,048 tokens or more with linear_attention and POROS_LINEAR_ATTENTION unset,
and said to be slower at 1,024 or fewer where the kernel is set. A note only: no figure, verdict,
path, refusal or warning changes. No note on a Mac, without a GPU, on a MoE model or another
family."""

from __future__ import annotations

import types

import pytest

from poros.cli.context import Context
from poros.cli.schemas import PlanGpu
from poros.cli.verbs import shared
from poros.core import compute as core

ENV = core.LINEAR_ATTENTION_ENV
RTX4090 = PlanGpu(name="RTX 4090", total_gib=23.52, free_gib=23.1, source="spec")
MAC = PlanGpu(name="Apple M4", total_gib=16.0, free_gib=None, source="spec", unified=True)
DENSE = "Qwen/Qwen3.8-27B"
LONG, SHORT = core.LINEAR_ATTENTION_HINT_LONG, core.LINEAR_ATTENTION_HINT_SHORT


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _notes(model=DENSE, seq=2048, gpu=RTX4090, **said):
    p = shared.plan_for(model, Context(fixed_gpu=gpu, fixed_cached=frozenset()), seq_len=seq,
                        path_settings=said or None)
    return p, [w for w in p.warnings if w in core.LINEAR_ATTENTION_HINTS]


def test_the_notes_say_the_setting():
    assert LONG == ("rows this long ran faster in less GPU memory with the kernel, the default "
                    "where measured (linear_attention=reference is set)")
    # no longer said (the kernel measured faster at every length at the rule level), kept for
    # the filters that read LINEAR_ATTENTION_HINTS
    assert SHORT == ("linear_attention=kernel measured slower than the standard implementation "
                     "on rows this short")


@pytest.mark.parametrize("seq", [2048, 4096, 8192])
def test_the_reference_set_at_long_rows_on_a_4090_the_default_is_noted(seq):
    p, said = _notes(seq=seq, linear_attention="reference")
    assert p.model_type == "qwen3_5"
    assert said == [LONG]
    assert LONG in p.model_dump(by_alias=True)["warnings"]  # in the plan's JSON


@pytest.mark.parametrize("seq", [512, 1024, 2047, 2048, 8192])
def test_unset_nothing_is_said(seq):  # the kernel runs: nothing to suggest
    assert _notes(seq=seq)[1] == []


@pytest.mark.parametrize("seq", [512, 1024])
def test_the_kernel_at_short_rows_is_said_nothing(seq):
    assert _notes(seq=seq, linear_attention="kernel")[1] == []


def test_the_variable_counts_as_set(monkeypatch):
    monkeypatch.setenv(ENV, "reference")
    assert _notes(seq=2048)[1] == [LONG]
    assert _notes(seq=1024)[1] == []
    monkeypatch.setenv(ENV, "kernel")
    assert _notes(seq=1024)[1] == [] and _notes(seq=2048)[1] == []


@pytest.mark.parametrize("mode, seq", [("kernel", 2048), ("kernel", 4096), ("windowed", 2048),
                                       ("reference", 512), ("windowed", 512)])
def test_set_otherwise_nothing_is_said(mode, seq):
    assert _notes(seq=seq, linear_attention=mode)[1] == []


@pytest.mark.parametrize("model", ["Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen2.5-7B"])
def test_a_moe_qwen3_5_or_another_family_gets_no_note(model):
    assert _notes(model=model, seq=2048)[1] == []
    assert _notes(model=model, seq=1024, linear_attention="kernel")[1] == []


def test_a_mac_gets_no_note():
    assert _notes(gpu=MAC, seq=2048)[1] == []


def test_without_a_cuda_gpu_there_is_no_note():
    cfg = types.SimpleNamespace(max_seq_length=4096, linear_attention="reference")
    assert core.linear_attention_hint(cfg, model_type="qwen3_5", cuda=False) is None
    assert core.linear_attention_hint(cfg, model_type="qwen3_5", cuda=True) == LONG
    assert core.linear_attention_hint(cfg, model_type="qwen3_5_text", cuda=True) == LONG
    assert core.linear_attention_hint(cfg, model_type="qwen3_5_moe", cuda=True) is None


@pytest.mark.parametrize("seq", [512, 1024, 2048, 4096])
def test_the_note_changes_nothing_else_in_the_plan(seq):
    """The plan with the kernel set and with it unset: the same figures, verdicts, path and
    every other note."""
    unset, _ = _notes(seq=seq)
    kernel, _ = _notes(seq=seq, linear_attention="kernel")
    a, b = unset.model_dump(), kernel.model_dump()
    a["warnings"] = [w for w in a["warnings"] if w not in core.LINEAR_ATTENTION_HINTS]
    b["warnings"] = [w for w in b["warnings"] if w not in core.LINEAR_ATTENTION_HINTS]
    assert a == b
    assert (unset.path, unset.path_reason, unset.offload_reason) == (
        kernel.path, kernel.path_reason, kernel.offload_reason)


@pytest.mark.parametrize("seq", [1024, 2048, 4096])
def test_the_check_decides_the_same_with_the_kernel_set_or_unset(seq):
    """poros train's check (poros.preflight.fit.check) on the 4090: the same path, tables,
    inputs, block, refusal and warnings either way: the field is compared as the variable is
    (never), so a measured placement stays covered."""
    from poros.core.config import PorosConfig
    from poros.preflight.fit import check, run_planner

    plan = run_planner("qwen3_5", gpu=RTX4090, model_config=None, host_free_gib=120.0)

    def decided(**kw):
        cfg = PorosConfig(model_name_or_path=DENSE, dataset="synthetic", max_seq_length=seq,
                          **kw)
        fit = check(cfg, plan)
        return (cfg.path, cfg.path_reason, cfg.offload_embeddings_and_head,
                cfg.offload_suffix_inputs_to_cpu, cfg.block_size, fit.warning,
                str(fit.vram), str(fit.host), fit.cap, fit.note)

    assert decided() == decided(linear_attention="kernel")


def test_poros_trains_check_says_the_note(monkeypatch):
    """_tell_fit, the check's words before the download: the plan's linear-attention note, once,
    beside its other notes; nothing else of the plan's warnings is printed."""
    from poros.cli.commands import train as cli_commands_train

    printed = []
    monkeypatch.setattr(cli_commands_train, "_ui", lambda: (types.SimpleNamespace(
        print=lambda lines: printed.append(lines)), None, 100))
    p, _ = _notes(seq=2048, linear_attention="reference")
    fit = types.SimpleNamespace(p=p, path=None, offload=None, inputs=None, block=None, cap=None,
                                host_warning=None, note=None, warning=None, vram=None, host=None)
    cfg = types.SimpleNamespace(block_size=None, path="efficient")
    cli_commands_train._tell_fit(cfg, fit, False)
    text = " ".join("".join(seg[0] for seg in line) for lines in printed for line in lines)
    assert text.count(LONG) == 1 and "linear attention" in text
    printed.clear()
    p, _ = _notes(seq=1024)
    cli_commands_train._tell_fit(cfg, types.SimpleNamespace(**{**vars(fit), "p": p}), False)
    from poros.plan.make import gpu_unmeasured

    text = "".join(seg[0] for lines in printed for line in lines for seg in line)
    said = gpu_unmeasured(p) or ""  # close to the card or not, by the kernels this machine has
    assert "linear attention" not in text and said in text and bool(said) == bool(text)


@pytest.mark.parametrize("mode", ["kernel", "reference", "windowed", ""])
@pytest.mark.parametrize("seq", [1024, 2048])
def test_no_resume_gets_a_note(mode, seq):
    """The note is for new runs: a resume keeps its checkpoint's recorded mode whatever is set
    (poros.preflight.resume.resumed_compute carries it; "": none recorded, a 1.0.0 or unset
    run's checkpoint, the reference), so neither note is said."""
    from poros.core.config import PorosConfig
    from poros.preflight.fit import run_planner

    plan = run_planner("qwen3_5", gpu=RTX4090, model_config=None, host_free_gib=120.0)
    for field in (None, "kernel", "reference"):
        cfg = PorosConfig(model_name_or_path=DENSE, dataset="synthetic", max_seq_length=seq,
                          linear_attention=field)
        fresh = [w for w in plan(cfg).warnings if w in core.LINEAR_ATTENTION_HINTS]
        cfg._resumed_linear_attention = {"mode": mode, "reason": "asked"}
        assert [w for w in plan(cfg).warnings if w in core.LINEAR_ATTENTION_HINTS] == []
        assert fresh == ([LONG] if field == "reference" and seq == 2048 else [])


@pytest.mark.parametrize("held", [{"mode": "", "reason": None},
                                  {"mode": "reference", "reason": "asked"}])
def test_a_resume_of_a_1_0_0_or_reference_checkpoint_gets_no_note(held):
    cfg = types.SimpleNamespace(max_seq_length=2048, linear_attention="reference",
                                _resumed_linear_attention=held)
    assert core.linear_attention_hint(cfg, model_type="qwen3_5", cuda=True) is None
    fresh = types.SimpleNamespace(max_seq_length=2048, linear_attention="reference")
    assert core.linear_attention_hint(fresh, model_type="qwen3_5", cuda=True) == LONG


def test_a_simulated_16_gb_m4_gets_no_note_at_2048():
    """A dense Qwen3.5 plan on a simulated 16 GB M4 (a unified GPU, not CUDA) at 2,048 tokens."""
    m4 = PlanGpu(name="Apple M4", total_gib=16.0, free_gib=None, source="spec", unified=True)
    p, said = _notes(gpu=m4, seq=2048)
    assert said == [] and not any(w in core.LINEAR_ATTENTION_HINTS for w in p.warnings)
    p, said = _notes(gpu=m4, seq=1024, linear_attention="kernel")
    assert said == []
    import inspect

    from poros.plan import make

    # the plan's own gate too, should a unified card ever reach its leaf: CUDA, not unified
    assert "cuda=gpu is not None and not gpu.unified" in inspect.getsource(make._make_plan)


def test_the_load_re_check_does_not_say_the_note_again(monkeypatch):
    from poros.cli.commands import train as cli_commands_train

    printed = []
    monkeypatch.setattr(cli_commands_train, "_ui", lambda: (types.SimpleNamespace(
        print=lambda lines: printed.append(lines)), None, 100))
    p, _ = _notes(seq=2048, linear_attention="reference")
    fit = types.SimpleNamespace(p=p, path=None, offload=None, inputs=None, block=None, cap=None,
                                host_warning=None, note=None, warning=None, vram=None, host=None)
    cli_commands_train._tell_fit(types.SimpleNamespace(block_size=None, path="efficient"), fit,
                                 False, notes=False)
    assert printed == []
    import inspect

    src = inspect.getsource(cli_commands_train._plan_gate)
    assert "_tell_fit(cfg, fit, force, notes=False)" in src  # the load's re-check
