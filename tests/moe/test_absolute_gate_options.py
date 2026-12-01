"""scripts/moe_absolute_gate.py's expert compute option and its adapter record, on the CPU (the gate
itself needs CUDA). ``--expert-compute default`` asks what a run of the family's default settings
asks (poros.core.compute.choose); left out, both arms keep the reference compute every receipt
ran; ``adapters_moved`` says how many adapter tensors an arm's steps changed."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_SPEC = importlib.util.spec_from_file_location(  # loaded by path: scripts/ stays off sys.path
    "moe_absolute_gate", Path(__file__).resolve().parents[2] / "scripts" / "moe_absolute_gate.py")
gate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate)


def test_default_asks_what_a_default_run_asks():
    assert gate.resolve_expert_compute("default", cuda=True, triton=True) == "auto"
    assert gate.resolve_expert_compute("default", cuda=True, triton=True, store="ssd") == "auto"
    assert gate.resolve_expert_compute("default", cuda=False, triton=True) == "reference"
    assert gate.resolve_expert_compute("default", cuda=True, triton=False) == "reference"
    assert gate.resolve_expert_compute("default", cuda=True, triton=True,
                                       gpu_reason="compute capability 7.5") == "reference"
    for asked in ("reference", "fused", "auto"):
        assert gate.resolve_expert_compute(asked, cuda=False) == asked
    with pytest.raises(SystemExit):
        gate.resolve_expert_compute("grouped", cuda=True)


def test_the_option_reaches_the_gate_and_its_default_is_unchanged(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(gate, "run_gate", lambda **kw: seen.append(kw) or {"passed": True})
    for extra, want in (([], "reference"), (["--expert-compute", "default"], "default")):
        out = tmp_path / f"{want}.json"
        monkeypatch.setattr(sys, "argv", ["moe_absolute_gate.py", "--model", "m", "--out",
                                          str(out), *extra])
        gate.main()
        assert seen[-1]["expert_compute"] == want and json.loads(out.read_text())["passed"]


def test_adapters_moved_counts_what_the_steps_changed():
    before = {"a.lora_A": torch.ones(2, 3), "a.lora_B": torch.zeros(3, 2)}
    after = {"a.lora_A": torch.ones(2, 3), "a.lora_B": torch.full((3, 2), -0.25)}
    assert gate.adapters_moved(before, after, losses=[torch.tensor(1.5)],
                               grad_norms=[torch.tensor(0.5)]) == {
        "tensors": 2, "moved": 1, "max_abs_change": 0.25, "finite": True, "trained": True}
    still = gate.adapters_moved(before, before)
    assert still["moved"] == 0 and not still["trained"]


@pytest.mark.parametrize("where", ["weight", "loss", "grad_norm"])
def test_a_nan_is_never_trained(where):
    """A NaN weight never equals itself, so it would count as moved: finiteness is part of it."""
    nan = float("nan")
    before = {"a.lora_B": torch.zeros(3, 2)}
    after = {"a.lora_B": torch.full((3, 2), nan if where == "weight" else -0.25)}
    got = gate.adapters_moved(before, after, losses=[nan if where == "loss" else 1.0],
                              grad_norms=[torch.tensor(nan if where == "grad_norm" else 0.5)])
    assert not got["finite"] and not got["trained"]


def test_the_snapshot_is_on_the_cpu_and_compares_with_any_device():
    """The arm's starting adapters are copied to the CPU (no second copy on the card to inflate
    the peak the gate reports), and compared with the trained ones wherever those are."""
    model = torch.nn.Linear(3, 2)
    model.bias.requires_grad_(False)
    snap = gate.adapter_snapshot(model)
    assert list(snap) == ["weight"] and snap["weight"].device.type == "cpu"
    assert snap["weight"].data_ptr() != model.weight.data_ptr()  # a copy, not a view
    with torch.no_grad():
        model.weight.add_(1.0)
    after = {"weight": model.weight.detach().to(torch.bfloat16)}  # another dtype too
    got = gate.adapters_moved(snap, after)
    assert got["moved"] == 1 and got["trained"] and abs(got["max_abs_change"] - 1.0) < 0.01


def test_a_failed_receipt_exits_nonzero(tmp_path, monkeypatch):
    """The receipt's verdict is the exit code: a script that writes passed=false exits 1, so a
    caller reading only the exit code never records it as a pass."""
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["moe_absolute_gate.py", "--model", "m", "--out", str(out)])
    monkeypatch.setattr(gate, "run_gate", lambda **kw: {"passed": False})
    with pytest.raises(SystemExit) as stopped:
        gate.main()
    assert stopped.value.code == 1 and json.loads(out.read_text())["passed"] is False


def test_the_attention_record_counts_each_path_and_keeps_the_verdict():
    """Each arm's Inkling 2 attention as it ran (V2): its calls by path and the model's verdict.
    On the CPU the fused attention takes the torch tiling (no kernel): a record says so, and a
    family without that attention records nothing."""
    pytest.importorskip("transformers")
    from tests.moe import inkling2_tiny as tiny

    m, ids = tiny.model(torch.float32), tiny.ids()
    with gate.AttentionRecord() as seen:
        m(input_ids=ids, labels=ids)
    eager = seen.record(m)
    assert eager["ran"] == "eager" and eager["path"] == "eager" and eager["calls"]["fused"] == 0
    assert eager["calls"]["eager"] > 0 and eager["verdict"] is None
    m.get_decoder().poros_attention = "fused"
    with gate.AttentionRecord() as seen:
        m(input_ids=ids, labels=ids)
    fused = seen.record(m)
    assert fused["ran"] == "fused" and fused["calls"]["eager"] == 0
    assert fused["verdict"]["path"] == fused["path"] == "torch"  # no kernel on the CPU
    with gate.AttentionRecord() as seen:
        torch.nn.Linear(2, 2)(torch.ones(1, 2))
    assert seen.record(torch.nn.Linear(2, 2)) is None
    from poros.moe.inkling2 import modeling

    assert modeling.Attention.forward is seen._real  # the class's own forward, put back
