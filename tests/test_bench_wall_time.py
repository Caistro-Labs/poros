"""Wall time covers the whole arm, and failed attempts cannot win a comparison."""

import json
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from poros.bench import runner
from poros.bench.artifacts import RunArtifact, append_artifact_jsonl
from poros.bench.baselines import unsloth
from poros.bench.specs import BenchmarkSpec


def _result(**fields):
    return RunArtifact(method="poros", model_id="tiny", display_name="tiny", precision="nf4",
                       **fields)


def _spec(**training):
    return BenchmarkSpec(spec_id="wall", models=[{"model_id": "tiny", "display_name": "tiny"}],
                         training=training)


@pytest.mark.parametrize("statuses, wall", [
    (["ok", "ok", "ok"], 4.0),
    (["ok", "ok", "oom"], 3.0),
])
def test_entire_attempts_and_median(monkeypatch, statuses, wall):
    starts_and_ends = iter([100., 110., 200., 204., 300., 303.])
    outcomes = iter(statuses)
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(starts_and_ends)))
    monkeypatch.setattr(runner, "_environment", lambda: {"versions": {
        "transformers": "test", "bitsandbytes": "test",
    }})
    monkeypatch.setitem(runner.BASELINE_REGISTRY, "poros",
                        lambda *args: _result(status=next(outcomes)))
    arm = runner._run_cell_multipass("poros", "tiny", "tiny", "nf4", _spec(n_passes=3))
    assert arm.wall_seconds == wall
    assert arm.pass_wall_seconds == [10, 4, 3]
    assert arm.status == statuses[-1]
    assert arm.n_passes == 3
    assert len(arm.workload_sha256) == 64


def test_success_workload_guard_and_failure_in_api_and_cli(tmp_path, monkeypatch):
    from poros.cli.main import app

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    success = _result(wall_seconds=5.0, workload_sha256="same", vram_peak_mb=1024,
                      s_per_step=2.0)
    append_artifact_jsonl(success, a / "results.jsonl")
    failure = _result(wall_seconds=1.0, workload_sha256="same", status="oom", oom=True)
    append_artifact_jsonl(failure, b / "results.jsonl")
    assert runner.compare(a, b)["cells"][0]["wall_delta_s"] is None
    assert success.wall_delta_from(_result()) is None  # historical artifact
    assert success.wall_delta_from(success.model_copy(update={"workload_sha256": "other"})) is None
    assert success.wall_delta_from(success.model_copy(update={"wall_seconds": 8})) == -3
    monkeypatch.setenv("COLUMNS", "160")
    cli = CliRunner()
    for options in ([], ["--wall-time"]):
        result = cli.invoke(app, ["bench", "compare", str(a), str(b), *options])
        assert result.exit_code == 0, result.output
        assert "oom" in result.output
        assert "-1.0 GB" not in result.output and "-2.00 s" not in result.output
    assert "5.00 s" in result.output and "1.00 s" in result.output
    assert "-4.00 s" not in result.output


@pytest.mark.parametrize("precision, loaded, accepted", [
    ("fp16", "float16", True),
    ("bf16", "bfloat16", True),
    ("nf4", "float16", True),
    ("bf16", "float16", False),
])
def test_unsloth_load_dtype_and_fallback(monkeypatch, capsys, precision, loaded, accepted):
    torch = pytest.importorskip("torch")
    calls = []

    class FakeUnsloth:
        @staticmethod
        def from_pretrained(**kwargs):
            calls.append(kwargs)
            return torch.nn.Linear(2, 2, dtype=getattr(torch, loaded)), None

        @staticmethod
        def get_peft_model(*args, **kwargs):
            raise RuntimeError("test stopped after checking loaded dtype")

    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=FakeUnsloth))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    exec(compile(unsloth._build_script(_spec(), "tiny", precision), "<bench arm>", "exec"), {})
    row = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    requested = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    assert calls[0]["dtype"] == requested
    assert calls[0]["load_in_4bit"] is (precision == "nf4")
    assert row["status"] == "error"
    assert ("test stopped after checking loaded dtype" in row["error_message"]) is accepted
    assert ("loaded no base parameters" in row["error_message"]) is (not accepted)
