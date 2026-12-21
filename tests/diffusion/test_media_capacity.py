import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.diffusion.tiny_models import script

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")


@pytest.mark.parametrize("hard_failure", [False, True])
@pytest.mark.parametrize("objective", [None, "jobs-per-hour"])
def test_capacity_ranks_only_completed_trials(tmp_path, monkeypatch, hard_failure, objective):
    mod = script(monkeypatch, "media_visual_capacity")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fixture")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=8 * 2**30)
    )
    manifest = tmp_path / "jobs.json"
    manifest.write_text('[{"name":"one"},{"name":"two"}]')
    dest = tmp_path / "campaign"
    argv = ["capacity", "--jobs", str(manifest), "--output", str(dest), "--vram-gib", "6",
            "--placements", "resident", "0", "--batch-sizes", "1", "2"]
    monkeypatch.setattr(sys, "argv", argv + (["--objective", objective] if objective else []))
    # Two quick OOMs, then a 10-second and a 25-second packed job. The second
    # completes more warm updates/s but spends longer on load and validation.
    clock = iter([0., 1., 1., 2., 2., 12., 12., 37.])
    monkeypatch.setattr(mod, "time", SimpleNamespace(perf_counter=lambda: next(clock)))

    def execute(cmd, stdout, **kwargs):
        assert cmd[cmd.index("--mode") + 1] == "packed"
        width = int(cmd[cmd.index("--jobs-per-batch") + 1])
        if cmd[cmd.index("--placement") + 1] == "resident":
            oom = "torch.OutOfMemoryError: CUDA out of memory."
            print("RuntimeError: broken feature" if hard_failure else oom, file=stdout)
            return SimpleNamespace(returncode=1)
        target = Path(cmd[cmd.index("--output") + 1]) / "packed/receipt.json"
        target.parent.mkdir(parents=True)
        receipt = {
            "mode": "packed", "jobs": 2, "warm_adapter_updates_per_second": width * 2,
            "total_adapter_updates_per_second": width, "peak_allocated_bytes": 1000000,
            "peak_reserved_bytes": 1200000, "training_host_to_device_bytes": 2000000,
        }
        target.write_text(json.dumps(receipt))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mod.subprocess, "run", execute)
    if hard_failure:
        with pytest.raises(SystemExit, match="failed"):
            mod.main()
    else:
        mod.main()
    report = json.loads((dest / "capacity.json").read_text())
    assert report["objective"] == (objective or "warm-updates-per-second")
    if hard_failure:
        assert report["fastest_completed"] is None
        assert [x["status"] for x in report["trials"]] == ["error"]
    else:
        statuses = ["out_of_memory", "out_of_memory", "completed", "completed"]
        assert [x["status"] for x in report["trials"]] == statuses
        assert all("jobs_per_hour" not in trial for trial in report["trials"][:2])
        assert [t["jobs_per_hour"] for t in report["trials"][2:]] == [720., 288.]
        assert report["fastest_completed"] == (
            "keep-0-batch-1" if objective else "keep-0-batch-2"
        )
        assert (dest / report["trials"][-1]["receipt"]).is_file()
