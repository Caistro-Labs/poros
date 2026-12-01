"""The larger card's check of one gate receipt (docs/validation/int/4090/inkling2/larger_card/scripts/
check_receipt.py) on made-up receipts: the expert compute and the attention each arm ran must be
the ones asked, from each arm's own record; a missing record, both arms on the torch tiling, or
arms that differ FAIL."""

from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest

from tests.benchmark_logs import benchmark_log

SCRIPT = "docs/validation/int/4090/inkling2/larger_card/scripts/check_receipt.py"
KERNEL = {"path": "kernel", "why": "verified on cuda:0 (bfloat16, head_dim=128, block_d=128)"}
TORCH = {"path": "torch", "why": "the kernel's check failed here"}


def _arm(streamed: bool, *, experts="fused", calls=(240, 0), verdict=KERNEL) -> dict:
    fused, eager = calls
    return {"report": {"dense_streamed": streamed, "expert_compute": experts},
            "losses": [11.69, 11.70],
            "adapters": {"moved": 247, "tensors": 288, "max_abs_change": 4.7e-5, "finite": True,
                         "trained": True},
            "attention": {"asked": "fused", "calls": {"fused": fused, "eager": eager},
                          "verdict": verdict}}


GOOD = {"passed": True,
        "parity": {"losses_bitwise_equal": True, "grad_norms_bitwise_equal": True,
                   "adapter_weights_bitwise_equal": True},
        "quality": {"eval_ce_bitwise_equal": True},
        "speed": {"streamed_peak_vram_bytes": 2**30, "resident_peak_vram_bytes": 2**31,
                  "streamed_sec_per_step": 3.5, "resident_sec_per_step": 1.2},
        "load_host_rss_high_water_bytes": 2**35,
        "streamed": _arm(True), "resident": _arm(False)}


def _check(tmp_path, receipt: dict, *args: str) -> subprocess.CompletedProcess:
    script = benchmark_log(SCRIPT)
    (tmp_path / "r.json").write_text(json.dumps(receipt))
    (tmp_path / "log.txt").write_text("ABSOLUTE GATE PASS {}\n")
    return subprocess.run([sys.executable, str(script), str(tmp_path / "r.json"),
                           str(tmp_path / "log.txt"), *args], capture_output=True, text=True)


def _with(**arms) -> dict:
    out = copy.deepcopy(GOOD)
    out.update(arms)
    return out


def test_both_arms_on_the_kernel_and_the_fused_experts_pass(tmp_path):
    done = _check(tmp_path, GOOD, "--expert-compute", "fused", "--attention", "fused")
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "VERDICT PASS", done.stdout


def test_an_eager_record_passes_only_as_eager(tmp_path):
    eager = _with(streamed=_arm(True, calls=(0, 240), verdict=None),
                  resident=_arm(False, calls=(0, 240), verdict=None))
    assert _check(tmp_path, eager, "--expert-compute", "fused", "--attention", "eager"
                  ).returncode == 0
    assert _check(tmp_path, eager, "--expert-compute", "fused", "--attention", "fused"
                  ).returncode == 1


@pytest.mark.parametrize("receipt", [
    _with(streamed={**_arm(True), "attention": None}),  # a missing attention record
    _with(resident={k: v for k, v in _arm(False).items() if k != "attention"}),
    _with(streamed=_arm(True, verdict=TORCH), resident=_arm(False, verdict=TORCH)),  # both torch
    _with(resident=_arm(False, verdict=TORCH)),  # mixed arms
    _with(resident=_arm(False, calls=(200, 40))),  # an eager call in a fused arm
    _with(streamed=_arm(True, experts="reference")),  # another expert compute
    _with(resident={**_arm(False), "report": {"dense_streamed": False}}),  # none recorded
], ids=["no-attention", "attention-key-gone", "both-torch", "mixed", "eager-call",
        "other-experts", "no-experts"])
def test_a_record_that_does_not_show_what_was_asked_fails(tmp_path, receipt):
    done = _check(tmp_path, receipt, "--expert-compute", "fused", "--attention", "fused")
    assert done.returncode == 1 and done.stdout.splitlines()[-1] == "VERDICT FAIL", done.stdout


def test_the_modes_must_be_given(tmp_path):
    assert _check(tmp_path, GOOD).returncode == 2  # argparse: --expert-compute, --attention
