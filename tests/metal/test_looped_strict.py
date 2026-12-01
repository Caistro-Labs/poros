"""tests/metal/test_looped.py in a process of its own with MKL's reproducible mode.

Those tests hold a looped decoder on the Mac path's CPU double to the family's own visits, and to
the CUDA route on the CPU, bit for bit. torch's CPU BLAS on x86 (MKL) picks its GEMM kernels by
operand alignment, so two places of one process can round the same fp32 matmul differently, and
the comparisons passed or failed with where tensors happened to sit. ``MKL_CBWR=AUTO,STRICT``
makes MKL's results independent of alignment; it must be set before MKL first runs, so the file
runs here, in a child whose environment has it from the start, and the rest of the suite keeps
the BLAS a user's run has. No other BLAS reads the variable.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform == "darwin", reason="a Mac's own gate (poros.metal.require) comes first there")
pytest.importorskip("torch")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]


def test_the_looped_comparisons_pass_under_mkl_s_reproducible_mode(tmp_path):
    env = {**os.environ, "MKL_CBWR": "AUTO,STRICT",
           "PYTHONPATH": os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH"))
                                         if p)}
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
         f"--basetemp={tmp_path / 'bt'}", str(ROOT / "tests" / "metal" / "test_looped.py")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800)
    tail = (done.stdout + done.stderr)[-4000:]
    assert done.returncode == 0, tail
    counts = dict((k, int(v)) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error)", tail))
    assert counts.get("passed", 0) >= 20, tail
    assert not counts.get("failed") and not counts.get("error"), tail
    assert not counts.get("skipped"), tail  # every comparison ran
