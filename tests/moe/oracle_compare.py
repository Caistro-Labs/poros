"""The oracle tests' comparison of many tensors' errors with one bound
(tests/moe/test_inkling2_oracle.py), apart so its own test runs without the oracle."""

from __future__ import annotations

import math


def within(errors, tol: float) -> tuple:
    """``errors``: (relative error, name) pairs. Every one finite and under ``tol``, checked one
    by one (a NaN compares False with everything, so max() could keep a finite worst beside it);
    returns the worst, for the message."""
    errors = list(errors)
    bad = [(e, n) for e, n in errors if not math.isfinite(e) or not e < tol]
    assert not bad, bad
    return max(errors)
