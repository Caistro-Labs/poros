"""tests/moe/oracle_compare.within: every error finite and under the bound, checked one by one."""

from __future__ import annotations

import pytest

from tests.moe.oracle_compare import within

NAN, INF = float("nan"), float("inf")


def test_the_worst_of_errors_all_within_the_bound():
    assert within([(1e-7, "a"), (3e-7, "b")], 1e-5) == (3e-7, "b")


@pytest.mark.parametrize("errors", [
    [(1e-7, "a"), (NAN, "b"), (2e-7, "c")],  # a NaN in the middle: max() would keep 2e-7
    [(1e-7, "a"), (2e-7, "b"), (NAN, "c")],  # and at the end
    [(NAN, "a"), (1e-7, "b")],
    [(1e-7, "a"), (INF, "b")],
    [(1e-7, "a"), (1.0, "b")],
], ids=["nan-middle", "nan-end", "nan-first", "inf", "over"])
def test_a_nan_or_an_error_over_the_bound_fails_wherever_it_sits(errors):
    with pytest.raises(AssertionError):
        within(errors, 1e-5)


def test_max_alone_would_keep_a_finite_worst_beside_a_nan():
    """Why the check is one by one: the comparison the tests made before passed this."""
    assert max([(1e-7, "a"), (NAN, "b"), (2e-7, "c")]) == (2e-7, "c")
