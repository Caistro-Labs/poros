"""The visit witness's step check (poros.moe.inkling2.witness) with no model: an update in which
it saw no training forward at all is not a pass."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from poros.core.errors import PorosStepCheckError  # noqa: E402
from poros.moe.inkling2.witness import VisitWitness  # noqa: E402


def _witness(tmp_path):
    return VisitWitness(lambda: None, str(tmp_path), visits_per_forward=2, remats_per_forward=2)


def _forward_and_backward(w):
    """One training forward of two visits, each recomputed the same, and one remat each."""
    outs = (torch.ones(2),)
    for position, tag in enumerate([(0, 0), (1, 0)]):
        w.saw(types.SimpleNamespace(tag=tag, position=position, micro=None), outs, False)
    for tag in [(1, 0), (0, 0)]:
        w.saw(types.SimpleNamespace(tag=tag, position=0, micro=None), outs, True)
        w.saw_remat(tag, torch.ones(2), torch.ones(2))


def test_a_full_update_passes(tmp_path):
    w = _witness(tmp_path)
    _forward_and_backward(w)
    w.check(0, 1.0)


@pytest.mark.parametrize("how", ["no forward", "given up"])
def test_an_update_with_no_forward_seen_fails(tmp_path, how):
    w = _witness(tmp_path)
    if how == "given up":  # a failed pass's counts, given up before the step was checked
        _forward_and_backward(w)
        w.abandon()
    with pytest.raises(PorosStepCheckError) as err:
        w.check(0, 1.0)
    assert err.value.witness["first_check"] == "no forward"
    assert err.value.witness["compared"] == 0
