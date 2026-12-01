"""A looped decoder Poros has not validated (Inkling 2 Mini as the carried stand-in,
tests/conftest.py) and the Mac's route: the Mac's path runs its visits
(``poros.metal.VISIT_FAMILIES``), so only on its user's assertion of the unvalidated family
(``--unvalidated``, ``POROS_USER_ASSERTED_ARCHS``, ``asserted``) does the trainer's route pass it
to the Mac's MoE setup; without one it meets the not-validated refusal, in every
blockwise_arch_check mode. ``poros.metal.settle`` (every entry path's gate, before the route) no
longer refuses it. A looped decoder whose visits the Mac's path does not run (here: the same
family with ``VISIT_FAMILIES`` emptied) is still refused by both, asserted or not, in the words
it was."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from poros.core.arch_registry import asserted, asserted_inside
from poros.core.errors import PorosArchNotValidatedError
from poros.preflight.arch import LoopedOnAMacError, mac_looped

RELEASED = json.loads((Path(__file__).parent / "real_configs" / "inkling_2_mini.json").read_text())


def words():
    """The words of the refusal, true to the registry's status as the test reads it."""
    return re.escape(mac_looped(RELEASED))


# the registry read as on a Mac (tests/conftest.py), Inkling as a carried family Poros has not
# validated (inkling_carried): the route these tests hold is that of an unvalidated looped family
pytestmark = pytest.mark.usefixtures("registry_on_a_mac", "inkling_carried")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(RELEASED))
    return str(tmp_path)


class _Trainer:
    _metal = True
    config = SimpleNamespace(model_revision=None, moe_expert_format=None,
                             blockwise_arch_check="error", store="ram")
    compute = SimpleNamespace(preflight=lambda *args: None)


@pytest.fixture
def not_run(monkeypatch):
    """A looped decoder whose visits the Mac's path does not run: the same family, its entry
    taken out of ``poros.metal.VISIT_FAMILIES``."""
    import poros.metal

    monkeypatch.setattr(poros.metal, "VISIT_FAMILIES", frozenset())


def _route(folder, mode="error"):
    from poros.preflight.start import Startup, route

    trainer = _Trainer()
    trainer.config = SimpleNamespace(**{**vars(_Trainer.config), "blockwise_arch_check": mode})
    return route(trainer, folder, Startup())


@pytest.mark.parametrize("mode", ["error", "warn", "off"])
def test_without_its_user_s_assertion_the_route_refuses_it_as_not_validated(folder, mode):
    with pytest.raises(PorosArchNotValidatedError):
        _route(folder, mode)


def test_a_looped_decoder_the_mac_does_not_run_is_refused_as_before(folder, not_run):
    with pytest.raises(LoopedOnAMacError, match=words()):
        _route(folder)
    with asserted("inkling2_loop"), pytest.raises(LoopedOnAMacError, match=words()):
        _route(folder)


def test_on_its_user_s_assertion_the_route_takes_it_to_the_mac_s_setup(folder, monkeypatch):
    with asserted("inkling2_loop"):
        assert _route(folder) == "metal_moe"
    with asserted_inside("inkling2_loop"):  # --unvalidated, for one command
        assert _route(folder) == "metal_moe"
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", "inkling2_loop")
    assert _route(folder) == "metal_moe"


def test_another_family_s_assertion_is_not_this_one_s(folder):
    with asserted("qwen3_moe"), pytest.raises(PorosArchNotValidatedError):
        _route(folder)


def test_the_mac_s_own_gate_passes_the_family_it_runs_and_refuses_one_it_does_not(
        folder, monkeypatch):
    """``poros.metal.settle``'s looped gate: the family whose visits the path runs passes it on
    its user's assertion, and without one meets the not-validated refusal there, before its row
    is looked up (in every blockwise_arch_check mode: the gate reads none); with the family's
    entry out of ``VISIT_FAMILIES``, it is refused asserted or not, as before."""
    import poros.metal
    from poros import metal

    config = SimpleNamespace(model_name_or_path=folder, model_revision=None)
    assert metal.runs_visits(RELEASED) and not metal.refuses_looped(RELEASED)
    assert not metal.runs_visits({"model_type": "qwen3_moe"})
    for scope in (asserted("inkling2_loop"), asserted_inside("inkling2_loop")):
        with scope:
            metal._refuse_a_looped_decoder(config)
    with pytest.raises(PorosArchNotValidatedError):
        metal._refuse_a_looped_decoder(config)
    with asserted("qwen3_moe"), pytest.raises(PorosArchNotValidatedError):
        metal.settle(config)  # before any row: settle's first gate
    monkeypatch.setattr(poros.metal, "VISIT_FAMILIES", frozenset())
    assert metal.refuses_looped(RELEASED)
    for scope in (asserted("inkling2_loop"), asserted_inside("inkling2_loop")):
        with scope, pytest.raises(LoopedOnAMacError, match=words()):
            metal.settle(config)

