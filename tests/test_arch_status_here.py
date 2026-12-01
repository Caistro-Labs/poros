"""A registry status that holds on CUDA only (``ArchSpec.mac`` False).

``status_here`` reads such an entry as target where ``sys.platform`` is darwin and as itself
elsewhere; the registry's readers (``validated_arch_types``, ``carried_moe_types``,
``arch_status``) go through it, and ``validated_status`` is the registry's own status whatever the
machine (for words that say where a family trains). A first-party entry stands in here: no
registry entry sets ``mac`` False before a family is validated on CUDA alone."""

from __future__ import annotations

import dataclasses

import pytest

from poros.core import arch_registry as reg

STAND_IN = "inkling2_loop"  # a carried MoE family: entry "moe", status "target" until validated


@pytest.fixture
def cuda_only(monkeypatch):
    """The stand-in entry validated on CUDA alone, in both of the registry's tables."""
    spec = dataclasses.replace(reg._BUILTIN_ARCHITECTURES[STAND_IN], status="validated",
                               parity="0.00e+00", mac=False)
    monkeypatch.setitem(reg._BUILTIN_ARCHITECTURES, STAND_IN, spec)
    monkeypatch.setitem(reg._ARCHITECTURES, STAND_IN, spec)
    return spec


@pytest.mark.parametrize("platform, here", [("linux", "validated"), ("darwin", "target")])
def test_cuda_only_entry_reads_by_platform(cuda_only, monkeypatch, platform, here):
    monkeypatch.setattr(reg.sys, "platform", platform)
    assert reg.status_here(cuda_only) == here
    assert reg.arch_status(STAND_IN) == here
    assert (STAND_IN in reg.validated_arch_types("moe")) is (here == "validated")
    assert (STAND_IN in reg.carried_moe_types()) is (here == "target")
    assert STAND_IN not in reg.validated_arch_types("dense")
    # the registry's own status, for the words: the same on both
    assert reg.validated_status(STAND_IN) == "validated"


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_entries_that_hold_on_a_mac_read_the_same_everywhere(monkeypatch, platform):
    monkeypatch.setattr(reg.sys, "platform", platform)
    for spec in reg._BUILTIN_ARCHITECTURES.values():
        if spec.mac or spec.status != "validated":
            assert reg.status_here(spec) == spec.status, spec.model_type


def test_mac_defaults_true_and_validated_status_knows_first_party_only():
    assert reg.ArchSpec("x", "validated", "0.00e+00", "").mac is True
    assert reg.validated_status("qwen2") == "validated"
    assert reg.validated_status("no_such_family") is None
    assert reg.validated_status(None) is None
