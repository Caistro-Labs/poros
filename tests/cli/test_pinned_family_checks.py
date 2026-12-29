"""A pinned config's family checks, before the check this release adds, are a8d784071's.

tests/cli/family_checks_probe.py runs a pinned config of every family in the built-in registry
(default branch and pin the same snapshot, the family on the default branch with a qwen2 pinned,
and the reverse; each without and with --unvalidated; and an uncatalogued qwen2 past the bounded
resolver's label limit, pinned at the default branch's snapshot, also with --detach) and records
each family check's call and result in order. tests/data/family_checks_a8d784071.json is the
same probe run against a detached copy of a8d784071 (`PYTHONPATH=<that tree> python
tests/cli/family_checks_probe.py OUT.json`). Inkling 2 Mini reads as it did there (the
inkling_carried stand-in: target): the flip is this release's one intended difference, and the
check it adds (a validated carried family's own checks) is not reached.

Qwen4 (qwen4_moe, qwen4_moe_text) came after a8d784071: its rows are tests/data/
family_checks_qwen4.json, the same probe on this tree, where each reads as inkling2_loop does
(a validated carried family: the same calls in the same order, the family's name in its place).
Muse Glimmer (muse_glimmer) came after too: its rows are in the same file, each as gemma4_text's (a
validated dense family)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

REFERENCE = Path(__file__).parents[1] / "data" / "family_checks_a8d784071.json"
SINCE = Path(__file__).parents[1] / "data" / "family_checks_qwen4.json"  # families added after


def _words_masked(value):
    """``value`` with every message (a string with a space in it) as <words>: what a check
    called, in what order, with what, and what it answered, not how its message is worded."""
    if isinstance(value, str):
        return "<words>" if " " in value else value
    if isinstance(value, list):
        return [_words_masked(v) for v in value]
    if isinstance(value, dict):
        return {k: _words_masked(v) for k, v in value.items()}
    return value


@pytest.mark.cuda_host(reason="a CUDA host's config run: the probe simulates its RTX 4090")
@pytest.mark.usefixtures("inkling_carried")
def test_every_pinned_family_check_reads_and_answers_as_on_a8d784071():
    from tests.cli import family_checks_probe

    got = _words_masked(family_checks_probe.scrubbed())
    want = _words_masked(json.loads(REFERENCE.read_text()))
    since = _words_masked(json.loads(SINCE.read_text()))
    assert not set(since) & set(want) and sorted(got) == sorted([*want, *since])
    assert {k: got[k] for k in since} == since
    differ = {k: {"a8d784071": want[k], "here": got[k]} for k in want if got[k] != want[k]}
    assert not differ, json.dumps(differ, indent=1)[:4000]
