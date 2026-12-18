"""A run whose environment configures torch's allocator without expandable segments keeps that
setting and says so (RunCompute.allocator_note): in compute_reason, never silently."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")


def _compute(expandable: bool):
    from poros.core.config import PorosConfig
    from poros.train.compute import RunCompute

    config = PorosConfig(model_name_or_path="x", dataset="synthetic")
    config.cuda_expandable_segments = expandable
    return RunCompute(types.SimpleNamespace(config=config, device=torch.device("cuda")))


@pytest.mark.parametrize("value", ["max_split_size_mb:512", "expandable_segments:False"])
def test_an_allocator_setting_without_expandable_segments_is_kept_and_said(monkeypatch, value):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", value)
    rc = _compute(False)
    rc.allocator_note()
    said = rc._t.config.compute_reason
    assert said and f"PYTORCH_ALLOC_CONF={value}" in said and "kept" in said
    rc.allocator_note()  # said once
    assert rc._t.config.compute_reason.count("PYTORCH_ALLOC_CONF") == 1


def test_nothing_is_said_where_the_segments_are_on_or_the_environment_is_silent(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    rc = _compute(True)
    rc.allocator_note()
    assert rc._t.config.compute_reason is None
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    monkeypatch.setattr("poros.sss.pinning._wsl", lambda: False)
    rc = _compute(False)  # off for another reason (a process holding CUDA memory): not the env's
    rc.allocator_note()
    assert rc._t.config.compute_reason is None
