"""precision: full (the default) or fast, on a dense model's linear-attention kernel and attn32
(RunCompute.install_precision): the kernels' switches, and what ran_compute records."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")


def test_the_setting_is_full_by_default_and_takes_only_full_or_fast():
    from pydantic import ValidationError

    from poros.core.config import PorosConfig

    assert PorosConfig().precision == "full"
    assert PorosConfig(precision="fast").precision == "fast"
    with pytest.raises(ValidationError):
        PorosConfig(precision="half")


def _compute(precision, ran, device="cuda"):
    from poros.train.compute import RunCompute

    cfg = types.SimpleNamespace(precision=precision, ran_compute=None, compute_reason=None)
    c = RunCompute(types.SimpleNamespace(device=torch.device(device), config=cfg))
    c.ran.update(ran)
    return c, cfg


@pytest.mark.parametrize("precision", ["full", "fast"])
def test_the_kernels_that_run_take_it_and_the_record_says_so(precision):
    pytest.importorskip("triton")
    from poros.core import linear_attention
    from poros.core.fused import attn32

    c, cfg = _compute(precision, {"linear_attention": "kernel", "attention_unmasked": "attn32"})
    try:
        c.install_precision()
        assert linear_attention._ONE[0] is (precision == "fast")
        assert attn32.PRODUCTS[0] == (1 if precision == "fast" else 3)
        assert cfg.ran_compute["precision"] == precision
        assert ("linear attention" in cfg.ran_compute.get("precision_reason", "")) is (
            precision == "fast")
    finally:
        linear_attention.set_precision("full")
        attn32.set_precision("full")
    assert linear_attention._ONE[0] is False and attn32.PRODUCTS[0] == 3


def test_fast_with_no_kernel_that_takes_it_records_full_and_why():
    c, cfg = _compute("fast", {"linear_attention": "reference"}, device="cpu")
    c.install_precision()
    assert cfg.ran_compute["precision"] == "full"
    assert "no kernel" in cfg.ran_compute["precision_reason"]


def test_the_probe_checks_the_full_precision_kernels_whatever_the_run_takes(monkeypatch):
    from poros.core import linear_attention

    seen = []
    monkeypatch.setattr(linear_attention, "_probe_checks",
                        lambda dev, chunk: seen.append(linear_attention._ONE[0]) or {})
    linear_attention.set_precision("fast")
    try:
        linear_attention._probe_in_process(torch.device("cpu"), 64)
        assert seen == [False] and linear_attention._ONE[0] is True
    finally:
        linear_attention.set_precision("full")


def test_a_resume_keeps_the_checkpoints_precision_whatever_the_setting(caplog):
    """As linear attention keeps its mode: a fast run's resume (or eval) runs fast, the setting
    left at full or set to full (said); none recorded (a 1.0.4 checkpoint) runs full; a bare
    checkpoint (no config) keeps this run's own. Planned before the load, installed at it."""
    from poros.core.config import PorosConfig
    from poros.preflight.resume import resumed_compute

    fast = {"ran_compute": {"precision": "fast"}}
    for given in ({}, {"precision": "full"}):
        cfg = PorosConfig(**given)
        resumed_compute(cfg, fast)
        assert cfg.precision == "fast"
    assert "keeps fast" in caplog.text
    cfg = PorosConfig(precision="fast")
    resumed_compute(cfg, {"ran_compute": {}})
    assert cfg.precision == "full"
    cfg = PorosConfig(precision="fast")
    resumed_compute(cfg, None)
    assert cfg.precision == "fast"
    c, cfg = _compute("full", {"linear_attention": "reference"}, device="cpu")
    c.keep_checkpoint_precision(fast)
    assert cfg.precision == "fast" and "precision" in cfg.ran_compute
    c.keep_checkpoint_precision(None)
    assert cfg.precision == "fast"


def test_a_moe_resume_keeps_the_expert_optimizers_fast_record():
    """A MoE model's fast is its expert optimizer's 8-bit moments, recorded at the optimizer's
    build: the checkpoint load's re-install, which finds no dense kernel, leaves that record."""
    c, cfg = _compute("fast", {}, device="cpu")
    c._t.optimizer = types.SimpleNamespace(fp8=True)
    c.note(precision="fast")
    c.keep_checkpoint_precision({"ran_compute": {"precision": "fast"}})
    assert cfg.precision == "fast"
    assert cfg.ran_compute["precision"] == "fast" and "precision_reason" not in cfg.ran_compute


def test_a_full_resume_of_a_switched_run_drops_the_stale_reason():
    """A run that recorded why it fell back to full, then switched by a resume's or an eval's
    checkpoint to full: the record keeps no reason from before."""
    c, cfg = _compute("fast", {"linear_attention": "reference"}, device="cpu")
    c.install_precision()
    assert "no kernel" in cfg.ran_compute["precision_reason"]
    c.keep_checkpoint_precision({"ran_compute": {"precision": "full"}})
    assert cfg.ran_compute["precision"] == "full" and "precision_reason" not in cfg.ran_compute
