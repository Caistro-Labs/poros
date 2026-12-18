"""The 1.0.5 audit's arch and Mac-plan findings, one test each."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from poros.cli.verbs import arch  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from poros.metal import table  # noqa: E402
from poros.metal.plan import unified_plan  # noqa: E402
from tests.metal.test_arch import _folder, _raw, _say, home  # noqa: E402,F401


def test_a_cuda_moe_runs_layer_adapters_count_in_its_adapter(home, capsys):  # noqa: F811
    """M7: Qwen4-35B-A3B said 1.719 GiB, its experts' alone; its default adds 53.3M fp32."""
    code, out = _say(["arch", _folder(home, "qwen4_35b_a3b"), "--json"], home, capsys)
    assert code == 0 and out["memory"]["adapter_at_rank_16_gib"] == pytest.approx(1.917, abs=2e-3)


@pytest.mark.parametrize("name, mark, fmt", [("qwen4_35b_a3b", {"quant_method": "fp8"}, "F8_E4M3"),
                                             ("inkling_2_mini", None, "U8")])
def test_a_familys_own_release_is_usable(home, capsys, monkeypatch, name, mark, fmt):  # noqa: F811
    """M8: Qwen4's FP8 release and Inkling's said "look for a bf16 repo"; their codecs read them."""
    raw = {**_raw(name), **({"quantization_config": mark} if mark else {})}
    seen = arch._Seen(raw, {fmt: 10**12, "BF16": 10**6}, 1.0)
    monkeypatch.setattr(arch, "_from_hub", lambda model: seen)
    code, out = _say(["arch", "someone/its-release", "--json"], home, capsys)
    assert out["weights"] == {"format": fmt, "usable": True, "why": ""}


def test_an_instruct_plans_from_its_bases_mac_measurement():
    """P8: mac-first-run's model, measured as its base, planned fits null on the Mac it ran on."""
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-0.5B-Instruct", dataset="synthetic",
                      max_seq_length=256, lora_rank=16, lora_dropout=0.0, block_size=1,
                      gradient_accumulation_steps=1)
    plan = unified_plan(cfg, model_type="qwen2", gpu=table.plan_gpu(table.REFERENCE),
                        download=None, host_free_gib=None)
    assert plan.fits is True
    cfg.max_seq_length = 512  # nothing measured covers a longer row
    assert unified_plan(cfg, model_type="qwen2", gpu=table.plan_gpu(table.REFERENCE),
                        download=None, host_free_gib=None).fits is None
