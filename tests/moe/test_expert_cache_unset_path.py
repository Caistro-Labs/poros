"""A MoE run whose path was left unset grows its expert cache into what update 1 leaves, as path
fast does; path: efficient set by name keeps one layer, its lowest-VRAM promise. The plan shows
the grown cache in its figures, its fit the one-layer run's."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from poros.core.config import PorosConfig, expert_cache_grows_unset  # noqa: E402


def _config(path=None, cache=None) -> PorosConfig:
    cfg = PorosConfig(model_name_or_path="x", dataset="synthetic", path=path,
                      moe_expert_cache_gib=cache)
    cfg.apply_cuda_defaults(None)
    return cfg


def test_only_a_path_left_unset_grows_the_cache():
    assert _config().path == "efficient" and expert_cache_grows_unset(_config())
    assert not expert_cache_grows_unset(_config(path="efficient"))  # named: one layer
    assert not expert_cache_grows_unset(_config(cache=2.0))  # a cap: as set
    assert not expert_cache_grows_unset(_config(path="fast"))  # fast grows by its own rule


def test_the_cache_cap_follows_the_rule():
    from poros.train.compute import RunCompute

    def cap(cfg):
        return RunCompute(types.SimpleNamespace(config=cfg, device=torch.device("cuda"))
                          ).moe_cache_cap_bytes()

    assert cap(_config()) is None  # no cap: what fits this GPU
    assert cap(_config(path="efficient")) == 0  # one layer
    assert cap(_config(cache=2.0)) == 2 << 30


def test_the_plan_figures_hold_the_grown_cache_and_the_fit_stands():
    from poros.core.schemas import Figure, PlanGpu
    from poros.plan.make import _grown_unset

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=24.0, free_gib=23.5,
                  source="nvidia-smi")
    sizes = types.SimpleNamespace(experts_nf4=int(15.5 * 2**30), layers=40)
    alloc = Figure(value=12.0, unit="GiB", source="estimated", method="m", receipt="r")
    reserved = Figure(value=13.0, unit="GiB", source="estimated", method="m", receipt="r")
    a, r, note = _grown_unset(_config(), alloc, reserved, gpu, sizes)
    cache = 23.5 - 0.2 * 23.5 - 13.0  # free less the margin less the one-layer reserved peak
    assert a.value == pytest.approx(12.0 + cache, abs=0.1)
    assert r.value == pytest.approx(13.0 + cache, abs=0.1) and r.value <= 23.5 - 3.0
    assert "experts cached after update 1" in r.method and note and "path left unset" in note
    # a named path, or a peak the card leaves no room beside: as they were, no note
    assert _grown_unset(_config(path="efficient"), alloc, reserved, gpu, sizes) == (
        alloc, reserved, None)
    full = Figure(value=21.0, unit="GiB", source="estimated", method="m", receipt="r")
    assert _grown_unset(_config(), full, full, gpu, sizes)[2] is None
    # at most every expert beyond the layer the one-layer peak holds
    small = types.SimpleNamespace(experts_nf4=int(2 * 2**30), layers=4)
    assert _grown_unset(_config(), alloc, reserved, gpu, small)[1].value == pytest.approx(
        13.0 + 1.5, abs=0.1)
