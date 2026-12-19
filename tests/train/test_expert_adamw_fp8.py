"""ExpertAdamW's 8-bit moments (precision: fast): block codes that decode near their values, a
second moment never read smaller than it is, the same bits on every rerun, a saved state that
loads back, and a full-precision optimizer whose state is as before."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from poros.train import expert_adamw as ea  # noqa: E402


def _params(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return [("a", torch.nn.Parameter((torch.randn(3, 700, generator=g) * 0.02).bfloat16())),
            ("b", torch.nn.Parameter((torch.randn(1000, generator=g) * 0.02).bfloat16()))]


def _train(moments: str, steps: int = 6):
    named = _params()
    opt = ea.ExpertAdamW(named, lr=1e-2, weight_decay=0.01, seed=3, moments=moments)
    g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        for _, p in named:
            p.grad = (torch.randn(p.shape, generator=g) * torch.logspace(-6, 0, p.numel())
                      .view(p.shape)).bfloat16()
        opt.step()
    return named, opt


def test_codes_decode_near_and_never_below_v():
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(5000, generator=g) * torch.logspace(-8, 0, 5000)).bfloat16()
    v = (x.float() ** 2).bfloat16()
    n = ea.fp8_blocks(x.numel())
    codes = torch.empty(x.shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty(n)
    ea._fp8_encode(x, codes, scale, False)
    back = ea._fp8_decode(codes, scale, False).float()
    # within a block, a value at least 2**-6 of its block's largest is a normal e4m3 code: within
    # half its 3-bit mantissa's step, then bf16's rounding
    xs = torch.nn.functional.pad(x.float(), (0, n * ea.FP8_BLOCK - 5000)).view(n, -1)
    top = xs.abs().amax(dim=1, keepdim=True).expand_as(xs).reshape(-1)[:5000]
    normal = x.float().abs() >= top * 2 ** -6
    rel = (back - x.float()).abs() / x.float().abs().clamp_min(1e-30)
    assert bool(normal.any()) and float(rel[normal].max()) <= 2 ** -4 + 2 ** -8
    ea._fp8_encode(v, codes, scale, True)
    vb = ea._fp8_decode(codes, scale, True).float()
    assert bool((vb >= v.float() * (1 - 2 ** -8)).all())  # up to v's own bf16 rounding


def test_fp8_moments_rerun_same_bits_and_state_is_8_bit():
    a, opt_a = _train("fp8")
    b, _ = _train("fp8")
    for (_, p), (_, q) in zip(a, b):
        assert torch.equal(p, q)
    state = opt_a.state[a[0][1]]
    assert state["exp_avg"].dtype == torch.float8_e4m3fn
    assert state["exp_avg_sq"].dtype == torch.float8_e4m3fn
    assert state["exp_avg_scale"].shape == (ea.fp8_blocks(2100),)
    assert opt_a.fp8 and opt_a.param_groups[0]["moments"] == "fp8"


def test_fp8_moments_follow_bf16_ones_closely():
    full, _ = _train("bf16")
    fast, _ = _train("fp8")
    for (_, p), (_, q) in zip(full, fast):
        start = _params()[0 if p.dim() == 2 else 1][1].detach().float()
        moved = (p.detach().float() - start).norm()
        assert float((p.detach().float() - q.detach().float()).norm()) <= 0.1 * float(moved)


def test_fp8_state_loads_back_and_refuses_the_other_precision():
    from poros.core.errors import PorosConfigError

    named, opt = _train("fp8", steps=2)
    saved = opt.state_dict()
    again = ea.ExpertAdamW(named, lr=1e-2, weight_decay=0.01, seed=3, moments="fp8")
    again.load_state_dict(saved)
    for _, p in named:
        for k, t in opt.state[p].items():
            assert torch.equal(again.state[p][k], t), k
    full = ea.ExpertAdamW(named, lr=1e-2, weight_decay=0.01, seed=3)
    with pytest.raises(PorosConfigError, match="precision"):
        full.load_state_dict(saved)


def test_full_precision_groups_are_as_before():
    _, opt = _train("bf16", steps=1)
    assert "moments" not in opt.param_groups[0] and not opt.fp8
