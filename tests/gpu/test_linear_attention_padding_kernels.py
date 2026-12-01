"""The kernel on padded rows against transformers' own Gated DeltaNet module on the GPU: a single
unpadded row, a single left-padded row, a single right-padded row and a padded batch of 3, at
the module level the trainer installs (outputs within the forward tolerance, the input's and every
parameter's gradient within the backward tolerance), every call on the kernel (no fallback), and
two runs bit for bit."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
pytest.importorskip("triton")

from poros.core import linear_attention as la  # noqa: E402
from tests import linear_attention_padding_cases as cases  # noqa: E402
from tests.linear_attention_padding_cases import CASES, T_PARTIAL, T, both  # noqa: E402


def _close(name, got, want, atol, rtol):
    assert torch.isfinite(got).all(), name
    diff = (got - want).abs().max().item()
    bound = atol + rtol * want.abs().max().item()
    assert diff <= bound, f"{name}: max diff {diff:.3e} over {bound:.3e}"


@pytest.mark.parametrize("length", [T, T_PARTIAL])
@pytest.mark.parametrize("name,batch,left,right", CASES, ids=[c[0] for c in CASES])
def test_kernel_matches_transformers_module_within_tolerance(name, batch, left, right, length):
    if not la.probe(torch.device("cuda"))["ok"]:
        pytest.skip("the card's probe refuses the kernel")
    la.reset_kernel_fallbacks()
    try:
        (want, want_dh, want_dp), (got, got_dh, got_dp), mask = both(
            "kernel", "module", batch, left, right, device="cuda", length=length)
        assert cases.VERDICTS == ["kernel"]  # the routed model ran the kernel, not its fallback
        (_, _, _), (again, again_dh, again_dp), _ = both(
            "kernel", "module", batch, left, right, device="cuda", length=length)
        assert cases.VERDICTS == ["kernel"]
        assert la.kernel_fallbacks() == {}  # every call ran the kernel
    finally:
        la.reset_kernel_fallbacks()
    assert (mask is not None) == (sum(left) + sum(right) > 0)
    _close("out", got, want, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    _close("d_hidden", got_dh, want_dh, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)
    for n in want_dp:
        _close(n, got_dp[n], want_dp[n], la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)
    assert torch.equal(got, again) and torch.equal(got_dh, again_dh)
    assert all(torch.equal(got_dp[n], again_dp[n]) for n in got_dp)


def test_a_real_backward_launch_failure_is_translated_and_marked(monkeypatch):
    """On the card: the forward runs the kernel, the backward's launch fails; the error that
    reaches the caller is the kernel's own, marked, and no call ran the reference."""
    from poros.core.errors import PorosStackUnsupportedError

    if not la.probe(torch.device("cuda"))["ok"]:
        pytest.skip("the card's probe refuses the kernel")

    def fail(*a, **kw):
        raise RuntimeError("injected backward launch failure")

    monkeypatch.setattr(la, "_kernel_window_backward", fail)
    la.reset_kernel_fallbacks()
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, 128, 2, 16, generator=gen, device="cuda", requires_grad=True)
               for _ in range(3))
    g = (-torch.rand(1, 128, 2, generator=gen, device="cuda") * 0.1).requires_grad_()
    beta = torch.rand(1, 128, 2, generator=gen, device="cuda", requires_grad=True)
    out, _ = la.kernel_chunk_gated_delta_rule(q, k, v, g, beta, use_qk_l2norm_in_kernel=True,
                                              window_size=128)
    with pytest.raises(PorosStackUnsupportedError) as raised:
        out.sum().backward()
    assert raised.value.poros_kernel_failed is True
    assert "injected backward launch failure" in str(raised.value)
    assert la.kernel_fallbacks() == {}
