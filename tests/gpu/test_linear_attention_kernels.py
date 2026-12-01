"""GPU tests for Stage 1 (exact) and Stage 2 (fused fp32 kernels) gated linear attention."""

from __future__ import annotations

import gc

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU accelerator required", allow_module_level=True)
pytest.importorskip("triton")

import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from poros.core import linear_attention as la  # noqa: E402

DEV = torch.device("cuda")


@pytest.fixture(autouse=True)
def _every_kernel_call_runs_the_kernel():
    """A kernel call that ran the reference instead would let a stage 2 check pass on the
    reference's numbers: every test here ends with none, but the one unsupported chunk size the
    fallback test asks for on purpose."""
    la.reset_kernel_fallbacks()
    yield
    fell = la.kernel_fallbacks()
    la.reset_kernel_fallbacks()
    unexpected = {why: n for why, n in fell.items() if "unsupported chunk_size" not in why}
    assert not unexpected, unexpected


def _get_reference_fn():
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            torch_chunk_gated_delta_rule,
        )

        return torch_chunk_gated_delta_rule
    except Exception:
        return la.reference_chunk_gated_delta_rule


REF_FN = _get_reference_fn()


def _make_inputs(
    B: int,
    T: int,
    H: int,
    Dk: int,
    Dv: int,
    *,
    with_init: bool = False,
    use_l2norm: bool = True,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((B, T, H, Dk), generator=gen, device=DEV, dtype=torch.float32)
    k = torch.randn((B, T, H, Dk), generator=gen, device=DEV, dtype=torch.float32)
    if not use_l2norm:
        # Keep ||k|| < 1 so I - beta * k k^T stays contractive without internal normalization.
        k = k / (k.norm(dim=-1, keepdim=True) + 0.5)
        q = q / (q.norm(dim=-1, keepdim=True) + 0.5)
    q = q.to(dtype)
    k = k.to(dtype)
    v = torch.randn((B, T, H, Dv), generator=gen, device=DEV, dtype=dtype)
    # Keep log decay in fp32 to match the linear-attention layer.
    g = -torch.rand((B, T, H), generator=gen, device=DEV, dtype=torch.float32) * 0.1
    beta = torch.rand((B, T, H), generator=gen, device=DEV, dtype=dtype)
    init = (
        torch.randn((B, H, Dk, Dv), generator=gen, device=DEV, dtype=torch.float32) * 0.2
        if with_init
        else None
    )
    return q, k, v, g, beta, init


def _run_fwd_bwd(
    fn,
    inputs,
    r_out: torch.Tensor,
    r_state: torch.Tensor | None,
    *,
    output_final_state: bool = True,
    use_l2norm: bool = True,
    requires_mask: tuple[bool, ...] = (True, True, True, True, True, True),
    extra_kwargs: dict | None = None,
):
    extra_kwargs = extra_kwargs or {}
    ts = [
        (t.clone().detach().requires_grad_(req) if t is not None else None)
        for t, req in zip(inputs, requires_mask)
    ]
    out, fin = fn(
        ts[0],
        ts[1],
        ts[2],
        ts[3],
        ts[4],
        initial_state=ts[5],
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_l2norm,
        **extra_kwargs,
    )
    loss = (out.float() * r_out.float()).sum()
    if output_final_state and r_state is not None:
        assert fin is not None
        loss = loss + (fin.float() * r_state.float()).sum()
    loss.backward()
    grads = [
        t.grad.detach() if (t is not None and t.grad is not None) else None for t in ts
    ]
    return out.detach(), (fin.detach() if fin is not None else None), grads


def _run_plain_windowed_ref(
    inputs,
    r_out: torch.Tensor,
    r_state: torch.Tensor | None,
    *,
    window_size: int,
    chunk_size: int = 64,
    use_l2norm: bool = True,
):
    ts = [t.clone().detach().requires_grad_(True) if t is not None else None for t in inputs]
    T = ts[0].shape[1]
    state = ts[5]
    outs = []
    for s, e in la._window_bounds(T, window_size, chunk_size):
        o, state = REF_FN(
            ts[0][:, s:e],
            ts[1][:, s:e],
            ts[2][:, s:e],
            ts[3][:, s:e],
            ts[4][:, s:e],
            chunk_size=chunk_size,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=use_l2norm,
        )
        outs.append(o)
    out = torch.cat(outs, dim=1)
    loss = (out.float() * r_out.float()).sum()
    if r_state is not None:
        assert state is not None
        loss = loss + (state.float() * r_state.float()).sum()
    loss.backward()
    return (
        out.detach(),
        state.detach() if state is not None else None,
        [t.grad.detach() if (t is not None and t.grad is not None) else None for t in ts],
    )


def _assert_close(
    name: str, got: torch.Tensor, want: torch.Tensor, atol: float, rtol: float
):
    assert torch.isfinite(got).all(), f"{name} has non-finite values"
    diff = (got.float() - want.float()).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_ref = float(want.float().abs().max().item()) if want.numel() else 0.0
    limit = atol + rtol * max_ref
    assert max_abs <= limit, (
        f"{name} max abs diff {max_abs:.3e} > limit {limit:.3e} "
        f"(max ref {max_ref:.3e}, atol={atol}, rtol={rtol})"
    )


# ---------------------------------------------------------------------------
# Stage 1 on GPU: bitwise at production head width, exact per-window at reduced width
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "B,T,W,with_init",
    [
        (1, 256, 128, False),
        (1, 256, 128, True),
        (1, 333, 128, True),  # non-multiple of 64 and W
        (1, 512, 256, True),
        (3, 256, 128, True),  # batched at full head width
    ],
)
def test_stage1_gpu_bitwise_equal_full_head_width(B, T, W, with_init):
    H, D = 48, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=with_init, seed=9 + B * 30 + T)
    gen = torch.Generator(device=DEV).manual_seed(10 + T)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    win_out, win_fin, win_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )
    assert torch.equal(win_out, ref_out)
    assert win_fin is not None and ref_fin is not None and torch.equal(win_fin, ref_fin)
    for idx, (gw, gr) in enumerate(zip(win_grads, ref_grads)):
        if gr is None:
            assert gw is None, f"grad {idx} should be None"
        else:
            assert gw is not None and torch.equal(gw, gr), f"grad {idx} mismatch"


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize(
    "T,W",
    [
        (45, 64),
        (256, 128),
        (275, 128),
        (333, 256),
    ],
)
@pytest.mark.parametrize("with_init", [False, True])
@pytest.mark.parametrize("use_l2norm", [True, False])
def test_stage1_gpu_reduced_width_exact_per_window_and_deterministic(
    B, T, W, with_init, use_l2norm
):
    # At small B*H, batched GPU GEMM/TRSM kernel dispatch can vary with chunk count N
    # (1-2 ulp against a single full-row call), while matching plain per-window reference
    # autograd bitwise and remaining run-twice bitwise equal.
    H, D = 4, 16
    inputs = _make_inputs(
        B, T, H, D, D, with_init=with_init, use_l2norm=use_l2norm, seed=B * 100 + T
    )
    gen = torch.Generator(device=DEV).manual_seed(2000 + T)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, r_state, use_l2norm=use_l2norm
    )
    plain_out, plain_fin, plain_grads = _run_plain_windowed_ref(
        inputs, r_out, r_state, window_size=W, use_l2norm=use_l2norm
    )
    win1_out, win1_fin, win1_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        use_l2norm=use_l2norm,
        extra_kwargs={"window_size": W},
    )
    win2_out, win2_fin, win2_grads = _run_fwd_bwd(
        la.windowed_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        use_l2norm=use_l2norm,
        extra_kwargs={"window_size": W},
    )

    assert torch.equal(win1_out, win2_out)
    assert torch.equal(win1_out, plain_out)
    assert win1_fin is not None and win2_fin is not None and plain_fin is not None
    assert torch.equal(win1_fin, win2_fin) and torch.equal(win1_fin, plain_fin)
    _assert_close("out", win1_out, ref_out, 1e-5, 1e-5)
    assert ref_fin is not None
    _assert_close("final_state", win1_fin, ref_fin, 1e-5, 1e-5)

    for idx, (g1, g2, gp, gr) in enumerate(
        zip(win1_grads, win2_grads, plain_grads, ref_grads)
    ):
        if gr is None:
            assert g1 is None and g2 is None and gp is None
        else:
            assert g1 is not None and g2 is not None and gp is not None
            assert torch.equal(g1, g2), f"grad {idx} not deterministic"
            assert torch.equal(g1, gp), f"grad {idx} differed from plain per-window ref"
            _assert_close(f"grad_{idx}", g1, gr, 2e-5, 1e-5)


# ---------------------------------------------------------------------------
# Stage 2 on GPU: isolated probe, accuracy, determinism, edge cases
# ---------------------------------------------------------------------------


def test_stage2_probe_passes_and_caches():
    la.clear_probe_cache()
    res = la.probe(DEV)
    assert res["ok"] is True, res.get("why")
    assert res["mode"] == "kernel"
    cached = la.probe(DEV)
    assert cached["ok"] is True and cached["mode"] == "kernel"


@pytest.mark.parametrize("B", [1, 3])
@pytest.mark.parametrize(
    "T,W",
    [
        (45, 64),
        (128, 64),
        (137, 64),
        (192, 128),
        (256, 128),
        (275, 128),
    ],
)
@pytest.mark.parametrize("with_init", [False, True])
@pytest.mark.parametrize("use_l2norm", [True, False])
def test_stage2_fp32_accuracy_reduced_width(B, T, W, with_init, use_l2norm):
    H, D = 4, 16
    inputs = _make_inputs(
        B, T, H, D, D, with_init=with_init, use_l2norm=use_l2norm, seed=300 + B * 50 + T
    )
    gen = torch.Generator(device=DEV).manual_seed(400 + T)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, r_state, use_l2norm=use_l2norm
    )
    got_out, got_fin, got_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        use_l2norm=use_l2norm,
        extra_kwargs={"window_size": W},
    )

    _assert_close("out", got_out, ref_out, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    assert got_fin is not None and ref_fin is not None
    _assert_close("final_state", got_fin, ref_fin, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    for name, g_got, g_ref in zip(
        ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got_grads, ref_grads
    ):
        if g_ref is None:
            assert g_got is None
        else:
            assert g_got is not None
            _assert_close(name, g_got, g_ref, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)


@pytest.mark.parametrize(
    "Dk,Dv",
    [
        (32, 32),   # 1 K-tile (BK=32)
        (48, 64),   # 2 K-tiles, non-power-of-two, rectangular
        (64, 64),   # 2 K-tiles
        (96, 96),   # 3 K-tiles, non-power-of-two
        (128, 64),  # 4 K-tiles, rectangular V
    ],
)
@pytest.mark.parametrize("use_l2norm", [True, False])
def test_stage2_fp32_accuracy_tile_counts_and_rectangular(Dk, Dv, use_l2norm):
    B, T, H, W = 2, 137, 4, 64
    inputs = _make_inputs(
        B, T, H, Dk, Dv, with_init=True, use_l2norm=use_l2norm, seed=Dk * 10 + Dv
    )
    gen = torch.Generator(device=DEV).manual_seed(500 + Dk)
    r_out = torch.randn((B, T, H, Dv), generator=gen, device=DEV)
    r_state = torch.randn((B, H, Dk, Dv), generator=gen, device=DEV)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(
        REF_FN, inputs, r_out, r_state, use_l2norm=use_l2norm
    )
    got_out, got_fin, got_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        use_l2norm=use_l2norm,
        extra_kwargs={"window_size": W},
    )
    _assert_close("out", got_out, ref_out, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    assert got_fin is not None and ref_fin is not None
    _assert_close("final_state", got_fin, ref_fin, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    for name, g_got, g_ref in zip(
        ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got_grads, ref_grads
    ):
        assert g_got is not None and g_ref is not None
        _assert_close(name, g_got, g_ref, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)


def test_stage2_full_head_width_accuracy_and_determinism():
    B, T, H, D, W = 1, 256, 48, 128, 128
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=71)
    gen = torch.Generator(device=DEV).manual_seed(72)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    got1_out, got1_fin, got1_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )
    got2_out, got2_fin, got2_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )

    # Strict bitwise determinism across runs.
    assert torch.equal(got1_out, got2_out)
    assert got1_fin is not None and got2_fin is not None and torch.equal(got1_fin, got2_fin)
    for name, g1, g2 in zip(
        ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got1_grads, got2_grads
    ):
        assert g1 is not None and g2 is not None and torch.equal(g1, g2), (
            f"{name} differed between identical runs"
        )

    # Accuracy against reference.
    _assert_close("out", got1_out, ref_out, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    assert ref_fin is not None
    _assert_close("final_state", got1_fin, ref_fin, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
    for name, g_got, g_ref in zip(
        ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got1_grads, ref_grads
    ):
        assert g_got is not None and g_ref is not None
        _assert_close(name, g_got, g_ref, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)


def test_stage2_mixed_bf16_accuracy_and_determinism():
    B, T, H, D, W = 2, 137, 8, 128, 64
    inputs = _make_inputs(B, T, H, D, D, with_init=True, dtype=torch.bfloat16, seed=81)
    gen = torch.Generator(device=DEV).manual_seed(82)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV, dtype=torch.bfloat16)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV, dtype=torch.float32)

    ref_out, ref_fin, ref_grads = _run_fwd_bwd(REF_FN, inputs, r_out, r_state)
    got1_out, got1_fin, got1_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )
    got2_out, got2_fin, got2_grads = _run_fwd_bwd(
        la.kernel_chunk_gated_delta_rule,
        inputs,
        r_out,
        r_state,
        extra_kwargs={"window_size": W},
    )

    assert got1_out.dtype == torch.bfloat16
    assert torch.equal(got1_out, got2_out)
    assert got1_fin is not None and got2_fin is not None and torch.equal(got1_fin, got2_fin)
    for g1, g2 in zip(got1_grads, got2_grads):
        assert g1 is not None and g2 is not None and torch.equal(g1, g2)

    _assert_close("out", got1_out, ref_out, la.MIXED_ATOL_BF16, la.MIXED_RTOL_BF16)
    assert ref_fin is not None
    _assert_close("final_state", got1_fin, ref_fin, la.MIXED_ATOL_BF16, la.MIXED_RTOL_BF16)
    for name, g_got, g_ref in zip(
        ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got1_grads, ref_grads
    ):
        assert g_got is not None and g_ref is not None
        _assert_close(name, g_got, g_ref, la.MIXED_ATOL_BF16, la.MIXED_RTOL_BF16)


def test_stage2_partial_requires_grad_and_no_grad_and_fallback():
    B, T, H, D, W = 2, 137, 4, 128, 64
    inputs = _make_inputs(B, T, H, D, D, with_init=True, seed=91)
    gen = torch.Generator(device=DEV).manual_seed(92)
    r_out = torch.randn((B, T, H, D), generator=gen, device=DEV)
    r_state = torch.randn((B, H, D, D), generator=gen, device=DEV)

    # Partial requires_grad including query-only.
    for mask in (
        (True, False, False, False, False, False),
        (True, False, True, False, True, False),
    ):
        ref_out, _, ref_grads = _run_fwd_bwd(
            REF_FN, inputs, r_out, r_state, requires_mask=mask
        )
        got_out, _, got_grads = _run_fwd_bwd(
            la.kernel_chunk_gated_delta_rule,
            inputs,
            r_out,
            r_state,
            requires_mask=mask,
            extra_kwargs={"window_size": W},
        )
        _assert_close("out", got_out, ref_out, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)
        for name, g_got, g_ref in zip(
            ("dq", "dk", "dv", "dg", "dbeta", "dinit"), got_grads, ref_grads
        ):
            if g_ref is None:
                assert g_got is None
            else:
                assert g_got is not None
                _assert_close(name, g_got, g_ref, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)

    # Final-state-only backward (grad_out is None): query.grad must remain None.
    ts_ref = [t.clone().detach().requires_grad_(True) for t in inputs]
    _, fin_ref = REF_FN(
        *ts_ref[:5],
        initial_state=ts_ref[5],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert fin_ref is not None
    (fin_ref * r_state).sum().backward()

    ts_got = [t.clone().detach().requires_grad_(True) for t in inputs]
    _, fin_got = la.kernel_chunk_gated_delta_rule(
        *ts_got[:5],
        initial_state=ts_got[5],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        window_size=W,
    )
    assert fin_got is not None
    (fin_got * r_state).sum().backward()
    assert ts_ref[0].grad is None and ts_got[0].grad is None
    for name, a, b in zip(("dk", "dv", "dg", "dbeta", "dinit"), ts_got[1:], ts_ref[1:]):
        assert a.grad is not None and b.grad is not None
        _assert_close(name, a.grad, b.grad, la.BWD_ATOL_FP32, la.BWD_RTOL_FP32)

    # Under no_grad, nothing is kept.
    packed: list[torch.Tensor] = []
    with torch.no_grad(), torch.autograd.graph.saved_tensors_hooks(
        lambda t: packed.append(t) or t, lambda t: t
    ):
        out_ng, fin_ng = la.kernel_chunk_gated_delta_rule(
            *inputs[:5],
            initial_state=inputs[5],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            window_size=W,
        )
    assert len(packed) == 0
    assert out_ng.grad_fn is None and fin_ng is not None and fin_ng.grad_fn is None
    _assert_close("no_grad_out", out_ng, ref_out, la.FWD_ATOL_FP32, la.FWD_RTOL_FP32)

    # Unsupported chunk_size falls back to Stage 1 cleanly.
    fb_out, _ = la.kernel_chunk_gated_delta_rule(
        *inputs[:5],
        chunk_size=32,
        window_size=64,
        use_qk_l2norm_in_kernel=True,
    )
    ref32_out, _ = REF_FN(*inputs[:5], chunk_size=32, use_qk_l2norm_in_kernel=True)
    _assert_close("fallback_chunk32", fb_out, ref32_out, 1e-5, 1e-5)


# ---------------------------------------------------------------------------
# GPU memory test: reference vs Stage 1 vs Stage 2
# ---------------------------------------------------------------------------


def _measure_memory_per_token(
    fn, B: int, T: int, H: int, D: int, **kwargs
) -> tuple[float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(DEV)

    inputs = _make_inputs(B, T, H, D, D, with_init=False, seed=101)
    ts = [t.detach().requires_grad_(True) for t in inputs[:5]]
    grad_out = torch.randn((B, T, H, D), device=DEV, dtype=torch.float32)

    torch.cuda.synchronize(DEV)
    base_bytes = torch.cuda.memory_allocated(DEV)
    torch.cuda.reset_peak_memory_stats(DEV)

    out, _ = fn(*ts, use_qk_l2norm_in_kernel=True, **kwargs)
    torch.cuda.synchronize(DEV)
    retained_after_fwd = torch.cuda.memory_allocated(DEV) - base_bytes

    out.backward(grad_out)
    torch.cuda.synchronize(DEV)
    peak_delta = torch.cuda.max_memory_allocated(DEV) - base_bytes

    del out, ts, inputs, grad_out
    gc.collect()
    torch.cuda.empty_cache()
    return retained_after_fwd / T, peak_delta / T


def test_gpu_memory_per_token_reference_vs_stage1_vs_stage2():
    # T=1024 at H=48, D=128 fits comfortably on an 8 GB card while exposing the memory gap.
    B, T, H, D, W = 1, 1024, 48, 128, 256

    # Warm up Stage 2 compilation before measuring allocations.
    la.probe(DEV)

    ref_ret, ref_peak = _measure_memory_per_token(REF_FN, B, T, H, D)
    s1_ret, s1_peak = _measure_memory_per_token(
        la.windowed_chunk_gated_delta_rule, B, T, H, D, window_size=W
    )
    s2_ret, s2_peak = _measure_memory_per_token(
        la.kernel_chunk_gated_delta_rule, B, T, H, D, window_size=W
    )

    # Retained forward activation memory per token must drop sharply under windowing.
    assert s1_ret * 4 < ref_ret, f"Stage 1 retained {s1_ret:.0f} B/tok vs ref {ref_ret:.0f} B/tok"
    assert s2_ret * 4 < ref_ret, f"Stage 2 retained {s2_ret:.0f} B/tok vs ref {ref_ret:.0f} B/tok"
    # Peak allocated bytes per token across forward+backward must also drop below reference.
    assert s1_peak < ref_peak, f"Stage 1 peak {s1_peak:.0f} B/tok >= ref {ref_peak:.0f} B/tok"
    assert s2_peak < ref_peak, f"Stage 2 peak {s2_peak:.0f} B/tok >= ref {ref_peak:.0f} B/tok"


# ---------------------------------------------------------------------------
# GPU install / uninstall (rule-level and module-level)
# ---------------------------------------------------------------------------


class _GatedRMSNormGPU(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms * self.weight.float() * F.silu(z.float())).to(x.dtype)


class _ToyModuleGPU(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = 64
        self.num_k_heads = 2
        self.num_v_heads = 4
        self.head_k_dim = 16
        self.head_v_dim = 16
        self.key_dim = 32
        self.value_dim = 64
        self.conv_kernel_size = 4
        self.activation = "silu"
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads) * 0.5)
        self.A_log = nn.Parameter(torch.linspace(-1.0, 0.5, self.num_v_heads))
        self.norm = _GatedRMSNormGPU(self.head_v_dim)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if attention_mask is not None:
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(
                hidden_states.dtype
            )
        B, T, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        mixed_qkv = F.conv1d(
            mixed_qkv.to(self.conv1d.weight.dtype),
            weight=self.conv1d.weight,
            bias=self.conv1d.bias,
            padding=self.conv_kernel_size - 1,
            groups=self.conv_dim,
        )[:, :, :T]
        mixed_qkv = F.silu(mixed_qkv).to(hidden_states.dtype).transpose(1, 2)
        q, k, v = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        q = q.reshape(B, T, -1, self.head_k_dim).repeat_interleave(2, dim=2)
        k = k.reshape(B, T, -1, self.head_k_dim).repeat_interleave(2, dim=2)
        v = v.reshape(B, T, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core, _ = REF_FN(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core.reshape(B, T, -1))


@pytest.mark.parametrize("level", ["rule", "module"])
def test_gpu_install_kernel_and_uninstall(level):
    torch.manual_seed(111)
    model = nn.Sequential(_ToyModuleGPU()).to(DEV)
    h0 = torch.randn((2, 137, 64), device=DEV)
    r_out = torch.randn((2, 137, 64), device=DEV)

    h_ref = h0.clone().requires_grad_(True)
    out_ref = model(h_ref)
    (out_ref * r_out).sum().backward()
    ref_h_grad = h_ref.grad.detach().clone()
    ref_p_grads = [p.grad.detach().clone() for p in model.parameters()]

    rec = la.install(model, "kernel", level=level, window_size=64)
    assert rec["mode"] == "kernel", rec["why"]

    def _run_installed():
        model.zero_grad(set_to_none=True)
        h_in = h0.clone().requires_grad_(True)
        out = model(h_in)
        (out * r_out).sum().backward()
        return (
            out.detach(),
            h_in.grad.detach().clone(),
            [p.grad.detach().clone() for p in model.parameters()],
        )

    out1, hg1, pg1 = _run_installed()
    out2, hg2, pg2 = _run_installed()

    assert torch.equal(out1, out2)
    assert torch.equal(hg1, hg2)
    for g1, g2 in zip(pg1, pg2):
        assert torch.equal(g1, g2)

    _assert_close("module_out", out1, out_ref.detach(), 5e-4, 2e-3)
    _assert_close("module_h_grad", hg1, ref_h_grad, 1e-3, 3e-3)
    for idx, (g_got, g_ref) in enumerate(zip(pg1, ref_p_grads)):
        _assert_close(f"param_{idx}", g_got, g_ref, 2e-3, 5e-3)

    assert la.uninstall(model) is True
    assert la.uninstall(model) is False
