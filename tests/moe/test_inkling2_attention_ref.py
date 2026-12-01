"""CPU reference tests for the tiled attention oracle against the dense eager math."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from poros.moe.inkling2.attention_kernels import (  # noqa: E402
    attend,
    eager_reference,
    probe,
    reset_probe_cache,
    torch_tiled_attend,
)

DEV = torch.device("cpu")


def _make_inputs(
    batch: int,
    heads: int,
    kv_heads: int,
    seq: int,
    dim: int,
    extent: int,
    dtype: torch.dtype,
    seed: int,
    *,
    transposed_views: bool = False,
    scale_inputs: float = 0.5,
):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((batch, heads, seq, dim), generator=g, dtype=dtype) * scale_inputs
    k = torch.randn((batch, kv_heads, seq, dim), generator=g, dtype=dtype) * scale_inputs
    v = torch.randn((batch, kv_heads, seq, dim), generator=g, dtype=dtype) * scale_inputs
    if transposed_views:
        bias = (
            torch.randn((batch, seq, heads, extent), generator=g, dtype=dtype) * 0.25
        ).transpose(1, 2)
        sinks = (
            torch.randn((batch, seq, heads), generator=g, dtype=dtype) * scale_inputs
        ).transpose(1, 2).unsqueeze(-1)
    else:
        bias = torch.randn((batch, heads, seq, extent), generator=g, dtype=dtype) * 0.25
        sinks = torch.randn((batch, heads, seq, 1), generator=g, dtype=dtype) * scale_inputs
    dout = torch.randn((batch, heads, seq, dim), generator=g, dtype=dtype) * scale_inputs
    return q, k, v, bias, sinks, dout


def _run_fwd_bwd(
    fn,
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    bias0: torch.Tensor,
    sinks0: torch.Tensor,
    dout: torch.Tensor,
    scaling: float,
    window: int | None,
    pad_mask: torch.Tensor | None,
    *,
    bias_grad: bool = True,
    sink_grad: bool = True,
    transpose_out: bool = False,
    **kwargs,
):
    q = q0.detach().clone().requires_grad_(True)
    k = k0.detach().clone().requires_grad_(True)
    v = v0.detach().clone().requires_grad_(True)
    bias = bias0.detach().clone().requires_grad_(bias_grad)
    sinks = sinks0.detach().clone().requires_grad_(sink_grad)
    out = fn(q, k, v, bias, sinks, scaling, window, pad_mask, **kwargs)
    if transpose_out:
        # Mirror the downstream layout change before the output projection so grad_out is strided.
        loss_tensor = out.transpose(1, 2).contiguous()
        loss_tensor.backward(dout.transpose(1, 2).contiguous())
    else:
        out.backward(dout)
    return out.detach(), q.grad, k.grad, v.grad, bias.grad, sinks.grad


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.double() - ref.double()).norm().item()
    denom = ref.double().norm().item()
    return diff / denom if denom > 0.0 else diff


def _padded_batch3_mask(seq: int, dtype: torch.dtype = torch.bool) -> torch.Tensor:
    # Row 0: right-padded; row 1: left-padded (leading queries have zero valid keys);
    # row 2: interior padding and trailing padding.
    r0 = [1] * max(1, seq - 4) + [0] * min(4, seq - 1)
    left = min(5, max(1, seq // 3))
    r1 = [0] * left + [1] * (seq - left)
    r2 = [1] * seq
    if seq >= 6:
        r2[seq // 2] = 0
        r2[-1] = 0
    return torch.tensor([r0, r1, r2], dtype=dtype, device=DEV)


@pytest.mark.parametrize("window", [None, 9, 13, 17])
@pytest.mark.parametrize("seq", [1, 7, 19, 37])
@pytest.mark.parametrize("batch,padded", [(1, False), (3, True)])
def test_oracle_matches_eager_float64(window, seq, batch, padded):
    """Exact algebraic match in float64 across outputs and every gradient."""
    heads, kv_heads, dim, extent = 6, 2, 12, 13
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, torch.float64, seed=101 + seq,
        transposed_views=True
    )
    pad_mask = _padded_batch3_mask(seq) if padded else None

    # Use small non-matching tile sizes so every seq > 7 crosses multiple uneven boundaries.
    got = _run_fwd_bwd(
        torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window,
        pad_mask,
        transpose_out=True,
        block_m=7,
        block_n=11,
    )
    ref = _run_fwd_bwd(
        eager_reference,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window,
        pad_mask,
        transpose_out=True,
    )

    for name, g_t, r_t in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), got, ref):
        torch.testing.assert_close(g_t, r_t, rtol=1e-10, atol=1e-10, msg=f"mismatch in {name}")


@pytest.mark.parametrize("window", [None, 11])
@pytest.mark.parametrize("batch,padded", [(1, False), (3, True)])
def test_oracle_matches_eager_bf16_and_improves_against_fp64(window, batch, padded):
    """In bf16, the oracle matches eager within bf16 rounding and tracks fp64 closely."""
    heads, kv_heads, seq, dim, extent = 6, 2, 35, 16, 13
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, torch.bfloat16, seed=202, transposed_views=True
    )
    pad_mask = _padded_batch3_mask(seq, dtype=torch.int64) if padded else None

    got_bf16 = _run_fwd_bwd(
        torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window,
        pad_mask,
        block_m=8,
        block_n=9,
    )
    eager_bf16 = _run_fwd_bwd(
        eager_reference, q0, k0, v0, bias0, sinks0, dout, scaling, window, pad_mask
    )
    eager_fp64 = _run_fwd_bwd(
        eager_reference,
        q0.double(),
        k0.double(),
        v0.double(),
        bias0.double(),
        sinks0.double(),
        dout.double(),
        scaling,
        window,
        pad_mask,
    )

    for name, g_t, e_t, f64_t in zip(
        ("out", "dq", "dk", "dv", "dbias", "dsink"), got_bf16, eager_bf16, eager_fp64
    ):
        torch.testing.assert_close(
            g_t, e_t, rtol=6e-2, atol=6e-2, msg=f"bf16 eager mismatch in {name}"
        )
        assert _rel_l2(g_t, e_t) < 3e-2, f"bf16 rel L2 vs eager too large in {name}"
        assert _rel_l2(g_t, f64_t) < 2e-2, f"bf16 rel L2 vs fp64 too large in {name}"


def test_all_masked_queries_use_sink_cleanly():
    """Rows whose keys are all masked must emit exact zeros with zero sink gradient."""
    batch, heads, kv_heads, seq, dim, extent = 2, 6, 2, 15, 16, 8
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, torch.float64, seed=303
    )
    # Batch 0 is completely masked; batch 1 masks the first 5 keys.
    pad_mask = torch.tensor(
        [[0] * seq, [0] * 5 + [1] * (seq - 5)], dtype=torch.bool, device=DEV
    )

    out, dq, dk, dv, dbias, dsink = _run_fwd_bwd(
        torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window=6,
        pad_mask=pad_mask,
        block_m=5,
        block_n=4,
    )
    ref = _run_fwd_bwd(
        eager_reference, q0, k0, v0, bias0, sinks0, dout, scaling, window=6, pad_mask=pad_mask
    )

    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.equal(out[1, :, :5, :], torch.zeros_like(out[1, :, :5, :]))
    assert torch.equal(dsink[0], torch.zeros_like(dsink[0]))
    assert torch.equal(dsink[1, :, :5, :], torch.zeros_like(dsink[1, :, :5, :]))
    assert torch.equal(dk[0], torch.zeros_like(dk[0]))
    assert torch.equal(dv[0], torch.zeros_like(dv[0]))
    assert torch.equal(dbias[0], torch.zeros_like(dbias[0]))
    for got_t, ref_t in zip((out, dq, dk, dv, dbias, dsink), ref):
        torch.testing.assert_close(got_t, ref_t, rtol=1e-10, atol=1e-10)


def test_mechanisms_have_observable_effect():
    """Guard against silent no-ops: window, pad_mask, relative bias and sinks must all matter."""
    batch, heads, kv_heads, seq, dim, extent = 1, 6, 2, 23, 16, 10
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, _dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, torch.float64, seed=404
    )
    base = torch_tiled_attend(
        q0, k0, v0, bias0, sinks0, scaling, window=None, pad_mask=None, block_m=7, block_n=7
    )
    sliding = torch_tiled_attend(
        q0, k0, v0, bias0, sinks0, scaling, window=5, pad_mask=None, block_m=7, block_n=7
    )
    pad_mask = torch.tensor([[1] * 10 + [0] * (seq - 10)], dtype=torch.bool, device=DEV)
    padded = torch_tiled_attend(
        q0, k0, v0, bias0, sinks0, scaling, window=None, pad_mask=pad_mask, block_m=7, block_n=7
    )
    no_bias = torch_tiled_attend(
        q0,
        k0,
        v0,
        torch.zeros_like(bias0),
        sinks0,
        scaling,
        window=None,
        pad_mask=None,
        block_m=7,
        block_n=7,
    )
    big_sink = torch_tiled_attend(
        q0, k0, v0, bias0, sinks0 + 5.0, scaling, window=None, pad_mask=None, block_m=7, block_n=7
    )

    assert not torch.allclose(base, sliding)
    assert not torch.allclose(base, padded)
    assert not torch.allclose(base, no_bias)
    assert not torch.allclose(base, big_sink)


def test_partial_requires_grad_and_mha():
    """Frozen bias/sink inputs (as in an adapter-only first layer) and group size 1."""
    batch, heads, kv_heads, seq, dim, extent = 1, 4, 4, 21, 16, 9
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, torch.float64, seed=505
    )

    got = _run_fwd_bwd(
        torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window=8,
        pad_mask=None,
        bias_grad=False,
        sink_grad=False,
        block_m=6,
        block_n=6,
    )
    ref = _run_fwd_bwd(
        eager_reference,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        scaling,
        window=8,
        pad_mask=None,
        bias_grad=False,
        sink_grad=False,
    )
    assert got[4] is None and got[5] is None
    for idx in (0, 1, 2, 3):
        torch.testing.assert_close(got[idx], ref[idx], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
@pytest.mark.parametrize("window", [None, 11])
def test_oracle_run_twice_bitwise_equal(dtype, window):
    """Two runs on identical inputs must produce identical bits under deterministic mode."""
    batch, heads, kv_heads, seq, dim, extent = 3, 6, 2, 29, 16, 13
    scaling = dim**-0.5
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        batch, heads, kv_heads, seq, dim, extent, dtype, seed=606, transposed_views=True
    )
    pad_mask = _padded_batch3_mask(seq)

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        r1 = _run_fwd_bwd(
            torch_tiled_attend,
            q0,
            k0,
            v0,
            bias0,
            sinks0,
            dout,
            scaling,
            window,
            pad_mask,
            block_m=8,
            block_n=7,
        )
        r2 = _run_fwd_bwd(
            torch_tiled_attend,
            q0,
            k0,
            v0,
            bias0,
            sinks0,
            dout,
            scaling,
            window,
            pad_mask,
            block_m=8,
            block_n=7,
        )
    finally:
        torch.use_deterministic_algorithms(prev_det)

    for name, a, b in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), r1, r2):
        assert torch.equal(a, b), f"non-deterministic {name} for dtype={dtype}, window={window}"


def test_cpu_probe_and_entry_point():
    """On CPU, probe records the fallback reason and attend routes through the oracle."""
    reset_probe_cache()
    rec = probe(DEV, torch.float32, 16, force=True)
    assert rec["path"] == "torch"
    assert rec["why"]

    q0, k0, v0, bias0, sinks0, dout = _make_inputs(1, 6, 2, 17, 16, 9, torch.float64, seed=707)
    got = _run_fwd_bwd(attend, q0, k0, v0, bias0, sinks0, dout, 16**-0.5, 7, None)
    ref = _run_fwd_bwd(eager_reference, q0, k0, v0, bias0, sinks0, dout, 16**-0.5, 7, None)
    for g_t, r_t in zip(got, ref):
        torch.testing.assert_close(g_t, r_t, rtol=1e-10, atol=1e-10)
