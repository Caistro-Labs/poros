"""GPU tests for the fused tiled attention kernels against the pure-tensor tiled oracle."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("kernel tests require a GPU", allow_module_level=True)
pytest.importorskip("triton")

from poros.moe.inkling2 import attention_kernels as ak  # noqa: E402

DEV = torch.device("cuda")

# Real layer widths for both global and sliding layers.
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
REL_EXTENT = 1024
SLIDING_WINDOW = 1024
SCALING = HEAD_DIM**-0.5


def _make_inputs(
    batch: int,
    seq: int,
    dtype: torch.dtype,
    seed: int,
    *,
    heads: int = HEADS,
    kv_heads: int = KV_HEADS,
    dim: int = HEAD_DIM,
    extent: int = REL_EXTENT,
    std: float = 0.5,
    transposed_views: bool = True,
):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn((batch, heads, seq, dim), generator=gen, device=DEV, dtype=dtype) * std
    k = torch.randn((batch, kv_heads, seq, dim), generator=gen, device=DEV, dtype=dtype) * std
    v = torch.randn((batch, kv_heads, seq, dim), generator=gen, device=DEV, dtype=dtype) * std
    if transposed_views:
        bias = (
            torch.randn((batch, seq, heads, extent), generator=gen, device=DEV, dtype=dtype)
            * (std * 0.5)
        ).transpose(1, 2)
        sinks = (
            torch.randn((batch, seq, heads), generator=gen, device=DEV, dtype=dtype) * std
        ).transpose(1, 2).unsqueeze(-1)
    else:
        bias = (
            torch.randn((batch, heads, seq, extent), generator=gen, device=DEV, dtype=dtype)
            * (std * 0.5)
        )
        sinks = torch.randn((batch, heads, seq, 1), generator=gen, device=DEV, dtype=dtype) * std
    dout = torch.randn((batch, heads, seq, dim), generator=gen, device=DEV, dtype=dtype) * std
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
):
    q = q0.detach().clone().requires_grad_(True)
    k = k0.detach().clone().requires_grad_(True)
    v = v0.detach().clone().requires_grad_(True)
    bias = bias0.detach().clone().requires_grad_(bias_grad)
    sinks = sinks0.detach().clone().requires_grad_(sink_grad)
    out = fn(q, k, v, bias, sinks, scaling, window, pad_mask)
    if transpose_out:
        out.transpose(1, 2).contiguous().backward(dout.transpose(1, 2).contiguous())
    else:
        out.backward(dout)
    return out.detach(), q.grad, k.grad, v.grad, bias.grad, sinks.grad


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.float() - ref.float()).norm().item()
    denom = ref.float().norm().item()
    return diff / denom if denom > 0.0 else diff


def _assert_matches(got, ref, dtype: torch.dtype, context: str) -> None:
    if dtype == torch.float32:
        rtol, atol, rel_l2_lim = 1e-4, 1e-4, 2e-5
    else:
        rtol, atol, rel_l2_lim = 4e-2, 4e-2, 1.5e-2
    for name, g_t, r_t in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), got, ref):
        if g_t is None and r_t is None:
            continue
        assert g_t is not None and r_t is not None, f"{context} {name}: None mismatch"
        assert torch.isfinite(g_t).all(), f"{context} {name}: non-finite values"
        torch.testing.assert_close(
            g_t, r_t, rtol=rtol, atol=atol, msg=f"{context} {name} allclose failed"
        )
        rel = _rel_l2(g_t, r_t)
        assert rel <= rel_l2_lim, f"{context} {name}: rel L2 {rel:.3e} > {rel_l2_lim:.3e}"


def _padded_batch3_mask(seq: int, dtype: torch.dtype = torch.bool) -> torch.Tensor:
    # Row 0: right-padded; row 1: left-padded (leading queries rely solely on the sink);
    # row 2: interior gap plus trailing pad.
    trail = min(5, max(1, seq // 4))
    r0 = [1] * max(1, seq - trail) + [0] * min(trail, seq - 1)
    left = min(9, max(1, seq // 3))
    r1 = [0] * left + [1] * (seq - left)
    r2 = [1] * seq
    if seq >= 7:
        r2[seq // 2] = 0
        r2[-1] = 0
    return torch.tensor([r0, r1, r2], dtype=dtype, device=DEV)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_probe_verifies_kernel_and_entry_point_selects_it(dtype):
    """Per-card probe must pass on this GPU and attend must select the kernel."""
    ak.reset_probe_cache()
    rec = ak.probe(DEV, dtype, HEAD_DIM, force=True)
    assert rec["path"] == "kernel", f"unexpected fallback: {rec}"
    assert rec["why"]

    q0, k0, v0, bias0, sinks0, dout = _make_inputs(1, 65, dtype, seed=11)
    got_entry = _run_fwd_bwd(
        ak.attend, q0, k0, v0, bias0, sinks0, dout, SCALING, SLIDING_WINDOW, None
    )
    got_direct = _run_fwd_bwd(
        ak.triton_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, SLIDING_WINDOW, None
    )
    for name, a, b in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), got_entry, got_direct):
        assert torch.equal(a, b), f"attend diverged from triton_attend in {name}"


@pytest.mark.parametrize("seq", [1, 7, 64, 513, 1024, 1025, 2048, 4096, 8192])
@pytest.mark.parametrize("window", [None, SLIDING_WINDOW])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kernels_against_oracle_real_widths(seq, window, dtype):
    """Full sequence-length sweep at real widths (24 heads x 128, 8 kv heads, extent 1024)."""
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(1, seq, dtype, seed=100 + seq)
    got = _run_fwd_bwd(
        ak.triton_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        SCALING,
        window,
        None,
        transpose_out=True,
    )
    ref = _run_fwd_bwd(
        ak.torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        SCALING,
        window,
        None,
        transpose_out=True,
    )
    _assert_matches(got, ref, dtype, f"seq={seq} window={window} dtype={dtype}")
    del q0, k0, v0, bias0, sinks0, dout, got, ref
    if seq >= 4096:
        torch.cuda.empty_cache()


@pytest.mark.parametrize("seq", [7, 65, 513, 1025])
@pytest.mark.parametrize("window", [None, SLIDING_WINDOW])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.int64])
def test_kernels_padded_batch_real_widths(seq, window, dtype, mask_dtype):
    """Padded batch of 3 with left padding, right padding and interior gaps."""
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(3, seq, dtype, seed=300 + seq)
    pad_mask = _padded_batch3_mask(seq, dtype=mask_dtype)

    got = _run_fwd_bwd(ak.triton_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, window, pad_mask)
    ref = _run_fwd_bwd(
        ak.torch_tiled_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, window, pad_mask
    )
    _assert_matches(
        got, ref, dtype, f"padded seq={seq} window={window} dtype={dtype} mask={mask_dtype}"
    )


def test_window_smaller_than_extent_and_spiky_logits_and_frozen_bias():
    """Exercise dbias zeroing beyond window, high-dynamic-range softmax rescaling, and no-dbias."""
    # Window < extent exercises zero-fill of dbias columns [window, extent).
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(
        1, 513, torch.float32, seed=401, std=1.8, transposed_views=True
    )
    got = _run_fwd_bwd(ak.triton_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, 256, None)
    ref = _run_fwd_bwd(ak.torch_tiled_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, 256, None)
    _assert_matches(got, ref, torch.float32, "window<extent spiky fp32")
    assert torch.equal(got[4][..., 256:], torch.zeros_like(got[4][..., 256:]))

    # Frozen bias and sink (as in a first layer with frozen embeddings and adapted projections).
    got_nb = _run_fwd_bwd(
        ak.triton_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        SCALING,
        SLIDING_WINDOW,
        None,
        bias_grad=False,
        sink_grad=False,
    )
    ref_nb = _run_fwd_bwd(
        ak.torch_tiled_attend,
        q0,
        k0,
        v0,
        bias0,
        sinks0,
        dout,
        SCALING,
        SLIDING_WINDOW,
        None,
        bias_grad=False,
        sink_grad=False,
    )
    assert got_nb[4] is None and got_nb[5] is None
    _assert_matches(got_nb, ref_nb, torch.float32, "frozen bias/sink fp32")


@pytest.mark.parametrize("window", [None, SLIDING_WINDOW])
def test_kernels_against_eager_reference(window):
    """Verify fp32 matches eager to ~1e-6 relative and bf16 matches within bf16 rounding."""
    seq = 513
    q_f32, k_f32, v_f32, b_f32, s_f32, do_f32 = _make_inputs(1, seq, torch.float32, seed=501)
    got_f32 = _run_fwd_bwd(
        ak.triton_attend, q_f32, k_f32, v_f32, b_f32, s_f32, do_f32, SCALING, window, None
    )
    eager_f32 = _run_fwd_bwd(
        ak.eager_reference, q_f32, k_f32, v_f32, b_f32, s_f32, do_f32, SCALING, window, None
    )
    _assert_matches(got_f32, eager_f32, torch.float32, f"eager fp32 window={window}")

    q_bf, k_bf, v_bf, b_bf, s_bf, do_bf = (
        t.to(torch.bfloat16) for t in (q_f32, k_f32, v_f32, b_f32, s_f32, do_f32)
    )
    got_bf = _run_fwd_bwd(
        ak.triton_attend, q_bf, k_bf, v_bf, b_bf, s_bf, do_bf, SCALING, window, None
    )
    eager_bf = _run_fwd_bwd(
        ak.eager_reference, q_bf, k_bf, v_bf, b_bf, s_bf, do_bf, SCALING, window, None
    )
    for name, g_t, e_t in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), got_bf, eager_bf):
        rel = _rel_l2(g_t, e_t)
        assert rel < 3e-2, f"bf16 vs eager {name} rel L2 {rel:.3e} too large"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("window", [None, SLIDING_WINDOW])
@pytest.mark.parametrize("padded", [False, True])
def test_kernels_run_twice_bitwise_equal(dtype, window, padded):
    """Same inputs must yield identical bits across repeated forward+backward runs."""
    batch = 2 if padded else 1
    seq = 1025
    q0, k0, v0, bias0, sinks0, dout = _make_inputs(batch, seq, dtype, seed=601)
    pad_mask = (
        torch.tensor(
            [[0] * 7 + [1] * (seq - 7), [1] * (seq - 11) + [0] * 11],
            dtype=torch.bool,
            device=DEV,
        )
        if padded
        else None
    )

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        r1 = _run_fwd_bwd(ak.triton_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, window,
                          pad_mask)
        r2 = _run_fwd_bwd(ak.triton_attend, q0, k0, v0, bias0, sinks0, dout, SCALING, window,
                          pad_mask)
    finally:
        torch.use_deterministic_algorithms(prev_det)

    for name, a, b in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), r1, r2):
        assert torch.equal(
            a, b
        ), f"non-deterministic {name} (dtype={dtype}, window={window}, padded={padded})"


@pytest.mark.parametrize("window", [None, SLIDING_WINDOW])
def test_peak_memory_grows_linearly_in_sequence_length(window):
    """Peak allocated bytes for forward+backward must scale linearly (not quadratically) in T."""
    # Warm up compilation once so JIT buffers are excluded from peak measurements.
    w_inputs = _make_inputs(1, 256, torch.bfloat16, seed=700)
    _run_fwd_bwd(ak.triton_attend, *w_inputs, SCALING, window, None)
    del w_inputs
    torch.cuda.synchronize(DEV)
    torch.cuda.empty_cache()

    seqs = (1024, 2048, 4096, 8192)
    extra_bytes: dict[int, int] = {}
    total_bytes: dict[int, int] = {}

    for seq in seqs:
        q, k, v, bias, sinks, dout = _make_inputs(1, seq, torch.bfloat16, seed=701 + seq)
        for t in (q, k, v, bias, sinks):
            t.requires_grad_(True)
        torch.cuda.synchronize(DEV)
        torch.cuda.reset_peak_memory_stats(DEV)
        base = torch.cuda.memory_allocated(DEV)

        out = ak.triton_attend(q, k, v, bias, sinks, SCALING, window, None)
        out.backward(dout)
        torch.cuda.synchronize(DEV)

        peak = torch.cuda.max_memory_allocated(DEV)
        extra_bytes[seq] = peak - base
        total_bytes[seq] = peak

        del q, k, v, bias, sinks, dout, out
        torch.cuda.empty_cache()

    for lo, hi in zip(seqs[:-1], seqs[1:]):
        ratio_extra = extra_bytes[hi] / extra_bytes[lo]
        ratio_total = total_bytes[hi] / total_bytes[lo]
        assert 1.85 <= ratio_extra <= 2.15, (
            f"extra memory ratio {hi}/{lo} = {ratio_extra:.3f} is not linear "
            f"({extra_bytes[lo]} -> {extra_bytes[hi]})"
        )
        assert 1.85 <= ratio_total <= 2.15, (
            f"total memory ratio {hi}/{lo} = {ratio_total:.3f} is not linear "
            f"({total_bytes[lo]} -> {total_bytes[hi]})"
        )

    span_ratio = extra_bytes[8192] / extra_bytes[1024]
    assert 7.5 <= span_ratio <= 8.5, f"8192/1024 extra memory ratio = {span_ratio:.3f}"
    # At T=8192, a single T x T fp32 tensor per head alone would exceed 6 GiB.
    assert extra_bytes[8192] < 700 * 1024 * 1024, (
        f"extra bytes at T=8192 unexpectedly high: {extra_bytes[8192]}"
    )
