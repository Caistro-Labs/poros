"""CPU interpreter tests (TRITON_INTERPRET=1) for Muse Glimmer's fused Triton kernels
(poros/core/fused/glimmer.py) against float64 torch references, plus run-to-run determinism."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("TRITON_INTERPRET", "1")  # before triton is imported anywhere here
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("Triton's interpreter is off in this process", allow_module_level=True)

from poros.core.fused.glimmer import GateMul, QKNormRope, RMSNormResidual  # noqa: E402


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    ref64 = ref.double()
    diff = (got.double() - ref64).pow(2).sum().sqrt()
    denom = ref64.pow(2).sum().sqrt().clamp_min(1e-12)
    return float(diff / denom)


def _assert_close(got: torch.Tensor, ref: torch.Tensor, rel: float, atol: float) -> None:
    assert got.dtype == torch.float32
    assert got.shape == ref.shape
    err = _rel_l2(got, ref)
    assert err < rel, f"rel L2 {err:.3e} >= {rel:.1e}"
    torch.testing.assert_close(got, ref.float(), rtol=rel, atol=atol)


def _ref_qk_norm_rope(
    q2: torch.Tensor,
    k2: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    qk_scale: float,
    eps: float,
    head_dim: int,
):
    B, S, _ = q2.shape
    q = q2.double().view(B, S, -1, head_dim).transpose(1, 2)
    k = k2.double().view(B, S, -1, head_dim).transpose(1, 2)
    q = q * torch.pow(q.pow(2).mean(-1, keepdim=True) + eps, -0.5) * qk_scale
    k = k * torch.pow(k.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if cos is not None:
        c = cos.double().unsqueeze(1)
        s = sin.double().unsqueeze(1)
        half = head_dim // 2
        q = q * c + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * s
        k = k * c + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * s
    return q, k


def _ref_gate_mul(o: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return o.double().reshape(g.shape) * torch.sigmoid(g.double())


def _ref_rmsnorm_residual(
    x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float, one: bool = True,
) -> torch.Tensor:
    xd = x.double()
    wd = (1.0 + w.double()) if one else w.double()
    normed = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * wd
    return res.double() + normed


@pytest.mark.parametrize(
    "B,S,Hq,Hkv,D,bc",
    [
        (2, 37, 4, 2, 128, 1),
        (2, 37, 4, 2, 128, 2),
        (1, 101, 4, 2, 128, 1),
        (2, 37, 4, 2, 128, None),
        (1, 101, 4, 2, 128, None),
    ],
)
def test_qk_norm_rope_fwd_bwd(B: int, S: int, Hq: int, Hkv: int, D: int, bc: int | None):
    gen = torch.Generator().manual_seed(100 + S + (0 if bc is None else bc))
    q_in = torch.randn(B, S, Hq * D, generator=gen, dtype=torch.float32)
    k_in = torch.randn(B, S, Hkv * D, generator=gen, dtype=torch.float32)
    if bc is not None:
        angles = torch.randn(bc, S, D, generator=gen, dtype=torch.float32)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
    else:
        cos = sin = None
    dq_out = torch.randn(B, Hq, S, D, generator=gen, dtype=torch.float32)
    dk_out = torch.randn(B, Hkv, S, D, generator=gen, dtype=torch.float32)
    qk_scale, eps = 3.87, 1e-5

    q_t = q_in.clone().requires_grad_(True)
    k_t = k_in.clone().requires_grad_(True)
    q_got, k_got = QKNormRope.apply(q_t, k_t, cos, sin, qk_scale, eps, D)
    dq_got, dk_got = torch.autograd.grad((q_got, k_got), (q_t, k_t), (dq_out, dk_out))

    q_r = q_in.double().requires_grad_(True)
    k_r = k_in.double().requires_grad_(True)
    q_ref, k_ref = _ref_qk_norm_rope(q_r, k_r, cos, sin, qk_scale, eps, D)
    dq_ref, dk_ref = torch.autograd.grad(
        (q_ref, k_ref), (q_r, k_r), (dq_out.double(), dk_out.double()),
    )

    _assert_close(q_got, q_ref, rel=1e-6, atol=1e-5)
    _assert_close(k_got, k_ref, rel=1e-6, atol=1e-5)
    _assert_close(dq_got, dq_ref, rel=1e-5, atol=1e-4)
    _assert_close(dk_got, dk_ref, rel=1e-5, atol=1e-4)


def test_qk_norm_rope_noncontiguous_grad_strides():
    """Backward accepts transposed [B, S, H, D].transpose(1, 2) grads without error."""
    gen = torch.Generator().manual_seed(7)
    B, S, Hq, Hkv, D = 2, 37, 4, 2, 128
    q_in = torch.randn(B, S, Hq * D, generator=gen)
    k_in = torch.randn(B, S, Hkv * D, generator=gen)
    angles = torch.randn(B, S, D, generator=gen)
    cos, sin = torch.cos(angles), torch.sin(angles)
    dq_out = torch.randn(B, S, Hq, D, generator=gen).transpose(1, 2)
    dk_out = torch.randn(B, S, Hkv, D, generator=gen).transpose(1, 2)
    assert not dq_out.is_contiguous() and not dk_out.is_contiguous()

    q_t = q_in.clone().requires_grad_(True)
    k_t = k_in.clone().requires_grad_(True)
    q_got, k_got = QKNormRope.apply(q_t, k_t, cos, sin, 3.87, 1e-5, D)
    dq_got, dk_got = torch.autograd.grad((q_got, k_got), (q_t, k_t), (dq_out, dk_out))

    q_r = q_in.double().requires_grad_(True)
    k_r = k_in.double().requires_grad_(True)
    q_ref, k_ref = _ref_qk_norm_rope(q_r, k_r, cos, sin, 3.87, 1e-5, D)
    dq_ref, dk_ref = torch.autograd.grad(
        (q_ref, k_ref), (q_r, k_r), (dq_out.double(), dk_out.double()),
    )

    _assert_close(dq_got, dq_ref, rel=1e-5, atol=1e-4)
    _assert_close(dk_got, dk_ref, rel=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    "o_shape,g_shape",
    [
        ((2, 37, 4, 128), (2, 37, 512)),
        ((1, 101, 4, 128), (1, 101, 512)),
        ((1, 37, 3, 128), (1, 37, 384)),  # tail block N % 1024 != 0
        ((2, 37, 512), (2, 37, 512)),     # 3D o matching g
    ],
)
def test_gate_mul_fwd_bwd(o_shape: tuple[int, ...], g_shape: tuple[int, ...]):
    gen = torch.Generator().manual_seed(200 + o_shape[1])
    o_in = torch.randn(o_shape, generator=gen, dtype=torch.float32)
    g_in = torch.randn(g_shape, generator=gen, dtype=torch.float32)
    dy = torch.randn(g_shape, generator=gen, dtype=torch.float32)

    o_t = o_in.clone().requires_grad_(True)
    g_t = g_in.clone().requires_grad_(True)
    y_got = GateMul.apply(o_t, g_t)
    do_got, dg_got = torch.autograd.grad(y_got, (o_t, g_t), dy)

    o_r = o_in.double().requires_grad_(True)
    g_r = g_in.double().requires_grad_(True)
    y_ref = _ref_gate_mul(o_r, g_r)
    do_ref, dg_ref = torch.autograd.grad(y_ref, (o_r, g_r), dy.double())

    _assert_close(y_got, y_ref, rel=1e-6, atol=1e-5)
    _assert_close(do_got, do_ref, rel=1e-5, atol=1e-5)
    _assert_close(dg_got, dg_ref, rel=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "B,S,H,eps,one",
    [
        (2, 37, 192, 1e-8, True),
        (1, 101, 384, 1e-8, True),
        (2, 37, 128, 1e-5, True),
        (2, 37, 192, 1e-5, False),
    ],
)
def test_rmsnorm_residual_fwd_bwd(B: int, S: int, H: int, eps: float, one: bool):
    gen = torch.Generator().manual_seed(300 + S + H)
    x_in = torch.randn(B, S, H, generator=gen, dtype=torch.float32)
    res_in = torch.randn(B, S, H, generator=gen, dtype=torch.float32)
    w = torch.randn(H, generator=gen, dtype=torch.float32) * 0.1
    dy = torch.randn(B, S, H, generator=gen, dtype=torch.float32)

    x_t = x_in.clone().requires_grad_(True)
    res_t = res_in.clone().requires_grad_(True)
    y_got = RMSNormResidual.apply(x_t, res_t, w, eps, one)
    dx_got, dres_got = torch.autograd.grad(y_got, (x_t, res_t), dy)

    x_r = x_in.double().requires_grad_(True)
    res_r = res_in.double().requires_grad_(True)
    y_ref = _ref_rmsnorm_residual(x_r, res_r, w, eps, one)
    dx_ref, dres_ref = torch.autograd.grad(y_ref, (x_r, res_r), dy.double())

    _assert_close(y_got, y_ref, rel=1e-6, atol=1e-5)
    _assert_close(dx_got, dx_ref, rel=1e-5, atol=1e-4)
    assert torch.equal(dres_got, dy)
    _assert_close(dres_got, dres_ref, rel=1e-6, atol=1e-6)


@pytest.mark.parametrize("with_rope", [True, False])
def test_determinism_bit_equal(with_rope: bool):
    gen = torch.Generator().manual_seed(42)
    B, S, Hq, Hkv, D, H = 2, 37, 4, 2, 128, 192
    q_in = torch.randn(B, S, Hq * D, generator=gen)
    k_in = torch.randn(B, S, Hkv * D, generator=gen)
    angles = torch.randn(1, S, D, generator=gen)
    cos = torch.cos(angles) if with_rope else None
    sin = torch.sin(angles) if with_rope else None
    dq_out = torch.randn(B, Hq, S, D, generator=gen)
    dk_out = torch.randn(B, Hkv, S, D, generator=gen)

    o_in = torch.randn(B, S, Hq, D, generator=gen)
    g_in = torch.randn(B, S, Hq * D, generator=gen)
    dy_g = torch.randn(B, S, Hq * D, generator=gen)

    x_in = torch.randn(B, S, H, generator=gen)
    res_in = torch.randn(B, S, H, generator=gen)
    w = torch.randn(H, generator=gen) * 0.1
    dy_n = torch.randn(B, S, H, generator=gen)

    def _run_all():
        qt = q_in.clone().requires_grad_(True)
        kt = k_in.clone().requires_grad_(True)
        qo, ko = QKNormRope.apply(qt, kt, cos, sin, 3.87, 1e-5, D)
        dqi, dki = torch.autograd.grad((qo, ko), (qt, kt), (dq_out, dk_out))

        ot = o_in.clone().requires_grad_(True)
        gt = g_in.clone().requires_grad_(True)
        yg = GateMul.apply(ot, gt)
        do, dg = torch.autograd.grad(yg, (ot, gt), dy_g)

        xt = x_in.clone().requires_grad_(True)
        rt = res_in.clone().requires_grad_(True)
        yn = RMSNormResidual.apply(xt, rt, w, 1e-8, True)
        dx, dr = torch.autograd.grad(yn, (xt, rt), dy_n)
        return (qo, ko, dqi, dki, yg, do, dg, yn, dx, dr)

    first = _run_all()
    second = _run_all()
    for a, b in zip(first, second):
        assert torch.equal(a, b)
