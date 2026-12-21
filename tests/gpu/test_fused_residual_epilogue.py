"""A Qwen3.5 decoder layer under the fused compute (poros.core.fused._zc_layer_forward): its two
residual adds made in the epilogues of the token mixer's output linear and of the fused MLP, and
its zero-centred norms' 1 + w formed in the norm kernels, give transformers' layer forward over
the same fused modules bit for bit: outputs and every gradient, a linear-attention layer and a
full-attention one, in a rematerialization whose output only roots the gradient too."""

from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
pytest.importorskip("bitsandbytes")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from poros.core import fused  # noqa: E402
from poros.core.fused import layer_graphs as LG  # noqa: E402
from tests.gpu.test_layer_graphs import _inputs, _model  # noqa: E402

DEV = torch.device("cuda")


@pytest.fixture(scope="module")
def model():
    pm, base = _model()
    yield pm, base
    fused.uninstall(pm)


def _grads(fn, layer, x, pe):
    lp = [p for p in layer.parameters() if p.requires_grad]
    h = x.detach().requires_grad_(True)
    y = fn(h, position_embeddings=pe, attention_mask=None)
    gy = torch.linspace(-1, 1, y.numel(), device=DEV).view_as(y)
    return [y.detach(), *torch.autograd.grad(y, [h, *lp], gy)]


@pytest.mark.parametrize("S", [37, 128, 300])
@pytest.mark.parametrize("unused", [False, True], ids=["forward", "output_unused"])
def test_the_epilogue_adds_are_the_layers_own_bit_for_bit(model, S, unused):
    pm, base = model
    x, pe = _inputs(base, S)
    for layer in base.layers:
        ours = getattr(layer, LG._ORIG)  # the fused layer forward, under the layer graphs
        assert getattr(ours, "__func__", None) is fused._zc_layer_forward
        with fused.output_unused([layer]) if unused else contextlib.nullcontext():
            a = _grads(ours, layer, x, pe)
            b = _grads(layer._poros_orig_forward, layer, x, pe)  # transformers' adds
        assert not any("_poros_res" in vars(m) for m in layer.modules())
        for i, (u, v) in enumerate(zip(a, b)):
            if unused and i == 0:
                continue  # only roots the gradient (fused.output_unused)
            assert torch.equal(u, v), (layer.block_type, S, i)


@pytest.mark.parametrize("H", [64, 256, 5120])
def test_the_norm_forms_one_plus_w_as_torch_does(H):
    from poros.core.fused.lora import RMSNorm

    torch.manual_seed(H)
    x = torch.randn(9, H, device=DEV, requires_grad=True)
    w = torch.randn(H, device=DEV) * 0.1
    gy = torch.randn(9, H, device=DEV)
    y0 = RMSNorm.apply(x, 1.0 + w, 1e-6)
    (d0,) = torch.autograd.grad(y0, x, gy)
    y1 = RMSNorm.apply(x, w, 1e-6, True)
    (d1,) = torch.autograd.grad(y1, x, gy)
    assert torch.equal(y0, y1) and torch.equal(d0, d1)


@pytest.mark.parametrize("M", [1, 37, 2048])
def test_a_products_read_in_place_give_the_copies_bits(M):
    """A group's A products are column slices of one GEMM's output: the LoRA kernels read them
    in place (their LDA) with the same bits as from contiguous copies, forward and backward."""
    from poros.core.fused import lora

    K = lora.kernels()
    torch.manual_seed(M)
    R, N = 16, 320
    a_all = torch.randn(M, 3 * R, device=DEV)
    a = a_all[:, R:2 * R]
    yb = torch.randn(M, N, device=DEV).bfloat16()
    Bp = torch.randn(N, R, device=DEV) * 0.1
    g = torch.randn(M, N, device=DEV)
    assert lora._lda(a) == (2 * R if M > 1 else 0)
    assert torch.equal(lora._out_fwd(K, yb, a, Bp, 0.5),
                       lora._out_fwd(K, yb, a.contiguous(), Bp, 0.5))
    for u, v in zip(lora._out_bwd(K, g, a, Bp, 0.5, torch.bfloat16),
                    lora._out_bwd(K, g, a.contiguous(), Bp, 0.5, torch.bfloat16)):
        assert torch.equal(u, v)
    ag, au = a_all[:, :R], a_all[:, R:2 * R]
    bg, bu = (torch.randn(M, N, device=DEV).bfloat16() for _ in range(2))
    Bg, Bu = (torch.randn(N, R, device=DEV) * 0.1 for _ in range(2))
    Ad = torch.randn(R, N, device=DEV) * 0.1
    hb1, hb2 = (torch.empty(M, N, device=DEV, dtype=torch.bfloat16) for _ in range(2))
    assert torch.equal(lora.swiglu_fwd(K, bg, bu, ag, au, Bg, Bu, Ad, 0.5, hb1, Ad),
                       lora.swiglu_fwd(K, bg, bu, ag.contiguous(), au.contiguous(), Bg, Bu, Ad,
                                       0.5, hb2, Ad))
    assert torch.equal(hb1, hb2)
    dzb = torch.randn(M, N, device=DEV).bfloat16()
    dad = torch.randn(M, R, device=DEV)
    for u, v in zip(lora.swiglu_bwd(K, bg, bu, ag, au, Bg, Bu, dzb, dad, Ad, None, 0.5, 1.0,
                                    torch.bfloat16),
                    lora.swiglu_bwd(K, bg, bu, ag.contiguous(), au.contiguous(), Bg, Bu, dzb,
                                    dad, Ad, None, 0.5, 1.0, torch.bfloat16)):
        assert torch.equal(u, v)
