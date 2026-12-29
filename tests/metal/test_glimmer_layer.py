"""Muse Glimmer's fused layer (poros.metal.glimmer) on a Mac's GPU, against transformers' layer with
PEFT's modules: each kernel's operation, and the layer whole, its gradients, padding, batches,
modules without a LoRA, adapters off, and long rows' chunked attention."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.backends.mps.is_available():
    pytest.skip("Metal kernels need a Mac's GPU", allow_module_level=True)
pytest.importorskip("peft")

import copy  # noqa: E402

import torch.nn.functional as F  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import MuseGlimmerTextConfig  # noqa: E402
from transformers.models.muse_glimmer import modeling_muse_glimmer as mg  # noqa: E402

from poros.metal import chunked, glimmer  # noqa: E402

DEV = torch.device("mps")
T, WIDTH = 24, 32


def _rel(got, want):
    return float((got - want).norm() / want.norm().clamp_min(1e-30))


def _rand(*shape, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(DEV, dtype)


# -- the kernels ---------------------------------------------------------------------------------


@pytest.mark.parametrize("lora", [True, False])
def test_swiglu_and_the_lora_sum_are_their_torch_expressions(lora):
    g, u = (_rand(7, 96, seed=s, dtype=torch.bfloat16).requires_grad_() for s in (1, 2))
    lg, lu = ((_rand(7, 96, seed=s).requires_grad_() for s in (3, 4)) if lora else (None, None))
    d, dr = _rand(7, 96, seed=5), _rand(7, 96, seed=6, dtype=torch.bfloat16)
    out, rounded = glimmer.SwiGLU.apply(g, u, lg, lu)
    a, b = (glimmer.AddLora.apply(x, y) for x, y in ((g, lg), (u, lu)))
    want = F.silu(a) * b
    assert _rel(out, want) < 1e-6 and torch.equal(rounded, out.to(torch.bfloat16))
    leaves = [x for x in (g, u, lg, lu) if x is not None]
    got = torch.autograd.grad((out, rounded), leaves, (d, dr))
    ref = torch.autograd.grad(want, leaves, d + dr.float())
    for x, y in zip(got, ref):
        assert x.dtype == y.dtype and _rel(x.float(), y.float()) < (1e-6 if x.dtype == d.dtype
                                                                    else 1e-3)


@pytest.mark.parametrize("width", [128, 8, 100])
@pytest.mark.parametrize("residual", [True, False])
def test_the_norm_is_its_torch_expression(residual, width):
    x, res = (_rand(9, width, seed=s).requires_grad_() for s in (1, 2))
    m, d = 1 + _rand(width, seed=3) / 9, _rand(9, width, seed=4)
    got = glimmer.Norm.apply(x, m, 1e-5, res if residual else None)
    want = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * m + (res if residual else 0)
    assert _rel(got, want) < 1e-6
    leaves = [x, res] if residual else [x]
    for a, b in zip(torch.autograd.grad(got, leaves, d), torch.autograd.grad(want, leaves, d)):
        assert _rel(a, b) < 1e-6


def test_a_callers_default_dtype_changes_nothing():
    x, m = _rand(9, 128), torch.ones(128, device=DEV)
    y, z = _rand(9, 128, dtype=torch.bfloat16), glimmer.Norm.apply(x, m, 1e-5, None)
    want = z, glimmer.AddLora.apply(y, x), *glimmer.SwiGLU.apply(y, y, None, None)
    torch.set_default_dtype(torch.float16)
    try:
        got = (glimmer.Norm.apply(x, m, 1e-5, None), glimmer.AddLora.apply(y, x),
               *glimmer.SwiGLU.apply(y, y, None, None))
    finally:
        torch.set_default_dtype(torch.float32)
    assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(got, want))


def test_the_rotary_turn_and_its_gradient_are_transformers():
    x, angles = _rand(2, 4, T, WIDTH).requires_grad_(), _rand(2, T, WIDTH // 2, seed=1)
    cos, sin = (torch.cat((f(angles),) * 2, -1) for f in (torch.cos, torch.sin))
    got, (want, _) = glimmer.Rope.apply(x, cos, sin), mg.apply_rotary_pos_emb(x, x, cos, sin)
    assert _rel(got, want) < 1e-6
    d = _rand(2, 4, T, WIDTH, seed=2)
    assert _rel(torch.autograd.grad(got, x, d)[0], torch.autograd.grad(want, x, d)[0]) < 1e-6


# -- the layer ------------------------------------------------------------------------------------


class Frozen(torch.nn.Linear):
    """``Nf4Linear``'s products on a plain bf16 weight."""

    def matmul(self, x):
        return _Product.apply(x, self.weight)

    def forward(self, x):
        y = self.matmul(x.to(torch.bfloat16).reshape(-1, x.shape[-1]))
        return y.view(*x.shape[:-1], -1).to(x.dtype)


class _Product(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        ctx.w = w
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, d):
        return torch.mm(d, ctx.w), None


def _pair(targets="all-linear", rope=True):
    """transformers' layer with PEFT's modules, and a copy with the fused forward."""
    torch.manual_seed(0)
    cfg = MuseGlimmerTextConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=WIDTH,
                                sliding_window=16, vocab_size=64, pad_token_id=0,
                                attn_implementation="eager")
    layer = mg.MuseGlimmerTextDecoderLayer(cfg, 0 if rope else 3)
    for name, m in [*layer.named_modules()]:
        if "norm" in name and hasattr(m, "weight"):
            torch.nn.init.normal_(m.weight, 0, 0.1)
        if isinstance(m, torch.nn.Linear):
            m.weight.data = m.weight.data.mul(3).to(torch.bfloat16)
            m.__class__ = Frozen
    peft = get_peft_model(torch.nn.ModuleDict({"layer": layer}), LoraConfig(
        r=4, lora_alpha=8, target_modules=targets))
    layer = peft.base_model.model["layer"].to(DEV).train()
    for name, p in layer.named_parameters():
        if "lora_" in name:
            p.data = torch.randn(p.shape).mul(0.05).to(DEV)
    fused = copy.deepcopy(layer)
    glimmer.install([fused])
    return layer, fused


def _run(layer, x, **kwargs):
    x = x.detach().clone().requires_grad_()
    out = layer(x, **kwargs)
    out = out[0] if isinstance(out, tuple) else out
    params = [p for n, p in layer.named_parameters() if "lora_" in n]
    return [out.detach(), *torch.autograd.grad(out, [x, *params], _rand(*out.shape, seed=9))]


def _inputs(batch=1, rope=True, padded=False):
    ok = torch.ones(T, T, dtype=torch.bool, device=DEV).tril()
    ok = ok.expand(batch, 1, T, T).clone()
    if padded:
        ok[0, :, :, T // 2:] = False
        ok |= torch.eye(T, dtype=torch.bool, device=DEV)
    mask = torch.where(ok, 0.0, torch.finfo(torch.float32).min)
    angles = torch.arange(T, device=DEV)[None, :, None] * _rand(WIDTH // 2, seed=7)
    turn = tuple(torch.cat((f(angles),) * 2, -1) for f in (torch.cos, torch.sin))
    return dict(attention_mask=mask, position_embeddings=turn if rope else None)


#: a value that moves by its last fp32 bit can round to the next bf16 (2**-8) before a product
WHOLE = 5e-3


@pytest.mark.parametrize("batch, rope, padded", [(1, True, False), (1, False, False),
                                                 (2, True, True)])
def test_the_layer_is_transformers_layer_to_rounding(batch, rope, padded):
    layer, fused = _pair(rope=rope)
    x, kwargs = _rand(batch, T, 128, seed=1), _inputs(batch, rope, padded)
    got, want = _run(fused, x, **kwargs), _run(layer, x, **kwargs)
    assert len(got) == 18 and max(map(_rel, got, want)) < WHOLE
    assert all(map(torch.equal, got, _run(fused, x, **kwargs)))
    with torch.no_grad():
        assert torch.equal(fused(x, **kwargs), got[0])


def test_modules_without_a_lora_and_adapters_off_run_the_same_kernels():
    layer, fused = _pair(targets=["q_proj", "up_proj", "o_proj"])
    x, kwargs = _rand(1, T, 128, seed=1), _inputs()
    assert max(map(_rel, _run(fused, x, **kwargs), _run(layer, x, **kwargs))) < WHOLE
    for one in (layer, fused):
        for m in one.modules():
            if hasattr(m, "enable_adapters"):
                m.enable_adapters(False)
    with torch.no_grad():
        off, want = fused(x, **kwargs), layer(x, **kwargs)
    assert _rel(off, want) < WHOLE


def test_a_long_row_takes_the_chunked_attention():
    layer, fused = _pair()
    x, kwargs = _rand(1, T, 128, seed=1), _inputs()
    want = _run(layer, x, **kwargs)
    setattr(fused.self_attn, chunked.STATE, chunked._Routed(8))
    fused.self_attn.sliding_window = None
    got = _run(fused, x, **{**kwargs, "attention_mask": None})
    assert max(map(_rel, got, want)) < WHOLE
