"""Muse Glimmer's decoder layers under the fused compute and the layer graphs
(poros.core.fused.layer_graphs), on a small NF4 + LoRA model: its sliding layer (rotary) replays
as the eager layer bit for bit on the input padded to its 64-token shape and reruns bitwise, and
so does its full NoPE layer (no rotary), but for the few rows bitsandbytes' own kernel multiplies;
a block's forwards may await their backwards."""

from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
bnb = pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
if not hasattr(transformers, "MuseGlimmerTextConfig"):  # pragma: no cover
    pytest.skip("this transformers has no Muse Glimmer", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from poros.core import fused  # noqa: E402
from poros.core.fused import layer_graphs as LG  # noqa: E402

DEV = torch.device("cuda")
H = 256


def _model(hidden=H, mlp=512):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as G

    torch.manual_seed(0)
    cfg = transformers.MuseGlimmerTextConfig(
        vocab_size=64, hidden_size=hidden, intermediate_size=mlp, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, sliding_window=4096,
        tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    m = G.MuseGlimmerTextModel(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)

    def quantize(mod):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear):
                q = bnb.nn.Linear4bit(ch.in_features, ch.out_features, bias=False,
                                      compute_dtype=torch.bfloat16, quant_type="nf4",
                                      compress_statistics=True, device="meta")
                q.weight = bnb.nn.Params4bit(ch.weight.data, requires_grad=False,
                                             quant_type="nf4", compress_statistics=True,
                                             module=q)
                setattr(mod, name, q)
            else:
                quantize(ch)

    quantize(m.layers)
    m = m.to(DEV)
    for p in m.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.float()
    pm = peft.get_peft_model(m, peft.LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0,
                                                target_modules="all-linear"))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    counts = fused.install(pm)
    assert (counts["linears"], counts["swiglu_mlps"], counts["qkv_groups"]) == (16, 2, 2)
    fused.two_passes(fused.glimmer_layers(pm), True)
    assert LG.install(pm) == 2
    assert cfg.layer_rope_theta[0] and not cfg.layer_rope_theta[1]  # sliding + RoPE, full NoPE
    return pm, m


@pytest.fixture(scope="module")
def model():
    pm, m = _model()
    yield pm, m
    fused.uninstall(pm)


@pytest.fixture
def installed(model):
    """``model`` as every run outside ``RunCompute.two_passes`` has it."""
    layers = fused.glimmer_layers(model[0])
    fused.two_passes(layers, False)
    yield model
    fused.two_passes(layers, True)


@pytest.fixture(scope="module")
def wide():
    """Widths whose few-row products bitsandbytes has its own kernel for (test_layer_graphs)."""
    pm, m = _model(hidden=1024, mlp=3584)
    yield pm, m
    fused.uninstall(pm)


def _pe(base, layer, x):
    """What the model hands ``layer``: the rotary embedding, or None on a NoPE layer."""
    if not base.config.layer_rope_theta[layer.self_attn.layer_idx]:
        return None
    pos = torch.arange(x.shape[1], device=DEV)[None].expand(x.shape[0], -1)
    return base.rotary_emb(x, pos)


def _grads(layer, fn, x, gy):
    lp = [p for p in layer.parameters() if p.requires_grad]
    h = x.detach().requires_grad_(True)
    y = fn(h)
    return [y.detach(), *torch.autograd.grad(y, [h, *lp], gy(y))]


def _ramp(y):
    return torch.linspace(-1, 1, y.numel(), device=DEV).view_as(y)


def _equal(a, b):
    return len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b))


def _eager(layer, h, pe, S):
    """The layer's own forward, on the input padded to 64-token chunks (as it replays)."""
    L = -(-S // 64) * 64
    pep = None if pe is None else tuple(F.pad(t, (0, 0, 0, L - S)) for t in pe)
    return getattr(layer, LG._ORIG)(F.pad(h, (0, 0, 0, L - S)), position_embeddings=pep,
                                    attention_mask=None)[:, :S]


@pytest.mark.parametrize("S", [64, 50, 100])
def test_the_rotary_layer_and_the_nope_layer_replay(model, S):
    _, base = model
    torch.manual_seed(S)
    x = torch.randn(1, S, H, device=DEV)
    for layer in base.layers:
        pe = _pe(base, layer, x)
        before = LG.stats().get("replay", 0)
        got = _grads(layer, lambda h: layer(h, position_embeddings=pe, attention_mask=None),
                     x, _ramp)
        assert LG.stats().get("replay", 0) == before + 1
        assert _equal(got, _grads(layer, lambda h: _eager(layer, h, pe, S), x, _ramp))
        assert _equal(_grads(layer, lambda h: layer(h, position_embeddings=pe,
                                                    attention_mask=None), x, _ramp), got)


def test_a_blocks_forwards_await_their_backwards(model):
    pm, base = model
    torch.manual_seed(1)
    x = torch.randn(1, 50, H, device=DEV)
    lp = [p for p in pm.parameters() if p.requires_grad]
    order = [base.layers[0], base.layers[1], base.layers[0], base.layers[1]]

    def chain(graphed):
        h0 = x.detach().requires_grad_(True)
        h = h0
        for layer in order:
            pe = _pe(base, layer, h)
            h = (layer(h, position_embeddings=pe, attention_mask=None) if graphed
                 else _eager(layer, h, pe, 50))
        return [h.detach(), *torch.autograd.grad(h, [h0, *lp], _ramp(h))]

    got = chain(True)
    assert _equal(got, chain(False))
    assert _equal(chain(True), got)


@pytest.mark.parametrize("S", [5, 50, 64, 100])
@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 5])
def test_kept_frozen_outputs_rematerialize_the_same_bits(model, S, ranks):
    """block-major's two passes of a layer (poros.core.fused.frozen_keep): the forward pass without
    gradients keeps its frozen outputs and its attention's (by rank: ``frozen_keep.mark``), the
    rematerialization reads them instead of computing them, and every gradient equals the one
    computed without the keep, bit for bit, on the rotary layer and the NoPE layer.
    Where only one of the two passes replays it computes its own: at a few rows an eager layer may
    take bitsandbytes' 4-bit kernel, in other bits than a graph's."""
    from poros.core.fused import frozen_keep

    pm, base = model
    torch.manual_seed(7 + S)
    x = torch.randn(1, S, H, device=DEV)
    keep = frozen_keep.FrozenKeep(0, pm)
    keep.resize(1 << 28, DEV)
    size = [2 * H + 4 * 8 * 16 + 4, 2 * 2 * 512, 2 * (2 * 256 + 2 * 128), 4 * (256 + 4), 2 * H]
    assert keep.size == [[(size[0], 0), (size[1], 0), (size[2], 0), (0, size[3]),
                          (size[4], 0)]] * 2
    keep.plan((S, 64))
    assert keep.first == [0] * 5
    keep.first[ranks:] = [keep.layers] * (5 - ranks)
    for layer in base.layers:
        pe = _pe(base, layer, x)

        def step():
            return _grads(layer, lambda h: layer(h, position_embeddings=pe, attention_mask=None),
                          x, _ramp)

        def forward(off=None):
            was, LG._St.off = LG._St.off, off
            with torch.no_grad(), keep.scope(0, "keep"):
                layer(x, position_embeddings=pe, attention_mask=None)
            LG._St.off = was

        for eager in (None, "forward", "use", "both"):
            route = "off" if eager in ("use", "both") else None
            LG._St.off = route
            want = step()
            LG._St.off = None
            keep.kept = keep.used = 0
            forward("off" if eager in ("forward", "both") else None)
            assert keep.kept == [7, 9, 13, 15, 16][ranks - 1] == len(keep.held)
            LG._St.off = route
            with keep.scope(0, "use"), fused.output_unused([layer]):
                got = step()
            LG._St.off = None
            assert keep.used == (0 if eager in ("forward", "use") else keep.kept)
            keep.clear()
            assert _equal(got[1:], want[1:])  # its output only roots the gradient


@pytest.mark.parametrize("S", [50, 64])
def test_a_kept_down_output_rematerializes_the_same_bits(installed, S):
    """Where a run does not take the two passes (poros.core.fused.down_keep): the forward pass
    without gradients keeps the down linear's frozen output, the rematerialization reads it instead
    of its GEMM; its output and every gradient equal those computed without the keep, bit for bit,
    on the graphed rotary layer and the eager NoPE layer."""
    from poros.core.fused import down_keep

    _, base = installed
    torch.manual_seed(7 + S)
    x = torch.randn(1, S, H, device=DEV)
    for layer in base.layers:
        pe = _pe(base, layer, x)

        def step():
            return _grads(layer, lambda h: layer(h, position_embeddings=pe, attention_mask=None),
                          x, _ramp)

        before = LG.stats().get("replay", 0)
        want = step()
        assert LG.stats().get("replay", 0) == before + (pe is not None)
        keep = down_keep.DownKeep(1 << 30)
        with torch.no_grad(), keep.scope(0, "keep"):
            layer(x, position_embeddings=pe, attention_mask=None)
        assert keep.kept == 1
        with keep.scope(0, "use"), fused.output_unused([layer]):
            got = step()
        assert keep.used == 1 and not keep.held
        assert _equal(got, want)


def test_a_nope_layer_is_not_graphed_where_bitsandbytes_takes_its_own_kernel(model, monkeypatch):
    _, base = model
    x = torch.randn(1, 64, H, device=DEV)
    monkeypatch.setattr(LG, "_own_kernel", lambda layer, rows: True)
    before = LG.stats().get("replay", 0)
    base.layers[1](x, position_embeddings=None, attention_mask=None)
    assert LG.stats().get("replay", 0) == before


@pytest.mark.parametrize("rows", [64, 128, 192, 1600])
def test_a_kept_output_is_the_linears_own(rows):
    """``linear_into`` gives bitsandbytes' own bytes at Muse Glimmer's widths, at a few rows (its
    4-bit kernel) and at many (its dequantized weight's GEMM), in an open block visit and out."""
    from poros.core.nf4_cache import DequantCache, linear_into

    torch.manual_seed(rows)
    lin = bnb.nn.Linear4bit(6656, 19968, bias=False, compute_dtype=torch.bfloat16,
                            quant_type="nf4", compress_statistics=True, device="meta")
    lin.weight = bnb.nn.Params4bit(torch.randn(19968, 6656, dtype=torch.bfloat16) * 0.02,
                                   requires_grad=False, quant_type="nf4",
                                   compress_statistics=True, module=lin)
    lin = lin.to(DEV)
    x, out = torch.randn(rows, 6656, dtype=torch.bfloat16, device=DEV), None
    cache = DequantCache(1 << 30)
    with torch.no_grad():
        want = lin(x)
        for scope in (cache.scope(), contextlib.nullcontext()):
            with scope:
                out = linear_into(lin, x, torch.empty_like(want))
                assert torch.equal(out, want) and torch.equal(lin(x), want)


@pytest.mark.parametrize("every_card", [False, True])
@pytest.mark.parametrize("S", [40, 64, 128, 192, 256])
def test_a_short_row_computes_the_same_with_and_without_graphs(wide, monkeypatch, S, every_card):
    """The rotary layer without its graph takes the replay's route (dequantize, ``F.linear``); the
    NoPE layer runs eagerly either way where bitsandbytes takes its own kernel. ``every_card``: as
    in test_layer_graphs."""
    if every_card:
        from bitsandbytes.backends.cuda import ops

        monkeypatch.setattr(ops, "_gemm_4bit_use_custom_fn", lambda *shape: True)
    _, base = wide
    torch.manual_seed(S)
    x = torch.randn(1, S, 1024, device=DEV)

    def both():
        out = []
        for layer in base.layers:
            pe = _pe(base, layer, x)

            def call(h):
                return layer(h, position_embeddings=pe, attention_mask=None)

            with torch.no_grad():
                out.append([call(x)])
            out.append(_grads(layer, call, x, _ramp))
        return out

    LG.clear()
    want = both()
    monkeypatch.setattr(LG, "budget", lambda device: 0)
    LG.clear()
    before = LG.stats().get("replay", 0)
    got = both()
    assert LG.stats().get("replay", 0) == before
    assert all(_equal(g, w) for g, w in zip(got, want))
