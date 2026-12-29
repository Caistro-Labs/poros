"""GPU tests for Muse Glimmer's fused decoder layer (poros/core/fused/glimmer.py) over a tiny
NF4 + LoRA MuseGlimmerTextModel: accuracy against ``_poros_orig_forward``, run-to-run bit-equal
determinism, fallback paths, and CUDA-graph capture."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
from torch import nn  # noqa: E402

bnb = pytest.importorskip("bitsandbytes")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
pytest.importorskip("triton")

if not hasattr(transformers, "MuseGlimmerTextConfig"):
    pytest.skip("transformers without MuseGlimmerTextConfig", allow_module_level=True)

from poros.core import fused  # noqa: E402
from poros.core.fused.glimmer import glimmer_layer_forward  # noqa: E402

DEV = torch.device("cuda")
H = 256


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    ref64 = ref.double()
    diff = (got.double() - ref64).pow(2).sum().sqrt()
    denom = ref64.pow(2).sum().sqrt().clamp_min(1e-12)
    return float(diff / denom)


def _pe(base, layer, x: torch.Tensor, broadcast_batch: bool = True):
    """What the model hands ``layer``: the rotary embedding, or None on a NoPE layer."""
    if not base.config.layer_rope_theta[layer.self_attn.layer_idx]:
        return None
    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    if not broadcast_batch:
        pos = pos.expand(x.shape[0], -1)
    return base.rotary_emb(x, pos)


@pytest.fixture(scope="module")
def model():
    from transformers.models.muse_glimmer import modeling_muse_glimmer as G

    torch.manual_seed(0)
    cfg = transformers.MuseGlimmerTextConfig(
        vocab_size=64,
        hidden_size=H,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=4096,
        attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    m = G.MuseGlimmerTextModel(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)

    def quantize(mod):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear):
                q = bnb.nn.Linear4bit(
                    ch.in_features, ch.out_features, bias=False,
                    compute_dtype=torch.bfloat16, quant_type="nf4",
                    compress_statistics=True, device="meta",
                )
                q.weight = bnb.nn.Params4bit(
                    ch.weight.data, requires_grad=False,
                    quant_type="nf4", compress_statistics=True, module=q,
                )
                setattr(mod, name, q)
            else:
                quantize(ch)

    quantize(m.layers)
    m = m.to(DEV)
    for p in m.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.float()
    pm = peft.get_peft_model(
        m,
        peft.LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear"),
    )
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)

    import os

    was = os.environ.get("POROS_PACK_MICRO_BATCHES")
    os.environ["POROS_PACK_MICRO_BATCHES"] = "1"  # pinned frozen GEMMs, as a packing run takes
    try:
        counts = fused.install(pm)
    finally:
        if was is None:
            os.environ.pop("POROS_PACK_MICRO_BATCHES")
        else:
            os.environ["POROS_PACK_MICRO_BATCHES"] = was
    assert (counts["linears"], counts["swiglu_mlps"], counts["qkv_groups"]) == (16, 2, 2)
    assert cfg.layer_rope_theta[0] and not cfg.layer_rope_theta[1]  # sliding + RoPE, full NoPE
    for layer in m.layers:
        assert getattr(vars(layer).get("forward"), "__func__", None) is glimmer_layer_forward
        assert "_poros_orig_forward" in vars(layer)

    yield pm, m
    fused.uninstall(pm)


def _run_layer(pm, fn, x_base: torch.Tensor, dy: torch.Tensor, pe, layer):
    pm.zero_grad(set_to_none=True)
    x = x_base.detach().clone().requires_grad_(True)
    y = fn(x, position_embeddings=pe)
    assert isinstance(y, torch.Tensor)
    y.backward(dy)
    grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.requires_grad}
    return y.detach().clone(), x.grad.detach().clone(), grads


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("B,S,bc1", [(1, 64, True), (2, 37, True), (2, 37, False)])
def test_fused_layer_matches_orig(model, monkeypatch, layer_idx: int, B: int, S: int, bc1: bool):
    """Outputs and all gradients match ``_poros_orig_forward`` within fp32 rounding amplified by
    bf16 casts into the frozen NF4 GEMMs (relative L2 < 1e-3 on outputs, < 1e-2 on grads)."""
    pm, m = model
    layer = m.layers[layer_idx]

    torch.manual_seed(1000 + 10 * layer_idx + S + int(bc1))
    x_base = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    pe = _pe(m, layer, x_base, broadcast_batch=bc1)

    orig = layer._poros_orig_forward
    fallback_calls = []

    def _spy(*args, **kwargs):
        fallback_calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(layer, "_poros_orig_forward", _spy)
    y_fused, dx_fused, g_fused = _run_layer(pm, layer, x_base, dy, pe, layer)
    assert not fallback_calls, "fused path unexpectedly fell back"

    y_orig, dx_orig, g_orig = _run_layer(pm, orig, x_base, dy, pe, layer)

    out_err = _rel_l2(y_fused, y_orig)
    assert out_err < 1e-3, f"layer {layer_idx} output rel L2 {out_err:.3e} >= 1e-3"
    dx_err = _rel_l2(dx_fused, dx_orig)
    assert dx_err < 1e-2, f"layer {layer_idx} dx rel L2 {dx_err:.3e} >= 1e-2"

    assert len(g_fused) == 16  # 8 LoRA linears * (A, B)
    assert set(g_fused) == set(g_orig)
    for name in g_fused:
        err = _rel_l2(g_fused[name], g_orig[name])
        assert err < 1e-2, f"layer {layer_idx} {name} grad rel L2 {err:.3e} >= 1e-2"


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_a_right_padded_batch_runs_unmasked_and_its_rows_match(model, layer_idx: int):
    """A right-padded micro-batch's mask, tagged by layer_graphs.tag_rows: the fused layer runs it
    unmasked; every real position's output and the gradients (the padding's output gradient zero,
    as the loss gives it) match the layer's own masked forward to the same rounding as above."""
    from transformers.masking_utils import create_causal_mask

    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer = m.layers[layer_idx]
    rows = (37, 20)
    torch.manual_seed(300 + layer_idx)
    x = torch.randn(2, 37, H, device=DEV)
    pad = torch.arange(37, device=DEV)[None, :] < torch.tensor(rows, device=DEV)[:, None]
    dy = torch.randn(2, 37, H, device=DEV) * pad[..., None]
    pe = _pe(m, layer, x, broadcast_batch=False)
    mask = create_causal_mask(config=m.config, inputs_embeds=x, attention_mask=pad.long(),
                              past_key_values=None,
                              position_ids=torch.arange(37, device=DEV)[None].expand(2, -1))
    LG.tag_rows(mask, pad)

    def fused(h, position_embeddings):
        return layer(h, position_embeddings=position_embeddings, attention_mask=mask)

    def own(h, position_embeddings):
        return layer._poros_orig_forward(h, position_embeddings=position_embeddings,
                                         attention_mask=mask)

    y, dx, g = _run_layer(pm, fused, x, dy, pe, layer)
    y0, dx0, g0 = _run_layer(pm, own, x, dy, pe, layer)
    real = pad[..., None]
    assert _rel_l2(y * real, y0 * real) < 1e-3
    assert _rel_l2(dx * real, dx0 * real) < 1e-2
    for name in g:
        assert _rel_l2(g[name], g0[name]) < 1e-2, name


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("bc1", [True, False])
def test_packed_right_padded_batch_matches_unpadded_rows(
    model, monkeypatch, layer_idx: int, bc1: bool,
):
    """A 3-row right-padded micro-batch (lengths 37, 20, 5) runs packed through the fused layer:
    padded outputs and input grads are zero, real outputs and input grads match each row run alone
    unpadded through the fused layer, and LoRA grads match the sum across rows. Within 3e-2: the
    same row in a micro-batch of another row count takes other cuBLAS kernels, whose bf16 outputs
    round otherwise (a row of 20 tokens alone against twice in one micro-batch: 1.1e-2 here)."""
    from transformers.masking_utils import create_causal_mask

    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer = m.layers[layer_idx]
    rows = (37, 20, 5)
    B, S = len(rows), max(rows)

    torch.manual_seed(500 + 10 * layer_idx + int(bc1))
    x = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    pad = torch.arange(S, device=DEV)[None, :] < torch.tensor(rows, device=DEV)[:, None]
    pe = _pe(m, layer, x, broadcast_batch=bc1)
    mask = create_causal_mask(
        config=m.config, inputs_embeds=x, attention_mask=pad.long(),
        past_key_values=None,
        position_ids=torch.arange(S, device=DEV)[None].expand(B, -1),
    )
    LG.tag_rows(mask, pad)
    assert getattr(mask, "_poros_lg_rows", None) == rows

    orig = layer._poros_orig_forward
    fallback_calls = []

    def _spy(*args, **kwargs):
        fallback_calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(layer, "_poros_orig_forward", _spy)

    def packed_fn(h, position_embeddings):
        return layer(h, position_embeddings=position_embeddings, attention_mask=mask)

    y_pack, dx_pack, g_pack = _run_layer(pm, packed_fn, x, dy, pe, layer)
    assert not fallback_calls, "packed path unexpectedly fell back"

    g_rows = []
    for r, n in enumerate(rows):
        if n < S:
            assert torch.all(y_pack[r, n:] == 0)
            assert torch.all(dx_pack[r, n:] == 0)
        pe_r = None
        if pe is not None:
            i = r if pe[0].shape[0] > 1 else 0
            pe_r = (pe[0][i : i + 1, :n].contiguous(), pe[1][i : i + 1, :n].contiguous())
        y_r, dx_r, g_r = _run_layer(
            pm, layer, x[r : r + 1, :n], dy[r : r + 1, :n], pe_r, layer,
        )
        assert _rel_l2(y_pack[r : r + 1, :n], y_r) < 3e-2, f"layer {layer_idx} row {r} out"
        assert _rel_l2(dx_pack[r : r + 1, :n], dx_r) < 3e-2, f"layer {layer_idx} row {r} dx"
        g_rows.append(g_r)
    assert not fallback_calls, "unpadded single-row path unexpectedly fell back"

    assert len(g_pack) == 16
    for name in g_pack:
        g_ref = torch.stack([gr[name] for gr in g_rows], dim=0).sum(dim=0)
        assert _rel_l2(g_pack[name], g_ref) < 3e-2, f"layer {layer_idx} {name}"


@pytest.mark.parametrize("layer_idx", [0, 1])
@pytest.mark.parametrize("bc1", [True, False])
def test_packed_micro_batches_are_each_micro_batch_alone_bit_for_bit(
    model, layer_idx: int, bc1: bool,
):
    """One-row micro-batches (lengths 37, 20, 5) packed as block_major._pack packs them: every
    output and input grad row is the bits of its micro-batch run alone, and each LoRA grad the bits
    of the micro-batches' grads added in order (block_major._accumulate's sums)."""
    from transformers.masking_utils import create_causal_mask

    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer = m.layers[layer_idx]
    assert fused.fixed_gemms(layer)
    rows = (37, 20, 5)
    B, S = len(rows), max(rows)
    torch.manual_seed(700 + 10 * layer_idx + int(bc1))
    x = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    pad = torch.arange(S, device=DEV)[None, :] < torch.tensor(rows, device=DEV)[:, None]
    setattr(pad, LG.MICRO_BATCHES, True)
    pe = _pe(m, layer, x, broadcast_batch=bc1)
    mask = create_causal_mask(
        config=m.config, inputs_embeds=x, attention_mask=pad.long(), past_key_values=None,
        position_ids=torch.arange(S, device=DEV)[None].expand(B, -1),
    )
    LG.tag_rows(mask, pad)
    assert getattr(mask, LG.MICRO_BATCHES) is True

    def packed_fn(h, position_embeddings):
        return layer(h, position_embeddings=position_embeddings, attention_mask=mask)

    y_pack, dx_pack, g_pack = _run_layer(pm, packed_fn, x, dy, pe, layer)
    acc = None
    for r, n in enumerate(rows):
        pe_r = None
        if pe is not None:
            i = r if pe[0].shape[0] > 1 else 0
            pe_r = (pe[0][i : i + 1, :n].contiguous(), pe[1][i : i + 1, :n].contiguous())
        y_r, dx_r, g_r = _run_layer(pm, layer, x[r : r + 1, :n], dy[r : r + 1, :n], pe_r, layer)
        assert torch.equal(y_pack[r : r + 1, :n], y_r), f"layer {layer_idx} row {r} out"
        assert torch.equal(dx_pack[r : r + 1, :n], dx_r), f"layer {layer_idx} row {r} dx"
        assert torch.all(y_pack[r, n:] == 0) and torch.all(dx_pack[r, n:] == 0)
        acc = g_r if acc is None else {k: acc[k].add_(g_r[k]) for k in acc}
    assert len(g_pack) == 16
    for name in g_pack:
        assert torch.equal(g_pack[name], acc[name]), f"layer {layer_idx} {name}"


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_packed_right_padded_batch_deterministic(model, monkeypatch, layer_idx: int):
    """Two runs of a 3-row right-padded micro-batch through the packed path are bit-equal
    (exercising both cold and cached packed RoPE tables) and zero at padded positions."""
    from transformers.masking_utils import create_causal_mask

    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer = m.layers[layer_idx]
    rows = (37, 20, 5)
    B, S = len(rows), max(rows)

    torch.manual_seed(600 + layer_idx)
    x = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    pad = torch.arange(S, device=DEV)[None, :] < torch.tensor(rows, device=DEV)[:, None]
    pe = _pe(m, layer, x, broadcast_batch=False)
    mask = create_causal_mask(
        config=m.config, inputs_embeds=x, attention_mask=pad.long(),
        past_key_values=None,
        position_ids=torch.arange(S, device=DEV)[None].expand(B, -1),
    )
    LG.tag_rows(mask, pad)
    assert getattr(mask, "_poros_lg_rows", None) == rows

    orig = layer._poros_orig_forward
    fallback_calls = []

    def _spy(*args, **kwargs):
        fallback_calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(layer, "_poros_orig_forward", _spy)

    def packed_fn(h, position_embeddings):
        return layer(h, position_embeddings=position_embeddings, attention_mask=mask)

    y1, dx1, g1 = _run_layer(pm, packed_fn, x, dy, pe, layer)
    y2, dx2, g2 = _run_layer(pm, packed_fn, x, dy, pe, layer)
    assert not fallback_calls, "packed path unexpectedly fell back"

    for r, n in enumerate(rows):
        if n < S:
            assert torch.all(y1[r, n:] == 0)
            assert torch.all(dx1[r, n:] == 0)
    assert torch.equal(y1, y2)
    assert torch.equal(dx1, dx2)
    for name in g1:
        assert torch.equal(g1[name], g2[name]), name


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_fused_layer_deterministic(model, layer_idx: int):
    pm, m = model
    layer = m.layers[layer_idx]
    torch.manual_seed(200 + layer_idx)
    x_base = torch.randn(2, 37, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(2, 37, H, device=DEV, dtype=torch.float32)
    pe = _pe(m, layer, x_base, broadcast_batch=True)

    y1, dx1, g1 = _run_layer(pm, layer, x_base, dy, pe, layer)
    y2, dx2, g2 = _run_layer(pm, layer, x_base, dy, pe, layer)

    assert torch.equal(y1, y2)
    assert torch.equal(dx1, dx2)
    for name in g1:
        assert torch.equal(g1[name], g2[name]), name


def test_each_row_of_a_micro_batch_takes_its_own_window_and_precision(model, monkeypatch):
    """precision: fast beside a row past the window (which runs at full precision): a row computes
    as it does alone."""
    from poros.core.fused import attn32
    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer = m.layers[0]
    monkeypatch.setattr(layer.self_attn, "sliding_window", 40)
    monkeypatch.setattr(attn32, "PRODUCTS", [1])
    took, attention = [], attn32.attention
    monkeypatch.setattr(attn32, "attention", lambda *a, **k: (
        took.append((k.get("products", 3), k.get("window"))), attention(*a, **k))[1])
    torch.manual_seed(77)
    x = torch.randn(2, 90, H, device=DEV)
    real = torch.arange(90, device=DEV)[None] < torch.tensor([37, 90], device=DEV)[:, None]
    mask = torch.zeros(2, 1, 90, 90, device=DEV)
    LG.tag_rows(mask, real)
    with torch.no_grad():
        layer(x, position_embeddings=_pe(m, layer, x), attention_mask=mask)
    assert took == [(1, None), (3, 40)]


def test_fused_layer_fallbacks(model, monkeypatch):
    """A mask, or a call longer than the sliding window that names no rows, take the layer's own
    forward."""
    pm, m = model
    layer = m.layers[0]
    torch.manual_seed(300)
    B, S = 1, 37
    x_base = torch.randn(B, S, H, device=DEV, dtype=torch.float32)
    pe = _pe(m, layer, x_base, broadcast_batch=True)
    mask = torch.triu(torch.full((1, 1, S, S), float("-inf"), device=DEV, dtype=torch.float32), 1)

    orig = layer._poros_orig_forward
    calls = []

    def _spy(*args, **kwargs):
        calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(layer, "_poros_orig_forward", _spy)

    with torch.no_grad():
        y_got = layer(x_base, position_embeddings=pe, attention_mask=mask)
        y_ref = orig(x_base, position_embeddings=pe, attention_mask=mask)
    assert len(calls) == 1
    assert torch.equal(y_got, y_ref)

    calls.clear()
    monkeypatch.setattr(layer.self_attn, "sliding_window", 16)
    with torch.no_grad():
        y_got = layer(x_base, position_embeddings=pe)
        y_ref = orig(x_base, position_embeddings=pe)
    assert len(calls) == 1
    assert torch.equal(y_got, y_ref)


@pytest.mark.parametrize("layer_idx", [0, 1])
def test_fused_layer_cuda_graph_capturable(model, layer_idx: int):
    pm, m = model
    layer = m.layers[layer_idx]
    torch.manual_seed(400 + layer_idx)
    x_in = torch.randn(1, 32, H, device=DEV, dtype=torch.float32)
    dy = torch.randn(1, 32, H, device=DEV, dtype=torch.float32)
    pe = _pe(m, layer, x_in, broadcast_batch=True)

    ref_y, ref_dx, ref_grads = _run_layer(pm, layer, x_in, dy, pe, layer)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    x_stat = x_in.clone().requires_grad_(True)
    with torch.cuda.stream(stream):
        for _ in range(2):
            pm.zero_grad(set_to_none=False)
            if x_stat.grad is not None:
                x_stat.grad.zero_()
            y_w = layer(x_stat, position_embeddings=pe)
            y_w.backward(dy)
    torch.cuda.current_stream().wait_stream(stream)

    pm.zero_grad(set_to_none=False)
    x_stat.grad.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y_cap = layer(x_stat, position_embeddings=pe)
        y_cap.backward(dy)

    pm.zero_grad(set_to_none=False)
    x_stat.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(y_cap, ref_y)
    assert torch.equal(x_stat.grad, ref_dx)
    for name, p in layer.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, ref_grads[name]), name

    del graph
    pm.zero_grad(set_to_none=True)


@pytest.mark.parametrize("lengths", [(100,), (100, 100), (100, 61, 23)])
def test_rows_past_the_window_match_the_model_without_its_mask(model, monkeypatch, lengths):
    """A sliding layer's rows longer than its window (whole, or right-padded): attn32's own window
    against transformers' layer under its sliding mask."""
    from transformers.masking_utils import create_sliding_window_causal_mask

    from poros.core.fused import layer_graphs as LG

    pm, m = model
    layer, window = m.layers[0], 40
    monkeypatch.setattr(layer.self_attn, "sliding_window", window)
    monkeypatch.setattr(m.config, "sliding_window", window)
    B, S = len(lengths), max(lengths)
    torch.manual_seed(900 + B)
    x = torch.randn(B, S, H, device=DEV)
    real = torch.arange(S, device=DEV)[None] < torch.tensor(lengths, device=DEV)[:, None]
    dy = torch.randn(B, S, H, device=DEV) * real[..., None]
    pe = _pe(m, layer, x)
    whole = all(n == S for n in lengths)
    mask = create_sliding_window_causal_mask(
        config=m.config, inputs_embeds=x, attention_mask=None if whole else real.long(),
        past_key_values=None, position_ids=torch.arange(S, device=DEV)[None].expand(B, -1))
    want = _run_layer(pm, lambda h, position_embeddings: layer._poros_orig_forward(
        h, position_embeddings=position_embeddings, attention_mask=mask), x, dy, pe, layer)
    LG.tag_whole(mask, B, S) if whole else LG.tag_rows(mask, real)
    calls = []
    orig = layer._poros_orig_forward
    monkeypatch.setattr(layer, "_poros_orig_forward",
                        lambda *a, **k: calls.append(1) or orig(*a, **k))

    def fused_fn(h, position_embeddings):
        return layer(h, position_embeddings=position_embeddings, attention_mask=mask)

    got = _run_layer(pm, fused_fn, x, dy, pe, layer)
    assert not calls  # no fallback to the masked layer
    keep = real[..., None]
    assert _rel_l2(got[0] * keep, want[0] * keep) < 1e-2
    assert _rel_l2(got[1] * keep, want[1] * keep) < 1e-2
    for name in got[2]:
        assert _rel_l2(got[2][name], want[2][name]) < 1e-2, name
    again = _run_layer(pm, fused_fn, x, dy, pe, layer)
    assert torch.equal(got[0], again[0]) and torch.equal(got[1], again[1])
