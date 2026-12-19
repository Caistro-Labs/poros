"""Whole-layer CUDA graphs of a dense Qwen3.5 decoder layer (poros.core.fused.layer_graphs) on a
small NF4 + LoRA model under the fused compute: a replay is the eager layer bit for bit on the
input padded to its 64-token shape (on that shape itself where no padding is needed), reruns are
bitwise, several forwards may await their backwards, and what a graph does not serve runs eagerly.
"""

from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
bnb = pytest.importorskip("bitsandbytes")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

from poros.core import fused  # noqa: E402
from poros.core.fused import layer_graphs as LG  # noqa: E402

DEV = torch.device("cuda")
H = 256


def _model(layer_types=("linear_attention", "full_attention"), dtype=torch.bfloat16):
    from transformers.models.qwen3_5 import configuration_qwen3_5 as C
    from transformers.models.qwen3_5 import modeling_qwen3_5 as Q

    torch.manual_seed(0)
    cfg = C.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=H, intermediate_size=512, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64, linear_key_head_dim=32,
        linear_value_head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=list(layer_types), attn_output_gate=True,
        partial_rotary_factor=0.25, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    m = Q.Qwen3_5ForCausalLM(cfg).to(torch.bfloat16)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.05)

    def quantize(mod):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and name != "lm_head":
                q = bnb.nn.Linear4bit(ch.in_features, ch.out_features, bias=False,
                                      compute_dtype=dtype, quant_type="nf4",
                                      compress_statistics=True, device="meta")
                q.weight = bnb.nn.Params4bit(ch.weight.data, requires_grad=False,
                                             quant_type="nf4", compress_statistics=True,
                                             module=q)
                setattr(mod, name, q)
            else:
                quantize(ch)

    quantize(m.model.layers)
    m = m.to(DEV)
    for p in m.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.float()
    names = sorted({n.split(".")[-1] for n, mm in m.model.layers.named_modules()
                    if isinstance(mm, bnb.nn.Linear4bit)})
    pm = peft.get_peft_model(m, peft.LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0,
                                                target_modules=names))
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    counts = fused.install(pm)
    if "full_attention" in layer_types and dtype == torch.bfloat16:
        assert (counts["linears"], counts["swiglu_mlps"], counts["qkv_groups"]) == (15, 2, 1)
    assert LG.install(pm) == 2
    return pm, pm.get_base_model().model


@pytest.fixture(scope="module")
def model():
    pm, base = _model()
    yield pm, base
    fused.uninstall(pm)


def _inputs(base, S, B=1, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(B, S, H, device=DEV)
    pos = torch.arange(S, device=DEV)[None].expand(B, S)
    return x, base.rotary_emb(x, pos)


def _run(layer, x, pe, graphed, grad=True):
    fn = layer if graphed else getattr(layer, LG._ORIG)
    lp = [p for p in layer.parameters() if p.requires_grad]
    if not grad:
        with torch.no_grad():
            return [fn(x, position_embeddings=pe, attention_mask=None)]
    h = x.detach().requires_grad_(True)
    y = fn(h, position_embeddings=pe, attention_mask=None)
    gy = torch.linspace(-1, 1, y.numel(), device=DEV).view_as(y)
    return [y.detach(), *torch.autograd.grad(y, [h, *lp], gy)]


def _eager_padded(layer, x, pe, grad=True):
    """The eager layer on the input padded with zeros to whole 64-token chunks, cut back."""
    S = x.shape[1]
    L = -(-S // 64) * 64
    xp = F.pad(x, (0, 0, 0, L - S))
    pep = tuple(F.pad(t, (0, 0, 0, L - S)) for t in pe)
    fn = getattr(layer, LG._ORIG)
    lp = [p for p in layer.parameters() if p.requires_grad]
    if not grad:
        with torch.no_grad():
            return [fn(xp, position_embeddings=pep, attention_mask=None)[:, :S]]
    h = xp.detach().requires_grad_(True)
    y = fn(h, position_embeddings=pep, attention_mask=None)
    gy = torch.zeros_like(y)
    gy[:, :S] = torch.linspace(-1, 1, x.numel(), device=DEV).view_as(x)
    g = torch.autograd.grad(y, [h, *lp], gy)
    return [y[:, :S].detach(), g[0][:, :S], *g[1:]]


def _equal(a, b):
    return len(a) == len(b) and all(torch.equal(u, v) for u, v in zip(a, b))


@pytest.mark.parametrize("S", [64, 128])
def test_a_replay_is_the_eager_layer_bit_for_bit_where_no_padding_is_needed(model, S):
    _, base = model
    x, pe = _inputs(base, S)
    for layer in base.layers:
        assert _equal(_run(layer, x, pe, True), _run(layer, x, pe, False))
        assert _equal(_run(layer, x, pe, True, grad=False), _run(layer, x, pe, False, grad=False))


@pytest.mark.parametrize("S", [50, 100, 37])
def test_a_padded_replay_is_the_eager_layer_on_the_padded_input_and_reruns_bitwise(model, S):
    _, base = model
    _run(base.layers[0], *_inputs(base, -(-S // 64) * 64, seed=1), True)  # a longer call first
    x, pe = _inputs(base, S)
    for layer in base.layers:
        got = _run(layer, x, pe, True)
        assert _equal(got, _eager_padded(layer, x, pe))
        assert _equal(_run(layer, x, pe, True), got)
        assert _equal(_run(layer, x, pe, True, grad=False), _eager_padded(layer, x, pe, False))


def test_several_forwards_await_their_backwards(model):
    """A block's forward (each kind twice) then its backward: as the eager layers on inputs
    padded at each layer, bit for bit."""
    pm, base = model
    x, pe = _inputs(base, 50)
    order = [base.layers[0], base.layers[1], base.layers[0], base.layers[1]]
    lp = [p for p in pm.parameters() if p.requires_grad]

    def chain(graphed):
        h0 = x.detach().requires_grad_(True)
        h = h0
        for layer in order:
            if graphed:
                h = layer(h, position_embeddings=pe, attention_mask=None)
            else:
                L = 64
                hp = F.pad(h, (0, 0, 0, L - h.shape[1]))
                pep = tuple(F.pad(t, (0, 0, 0, L - h.shape[1])) for t in pe)
                h = getattr(layer, LG._ORIG)(hp, position_embeddings=pep,
                                             attention_mask=None)[:, :x.shape[1]]
        gy = torch.linspace(-1, 1, h.numel(), device=DEV).view_as(h)
        return [h.detach(), *torch.autograd.grad(h, [h0, *lp], gy)]

    before = LG.stats().get("replay", 0)
    got = chain(True)
    assert LG.stats()["replay"] - before == 4
    assert _equal(got, chain(False))
    assert _equal(chain(True), got)


def test_what_a_graph_does_not_serve_runs_eagerly(model):
    _, base = model
    x, pe = _inputs(base, 50)
    layer = base.layers[0]
    before = dict(LG.stats())
    mask = torch.ones(1, 50, device=DEV, dtype=torch.long)
    with torch.no_grad():
        want = getattr(layer, LG._ORIG)(x, position_embeddings=pe, attention_mask=mask)
        got = layer(x, position_embeddings=pe, attention_mask=mask)
    assert torch.equal(got, want)
    assert LG.stats().get("eager:mask or cache", 0) == before.get("eager:mask or cache", 0) + 1
    long_x, long_pe = _inputs(base, LG.MAX_TOKENS + 1)
    with torch.no_grad():
        layer(long_x, position_embeddings=long_pe, attention_mask=None)
    assert LG.stats().get("eager:long", 0) == before.get("eager:long", 0) + 1


def test_a_call_past_the_budget_runs_on_the_padded_input(model, monkeypatch):
    """Whether a call replays depends on memory (the budget, free instances): one that runs
    eagerly instead computes the replay's values, bit for bit."""
    _, base = model
    x, pe = _inputs(base, 50, seed=3)
    want = [_run(layer, x, pe, True) for layer in base.layers]
    monkeypatch.setattr(LG, "budget", lambda device: 0)
    LG.clear()
    before = LG.stats().get("eager:budget", 0)
    for layer, w in zip(base.layers, want):
        assert _equal(_run(layer, x, pe, True), w)
    assert LG.stats()["eager:budget"] > before


def test_the_sequential_paths_checkpointed_call_computes_the_replay(model):
    """Under a non-reentrant checkpoint (saved-tensor hooks: the sequential path) a layer runs
    eagerly on the padded input: the replay's output and gradients, bit for bit."""
    from torch.utils.checkpoint import checkpoint

    _, base = model
    x, pe = _inputs(base, 50, seed=4)
    for layer in base.layers:
        want = _run(layer, x, pe, True)
        lp = [p for p in layer.parameters() if p.requires_grad]
        h = x.detach().requires_grad_(True)
        y = checkpoint(lambda t: layer(t, position_embeddings=pe, attention_mask=None), h,
                       use_reentrant=False)
        gy = torch.linspace(-1, 1, y.numel(), device=DEV).view_as(y)
        assert _equal([y.detach(), *torch.autograd.grad(y, [h, *lp], gy)], want)


def test_a_graph_captured_for_a_recompute_whose_output_is_unused_serves_every_call(model):
    """The first call of a shape inside ``fused.output_unused`` (a block's last layer in its
    recompute, the MLP's down GEMM skipped eagerly) captures the whole layer: a later call of
    that shape gets the eager layer's output and gradients, and the skipping call its gradients."""
    _, base = model
    LG.clear()
    x, pe = _inputs(base, 50, seed=5)
    for layer in base.layers:
        want = _eager_padded(layer, x, pe)
        with fused.output_unused([layer]):
            got = _run(layer, x, pe, True)
        assert _equal(got[1:], want[1:])
        assert _equal(_run(layer, x, pe, True), want)


def test_a_recompute_whose_output_only_roots_the_gradient_replays_both_passes_at_once(model):
    """Inside ``fused.output_unused`` a layer's forward and backward are one graph, replayed at
    the backward: the eager layer's gradients on the padded input, bit for bit, at its capture
    and at its replays."""
    _, base = model
    LG.clear()
    x, pe = _inputs(base, 50, seed=6)
    for layer in base.layers:
        want = _eager_padded(layer, x, pe)
        for _ in range(2):
            before = LG.stats().get("whole", 0)
            with fused.output_unused([layer]):
                got = _run(layer, x, pe, True)
            assert LG.stats()["whole"] == before + 1
            assert _equal(got[1:], want[1:])


def test_a_block_whose_last_layer_takes_both_passes_at_once(model):
    """A block's recompute (layer 0 replayed awaiting its backward, layer 1 inside
    ``fused.output_unused``) and its backward, twice (the second with every graph captured):
    the eager layers' gradients on inputs padded at each layer, bit for bit."""
    pm, base = model
    LG.clear()
    x, pe = _inputs(base, 50, seed=7)
    lp = [p for p in pm.parameters() if p.requires_grad]

    def chain(graphed):
        h0 = x.detach().requires_grad_(True)
        h = h0
        for i, layer in enumerate(base.layers):
            scope = fused.output_unused([layer]) if i == 1 else contextlib.nullcontext()
            with scope:
                if graphed:
                    h = layer(h, position_embeddings=pe, attention_mask=None)
                else:
                    hp = F.pad(h, (0, 0, 0, 14))
                    pep = tuple(F.pad(t, (0, 0, 0, 14)) for t in pe)
                    h = getattr(layer, LG._ORIG)(hp, position_embeddings=pep,
                                                 attention_mask=None)[:, :50]
        gy = torch.linspace(-1, 1, h.numel(), device=DEV).view_as(h)
        return list(torch.autograd.grad(h, [h0, *lp], gy, allow_unused=True))

    want = chain(False)
    for _ in range(2):
        got = chain(True)
        assert len(got) == len(want) and all(
            (a is None and b is None) or torch.equal(a, b) for a, b in zip(got, want))


def test_a_layer_replayed_again_keeps_its_dequantized_weights(model):
    """The same layer replayed twice in a row (a one-layer block's micro-batches) dequantizes its
    weights once; another layer's replay in between dequantizes again; the values never change."""
    _, base = model
    LG.clear()
    x, pe = _inputs(base, 50, seed=8)
    l0, l1 = base.layers
    first = _run(l0, x, pe, True, grad=False)
    kept = LG.stats().get("slab kept", 0)
    assert _equal(_run(l0, x, pe, True, grad=False), first)
    assert LG.stats()["slab kept"] == kept + 1
    _run(l1, x, pe, True, grad=False)
    kept = LG.stats()["slab kept"]
    assert _equal(_run(l0, x, pe, True, grad=False), first)
    assert LG.stats()["slab kept"] == kept


def _right_padded(base, rows, seed=9):
    """A micro-batch of len(rows) rows right-padded to the longest, its 2-D mask tagged."""
    x, pe = _inputs(base, max(rows), B=len(rows), seed=seed)
    mask = torch.arange(max(rows), device=DEV)[None, :] < torch.tensor(rows, device=DEV)[:, None]
    LG.tag_rows(mask, mask)
    return x, pe, mask


def test_a_right_padded_micro_batch_runs_row_by_row(model):
    """A layer called with a tagged right-padding mask runs each row alone: a row's output and
    gradient are its own one-row call's, bit for bit; the padding's outputs are zeros; the LoRA
    gradients are the rows' sum. Against the eager layer on the masked micro-batch: rounding."""
    _, base = model
    LG.clear()  # each row shape captured inside the call, the earlier rows' graphs alive
    rows = (50, 100, 37)
    x, pe, mask = _right_padded(base, rows)
    assert getattr(mask, LG._ROWS) == rows
    for layer in base.layers:
        lp = [p for p in layer.parameters() if p.requires_grad]
        h = x.detach().requires_grad_(True)
        for unused in (False, True):
            def scope():
                return fused.output_unused([layer]) if unused else contextlib.nullcontext()

            with scope():
                y = layer(h, position_embeddings=pe, attention_mask=mask)
            gy = torch.linspace(-1, 1, y.numel(), device=DEV).view_as(y)
            got = torch.autograd.grad(y, [h, *lp], gy)
            lora = [torch.zeros_like(p) for p in lp]
            for r, n in enumerate(rows):
                xr = x[r:r + 1, :n]
                per = (pe[0][r:r + 1, :n], pe[1][r:r + 1, :n])
                hr = xr.detach().requires_grad_(True)
                with scope():
                    yr = layer(hr, position_embeddings=per, attention_mask=None)
                gr = torch.autograd.grad(yr, [hr, *lp], gy[r:r + 1, :n])
                if not unused:
                    assert torch.equal(y[r:r + 1, :n], yr)
                    assert not y[r, n:].any()
                assert torch.equal(got[0][r:r + 1, :n], gr[0]) and not got[0][r, n:].any()
                lora = [a + b for a, b in zip(lora, gr[1:])]
            for a, b in zip(got[1:], lora):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        # the eager layer on the masked micro-batch: its real positions, to the bf16 rounding of
        # the frozen outputs (bitsandbytes' own NF4 GEMM there, the slab's cuBLAS GEMM here)
        if hasattr(layer, "self_attn"):
            S = max(rows)
            causal = torch.ones(S, S, dtype=torch.bool, device=DEV).tril()
            m4 = (causal[None] & mask[:, None, :])[:, None]
        else:
            m4 = mask
        with torch.no_grad():
            want = getattr(layer, LG._ORIG)(x, position_embeddings=pe, attention_mask=m4)
            want = want[0] if isinstance(want, tuple) else want
            y = layer(x, position_embeddings=pe, attention_mask=mask)
        for r, n in enumerate(rows):
            torch.testing.assert_close(y[r, :n], want[r, :n], rtol=2e-2, atol=2e-2)


def test_only_right_padding_is_tagged(model):
    _, base = model
    left = torch.tensor([[0, 1, 1], [1, 1, 1]], dtype=torch.bool, device=DEV)
    LG.tag_rows({"a": left}, left)
    assert not hasattr(left, LG._ROWS)
    right = torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool, device=DEV)
    m4 = torch.ones(2, 1, 3, 3, dtype=torch.bool, device=DEV)
    LG.tag_rows({"a": right, "b": m4, "c": None}, right)
    assert getattr(right, LG._ROWS) == (2, 3) and getattr(m4, LG._ROWS) == (2, 3)


def test_switched_off_nothing_is_installed_and_uninstall_restores(monkeypatch):
    class Qwen3_5DecoderLayer(nn.Module):
        def forward(self, x, **kw):
            return x

    m = nn.Sequential(Qwen3_5DecoderLayer())
    monkeypatch.setenv(LG.ENV, "0")
    assert LG.install(m) == 0 and "forward" not in vars(m[0])
    monkeypatch.delenv(LG.ENV)
    assert LG.install(m) == 1 and "forward" in vars(m[0])
    LG.uninstall(m)
    assert "forward" not in vars(m[0]) and LG._ORIG not in vars(m[0])


def test_a_sequential_call_allocates_no_slab(model):
    """The sequential path's checkpointed call runs eagerly: it takes no kind's dequantized slab
    (about 0.7 GiB at the 27B's widths)."""
    from torch.utils.checkpoint import checkpoint

    _, base = model
    LG.clear()
    x, pe = _inputs(base, 50, seed=10)
    h = x.detach().requires_grad_(True)
    layer = base.layers[0]
    y = checkpoint(lambda t: layer(t, position_embeddings=pe, attention_mask=None), h,
                   use_reentrant=False)
    y.sum().backward()
    assert not LG._St.slab and not LG._St.kinds


def test_an_fp16_layer_runs_eagerly():
    """NF4 weights computing in fp16: the slab and its GEMMs are bf16, so no graph serves the
    layer; it runs its own forward."""
    pm, base = _model(dtype=torch.float16)
    try:
        x, pe = _inputs(base, 64)
        for layer in base.layers:
            assert _equal(_run(layer, x, pe, True), _run(layer, x, pe, False))
        assert LG.stats().get("eager:layer", 0) > 0
    finally:
        fused.uninstall(pm)


def test_a_block_of_kernel_gated_deltanets_replays_the_eager_bits():
    """A block-major recompute (``keeping_forward``) of two Gated DeltaNet layers on the kernel:
    their graphs (one kind, one shape: two instances in the shared pool) and backwards give the
    eager layers' gradients bit for bit. The kernel's forward keeps no workspace in a capture: its
    captured backward would free it to the pool, where the second layer's capture may take it
    while the first layer's backward still waits to read it."""
    from poros.core import linear_attention as la

    LG.clear()
    pm, base = _model(layer_types=("linear_attention", "linear_attention"))
    try:
        assert la.install(pm, "kernel", level="rule", device=DEV)["mode"] == "kernel"
        x, pe = _inputs(base, 64, seed=11)
        lp = [p for p in pm.parameters() if p.requires_grad]

        def chain(graphed):
            h0 = x.detach().requires_grad_(True)
            h = h0
            with la.keeping_forward():
                for layer in base.layers:
                    fn = layer if graphed else getattr(layer, LG._ORIG)
                    h = fn(h, position_embeddings=pe, attention_mask=None)
            gy = torch.linspace(-1, 1, h.numel(), device=DEV).view_as(h)
            return [h.detach(), *torch.autograd.grad(h, [h0, *lp], gy)]

        want = chain(False)
        for _ in range(2):  # the captures, then replays
            before = LG.stats().get("replay", 0)
            assert _equal(chain(True), want)
            assert LG.stats()["replay"] - before == 2
    finally:
        la.uninstall(pm)
        fused.uninstall(pm)
        LG.clear()
