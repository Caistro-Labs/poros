"""poros.core.fused.attn32 with a sliding window (position i attends i - W < j <= i): against
fp64 attention under transformers' own sliding mask, at the window's edge and at Muse Glimmer's
lengths, for out and every gradient at the no-window call's own bounds (tests/gpu/test_attn32.py);
reruns bitwise; and a window the row does not reach is the no-window call, bit for bit."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
pytest.importorskip("triton")
transformers = pytest.importorskip("transformers")

import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from poros.core.fused import attn32  # noqa: E402
from tests.gpu.test_attn32 import DEV, _inputs, _run  # noqa: E402


def _mask(B, S, W):
    """transformers' mask, True where a query attends a key."""
    from transformers.masking_utils import create_sliding_window_causal_mask

    cfg = transformers.Gemma3TextConfig(sliding_window=W)
    cfg._attn_implementation = "sdpa"
    m = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.empty(B, S, 1, device=DEV), attention_mask=None,
        past_key_values=None, position_ids=torch.arange(S, device=DEV)[None])
    return m


def _ref(mask):
    def attention(q, k, v, scale):
        G = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=mask is None, scale=scale).transpose(1, 2)

    return attention


def _windowed(W):
    return lambda q, k, v, scale: attn32.attention(q, k, v, scale, window=W)


def _check(B, S, H, HK, D, W, dtype=torch.float64, rel_max=2e-6, worst_max=1e-5):
    q, k, v, go = _inputs(B, S, H, HK, D, seed=S + W)
    scale = D ** -0.5
    got = _run(_windowed(W), q, k, v, go, scale)
    assert all(t.isfinite().all() for t in got)
    assert all(torch.equal(a, b) for a, b in zip(got, _run(_windowed(W), q, k, v, go, scale)))
    want = _run(_ref(_mask(B, S, W)), q, k, v, go, scale, dtype)
    for name, a, w in zip(("out", "dq", "dk", "dv"), got, want):
        a, w = a.double(), w.double()
        if not w.abs().max() > 1e-12:  # W = 1: one key a row, no gradient but dv's
            assert a.abs().max() < 1e-5, name
            continue
        rel = ((a - w).norm() / w.norm()).item()
        worst = ((a - w).abs().max() / w.abs().max()).item()
        assert rel < rel_max and worst < worst_max, (name, rel, worst)


@pytest.mark.parametrize("S", [2047, 2048, 2049, 4096])
@pytest.mark.parametrize("H,HK", [(8, 8), (8, 2), (4, 1)])
def test_glimmers_window_at_its_edge(S, H, HK):
    _check(1, S, H, HK, 128, 2048)


@pytest.mark.parametrize("S", [2047, 2048, 2049, 3692, 4096])
def test_glimmers_own_heads(S):  # fp32: 32 heads of fp64 scores do not fit beside another tenant
    _check(1, S, 32, 2, 128, 2048, dtype=torch.float32, rel_max=5e-6, worst_max=2e-5)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("H,HK", [(32, 2), (8, 8), (8, 2), (4, 1)])
@pytest.mark.parametrize("S,W", [(200, 1), (200, 5), (200, 63), (200, 64), (200, 65), (333, 100),
                                 (577, 129), (65, 64), (700, 37), (1024, 512)])
def test_any_window_and_length(D, H, HK, S, W):
    _check(2 if S < 300 else 1, S, H, HK, D, W)


@pytest.mark.parametrize("S", [37, 64, 300])
@pytest.mark.parametrize("products", [1, 3])
def test_a_window_the_row_does_not_reach_is_the_plain_call(S, products):
    q, k, v, go = _inputs(1, S, 8, 2, 128, seed=S)

    def call(window):
        return _run(lambda *a: attn32.attention(*a, products=products, window=window), q, k, v,
                    go, 128 ** -0.5)

    want = call(None)
    for window in (S, S + 1, 2048):
        assert all(torch.equal(a, b) for a, b in zip(call(window), want))


def test_what_a_window_does_not_take_is_refused():
    q, k, v, _ = _inputs(1, 100, 8, 2, 256)
    with pytest.raises(ValueError, match="window"):
        attn32.attention(q, k, v, 1 / 16, window=50)
    q, k, v, _ = _inputs(1, 100, 8, 2, 128)
    with pytest.raises(ValueError, match="window"):
        attn32.attention(q, k, v, 1 / 16, products=1, window=50)
    with pytest.raises(ValueError, match="window"):
        attn32.attention(q, k, v, 1 / 16, window=0)


def test_a_long_row_holds_no_score_matrix():
    q, k, v, go = _inputs(1, 4096, 32, 2, 128)
    torch.cuda.reset_peak_memory_stats()
    held = torch.cuda.memory_allocated()
    _run(_windowed(2048), q, k, v, go, 128 ** -0.5)
    assert torch.cuda.max_memory_allocated() - held < 1.0 * 2**30  # one [32, S, S] fp32 is 2 GiB
