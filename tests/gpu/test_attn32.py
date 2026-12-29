"""poros.core.fused.attn32: causal grouped-query attention in fp32 from fp16 split products on the
tensor cores. Against an fp64 reference at the shapes dense Qwen3.5 runs (24 query heads, 4 kv
heads, head 256; q/k/v transposed views of [B, S, H, D], as the model passes them) and smaller
heads: out and every gradient within 2e-6 relative (norm) and 1e-5 of the largest value; reruns
and a CUDA graph's replay bitwise; what it does not compute refused."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
pytest.importorskip("triton")

import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from poros.core.fused import attn32  # noqa: E402

DEV = torch.device("cuda")


def _inputs(B, S, H, HK, D, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(B, S, H, D, device=DEV, generator=g).transpose(1, 2)
    k = torch.randn(B, S, HK, D, device=DEV, generator=g).transpose(1, 2)
    v = torch.randn(B, S, HK, D, device=DEV, generator=g).transpose(1, 2)
    go = torch.randn(B, S, H, D, device=DEV, generator=g)
    return q, k, v, go


def _ref(q, k, v, scale):
    G = q.shape[1] // k.shape[1]
    with sdpa_kernel(SDPBackend.MATH):
        k, v = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale).transpose(1, 2)


def _run(fn, q, k, v, go, scale, dtype=torch.float32):
    xs = [x.detach().to(dtype).requires_grad_(True) for x in (q, k, v)]
    out = fn(*xs, scale)
    return [out.detach(), *torch.autograd.grad(out, xs, go.to(out.dtype))]


@pytest.mark.parametrize("B,S,H,HK,D", [
    (1, 2048, 24, 4, 256), (4, 256, 24, 4, 256), (1, 285, 24, 4, 256), (1, 64, 24, 4, 256),
    (1, 37, 24, 4, 256), (2, 1, 24, 4, 256), (2, 100, 8, 2, 128), (2, 100, 4, 4, 64)])
def test_fp64_accuracy_and_bitwise_reruns(B, S, H, HK, D):
    q, k, v, go = _inputs(B, S, H, HK, D)
    scale = D ** -0.5
    assert attn32.supported(q, k, v)
    want = _run(_ref, q, k, v, go, scale, torch.float64)
    got = _run(attn32.attention, q, k, v, go, scale)
    assert all(torch.equal(a, b) for a, b in zip(got, _run(attn32.attention, q, k, v, go, scale)))
    assert got[0].shape == (B, S, H, D) and got[0].is_contiguous()
    for name, a, w in zip(("out", "dq", "dk", "dv"), got, want):
        rel = ((a.double() - w).norm() / w.norm().clamp_min(1e-300)).item()  # dq is 0 at S=1
        worst = ((a.double() - w).abs().max() / w.abs().max().clamp_min(1e-300)).item()
        assert rel < 2e-6 and worst < 1e-5, (name, rel, worst)


@pytest.mark.parametrize("B,S", [(1, 300), (1, 321), (4, 743), (1, 2048), (1, 4096)])
@pytest.mark.parametrize("H,HK,D", [(24, 4, 256), (32, 2, 128)])
def test_the_fast_mode_runs_at_every_length(B, S, H, HK, D):
    """precision: fast at a dense Qwen3.5's head shape and at Muse Glimmer's (32/2 x 128), whose
    backward once asked more shared memory than an RTX 4090 has where a kernel sums several query
    heads (one row above 896 tokens)."""
    q, k, v, go = _inputs(B, S, H, HK, D, seed=S)

    def fast(*a):
        return attn32.attention(*a, products=1)

    got, want = _run(fast, q, k, v, go, D ** -0.5), _run(attn32.attention, q, k, v, go, D ** -0.5)
    assert all(torch.equal(a, b) for a, b in zip(got, _run(fast, q, k, v, go, D ** -0.5)))
    for name, a, w in zip(("out", "dq", "dk", "dv"), got, want):
        assert ((a - w).norm() / w.norm()).item() < 5e-3, name


def test_a_cuda_graph_replay_is_the_eager_call_bit_for_bit():
    q, k, v, go = _inputs(1, 285, 24, 4, 256, seed=1)
    want = _run(attn32.attention, q, k, v, go, 1 / 16)
    sq, sk, sv, sgo = (t.clone() for t in (q, k, v, go))
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _run(attn32.attention, sq, sk, sv, sgo, 1 / 16)  # warm up on the capture stream
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            out = _run(attn32.attention, sq, sk, sv, sgo, 1 / 16)
    torch.cuda.current_stream().wait_stream(side)
    for t in out:
        t.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(out, want))


def test_what_it_does_not_compute_is_refused():
    q, k, v, _ = _inputs(1, 64, 24, 4, 256)
    assert not attn32.supported(q.bfloat16(), k.bfloat16(), v.bfloat16())
    assert not attn32.supported(q.cpu(), k.cpu(), v.cpu())
    q5, k5, v5, _ = _inputs(1, 64, 10, 4, 64)
    assert not attn32.supported(q5, k5, v5)  # 10 query heads over 4 kv heads
    q6, k6, v6, _ = _inputs(1, 64, 4, 4, 96)
    assert not attn32.supported(q6, k6, v6)
