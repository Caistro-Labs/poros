"""poros.core.fused.fixed_gemm on the GPU: a row's bits at any row count, torch's values."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from poros.core.fused import fixed_gemm  # noqa: E402


@pytest.mark.parametrize("K,N", [(256, 512), (6656, 256), (512, 6656)])
def test_a_rows_bits_do_not_depend_on_the_row_count(K: int, N: int):
    assert fixed_gemm.ready([(K, N)])
    g = torch.Generator(device="cuda")
    g.manual_seed(1)
    x = torch.randn(1500, K, device="cuda", generator=g).to(torch.bfloat16)
    dy = torch.randn(1500, N, device="cuda", generator=g).to(torch.bfloat16)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    y, dx = fixed_gemm.linear(x, w), fixed_gemm.grad(dy, w)
    for m0, m1 in ((0, 1), (3, 40), (40, 448), (448, 1500)):
        assert torch.equal(fixed_gemm.linear(x[m0:m1], w), y[m0:m1])
        assert torch.equal(fixed_gemm.grad(dy[m0:m1], w), dx[m0:m1])
    ref = (x.float() @ w.float().t())
    assert (y.float() - ref).abs().max() <= 1e-2 * ref.abs().max()
    ref = (dy.float() @ w.float())
    assert (dx.float() - ref).abs().max() <= 1e-2 * ref.abs().max()


def test_it_is_captured_by_a_cuda_graph():
    assert fixed_gemm.ready([(256, 512)])
    x = torch.randn(64, 256, device="cuda").to(torch.bfloat16)
    w = torch.randn(512, 256, device="cuda").to(torch.bfloat16)
    want = fixed_gemm.linear(x, w)
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fixed_gemm.linear(x, w)  # warm-up on the side stream
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(graph):
        out = fixed_gemm.linear(x, w)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, want)
