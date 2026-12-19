"""Qwen4's graphed chunked gated delta rule (poros.moe.qwen4.gdn_graphs) against the eager rule,
bit for bit (CUDA)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HK, HV, D = 4, 8, 128


def _inputs(batch: int, seq: int, seed: int):
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)

    def r(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=dev, dtype=dtype, generator=g)

    q, k, v = r(batch, seq, HK, D) * 0.25, r(batch, seq, HK, D) * 0.25, r(batch, seq, HV, D) * 0.25
    decay = -torch.rand(batch, seq, HV, device=dev, generator=g) * 0.6
    beta = torch.sigmoid(r(batch, seq, HV))
    dout = r(batch, seq, HV, D) * 0.2
    return [t.requires_grad_(True) for t in (q, k, v, decay, beta)], dout


def _grads(fn, args, dout):
    y = fn(*args)
    return (y.detach(), *torch.autograd.grad(y, args, dout))


@pytest.fixture(autouse=True)
def _fresh():
    from poros.moe.qwen4 import gdn_graphs

    gdn_graphs.clear()
    gdn_graphs._State.off = False
    yield
    gdn_graphs.clear()
    gdn_graphs._State.off = False


@pytest.mark.parametrize("batch,seq", [(1, 72), (1, 285), (1, 320), (2, 333)])
def test_graphed_rule_equals_eager_bitwise(batch: int, seq: int) -> None:
    from poros.moe.qwen4 import gdn_graphs, gdn_kernels

    args, dout = _inputs(batch, seq, seq)
    want = _grads(gdn_kernels.chunk_gdn_v2, args, dout)
    for _ in range(3):  # the capture, then replays
        got = _grads(gdn_graphs.chunk, args, dout)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert len(gdn_graphs._State.graphs) == 1
    with torch.no_grad():  # a pass without grad replays the graph the grad pass made
        assert torch.equal(gdn_graphs.chunk(*args), want[0])


def test_rows_of_one_bucket_share_a_graph() -> None:
    from poros.moe.qwen4 import gdn_graphs, gdn_kernels

    for seq in (257, 285, 320):
        args, dout = _inputs(1, seq, seq)
        want = _grads(gdn_kernels.chunk_gdn_v2, args, dout)
        got = _grads(gdn_graphs.chunk, args, dout)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert len(gdn_graphs._State.graphs) == 1


def test_forward_with_pending_backward_runs_eagerly() -> None:
    """A resident model's forward calls the rule in every layer before any backward: a call that
    finds its graph's state still needed runs eagerly, and every backward is the eager one's."""
    from poros.moe.qwen4 import gdn_graphs, gdn_kernels

    a, da = _inputs(1, 285, 1)
    b, db = _inputs(1, 290, 2)
    want_a = _grads(gdn_kernels.chunk_gdn_v2, a, da)
    want_b = _grads(gdn_kernels.chunk_gdn_v2, b, db)
    _grads(gdn_graphs.chunk, a, da)  # capture the bucket's graph
    ya = gdn_graphs.chunk(*a)  # replayed: its backward is pending
    assert gdn_graphs._busy()
    yb = gdn_graphs.chunk(*b)  # same bucket: eager
    with torch.no_grad():
        assert torch.equal(gdn_graphs.chunk(*b), want_b[0])  # eager too, state untouched
    gb = torch.autograd.grad(yb, b, db)
    ga = torch.autograd.grad(ya, a, da)
    assert not gdn_graphs._busy()
    assert torch.equal(ya.detach(), want_a[0]) and torch.equal(yb.detach(), want_b[0])
    assert all(torch.equal(x, y) for x, y in zip(ga, want_a[1:], strict=True))
    assert all(torch.equal(x, y) for x, y in zip(gb, want_b[1:], strict=True))
    # a forward whose graph is dropped unused frees the graph for the next call
    gdn_graphs.chunk(*a)
    assert not gdn_graphs._busy()


def test_buckets_share_one_pool_and_each_stays_exact() -> None:
    """Graphs of several shapes in the one pool, replayed in any order, each the eager rule."""
    from poros.moe.qwen4 import gdn_graphs, gdn_kernels

    cases = [(1, 100), (1, 300), (2, 200), (1, 600)]  # (rows, length)
    data = [_inputs(b, s, 10 + i) for i, (b, s) in enumerate(cases)]
    want = [_grads(gdn_kernels.chunk_gdn_v2, a, d) for a, d in data]
    for order in ([0, 1, 2, 3], [3, 1, 0, 2, 2, 3, 0]):
        for i in order:
            got = _grads(gdn_graphs.chunk, *data[i])
            assert all(torch.equal(x, y) for x, y in zip(got, want[i], strict=True))
    assert len(gdn_graphs._State.graphs) == 4 and len(gdn_graphs._State.pools) == 1


def test_capture_out_of_memory_turns_the_graphs_off(monkeypatch) -> None:
    from poros.moe.qwen4 import gdn_graphs, gdn_kernels

    def no_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory (test)")

    monkeypatch.setattr(gdn_graphs, "_Graph", no_memory)
    args, dout = _inputs(1, 200, 5)
    want = _grads(gdn_kernels.chunk_gdn_v2, args, dout)
    for _ in range(2):
        got = _grads(gdn_graphs.chunk, args, dout)
        assert all(torch.equal(x, y) for x, y in zip(got, want, strict=True))
    assert gdn_graphs._State.off and not gdn_graphs._State.graphs


def test_switch_off_and_long_rows_stay_eager(monkeypatch) -> None:
    from poros.moe.qwen4 import gdn_graphs

    args, dout = _inputs(1, 128, 3)
    monkeypatch.setenv(gdn_graphs.GRAPHS_ENV, "0")
    _grads(gdn_graphs.chunk, args, dout)
    assert not gdn_graphs._State.graphs
    monkeypatch.delenv(gdn_graphs.GRAPHS_ENV)
    args, dout = _inputs(1, gdn_graphs.MAX_TOKENS + 1, 4)
    _grads(gdn_graphs.chunk, args, dout)
    assert not gdn_graphs._State.graphs
