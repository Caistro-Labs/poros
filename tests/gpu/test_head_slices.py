"""The chunked heads hold fewer fp32 copies of a chunk's logits (poros.core.fused.head: the bf16
split a few rows at a time, one copy for the log-sum): the bits they gave before on every route
that shares the code, and a lower peak."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from poros.core.fused import head  # noqa: E402

WIDTH = 1024
#: vocabulary, soft cap, logit multiplier: Muse Glimmer's, a plain head as Qwen3.8's, Gemma's
HEADS = {"glimmer": (202_048, 30.0, 0.25), "plain": (248_320, None, 1.0),
         "capped": (262_144, 30.0, 1.0)}
WHOLE = 1 << 30  # a slice of every row: a chunk at once, as before


def _case(name, rows):
    vocab, cap, scale = HEADS[name]
    g = torch.Generator("cuda").manual_seed(rows)
    W = (torch.randn(vocab, WIDTH, generator=g, device="cuda") * 0.3).to(torch.bfloat16)
    target = torch.randint(0, vocab, (1, rows), generator=g, device="cuda")
    target[0, 3::7] = -100
    return torch.randn(1, rows, WIDTH, generator=g, device="cuda") * scale, W, target, cap


def _logprobs(h, W, target, cap, dense=True):
    x = h.clone().requires_grad_(True)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    lp = head.head_token_logprobs(x, W, target, cap, dense)
    peak = torch.cuda.max_memory_allocated() - before
    (lp * torch.linspace(0.5, 1.5, lp.numel(), device="cuda").view_as(lp)).sum().backward()
    return (lp.detach(), x.grad), peak


def _loss(h, W, target, cap):
    x = h.clone().requires_grad_(True)
    labels = torch.nn.functional.pad(target, (1, 0), value=-100)[:, :-1]
    loss = head.HeadCrossEntropy.apply(x, W, labels, *(() if cap is None else (cap,)))
    loss.backward()
    return loss.detach(), x.grad


def _same(a, b):  # (NaN where no row has a target, on both sides)
    return all(torch.equal(u.nan_to_num(nan=7.0), v.nan_to_num(nan=7.0)) for u, v in zip(a, b))


def _before(h, W, target, cap, dense=True):
    """``HeadTokenLogprobs`` as it was: torch's logsumexp, the tanh held to the end, and the split
    of a whole chunk (``SLICE_ROWS`` past its rows); the log probabilities, the gradient and the
    peak of the pass."""
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    idx = (target[0] != -100).nonzero().squeeze(1)
    hv, tv = h[0].index_select(0, idx), target[0].index_select(0, idx)
    lp = torch.empty(idx.numel(), dtype=torch.float32, device="cuda")
    grad = torch.empty((idx.numel(), h.shape[2]), dtype=torch.float32, device="cuda")
    for r in range(0, idx.numel(), head.MOE_ROWS):
        part = slice(r, r + head.MOE_ROWS)
        z, th = head.HeadTokenLogprobs._capped(
            head.HeadTokenLogprobs._logits(hv[part], W, dense), cap)
        z.sub_(z.amax(dim=-1, keepdim=True))
        lse = torch.logsumexp(z, dim=-1)
        lp[part] = z.gather(1, tv[part][:, None]).squeeze(1) - lse
        z.sub_(lse[:, None]).exp_().neg_()
        z[torch.arange(z.shape[0], device="cuda"), tv[part]] += 1.0
        if th is not None:
            z.mul_(th.mul_(th).neg_().add_(1.0))
        grad[part] = (head._mm_f32(z, W, W.dtype == torch.bfloat16) if dense
                      else (z.to(h.dtype) @ W).float())
        del z, th
    peak = torch.cuda.max_memory_allocated() - before
    out, g = torch.zeros(h.shape[1], device="cuda"), torch.zeros(h.shape[1:], device="cuda")
    up = torch.linspace(0.5, 1.5, h.shape[1], device="cuda")
    out.index_copy_(0, idx, lp)
    g.index_copy_(0, idx, grad * up.index_select(0, idx)[:, None])
    return (out[None], g[None].to(h.dtype)), peak


@pytest.mark.parametrize("name", list(HEADS))
@pytest.mark.parametrize("rows", [1, 2, 63, 64, 65, 200, 511, 513, 1000, 1024, 2048])
def test_slices_give_a_whole_chunks_bits(monkeypatch, rows, name):
    h, W, target, cap = _case(name, rows)
    routes = {"token log probabilities, bf16 table": (_logprobs, h, W, True),
              "a MoE head": (_logprobs, h.to(torch.bfloat16), W, False)}
    if rows <= 1024:  # the fp32 table alone is a gigabyte
        routes["fp32 table"] = (_logprobs, h, W.float(), True)
    for route, (run, x, table, dense) in routes.items():
        got = run(x, table, target, cap, dense)[0]
        with monkeypatch.context() as whole:
            whole.setattr(head, "SLICE_ROWS", WHOLE)
            want = _before(x, table, target, cap, dense)[0]
        assert _same(got, want), route
    got = _loss(h, W, target, cap)  # the classic loop's: only the split is shared
    monkeypatch.setattr(head, "SLICE_ROWS", WHOLE)
    assert _same(got, _loss(h, W, target, cap)), "the classic loop's loss"


def test_the_heads_pass_holds_less(monkeypatch):
    """Muse Glimmer's, at full chunks: about one copy of a chunk's logits less."""
    h, W, target, cap = _case("glimmer", 1024)
    chunk = head.MOE_ROWS * W.shape[0] * 4
    got = _logprobs(h, W, target, cap)[1] / chunk
    monkeypatch.setattr(head, "SLICE_ROWS", WHOLE)
    want = _before(h, W, target, cap)[1] / chunk
    assert got < want - 0.9
