"""poros.core.fused.head16: the dense chunked run head on fp16 tensor cores, against an fp64
reference at the 27B's vocabulary (a narrow width): the logits within the fp16 rounding of the
rows (2**-11 of a logit's magnitude), the row kernel's log probabilities within 1e-5 on exact
logits, the chunk's log probabilities (first-order corrected) within 1e-5 and its rows' gradient
within 1e-3 of its norm, the same bits on a second call, a row with no target 0 and no gradient;
and the run head (``head_token_logprobs`` with ``dense="f16"``) is those kernels end to end, in
chunks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("head16 runs on CUDA", allow_module_level=True)
pytest.importorskip("triton")

from poros.core.fused import head, head16  # noqa: E402

VOCAB, WIDTH, DEV = 248_320, 512, torch.device("cuda")


def _inputs(seed, rows=600, scale=0.02, hmul=2.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    W = (torch.randn(VOCAB, WIDTH, generator=g, device=DEV) * scale).to(torch.bfloat16)
    h = torch.randn(rows, WIDTH, generator=g, device=DEV) * hmul
    target = torch.randint(0, VOCAB, (rows,), generator=g, device=DEV)
    return W, h, target


def _reference(W, h, target):
    L = h.double() @ W.double().t()
    lse = torch.logsumexp(L, 1)
    lp = L.gather(1, target[:, None]).squeeze(1) - lse
    P = -torch.exp(L - lse[:, None])
    P[torch.arange(len(target), device=DEV), target] += 1
    return L, lp, P @ W.double()


def test_the_kernels_against_fp64_and_their_bits_on_a_second_call():
    W, h, target = _inputs(0, rows=96)
    assert head16.table_fits(W)
    L, lp, G = _reference(W, h, target)
    got = head16.logits(h, W)
    assert torch.equal(got, head16.logits(h, W))
    assert float((got.double() - L).abs().max()) < 2.0 ** -11 * float(L.abs().max())
    exact, _ = head16.row_logprobs(L.float().contiguous(), target, False)
    assert float((exact.double() - lp).abs().max()) < 1e-5
    lp16, rg = head16.chunk(h, W, target)
    assert float((lp16.double() - lp).abs().max()) < 1e-5
    assert float((rg.double() - G).norm() / G.norm()) < 1e-3
    lp2, rg2 = head16.chunk(h, W, target)
    assert torch.equal(lp16, lp2) and torch.equal(rg, rg2)


def test_the_run_head_takes_the_kernels_in_chunks_and_matches_fp64():
    W, h, target = _inputs(1, rows=1100)  # three chunks of 512 rows, the last partial
    target[:40] = -100
    up = torch.randn(1100, device=DEV)

    def run():
        x = h.clone().requires_grad_(True)
        lp = head.head_token_logprobs(x[None], W, target[None], None, head.F16)[0]
        (lp * up).sum().backward()
        return lp.detach(), x.grad

    lp, grad = run()
    lp2, grad2 = run()
    assert torch.equal(lp, lp2) and torch.equal(grad, grad2)
    assert bool((lp[:40] == 0).all()) and bool((grad[:40] == 0).all())
    keep = target != -100
    _, rlp, G = _reference(W, h[keep], target[keep])
    assert float((lp[keep].double() - rlp).abs().max()) < 1e-5
    want = G * up[keep].double()[:, None]
    assert float((grad[keep].double() - want).norm() / want.norm()) < 1e-3


def test_a_table_out_of_the_fp16_range_is_refused():
    W, _, _ = _inputs(2, rows=1)
    W[7, 3] = head16.W_LIMIT
    assert not head16.table_fits(W)
    W[7, 3] = -head16.W_LIMIT * 0.99
    assert head16.table_fits(W)
