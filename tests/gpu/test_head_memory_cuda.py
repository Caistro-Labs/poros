"""The head's backward on a real card: the logits' gradient takes their place, in small pieces."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.mark.parametrize("batch", [1, 2])
def test_a_head_holds_little_and_keeps_its_bits(monkeypatch, batch):
    """904 tokens a row of a 248K vocabulary, the longest answer of a real set: values and
    gradient in pieces of 64 MiB, written over the logits, are those of pieces of 256 MiB beside
    them, bit for bit, in at least 800 MiB less."""
    from poros.train import run

    torch.cuda.empty_cache()
    g = torch.Generator("cuda").manual_seed(5)
    rows, vocab, got = 904, 248320, []
    target = torch.randint(0, vocab, (batch, rows), generator=g, device="cuda")
    weight = torch.rand(rows, generator=g, device="cuda")
    for size, spend in ((256, False), (64, True)):
        monkeypatch.setattr(run, "LOGPROB_CHUNK_BYTES", size * 2**20)
        g.manual_seed(6)
        logits = torch.randn(batch, rows, vocab, generator=g, device="cuda",
                             dtype=torch.bfloat16)
        logits.mul_(3).requires_grad_(True)
        torch.cuda.reset_peak_memory_stats()
        held = logits * 1  # the head's own output: past it the test's own gradient would count
        lp = run._TokenLogprobs.apply(held, target, spend)
        grad, = torch.autograd.grad((lp * weight).sum(), held)
        got.append((lp.detach().cpu(), grad.view(torch.int16).cpu(),
                    torch.cuda.max_memory_allocated()))
        del logits, held, lp, grad
    assert torch.equal(got[0][0], got[1][0]) and torch.equal(got[0][1], got[1][1])
    print("MiB at the peak:", [round(x[2] / 2**20) for x in got])
    assert got[0][2] - got[1][2] > 800 * 2**20
