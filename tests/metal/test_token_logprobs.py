"""poros.Run's log p(target) of whole logits on a Mac's GPU, against plain cross-entropy of each
row: the certified adapters stand on these bits. Metal's log-softmax of some of a row's positions
is not the whole row's, forward or backward, so a Mac takes the row whole."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.backends.mps.is_available():
    pytest.skip("Metal's rounding needs a Mac's GPU", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from poros.train import run  # noqa: E402

BITS = {torch.float32: torch.int32, torch.bfloat16: torch.int16}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])  # a dense model's, a MoE's
@pytest.mark.parametrize("vocab", [151936, 262208])  # Qwen2.5-7B's and Gemma 3's
@pytest.mark.parametrize("rows, length", [(1, 100), (1, 128), (1, 256), (1, 512), (2, 256)])
def test_token_logprobs_are_plain_cross_entropy_of_the_whole_row(rows, length, vocab, dtype):
    gen = torch.Generator().manual_seed(length)
    logits = (3 * torch.randn(rows, length, vocab, generator=gen)).to("mps", dtype)
    target = torch.randint(0, vocab, (rows, length), generator=gen)
    target[0, :3] = -100  # cross-entropy's ignored target
    weights = torch.randn(rows, length, generator=gen)  # either sign: a pair's rejected row
    weights[0, 5:9] = 0
    target, weights = target.to("mps"), weights.to("mps")
    want, got = (logits.clone().requires_grad_() for _ in range(2))
    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)  # as a Mac's run has it
    try:
        ours = run._TokenLogprobs.apply(got, target)
        (ours * weights).sum().backward()
    finally:
        torch.use_deterministic_algorithms(was)
    plain = torch.stack([-F.cross_entropy(want[i].float(), target[i], reduction="none")
                         for i in range(rows)])
    (plain * weights).sum().backward()
    assert torch.equal(ours.view(torch.int32), plain.view(torch.int32))
    assert torch.equal(got.grad.view(BITS[dtype]), want.grad.view(BITS[dtype]))
