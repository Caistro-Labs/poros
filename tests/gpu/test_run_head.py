"""poros.Run's chunked run head (``poros.core.fused.head.HeadTokenLogprobs``, the dense GEMM on an
fp32 head) against the full logits on CUDA, from a cold cache (nothing called before): log
probabilities within fp32 rounding of the full logits' (``F.cross_entropy``), the hidden
state's gradient likewise, and the same bits on a second call. Shapes like the 27B's head at a
small width: 4,096 rows of a 248,320-token vocabulary at width 512, several chunks."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("the run head's CUDA product", allow_module_level=True)

from poros.core.determinism import enforce_determinism  # noqa: E402
from poros.core.fused.head import head_token_logprobs  # noqa: E402

VOCAB, WIDTH, TOKENS = 248_320, 512, 4096


def _inputs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    h = torch.randn(1, TOKENS, WIDTH, generator=g, device="cuda")
    W = torch.randn(VOCAB, WIDTH, generator=g, device="cuda") * WIDTH ** -0.5
    target = torch.randint(0, VOCAB, (1, TOKENS), generator=g, device="cuda")
    target[0, :64] = -100
    up = torch.randn(1, TOKENS, generator=g, device="cuda")
    return h, W, target, up


def _chunked(h, W, target, up):
    x = h.clone().requires_grad_(True)
    lp = head_token_logprobs(x, W, target, None, True)
    (lp * up).sum().backward()
    torch.cuda.synchronize()
    return lp.detach(), x.grad


def _full(h, W, target, up):
    x = h.clone().requires_grad_(True)
    logits = torch.nn.functional.linear(x, W)
    lp = -torch.nn.functional.cross_entropy(logits[0], target[0], reduction="none",
                                            ignore_index=-100)[None]
    (lp * up).sum().backward()
    torch.cuda.synchronize()
    return lp.detach(), x.grad


def test_the_chunked_run_head_is_the_full_logits_to_fp32_rounding_from_a_cold_cache():
    enforce_determinism()
    h, W, target, up = _inputs(7)
    first = _chunked(h, W, target, up)  # the very first call: a cold cache
    second = _chunked(h, W, target, up)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert bool((first[0][target == -100] == 0).all())
    want = _full(h, W, target, up)
    rel = ((first[0] - want[0]).norm() / want[0].norm()).item()
    assert rel < 1e-6, rel
    grel = ((first[1] - want[1]).norm() / want[1].norm()).item()
    assert grel < 1e-5, grel
