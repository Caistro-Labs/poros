"""Muse Glimmer's head in the classic loop (rows of plain text): its loss, gradient and held-out
score a chunk of rows at a time, the full logits' to fp32 rounding, without their fp32 copy of the
head (5 GiB on the released model: more than an 8 GB card has left)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():  # pragma: no cover - CPU-only hosts
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from poros.train.head import DeviceHead, _Head  # noqa: E402
from poros.train.loop import _Loop  # noqa: E402

VOCAB, WIDTH, SCALE, CAP = 60_000, 1024, 0.25, 30.0
FP32_HEAD = VOCAB * WIDTH * 4


class _Trainer(_Head):
    """What the head reads of a trainer, its table bf16 and computing in fp32 as loaded."""

    _metal = False
    _eval_as_trained = _Loop._eval_as_trained

    def __init__(self, scale=SCALE):
        lm_head = torch.nn.Linear(WIDTH, VOCAB, bias=False, device="cuda", dtype=torch.bfloat16)
        lm_head.weight.requires_grad_(False)
        with torch.no_grad():
            lm_head.weight.normal_(0, 0.5, generator=torch.Generator("cuda").manual_seed(0))
        text = SimpleNamespace(final_logit_softcapping=CAP, output_multiplier=scale)
        text.get_text_config = lambda: text
        self.model = SimpleNamespace(config=text, training=False, lm_head=lm_head)
        self.config = SimpleNamespace()
        self.compute = SimpleNamespace(fused_ran=True)
        self._compact_tables = {id(lm_head.weight): torch.float32}
        self.head = DeviceHead(self)

    def _get_lm_head(self):
        return self.model.lm_head

    def _get_final_norm(self):
        return None

    def _get_decoder_backbone(self):
        return None


def _batch(rows, tokens):
    g = torch.Generator("cuda").manual_seed(rows)
    labels = torch.randint(0, VOCAB, (rows, tokens), generator=g, device="cuda")
    labels[:, :5] = -100
    return torch.randn(rows, tokens, WIDTH, generator=g, device="cuda"), labels


@pytest.mark.parametrize("rows,tokens", [(1, 41), (2, 700)])
def test_the_classic_loops_loss_and_score_are_the_full_logits_ones(rows, tokens):
    t = _Trainer()
    hidden, labels = _batch(rows, tokens)
    assert t.head.fused_dense_applies(hidden, labels)

    def run(fn):
        h = hidden.clone().requires_grad_(True)
        loss = fn(h)
        loss.backward()
        return loss.item(), h.grad

    got, grad = run(lambda h: t.head.fused_dense_loss(h, labels))
    with torch.no_grad():
        score, each = t._eval_as_trained(hidden, labels, rows=True)
    again, grad2 = run(lambda h: t.head.fused_dense_loss(h, labels))
    assert again == got and torch.equal(grad2, grad)  # a repeat, byte for byte
    want, full = run(lambda h: t._compute_loss(t._logits_from_hidden(h), labels))
    assert got == pytest.approx(want, rel=1e-6) and score.item() == got
    assert sum(each) / rows == pytest.approx(want, rel=1e-5)
    assert ((grad - full).norm() / full.norm()).item() < 1e-3


def test_a_short_rows_loss_and_score_make_no_fp32_copy_of_the_head():
    t = _Trainer()
    hidden, labels = _batch(1, 41)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    h = hidden.clone().requires_grad_(True)
    t.head.fused_dense_loss(h, labels).backward()
    with torch.no_grad():
        t._eval_as_trained(hidden, labels)
    assert torch.cuda.max_memory_allocated() - before < FP32_HEAD / 2


def test_a_capped_head_without_a_multiplier_and_a_mac_keep_their_full_logits():
    """Gemma 2 and 4, whose published runs trained on them, and a Mac's own loop."""
    t = _Trainer(scale=None)
    assert not t.head.fused_dense_applies(*_batch(1, 41))
    t = _Trainer()
    t._metal = True
    assert not t.head.fused_dense_applies(*_batch(1, 41))
