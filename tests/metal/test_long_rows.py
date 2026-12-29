"""Long rows on a Mac: attention and the loss a chunk at a time (poros.metal.chunked), and when a
run takes them (poros.metal.longrow), on the CPU.

The references are transformers' own eager attention with transformers' own masks, and autograd of
the plain loss of the whole logits. The chunked paths round differently from those (other
summation orders), so they are compared within a tolerance, stated per dtype; a rerun of the same
inputs is compared with ``torch.equal``. With the setting unset at short rows nothing of the Mac
path changes, so its bit-for-bit tests (test_mac_path, test_families) stand as they are.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("accelerate")

from transformers.masking_utils import (  # noqa: E402
    and_masks,
    causal_mask_function,
    eager_mask,
    sliding_window_overlay,
)
from transformers.models.gemma4.modeling_gemma4 import (  # noqa: E402
    eager_attention_forward as gemma4_eager,
)

from poros.metal import chunked, longrow  # noqa: E402
from poros.metal.head import ChunkedHead  # noqa: E402
from poros.train.head import DeviceHead  # noqa: E402
from tests.metal import families as fam  # noqa: E402
from tests.metal import test_families as tf  # noqa: E402

# Relative to the largest value. Eager attention takes its softmax in fp32 whatever the inputs
# (the families' own ``softmax(..., dtype=torch.float32)``), so even fp64 inputs agree only to
# fp32's rounding there; measured worst cases are in docs (MAC_LONGROW_BUILD.md): fp64 about 2e-7,
# fp32 about 1e-6 (fp32 is what a Mac computes a dense model in).
TOL = {torch.float64: 1e-6, torch.float32: 1e-5}
#: fp32 log probability gradients over a 40,000-token vocabulary
#: (test_logprobs_give_an_ignored_target_what_token_logprobs_gives says why).
GRAD_TOL = 5e-5
CAP = longrow.cap_bytes("apple-m4-10gpu-16gb")


@pytest.fixture(autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference relative to the largest value. NaN must be where the reference has
    it: at fp64 a row whose every key is masked is NaN in eager attention itself (its fp32
    softmax turns fp64's lowest value into -inf), and the same rows are NaN here."""
    got, want = got.detach(), want.detach()
    nan = want.isnan()
    if not torch.equal(got.isnan(), nan):
        return float("inf")
    got, want = got[~nan], want[~nan]
    return float((got - want).abs().max() / want.abs().max().clamp_min(1e-30))


# -- attention against transformers' eager ------------------------------------------------------


def _qkv(dtype, *, b=2, h=4, hkv=2, t=16, d=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, n, t, d, generator=g, dtype=dtype).requires_grad_(True)
            for n in (h, hkv, hkv)]


def _pad(kind, b=2, t=16):
    if kind is None:
        return None
    real = torch.arange(t) < 11 if kind == "right" else torch.arange(t) >= 5
    pad = real.expand(b, t).clone()
    pad[1] = True  # one row unpadded: a batch of both
    return pad


def _eager(q, k, v, pad, window, softcap, scaling):
    fn = causal_mask_function if not window else and_masks(causal_mask_function,
                                                           sliding_window_overlay(window))
    mask = eager_mask(batch_size=q.shape[0], q_length=q.shape[2], kv_length=k.shape[2],
                      mask_function=fn, attention_mask=pad, dtype=q.dtype)
    module = SimpleNamespace(num_key_value_groups=q.shape[1] // k.shape[1], training=True,
                             head_dim=q.shape[-1])
    return gemma4_eager(module, q, k, v, mask, dropout=0.0, scaling=scaling, softcap=softcap)[0]


def _chunked(q, k, v, pad, window, softcap, scaling, queries):
    out = chunked._ChunkedAttention.apply(q, k, v, pad, scaling, softcap, window, queries)
    return out.transpose(1, 2).contiguous()


def _both(dtype, pad, window, softcap, queries):
    scaling = 8 ** -0.5
    a, b = _qkv(dtype), _qkv(dtype)
    want = _eager(*a, _pad(pad), window, softcap, scaling)
    got = _chunked(*b, _pad(pad), window, softcap, scaling, queries)
    g = torch.randn(want.shape, generator=torch.Generator().manual_seed(9), dtype=dtype)
    want.backward(g)
    got.backward(g)
    return [(got, want)] + [(x.grad, y.grad) for x, y in zip(b, a)]


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("pad", [None, "right", "left"])
@pytest.mark.parametrize("window", [None, 5])
@pytest.mark.parametrize("softcap", [None, 3.0])
@pytest.mark.parametrize("queries", [3, 16])
def test_attention_matches_eager_outputs_and_gradients(dtype, pad, window, softcap, queries):
    """Removing the soft cap, the window, the padding or the group repeat from ``_chunk`` and
    ``_allowed`` fails the cases that have them; taking every key range as [a, b) fails the
    left-padded rows whose keys are all masked."""
    for got, want in _both(dtype, pad, window, softcap, queries):
        assert _rel(got, want) < TOL[dtype]


def test_attention_reruns_to_the_same_bits():
    first = _both(torch.float32, "left", 5, 3.0, 3)
    second = _both(torch.float32, "left", 5, 3.0, 3)
    assert all(torch.equal(a[0], b[0]) for a, b in zip(first, second))


def test_attention_holds_no_whole_score_matrix(monkeypatch):
    """No matmul inside the chunked attention makes a tensor with T x T scores per head."""
    seen = []
    real = torch.matmul

    def spy(a, b):
        out = real(a, b)
        seen.append(tuple(out.shape))
        return out

    monkeypatch.setattr(torch, "matmul", spy)
    _both(torch.float32, None, None, None, 4)
    chunk_shapes = seen[1:]  # the first is the eager reference's own
    assert chunk_shapes and all(s[-2] <= 4 for s in chunk_shapes if s[-1] == 16)


# -- the loss against autograd of the plain loss ------------------------------------------------


def _loss_pair(dtype, cap, *, vocab=40000, n=24, hidden=16, rows=5):
    g = torch.Generator().manual_seed(1)
    rows_bf16 = torch.randn(vocab, hidden, generator=g).to(torch.bfloat16)
    head = ChunkedHead(rows_bf16)  # three spans of the vocabulary: the order of the sum is real
    head.weight = torch.nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False)
    h0 = torch.randn(1, n, hidden, generator=g, dtype=dtype)
    labels = torch.randint(0, vocab, (1, n), generator=g)
    labels[0, 3] = labels[0, 10] = chunked.IGNORE
    a, b = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
    logits = head(a)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    want = torch.nn.functional.cross_entropy(logits[..., :-1, :].reshape(-1, vocab),
                                             labels[..., 1:].reshape(-1))
    got = chunked.chunked_loss(b, labels, head, cap, rows)
    want.backward()
    got.backward()
    return got, want, b.grad, a.grad


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("cap", [None, 3.0])
def test_loss_matches_the_plain_loss_and_its_gradient(dtype, cap):
    """Dropping the soft cap's derivative (1 - tanh^2), the ignored rows' zero, the shift, or one
    span's target logit fails it."""
    got, want, g_got, g_want = _loss_pair(dtype, cap)
    assert _rel(got, want) < TOL[dtype]
    assert _rel(g_got, g_want) < TOL[dtype]


def test_loss_reruns_to_the_same_bits():
    a, b = _loss_pair(torch.float32, 3.0), _loss_pair(torch.float32, 3.0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[2], b[2])


def test_loss_never_makes_a_row_of_the_whole_vocabulary(monkeypatch):
    seen = []
    real = torch.nn.functional.linear

    def spy(x, w, *rest):
        out = real(x, w, *rest)
        seen.append(tuple(out.shape))
        return out

    monkeypatch.setattr(chunked.F, "linear", spy)
    g = torch.Generator().manual_seed(1)
    head = ChunkedHead(torch.randn(40000, 16, generator=g).to(torch.bfloat16))
    h = torch.randn(1, 24, 16, generator=g, requires_grad=True)
    chunked.chunked_loss(h, torch.randint(0, 40000, (1, 24), generator=g), head, None, 5).backward()
    assert seen and max(r * c for r, c in seen) <= 5 * 16384


# -- the rule -----------------------------------------------------------------------------------

Q32 = longrow.Shapes(heads=40, vocab=152064, capped=False, family="qwen2")
Q72 = longrow.Shapes(heads=64, vocab=152064, capped=False, family="qwen2")
G4 = longrow.Shapes(heads=32, vocab=262144, capped=True, family="gemma4_text")


def _on(shapes, seq, setting=None):
    d = longrow.decide(setting, seq=seq, batch=1, shapes=shapes, cap=CAP)
    return d.attention, d.loss


def test_the_cap_is_the_allocators_on_the_reference():
    assert round(CAP / 2**30, 2) == 12.43  # what torch's MPS error says: "max allowed: 12.43 GiB"


@pytest.mark.parametrize(("shapes", "seq", "want"), [
    (Q32, 512, (False, False)), (Q32, 1024, (False, True)), (Q32, 2048, (True, True)),
    (Q72, 128, (False, False)), (Q72, 1024, (False, True)), (Q72, 2048, (True, True)),
    (G4, 128, (False, False)), (G4, 256, (False, False)), (G4, 512, (False, True)),
    (G4, 1024, (False, True)), (G4, 2048, (True, True)),
])
def test_the_rule_at_the_measured_lengths(shapes, seq, want):
    """An eighth of the cap: 1.55 GiB. Changing SHARE, ATTN_HELD, LOGITS_HELD or CAP_HELD moves
    one of these."""
    assert _on(shapes, seq) == want


def test_the_setting_wins_both_ways():
    assert _on(Q72, 128, True) == (True, True)
    assert _on(Q72, 8192, False) == (False, False)


def test_chunk_sizes_fit_a_sixteenth_of_the_cap():
    for shapes, seq, queries in ((Q72, 4096, 128), (Q32, 4096, 256), (G4, 4096, 256),
                                 (Q72, 8192, 64), (Q72, 2048, 256)):
        d = longrow.decide(True, seq=seq, batch=1, shapes=shapes, cap=CAP)
        assert d.queries == queries
        assert longrow.attention_held(seq, 1, shapes, d) <= CAP / longrow.CHUNK_SHARE
        assert d.rows == 2048
        assert longrow.logits_held(seq, 1, shapes, d) <= CAP / longrow.CHUNK_SHARE


def test_a_moe_model_and_an_unknown_family_keep_eager_attention():
    moe = longrow.Shapes(heads=32, vocab=151936, capped=False, family="qwen3_moe", dense=False)
    assert _on(moe, 8192) == (False, False)
    other = longrow.Shapes(heads=64, vocab=201088, capped=False, family="gpt_oss")
    assert _on(other, 8192) == (False, True)


def _certified_mac_runs():
    """(recipe, model, length) of every certified Mac recipe, and the catalog's default Mac rows."""
    from poros.catalog import raw
    from poros.recipes.presets import DEFINED

    out = [(r.key, r.model, r.settings["max_seq_length"]) for r in DEFINED if r.use == "mac"]
    out += [(m["id"], m["id"], row["seq"]) for m in raw()["model"] for row in m.get("metal", ())
            if row.get("default")]
    return out


# Heads and vocabulary of the models those name (their config.json).
_SHAPES = {
    "Qwen/Qwen2.5-0.5B-Instruct": (14, 151936), "Qwen/Qwen2.5-0.5B": (14, 151936),
    "Qwen/Qwen2.5-7B-Instruct": (28, 152064), "Qwen/Qwen2.5-7B": (28, 152064),
    "Qwen/Qwen2.5-32B-Instruct": (40, 152064), "Qwen/Qwen2.5-32B": (40, 152064),
    "Qwen/Qwen2.5-72B-Instruct": (64, 152064), "Qwen/Qwen2.5-72B": (64, 152064),
}


def _rows_of(name):
    """Rows a forward pass of this certified recipe carries: two for a pair recipe."""
    from poros.recipes import PAIRS
    from poros.recipes.presets import DEFINED

    loop = next((r.loop for r in DEFINED if r.key == name), "sft")
    return 2 if loop in PAIRS else 1


def test_no_certified_mac_run_changes():
    """Every certified Mac recipe and default Mac row the rule can size computes as before: no
    chunk, its rows a pass counted as poros.Run passes them (a pair recipe's two). By the rule
    alone, every one but mac-prefer (DPO, 512 tokens, two rows: 2.32 GiB of logits) stays whole;
    mac-prefer stays whole because a certified recipe at its shape keeps its certified path.
    (A model this table cannot size is a MoE or one whose heads and vocabulary it leaves out;
    those are sized at run time from their config, the same rule.)"""
    sized, by_rule_alone = 0, set()
    for name, model, seq in _certified_mac_runs():
        if model not in _SHAPES:
            continue
        heads, vocab = _SHAPES[model]
        shapes = longrow.Shapes(heads=heads, vocab=vocab, capped=False, family="qwen2")
        rows = _rows_of(name)
        alone = longrow.decide(None, seq=seq, batch=rows, shapes=shapes, cap=CAP)
        if alone.attention or alone.loss:
            by_rule_alone.add(name)
        d = longrow.decide(None, seq=seq, batch=rows, shapes=shapes, cap=CAP,
                           certified=(name, seq) if name.startswith("mac-") else None)
        assert (d.attention, d.loss) == (False, False), (name, seq)
        sized += 1
    assert sized >= 5
    assert by_rule_alone == {"mac-prefer"}


def test_a_pair_recipe_passes_two_rows_and_counts_them():
    cfg = SimpleNamespace(per_device_batch_size=1, recipe="dpo", dataset=None)
    assert longrow.rows_per_pass(cfg) == 2
    assert longrow.rows_per_pass(SimpleNamespace(per_device_batch_size=2, recipe="orpo")) == 4
    assert longrow.rows_per_pass(SimpleNamespace(per_device_batch_size=1, recipe="sft")) == 1


def test_mac_prefer_at_its_certified_shape_keeps_its_certified_path():
    """Counted as pairs, mac-prefer's logits whole are 2.32 GiB, past the eighth (1.55 GiB): by
    the rule alone the loss would chunk. At its certified shape it resolves to whole, with that
    reason recorded; a longer row, or the setting, leaves the certification."""
    from poros.core.config import PorosConfig

    q7 = longrow.Shapes(heads=28, vocab=152064, capped=False, family="qwen2")
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-7B-Instruct", recipe="dpo",
                      max_seq_length=512, lora_rank=16)
    assert longrow.rows_per_pass(cfg) == 2
    assert longrow.logits_bytes(512, 2, q7.vocab, False) / 2**30 == pytest.approx(2.32, abs=0.01)
    assert longrow.certified_shape(cfg) == ("mac-prefer", 512)
    alone = longrow.decide(None, seq=512, batch=2, shapes=q7, cap=CAP)
    assert alone.loss
    d = longrow.decide(None, seq=512, batch=2, shapes=q7, cap=CAP,
                       certified=longrow.certified_shape(cfg))
    assert (d.attention, d.loss) == (False, False)
    assert "mac-prefer" in d.record()["why"]["loss"]
    assert longrow.certified_shape(cfg.model_copy(update={"max_seq_length": 1024})) is None
    assert longrow.decide(True, seq=512, batch=2, shapes=q7, cap=CAP,
                          certified=("mac-prefer", 512)).loss


def test_a_certified_pair_run_trains_to_the_base_adapter(tiny, tmp_path, monkeypatch):
    """A tiny DPO run at a (stand-in) certified shape where the rule alone would chunk: settings
    unset, its record says certified and whole, and its adapter is torch.equal to the path as it
    was (mac_long_rows: false). Without the certification the same run chunks."""
    from poros.train.batch import Batch, Datum
    from poros.train.run import Run

    monkeypatch.setattr(longrow, "SHARE", 10**12)  # every path past the rule's limit
    ids = torch.randint(0, tiny.vocab, (2, 16), generator=torch.Generator().manual_seed(4))

    def train(setting, certified):
        monkeypatch.setattr(longrow, "certified_shape",
                            lambda cfg: ("mac-prefer", 16) if certified else None)
        trainer = tf._trainer(tiny, tmp_path / f"{setting}{certified}", mac_long_rows=setting,
                              recipe="dpo")
        run = Run.from_trainer(trainer)
        for _ in range(2):
            pair = Batch([Datum.from_sequence(ids[0].tolist()),
                          Datum.from_sequence(ids[1].tolist())], pairs=True, ids=[0])
            run.forward_backward(pair, loss="dpo", ref=torch.zeros(1, 2))
            run.optim_step()
        ran = trainer.config.ran_compute["mac_long_rows"]
        return ran, {n: p.detach().clone() for n, p in tf._lora(trainer).items()}

    ran, got = train(None, True)
    assert (ran["attention"], ran["loss"]) == ("eager", "whole")
    assert "mac-prefer" in ran["why"]["loss"]
    _, base = train(False, False)
    assert all(torch.equal(got[n], base[n]) for n in base)
    ran, _ = train(None, False)
    assert ran["loss"] == "chunked"


# -- the whole Mac path, tiny families on the CPU -----------------------------------------------

FAMILIES = ("qwen3", "qwen3_5_text", "gemma3_text", "gemma4_text", "gemma4")


@pytest.fixture(scope="module", params=FAMILIES)
def tiny(request, tmp_path_factory):
    return tf._checkpoint(tmp_path_factory.mktemp(request.param), request.param, vocab=fam.VOCAB,
                          **({"softcap": 3.0} if request.param.startswith("gemma4") else {}))


@pytest.fixture
def small_chunks(monkeypatch):
    """Chunks of 4 queries and 4 logit rows, so a 16-token row is really cut (by the rule a tiny
    model's row is one chunk, and one chunk computes eager's own matmuls)."""
    monkeypatch.setattr(longrow, "MIN_QUERIES", 4)
    monkeypatch.setattr(longrow, "CHUNK_SHARE", 2**40)


def _grads(trainer, batch, head=None):
    if head is not None:
        trainer.head = head
    lora = tf._lora(trainer)
    for p in lora.values():
        p.grad = None
    loss = trainer._forward_blockwise_adapter_model(batch)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in lora.items()}


class _Nudged(DeviceHead):
    """The whole loss with its gradient at the last hidden state moved by one part in a million
    (random, the same draw each time): how far the Mac path's own backward carries a change that
    small."""

    def loss(self, hidden, labels, *, normed):
        def nudge(g):
            noise = torch.randn(g.shape, generator=torch.Generator().manual_seed(1), dtype=g.dtype)
            return g + 1e-6 * g.abs().amax() * noise

        if hidden.requires_grad:
            hidden.register_hook(nudge)
        return super().loss(hidden, labels, normed=normed)


def _batch(tiny, padded):
    ids = tf._ids(tiny)
    batch = {"input_ids": ids, "labels": ids.clone()}
    if padded:
        real = torch.arange(16) < 9 if padded == "right" else torch.arange(16) >= 7
        mask = real.long().unsqueeze(0)
        batch.update(attention_mask=mask, labels=ids.masked_fill(mask == 0, -100))
    return batch


@pytest.mark.parametrize("padded", [None, "right", "left"])
def test_on_a_tiny_model_the_chunked_run_is_the_whole_run_within_rounding(
        tiny, tmp_path, padded, small_chunks):
    """The Mac path with both chunked paths against the same path computing whole, on a sliding
    window (Gemma: 4 tokens of 16) and a soft cap (Gemma 4), padded and not. The path's backward
    rounds through bf16 (the frozen weights), so moving the gradient at the last hidden state by
    one part in a million already moves adapter gradients by 1e-3 to 7e-3 of their largest: the
    chunked run may differ from the whole one by no more than five times what that nudge moves
    them, and its loss by fp32 rounding. Removing install() from the trainer's load fails
    ``ran``; a family
    routed but not computed fails ``fallbacks``."""
    trainer = tf._trainer(tiny, tmp_path, mac_long_rows=True)
    ran = trainer.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"]) == ("chunked", "chunked")
    assert ran["queries_per_chunk"] == 4 and ran["rows_per_chunk"] == 4
    gen = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in tf._lora(trainer).values():
            p.copy_(0.03 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    batch = _batch(tiny, padded)
    loss, got = _grads(trainer, batch)
    assert sum(getattr(m, chunked.STATE).fallbacks for m in _attention_modules(trainer)) == 0
    assert _attention_modules(trainer)
    mac_head = trainer.head
    whole = DeviceHead(trainer)
    trainer.model.config.get_text_config()._attn_implementation = "eager"
    trainer.model.config._attn_implementation = "eager"
    want_loss, want = _grads(trainer, batch, whole)
    _, nudged = _grads(trainer, batch, _Nudged(trainer))
    top = max(g.abs().max() for g in want.values())
    moved = max(float((nudged[n] - want[n]).abs().max() / top) for n in want)
    diff = max(float((got[n] - want[n]).abs().max() / top) for n in want)
    assert _rel(loss, want_loss) < TOL[torch.float32]
    assert diff <= 5 * moved, (diff, moved)
    assert mac_head is not whole


def test_two_chunked_runs_give_the_same_bits(tiny, tmp_path, small_chunks):
    finals = []
    for i in range(2):
        trainer = tf._trainer(tiny, tmp_path / str(i), mac_long_rows=True)
        torch.manual_seed(0)
        loss = trainer._forward_blockwise_adapter_model(
            {"input_ids": tf._ids(tiny), "labels": tf._ids(tiny)})
        loss.backward()
        finals.append((loss.detach(), {n: p.grad.clone() for n, p in tf._lora(trainer).items()}))
    assert torch.equal(finals[0][0], finals[1][0])
    assert all(torch.equal(finals[0][1][n], finals[1][1][n]) for n in finals[0][1])


def test_unset_at_short_rows_nothing_changes(tiny, tmp_path):
    """The rule leaves a 16-token row alone: eager attention, DeviceHead, and the bit-for-bit
    comparison test_families makes still holds."""
    trainer = tf._trainer(tiny, tmp_path)
    ran = trainer.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"]) == ("eager", "whole")
    assert type(trainer.head) is DeviceHead
    assert trainer.model.config.get_text_config()._attn_implementation == "eager"
    out = tf._compare(tiny, trainer)
    assert out.same_loss and out.same_grads
    assert "mac_long_rows" not in trainer.config.model_dump()


def test_a_tiny_run_trains_to_the_same_adapter_unset_and_off(tiny, tmp_path):
    """Unset at short rows is the path as it was (off): two whole runs, one adapter."""
    adapters = []
    for setting in (None, False):
        trainer = tf._trainer(tiny, tmp_path / str(setting), mac_long_rows=setting)
        data = tf.arms.token_stream(tiny.vocab, 16, 2)
        trainer.train(data, steps=2)
        adapters.append({n: p.detach().clone() for n, p in tf._lora(trainer).items()})
    assert all(torch.equal(adapters[0][n], adapters[1][n]) for n in adapters[0])


def test_the_mask_function_takes_only_the_pattern_it_computes():
    """A causal (and sliding) pattern comes back as the padding alone; any other pattern as
    eager's own dense mask."""
    pad = _pad("left")
    fn = and_masks(causal_mask_function, sliding_window_overlay(5))
    got = chunked.mask_function(batch_size=2, q_length=16, kv_length=16, mask_function=fn,
                                attention_mask=pad, local_size=5, dtype=torch.float32)
    assert torch.equal(got, pad)
    assert chunked.mask_function(batch_size=2, q_length=16, kv_length=16,
                                 mask_function=causal_mask_function, attention_mask=None,
                                 dtype=torch.float32) is None
    bidirectional = chunked.mask_function(
        batch_size=2, q_length=16, kv_length=16, mask_function=lambda b, h, q, kv: kv >= 0,
        attention_mask=None, dtype=torch.float32)
    assert bidirectional.shape == (2, 1, 16, 16)


# -- the check before a run, and the message after one -----------------------------------------

_CONFIGS = {  # the memory-deciding facts of each config.json as it ships
    "Qwen/Qwen2.5-32B-Instruct": {"model_type": "qwen2", "num_attention_heads": 40,
                                  "vocab_size": 152064, "hidden_size": 5120,
                                  "num_hidden_layers": 64, "num_key_value_heads": 8,
                                  "intermediate_size": 27648},
    "Qwen/Qwen2.5-72B-Instruct": {"model_type": "qwen2", "num_attention_heads": 64,
                                  "vocab_size": 152064, "hidden_size": 8192,
                                  "num_hidden_layers": 80, "num_key_value_heads": 8,
                                  "intermediate_size": 29568},
    "google/gemma-4-31B-it": {"model_type": "gemma4", "text_config": {
        "model_type": "gemma4_text", "num_attention_heads": 32, "vocab_size": 262144,
        "final_logit_softcapping": 30.0, "num_experts": None, "enable_moe_block": False,
        "hidden_size": 5376, "num_hidden_layers": 60, "num_key_value_heads": 16,
        "head_dim": 256, "intermediate_size": 21504}},
}


@pytest.fixture
def mac_check(monkeypatch):
    """The reference Mac's pool, and the three models' config.json as they ship (heads, vocab,
    soft cap), with no network."""
    from poros.metal import plan, table

    monkeypatch.setattr(longrow, "_config", lambda model, revision: _CONFIGS.get(model))
    monkeypatch.setattr(longrow, "cap_bytes", lambda *a: CAP)
    mem = table.memory_of(table.REFERENCE)
    reserve, total = table.os_reserve_gb(mem) / plan.GB_PER_GIB, mem / 2**30

    def allows(model, seq, setting=None):
        from poros.core.config import PorosConfig

        cfg = PorosConfig(model_name_or_path=model, max_seq_length=seq, store="ssd",
                          store_path="/x", mac_long_rows=setting)
        return plan.floor_for(cfg)[0] + reserve <= total, cfg

    return SimpleNamespace(allows=allows, reserve=reserve, total=total, plan=plan)


@pytest.mark.parametrize(("model", "seq", "setting", "allowed"), [
    # what trained before the build (eager, whole) stays allowed with the paths whole
    ("Qwen/Qwen2.5-72B-Instruct", 128, None, True),
    ("Qwen/Qwen2.5-72B-Instruct", 1024, False, True),
    ("Qwen/Qwen2.5-32B-Instruct", 1024, False, True), ("google/gemma-4-31B-it", 1024, False, True),
    # gemma-4 at 2,048 passed the old check and failed every run (its logits): refused whole
    ("google/gemma-4-31B-it", 2048, False, False),
    # with the rule's chunked paths
    ("Qwen/Qwen2.5-32B-Instruct", 2048, None, True), ("google/gemma-4-31B-it", 2048, None, True),
    ("Qwen/Qwen2.5-72B-Instruct", 1024, None, True),
])
def test_the_check_counts_attention_and_logits_as_the_run_holds_them(mac_check, model, seq,
                                                                    setting, allowed):
    """Taking the attention term out lets gemma-4 at 2,048 whole through again; counting the whole
    logits on top of the table's per-token figure refuses 72B and gemma-4 at 1,024, which train."""
    assert mac_check.allows(model, seq, setting)[0] is allowed


def test_a_refusal_names_the_longest_length_the_check_allows(mac_check):
    _, cfg = mac_check.allows("Qwen/Qwen2.5-72B-Instruct", 8192)
    longest = mac_check.plan.longest_allowed(cfg, mac_check.reserve, mac_check.total)
    assert longest and longest % mac_check.plan.LENGTH_STEP == 0
    assert mac_check.allows("Qwen/Qwen2.5-72B-Instruct", longest)[0]
    assert not mac_check.allows("Qwen/Qwen2.5-72B-Instruct",
                                longest + mac_check.plan.LENGTH_STEP)[0]


def _cap_trainer(ran):
    return SimpleNamespace(
        optimizer=SimpleNamespace(zero_grad=lambda set_to_none: None),
        _release_retained_forward_blocks=lambda: None, global_step=0,
        config=SimpleNamespace(ran_compute={"mac_long_rows": ran}, model_name_or_path="x",
                               max_seq_length=4096))


def test_an_allocator_refusal_says_shorten_the_row_not_close_apps(monkeypatch):
    from poros.metal import plan, watchdog

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(plan, "longest_here", lambda cfg: (1600, False))
    exc = RuntimeError("MPS backend out of memory (MPS allocated: 11.38 GiB, other allocations: "
                       "258.70 MiB, max allowed: 12.43 GiB). Tried to allocate 1024.00 MiB")
    whole = {"attention": "eager", "loss": "whole", "why": {},
             "true_chunks": ["attention", "loss"]}
    err = watchdog.oom_error(_cap_trainer(whole), exc=exc)
    assert err.info.message == f"{watchdog.CAP_WHY} at step 0."
    said = err.info.remediation
    assert "Close other apps" not in said and "runs continue" not in said
    assert watchdog.CAP_SHORTER in said and "1,600" in said and "mac_long_rows: true" in said
    assert "the plan allows up to" in said  # a figure the arithmetic gives, not a run's
    both = {"attention": "chunked", "loss": "chunked", "why": {}}
    assert "mac_long_rows" not in watchdog.oom_error(_cap_trainer(both), exc=exc).info.remediation
    # the watchdog's own stop (pressure, swap) keeps its words
    assert "Close other apps" in watchdog.oom_error(_cap_trainer(both)).info.remediation


# -- poros.Run, the path `poros train` takes ----------------------------------------------------


def test_through_poros_run_the_chunked_logprobs_are_used_and_match(tiny, tmp_path, small_chunks,
                                                                   monkeypatch):
    """Run.forward_backward (every recipe: the CLI's path) takes log p(target) from the chunked
    head where the rule chunks the loss. Its loss is the whole run's to fp32 rounding; adapter
    gradients within 3e-2 of their largest (this path's backward rounds through bf16: a 1e-6 nudge
    at the hidden state alone moves them up to 7e-3). Removing the call in run.py fails ``used``."""
    from poros.train.batch import Batch, Datum
    from poros.train.run import Run

    used = []
    real = chunked.logprobs

    def spy(*a, **k):
        used.append(1)
        return real(*a, **k)

    monkeypatch.setattr(chunked, "logprobs", spy)
    ids = torch.randint(0, tiny.vocab, (16,), generator=torch.Generator().manual_seed(4))
    results = {}
    for setting in (True, False):
        trainer = tf._trainer(tiny, tmp_path / str(setting), mac_long_rows=setting)
        gen = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for p in tf._lora(trainer).values():
                p.copy_(0.03 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        run = Run.from_trainer(trainer)
        out = run.forward_backward(Batch([Datum.from_sequence(ids.tolist())]))
        results[setting] = (out.loss, {n: p.grad.clone() for n, p in tf._lora(trainer).items()})
    assert used, "the chunked log-probs were not used"
    (l1, g1), (l2, g2) = results[True], results[False]
    assert abs(l1 - l2) <= 1e-5 * abs(l2)
    top = max(g.abs().max() for g in g2.values())
    assert max(float((g1[n] - g2[n]).abs().max() / top) for n in g2) < 3e-2


def test_the_chunked_paths_run_under_deterministic_algorithms():
    """A Mac run trains with torch.use_deterministic_algorithms(True); the chunked paths use no
    op that has no deterministic kernel there (a scatter_add_ did, on mps). On the CPU this
    catches the ops that refuse here too; the rest is a list: no scatter in the module."""
    import inspect
    import re

    calls = re.findall(r"\.(scatter\w*|index_put_?|index_add_?)\(", inspect.getsource(chunked))
    assert not calls
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        _loss_pair(torch.float32, 3.0)
        _both(torch.float32, "left", 5, 3.0, 3)
    finally:
        torch.use_deterministic_algorithms(before)


def test_a_dense_config_that_names_an_empty_expert_count_is_dense():
    """gemma-4-31B's config.json has num_experts: null: the check counts its long-row terms (read
    as a MoE config, it kept the table's floor and named 2,048 as its longest, not 2,304)."""
    assert not longrow.has_experts(_CONFIGS["google/gemma-4-31B-it"])
    assert longrow.has_experts({"text_config": {"num_experts": 128}})
    assert longrow.has_experts({"num_local_experts": 8})


@pytest.mark.parametrize("model", sorted(_CONFIGS))
def test_the_floor_never_falls_as_a_row_grows_under_one_decision(mac_check, model):
    """Where the rule turns a path to chunks the floor drops (that is what chunking saves); under
    one decision it never falls. Counting a chunk's rounded size instead of its budget let
    Qwen2.5-72B's fall from 1,536 to 1,600 tokens, both chunked (refused, then allowed)."""
    from poros.core.config import PorosConfig

    seen = []
    for seq in range(64, 8193, 64):
        cfg = PorosConfig(model_name_or_path=model, max_seq_length=seq, store="ssd",
                          store_path="/x")
        d = longrow.check_terms(cfg)[1]
        seen.append(((d.attention, d.loss), mac_check.plan.floor_for(cfg)[0]))
    assert all(b >= a for (da, a), (db, b) in zip(seen, seen[1:]) if da == db)



@pytest.mark.parametrize(("model", "seq", "setting", "refused", "says"), [
    # a run here trained at least this long: never refused, whatever the floor says
    ("Qwen/Qwen2.5-32B-Instruct", 2048, None, False, "not measured"),  # the floor allows it
    ("Qwen/Qwen2.5-72B-Instruct", 128, None, False, "not measured"),
    ("google/gemma-4-31B-it", 2304, None, False, "succeeded at 2,304 tokens"),
    ("Qwen/Qwen2.5-72B-Instruct", 1536, None, False, "succeeded at 1,536 tokens"),
    # a run here at this length or shorter did not train: refused, naming the longest that did
    ("Qwen/Qwen2.5-32B-Instruct", 3008, None, True, "failed at 3,008 tokens, while 2,048 tokens "
                                                    "was the longest that succeeded"),
    ("Qwen/Qwen2.5-72B-Instruct", 4096, None, True, "1,536 tokens was the longest that succeeded"),
    # between, the floor decides; a refusal names the measured length, not the arithmetic's
    ("Qwen/Qwen2.5-72B-Instruct", 1600, None, True, "the longest measured training run on a Mac "
                                                    "of this class was 1,536 tokens"),
    # another setting than the measured one: the floor alone
    ("google/gemma-4-31B-it", 2304, False, True, "needs at least"),
])
def test_where_a_run_measured_the_edge_it_decides(mac_check, monkeypatch, model, seq, setting,
                                                  refused, says):
    """The floor let Qwen2.5-32B through at 3,008 (it stopped after one update) and refused
    gemma-4-31B at 2,304 (it trained): docs/validation/metal/m4_16gb/long_rows/measured.json."""
    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan import cells as plan_cells
    from poros.plan import make as plan_make

    monkeypatch.setattr(plan_cells, "MAC_CELLS", [])
    cfg = PorosConfig(model_name_or_path=model, max_seq_length=seq, store="ssd", store_path="/x",
                      dataset="synthetic", max_steps=2, mac_long_rows=setting)
    p = plan_make.make_plan(cfg, model_type="qwen2", support="validated", entry="dense",
                            gpu=table.plan_gpu("apple-m4-10gpu-16gb"))
    assert (p.fits is False) is refused, p.fit_basis
    assert says in p.fit_basis


def test_the_measured_edges_are_the_receipts():
    """Each (longest trained, shortest not) in MEASURED is what the committed receipt's runs say."""
    import json

    from tests import benchmark_logs

    doc = json.loads(benchmark_logs.benchmark_log(longrow.MEASURED_RECEIPT).read_text())
    for _, (trained, failed), model in longrow.MEASURED["apple-m4-10gpu-16gb"]:
        runs = [r for r in doc["runs"]
                if r["model"] == model and r["setting"] in ("unset", "--force")]
        ok = [r["seq"] for r in runs
              if r["outcome"] == "trained" and not r["past_watchdog_swap_stop"]]
        bad = [r["seq"] for r in runs if r["outcome"] != "trained"]
        assert max(ok) == trained and min(bad) == failed, model



def test_a_measurement_speaks_only_where_it_overrules_the_floor(mac_check, monkeypatch):
    """At a length the floor allows, the check's words are as they were before the table."""
    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan import cells as plan_cells
    from poros.plan import make as plan_make

    monkeypatch.setattr(plan_cells, "MAC_CELLS", [])
    for seq in (128, 512, 1024):
        cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-72B-Instruct", max_seq_length=seq,
                          store="ssd", store_path="/x", dataset="synthetic", max_steps=2)
        p = plan_make.make_plan(cfg, model_type="qwen2", support="validated", entry="dense",
                                gpu=table.plan_gpu("apple-m4-10gpu-16gb"))
        assert "measured.json" not in p.fit_basis


# -- ignored and out-of-range targets ------------------------------------------------------------


def test_logprobs_give_an_ignored_target_what_token_logprobs_gives():
    """A target of -100 (cross-entropy's ignore index) at a position the mask keeps: 0 and no
    gradient, as poros.train.run.token_logprobs takes it of the whole logits (it read as token 0
    here, and trained that position toward it)."""
    from poros.train.batch import Batch, Datum
    from poros.train.run import token_logprobs

    g = torch.Generator().manual_seed(2)
    vocab, hidden, n = 40000, 16, 12
    head = ChunkedHead(torch.randn(vocab, hidden, generator=g).to(torch.bfloat16))
    targets = torch.randint(0, vocab, (n,), generator=g).tolist()
    targets[3] = targets[7] = -100
    batch = Batch([Datum(tokens=list(range(n)), target_tokens=targets)])
    h0 = torch.randn(1, n, hidden, generator=g)
    a, b = h0.clone().requires_grad_(True), h0.clone().requires_grad_(True)
    want = token_logprobs(head(a), batch)
    t = batch.tensors("cpu")
    got = chunked.logprobs(b, t["target"], head, None, 5) * t["mask"]
    assert want[0, 3] == 0 and got[0, 3] == 0 and got[0, 7] == 0
    assert _rel(got, want) < TOL[torch.float32]
    want.sum().backward()
    got.sum().backward()
    assert torch.equal(b.grad[0, 3], torch.zeros(hidden)) and torch.equal(b.grad[0, 7],
                                                                           torch.zeros(hidden))
    # The gradient, w[target] - softmax(w h) @ w over 40,000 rows, against fp64 and against
    # token_logprobs'. In fp32 it rounds in the logits (up to 27 here: rounding them alone puts
    # the gradient 6.5e-6 from fp64 on x86), and on an M4 in the softmax and the 40,000-term sum
    # too (each up to 2.7e-5 there in a plain fp32 computation). Measured over eight seeds, each
    # path against fp64 and the two against each other: x86 (torch 2.10 and 2.14) 4.9e-6 and
    # 9.5e-6, an M4 (torch 2.15) 1.31e-5 and 1.78e-5; the macOS runner had the two 1.33e-5
    # apart. TOL's 1e-5 is below that, so the gradient has its own bound, 2.8 times the worst
    # measured.
    w, h = head.rows.double(), h0.double()[0]
    exact = torch.stack([torch.zeros(hidden, dtype=torch.float64) if tg < 0
                         else w[tg] - torch.softmax(w @ h[i], 0) @ w
                         for i, tg in enumerate(targets)])
    assert _rel(b.grad[0], exact) < GRAD_TOL
    assert _rel(b.grad, a.grad) < GRAD_TOL


@pytest.mark.parametrize("bad", [-1, 40000, -101])
def test_logprobs_refuse_a_target_outside_the_vocabulary(bad):
    """Any other target outside the vocabulary is refused, as cross-entropy refuses it (it was
    clamped to the nearest token)."""
    head = ChunkedHead(torch.randn(40000, 8).to(torch.bfloat16))
    target = torch.tensor([[1, bad, 2]])
    with pytest.raises(ValueError):
        chunked.logprobs(torch.randn(1, 3, 8), target, head, None, 4)


# -- the fallback to eager ------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["non-causal", "decode"])
def test_a_fallback_hands_eager_the_mask_the_call_had(monkeypatch, case):
    """A call the chunked attention does not compute goes to the family's eager attention with
    the mask it came with: no causal T x T mask made up for a non-causal call or for a cached
    decode (one query against many keys), and its scaling resolved from the module."""
    seen = {}

    def eager(module, q, k, v, mask, **kw):
        seen["mask"], seen["scaling"] = mask, kw.get("scaling")
        return q.transpose(1, 2), None

    monkeypatch.setattr(chunked, "_eager_of", lambda module: eager)
    module = SimpleNamespace(is_causal=case != "non-causal", training=False, head_dim=8,
                             scaling=0.5)
    setattr(module, chunked.STATE, chunked._Routed(4))
    q = torch.randn(1, 2, 1 if case == "decode" else 16, 8)
    k = v = torch.randn(1, 2, 16, 8)
    chunked.attention_forward(module, q, k, v, None)
    assert seen["mask"] is None and seen["scaling"] == 0.5


# -- the mask check -------------------------------------------------------------------------------


def _causal_but(q_row, k_col, window=None):
    """transformers' causal (and sliding) pattern, except that query ``q_row`` cannot see key
    ``k_col``: a mask no sampled row shows."""
    base = causal_mask_function if not window else and_masks(causal_mask_function,
                                                             sliding_window_overlay(window))

    def fn(b, h, q, kv):
        return base(b, h, q, kv) & ~((q == q_row) & (kv == k_col))

    return fn


@pytest.mark.parametrize(("t", "q_row", "k_col", "window"),
                         [(16, 3, 0, None), (64, 37, 30, 16), (64, 50, 50, None)])
def test_a_mask_that_differs_at_any_row_goes_to_eager(t, q_row, k_col, window):
    """Every row is checked: a mask that differs from the index pattern at one row the old
    probe did not sample (query 3 of 16 kept from key 0; one edge deep in a windowed row) comes
    back as eager's own mask, never dropped."""
    got = chunked.mask_function(batch_size=1, q_length=t, kv_length=t,
                                mask_function=_causal_but(q_row, k_col, window),
                                attention_mask=None, local_size=window, dtype=torch.float32)
    assert isinstance(got, torch.Tensor) and got.shape == (1, 1, t, t)
    assert got[0, 0, q_row, k_col] == torch.finfo(torch.float32).min


def test_a_mask_function_that_raises_goes_to_eager():
    """A mask function that cannot be evaluated here (a tensor on another device, say) is a
    mismatch, not an error."""
    def fn(b, h, q, kv):
        raise RuntimeError("Expected all tensors to be on the same device")

    with pytest.raises(RuntimeError):  # eager's own builder evaluates it too, and says so
        chunked.mask_function(batch_size=1, q_length=8, kv_length=8, mask_function=fn,
                              attention_mask=None, dtype=torch.float32)
    assert chunked._agrees(fn, None, 1, 8, None, torch.device("cpu")) is False


def test_run_logprobs_never_asks_for_a_second_forward(tiny, tmp_path, small_chunks, monkeypatch):
    """Once its forward has run, run_logprobs answers from that forward: a hidden state the
    chunked head does not take (not fp32) goes through the whole logits, never back to Run for a
    second forward in the same micro-pass."""
    from poros.train.batch import Batch, Datum
    from poros.train.run import token_logprobs

    trainer = tf._trainer(tiny, tmp_path, mac_long_rows=True)
    real, calls = trainer._forward_train_logits, []

    def forward(batch, hidden_only=False):
        calls.append(hidden_only)
        hidden, labels = real(batch, hidden_only=hidden_only)
        return hidden.to(torch.float64), labels  # a dtype the chunked head does not take

    monkeypatch.setattr(trainer, "_forward_train_logits", forward)
    ids = tf._ids(tiny)[0].tolist()
    batch = Batch([Datum.from_sequence(ids)])
    feed = batch.tensors("cpu")
    got = trainer.head.run_logprobs(feed, batch)
    assert got is not None and calls == [True]
    with torch.no_grad():
        want = token_logprobs(trainer._logits_from_hidden(
            real(feed, hidden_only=True)[0].to(torch.float64)), batch)
    assert _rel(got.detach(), want) < 1e-6


def test_a_scoring_pass_takes_the_chunked_logprobs(tiny, tmp_path, small_chunks, monkeypatch):
    """Run.forward (eval, scoring, and Run.reference, which DPO and its kin take before training)
    never makes the whole logits where the rule chunks the loss: the same log-probabilities as
    the whole path, from the chunked head."""
    from poros.train.batch import Batch, Datum
    from poros.train.run import Run

    ids = tf._ids(tiny)[0].tolist()
    out = {}
    for setting in (True, False):
        trainer = tf._trainer(tiny, tmp_path / str(setting), mac_long_rows=setting)
        whole = []
        real = trainer._logits_from_hidden

        def counted(*a, real=real, whole=whole, **k):
            whole.append(1)
            return real(*a, **k)

        monkeypatch.setattr(trainer, "_logits_from_hidden", counted)
        lp = Run.from_trainer(trainer).forward(Batch([Datum.from_sequence(ids)])).logprobs
        out[setting] = (lp, len(whole))
    assert out[True][1] == 0 and out[False][1] > 0
    assert _rel(out[True][0], out[False][0]) < TOL[torch.float32]


def test_a_pair_pass_is_floored_for_both_its_rows(mac_check, monkeypatch):
    """A DPO pass carries chosen and rejected: its floor is never less than one row's (the credit
    for the logits a chunked loss does not hold came off the table's one-row floor once per row),
    and no credit takes a floor under the model's own memory."""
    from poros.core.config import PorosConfig
    from poros.metal import table

    def floor(recipe, model="google/gemma-4-31B-it", seq=4096):
        cfg = PorosConfig(model_name_or_path=model, max_seq_length=seq, store="ssd",
                          store_path="/x", recipe=recipe)
        return mac_check.plan.floor_for(cfg)[0]

    assert floor("dpo") >= floor("sft")
    monkeypatch.setattr(table, "floor_gb", lambda model, seq: 4.0 + 1e-7 * seq)  # tiny per-token
    assert floor("dpo") >= 4.0 / mac_check.plan.GB_PER_GIB


def test_a_measured_edge_matches_the_rows_and_the_paths_that_were_measured(mac_check):
    """The edges were measured with one row a pass and the rule's own paths: a DPO run (two rows
    a pass) takes none of them; mac_long_rows: true, where it resolves to the same paths and
    chunk sizes as the rule, takes them (it was refused at a length that trained)."""
    from poros.core.config import PorosConfig

    def cfg(**over):
        fields = dict(model_name_or_path="google/gemma-4-31B-it", max_seq_length=2304,
                      store="ssd", store_path="/x")
        return PorosConfig(**{**fields, **over})

    here = "apple-m4-10gpu-16gb"
    assert longrow.measured_edge(cfg(), here) == (2304, 4096)
    assert longrow.measured_edge(cfg(recipe="dpo"), here) is None
    assert longrow.measured_edge(cfg(mac_long_rows=True), here) == (2304, 4096)
    assert longrow.measured_edge(cfg(mac_long_rows=False), here) is None
    # at 512 tokens true chunks attention too, which the rule does not: not the measured paths
    assert longrow.measured_edge(cfg(mac_long_rows=True, max_seq_length=512), here) is None


def test_the_floor_takes_the_planned_macs_cap_not_this_machines(mac_check, monkeypatch):
    """A plan for a 16 GB M4 made on a larger machine sizes the chunks with the M4's cap: the
    larger machine's cap made the chunk budget, and so the floor, larger."""
    import re

    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan import cells as plan_cells
    from poros.plan import make as plan_make

    here = "apple-m4-10gpu-16gb"
    monkeypatch.setattr(longrow, "cap_bytes",
                        lambda device_class_=None: CAP if device_class_ == here else 64 * 2**30)
    monkeypatch.setattr(plan_cells, "MAC_CELLS", [])
    cfg = PorosConfig(model_name_or_path="google/gemma-4-31B-it", max_seq_length=3072,
                      store="ssd", store_path="/x", dataset="synthetic", max_steps=2)
    p = plan_make.make_plan(cfg, model_type="gemma4", support="validated", entry="dense",
                            gpu=table.plan_gpu(here))
    said = float(re.search(r"needs at least ([0-9.]+) GiB", p.fit_basis).group(1))
    assert said == round(mac_check.plan.floor_for(cfg, cap=CAP)[0], 1)


def test_a_model_with_attention_dropout_keeps_eager_attention_and_says_so():
    """Attention dropout in training sends every call to eager: the rule takes eager attention
    for such a model from the start (and the check counts the whole scores), never a record of
    chunked attention over calls that ran eager."""
    shapes = longrow.Shapes(heads=40, vocab=152064, capped=False, family="qwen2", dropout=0.1)
    d = longrow.decide(None, seq=4096, batch=1, shapes=shapes, cap=CAP)
    assert not d.attention and d.loss and "dropout" in d.why["attention"]
    assert longrow.decide(True, seq=4096, batch=1, shapes=shapes, cap=CAP).attention is False
    assert longrow.Shapes.of({"model_type": "qwen2", "num_attention_heads": 2, "vocab_size": 9,
                              "attention_dropout": 0.1}).dropout == 0.1


def test_a_runtime_fallback_is_recorded_with_its_reason(monkeypatch):
    """A call the chunked attention hands to eager while the run's record says chunked is
    recorded, once per reason."""
    class Trainer:  # what the state records into: compute.note
        def __init__(self):
            self.config = SimpleNamespace(ran_compute={})
            self.compute = SimpleNamespace(note=lambda **ran: self.config.ran_compute.update(ran))

    monkeypatch.setattr(chunked, "_eager_of", lambda module: (lambda m, q, *a, **k:
                                                              (q.transpose(1, 2), None)))
    trainer = Trainer()
    module = SimpleNamespace(is_causal=True, training=True, head_dim=8, scaling=0.5)
    setattr(module, chunked.STATE, chunked._Routed(4, trainer, {"attention": "chunked"}))
    q = k = v = torch.randn(1, 2, 16, 8)
    for _ in range(3):
        chunked.attention_forward(module, q, k, v, None, dropout=0.1)
    said = trainer.config.ran_compute["mac_long_rows"]["attention_fallbacks"]
    assert len(said) == 1 and "dropout" in said[0]
    assert getattr(module, chunked.STATE).fallbacks == 3


# -- resume ---------------------------------------------------------------------------------------


def test_a_resume_keeps_the_paths_its_checkpoint_ran(tiny, tmp_path, monkeypatch):
    """A checkpoint written before the long-row paths (its ran_compute records none) resumes on
    eager attention and the whole loss, whatever the rule says now, and trains to the adapter of
    the run that never stopped; a checkpoint that records its paths resumes on them."""
    import json as _json

    from poros.core.errors import PorosCancelledError

    monkeypatch.setattr(longrow, "SHARE", 10**12)  # the rule would chunk everything now
    data = lambda: tf.arms.token_stream(tiny.vocab, 16, 4)  # noqa: E731

    def adapter(trainer):
        return {n: p.detach().clone() for n, p in tf._lora(trainer).items()}

    whole = tf._trainer(tiny, tmp_path / "whole", mac_long_rows=False)
    whole.train(data(), steps=4)
    want = adapter(whole)

    first = tf._trainer(tiny, tmp_path / "run", mac_long_rows=False)
    with pytest.raises(PorosCancelledError) as stopped:
        first.train(data(), steps=4, should_stop=lambda: first.global_step == 2)
    ckpt = stopped.value.checkpoint
    from pathlib import Path

    cfg_file = Path(ckpt) / "poros_config.json"
    saved = _json.loads(cfg_file.read_text())
    saved.pop("mac_long_rows", None)  # as a 1.0.0 checkpoint wrote it
    (saved.get("ran_compute") or {}).pop("mac_long_rows", None)
    cfg_file.write_text(_json.dumps(saved))

    second = tf._trainer(tiny, tmp_path / "run")  # settings unset
    assert second.config.ran_compute["mac_long_rows"]["loss"] == "chunked"
    second.train(data(), steps=4, resume_from=ckpt)
    ran = second.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"]) == ("eager", "whole")
    got = adapter(second)
    assert all(torch.equal(got[n], want[n]) for n in want)


def test_a_checkpoint_that_records_its_paths_resumes_on_them(tiny, tmp_path):
    """Recorded paths and chunk sizes win over this run's own decision at a resume."""
    trainer = tf._trainer(tiny, tmp_path)  # 16 tokens: the rule keeps both whole
    assert trainer.config.ran_compute["mac_long_rows"]["loss"] == "whole"
    saved = {"ran_compute": {"mac_long_rows": {
        "attention": "chunked", "loss": "chunked", "queries_per_chunk": 4, "rows_per_chunk": 4,
        "why": {"attention": "x", "loss": "y"}}}}
    chunked.keep_checkpoint_long_rows(trainer, saved)
    ran = trainer.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"], ran["queries_per_chunk"], ran["rows_per_chunk"]) == (
        "chunked", "chunked", 4, 4)
    assert trainer.head.decision.rows == 4
    assert {getattr(m, chunked.STATE).queries for m in _attention_modules(trainer)} == {4}
    chunked.keep_checkpoint_long_rows(trainer, {"ran_compute": {"fused_compute": False}})
    ran = trainer.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"]) == ("eager", "whole")
    assert type(trainer.head) is DeviceHead
    assert trainer.model.config.get_text_config()._attn_implementation == "eager"


def test_every_routed_family_hands_attention_its_window():
    """The chunked attention takes the window from the call: every routed family's attention
    passes its layer's sliding_window, or its config has none. Mistral's config carries a window
    its attention does not pass (a windowed row past it would be computed fully causal)."""
    import importlib
    import inspect

    assert "mistral" not in longrow.FAMILIES
    for family, module in (("qwen2", "qwen2"), ("qwen3", "qwen3"), ("gemma3_text", "gemma3"),
                           ("gemma4_text", "gemma4"), ("muse_glimmer_text", "muse_glimmer")):
        src = inspect.getsource(importlib.import_module(
            f"transformers.models.{module}.modeling_{module}"))
        assert family in longrow.FAMILIES and "sliding_window=self.sliding_window" in src


# -- the routed state lives on the model --------------------------------------------------------


def _attention_modules(trainer):
    return [m for m in trainer.model.modules() if hasattr(m, chunked.STATE)]


def test_two_routed_trainers_keep_their_own_fallbacks(tiny, tmp_path):
    """A fallback in one trainer's model goes to that trainer's record alone; the query chunk
    size and the reasons said are the model's own, nothing process-wide."""
    a = tf._trainer(tiny, tmp_path / "a", mac_long_rows=True)
    b = tf._trainer(tiny, tmp_path / "b", mac_long_rows=True)
    mods_a, mods_b = _attention_modules(a), _attention_modules(b)
    assert mods_a and mods_b
    assert getattr(mods_a[0], chunked.STATE) is not getattr(mods_b[0], chunked.STATE)
    getattr(mods_a[0], chunked.STATE).fell_back("dropout in training")
    assert a.config.ran_compute["mac_long_rows"]["attention_fallbacks"] == ["dropout in training"]
    assert "attention_fallbacks" not in b.config.ran_compute["mac_long_rows"]


def test_a_dropped_trainer_is_not_kept_alive_by_its_routing(tiny, tmp_path):
    """Nothing module-level holds a routed trainer: once dropped it is collected, with its
    model and optimizer, before the next load."""
    import gc
    import weakref

    trainer = tf._trainer(tiny, tmp_path, mac_long_rows=True)
    assert _attention_modules(trainer)
    ref = weakref.ref(trainer)
    del trainer
    gc.collect()
    assert ref() is None


def test_unrouting_leaves_no_state(tiny, tmp_path):
    trainer = tf._trainer(tiny, tmp_path, mac_long_rows=True)
    assert _attention_modules(trainer)
    chunked.keep_checkpoint_long_rows(trainer, {"ran_compute": {"fused_compute": False}})
    assert not _attention_modules(trainer)


def test_a_fallback_reads_a_wider_padding_mask_as_eager_does(monkeypatch):
    """A non-causal call with a right-padded 2-D mask wider than its keys: the keys' part is the
    mask's first kv columns, as transformers' mask builders and eager attention read it."""
    monkeypatch.setattr(chunked, "_eager_of", lambda module: gemma4_eager)
    module = SimpleNamespace(is_causal=False, training=False, head_dim=8, scaling=8 ** -0.5,
                             num_key_value_groups=1)
    setattr(module, chunked.STATE, chunked._Routed(4))
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, 2, 4, 8, generator=g)
    k = v = torch.randn(1, 2, 6, 8, generator=g)
    pad = torch.tensor([[True, True, True, True, False, False, False, False]])
    got, _ = chunked.attention_forward(module, q, k, v, pad)
    low = torch.finfo(torch.float32).min
    mask = torch.where(pad[:, None, None, :6], torch.zeros(()), torch.full((), low))
    want, _ = gemma4_eager(module, q, k, v, mask, dropout=0.0, scaling=8 ** -0.5)
    assert torch.equal(got, want)


def test_the_allocator_remedy_offers_the_setting_only_where_it_would_chunk(monkeypatch):
    """The remedy reads the decision's structured record (true_chunks: what mac_long_rows: true
    would chunk), never its wording: a model with attention dropout and its loss already chunked
    is not told to set it; a whole path the setting would chunk is."""
    from poros.metal import plan, watchdog

    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(plan, "longest_here", lambda cfg: (None, False))
    exc = RuntimeError("MPS backend out of memory (max allowed: 12.43 GiB)")
    shapes = longrow.Shapes(heads=40, vocab=152064, capped=False, family="qwen2", dropout=0.1)
    dropout = longrow.decide(None, seq=4096, batch=1, shapes=shapes, cap=CAP).record()
    assert dropout["true_chunks"] == ["loss"]
    said = watchdog.oom_error(_cap_trainer(dropout), exc=exc).info.remediation
    assert "mac_long_rows" not in said
    plain = longrow.Shapes(heads=40, vocab=152064, capped=False, family="qwen2")
    off = longrow.decide(False, seq=4096, batch=1, shapes=plain, cap=CAP).record()
    assert off["true_chunks"] == ["attention", "loss"]
    assert "mac_long_rows: true" in watchdog.oom_error(_cap_trainer(off),
                                                        exc=exc).info.remediation


# -- a resume is sized and run on its checkpoint's paths -----------------------------------------


def _checkpoint_dir(tmp_path, record):
    import json as _json

    d = tmp_path / "checkpoint-1"
    d.mkdir(parents=True)
    ran = {"fused_compute": False, **({"mac_long_rows": record} if record is not None else {})}
    (d / "poros_config.json").write_text(_json.dumps({"ran_compute": ran}))
    return d


MEASURED_G4 = {"attention": "chunked", "loss": "chunked", "queries_per_chunk": 512,
               "rows_per_chunk": 2048, "true_chunks": ["attention", "loss"], "why": {}}


def test_a_resume_is_sized_on_its_checkpoints_paths(mac_check, tmp_path, monkeypatch, caplog):
    """The measured gemma-4-31B run at 2,304 tokens, reopened with mac_long_rows: false: the
    check takes the checkpoint's chunked paths (the checkpoint wins, with a warning) and does not
    refuse what trained; a 1.0.0 checkpoint (no record) is sized eager and whole."""
    import logging

    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan import cells as plan_cells
    from poros.plan import make as plan_make

    monkeypatch.setattr(plan_cells, "MAC_CELLS", [])

    def cfg(setting=None):
        return PorosConfig(model_name_or_path="google/gemma-4-31B-it", max_seq_length=2304,
                           store="ssd", store_path="/x", dataset="synthetic", max_steps=2,
                           mac_long_rows=setting)

    def plan(c):
        return plan_make.make_plan(c, model_type="gemma4", support="validated", entry="dense",
                                   gpu=table.plan_gpu("apple-m4-10gpu-16gb"))

    assert plan(cfg(False)).fits is False  # sized whole, as the setting alone says
    c = cfg(False)
    with caplog.at_level(logging.WARNING):
        longrow.adopt_checkpoint(c, str(_checkpoint_dir(tmp_path / "a", MEASURED_G4)))
    assert "checkpoint" in caplog.text
    d = longrow.check_terms(c)[1]
    assert (d.attention, d.loss) == (True, True)
    assert plan(c).fits is not False
    legacy = cfg()
    longrow.adopt_checkpoint(legacy, str(_checkpoint_dir(tmp_path / "b", None)))
    d = longrow.check_terms(legacy)[1]
    assert (d.attention, d.loss) == (False, False)


def test_a_resume_against_its_setting_trains_on_its_checkpoints_paths(tiny, tmp_path,
                                                                      small_chunks, caplog):
    """A chunked run stopped at update 2, reopened with mac_long_rows: false as the CLI reopens
    it (the checkpoint adopted before the load): it loads chunked, says the setting yields, and
    trains to the adapter of the chunked run that never stopped."""
    import logging

    from poros.core.config import PorosConfig
    from poros.core.errors import PorosCancelledError

    data = lambda: tf.arms.token_stream(tiny.vocab, 16, 4)  # noqa: E731

    def adapter(trainer):
        return {n: p.detach().clone() for n, p in tf._lora(trainer).items()}

    whole = tf._trainer(tiny, tmp_path / "straight", mac_long_rows=True)
    whole.train(data(), steps=4)
    want = adapter(whole)
    first = tf._trainer(tiny, tmp_path / "run", mac_long_rows=True)
    with pytest.raises(PorosCancelledError) as stopped:
        first.train(data(), steps=4, should_stop=lambda: first.global_step == 2)
    ckpt = str(stopped.value.checkpoint)

    cfg = PorosConfig(
        model_name_or_path=str(tiny.source), store="ram", max_seq_length=16,
        store_path=str(tiny.root / "store"), gradient_accumulation_steps=1, max_steps=2,
        lora_dropout=0.0, learning_rate=1e-2, warmup_steps=0, save_steps=0, eval_steps=0,
        output_dir=str(tmp_path / "run"), progress=False, lora_rank=4, lora_alpha=8,
        mac_long_rows=False)
    with caplog.at_level(logging.WARNING):
        longrow.adopt_checkpoint(cfg, ckpt)
    assert "checkpoint" in caplog.text
    second = tf.arms.CpuDouble.from_pretrained(str(tiny.source), config=cfg, check_fit=False)
    ran = second.config.ran_compute["mac_long_rows"]
    assert (ran["attention"], ran["loss"]) == ("chunked", "chunked")
    second.train(data(), steps=4, resume_from=ckpt)
    got = adapter(second)
    assert all(torch.equal(got[n], want[n]) for n in want)


def test_a_same_shape_model_takes_the_measured_edge(mac_check, monkeypatch):
    """An edge is keyed by what decides memory (the config's sizes and the quantization), so
    Qwen2.5-72B base, the Instruct model's shape, takes its edge: 1,536 trained (it was refused
    there: floor 12.85 GiB against 12.74)."""
    from poros.core.config import PorosConfig

    configs = dict(_CONFIGS)
    configs["Qwen/Qwen2.5-72B"] = configs["Qwen/Qwen2.5-72B-Instruct"]
    monkeypatch.setattr(longrow, "_config", lambda model, revision: configs.get(model))
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-72B", max_seq_length=1536, store="ssd",
                      store_path="/x")
    assert longrow.measured_edge(cfg, "apple-m4-10gpu-16gb") == (1536, 2048)



def test_each_measured_signature_is_its_models_config(mac_check):
    """The signatures in MEASURED are what ``signature`` reads of the measured models' configs."""
    from poros.core.config import PorosConfig

    for sig, _, model in longrow.MEASURED["apple-m4-10gpu-16gb"]:
        cfg = PorosConfig(model_name_or_path=model)
        assert longrow.signature(_CONFIGS[model], cfg) == sig, model


# -- every catalog cell on the 16 GB M4 against the parent release -------------------------------

# Cells a run measured not to train on that machine (MEASURED's shortest failing lengths and past
# them, docs/validation/metal/m4_16gb/long_rows/measured.json): the only refusals the check may give
# that the parent release (b7df188e1) did not. In the grid below the parent refuses them all too.
MEASURED_NOT_TO_TRAIN = {
    "Qwen/Qwen2.5-32B-Instruct": 3008, "Qwen/Qwen2.5-32B": 3008,
    "Qwen/Qwen2.5-72B-Instruct": 2048, "Qwen/Qwen2.5-72B": 2048,
    "google/gemma-4-31B-it": 4096,
}
# Every grid model's memory-deciding config facts, fixed here so the test reads the same thing on
# any machine and with an empty Hub cache: from one machine's Hugging Face cache, the Mac's copies
# (gemma-3, gated; gemma-4-31B-it; OLMoE) and DeepSeek-V2-Lite's published config.json.
GRID_FACTS = {
    'Qwen/Qwen2.5-0.5B':
        {'model_type': 'qwen2',
         'num_attention_heads': 14,
         'num_key_value_heads': 2,
         'hidden_size': 896,
         'num_hidden_layers': 24,
         'intermediate_size': 4864,
         'vocab_size': 151936,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-7B':
        {'model_type': 'qwen2',
         'num_attention_heads': 28,
         'num_key_value_heads': 4,
         'hidden_size': 3584,
         'num_hidden_layers': 28,
         'intermediate_size': 18944,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-32B':
        {'model_type': 'qwen2',
         'num_attention_heads': 40,
         'num_key_value_heads': 8,
         'hidden_size': 5120,
         'num_hidden_layers': 64,
         'intermediate_size': 27648,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-72B':
        {'model_type': 'qwen2',
         'num_attention_heads': 64,
         'num_key_value_heads': 8,
         'hidden_size': 8192,
         'num_hidden_layers': 80,
         'intermediate_size': 29568,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen3-0.6B':
        {'model_type': 'qwen3',
         'num_attention_heads': 16,
         'num_key_value_heads': 8,
         'head_dim': 128,
         'hidden_size': 1024,
         'num_hidden_layers': 28,
         'intermediate_size': 3072,
         'vocab_size': 151936,
         'attention_dropout': 0.0},
    'Qwen/Qwen3-32B':
        {'model_type': 'qwen3',
         'num_attention_heads': 64,
         'num_key_value_heads': 8,
         'head_dim': 128,
         'hidden_size': 5120,
         'num_hidden_layers': 64,
         'intermediate_size': 25600,
         'vocab_size': 151936,
         'attention_dropout': 0.0},
    'Qwen/Qwen3.5-4B':
        {'model_type': 'qwen3_5_text',
         'num_attention_heads': 16,
         'num_key_value_heads': 4,
         'head_dim': 256,
         'hidden_size': 2560,
         'num_hidden_layers': 32,
         'intermediate_size': 9216,
         'vocab_size': 248320,
         'attention_dropout': 0.0},
    'Qwen/Qwen3.8-27B':
        {'model_type': 'qwen3_5_text',
         'num_attention_heads': 24,
         'num_key_value_heads': 4,
         'head_dim': 256,
         'hidden_size': 5120,
         'num_hidden_layers': 64,
         'intermediate_size': 17408,
         'vocab_size': 248320,
         'attention_dropout': 0.0},
    'google/gemma-3-1b-pt':
        {'model_type': 'gemma3_text',
         'num_attention_heads': 4,
         'num_key_value_heads': 1,
         'head_dim': 256,
         'hidden_size': 1152,
         'num_hidden_layers': 26,
         'intermediate_size': 6912,
         'vocab_size': 262144,
         'attention_dropout': 0.0},
    'google/gemma-3-27b-pt':
        {'model_type': 'gemma3_text',
         'num_attention_heads': 32,
         'num_key_value_heads': 16,
         'head_dim': 128,
         'hidden_size': 5376,
         'num_hidden_layers': 62,
         'intermediate_size': 21504},
    'google/gemma-4-31B-it':
        {'model_type': 'gemma4_text',
         'num_attention_heads': 32,
         'num_key_value_heads': 16,
         'head_dim': 256,
         'hidden_size': 5376,
         'num_hidden_layers': 60,
         'intermediate_size': 21504,
         'vocab_size': 262144,
         'final_logit_softcapping': 30.0,
         'attention_dropout': 0.0},
    'Qwen/Qwen3-30B-A3B-Instruct-2507':
        {'model_type': 'qwen3_moe',
         'num_attention_heads': 32,
         'num_key_value_heads': 4,
         'head_dim': 128,
         'hidden_size': 2048,
         'num_hidden_layers': 48,
         'intermediate_size': 6144,
         'vocab_size': 151936,
         'attention_dropout': 0.0,
         'num_experts': 128},
    'thinkingmachines/Inkling-2-Mini':  # its text_config, tests/metal/real_configs
        {'model_type': 'inkling2_loop',
         'num_attention_heads': 24,
         'num_key_value_heads': 8,
         'head_dim': 128,
         'hidden_size': 2304,
         'num_hidden_layers': 24,
         'intermediate_size': 1152,
         'vocab_size': 201024,
         'final_logit_softcapping': 30.0,
         'n_routed_experts': 128},
    'meta-models/Muse-Glimmer-1.5-30B':  # its text_config, tests/metal/real_configs
        {'model_type': 'muse_glimmer_text',
         'num_attention_heads': 32,
         'num_key_value_heads': 2,
         'head_dim': 128,
         'hidden_size': 6656,
         'num_hidden_layers': 52,
         'intermediate_size': 19968,
         'vocab_size': 202048,
         'final_logit_softcapping': 20.0,
         'attention_dropout': 0.0},
    'Qwen/Qwen1.5-MoE-A2.7B':
        {'model_type': 'qwen2_moe',
         'num_attention_heads': 16,
         'num_key_value_heads': 16,
         'hidden_size': 2048,
         'num_hidden_layers': 24,
         'intermediate_size': 5632,
         'vocab_size': 151936,
         'attention_dropout': 0.0,
         'num_experts': 60},
    'allenai/OLMoE-1B-7B-0924':
        {'model_type': 'olmoe',
         'num_attention_heads': 16,
         'num_key_value_heads': 16,
         'hidden_size': 2048,
         'num_hidden_layers': 16,
         'intermediate_size': 1024,
         'vocab_size': 50304,
         'attention_dropout': 0.0,
         'num_experts': 64},
    'deepseek-ai/DeepSeek-V2-Lite':
        {'model_type': 'deepseek_v2',
         'num_attention_heads': 16,
         'num_key_value_heads': 16,
         'hidden_size': 2048,
         'num_hidden_layers': 27,
         'intermediate_size': 10944,
         'vocab_size': 102400,
         'n_routed_experts': 64},
    'Qwen/Qwen3.6-35B-A3B':
        {'model_type': 'qwen3_5_moe_text',
         'num_attention_heads': 16,
         'num_key_value_heads': 2,
         'head_dim': 256,
         'hidden_size': 2048,
         'num_hidden_layers': 40,
         'vocab_size': 248320,
         'attention_dropout': 0.0,
         'num_experts': 256},
    'Qwen/Qwen4-35B-A3B-FP8':
        {'model_type': 'qwen4_moe',
         'num_attention_heads': 16,
         'num_key_value_heads': 2,
         'head_dim': 256,
         'hidden_size': 2048,
         'num_hidden_layers': 40,
         'vocab_size': 248320,
         'attention_dropout': 0.0,
         'num_experts': 256},
    'Qwen/Qwen4-35B-A3B':
        {'model_type': 'qwen4_moe',
         'num_attention_heads': 16,
         'num_key_value_heads': 2,
         'head_dim': 256,
         'hidden_size': 2048,
         'num_hidden_layers': 40,
         'vocab_size': 248320,
         'attention_dropout': 0.0,
         'num_experts': 256},
    'google/gemma-4-26B-A4B-it':
        {'model_type': 'gemma4_text',
         'num_attention_heads': 16,
         'num_key_value_heads': 8,
         'head_dim': 256,
         'hidden_size': 2816,
         'num_hidden_layers': 30,
         'intermediate_size': 2112,
         'vocab_size': 262144,
         'final_logit_softcapping': 30.0,
         'attention_dropout': 0.0,
         'num_experts': 128},
    'Qwen/Qwen2.5-32B-Instruct':
        {'model_type': 'qwen2',
         'num_attention_heads': 40,
         'num_key_value_heads': 8,
         'hidden_size': 5120,
         'num_hidden_layers': 64,
         'intermediate_size': 27648,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-72B-Instruct':
        {'model_type': 'qwen2',
         'num_attention_heads': 64,
         'num_key_value_heads': 8,
         'hidden_size': 8192,
         'num_hidden_layers': 80,
         'intermediate_size': 29568,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-7B-Instruct':
        {'model_type': 'qwen2',
         'num_attention_heads': 28,
         'num_key_value_heads': 4,
         'hidden_size': 3584,
         'num_hidden_layers': 28,
         'intermediate_size': 18944,
         'vocab_size': 152064,
         'attention_dropout': 0.0},
    'Qwen/Qwen2.5-0.5B-Instruct':
        {'model_type': 'qwen2',
         'num_attention_heads': 14,
         'num_key_value_heads': 2,
         'hidden_size': 896,
         'num_hidden_layers': 24,
         'intermediate_size': 4864,
         'vocab_size': 151936,
         'attention_dropout': 0.0},
}
# The parent release's (b7df188e1) own verdicts on this grid, produced once with its code: an
# export of b7df188e1's poros/ on PYTHONPATH, poros.plan.make.make_plan for every id below at 256
# to 8,192 tokens in steps of 256 on table.plan_gpu("apple-m4-10gpu-16gb"), store_path set, entry
# moe for the MoE ids (its plan reads no model config). Its refusals are every length from the
# first refused one on: that first length per model (None: none refused).
RELEASE_FIRST_REFUSED = {
    "Qwen/Qwen2.5-0.5B": 6400, "Qwen/Qwen2.5-7B": 3328, "Qwen/Qwen2.5-32B": 3072,
    "Qwen/Qwen2.5-72B": 1792, "Qwen/Qwen3-0.6B": 6144, "Qwen/Qwen3-32B": 3072,
    "Qwen/Qwen3.5-4B": 2816, "Qwen/Qwen3.8-27B": 2304, "google/gemma-3-1b-pt": 3584,
    "google/gemma-3-27b-pt": 2304, "google/gemma-4-31B-it": 2304,
    "Qwen/Qwen3-30B-A3B-Instruct-2507": 2816, "Qwen/Qwen1.5-MoE-A2.7B": 4352,
    "allenai/OLMoE-1B-7B-0924": None, "deepseek-ai/DeepSeek-V2-Lite": 6144,
    "Qwen/Qwen3.6-35B-A3B": 2048, "google/gemma-4-26B-A4B-it": 2816,
    "Qwen/Qwen2.5-32B-Instruct": 3072, "Qwen/Qwen2.5-72B-Instruct": 1792,
    "Qwen/Qwen2.5-7B-Instruct": 3328, "Qwen/Qwen2.5-0.5B-Instruct": 6400,
}
# A model with Mac rows the parent release did not have, its first refused length as this check
# first gave it once its row shipped (1.0.1), fixed here so that it cannot move unseen.
ADDED_FIRST_REFUSED = {
    "thinkingmachines/Inkling-2-Mini": 3072,
    "Qwen/Qwen4-35B-A3B-FP8": 2304,
    "Qwen/Qwen4-35B-A3B": 2304,
    "meta-models/Muse-Glimmer-1.5-30B": 2816,
}


def test_no_catalog_cell_is_refused_that_the_parent_release_allowed(monkeypatch):
    """Every catalog id and the Instruct ids on the 16 GB M4, 256 to 8,192 tokens in steps of
    256: the check refuses nothing the parent release (pinned above, from its own code) did not,
    except cells measured not to train there. Each model's config resolves from the fixed facts."""
    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan import make as plan_make

    monkeypatch.setattr(longrow, "cap_bytes", lambda *a: CAP)
    monkeypatch.setattr(longrow, "_config", lambda model, revision=None: GRID_FACTS.get(model))
    gpu = table.plan_gpu("apple-m4-10gpu-16gb")
    ids = list(table._SIZES) + ["Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen2.5-72B-Instruct",
                                "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]
    first_refused = {**RELEASE_FIRST_REFUSED, **ADDED_FIRST_REFUSED}
    assert set(ids) == set(GRID_FACTS) == set(first_refused)
    for m in ids:  # every config resolves: nothing is skipped for want of one
        facts = GRID_FACTS[m]
        assert facts.get("model_type") and facts.get("num_attention_heads"), m
        assert longrow.Shapes.of(facts).vocab, m  # gemma-3-27b-pt: its class's default

    def refused(model, seq):
        facts = GRID_FACTS[model]
        moe = any(facts.get(k) for k in ("num_experts", "num_local_experts", "n_routed_experts"))
        cfg = PorosConfig(model_name_or_path=model, max_seq_length=seq, store_path="/x",
                          dataset="synthetic", max_steps=2)
        return plan_make.make_plan(cfg, model_type=facts["model_type"], support="validated",
                                   entry="moe" if moe else "dense", gpu=gpu).fits is False

    def release(model, seq):
        first = first_refused[model]
        return first is not None and seq >= first

    now = {(m, s): refused(m, s) for m in ids for s in range(256, 8193, 256)}
    new = sorted((m, s) for (m, s), r in now.items() if r and not release(m, s)
                 and not (m in MEASURED_NOT_TO_TRAIN and s >= MEASURED_NOT_TO_TRAIN[m]))
    assert new == []
    assert len(now) == len(ids) * 32


def test_a_resume_off_a_mac_never_reads_the_checkpoint_for_long_rows(tmp_path, monkeypatch):
    """The long-row record is a Mac's: a CUDA (or any non-Mac) resume does not read it, and its
    config is untouched; a Mac's resume adopts it."""
    from poros.core.config import PorosConfig

    called = []
    monkeypatch.setattr(longrow, "adopt_checkpoint", lambda cfg, ckpt: called.append(ckpt))
    cfg = PorosConfig(model_name_or_path="x")
    monkeypatch.setattr(longrow, "_on_a_mac", lambda: False)
    assert longrow.adopt_checkpoint_here(cfg, str(tmp_path)) is None and called == []
    monkeypatch.setattr(longrow, "_on_a_mac", lambda: True)
    longrow.adopt_checkpoint_here(cfg, str(tmp_path))
    assert called == [str(tmp_path)]


def test_run_open_sizes_a_resume_on_its_checkpoints_paths(tmp_path, monkeypatch):
    """poros.Run.open has its checkpoint before its load and that load's pre-run check: on a Mac
    it adopts the checkpoint's recorded paths first (the measured gemma-4-31B chunked run at
    2,304 tokens, reopened with mac_long_rows=False, is sized chunked, not refused); off a Mac
    nothing is read."""
    import json as _json

    from poros.train.run import Run

    ckpt = tmp_path / "run" / "checkpoint-1"
    ckpt.mkdir(parents=True)
    (ckpt / "poros_config.json").write_text(_json.dumps({
        "model_name_or_path": "google/gemma-4-31B-it", "max_seq_length": 2304,
        "ran_compute": {"fused_compute": False, "mac_long_rows": MEASURED_G4}}))
    seen = {}

    class Loaded(Exception):
        pass

    def loaded(model, config, tokenizer):
        seen["resumed"] = config._mac_long_rows_resumed
        raise Loaded

    monkeypatch.setattr(Run, "_loaded", classmethod(lambda cls, *a: loaded(*a)))
    monkeypatch.setattr(longrow, "_on_a_mac", lambda: True)
    with pytest.raises(Loaded):
        Run.open(ckpt, mac_long_rows=False)
    assert seen["resumed"]["attention"] == "chunked" and seen["resumed"]["loss"] == "chunked"
    monkeypatch.setattr(longrow, "_on_a_mac", lambda: False)
    with pytest.raises(Loaded):
        Run.open(ckpt, mac_long_rows=False)
    assert seen["resumed"] is None


def test_an_edge_applies_only_to_a_run_on_the_paths_it_was_measured_on(mac_check, monkeypatch):
    """The 72B edge (1,536 trained) was measured with attention and the loss chunked: a twin of
    the same sizes with attention dropout (the rule keeps its attention eager) does not take it,
    setting unset; the plain twin does."""
    from poros.core.config import PorosConfig

    plain = dict(_CONFIGS["Qwen/Qwen2.5-72B-Instruct"])
    configs = {"twin/plain": plain, "twin/dropout": {**plain, "attention_dropout": 0.1}}
    monkeypatch.setattr(longrow, "_config", lambda model, revision: configs.get(model))

    def edge(model):
        cfg = PorosConfig(model_name_or_path=model, max_seq_length=1536, store="ssd",
                          store_path="/x")
        return longrow.measured_edge(cfg, "apple-m4-10gpu-16gb")

    assert edge("twin/plain") == (1536, 2048)
    assert edge("twin/dropout") is None


def test_a_resume_is_sized_with_the_query_chunk_it_runs(mac_check):
    """A Qwen2.5-32B checkpoint from a larger Mac recorded 2,048 queries a chunk at 2,048
    tokens; resumed here it runs that chunk (4 x 40 x 2,048 x 2,048 x 4 bytes = 2.5 GiB of
    scores), and the check counts that, not this Mac's chunk budget (0.78 GiB)."""
    from poros.core.config import PorosConfig

    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-32B-Instruct", max_seq_length=2048,
                      store="ssd", store_path="/x")
    cfg._mac_long_rows_resumed = {"attention": "chunked", "loss": "chunked",
                                  "queries_per_chunk": 2048, "rows_per_chunk": 2048}
    small = cfg.model_copy()
    small._mac_long_rows_resumed = {**cfg._mac_long_rows_resumed, "queries_per_chunk": 256}
    big, little = longrow.check_terms(cfg, cap=CAP)[0], longrow.check_terms(small, cap=CAP)[0]
    held = 4 * 40 * 2048 * 2048 * 4 - 4 * 40 * 256 * 2048 * 4
    assert big - little == pytest.approx(held / 1e9, rel=1e-6)


def test_the_resume_warning_compares_the_paths_the_setting_resolves_to(mac_check, monkeypatch,
                                                                       tmp_path, caplog):
    """A model with attention dropout trained with mac_long_rows: true ran eager attention and the
    chunked loss; resumed with true it resolves to the same: no warning. A plain model's chunked
    checkpoint resumed with false resolves otherwise: the warning."""
    import logging

    from poros.core.config import PorosConfig

    plain = dict(_CONFIGS["Qwen/Qwen2.5-32B-Instruct"])
    configs = {"m/dropout": {**plain, "attention_dropout": 0.1}, "m/plain": plain}
    monkeypatch.setattr(longrow, "_config", lambda model, revision: configs.get(model))
    eager_loss = {"attention": "eager", "loss": "chunked", "rows_per_chunk": 2048, "why": {}}
    both = {"attention": "chunked", "loss": "chunked", "queries_per_chunk": 512,
            "rows_per_chunk": 2048, "why": {}}

    def warned(model, setting, record, name):
        cfg = PorosConfig(model_name_or_path=model, max_seq_length=2048, mac_long_rows=setting)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            longrow.adopt_checkpoint(cfg, str(_checkpoint_dir(tmp_path / name, record)))
        return "checkpoint" in caplog.text

    assert not warned("m/dropout", True, eager_loss, "a")
    assert warned("m/plain", False, both, "b")
    assert not warned("m/plain", True, both, "c")


def test_a_config_that_names_no_vocabulary_takes_its_class_default():
    """gemma-3-27b-pt's text config names no vocab_size; transformers fills its class's default
    (262,208), which the run computes with, so the check sizes it too (it counted no long-row term
    for the model). On the 16 GB M4 grid this refuses no cell the release allowed."""
    shapes = longrow.Shapes.of(GRID_FACTS["google/gemma-3-27b-pt"])
    assert shapes.vocab == 262208 and shapes.heads == 32


def test_a_recorded_chunk_longer_than_the_row_is_charged_as_the_row(mac_check):
    """A checkpoint that recorded 2,048 queries a chunk, sized at 512 tokens (a resume there, or
    longest_allowed walking down): the run computes min(queries, T) queries a chunk, so the check
    charges what eager attention holds at 512, not four times it."""
    shapes = longrow.Shapes(heads=40, vocab=152064, capped=False, family="qwen2")
    d = longrow.Decision(attention=True, loss=True, queries=2048, rows=2048)
    assert longrow.attention_held(512, 1, shapes, d) == longrow.attention_bytes(512, 1, 40)


def test_a_moe_resume_with_its_own_setting_is_silent(mac_check, monkeypatch, tmp_path, caplog):
    """A Mac MoE checkpoint trained and resumed with mac_long_rows: true: both runs resolve to
    eager attention and the whole loss (the rule chunks no MoE path), so no warning."""
    import logging

    from poros.core.config import PorosConfig

    moe = dict(GRID_FACTS["Qwen/Qwen3-30B-A3B-Instruct-2507"])
    monkeypatch.setattr(longrow, "_config", lambda model, revision: moe)
    record = {"attention": "eager", "loss": "whole", "why": {}, "true_chunks": []}
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3-30B-A3B-Instruct-2507",
                      max_seq_length=2048, mac_long_rows=True)
    with caplog.at_level(logging.WARNING):
        longrow.adopt_checkpoint(cfg, str(_checkpoint_dir(tmp_path, record)))
    assert "checkpoint" not in caplog.text


def test_a_load_with_the_setting_unset_does_not_discover_the_models_shape(tiny, tmp_path,
                                                                          monkeypatch):
    """The resume warning needs the model's shapes only where mac_long_rows is set: with it unset
    a checkpoint load does not walk the model for them."""
    from poros.metal import pack

    trainer = tf._trainer(tiny, tmp_path)  # unset

    def walked(model):
        raise AssertionError("parts_of called for a warning that cannot fire")

    monkeypatch.setattr(pack, "parts_of", walked)
    chunked.keep_checkpoint_long_rows(trainer, {"ran_compute": {"mac_long_rows": MEASURED_G4}})
    assert trainer.config.ran_compute["mac_long_rows"]["attention"] == "chunked"
