"""The soft-capped head's chunked loss (``poros.core.fused.head.softcap_ce_``) against autograd of
``cross_entropy(c * tanh(logits / c))``: the loss and the grad of the hidden state to fp32
rounding, ignored labels and a length that is not a whole number of chunks; the same bits on a
second run; and never a [tokens, vocab] fp32 tensor. Then who takes it: a looped decoder always,
any other soft-capped head only where ``chunked_softcap_loss`` is set (CPU)."""

from __future__ import annotations

import re
import types

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from poros.core.fused import head  # noqa: E402

CAP = 30.0
V = 397  # vocabulary


def _case(hdtype, seed=0, B=2, S=301, H=48):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(B, S, H, generator=g) * 2).to(hdtype)
    # wide logits, so the cap bends them: |l| up to ~ 3 x CAP
    W = (torch.randn(V, H, generator=g) * 2.0).to(hdtype)
    labels = torch.randint(0, V, (B, S), generator=g)
    labels[0, :40] = -100  # a prompt
    if B > 1:
        labels[1, 250:] = -100  # padding
        labels[1, 7] = -100
    return h, W, labels


def _reference(h, W, labels):
    """autograd of the model's own loss: the head, the cap, the shifted mean cross-entropy."""
    x = h.clone().requires_grad_(True)
    logits = F.linear(x, W).float()
    z = torch.tanh(logits / CAP) * CAP
    shift = F.pad(labels, (0, 1), value=-100)[..., 1:]
    loss = F.cross_entropy(z.reshape(-1, V), shift.reshape(-1), ignore_index=-100)
    loss.backward()
    return loss.detach(), x.grad


def _ours(fn, h, W, labels):
    x = h.clone().requires_grad_(True)
    loss = fn(x, W, labels)
    loss.backward()
    return loss.detach(), x.grad


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("hdtype", [torch.float32, torch.bfloat16])
def test_head_loss_with_a_cap_is_autograd_of_the_capped_loss(hdtype, monkeypatch):
    """head_loss (the MoE / looped decoder's head, its own dtype) with ``softcap``."""
    monkeypatch.setattr(head, "MOE_ROWS", 128)  # 602 rows: four whole chunks and a partial one
    h, W, labels = _case(hdtype)
    want, want_g = _reference(h, W, labels)

    def fn(x, W, labels):
        return head.head_loss(x, W, labels, softcap=CAP)

    got, got_g = _ours(fn, h, W, labels)
    again, again_g = _ours(fn, h, W, labels)
    assert torch.equal(got, again) and torch.equal(got_g, again_g)
    assert got.dtype == torch.float32 and got_g.dtype == hdtype
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)
    assert _rel(got_g, want_g) < (1e-5 if hdtype == torch.float32 else 1e-2)


def test_head_cross_entropy_with_a_cap_is_autograd_of_the_capped_loss(monkeypatch):
    """HeadCrossEntropy (the dense fused head: fp32 hidden, fp32 head) with ``softcap``."""
    monkeypatch.setattr(head, "CHUNK_ROWS", 128)
    h, W, labels = _case(torch.float32, seed=1)
    want, want_g = _reference(h, W, labels)

    def fn(x, W, labels):
        return head.HeadCrossEntropy.apply(x, W, labels, CAP)

    got, got_g = _ours(fn, h, W, labels)
    again, again_g = _ours(fn, h, W, labels)
    assert torch.equal(got, again) and torch.equal(got_g, again_g)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=0)
    assert _rel(got_g, want_g) < 1e-5


def test_without_a_cap_nothing_changes(monkeypatch):
    """``softcap=None`` is the path as it was: the same bits as a call that never names it."""
    monkeypatch.setattr(head, "MOE_ROWS", 128)
    h, W, labels = _case(torch.bfloat16, seed=3)
    a = _ours(lambda x, W, lab: head.head_loss(x, W, lab), h, W, labels)
    b = _ours(lambda x, W, lab: head.head_loss(x, W, lab, softcap=None), h, W, labels)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    h32 = h.float()
    c = _ours(lambda x, W, lab: head.HeadCrossEntropy.apply(x, W, lab), h32, W.float(), labels)
    d = _ours(lambda x, W, lab: head.HeadCrossEntropy.apply(x, W, lab, None), h32, W.float(),
              labels)
    assert torch.equal(c[0], d[0]) and torch.equal(c[1], d[1])


def test_the_mean_is_over_the_same_tokens_and_all_ignored_is_nan_as_before():
    """The divisor is the count of targets that are not -100, as F.cross_entropy's mean; a batch
    with none is NaN, as the model's own loss is."""
    h, W, labels = _case(torch.float32, seed=4, B=1, S=20)
    labels[:] = -100
    got = head.head_loss(h, W, labels, softcap=CAP)
    want = _reference(h, W, labels)[0]
    assert torch.isnan(got) and torch.isnan(want)


def _largest_fp32(fn):
    """The most elements of any fp32 tensor as wide as the vocabulary an op produced while
    ``fn`` ran (CPU)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    seen = {"n": 0}

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if (isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.dim()
                        and t.shape[-1] == V):
                    seen["n"] = max(seen["n"], t.numel())
            return out

    with Watch():
        fn()
    return seen["n"]


@pytest.mark.parametrize("which", ["head_loss", "HeadCrossEntropy"])
def test_the_chunked_capped_loss_never_holds_tokens_by_vocab(which, monkeypatch):
    """No fp32 tensor of [tokens, vocab]: the largest is one chunk's logits, [rows, vocab]."""
    rows = 64
    monkeypatch.setattr(head, "MOE_ROWS", rows)
    monkeypatch.setattr(head, "CHUNK_ROWS", rows)
    h, W, labels = _case(torch.float32, seed=5, B=2, S=300)
    tokens = h.shape[0] * h.shape[1]

    def run():
        x = h.clone().requires_grad_(True)
        if which == "head_loss":
            loss = head.head_loss(x, W, labels, softcap=CAP)
        else:
            loss = head.HeadCrossEntropy.apply(x, W, labels, CAP)
        loss.backward()

    largest = _largest_fp32(run)
    assert largest <= rows * V < tokens * V
    # the whole logits' route does hold one: the watch sees it
    assert _largest_fp32(lambda: _reference(h, W, labels)) >= tokens * V


# -- who takes it ------------------------------------------------------------------------------


def _trainer(*, cap, looped=False, moe=False, want=False, fused=True, metal=False):
    from poros.train.compute import RunCompute
    from poros.train.head import DeviceHead

    lm_head = torch.nn.Linear(8, 16, bias=False).requires_grad_(False)
    model = types.SimpleNamespace(
        poros_visits=looped,
        config=types.SimpleNamespace(final_logit_softcapping=cap),
        get_decoder=lambda: None)
    if moe:
        model._poros_moe_store = object()
    t = types.SimpleNamespace(
        model=model, _metal=metal,
        config=types.SimpleNamespace(chunked_softcap_loss=want, ran_compute=None,
                                     compute_reason=None),
        _final_logit_softcapping=lambda: cap, _logit_scale=lambda: None,
        _get_lm_head=lambda: lm_head)
    t.compute = RunCompute(t)
    t.head = DeviceHead(t)
    if fused:
        t.compute.note(fused_compute=True)
    return t


def test_a_looped_decoder_always_takes_it_and_records_it():
    t = _trainer(cap=30.0, looped=True, moe=True)
    t.compute.install_head_loss()
    assert t.head.softcap_loss == 30.0
    from poros.train.compute import SOFTCAP_LOSS_LOOPED

    assert t.config.ran_compute["softcap_loss"] is True
    assert t.config.ran_compute["softcap_loss_reason"] == SOFTCAP_LOSS_LOOPED


@pytest.mark.parametrize("moe", [False, True])
def test_another_soft_capped_head_keeps_its_loss_unless_set(moe):
    """Gemma 2 / 4 (dense) and Gemma 4 MoE: unset, nothing changes and nothing is recorded."""
    t = _trainer(cap=30.0, moe=moe)
    before = dict(t.config.ran_compute)
    t.compute.install_head_loss()
    assert t.head.softcap_loss is None and t.config.ran_compute == before
    t = _trainer(cap=30.0, moe=moe, want=True)
    t.compute.install_head_loss()
    assert t.head.softcap_loss == 30.0 and t.config.ran_compute["softcap_loss"] is True


def test_no_cap_no_change_even_when_set():
    t = _trainer(cap=None, want=True)
    before = dict(t.config.ran_compute)
    t.compute.install_head_loss()
    assert t.head.softcap_loss is None and t.config.ran_compute == before


def test_set_where_it_cannot_run_is_refused_and_the_mac_is_untouched():
    from poros.core.errors import PorosConfigError

    with pytest.raises(PorosConfigError, match="chunked_softcap_loss"):
        _trainer(cap=30.0, want=True, fused=False).compute.install_head_loss()
    t = _trainer(cap=30.0, looped=True, moe=True, metal=True)
    t.compute.install_head_loss()
    assert t.head.softcap_loss is None


def test_the_dense_head_takes_the_cap_only_when_on():
    """fused_dense_applies refuses a soft-capped head unless softcap_loss is set."""
    t = _trainer(cap=30.0)
    t.compute.install_head_loss()
    t._table_dtype = lambda w: torch.float32
    hidden = types.SimpleNamespace(device=torch.device("cuda"))
    assert not t.head.fused_dense_applies(hidden, torch.zeros(1))
    t.head.softcap_loss = 30.0
    assert t.head.fused_dense_applies(hidden, torch.zeros(1))


def test_a_capped_dense_head_with_no_target_is_nan_as_the_full_logits_are():
    """Every label -100: the capped chunked loss is NaN, as F.cross_entropy's mean of the full
    capped logits is; the uncapped fused head keeps the 0 it always gave."""
    h, W, labels = _case(torch.float32, seed=8, B=1, S=20)
    labels[:] = -100
    assert torch.isnan(head.HeadCrossEntropy.apply(h, W, labels, CAP))
    assert torch.isnan(_reference(h, W, labels)[0])
    assert head.HeadCrossEntropy.apply(h, W, labels).item() == 0.0


def test_a_dense_head_that_does_not_compute_in_fp32_is_refused_the_chunked_loss():
    """The dense fused head (fused_dense_applies) takes an fp32 table's head only: set on any
    other, the chunked loss is refused, never recorded on while the full logits train."""
    from poros.core.errors import PorosConfigError
    from poros.train.compute import SOFTCAP_LOSS_HEAD_NOT_FP32

    t = _trainer(cap=30.0, want=True)
    t._table_dtype = lambda w: torch.bfloat16
    with pytest.raises(PorosConfigError, match=re.escape(SOFTCAP_LOSS_HEAD_NOT_FP32)):
        t.compute.install_head_loss()
    t = _trainer(cap=30.0, want=True)
    t._table_dtype = lambda w: torch.float32
    t.compute.install_head_loss()
    assert t.head.softcap_loss == 30.0


def _set(t, **fields):
    for k, v in fields.items():
        setattr(t.config, k, v)
    t.config.model_fields_set = set(fields)
    return t


@pytest.mark.parametrize("moe", [False, True])
def test_a_resume_of_a_chunked_run_keeps_the_chunked_loss(moe):
    """Trained with chunked_softcap_loss, resumed (or scored) from a config that leaves it out:
    the chunked loss, recorded as kept, and the config says it for the next checkpoint."""
    from poros.train.compute import SOFTCAP_LOSS_KEPT

    saved = {"chunked_softcap_loss": True, "ran_compute": {"softcap_loss": True}}
    for resume in (True, False):
        t = _set(_trainer(cap=30.0, moe=moe))
        t.compute.install_head_loss()
        assert t.head.softcap_loss is None  # the config alone: the full logits
        t.compute.keep_checkpoint_head_loss(saved, resume=resume)
        assert t.head.softcap_loss == 30.0 and t.config.chunked_softcap_loss is True
        assert t.config.ran_compute["softcap_loss"] is True
        assert t.config.ran_compute["softcap_loss_reason"] == SOFTCAP_LOSS_KEPT


def test_a_run_on_the_full_logits_stays_on_them_and_an_explicit_clash_is_refused():
    from poros.core.errors import PorosConfigError

    for saved in ({}, {"ran_compute": {}}, {"ran_compute": {"softcap_loss": False}}):
        t = _set(_trainer(cap=30.0, want=True))  # on, but not set explicitly: an eval's config
        t.compute.install_head_loss()
        assert t.head.softcap_loss == 30.0
        t.compute.keep_checkpoint_head_loss(saved, resume=False)
        assert t.head.softcap_loss is None and t.config.chunked_softcap_loss is False
    t = _set(_trainer(cap=30.0, want=True), chunked_softcap_loss=True)  # set in the config
    t.compute.install_head_loss()
    with pytest.raises(PorosConfigError, match="chunked_softcap_loss"):
        t.compute.keep_checkpoint_head_loss({"ran_compute": {}}, resume=True)


def test_nothing_to_keep_for_a_looped_decoder_or_a_head_without_a_cap():
    t = _set(_trainer(cap=30.0, looped=True, moe=True))
    t.compute.install_head_loss()
    t.compute.keep_checkpoint_head_loss({"ran_compute": {}}, resume=True)
    assert t.head.softcap_loss == 30.0  # always on
    t = _set(_trainer(cap=None))
    before = dict(t.config.ran_compute)
    t.compute.keep_checkpoint_head_loss({"ran_compute": {"softcap_loss": True}}, resume=True)
    assert t.head.softcap_loss is None and t.config.ran_compute == before
    t = _set(_trainer(cap=30.0))
    t.compute.keep_checkpoint_head_loss(None, resume=True)  # no readable record
    assert t.head.softcap_loss is None


def _lp_reference(h, W, target, cap):
    x = h.clone().requires_grad_(True)
    logits = F.linear(x, W).float()
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    lp = -F.cross_entropy(logits.reshape(-1, V), target.reshape(-1), reduction="none",
                          ignore_index=-100).view(target.shape)
    g = torch.Generator().manual_seed(9)
    up = torch.randn(lp.shape, generator=g)
    (lp * up).sum().backward()
    return lp.detach(), x.grad, up


@pytest.mark.parametrize("cap", [CAP, None])
@pytest.mark.parametrize("hdtype,dense", [(torch.float32, False), (torch.bfloat16, False),
                                          (torch.float32, True)])
def test_head_token_logprobs_is_autograd_of_the_logprobs(cap, hdtype, dense, monkeypatch):
    monkeypatch.setattr(head, "MOE_ROWS", 128)  # several chunks and a partial one
    h, W, labels = _case(hdtype, seed=6)
    target = labels.clone()  # -100 where no target: log probability 0
    want, want_g, up = _lp_reference(h, W, target, cap)
    runs = []
    for _ in range(2):
        x = h.clone().requires_grad_(True)
        lp = head.head_token_logprobs(x, W, target, cap, dense)
        (lp * up).sum().backward()
        runs.append((lp.detach(), x.grad))
    (got, got_g), (again, again_g) = runs
    assert torch.equal(got, again) and torch.equal(got_g, again_g)
    assert bool((got[target == -100] == 0).all())
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    assert _rel(got_g, want_g) < (1e-5 if hdtype == torch.float32 else 1e-2)


def test_head_token_logprobs_never_holds_tokens_by_vocab(monkeypatch):
    rows = 64
    monkeypatch.setattr(head, "MOE_ROWS", rows)
    h, W, labels = _case(torch.float32, seed=7, B=2, S=300)

    def run():
        x = h.clone().requires_grad_(True)
        head.head_token_logprobs(x, W, labels, CAP).sum().backward()

    assert _largest_fp32(run) <= rows * V < 600 * V


def _engine(*, moe, block_manager, cap=CAP, W=None):
    """A fake engine for poros.train.run's chunked head: which head inputs it is asked for."""
    asked = []
    W = W if W is not None else torch.randn(V, 48, generator=torch.Generator().manual_seed(4))

    def dense(h):
        asked.append("dense")
        return h.float(), W

    def moe_inputs(h, normed):
        asked.append("moe")
        return h.to(W.dtype), W

    model = types.SimpleNamespace()
    if moe:
        model._poros_moe_store = object()
    head_ = types.SimpleNamespace(softcap_loss=cap, dense_head_inputs=dense,
                                  moe_head_inputs=moe_inputs)
    return types.SimpleNamespace(model=model, block_manager=block_manager, head=head_), asked


def _batch(h, labels):
    target = labels.clone()
    mask = (labels != -100).float()
    return types.SimpleNamespace(tensors=lambda device: {"target": target, "mask": mask})


def test_poros_run_takes_a_moe_models_head_under_either_driver():
    """block-major MoE sets block_manager for the length of an update: the head is still the
    MoE one (its dtype, its GEMM), as the sequential driver takes it; the same numbers."""
    from poros.train import run

    h, W, labels = _case(torch.bfloat16, seed=10)
    got = []
    for bm in (None, object()):  # sequential, then block-major's temporary manager
        engine, asked = _engine(moe=True, block_manager=bm, W=W)
        got.append(run.hidden_logprobs(engine, h, _batch(h, labels), normed=False))
        assert asked == ["moe"]
    assert torch.equal(got[0], got[1])
    engine, asked = _engine(moe=False, block_manager=object(), W=W.float())
    run.hidden_logprobs(engine, h.float(), _batch(h, labels), normed=False)
    assert asked == ["dense"]


def test_the_turn_end_logits_make_no_fp32_copy_of_a_compact_head(monkeypatch):
    """poros.Run's scored pass reads a chat answer's end from a few rows' logits (_RowLogits):
    through the chunked head's own GEMM, so a compact (bf16) dense head is never widened to an
    fp32 [vocab, hidden] copy, and the numbers are the scored log probabilities' arithmetic.
    (The split GEMM's CPU stand-in: two bf16 GEMMs summed in fp32, as on CUDA.)"""
    from poros.train import run

    def split_mm(a, b, split):
        if not split:
            return a @ b
        hi = a.to(torch.bfloat16)
        lo = (a - hi.float()).to(torch.bfloat16)
        return (lo @ b).float().add_((hi @ b).float())

    monkeypatch.setattr(head, "_mm_f32", split_mm)
    W = torch.randn(V, 48, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    h = torch.randn(2, 30, 48, generator=torch.Generator().manual_seed(6))
    engine, asked = _engine(moe=False, block_manager=object(), W=W)
    rows = run._RowLogits(engine, h, normed=False)
    shapes = []
    from torch.utils._python_dispatch import TorchDispatchMode

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
                    shapes.append(tuple(t.shape))
            return out

    with Watch():
        got = rows[1, [3, 7, 29]]
    assert got.shape == (3, V) and (V, 48) not in shapes and (48, V) not in shapes
    want = head.HeadTokenLogprobs._capped(split_mm(h[1, [3, 7, 29]].float(), W.t(), True),
                                          CAP)[0]
    assert torch.equal(got, want)


@pytest.mark.parametrize("found", ["none", "no_weight", "raises"])
def test_a_head_without_a_weight_is_refused_not_an_attribute_error(found):
    """_fp32_head reads the head's weight only where there is one: no head, a head without a
    weight, or a lookup that cannot find one gives a refusal (set) or a recorded off, never an
    AttributeError out of the check."""
    from poros.core.errors import PorosConfigError
    from poros.train.compute import _fp32_head

    def lookup():
        if found == "raises":
            raise AttributeError("Could not locate the model's LM head")
        return None if found == "none" else types.SimpleNamespace()

    t = _trainer(cap=30.0, want=True)
    t._get_lm_head = lookup
    assert _fp32_head(t) is False
    if found != "raises":
        with pytest.raises(PorosConfigError):
            t.compute.install_head_loss()


def test_an_ignored_rows_incoming_nan_reaches_no_gradient():
    """HeadTokenLogprobs' backward takes an ignored (-100) row's incoming gradient as exact
    zero: a NaN or inf there (a loss that divides by a row with no target) reaches nothing."""
    h, W, labels = _case(torch.float32, seed=11)
    target = labels.clone()
    gs = []
    for bad in (0.0, float("nan"), float("inf")):
        x = h.clone().requires_grad_(True)
        lp = head.head_token_logprobs(x, W, target, CAP)
        up = torch.ones_like(lp)
        up[target == -100] = bad
        lp.backward(up)
        gs.append(x.grad)
    assert torch.isfinite(gs[1]).all() and torch.isfinite(gs[2]).all()
    assert torch.equal(gs[0], gs[1]) and torch.equal(gs[0], gs[2])


@pytest.mark.parametrize("why", ["fused_compute_false", "head_trains", "bf16_head", "cpu"])
def test_a_new_run_from_a_chunked_runs_adapter_starts_under_any_refusal(tmp_path, monkeypatch,
                                                                        why):
    """--from / init_adapter of an adapter whose run took the chunked loss, into a new run that
    cannot take it (fused_compute: false, freeze_lm_head: false, a head not in fp32, the CPU):
    the start loads weights only, so nothing of that run's loss is tried and no refusal stops
    it; the new run keeps its full logits. Scoring that checkpoint (an eval) would follow it,
    and is refused here, which shows each condition is one the chunked loss cannot run on."""
    import json

    from poros.core.errors import PorosConfigError
    from poros.train.checkpointing import _Checkpointing

    t = _set(_trainer(cap=30.0, fused=why not in ("fused_compute_false", "cpu")))
    if why == "head_trains":
        t._get_lm_head().weight.requires_grad_(True)
    if why == "bf16_head":
        t._table_dtype = lambda w: torch.bfloat16
    t.device = torch.device("cpu" if why == "cpu" else "cuda")
    t.compute.install_head_loss()
    assert t.head.softcap_loss is None
    ckpt = tmp_path / "checkpoint-5"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({
        "chunked_softcap_loss": True, "ran_compute": {"softcap_loss": True}}))
    t.config.init_adapter, t.config.lora_alpha = str(ckpt), 32
    t.block_manager, t.optimizer, t._weights_only = object(), None, False
    t._same_run, t._same_update_rule = (lambda c: []), (lambda c: None)
    t.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        t, c, resume=resume)
    t.load_checkpoint = lambda c, **kw: _Checkpointing.load_checkpoint(t, c, **kw)
    monkeypatch.setattr("poros.preflight.resume.require_start",
                        lambda cfg: (str(ckpt), None, {"lora_alpha": 32}))
    try:
        _Checkpointing.start_from_adapter(t)
    except PorosConfigError:
        raise
    except Exception:  # past the compute: the adapter's weights, which this stub has none of
        pass
    assert t.head.softcap_loss is None and t.config.chunked_softcap_loss is False
    assert t._weights_only is False
    with pytest.raises(PorosConfigError):  # an eval of that checkpoint would follow it
        t.compute.keep_checkpoint_head_loss({"ran_compute": {"softcap_loss": True}},
                                            resume=False)


def test_a_chunked_passes_logits_answer_rows_and_positions_only():
    """_scored_pass's look gets, for a chunked head, an object that answers
    logits[row, positions]; any other read is a TypeError naming that, not a wrong value."""
    from poros.train import run

    W = torch.randn(V, 48, generator=torch.Generator().manual_seed(7))
    engine, _ = _engine(moe=True, block_manager=None, W=W)
    rows = run._RowLogits(engine, torch.randn(2, 10, 48), normed=True)
    assert rows[0, [1, 2]].shape == (2, V)
    for key in (0, (slice(None), [1]), (0, [1], 2)):
        with pytest.raises(TypeError, match="logits\\[row, positions\\]"):
            rows[key]
