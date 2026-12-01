"""The looped decoder's (Inkling 2 Mini's) training loss: its soft-capped head a chunk of rows at a
time (``poros.core.fused.head.softcap_ce_``), always, recorded in ran_compute; the model's own
loss (the whole [tokens, vocab] logits, ``F.cross_entropy``) to fp32 rounding, loss and adapter
grads; the same bits from a second trainer (CPU, the tiny checkpoint). Whole runs repeating and
resuming bit for bit are the family's own tests (tests/moe/test_inkling2_trainer.py,
tests/moe/test_inkling2_visit_major.py), which now run this loss."""

from __future__ import annotations

import dataclasses
import types

import pytest

torch = pytest.importorskip("torch")
from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

import poros.core.arch_registry as registry  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402


@pytest.fixture
def validated(monkeypatch):
    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


def _batch(trainer, seq=24):
    ids = tiny.ids(1, seq)[0][None]
    labels = ids.clone()
    labels[0, :5] = -100  # a prompt
    return {"input_ids": ids.to(trainer.device), "labels": labels.to(trainer.device)}


def _grads(trainer, loss):
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    for p in params:
        p.grad = None
    loss.backward()
    return [p.grad.clone() for p in params if p.grad is not None]


def _trainer(base, out):
    from poros.train.trainer import PorosTrainer

    return PorosTrainer.from_pretrained(str(base), output_dir=str(out), max_steps=1, save_steps=0,
                                        progress=False, torch_dtype="float32")


def test_the_looped_decoder_takes_the_chunked_capped_loss(validated, tmp_path):
    """Each loss and its grads from a fresh trainer (a looped decoder's loop layers hold their
    gradients until the update ends, so a second backward on one trainer adds to them)."""
    from poros.core.fused import head
    from poros.train.compute import SOFTCAP_LOSS_LOOPED

    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    trainer = _trainer(base, tmp_path / "a")
    cap = trainer.model.config.final_logit_softcapping
    assert cap is not None and trainer.head.softcap_loss == float(cap)
    assert trainer.config.ran_compute["softcap_loss"] is True
    assert trainer.config.ran_compute["softcap_loss_reason"] == SOFTCAP_LOSS_LOOPED
    assert not trainer.head.moe_fused

    batch = _batch(trainer)
    calls = []
    real = head.softcap_ce_

    def spy(*a, **k):
        calls.append(a[0].shape)
        return real(*a, **k)

    head.softcap_ce_ = spy
    try:
        ours = trainer._forward_blockwise_adapter_model(batch)
        ours_g = _grads(trainer, ours)
        again_t = _trainer(base, tmp_path / "b")
        again = again_t._forward_blockwise_adapter_model(batch)
        again_g = _grads(again_t, again)
    finally:
        head.softcap_ce_ = real
    assert calls and all(shape[-1] == trainer.model.lm_head.out_features for shape in calls)
    own_t = _trainer(base, tmp_path / "c")
    own = own_t.model(input_ids=batch["input_ids"], labels=batch["labels"]).loss
    own_g = _grads(own_t, own)

    assert torch.equal(ours.detach(), again.detach())
    assert all(torch.equal(a, b) for a, b in zip(ours_g, again_g, strict=True))
    torch.testing.assert_close(ours.detach(), own.detach(), rtol=1e-5, atol=1e-6)
    assert len(ours_g) == len(own_g) and ours_g
    for a, b in zip(ours_g, own_g, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_the_eval_loss_is_the_training_loss_on_the_same_rows(validated, tmp_path):
    """A held-out score takes the chunked capped loss too (no [tokens, vocab] logits), equal to
    the training path's loss on the same rows within rtol 1e-5 (the same function; the model's
    train and eval modes differ in nothing it computes here), each row's score too."""
    from poros.core.fused import head

    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    rows = []
    for seed in (1, 2):
        ids = tiny.ids(1, 20, seed=seed)
        labels = ids.clone()
        labels[0, :4] = -100
        rows.append({"input_ids": ids[0], "labels": labels[0]})
    loader = torch.utils.data.DataLoader(rows, batch_size=2)

    trainer = _trainer(base, tmp_path / "a")
    calls = []
    real = head.softcap_ce_

    def spy(*a, **k):
        calls.append(a[0].shape)
        return real(*a, **k)

    head.softcap_ce_ = spy
    try:
        each = []
        score, n = trainer._eval_pass(loader, row_losses=each)
    finally:
        head.softcap_ce_ = real
    assert calls and n == 2 and len(each) == 2

    trained = _trainer(base, tmp_path / "b")
    batch = {k: v.to(trained.device) for k, v in next(iter(loader)).items()}
    with torch.no_grad():
        want = trained._forward_blockwise_adapter_model(batch)
        want_rows = [trained._forward_blockwise_adapter_model(
            {k: v[i:i + 1] for k, v in batch.items()}) for i in range(2)]
    torch.testing.assert_close(torch.tensor(score["eval_loss"]), want.float().cpu(),
                               rtol=1e-5, atol=0)
    for got, w in zip(each, want_rows, strict=True):
        torch.testing.assert_close(torch.tensor(got), w.float().cpu(), rtol=1e-5, atol=0)


@pytest.mark.usefixtures("inkling_carried")  # the on-card check: a carried family's
def test_the_on_card_check_steps_on_the_runs_loss(tmp_path, monkeypatch):
    """An asserted looped decoder's on-card check: both arms step on the chunked capped loss the
    run trains on (still streamed against resident, bit for bit), and its record says so."""
    import json

    from poros.core.fused import head
    from poros.moe import card_check

    monkeypatch.delenv("POROS_INKLING_EXPERTS", raising=False)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", "inkling2_loop,inkling2_loop_text")
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base)
    shapes = []
    real = head.softcap_ce_

    def spy(*a, **k):
        shapes.append(a[0].shape)
        return real(*a, **k)

    monkeypatch.setattr(head, "softcap_ce_", spy)
    from poros.train.trainer import PorosTrainer

    PorosTrainer.from_pretrained(str(base), output_dir=str(tmp_path / "a"), max_steps=1,
                                 save_steps=0, progress=False)
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    assert check["passed"] and check["loss"] == card_check.LOSS_CHUNKED
    # two arms x two steps, card_check.ROWS rows of card_check.LENGTH tokens each
    assert len(shapes) >= 4


def test_without_a_cap_the_check_keeps_the_models_own_loss(tmp_path):
    from poros.moe import card_check

    model = types.SimpleNamespace(config=types.SimpleNamespace(final_logit_softcapping=None),
                                  poros_visits=True)
    assert card_check.run_loss(model, want=True) is None


def test_a_check_recorded_without_its_loss_is_not_reused(tmp_path):
    """The reuse key holds the loss the arms step on: a passed record from before the loss was
    recorded (no ``loss``, an identity without it) is run again; the current one is reused."""
    import json

    from poros.moe import card_check

    config = types.SimpleNamespace(
        model_name_or_path=str(tmp_path), model_revision="r" * 40, store="ram",
        torch_dtype="bfloat16", lora_rank=16, lora_alpha=32, lora_dropout=0.0, seed=42,
        moe_expert_grouping=None, chunked_softcap_loss=False, output_dir=str(tmp_path))
    ident = card_check.identity(config, torch.device("cpu"), "inkling2_loop", "released",
                                "reference")
    assert ident["settings"]["loss"] == card_check.LOSS_RULE
    record = {"passed": True, "identity": ident, "loss": card_check.LOSS_CHUNKED}
    (tmp_path / "card_check.json").write_text(json.dumps(record))
    assert card_check.reusable(config, ident) is not None
    old_ident = json.loads(json.dumps(ident))
    for key in ("loss", "chunked_softcap_loss"):
        del old_ident["settings"][key]
    (tmp_path / "card_check.json").write_text(json.dumps({"passed": True,
                                                          "identity": old_ident}))
    assert card_check.reusable(config, ident) is None
    # the identity alone matching is not enough: a record must say its loss
    (tmp_path / "card_check.json").write_text(json.dumps({"passed": True, "identity": ident}))
    assert card_check.reusable(config, ident) is None
    other = card_check.identity(types.SimpleNamespace(**{**vars(config),
                                                         "chunked_softcap_loss": True}),
                                torch.device("cpu"), "inkling2_loop", "released", "reference")
    assert other != ident


def _run_steps(base, out, monkeypatch, *, chunked, path="sequential", steps=1):
    import poros.core.card
    from poros import data as pdata
    from poros.train import run as run_mod
    from poros.train.run import Run
    from tests.conftest import as_linux
    from tests.moe.test_run_moe import Tok

    as_linux(monkeypatch, poros.core.card)
    local = pytest.MonkeyPatch()
    if not chunked:  # the full-logits route, as before
        local.setattr(run_mod, "chunked_head", lambda engine: False)
    rows = [{"messages": [{"role": "user", "content": "q" * (1 + i)},
                          {"role": "assistant", "content": f"a{i} " * (2 + i)}]}
            for i in range(3)]
    run = Run.create(str(base), rank=8, lr=1e-2, length=32, output_dir=str(out), save_steps=0,
                     progress=False, warmup_steps=0, tokenizer=Tok(), path=path,
                     torch_dtype="float32", per_device_batch_size=1)
    data = pdata.chats(rows, Tok(), batch_size=3, length=32)
    losses = []
    for step in range(steps):
        losses.append(run.forward_backward(data.batch(step)).loss)
        run.optim_step()
    scored = run.forward(data.batch(0)).loss
    local.undo()
    return run, losses, scored


@pytest.mark.parametrize("path", ["sequential", "fast"])
def test_poros_run_trains_and_scores_through_the_chunked_head(validated, tmp_path, monkeypatch,
                                                              path):
    """A recipe's loop (poros.Run, chats: what ``poros train`` runs on chats or pairs) on the
    looped decoder: forward_backward and forward take the per-token log probabilities through
    the chunked capped head (HeadTokenLogprobs), never the [tokens, vocab] logits; the losses
    and the scores are the full-logits route's to fp32 rounding (rtol 1e-5), the adapters after
    one step to that step's scale."""
    from poros.core.fused import head

    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    calls = []
    real = head.HeadTokenLogprobs.forward

    def spy(ctx, h, *a):
        calls.append(h.shape)
        return real(ctx, h, *a)

    monkeypatch.setattr(head.HeadTokenLogprobs, "forward", staticmethod(spy))
    ours, ours_losses, ours_scored = _run_steps(base, tmp_path / "a", monkeypatch,
                                                chunked=True, path=path)
    assert calls, "the chunked head did not run"
    full, full_losses, full_scored = _run_steps(base, tmp_path / "b", monkeypatch,
                                                chunked=False, path=path)
    torch.testing.assert_close(torch.tensor(ours_losses), torch.tensor(full_losses),
                               rtol=1e-5, atol=0)
    torch.testing.assert_close(torch.tensor(ours_scored), torch.tensor(full_scored),
                               rtol=1e-5, atol=0)
    # one Adam step at lr 1e-2: a gradient near zero moves its weight by up to the lr whatever
    # its rounding, so the weights are held to the step's scale (1e-4), the losses to 1e-5
    a = dict(ours._engine.model.named_parameters())
    for name, p in full._engine.model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(a[name], p, rtol=1e-4, atol=1e-4)


def test_poros_eval_scores_a_chunked_run_without_the_whole_vocabulary(validated, tmp_path,
                                                                     monkeypatch):
    """poros eval's pass over chats or pairs (evaluate_pass.score) of a run whose loss is
    chunked takes Run.forward's scoring (run.scored_logprobs): no fp32 tensor of [tokens,
    vocab] (a dispatch watch), the turn ends read from the asked rows alone, and the same
    loss as poros.Run.forward."""
    from torch.utils._python_dispatch import TorchDispatchMode

    import poros.core.card
    from poros import data as pdata
    from poros.cli.verbs import evaluate_pass as ep
    from poros.core.fused import head
    from poros.train.run import Run
    from tests.conftest import as_linux
    from tests.moe.test_run_moe import Tok

    as_linux(monkeypatch, poros.core.card)
    monkeypatch.setattr(head, "MOE_ROWS", 8)  # several chunks per row
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    rows = [{"messages": [{"role": "user", "content": "q" * (1 + i)},
                          {"role": "assistant", "content": f"a{i} " * (2 + i)}]}
            for i in range(3)]
    run = Run.create(str(base), rank=8, length=32, output_dir=str(tmp_path / "r"), save_steps=0,
                     progress=False, tokenizer=Tok(), torch_dtype="float32",
                     per_device_batch_size=1)
    engine = run._engine
    assert engine.head.softcap_loss is not None
    vocab = engine.model.lm_head.out_features
    data = pdata.chats(rows, Tok(), batch_size=3, length=32)
    tokens = 3 * 32
    seen = []

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in (out if isinstance(out, (tuple, list)) else (out,)):
                if (isinstance(t, torch.Tensor) and t.dtype == torch.float32 and t.dim()
                        and t.shape[-1] == vocab and not getattr(func, "is_view", False)):
                    # made, not a view (the head's W.t())
                    seen.append(t.numel())
            return out

    ends = [[3] for _ in range(3)]  # one answer end a row, read from its logits
    scored = ep.Rows(data=data, shape="chats", source="file", total=3, path="x", ends=ends)
    with Watch():
        side = ep.score(engine, scored, end=0)
    # one chunk's rows (8) at most, never a slice's (one row of up to 32 tokens) or a batch's
    assert seen and max(seen) <= head.MOE_ROWS * vocab < tokens * vocab
    assert len(side.ends) == 3 and all(len(r) == 1 for r in side.ends)
    want = run.forward(data.batch(0)).loss
    torch.testing.assert_close(torch.tensor(side.loss), torch.tensor(want), rtol=1e-6, atol=0)


def test_chunked_head_on_an_uncapped_moe_model_is_refused_not_ignored(validated, tmp_path):
    """A MoE model's poros.Run head is chunked only by its chunked loss: chunked_head: true on
    an uncapped one (the variant without a final soft cap) would be ignored, so its setup
    refuses it, before any training; on the capped looped decoder (its loss chunked) it is
    accepted, the head already chunked."""
    from poros.core.errors import PorosConfigError
    from poros.train.trainer import PorosTrainer

    plain = tmp_path / "plain"
    plain.mkdir()
    tiny.write_released(plain, torch.float32, final_logit_softcapping=None)
    with pytest.raises(PorosConfigError, match="chunked_head"):
        PorosTrainer.from_pretrained(str(plain), output_dir=str(tmp_path / "a"), max_steps=1,
                                     save_steps=0, progress=False, torch_dtype="float32",
                                     chunked_head=True)
    capped = tmp_path / "capped"
    capped.mkdir()
    tiny.write_released(capped, torch.float32)
    t = PorosTrainer.from_pretrained(str(capped), output_dir=str(tmp_path / "b"), max_steps=1,
                                     save_steps=0, progress=False, torch_dtype="float32",
                                     chunked_head=True)
    assert t.head.chunked_run
