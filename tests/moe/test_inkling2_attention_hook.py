"""The fused attention switch on the tiny Inkling 2 model (CPU: the kernels' torch tiling).

- ``POROS_INKLING_ATTENTION`` is off unless set to ``fused``, read once per process; any other
  value is refused.
- With it on, ``build_context`` builds no mask and no distance matrix, every layer's attention
  goes through ``attention_kernels.attend``, three training updates stay within a stated
  tolerance of today's attention (fp32 and bf16, the trainer's optimizer), a padded batch's
  loss and gradients too, and two runs give the same bits.
- A run records its attention once it is decided: one dict (mode, path, why, and the device,
  dtype and head size), owned by the run; the path is decided once per model by the card's
  check at the first call and never changes.
- A [1, T] mask over a batch, and streamed weights, compute as eager and as resident do.
- Unset, build_context and Attention.forward give the bits of the code before the switch.
- A resume or an eval with the switch unset takes the mode its checkpoint recorded, only once
  the load has succeeded and only on the loaded model; a new run from an adapter keeps its own;
  a resume against the other mode, set or checked on the card, is refused.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from tests.moe import hidden_card, require_tested_transformers  # noqa: E402

require_tested_transformers()

from poros.moe.inkling2 import attention_kernels, modeling  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402
from tests.moe.test_inkling2 import _prepared, _train  # noqa: E402

#: fp32, fused against eager, relative L2 per tensor (measured on the tiny model: 1.6e-06 and
#: 3.5e-04): the first update's gradients (the tiling sums in another order), and after three
#: AdamW updates (lr 1e-2) the adapters and the optimizer state, where Adam's normalisation
#: enlarges a rounding difference in a near-zero gradient.
FP32_GRADS, FP32_AFTER = 1e-5, 2e-3
#: bf16: today's code rounds the scores, the bias and the probabilities to bf16, the tiled path
#: keeps them in fp32, so the two differ by bf16 rounding. Relative L2 over all adapter gradients
#: of the first update, and over all adapters after three (measured: 0.026 and 0.097); and fused
#: bf16 is no farther from the fp32 run than eager bf16 is (measured: 0.529 against 0.528 and
#: 0.231 against 0.230, mostly the weights' own bf16 rounding), within BF16_FACTOR. The same
#: numbers on torch 2.10 and 2.14 (the bf16 model is the fp32 one rounded: _the_fp32_draws).
BF16_GRADS, BF16_AFTER, BF16_FACTOR = 0.1, 0.25, 1.25

@pytest.fixture(autouse=True)
def _on_the_cpu():
    """Every test here runs on the CPU, a card present or not (``tests.moe.hidden_card``)."""
    card = hidden_card()
    yield
    card.undo()


@pytest.fixture
def switch(monkeypatch):
    """Set the switch (``None``: unset) as a fresh process would read it."""

    def set_(value):
        if value is None:
            monkeypatch.delenv(modeling.ATTENTION_ENV, raising=False)
        else:
            monkeypatch.setenv(modeling.ATTENTION_ENV, value)
        monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)

    yield set_
    monkeypatch.setattr(modeling, "_attention_setting", modeling._UNREAD)


@pytest.fixture
def attend_calls(monkeypatch):
    calls = []
    real = attention_kernels.attend

    def counting(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(attention_kernels, "attend", counting)
    return calls


def _rel(a, b):
    return ((a.double() - b.double()).norm() / (b.double().norm() + 1e-30)).item()


def _worst(got, want, part):
    return max(_rel(g, w) for g, w in zip(got[part], want[part], strict=True))


def _flat(run, part, count):
    return torch.cat([t.double().flatten() for t in run[part][:count]])

def test_the_switch_is_off_unless_set_and_read_once(switch, monkeypatch):
    switch(None)
    assert modeling.fused_attention() is False
    monkeypatch.setenv(modeling.ATTENTION_ENV, "fused")
    assert modeling.fused_attention() is False  # read once: a later change does not apply
    assert modeling.attention_setting() is None  # the resume's check reads the same value
    switch("eager")
    assert modeling.fused_attention() is False
    switch("fused")
    assert modeling.fused_attention() is True
    switch("flash")
    with pytest.raises(ValueError, match="eager or fused"):
        modeling.fused_attention()


def test_the_fused_context_builds_no_mask_and_no_distance(switch):
    m = tiny.model(torch.float32)
    embeds = torch.zeros(2, 9, m.config.hidden_size)
    pad = torch.ones(2, 9, dtype=torch.long)
    pad[0, :3] = 0
    switch(None)
    eager = m.get_decoder().build_context(embeds, pad, None)
    assert eager.full_mask is not None and eager.sliding_distance is not None
    switch("fused")
    ctx = m.get_decoder().build_context(embeds, pad, None)
    assert ctx.full_mask is None and ctx.sliding_mask is None
    assert ctx.full_distance is None and ctx.sliding_distance is None
    assert torch.equal(ctx.conv_mask, eager.conv_mask)
    assert torch.equal(ctx.position_ids, eager.position_ids)
    unpadded = m.get_decoder().build_context(embeds, torch.ones(2, 9, dtype=torch.long), None)
    assert unpadded.conv_mask is None


def _three_updates(dtype, value, switch):
    switch(value)
    m = _prepared(dtype, False, dropout=0.0)
    if dtype != torch.float32:
        _the_fp32_draws(m)
    return _train(m)


def _the_fp32_draws(m):
    """Give a bf16 model the fp32 model's adapters, rounded. prepare_moe and randomize_lora_b
    draw the adapters in the model's dtype, and torch's CPU generator draws bf16 differently by
    release: 2.14 rounds the fp32 draws, 2.10 gives other numbers (relative L2 1.4 from the fp32
    draws). Without this the bf16 cases would train another random model on each torch."""
    want = dict(_prepared(torch.float32, False, dropout=0.0).named_parameters())
    with torch.no_grad():
        for name, param in m.named_parameters():
            if param.requires_grad:
                param.copy_(want[name])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_three_fused_updates_stay_near_eager_and_repeat_bitwise(
    dtype, switch, attend_calls, cpu_bf16_backward
):
    eager = _three_updates(dtype, None, switch)
    assert not attend_calls
    fused = _three_updates(dtype, "fused", switch)
    visits = tiny.config().visits_per_forward
    # every visit's attention, every update (the visit runner computes it again for the
    # backward)
    assert len(attend_calls) == 2 * 3 * visits
    again = _three_updates(dtype, "fused", switch)
    for got, want in zip(fused, again, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert all(g.abs().sum() > 0 for g in fused[1])
    if dtype == torch.float32:
        assert _worst(fused, eager, 1) < FP32_GRADS
        assert _worst(fused, eager, 2) < FP32_AFTER
        assert _rel(torch.stack(fused[0]), torch.stack(eager[0])) < FP32_GRADS
        return
    reference = _three_updates(torch.float32, None, switch)
    count = len(fused[1])  # the adapters (the optimizer states differ in kind across dtypes)
    for part, bar in ((1, BF16_GRADS), (2, BF16_AFTER)):
        assert _rel(_flat(fused, part, count), _flat(eager, part, count)) < bar
        ref = _flat(reference, part, count)
        fused_off = _rel(_flat(fused, part, count), ref)
        eager_off = _rel(_flat(eager, part, count), ref)
        assert fused_off <= BF16_FACTOR * eager_off, (part, fused_off, eager_off)

def test_a_padded_batch_matches_eager(switch):
    """Left padding, so some queries see only the sink; one forward and backward in fp32."""
    ids = tiny.ids(rows=3, length=16)
    mask = torch.ones_like(ids)
    mask[0, :5] = 0
    mask[1, -3:] = 0
    mask[2, 7] = 0
    labels = ids.masked_fill(mask == 0, -100)
    results = {}
    for value in (None, "fused"):
        switch(value)
        m = _prepared(torch.float32, False, dropout=0.0)
        loss = m(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        grads = [p.grad.clone() for p in m.parameters() if p.requires_grad]
        results[value] = (loss.detach(), grads)
    (loss_e, grads_e), (loss_f, grads_f) = results[None], results["fused"]
    assert _rel(loss_f, loss_e) < 1e-5
    assert max(_rel(f, e) for f, e in zip(grads_f, grads_e, strict=True)) < 1e-4


@pytest.fixture
def fresh_probe():
    """A process whose attention has not been checked yet."""
    attention_kernels.reset_probe_cache()
    yield
    attention_kernels.reset_probe_cache()


def _run_compute(model=None, device="cpu"):
    from poros.train.compute import RunCompute

    config = SimpleNamespace(ran_compute=None, compute_reason=None)
    return config, RunCompute(SimpleNamespace(config=config, device=torch.device(device),
                                              model=model))


@pytest.mark.parametrize("value", [None, "fused"])
def test_the_run_records_the_attention_once_it_is_decided(value, switch, fresh_probe):
    """Pending at setup; once the first call's check has decided (on the CPU: the torch
    tiling), one dict: mode, path, why, and the device, dtype and head size it was decided on.
    Eager: nothing."""
    switch(value)
    m = tiny.model(torch.float32)
    config, rc = _run_compute(m)
    rc._record_inkling_attention(m)
    if value is None:
        assert config.ran_compute is None and "inkling_attention" not in rc.record()
        return
    assert config.ran_compute["inkling_attention"]["path"] == "pending"
    m(input_ids=tiny.ids()).logits.sum()
    record = rc.record()["inkling_attention"]
    assert record == {"mode": "fused", "path": "torch", "why": "device cpu is not a GPU",
                      "device": "cpu", "dtype": "float32", "head_dims": [tiny.CONFIG["head_dim"]]}
    assert record["why"] in config.compute_reason
    m(input_ids=tiny.ids()).logits.sum()  # decided once: nothing more is written
    assert rc.record()["inkling_attention"] == record


def test_the_path_is_decided_once_per_model_and_never_changes(switch, fresh_probe,
                                                               monkeypatch):
    """The check runs at the model's first call; a later change of the process's cached verdict
    (another trainer's check, a reset) does not move this model's path."""
    switch("fused")
    paths = []
    real = attention_kernels.attend

    def recording(*args, path=None, **kwargs):
        paths.append(path)
        return real(*args, path=path, **kwargs)

    monkeypatch.setattr(attention_kernels, "attend", recording)
    m = tiny.model(torch.float32)
    m(input_ids=tiny.ids()).logits.sum()
    attention_kernels._PROBE_CACHE.clear()
    attention_kernels._PROBE_CACHE[("cpu", torch.float32, tiny.CONFIG["head_dim"])] = {
        "path": "kernel", "why": "another trainer's check"}
    m(input_ids=tiny.ids()).logits.sum()
    assert paths and set(paths) == {"torch"}


def test_a_model_has_one_path_decided_from_every_head_size(switch, fresh_probe, monkeypatch):
    """Two head sizes, one of which the card's check refuses: the whole model takes the torch
    tiling (every call), the reason naming the size that refused; no call takes the kernel."""
    switch("fused")
    m = tiny.model(torch.float32, swa_head_dim=8)
    refused = {"path": "torch", "why": "refused (test)"}
    monkeypatch.setattr(attention_kernels, "probe", lambda device, dtype, dim, **kw: (
        refused if dim == 8 else {"path": "kernel", "why": "verified (test)"}))
    paths = []
    real = attention_kernels.attend

    def recording(*args, path=None, **kwargs):
        paths.append((args[0].shape[-1], path))
        return real(*args, path=path, **kwargs)

    monkeypatch.setattr(attention_kernels, "attend", recording)
    config, rc = _run_compute(m)
    rc._record_inkling_attention(m)
    m(input_ids=tiny.ids()).logits.sum()
    assert {dim for dim, _ in paths} == {8, 16} and {p for _, p in paths} == {"torch"}
    record = config.ran_compute["inkling_attention"]
    assert record["path"] == "torch" and record["why"] == "head size 8: refused (test)"
    assert record["head_dims"] == [8, 16] and "also" not in record


def test_the_released_model_has_one_head_size_and_its_verdict_is_the_probe_s(fresh_probe):
    """Inkling 2 Mini's sliding and global layers share one head size, so its verdict is that
    size's check, word for word: one head size behaves as before."""
    import json
    from pathlib import Path

    from poros.moe.inkling2.config import text_config_of

    released = json.loads((Path(__file__).parent.parent / "metal" / "real_configs"
                           / "inkling_2_mini.json").read_text())
    text = text_config_of(released)
    assert {text.head_dim, text.swa_head_dim} == {128}
    verdict = modeling.model_verdict(torch.device("cpu"), torch.bfloat16, [128])
    probed = attention_kernels.probe(torch.device("cpu"), torch.bfloat16, 128)
    assert (verdict["path"], verdict["why"]) == (probed["path"], probed["why"])


def test_a_call_after_the_model_decided_on_another_dtype_raises(switch, fresh_probe):
    switch("fused")
    m = tiny.model(torch.float32)
    m(input_ids=tiny.ids()).logits.sum()
    modeling.cast(m, torch.bfloat16)
    with pytest.raises(ValueError, match="so a later call on"):
        m(input_ids=tiny.ids()).logits.sum()


def test_two_models_in_one_process_each_own_their_record(switch, fresh_probe):
    """Each run's record comes from its own model's decision, not from a process-wide list."""
    switch("fused")
    a, b = tiny.model(torch.float32), tiny.model(torch.float32)
    config_a, rc_a = _run_compute(a)
    config_b, rc_b = _run_compute(b)
    rc_a._record_inkling_attention(a)
    rc_b._record_inkling_attention(b)
    a(input_ids=tiny.ids()).logits.sum()
    assert config_a.ran_compute["inkling_attention"]["path"] == "torch"
    assert config_b.ran_compute["inkling_attention"]["path"] == "pending"


def test_one_row_mask_for_a_batch_matches_eager(switch):
    """A [1, T] attention mask over two rows: eager broadcasts it, so must the fused path."""
    ids = tiny.ids(rows=2, length=16)
    mask = torch.ones(1, 16, dtype=torch.long)
    mask[0, :4] = 0
    out = {}
    for value in (None, "fused"):
        switch(value)
        m = tiny.model(torch.float32)
        loss = m(input_ids=ids, attention_mask=mask, labels=ids).loss
        loss.backward()
        out[value] = (loss.detach(), [p.grad.clone() for p in m.parameters()
                                       if p.grad is not None])
    assert _rel(out["fused"][0], out[None][0]) < 1e-5
    assert max(_rel(f, e) for f, e in zip(out["fused"][1], out[None][1], strict=True)) < 1e-4


@pytest.mark.parametrize("block_size", [1, 4])
def test_streamed_fused_trains_bitwise_equal_to_resident_fused(switch, block_size):
    """With the weights streamed between visits (the relative bias's ``proj`` among them), the
    fused path trains as it does resident, bit for bit, as the eager path does."""
    switch("fused")
    streamed = _prepared(torch.float32, True, block_size, dropout=0.0)
    s = _train(streamed)
    r = _train(_prepared(torch.float32, False, dropout=0.0))
    assert streamed.get_decoder().poros_visit_runner.loads > 0
    for got, want in zip(s, r, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def _todays_attention(attn, hidden, ctx):
    """Attention.forward at 895de7091, written out (the code before the switch existed)."""
    import torch.nn.functional as F

    shape = hidden.shape[:-1]
    position_ids = ctx.position_ids
    q = attn.q_proj(hidden, position_ids)
    k = modeling._repeat_kv(attn.k_proj(hidden, ctx.conv_mask), attn.num_key_value_groups)
    v = modeling._repeat_kv(attn.v_proj(hidden, ctx.conv_mask), attn.num_key_value_groups)
    distance = ctx.sliding_distance if attn.is_sliding else ctx.full_distance
    mask = ctx.sliding_mask if attn.is_sliding else ctx.full_mask
    rpb = attn.relative_position_bias
    rel = rpb.linear(hidden).view(*hidden.shape[:-1], rpb.num_heads, -1)
    rel = rpb.norm(rel, position_ids)
    logits = (rel @ rpb.proj).transpose(1, 2)
    index = distance.clamp(0, rpb.rel_extent - 1).expand(*logits.shape[:2], -1, -1)
    bias = logits.gather(-1, index).masked_fill((distance < 0) | (distance >= rpb.rel_extent), 0)
    sinks = attn.sink_proj(hidden).transpose(1, 2).unsqueeze(-1)
    scores = torch.matmul(q, k.transpose(2, 3)) * attn.scaling
    scores = scores + bias
    if mask is not None:
        scores = scores + mask.to(scores.dtype)
    probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
    out = torch.matmul(probs, v).transpose(1, 2).contiguous()
    return attn.o_proj(out.reshape(*shape, -1), hidden)


def _todays_context(model, embeds, attention_mask):
    """build_context at 895de7091, written out."""
    batch, seq = embeds.shape[:2]
    device, dtype = embeds.device, embeds.dtype
    q = torch.arange(seq, device=device)
    distance = q[:, None] - q[None, :]
    allowed = distance >= 0
    sliding = allowed & (distance < model.config.sliding_window_size)
    pad = None
    if attention_mask is not None and attention_mask.ndim == 2 and not bool(attention_mask.all()):
        pad = attention_mask.to(device=device)

    def additive(ok):
        ok = ok[None, None].expand(batch, 1, seq, seq)
        if pad is not None:
            ok = ok & pad[:, None, None, :].bool()
        return torch.zeros(ok.shape, dtype=dtype, device=device).masked_fill(
            ~ok, torch.finfo(dtype).min)

    return additive(allowed), additive(sliding), distance, pad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_unset_is_todays_attention_bit_for_bit(switch, dtype, cpu_bf16_backward):
    """With the switch unset, build_context and every layer's Attention.forward give the bits
    and gradients of the code before the switch existed (written out above)."""
    switch(None)
    m = tiny.model(dtype)
    decoder = m.get_decoder()
    embeds = torch.randn(2, 12, m.config.hidden_size, generator=torch.Generator().manual_seed(3))
    embeds = embeds.to(dtype)
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[0, :3] = 0
    ctx = decoder.build_context(embeds, mask, None)
    full, sliding, distance, pad = _todays_context(decoder, embeds, mask)
    assert torch.equal(ctx.full_mask, full) and torch.equal(ctx.sliding_mask, sliding)
    assert torch.equal(ctx.full_distance, distance) and torch.equal(ctx.sliding_distance, distance)
    assert torch.equal(ctx.conv_mask, pad) and ctx.attention is None
    layers = [layer.self_attn for layer in decoder.layers]
    assert {a.is_sliding for a in layers} == {True, False}
    for attn in layers:
        hidden = embeds.detach().requires_grad_(True)
        got = attn(hidden, hidden, hidden, ctx)
        (g,) = torch.autograd.grad(got.float().sum(), hidden)
        want = _todays_attention(attn, hidden, ctx)
        (w,) = torch.autograd.grad(want.float().sum(), hidden)
        assert torch.equal(got, want) and torch.equal(g, w)


def _checkpoint(tmp_path, record, model=None):
    """A checkpoint folder: its poros_config.json with ``record`` as ran_compute's
    inkling_attention, the (empty) adapter of a model with nothing trainable, and its RNG."""
    import json

    ran = {"moe_expert_compute": "reference"}
    if record is not None:
        ran["inkling_attention"] = record
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "poros_config.json").write_text(json.dumps({"ran_compute": ran}))
    torch.save({}, tmp_path / "adapter_weights.pt")
    torch.save({"torch_rng": torch.get_rng_state(), "global_step": 3}, tmp_path / "rng_state.pt")
    return tmp_path


FUSED = {"mode": "fused", "path": "kernel", "why": "verified", "device": "cuda:0",
         "dtype": "bfloat16", "head_dim": 16}


def _frozen():
    m = tiny.model(torch.float32)
    m.requires_grad_(False)  # its adapter: nothing (the checkpoint's is empty)
    return m


def _trainer(model, tmp_path, monkeypatch, card_check=None):
    from poros.train import checkpointing
    from poros.train.compute import RunCompute

    monkeypatch.setattr(checkpointing.checkpoints, "is_complete", lambda ckpt: True)
    monkeypatch.setattr(checkpointing.checkpoints, "lineage_of",
                        lambda ckpt, out, run: (run, None))
    config = SimpleNamespace(ran_compute=None, compute_reason=None, output_dir=str(tmp_path))
    trainer = SimpleNamespace(config=config, device=torch.device("cpu"), model=model,
                              optimizer=None, _lr_scheduler=None, _adapter_backend="native",
                              _same_run=lambda ckpt: [], global_step=0, _run_id=None,
                              card_check=card_check, block_manager=None)
    trainer.compute = RunCompute(trainer)
    trainer.keep_recorded_compute = (
        lambda c, resume: checkpointing._Checkpointing.keep_recorded_compute(
            trainer, c, resume=resume))
    return trainer


def _load(model, ckpt, monkeypatch, *, resume=True, weights_only=False, card_check=None):
    """``load_checkpoint`` itself on a trainer of ``model``; returns the run's config and
    compute."""
    from poros.train.checkpointing import _Checkpointing

    trainer = _trainer(model, ckpt.parent, monkeypatch, card_check)
    trainer._weights_only = weights_only
    _Checkpointing.load_checkpoint(trainer, str(ckpt), load_optimizer=resume, load_rng=resume)
    return trainer.config, trainer.compute


def _mode(model):
    ctx = model.get_decoder().build_context(torch.zeros(1, 4, model.config.hidden_size), None,
                                            None)
    return "eager" if ctx.attention is None else "fused"


@pytest.mark.parametrize("resume", [True, False])
@pytest.mark.parametrize("recorded", [True, False])
def test_unset_a_resume_or_eval_takes_the_mode_its_checkpoint_recorded(
    recorded, resume, switch, fresh_probe, tmp_path, monkeypatch
):
    from poros.train.compute import ATTENTION_FUSED_RESUMED

    switch(None)
    m = _frozen()
    config, rc = _load(m, _checkpoint(tmp_path / "c", FUSED if recorded else None),
                       monkeypatch, resume=resume)
    assert _mode(m) == ("fused" if recorded else "eager")
    assert (ATTENTION_FUSED_RESUMED in (config.compute_reason or "")) is recorded
    assert ("inkling_attention" in (config.ran_compute or {})) is recorded
    assert modeling.fused_attention() is False  # the process's switch is untouched


def test_a_resume_on_a_card_that_decides_another_path_says_so_once(switch, fresh_probe,
                                                                    tmp_path, monkeypatch,
                                                                    caplog):
    """The checkpoint's run took the kernel; this card (the CPU) gives the torch tiling: the run
    goes on, its record keeps path_was, and a warning says it once."""
    switch(None)
    m = _frozen()
    config, rc = _load(m, _checkpoint(tmp_path / "c", FUSED), monkeypatch)
    with caplog.at_level("WARNING"):
        m(input_ids=tiny.ids()).logits.sum()
        m(input_ids=tiny.ids()).logits.sum()
    record = config.ran_compute["inkling_attention"]
    assert record["path"] == "torch" and record["path_was"] == "kernel"
    assert len([r for r in caplog.records
                if "while this GPU's check selected the" in r.getMessage()]) == 1


def test_the_mode_is_the_loaded_model_s_not_the_process_s(switch, fresh_probe, tmp_path,
                                                          monkeypatch):
    """A fused checkpoint loaded into one model leaves a fresh model eager; the same model then
    loading a checkpoint with no record goes back to eager."""
    switch(None)
    a, b = _frozen(), _frozen()
    _load(a, _checkpoint(tmp_path / "fused", FUSED), monkeypatch)
    assert _mode(a) == "fused" and _mode(b) == "eager"
    config, rc = _load(a, _checkpoint(tmp_path / "eager", None), monkeypatch)
    assert _mode(a) == "eager" and "inkling_attention" not in (config.ran_compute or {})


def test_one_run_loading_fused_then_eager_says_nothing_of_fused(switch, fresh_probe, tmp_path,
                                                                 monkeypatch):
    """One run (one trainer) loads a fused checkpoint, then one with no record: its model runs
    eager and neither its record nor compute_reason still speaks of the fused attention."""
    from poros.train.checkpointing import _Checkpointing
    from poros.train.compute import ATTENTION_FUSED_RESUMED

    switch(None)
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    for name, record in (("fused", FUSED), ("eager", None)):
        _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / name, record)),
                                       load_optimizer=False, load_rng=False)
        if name == "fused":  # it scores on the torch tiling (the CPU): said in compute_reason
            m(input_ids=tiny.ids()).logits.sum()
            assert "the torch tiling" in trainer.config.compute_reason
    assert _mode(m) == "eager"
    assert "inkling_attention" not in (trainer.config.ran_compute or {})
    assert "inkling attention" not in (trainer.config.compute_reason or "")
    assert ATTENTION_FUSED_RESUMED not in (trainer.config.compute_reason or "")


def test_a_load_that_fails_changes_no_attention(switch, fresh_probe, tmp_path, monkeypatch):
    """The checkpoint's mode is taken only once the load has succeeded: a live eager model whose
    eval load of a fused checkpoint fails (its adapter does not match) stays eager."""
    switch(None)
    m = tiny.model(torch.float32)  # trainable: the checkpoint's empty adapter does not match
    with pytest.raises(RuntimeError, match="does not match"):
        _load(m, _checkpoint(tmp_path / "c", FUSED), monkeypatch, resume=False)
    assert _mode(m) == "eager" and m.get_decoder().poros_attention is None


def test_a_new_run_from_an_adapter_keeps_its_own_attention(switch, fresh_probe, tmp_path,
                                                           monkeypatch):
    """``init_adapter`` (``poros train --from``) loads the weights only: not its attention."""
    from poros.preflight import resume as resume_mod
    from poros.train.checkpointing import _Checkpointing
    from poros.train.compute import RunCompute

    switch(None)
    m = _frozen()
    ckpt = _checkpoint(tmp_path / "c", FUSED)
    _load(m, ckpt, monkeypatch, resume=False, weights_only=True)
    assert _mode(m) == "eager"
    seen = []
    monkeypatch.setattr(resume_mod, "require_start", lambda cfg: (str(ckpt), None, {}))
    trainer = SimpleNamespace(config=SimpleNamespace(init_adapter=str(ckpt), lora_alpha=16))
    trainer.compute = RunCompute(trainer)
    trainer.load_checkpoint = lambda *a, **k: seen.append(trainer._weights_only)
    _Checkpointing.start_from_adapter(trainer)
    assert seen == [True] and trainer._weights_only is False


@pytest.mark.parametrize("setting,recorded", [("eager", True), ("fused", False)])
def test_a_resume_against_the_other_attention_is_refused(setting, recorded, switch,
                                                         fresh_probe, tmp_path, monkeypatch):
    from poros.core.errors import PorosConfigError

    switch(setting)
    m = _frozen()
    ckpt = _checkpoint(tmp_path / "c", FUSED if recorded else None)
    with pytest.raises(PorosConfigError, match="resume stopped"):
        _load(m, ckpt, monkeypatch)
    _load(m, ckpt, monkeypatch, resume=False)  # an eval of it takes the setting
    assert _mode(m) == setting


@pytest.mark.parametrize("setting,recorded", [("eager", False), ("fused", True)])
def test_a_resume_with_the_same_attention_set_goes_on(setting, recorded, switch, fresh_probe,
                                                      tmp_path, monkeypatch):
    switch(setting)
    m = _frozen()
    _load(m, _checkpoint(tmp_path / "c", FUSED if recorded else None), monkeypatch)
    assert _mode(m) == setting and m.get_decoder().poros_attention is None


@pytest.mark.parametrize("checked", ["eager", "fused"])
def test_a_resume_onto_an_attention_the_card_check_did_not_run_is_refused(
    checked, switch, fresh_probe, tmp_path, monkeypatch
):
    """An asserted family's on-card check ran one attention (its identity says which); a
    resume that would continue on the other is refused."""
    from poros.core.errors import PorosConfigError

    switch(None)
    settings = {"attention": "fused"} if checked == "fused" else {}
    check = {"passed": True, "identity": {"settings": settings}}
    ckpt = _checkpoint(tmp_path / "c", FUSED)
    if checked == "eager":
        with pytest.raises(PorosConfigError, match="check ran with eager Inkling attention"):
            _load(_frozen(), ckpt, monkeypatch, card_check=check)
    else:
        m = _frozen()
        _load(m, ckpt, monkeypatch, card_check=check)
        assert _mode(m) == "fused"


def test_the_card_check_identity_names_a_fused_attention_only():
    """An eager check's identity is the one before the switch existed (so it is still reused);
    a fused one's names it."""
    from poros.moe import card_check

    config = SimpleNamespace(model_name_or_path="m", model_revision="r", store="ram",
                             torch_dtype="bfloat16", lora_rank=8, lora_alpha=16,
                             lora_dropout=0.0, seed=1, moe_expert_compute=None,
                             moe_expert_grouping=None)
    eager = card_check.identity(config, "cpu", "inkling2_loop", None, "fused")
    assert "attention" not in eager["settings"]
    assert eager == card_check.identity(config, "cpu", "inkling2_loop", None, "fused", "eager")
    fused = card_check.identity(config, "cpu", "inkling2_loop", None, "fused", "fused")
    assert fused["settings"]["attention"] == "fused"


def test_an_explicit_matching_resume_still_compares_the_old_path(switch, fresh_probe, tmp_path,
                                                                monkeypatch, caplog):
    """POROS_INKLING_ATTENTION=fused resuming a fused checkpoint whose run took the kernel, on a
    card (the CPU) that gives the torch tiling: path_was and one warning, as unset does."""
    switch("fused")
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    trainer.compute._record_inkling_attention(m)  # at setup: the switch is set
    from poros.train.checkpointing import _Checkpointing

    _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / "c", FUSED)))
    with caplog.at_level("WARNING"):
        m(input_ids=tiny.ids()).logits.sum()
    record = trainer.config.ran_compute["inkling_attention"]
    assert record["path"] == "torch" and record["path_was"] == "kernel"
    assert len([r for r in caplog.records
                if "while this GPU's check selected the" in r.getMessage()]) == 1


@pytest.mark.parametrize("setting,recorded,want", [
    (None, True, "fused"), (None, False, "eager"), (None, None, "eager"),
    ("eager", True, "eager"), ("fused", False, "fused")])
def test_the_card_check_runs_the_mode_the_run_will_train_on(setting, recorded, want, switch,
                                                            tmp_path, monkeypatch):
    """Unset, the newest checkpoint in the run's folder decides (a resume there follows it);
    no checkpoint: eager; set: the setting."""
    from poros.core import checkpoints
    from poros.train.trainer import _run_attention

    switch(setting)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    if recorded is not None:
        _checkpoint(tmp_path / "checkpoint-2", None)
        _checkpoint(tmp_path / "checkpoint-4", FUSED if recorded else None)
    assert _run_attention(SimpleNamespace(output_dir=str(tmp_path)), "inkling2_loop") == want


@pytest.mark.parametrize("setting", [None, "fused"])
def test_another_family_s_check_identity_ignores_the_switch(setting, switch, tmp_path,
                                                            monkeypatch):
    """The switch is Inkling 2's: another asserted family's check runs eager and its identity is
    the same with the switch set or unset, so its passed check is still reused."""
    from poros.core import checkpoints
    from poros.moe import card_check
    from poros.train.trainer import _run_attention

    switch(setting)
    monkeypatch.setattr(checkpoints, "is_complete", lambda d: True)
    _checkpoint(tmp_path / "checkpoint-4", FUSED)
    mode = _run_attention(SimpleNamespace(output_dir=str(tmp_path)), "qwen3_moe")
    assert mode == "eager"
    config = SimpleNamespace(model_name_or_path="m", model_revision="r", store="ram",
                             torch_dtype="bfloat16", lora_rank=8, lora_alpha=16,
                             lora_dropout=0.0, seed=1, moe_expert_compute=None,
                             moe_expert_grouping=None)
    assert card_check.identity(config, "cpu", "qwen3_moe", None, "fused", mode) == (
        card_check.identity(config, "cpu", "qwen3_moe", None, "fused"))


def test_an_eval_scores_the_base_in_the_adapter_s_attention(switch, fresh_probe, tmp_path,
                                                            monkeypatch):
    """Before the base's pass, the engine's model takes the attention the adapter's checkpoint
    recorded, so both passes run it."""
    from poros.cli.verbs import evaluate_pass as ep

    switch(None)
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    ep.attention_of(trainer, _checkpoint(tmp_path / "c", FUSED))
    assert _mode(m) == "fused"
    ep.attention_of(trainer, _checkpoint(tmp_path / "e", None))
    assert _mode(m) == "eager"


def test_the_text_family_s_check_runs_fused_and_its_resume_is_accepted(switch, fresh_probe,
                                                                       tmp_path, monkeypatch):
    """``inkling2_loop_text`` runs the same attention as ``inkling2_loop``: with the switch set
    its check runs fused, its identity says so, and a resume of a fused checkpoint is taken."""
    from poros.moe import card_check
    from poros.train.trainer import _run_attention

    switch("fused")
    mode = _run_attention(SimpleNamespace(output_dir=str(tmp_path)), "inkling2_loop_text")
    assert mode == "fused"
    config = SimpleNamespace(model_name_or_path="m", model_revision="r", store="ram",
                             torch_dtype="bfloat16", lora_rank=8, lora_alpha=16,
                             lora_dropout=0.0, seed=1, moe_expert_compute=None,
                             moe_expert_grouping=None)
    ident = card_check.identity(config, "cpu", "inkling2_loop_text", None, "fused", mode)
    assert ident["settings"]["attention"] == "fused"
    m = _frozen()
    _load(m, _checkpoint(tmp_path / "c", FUSED), monkeypatch,
          card_check={"passed": True, "identity": ident})
    assert _mode(m) == "fused"


def test_the_check_runs_the_mode_of_the_checkpoint_the_run_opens(switch, tmp_path):
    """``Run.open(checkpoint, output_dir=<another, empty folder>)``: the check's mode is the
    opened checkpoint's, not the empty destination's."""
    from poros.train.trainer import _run_attention

    switch(None)
    opened = _checkpoint(tmp_path / "elsewhere" / "checkpoint-4", FUSED)
    empty = tmp_path / "new"
    empty.mkdir()
    config = SimpleNamespace(output_dir=str(empty))
    assert _run_attention(config, "inkling2_loop", opened=str(opened)) == "fused"
    assert _run_attention(SimpleNamespace(output_dir=str(empty)), "inkling2_loop") == "eager"


def test_run_open_names_the_checkpoint_for_the_check(tmp_path, monkeypatch):
    """``Run.open`` gives the engine the checkpoint it opens (an argument of from_pretrained),
    before the engine (and its check) is built."""
    import json

    from poros.train import run as run_mod

    ckpt = _checkpoint(tmp_path / "run" / "checkpoint-4", FUSED)
    saved = json.loads((ckpt / "poros_config.json").read_text())
    saved.update(model_name_or_path="m", output_dir=str(tmp_path / "run"))
    (ckpt / "poros_config.json").write_text(json.dumps(saved))
    seen = {}

    class Stop(Exception):
        pass

    def loaded(name, config, tokenizer, attention=None):
        seen["opened"] = (attention or run_mod._OPEN_START.get()).checkpoint
        raise Stop

    monkeypatch.setattr(run_mod, "_checkpoint_in", lambda path: ckpt)
    monkeypatch.setattr(run_mod.Run, "_loaded",
                        classmethod(lambda cls, *a, **k: loaded(*a, **k)))
    monkeypatch.setattr("poros.stores.recorded_store", lambda saved, given: (saved, None))
    with pytest.raises(Stop):
        run_mod.Run.open(ckpt, output_dir=str(tmp_path / "elsewhere"))
    assert seen["opened"] == str(ckpt)


def test_a_decided_model_compares_the_path_a_fused_load_recorded(switch, fresh_probe, tmp_path,
                                                                 monkeypatch, caplog):
    """Switch set; the model has decided (a scored pass); a load of a fused checkpoint recorded
    on the other path resets its verdict, so the next call decides again and compares: one
    warning, path_was kept. A load that fails leaves nothing to compare."""
    from poros.train.checkpointing import _Checkpointing

    switch("fused")
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    trainer.compute._record_inkling_attention(m)
    m(input_ids=tiny.ids()).logits.sum()  # decided: the torch tiling (the CPU)
    broken = tiny.model(torch.float32)  # trainable: an empty adapter does not match it
    other = _trainer(broken, tmp_path / "o", monkeypatch)
    with pytest.raises(RuntimeError, match="does not match"):
        _Checkpointing.load_checkpoint(other, str(_checkpoint(tmp_path / "f", FUSED)),
                                       load_optimizer=False, load_rng=False)
    assert getattr(other.compute, "_attention_path_was", None) is None
    _Checkpointing.load_checkpoint(trainer, str(_checkpoint(tmp_path / "c", FUSED)),
                                   load_optimizer=False, load_rng=False)
    with caplog.at_level("WARNING"):
        m(input_ids=tiny.ids()).logits.sum()
        m(input_ids=tiny.ids()).logits.sum()
    record = trainer.config.ran_compute["inkling_attention"]
    assert record["path"] == "torch" and record["path_was"] == "kernel"
    assert len([r for r in caplog.records
                if "while this GPU's check selected the" in r.getMessage()]) == 1


def test_an_eval_on_another_card_warns_once(switch, fresh_probe, tmp_path, monkeypatch, caplog):
    """Unset: the eval takes the checkpoint's mode for the base, then loads the adapter: two
    decisions, one warning."""
    from poros.cli.verbs import evaluate_pass as ep
    from poros.train.checkpointing import _Checkpointing

    switch(None)
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    ckpt = _checkpoint(tmp_path / "c", FUSED)
    with caplog.at_level("WARNING"):
        ep.attention_of(trainer, ckpt)
        m(input_ids=tiny.ids()).logits.sum()  # the base's pass
        _Checkpointing.load_checkpoint(trainer, str(ckpt), load_optimizer=False, load_rng=False)
        m(input_ids=tiny.ids()).logits.sum()  # the adapter's pass
    assert trainer.config.ran_compute["inkling_attention"]["path_was"] == "kernel"
    assert len([r for r in caplog.records
                if "while this GPU's check selected the" in r.getMessage()]) == 1


def test_a_direct_resume_onto_another_checked_attention_says_what_to_do(
    switch, fresh_probe, tmp_path, monkeypatch
):
    """``PorosTrainer`` built with an empty folder (its check ran eager), then
    ``train(resume_from=<fused checkpoint>)``: refused before any weight is read, the fix naming
    the switch and the two ways that open the checkpoint first."""
    from poros.core.errors import PorosConfigError

    switch(None)
    m = _frozen()
    ckpt = _checkpoint(tmp_path / "c", FUSED)

    def no_weights(*args, **kwargs):
        raise AssertionError("a weight was read")

    monkeypatch.setattr(torch, "load", no_weights)
    with pytest.raises(PorosConfigError, match="check ran with eager Inkling attention") as refused:
        _load(m, ckpt, monkeypatch, card_check={"passed": True, "identity": {"settings": {}}})
    fix = refused.value.info.remediation
    assert "POROS_INKLING_ATTENTION=fused" in fix and "Run.open" in fix
    assert "--resume-from" in fix and _mode(m) == "eager"


def test_the_card_check_takes_cuda_s_out_of_memory_error_by_its_type(monkeypatch):
    """An arm raising CUDA's own out-of-memory error with a launcher's message (no "out of
    memory" in it) is "no room", as any out-of-memory error is: the smaller slice is tried."""
    from poros.moe import card_check

    def arm(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA driver error: CUDA_ERROR_OUT_OF_MEMORY")

    monkeypatch.setattr(card_check, "arm", arm)
    out = card_check._compare_arms("inkling2_loop", SimpleNamespace(seed=1), "cpu",
                                   lambda: None, lambda m, s: None)
    assert out["passed"] is False and out["differs"] == ["no room"]
    assert out["error"] == "OutOfMemoryError"


def test_an_eval_with_the_other_attention_set_says_so_once(switch, fresh_probe, tmp_path,
                                                           monkeypatch, caplog):
    """POROS_INKLING_ATTENTION=eager on an eval of a fused checkpoint: both passes eager (the
    setting is honoured), one warning, and the eval's record says it."""
    from poros.cli.verbs import evaluate_pass as ep
    from poros.train.checkpointing import _Checkpointing
    from poros.train.compute import ATTENTION_EVAL_OTHER

    switch("eager")
    m = _frozen()
    trainer = _trainer(m, tmp_path, monkeypatch)
    ckpt = _checkpoint(tmp_path / "c", FUSED)
    with caplog.at_level("WARNING"):
        note = ep.attention_of(trainer, ckpt)
        _Checkpointing.load_checkpoint(trainer, str(ckpt), load_optimizer=False, load_rng=False)
    assert note == ATTENTION_EVAL_OTHER.format(was="fused", setting="eager")
    assert _mode(m) == "eager"
    assert len([r for r in caplog.records if r.getMessage() == note]) == 1


#: The keys `poros eval --json` wrote before the attention note existed (833e36684's EvalOutput:
#: every field but ``samples``, which is never in JSON).
EVAL_KEYS_BEFORE = {"schema", "adapter", "dataset", "metrics", "run", "checkpoint", "shape",
                    "rows_from", "rows", "of", "base", "trained", "change", "improved",
                    "turn_end", "answer_rows", "verdict", "warning", "next", "simulated",
                    "support", "model_type"}


def test_an_eval_s_json_with_no_note_has_the_keys_it_had_before():
    """No attention note (the switch unset, or matching): the JSON is what it was, key for key;
    a note adds the one key."""
    import json

    from poros.cli.schemas import EvalOutput

    plain = EvalOutput(adapter="a", dataset="d", metrics={"eval_loss": 1.0})
    assert set(json.loads(plain.model_dump_json(by_alias=True))) == EVAL_KEYS_BEFORE
    assert set(plain.model_dump(mode="json", by_alias=True)) == EVAL_KEYS_BEFORE
    noted = EvalOutput(adapter="a", dataset="d", metrics={}, attention="the note")
    said = json.loads(noted.model_dump_json(by_alias=True))
    assert set(said) == EVAL_KEYS_BEFORE | {"attention"} and said["attention"] == "the note"


def test_the_config_eval_s_json_carries_the_attention_note():
    """``poros eval run.yaml --adapter ... --json`` (the classic loop's eval): the note its load
    recorded is in its JSON; with none, the key is left out."""
    import json
    from pathlib import Path

    from poros.cli.commands.export import _classic_eval_output

    trainer = SimpleNamespace(compute=SimpleNamespace(attention_eval_note="the note"))
    out = _classic_eval_output(trainer, Path("ckpt"), "rows", {"eval_loss": 1.0})
    assert json.loads(out.model_dump_json(by_alias=True))["attention"] == "the note"
    quiet = _classic_eval_output(SimpleNamespace(compute=SimpleNamespace(attention_eval_note=None)),
                                 Path("ckpt"), "rows", {})
    assert "attention" not in json.loads(quiet.model_dump_json(by_alias=True))


def test_a_matching_eval_after_a_mismatching_one_carries_no_note(switch, fresh_probe, tmp_path,
                                                                 monkeypatch, caplog):
    """One trainer: an eval of a fused checkpoint with eager set (noted, one warning), then of an
    eager one (matching): no stale note."""
    from poros.cli.verbs import evaluate_pass as ep

    switch("eager")
    trainer = _trainer(_frozen(), tmp_path, monkeypatch)
    with caplog.at_level("WARNING"):
        first = ep.attention_of(trainer, _checkpoint(tmp_path / "f", FUSED))
        second = ep.attention_of(trainer, _checkpoint(tmp_path / "e", None))
    assert first is not None and second is None
    assert len([r for r in caplog.records if r.getMessage() == first]) == 1
