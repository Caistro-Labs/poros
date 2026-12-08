"""The dense models' long-row attention (``poros.core.fused.attention.install_long_sdpa``) and the
rule that turns it on (``poros.core.compute.attention_choice``), on the CPU: which calls the
memory-efficient kernel takes (a tiny Qwen3.5, mask None and a padding mask), that a call it
does not take and a run that did not choose it keep transformers' SDPA bit for bit, the rule's
arithmetic, and what a run records. The kernel's own repeatability is a GPU fact:
tests/gpu/test_long_attention.py."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from poros.core import compute  # noqa: E402
from poros.core.fused import attention  # noqa: E402

GiB = 2**30


def _model():
    torch.manual_seed(0)
    config = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "full_attention",
                     "linear_attention"],
        tie_word_embeddings=False)
    config._attn_implementation = "sdpa"
    return modeling.Qwen3_5TextModel(config).eval()


def _inputs(padded):
    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(1))
    mask = torch.ones_like(ids)
    if padded:
        mask[1, 9:] = 0  # right padding, as Poros's batcher pads
    return ids, mask


@pytest.fixture
def kernel_on_cpu(monkeypatch):
    """The routing on the CPU: the device check passes and the kernel's place is taken by SDPA's
    math with the same arguments, recording each call."""
    calls = []

    def efficient(q, k, v, scale, mask=None):
        calls.append(None if mask is None else tuple(mask.shape))
        group = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
        if mask is None:
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                                 scale=scale)
        else:
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                                 scale=scale)
        return o.transpose(1, 2)

    monkeypatch.setattr(attention, "_on_cuda", lambda t: True)
    monkeypatch.setattr(attention, "sdpa_efficient", efficient)
    return calls


@pytest.mark.parametrize("padded", [False, True])
def test_a_tiny_qwen3_5_takes_the_kernel_for_every_full_attention_call(kernel_on_cpu, padded):
    model = _model()
    ids, mask = _inputs(padded)
    with torch.no_grad():
        want = model(input_ids=ids, attention_mask=mask).last_hidden_state
        assert attention.install_long_sdpa(model)
        assert model.config._attn_implementation == attention.LONG_NAME
        got = model(input_ids=ids, attention_mask=mask).last_hidden_state
    # one full-attention layer: one call, mask None unpadded (causal), the padding mask padded
    assert kernel_on_cpu == ([(2, 1, 12, 12)] if padded else [None])
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    assert attention.uninstall_long_sdpa(model)
    assert model.config._attn_implementation == "sdpa"


def test_long_usable_accepts_the_calls_it_computes_and_no_other(kernel_on_cpu):
    q = torch.zeros(2, 4, 12, 8)
    kv = torch.zeros(2, 2, 12, 8)
    ok = attention.long_usable
    assert ok(q, kv, kv, None, 0.0, {})
    assert ok(q, kv, kv, torch.ones(2, 1, 12, 12, dtype=torch.bool), 0.0, {})
    assert ok(q, kv, kv, torch.zeros(1, 1, 12, 16), 0.0, {})  # a longer mask is cut to the keys
    assert not ok(q, kv, kv, None, 0.1, {})  # dropout
    assert not ok(q, kv, kv, None, 0.0, {"softcap": 50.0})  # an attention soft cap
    assert not ok(q, kv, kv, None, 0.0, {"s_aux": torch.zeros(4)})  # sinks
    assert not ok(q, kv[:, :, :6], kv[:, :, :6], None, 0.0, {})  # a cache: fewer queries
    assert not ok(q, torch.zeros(2, 3, 12, 8), torch.zeros(2, 3, 12, 8), None, 0.0, {})
    assert not ok(q, kv, kv, torch.ones(12, 12, dtype=torch.bool), 0.0, {})  # not 4-D
    assert not ok(q, kv, kv, torch.zeros(2, 1, 12, 12, dtype=torch.float16), 0.0, {})
    assert not ok(q, kv.half(), kv, None, 0.0, {})
    # the MoE models' function keeps refusing a mask, as before
    assert attention.sdpa_usable(q, kv, kv, None, 0.0, {}) is False  # CPU
    assert attention.usable(q, kv, kv, None, 0.0) is False  # CPU: the fused Qwen2 layer's check


def test_on_the_cpu_the_installed_model_is_transformers_sdpa_bit_for_bit():
    """No CUDA: every call falls back to transformers' SDPA function, unchanged."""
    model = _model()
    for padded in (False, True):
        ids, mask = _inputs(padded)
        with torch.no_grad():
            attention.uninstall_long_sdpa(model)
            want = model(input_ids=ids, attention_mask=mask).last_hidden_state
            attention.install_long_sdpa(model)
            got = model(input_ids=ids, attention_mask=mask).last_hidden_state
        assert torch.equal(got, want)


def test_a_model_without_sdpa_is_left_alone():
    model = _model()
    model.config._attn_implementation = "eager"
    assert not attention.install_long_sdpa(model)
    assert model.config._attn_implementation == "eager"


def _left_padded(batch=3, length=10):
    """transformers' SDPA mask of a left-padded batch: row b's first 2*b keys are padding."""
    q = torch.arange(length)
    causal = q[None, :] <= q[:, None]
    keep = torch.ones(batch, length, dtype=torch.bool)
    for b in range(batch):
        keep[b, : 2 * b] = False
    return (causal[None] & keep[:, None, :])[:, None], keep


def test_prepare_mask_opens_only_rows_with_no_key():
    mask, keep = _left_padded()
    got, live = attention.prepare_mask(mask, 10)
    assert live.shape == (3, 1, 10)
    # a left-padded query sees only padding keys before it: no key at all
    assert torch.equal(live[:, 0], keep)
    assert torch.equal(got[live], mask[live])  # a row that attends a key: as it was
    assert bool(got[~live].all())  # a row of nothing: every key, for the kernel only
    longer = torch.cat([mask, torch.zeros(3, 1, 10, 6, dtype=torch.bool)], dim=-1)
    assert torch.equal(attention.prepare_mask(longer, 10)[0], got)  # cut to the keys
    additive = torch.zeros(mask.shape).masked_fill(~mask, torch.finfo(torch.float32).min)
    got_f, live_f = attention.prepare_mask(additive, 10)
    assert torch.equal(live_f, live) and bool((got_f[~live_f] == 0).all())
    assert torch.equal(got_f[live_f], additive[live_f])


def test_a_left_padded_batch_is_finite_and_zero_on_padded_rows(kernel_on_cpu):
    """Through long_attention_forward with the kernel stubbed: the stub sees no row of nothing,
    the padded queries' output is zero (the math backend's safe softmax), and the real rows are
    the math backend's."""
    mask, keep = _left_padded()
    g = torch.Generator().manual_seed(2)
    q = torch.randn(3, 4, 10, 8, generator=g, requires_grad=True)
    k = torch.randn(3, 2, 10, 8, generator=g, requires_grad=True)
    v = torch.randn(3, 2, 10, 8, generator=g, requires_grad=True)
    module = types.SimpleNamespace(is_causal=True)
    out, _ = attention.long_attention_forward(module, q, k, v, mask, scaling=8 ** -0.5)
    assert kernel_on_cpu == [(3, 1, 10, 10)]
    assert torch.isfinite(out).all()
    assert bool((out[~keep] == 0).all())  # [B, S, H, D] at the padded queries
    want = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), attn_mask=mask,
        scale=8 ** -0.5).transpose(1, 2)
    torch.testing.assert_close(out[keep], want[keep], rtol=1e-5, atol=1e-6)
    out.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in (q, k, v))
    assert bool((q.grad.transpose(1, 2)[~keep] == 0).all())


# -- the rule ----------------------------------------------------------------------------------


def _cfg(**kw):
    base = dict(memory_efficient_attention=None, deterministic=True, max_seq_length=512,
                per_device_batch_size=1)
    return types.SimpleNamespace(**{**base, **kw})


def test_score_bytes():
    assert compute.score_bytes(8192, 24) == 6 * GiB  # the 27B's 8,192-token ask, measured
    assert compute.score_bytes(16384, 24) == 24 * GiB
    assert compute.score_bytes(512, 64, rows=2) == 2 * 64 * 512 * 512 * 4


CARD_24 = 24564 * 2**20  # an RTX 4090's total memory (23.99 GiB)
CARD_8 = 8188 * 2**20
CARD_40 = 40438 * 2**20  # an A100 40 GB's (39.49 GiB)


@pytest.mark.parametrize("length,heads,rows,total,kernel", [
    (8192, 24, 1, CARD_24, "efficient"),  # Qwen3.8-27B on a 24 GB card: 6 GiB > 2.4
    (4096, 24, 1, CARD_24, "math"),  # 1.5 GiB: as it trained (section 3, run a)
    (8192, 24, 1, CARD_40, "efficient"),  # the 27B on an A100 40 GB: 6 GiB > 3.9
    (2048, 64, 1, CARD_8, "efficient"),  # a 72B at 2,048 tokens on an 8 GB card: 1 GiB > 0.8
    (1536, 64, 1, CARD_8, "math"),  # 0.56 GiB
    (2048, 64, 8, CARD_24, "efficient"),  # eight rows a micro-batch: 8 GiB
    (512, 64, 1, CARD_8, "math"),  # the published lengths: 64 MiB
    (65536, 24, 1, None, "math"),  # total memory unknown
])
def test_the_rule(length, heads, rows, total, kernel):
    got = compute.attention_choice(_cfg(max_seq_length=length, per_device_batch_size=rows),
                                   heads=heads, total_bytes=total)
    assert got.kernel == kernel and got.reason


def test_a_pair_recipe_counts_both_rows():
    sft = _cfg(max_seq_length=1536, recipe="sft")
    dpo = _cfg(max_seq_length=1536, recipe="dpo")
    assert compute.pass_rows(sft) == 1 and compute.pass_rows(dpo) == 2
    assert compute.attention_choice(sft, heads=64, total_bytes=CARD_8).kernel == "math"
    assert compute.attention_choice(dpo, heads=64, total_bytes=CARD_8).kernel == "efficient"


def test_the_setting_sdpa_and_determinism_decide_first():
    assert compute.attention_choice(_cfg(memory_efficient_attention=True), heads=1,
                                    total_bytes=80 * GiB).kernel == "efficient"
    assert compute.attention_choice(_cfg(memory_efficient_attention=False, max_seq_length=65536),
                                    heads=64, total_bytes=GiB).kernel == "math"
    assert compute.attention_choice(_cfg(deterministic=False, max_seq_length=65536), heads=64,
                                    total_bytes=GiB).kernel == "torch"
    assert compute.attention_choice(_cfg(memory_efficient_attention=True), heads=1,
                                    total_bytes=GiB, sdpa=False).kernel == "math"


def test_both_arms_and_any_placement_decide_alike():
    """Streamed or resident, tables on the card or in host RAM, any path: the same inputs."""
    from poros.core.config import PorosConfig

    base = dict(model_name_or_path="m", dataset="synthetic", max_seq_length=8192)
    arms = [PorosConfig(**base),
            PorosConfig(**base, resident_blocks=64, offload_embeddings_and_head=False),
            PorosConfig(**base, path="sequential", offload_embeddings_and_head=True),
            PorosConfig(**base, path="fast", block_size=1)]
    got = {compute.attention_choice(c, heads=24, total_bytes=CARD_24) for c in arms}
    assert len(got) == 1 and next(iter(got)).kernel == "efficient"


def test_the_config_field_is_unset_by_default():
    from poros.core.config import PorosConfig

    cfg = PorosConfig(model_name_or_path="m", dataset="synthetic")
    assert cfg.memory_efficient_attention is None and cfg.chunked_softcap_loss is False


# -- what a run records ------------------------------------------------------------------------


def _trainer(device, **cfg):
    from poros.train.compute import RunCompute

    model = _model()
    t = types.SimpleNamespace(model=model, device=torch.device(device),
                              config=types.SimpleNamespace(ran_compute=None, compute_reason=None,
                                                           **{**vars(_cfg()), **cfg}))
    t.compute = RunCompute(t)
    return t


def _card(monkeypatch, total=CARD_24, free=22 * GiB):
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device=None: types.SimpleNamespace(total_memory=total))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (free, total))


def test_a_cuda_run_records_its_kernel_once(monkeypatch):
    _card(monkeypatch)
    short = _trainer("cuda")
    short.compute.install_attention()
    assert short.config.ran_compute["attention"] == "math"
    assert short.model.config._attn_implementation == "sdpa"  # nothing installed
    # 4 heads: one matrix at 2**17 tokens is 256 GiB
    long = _trainer("cuda", max_seq_length=2**17)
    long.compute.install_attention()
    assert long.config.ran_compute["attention"] == "efficient"
    assert long.model.config._attn_implementation == attention.LONG_NAME
    from poros.core.compute import ATTENTION_LONG

    assert long.config.ran_compute["attention_reason"].startswith(ATTENTION_LONG.split("{")[0])


def test_free_memory_does_not_move_the_decision(monkeypatch):
    """Another process, or this run's own tables, leave the decision where it was."""
    seen = set()
    for free in (23 * GiB, 12 * GiB, 1 * GiB, 0):
        _card(monkeypatch, free=free)
        for length in (4096, 8192):
            t = _trainer("cuda", max_seq_length=length)
            t.model.config.num_attention_heads = 24
            t.compute.install_attention()
            seen.add((length, t.config.ran_compute["attention"],
                      t.config.ran_compute["attention_reason"]))
    assert len(seen) == 2  # one decision, word for word, per length
    assert {(n, k) for n, k, _ in seen} == {(4096, "math"), (8192, "efficient")}


def test_a_resume_keeps_its_checkpoints_kernel(monkeypatch):
    from poros.train.compute import ATTENTION_RESUMED

    _card(monkeypatch)
    t = _trainer("cuda")
    t.compute.install_attention()
    t.compute.keep_checkpoint_attention({"ran_compute": {"attention": "efficient",
                                                         "attention_reason": "set"}})
    assert t.config.ran_compute["attention"] == "efficient"
    assert t.config.ran_compute["attention_reason"] == ATTENTION_RESUMED.format(reason="set")
    assert t.model.config._attn_implementation == attention.LONG_NAME
    t.compute.keep_checkpoint_attention({"ran_compute": {"attention": "math"}})
    assert t.model.config._attn_implementation == "sdpa"
    t.compute.keep_checkpoint_attention(None)  # no readable config: nothing recorded, math
    assert t.config.ran_compute["attention"] == "math"
    assert t.model.config._attn_implementation == "sdpa"


def test_the_cpu_records_nothing_and_refuses_the_setting():
    from poros.core.errors import PorosConfigError

    t = _trainer("cpu")
    t.compute.install_attention()
    assert t.config.ran_compute is None
    with pytest.raises(PorosConfigError, match="memory_efficient_attention"):
        _trainer("cpu", memory_efficient_attention=True).compute.install_attention()


class _Stop(Exception):
    pass


@pytest.mark.parametrize("kw,keeps", [
    (dict(load_optimizer=False, load_rng=False), True),  # an eval (poros eval, run.py)
    (dict(), True),  # a resume
])
def test_an_eval_and_a_resume_take_the_runs_recorded_kernel(tmp_path, kw, keeps, monkeypatch):
    import json

    from poros.train.checkpointing import _Checkpointing

    ckpt = tmp_path / "checkpoint-3"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({"ran_compute": {"attention":
                                                                        "efficient"}}))
    kept = []

    def keep(saved):
        kept.append(saved["ran_compute"]["attention"])
        raise _Stop

    me = types.SimpleNamespace(model=object(), block_manager=object(), _metal=False,
                               compute=types.SimpleNamespace(keep_checkpoint_attention=keep,
                                                             keep_checkpoint_head_loss=lambda
                                                             saved, resume: None),
                               optimizer=None, _same_run=lambda c: [],
                               _same_update_rule=lambda c: None)
    me.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        me, c, resume=resume)
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        _Checkpointing.load_checkpoint(me, str(ckpt), **kw)
    except _Stop:
        pass
    except Exception:  # past the kernel: the rest of the load, which this stub cannot do
        pass
    assert kept == (["efficient"] if keeps else [])


@pytest.mark.parametrize("kw", [dict(load_optimizer=False, load_rng=False), dict()],
                         ids=["eval", "resume"])
def test_a_checkpoint_that_recorded_no_kernel_stays_on_math(tmp_path, kw, monkeypatch):
    """A 1.0.0 checkpoint (its config has no ran_compute attention), resumed or scored in a
    config a fresh run would put on the efficient kernel: the math backend it trained on."""
    import json

    from poros.train.checkpointing import _Checkpointing
    from poros.train.compute import ATTENTION_UNRECORDED

    _card(monkeypatch)
    t = _trainer("cuda", max_seq_length=2**17)  # 256 GiB of scores: a fresh run is efficient
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "efficient"
    ckpt = tmp_path / "checkpoint-4"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({"max_seq_length": 2**17,
                                                        "ran_compute": {"fused_compute": True}}))
    me = types.SimpleNamespace(model=t.model, block_manager=object(), _metal=False,
                               compute=t.compute, optimizer=None, _same_run=lambda c: [],
                               _same_update_rule=lambda c: None)
    me.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        me, c, resume=resume)
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        _Checkpointing.load_checkpoint(me, str(ckpt), **kw)
    except Exception:  # past the kernel: the rest of the load, which this stub cannot do
        pass
    assert t.config.ran_compute["attention"] == "math"
    assert t.config.ran_compute["attention_reason"] == ATTENTION_UNRECORDED
    assert t.model.config._attn_implementation == "sdpa"


def test_a_default_that_takes_the_efficient_kernel_says_so_at_setup(monkeypatch, caplog):
    """Qwen2.5-0.5B (14 heads) at 2,048 tokens x 8 rows on an 8 GB card: a 1.0.0 config that now
    switches, said once at setup; set explicitly, or on math, nothing is said."""
    import logging

    from poros.train.compute import ATTENTION_SWITCHED

    _card(monkeypatch, total=CARD_8, free=7 * GiB)
    head = ATTENTION_SWITCHED.split("{")[0]
    for cfg, said in ((dict(max_seq_length=2048, per_device_batch_size=8), True),
                      (dict(max_seq_length=2048, per_device_batch_size=1), False),
                      (dict(max_seq_length=2048, per_device_batch_size=8,
                            memory_efficient_attention=True), False)):
        caplog.clear()
        t = _trainer("cuda", **cfg)
        t.model.config.num_attention_heads = 14
        with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
            t.compute.install_attention()
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(head)]
        assert len(lines) == (1 if said else 0), (cfg, lines)
        if said:
            assert t.config.ran_compute["attention_reason"] in lines[0]


def test_a_view_with_a_strided_last_dimension_reaches_the_kernel_contiguous(kernel_on_cpu,
                                                                             monkeypatch):
    seen = []
    stub = attention.sdpa_efficient

    def strides(q, k, v, scale, mask=None):
        seen.append([t.stride(-1) for t in (q, k, v)])
        return stub(q, k, v, scale, mask)

    monkeypatch.setattr(attention, "sdpa_efficient", strides)
    g = torch.Generator().manual_seed(3)
    wide = torch.randn(1, 4, 12, 16, generator=g)
    q = wide[..., ::2]  # last-dimension stride 2
    k = torch.randn(1, 2, 12, 16, generator=g)[..., ::2]
    v = torch.randn(1, 2, 12, 8, generator=g)
    module = types.SimpleNamespace(is_causal=True)
    out, _ = attention.long_attention_forward(module, q, k, v, None, scaling=8 ** -0.5)
    assert seen == [[1, 1, 1]]
    want, _ = attention.long_attention_forward(module, q.contiguous(), k.contiguous(), v, None,
                                               scaling=8 ** -0.5)
    assert torch.equal(out, want)
    kv = torch.zeros(1, 2, 12, 8, dtype=torch.float64)
    assert not attention.long_usable(torch.zeros(1, 4, 12, 8, dtype=torch.float64), kv, kv,
                                     None, 0.0, {})


def test_train_at_another_length_decides_the_kernel_again(monkeypatch):
    """Loaded at 2,048 tokens, trained at 2**17 (train(seq_len=)): the kernel a load at 2**17
    takes, before the first forward; back at the load's length, as the load decided."""
    _card(monkeypatch)
    t = _trainer("cuda", max_seq_length=2048)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "math"
    t.config.max_seq_length = 2**17  # what train(seq_len=) sets before _fit_at_length
    t.compute.reconsider_attention()
    assert t.config.ran_compute["attention"] == "efficient"
    assert t.model.config._attn_implementation == attention.LONG_NAME
    loaded = _trainer("cuda", max_seq_length=2**17)
    loaded.compute.install_attention()
    assert loaded.config.ran_compute == t.config.ran_compute
    t.config.max_seq_length = 2048
    t.compute.reconsider_attention()
    assert t.config.ran_compute["attention"] == "math"
    assert t.model.config._attn_implementation == "sdpa"


def test_train_calls_the_reconsideration_after_the_length_is_set():
    import inspect

    from poros.train.trainer import PorosTrainer

    src = inspect.getsource(PorosTrainer.train)
    assert (src.index("config.max_seq_length = seq_len")
            < src.index("self.compute.reconsider_attention()")
            < src.index("self.load_checkpoint(resume_from)"))


def test_deterministic_false_records_torch_and_keeps_it(monkeypatch):
    """With deterministic false nothing pins the math backend, so math is never recorded:
    memory_efficient_attention: false and a resume of a math or 1.0.0 checkpoint stay "torch"."""
    _card(monkeypatch)
    for want in (None, False):
        t = _trainer("cuda", deterministic=False, memory_efficient_attention=want,
                     max_seq_length=2**17)
        t.compute.install_attention()
        assert t.config.ran_compute["attention"] == "torch"
        for saved in ({"ran_compute": {}}, {"ran_compute": {"attention": "math"}}):
            t.compute.keep_checkpoint_attention(saved)
            assert t.config.ran_compute["attention"] == "torch"
    t = _trainer("cuda", deterministic=False, memory_efficient_attention=True)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "efficient"  # set: the kernel is pinned


@pytest.mark.parametrize("field,value", [("attention_dropout", 0.1),
                                         ("attn_logit_softcapping", 50.0)])
def test_attention_the_kernel_cannot_compute_stays_on_math(monkeypatch, field, value):
    """Attention dropout or an attention soft cap: every call keeps transformers' SDPA, so the
    run records math (training and eval alike), and a set true is refused."""
    from poros.core.errors import PorosConfigError

    _card(monkeypatch)
    t = _trainer("cuda", max_seq_length=2**17)
    setattr(t.model.config, field, value)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "math"
    assert t.model.config._attn_implementation == "sdpa"
    t = _trainer("cuda", memory_efficient_attention=True)
    setattr(t.model.config, field, value)
    with pytest.raises(PorosConfigError, match="memory_efficient_attention"):
        t.compute.install_attention()


# -- a start from an adapter is a new run: weights only ------------------------------------------


def test_a_start_from_an_adapter_loads_weights_only(tmp_path, monkeypatch):
    """start_from_adapter (init_adapter) marks its load weights only; load_checkpoint then
    restores none of the checkpoint run's compute (kernel, soft-capped loss), whatever it
    recorded, and the mark is gone after, failed load or not."""
    import json

    from poros.train.checkpointing import _Checkpointing

    ckpt = tmp_path / "checkpoint-9"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps({"ran_compute": {
        "attention": "efficient", "softcap_loss": True}}))
    seen, kept = [], []
    me = types.SimpleNamespace(
        config=types.SimpleNamespace(init_adapter=str(ckpt), lora_alpha=32),
        compute=types.SimpleNamespace(ran={"attention": "math", "attention_reason": "r"}),
        _weights_only=False)
    me.load_checkpoint = lambda c, **kw: seen.append((me._weights_only, kw))
    monkeypatch.setattr("poros.preflight.resume.require_start",
                        lambda cfg: (str(ckpt), None, {"lora_alpha": 32}))
    assert _Checkpointing.start_from_adapter(me) == str(ckpt)
    assert seen == [(True, {"load_optimizer": False, "load_rng": False})]
    assert me._weights_only is False

    def boom(c, **kw):
        raise RuntimeError("a failed load")

    me.load_checkpoint = boom
    with pytest.raises(RuntimeError):
        _Checkpointing.start_from_adapter(me)
    assert me._weights_only is False

    # in the load itself: nothing of the checkpoint's run is kept
    me2 = types.SimpleNamespace(model=object(), block_manager=object(), _metal=False,
                                optimizer=None, _same_run=lambda c: [], _weights_only=True,
                                _same_update_rule=lambda c: None)
    me2.keep_recorded_compute = lambda c, resume: kept.append(c)
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        _Checkpointing.load_checkpoint(me2, str(ckpt), load_optimizer=False, load_rng=False)
    except Exception:  # past the restore: the weights, which this stub cannot load
        pass
    assert kept == []
    me2._weights_only = False
    try:
        _Checkpointing.load_checkpoint(me2, str(ckpt), load_optimizer=False, load_rng=False)
    except Exception:
        pass
    assert [str(c) for c in kept] == [str(ckpt)]  # an eval: the run's compute


def test_a_resume_with_determinism_off_follows_a_recorded_efficient_kernel(monkeypatch):
    """A deterministic-false run that set memory_efficient_attention: true, resumed with the
    setting left out: setup says torch, and the resume takes the recorded efficient kernel back
    (the next update cannot run another backend); a math or missing record leaves torch's."""
    from poros.train.compute import ATTENTION_RESUMED

    _card(monkeypatch)
    t = _trainer("cuda", deterministic=False)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "torch"
    t.compute.keep_checkpoint_attention({"ran_compute": {"attention": "efficient",
                                                         "attention_reason": "set"}})
    assert t.config.ran_compute["attention"] == "efficient"
    assert t.config.ran_compute["attention_reason"] == ATTENTION_RESUMED.format(reason="set")
    assert t.model.config._attn_implementation == attention.LONG_NAME


@pytest.mark.parametrize("field,value", [("attention_dropout", 0.1),
                                         ("attn_logit_softcapping", 50.0)])
def test_the_plan_keeps_the_score_matrix_where_the_run_stays_on_math(field, value):
    """poros.plan.make.math_attention_runs asks attention_choice with the text config's
    attention dropout and soft cap, as the run does: a model whose run stays on math at a
    length the efficient kernel would take is planned with its [T, T] scores."""
    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.plan.make import math_attention_runs

    cfg = PorosConfig(model_name_or_path="m", dataset="synthetic", max_seq_length=8192)
    gpu = PlanGpu(name="RTX 4090", total_gib=23.99, free_gib=None, source="spec")
    text = {"num_attention_heads": 24}
    assert math_attention_runs(cfg, {"text_config": text}, gpu) is False  # efficient
    assert math_attention_runs(cfg, {"text_config": {**text, field: value}}, gpu) is True


def test_determinism_off_with_the_kernel_set_records_torch_on_a_math_checkpoint(monkeypatch):
    """deterministic false and memory_efficient_attention: true, resuming or scoring a 1.0.0 or
    math checkpoint: the model's own SDPA runs, unpinned, so the record says torch, not math."""
    _card(monkeypatch)
    for saved in ({"ran_compute": {}}, {"ran_compute": {"attention": "math"}}):
        t = _trainer("cuda", deterministic=False, memory_efficient_attention=True)
        t.compute.install_attention()
        assert t.config.ran_compute["attention"] == "efficient"
        t.compute.keep_checkpoint_attention(saved)
        assert t.config.ran_compute["attention"] == "torch"
        assert t.model.config._attn_implementation == "sdpa"
    # deterministic: the math backend is pinned, and math is what is recorded, as before
    t = _trainer("cuda", memory_efficient_attention=True)
    t.compute.install_attention()
    t.compute.keep_checkpoint_attention({"ran_compute": {}})
    assert t.config.ran_compute["attention"] == "math"


def test_a_kernel_taken_from_a_checkpoint_stays_through_train(monkeypatch):
    """load_checkpoint of a 1.0.0 (or math) checkpoint, then train() at a length a fresh run
    would put on the efficient kernel, with no resume argument: the checkpoint's math stays (the
    release's resume, bit for bit), the reconsideration skipped. A new run (a start from an
    adapter) clears the pin, and its own kernel may follow its length."""
    _card(monkeypatch)
    for saved in ({"ran_compute": {}}, {"ran_compute": {"attention": "math"}}):
        t = _trainer("cuda", max_seq_length=2048)
        t.compute.install_attention()
        t.compute.keep_checkpoint_attention(saved)  # load_checkpoint
        assert t.compute.attention_pinned
        t.config.max_seq_length = 8192 * 16  # train(seq_len=...) at a long length
        t.compute.reconsider_attention()
        assert t.config.ran_compute["attention"] == "math"
        assert t.model.config._attn_implementation == "sdpa"
    t.compute.attention_pinned = False  # what start_from_adapter does
    t.compute.reconsider_attention()
    assert t.config.ran_compute["attention"] == "efficient"


def test_a_checkpoint_with_no_readable_config_resumes_on_math(monkeypatch):
    """A legacy checkpoint with weights, optimizer and random states but no poros_config.json,
    resumed in a config a fresh run puts on the efficient kernel: the math backend it ran, as
    an unrecorded 1.0.0 checkpoint does, kept through train()."""
    from poros.train.compute import ATTENTION_UNRECORDED

    _card(monkeypatch)
    t = _trainer("cuda", max_seq_length=2**17)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "efficient"
    t.compute.keep_checkpoint_attention(None)
    assert t.config.ran_compute["attention"] == "math"
    assert t.config.ran_compute["attention_reason"] == ATTENTION_UNRECORDED
    t.compute.reconsider_attention()
    assert t.config.ran_compute["attention"] == "math"


def test_the_attention_kernel_takes_the_pass_s_real_rows(monkeypatch):
    """A pair file (or a first pass of two rows) at a length where one row keeps the math
    backend and two take the efficient kernel: decided on two."""
    from poros.core.config import PorosConfig

    cfg = PorosConfig(model_name_or_path="m", dataset="synthetic", max_seq_length=12288)
    # 4 heads x 12288^2 x 4 B = 2.25 GiB a row against a tenth of 24 GB (2.4 GiB)
    assert compute.attention_choice(cfg, heads=4, total_bytes=CARD_24).kernel == "math"
    cfg._data_shape = "pairs"
    assert compute.attention_choice(cfg, heads=4, total_bytes=CARD_24).kernel == "efficient"
    _card(monkeypatch)
    t = _trainer("cuda", max_seq_length=12288)
    t.compute.install_attention()
    assert t.config.ran_compute["attention"] == "math"
    t.compute.first_pass(2)
    assert t.config.ran_compute["attention"] == "efficient"
