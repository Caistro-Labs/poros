"""How a run's Gated DeltaNet layers compute (Qwen3.5's linear attention), decided once a run.

poros.core.compute.linear_attention_choice: unset, the transformers reference at every length
(the kernel is opt-in); POROS_LINEAR_ATTENTION=kernel takes the kernel on a CUDA card whose
probe passes (else the reference), =windowed the windowed path (bitwise where the
row is a multiple of 64 tokens, else within about 1e-7); the MoE Qwen3.5 types stay on the
reference. The trainer records it as ran_compute's linear_attention and
linear_attention_reason, and a resume or an eval keeps the run's recorded mode (a checkpoint
that recorded none stays on the reference)."""

from __future__ import annotations

import json
import logging
import re
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from poros.core import compute as core  # noqa: E402
from poros.core import linear_attention as la  # noqa: E402
from poros.core.errors import PorosConfigError  # noqa: E402
from poros.train import compute as train_compute  # noqa: E402
from poros.train.compute import RunCompute  # noqa: E402

ENV = core.LINEAR_ATTENTION_ENV
LIMIT = core.LINEAR_ATTENTION_REFERENCE_MAX
# the fixed words of the lines said when the Gated DeltaNet layers leave or come back from the
# reference (each template's longest piece between its fields)
_TEMPLATES = (train_compute.LINEAR_ATTENTION_WINDOWED_RESUME_REFUSED,
              train_compute.LINEAR_ATTENTION_WINDOWED_EVAL_REFERENCE,
              train_compute.LINEAR_ATTENTION_SWITCHED,
              train_compute.LINEAR_ATTENTION_RESUME_REFUSED,
              train_compute.LINEAR_ATTENTION_LAYERS, train_compute.LINEAR_ATTENTION_FIRST_CALL,
              train_compute.LINEAR_ATTENTION_EVAL_REFERENCE,
              train_compute.LINEAR_ATTENTION_REVERTED, la.KERNEL_FAILED, la.PATH_REFUSED)
_SAID = tuple(max(re.split(r"\{[^{}]*\}", t), key=len) for t in _TEMPLATES)


def _switch_said(message: str) -> bool:
    """Whether ``message`` is one of those lines."""
    return any(words in message for words in _SAID)


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _model():
    torch.manual_seed(0)
    config = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "full_attention",
                     "linear_attention"],
        tie_word_embeddings=False)
    return modeling.Qwen3_5ForCausalLM(config)


def _trainer(device="cpu", length=512, model=None):
    t = types.SimpleNamespace(
        model=model if model is not None else _model(), device=torch.device(device),
        config=types.SimpleNamespace(ran_compute=None, compute_reason=None,
                                     max_seq_length=length))
    t.compute = RunCompute(t)
    return t


def _patched(model):
    return [m for m in model.modules() if hasattr(m, "_poros_linear_attn_patch")]


def _gdn(model):
    return [m for m in model.modules() if type(m).__name__ == "Qwen3_5GatedDeltaNet"]


@pytest.fixture
def card(monkeypatch):
    """A CUDA card whose kernel probe passes (or refuses, set ``card.ok = False``); nothing
    launches: the tests never run a forward on it."""
    state = types.SimpleNamespace(ok=True, calls=0)

    def probe(device=None, **kw):
        state.calls += 1
        return {"ok": state.ok, "mode": "kernel" if state.ok else "windowed",
                "why": "probe passed" if state.ok else "probe failed: on purpose"}

    monkeypatch.setattr(la, "probe", probe)
    return state


# -- the rule ------------------------------------------------------------------------------------


def _cfg(length):
    return types.SimpleNamespace(max_seq_length=length)


@pytest.mark.parametrize("length", [128, 512, LIMIT, LIMIT + 1, 2048, 16384])
@pytest.mark.parametrize("cuda", [True, False])
def test_unset_the_rule_takes_the_kernel_on_a_cuda_gpu_at_every_length(length, cuda):
    """1.0.5: unset, the kernel on a CUDA GPU at every length; without one, the reference."""
    for model_type in core.LINEAR_ATTENTION_DENSE:
        choice = core.linear_attention_choice(_cfg(length), model_type=model_type, cuda=cuda)
        if cuda:
            assert (choice.mode, choice.forced) == ("kernel", False)
            assert choice.reason == core.LINEAR_ATTENTION_DEFAULT
        else:
            assert (choice.mode, choice.forced) == ("reference", False)
            assert choice.reason == core.LINEAR_ATTENTION_NO_CUDA


def test_the_future_default_s_evidence_is_kept():
    assert LIMIT == 1024


def test_a_forced_kernel_or_windowed_without_cuda_keeps_the_reference():
    choice = core.linear_attention_choice(_cfg(8192), model_type="qwen3_5", cuda=False,
                                          forced="kernel")
    assert choice.mode == "reference" and choice.reason == core.LINEAR_ATTENTION_NO_CUDA
    choice = core.linear_attention_choice(_cfg(8192), model_type="qwen3_5", cuda=False,
                                          forced="windowed")
    assert (choice.mode, choice.forced) == ("reference", True)
    assert choice.reason == core.LINEAR_ATTENTION_WINDOWED_NO_CUDA


@pytest.mark.parametrize("forced", core.LINEAR_ATTENTION_MODES)
@pytest.mark.parametrize("length,cuda", [(256, True), (8192, True), (8192, False)])
def test_the_variable_forces_a_mode(forced, length, cuda):
    if forced in ("kernel", "windowed") and not cuda:
        return  # test_a_forced_kernel_or_windowed_without_cuda_keeps_the_reference
    choice = core.linear_attention_choice(_cfg(length), model_type="qwen3_5_text", cuda=cuda,
                                          forced=forced)
    assert (choice.mode, choice.forced) == (forced, True)
    assert choice.reason == core.LINEAR_ATTENTION_SET.format(mode=forced)


def test_an_unknown_forced_mode_is_refused():
    with pytest.raises(ValueError, match=ENV):
        core.linear_attention_choice(_cfg(256), model_type="qwen3_5", cuda=True, forced="fast")


@pytest.mark.parametrize("model_type", core.LINEAR_ATTENTION_MOE)
@pytest.mark.parametrize("forced", [None, "kernel", "windowed"])
def test_the_moe_qwen3_5_types_stay_on_the_reference(model_type, forced):
    choice = core.linear_attention_choice(_cfg(8192), model_type=model_type, cuda=True,
                                          forced=forced)
    assert choice.mode == "reference" and choice.reason == core.LINEAR_ATTENTION_MOE_ONLY


@pytest.mark.parametrize("model_type", ["qwen3", "qwen2", "gemma3", None])
def test_a_model_without_gated_deltanet_layers_gets_no_choice(model_type):
    assert core.linear_attention_choice(_cfg(8192), model_type=model_type, cuda=True) is None


# -- what a run installs and records -------------------------------------------------------------


@pytest.mark.parametrize("length", [LIMIT, 2048, 16384])
def test_unset_a_card_takes_the_kernel_at_any_length_and_records_it_quietly(card, length,
                                                                            caplog):
    """The default on a card: probed, installed on every Gated DeltaNet layer and recorded; its
    line goes to the debug log, never to the screen (an asked-for kernel says it there)."""
    t = _trainer("cuda", length=length)
    with caplog.at_level(logging.INFO, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == _gdn(t.model) and card.calls >= 1
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert t.config.ran_compute["linear_attention_reason"] == core.LINEAR_ATTENTION_DEFAULT
    said = [r for r in caplog.records if _switch_said(r.getMessage())]
    assert len(said) == 1 and said[0].levelno == logging.INFO


@pytest.mark.parametrize("length", [LIMIT, 2048, 16384])
def test_without_a_cuda_gpu_unset_keeps_the_reference_quietly(length, caplog):
    """Unset off CUDA: the reference, decided and kept, serialized nowhere, nothing said."""
    t = _trainer("cpu", length=length)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.compute.ran["linear_attention"] == "reference"
    assert t.compute.ran["linear_attention_reason"] == core.LINEAR_ATTENTION_NO_CUDA
    assert t.config.ran_compute is None
    assert not [k for k in t.compute.record() if k.startswith("linear_attention")]
    assert not [r for r in caplog.records if _switch_said(r.getMessage())]


@pytest.mark.parametrize("length", [128, 2048])
def test_asked_for_the_kernel_takes_it_and_says_so_once(monkeypatch, card, caplog, length):
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=length)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert card.calls >= 1
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert _patched(t.model) == _gdn(t.model) and len(_gdn(t.model)) == 3
    line = train_compute.LINEAR_ATTENTION_SWITCHED.format(
        reason=core.LINEAR_ATTENTION_SET.format(mode="kernel"))
    assert [r.getMessage() for r in caplog.records].count(line) == 1
    # it names what chose it and how to keep the reference
    assert _switch_said(line) and "selected by POROS_LINEAR_ATTENTION" in line
    assert "POROS_LINEAR_ATTENTION=reference" in line


def test_asked_for_the_kernel_where_the_probe_refuses_keeps_the_reference(monkeypatch, card,
                                                                          caplog):
    monkeypatch.setenv(ENV, "kernel")
    card.ok = False
    t = _trainer("cuda", length=4096)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert t.config.ran_compute["linear_attention_reason"].startswith(
        core.LINEAR_ATTENTION_PROBE.split("{")[0])
    assert "probe failed: on purpose" in t.config.ran_compute["linear_attention_reason"]
    assert not [r for r in caplog.records if _switch_said(r.getMessage())]


def test_the_cpu_keeps_the_reference_at_any_length():
    t = _trainer("cpu", length=16384)
    t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.compute.ran["linear_attention"] == "reference"
    assert t.config.ran_compute is None


@pytest.mark.parametrize("device", ["cpu", "mps"], ids=["cpu", "mac"])
def test_windowed_without_cuda_keeps_the_reference_and_says_why(monkeypatch, caplog, device):
    """A CPU run, and the CPU stand-in of a Mac run (its device mps), with
    POROS_LINEAR_ATTENTION=windowed: as the kernel there, the reference, recorded (an explicit
    request) and said once; nothing patched."""
    monkeypatch.setenv(ENV, "windowed")
    t = _trainer(device, length=128)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert t.config.ran_compute["linear_attention_reason"] == \
        core.LINEAR_ATTENTION_WINDOWED_NO_CUDA
    assert t.compute.record()["linear_attention"] == "reference"
    said = [r.getMessage() for r in caplog.records if "cannot run here" in r.getMessage()]
    assert len(said) == 1 and core.LINEAR_ATTENTION_WINDOWED_NO_CUDA in said[0]
    t.compute.apply_linear_attention("windowed", "a checkpoint's")  # any route: no CUDA, none
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention_reason"] == \
        core.LINEAR_ATTENTION_WINDOWED_NO_CUDA


@pytest.mark.parametrize("device", ["cpu", "mps"], ids=["cpu", "mac"])
@pytest.mark.parametrize("resume", [False, True], ids=["eval", "resume"])
def test_a_windowed_checkpoint_without_cuda_is_as_a_kernel_one(monkeypatch, device, resume):
    """A windowed run's checkpoint on a CPU or a Mac, the variable unset: a training resume is
    refused (other arithmetic), an eval scores both sides on the reference, recorded."""
    t = _trainer(device, length=256)
    t.compute.install_linear_attention()
    saved = {"ran_compute": {"linear_attention": "windowed",
                             "linear_attention_reason":
                                 core.LINEAR_ATTENTION_SET.format(mode="windowed")}}
    if resume:
        with pytest.raises(PorosConfigError, match="windowed path"):
            t.compute.keep_checkpoint_linear_attention(saved, resume=True)
        assert _patched(t.model) == []
        return
    t.compute.keep_checkpoint_linear_attention(saved)
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert "trained on the windowed path" in t.config.ran_compute["linear_attention_reason"]


def test_the_variable_forces_windowed_even_at_short_rows(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "windowed")
    t = _trainer("cuda", length=128)  # decided as on a card; nothing launches
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == _gdn(t.model)
    assert t.config.ran_compute["linear_attention"] == "windowed"
    assert not [r for r in caplog.records if _switch_said(r.getMessage())]


def test_a_forced_kernel_without_a_card_keeps_the_reference_and_records_why(monkeypatch):
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cpu", length=128)
    t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert t.config.ran_compute["linear_attention_reason"] == core.LINEAR_ATTENTION_NO_CUDA


@pytest.mark.parametrize("value", ["reference", "REFERENCE", " reference "])
def test_the_variable_set_to_reference_installs_nothing(monkeypatch, card, value):
    monkeypatch.setenv(ENV, value)
    t = _trainer("cuda", length=8192)
    t.compute.install_linear_attention()
    assert _patched(t.model) == [] and card.calls == 0
    assert t.config.ran_compute["linear_attention"] == "reference"


def test_an_unknown_value_is_refused(monkeypatch):
    monkeypatch.setenv(ENV, "fast")
    t = _trainer("cpu")
    with pytest.raises(PorosConfigError, match=ENV) as raised:
        t.compute.install_linear_attention()
    assert _patched(t.model) == []
    # the words poros train refuses the value with at its start (linear_attention_forced)
    assert raised.value.info.message == core.LINEAR_ATTENTION_MODE_UNKNOWN.format(
        env=ENV, value="fast")
    assert raised.value.info.remediation == core.LINEAR_ATTENTION_MODE_UNKNOWN_FIX.format(
        env=ENV, modes=", ".join(core.LINEAR_ATTENTION_MODES))


def test_a_moe_qwen3_5_model_records_the_reference_and_why(monkeypatch, card):
    monkeypatch.setenv(ENV, "kernel")
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(model_type="qwen3_5_moe")
    t = _trainer("cuda", length=8192, model=model)
    t.compute.install_linear_attention()
    assert card.calls == 0
    assert t.config.ran_compute == {"linear_attention": "reference",
                                    "linear_attention_reason": core.LINEAR_ATTENTION_MOE_ONLY}


def test_a_model_without_gated_deltanet_layers_records_nothing(card):
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(model_type="qwen3")
    t = _trainer("cuda", length=8192, model=model)
    t.compute.install_linear_attention()
    assert t.config.ran_compute is None and "linear_attention" not in t.compute.record()


# -- a resume and an eval -------------------------------------------------------------------------


def test_a_resume_keeps_its_checkpoints_mode(card, monkeypatch):
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=4096)
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "kernel"
    t.compute.keep_checkpoint_linear_attention(
        {"ran_compute": {"linear_attention": "reference", "linear_attention_reason": "short"}})
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert t.config.ran_compute["linear_attention_reason"] == \
        train_compute.LINEAR_ATTENTION_RESUMED.format(reason="short")
    t.compute.keep_checkpoint_linear_attention({"ran_compute": {"linear_attention": "windowed"}})
    assert t.config.ran_compute["linear_attention"] == "windowed"
    assert _patched(t.model) == _gdn(t.model)
    before = dict(t.config.ran_compute)
    t.compute.keep_checkpoint_linear_attention(None)  # no readable config: as decided
    assert t.config.ran_compute == before


def test_a_reference_run_resumed_with_the_kernel_asked_keeps_the_reference(card, monkeypatch):
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=8192)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention({"ran_compute": {"linear_attention": "reference"}})
    assert _patched(t.model) == [] and t.config.ran_compute["linear_attention"] == "reference"


class _Stop(Exception):
    pass


@pytest.mark.parametrize("kw", [dict(load_optimizer=False, load_rng=False), dict()],
                         ids=["eval", "resume"])
def test_an_eval_and_a_resume_take_the_runs_recorded_mode(tmp_path, kw, monkeypatch):
    from poros.train.checkpointing import _Checkpointing

    ckpt = tmp_path / "checkpoint-3"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps(
        {"ran_compute": {"linear_attention": "kernel"}}))
    kept = []

    def keep(saved, **kw):
        kept.append((saved["ran_compute"]["linear_attention"], kw.get("resume")))
        raise _Stop

    me = types.SimpleNamespace(
        model=object(), block_manager=object(), _metal=False, optimizer=None,
        compute=types.SimpleNamespace(keep_checkpoint_attention=lambda saved: None,
                                      keep_checkpoint_head_loss=lambda saved, resume: None,
                                      keep_checkpoint_run_head=lambda saved, resume: None,
                                      keep_checkpoint_linear_attention=keep),
        _same_run=lambda c: [], _same_update_rule=lambda c: None)
    # the one read of the checkpoint's compute (keep_recorded_compute) feeds the mode's keep
    me.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        me, c, resume=resume)
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        _Checkpointing.load_checkpoint(me, str(ckpt), **kw)
    except Exception:  # _Stop, or past the mode: the rest of the load, which this stub cannot do
        pass
    assert kept == [("kernel", kw == {})]  # a resume (both loads) or an eval


@pytest.mark.parametrize("kw", [dict(load_optimizer=False, load_rng=False), dict()],
                         ids=["eval", "resume"])
def test_a_1_0_0_checkpoint_stays_on_the_reference(tmp_path, kw, card, monkeypatch):
    """A 1.0.0 checkpoint (its config records no linear_attention), resumed or scored with the
    kernel asked for: the reference it trained on."""
    from poros.train.checkpointing import _Checkpointing

    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=8192)
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "kernel"
    ckpt = tmp_path / "checkpoint-4"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps(
        {"max_seq_length": 8192, "ran_compute": {"fused_compute": True}}))
    t.compute.keep_checkpoint_attention = lambda saved: None  # the attention kernel's own test
    me = types.SimpleNamespace(model=t.model, block_manager=object(), _metal=False,
                               compute=t.compute, optimizer=None, _same_run=lambda c: [],
                               _same_update_rule=lambda c: None)
    me.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        me, c, resume=resume)
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    try:
        _Checkpointing.load_checkpoint(me, str(ckpt), **kw)
    except Exception:  # past the mode: the rest of the load, which this stub cannot do
        pass
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert t.config.ran_compute["linear_attention_reason"] == \
        train_compute.LINEAR_ATTENTION_UNRECORDED


# -- bits: nothing set is the base model ----------------------------------------------


def _three_updates(model, length):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)
    seen = []
    for _ in range(3):
        ids = torch.randint(0, 64, (2, length), generator=gen)
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        opt.zero_grad()
        loss.backward()
        seen.append((loss.detach().clone(),
                     {n: p.grad.clone() for n, p in model.named_parameters()}))
        opt.step()
    return seen, {n: p.detach().clone() for n, p in model.named_parameters()}


def test_the_reference_set_trains_bit_for_bit_as_the_base(card, monkeypatch):
    """linear_attention=reference (the way back from the 1.0.5 default) leaves the model as
    transformers has it: bit for bit the base's training."""
    monkeypatch.setenv(ENV, "reference")
    length = 256
    base = _model()
    t = _trainer("cuda", length=length)  # decided as on a card; the rows then run on the CPU
    t.compute.install_linear_attention()
    assert t.compute.ran["linear_attention"] == "reference" and _patched(t.model) == []
    assert card.calls == 0
    (want_steps, want), (got_steps, got) = _three_updates(base, length), \
        _three_updates(t.model, length)
    for (wl, wg), (gl, gg) in zip(want_steps, got_steps):
        assert torch.equal(wl, gl)
        assert wg.keys() == gg.keys() and all(torch.equal(wg[n], gg[n]) for n in wg)
    assert want.keys() == got.keys() and all(torch.equal(want[n], got[n]) for n in want)


def test_the_windowed_mode_trains_bit_for_bit_as_the_base(monkeypatch):
    """The exact mode the variable forces: the same three updates, every tensor."""
    monkeypatch.setenv(ENV, "windowed")
    length = 2 * la.DEFAULT_WINDOW_SIZE  # two windows
    base = _model()
    t = _trainer("cuda", length=length)  # decided as on a card; the rows then run on the CPU
    t.compute.install_linear_attention()
    assert _patched(t.model) == _gdn(t.model)
    (want_steps, want), (got_steps, got) = _three_updates(base, length), \
        _three_updates(t.model, length)
    for (wl, wg), (gl, gg) in zip(want_steps, got_steps):
        assert torch.equal(wl, gl) and all(torch.equal(wg[n], gg[n]) for n in wg)
    assert all(torch.equal(want[n], got[n]) for n in want)


# -- a kernel call the kernel cannot take ----------------------------------------------------------


def _rule_inputs(dk=16):
    gen = torch.Generator().manual_seed(3)
    q, k, v = (torch.randn(1, 130, 2, dk, generator=gen) for _ in range(3))
    g = -torch.rand(1, 130, 2, generator=gen) * 0.1
    beta = torch.rand(1, 130, 2, generator=gen)
    return q, k, v, g, beta


def test_a_call_the_kernel_cannot_take_runs_the_reference_and_is_counted():
    """A direct caller's inputs the kernel never takes: not the windowed rule but the
    transformers reference, bit for bit, counted in this process (an installed model never
    comes here: one verdict per model)."""
    la.reset_kernel_fallbacks()
    args = _rule_inputs()
    got, fin = la.kernel_chunk_gated_delta_rule(*args, output_final_state=True,
                                                use_qk_l2norm_in_kernel=True)
    want, want_fin = modeling.torch_chunk_gated_delta_rule(
        *args, output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert torch.equal(got, want) and torch.equal(fin, want_fin)
    la.kernel_chunk_gated_delta_rule(*args, use_qk_l2norm_in_kernel=True)
    counts = la.kernel_fallbacks()
    assert sum(counts.values()) == 2 and len(counts) == 1
    why = next(iter(counts))
    assert why.startswith("inputs the kernel does not take") and "not a GPU" in why
    la.reset_kernel_fallbacks()
    assert la.kernel_fallbacks() == {}


def _run_rows(model, length=256):
    """One forward of the model without gradients: each Gated DeltaNet layer calls the rule
    once per window (CPU rows: inputs the kernel never takes)."""
    ids = torch.randint(0, 64, (1, length), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)


def test_the_models_first_call_decides_once_and_is_recorded(monkeypatch, card, caplog):
    """A model on the kernel whose first call the kernel cannot take (CPU rows): every call of
    the run takes the reference rule (the windowed path's arithmetic at the module level),
    recorded and said once; nothing is counted call by call."""
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "kernel"
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        _run_rows(t.model)
        _run_rows(t.model)
    assert t.config.ran_compute["linear_attention"] == "windowed"
    # the words before the reason ({why}), which the next line checks
    first_call = train_compute.LINEAR_ATTENTION_FIRST_CALL.format(
        mode="windowed", why="{why}").split("{why}")[0]
    assert t.config.ran_compute["linear_attention_reason"].startswith(first_call)
    assert "not a GPU" in t.config.ran_compute["linear_attention_reason"]
    assert sum(first_call in r.getMessage() for r in caplog.records) == 1
    assert "linear_attention_fallbacks" not in t.config.ran_compute


@pytest.mark.parametrize("path", ["rows", "loop"])
@pytest.mark.parametrize("mode", ["kernel", "windowed", "reference", None],
                         ids=["kernel", "windowed", "reference", "unrecorded"])
def test_eval_scores_the_base_on_the_checkpoints_compute(card, monkeypatch, tmp_path, mode,
                                                         path):
    """poros eval of a run, the variable unset, on both eval paths (the rows' and the engine
    loop's): the base and the trained side are scored on the same arithmetic (the mode the run
    recorded; none recorded: the reference, and no trace), so the change is the adapter's. The
    one read of the checkpoint's compute is keep_recorded_compute's, before the base."""
    import contextlib

    from poros.cli.verbs import evaluate, evaluate_pass, shared
    from poros.train.checkpointing import _Checkpointing

    t = _trainer("cuda", length=4096)
    t.compute.install_linear_attention()
    assert t.compute.ran["linear_attention"] == "kernel"  # the 1.0.5 default on a card
    # the engine's one read of the checkpoint's compute (keep_recorded_compute), as a trainer's
    t.block_manager, t._metal = object(), False
    t.compute.keep_checkpoint_attention = lambda saved: None  # the attention kernel's own test
    t.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        t, c, resume=resume)
    adapter = tmp_path / "checkpoint-9"
    adapter.mkdir()
    ran = {"fused_compute": True}
    if mode is not None:
        ran.update(linear_attention=mode, linear_attention_reason="asked")
    (adapter / "poros_config.json").write_text(json.dumps({"ran_compute": ran}))
    t.config.model_name_or_path = "m"
    t.config.dataset = "d.jsonl"
    seen = []

    class _Scored(Exception):
        pass

    def score(trainer, *rows):
        seen.append(trainer.compute.ran["linear_attention"])
        raise _Scored

    monkeypatch.setattr(evaluate_pass, "settings", lambda r, a: (t.config, "chats"))
    monkeypatch.setattr(evaluate_pass, "on_engine_loop", lambda r: path == "loop")
    monkeypatch.setattr(evaluate_pass, "scratch",
                        contextlib.contextmanager(lambda: (yield str(tmp_path / "s"))))
    monkeypatch.setattr(evaluate, "_ready", lambda cfg, ctx: None)
    monkeypatch.setattr(evaluate_pass, "tokenizer", lambda cfg: None)
    monkeypatch.setattr("poros.ends.turn_end", lambda tok: None)
    monkeypatch.setattr(evaluate_pass, "rows", lambda *a: types.SimpleNamespace(
        data=types.SimpleNamespace(rows=1)))
    monkeypatch.setattr(evaluate_pass, "loop_rows", lambda *a: types.SimpleNamespace(rows=1))
    monkeypatch.setattr(evaluate_pass, "read_loop_rows", lambda *a: None)
    monkeypatch.setattr(evaluate_pass, "engine", lambda cfg, *where: t)
    monkeypatch.setattr(evaluate_pass, "score", score)
    monkeypatch.setattr(evaluate_pass, "score_loop", score)
    monkeypatch.setattr(shared, "refuse_planted", lambda name: None)
    with pytest.raises(_Scored):
        evaluate.score(types.SimpleNamespace(id="r", output_dir=str(tmp_path)), adapter,
                       types.SimpleNamespace())
    assert seen == [mode or "reference"]  # the base, on the run's own mode
    assert _patched(t.model) == (_gdn(t.model) if mode in ("kernel", "windowed") else [])
    if mode is None:  # the default's kernel recorded at setup, then the reference and why
        assert t.config.ran_compute["linear_attention"] == "reference"
        assert t.config.ran_compute["linear_attention_reason"] == \
            train_compute.LINEAR_ATTENTION_UNRECORDED
    else:
        assert t.config.ran_compute["linear_attention"] == mode


def test_an_unreadable_checkpoint_config_reaches_every_kept_compute_alike(tmp_path,
                                                                           monkeypatch):
    """One read of poros_config.json for every recorded compute (keep_recorded_compute): a
    config that cannot be read (torn, or gone between a writer's renames) reaches the attention
    kernel's, the head's, the Gated DeltaNet mode's, the precision's and the frozen GEMMs' keeps
    as the same None,
    never a parsed config for some and None for one."""
    from poros.train.checkpointing import _Checkpointing

    got = {}

    def keeper(name):
        def keep(saved, **kw):
            got.setdefault(name, []).append(saved)
        return keep

    names = ("keep_checkpoint_attention", "keep_checkpoint_head_loss",
             "keep_checkpoint_run_head", "keep_checkpoint_linear_attention",
             "keep_checkpoint_precision", "keep_checkpoint_gemms")
    me = types.SimpleNamespace(compute=types.SimpleNamespace(**{n: keeper(n) for n in names}),
                               block_manager=object(), _metal=False)
    ckpt = tmp_path / "checkpoint-2"
    ckpt.mkdir()
    for text in (None, "{torn", json.dumps({"ran_compute": {"linear_attention": "kernel"}})):
        got.clear()
        if text is not None:
            (ckpt / "poros_config.json").write_text(text)
        _Checkpointing.keep_recorded_compute(me, ckpt, resume=True)
        assert sorted(got) == sorted(names)
        seen = [v for n in names for v in got[n]]
        assert len(seen) == len(names) and all(v is seen[0] or v == seen[0] for v in seen)
        assert (seen[0] is None) == (text in (None, "{torn"))


def test_a_layer_with_dropout_trains_as_the_base_with_the_same_draws(monkeypatch):
    """A LoRA's dropout on a Gated DeltaNet projection: the installed path draws the same masks
    in the same order as the model's own forward, so an update from one seed is the base's bit
    for bit (the module level would redraw them in its backward)."""
    monkeypatch.setenv(ENV, "windowed")
    length = 2 * la.DEFAULT_WINDOW_SIZE

    def with_dropout():
        model = _model()
        for layer in _gdn(model):
            layer.out_proj = torch.nn.Sequential(torch.nn.Dropout(0.3), layer.out_proj)
        return model.train()

    base = with_dropout()
    t = _trainer("cuda", length=length, model=with_dropout())  # as on a card; rows on the CPU
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "windowed"
    assert _patched(t.model) == _gdn(t.model)
    torch.manual_seed(5)
    (want_steps, want) = _three_updates(base, length)
    torch.manual_seed(5)
    (got_steps, got) = _three_updates(t.model, length)
    for (wl, wg), (gl, gg) in zip(want_steps, got_steps):
        assert torch.equal(wl, gl) and all(torch.equal(wg[n], gg[n]) for n in wg)
    assert all(torch.equal(want[n], got[n]) for n in want)


class _Launch(RuntimeError):
    pass


@pytest.fixture
def fake_kernel(monkeypatch):
    """A "kernel" that computes the reference's numbers on any device and fails on the call
    numbers in ``fail`` (1-based) with ``error``; every call is counted."""
    state = types.SimpleNamespace(calls=0, fail=set(), error=_Launch("launch failed"))

    def run(*args, **kw):
        state.calls += 1
        if state.calls in state.fail:
            raise state.error
        kw.pop("window_size", None)
        return la.reference_chunk_gated_delta_rule(*args, **kw)

    monkeypatch.setattr(la, "supports_kernel", lambda *a, **kw: (True, "supported"))
    monkeypatch.setattr(la, "_run_kernel_unchecked", run)
    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": True, "mode": "kernel",
                                                               "why": "probe passed"})
    return state


def test_a_kernel_error_during_a_run_raises_and_nothing_runs_the_reference(fake_kernel):
    from poros.core.errors import PorosStackUnsupportedError

    fake_kernel.fail = {1}
    la.reset_kernel_fallbacks()
    with pytest.raises(PorosStackUnsupportedError,
                       match=re.escape(la.KERNEL_FAILED.split("{")[0])) as raised:
        la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert "launch failed" in str(raised.value)
    assert la.KERNEL_FAILED_REMEDY in str(raised.value)
    assert "linear_attention: reference" in str(raised.value)  # unset takes the kernel on CUDA
    assert la.kernel_fallbacks() == {}


@pytest.mark.parametrize("error", [torch.OutOfMemoryError("CUDA out of memory"),
                                   RuntimeError("triton: out of memory in the launcher")],
                         ids=["torch", "runtime"])
def test_out_of_memory_in_the_kernel_goes_up_as_cudas_own(fake_kernel, error):
    """CUDA's out of memory as it came; a launcher's plain RuntimeError as
    ``torch.OutOfMemoryError`` caused by it (never chained to itself); both marked."""
    fake_kernel.fail, fake_kernel.error = {1}, error
    with pytest.raises(torch.OutOfMemoryError) as raised:
        la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert raised.value.poros_kernel_failed is True
    if isinstance(error, torch.OutOfMemoryError):
        assert raised.value is error and raised.value.__cause__ is None
    else:
        assert raised.value.__cause__ is error and "out of memory" in str(raised.value)


def test_a_card_whose_probe_refuses_raises_at_the_call(fake_kernel, monkeypatch):
    from poros.core.errors import PorosStackUnsupportedError

    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": False, "why": "no"})
    with pytest.raises(PorosStackUnsupportedError, match="the GPU kernel probe did not pass"):
        la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert fake_kernel.calls == 0


@pytest.mark.parametrize("where", ["forward", "backward"])
def test_an_injected_kernel_failure_stops_the_update(fake_kernel, where):
    """In a model on the kernel: a failure in a window's forward leaves no gradient; one in the
    backward's recompute of a window stops the backward; no window ran the reference."""
    from poros.core.errors import PorosStackUnsupportedError

    model = _model()
    assert la.install(model, "kernel", level="module", window_size=128,
                      device="cuda")["mode"] == "kernel"
    ids = torch.randint(0, 64, (1, 256), generator=torch.Generator().manual_seed(2))
    la.reset_kernel_fallbacks()
    if where == "forward":
        fake_kernel.fail = {2}  # the second window's forward
        with pytest.raises(PorosStackUnsupportedError):
            model(input_ids=ids, labels=ids, use_cache=False)
        assert all(p.grad is None for p in model.parameters())
    else:
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        fake_kernel.fail = {fake_kernel.calls + 1}  # the first recompute in the backward
        with pytest.raises(PorosStackUnsupportedError):
            loss.backward()
    assert la.kernel_fallbacks() == {}



def test_each_live_run_has_its_own_models_verdict(card, monkeypatch):
    """Run A and run C on the kernel, run B on the reference, all alive: rows through A decide
    A's verdict alone; C stays on the kernel and B records nothing new."""
    monkeypatch.setenv(ENV, "kernel")
    a = _trainer("cuda", length=256)
    a.compute.install_linear_attention()
    monkeypatch.delenv(ENV)
    b = _trainer("cuda", length=256)
    b.compute.install_linear_attention()
    monkeypatch.setenv(ENV, "kernel")
    c = _trainer("cuda", length=256)
    c.compute.install_linear_attention()
    before_b = b.config.ran_compute  # unset: None, and nothing new after A's rows
    _run_rows(a.model)
    assert a.config.ran_compute["linear_attention"] == "windowed"
    assert c.config.ran_compute["linear_attention"] == "kernel"
    assert b.config.ran_compute == before_b


def test_a_dropped_kernel_run_is_not_kept_alive(card, monkeypatch):
    import gc
    import weakref

    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    gone = weakref.ref(t.compute)
    del t
    gc.collect()
    assert gone() is None


def test_after_a_kernel_verdict_a_call_the_kernel_cannot_take_raises(fake_kernel,
                                                                    monkeypatch):
    """The model's first call took the kernel; a later call it cannot take (here: another
    device) raises, marked, and nothing runs the reference."""
    from poros.core.errors import PorosStackUnsupportedError

    takes = {"ok": True}
    monkeypatch.setattr(la, "supports_kernel", lambda *a, **kw: (
        (True, "supported") if takes["ok"] else (False, "device cpu is not a GPU")))
    rule = la._ModelRule()
    la.reset_kernel_fallbacks()
    rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert rule.path == "kernel" and fake_kernel.calls == 1
    takes["ok"] = False
    with pytest.raises(PorosStackUnsupportedError) as raised:
        rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert raised.value.poros_kernel_failed is True
    assert "later call unsupported after kernel selection" in str(raised.value)
    assert fake_kernel.calls == 1 and la.kernel_fallbacks() == {}


def test_a_model_with_a_layer_the_kernel_never_takes_stays_on_the_reference(card, monkeypatch,
                                                                           caplog):
    """Key heads of 192 (the kernel takes up to 128): one verdict before any row, the reference
    for the whole model, recorded with why and said once; nothing installed."""
    monkeypatch.setenv(ENV, "kernel")
    model = _model()
    for layer in _gdn(model):
        layer.head_k_dim = 192
    t = _trainer("cuda", length=256, model=model)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    why = t.config.ran_compute["linear_attention_reason"]
    layers = train_compute.LINEAR_ATTENTION_LAYERS.split("{")[0]
    assert why.startswith(layers) and "192" in why
    assert sum("192" in r.getMessage() for r in caplog.records) == 1
    switched = train_compute.LINEAR_ATTENTION_SWITCHED.split("{")[0]
    assert not [r for r in caplog.records if switched in r.getMessage()]



@pytest.mark.parametrize("how", ["set", "no_cuda"])
def test_on_the_reference_the_kernel_module_is_not_touched(card, monkeypatch, how):
    """The reference at setup (linear_attention=reference set, or no CUDA GPU): no uninstall,
    no listener change, nothing of the kernel module runs."""
    for name in ("uninstall", "install", "probe", "kernel_chunk_gated_delta_rule"):
        monkeypatch.setattr(la, name, lambda *a, _n=name, **kw: pytest.fail(_n))
    if how == "set":
        monkeypatch.setenv(ENV, "reference")
    t = _trainer("cuda" if how == "set" else "cpu", length=8192)
    t.compute.install_linear_attention()
    assert t.compute.ran["linear_attention"] == "reference" and card.calls == 0


def _said(caplog, line):
    """The messages said in the form of the template ``line`` (its words around each field)."""
    import re

    pattern = ".*".join(re.escape(part) for part in re.split(r"\{\w+\}", line))
    return [r.getMessage() for r in caplog.records if re.fullmatch(pattern, r.getMessage())]


def test_the_kernel_line_follows_what_runs_across_a_resume(card, monkeypatch, caplog):
    """The reference set, a kernel checkpoint resumed: the kernel line is said when the kernel
    goes in. Asked for the kernel, a reference checkpoint resumed: the kernel line at setup is
    followed by the line that takes it back out."""
    switched = train_compute.LINEAR_ATTENTION_SWITCHED
    reverted = train_compute.LINEAR_ATTENTION_REVERTED
    monkeypatch.setenv(ENV, "reference")
    t = _trainer("cuda", length=4096)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
        assert _said(caplog, switched) == []
        t.compute.keep_checkpoint_linear_attention(
            {"ran_compute": {"linear_attention": "kernel", "linear_attention_reason": "asked"}})
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert len(_said(caplog, switched)) == 1 and _said(caplog, reverted) == []
    caplog.clear()
    monkeypatch.setenv(ENV, "kernel")
    u = _trainer("cuda", length=4096)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        u.compute.install_linear_attention()
        assert len(_said(caplog, switched)) == 1
        u.compute.keep_checkpoint_linear_attention({"ran_compute": {}})  # a 1.0.0 checkpoint
    assert u.config.ran_compute["linear_attention"] == "reference"
    assert len(_said(caplog, reverted)) == 1 and "reference" in _said(caplog, reverted)[0]


def test_a_resume_in_the_same_mode_records_the_checkpoints_provenance(card):
    t = _trainer("cuda", length=4096)
    t.compute.install_linear_attention()
    assert t.compute.ran["linear_attention_reason"] == core.LINEAR_ATTENTION_DEFAULT
    t.compute.keep_checkpoint_linear_attention(
        {"ran_compute": {"linear_attention": "kernel", "linear_attention_reason": "default"}})
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert t.config.ran_compute["linear_attention_reason"] == \
        train_compute.LINEAR_ATTENTION_RESUMED.format(reason="default")
    # a checkpoint without the keys is the reference (as a 1.0.0 one): the resume takes it
    t.compute.keep_checkpoint_linear_attention({"ran_compute": {"fused_compute": True}})
    assert t.compute.ran["linear_attention"] == "reference" and _patched(t.model) == []


def test_a_moe_qwen3_5_resume_keeps_its_reason_and_the_reference(card):
    model = torch.nn.Linear(2, 2)
    model.config = types.SimpleNamespace(model_type="qwen3_5_moe")
    t = _trainer("cuda", length=4096, model=model)
    t.compute.install_linear_attention()
    for saved in ({"ran_compute": {}}, {"ran_compute": {"linear_attention": "kernel"}}):
        t.compute.keep_checkpoint_linear_attention(saved)
        assert t.compute.ran["linear_attention"] == "reference"
        assert t.compute.ran["linear_attention_reason"] == core.LINEAR_ATTENTION_MOE_ONLY
        assert t.config.ran_compute is None  # unset: no trace
    assert card.calls == 0


@pytest.mark.parametrize("entry", ["kernel_chunk_gated_delta_rule",
                                   "windowed_chunk_gated_delta_rule"])
def test_packed_rows_are_refused_at_the_direct_entries(entry):
    """cu_seqlens=[0, 64, 128]: the rule would run one 128-token recurrence, the second
    sequence starting from the first one's state; refused."""
    q, k, v, g, beta = (x[:, :128] for x in _rule_inputs())
    with pytest.raises(ValueError, match="packed rows"):
        getattr(la, entry)(q, k, v, g, beta, use_qk_l2norm_in_kernel=True,
                           cu_seqlens=torch.tensor([0, 64, 128]))


@pytest.mark.parametrize("call", ["packed", "mask_4d"])
def test_a_windowed_installation_refuses_what_it_cannot_take_marked(monkeypatch, call):
    """POROS_LINEAR_ATTENTION=windowed: an uncached packed call, or a mask that is not [B, T],
    is refused with the marked error, as on the kernel, never handed to the model's own forward
    (where the plain layer fails unmarked) or to the windowed path."""
    from poros.core.errors import PorosStackUnsupportedError

    monkeypatch.setenv(ENV, "windowed")
    t = _trainer("cuda", length=128)  # decided as on a card; the call runs on the CPU
    t.compute.install_linear_attention()
    monkeypatch.setattr(la, "windowed_gated_delta_net_forward",
                        lambda *a, **kw: pytest.fail("the call took the windowed path"))
    layer = _gdn(t.model)[0]
    h = torch.randn(1, 128, 32, generator=torch.Generator().manual_seed(1))
    kw = ({"cu_seq_lens_q": torch.tensor([0, 64, 128])} if call == "packed"
          else {"attention_mask": torch.ones(1, 1, 128, 128)})
    with pytest.raises(PorosStackUnsupportedError) as raised:
        layer(h, **kw)
    assert raised.value.poros_kernel_failed is True


def test_a_reopen_refuses_a_packed_call_as_the_uninterrupted_model_does(card):
    """A kernel installation whose first call took the reference rule (recorded windowed), and
    the same run reopened (windowed installed from its record): an uncached packed call is the
    same marked refusal on both, so the update is discarded either way."""
    import os

    from poros.core.errors import PorosStackUnsupportedError

    os.environ[ENV] = "kernel"
    try:
        a = _trainer("cuda", length=256)
        a.compute.install_linear_attention()
    finally:
        del os.environ[ENV]
    _run_rows(a.model)  # CPU rows: the reference rule for good
    assert a.config.ran_compute["linear_attention"] == "windowed"
    b = _trainer("cuda", length=256)
    b.compute.install_linear_attention()
    b.compute.keep_checkpoint_linear_attention({"ran_compute": dict(a.config.ran_compute)},
                                               resume=True)
    assert b.config.ran_compute["linear_attention"] == "windowed"
    h = torch.randn(1, 128, 32, generator=torch.Generator().manual_seed(1))
    said = []
    for model in (a.model, b.model):
        with pytest.raises(PorosStackUnsupportedError) as raised:
            _gdn(model)[0](h, cu_seq_lens_q=torch.tensor([0, 64, 128]))
        assert raised.value.poros_kernel_failed is True
        said.append(str(raised.value))
    assert said[0] == said[1]


@pytest.mark.parametrize("where", ["refusing_card", "cpu"])
def test_a_training_resume_of_a_kernel_run_where_the_kernel_cannot_run_is_refused(card, where):
    card.ok = where != "refusing_card"
    t = _trainer("cuda" if where == "refusing_card" else "cpu", length=4096)
    t.compute.install_linear_attention()
    before = t.config.ran_compute  # unset: None
    with pytest.raises(PorosConfigError,
                       match=re.escape(train_compute.LINEAR_ATTENTION_RESUME_REFUSED.split("{")[0])
                       ) as raised:
        t.compute.keep_checkpoint_linear_attention(
            {"ran_compute": {"linear_attention": "kernel"}}, resume=True)
    assert "--from" in str(raised.value)
    assert t.config.ran_compute == before and _patched(t.model) == []


def test_a_training_resume_of_a_kernel_run_on_a_passing_card_keeps_the_kernel(card):
    t = _trainer("cuda", length=4096)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention(
        {"ran_compute": {"linear_attention": "kernel"}}, resume=True)
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert _patched(t.model) == _gdn(t.model)


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe"])
def test_a_kernel_asked_for_and_not_run_is_said_once(monkeypatch, caplog, model_type, card):
    """A fresh CPU run (or a MoE Qwen3.5) with POROS_LINEAR_ATTENTION=kernel: the reference,
    and one warning saying why; unset, nothing is said."""
    monkeypatch.setenv(ENV, "kernel")
    model = None
    if model_type == "qwen3_5_moe":
        model = torch.nn.Linear(2, 2)
        model.config = types.SimpleNamespace(model_type=model_type)
    t = _trainer("cpu", length=128, model=model)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "reference"
    said = [r.getMessage() for r in caplog.records if "cannot run here" in r.getMessage()]
    assert len(said) == 1 and t.config.ran_compute["linear_attention_reason"] in said[0]
    caplog.clear()
    monkeypatch.delenv(ENV)
    u = _trainer("cpu", length=128, model=model)
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        u.compute.install_linear_attention()
    assert not [r for r in caplog.records if "cannot run here" in r.getMessage()]


@pytest.mark.parametrize("kind", ["start", "resume", "eval"])
def test_a_start_restores_no_compute_and_a_resume_or_eval_does(card, monkeypatch, tmp_path,
                                                               kind):
    """The same kernel checkpoint on a passing card, the reference set: a new run started from
    it (weights only) installs nothing, not even in passing; a resume and an eval take its
    kernel."""
    from poros.train.checkpointing import _Checkpointing

    monkeypatch.setenv(ENV, "reference")
    t = _trainer("cuda", length=4096)
    t.compute.install_linear_attention()
    ckpt = tmp_path / "checkpoint-5"
    ckpt.mkdir()
    (ckpt / "poros_config.json").write_text(json.dumps(
        {"ran_compute": {"linear_attention": "kernel", "linear_attention_reason": "asked"}}))
    t.config.init_adapter = str(ckpt)
    t.config.lora_alpha = 32
    monkeypatch.setattr("poros.preflight.resume.require_start",
                        lambda cfg: (str(ckpt), None, {}))
    monkeypatch.setattr("poros.core.checkpoints.is_complete", lambda c: True)
    t.compute.keep_checkpoint_attention = lambda saved: None
    installs = []
    real_install = la.install
    monkeypatch.setattr(la, "install", lambda *a, **kw: installs.append(a) or real_install(*a,
                                                                                           **kw))

    class _Me(types.SimpleNamespace):
        def load_checkpoint(self, *a, **kw):
            try:
                _Checkpointing.load_checkpoint(self, *a, **kw)
            except Exception:  # past the compute: the rest of the load, which this stub cannot do
                pass

    me = _Me(config=t.config, compute=t.compute, model=t.model, block_manager=object(),
             _metal=False, optimizer=None, _same_run=lambda c: [],
             _same_update_rule=lambda c: None)
    me.keep_recorded_compute = lambda c, resume: _Checkpointing.keep_recorded_compute(
        me, c, resume=resume)
    if kind == "start":
        _Checkpointing.start_from_adapter(me)
        assert installs == [] and _patched(t.model) == []
        assert t.compute.ran["linear_attention_reason"] == \
            core.LINEAR_ATTENTION_SET.format(mode="reference")
    else:
        me.load_checkpoint(str(ckpt), **({} if kind == "resume" else
                                         dict(load_optimizer=False, load_rng=False)))
        assert len(installs) == 1 and _patched(t.model) == _gdn(t.model)
        assert t.config.ran_compute["linear_attention"] == "kernel"


def test_the_kernels_own_failures_and_its_out_of_memory_are_marked(fake_kernel, monkeypatch):
    """Every error the kernel lets go up is marked ``poros_kernel_failed`` (a run drops its
    pending update on it): its own failure, a probe refusal at the call, and out of memory as
    it came, typed or a launcher's RuntimeError."""
    from poros.core.errors import PorosStackUnsupportedError

    fake_kernel.fail = {1}
    with pytest.raises(PorosStackUnsupportedError) as raised:
        la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert raised.value.poros_kernel_failed is True
    for error in (torch.OutOfMemoryError("CUDA out of memory"),
                  RuntimeError("launcher: out of memory")):
        fake_kernel.calls, fake_kernel.fail, fake_kernel.error = 0, {1}, error
        with pytest.raises(torch.OutOfMemoryError) as raised:
            la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
        assert raised.value.poros_kernel_failed is True
        assert raised.value is error or raised.value.__cause__ is error
    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": False, "why": "no"})
    with pytest.raises(PorosStackUnsupportedError) as raised:
        la.kernel_chunk_gated_delta_rule(*_rule_inputs(), use_qk_l2norm_in_kernel=True)
    assert raised.value.poros_kernel_failed is True


def test_a_backward_launch_failure_is_translated_and_marked(monkeypatch):
    """The backward's launches run when autograd calls the Function's backward, after the
    forward's handler returned: a failure there goes up as the kernel's own, marked; out of
    memory as it came, marked."""
    from poros.core.errors import PorosStackUnsupportedError

    fn = la._KernelWindowedGatedDeltaRuleFn
    for error, kind in ((RuntimeError("backward launch failed"), PorosStackUnsupportedError),
                        (RuntimeError("CUDA error: out of memory"), torch.OutOfMemoryError)):
        def fail(ctx, grad_out, grad_final_state, _e=error):
            raise _e

        monkeypatch.setattr(fn, "_backward", staticmethod(fail))
        with pytest.raises(kind) as raised:
            fn.backward(None, torch.zeros(1), None)
        assert raised.value.poros_kernel_failed is True
        if kind is PorosStackUnsupportedError:
            assert "backward launch failed" in str(raised.value)
            assert la.KERNEL_FAILED_REMEDY in str(raised.value)
        else:
            assert raised.value.__cause__ is error


def test_an_eval_of_a_kernel_checkpoint_without_cuda_says_it_once_and_keeps_the_provenance(
        card, caplog):
    """The base pass and the adapter's load both take the checkpoint's compute: one warning,
    and the record keeps that the run trained on the kernel."""
    t = _trainer("cpu", length=4096)
    t.compute.install_linear_attention()
    saved = {"ran_compute": {"linear_attention": "kernel",
                             "linear_attention_reason":
                                 core.LINEAR_ATTENTION_SET.format(mode="kernel")}}
    with caplog.at_level(logging.WARNING, logger="poros.train.compute"):
        t.compute.keep_checkpoint_linear_attention(saved)  # before the base
        t.compute.keep_checkpoint_linear_attention(saved)  # the adapter's load
    said = [r.getMessage() for r in caplog.records if "cannot run here" in r.getMessage()]
    assert len(said) == 1
    why = t.config.ran_compute["linear_attention_reason"]
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert "trained on the kernel" in why and core.LINEAR_ATTENTION_SET.format(mode="kernel") in why


@pytest.mark.parametrize("where", ["refusing_card", "cpu"])
def test_an_eval_of_a_kernel_checkpoint_under_windowed_where_the_kernel_is_refused(
        card, monkeypatch, where):
    """POROS_LINEAR_ATTENTION=windowed patched the model at setup; the kernel checkpoint's eval
    where the kernel is refused takes both passes onto the reference: nothing patched, and the
    record says what ran."""
    monkeypatch.setenv(ENV, "windowed")
    card.ok = where != "refusing_card"
    t = _trainer("cuda", length=256)  # windowed installs on a card only
    t.compute.install_linear_attention()
    assert _patched(t.model) == _gdn(t.model)
    t.device = torch.device("cuda" if where == "refusing_card" else "cpu")  # the eval's device
    t.compute.keep_checkpoint_linear_attention({"ran_compute": {"linear_attention": "kernel"}})
    assert _patched(t.model) == []
    assert t.config.ran_compute["linear_attention"] == "reference"
    assert "trained on the kernel" in t.config.ran_compute["linear_attention_reason"]


def test_a_packed_call_after_a_kernel_verdict_raises_the_marked_refusal(fake_kernel):
    """A model whose verdict is the kernel: a packed row to the same installed layer is not
    handed to the model's own forward; it raises the kernel's own refusal, marked."""
    from poros.core.errors import PorosStackUnsupportedError

    model = _model()
    assert la.install(model, "kernel", level="module", window_size=128,
                      device="cuda")["mode"] == "kernel"
    layer = _gdn(model)[0]
    h = torch.randn(1, 128, 32, generator=torch.Generator().manual_seed(1))
    layer(h)  # an ordinary call: the verdict is the kernel
    calls = fake_kernel.calls
    with pytest.raises(PorosStackUnsupportedError) as raised:
        layer(h, cu_seq_lens_q=torch.tensor([0, 64, 128]))
    assert raised.value.poros_kernel_failed is True and "packed" in str(raised.value)
    assert fake_kernel.calls == calls


@pytest.mark.parametrize("asked", [False, True], ids=["unset", "kernel_asked"])
def test_a_training_resume_of_a_kernel_run_binds_its_kernel_verdict(card, monkeypatch, asked):
    """A kernel checkpoint resumed on a card whose probe passes: the verdict is the kernel from
    the restore, so a first call the kernel cannot take (a CPU call) raises the marked refusal
    instead of choosing the reference for the rest of the run."""
    from poros.core.errors import PorosStackUnsupportedError

    if asked:
        monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention(
        {"ran_compute": {"linear_attention": "kernel", "linear_attention_decided": True}},
        resume=True)
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert t.config.ran_compute["linear_attention_decided"] is True
    with pytest.raises(PorosStackUnsupportedError) as raised:
        _run_rows(t.model)  # CPU rows: a call the kernel cannot take
    assert raised.value.poros_kernel_failed is True
    assert t.config.ran_compute["linear_attention"] == "kernel"


@pytest.mark.parametrize("saved", [{"linear_attention_decided": False}, {}],
                         ids=["saved_before_its_first_call", "field_missing"])
def test_a_resume_of_an_undecided_kernel_run_is_restored_undecided(card, saved):
    """run.save() before any forward: the checkpoint says the verdict was not made; the resume
    leaves it to the first call, as the uninterrupted run would have (a CPU first call takes
    the reference rule, recorded). A checkpoint that does not say counts as undecided."""
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention(
        {"ran_compute": {"linear_attention": "kernel", **saved}}, resume=True)
    assert t.model._poros_linear_attn_rule.path is None
    assert t.config.ran_compute["linear_attention_decided"] is False
    _run_rows(t.model)  # decided here, as without the restart
    assert t.config.ran_compute["linear_attention"] == "windowed"


def test_the_record_says_when_the_kernel_verdict_is_made(card, monkeypatch, fake_kernel):
    """Installed on the kernel: undecided until the first call; decided after it. A save in
    between records which, for the resume to restore."""
    monkeypatch.setenv(ENV, "kernel")
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention_decided"] is False
    layer = _gdn(t.model)[0]
    layer(torch.randn(1, 128, 32))
    assert t.config.ran_compute["linear_attention_decided"] is True
    assert t.config.ran_compute["linear_attention"] == "kernel"


def test_an_eval_of_a_kernel_run_leaves_the_verdict_to_its_first_call(card):
    t = _trainer("cuda", length=256)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention({"ran_compute": {"linear_attention": "kernel"}})
    assert t.model._poros_linear_attn_rule.path is None


@pytest.mark.parametrize("call", ["packed", "mask_4d"])
@pytest.mark.parametrize("decided", [True, False], ids=["after_verdict", "first_call"])
def test_an_uncached_call_the_kernel_cannot_take_is_refused_decided_or_not(fake_kernel, call,
                                                                           decided):
    """A model installed on the kernel: a packed call or a four-dimensional mask, uncached, is
    refused (marked) whether the verdict is the kernel or not yet made, so a model never runs
    two kinds of arithmetic; nothing reaches the model's own forward or the kernel."""
    from poros.core.errors import PorosStackUnsupportedError

    model = _model()
    la.install(model, "kernel", level="module", window_size=128, device="cuda")
    layer = _gdn(model)[0]
    h = torch.randn(1, 128, 32, generator=torch.Generator().manual_seed(1))
    if decided:
        layer(h)
    calls = fake_kernel.calls
    kw = ({"cu_seq_lens_q": torch.tensor([0, 64, 128])} if call == "packed"
          else {"attention_mask": torch.ones(1, 1, 128, 128)})
    with pytest.raises(PorosStackUnsupportedError) as raised:
        layer(h, **kw)
    assert raised.value.poros_kernel_failed is True
    assert fake_kernel.calls == calls
    assert model._poros_linear_attn_rule.path == ("kernel" if decided else None)


@pytest.mark.parametrize("mode", ["kernel", "windowed"])
def test_cached_decode_on_an_installed_model_goes_to_the_models_own_forward(fake_kernel,
                                                                           monkeypatch, mode):
    """A cached call (eval's generation) reaches the layer's own forward, exactly: a spy put in
    its place before the install returns its sentinel through the installed layer."""
    model = _model()
    layer = _gdn(model)[0]
    sentinel, seen = object(), []

    def own_forward(*a, **kw):
        seen.append(kw.get("cache_params"))
        return sentinel

    layer.forward = own_forward  # the forward install saves as the layer's own
    la.install(model, mode, level="module", window_size=128, device="cuda")
    monkeypatch.setattr(la, "windowed_gated_delta_net_forward",
                        lambda *a, **kw: pytest.fail("the cached call took the windowed path"))
    cache = object()
    assert layer(torch.randn(1, 1, 32), cache_params=cache) is sentinel
    assert seen == [cache]


def test_a_fused_run_takes_the_windowed_path_at_the_rule_level(monkeypatch):
    """Under the fused compute a Gated DeltaNet layer's out_proj adds the layer's residual
    (poros.core.fused): the module level would run out_proj inside its own autograd Function,
    which never differentiates that residual (and, past one window, adds it to the first window
    only). The rule level calls out_proj as the layer does."""
    monkeypatch.setenv(ENV, "windowed")
    t = _trainer("cuda", length=512)
    t.compute.note(fused_compute=True)
    t.compute.install_linear_attention()
    assert t.config.ran_compute["linear_attention"] == "windowed"
    called = []
    monkeypatch.setattr(la, "windowed_gated_delta_net_forward",
                        lambda *a, **kw: called.append(1))
    _run_rows(t.model, length=512)
    assert not called
