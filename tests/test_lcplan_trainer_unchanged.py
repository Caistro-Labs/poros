"""The trainer's decisions the long-row plan routed through shared rules decide what they decided
before: each reference (tests/data/lcplan_reference_rules.py: b7df188e1's where the release has
the function, else 1e9a3a969's), executed in its own module's namespace, beside the current one,
over the same inputs (nested configs with a cap outside, inside, both or neither; caps None, 0.0
and 30; PEFT importable or not; the fused compute's inputs)."""

from __future__ import annotations

import itertools
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")  # the trainer's decisions: the torch-free lane skips them
nn = torch.nn

from poros.core.config import PorosConfig  # noqa: E402

REF = runpy.run_path(str(Path(__file__).parent / "data" / "lcplan_reference_rules.py"))["REFERENCE"]


def _old(name):
    """The reference function, in its module's (current) namespace."""
    import importlib

    _sha, module, source = REF[name]
    glb = dict(vars(importlib.import_module(module)))
    if name == "install_dense":  # b7df188e1's module imported this helper (it stays, unchanged)
        from poros.preflight.compute import _adapter_reason

        glb["_adapter_reason"] = _adapter_reason
    exec(compile(source, f"<{name}@{_sha}>", "exec"), glb)  # noqa: S102 -- test fixture
    return glb[name.split("@")[0]]


def _config(outer, inner, nested):
    """A transformers-like config: its final and attention soft caps on the wrapper (``outer``)
    and on a separate text config (``inner``; ``nested`` false: no separate text config)."""
    text = SimpleNamespace(final_logit_softcapping=inner, attn_logit_softcapping=inner)
    cfg = SimpleNamespace(final_logit_softcapping=outer, attn_logit_softcapping=outer)
    cfg.get_text_config = (lambda: text) if nested else (lambda: cfg)
    return cfg


CAPS = (None, 0.0, 30.0)
CONFIGS = [(o, i, n) for o, i, n in itertools.product(CAPS, CAPS, (True, False))
           if n or i is None]


@pytest.mark.parametrize("outer, inner, nested", CONFIGS)
@pytest.mark.parametrize("backbone", [True, False])
def test_the_final_logit_cap_is_read_as_before(outer, inner, nested, backbone):
    """_final_logit_softcapping: an outer-only cap on a wrapper with its own text config is no
    cap (b7df188e1's rule), and the plan reads config.json the same way."""
    from poros.core.compute import json_logit_softcap
    from poros.train.head import _Head

    cfg = _config(outer, inner, nested)
    t = SimpleNamespace(model=SimpleNamespace(config=cfg),
                        _get_decoder_backbone=lambda: (SimpleNamespace(config=cfg)
                                                       if backbone else None))
    want = _old("_final_logit_softcapping")(t)
    assert _Head._final_logit_softcapping(t) == want
    as_json = ({"final_logit_softcapping": outer,
                "text_config": {"final_logit_softcapping": inner}} if nested
               else {"final_logit_softcapping": outer})
    assert json_logit_softcap(as_json) == want


@pytest.mark.parametrize("outer, inner, nested", CONFIGS)
def test_the_attention_cap_and_the_loss_cap_are_read_as_before(outer, inner, nested):
    """install_attention's attention cap (its text config's) and softcap_loss_cap (its text
    config's, then the wrapper's) are what they were."""
    from poros.core.compute import attention_softcap
    from poros.train import compute as run_compute

    cfg = _config(outer, inner, nested)
    assert attention_softcap(cfg) == getattr(cfg.get_text_config(), "attn_logit_softcapping",
                                             None)
    model = SimpleNamespace(config=cfg)
    assert run_compute.softcap_loss_cap(model) == _old("softcap_loss_cap")(model)


@pytest.mark.parametrize("fused, labels, cap, loss, bias, fp32, moe", itertools.product(
    (True, False), (True, False), (None, 0.0, 30.0), (False, True), (False, True),
    (True, False), (False, True)))
def test_the_classic_head_is_decided_as_before(fused, labels, cap, loss, bias, fp32, moe):
    """DeviceHead.fused_dense_applies over the fused compute, labels, the cap, the chunked loss,
    a bias, the table's dtype and a MoE store: as 1e9a3a969 decided (the work branch, which
    added the chunked soft-capped loss), and as b7df188e1 decided wherever that loss is off."""
    from poros.train.head import DeviceHead

    lin = nn.Linear(8, 16, bias=bias, device="meta")
    lin.weight.requires_grad_(False)
    t = SimpleNamespace(
        compute=SimpleNamespace(fused_ran=fused), _metal=False,
        model=SimpleNamespace(**({"_poros_moe_store": object()} if moe else {})),
        _final_logit_softcapping=lambda: cap, _logit_scale=lambda: None, _get_lm_head=lambda: lin,
        _table_dtype=lambda w: torch.float32 if fp32 else torch.bfloat16)
    head = DeviceHead(t)
    head.softcap_loss = 30.0 if loss else None
    hidden = SimpleNamespace(device=SimpleNamespace(type="cuda"))
    lab = object() if labels else None
    now = head.fused_dense_applies(hidden, lab)
    assert now == _old("fused_dense_applies@1e9a3a969")(head, hidden, lab)
    if not loss:
        assert now == _old("fused_dense_applies")(head, hidden, lab)


def _peft(monkeypatch, how):
    """PEFT importable (``present``), or its import raising ImportError (``broken``)."""
    if how == "broken":
        monkeypatch.setitem(sys.modules, "peft", None)  # import peft raises ImportError


def _outcome(fn, *a):
    try:
        return ("value", fn(*a))
    except Exception as exc:  # noqa: BLE001 -- the refusal is part of the decision
        return ("raises", type(exc).__name__, str(exc))


@pytest.mark.parametrize("how", ["present", "broken"])
@pytest.mark.parametrize("backend", ["auto", "peft", "native"])
def test_the_adapters_are_chosen_as_before(monkeypatch, how, backend):
    """_resolve_adapter_backend, PEFT importable or its import raising: as b7df188e1 chose,
    and the plan's adapter_backend_choice says the same (or PEFT_MISSING where the load
    refuses)."""
    from poros.core.compute import PEFT_MISSING, adapter_backend_choice
    from poros.train import model as train_model

    _peft(monkeypatch, how)
    old = _outcome(_old("_resolve_adapter_backend"), backend)
    assert _outcome(train_model._resolve_adapter_backend, backend) == old
    plan = adapter_backend_choice(backend)
    assert plan == (old[1] if old[0] == "value" else PEFT_MISSING)


def _run_compute(cfg, *, cuda, model, adapters, cap=None, looped=False):
    from poros.train import compute as run_compute

    t = SimpleNamespace(
        config=cfg, device=torch.device("cuda" if cuda else "cpu"), _metal=False,
        model=(SimpleNamespace(poros_visits=looped) if model else None),
        _adapter_backend=adapters, _final_logit_softcapping=lambda: cap,
        _get_lm_head=lambda: None, head=SimpleNamespace(softcap_loss=None))
    return run_compute.RunCompute(t), t


@pytest.mark.parametrize("fused_set, triton, available, installs, cuda, model, adapters",
                         itertools.product((None, True, False), (True, False), (True, False),
                                           (True, False), (True, False), (True, False),
                                           ("peft", "native", None)))
def test_install_dense_decides_as_before(monkeypatch, fused_set, triton, available, installs,
                                         cuda, model, adapters):
    """install_dense over the setting, Triton, the kernels' availability and installation,
    CUDA, a loaded model and the loader's adapters (a model with no adapters recorded too):
    what it records, its reasons and its refusals are b7df188e1's."""
    from poros.core import compute, fused

    monkeypatch.setattr(compute, "triton_installed", lambda: triton)
    monkeypatch.setattr(fused, "available", lambda device: None if available else "no kernels")
    monkeypatch.setattr(fused, "install", lambda m: {"layers": int(installs), "swiglu_mlps": 0,
                                                    "linears": 0})
    monkeypatch.setattr(fused, "refusals", lambda m: ["none taken"])
    seen = []
    for fn in (_old("install_dense"), None):
        cfg = PorosConfig(model_name_or_path="x", dataset="x.jsonl", fused_compute=fused_set)
        rc, _t = _run_compute(cfg, cuda=cuda, model=model, adapters=adapters)
        result = _outcome(fn or type(rc).install_dense, rc)
        seen.append((result, dict(rc.ran), list(rc.reasons)))
    assert seen[0] == seen[1]


@pytest.mark.parametrize("cap, looped, want, refused, model", itertools.product(
    (None, 0.0, 30.0), (False, True), (False, True), (False, True), (True, False)))
def test_install_head_loss_decides_as_before(monkeypatch, cap, looped, want, refused, model):
    """install_head_loss over the cap (0.0 a cap), a looped decoder, chunked_softcap_loss and
    the loss's own refusal: as 1e9a3a969 (the work branch) decided."""
    from poros.train import compute as run_compute

    monkeypatch.setattr(run_compute, "softcap_loss_refusal",
                        lambda *a, **k: "refused" if refused else None)
    monkeypatch.setattr(run_compute, "_fp32_head", lambda t: True)
    seen = []
    for fn in (_old("install_head_loss"), None):
        cfg = PorosConfig(model_name_or_path="x", dataset="x.jsonl",
                          **({"chunked_softcap_loss": True} if want else {}))
        rc, t = _run_compute(cfg, cuda=True, model=model, adapters="peft", cap=cap,
                             looped=looped)
        result = _outcome(fn or type(rc).install_head_loss, rc)
        seen.append((result, dict(rc.ran), t.head.softcap_loss))
    assert seen[0] == seen[1]


@pytest.mark.parametrize("recorded, own, deterministic", itertools.product(
    (None, "math", "efficient", "torch", "other"), ("math", "efficient", "torch"),
    (True, False)))
def test_a_resumes_attention_is_kept_as_before(monkeypatch, recorded, own, deterministic):
    """keep_checkpoint_attention over the recorded kernel, this run's own and determinism:
    the kernel it applies, and its reason, are 1e9a3a969's."""
    seen = []
    for fn in (_old("keep_checkpoint_attention"), None):
        cfg = PorosConfig(model_name_or_path="x", dataset="x.jsonl",
                          deterministic=deterministic)
        rc, _t = _run_compute(cfg, cuda=True, model=True, adapters="peft")
        rc.ran["attention"] = own
        applied = []
        monkeypatch.setattr(type(rc), "apply_attention",
                            lambda self, k, r, applied=applied: applied.append((k, r)))
        saved = {"ran_compute": {"attention": recorded}} if recorded else {}
        result = _outcome(fn or type(rc).keep_checkpoint_attention, rc, saved)
        seen.append((result, applied, rc.attention_pinned))
    assert seen[0] == seen[1]


class _Dict(dict):
    """A dict subclass with attributes of its own, beside its keys."""


class _Anything:
    """An object answering every attribute (``__getattr__``), as some configs do."""

    def __init__(self, value):
        self._value = value

    def __getattr__(self, name):
        return self._value


def _odd_configs():
    """Loaded configs of other kinds: a dict (keys are not attributes), a dict subclass whose
    attribute and key differ, an object answering every attribute, an attribute set to None."""
    plain = {"final_logit_softcapping": 30.0, "attn_logit_softcapping": 30.0}
    sub = _Dict(final_logit_softcapping=30.0)
    sub.final_logit_softcapping = None
    with_attr = _Dict()
    with_attr.final_logit_softcapping = 7.0
    nones = SimpleNamespace(final_logit_softcapping=None, attn_logit_softcapping=None,
                            get_text_config=None)
    return {"dict": plain, "dict-subclass": sub, "dict-subclass-attr": with_attr,
            "anything-30": _Anything(30.0), "anything-none": _Anything(None),
            "none-values": nones, "missing": None}


@pytest.mark.parametrize("backbone", sorted(_odd_configs()))
@pytest.mark.parametrize("outer", [None, 0.0, 30.0])
def test_a_backbone_config_of_another_kind_is_read_as_before(backbone, outer):
    """A custom decoder backbone whose config is a dict ({"final_logit_softcapping": 30}), a
    dict subclass, an object answering every attribute or None, under an outer transformers
    config with no cap or one: b7df188e1's getattr lookup, exactly (a dict's key is no cap)."""
    from poros.train.head import _Head

    inner = _odd_configs()[backbone]
    wrapper = _config(outer, None, False)
    t = SimpleNamespace(model=SimpleNamespace(config=wrapper),
                        _get_decoder_backbone=lambda: SimpleNamespace(config=inner))
    assert _Head._final_logit_softcapping(t) == _old("_final_logit_softcapping")(t)


@pytest.mark.parametrize("kind", sorted(_odd_configs()))
def test_the_attention_and_loss_caps_of_other_config_kinds_are_read_as_before(kind):
    """The same kinds as the model's config: install_attention's text-config attribute and
    softcap_loss_cap are what they were."""
    from poros.core.compute import attention_softcap
    from poros.train import compute as run_compute

    cfg = _odd_configs()[kind]
    if cfg is None:
        return
    get_text = getattr(cfg, "get_text_config", None)
    old = getattr(get_text() if callable(get_text) else cfg, "attn_logit_softcapping", None)
    assert attention_softcap(cfg) == old
    model = SimpleNamespace(config=cfg)
    assert run_compute.softcap_loss_cap(model) == _old("softcap_loss_cap")(model)


class _RaisingPeft:
    """A meta-path finder whose ``peft`` raises ``error`` when imported (a broken install that
    is not an ImportError)."""

    def __init__(self, error):
        self.error = error

    def find_spec(self, name, path=None, target=None):
        import importlib.machinery

        if name != "peft":
            return None
        return importlib.machinery.ModuleSpec("peft", self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise self.error


@pytest.mark.parametrize("backend", ["native", "auto", "peft"])
@pytest.mark.parametrize("error", [RuntimeError("peft broke"), AttributeError("no attr")])
def test_a_peft_that_raises_another_error_is_met_as_before(monkeypatch, backend, error):
    """PEFT whose import raises something other than ImportError: native never touches it
    (b7df188e1 returned "native" first); auto and peft let the error out, as b7df188e1 did."""
    from poros.train import model as train_model

    monkeypatch.delitem(sys.modules, "peft", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_RaisingPeft(error), *sys.meta_path])
    old = _outcome(_old("_resolve_adapter_backend"), backend)
    assert _outcome(train_model._resolve_adapter_backend, backend) == old
    assert (old == ("value", "native")) is (backend == "native")
