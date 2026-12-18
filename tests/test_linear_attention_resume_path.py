"""A training resume of a kernel run on the other kind of path is refused: the kernel's sequential
path and its block-major paths (efficient, fast) end on different adapters, and a resume decides
its path again from the memory free at that moment. Efficient and fast end on the same adapter,
so a move between them goes on; so does every resume of a checkpoint that recorded no mode, the
reference or the windowed path, an eval, and a checkpoint saved before its first update (no
``ran_path``). CPU only: a card whose probe passes stands in, nothing launches."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from poros.core import compute as core  # noqa: E402
from poros.core.errors import PorosConfigError  # noqa: E402
from poros.train import compute as train_compute  # noqa: E402
from poros.train.compute import RunCompute  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENV = core.LINEAR_ATTENTION_ENV
REFUSED = train_compute.LINEAR_ATTENTION_PATH_RESUME_REFUSED


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


@pytest.fixture
def card(monkeypatch):
    """A CUDA card whose kernel probe passes; the tests never run a forward on it."""
    from poros.core import linear_attention as la

    monkeypatch.setattr(la, "probe", lambda device=None, **kw: {"ok": True, "mode": "kernel",
                                                               "why": "probe passed"})


def _model():
    torch.manual_seed(0)
    config = transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False)
    return modeling.Qwen3_5ForCausalLM(config)


def _trainer(path, device="cuda"):
    """A dense Qwen3.5 trainer whose start trains with ``path`` (the pre-run check's decision)."""
    t = types.SimpleNamespace(
        model=_model(), device=torch.device(device),
        config=types.SimpleNamespace(ran_compute=None, compute_reason=None,
                                     max_seq_length=1024, path=path))
    t.compute = RunCompute(t)
    t.compute.install_linear_attention()  # the variable unset: the 1.0.5 default at setup
    return t


def _patched(model):
    return [m for m in model.modules() if hasattr(m, "_poros_linear_attn_patch")]


def _kernel_checkpoint(ran_path, mode="kernel"):
    saved = {"ran_compute": {"linear_attention": mode, "linear_attention_reason": "asked"}}
    if ran_path is not None:
        saved["ran_path"] = ran_path
    return saved


@pytest.mark.parametrize("ran,now", [("efficient", "sequential"), ("fast", "sequential"),
                                     ("sequential", "efficient"), ("sequential", "fast")])
def test_a_kernel_resume_on_the_other_kind_of_path_is_refused(card, ran, now):
    t = _trainer(now)
    before = (dict(t.config.ran_compute or {}), _patched(t.model))
    with pytest.raises(PorosConfigError) as raised:
        t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint(ran), resume=True)
    said = str(raised.value)
    assert said.startswith(REFUSED.format(ran=ran, now=now))
    assert f"trained on {ran}, while this run would use {now}" in said
    assert "different results" in said
    assert f"path={ran}" in said and f"--path {ran}" in said  # the command's and a config's way
    assert "--from" in said and "linear_attention=reference" in said
    # stopped before anything was installed or recorded: the setup's state, as it was
    assert (dict(t.config.ran_compute or {}), _patched(t.model)) == before


@pytest.mark.parametrize("ran,now", [("efficient", "fast"), ("fast", "efficient"),
                                     ("efficient", "efficient"), ("fast", "fast"),
                                     ("sequential", "sequential")])
def test_a_kernel_resume_on_the_same_kind_of_path_keeps_the_kernel(card, ran, now):
    t = _trainer(now)
    t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint(ran), resume=True)
    assert t.config.ran_compute["linear_attention"] == "kernel"
    assert _patched(t.model)


def test_an_unset_path_trains_sequentially_and_is_judged_so(card):
    """A config whose path is unset trains sequentially (train_path): a block-major checkpoint
    is refused there, a sequential one goes on."""
    t = _trainer(None)
    with pytest.raises(PorosConfigError, match=re.escape(
            REFUSED.format(ran="efficient", now="sequential"))):
        t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint("efficient"), resume=True)
    t = _trainer(None)
    t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint("sequential"), resume=True)
    assert t.config.ran_compute["linear_attention"] == "kernel"


def test_a_kernel_checkpoint_saved_before_its_first_update_goes_on(card):
    """No ran_path: the checkpoint's run never trained an update, so no path is known."""
    t = _trainer("sequential")
    t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint(None), resume=True)
    assert t.config.ran_compute["linear_attention"] == "kernel"


def test_an_eval_of_a_kernel_checkpoint_on_another_path_is_not_refused(card):
    t = _trainer("sequential")
    t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint("efficient"))  # an eval
    assert t.config.ran_compute["linear_attention"] == "kernel"


@pytest.mark.parametrize("mode", ["reference", "windowed"])
def test_a_reference_or_windowed_checkpoint_on_another_path_goes_on(card, mode):
    t = _trainer("sequential")
    t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint("efficient", mode=mode),
                                               resume=True)
    assert t.config.ran_compute["linear_attention"] == mode


def test_where_the_kernel_cannot_run_the_existing_refusal_is_said():
    """The CPU: the kernel cannot run at all, so that is the reason given, not the path."""
    t = _trainer("sequential", device="cpu")
    with pytest.raises(PorosConfigError, match=re.escape(
            train_compute.LINEAR_ATTENTION_RESUME_REFUSED.split("{")[0])):
        t.compute.keep_checkpoint_linear_attention(_kernel_checkpoint("efficient"), resume=True)


# The variable unset and a checkpoint that recorded no mode (an unset run's, every 1.0.0 one),
# on another path than its ran_path: nothing of the kernel module is imported, nothing recorded.
_UNSET = r"""
import json, sys, types
import torch
from transformers.models.qwen3_5 import configuration_qwen3_5 as c, modeling_qwen3_5 as m
from poros.train.compute import RunCompute
cfg = c.Qwen3_5TextConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
    linear_num_value_heads=4, layer_types=["linear_attention", "full_attention"],
    tie_word_embeddings=False)
for saved in json.loads(sys.argv[1]):
    t = types.SimpleNamespace(model=m.Qwen3_5ForCausalLM(cfg), device=torch.device("cpu"),
        config=types.SimpleNamespace(ran_compute=None, compute_reason=None,
                                     max_seq_length=1024, path="sequential"))
    t.compute = RunCompute(t)
    t.compute.install_linear_attention()
    t.compute.keep_checkpoint_linear_attention(saved, resume=True)
    assert t.config.ran_compute is None, t.config.ran_compute
    assert t.compute.record() == {} or not [k for k in t.compute.record()
                                           if k.startswith("linear_attention")]
assert "poros.core.linear_attention" not in sys.modules
print("clean")
"""


def test_unset_an_unrecorded_checkpoint_on_another_path_imports_and_records_nothing():
    saved = [{"ran_path": "efficient"}, {"ran_path": "efficient", "ran_compute": {}},
             {"ran_path": "fast", "ran_compute": {"fused_compute": True}}]
    kept = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
    done = subprocess.run([sys.executable, "-c", _UNSET, json.dumps(saved)], capture_output=True,
                          text=True, env={**kept, "PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "clean"


# -- through a real checkpoint -------------------------------------------------------------------


def _real(outdir, monkeypatch, path):
    from tests.test_linear_attention_record import _peft_qwen3_5
    from tests.test_train_loop_cpu import _make_trainer

    tr = _make_trainer(torch, _peft_qwen3_5(), str(outdir))
    tr.config.path = path
    monkeypatch.setattr(tr, "device", torch.device("cuda"))  # the decision as on a card
    return tr


@pytest.mark.parametrize("now,refused", [("sequential", True), ("fast", False)])
def test_a_real_kernel_checkpoint_records_its_path_and_a_resume_judges_it(tmp_path, monkeypatch,
                                                                          card, now, refused):
    from poros.core import linear_attention as la

    monkeypatch.setattr(la, "supports_kernel", lambda *a, **kw: (True, "supported"))
    monkeypatch.setenv(ENV, "kernel")
    tr = _real(tmp_path / "a", monkeypatch, "efficient")
    tr.compute.install_linear_attention()
    tr._ran_loop(block_major=True)  # its updates ran block-major
    tr.device = torch.device("cpu")  # the save's RNG: this machine's
    ckpt = Path(tr._save_checkpoint())
    saved = json.loads((ckpt / "poros_config.json").read_text())
    assert saved["ran_path"] == "efficient"
    assert saved["ran_compute"]["linear_attention"] == "kernel"
    monkeypatch.delenv(ENV)
    back = _real(tmp_path / "b", monkeypatch, now)
    back.compute.install_linear_attention()
    if refused:
        with pytest.raises(PorosConfigError, match=re.escape(
                REFUSED.format(ran="efficient", now=now))):
            back.load_checkpoint(str(ckpt))  # a training resume
        # an eval of the same checkpoint on this start's path: not refused
        back.load_checkpoint(str(ckpt), load_optimizer=False, load_rng=False)
    else:
        back.load_checkpoint(str(ckpt))
    assert back.config.ran_compute["linear_attention"] == "kernel"


def test_a_bare_checkpoint_resume_lets_the_setup_decide():
    """A checkpoint with no poros_config.json recorded nothing: its resume is marked bare, so the
    trainer's setup does not take the recorded-reference shortcut for it."""
    from types import SimpleNamespace

    from poros.preflight.resume import resumed_compute

    cfg = SimpleNamespace(chunked_head=None)
    resumed_compute(cfg, None)
    assert cfg._resumed_linear_attention["bare"] is True
    cfg = SimpleNamespace(chunked_head=None)
    resumed_compute(cfg, {"ran_compute": {"linear_attention": "reference"}})
    assert cfg._resumed_linear_attention["bare"] is False
    assert cfg._resumed_linear_attention["mode"] == "reference"
