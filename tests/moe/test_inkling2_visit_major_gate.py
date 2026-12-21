"""The looped family's visit-major loop is off in this release (poros.core.config
``VISIT_MAJOR_ENABLED``): Inkling 2 Mini behaves as before the loop existed. ``path: fast`` or
``efficient`` is refused before the download, in the words it was; left unset or set to
sequential it trains, plans and sizes as the sequential loop and never enters
poros.train.visit_major. The loop's own tests (test_inkling2_visit_major.py) switch it on."""

from __future__ import annotations

import dataclasses

import pytest

torch = pytest.importorskip("torch")
from tests.moe import require_tested_transformers  # noqa: E402

require_tested_transformers()

from tests.moe import inkling2_tiny as tiny  # noqa: E402

#: The words a looped decoder's block-major path is refused in (as before the loop existed).
REFUSED = ("a decoder that reruns its middle layers once per loop pass (Inkling 2 Mini), "
           "whose layer visits block-major order does not walk")
RELEASED = {"model_type": "inkling2_loop", "text_config": {}}


def test_the_loop_ships_switched_off():
    import poros.core.config

    assert poros.core.config.VISIT_MAJOR_ENABLED is False


@pytest.fixture
def validated(monkeypatch):
    import poros.core.arch_registry as registry

    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


@pytest.fixture
def never_entered(monkeypatch):
    """Every way into poros.train.visit_major fails the test."""
    from poros.train import visit_major

    entered = []

    def refuse(name):
        def called(*args, **kwargs):
            entered.append(name)
            raise AssertionError(f"poros.train.visit_major.{name} was entered")
        return called

    for name in ("runs", "update", "_drive", "extra_bytes", "reserve_waiting",
                 "waiting_host_bytes", "held_gradient_bytes"):
        monkeypatch.setattr(visit_major, name, refuse(name))
    return entered


def _loader(n, seq=16):
    rows = []
    for i, x in enumerate(tiny.ids(n, seq)):
        mask = torch.ones_like(x)
        mask[seq - 1 - i % 4:] = 0
        rows.append({"input_ids": x, "labels": x.clone(), "attention_mask": mask})
    return torch.utils.data.DataLoader(rows, batch_size=1)


def _trained(base, out, **overrides):
    from poros.train.trainer import PorosTrainer

    knobs = dict(output_dir=str(out), max_steps=2, save_steps=0, progress=False,
                 torch_dtype="float32", gradient_accumulation_steps=3, lora_dropout=0.1,
                 learning_rate=1e-2, warmup_steps=0)
    trainer = PorosTrainer.from_pretrained(str(base), **{**knobs, **overrides})
    trainer.train(_loader(6))
    return trainer


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_a_block_major_path_is_refused_before_the_download(path):
    """Set by you, path fast or efficient is refused before anything downloads (E_CONFIG,
    PorosConfigError) in the words it was refused in before the loop existed; left unset, the
    path is sequential for that reason."""
    from poros.core.config import PorosConfig, path_refusal
    from poros.core.errors import PorosConfigError
    from poros.preflight.start import path_refusal_error

    err = path_refusal_error(PorosConfig(model_name_or_path="x", path=path), RELEASED)
    assert isinstance(err, PorosConfigError) and err.code == "E_CONFIG"
    assert str(err).startswith(path_refusal(path, REFUSED))
    unset = PorosConfig(model_name_or_path="x")
    unset.apply_cuda_defaults(RELEASED)
    assert (unset.path, unset.path_reason) == ("sequential", REFUSED)


def test_unset_and_sequential_train_as_the_sequential_loop(validated, tmp_path, never_entered):
    """The path left unset (the CPU leaves it so) and path sequential: the same losses,
    adapters and optimizer state bit for bit, the sequential loop, visit-major never entered."""
    base = tmp_path / "base"
    base.mkdir()
    tiny.write_released(base, torch.float32)
    runs = {path: _trained(base, tmp_path / str(path), path=path)
            for path in ("sequential", None)}
    want, got = runs["sequential"], runs[None]
    named = [n for n, p in want.model.named_parameters() if p.requires_grad]
    assert named and got.history.losses == want.history.losses
    a, b = dict(want.model.named_parameters()), dict(got.model.named_parameters())
    for name in named:
        assert torch.equal(a[name], b[name]), name
        sa, sb = want.optimizer.state[a[name]], got.optimizer.state[b[name]]
        for key in sa:
            assert torch.equal(sa[key], sb[key]), (name, key)
    for run in runs.values():
        assert run.ran_path == "sequential" and "visit_major" not in run.compute.ran
    assert never_entered == []


def test_the_plan_sizes_every_path_as_the_sequential_loop():
    """The plan before the download, on the release config: the path left unset, fast and
    efficient are planned as the sequential loop, with path sequential's figures."""
    import json

    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.plan.make import make_plan
    from tests.moe.test_visit_reuse_plan import MODEL

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.99, free_gib=23.5, source="spec")

    def plan(asked):
        cfg = PorosConfig(model_name_or_path="x", path=asked, max_seq_length=512,
                          per_device_batch_size=1, gradient_accumulation_steps=8)
        out = make_plan(cfg, model_type="inkling2_loop", support="user_asserted", entry="moe",
                        gpu=gpu, model_config=MODEL, host_free_gib=60.0)
        return json.loads(out.model_dump_json())

    want = plan("sequential")
    figures = [k for k in want if k.startswith("peak_")]
    assert figures
    # left unset, and set to a block-major path (which the run refuses: a plan asked for it, by
    # the CLI's own searches or a caller, is the sequential loop's, never the disabled loop's)
    for asked in (None, "fast", "efficient"):
        got = plan(asked)
        assert got["path"] == want["path"] == "sequential", asked
        assert all(got[k] == want[k] for k in figures), asked


@pytest.mark.parametrize("path", [None, "sequential", "fast"])
def test_the_expert_cache_is_sized_as_the_sequential_loop_s(monkeypatch, path, never_entered):
    """The trainer's sizing after update 1 (its GPU memory queries stood in): the path left
    unset (resolved as a CUDA run resolves it) and path sequential size the expert cache as the
    sequential loop does, with no visit-major allowance and nothing of it recorded; so does a
    run that reaches the trainer with path fast (a CPU run, which no pre-run check refuses: it
    trains sequentially, as before the loop existed)."""
    import types

    import poros.sss.tune as tune
    from poros.core.config import PorosConfig
    from poros.moe.residency import COPY_AHEAD_ENV
    from poros.train.compute import RunCompute, _residency
    from tests.moe.test_inkling2 import _prepared

    monkeypatch.delenv(COPY_AHEAD_ENV, raising=False)  # whatever the shell sets
    m = _prepared(torch.float32, False, dropout=0.0)
    _residency(m).set_copy_ahead(0)  # sized on update 1, as an unbounded residency is

    def sized(asked):
        grown = []
        monkeypatch.setattr(tune, "growth_room", lambda device, budget=None, longer=0: 1 << 40)
        monkeypatch.setattr(tune, "keep_visit_blocks", lambda *a, **k: 0)
        monkeypatch.setattr(tune, "grow_expert_cache",
                            lambda model, device, cap, *, budget=None, longer=0, **_:
                            grown.append((cap, longer)))
        config = PorosConfig(model_name_or_path="x", dataset="synthetic", path=asked,
                             max_seq_length=16, per_device_batch_size=2,
                             gradient_accumulation_steps=3, torch_dtype="float32")
        if asked is None:
            config.apply_cuda_defaults(RELEASED)
        rc = RunCompute(types.SimpleNamespace(config=config, device=torch.device("cuda"),
                                              model=m))
        rc.vram_budget = 1 << 40
        rc.cache_prepared(0)
        rc.cache_after_update(m, [(2, 16)] * 3)
        rc.stepped()
        assert rc.visit_major_now(m, 3) is False
        rc.cache_before_update(m, [(2, 16)] * 3)
        return rc, grown

    rc, grown = sized(path)
    _, want = sized("sequential")
    assert grown == want and len(grown) == 1
    assert "visit_major" not in rc.ran and rc._visit_major_bytes == 0


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_another_family_s_loop_metadata_is_never_read(path):
    """A validated MoE config carrying an unused ``loop_num_passes: null``: its block-major path's
    estimate (poros.plan.estimate.path_extra) is the one it has without that field. The loop
    fields are read for the looped family alone, and only with its loop switched on."""
    from poros.core.config import PorosConfig
    from poros.plan.estimate import path_extra
    from tests.moe.test_cache_fit import QWEN3_30B

    cfg = PorosConfig(model_name_or_path="x", path=path, max_seq_length=512,
                      per_device_batch_size=1, gradient_accumulation_steps=8)
    plain = path_extra(cfg, dict(QWEN3_30B), None, "moe")
    marked = path_extra(cfg, {**QWEN3_30B, "loop_num_passes": None}, None, "moe")
    assert plain is not None and marked == plain
