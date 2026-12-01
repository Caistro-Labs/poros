"""The pre-run check on a Mac moves nothing a Mac refuses: on tiny Mac models (a local checkpoint
plans as its family's smallest model, which a 16 GB Mac refuses, so the check looks for a move),
with ``path: sequential`` set and with nothing set, the check leaves the path, the saved inputs,
the tables and block_size as the 1.0.0 release left them: as given, with no machine-written reason,
and the Mac's validator takes the config. The work head set ``offload_suffix_inputs_to_cpu`` and
``inputs_reason`` for ``path: sequential``, and the Mac then refused the run."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros import metal  # noqa: E402
from poros.core.config import PorosConfig  # noqa: E402
from poros.metal import table  # noqa: E402
from poros.plan import cells as plan_cells  # noqa: E402
from poros.preflight import fit  # noqa: E402
from tests.metal import families as fam  # noqa: E402
from tests.metal import test_families as tf  # noqa: E402

M4 = table.plan_gpu("apple-m4-10gpu-16gb")
MOVED = ("path_reason", "offload_reason", "inputs_reason", "block_size_reason")


@pytest.fixture(scope="module", params=("qwen3", "gemma4_text"))
def tiny(request, tmp_path_factory):
    return tf._checkpoint(tmp_path_factory.mktemp(request.param), request.param,
                          vocab=fam.SMALL_VOCAB)


@pytest.mark.parametrize("given", [{}, {"path": "sequential"},
                                   {"path": "sequential", "block_size": 1}],
                         ids=["nothing", "sequential", "sequential-block1"])
@pytest.mark.parametrize("seq", [128, 4096])
def test_the_check_moves_nothing_a_mac_refuses(tiny, monkeypatch, given, seq):
    """Removing either unified-memory guard in poros/preflight/fit.py (path_to_fit,
    decide_inputs_to_fit) fails the sequential cases."""
    monkeypatch.setattr(plan_cells, "MAC_CELLS", [])
    raw = json.loads((tiny.source / "config.json").read_text())
    cfg = PorosConfig(model_name_or_path=str(tiny.source), max_seq_length=seq, store="ssd",
                      store_path=str(tiny.root / "store"), dataset="synthetic", max_steps=2,
                      **given)
    plan = fit.run_planner(raw.get("model_type"), gpu=M4, model_config=raw, host_free_gib=None)
    found = fit.check(cfg, plan)
    assert found.p is not None and found.p.gpu.unified
    assert cfg.path == given.get("path")
    assert cfg.offload_suffix_inputs_to_cpu is False
    assert cfg.offload_embeddings_and_head is None
    assert all(getattr(cfg, k) is None for k in MOVED)
    assert found.inputs is None and found.path is None and found.block is None
    metal.validate(cfg)  # the Mac takes it as the check left it
