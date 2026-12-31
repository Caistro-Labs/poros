"""The check at long rows, from config.json alone (CPU): the embedding table and LM head can move to
host RAM, a family measured at long rows gets an estimate calibrated on those runs that is never
below one of them, the check adapts in its stated order (the tables, then the sequential loop with
its saved inputs in host RAM) and refuses before the download where even that is far past the card,
naming the longest length it does not refuse."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from poros.core import compute
from poros.core.config import PorosConfig
from poros.core.errors import PorosOOMError
from poros.core.schemas import PlanGpu
from poros.plan import make
from poros.preflight import fit as F
from tests import benchmark_logs

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "tests" / "metal" / "real_configs"
REPO = Path(__file__).resolve().parents[1]
Q27 = json.loads((CONFIGS / "qwen3_8_27b.json").read_text())
INK = json.loads((CONFIGS / "inkling_2_mini.json").read_text())
# The calibration runs are a benchmark log (docs/validation/, in the companion repository): the
# tests that read them skip in a checkout without the logs.
_LOGS = benchmark_logs.root()
CALIBRATION = (json.loads((_LOGS / make.CALIBRATION_RECEIPT).read_text()) if _LOGS else
               {"qwen3.8-27b": [], "inkling-2-mini": []})


@pytest.fixture(autouse=True)
def triton(monkeypatch):
    """The cards these ran on have Triton: the fused compute, as a run there takes."""
    monkeypatch.setattr(compute, "triton_installed", lambda: True)


@pytest.fixture(autouse=True)
def host_ram_here(monkeypatch):
    """The free host RAM a planner reads from this machine (poros.core.env.host_ram_free, which
    the gate's planner_here and the load's checks call): 64 GiB, never the test machine's own,
    which a test session's memory limit caps. A test that plans with its own host figure
    (run_planner's host_free_gib) keeps it; one that sets host_ram_free itself overrides this."""
    from poros.core import env

    monkeypatch.setattr(env, "host_ram_free", lambda: 64.0)


@pytest.fixture(autouse=True)
def loaders_snapshot(monkeypatch, tmp_path_factory):
    """The streamed loader's fetch of a Hub id, here: a snapshot holding the 27B's config.json
    (what the gate reads in these tests), never a request. A test that means another snapshot
    writes its own (``loaders_snapshot["config"]``)."""
    held = {"config": Q27, "fetches": 0}
    if importlib.util.find_spec("torch") is None:
        return held  # the torch-free lane: no load, nothing fetched
    from poros.train import streamed_load

    held["real"] = streamed_load._fetched

    def fetched(name, revision=None):
        held["fetches"] += 1
        folder = tmp_path_factory.mktemp("snapshot")
        (folder / "config.json").write_text(json.dumps(held["config"]))
        return str(folder)

    monkeypatch.setattr(streamed_load, "_fetched", fetched)
    return held


@pytest.fixture(autouse=True)
def no_tokenizer_by_name(monkeypatch):
    """No tokenizer is on this machine by a model's name, whatever its Hub cache holds (a folder's
    files are read as they are), and none that another test read is kept."""
    from poros.cli.commands import train as cli_train

    real, kept = cli_train._tokenizer_files, (cli_train._proven_for, cli_train._tokenizer_kept)
    monkeypatch.setattr(cli_train, "_tokenizer_files", lambda name, revision: (
        real(name, revision) if Path(str(name)).is_dir() else None))
    for cache in kept:
        cache.cache_clear()
    yield real
    for cache in kept:
        cache.cache_clear()


def _in_a_folder(tokenizer):
    """A stand-in for _tokenizer_here: ``tokenizer`` from a folder's files (the snapshot the
    loader fetched), none from the Hub cache (the gate's, before the download)."""
    return lambda model, revision: tokenizer if Path(str(model)).is_dir() else None


def _gpu(free=23.5):
    return PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=free,
                   source="nvidia-smi", capability=(8, 9))


def _planner(free=23.5, model_type="qwen3_5", config=Q27):
    return F.run_planner(model_type, gpu=_gpu(free), model_config=config, host_free_gib=56.0)


def _cfg(length, model="Qwen/Qwen3.8-27B", reach=True, loop="classic", **kw):
    """A config at ``length``; ``reach``: its rows reach that length (poros train read its data:
    _at_data_length), as every measured run here did; ``loop``: the loop its caller told the
    plan (poros train's classic loop, as every measured run here; None: untold)."""
    kw = {"gradient_accumulation_steps": 8, "per_device_batch_size": 1, "lora_rank": 16,
          "lora_alpha": 32, "dataset": "x.jsonl", "lora_dropout": 0.0, **kw}
    cfg = PorosConfig(model_name_or_path=model, quantization="nf4", max_seq_length=length, **kw)
    cfg._reached_length = length if reach else None
    if loop is not None:
        cfg.tell_loop(loop)
    return cfg


def test_the_tables_in_host_ram_lower_the_bound_from_a_receipt_that_had_them_on_the_gpu():
    """A receipt that held the fp32 tables bounds a run that offloads them by its peak less them
    (plus the head's device copy): no longer the same figure either way."""
    plan = _planner()
    on = plan(_cfg(512, path="sequential", offload_embeddings_and_head=False))
    off = plan(_cfg(512, path="sequential", offload_embeddings_and_head=True))
    assert off.peak_vram_allocated.value < on.peak_vram_allocated.value


def test_tables_that_fit_stay_on_the_gpu():
    """The 27B at 512 on an RTX 4090: the check keeps the tables where they are and block-major."""
    cfg = _cfg(512)
    found = F.check(cfg, _planner())
    assert cfg.offload_embeddings_and_head is False and found.offload is None
    assert cfg.path is None and found.path is None and found.vram is None


@benchmark_logs.needs_logs
@pytest.mark.parametrize("row", CALIBRATION["qwen3.8-27b"],
                         ids=lambda r: f"{r['path']}-b{r['block_size']}-{r['tokens']}-"
                                       f"{r['tables']}-{r.get('free_gib', 'card')}-"
                                       f"{'det' if r.get('deterministic', True) else 'nodet'}-"
                                       f"{r.get('attention', 'torch')}")
def test_the_estimate_is_never_below_a_measured_run_and_close_to_it(row):
    """Every measured RTX 4090 run of the family: the plan's estimate at its settings is at least
    its allocated peak (out of memory: at least what it held and asked), and within 25% of it."""
    kw = dict(path=row["path"], block_size=row["block_size"],
              offload_embeddings_and_head=row["tables"] == "host")
    if row.get("saved_inputs") == "host":
        kw["offload_suffix_inputs_to_cpu"] = True
    kw["deterministic"] = row.get("deterministic", True)
    if kw["deterministic"]:  # the kernel the run measured (math: before the efficient one)
        kw["memory_efficient_attention"] = row["attention"] == "efficient"
    p = _planner(row.get("free_gib", 23.5))(_cfg(row["tokens"], **kw))
    est = p.peak_vram_allocated.value
    if "allocated" in row:
        assert row["allocated"] <= est <= 1.25 * row["allocated"], (est, row)
    else:  # "21.62 held, 1.50 asked"
        held, asked = (float(x.split()[0]) for x in row["out_of_memory"].split(", "))
        assert est >= held + asked, (est, row)


@benchmark_logs.needs_logs
@pytest.mark.parametrize("row", CALIBRATION["inkling-2-mini"], ids=lambda r: str(r["tokens"]))
def test_the_looped_decoders_estimate_is_never_below_a_measured_run(row):
    p = _planner(model_type="inkling2_loop", config=INK)(
        _cfg(row["tokens"], model="thinkingmachines/Inkling-2-Mini"))
    est = p.peak_vram_allocated.value
    if "update_0_allocated" in row:
        assert row["update_0_allocated"] <= est <= 1.25 * row["update_0_allocated"], (est, row)
    else:
        held, asked = (float(x.split()[0]) for x in row["out_of_memory"].split(", "))
        assert est >= held + asked, (est, row)


def test_4096_adapts_16384_warns_and_a_math_8192_on_12_gb_warns():
    """24 GB: 4,096 adapts; 16,384 takes the memory-efficient kernel (attention_choice, as the
    run) and warns. On 12 GB with the math backend kept (memory_efficient_attention: false),
    8,192 is far past the card by the calibrated estimate: it warns, and is never refused (an
    estimate stops no run the release would have started)."""
    plan = _planner()
    cfg = _cfg(4096)
    found = F.check(cfg, plan)
    assert found.vram is None and cfg.path == "sequential" and found.path is not None
    long = _cfg(16384)
    found = F.check(long, plan)
    assert found.vram is None and found.warning is not None
    math = _cfg(8192, memory_efficient_attention=False)
    found = F.check(math, _planner(free=12.0))
    assert found.vram is None and found.p.fits is None and found.warning is not None


def test_on_12_gb_the_inputs_go_to_host_ram_and_the_reason_is_recorded():
    """Tables to host RAM first, then the sequential loop with its saved inputs there."""
    cfg = _cfg(4096)
    found = F.check(cfg, _planner(free=12.0))
    assert found.vram is None
    assert cfg.path == "sequential" and cfg.offload_embeddings_and_head is True
    assert cfg.offload_suffix_inputs_to_cpu is True and cfg.inputs_reason == F.INPUTS_REASON
    assert found.inputs == F.INPUTS_REASON
    assert cfg.model_dump()["inputs_reason"] == F.INPUTS_REASON


def test_saved_inputs_you_set_stay_as_set():
    cfg = _cfg(4096, offload_suffix_inputs_to_cpu=False)
    F.check(cfg, _planner(free=12.0))
    assert cfg.offload_suffix_inputs_to_cpu is False and cfg.inputs_reason is None
    assert "inputs_reason" not in _cfg(512).model_dump()  # a config that never decided it


def test_a_block_size_left_unset_is_lowered_last_and_one_you_set_is_kept():
    """The 27B at 4,096 with 12 GB free and every setting unset trained one update and ran out
    of memory in the second (block 4, 9.01 GiB allocated, 1.50 asked). After the tables, the path
    and the saved inputs, the check lowers a block_size left unset, one step at a time, to the
    first that leaves the headroom, else the smallest that holds less (here 1: measured 9.57 GiB
    and trained), with why. Set to 4, it stays 4 and warns."""
    cfg = _cfg(4096)
    found = F.check(cfg, _planner(free=12.0))
    assert found.vram is None and cfg.block_size == 1
    assert cfg.block_size_reason and "with block_size 4," in cfg.block_size_reason
    assert "lowered it to 1" in cfg.block_size_reason
    assert found.block == cfg.block_size_reason
    assert cfg.model_dump()["block_size_reason"] == cfg.block_size_reason
    yours = _cfg(4096, block_size=4)
    found = F.check(yours, _planner(free=12.0))
    assert yours.block_size == 4 and yours.block_size_reason is None and found.warning
    holds = _cfg(4096)  # holds as asked (24 GB): its block is kept
    F.check(holds, _planner())
    assert holds.block_size is None and holds.block_size_reason is None
    assert "block_size_reason" not in _cfg(512).model_dump()


def test_a_block_size_is_not_lowered_after_the_load():
    """A check at train time (the model loaded, its blocks built) never lowers it."""
    cfg = _cfg(4096)
    found = F.check(cfg, _planner(free=12.0), may_lower_block=False)
    assert cfg.block_size is None and found.block is None


def test_8192_on_24_gb_takes_the_efficient_kernel_and_trains_unwarned():
    """With every setting unset the run takes the memory-efficient kernel at 8,192 (its score
    matrix is past a fifth of the card), as the plan does: no [T, T] term, and a placement that
    leaves the headroom (measured with this kernel: 12.04 GiB at block 1, inputs in host RAM;
    on the math backend the same run stopped asking 6.00 GiB at 17.0 held)."""
    cfg = _cfg(8192)
    found = F.check(cfg, _planner())
    assert found.vram is None and found.warning is None
    assert cfg.path == "sequential" and cfg.offload_embeddings_and_head is True
    assert not make.math_attention_runs(cfg, Q27, _gpu())
    assert make.math_attention_runs(_cfg(4096), Q27, _gpu())


def test_the_looped_decoder_is_warned_at_4096_and_8192_and_never_refused():
    plan = _planner(model_type="inkling2_loop", config=INK)
    model = "thinkingmachines/Inkling-2-Mini"
    at_2048 = F.check(_cfg(2048, model=model), plan)
    assert at_2048.vram is None and at_2048.warning is None
    at_4096 = F.check(_cfg(4096, model=model), plan)
    assert at_4096.vram is None and at_4096.warning is not None
    at_8192 = F.check(_cfg(8192, model=model), plan)
    assert at_8192.vram is None and at_8192.warning is not None


def _ink(length, mode, monkeypatch):
    """An Inkling 2 Mini config and its planner where the attention is ``mode``: "eager" or
    "fused" as the run decided it and GIVES the check (poros train's plan gate, the trainer's own
    checks), "env-eager" the switch set and nothing given, None neither (a standalone plan)."""
    import sys

    monkeypatch.delenv(make._LOOPED_ATTENTION_ENV, raising=False)
    loaded = sys.modules.get("poros.moe.inkling2.modeling")
    if loaded is not None:  # the process's read-once switch, read afresh by this test
        monkeypatch.setattr(loaded, "_attention_setting", loaded._UNREAD)
    if mode == "env-eager":
        monkeypatch.setenv(make._LOOPED_ATTENTION_ENV, "eager")
    given = mode if mode in ("eager", "fused") else None
    plan = F.run_planner("inkling2_loop", gpu=_gpu(23.5), model_config=INK, host_free_gib=56.0,
                         attention=given)
    return _cfg(length, model="thinkingmachines/Inkling-2-Mini"), plan


def _ink_plan(length, mode, monkeypatch):
    cfg, plan = _ink(length, mode, monkeypatch)
    return plan(cfg)


@pytest.mark.parametrize("mode", ["eager", "env-eager", None])
def test_the_looped_decoder_in_any_attention_is_never_refused(mode, monkeypatch):
    """Given eager, set eager, or undecided: the eager figure, warned at 8,192, never refused
    (the long-row check's rule, whatever the attention)."""
    cfg, plan = _ink(8192, mode, monkeypatch)
    found = F.check(cfg, plan)
    assert found.vram is None and found.warning is not None


def test_the_looped_decoder_taking_fused_drops_the_score_term(monkeypatch):
    """The fused attention holds no [T, T] term: its figure drops it and says no run with the
    kernel is measured at this shape; it is never refused."""
    eager = _ink_plan(8192, "eager", monkeypatch)
    fused = _ink_plan(8192, "fused", monkeypatch)
    assert fused.peak_vram_allocated.value < eager.peak_vram_allocated.value
    assert fused.peak_vram_allocated.method.startswith(make.LOOPED_FUSED_HOW)
    assert "no fused-kernel run is measured at this shape" in (
        make.LOOPED_FUSED_HOW)
    cfg, plan = _ink(8192, "fused", monkeypatch)
    assert F.check(cfg, plan).vram is None


def test_the_given_decision_comes_before_the_environment(monkeypatch):
    """One process: the run took eager (given), then the switch's variable says fused: the plan
    judges the eager figure it is given; with nothing given it reads the process's read-once
    switch (the model's), not the environment's later value."""
    import importlib

    pytest.importorskip("torch")  # the model's side: the torch-free lane skips it
    modeling = importlib.import_module("poros.moe.inkling2.modeling")
    eager = _ink_plan(8192, "eager", monkeypatch).peak_vram_allocated.value
    cfg, plan = _ink(8192, "eager", monkeypatch)
    monkeypatch.setenv(make._LOOPED_ATTENTION_ENV, "fused")
    assert plan(cfg).peak_vram_allocated.value == eager
    monkeypatch.setattr(modeling, "_attention_setting", "eager")  # read once, before the change
    assert make.looped_attention_mode(None) == "eager"
    assert make.looped_attention_mode("fused") == "fused"


def test_another_model_s_refusal_ignores_the_looped_attention(monkeypatch):
    """The dense calibration's refusal reads nothing of the looped decoder's attention."""
    monkeypatch.setenv(make._LOOPED_ATTENTION_ENV, "fused")
    plan = _planner(free=12.0)
    with_env = plan(_cfg(8192, path="sequential", block_size=1, memory_efficient_attention=False))
    monkeypatch.delenv(make._LOOPED_ATTENTION_ENV)
    without = plan(_cfg(8192, path="sequential", block_size=1, memory_efficient_attention=False))
    assert (with_env.fits, with_env.fit_basis) == (without.fits, without.fit_basis)


def test_the_out_of_memory_hint_at_block_1_names_no_smaller_block():
    err = PorosOOMError(block_size=1, seq_len=8192)
    assert "try block_size" not in err.info.remediation
    assert err.info.fix == {"max_seq_length": 4096}
    assert "try block_size=2" in PorosOOMError(block_size=4, seq_len=8192).info.remediation


@pytest.mark.parametrize("free", [16.0, 23.5, 48.0])
@pytest.mark.parametrize("length", [8192, 16384])
def test_deterministic_false_keeps_no_score_matrix_and_is_never_refused(free, length):
    """With deterministic false SDPA keeps no [T, T] scores: the estimate drops them (measured 12.00
    GiB at 8,192), and a calibrated estimate refuses only inside what was measured
    (deterministic, one row a micro-batch), so these at most warn."""
    plan = _planner(free=free)
    cfg = _cfg(length, deterministic=False)
    found = F.check(cfg, plan)
    assert found.vram is None
    on = plan(_cfg(length, deterministic=True, path="sequential", block_size=1,
                   offload_embeddings_and_head=True, offload_suffix_inputs_to_cpu=True,
                   memory_efficient_attention=False))
    off = plan(_cfg(length, deterministic=False, path="sequential", block_size=1,
                    offload_embeddings_and_head=True, offload_suffix_inputs_to_cpu=True))
    assert off.peak_vram_allocated.value < on.peak_vram_allocated.value
    assert make.math_attention_runs(_cfg(512), Q27, _gpu())
    assert not make.math_attention_runs(cfg, Q27, _gpu())


def test_more_rows_a_micro_batch_than_measured_only_warn():
    cfg = _cfg(16384, per_device_batch_size=2, gradient_accumulation_steps=4)
    assert F.check(cfg, _planner()).vram is None


@pytest.mark.parametrize("cell", ["qwen2.5-32b-rtx5090-oasst1", "qwen2.5-32b-rtx5090-synthetic",
                                  "qwen2.5-32b-rtx5090-synthetic-streamed",
                                  "qwen2.5-72b-rtx3090-oasst1"])
def test_a_measured_cell_resolves_on_its_own_card_as_it_ran(cell):
    """The path first with the tables where they are: a run that fits sequentially with its
    tables on the GPU (as these receipts ran) keeps them there, rather than block-major with the
    tables moved."""
    from poros.core.arch_registry import registry_type
    from poros.core.card import named_card
    from poros.plan import cells
    from poros.plan.configs import read_model_config, shipped_config

    k = next(c["key"] for c in cells.CELLS if c["id"] == cell)
    mc = shipped_config(k["model"]) or read_model_config(k["model"])
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                      per_device_batch_size=k["batch"], gradient_accumulation_steps=k["grad_accum"],
                      lora_rank=k["lora_rank"], lora_dropout=k["lora_dropout"],
                      block_size=k["block_size"])
    cfg.apply_cuda_defaults(mc)
    _, gpu = named_card(k["gpu"])
    F.check(cfg, F.run_planner(registry_type(mc), gpu=gpu, model_config=mc, host_free_gib=60.0))
    assert cfg.path == "sequential" and cfg.path_reason and not cfg.offload_embeddings_and_head


def test_saved_inputs_never_move_past_the_host_ram():
    """A small host beside a large card: where the inputs in host RAM would be past the host RAM
    available, they stay on the GPU (a warning), never a host-RAM refusal the run did not have."""
    from types import SimpleNamespace

    gpu = SimpleNamespace(free_gib=23.5, total_gib=24.0)

    def fig(v):
        return SimpleNamespace(value=v)

    def plan(c):
        held = bool(c.offload_suffix_inputs_to_cpu)
        return SimpleNamespace(entry="dense", fits=None, gpu=gpu, fit_basis="", path="sequential",
                               peak_vram_allocated=fig(20.0 if held else 26.0),
                               peak_vram_reserved=fig(None),
                               host_fits=False if held else True)

    cfg = _cfg(4096, path="sequential")
    assert F.decide_inputs_to_fit(cfg, plan) is None
    assert cfg.offload_suffix_inputs_to_cpu is False and cfg.inputs_reason is None
    roomy = lambda c: SimpleNamespace(**{**vars(plan(c)), "host_fits": True})  # noqa: E731
    assert F.decide_inputs_to_fit(cfg, roomy) == F.INPUTS_REASON


@pytest.mark.parametrize("cell", ["qwen2.5-32b-rtx3090-oasst1",
                                  "qwen2.5-32b-rtx4090-synthetic-dropout0.05"])
def test_the_tables_move_before_the_path_does(cell):
    """The cheapest move first: on a 16 GB card these receipts' settings keep block-major with the
    tables in host RAM (about a second an update) rather than the sequential loop with them on the
    GPU (several times slower at 8 micro-batches)."""
    from poros.core.arch_registry import registry_type
    from poros.core.card import named_card
    from poros.plan import cells
    from poros.plan.configs import read_model_config, shipped_config

    k = next(c["key"] for c in cells.CELLS if c["id"] == cell)
    mc = shipped_config(k["model"]) or read_model_config(k["model"])
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                      per_device_batch_size=k["batch"], gradient_accumulation_steps=k["grad_accum"],
                      lora_rank=k["lora_rank"], lora_dropout=k["lora_dropout"],
                      block_size=k["block_size"])
    cfg.apply_cuda_defaults(mc)
    _, gpu = named_card("16GB")
    found = F.check(cfg, F.run_planner(registry_type(mc), gpu=gpu, model_config=mc,
                                       host_free_gib=60.0))
    assert cfg.path == "efficient" and cfg.offload_embeddings_and_head is True
    assert found.vram is None


def test_a_calibrated_estimate_past_the_card_warns_at_any_rank():
    """The 27B on 8 GB, at rank 64 and at rank 16: past the card by the calibrated estimate, it
    warns, never refuses."""
    plan = _planner(free=7.6)
    for cfg in (_cfg(512, lora_rank=64, lora_alpha=128, block_size=4), _cfg(4096, block_size=4)):
        found = F.check(cfg, plan)
        assert found.vram is None and found.warning is not None


@pytest.mark.parametrize("length, path, host_tables", [(512, None, False), (2048, None, True),
                                                       (4096, "sequential", True)])
def test_a_placement_that_leaves_no_headroom_takes_the_next_cheap_move(length, path, host_tables):
    """On the RTX 4090 the 27B at 4,096 with its tables on the GPU ran at 98% of the card (21.44
    GiB allocated, 22.96 reserved); with them in host RAM it held 11.96 at the same speed. A
    placement within the card but short of its headroom (10% of it, at least 2 GiB) gives way to
    the next move that leaves it: the tables to host RAM first (efficient stays at 2,048), then
    another path. 512 leaves the headroom with the tables on the GPU: nothing moves."""
    cfg = _cfg(length)
    found = F.check(cfg, _planner())
    assert found.vram is None and found.warning is None
    assert cfg.path == path and bool(cfg.offload_embeddings_and_head) is host_tables
    assert make.headroom_gib(_gpu()) == pytest.approx(2.352)
    if host_tables:
        assert make.leaves_headroom(found.p)


@pytest.mark.skipif(not (ROOT / "scripts" / "build_plan_cells.py").is_file(),
                    reason="needs the development repository's cell builder")
@benchmark_logs.needs_logs  # the certified runs' records are benchmark logs
def test_long_row_plans_leave_the_shipped_sets_decisions_unchanged(monkeypatch):
    """In one process: the shipped certifications' planner decisions, then long-row plans of
    every kind here (refusals, adaptations, a looped decoder), then the decisions again: the
    same, and none changed by the shipped cells (the order a TUI, poros.Run twice or an agent
    session runs them in)."""
    import importlib.util
    import sys
    import tomllib

    from poros.core import compute as cmp
    from poros.recipes import certified

    monkeypatch.setattr(cmp, "triton_installed", cmp.triton_installed)  # the gate sets them
    monkeypatch.setattr(certified, "host_ram_total_gib", certified.host_ram_total_gib)
    scripts = ROOT / "scripts" / "certify"
    spec = importlib.util.spec_from_file_location("certify_generate_lr", scripts / "generate.py")
    gen = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gen
    spec.loader.exec_module(gen)
    shipped = json.loads(certified.DATA.read_text())
    accepted = tuple(x["cell"] for x in tomllib.loads(
        (scripts / "sources.toml").read_text()).get("accept_decision", []))
    logs = benchmark_logs.root()  # the certified runs' records: this checkout, or the companion
    before = gen.decision_changes(shipped, logs, accepted)
    for free in (8.0, 12.0, 23.5):
        for length in (2048, 4096, 16384):
            F.check(_cfg(length), _planner(free=free))
            F.check(_cfg(length, deterministic=False), _planner(free=free))
        F.check(_cfg(4096, model="thinkingmachines/Inkling-2-Mini"),
                _planner(free=free, model_type="inkling2_loop", config=INK))
    assert gen.decision_changes(shipped, logs, accepted) == before == []


@pytest.mark.parametrize("cell, gpu", [("qwen2.5-32b-rtx3090-oasst1", "12GB"),
                                       ("qwen2.5-32b-rtx4090-synthetic-dropout0.05", "12GB"),
                                       ("qwen2.5-72b-pro6000-synthetic", "16GB"),
                                       ("qwen2.5-72b-rtx3090-oasst1", "16GB"),
                                       ("qwen2.5-72b-rtx5090-synthetic-streamed", "16GB")])
def test_the_headroom_moves_nothing_on_an_upper_bound(cell, gpu):
    """The margin stands on a measured or calibrated figure only: these receipts' settings on a
    smaller card hold by an upper bound from receipts at other settings, and keep block-major
    as before the margin (it would have put them on the sequential loop, several times slower)."""
    from poros.core.arch_registry import registry_type
    from poros.core.card import named_card
    from poros.plan import cells
    from poros.plan.configs import read_model_config, shipped_config

    k = next(c["key"] for c in cells.CELLS if c["id"] == cell)
    mc = shipped_config(k["model"]) or read_model_config(k["model"])
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                      per_device_batch_size=k["batch"], gradient_accumulation_steps=k["grad_accum"],
                      lora_rank=k["lora_rank"], lora_dropout=k["lora_dropout"],
                      block_size=k["block_size"])
    cfg.apply_cuda_defaults(mc)
    _, card = named_card(gpu)
    found = F.check(cfg, F.run_planner(registry_type(mc), gpu=card, model_config=mc,
                                       host_free_gib=60.0))
    assert cfg.path == "efficient" and found.warning is None
    assert not make.headroom_measured(found.p)


def test_past_its_calibrated_range_the_check_still_takes_the_leanest_placement():
    """On a 12 GB card at 16,384 tokens nothing holds and, past the longest row measured,
    nothing refuses: the check still takes the leanest placement (the sequential loop, block 1,
    the tables and saved inputs in host RAM) and warns, naming each move."""
    from poros.core.card import named_card

    _, gpu = named_card("12GB")
    cfg = _cfg(16384)
    found = F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=56.0))
    assert found.vram is None and found.warning is not None
    assert cfg.path == "sequential" and cfg.block_size == 1 and cfg.block_size_reason
    assert cfg.offload_embeddings_and_head is True and cfg.offload_suffix_inputs_to_cpu is True
    assert found.path is not None and found.inputs and found.block


@benchmark_logs.needs_logs
def test_the_measured_placements_are_the_calibration_files():
    rows = {(r["path"], r["block_size"], r["tables"] == "host", r.get("saved_inputs") == "host",
             r["tokens"], r.get("attention") or "torch")
            for r in CALIBRATION["qwen3.8-27b"] if "allocated" in r}
    assert set(make.MEASURED_PLACEMENTS["qwen3.8-27b"]) == rows


def test_a_calibrated_figure_at_an_unmeasured_placement_gets_a_quiet_note():
    """The 27B on 24 GB at 2,048 with block_size 2 set: no run measured that placement, so the
    check says so, quietly (a setup note, no warning). At a placement a run measured, nothing --
    the check's own choice at 8,192 (sequential, block 4, the tables in host RAM, the efficient
    kernel) among them since the card measured it."""
    found = F.check(_cfg(2048, block_size=2), _planner())
    if found.p.peak_vram_allocated.receipt == make.CALIBRATION_RECEIPT:
        assert found.warning is None
        assert found.note and "not measured at this placement" in found.note
        assert "block 2" in found.note and "math attention" in found.note
    else:  # the release's figure, higher, decides this uncovered placement, and
        # warns where it is past the card, as the release warned
        assert found.note is None
        assert found.warning in (None, F.ESTIMATE_PAST.format(model="Qwen/Qwen3.8-27B"))
    assert F.check(_cfg(8192), _planner()).note is None
    measured = _cfg(8192, path="sequential", block_size=1, offload_embeddings_and_head=True,
                    offload_suffix_inputs_to_cpu=True)
    assert F.check(measured, _planner()).note is None
    assert F.check(_cfg(4096), _planner()).note is None  # sequential, block 4, host tables


@pytest.mark.parametrize("given", [{"block_size": None}, {}])
def test_a_block_size_given_as_none_is_left_to_decide(given):
    """PorosTrainer.from_pretrained passes its default block_size=None into the config (and YAML
    may say null): that is the default, not a value set, so the 12 GB case still lowers it."""
    cfg = _cfg(4096, **given)
    assert ("block_size" in cfg.model_fields_set) == bool(given)
    F.check(cfg, _planner(free=12.0))
    assert cfg.block_size == 1 and cfg.block_size_reason


def test_block_size_is_never_lowered_to_a_size_with_no_figure():
    """A dense run with no receipt and no calibration: every block size's figure is unknown, so
    nothing shows a smaller block holds less, and the default stays; a candidate with no figure
    is never taken over one with a figure."""
    from types import SimpleNamespace

    gpu = SimpleNamespace(free_gib=20.0, total_gib=24.0, unified=False)

    def plan(c):
        b = c.block_size or 4
        value = {4: 21.0, 2: 19.0, 1: None}[b]  # 4 short of the headroom, 1 unsized
        return SimpleNamespace(entry="dense", fits=None, gpu=gpu, path=c.path or "efficient",
                               path_reason=None, host_fits=None, fit_basis="",
                               peak_vram_allocated=SimpleNamespace(value=value, source="estimated",
                                                                   receipt=make.CALIBRATION_RECEIPT),
                               peak_vram_reserved=SimpleNamespace(value=None))

    cfg = _cfg(4096)
    found = F.Fit(plan=plan, p=plan(cfg), path=None, offload=None, warning=None, vram=None,
                  host=None)
    monkey = F._check
    try:
        F._check = lambda c, pl, ar: F.Fit(plan=pl, p=pl(c), path=None, offload=None,
                                           warning=None, vram=None, host=None)
        got = F.lower_block(cfg, cfg.model_copy(deep=True), plan, lambda c: c, found)
        assert got is not None and cfg.block_size == 2  # 19.0, never the unsized 1
        unsized = SimpleNamespace(**{**vars(plan(cfg)), "peak_vram_allocated":
                                     SimpleNamespace(value=None, source="unknown", receipt=None)})
        bare = _cfg(4096)
        assert F.lower_block(bare, bare.model_copy(deep=True), plan, lambda c: c,
                             F.Fit(plan=plan, p=unsized, path=None, offload=None, warning=None,
                                   vram=None, host=None)) is None
        assert bare.block_size is None
    finally:
        F._check = monkey


def test_a_lowered_block_leaves_unset_what_its_run_left_unset():
    """The first pass (block 4) put the saved inputs in host RAM; the lowered run (block 2)
    left them unset. After lowering the config holds the lowered run's values, and marks as set
    only what that run set: the saved inputs stay undecided for a later check."""
    from types import SimpleNamespace

    gpu = SimpleNamespace(free_gib=20.0, total_gib=24.0, unified=False)

    def plan(c):
        value = 21.0 if (c.block_size or 4) == 4 else 10.0
        return SimpleNamespace(entry="dense", fits=None, gpu=gpu, path="sequential",
                               path_reason=None, host_fits=None, fit_basis="",
                               peak_vram_allocated=SimpleNamespace(
                                   value=value, source="estimated",
                                   receipt=make.CALIBRATION_RECEIPT),
                               peak_vram_reserved=SimpleNamespace(value=None))

    cfg = _cfg(4096)
    asked = cfg.model_copy(deep=True)
    cfg.decide_inputs("first pass")  # what the block-4 pass decided
    assert "offload_suffix_inputs_to_cpu" in cfg.model_fields_set
    keep = F._check
    try:
        F._check = lambda c, pl, ar: F.Fit(plan=pl, p=pl(c), path=None, offload=None,
                                           warning=None, vram=None, host=None)
        got = F.lower_block(cfg, asked, plan, lambda c: c,
                            F.Fit(plan=plan, p=plan(cfg), path=None, offload=None, warning=None,
                                  vram=None, host=None))
    finally:
        F._check = keep
    assert got is not None and cfg.block_size == 2
    assert cfg.offload_suffix_inputs_to_cpu is False and cfg.inputs_reason is None
    assert "offload_suffix_inputs_to_cpu" not in cfg.model_fields_set


def test_resident_blocks_are_never_dropped_from_the_figure():
    """No calibration run kept blocks resident: with resident_blocks set the receipts' figure,
    which adds the resident layers' weights, stands, and the calibrated one (which counts none)
    never replaces it."""
    plan = _planner()
    streamed = plan(_cfg(4096, path="sequential", offload_embeddings_and_head=True))
    resident = plan(_cfg(4096, path="sequential", offload_embeddings_and_head=True,
                         resident_blocks=4))
    assert streamed.peak_vram_allocated.receipt == make.CALIBRATION_RECEIPT
    assert resident.peak_vram_allocated.receipt != make.CALIBRATION_RECEIPT
    assert resident.peak_vram_allocated.value > streamed.peak_vram_allocated.value


def test_a_lower_receipt_bound_only_warns_where_the_calibration_alone_is_far_past(monkeypatch):
    """Both figures are upper bounds and the plan takes the lower: where the receipts' bound is
    past the card, it warns, whatever the calibrated figure says."""
    from poros.core.schemas import Figure

    plan = _planner(free=20.0)
    cfg = _cfg(512, path="efficient", offload_embeddings_and_head=False)
    monkeypatch.setattr(make, "_calibrated", lambda *a, **k: None)
    receipt = plan(cfg).peak_vram_allocated.value
    assert 20.0 < receipt < 30.0  # past 20 GiB free by the receipts' bound, under 1.5x
    monkeypatch.setattr(make, "_calibrated", lambda *a, **k: Figure(
        value=31.0, unit="GiB", source="estimated", method="stand-in",
        receipt=make.CALIBRATION_RECEIPT))
    p = plan(cfg)
    assert p.peak_vram_allocated.value == receipt and p.fits is None  # warned, not refused


@pytest.mark.parametrize("reach", [True, False])
def test_inkling_at_8192_warns_whether_or_not_its_rows_reach_it(reach, monkeypatch):
    """Inkling 2 Mini with max_seq_length 8192 on the RTX 4090: 512-token rows trained on this
    card, and batches pad to their longest row. With the eager attention, rows that reach the
    length or not, it warns; with the fused attention it is never refused (whether it warns is
    the plan's own figure). The mode is given to the plan, and the switch's once-a-process read
    is cleared, so no earlier test decides it."""
    from tests.test_plan_upper import _fresh_attention_setting

    _fresh_attention_setting(monkeypatch)
    monkeypatch.delenv("POROS_INKLING_ATTENTION", raising=False)
    cfg = _cfg(8192, model="thinkingmachines/Inkling-2-Mini", reach=reach)
    eager = F.run_planner("inkling2_loop", gpu=_gpu(23.5), model_config=INK, host_free_gib=56.0,
                          attention="eager")
    found = F.check(cfg, eager)
    assert found.vram is None and found.warning is not None
    fused = F.run_planner("inkling2_loop", gpu=_gpu(23.5), model_config=INK, host_free_gib=56.0,
                          attention="fused")
    found = F.check(_cfg(8192, model="thinkingmachines/Inkling-2-Mini", reach=reach), fused)
    assert found.vram is None


@pytest.mark.parametrize("name, total", [("NVIDIA RTX A5000", 23.99),
                                         ("NVIDIA A100-SXM4-40GB", 39.4)])
def test_the_calibrated_figure_says_the_card_that_measured_it_and_only_warns(name, total):
    """The calibration ran on an RTX 4090: on another card, of its size or larger, the figure is
    the same estimate, says which card measured it, and only warns."""
    card = PlanGpu(name=name, total_gib=total, free_gib=total - 0.5, source="nvidia-smi",
                   capability=(8, 6))
    plan = F.run_planner("inkling2_loop", gpu=card, model_config=INK, host_free_gib=56.0)
    cfg = _cfg(8192, model="thinkingmachines/Inkling-2-Mini")
    found = F.check(cfg, plan)
    assert found.vram is None
    f = plan(cfg).peak_vram_allocated
    assert f.receipt == make.CALIBRATION_RECEIPT and "RTX 4090" in f.method


class _Words:
    """A stand-in tokenizer: a token a whitespace-separated word; no chat template, no special
    tokens."""

    eos_token_id = None
    bos_token_id = None
    chat_template = None

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
        ids = text.split()
        return {"input_ids": ids[:max_length] if truncation and max_length else ids}


@pytest.fixture
def words(monkeypatch):
    """poros train's tokenizer from this machine, as _Words."""
    from poros.cli.commands import train as cli_train

    cli_train._proven_for.cache_clear()
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: _Words())
    yield
    cli_train._proven_for.cache_clear()


def _data_cfg(data, loop="classic", **kw):
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", dataset=str(data), **kw)
    cfg.tell_loop(loop)
    return cfg


def test_poros_train_marks_a_length_its_data_reaches(tmp_path, words):
    """poros train reads the data before the check: a length set that a row the run's builder
    keeps fills, tokenized, is reached; a limit the rows stay under is a cap. A config is reached
    only at the length proven."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands.train import _at_data_length
    from poros.plan.make import rows_reach

    short, long = tmp_path / "short.jsonl", tmp_path / "long.jsonl"
    short.write_text('{"text": "' + "word " * 100 + '"}\n')
    long.write_text('{"text": "' + "word " * 12000 + '"}\n')
    for data, want in ((short, False), (long, True)):
        at, _ = _at_data_length(_data_cfg(data, max_seq_length=8192))
        assert rows_reach(at) is want
        assert not rows_reach(at.model_copy(update={"max_seq_length": 4096}))  # not proven


def test_metadata_the_run_never_reads_proves_no_length(tmp_path, words):
    """512-token text rows beside 16,384 characters of metadata the training never reads: a 4,096
    cap is not reached (the release's placement)."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands.train import _at_data_length
    from poros.plan.make import rows_reach

    data = tmp_path / "meta.jsonl"
    data.write_text(json.dumps({"text": "word " * 512, "meta": "x" * 16384}) + "\n")
    assert not rows_reach(_at_data_length(_data_cfg(data, max_seq_length=4096))[0])


def test_a_chat_the_builder_drops_proves_no_length(tmp_path, words):
    """SFT chats: short ones, and one whose 5,000-token question leaves its answer past a 4,096
    cut, which the training builder drops (poros.data.chat_item). Only kept rows prove a length:
    the cap is not reached."""
    from poros.cli.commands.train import _at_data_length
    from poros.plan.make import rows_reach

    data = tmp_path / "chats.jsonl"
    rows = [{"messages": [{"role": "user", "content": "hi " * 20},
                          {"role": "assistant", "content": "ok " * 20}]}] * 3
    rows.append({"messages": [{"role": "user", "content": "q " * 5000},
                              {"role": "assistant", "content": "a " * 50}]})
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert not rows_reach(_at_data_length(_data_cfg(data, loop="sft", max_seq_length=4096))[0])
    kept = tmp_path / "kept.jsonl"  # a long question whose answer starts inside the cut
    kept.write_text(json.dumps({"messages": [{"role": "user", "content": "q " * 3000},
                                             {"role": "assistant", "content": "a " * 2000}]})
                    + "\n")
    assert rows_reach(_at_data_length(_data_cfg(kept, loop="sft", max_seq_length=4096))[0])


def test_the_proof_reads_the_data_as_a_stream_and_stops_at_the_first_proof(tmp_path, monkeypatch):
    """Rows are read under one budget for the whole source and tokenized one at a time, at most
    MOST_TOKENIZED of them, ending at the first row that proves the length: no row's text is held
    beyond its own turn."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.verbs import train_data

    data = tmp_path / "long.jsonl"
    data.write_text("".join(json.dumps({"text": "word " * 5000}) + "\n" for _ in range(50)))
    seen = []

    class Counting(_Words):
        def __call__(self, text, **kw):
            seen.append(len(text))
            return super().__call__(text, **kw)

    assert train_data.proven_length(str(data), tmp_path, Counting(), 4096, "classic")
    assert len(seen) == 1  # the first row proved it
    monkeypatch.setattr(train_data, "MOST_TOKENIZED", 3)
    seen.clear()
    assert not train_data.proven_length(str(data), tmp_path, Counting(), 8192, "classic")
    assert len(seen) == 3  # the budget, then no evidence


def test_no_tokenizer_here_proves_no_length(tmp_path, monkeypatch):
    """With no tokenizer on this machine nothing is proven: the length set is a cap."""
    from poros.cli.commands import train as cli_train
    from poros.plan.make import rows_reach

    cli_train._proven_for.cache_clear()
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: None)
    data = tmp_path / "long.jsonl"
    data.write_text('{"text": "' + "word " * 12000 + '"}\n')
    assert not rows_reach(cli_train._at_data_length(_data_cfg(data, max_seq_length=8192))[0])
    cli_train._proven_for.cache_clear()


def test_short_data_with_no_length_set_leaves_the_default_a_cap_for_every_later_check(
        tmp_path, words):
    """No max_seq_length set and 500-token rows: poros train plans at the data's length (here not
    proven filled: the power of two above 500), and the config it hands on (to PorosTrainer's own
    gate, at the config's default length) is a cap there: the release's path and tables."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands.train import _at_data_length, decided_back
    from poros.plan.make import rows_reach

    data = tmp_path / "short.jsonl"
    data.write_text('{"text": "' + "word " * 500 + '"}\n')
    cfg = _data_cfg(data)
    at, _ = _at_data_length(cfg)
    assert at.max_seq_length != cfg.max_seq_length and not rows_reach(at)
    F.check(at, _planner())
    decided_back(cfg, at)
    assert "max_seq_length" not in cfg.model_fields_set and not rows_reach(cfg)
    later = cfg.model_copy(deep=True)
    F.check(later, _planner())  # the trainer's own gate, at the config's own length: a cap
    assert (later.path, later.offload_embeddings_and_head, later.block_size,
            later.offload_suffix_inputs_to_cpu) == (cfg.path, cfg.offload_embeddings_and_head,
                                                   cfg.block_size, cfg.offload_suffix_inputs_to_cpu)


def test_the_gate_and_the_plan_read_one_config_at_one_length(tmp_path, words, monkeypatch):
    """poros train's gate runs the check on the config at the length it plans (the data's,
    where max_seq_length is unset) and hands the decisions back, max_seq_length left unset: the
    check and the plan never reason about two lengths."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands import train as cli_train

    seen = []
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 2500 + '"}\n')
    cfg = _data_cfg(data)
    real = F.check

    def spy(c, plan, **kw):
        seen.append(c.max_seq_length)
        return real(c, lambda x: (seen.append(x.max_seq_length), plan(x))[1], **kw)

    monkeypatch.setattr("poros.preflight.fit.check", spy)
    monkeypatch.setattr(cli_train, "_redecide", lambda *a, **k: False)
    at, _ = cli_train._at_data_length(cfg)
    try:
        cli_train._plan_gate(cfg, "qwen3_5", force=True)
    except SystemExit:
        pass
    assert set(seen) == {at.max_seq_length} and "max_seq_length" not in cfg.model_fields_set



def _told(cfg, loop=None, head=None):
    """``cfg`` as its caller tells the plan its loop (poros train) or its head (poros.Run,
    PorosTrainer)."""
    if loop is not None:
        cfg.tell_loop(loop)
    if head is not None:
        cfg.tell_head(head)
    return cfg


def test_a_recipe_run_counts_every_positions_logits_and_a_pair_as_two_rows(monkeypatch):
    """poros.Run.forward_backward (a recipe's run) with its head on the full logits
    (chunked_head: false) takes every position's logits at once, where the classic loop's head
    takes a chunk at a time; a pair recipe passes chosen and rejected together. The caller says
    which (tell_loop, tell_head); the estimate counts both (the receipts' bound is held apart
    here)."""
    monkeypatch.setattr(make, "_upper", lambda *a, **k: None)
    plan = _planner()
    kw = dict(path="sequential", block_size=1, offload_embeddings_and_head=True,
              offload_suffix_inputs_to_cpu=True)
    full = dict(kw, chunked_head=False)
    classic = plan(_told(_cfg(4096, **kw), loop="classic")).peak_vram_allocated.value
    sft = plan(_told(_cfg(4096, loop=None, **full), loop="sft")).peak_vram_allocated.value
    run = plan(_told(_cfg(4096, loop=None, **full), head="run")).peak_vram_allocated.value
    dpo = plan(_told(_cfg(4096, loop=None, **full), loop="dpo")).peak_vram_allocated.value
    logits = 4096 * 248320 * 4 / 2**30  # one row's fp32 logits
    assert sft >= classic + logits and run == sft  # the full logits over one chunk's
    assert dpo > sft + logits  # two rows a pass
    untold = plan(_cfg(4096, loop=None, **kw)).peak_vram_allocated.value
    assert untold == classic  # no caller said: the engine's own loop (PorosTrainer.train)


def test_each_caller_tells_the_plan_its_head():
    """poros train tells the loop it resolved (the classic loop: the chunked head; a recipe:
    poros.Run's, which head_choice decides), poros.Run its head ("run") and PorosTrainer the
    chunked head, each where no caller said already: never guessed from the data."""
    assert _told(_cfg(512, loop=None), loop="classic")._head == "chunked"
    assert _told(_cfg(512, loop=None), loop="dpo")._head == "run"
    run = _told(_cfg(512, loop=None), head="run")
    assert _told(run, head="chunked")._head == "run"  # poros.Run's, kept by its trainer
    assert _cfg(512, loop=None)._head is None


def test_a_bound_from_a_receipt_of_another_head_never_replaces_the_runs_own_estimate(
        monkeypatch):
    """The 27B's receipts are the classic loop's (the chunked head, one row a pass): their bound
    is no bound for a run taking every position's logits, or a pair. Where it is lower than that
    run's own estimate, the estimate stands; for the classic loop the lower of the two."""
    from poros.core.schemas import Figure

    plan = _planner()
    kw = dict(path="sequential", offload_embeddings_and_head=True)
    monkeypatch.setattr(make, "_calibrated", lambda *a, **k: None)
    # the receipts'
    bound = plan(_told(_cfg(512, loop=None, **kw), loop="classic")).peak_vram_allocated
    high = bound.value + 5.0
    monkeypatch.setattr(make, "_calibrated", lambda *a, **k: Figure(
        value=high, unit="GiB", source="estimated", method="stand-in", receipt="config.json"))
    assert (plan(_told(_cfg(512, loop=None, **kw), loop="classic")).peak_vram_allocated.value
            == bound.value)
    for told in ({"loop": "sft"}, {"loop": "dpo"}, {"head": "full"}):
        assert (plan(_told(_cfg(512, loop=None, **kw), **told)).peak_vram_allocated.value
                == high), told
    assert make._receipt_shape("qwen3.8-27b-rtx3090-oasst1") == ("chunked", False)
    assert make._receipt_shape("recipe-prefer-rtx4090") == ("full", True)
    assert make._receipt_shape("recipe-big-72b-fast-rtx4090") == ("full", False)


def test_saved_inputs_in_host_ram_count_in_the_host_estimate_and_only_warn(monkeypatch):
    """No receipt sizes the run's host RAM: the frozen layers are the floor the release refuses
    on, and the saved inputs in host RAM (64 x 4,096 x 5,120 x 4 B at block 1) go on top of it as
    an estimate, which warns and never refuses."""
    from poros.plan import cells

    monkeypatch.setattr(cells, "here", lambda gpu=None: [])
    plan = F.run_planner("qwen3_5", gpu=_gpu(), model_config=Q27, host_free_gib=15.0)
    kw = dict(path="sequential", block_size=1, offload_embeddings_and_head=True)
    on_gpu = plan(_cfg(4096, **kw))
    held = plan(_cfg(4096, offload_suffix_inputs_to_cpu=True, **kw))
    assert on_gpu.peak_host_ram.value is None and on_gpu.host_fits is not False
    parked = 64 * 4096 * 5120 * 4 / 2**30
    assert held.peak_host_ram.value >= parked and held.peak_host_ram.source == "estimated"
    assert held.host_fits is None and held.host_floor_gib is None  # past 15 GiB: it warns
    assert any("saved block inputs" in w for w in held.warnings)
    cfg = _cfg(4096, offload_suffix_inputs_to_cpu=True, **kw)
    assert F.check(cfg, plan).host is None


def test_a_measured_host_figure_of_a_run_with_its_inputs_in_host_ram_is_not_added_to(
        monkeypatch):
    """A request that matches a receipt of a run that kept its saved inputs in host RAM reads
    that run's measured host RAM, which holds them already: nothing is added on top."""
    import copy

    from poros.plan import cells
    from poros.plan.receipts import Request

    cfg = _cfg(4096, path="sequential", block_size=1, offload_embeddings_and_head=True,
               offload_suffix_inputs_to_cpu=True)
    probe = cfg.model_copy()
    probe.apply_cuda_defaults(Q27)
    key = {k: v for k, v in vars(Request.of(probe, "dense", silu_experts=True, triton=True,
                                             cap=(8, 9))).items()}
    key["gpu"] = "NVIDIA GeForce RTX 4090"
    base = copy.deepcopy(next(c for c in cells.CELLS if c["id"] == "qwen3.8-27b-rtx3090-oasst1"))
    base.update(id="host-inputs-run", key=key)
    base["fields"]["peak_host_ram"]["value"] = 30.0
    monkeypatch.setattr(cells, "here", lambda gpu=None: [base])
    p = _planner()(cfg)
    assert p.peak_host_ram.source == "measured" and p.peak_host_ram.value == 30.0


@pytest.mark.parametrize("tables", [{}, {"offload_embeddings_and_head": True}])
def test_the_saved_inputs_move_before_block_size_does(tables):
    """14 GiB free at 4,096: sequential with the tables in host RAM leaves less than the
    headroom (12.7 GiB), with the saved inputs in host RAM too it leaves it (11.6). The inputs
    move, block_size stays, nothing warns -- with the tables left to decide or set."""
    cfg = _cfg(4096, **tables)
    found = F.check(cfg, _planner(free=14.0))
    assert cfg.path == "sequential" and cfg.offload_suffix_inputs_to_cpu is True
    assert cfg.block_size is None and found.block is None and found.warning is None
    # it fit with them on the GPU (12.7 GiB of 14): the headroom moved them, and says so
    assert cfg.inputs_reason == F.INPUTS_HEADROOM_REASON.format(gib=2.4)
    assert "past this GPU's memory" not in cfg.inputs_reason


def test_the_looped_estimate_is_held_to_the_looped_model_it_measured(monkeypatch):
    """The looped fit is Inkling 2 Mini's: a looped model whose type is not in
    LOOPED_MODEL_TYPES gets no calibrated figure (and so no refusal from it). Here Inkling itself
    stands in for another looped type, by taking it off the list."""
    plan = _planner(model_type="inkling2_loop", config=INK)
    model = "thinkingmachines/Inkling-2-Mini"
    assert plan(_cfg(8192, model=model)).peak_vram_allocated.receipt == make.CALIBRATION_RECEIPT
    monkeypatch.setattr(make, "LOOPED_MODEL_TYPES", ())
    p = plan(_cfg(8192, model=model))
    assert p.peak_vram_allocated.receipt != make.CALIBRATION_RECEIPT and p.fits is not False


def test_the_refusals_advice_names_only_settings_the_check_does_not_refuse():
    """What a refusal names must itself pass: never a setting whose plan is short of host RAM,
    has no figure, or changes a path you set."""
    from types import SimpleNamespace

    gpu = SimpleNamespace(free_gib=10.0, total_gib=24.0, unified=False, name="card")

    def plan(c):
        short = c.max_seq_length <= 2048  # the shorter length fits the card ...
        host = c.max_seq_length != 2048  # ... but 2,048 is past the host RAM
        unsized = c.max_seq_length == 1024  # and 1,024 has no figure
        value = None if unsized else (5.0 if short else 30.0)
        return SimpleNamespace(entry="dense", fits=None, gpu=gpu, path=c.path or "efficient",
                               path_reason=None, host_fits=None if host else False, bound=None,
                               peak_vram_allocated=SimpleNamespace(value=value,
                                                                   source="estimated"),
                               peak_vram_reserved=SimpleNamespace(value=None))

    said = F.what_would_fit(_cfg(4096, block_size=1, path="efficient"), plan)
    assert "max_seq_length: 512" in said and "2048" not in said and "1024" not in said


def test_a_reserved_bound_comes_down_by_the_tables_as_they_are():
    """A receipt's reserved peak bounds the same run with its tables in host RAM by that peak
    less the tables (plus the head's copy): the allocator's rounding on bytes added is never
    applied to bytes moved off the GPU, which would put the bound under the run."""
    from poros.plan.configs import read_model_config
    from poros.plan.estimate import _sizes

    mc = read_model_config("Qwen/Qwen2.5-7B", None)
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    plan = F.run_planner("qwen2", gpu=PlanGpu(name="RTX 4090", total_gib=23.99, free_gib=23.5,
                                              source="nvidia-smi"),
                         model_config=mc, host_free_gib=56.0)
    kw = dict(model_name_or_path="Qwen/Qwen2.5-7B", dataset="synthetic", max_seq_length=512,
              lora_dropout=0.05, fused_compute=False, nf4_load_strategy="block_streamed")
    on = plan(PorosConfig(**kw, offload_embeddings_and_head=False))
    off = plan(PorosConfig(**kw, offload_embeddings_and_head=True))
    s = _sizes(mc)
    moved = (s.tables - s.vocab * s.h * 4) / 2**30  # the tables less the head's device copy
    import re

    assert on.peak_vram_reserved.value is not None and off.peak_vram_reserved.value is not None
    grown = float(re.search(r"\+ (-?[0-9.]+) GiB for tables", off.peak_vram_reserved.method)[1])
    assert grown == pytest.approx(-moved, abs=0.01)  # the tables as they are, not 1.1 x them


@pytest.mark.parametrize("model, model_type, config, short_host", [
    ("Qwen/Qwen3.8-27B", "qwen3_5", Q27, None),
    # the release never trained Inkling 2 Mini (it was not validated): validated now, its plan's
    # host figure (about 23.4 GiB, from config.json; its runs measured more) is past a 16 GiB
    # host, so that host is refused before the download, for the host RAM alone
    ("thinkingmachines/Inkling-2-Mini", "inkling2_loop", INK, 16.0)])
def test_the_long_row_check_refuses_nothing_the_release_did_not(model, model_type, config,
                                                                 short_host, monkeypatch):
    """The 27B and the looped decoder at 512 to 131,072 tokens, on 8, 12, 16 and 24 GiB cards and
    16 or 128 GiB of host RAM, planned at a cap (a Python caller) and at a length the rows reach
    (poros train with its data read): the release (b7df188e1) refuses none of these cells, for the
    GPU or the host RAM, and neither does the check. What it computes places and warns. A model
    the release did not train (``short_host``) is refused on that host for its host RAM alone,
    and on a host that holds its need, nowhere."""
    from poros.core.card import named_card
    from poros.core.errors import PorosHostRamError
    from tests.test_plan_upper import _fresh_attention_setting

    # the looped decoder's attention undecided, as a Python caller plans it: no earlier test's
    # once-a-process read of POROS_INKLING_ATTENTION decides it
    _fresh_attention_setting(monkeypatch)
    monkeypatch.delenv("POROS_INKLING_ATTENTION", raising=False)
    for card in ("8GB", "12GB", "16GB", "24GB"):
        gpu = named_card(card)[1]
        for host in (16.0, 128.0):
            plan = F.run_planner(model_type, gpu=gpu, model_config=config, host_free_gib=host)
            for length in (512 * 2**i for i in range(9)):
                for reach in (False, True):
                    cfg = _cfg(length, model=model, reach=reach, deterministic=True)
                    found = F.check(cfg, plan)
                    where = (card, host, length, reach)
                    assert found.vram is None, where
                    if host == short_host:
                        assert isinstance(found.host, PorosHostRamError), where
                        assert f"more host RAM than the {host} GiB available" in str(found.host)
                    else:
                        assert found.host is None, where


def test_a_cap_on_a_block_major_path_keeps_the_release_block_and_warns_once():
    """The 27B at max_seq_length 4,096 with 12 GiB free, planned at a cap (no data read): the
    release's efficient path with the tables on the GPU, block_size kept (a smaller block costs
    about 65% an update there, measured), nothing moved, and one warning naming the cap and what
    the check would set for rows that reach it."""
    cap = _cfg(4096, reach=False)
    found = F.check(cap, _planner(free=12.0))
    assert (cap.path, cap.offload_embeddings_and_head) == (None, False)  # as b7df188e1
    assert cap.block_size is None and cap.offload_suffix_inputs_to_cpu is False
    assert found.block is None and found.inputs is None and not cap.block_size_reason
    for setting in ("offload_embeddings_and_head: true", "path: sequential",
                    "offload_suffix_inputs_to_cpu: true", "block_size: 1"):
        assert setting in found.cap
    assert "4,096" in found.cap


def test_a_cap_on_the_sequential_loop_may_still_lower_the_block_and_says_so():
    """A cap the release puts on the sequential loop (LoRA dropout with preserve_rng_state
    false: block-major cannot follow it): the saved inputs move and block_size is lowered, the
    cheap steps there, each reason naming the cap and the setting that keeps the release's
    placement."""
    cap = _cfg(4096, reach=False, lora_dropout=0.05, preserve_rng_state=False)
    found = F.check(cap, _planner(free=12.0))
    assert found.p.path == "sequential" and cap.block_size == 1
    assert cap.offload_suffix_inputs_to_cpu is True
    assert "set block_size: 4 to keep the default placement" in cap.block_size_reason
    assert "set offload_suffix_inputs_to_cpu: false" in cap.inputs_reason
    assert "set block_size: 4" in found.cap


def test_a_run_whose_rows_reach_the_length_takes_the_calibrated_placement():
    """The lcv case: the 27B at 4,096 with 12 GiB free, rows that reach the length: sequential,
    the tables and the saved inputs in host RAM, block 1, and no cap words."""
    reached = _cfg(4096)
    found = F.check(reached, _planner(free=12.0))
    assert (reached.path, reached.offload_embeddings_and_head) == ("sequential", True)
    assert reached.offload_suffix_inputs_to_cpu is True and reached.block_size == 1
    assert found.cap is None and "cap" not in reached.block_size_reason


def test_a_pair_a_pass_is_one_row_count_for_the_estimate_the_attention_and_the_run():
    """A pair recipe poros train resolved from the data (recipe left "auto"): chosen and rejected
    pass together, two rows. The run's own attention choice, the plan's, and the estimate's rows
    all read that count: at 6,144 tokens on a 24 GB card two rows' scores take the
    memory-efficient kernel where one row's would not."""
    from poros.core.compute import attention_choice, pass_rows

    cfg = _told(_cfg(6144, loop=None), loop="dpo")
    assert cfg.recipe == "auto" and pass_rows(cfg) == 2
    run = attention_choice(cfg, heads=24, total_bytes=int(23.52 * 2**30))  # as the run asks
    assert run.kernel == "efficient"
    assert make.math_attention_runs(cfg, Q27, _gpu()) is False  # the plan, the same choice


def test_a_pairs_saved_inputs_in_host_ram_count_both_rows():
    """The sequential loop parks every block's input for each row a pass holds: a pair parks
    chosen and rejected, twice one row's bytes (64 blocks x 4,096 x 5,120 x 4 B a row at
    block 1)."""
    plan = _planner()
    kw = dict(path="sequential", block_size=1, offload_embeddings_and_head=True,
              offload_suffix_inputs_to_cpu=True)
    one = plan(_told(_cfg(4096, loop=None, **kw), loop="sft")).peak_host_ram
    two = plan(_told(_cfg(4096, loop=None, **kw), loop="dpo")).peak_host_ram
    row = 64 * 4096 * 5120 * 4 / 2**30
    assert two.value - one.value == pytest.approx(row, abs=0.2)
    assert f"+ {2 * row:.2f} GiB of saved block inputs" in two.method


@pytest.mark.parametrize("told", [True, False])
def test_poros_train_reads_the_recipe_and_its_data_once_a_check(tmp_path, monkeypatch, told):
    """The check plans dozens of placements; the loop (told by poros train, else resolved once)
    and the data's row count are read once for all of them, never once a placement trial."""
    from poros import data, recipes
    from poros.cli.commands.train import _as_it_runs_for

    chats = tmp_path / "chats.jsonl"
    chats.write_text('{"messages": [{"role": "user", "content": "hi"}, '
                     '{"role": "assistant", "content": "hello"}]}\n')
    reads = {"choose": 0, "rows": 0}
    choose, rows = recipes.choose, data._rows
    from poros.cli.commands import train as cli_train

    cli_train._rows_in.cache_clear()
    cli_train._held_for.cache_clear()

    def counted(name, fn):
        def wrapped(*a, **k):
            reads[name] += 1
            return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(recipes, "choose", counted("choose", choose))
    monkeypatch.setattr(data, "_rows", counted("rows", rows))
    cfg = _cfg(4096, loop="sft" if told else None, dataset=str(chats))
    found = F.check(cfg, _planner(free=12.0), as_runs=_as_it_runs_for(cfg))
    assert found.vram is None  # many placements were planned
    # the data's rows parsed once for the count (and once by recipes.choose, where it reads the
    # data's shape itself)
    assert reads == {"choose": 0 if told else 1, "rows": 1 if told else 2}


def test_a_receipt_is_matched_on_the_attention_kernel_and_the_loss_its_run_took(monkeypatch):
    """A receipt measured one attention kernel and one loss: a run that resolves another (a
    toggled memory_efficient_attention, or chunked_softcap_loss) never borrows its measured peak.
    A receipt that names neither ran the math backend and, but for the looped decoder's chunked
    loss, the full logits: it keeps matching the runs it matched."""
    import copy

    from poros.plan import cells
    from poros.plan.receipts import Request, _key_value

    cfg = _cfg(512, path="sequential", offload_embeddings_and_head=True)
    probe = cfg.model_copy()
    probe.apply_cuda_defaults(Q27)
    key = dict(vars(Request.of(probe, "dense", silu_experts=True, triton=True, cap=(8, 9))))
    key["gpu"] = "NVIDIA GeForce RTX 4090"
    legacy = {k: v for k, v in key.items() if k not in ("attention", "loss")}
    assert _key_value(legacy, "attention") == "math" and _key_value(legacy, "loss") == "full"
    assert _key_value({"model": "thinkingmachines/Inkling-2-Mini"}, "loss") == "chunked"
    base = copy.deepcopy(next(c for c in cells.CELLS if c["id"] == "qwen3.8-27b-rtx3090-oasst1"))
    base.update(id="this-config", key=legacy)
    base["fields"]["peak_vram_allocated"]["value"] = 7.5
    monkeypatch.setattr(cells, "here", lambda gpu=None: [base])
    plan = _planner()
    assert plan(cfg).peak_vram_allocated.source == "measured"  # math, as the legacy receipt ran
    other = _cfg(512, path="sequential", offload_embeddings_and_head=True,
                 memory_efficient_attention=True)
    assert plan(other).peak_vram_allocated.source != "measured"  # the efficient kernel: not it
    # an efficient-kernel receipt never matches, nor bounds, a run on the math backend
    base["key"] = {**legacy, "attention": "efficient"}
    assert plan(cfg).peak_vram_allocated.source != "measured"
    assert plan(other).peak_vram_allocated.source == "measured"


def test_a_cap_with_no_figure_for_the_tables_in_host_ram_decides_them_as_the_release():
    """No config.json, so nothing sizes the tables in host RAM, and a measured run with them on
    the GPU is past the card, at a cap (no data read). The tables go where b7df188e1 put them, on
    its figures (here: host RAM, the path left as it was), and nothing refuses."""
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=5.0,
                  source="nvidia-smi", capability=(8, 9))
    plan = F.run_planner("qwen2", gpu=gpu, model_config=None, host_free_gib=100.0)
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-7B-Instruct", dataset="synthetic",
                      max_seq_length=1024, lora_dropout=0.0)
    found = F.check(cfg, plan)
    assert found.vram is None and cfg.offload_embeddings_and_head is True and cfg.path is None


@pytest.mark.parametrize("efficient", [False, True])
def test_the_rtx4090_05b_peft_fast_cell_matches_only_a_run_of_its_own_attention(efficient):
    """qwen2.5-0.5b-rtx4090-oasst1-peft-fast-1x8 ran the math attention backend. The same config
    with memory_efficient_attention forced on resolves the efficient kernel: never that
    receipt's measured peak; left alone, it reads it."""
    from poros.core.arch_registry import registry_type
    from poros.plan import cells
    from poros.plan.configs import read_model_config, shipped_config

    cell = next(c for c in cells.CELLS if c["id"] == "qwen2.5-0.5b-rtx4090-oasst1-peft-fast-1x8")
    k = cell["key"]
    mc = shipped_config(k["model"]) or read_model_config(k["model"])
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    gpu = PlanGpu(name="RTX 4090", total_gib=23.99, free_gib=23.5, source="nvidia-smi")
    plan = F.run_planner(registry_type(mc), gpu=gpu, model_config=mc, host_free_gib=56.0)
    cfg = PorosConfig(model_name_or_path=k["model"], dataset="synthetic", max_seq_length=512,
                      lora_dropout=0.05, path="fast", fused_compute=False,
                      nf4_load_strategy="block_streamed", offload_embeddings_and_head=False,
                      **({"memory_efficient_attention": True} if efficient else {}))
    p = plan(cfg).peak_vram_allocated
    measured = cell["fields"]["peak_vram_allocated"]["value"]
    if efficient:
        assert p.source != "measured"
    else:
        assert p.source == "measured" and p.value == measured


def test_the_full_logits_head_sizes_every_rows_logits_with_its_transients():
    """A run that takes the full [rows x tokens, vocabulary] logits (poros.Run's route where its
    caller says "full", chunked_head false on the loss branch): the 27B at 8,192 tokens holds
    one pass's fp32 logits, 7.58 GiB, with their log-softmax and its gradient, three such
    tensors; the chunked head never more than its chunks and the hidden state's gradient."""
    from poros.plan.estimate import _head_bytes, _sizes

    s = _sizes(Q27)
    one = 8192 * 248320 * 4
    assert one / 2**30 == pytest.approx(7.58, abs=0.01)
    assert _head_bytes(s, 1, 8192, fused=False) == 3 * one
    assert _head_bytes(s, 2, 8192, fused=False) == 6 * one  # a pair: both rows
    assert _head_bytes(s, 1, 8192, fused=True) < one
    plan = _planner()
    kw = dict(path="sequential", block_size=1, offload_embeddings_and_head=True,
              offload_suffix_inputs_to_cpu=True)
    full = plan(_told(_cfg(8192, loop=None, **kw), head="full")).peak_vram_allocated.value
    assert full >= 3 * one / 2**30


def _cell_05b(free_gib, host_gib, **settings):
    """The RTX 4090's Qwen2.5-0.5B PEFT fast 1 x 8 cell as a Python caller gives it (a cap), on a
    4090 with ``free_gib`` free and ``host_gib`` of host RAM: (its config, its planner)."""
    from poros.core.arch_registry import registry_type
    from poros.plan.configs import read_model_config, shipped_config

    mc = shipped_config("Qwen/Qwen2.5-0.5B") or read_model_config("Qwen/Qwen2.5-0.5B")
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    gpu = PlanGpu(name="RTX 4090", total_gib=23.99, free_gib=free_gib, source="nvidia-smi")
    plan = F.run_planner(registry_type(mc), gpu=gpu, model_config=mc, host_free_gib=host_gib)
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen2.5-0.5B", dataset="synthetic",
                      max_seq_length=512, lora_dropout=0.05, path="fast", fused_compute=False,
                      nf4_load_strategy="block_streamed", **settings)
    return cfg, plan


def test_a_setting_the_release_planned_as_unknown_refuses_nothing_it_did_not():
    """The 0.5B fast cell at block 4 with offload_suffix_inputs_to_cpu set (which fast ignores)
    and 2 GiB of host RAM free: b7df188e1 matched no receipt at that setting and its NF4 floor
    fits, so it refused nothing; the check refuses nothing either, whatever its own figures."""
    cfg, plan = _cell_05b(23.5, 2.0, block_size=4, offload_suffix_inputs_to_cpu=True)
    found = F.check(cfg, plan)
    assert found.host is None and found.vram is None


def test_a_release_refusal_stands_through_every_placement_trial():
    """The same cell with its tables fixed on the GPU, 1.6 GiB of VRAM free and block_size
    unset, at a cap: b7df188e1 refuses on the measured 1.671 GiB peak. A smaller block whose
    figure is only an estimate may be tried; the refusal stands."""
    cfg, plan = _cell_05b(1.6, 60.0, offload_embeddings_and_head=False)
    found = F.check(cfg, plan)
    assert found.vram is not None and found.vram.code == "E_OOM_PREDICTED"


def test_a_pair_run_never_reads_a_one_row_receipt_as_its_own_measurement():
    """qwen3.8-27b-rtx3090-oasst1 measured the classic loop, one row a pass. A DPO run with the
    same settings passes chosen and rejected together, through poros.Run's full logits: that
    receipt is not its measured peak (an exact match needs the same head and rows a pass)."""
    from poros.core.card import named_card
    from poros.plan import cells

    k = next(c["key"] for c in cells.CELLS if c["id"] == "qwen3.8-27b-rtx3090-oasst1")
    _, gpu = named_card(k["gpu"])
    plan = F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=60.0)

    def run(loop):
        cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                          per_device_batch_size=k["batch"],
                          gradient_accumulation_steps=k["grad_accum"], lora_rank=k["lora_rank"],
                          lora_dropout=k["lora_dropout"], block_size=k["block_size"],
                          fused_compute=False, nf4_load_strategy=k["load_strategy"],
                          dataset="synthetic", path="sequential")
        cfg.tell_loop(loop)
        return plan(cfg).peak_vram_allocated

    assert run("classic").source == "measured"
    pair = run("dpo")
    assert pair.source != "measured" and pair.value != 14.189


def test_a_receipt_bounds_and_is_bounded_only_by_runs_that_hold_no_less():
    """The hard bound (receipts._holds_no_more) and the upper bound order the attention kernel,
    the loss, the head and a pair as they hold memory: the math backend over a leaner kernel, the
    full logits over the chunked loss and head, a pair over one row. A legacy key (math, full
    loss, the fused compute's chunked head, one row) keeps matching what it matched."""
    from poros.plan.receipts import _key_value, holds_no_less

    legacy = {"fused_compute": True, "entry": "dense", "model": "Qwen/Qwen2.5-0.5B"}
    assert [_key_value(legacy, f) for f in ("attention", "loss", "head", "pair")] == [
        "math", "full", "chunked", False]
    efficient = {**legacy, "attention": "efficient"}
    assert holds_no_less(legacy, efficient) and not holds_no_less(efficient, legacy)
    chunked = {**legacy, "loss": "chunked"}
    assert holds_no_less(legacy, chunked) and not holds_no_less(chunked, legacy)
    full = {**legacy, "head": "full"}
    assert holds_no_less(full, legacy) and not holds_no_less(legacy, full)
    pair = {**full, "pair": True}
    assert holds_no_less(pair, full) and not holds_no_less(full, pair)
    # an upper bound sizes the head and the pair from config.json: only the kernels order it
    assert holds_no_less(legacy, pair, shape=False)


def test_forcing_the_efficient_kernel_never_takes_the_math_receipts_peak_as_a_floor():
    """The 0.5B fast cell, block 4 fixed, 1.6 GiB free, efficient attention forced: the math
    kernel's receipt (1.671 GiB measured) is no lower bound of a leaner run, so its plan never
    refuses on it."""
    cfg, plan = _cell_05b(1.6, 60.0, block_size=4, offload_embeddings_and_head=False,
                          memory_efficient_attention=True)
    p = plan(cfg)
    assert p.fits is not False and p.peak_vram_allocated.source != "measured"


def test_a_reached_run_lifts_a_release_refusal_only_where_its_placement_fits():
    """The 72B at 1,024 reached rows with 11.5 GiB free and 16 GiB of host RAM: b7df188e1
    refuses (a run no larger peaked past it). The check's own placement is still past the card,
    so the refusal stands; it is lifted only where the check places the run within the card."""
    from poros.plan.configs import shipped_config

    mc = shipped_config("Qwen/Qwen2.5-72B-Instruct")
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    gpu = _gpu(11.5)
    plan = F.run_planner("qwen2", gpu=gpu, model_config=mc, host_free_gib=16.0)
    found = F.check(_cfg(1024, model="Qwen/Qwen2.5-72B-Instruct"), plan)
    assert found.vram is not None and found.host is not None


def test_a_cap_warning_is_said_once_and_never_as_a_gpu_warning():
    """At a cap where the check lowered the block on the sequential loop and the lowered
    placement leaves the headroom: the cap's one warning, apart from the GPU's (which is none):
    the gate says it once, and poros train prints no "may not fit"."""
    cap = _cfg(4096, reach=False, lora_dropout=0.05, preserve_rng_state=False)
    found = F.check(cap, _planner(free=12.0))
    assert found.cap is not None
    assert found.warning is None or found.cap not in found.warning
    said = []
    import poros.preflight.fit as fit_module

    orig = fit_module.check
    try:
        fit_module.check = lambda c, plan, **k: found
        fit_module.gate(cap, "qwen3_5", Q27, say=lambda *a: said.append(a[0] % a[1:]),
                        check_fit=True)
    finally:
        fit_module.check = orig
    assert sum(found.cap in s for s in said) == 1


def test_a_host_ram_estimate_past_what_is_free_is_said_at_the_gate():
    """The 27B at 4,096, sequential, block 1, tables and saved inputs in host RAM set, with 15
    GiB of host RAM free: the plan's estimate with the parked inputs is past it. The VRAM fits;
    the host warning still reaches the run (no planned figure in it)."""
    plan = F.run_planner("qwen3_5", gpu=_gpu(), model_config=Q27, host_free_gib=15.0)
    cfg = _cfg(4096, path="sequential", block_size=1, offload_embeddings_and_head=True,
               offload_suffix_inputs_to_cpu=True)
    found = F.check(cfg, plan)
    assert found.host is None and found.host_warning is not None
    assert "15.0 GiB" in found.host_warning and "may run out of host RAM" in found.host_warning


@pytest.mark.parametrize("reach", [True, False])
def test_a_first_run_decides_again_once_its_tokenizer_is_here(tmp_path, monkeypatch, reach):
    """A model never used on this machine: no tokenizer before its download, so the gate plans a
    cap (the release's placement) and hands the run a decision to take at its own load. There,
    from the files the load fetches, where the rows now prove the length the run takes the
    placement for rows that long (the lcv case: 27B, 4,096, 12 GiB free), each reason saying
    so; where they do not, nothing changes."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands import train as cli_train

    cli_train._proven_for.cache_clear()
    monkeypatch.setattr(cli_train, "_tokenizer_here", _in_a_folder(_Words()))
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * (5000 if reach else 1000) + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_dropout=0.0,
                    gradient_accumulation_steps=8)
    asked = cfg.model_copy(deep=True)
    plan = _planner(free=12.0)
    at, _ = cli_train._at_data_length(cfg)
    F.check(at, plan)  # the gate: no tokenizer yet, a cap
    cli_train.decided_back(cfg, at)
    assert cfg.path is None and cfg.block_size is None
    assert cli_train._redecide(cfg, asked, plan, snapshot=str(snapshot)) is reach
    if reach:
        assert (cfg.path, cfg.offload_embeddings_and_head) == ("sequential", True)
        assert cfg.offload_suffix_inputs_to_cpu is True and cfg.block_size == 1
        assert cli_train.REDECIDED in cfg.block_size_reason
    else:
        assert cfg.path is None and cfg.block_size is None
    cli_train._proven_for.cache_clear()


def test_the_gate_fetches_nothing_and_hands_the_decision_to_the_load(tmp_path, monkeypatch):
    """poros train's gate fetches no file: where it had no evidence it returns the decision to
    take at the run's own load (train_cmd calls it inside the load, after the disk's refusal and
    a finished resume's return), so a refused or finished run downloads nothing."""
    from poros.cli.commands import train as cli_train

    fetches = []
    cli_train._proven_for.cache_clear()
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: None)
    monkeypatch.setattr(cli_train, "_loaders_snapshot", lambda cfg: fetches.append(cfg))
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: Q27)
    monkeypatch.setattr("poros.preflight.fit.planner_here",
                        lambda *a, **k: _planner(free=23.5))
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096)
    redecide = cli_train._plan_gate(cfg, "qwen3_5", force=True)
    assert callable(redecide) and fetches == []
    cli_train._proven_for.cache_clear()


def test_the_streamed_loader_fetches_a_hub_snapshot_once(monkeypatch, loaders_snapshot):
    """The decision at the load and the load itself read one fetch of the model's files: the
    loader's own (one Hub request, as a first run made before)."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    import huggingface_hub

    from poros.train import streamed_load

    monkeypatch.setattr(streamed_load, "_fetched", loaders_snapshot["real"])  # the loader's own

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda name, **k: calls.append(name) or "/snapshot")
    monkeypatch.setattr("poros.plan.configs.weights_on_hub", lambda *a, **k: None)
    with streamed_load.load_attempt("org/model-x") as attempt:
        assert streamed_load.prefetch("org/model-x") == "/snapshot"  # the decision at the load
        with streamed_load.load_attempt("org/model-x") as joined:  # the trainer's load joins it
            assert joined is attempt
            assert streamed_load._resolve_checkpoint_dir("org/model-x") == "/snapshot"
    assert calls == ["org/model-x"] and attempt.snapshot == "/snapshot"
    assert streamed_load._ATTEMPT.get() is None  # nothing of it outlives it
    streamed_load._resolve_checkpoint_dir("org/model-x")  # a later load fetches its own
    assert calls == ["org/model-x", "org/model-x"]


def test_a_folder_of_data_proves_as_training_reads_it(tmp_path):
    """A dataset given as a folder (train.jsonl inside): the proof reads the files training
    expands it to, under one budget."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.verbs import train_data

    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "train.jsonl").write_text('{"text": "' + "word " * 5000 + '"}\n')
    assert train_data.proven_length(str(folder), tmp_path, _Words(), 4096, "classic")
    assert not train_data.proven_length(str(folder), tmp_path, _Words(), 8192, "classic")


@pytest.mark.parametrize("held_long", [True, False])
def test_a_witness_is_a_row_the_run_trains_on(tmp_path, monkeypatch, held_long):
    """A recipe run that holds a row out (eval_rows 1, by seed): the gate proves nothing (which
    row the split takes is the run's own); at the load, from the data it built and split as the
    run splits it, the length is reached only where a row it trains on fills it."""
    import random

    from poros import data as pdata
    from poros.cli.commands import train as cli_train

    rows = [{"text": "short " * 30} for _ in range(60)]
    picked = random.Random(0).sample(range(60), 1)[0]  # the row the run's split holds out
    long_at = picked if held_long else (picked + 1) % 60
    rows[long_at] = {"text": "word " * 5000}
    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = _data_cfg(data, loop="sft", max_seq_length=4096, eval_rows=1, eval_split=0.0, seed=0)
    assert cli_train._holds_out(cfg) and cli_train._proven(cfg, 4096) is None
    built = (_Words(), pdata.text(str(data), _Words(), length=4096, batch_size=8, seed=0), None)
    asked = cfg.model_copy(deep=True)
    assert cli_train._redecide(cfg, asked, _planner(free=12.0), built) is (not held_long)


def test_a_cell_stands_for_the_recipes_it_recorded():
    """A certification cell names the recipes whose runs it holds (host "recipes"): it stands for
    either a pair or one row only where those mix; one that names none stands for its own
    recipe's shape (support: one row), never for a pair recipe that merely exists."""
    from poros.plan.cells import _recipe_shape

    alone = {"id": "recipe-support-rtx5090", "key": {}, "host": {}}
    shared = {"id": "recipe-prefer-rtx5090", "key": {},
              "host": {"recipes": "prefer, support, voice"}}
    _recipe_shape([alone, shared])
    assert alone["key"] == {"head": "full", "pair": False}
    assert shared["key"] == {"head": "full", "pair": "any"}


def test_a_receipts_head_reads_the_cap_the_run_itself_read():
    """A model whose config.json neither this machine's cache nor Poros's shipped facts hold:
    where a plan read the run's own config.json, its soft cap keys that model's receipts' head
    (the full logits), never the chunked default."""
    from poros.plan.receipts import _key_value, note_capped

    key = {"model": "org/capped-model", "fused_compute": True, "entry": "dense"}
    assert _key_value(key, "head") == "chunked"
    note_capped("org/capped-model", True)
    assert _key_value(key, "head") == "full"


def test_an_moe_cap_keeps_the_release_refusal():
    """OLMoE's sequential reference-compute 512-token 1 x 8 cell on a 3090 Ti with 3.7 GiB free,
    as a DPO run at a cap: b7df188e1 refuses on its 3.765 GiB measured peak. A pair a pass keeps
    that measurement from matching the run's own key, but the verdict is the release's, for an
    MoE family as for a dense one."""
    gpu = PlanGpu(name="NVIDIA GeForce RTX 3090 Ti", total_gib=23.99, free_gib=3.7,
                  source="nvidia-smi", capability=(8, 6))
    plan = F.run_planner("olmoe", gpu=gpu, model_config=None, host_free_gib=64.0)
    # the default targets too, with no config.json to size the adapters beside the experts: the
    # experts alone's measured peak stays a floor, so the refusal stands
    for targets in ("experts", None):
        cfg = PorosConfig(model_name_or_path="allenai/OLMoE-1B-7B-0924", max_seq_length=512,
                          lora_dropout=0.0, gradient_accumulation_steps=8, dataset="synthetic",
                          path="sequential", moe_expert_compute="reference",
                          lora_target_modules=targets)
        cfg.tell_loop("dpo")
        assert F.check(cfg, plan).vram is not None, targets


def test_a_reached_run_lifts_nothing_where_its_own_fit_is_unknown():
    """The 0.5B PEFT fast 1 x 8 cell with reached 512-token DPO rows, its tables fixed on the
    GPU, 1.7 GiB of VRAM and 2 GiB of host RAM free: b7df188e1 refuses on its 2.94 GiB host
    RAM. The run's own host figure is unknown (no receipt of its shape) and its GPU estimate is
    past the free VRAM: unknown is no fit, so the refusal stands."""
    cfg, plan = _cell_05b(1.7, 2.0, block_size=4, offload_embeddings_and_head=False)
    cfg.tell_loop("dpo")
    cfg._reached_length = 512
    found = F.check(cfg, plan)
    assert found.host is not None or found.vram is not None


def test_the_train_card_tells_its_plan_the_loop_the_run_trains():
    """The CLI train card plans a synthetic config at the run's settings: told the loop poros
    train resolved, a DPO card at the 27B RTX 3090 classic cell's settings never shows that
    classic run's 14.189 GiB as measured; the classic loop's card does."""
    from poros.cli.context import Context
    from poros.cli.verbs import shared
    from poros.core.card import named_card

    ctx = Context(fixed_gpu=named_card("NVIDIA GeForce RTX 3090")[1], fixed_cached=frozenset())
    said = {"path": "sequential", "fused_compute": False, "nf4_load_strategy": "block_streamed",
            "block_size": 4}

    def card(loop):
        return shared.plan_for("Qwen/Qwen3.8-27B", ctx, seq_len=512, dropout=0.05,
                               model_type="qwen3_5", path_settings=said,
                               loop=loop).peak_vram_allocated

    assert card("classic").source == "measured" and card("classic").value == 14.189
    assert card("dpo").source != "measured"


def test_a_recipe_set_with_no_head_told_takes_the_full_logits():
    """recipe: dpo set on a config no caller told (a direct plan, PorosTrainer): poros.Run's
    route and its head (as head_choice decides it), and two rows a pass; never the classic
    loop's chunked head."""
    plain = _cfg(4096, loop=None, path="sequential", offload_embeddings_and_head=True)
    dpo = _cfg(4096, loop=None, path="sequential", offload_embeddings_and_head=True,
               recipe="dpo")
    told = _told(_cfg(4096, loop=None, path="sequential", offload_embeddings_and_head=True),
                 loop="dpo")
    assert make._head_of(plain) == "chunked" and make._head_of(dpo) == "run"
    assert make._run_shape(dpo, Q27, _gpu()) == make._run_shape(told, Q27, _gpu())
    assert make._run_shape(dpo, Q27, _gpu())[1] is True
    plan = _planner()
    assert plan(dpo).peak_vram_allocated.value == plan(told).peak_vram_allocated.value


def test_a_legacy_receipt_of_a_soft_capped_head_keys_the_full_logits(tmp_path):
    """A fused-compute receipt of a model whose logits are soft-capped (final_logit_softcapping)
    took the full logits, as its run's request keys them: never the chunked head."""
    from poros.plan.receipts import _capped, _key_value

    capped = tmp_path / "capped"
    capped.mkdir()
    (capped / "config.json").write_text(json.dumps({"model_type": "gemma2",
                                                    "final_logit_softcapping": 30.0}))
    _capped.cache_clear()
    key = {"model": str(capped), "fused_compute": True, "entry": "dense"}
    assert _key_value(key, "head") == "full"
    assert _key_value({**key, "model": "Qwen/Qwen2.5-0.5B"}, "head") == "chunked"


def test_a_pair_receipt_grows_to_a_larger_pair_in_physical_rows():
    """The RTX 4090 prefer receipt ran one pair a pass, two rows. A run of two pairs a pass holds
    four rows: the bound grows by two rows' terms, never by one."""
    import dataclasses

    from poros.plan import cells
    from poros.plan.estimate import _knobs, _sizes, _upper, _variable
    from poros.plan.receipts import Request

    c = next(c for c in cells._ALL_CELLS if c["id"] == "recipe-prefer-rtx4090")
    from poros.plan.configs import shipped_config

    mc = shipped_config(c["key"]["model"])
    if mc is None:
        pytest.skip("no packaged config.json sizes")
    s = _sizes(mc)
    k = c["key"]
    cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                      per_device_batch_size=2, gradient_accumulation_steps=k["grad_accum"],
                      lora_rank=k["lora_rank"], lora_dropout=k["lora_dropout"],
                      block_size=k["block_size"], dataset="synthetic",
                      nf4_load_strategy=k["load_strategy"] or "auto",
                      fused_compute=bool(k.get("fused_compute")),
                      **({"path": k["path"]} if k.get("path") else {}))
    cfg.apply_cuda_defaults(mc)
    req = dataclasses.replace(Request.of(cfg, "dense", triton=True), head="full", pair=True)
    gpu = PlanGpu(name=k["gpu"], total_gib=23.99, free_gib=23.5, source="nvidia-smi")
    value, how, _, _ = _upper("peak_vram_allocated", req, c, s, gpu, None)
    path = req.path
    have, want = (_knobs(k, path, s), _knobs(vars(req), path, s))
    have = dataclasses.replace(have, rows=2 * have.rows, tokens=2 * have.tokens)
    want = dataclasses.replace(want, rows=2 * want.rows, tokens=2 * want.tokens)
    grown = (_variable(want, s, path, req.fused_compute)
             - _variable(have, s, path, req.fused_compute)) / 2**30
    assert f"+ {grown:.2f} GiB" in how


def test_a_check_at_train_says_what_the_gate_says(monkeypatch, caplog):
    """train(seq_len=...) after the load checks again and says the same set the gate says: a
    cap's warning and an estimate past the host RAM too, not the GPU's warning alone."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from types import SimpleNamespace

    from poros.preflight import fit as fit_module
    from poros.train import trainer as trainer_module

    said_fit = F.Fit(plan=None, p=SimpleNamespace(gpu=None), path=None, offload=None,
                     warning=None, vram=None, host=None, cap="the cap's one warning",
                     host_warning="past the host RAM")
    monkeypatch.setattr(fit_module, "check", lambda *a, **k: said_fit)
    monkeypatch.setattr(fit_module, "refuse", lambda *a, **k: None)
    monkeypatch.setattr(fit_module, "planner_here", lambda *a, **k: None)
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda *a, **k: Q27)
    fake = SimpleNamespace(config=_cfg(4096), _fit_check=True, _metal=False,
                           device=SimpleNamespace(type="cuda"), _fit_deferred=True,
                           _planned_seq=4096, _fit_entry="dense", _fit_host=True)
    with caplog.at_level("WARNING", logger=trainer_module.logger.name):
        trainer_module.PorosTrainer._fit_at_length(fake)
    assert "the cap's one warning" in caplog.text and "past the host RAM" in caplog.text


def test_a_cards_path_at_a_cap_is_the_gates():
    """A card plans at a cap (no data read): the path it shows a run leaving path unset to take
    is decided as poros train's gate decides a cap's, on the release's figures."""
    from poros.cli.context import Context
    from poros.cli.verbs import shared

    ctx = Context(fixed_gpu=_gpu(), fixed_cached=frozenset())

    def card(path=None, released=False):
        return shared.plan_for("Qwen/Qwen3.8-27B", ctx, seq_len=4096, model_type="qwen3_5",
                               path_settings={"path": path} if path else None,
                               released=released, config_json=True)

    took = shared.auto_path(card(), card)
    gate = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", dataset="synthetic",
                       max_seq_length=4096)
    F.check(gate, F.run_planner("qwen3_5", gpu=_gpu(), model_config=Q27, host_free_gib=None))
    assert took.path == (gate.path or "efficient")



@pytest.mark.parametrize("chunked_head, want", [(False, "full"), (True, "chunked"),
                                                (None, "chunked")])
def test_the_plan_takes_the_head_the_run_chooses(chunked_head, want):
    """A recipe's run (poros.Run) takes the head poros.core.compute.head_choice decides, and the
    plan decides it alike (run_head): the 27B at 8,192 chat tokens on a 24 GB card, chunked_head
    false: the full logits, three 7.58 GiB tensors; true, or left to the choice (one pass's
    logits past an eighth of the card): the chunked head, 512 rows a chunk and the hidden
    state's gradient."""
    from poros.plan.estimate import _head_bytes, _sizes

    cfg = _told(_cfg(8192, loop=None, path="sequential", offload_embeddings_and_head=True,
                     **({} if chunked_head is None else {"chunked_head": chunked_head})),
                loop="sft")
    assert make.run_head(cfg, Q27, _gpu()) == want
    s = _sizes(Q27)
    one = 8192 * 248320 * 4
    head = make._effective_head(cfg, Q27, _gpu())
    if want == "full":
        assert head == "full" and _head_bytes(s, 1, 8192, fused=False) == 3 * one
    else:
        assert head == "run-chunked"
        assert _head_bytes(s, 1, 8192, True, make.RUN_HEAD_CHUNK) == (
            2 * 512 * 248320 * 4 + 8192 * s.h * 4)
    p = _planner()(cfg).peak_vram_allocated
    assert p.receipt != make.CALIBRATION_RECEIPT  # a shape no calibration run trained
    if want == "full":
        assert p.value >= 3 * one / 2**30


def _ungraphed(config: dict) -> dict:
    """``config`` with no Gated DeltaNet layer: the size rule's model (a dense Qwen3.5's head is
    chunked at every length since 1.0.5: compute.HEAD_GRAPHED)."""
    mc = json.loads(json.dumps(config))
    t = mc.get("text_config", mc)
    t["layer_types"] = ["full_attention"] * len(t["layer_types"])
    return mc


def test_a_short_run_head_takes_the_full_logits_as_the_run_does():
    """At 512 tokens one pass's logits are far under an eighth of a 24 GB card: poros.Run takes
    the full logits there, and so does the plan; a dense Qwen3.5 (the 27B itself) takes the
    chunked head at every length, in both."""
    cfg = _told(_cfg(512, loop=None), loop="sft")
    assert make.run_head(cfg, _ungraphed(Q27), _gpu()) == "full"
    assert make._effective_head(cfg, _ungraphed(Q27), _gpu()) == "full"
    assert make.run_head(cfg, Q27, _gpu()) == "chunked"
    assert make._effective_head(cfg, Q27, _gpu()) == "run-chunked"


def test_a_decision_at_the_load_hands_back_only_placement(tmp_path, monkeypatch):
    """The decision at the load takes the check's placement and reasons, nothing else: a grant
    given after the gate (trust_remote_code) stays the live config's."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands import train as cli_train

    cli_train._proven_for.cache_clear()
    monkeypatch.setattr(cli_train, "_tokenizer_here", _in_a_folder(_Words()))
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_dropout=0.0)
    asked = cfg.model_copy(deep=True)
    cfg.trust_remote_code = True  # granted after the gate (train_cmd)
    assert cli_train._redecide(cfg, asked, _planner(free=12.0), snapshot=str(tmp_path)) is True
    assert cfg.trust_remote_code is True and cfg.block_size == 1
    cli_train._proven_for.cache_clear()


@pytest.mark.parametrize("settings", [{"nf4_load_strategy": "gpu"}])
def test_nothing_is_fetched_early_for_a_load_that_would_not_take_it(monkeypatch, settings):
    """A load that does not take the streamed snapshot (the gpu load strategy) fetches its own
    way: nothing is fetched for it early, and the cap's placement stands."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands import train as cli_train
    from poros.train import streamed_load

    calls = []
    monkeypatch.setattr(streamed_load, "prefetch", lambda *a, **k: calls.append(a))
    cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl", **settings)
    assert cli_train._loaders_snapshot(cfg) is None and calls == []


def test_a_moe_load_fetches_nothing_early(tmp_path, monkeypatch):
    """A MoE model loads outside the streamed loader's snapshot: the decision at the load fetches
    nothing for it, and the cap's placement stands."""
    from poros.cli.commands import train as cli_train

    calls = []
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: None)
    monkeypatch.setattr(cli_train, "_loaders_snapshot", lambda cfg: calls.append(cfg) or "/x")
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    moe = json.loads((CONFIGS / "qwen3_6_35b_a3b.json").read_text())
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_dropout=0.0)
    cli_train._proven_for.cache_clear()
    plan = _planner(free=12.0, model_type="qwen3_5_moe", config=moe)
    files = cli_train._the_loads_files(cfg, plan, "qwen3_5_moe", needed=True)
    assert files.snapshot is None and calls == []
    assert cli_train._redecide(cfg, cfg.model_copy(deep=True), files.plan) is False
    assert calls == []
    cli_train._proven_for.cache_clear()


def test_a_failed_early_fetch_is_the_loads_own_failure(monkeypatch):
    """The early fetch is the load's own: its failure is raised as the load would raise it,
    never swallowed for the loader to ask again."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.cli.commands import train as cli_train
    from poros.train import streamed_load

    def refused(*a, **k):
        raise OSError("the Hub said no")

    monkeypatch.setattr(streamed_load, "prefetch", refused)
    cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl")
    with pytest.raises(OSError, match="the Hub said no"):
        cli_train._loaders_snapshot(cfg)


def test_an_edit_inside_a_data_folder_is_new_evidence(tmp_path):
    """A folder's stamp is its files' stamps: an edit to a file inside it is read again in a
    process that checked it before."""
    import os

    from poros.cli.commands import train as cli_train

    folder = tmp_path / "data"
    folder.mkdir()
    f = folder / "train.jsonl"
    f.write_text('{"text": "short"}\n')
    before = cli_train._stamp(str(folder))
    f.write_text('{"text": "' + "word " * 100 + '"}\n')
    os.utime(f, ns=(1, 2))
    assert cli_train._stamp(str(folder)) != before


def test_a_legacy_pairs_resume_proves_on_every_pair(tmp_path, monkeypatch):
    """A pairs run begun before DPO held pairs out trains every pair on its resume
    (train_recipe.whole_pairs): the decision at the load splits as that resume does, so the one
    long pair proves the length wherever the seed would have put it."""
    import random

    from poros import data as pdata
    from poros.cli import train_recipe
    from poros.cli.commands import train as cli_train

    monkeypatch.setattr(train_recipe, "whole_pairs", lambda cfg, data: True)
    rows = [{"prompt": "q", "chosen": "a b", "rejected": "c d"} for _ in range(60)]
    held_at = random.Random(0).sample(range(60), 1)[0]
    rows[held_at] = {"prompt": "q " * 3000, "chosen": "a " * 2000, "rejected": "c " * 2000}
    data = tmp_path / "pairs.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = _data_cfg(data, loop="dpo", max_seq_length=4096, eval_rows=1, eval_split=0.0, seed=0)
    built = (_Words(), pdata.pairs(str(data), _Words(), length=4096, batch_size=8, seed=0), None)
    asked = cfg.model_copy(deep=True)
    assert cli_train._redecide(cfg, asked, _planner(free=12.0), built,
                               resume_from=str(tmp_path / "ckpt")) is True


def test_a_gate_counts_the_held_out_rows_once(tmp_path, monkeypatch):
    """Whether a recipe run holds rows out is counted once a data file and setting, never a
    parse of the file a query."""
    from poros import data as pdata
    from poros.cli.commands import train as cli_train

    calls = []
    real = pdata._rows
    monkeypatch.setattr(pdata, "_rows", lambda path: calls.append(1) or real(path))
    cli_train._held_for.cache_clear()
    cli_train._rows_in.cache_clear()
    data = tmp_path / "rows.jsonl"
    data.write_text("".join('{"text": "row"}\n' for _ in range(60)))
    for split in (dict(eval_rows=1), dict(eval_split=0.0)):  # held out, or splitting off
        cfg = _data_cfg(data, loop="sft", **split)
        want = pdata.train_rows(cfg)  # the run's own count, as before
        calls.clear()
        cli_train._held_for.cache_clear()
        cli_train._rows_in.cache_clear()
        for _ in range(5):
            cli_train._holds_out(cfg)
            assert cli_train._train_rows(cfg) == want
        assert len(calls) == 1  # one parse of the file for every query of the gate
    cli_train._held_for.cache_clear()
    cli_train._rows_in.cache_clear()


def test_the_soft_cap_is_read_where_no_other_dimension_is():
    """final_logit_softcapping read directly from the text config, or the top level: a config
    missing a dimension the sizes need still says its head is capped."""
    assert make._softcap_of({"text_config": {"final_logit_softcapping": 30.0}})
    assert make._softcap_of({"final_logit_softcapping": 30.0, "model_type": "x"})
    assert not make._softcap_of({"model_type": "x"})


def _run_side_head(cfg, *, vocab, hidden, total_bytes, bias, trained, softcap_loss,
                   pinned=None):
    """poros.Run's head as the run decides it at its load, through the run's own code
    (RunCompute.install_run_head, then keep_checkpoint_run_head on a resume: ``pinned`` the
    record, "" for none, "bare" for a checkpoint with no readable config), on a stand-in
    trainer: its head a meta-device linear of the model's shape."""
    from types import SimpleNamespace

    import torch
    from torch import nn

    from poros.train import compute as run_compute

    head = nn.Linear(hidden, vocab, bias=bias, device="meta")
    head.weight.requires_grad_(False)
    if trained:  # a LoRA layer on the head: no longer a plain linear
        head = SimpleNamespace(weight=head.weight, base_layer=head)
    t = SimpleNamespace(
        config=cfg, model=SimpleNamespace(), device=torch.device("cuda", 0), _metal=False,
        head=SimpleNamespace(softcap_loss=30.0 if softcap_loss else None, run_head=None),
        _get_lm_head=lambda: head, _table_dtype=lambda w: torch.float32)
    rc = run_compute.RunCompute(t)
    real = torch.cuda.get_device_properties
    torch.cuda.get_device_properties = lambda d: SimpleNamespace(total_memory=total_bytes)
    try:
        rc.install_run_head()
        if pinned is not None:
            saved = (None if pinned == "bare"
                     else {"ran_compute": {"run_head": pinned}} if pinned else {})
            rc.keep_checkpoint_run_head(saved, resume=True)
    finally:
        torch.cuda.get_device_properties = real
    return rc.ran.get("run_head", "full")


#: (config.json's architecture, the head's path in the model the run wraps, LoRA targets): a
#: causal LM's head at lm_head; a model's own code with its head at language_model.lm_head; a
#: conditional-generation class (Qwen3.8-27B's), whose head's path the plan does not know.
_HEAD_PATHS = (
    *((dict(architectures=["Qwen3ForCausalLM"]), "lm_head", t)
      for t in (None, ["q_proj", "lm_head"], r"language_model\.lm_head", r".*lm.h[e]ad")),
    *((dict(architectures=["MyModel"], auto_map={"AutoModelForCausalLM": "m.MyModel"}),
       "language_model.lm_head", t)
      for t in (None, ["q_proj", "v_proj"], r"language_model\.lm_head",
                ["language_model.lm_head"])),
    (dict(), "lm_head", r".*(q|v)_proj"),
    # a model's own code whose get_output_embeddings is ``readout``
    *((dict(architectures=["MyModel"], auto_map={"AutoModelForCausalLM": "m.MyModel"}),
       "readout", t) for t in (["q_proj", "readout"], ["q_proj", "v_proj"])),
)
#: A resume as poros train starts it: (chunked_head as the config gives it: "unset" or "null",
#: the checkpoint's record: "" none recorded, "bare" no poros_config.json); None: a fresh run.
_RESUMES = (None, *(("unset", r) for r in ("", "full", "chunked", "bare", "full+flag")),
            *(("null", r) for r in ("", "full", "chunked", "bare", "full+flag")))


def test_the_plan_and_the_run_decide_poros_runs_head_alike(tmp_path):
    """Differential: over models with and without a soft cap (and its chunked loss), a head with
    and without a bias, heads at known and unknown paths with LoRA targets that do and do not
    reach them (by PEFT's own matching on the run's side), pair and single rows, 512 to 16,384
    tokens, 8 to 48 GiB cards (their exact bytes), and fresh runs and resumes (chunked_head unset
    or null; each recorded head, none, or a bare checkpoint), the plan's decision for the card it
    plans for equals the run's own (its code, on a stand-in model); where the plan cannot know
    the head's path it may take the full logits where the run chunks (the side that holds more),
    never the reverse; and the head bytes the plan sizes are at least what the run's head
    holds."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    pytest.importorskip("peft")  # the trainer's side: the torch-free lane skips it
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists

    from poros.plan.estimate import _head_bytes, _sizes
    from poros.preflight.resume import adopt_recorded

    base = _ungraphed(Q27)  # the rules a model without Gated DeltaNet layers takes
    text = base.get("text_config", base)
    vocab, hidden = int(text["vocab_size"]), int(text["hidden_size"])
    cells = held_more = 0
    for capped, chunked_loss in ((False, False), (True, False), (True, True)):
        for bias in (False, True):
            for arch, at, targets in _HEAD_PATHS:
                mc = json.loads(json.dumps(base))
                mc.pop("architectures", None)
                mc.update(arch)
                t = mc.get("text_config", mc)
                if capped:
                    t["final_logit_softcapping"] = 30.0
                if bias:
                    t["lm_head_bias"] = True
                s = _sizes(mc)
                trained = bool(targets) and bool(check_target_module_exists(
                    LoraConfig(target_modules=targets), at))  # PEFT, at the head's own path
                for resume in _RESUMES:
                    record = None if resume is None else resume[1]
                    if record == "chunked" and (bias or trained):
                        continue  # a run that took the chunked head had a plain one
                    if chunked_loss and record in ("", "full", "bare", "full+flag"):
                        continue  # a chunked loss's run recorded its chunked head
                    if record == "full+flag" and capped:
                        continue  # on a capped head that flag ran the chunked loss
                    ran_head = "full" if record == "full+flag" else record
                    for pair in (False, True):
                        for length in (512, 2048, 4096, 8192, 16384):
                            kw = dict(chunked_softcap_loss=True) if chunked_loss else {}
                            if resume is not None and resume[0] == "null":
                                kw["chunked_head"] = None  # written out
                            cfg = _cfg(length, loop=None, lora_target_modules=targets, **kw)
                            cfg.tell_loop("dpo" if pair else "sft")
                            if resume is not None:  # poros train's adoption, before the plan
                                ckpt = tmp_path / f"ck-{record or 'none'}"
                                if not ckpt.exists():
                                    ckpt.mkdir()
                                    if record != "bare":  # what ran; a flag that ran nothing
                                        (ckpt / "poros_config.json").write_text(json.dumps(
                                            {"ran_compute": {"run_head": ran_head}
                                             if ran_head else {},
                                             **({"chunked_softcap_loss": True}
                                                if record == "full+flag" else {})}))
                                adopt_recorded(str(ckpt), cfg)
                            for total_mib in (8192, 12288, 16384, 24560, 49140):
                                total = total_mib * 2**20
                                gpu = PlanGpu(name="card", total_gib=total / 2**30,
                                              free_gib=total / 2**30, source="nvidia-smi")
                                planned = make.run_head(cfg, mc, gpu)
                                ran = _run_side_head(
                                    cfg, vocab=vocab, hidden=hidden, total_bytes=total,
                                    bias=bias, trained=trained, softcap_loss=chunked_loss,
                                    pinned=ran_head if resume is not None else None)
                                where = (capped, chunked_loss, bias, arch, targets, resume,
                                         pair, length, total_mib)
                                if planned != ran:  # only where the head's path is unknown
                                    assert make.output_module(mc) is None, where
                                    assert (planned, ran) == ("full", "chunked"), where
                                    held_more += 1
                                rows = 2 if pair else 1
                                held = make.run_head_of(cfg, mc, gpu)
                                plan_bytes = (_head_bytes(s, rows, length, True, held.chunk_rows)
                                              if planned == "chunked"
                                              else _head_bytes(s, rows, length, False))
                                run_bytes = ((2 * min(rows * length, 512) * vocab * 4
                                              + rows * length * hidden * 4)
                                             if ran == "chunked" else 3 * rows * length * vocab * 4)
                                assert plan_bytes >= run_bytes, where
                                cells += 1
    assert cells > 5000
    print(f"differential cells: {cells}; the plan held more where it could not know: {held_more}")


def test_on_the_one_eighth_line_the_plan_takes_the_head_that_holds_more():
    """24,560 MiB total, a vocabulary of 131,072 and one 6,140-token row: one pass's logits are
    exactly an eighth of the card, which the run (its exact bytes) keeps on the full logits. The
    plan's card total is a rounded figure: within that rounding it takes the full logits."""
    mc = _ungraphed(Q27)
    t = mc.get("text_config", mc)
    t["vocab_size"] = 131072
    cfg = _told(_cfg(6140, loop=None), loop="sft")
    rounded = PlanGpu(name="card", total_gib=23.98, free_gib=23.5, source="nvidia-smi")
    assert make.run_head(cfg, mc, rounded) == "full"


def test_the_chunked_run_head_is_sized_in_the_dtype_it_computes(monkeypatch):
    """poros.Run's chunked head materializes its table's dtype (fp32 under NF4's k-bit cast):
    the plan sizes a head weight at four bytes there, never the offloaded head's bf16 two."""
    cfg = _told(_cfg(8192, loop=None, path="sequential", offload_embeddings_and_head=True),
                loop="sft")
    held = make.run_head_of(cfg, Q27, _gpu())
    assert held.kernel == "chunked"
    w = 248320 * 5120
    on_its_own = held.holds(vocab=248320, hidden=5120, tokens=8192, capped=False,
                            bf16_values=True, offloaded=True, uploaded=False)
    assert on_its_own.weight == 4 * w  # the fp32 copy it computes with
    with_upload = held.holds(vocab=248320, hidden=5120, tokens=8192, capped=False,
                             bf16_values=True, offloaded=True, uploaded=True)
    assert with_upload.weight == 6 * w  # beside a block-major update's bf16 upload
    seen = {}
    real = make.token_estimate

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(make, "token_estimate", spy)
    _planner()(cfg)
    assert seen["head_weight_bytes"] == 4 and seen["chunk_rows"] == 512
    assert seen["holds"] >= on_its_own.total


def test_lora_targets_take_the_head_by_peft_rules():
    """A target given as a regular expression takes the module whose whole name it matches, as
    PEFT matches it: ``.*lm.h[e]ad`` takes lm_head without naming it."""
    assert make.head_targets(".*lm.h[e]ad") and make.head_targets(["lm_head"])
    assert not make.head_targets(["q_proj", "v_proj"]) and not make.head_targets("q_proj")
    cfg = _told(_cfg(8192, loop=None, lora_target_modules=".*lm.h[e]ad"), loop="sft")
    assert make.run_head(cfg, Q27, _gpu()) == "full"


TARGETS = (None, ["q_proj", "v_proj"], ["q_proj", "lm_head"], ["language_model.lm_head"],
           r"language_model\.lm_head", r".*lm.h[e]ad", r".*(q|v)_proj", ["embed_out"],
           ["q_proj", "readout"])


@pytest.mark.parametrize("targets", TARGETS)
@pytest.mark.parametrize("arch, path", [
    (dict(architectures=["LlamaForCausalLM"], model_type="llama"), "lm_head"),
    (dict(architectures=["GPTNeoXForCausalLM"], model_type="gpt_neox"), "embed_out"),
    (dict(architectures=["Qwen3_5ForConditionalGeneration"], model_type="qwen3_5"), "lm_head"),
    (dict(architectures=["MyModel"], auto_map={"AutoModelForCausalLM": "m.MyModel"}), None)])
def test_lora_targets_reach_the_head_at_its_own_path(targets, arch, path):
    """The plan reads the head's path from config.json's architectures (output_module) and
    matches the targets there as PEFT does (its own check_target_module_exists, on that path).
    Where the path is not known (a model's own code: its head may be any module, ``readout``),
    any target given may reach it (the full logits: the side that holds more)."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    pytest.importorskip("peft")  # the trainer's side: the torch-free lane skips it
    from peft import LoraConfig
    from peft.tuners.tuners_utils import check_target_module_exists

    def peft_takes(at):
        return bool(targets) and bool(check_target_module_exists(
            LoraConfig(target_modules=targets), at))

    assert make.output_module(arch) == path
    said = make.head_targets(targets, arch)
    if path is not None:
        assert said == peft_takes(path)
    else:  # wherever its head is, the plan does not say it is free when PEFT would take it
        for at in ("lm_head", "language_model.lm_head", "model.language_model.lm_head",
                   "readout"):
            assert said or not peft_takes(at)


def test_a_smaller_heads_receipt_bounds_a_larger_head_with_the_difference():
    """A receipt of poros.Run's chunked head (512 rows a chunk) bounding a run of the full
    logits, or of the classic loop's 1,024-row chunk: the bound adds what the larger head holds
    over the smaller, from config.json."""
    from poros.plan.estimate import _head_held, _sizes

    s = _sizes(Q27)
    full, classic, run = (_head_held(s, 1, 8192, h) for h in ("full", "chunked", "run-chunked"))
    assert full > classic > run


def test_a_resumes_kept_head_is_the_one_decisions(monkeypatch):
    """A resume keeps its checkpoint's head through run_head_decision, the decision the plan
    takes, with the record as its pinned input; the recorded reason stays."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.core import compute as core

    seen = []
    real = core.run_head_decision

    def spy(cfg, inputs):
        seen.append(inputs.pinned)
        return real(cfg, inputs)

    monkeypatch.setattr(core, "run_head_decision", spy)
    base = json.loads(json.dumps(Q27))
    text = base.get("text_config", base)
    cfg = _cfg(8192, loop=None)
    cfg.tell_loop("sft")
    for record, want in (("full", "full"), ("", "full"), ("chunked", "chunked")):
        seen.clear()
        cfg.chunked_head = record == "chunked"
        got = _run_side_head(cfg, vocab=int(text["vocab_size"]), hidden=int(text["hidden_size"]),
                             total_bytes=24 * 2**30, bias=False, trained=False,
                             softcap_loss=False, pinned=record)
        assert got == want
        assert record in seen  # the record went in as the pinned input


def test_a_train_card_plans_with_the_runs_head_settings_and_pair_shape(monkeypatch):
    """A train card's plan reads the head settings the run trains with (chunked_head false
    stays false) and the data's shape as the recipe resolved it (a copied pair loop: two rows a
    pass)."""
    from poros.cli.context import Context
    from poros.cli.verbs import shared
    from poros.core.compute import pass_rows
    from poros.plan import make as plan_make

    seen = []
    real = plan_make.make_plan

    def spy(cfg, *a, **k):
        seen.append(cfg)
        return real(cfg, *a, **k)

    monkeypatch.setattr(plan_make, "make_plan", spy)
    ctx = Context(fixed_gpu=_gpu(), fixed_cached=frozenset())
    shared.plan_for("Qwen/Qwen3.8-27B", ctx, seq_len=4096, model_type="qwen3_5",
                    path_settings={"chunked_head": False}, loop="my_pairs_loop",
                    shape="pairs", config_json=True)
    cfg = seen[0]
    assert cfg.chunked_head is False
    assert pass_rows(cfg) == 2


def test_with_no_sizes_a_lighter_heads_receipt_bounds_no_heavier_head():
    """With no config.json sizes, a receipt of a lighter head (the classic loop's chunks)
    bounds no run of a heavier one (every position's logits): the difference cannot be sized, so
    there is no bound, never the receipt's own peak. Its own head it still bounds."""
    import dataclasses

    from poros.plan import cells
    from poros.plan.estimate import _upper
    from poros.plan.receipts import Request, _key_value

    found = 0
    for c in cells._ALL_CELLS:
        k = c["key"]
        if (k.get("entry") != "dense" or _key_value(k, "head") != "chunked"
                or "peak_vram_allocated" not in c["fields"] or k.get("path") == "sequential"):
            continue
        cfg = PorosConfig(model_name_or_path=k["model"], max_seq_length=k["seq_len"],
                          per_device_batch_size=k["batch"],
                          gradient_accumulation_steps=k["grad_accum"],
                          lora_rank=k["lora_rank"], lora_dropout=k["lora_dropout"],
                          block_size=k["block_size"], dataset="synthetic",
                          nf4_load_strategy=k["load_strategy"] or "auto",
                          fused_compute=bool(k.get("fused_compute")),
                          **({"path": k["path"]} if k.get("path") else {}))
        req = Request.of(cfg, "dense", triton=True)
        gpu = PlanGpu(name=k["gpu"], total_gib=23.99, free_gib=23.5, source="nvidia-smi")
        same = dataclasses.replace(req, head="chunked")
        if _upper("peak_vram_allocated", same, c, None, gpu, None) is None:
            continue  # this cell bounds nothing of these settings without sizes
        found += 1
        assert _upper("peak_vram_allocated", dataclasses.replace(req, head="full"), c, None,
                      gpu, None) is None
    assert found


@pytest.mark.parametrize("record", ["full", None, "bare", "full+flag"])
@pytest.mark.parametrize("given", ["null", "unset"])
def test_a_resume_plans_the_head_its_checkpoint_ran(tmp_path, record, given):
    """poros train --resume-from, chunked_head null written out or unset, of a checkpoint that
    recorded the full logits, no head, nothing at all (bare), or the full logits beside a
    chunked_softcap_loss: true that ran nothing on its uncapped head: the plan takes the head
    the resume keeps (the full logits; 8,192 tokens on 24 GB would take chunks afresh)."""
    from poros.preflight.resume import adopt_recorded

    ckpt = tmp_path / "checkpoint-1"
    ckpt.mkdir()
    if record != "bare":
        raw = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", dataset="x.jsonl",
                          **({"chunked_softcap_loss": True} if record == "full+flag" else {})
                          ).model_dump(mode="json")
        raw["ran_compute"] = {"run_head": "full"} if record in ("full", "full+flag") else {}
        (ckpt / "poros_config.json").write_text(json.dumps(raw))
    cfg = _cfg(8192, loop=None, **({"chunked_head": None} if given == "null" else {}))
    cfg.tell_loop("sft")
    assert make.run_head(cfg, Q27, _gpu()) == "chunked"  # afresh
    adopt_recorded(str(ckpt), cfg)
    assert make.run_head(cfg, Q27, _gpu()) == "full"
    assert make.softcap_loss(cfg, Q27) == "full"


def test_poros_run_open_with_the_head_null_takes_the_checkpoints_head(tmp_path, monkeypatch):
    """Run.open(..., chunked_head=None): the plan reads the checkpoint's recorded head and loss,
    not a fresh choice."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.train.run import Run

    ckpt = tmp_path / "checkpoint-1"
    ckpt.mkdir()
    raw = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl").model_dump(mode="json")
    raw["ran_compute"] = {"run_head": "chunked"}
    (ckpt / "poros_config.json").write_text(json.dumps(raw))
    seen = []

    class Stop(Exception):
        pass

    def loaded(model, config, tokenizer):
        seen.append(config)
        raise Stop

    monkeypatch.setattr(Run, "_loaded", staticmethod(loaded))
    with pytest.raises(Stop):
        Run.open(str(ckpt), chunked_head=None)
    assert seen[0]._resumed_head == "chunked" and seen[0]._resumed_loss is False


def test_a_tied_head_cannot_be_unfrozen_so_the_plans_frozen_head_is_the_runs():
    """freeze_embeddings: false (which would thaw a tied head) is refused by the config, before
    any plan: the head the plan reads frozen is frozen in the run."""
    from poros.core.errors import PorosConfigError

    with pytest.raises(PorosConfigError, match="freeze_embeddings: false"):
        PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl", freeze_embeddings=False)


def test_a_bound_compares_what_the_two_heads_hold_on_their_placements():
    """A classic-loop receipt (chunks of 1,024 rows, its offloaded bf16 table crossing as it
    is) bounding poros.Run's chunked head on the same block-major placement at 512 tokens: both
    take one chunk, but the run head's fp32 copy of the table beside the bf16 upload outweighs
    the classic head's split buffers, so the bound adds the difference; the order of two heads
    is their bytes, never their kind."""
    import dataclasses

    from poros.core.compute import head_holds
    from poros.plan.estimate import _head_more, _sizes

    s = dataclasses.replace(_sizes(Q27), h=4096)
    kw = dict(vocab=s.vocab, hidden=s.h, tokens=512, capped=False, table_bf16=True,
              bf16_values=True, offloaded=True, uploaded=True)
    run = head_holds("run-chunked", **kw).total
    classic = head_holds("chunked", **kw).total
    assert run > classic
    more = _head_more(s, 512, "run-chunked", "chunked", asked_tables=False, had_tables=False,
                      asked_path="efficient", had_path="efficient", asked_loss=False,
                      had_loss=False)
    assert more >= run - classic > 0
    # the same head on the same placement adds nothing
    assert _head_more(s, 512, "run-chunked", "run-chunked", asked_tables=False,
                      had_tables=False, asked_path="efficient", had_path="efficient",
                      asked_loss=False, had_loss=False) == 0


def test_a_resume_reads_the_recorded_loss_as_the_run_recorded_it():
    """ran_compute's softcap_loss is the boolean the run wrote (RunCompute.note: True or False,
    never a word like "full"); a resume's plan reads it as the run's own keep_checkpoint_head_loss
    reads it."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from types import SimpleNamespace

    from poros.preflight.resume import resumed_compute
    from poros.train import compute as run_compute

    for had, now in ((False, 30.0), (True, None)):
        t = SimpleNamespace(
            config=PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl"),
            model=SimpleNamespace(), _metal=False, _final_logit_softcapping=lambda: 30.0,
            head=SimpleNamespace(softcap_loss=now), _get_lm_head=lambda: None)
        rc = run_compute.RunCompute(t)
        if had:  # the run's own refusal check needs a model: the record as note writes it
            rc.note(softcap_loss=True)
        else:
            rc.keep_checkpoint_head_loss({"ran_compute": {"softcap_loss": False}}, resume=False)
        recorded = rc.ran["softcap_loss"]
        assert recorded is had  # a bool, as written
        cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl")
        resumed_compute(cfg, {"ran_compute": dict(rc.ran)})
        assert cfg._resumed_loss is had


@pytest.mark.parametrize("path, buffers", [("efficient", 4), ("sequential", 3)])
def test_poros_runs_full_logits_on_block_major_are_charged_their_kept_buffer(monkeypatch, path,
                                                                             buffers):
    """poros.Run's full logits (chunked_head: false), planned through make_plan: on the
    block-major path its driver keeps the logits through its grad, a fourth [tokens, vocab]
    buffer the plan charges (_calibrated passes the run head for either kernel); the sequential
    pass drops them first: three."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    seen = {}
    real = make.token_estimate
    monkeypatch.setattr(make, "token_estimate", lambda *a, **k: seen.update(k) or real(*a, **k))
    cfg = _told(_cfg(2048, loop=None, path=path, chunked_head=False, block_size=1,
                     offload_embeddings_and_head=False), loop="sft")
    assert make._effective_head(cfg, Q27, _gpu()) == "full"
    _planner()(cfg)
    full = 2048 * 248320 * 4
    assert buffers * full <= seen["holds"] < (buffers + 1) * full


def _grid_cell(model, config, model_type, gpu, length, loop, reached, host=64.0):
    """A check as the long-row grid makes it: the run's settings, its loop told, its rows reaching
    the length or not; (the config after the check, the fit)."""
    cfg = PorosConfig(model_name_or_path=model, quantization="nf4", max_seq_length=length,
                      lora_rank=16, lora_alpha=32, lora_dropout=0.0, per_device_batch_size=1,
                      gradient_accumulation_steps=8, deterministic=True, dataset="x.jsonl")
    cfg._reached_length = length if reached else None
    cfg.tell_loop(loop)
    f = F.check(cfg, F.run_planner(model_type, gpu=gpu, model_config=config,
                                   host_free_gib=host))
    return cfg, f


def test_outside_the_measured_runs_no_placement_is_leaner_than_the_releases(monkeypatch):
    """The 27B's DPO run at 1,024 tokens on a 24 GB card (no measured pair run at that length)
    takes the release's sequential path, said in its reason; within the measured coverage (the
    classic 27B at 1,024, and at 4,096 on the 4090) the check's own placement stands."""
    from poros.core import compute
    from poros.core.card import named_card

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    card = named_card("24GB")[1]
    cfg, f = _grid_cell("Qwen/Qwen3.8-27B", Q27, "qwen3_5", card, 1024, "classic", True)
    assert f.p.path == "efficient" and f.floor is None
    assert cfg._measured_placement == ("efficient", 4, False, False)
    cfg, f = _grid_cell("Qwen/Qwen3.8-27B", Q27, "qwen3_5", card, 1024, "dpo", True)
    assert f.p.path == "sequential" and cfg.path == "sequential"
    assert "so Poros kept the default placement" in (cfg.path_reason or "")
    at = cfg.model_copy(update={"max_seq_length": 4096})
    at._reached_length = 4096
    at.tell_loop("classic")
    assert F.measured_covers(at, f.p, Q27) is True
    assert F.measured_covers(cfg, f.p, Q27) is False


def test_a_cap_keeps_the_releases_path_where_a_smaller_block_would_have_moved_it(monkeypatch):
    """The 72B pair run planned at a cap (python-DPO; 12 GB at 512 tokens): the release plans
    it sequentially; lowering the block to 1 had let it resolve to efficient, leaner than the
    release at a cap. It
    resolves to the release's path."""
    from poros.core import compute
    from poros.core.card import named_card
    from poros.plan.configs import read_model_config, shipped_config

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    model = "Qwen/Qwen2.5-72B-Instruct"
    mc = shipped_config(model) or read_model_config(model)
    if mc is None:
        pytest.skip("no packaged config.json for the 72B")
    from poros.core.arch_registry import registry_type

    for card, length in (("12GB", 512), ("16GB", 1024)):
        cfg, f = _grid_cell(model, mc, registry_type(mc), named_card(card)[1], length, "dpo",
                            False)
        assert f.vram is None and f.p.path == "sequential", (card, f.p.path, cfg.block_size)
        assert cfg.block_size == 1  # lowered on the sequential loop


def _floor_case(**over):
    """A reached classic 27B run on the 4090 at 4,096 tokens (inside the measured coverage),
    with ``over`` applied, its plan, and a stand-in release placement on the sequential path."""
    from types import SimpleNamespace

    from poros.core.schemas import PlanGpu

    mc = json.loads(json.dumps(Q27))
    shape = over.pop("shape", None)
    if shape:
        mc.get("text_config", mc).update(shape)
    kw = dict(model_name_or_path="Qwen/Qwen3.8-27B", quantization="nf4", max_seq_length=4096,
              lora_rank=16, lora_alpha=32, lora_dropout=0.0, per_device_batch_size=1,
              gradient_accumulation_steps=8, dataset="x.jsonl")
    loop = over.pop("loop", "classic")
    reached = over.pop("reached", True)
    total = over.pop("card", 23.52)
    free = over.pop("free", None)
    kw.update(over)
    cfg = PorosConfig(**kw)
    cfg._reached_length = cfg.max_seq_length if reached else None
    cfg.tell_loop(loop)
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=total,
                  free_gib=min(total, 23.5) if free is None else free,
                  source="nvidia-smi", capability=(8, 9))
    plan = F.run_planner("qwen3_5", gpu=gpu, model_config=mc, host_free_gib=64.0)
    p = plan(cfg)
    return cfg, plan, p, SimpleNamespace(model_config=mc)


def _covered_placements(monkeypatch, **over):
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case(**over)
    return F.measured_placements(cfg, p, mc.model_config)


def test_the_measured_runs_table_is_the_calibration_files_unset_runs():
    """poros/plan/measured_runs.json's classic runs that name no source are the rows of the
    calibration file whose every setting was left unset (not written by hand); the classic runs
    made with path set name their resolved config (test_a_pair_or_chat_row_run_is_its_own_
    resolved_config)."""
    cal = json.loads(benchmark_logs.benchmark_log(
        "docs/validation/long_rows/rtx4090_calibration.json").read_text())
    rows = [r for r in cal["qwen3.8-27b"] if "every setting unset" in (r.get("note") or "")]
    runs = [r for r in F.measured_runs()["runs"] if r["loop"] == "classic" and "source" not in r]
    assert [(r["tokens"], r.get("free_gib"), r["path"], r["block_size"], r["tables"],
             r.get("saved_inputs", "gpu"), r["attention"]) for r in rows] == [
        (r["tokens"], r["free_gib"], r["path"], r["block_size"], r["tables"],
         r["saved_inputs"], r["attention"]) for r in runs]


@pytest.mark.parametrize("length, placement", [
    (1024, ("efficient", 4, False, False)), (1024, ("fast", 4, True, False)),
    (2048, ("efficient", 4, True, False)), (4096, ("sequential", 4, True, False)),
    (8192, ("sequential", 4, True, False))])
def test_a_measured_runs_own_settings_are_covered_at_the_placement_it_took(monkeypatch, length,
                                                                          placement):
    """The classic 27B with the measured runs' settings, at a measured length on the 4090: its
    measured placement is covered (and the 12 GiB-free run's beside it at 4,096)."""
    took = _covered_placements(monkeypatch, max_seq_length=length)
    assert placement in took


@pytest.mark.parametrize("field", sorted(F.MEMORY_FREE_FIELDS))
def test_each_memory_free_field_varied_keeps_the_coverage(monkeypatch, field):
    """Every field listed as memory-free, set to another value, keeps the coverage."""
    from poros.core.config import PorosConfig

    other = {"model_revision": "abc", "dataset": "y.jsonl", "eval_dataset": "e.jsonl",
             "eval_split": 0.1, "eval_rows": 5, "eval_steps": 7, "eval_checkpoints": False,
             "init_adapter": None, "output_dir": "/tmp/elsewhere", "learning_rate": 1e-4,
             "adam_beta1": 0.8, "adam_beta2": 0.99, "adam_epsilon": 1e-6, "weight_decay": 0.0,
             "max_grad_norm": 0.5, "warmup_steps": 10, "lr_scheduler": "linear",
             "num_epochs": 2, "max_steps": 10, "seed": 7, "lora_alpha": 64,
             "train_on": "all", "dpo_beta": 0.2, "save_steps": 10, "save_total_limit": 1,
             "logging_steps": 5, "progress": False, "push_to_hub": False,
             "hub_model_id": "me/x", "blockwise_arch_check": "warn",
             "memory_guard": False, "store_path": "/tmp/s", "sss_ram": 2**31,
             "path_reason": "words", "offload_reason": "words", "block_size_reason": "words",
             "inputs_reason": "words", "compute_reason": "words",
             "linear_attention": "kernel"}
    if field not in other:
        pytest.skip(f"{field}: compared another way or not settable here")
    try:
        PorosConfig(model_name_or_path="x", dataset="x.jsonl", **{field: other[field]})
    except Exception:  # noqa: BLE001
        pytest.skip(f"{field}: {other[field]!r} is not a value the config takes")
    assert ("sequential", 4, True, False) in _covered_placements(
        monkeypatch, **{field: other[field]})


def _memory_values():
    """A value changing memory for every PorosConfig field outside MEMORY_FREE_FIELDS, the
    placement fields and the length (the sweep)."""
    return {
        "quantization": None, "torch_dtype": "float32", "freeze_embeddings": None,
        "freeze_lm_head": None, "preserve_rng_state": False,
        "startup_parity_selfcheck": "always", "deterministic": False,
        "fill_uninitialized_memory": True, "group_by_length": True, "lora_rank": 32,
        "lora_dropout": 0.05, "lora_target_modules": ["q_proj", "v_proj"],
        "lora_bias": "all", "per_device_batch_size": 2, "gradient_accumulation_steps": 16,
        "nf4_load_strategy": "gpu", "enable_prefetch": False,
        "store": ("ssd", {"store_path": "/tmp/poros-sss"}),
        "moe_expert_compute": "reference", "moe_expert_grouping": "single",
        "moe_expert_format": "nf4", "moe_expert_cache_gib": 4.0, "store_options": {"cache": 1},
        "trust_remote_code": True,
        "adapter_backend": "peft", "adapter_runtime": None,
        "bf16_forward_math_mode": None, "resident_blocks": 1,
        "nf4_dequant_cache_mb": 512, "fused_compute": False, "chunked_softcap_loss": True,
        "memory_efficient_attention": True, "chunked_head": True,
        "cuda_expandable_segments": False, "packed_block_transfers": None,
        "bf16_cuda_graph_blocks": None, "debug_memory": True, "attn_implementation": "eager",
        "precision": "fast",
    }


@pytest.mark.parametrize("field", sorted(_memory_values()))
def test_every_other_field_varied_drops_the_coverage(monkeypatch, field):
    """The sweep: every other PorosConfig field, set one at a time to a value that changes what
    the run holds, takes the run out of the measured coverage (fused_compute, resident
    blocks and dequantized cache, eager attention, among them)."""
    from poros.core.config import PorosConfig

    value = _memory_values()[field]
    if value is None:  # only fields whose one legal value is the default
        from typing import get_args

        legal = get_args(PorosConfig.model_fields[field].annotation)
        assert len(legal) <= 1 or field in ("quantization", "freeze_embeddings",
                                            "freeze_lm_head"), (field, legal)
        pytest.skip(f"{field}: the config takes no other value")
    value, more = value if isinstance(value, tuple) else (value, {})
    over = {field: value, **more}
    PorosConfig(model_name_or_path="x", dataset="x.jsonl", **over)  # a value it takes
    assert _covered_placements(monkeypatch, **over) == []


def test_the_sweep_names_every_field():
    """Every PorosConfig field is memory-free (listed, with its reason), a placement field, the
    length, or in the sweep: a new field must be put in one of them."""
    from poros.core.config import PorosConfig

    named = (set(F.MEMORY_FREE_FIELDS) | set(F.PLACEMENT_FIELDS) | {"max_seq_length"}
             | set(_memory_values()))
    assert set(PorosConfig.model_fields) <= named, set(PorosConfig.model_fields) - named


def test_outside_cases_drop_the_coverage(monkeypatch, tmp_path):
    """Three cases and the shape: a resume whose checkpoint ran math attention where both
    sides would pick efficient (8,192 tokens), eager attention, a target naming a custom head
    (a twin of the shape whose head path is its own code's), a twin differing in KV heads; a
    batch of two, a cap, a card out of the band, a length no run measured."""
    from poros.preflight.resume import resumed_compute

    assert _covered_placements(monkeypatch, max_seq_length=8192)  # efficient, covered
    cfg, plan, p, mc = _floor_case(max_seq_length=8192)
    resumed_compute(cfg, {"ran_compute": {"attention": "math"}})
    assert make.attention_kernel(cfg, mc.model_config, p.gpu) == "math"
    assert F.measured_placements(cfg, p, mc.model_config) == []
    assert _covered_placements(monkeypatch, attn_implementation="eager") == []
    twin = dict(auto_map={"AutoModelForCausalLM": "m.Model"})
    cfg, plan, p, mc = _floor_case(lora_target_modules=["readout"])
    mc.model_config.update(twin)
    assert F.measured_placements(cfg, p, mc.model_config) == []
    for over in (dict(shape=dict(num_key_value_heads=8)), dict(per_device_batch_size=2),
                 dict(reached=False), dict(card=21.9), dict(card=26.0),
                 dict(max_seq_length=3072), dict(loop="dpo", max_seq_length=2048),
                 dict(loop="dpo", max_seq_length=8192), dict(loop="sft", max_seq_length=2048)):
        assert _covered_placements(monkeypatch, **over) == [], over


def test_a_placement_no_measured_run_took_falls_back_to_the_releases(monkeypatch):
    """A covered run whose check found a leaner placement no measured run took (the
    fast path) takes the release's (sequential); the placement a measured run took stands."""
    from types import SimpleNamespace

    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    for path, kept in (("fast", False), ("sequential", True)):
        cfg, plan, p, mc = _floor_case(offload_embeddings_and_head=True, block_size=4)
        cfg.path = None
        assert F.measured_covers(cfg, p, mc.model_config)
        took = p.model_copy(update={"path": path})
        release = (cfg.model_copy(deep=True), p.model_copy(update={"path": "sequential"}))
        found = SimpleNamespace(p=took, vram=None, path=None, offload=None, floor=None)

        def again(c, p=p):
            return p.model_copy(update={"path": c.path})

        again.model_config = mc.model_config
        given = cfg.model_copy(deep=True)
        F.release_floor(cfg, given, again, lambda c: c, found, release)
        assert (found.floor is None) is kept
        assert found.p.path == "sequential"


@pytest.mark.parametrize("how", ["null", "decided"])
def test_a_path_null_or_decided_before_the_gate_is_floored(monkeypatch, how):
    """YAML path: null (set, to nothing) and a path the CUDA start decided before the gate are
    paths left to decide: the floor takes the release's where the check was leaner (the 27B's
    DPO run at 1,024 on 24 GB: no measured pair run at that length), and says it (fit.tell)."""
    from poros.core import compute
    from poros.core.card import named_card

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", quantization="nf4",
                      max_seq_length=1024, lora_rank=16, lora_alpha=32, lora_dropout=0.0,
                      per_device_batch_size=1, gradient_accumulation_steps=8,
                      deterministic=True, dataset="x.jsonl",
                      **({"path": None} if how == "null" else {}))
    if how == "null":
        assert "path" in cfg.model_fields_set
    else:
        cfg.decide_path("efficient", "decided at the CUDA start")
    cfg._reached_length = 1024
    cfg.tell_loop("dpo")
    f = F.check(cfg, F.run_planner("qwen3_5", gpu=named_card("24GB")[1], model_config=Q27,
                                   host_free_gib=64.0))
    assert f.p.path == "sequential" and "so Poros kept the default placement" in cfg.path_reason
    said = []
    F.tell(f, cfg, lambda fmt, *a: said.append(fmt % a))
    assert any("so Poros kept the default placement" in line for line in said)


def test_a_two_row_classic_batch_is_not_labelled_calibrated(monkeypatch):
    """The calibration runs took one row a pass: a classic batch of two (rows a pass 2) gets its
    own estimate, never the calibration receipt and its margin."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    for batch, calibrated in ((1, True), (2, False)):
        cfg = _told(_cfg(2048, loop=None, per_device_batch_size=batch, path="sequential",
                         block_size=4), loop="classic")
        fig = _planner()(cfg).peak_vram_allocated
        assert (fig.receipt == make.CALIBRATION_RECEIPT) is calibrated, (batch, fig.receipt)


@pytest.mark.parametrize("restored", [False, True])
def test_the_gate_says_the_tables_reason_as_the_check_decided_it(monkeypatch, restored):
    """poros train's gate: tables the plan put in host RAM say the plain words; tables the
    floor restored to the release's place say the floor's reason (Fit.offload is a reason, a
    string, both ways)."""
    from poros.cli.commands import train as cli_train
    from poros.core import compute
    from poros.preflight import fit as fit_mod

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: _gpu())
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: Q27)
    real = fit_mod.check
    reason = "kept as the release placed it (the tables in host RAM): words"

    def check(cfg, plan, **kw):
        f = real(cfg, plan, **kw)
        f.offload = reason if restored else "to fit"
        f.floor = reason if restored else None
        return f

    monkeypatch.setattr(fit_mod, "check", check)
    said = []
    ui = type("UI", (), {"print": lambda self, x: said.append(str(x))})()
    monkeypatch.setattr(cli_train, "_ui", lambda: (ui, None))
    monkeypatch.setattr(cli_train, "_plan_gate", cli_train._plan_gate)
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", dataset="synthetic",
                      max_seq_length=512, lora_dropout=0.0)
    try:
        cli_train._plan_gate(cfg, "qwen3_5", force=True)
    except SystemExit:
        pass
    text = "\n".join(said)
    assert ("kept as the release placed it" in text) is restored
    if not restored:
        assert "to leave GPU memory for training" in text


def test_a_resumes_efficient_kernel_on_eager_attention_is_planned_as_math(monkeypatch):
    """A resume whose checkpoint ran the memory-efficient kernel, on a model loaded with eager
    attention: the kernel cannot be installed there and the run takes math (apply_attention);
    the plan takes math too, by the same rule (restored_attention), and the run is not covered."""
    from poros.core.compute import restored_attention
    from poros.preflight.resume import resumed_compute

    assert restored_attention("efficient", "math", deterministic=True, sdpa=False) == "math"
    assert restored_attention("efficient", "math", deterministic=True, sdpa=True) == "efficient"
    assert restored_attention("torch", "math", deterministic=True, sdpa=True) is None
    assert restored_attention(None, "efficient", deterministic=False, sdpa=True) == "torch"
    cfg, plan, p, mc = _floor_case(max_seq_length=8192, attn_implementation="eager")
    resumed_compute(cfg, {"ran_compute": {"attention": "efficient"}})
    assert make.attention_kernel(cfg, mc.model_config, p.gpu) == "math"
    assert F.measured_placements(cfg, p, mc.model_config) == []


def test_coverage_reads_the_fused_compute_and_head_the_run_resolves(monkeypatch):
    """Without Triton on this machine the run's compute is PEFT's modules (fused off), and a
    model of the measured shape with a final logit soft cap takes the full logits on the
    classic loop: neither is the measured runs', so neither is covered."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case()
    assert F.measured_placements(cfg, p, mc.model_config)
    monkeypatch.setattr(compute, "triton_installed", lambda: False)
    cfg, plan, p, mc = _floor_case()
    assert F.measured_placements(cfg, p.model_copy(update={"gpu": p.gpu.model_copy(
        update={"source": "nvidia-smi"})}), mc.model_config) == []
    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case(shape=dict(final_logit_softcapping=30.0))
    assert make._effective_head(cfg, mc.model_config, p.gpu) == "full"
    assert F.measured_placements(cfg, p, mc.model_config) == []


def test_without_peft_or_with_a_zero_cap_the_run_is_not_covered(monkeypatch):
    """PEFT absent on a card with Triton: the loader takes native adapters, the fused compute
    does not run and the head takes the full logits; and final_logit_softcapping: 0.0 is a cap
    (the trainer reads any value set). Neither is the measured runs', so neither is covered."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case()
    here = p.model_copy(update={"gpu": p.gpu.model_copy(update={"source": "nvidia-smi"})})
    assert F.measured_placements(cfg, here, mc.model_config)
    monkeypatch.setattr(compute, "peft_imports", lambda: False)  # the probe's outcome
    assert F.measured_placements(cfg, here, mc.model_config) == []
    monkeypatch.setattr(compute, "peft_imports", lambda: True)
    cfg, plan, p, mc = _floor_case(shape=dict(final_logit_softcapping=0.0))
    assert make._softcap_of(mc.model_config) is True
    assert F.measured_placements(cfg, p, mc.model_config) == []


def test_the_plan_and_the_trainer_decide_the_fused_compute_and_the_classic_head_alike(
        monkeypatch):
    """Differential over Triton, PEFT (importable, or its import raising), adapter_backend,
    fused_compute, the final logit cap (none, 0.0, 30) on the wrapper alone, in its text config,
    on both, or on a model with no separate text config, and chunked_softcap_loss: the trainer's
    real decisions on a stand-in (the loader's _resolve_adapter_backend, RunCompute.install_dense,
    _final_logit_softcapping, RunCompute.install_head_loss, DeviceHead.fused_dense_applies) are
    the plan's (Request.of's fused compute, _effective_head) for this machine's card."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    pytest.importorskip("peft")  # the trainer's side: the torch-free lane skips it
    import itertools
    import sys
    from types import SimpleNamespace

    import torch
    from torch import nn

    from poros.core import compute, fused
    from poros.core.errors import PorosConfigError
    from poros.core.schemas import PlanGpu
    from poros.plan.receipts import Request
    from poros.train import compute as run_compute
    from poros.train import model as train_model
    from poros.train.head import DeviceHead, _Head

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    monkeypatch.setattr(fused, "available", lambda device: None)
    monkeypatch.setattr(fused, "install", lambda m: {"layers": 1, "swiglu_mlps": 0,
                                                    "linears": 0})
    monkeypatch.setattr(run_compute, "softcap_loss_refusal",
                        lambda model, head, *, fused_ran, fp32_head: (
                            None if fused_ran else "needs the fused compute"))
    monkeypatch.setattr(run_compute, "_fp32_head", lambda t: True)
    places = ("none", "outer", "inner", "both", "flat")
    cells = 0
    for triton, peft, backend, fused_set, cap, where, want in itertools.product(
            (True, False), (True, False), ("auto", "native"), (None, False),
            (0.0, 30.0), places, (False, True)):
        if where == "none" and cap != 30.0:
            continue  # no cap: one cell for every other input
        monkeypatch.setattr(compute, "triton_installed", lambda t=triton: t)
        if peft:
            monkeypatch.delitem(sys.modules, "peft", raising=False)
            import peft as _peft  # noqa: F401  -- importable again
        else:
            monkeypatch.setitem(sys.modules, "peft", None)  # its import raises ImportError
        cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl",
                          adapter_backend=backend, fused_compute=fused_set,
                          **({"chunked_softcap_loss": True} if want else {}))
        cfg.tell_loop("classic")
        outer = cap if where in ("outer", "both", "flat") else None
        inner = cap if where in ("inner", "both") else None
        text = SimpleNamespace(final_logit_softcapping=inner)
        mconf = SimpleNamespace(final_logit_softcapping=outer)
        mconf.get_text_config = (lambda: mconf) if where == "flat" else (lambda: text)
        lin = nn.Linear(8, 16, bias=False, device="meta")
        lin.weight.requires_grad_(False)
        t = SimpleNamespace(
            config=cfg, device=torch.device("cuda"), _metal=False,
            model=SimpleNamespace(config=mconf, poros_visits=False),
            _get_decoder_backbone=lambda: None, _get_lm_head=lambda: lin,
            _table_dtype=lambda w: torch.float32)
        t._final_logit_softcapping = lambda t=t: _Head._final_logit_softcapping(t)
        t._logit_scale = lambda: None
        t.head = DeviceHead(t)
        try:  # the loader's adapters, then the trainer's setup
            t._adapter_backend = train_model._resolve_adapter_backend(backend)
        except ImportError:
            continue  # adapter_backend: peft without PEFT: the load refuses it
        rc = run_compute.RunCompute(t)
        t.compute = rc
        rc.install_dense()
        try:
            rc.install_head_loss()
        except PorosConfigError:
            continue  # the chunked loss without the fused compute: refused, no run
        hidden = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        trainer_head = "chunked" if t.head.fused_dense_applies(hidden, object()) else "full"
        # the plan, for this machine's card, on config.json of the same nesting
        mc = json.loads(json.dumps(Q27))
        if where == "flat":
            mc = {**mc.pop("text_config"), **{k: v for k, v in mc.items()}}
        if outer is not None:
            mc["final_logit_softcapping"] = outer
        if inner is not None:
            mc["text_config"]["final_logit_softcapping"] = inner
        req = Request.of(cfg, "dense", triton=None, peft=None)
        where_ = (triton, peft, backend, fused_set, cap, where, want)
        assert req.fused_compute == bool(rc.ran.get("fused_compute")), where_
        assert make._effective_head(cfg, mc, gpu, req) == trainer_head, where_
        cells += 1
    print(f"fused compute and classic head differential: {cells} cells")
    assert cells == 198


def test_the_plans_classic_head_is_full_where_an_adapter_wraps_the_head(monkeypatch):
    """LoRA on q_proj and lm_head: PEFT wraps the head, which then fails the trainer's plain
    linear check (fused_dense_applies), so the classic loop takes the full logits; the plan's
    classic head does too (its head eligibility through run_head_inputs)."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    plain = _told(_cfg(4096, loop=None), loop="classic")
    assert make._effective_head(plain, Q27, _gpu()) == "chunked"
    wrapped = _told(_cfg(4096, loop=None, lora_target_modules=["q_proj", "lm_head"]),
                    loop="classic")
    assert make._effective_head(wrapped, Q27, _gpu()) == "full"


def test_an_attention_cap_on_the_wrapper_alone_is_not_the_text_models(monkeypatch):
    """attn_logit_softcapping on the wrapper only (its text config has none): the trainer reads
    its text config (no cap) and takes the memory-efficient kernel at 8,192 tokens on the 4090;
    the plan does too."""
    mc = json.loads(json.dumps(Q27))
    mc["attn_logit_softcapping"] = 50.0
    cfg = _told(_cfg(8192, loop=None), loop="classic")
    assert make.attention_kernel(cfg, mc, _gpu()) == "efficient"
    mc["text_config"]["attn_logit_softcapping"] = 50.0
    assert make.attention_kernel(cfg, mc, _gpu()) == "math"


def test_fused_compute_set_with_peft_asked_and_absent_is_refused_before_the_download(
        monkeypatch):
    """fused_compute: true, adapter_backend: peft, PEFT not importable: refused before the
    download with the release's words (poros.preflight.compute.refuse), as b7df188e1 did."""
    pytest.importorskip("torch")  # the trainer's side: the torch-free lane skips it
    import sys
    from types import SimpleNamespace

    from poros.core import compute
    from poros.core.errors import PorosConfigError
    from poros.preflight.compute import refuse

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "peft", None)
    cfg = PorosConfig(model_name_or_path="org/model-x", dataset="x.jsonl",
                      fused_compute=True, adapter_backend="peft")
    t = SimpleNamespace(config=cfg, device=SimpleNamespace(type="cuda"))
    with pytest.raises(PorosConfigError, match="fused_compute=True cannot run here: the fused "
                                               "compute needs PEFT adapters"):
        refuse(t, "dense", {}, "qwen3_5")


def test_the_planner_imports_neither_torch_nor_peft(tmp_path):
    """make_plan and the check, on a shape inside the measured coverage (where PEFT's import is
    probed, in a subprocess) and one outside it: the planning process imports no torch and no
    peft (the planner is torch-free)."""
    import subprocess
    import sys

    script = f"""
import json, sys
from poros.core import compute
compute.triton_installed = lambda: True
from poros.core.config import PorosConfig
from poros.core.schemas import PlanGpu
from poros.preflight import fit as F
mc = json.load(open({str(CONFIGS / "qwen3_8_27b.json")!r}))
gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
              source="nvidia-smi", capability=(8, 9))
for length in (4096, 1024):  # covered, then not
    cfg = PorosConfig(model_name_or_path="Qwen/Qwen3.8-27B", dataset="x.jsonl",
                      max_seq_length=length, lora_dropout=0.0)
    cfg._reached_length = length
    cfg.tell_loop("classic")
    F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=mc, host_free_gib=64.0))
print(sorted(m for m in ("torch", "peft", "transformers", "accelerate") if m in sys.modules))
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          cwd=str(REPO), timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


def test_a_peft_whose_import_raises_drops_the_coverage(tmp_path, monkeypatch):
    """A PEFT that is found but whose import raises (a stand-in on the probe's path): the
    probe's import fails as the loader's would, so the run is not covered."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case()
    here = p.model_copy(update={"gpu": p.gpu.model_copy(update={"source": "nvidia-smi"})})
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", None)
    assert F.measured_placements(cfg, here, mc.model_config)
    broken = tmp_path / "peft"
    broken.mkdir()
    (broken / "__init__.py").write_text("raise ImportError('a broken peft')\n")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}:{REPO}")
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", None)
    monkeypatch.delitem(__import__("sys").modules, "peft", raising=False)  # not imported here
    assert F.measured_placements(cfg, here, mc.model_config) == []


def test_all_linear_targets_are_the_unset_default(monkeypatch):
    """lora_target_modules: all-linear, set explicitly, is what unset resolves to (the
    loader's), and PEFT's all-linear skips the output layer: the head is not targeted even where
    its path is not known (no architectures), as for unset."""
    mc = {k: v for k, v in Q27.items() if k != "architectures"}
    assert make.output_module(mc) is None
    assert make.head_targets("all-linear", mc) is False
    assert make.head_targets(None, mc) is False
    assert make.head_targets(["q_proj"], mc) is True  # an unknown path: any other target may


@pytest.fixture
def fresh_probe(monkeypatch):
    from poros.core import compute

    monkeypatch.setattr(compute, "_PEFT_IMPORTS", None)
    monkeypatch.setattr(compute, "PEFT_PROBE_REASON", None)
    monkeypatch.setattr(compute, "_trains_here", lambda: True)
    monkeypatch.delitem(__import__("sys").modules, "peft", raising=False)
    return compute


@pytest.mark.parametrize("failure", ["timeout", "oserror", "exit", "another-file", "no-file"])
def test_the_peft_probe_never_raises_and_a_failure_is_no_peft(fresh_probe, monkeypatch,
                                                                failure):
    """The probe's child timing out, failing to start, exiting non-zero, or importing another
    PEFT than this process would (or saying no file): no PEFT, its reason recorded, cached;
    never an exception."""
    import importlib.util
    import subprocess
    from types import SimpleNamespace

    if importlib.util.find_spec("peft") is None:  # found, not imported: the child is what fails
        pytest.skip("no PEFT here")
    compute = fresh_probe
    calls = []

    def run(*a, **k):
        calls.append(a)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(a[0], 120)
        if failure == "oserror":
            raise OSError("no such interpreter")
        if failure == "exit":
            return SimpleNamespace(returncode=1, stdout=b"", stderr=b"RuntimeError: boom\n")
        return SimpleNamespace(returncode=0, stderr=b"",
                               stdout=(compute._PEFT_TAG + b"/elsewhere/peft/__init__.py\n"
                                       if failure == "another-file" else b""))

    monkeypatch.setattr(subprocess, "run", run)
    ok, why = compute.peft_probe()
    assert ok is False and why
    assert compute.peft_probe() == (False, why) and len(calls) == 1  # cached


def test_the_probe_reads_this_process_peft_without_spawning(fresh_probe, monkeypatch):
    """Where this process imported PEFT already (a train run's preflight), the loader's rule is
    in-process: no spawn, nothing more imported."""
    import subprocess
    import sys

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("spawned"))
    monkeypatch.setitem(sys.modules, "peft", type(sys)("peft"))
    assert fresh_probe.peft_probe()[0] is True


def test_a_check_no_measured_run_matches_spawns_nothing(fresh_probe, monkeypatch):
    """The 27B at 3,072 tokens on this machine's 4090: no measured row matches, so the probe is
    never spawned (it runs last, after every cheap field)."""
    import subprocess

    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("spawned"))
    cfg, plan, p, mc = _floor_case(max_seq_length=3072)
    here = p.model_copy(update={"gpu": p.gpu.model_copy(update={"source": "nvidia-smi"})})
    assert F.measured_placements(cfg, here, mc.model_config) == []
    gpu = here.gpu
    F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=mc.model_config,
                               host_free_gib=64.0))


def test_a_peft_that_does_not_import_takes_no_calibrated_fused_estimate(fresh_probe, monkeypatch):
    """The 4,096-token 27B calibration shape on this machine's 4090 with a PEFT that is found
    but does not import: the plan takes the PEFT-modules compute the run takes (no calibrated
    chunked-head figure), and the check takes no measured placement."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, plan, p, mc = _floor_case()
    local = p.gpu.model_copy(update={"source": "nvidia-smi"})
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    good = F.run_planner("qwen3_5", gpu=local, model_config=mc.model_config,
                         host_free_gib=64.0)(cfg)
    assert good.peak_vram_allocated.receipt == make.CALIBRATION_RECEIPT
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", False)
    broken = F.run_planner("qwen3_5", gpu=local, model_config=mc.model_config,
                           host_free_gib=64.0)(cfg)
    assert broken.peak_vram_allocated.receipt != make.CALIBRATION_RECEIPT
    assert F.measured_placements(cfg, broken, mc.model_config) == []


#: b7df188e1 on the 27B at 4,096 tokens (settings unset, the classic loop) on this machine's
#: card of each size: its placement and its allocated figure (GiB), no refusal on any (an
#: estimate past the card warns). Read from b7df188e1's tree with the release's own check.
RELEASE_27B_4096 = {23.52: ("efficient", False, 69.801), 47.5: ("efficient", False, 69.801),
                    79.2: ("efficient", False, 69.801)}


@pytest.mark.parametrize("total", sorted(RELEASE_27B_4096))
def test_an_uncovered_figure_is_never_below_the_releases(fresh_probe, monkeypatch, total):
    """The figure: the 27B at 4,096 tokens, its rows reaching the length, with a PEFT
    that is found but does not import (no measured run covers it): the figure the verdict
    compares with the card is the release's for that request (its plan of the same settings),
    never the lower one, and the verdict is the release's, on a 24, a 48 and an 80 GB card."""
    pytest.importorskip("torch")  # a training machine's plan (its PEFT found)
    from poros.core import compute
    from poros.core.schemas import PlanGpu
    from poros.plan.make import released

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", False)
    monkeypatch.setattr(compute, "PEFT_PROBE_REASON", "import peft failed")
    gpu = PlanGpu(name="card", total_gib=total, free_gib=total - 0.3, source="nvidia-smi",
                  capability=(8, 9))
    plan = F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=64.0)
    cfg = _told(_cfg(4096, loop=None), loop="classic")
    found = F.check(cfg, plan)
    rel = released(cfg.model_copy(deep=True))
    rel._reached_length = None
    theirs = plan(rel).peak_vram_allocated.value
    assert found.p.peak_vram_allocated.value == theirs  # the release's for this request
    path, refused, figure = RELEASE_27B_4096[total]
    assert (found.vram is not None) is refused
    if found.p.path == path and not cfg.offload_embeddings_and_head:
        assert theirs == figure  # the release's own placement: its own figure


def test_a_release_figure_past_the_card_warns_as_the_release_did(monkeypatch):
    """The 27B at 1,024 tokens, reached, on an 8 GB card: its own figure fits, the release's
    for the same request is past the card; the release's figure decides, and the run is warned
    in the estimate's own words, as b7df188e1 warned it."""
    from poros.core import compute
    from poros.core.card import named_card

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    cfg, f = _grid_cell("Qwen/Qwen3.8-27B", Q27, "qwen3_5", named_card("8GB")[1], 1024,
                        "classic", True)
    assert f.vram is None and F.over_card(f.p)
    assert f.warning == F.ESTIMATE_PAST.format(model="Qwen/Qwen3.8-27B")


def test_a_cap_carries_the_releases_estimate_warning(fresh_probe, monkeypatch):
    """The classic 27B at a 4,096-token cap on this machine's 4090 (23.5 GiB free), PEFT and
    Triton there, set to the sequential loop with block 4, the tables in host RAM and the saved
    inputs on the GPU: b7df188e1's own figure for its placement is past the card and warns;
    the cap's own figure fits; the release's warning is given, in its words."""
    from poros.core import compute
    from poros.core.schemas import PlanGpu

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    cfg = _told(_cfg(4096, reach=False, loop=None, path="sequential", block_size=4,
                     offload_embeddings_and_head=True, offload_suffix_inputs_to_cpu=False),
                loop="classic")
    f = F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=64.0))
    assert f.vram is None
    assert f.warning == F.ESTIMATE_PAST.format(model="Qwen/Qwen3.8-27B")


@pytest.mark.parametrize("why", ["fused_compute", "triton"])
def test_a_compute_that_cannot_be_fused_spawns_no_probe(fresh_probe, monkeypatch, why):
    """fused_compute: false, or no Triton here: PEFT cannot change the compute or the coverage,
    so neither the plan nor the coverage spawns the probe."""
    import subprocess

    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: why != "triton")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("spawned"))
    cfg, plan, p, mc = _floor_case(**({"fused_compute": False} if why == "fused_compute"
                                      else {}))
    here = p.model_copy(update={"gpu": p.gpu.model_copy(update={"source": "nvidia-smi"})})
    assert F.measured_placements(cfg, here, mc.model_config) == []
    F.check(cfg, F.run_planner("qwen3_5", gpu=here.gpu, model_config=mc.model_config,
                               host_free_gib=64.0))
    assert make._peft_for(cfg, mc.model_config, here.gpu, "dense", None) is False


def test_the_probe_reads_any_output_encoding(fresh_probe, monkeypatch):
    """The child's output in another encoding (latin-1, a non-UTF-8 path, bytes that decode to
    nothing): the probe reads its tagged line as a file name and never raises."""
    import importlib.util
    import os
    import subprocess
    from types import SimpleNamespace

    if importlib.util.find_spec("peft") is None:
        pytest.skip("no PEFT here")
    compute = fresh_probe
    origin = importlib.util.find_spec("peft").origin
    out = b"noise \xe9\xff\n" + compute._PEFT_TAG + os.fsencode(origin) + b"\n"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=out, stderr=b"\xff\xfe latin-1 \xe9"))
    assert compute.peft_probe()[0] is True
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout=b"\xe9", stderr=b"Traceback\n\xff\xfe broken \xe9"))
    ok, why = compute.peft_probe()
    assert ok is False and "broken" in why


def test_a_real_probe_under_latin1_output_does_not_raise(fresh_probe, monkeypatch):
    """PYTHONIOENCODING=latin-1 for the child: no exception, the same answer."""
    import importlib.util

    if importlib.util.find_spec("peft") is None:
        pytest.skip("no PEFT here")
    monkeypatch.setenv("PYTHONIOENCODING", "latin-1")
    assert fresh_probe.peft_probe()[0] is True


class _FailingTuners:
    """A meta-path hook in this process alone failing ``peft.tuners`` (the child sees none)."""

    def find_spec(self, name, path=None, target=None):
        import importlib.machinery

        if name != "peft.tuners":
            return None
        return importlib.machinery.ModuleSpec(name, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        raise ImportError("peft.tuners is broken here")


def test_a_loader_that_goes_native_after_the_gate_drops_the_coverage(fresh_probe, monkeypatch):
    """The covered 4,096-token 27B on this machine's 4090, the probe's child importing PEFT fine,
    but a hook in this process alone failing peft.tuners: at the run's own load the loader takes
    native adapters, so the coverage drops before the weights, and the run takes the release's
    figure where it was leaner (no measured placement stands)."""
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    import sys

    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)  # the child's answer at the gate
    cfg, plan, p, mc = _floor_case()
    local = p.gpu.model_copy(update={"source": "nvidia-smi"})
    here = F.run_planner("qwen3_5", gpu=local, model_config=mc.model_config, host_free_gib=64.0)
    asked = cfg.model_copy(deep=True)
    F.check(cfg, here)
    assert F.measured_placements(cfg, here(cfg), mc.model_config)  # covered at the gate
    monkeypatch.setattr(cli_train, "_at_data_length",
                        lambda c: (c.model_copy(deep=True), ""))  # the rows proven, as there
    for name in [m for m in sys.modules if m == "peft" or m.startswith("peft.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_FailingTuners(), *sys.meta_path])
    dropped = cli_train._coverage_at_the_load(cfg, asked, here)  # asked: its rows reach
    assert dropped is not None and "native" in dropped[1]
    assert compute._PEFT_IMPORTS is False and "native" in compute.PEFT_PROBE_REASON
    assert F.measured_placements(cfg, here(cfg), mc.model_config) == []
    rel = make.released(cfg.model_copy(deep=True))
    rel._reached_length = None
    f = F.check(cfg.model_copy(deep=True), here)
    assert f.p.peak_vram_allocated.value >= here(rel).peak_vram_allocated.value - 1e-9


def _gate_hook(monkeypatch, cfg, *, force, proven, proof=None, files=None):
    """poros train's gate on ``cfg`` (this machine's 4090, the 27B's config.json): the hook it
    hands the load. ``proven``: the gate proved the length itself."""
    from types import SimpleNamespace

    from poros.cli.commands import train as cli_train
    from poros.core.schemas import PlanGpu

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: gpu)
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: Q27)
    said = []
    ui = SimpleNamespace(print=lambda x: said.append(str(x)))
    monkeypatch.setattr(cli_train, "_ui", lambda: (ui, None))
    monkeypatch.setattr(cli_train, "_proven",
                        lambda c, n, tokens_from=None: (True if proven else proof))
    monkeypatch.setattr(cli_train, "_proof",
                        lambda c, n, tokens_from=None: ((True if proven else proof), files))
    hook = cli_train._plan_gate(cfg, "qwen3_5", force=force)
    return hook, said


def test_the_load_rechecks_on_the_resolved_path_and_the_loads_own_evidence(fresh_probe,
                                                                           monkeypatch):
    """The 27B at 2,048 tokens, path left unset, its length proven only at the load (built rows,
    a resume): the load's hook proves the length from what the load built and resumes from, and
    the coverage re-check sees exactly that config, its resolved path (efficient), the measured
    placement the gate granted."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    cfg = _told(_cfg(2048, loop=None), loop="classic")
    cfg._reached_length = None
    hook, said = _gate_hook(monkeypatch, cfg, force=True, proven=False)
    seen = {}

    def reached(asked, here, built=None, resume_from=None, snapshot=None):
        seen.update(built=built, resume_from=resume_from)
        at = asked.model_copy(deep=True)
        at._reached_length = at.max_seq_length
        return at

    real = cli_train._coverage_at_the_load

    def coverage(c, at, here, granted=None):
        seen["at"] = at._reached_length
        seen["granted"] = real(c, at, here, granted=granted)
        return None

    monkeypatch.setattr(cli_train, "_reached_at_the_load", reached)
    monkeypatch.setattr(cli_train, "_coverage_at_the_load", coverage)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    hook(built=("tok", "data", None), resume_from="ckpt")
    assert seen["built"] == ("tok", "data", None) and seen["resume_from"] == "ckpt"
    assert seen["at"] == 2048
    assert cfg.path in (None, "efficient")
    # and on the resolved path the re-check finds the measured placement and takes no action
    monkeypatch.setattr(cli_train, "_not_the_measured_compute",
                        lambda c, mc=None: "the loader takes native adapters")
    at = cfg.model_copy(deep=True)
    at._reached_length = 2048
    dropped = real(cfg, at, F.planner_here("qwen3_5", Q27))
    assert dropped is not None and "native" in dropped[1]


@pytest.mark.parametrize("force", [False, True])
def test_a_coverage_dropped_at_the_load_is_said_and_refused_as_the_gate_does(fresh_probe,
                                                                             monkeypatch, force):
    """Where the load's re-check drops the coverage, its check is said as the gate says one:
    the reason in words (COVERAGE_DROPPED), the warning, and a refusal (passed with --force)."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    from poros.core.arch_registry import registry_type
    from poros.core.schemas import PlanGpu
    from poros.plan.configs import read_model_config, shipped_config

    big = "Qwen/Qwen2.5-72B-Instruct"
    mc = shipped_config(big) or read_model_config(big)
    if mc is None:
        pytest.skip("no packaged config.json for the 72B")
    small = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=11.5,
                    source="nvidia-smi", capability=(8, 9))
    refused_cfg, refused = _grid_cell(big, mc, registry_type(mc), small, 1024, "classic", True,
                                      host=16.0)
    cfg = _told(_cfg(2048, loop=None), loop="classic")
    hook, said = _gate_hook(monkeypatch, cfg, force=force, proven=True)
    assert refused.vram is not None  # a refusal the gate would give
    fake = refused
    monkeypatch.setattr(cli_train, "_coverage_at_the_load",
                        lambda c, at, here, **k: (fake, "the loader takes native adapters"))
    import typer

    if fake.vram is not None and not force:
        with pytest.raises(typer.Exit):
            hook()
    else:
        assert hook() is True
    assert any("so no measured run covers this compute" in line for line in said)


def test_the_fused_linears_condition_is_read_before_the_weights(monkeypatch):
    """A twin of the measured shape where the fused install would route nothing: bitsandbytes'
    NF4 linear (fused._static_ok's) not importable here. The load's own compute check says so
    before the weights, so the coverage drops."""
    pytest.importorskip("torch")
    import sys

    from poros.cli.commands import train as cli_train

    monkeypatch.setattr("poros.train.model._resolve_adapter_backend", lambda b: "peft")
    monkeypatch.setattr("poros.core.fused.available", lambda device=None: None)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "bitsandbytes", None)
    monkeypatch.setitem(sys.modules, "bitsandbytes.nn", None)
    cfg = _told(_cfg(4096, loop=None), loop="classic")
    why = cli_train._not_the_measured_compute(cfg)
    assert why and "fused linears cannot be built" in why


def test_the_probe_reads_its_tag_after_output_without_a_newline(fresh_probe, monkeypatch):
    """An import that prints without a newline before the child's tagged line: the child writes
    a newline first, and the parent reads the last tagged line."""
    import importlib.util
    import os
    import subprocess
    from types import SimpleNamespace

    if importlib.util.find_spec("peft") is None:
        pytest.skip("no PEFT here")
    compute = fresh_probe
    origin = importlib.util.find_spec("peft").origin
    out = (b"printed by an import" + b"\n" + compute._PEFT_TAG + b"/not/this\n"
           + compute._PEFT_TAG + os.fsencode(origin) + b"\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0, stdout=out, stderr=b""))
    assert compute.peft_probe()[0] is True
    assert compute._tagged_file(b"no newline" + compute._PEFT_TAG + b"x") == ""


def test_no_headroom_warning_without_a_figure():
    """A run with no known peak is never told it is short of headroom."""
    from types import SimpleNamespace

    from poros.core.schemas import Figure

    p = _planner()(_cfg(512))
    unknown = p.model_copy(update={"peak_vram_allocated": Figure(
        value=None, unit="GiB", source="unknown", why="no measured run of this config")})
    found = SimpleNamespace(warning=None, vram=None, p=unknown, advice=None)
    F._short_of_headroom(_cfg(512), _planner(), lambda c: c, found)
    assert found.warning is None


def test_a_caps_release_warning_is_the_releases_whole_text(fresh_probe, monkeypatch):
    """The release's estimate warning at a cap carries its block_size advice in its own words
    ("block_size is never changed for you"), where it had advice."""
    from poros.core import compute
    from poros.core.schemas import PlanGpu

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    cfg = _told(_cfg(4096, reach=False, loop=None, path="sequential", block_size=4,
                     offload_embeddings_and_head=True, offload_suffix_inputs_to_cpu=False),
                loop="classic")
    f = F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=64.0))
    head = F.ESTIMATE_PAST.format(model="Qwen/Qwen3.8-27B")
    assert f.warning.startswith(head)
    rest = f.warning[len(head):]
    assert rest == "" or rest.endswith("; block_size is never changed for you")


def test_peft_false_from_an_unfused_compute_changes_nothing_the_run_says(monkeypatch):
    """_peft_for answers False where the compute cannot be fused (fused_compute false, no
    Triton): with adapter_backend peft on a machine with PEFT, the plan's fused compute, its
    figures and its warnings are those of PEFT taken as present; no PEFT_MISSING is reached."""
    from poros.core import compute
    from poros.core.compute import dense_fused
    from poros.plan.receipts import Request

    cfg = _told(_cfg(4096, loop=None, fused_compute=False, adapter_backend="peft"),
                loop="classic")
    for peft in (False, True):
        assert dense_fused(cfg, cuda=True, triton=True, peft=peft).fused is False
        assert Request.of(cfg, "dense", triton=True, peft=peft).fused_compute is False
    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    with_peft = make.make_plan(cfg, model_type="qwen3_5", support="validated", entry="dense",
                               gpu=_gpu(), model_config=Q27)
    monkeypatch.setattr(make, "_peft_for", lambda *a, **k: False)
    without = make.make_plan(cfg, model_type="qwen3_5", support="validated", entry="dense",
                             gpu=_gpu(), model_config=Q27)
    assert with_peft.warnings == without.warnings
    assert with_peft.peak_vram_allocated == without.peak_vram_allocated


def test_the_installers_own_kernel_fit_is_read_before_the_weights(monkeypatch):
    """The installer's own fit check (fused.fit.reason, the kernels launched at the padded rank,
    the compute dtype and the rotary head size) refusing on this card: the load's compute check
    says it before the weights, so the coverage drops; it is called as the installer calls it."""
    pytest.importorskip("torch")
    pytest.importorskip("bitsandbytes")
    import torch

    from poros.cli.commands import train as cli_train
    from poros.core.fused import fit

    seen = []
    monkeypatch.setattr("poros.train.model._resolve_adapter_backend", lambda b: "peft")
    monkeypatch.setattr("poros.core.fused.available", lambda device=None: None)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(fit, "reason", lambda rp, dtype, head_dim=None: seen.append(
        (rp, dtype, head_dim)) or "LoRA rank 16 (padded): more shared memory than this card has")
    cfg = _told(_cfg(4096, loop=None), loop="classic")
    why = cli_train._not_the_measured_compute(cfg, Q27)
    assert why and "shared memory" in why
    assert seen == [(16, torch.bfloat16, None)]  # the 27B runs no fused rotary kernel


def test_a_setting_resolved_after_the_gate_is_read_as_the_run_will(fresh_probe, monkeypatch):
    """cuda_expandable_segments left unset with the environment configuring torch's allocator
    off: the plan's coverage reads it as the run will (the environment's), so no measured
    placement is granted on the default; and a field the run changes after the gate (a grant of
    trust_remote_code) drops a granted coverage at the run's own load."""
    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    cfg, plan, p, mc = _floor_case()
    local = p.gpu.model_copy(update={"source": "nvidia-smi"})
    here = F.run_planner("qwen3_5", gpu=local, model_config=mc.model_config, host_free_gib=64.0)
    assert F.measured_placements(cfg, here(cfg), mc.model_config)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    assert F.measured_placements(cfg, here(cfg), mc.model_config) == []
    monkeypatch.delenv("PYTORCH_ALLOC_CONF")
    asked = cfg.model_copy(deep=True)
    F.check(cfg, here)
    assert cfg._measured_placement is not None
    cfg.trust_remote_code = True  # granted after the gate
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    dropped = cli_train._coverage_at_the_load(cfg, asked, here)
    assert dropped is not None and dropped[1] == cli_train.COVERAGE_FIELDS


def test_a_scan_without_a_witness_leaves_the_proof_to_the_loads_built_rows(fresh_probe,
                                                                           monkeypatch):
    """A bounded scan that found no row filling the length (False: the first pairs short, a
    later one long) is no proof: the load's hook proves the length from the rows it built."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    cfg = _told(_cfg(4096, loop=None), loop="dpo")
    cfg._reached_length = None
    hook, said = _gate_hook(monkeypatch, cfg, force=True, proven=False, proof=False)
    seen = {}

    def reached(asked, here, built=None, resume_from=None, snapshot=None):
        seen["built"] = built
        at = asked.model_copy(deep=True)
        at._reached_length = at.max_seq_length
        return at

    monkeypatch.setattr(cli_train, "_reached_at_the_load", reached)
    hook(built=("tok", "257 pairs", None))
    assert seen["built"] == ("tok", "257 pairs", None)


def test_the_cli_says_the_releases_block_advice_at_a_cap(fresh_probe, monkeypatch):
    """The 27B at a 2,048-token cap on this machine's 4090: b7df188e1's warning names a smaller
    block; the gate says that advice."""
    from types import SimpleNamespace

    from poros.cli.commands import train as cli_train
    from poros.core import compute
    from poros.core.schemas import PlanGpu

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    gpu = PlanGpu(name="card", total_gib=23.52, free_gib=23.22, source="nvidia-smi",
                  capability=(8, 9))
    cfg = _told(_cfg(2048, reach=False, loop=None), loop="classic")
    f = F.check(cfg, F.run_planner("qwen3_5", gpu=gpu, model_config=Q27, host_free_gib=64.0))
    assert f.advice and "block_size: 1" in f.advice
    said = []
    monkeypatch.setattr(cli_train, "_ui", lambda: (SimpleNamespace(
        print=lambda x: said.append(str(x))), None))
    cli_train._tell_fit(cfg, f, True)
    assert any("block_size" in line for line in said)


@pytest.mark.parametrize("field, value", [("cuda_expandable_segments", False),
                                          ("trust_remote_code", True)])
def test_a_retry_after_a_later_resolution_grants_no_measured_placement(fresh_probe, monkeypatch,
                                                                        field, value):
    """A field the run resolves after the gate (a driver refusing expandable segments, so the
    live config records False; a trust_remote_code grant): the load's retry is built from the
    live config, so it grants no measured placement, the config keeps none, and its figure is
    the uncovered one (the release's floor)."""
    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    cfg, plan, p, mc = _floor_case()
    local = p.gpu.model_copy(update={"source": "nvidia-smi"})
    here = F.run_planner("qwen3_5", gpu=local, model_config=mc.model_config, host_free_gib=64.0)
    asked = cfg.model_copy(deep=True)
    F.check(cfg, here)
    assert cfg._measured_placement is not None
    setattr(cfg, field, value)  # as the run resolved it after the gate
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    dropped = cli_train._coverage_at_the_load(cfg, asked, here)
    assert dropped is not None
    fit, why = dropped
    assert why == cli_train.COVERAGE_FIELDS
    assert cfg._measured_placement is None and getattr(cfg, field) == value
    assert F.measured_placements(cfg, fit.p, mc.model_config) == []
    rel = make.released(cfg.model_copy(deep=True))
    rel._reached_length = None
    assert fit.p.peak_vram_allocated.value >= here(rel).peak_vram_allocated.value - 1e-9


def test_a_classic_runs_negative_scan_stages_the_tokenizer_once(fresh_probe, monkeypatch,
                                                                 tmp_path):
    """A classic run, a local model whose tokenizer is here, rows too short: the gate's scan
    answers (no row fills the length) and the load takes that answer: the tokenizer is staged
    once, never again at the load."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    staged = []
    monkeypatch.setattr("poros.core.tokenizer.local_tokenizer",
                        lambda model, revision=None: staged.append(model) or _Words())
    cli_train._tokenizer_kept.cache_clear()
    cli_train._proven_for.cache_clear()
    data = tmp_path / "rows.jsonl"
    data.write_text("".join('{"text": "a few words"}\n' for _ in range(20)))
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_dropout=0.0)
    cfg.tell_loop("classic")
    from types import SimpleNamespace

    from poros.core.schemas import PlanGpu

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: gpu)
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: Q27)
    monkeypatch.setattr(cli_train, "_ui", lambda: (SimpleNamespace(print=lambda x: None), None))
    # the snapshot the load fetches holds the tokenizer files the gate's proof was made with
    monkeypatch.setattr(cli_train, "_tokenizer_files", lambda name, revision: "the same files")
    hook = cli_train._plan_gate(cfg, "qwen3_5", force=True)
    hook()
    assert len(staged) == 1
    cli_train._tokenizer_kept.cache_clear()
    cli_train._proven_for.cache_clear()


def _real_gate(monkeypatch, cfg, *, force=True, config=Q27):
    """poros train's real gate on ``cfg`` on this machine's 4090 (the 27B's config.json): the
    callback it hands the load, and what it said."""
    from types import SimpleNamespace

    from poros.cli.commands import train as cli_train
    from poros.core.schemas import PlanGpu

    gpu = PlanGpu(name="NVIDIA GeForce RTX 4090", total_gib=23.52, free_gib=23.5,
                  source="nvidia-smi", capability=(8, 9))
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: gpu)
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: config)
    said = []
    monkeypatch.setattr(cli_train, "_ui", lambda: (SimpleNamespace(
        print=lambda x: said.append(str(x))), None))
    return cli_train._plan_gate(cfg, "qwen3_5", force=force), said


def test_a_first_runs_shorter_witness_at_the_load_re_decides_through_the_gates_callback(
        fresh_probe, monkeypatch, tmp_path):
    """The 27B, max_seq_length unset, its tokenizer not here at the gate, a row filling 1,024
    tokens: the gate plans the data's length (1,024, still unset) as a cap; at the load, through
    the gate's own callback, the fetched tokenizer proves 1,024 and the run is placed again for
    rows that long. The live training limit is never touched."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    monkeypatch.setattr(cli_train, "_tokenizer_here", _in_a_folder(_Words()))
    cli_train._proven_for.cache_clear()
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "w " * 1100 + '"}\n')
    cfg = _data_cfg(data, quantization="nf4", lora_dropout=0.0)
    assert "max_seq_length" not in cfg.model_fields_set
    limit = cfg.max_seq_length
    hook, said = _real_gate(monkeypatch, cfg)
    assert cfg._reached_length is None  # a cap at the gate: no tokenizer to prove it
    assert hook() is True  # placed again at the load
    assert cfg._reached_length == 1024 and cfg.max_seq_length == limit
    assert "max_seq_length" not in cfg.model_fields_set
    cli_train._proven_for.cache_clear()


def test_a_covered_run_planned_at_its_datas_length_keeps_its_coverage_at_the_load(
        fresh_probe, monkeypatch):
    """A run planned at a length its data proves (4,096, the copy still reading as unset) while
    its own limit reads 8,192: the load's re-check, through the gate's callback, compares at the
    planned length, so no spurious COVERAGE_FIELDS fires and the reached 4,096 placement and
    figure stand; the live limit stays 8,192."""
    pytest.importorskip("torch")  # the load reads the streamed loader's snapshot: the trainer's
    from poros.cli.commands import train as cli_train
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)

    def planned(c, tokens_from=None):
        at = c.model_copy(update={"max_seq_length": 4096})
        at.model_fields_set.discard("max_seq_length")
        at._reached_length = 4096
        return at, "your data"

    monkeypatch.setattr(cli_train, "_at_data_length", planned)
    monkeypatch.setattr(cli_train, "_proven", lambda c, n, tokens_from=None: True)
    monkeypatch.setattr(cli_train, "_proof", lambda c, n, tokens_from=None: (True, None))
    cfg = _told(_cfg(8192, reach=False, loop=None), loop="classic")
    hook, said = _real_gate(monkeypatch, cfg)
    granted = cfg._measured_placement
    assert granted is not None
    placed = (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head)
    assert hook() is False
    assert not any(cli_train.COVERAGE_FIELDS in line for line in said)
    assert cfg._measured_placement == granted
    assert (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head) == placed
    assert cfg.max_seq_length == 8192


def _granted_then_loaded(monkeypatch, fetched_config, *, model="Qwen/Qwen3.8-27B", proof=None):
    """The 27B at 4,096 on a 4090 (a measured run's length), proven at the gate, the
    gate's planner reading the 27B's config.json and the gate granting the measured placement;
    the snapshot the load takes holding ``fetched_config``. (hook, what was said, the config)."""
    from poros.cli.commands import train as cli_train

    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    cfg = _told(_cfg(4096, model=model, loop=None), loop="classic")
    hook, said = _gate_hook(monkeypatch, cfg, force=True, proven=True, files=proof)
    return hook, said, cfg


def _release_at(cfg, config):
    """The release's placement and figure for ``cfg``'s request on a planner reading ``config``."""
    from poros.preflight.fit import check

    rel = cfg.model_copy(deep=True)
    rel._measured_placement = None
    found = check(rel, _planner(config=config))
    return (found.p.path, rel.offload_embeddings_and_head), found


def _vocab(config, n):
    out = json.loads(json.dumps(config))
    (out.get("text_config") or out)["vocab_size"] = n
    return out


def test_a_snapshot_the_load_fetches_with_another_vocabulary_drops_coverage_before_the_weights(
        fresh_probe, monkeypatch, loaders_snapshot):
    """The gate read a cached config.json of the measured 27B's shape and granted the measured
    placement; the snapshot the load fetches has a larger vocabulary (a shape no measured run
    had). Before the weights the load drops the coverage, said as COVERAGE_SHAPE, and the run is
    placed again on the fetched shape: no measured placement, and the release's placement and
    figure for that shape."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    loaders_snapshot["config"] = bigger
    told = []
    real_tell = cli_train._tell_fit
    monkeypatch.setattr(cli_train, "_tell_fit",
                        lambda c, fit, force, **kw: told.append(fit) or real_tell(c, fit, force,
                                                                                 **kw))
    hook, said, cfg = _granted_then_loaded(monkeypatch, bigger)
    gate_placement = cfg._measured_placement
    assert gate_placement is not None and len(told) == 1  # granted on the cached read
    assert hook() is True
    assert any(cli_train.COVERAGE_SHAPE in line for line in said)
    assert cfg._measured_placement is None
    assert loaders_snapshot["fetches"] == 1
    placed, release = _release_at(_told(_cfg(4096, loop=None), loop="classic"), bigger)
    assert (cfg.path, cfg.offload_embeddings_and_head) == placed
    assert len(told) == 2  # the uncovered fit, told as the gate tells it
    # the release's figure on the fetched shape (the larger vocabulary's), not the measured
    # run's on the cached one
    assert told[1].p.peak_vram_allocated.value == release.p.peak_vram_allocated.value
    assert told[1].p.peak_vram_allocated.value > told[0].p.peak_vram_allocated.value
    assert told[1].vram == release.vram  # what the gate would refuse, as the release would


def test_the_same_snapshot_at_the_load_keeps_the_gates_coverage(fresh_probe, monkeypatch,
                                                                loaders_snapshot):
    """The snapshot the load fetches holds the config.json the gate read: the coverage and its
    placement stand, nothing is said again, and the load takes that one fetch."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train
    from poros.train import streamed_load

    hook, said, cfg = _granted_then_loaded(monkeypatch, Q27)
    granted = cfg._measured_placement
    placed = (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head)
    with streamed_load.load_attempt("Qwen/Qwen3.8-27B") as attempt:
        assert granted is not None and hook() is False
        # the load takes the attempt's one snapshot: no second request
        assert streamed_load._resolve_checkpoint_dir("Qwen/Qwen3.8-27B") == attempt.snapshot
    assert cfg._measured_placement == granted
    assert (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head) == placed
    assert not any(cli_train.COVERAGE_SHAPE in line for line in said)
    assert loaders_snapshot["fetches"] == 1


def test_a_downloaded_model_keeps_the_gates_coverage(fresh_probe, monkeypatch, tmp_path,
                                                     no_tokenizer_by_name):
    """The model is on this machine already, as after a first run: the gate reads its tokenizer
    from the Hub cache, the load takes that same snapshot, and the coverage and its placement
    stand. (Nothing about tokenizer files is stood in for but where the cache is.)"""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train
    from poros.train import streamed_load
    from tests.conftest import hub_holding_configs

    model = "Qwen/Qwen3.8-27B"
    here = hub_holding_configs(monkeypatch, tmp_path / "hub", model, more={
        model: {"revision": "a" * 40, "fields": Q27}})
    snapshot = next(here.glob("models--*/snapshots/*"))
    (snapshot / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(streamed_load, "_fetched", lambda name, revision=None: str(snapshot))
    monkeypatch.setattr(cli_train, "_tokenizer_files", no_tokenizer_by_name)
    held = cli_train._tokenizer_files(model, None)
    assert held is not None and held == cli_train._tokenizer_files(str(snapshot), None)

    hook, said, cfg = _granted_then_loaded(monkeypatch, Q27, proof=held)
    granted = cfg._measured_placement
    placed = (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head)
    with streamed_load.load_attempt(model):
        assert granted is not None and hook() is False
    assert cfg._measured_placement == granted
    assert (cfg.path, cfg.block_size, cfg.offload_embeddings_and_head) == placed


def test_a_local_folder_is_read_where_it_is_and_fetches_nothing(fresh_probe, monkeypatch,
                                                               loaders_snapshot, tmp_path):
    """A local folder (no Hub): the load reads its config.json where it is, nothing is fetched,
    and the coverage the gate granted stands."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    (tmp_path / "config.json").write_text(json.dumps(Q27))
    hook, said, cfg = _granted_then_loaded(monkeypatch, Q27, model=str(tmp_path))
    granted = cfg._measured_placement
    assert granted is not None and hook() is False
    assert cfg._measured_placement == granted
    assert not any(cli_train.COVERAGE_SHAPE in line for line in said)
    assert loaders_snapshot["fetches"] == 0


def test_a_retry_after_a_snapshot_change_plans_on_the_fetched_shape(fresh_probe, monkeypatch,
                                                                    loaders_snapshot):
    """Where the fetched snapshot differs from the gate's read, the load's re-decision and the
    coverage retry both plan on the fetched config.json: the planner they are handed reads it."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    loaders_snapshot["config"] = bigger
    seen = []
    real = cli_train._coverage_at_the_load

    def coverage(c, at, here, **granted):
        seen.append(here.model_config)
        return real(c, at, here, **granted)

    monkeypatch.setattr(cli_train, "_coverage_at_the_load", coverage)
    hook, said, cfg = _granted_then_loaded(monkeypatch, bigger)
    hook()
    assert seen == [bigger]


def test_the_trainers_check_after_the_load_plans_on_the_snapshot_the_load_read(monkeypatch,
                                                                              tmp_path):
    """train()'s check at the length (a run whose limit was left unset: the load deferred it)
    plans on config.json as the load read it, the snapshot it fetched, never the cache's older
    file the check before the download read: a coverage the load dropped is not granted again
    on the older shape."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.preflight import fit
    from poros.train.trainer import PorosTrainer

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    (tmp_path / "config.json").write_text(json.dumps(bigger))
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: Q27)
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: _gpu())
    planned = []

    class Stop(Exception):
        pass

    def check(cfg, plan, **k):
        planned.append(plan.model_config)
        raise Stop

    monkeypatch.setattr(fit, "check", check)
    cfg = _cfg(4096)
    trainer = SimpleNamespace(_fit_check=True, _metal=False, device=SimpleNamespace(type="cuda"),
                              _fit_deferred=True, _planned_seq=4096, config=cfg,
                              _fit_entry="dense", _fit_host=True,
                              _loaded_snapshot=str(tmp_path))  # its own load's snapshot
    with pytest.raises(Stop):
        PorosTrainer._fit_at_length(trainer)
    assert planned == [bigger]


class _Pairs(_Words):
    """Another tokenizer of the same model's dimensions (other merges): a token every two
    words, so every row is half as long."""

    def __call__(self, text, add_special_tokens=True, truncation=False, max_length=None):
        words = text.split()
        ids = [" ".join(words[i:i + 2]) for i in range(0, len(words), 2)]
        return {"input_ids": ids[:max_length] if truncation and max_length else ids}


def _first_proven_at_the_load(monkeypatch, tmp_path, loaders_snapshot, fetched_config):
    """The 27B classic at 4,096 on the 4090: no tokenizer on this machine at the gate (a cap, no
    coverage), a row of 5,000 words; the snapshot the load fetches holds ``fetched_config`` and
    a tokenizer that proves the row reaches 4,096. (the hook, what was said, the config)."""
    from poros.cli.commands import train as cli_train

    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    monkeypatch.setattr(cli_train, "_tokenizer_here", _in_a_folder(_Words()))
    cli_train._proven_for.cache_clear()
    loaders_snapshot["config"] = fetched_config
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_rank=16, lora_alpha=32,
                    lora_dropout=0.0, gradient_accumulation_steps=8, per_device_batch_size=1)
    hook, said = _real_gate(monkeypatch, cfg)
    assert cfg._reached_length is None and cfg._measured_placement is None  # a cap
    return hook, said, cfg


def test_a_first_proven_run_is_granted_coverage_on_the_fetched_shape_only(
        fresh_probe, monkeypatch, tmp_path, loaders_snapshot):
    """Length first proven at the load (no tokenizer at the gate): the re-decision that can
    grant a measured placement plans on the snapshot the loader fetched. Its config.json of the
    measured shape: the measured placement is granted. A larger vocabulary than the cache's:
    none is granted, and the run takes the release's placement for that shape."""
    pytest.importorskip("torch")
    from poros.cli import train_cmd
    from poros.cli.commands import train as cli_train

    hook, said, cfg = _first_proven_at_the_load(monkeypatch, tmp_path, loaders_snapshot, Q27)
    with train_cmd._one_load_attempt(cfg.model_name_or_path):  # as train_cmd's load takes it
        assert hook() is True and cfg._reached_length == 4096
    assert cfg._measured_placement is not None  # the measured shape: granted at the load
    cli_train._proven_for.cache_clear()

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    hook, said, cfg = _first_proven_at_the_load(monkeypatch, tmp_path, loaders_snapshot, bigger)
    with train_cmd._one_load_attempt(cfg.model_name_or_path):
        assert hook() is True and cfg._reached_length == 4096
    assert cfg._measured_placement is None  # never granted on the cache's older shape
    placed, _ = _release_at(_told(_cfg(4096, loop=None), loop="classic"), bigger)
    assert (cfg.path, cfg.offload_embeddings_and_head) == placed
    cli_train._proven_for.cache_clear()


def test_a_recipes_built_rows_are_placed_on_the_fetched_shape(fresh_probe, monkeypatch,
                                                              tmp_path, loaders_snapshot):
    """A recipe run whose length its built rows prove at the load (rows held out: the gate
    proves nothing): its re-decision plans on the snapshot the loader fetched, never the gate's
    cached read."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    loaders_snapshot["config"] = bigger
    seen = []
    real = cli_train._redecide

    def redecide(cfg, asked, here, *a, **k):
        seen.append(here.model_config)
        return real(cfg, asked, here, *a, **k)

    monkeypatch.setattr(cli_train, "_redecide", redecide)
    monkeypatch.setattr(cli_train, "_proven", lambda c, n, tokens_from=None: None)  # held out
    monkeypatch.setattr(cli_train, "_proof", lambda c, n, tokens_from=None: (None, None))
    cfg = _told(_cfg(4096, reach=False, loop=None), loop="sft")
    hook, said = _real_gate(monkeypatch, cfg)
    hook()
    assert seen == [bigger]


def test_the_loads_planner_takes_the_family_its_fetched_config_names(monkeypatch, tmp_path):
    """The planner at the load takes the family the fetched config.json names (registry_type,
    as the trainer routes it), not the gate's: a dense id whose snapshot is now a MoE plans as
    the MoE the trainer loads, and no measured run covers it."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train
    from poros.core.arch_registry import registry_type

    moe = json.loads((CONFIGS / "qwen3_6_35b_a3b.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(moe))
    monkeypatch.setattr(cli_train, "_loaders_snapshot", lambda cfg: str(tmp_path))
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: _gpu())
    cfg = _told(_cfg(4096, loop=None), loop="classic")
    files = cli_train._the_loads_files(cfg, _planner(), "qwen3_5", needed=True)
    assert files.snapshot == str(tmp_path) and files.plan.model_config == moe
    planned = files.plan(cfg)
    assert planned.entry == _planner(model_type=registry_type(moe), config=moe)(cfg).entry
    assert planned.entry != "dense"
    assert F.coverage_config(files.plan) == moe and not F._measured_shape(moe)


@pytest.mark.parametrize("same", [True, False])
def test_the_gates_length_proof_holds_only_for_the_tokenizer_files_it_was_made_with(
        fresh_probe, monkeypatch, tmp_path, loaders_snapshot, same):
    """The gate proved 4,096 reached with the tokenizer in the cache and granted the measured
    placement. The snapshot the load fetches: the same tokenizer files, the proof and the
    coverage stand; other files (the same dimensions, other merges: every row half as long),
    the proof is made again with them, the witness is gone, and the coverage is withdrawn
    (COVERAGE_WITNESS), the run placed at the cap as the release places it."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    fetched = _Words() if same else _Pairs()
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: (
        fetched if Path(str(model)).is_dir() else _Words()))
    monkeypatch.setattr(cli_train, "_tokenizer_files", lambda name, revision: (
        "the cache's files" if same or not Path(str(name)).is_dir() else "other files"))
    cli_train._proven_for.cache_clear()
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_rank=16, lora_alpha=32,
                    lora_dropout=0.0, gradient_accumulation_steps=8, per_device_batch_size=1)
    hook, said = _real_gate(monkeypatch, cfg)
    granted = cfg._measured_placement
    assert cfg._reached_length == 4096 and granted is not None  # proven and granted at the gate
    changed = hook()
    if same:
        assert changed is False and cfg._measured_placement == granted
        assert not any(cli_train.COVERAGE_WITNESS in line for line in said)
    else:
        assert changed is True and cfg._measured_placement is None
        assert any(cli_train.COVERAGE_WITNESS in line for line in said)
        assert cfg._reached_length is None  # planned at the cap now
    cli_train._proven_for.cache_clear()


def test_a_refused_load_attempt_leaves_no_snapshot_for_a_later_one(monkeypatch,
                                                                   loaders_snapshot):
    """A snapshot fetched for a load attempt that stops before its load takes it (a refusal at
    the load's check) ends with that attempt, so a retry in the same process fetches its own
    (the branch may have moved) rather than training the refused one's."""
    pytest.importorskip("torch")
    import typer

    from poros.cli import train_cmd
    from poros.train import streamed_load

    with pytest.raises(typer.Exit):
        with train_cmd._one_load_attempt("Qwen/Qwen3.8-27B") as attempt:
            streamed_load.prefetch("Qwen/Qwen3.8-27B")
            assert attempt.snapshot is not None  # fetched for this attempt
            raise typer.Exit(code=3)  # the load's check refused it
    assert streamed_load.held("Qwen/Qwen3.8-27B") is None
    with train_cmd._one_load_attempt("Qwen/Qwen3.8-27B") as retry:  # the retry
        assert streamed_load._resolve_checkpoint_dir("Qwen/Qwen3.8-27B") == retry.snapshot
    assert retry.snapshot != attempt.snapshot
    assert loaders_snapshot["fetches"] == 2  # its own fetch, not the refused attempt's


def test_two_attempts_of_one_model_each_load_their_own_snapshot(monkeypatch):
    """Two load attempts of one model, interleaved (another revision's beside it): each loads
    the snapshot it fetched; one ending neither drops nor replaces the other's, and inside an
    attempt the model is never fetched twice."""
    pytest.importorskip("torch")
    import contextvars

    from poros.train import streamed_load

    fetches = []
    monkeypatch.setattr(streamed_load, "_fetched", lambda name, revision=None: (
        fetches.append(revision) or f"/hub/snapshots/{'a' if revision is None else 'b'}" * 1))

    def attempt(revision, steps):
        with streamed_load.load_attempt("Qwen/Qwen3.8-27B") as one:
            seen = [streamed_load.prefetch("Qwen/Qwen3.8-27B", revision)]
            for step in steps:
                step()
                seen.append(streamed_load._resolve_checkpoint_dir("Qwen/Qwen3.8-27B", revision))
            return one, seen

    a_ctx, b_ctx = contextvars.copy_context(), contextvars.copy_context()
    # A fetches, then B (another revision) runs whole and ends inside A's load, then A loads
    a, seen_a = a_ctx.run(attempt, None, [lambda: b_ctx.run(attempt, "B", [lambda: None])])
    assert seen_a == ["/hub/snapshots/a", "/hub/snapshots/a"]  # A loads what it fetched
    assert fetches == [None, "B"]  # one fetch an attempt, never a second inside one
    assert a.snapshot == "/hub/snapshots/a"


def test_a_trainers_check_reads_its_own_loads_snapshot_never_another_loads(monkeypatch,
                                                                           tmp_path):
    """Revision A streamed in one trainer, then revision B of the same id in another whose load
    is not streamed: B's check at the length plans on B's own revision's config.json, not on the
    snapshot A's load read (that is A's trainer's alone)."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.preflight import fit
    from poros.train import streamed_load
    from poros.train.trainer import PorosTrainer

    a = tmp_path / "a"
    a.mkdir()
    (a / "config.json").write_text(json.dumps(Q27))
    b_config = _vocab(Q27, 300000)
    monkeypatch.setattr(streamed_load, "_fetched", lambda name, revision=None: str(a))
    with streamed_load.load_attempt("Qwen/Qwen3.8-27B") as attempt_a:  # A's load
        streamed_load._resolve_checkpoint_dir("Qwen/Qwen3.8-27B", "A")
    assert attempt_a.snapshot == str(a) and streamed_load.held("Qwen/Qwen3.8-27B") is None
    monkeypatch.setattr("poros.plan.configs.read_model_config",
                        lambda m, r=None: b_config if r == "B" else Q27)
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: _gpu())
    planned = []

    class Stop(Exception):
        pass

    def check(cfg, plan, **k):
        planned.append(plan.model_config)
        raise Stop

    monkeypatch.setattr(fit, "check", check)
    cfg = _cfg(4096, model_revision="B", nf4_load_strategy="gpu")
    trainer_b = SimpleNamespace(_fit_check=True, _metal=False, device=SimpleNamespace(type="cuda"),
                                _fit_deferred=True, _planned_seq=4096, config=cfg,
                                _fit_entry="dense", _fit_host=True)  # its load read no snapshot
    with pytest.raises(Stop):
        PorosTrainer._fit_at_length(trainer_b)
    assert planned == [b_config]


def test_no_config_is_no_measured_shape():
    """No config.json (none read, or none in the snapshot): not the measured shape, no error."""
    assert F._measured_shape(None) is False
    assert F._measured_shape({}) is False


def test_tokenizer_files_name_the_files_a_proof_was_made_with(tmp_path):
    """The digest a length proof is bound to: the same tokenizer files give the same digest,
    another merge table another one, a folder with none of them none."""
    pytest.importorskip("transformers")
    from poros.core.tokenizer import tokenizer_files

    for name, merges in (("a", "x y"), ("b", "x y"), ("c", "x z")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "tokenizer.json").write_text(json.dumps({"merges": [merges]}))
    (tmp_path / "none").mkdir()
    (tmp_path / "none" / "config.json").write_text("{}")
    a, b, c = (tokenizer_files(str(tmp_path / n)) for n in "abc")
    assert a is not None and a == b and a != c
    assert tokenizer_files(str(tmp_path / "none")) is None


def test_the_trainers_check_before_the_weights_reads_the_snapshot_held_for_its_load(
        monkeypatch, tmp_path, loaders_snapshot):
    """PorosTrainer's own check before the weights (preflight.start.on_cuda's fit.gate) reads
    config.json from the snapshot fetched for its load (poros train's decision at the load),
    not the cache's older read; with none held, the model's file as before."""
    pytest.importorskip("torch")
    from poros.preflight import start
    from poros.train import streamed_load

    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    bigger = _vocab(Q27, vocab + 65536)
    loaders_snapshot["config"] = bigger
    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda m, r=None: Q27)
    assert start._the_loads_config("Qwen/Qwen3.8-27B", None) == Q27  # none held
    with streamed_load.load_attempt("Qwen/Qwen3.8-27B"):
        streamed_load.prefetch("Qwen/Qwen3.8-27B")
        assert start._the_loads_config("Qwen/Qwen3.8-27B", None) == bigger


class _Merges:
    """The local model's tokenizer as its files stand now: which merges, and the digest of
    their bytes, as _tokenizer_here and _tokenizer_files read them."""

    def __init__(self):
        self.tokenizer, self.files = _Words(), "the first merges"

    def here(self, model, revision):
        tokenizer = type(self.tokenizer)()
        tokenizer.poros_files = self.files
        return tokenizer

    def digest(self, name, revision):
        return self.files


def test_new_merges_under_the_same_name_are_proven_again_in_one_process(
        fresh_probe, monkeypatch, tmp_path, loaders_snapshot):
    """In one process: a classic row proven to reach 4,096 and granted; the local model's
    merges replaced so the row is shorter; the same data again. The proof is keyed by the digest
    of the tokenizer bytes, so the second gate proves it again with the new merges: not reached,
    nothing granted."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    merges = _Merges()
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    monkeypatch.setattr(cli_train, "_tokenizer_here", merges.here)
    monkeypatch.setattr(cli_train, "_tokenizer_files", merges.digest)
    cli_train._proven_for.cache_clear()
    cli_train._tokenizer_kept.cache_clear()
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')

    def gate():
        cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_rank=16,
                        lora_alpha=32, lora_dropout=0.0, gradient_accumulation_steps=8,
                        per_device_batch_size=1)
        _real_gate(monkeypatch, cfg)
        return cfg

    first = gate()
    assert first._reached_length == 4096 and first._measured_placement is not None
    merges.tokenizer, merges.files = _Pairs(), "the new merges"  # every row half as long
    second = gate()
    assert second._reached_length is None and second._measured_placement is None
    cli_train._proven_for.cache_clear()
    cli_train._tokenizer_kept.cache_clear()


@pytest.mark.parametrize("fetched", ["measured", "moe"])
def test_a_length_the_loads_files_do_not_prove_is_cleared_before_the_trainers_check(
        fresh_probe, monkeypatch, tmp_path, loaders_snapshot, fetched):
    """The measured classic 4,096 placement set explicitly on a 4090; the cache's config.json has
    another vocabulary (no grant at the gate) and its tokenizer proves 4,096. The snapshot the
    load fetches has the measured vocabulary (or is now a MoE) and a tokenizer that makes every
    row shorter. The load clears the reached length its files do not prove, so the trainer's own
    check before the weights (preflight.start.on_cuda's fit.gate, on the held snapshot) grants
    nothing."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.cli import train_cmd
    from poros.cli.commands import train as cli_train
    from poros.preflight import start

    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    monkeypatch.setattr(cli_train, "_not_the_measured_compute", lambda c, mc=None: None)
    monkeypatch.setattr(cli_train, "_tokenizer_here", lambda model, revision: (
        _Pairs() if Path(str(model)).is_dir() else _Words()))
    monkeypatch.setattr(cli_train, "_tokenizer_files", lambda name, revision: (
        "the snapshot's merges" if Path(str(name)).is_dir() else "the cache's merges"))
    cli_train._proven_for.cache_clear()
    cli_train._tokenizer_kept.cache_clear()
    vocab = (Q27.get("text_config") or Q27)["vocab_size"]
    cached = _vocab(Q27, vocab + 65536)
    moe = json.loads((CONFIGS / "qwen3_6_35b_a3b.json").read_text())
    loaders_snapshot["config"] = Q27 if fetched == "measured" else moe
    data = tmp_path / "rows.jsonl"
    data.write_text('{"text": "' + "word " * 5000 + '"}\n')
    cfg = _data_cfg(data, max_seq_length=4096, quantization="nf4", lora_rank=16, lora_alpha=32,
                    lora_dropout=0.0, gradient_accumulation_steps=8, per_device_batch_size=1,
                    path="sequential", block_size=4, offload_embeddings_and_head=True,
                    offload_suffix_inputs_to_cpu=False)
    hook, said = _real_gate(monkeypatch, cfg, config=cached)  # the cache's other vocabulary
    assert cfg._reached_length == 4096 and cfg._measured_placement is None
    monkeypatch.setattr("poros.core.card.check", lambda *a, **k: None)
    with train_cmd._one_load_attempt(cfg.model_name_or_path):
        hook()
        assert cfg._reached_length is None  # the load's files do not prove 4,096
        if fetched == "measured":
            start.on_cuda(cfg, SimpleNamespace(type="cuda"), cfg.model_name_or_path,
                          check_fit=False, check_host_ram=False)
    assert cfg._measured_placement is None  # nothing granted on a length the files did not prove
    cli_train._proven_for.cache_clear()
    cli_train._tokenizer_kept.cache_clear()


def test_a_simulated_run_fetches_no_model(monkeypatch, loaders_snapshot):
    """POROS_DEV_SIMULATE: the load is simulated, so the decision at the load fetches no file
    (the 27B's would be about 50 GB)."""
    pytest.importorskip("torch")
    from poros.cli.commands import train as cli_train

    monkeypatch.setenv("POROS_DEV_SIMULATE", "1")
    monkeypatch.setattr("poros.core.card.detect_gpu", lambda name=None: _gpu())
    cfg = _told(_cfg(4096, loop=None), loop="classic")
    files = cli_train._the_loads_files(cfg, _planner(), "qwen3_5", needed=True)
    assert files.snapshot is None and loaders_snapshot["fetches"] == 0
    assert F.coverage_config(files.plan) is None  # and nothing is covered on the cache's read


def test_a_covered_load_is_pinned_to_the_commit_it_was_judged_on():
    """The revision the load (and its standard fallback) loads: the attempt's commit where a
    measured placement stands; the config's own otherwise (an uncovered run exactly as
    before), and for a local folder (its own pin)."""
    pytest.importorskip("torch")
    from poros.train.streamed_load import LoadAttempt
    from poros.train.trainer import _load_revision

    sha = "0123456789abcdef0123456789abcdef01234567"
    hub = LoadAttempt("Qwen/Qwen3.8-27B", snapshot=f"/hub/snapshots/{sha}")
    local = LoadAttempt("/models/q27", snapshot="/models/q27")
    covered, uncovered = _cfg(4096), _cfg(4096, model_revision="main")
    covered._measured_placement = ("sequential", 4, True, False)
    assert _load_revision(covered, hub) == sha
    assert _load_revision(uncovered, hub) == "main"
    assert _load_revision(covered, local) is None and local.sha is None


MEASURED_CONFIGS = "docs/validation/long_rows/measured_configs"


@pytest.mark.parametrize("run", [r for r in F.measured_runs()["runs"] if "source" in r],
                         ids=lambda r: f"{r['loop']}-{r['tokens']}-{r['path']}-{r['tables']}")
def test_a_pair_or_chat_row_run_is_its_own_resolved_config(run):
    """Each run in measured_runs.json that names a source (the pair and chat-row runs, and the
    classic runs made with path set) is the box's resolved config it names (not written by
    hand): its loop, length, placement and attention as the run took them, its head poros.Run's
    chunked one (a classic run: the classic loop's chunked head, as the plan decides it), its
    settings the table's (nothing outside MEMORY_FREE_FIELDS differs), its model the 27B. Every
    pair and chat-row run names one."""
    from poros.core.config import PorosConfig

    path = benchmark_logs.benchmark_log(run["source"])
    assert path.parent == benchmark_logs.benchmark_log(MEASURED_CONFIGS)
    raw = json.loads(path.read_text())
    ran = raw["ran_compute"]
    loop = {("dpo", "pairs"): "pairs", ("sft", "chats"): "rows",
            ("classic", None): "classic"}[(raw["trained_with"], raw["data_shape"])]
    assert (run["loop"], run["tokens"]) == (loop, raw["max_seq_length"])
    assert (run["path"], run["block_size"], run["tables"] == "host",
            run["saved_inputs"] == "host") == (raw["ran_path"], raw["block_size"],
                                               raw["offload_embeddings_and_head"],
                                               raw["offload_suffix_inputs_to_cpu"])
    assert raw["path"] == raw["ran_path"]
    assert run["attention"] == ran["attention"]
    assert ran["fused_compute"] is True
    assert "models--Qwen--Qwen3.8-27B" in raw["model_name_or_path"]
    cfg = PorosConfig(**{k: v for k, v in raw.items() if k in PorosConfig.model_fields})
    assert F._settings_differ(cfg, F.measured_runs()["settings"]) == []
    if loop == "classic":
        cfg.tell_loop("classic")
        assert make._effective_head(cfg, Q27, _gpu()) == "chunked"
    else:
        assert ran["run_head"] == "chunked"
    assert all("source" in r for r in F.measured_runs()["runs"] if r["loop"] != "classic")
    # its peaks are the receipt's beside it, where there is one (GB to GiB, to 2 places); a
    # reserved peak is recorded only with its receipt
    receipt = path.with_name(path.name.replace(".config.resolved.json", ".receipt.json"))
    assert receipt.exists() or "reserved" not in run
    if receipt.exists():
        peaks = json.loads(receipt.read_text())
        assert run["allocated"] == round(peaks["peak_vram_allocated_gb"] / 1.073741824, 2)
        assert run["reserved"] == round(peaks["peak_vram_reserved_gb"] / 1.073741824, 2)
        assert peaks["config"]["max_seq_length"] == run["tokens"]


HOST_TABLES = ("sequential", 4, True, False)
GPU_TABLES = ("sequential", 4, False, False)


@pytest.mark.parametrize("loop, shape, length, covered", [
    ("dpo", "pairs", 2048, []), ("dpo", "pairs", 4096, [HOST_TABLES]), ("dpo", "pairs", 8192, []),
    ("sft", "chats", 2048, []), ("sft", "chats", 4096, [HOST_TABLES]),
    ("sft", "chats", 8192, [HOST_TABLES])])
def test_the_pair_and_chat_row_runs_cover_their_own_lengths(monkeypatch, loop, shape, length,
                                                            covered):
    """The 27B DPO run at 4,096 and the chat-row runs at 4,096 and 8,192 cover their placement
    (sequential, block 4, the tables in host RAM, the saved inputs on the GPU) at their own
    length and loop only. The chat-row run at 4,096 with the tables on the GPU covers nothing
    on the 4090: its measured peak (21.44 GiB) leaves less than the headroom."""
    cfg, plan, p, mc = _floor_case(loop=loop, max_seq_length=length)
    cfg._data_shape = shape
    p = plan(cfg)
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    took = F.measured_placements(cfg, p, mc.model_config)
    assert took == covered


def test_a_chat_row_run_whose_head_takes_the_full_logits_is_not_covered(monkeypatch):
    """The pair and chat-row runs took poros.Run's chunked head: a run of their settings whose
    head the plan decides as the full logits (a soft-capped twin of the shape) is not covered,
    as a classic run off its chunks is not."""
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)
    cfg, plan, p, mc = _floor_case(loop="sft", max_seq_length=4096)
    cfg._data_shape = "chats"
    p = plan(cfg)
    assert F.measured_placements(cfg, p, mc.model_config) == [HOST_TABLES]
    monkeypatch.setattr(make, "_effective_head", lambda *a, **k: "run-full")
    assert F.measured_placements(cfg, p, mc.model_config) == []


def _without_rows(monkeypatch, keep):
    """measured_runs.json with only the runs ``keep`` accepts."""
    table = F.measured_runs()
    table["runs"] = [r for r in table["runs"] if keep(r)]
    monkeypatch.setattr(F, "measured_runs", lambda: json.loads(json.dumps(table)))


def _decided(cfg, plan):
    found = F.check(cfg, plan)
    return (found.p.path, cfg.block_size, cfg.offload_embeddings_and_head,
            cfg.offload_suffix_inputs_to_cpu, getattr(cfg, "_measured_placement", None),
            found.p.peak_vram_allocated.value, found.vram is not None, found.warning,
            found.floor)


def _fused_here(monkeypatch):
    from poros.core import compute

    monkeypatch.setattr(compute, "triton_installed", lambda: True)
    monkeypatch.setattr(compute, "_PEFT_IMPORTS", True)


def test_chat_rows_at_4096_with_placement_unset_move_the_tables_to_host_ram(monkeypatch):
    """The 27B chat rows at 4,096 on the 4090, path, block_size, tables and saved inputs unset:
    the measured run with the tables on the GPU (21.44 GiB) leaves less than the headroom, so
    the check does not keep them there; it lands on the measured host-RAM placement (the
    chat-row run at 11.97 GiB), granted, with no warning."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(loop="sft", max_seq_length=4096)
    cfg._data_shape = "chats"
    found = F.check(cfg, plan)
    assert (found.p.path, cfg.block_size or 4, bool(cfg.offload_embeddings_and_head),
            bool(cfg.offload_suffix_inputs_to_cpu)) == HOST_TABLES
    assert cfg._measured_placement == HOST_TABLES
    assert found.floor is None and found.warning is None and found.vram is None


def test_a_row_short_of_the_headroom_on_this_card_is_not_granted(monkeypatch):
    """DPO at 4,096 with 22.0 GiB free: the measured run's 20.34 GiB plus the headroom does not
    fit, so its placement is not granted, and the check decides as it does without the row."""
    _fused_here(monkeypatch)

    def case(free=22.0):
        cfg, plan, p, mc = _floor_case(loop="dpo", max_seq_length=4096, free=free)
        cfg._data_shape = "pairs"
        return cfg, plan, plan(cfg), mc

    cfg, plan, p, mc = case(23.5)
    assert F.measured_placements(cfg, p, mc.model_config) == [HOST_TABLES]  # room at 23.5
    cfg, plan, p, mc = case()
    assert F.measured_placements(cfg, p, mc.model_config) == []
    with_row = _decided(cfg, plan)
    assert with_row[4] is None
    _without_rows(monkeypatch, lambda r: r["loop"] != "pairs")
    cfg, plan, p, mc = case()
    assert _decided(cfg, plan) == with_row


@pytest.mark.parametrize("over", [dict(loop="sft", max_seq_length=2048),
                                  dict(loop="dpo", max_seq_length=8192),
                                  dict(max_seq_length=3072), dict(per_device_batch_size=2)])
def test_a_shape_no_row_covers_decides_as_without_the_rows(monkeypatch, over):
    """A shape no measured run covers decides the same with the table as with no runs in it."""
    _fused_here(monkeypatch)

    def case():
        cfg, plan, p, mc = _floor_case(**dict(over))
        cfg._data_shape = {"sft": "chats", "dpo": "pairs"}.get(over.get("loop"))
        return _decided(cfg, plan)

    with_rows = case()
    _without_rows(monkeypatch, lambda r: False)
    assert case() == with_rows


FREE12 = ("sequential", 1, True, True)  # the classic run measured with 12 GiB free


@pytest.mark.parametrize("free, granted", [(12.0, FREE12), (8.0, None)])
def test_a_row_measured_at_a_stated_free_memory_has_room_at_it_and_none_below(monkeypatch, free,
                                                                              granted):
    """The classic 4,096 run measured with 12 GiB free trained under that limit: on a card with
    12 GiB free its placement (sequential, block 1, tables and saved inputs in host RAM) is
    granted; with 8 GiB free the check lands on the same placement, figure and warning, and it is
    not granted."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(max_seq_length=4096, free=free)
    path, block, tables, inputs, took, alloc, refused, warning, floor = _decided(cfg, plan)
    assert (path, block, tables, inputs) == ("sequential", 1, True, True)
    assert took == granted and alloc == pytest.approx(10.384) and not refused and floor is None
    assert warning == ("Qwen/Qwen3.8-27B: " + (
        "estimated free GPU memory is under 2.4 GiB; it may run out of GPU memory on a later step"
        if free == 12.0 else "an estimate puts it past this GPU's memory; the run may run out of "
                             "GPU memory at its first step"))


def test_more_free_memory_than_a_stated_row_keeps_the_check_on_its_own_placement(monkeypatch):
    """With 16 GiB free the free-12 row has room too, but the check lands on the full-card
    classic run's placement (block 4, the saved inputs on the GPU: 11.96 GiB within 16 less the
    headroom), which is the one granted; the free-12 row covers a placement it never takes."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(max_seq_length=4096, free=16.0)
    assert FREE12 in F.measured_placements(cfg, p, mc.model_config)
    path, block, tables, inputs, took, alloc, refused, warning, floor = _decided(cfg, plan)
    assert (path, block or 4, tables, bool(inputs)) == ("sequential", 4, True, False)
    assert took == ("sequential", 4, True, False) and warning is None and floor is None


TABLES_MOVED = ("the check keeps the embedding table and LM head in host RAM to leave GPU memory "
                "for training: with them on the GPU {by} leaves less than 2.4 GiB of this GPU's "
                "memory")


@pytest.mark.parametrize("loop, shape, by", [
    ("sft", "chats", "a measured run hit its card's ceiling or"), ("classic", None, "an estimate")])
def test_the_tables_reason_says_what_left_too_little_room(monkeypatch, loop, shape, by):
    """27B at 4,096 on 23.5 GiB free. Chat rows: the plan's estimate leaves the headroom and the
    measured run of the on-GPU placement does not: the reason names the measured run. The
    classic loop: its estimate is short (no run measured the tables on the GPU): the reason is
    the estimate's, as it always was."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(loop=loop, max_seq_length=4096)
    cfg._data_shape = shape
    F.check(cfg, plan)
    assert cfg.offload_reason == TABLES_MOVED.format(by=by)


@pytest.mark.parametrize("card, free", [(24.0, 24.0), (25.9, 25.9), (23.52, 23.5)])
def test_a_row_at_the_ceiling_never_grants_its_placement(monkeypatch, card, free):
    """The chat-row run at 4,096 with the tables on the GPU trained at its card's ceiling
    (at_ceiling): on any card of the measured band, however much is free, its placement is not
    granted and counts as short of the headroom, so the check moves the tables to host RAM and
    lands on the measured host-RAM placement, granted, with no warning."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(loop="sft", max_seq_length=4096, card=card, free=free)
    cfg._data_shape = "chats"
    assert GPU_TABLES not in F.measured_placements(cfg, plan(cfg), mc.model_config)
    path, block, tables, inputs, took, alloc, refused, warning, floor = _decided(cfg, plan)
    assert (path, block or 4, tables, bool(inputs)) == HOST_TABLES == took
    assert alloc == pytest.approx(12.694) and warning is None and not refused and floor is None


def test_a_card_past_the_measured_band_is_not_covered(monkeypatch):
    """A 26 GiB card is outside the measured runs' band (card_gib): no run covers chat rows at
    4,096 there, and nothing is granted."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(loop="sft", max_seq_length=4096, card=26.0, free=26.0)
    cfg._data_shape = "chats"
    assert F.measured_placements(cfg, plan(cfg), mc.model_config) == []
    assert _decided(cfg, plan)[4] is None


def test_the_ceiling_row_says_so_and_a_row_has_no_room_without_a_card():
    """Only the chat-row run with the tables on the GPU is marked at_ceiling; with no card, no
    measured run has room."""
    marked = [r for r in F.measured_runs()["runs"] if r.get("at_ceiling")]
    assert [(r["loop"], r["tokens"], r["tables"]) for r in marked] == [("rows", 4096, "gpu")]
    assert not any(F._row_has_room(r, None) for r in F.measured_runs()["runs"])


EFF_GPU = ("efficient", 4, False, False)  # the classic 1,024 run made with path=efficient
FAST_HOST = ("fast", 4, True, False)  # the classic 1,024 run made with path=fast
EFF_HOST = ("efficient", 4, True, False)  # the classic 1,024 run with the tables set to host RAM
FLOOR_KEPT = "so Poros kept the default placement"


@pytest.mark.parametrize("free, covered", [
    (23.5, [EFF_GPU, FAST_HOST, EFF_HOST]), (22.26, [EFF_GPU, FAST_HOST, EFF_HOST]),
    (22.25, [FAST_HOST, EFF_HOST]), (16.34, [FAST_HOST, EFF_HOST]), (16.33, [EFF_HOST]),
    (14.43, [EFF_HOST]), (14.42, []), (12.0, [])])
def test_the_classic_1024_runs_cover_their_placements_where_their_peaks_leave_room(monkeypatch,
                                                                                   free, covered):
    """The classic 27B at 1,024 on the 4090: each run has room where its reserved peak is free
    (and its allocated peak leaves the 2.352 GiB headroom, a lower line for all three): the
    efficient run with the tables on the GPU from 22.26 GiB free, the fast run from 16.34, the
    efficient run with the tables in host RAM from 14.43."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(max_seq_length=1024, free=free)
    assert F.measured_placements(cfg, p, mc.model_config) == covered


def test_the_default_classic_1024_run_takes_the_checks_own_placement_granted(monkeypatch):
    """The classic 27B at 1,024 on a 4090 with 23.5 GiB free, every placement setting unset: the
    check's own choice (efficient, block 4, the tables and saved inputs on the GPU) is the
    measured efficient run's, granted; no release floor, no path reason, no warning."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(max_seq_length=1024)
    path, block, tables, inputs, took, alloc, refused, warning, floor = _decided(cfg, plan)
    assert (path, block or 4, bool(tables), bool(inputs)) == EFF_GPU == took
    assert floor is None and warning is None and not refused
    assert cfg.path_reason is None or FLOOR_KEPT not in cfg.path_reason


@pytest.mark.parametrize("free", [23.5, 22.0, 17.0])
def test_path_fast_at_classic_1024_is_granted_with_the_tables_in_host_ram(monkeypatch, free):
    """path=fast, the classic 27B at 1,024 on the 4090: the check moves the tables to host RAM,
    the measured fast run's placement, granted at 23.5, 22.0 and 17 GiB free, with no warning."""
    _fused_here(monkeypatch)
    cfg, plan, p, mc = _floor_case(max_seq_length=1024, free=free, path="fast")
    path, block, tables, inputs, took, alloc, refused, warning, floor = _decided(cfg, plan)
    assert (path, block or 4, bool(tables), bool(inputs)) == FAST_HOST == took
    assert floor is None and warning is None and not refused


def _without_the_1024_runs(monkeypatch):
    _without_rows(monkeypatch, lambda r: not (r["loop"] == "classic" and r["tokens"] == 1024))


ESTIMATE_PAST_TABLES = ("the check keeps the embedding table and LM head in host RAM to leave GPU "
                        "memory for training: with them on the GPU an estimate puts the run past "
                        "this GPU's memory")


@pytest.mark.parametrize("free", [22.0, 21.0, 20.8, 16.0, 14.5, 14.43])
def test_the_default_classic_1024_run_with_less_free_is_granted_the_tables_in_host_ram(
        monkeypatch, free):
    """The classic 27B at 1,024 on the 4090 with 22.0 down to 14.43 GiB free, every placement
    setting unset: the check's estimate with the tables on the GPU (20.342 GiB) leaves less than
    the headroom, so it moves them to host RAM, its reason the estimate's (the on-GPU efficient
    run has no room below its 22.26 GiB reserved); it lands on the measured efficient run with
    the tables in host RAM (7.90 / 14.43 GiB), granted, with no warning and no floor. Without the
    1,024 runs it lands on the same placement, ungranted and warned."""
    _fused_here(monkeypatch)

    def case():
        cfg, plan, p, mc = _floor_case(max_seq_length=1024, free=free)
        covered = F.measured_placements(cfg, p, mc.model_config)
        return _decided(cfg, plan), cfg.offload_reason, cfg.path_reason, covered

    (path, block, tables, inputs, took, alloc, refused, warning, floor), why, path_why, covered = (
        case())
    assert (path, block or 4, bool(tables), bool(inputs)) == EFF_HOST == took
    assert warning is None and floor is None and not refused and path_why is None
    assert EFF_GPU not in covered
    assert why == (ESTIMATE_PAST_TABLES if free < 20.342 else TABLES_MOVED.format(by="an estimate"))
    _without_the_1024_runs(monkeypatch)
    (path, block, tables, inputs, took, alloc, refused, warning, floor), bare_why, _, _ = case()
    assert (path, block or 4, bool(tables), bool(inputs)) == EFF_HOST and took is None
    assert "past this GPU's memory" in warning and floor is None and bare_why == why


@pytest.mark.parametrize("free, path", [(14.4, None), (12.0, None), (16.0, "fast"),
                                        (14.79, "fast")])
def test_below_a_runs_reserved_peak_the_classic_1024_run_decides_as_without_the_runs(
        monkeypatch, free, path):
    """Below a run's reserved peak it vouches for nothing: unset with 14.4 or 12 GiB free (the
    efficient run with the tables in host RAM reserved 14.43 GiB; with 11.5 GiB really free it
    trained at the ceiling, 7 allocator warnings), path=fast with 16 or 14.79 free (the fast run
    reserved 16.34): nothing granted, and the placement, figure, warning and reasons are exactly
    as without the 1,024 runs (the release's: ab55109d3's table)."""
    _fused_here(monkeypatch)

    def case():
        cfg, plan, p, mc = _floor_case(max_seq_length=1024, free=free, path=path)
        return _decided(cfg, plan), cfg.offload_reason, cfg.path_reason

    with_rows = case()
    (_, _, tables, _, took, alloc, refused, warning, floor), _, _ = with_rows
    assert took is None and tables is True and not refused and floor is None
    assert alloc == pytest.approx(25.92 if path is None else 30.491)
    assert "past this GPU's memory" in warning
    _without_the_1024_runs(monkeypatch)
    assert case() == with_rows


def _room_as_released(r, gpu):
    """_row_has_room as ab55109d3 had it: no reserved peak read."""
    if gpu is None or r.get("at_ceiling"):
        return False
    free = gpu.free_gib if gpu.free_gib is not None else gpu.total_gib
    if r.get("free_gib") is not None:
        return free >= r["free_gib"]
    return r["allocated"] <= free - F.headroom_gib(gpu)


@pytest.mark.parametrize("loop, shape, length", [("dpo", "pairs", 4096), ("sft", "chats", 8192),
                                                 ("sft", "chats", 4096), ("classic", None, 4096),
                                                 ("classic", None, 2048)])
@pytest.mark.parametrize("free", [23.5, 22.0, 16.0, 12.0])
def test_a_row_without_a_reserved_peak_decides_as_before_the_reserved_rule(monkeypatch, loop,
                                                                           shape, length, free):
    """The long-row runs record no reserved peak: their decisions are the same under the rule
    without it."""
    _fused_here(monkeypatch)

    def case():
        cfg, plan, p, mc = _floor_case(loop=loop, max_seq_length=length, free=free)
        cfg._data_shape = shape
        return (_decided(cfg, plan), cfg.offload_reason, cfg.path_reason,
                F.measured_placements(cfg, plan(cfg), mc.model_config))

    now = case()
    monkeypatch.setattr(F, "_row_has_room", _room_as_released)
    assert case() == now
    assert not any("reserved" in r for r in F.measured_runs()["runs"] if r["tokens"] != 1024)


@pytest.mark.parametrize("length", [768, 1536])
@pytest.mark.parametrize("free", [23.5, 22.0, 16.0])
@pytest.mark.parametrize("path", [None, "fast"])
def test_a_classic_length_without_a_run_decides_as_without_the_1024_runs(monkeypatch, length,
                                                                         free, path):
    """The classic 27B at 768 or 1,536 tokens: the 1,024 runs cover nothing there, and the check
    decides exactly as without them."""
    _fused_here(monkeypatch)

    def case():
        cfg, plan, p, mc = _floor_case(max_seq_length=length, free=free, path=path)
        assert F.measured_placements(cfg, p, mc.model_config) == []
        return _decided(cfg, plan), cfg.path_reason, cfg.offload_reason

    with_rows = case()
    _without_the_1024_runs(monkeypatch)
    assert case() == with_rows


def test_wsl2_reads_expandable_segments_as_off(monkeypatch):
    """Under WSL2 an unset allocator reads as expandable segments off (its driver refused a growing
    segment mid-run on an RTX 3090); a setting in the environment still wins."""
    from poros.core import compute
    from poros.sss import pinning

    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(pinning, "_wsl", lambda: True)
    assert compute.allocator_env_expandable() is False
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    assert compute.allocator_env_expandable() is True


@pytest.mark.parametrize("length,rows,accum", [(1024, 1, 4), (1024, 4, 1), (2048, 1, 4)])
def test_a_dense_qwen35_run_left_unset_takes_block_1_on_a_cuda_card(length, rows, accum,
                                                                    monkeypatch):
    """1.0.5: block_size left unset on the 27B (its layers replay from layer graphs) is 1 on an
    RTX 4090, said in block_size_reason, at a cap or reached; one you set, the sequential loop,
    the graphs off or a model without Gated DeltaNet layers keep it unset."""
    monkeypatch.delenv("POROS_LAYER_GRAPHS", raising=False)
    for reach in (False, True):
        cfg = _cfg(length, reach=reach, loop="rows", per_device_batch_size=rows,
                   gradient_accumulation_steps=accum)
        found = F.check(cfg, _planner())
        assert cfg.block_size == F.GRAPHED_BLOCK == 1
        assert cfg.block_size_reason == F.GRAPHED_BLOCK_REASON and not found.block  # not lowered
    # the graphs serve a micro-batch of at most MAX_TOKENS (4 x 1,024 runs eagerly), which the
    # reason says; block 1 is chosen for its measured speed
    assert "at most 1,024 tokens replays" in F.GRAPHED_BLOCK_REASON
    assert "faster one layer a block" in F.GRAPHED_BLOCK_REASON
    cfg = _cfg(length, loop="rows", block_size=2)
    F.check(cfg, _planner())
    assert cfg.block_size == 2
    cfg = _cfg(length, loop="rows", path="sequential")
    assert F.graphed_block(cfg, _planner()) is None and cfg.block_size is None
    monkeypatch.setenv("POROS_LAYER_GRAPHS", "0")
    cfg = _cfg(length, loop="rows")
    assert F.graphed_block(cfg, _planner()) is None and cfg.block_size is None
    monkeypatch.delenv("POROS_LAYER_GRAPHS")
    plain = {**Q27, "text_config": {**Q27["text_config"],
                                    "layer_types": ["full_attention"] * 64}}
    cfg = _cfg(length, loop="rows")
    assert F.graphed_block(cfg, _planner(config=plain)) is None and cfg.block_size is None


def test_a_muse_glimmer_left_unset_takes_block_1_at_every_length(monkeypatch):
    """Its rows above 2,048 tokens were measured at one layer a block, and four hold more: at
    4,096 tokens they ran an RTX 4090 out of memory. A block you set is kept, and a dense Qwen3.5
    above 2,048 tokens keeps its default of 4."""
    monkeypatch.delenv("POROS_LAYER_GRAPHS", raising=False)
    glimmer = json.loads((Path(__file__).parent / "metal" / "real_configs"
                          / "muse_glimmer_1_5_30b.json").read_text())
    for length in (1024, 2048, 4096, 8192):
        cfg = _cfg(length, loop="rows")
        F.graphed_block(cfg, _planner(config=glimmer))
        assert cfg.block_size == 1, length
        assert (cfg.block_size_reason == F.LONG_BLOCK_REASON) is (length > 2048)
        cfg = _cfg(length, loop="rows", block_size=4)
        assert F.graphed_block(cfg, _planner(config=glimmer)) is None and cfg.block_size == 4
    cfg = _cfg(4096, loop="rows")
    assert F.graphed_block(cfg, _planner()) is None and cfg.block_size is None
