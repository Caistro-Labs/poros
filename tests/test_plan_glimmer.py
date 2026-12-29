"""The plan's estimate of Muse Glimmer's allocated peak (poros.plan.estimate.glimmer_estimate)
against its measured runs, and that settings no run measured get no figure."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from poros.core import compute
from poros.core.config import PorosConfig
from poros.core.schemas import PlanGpu
from poros.plan import estimate
from poros.plan.make import GLIMMER_RECEIPT, make_plan

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "tests" / "metal" / "real_configs"
                     / "muse_glimmer_1_5_30b.json").read_text())
CONTEXT_GIB = 0.55  # the CUDA context's, beside the allocator's


def _plan(card=23.99, rows=1, grad_accum=4, length=1024, host=64.0, context=CONTEXT_GIB,
          longest=None, loop="run", **settings):
    cfg = PorosConfig(model_name_or_path="meta-models/Muse-Glimmer-1.5-30B",
                      max_seq_length=length, per_device_batch_size=rows,
                      gradient_accumulation_steps=grad_accum,
                      **{"lora_rank": 16, "lora_dropout": 0.0, "block_size": 1, **settings})
    cfg._head = "chunked" if loop == "classic" else loop  # poros train's, and its data's scan
    cfg._longest_rows = (longest,) * 64 if isinstance(longest, int) else longest
    gpu = PlanGpu(name="card", total_gib=card, free_gib=round(card - context, 2),
                  source="spec")
    return make_plan(cfg, model_type="muse_glimmer", support="validated", entry="dense", gpu=gpu,
                     model_config=CONFIG, host_free_gib=host)


def _runs(kind="runs"):
    path = ROOT / GLIMMER_RECEIPT
    if not path.exists():
        pytest.skip("the validation records are not in this tree")
    return json.loads(path.read_text())[kind]


def test_the_estimate_is_at_least_each_measured_peak_and_near_it(monkeypatch):
    for run in _runs():
        monkeypatch.setenv("POROS_PACK_MICRO_BATCHES", "1" if run["packed"] else "0")
        p = _plan(run["card_gib"], run["rows"], run["grad_accum"], run["longest_row"],
                  context=run.get("context_gib", CONTEXT_GIB),
                  offload_embeddings_and_head=False)  # as each ran
        got, free = p.peak_vram_allocated, p.gpu.free_gib
        assert got.source == "estimated" and got.receipt == GLIMMER_RECEIPT
        if run["s_per_update"] is None:  # it ran out of memory: said before the download
            assert got.value > free and "may not fit" in p.fit_basis, run["run"]
        else:
            assert run["allocated_gib"] <= got.value <= 1.3 * run["allocated_gib"], run["run"]
            # packed is opted into, and a dozen updates do not show that a card holds them all (two
            # runs ended in update 8): near a small card's size both are warned of
            if not run["packed"] and run.get("updates", 30) > 12:
                assert got.value <= free and p.fits is not False, run["run"]


@pytest.mark.parametrize("settings", [
    {"path": "fast"}, {"path": "sequential", "length": 4096}, {"block_size": 4},
    {"lora_dropout": 0.05}, {"length": 4096}])
def test_settings_no_run_measured_get_no_figure(settings):
    p = _plan(**settings)
    assert p.peak_vram_allocated.value is None and p.fits is None
    long = settings.get("length", 0) > 2048
    assert ("was measured only on a 24 GB card" if long else "no measured run") in p.fit_basis


@pytest.mark.parametrize("settings", [{"length": 2048}, {"length": 4096}, {"lora_dropout": 0.05},
                                      {"block_size": 4}, {"loop": "classic"}])
def test_what_does_not_go_on_a_card_at_the_measured_settings_does_not_past_them(settings):
    """Longer rows, plain text, dropout and a larger block hold no less: 6 GB is told so for each,
    and 12 GB, where nothing was measured, is given no figure."""
    from poros.plan.make import over_card

    small = _plan(6.0, grad_accum=8, **settings)
    assert over_card(small) and "may not fit" in small.fit_basis
    if settings != {"length": 2048}:
        assert "at least" in small.fit_basis
        assert _plan(12.0, grad_accum=8, **settings).peak_vram_allocated.value is None


@pytest.mark.parametrize("packed", ["1", "0"])
@pytest.mark.parametrize("card", [8.0, 12.0, 23.99])
def test_a_shorter_length_fits_where_a_longer_one_does(monkeypatch, card, packed):
    """What --check offers in place of a length it turns down is a shorter one."""
    monkeypatch.setenv("POROS_PACK_MICRO_BATCHES", packed)
    fits = [_plan(card, length=n).peak_vram_allocated.value <= card - CONTEXT_GIB
            for n in range(64, 1025, 64)]
    assert fits == sorted(fits, reverse=True) and fits[0]


def test_glimmers_sizes_count_its_attention_gate():
    s = estimate._sizes(CONFIG)
    gate = 6656 * 32 * 128
    assert s.layer_bf16 == 2 * 483_917_824  # a layer's dequantized weights, as the run holds them
    assert s.per_rank == 52 * (2 * (6656 + 4096) + 2 * (6656 + 256) + (6656 + 4096)
                               + 3 * (6656 + 19968)) and gate == 27_262_976


def test_the_plans_constants_are_the_runs_own():
    pytest.importorskip("torch")
    from poros.core.fused import fixed_gemm, layer_graphs
    from poros.train import block_major, compute

    assert (estimate._GRAPH_CHUNK, estimate._GRAPH_TOKENS, estimate._GRAPH_SHARE) == (
        layer_graphs.CHUNK, layer_graphs.MAX_TOKENS, layer_graphs.BUDGET_SHARE)
    assert (estimate._GLIMMER_GRAPHS, estimate._KEEP_CARD, estimate._KEEP_FREE) == (
        compute.GLIMMER_GRAPHS, compute.KEEP_CARD, compute.KEEP_FREE)
    assert (estimate._PACK_MAX_LENGTH, estimate._PACK_MAX_ROWS) == (
        block_major.PACK_MAX_LENGTH, max(fixed_gemm.CHECK_ROWS))


def test_a_lora_of_some_linear_layers_is_planned_as_it_runs(monkeypatch):
    """RunCompute.two_passes refuses it, so the plan must not count that route's kept values: it
    plans the release's, as for a run the route is switched off for."""
    from poros.plan import make

    def peak(names=None):
        return _plan(lora_target_modules=names).peak_vram_allocated.value

    some = peak(["q_proj", "v_proj"])
    assert peak() == peak([f"{p}_proj" for p in ("q", "k", "v", "o", "gate", "up", "down")]) != some
    monkeypatch.setattr(make, "glimmer_two_passes", lambda cfg, block=None: False)
    assert peak() == some == peak(r".*self_attn\..*_proj")


def test_micro_batches_packed_as_one_are_planned_as_one(monkeypatch):
    alone = _plan(rows=1, grad_accum=4).peak_vram_allocated.value  # from layer graphs
    monkeypatch.setenv("POROS_PACK_MICRO_BATCHES", "1")
    packed = _plan(rows=1, grad_accum=4).peak_vram_allocated.value
    assert packed < alone and packed == _plan(rows=4, grad_accum=1).peak_vram_allocated.value


def test_only_a_held_out_passes_graphs_are_dropped(monkeypatch):
    """Graphs an update trained from stay: the next unpacked update replays them."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.core.fused import layer_graphs

    cleared = []
    monkeypatch.setattr(layer_graphs, "clear", lambda: cleared.append(True))
    held_out = SimpleNamespace(shapes={}, whole={})
    trained = SimpleNamespace(shapes={"a shape": ["its graphs"]}, whole={})
    for kinds, dropped in (({}, 0), ({1: held_out}, 1), ({1: held_out, 2: trained}, 0)):
        monkeypatch.setattr(layer_graphs._St, "kinds", kinds)
        cleared.clear()
        layer_graphs.clear_held_out()
        assert len(cleared) == dropped, kinds


def test_a_packed_update_drops_the_held_out_passes_graphs(monkeypatch):
    """No packed layer runs from a graph, so the ones a held-out pass captured go before it."""
    pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.core.fused import layer_graphs
    from poros.train import block_major

    cleared = []
    monkeypatch.setattr(layer_graphs, "clear_held_out", lambda: cleared.append(True))
    monkeypatch.setattr(block_major, "_shape", lambda b: b)

    class _Ran(Exception):
        pass

    def fits(shapes):
        raise _Ran(shapes)

    for packed in (True, False):
        monkeypatch.setattr(block_major, "_packs", lambda *a, p=packed: p)
        trainer = SimpleNamespace(model=SimpleNamespace(), compute=SimpleNamespace(
            note=lambda **k: None, dense_fits=fits))
        with pytest.raises(_Ran):
            block_major.update(trainer, [(1, 100), (1, 300)], rng=None)
    assert cleared == [True]


def test_the_graphs_take_only_what_an_update_leaves():
    gib = 2**30
    slab = 0.9 * gib
    left = int(23.0 * gib - 6.2 * gib - compute.GRAPHS_MARGIN)
    assert compute.graphs_room(23.0 * gib, 6.2 * gib, slab) == left
    assert compute.graphs_room(7.45 * gib, 6.2 * gib, slab) == 0  # under the slab is left
    # on 8 GiB no graph: every length fits; on 12 and 24 the graphs are in the figure
    assert _plan(8.0).peak_vram_allocated.value < 7.45 < _plan(12.0).peak_vram_allocated.value


@pytest.mark.parametrize("model_type", ["qwen3_5_text", "muse_glimmer_text"])
def test_only_glimmers_graphs_give_way_to_the_room(monkeypatch, model_type):
    """Qwen3.5's graphs keep their share of the card on any card, as in 1.0.6, and whatever a
    Muse Glimmer run in the same process set before."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from poros.core.fused import layer_graphs
    from poros.sss import tune
    from poros.train import compute as train_compute

    share, ran = 2 << 30, {}
    monkeypatch.setattr(layer_graphs, "budget_share", lambda device: share)
    monkeypatch.setattr(layer_graphs._St, "limit", {0: 0})  # the run before had no room
    monkeypatch.setattr(tune, "vram_budget", lambda device: 1 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    lm_head = torch.nn.Linear(64, 128, bias=False)
    monkeypatch.setattr(train_compute, "_lm_head_or_none", lambda t: lm_head)
    text = {"model_type": model_type, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
    trainer = SimpleNamespace(
        device=torch.device("cuda:0"), block_manager=object(),
        config=SimpleNamespace(per_device_batch_size=1, max_seq_length=1024, block_size=1,
                               gradient_accumulation_steps=8, path="efficient"),
        model=SimpleNamespace(config=SimpleNamespace(to_dict=lambda: text), parameters=lambda: []))
    run = SimpleNamespace(_t=trainer, _block_dequant_mb=lambda: 900, _keep_headroom=lambda: 0,
                          glimmer_two_passes=True,
                          note=lambda **said: ran.update(said))
    needs = []
    room = compute.graphs_room
    monkeypatch.setattr(compute, "graphs_room", lambda usable, need, slab: (
        needs.append(need), room(usable, need, slab))[1])
    train_compute.RunCompute.fit_graphs(run)
    trainer.config.path = "sequential"  # one micro-batch at a time
    train_compute.RunCompute.fit_graphs(run)
    trainer.config.path, trainer.config.recipe = "efficient", "dpo"  # a pair a pass: two rows
    train_compute.RunCompute.fit_graphs(run)
    if needs:  # each micro-batch's last hidden state and its gradient, 1,024 x 64 fp32 values
        assert needs[0] - needs[1] == 2 * 7 * 1024 * 64 * 4 and needs[2] > needs[0]
    if model_type == "muse_glimmer_text":
        assert layer_graphs._St.limit == {0: 0} and ran == {"layer_graphs_gib": 0.0}
    else:
        assert layer_graphs._St.limit == {0: share} and not ran


def test_the_host_ram_estimate_is_at_least_each_measured_peak():
    """Frozen layers, an update's saved inputs and the process: over every run's host peak, 256 to
    4,096 tokens, by under a quarter but where the run held fewer micro-batches at once than an
    update has (``FrozenKeep.spans``: by the link's speed, which it measures and no plan knows)."""
    for run in _runs() + _runs("host_runs"):
        got = _plan(rows=run["rows"], grad_accum=run["grad_accum"],
                    length=run["longest_row"]).peak_host_ram
        assert got.source == "estimated"
        assert run["host_rss_gib"] <= got.value, run["run"]
        if "micro_batches_at_once" not in run:
            assert got.value <= 1.25 * run["host_rss_gib"], run["run"]


def test_the_plain_commands_runs_are_estimated_from_its_rows():
    """poros train's own 1 x 8, cut at 2,048 tokens where its rows end at 1,018 (the scan reads
    1,133): both estimates over each run's peaks, no card it trained on turned down, and the one it
    ran out of memory on not passed."""
    for run in _runs("plain_runs"):
        p = _plan(run["card_gib"], grad_accum=8, length=2048, context=run["context_gib"],
                  longest=1133, offload_embeddings_and_head=run["offloaded_tables"])
        vram, host = p.peak_vram_allocated.value, p.peak_host_ram.value
        if run["s_per_update"] is None:
            assert vram > p.gpu.free_gib, run["run"]
            continue
        assert run["allocated_gib"] <= vram, run["run"]
        if run["updates"] > 12:
            assert vram <= p.gpu.free_gib, run["run"]
        assert run["host_rss_gib"] <= host <= 1.25 * run["host_rss_gib"], run["run"]


def test_the_host_ram_estimate_counts_the_tokens_of_an_update():
    """rows x micro-batches x length: what poros train's 1 x 8 holds, not a benchmark's 1 x 4."""
    host = {(r, g, n): _plan(rows=r, grad_accum=g, length=n).peak_host_ram.value
            for r, g, n in ((1, 4, 4096), (1, 8, 2048), (2, 4, 2048), (8, 1, 2048), (1, 4, 2048))}
    assert len({v for k, v in host.items() if k != (1, 4, 2048)}) == 1
    assert host[1, 8, 2048] - host[1, 4, 2048] == pytest.approx(4 * 2048 * 52 * 6656 * 4 / 2**30,
                                                                abs=0.11)


def test_the_sequential_loop_is_sized_by_its_measured_runs():
    for run in _runs("sequential_runs"):
        p = _plan(length=run["longest_row"], path="sequential", block_size=run["block_size"])
        assert run["allocated_gib"] <= p.peak_vram_allocated.value <= p.gpu.free_gib, run["run"]
        assert run["host_rss_gib"] <= p.peak_host_ram.value <= 1.1 * run["host_rss_gib"]


def _checked(length, grad_accum, host, longest, card=23.99, free=None, **settings):
    """The check of a run whose data's longest row the scan reads as ``longest`` tokens."""
    from poros.preflight import fit

    cfg = PorosConfig(model_name_or_path="meta-models/Muse-Glimmer-1.5-30B", max_seq_length=length,
                      gradient_accumulation_steps=grad_accum, per_device_batch_size=1,
                      lora_rank=16, lora_dropout=0.0, **{"block_size": 1, **settings})
    cfg._head = "run"
    cfg._longest_rows = (longest,) * 64 if isinstance(longest, int) else longest
    gpu = _plan(card).gpu
    if free is not None:
        gpu = gpu.model_copy(update={"free_gib": free})
    return cfg, fit.check(cfg, lambda c: make_plan(
        c, model_type="muse_glimmer", support="validated", entry="dense", gpu=gpu,
        model_config=CONFIG, host_free_gib=host))


def test_a_run_past_the_host_ram_moves_to_sequential_or_stops_with_a_length():
    """A 32 GB computer, 28 GiB available, poros train's 1 x 8."""
    cfg, found = _checked(2048, 8, 28.0, 1800)  # moved, and said with its cost
    assert cfg.path == "sequential" and found.host is None
    assert "estimate" in found.path[1] and "result is the same" in found.path[1]
    cfg, found = _checked(4096, 8, 28.0, 4329)  # no path is known to fit: before the load
    assert cfg.path is None and "(estimated)" in found.host.head
    assert found.host.advice[0].startswith("max_seq_length: 1024 needs less")
    assert _checked(4096, 8, 64.0, 4329)[1].host is None


@pytest.mark.parametrize("length,longest", [(1024, 690), (2048, 900), (4096, 900)])
def test_short_rows_are_never_moved_or_stopped_whatever_length_they_are_cut_at(length, longest):
    """The planned length is a power of two, up to twice the rows': they are sized by the rows."""
    cfg, found = _checked(length, 8, 28.0, longest)
    assert cfg.path is None and not (found.path or found.host or found.host_warning)


def test_each_micro_batch_is_sized_by_its_own_row():
    """One row of 4,000 tokens among rows of 900, 1 x 8: about 30 GiB, not eight long rows' 58."""
    rows = (4000,) + (900,) * 200
    host = _checked(4096, 8, 64.0, rows)[1].p.peak_host_ram.value
    assert 29 < host < 32
    cfg, found = _checked(4096, 8, 34.0, rows)
    assert cfg.path is None and not (found.path or found.host or found.host_warning)
    one = _plan(grad_accum=4, length=4096, longest=rows).peak_host_ram.value
    two = _plan(rows=2, grad_accum=4, length=4096, longest=rows).peak_host_ram.value
    tokens = 4096 + 3 * 991  # two rows a micro-batch: both padded to its longer
    assert two - one == pytest.approx(tokens * 52 * 6656 * 4 / 2**30, abs=0.11)
    cfg, found = _checked(4096, 8, 28.0, rows)  # the length that fits cuts the one long row
    assert found.host.advice[0].startswith("max_seq_length: 1536 needs less")


def test_rows_not_read_only_warn():
    cfg, found = _checked(4096, 8, 28.0, None)
    assert cfg.path is None and found.host is None and "may run out" in found.host_warning


def test_a_path_you_set_is_kept_and_an_8_gib_card_is_not_moved_past_it():
    cfg, found = _checked(2048, 8, 28.0, 1800, path="efficient")
    assert cfg.path == "efficient" and found.host is not None
    cfg, found = _checked(2048, 8, 28.0, 1800, card=8.0)  # sequential's inputs: past that GPU
    assert cfg.path is None and found.host.advice[0].startswith("max_seq_length: 1024 needs less")


def test_the_rows_length_reaches_every_plan_of_a_start(tmp_path):
    """From the scan onto the config and its copies, and into the agents' card."""
    import inspect

    from poros.cli.commands.train import _at_data_length
    from poros.cli.verbs.shared import plan_for

    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps({"text": "a" * n}) + "\n" for n in (40, 4000)))
    cfg = PorosConfig(model_name_or_path="m", dataset=str(data))
    at, _ = _at_data_length(cfg)
    assert cfg._longest_rows == at._longest_rows == (1000, 10)
    assert at.model_copy(deep=True)._longest_rows == (1000, 10)
    assert "longest" in inspect.signature(plan_for).parameters


@pytest.mark.parametrize("card,moved", [(7.5, True), (7.75, True), (8.0, True), (12.0, False),
                                        (23.99, False)])
def test_the_plain_command_moves_the_tables_where_they_do_not_fit(card, moved):
    """At 7.5 GiB 1 x 8 runs out of memory with the tables on the GPU and trains with them in host
    RAM: an 8 GB card's check puts them there by itself, and says so."""
    cfg, found = _checked(2048, 8, 64.0, 1133, card=card)
    assert bool(cfg.offload_embeddings_and_head) is moved and bool(found.offload) is moved
    assert not (found.vram or found.warning or found.host)


@pytest.mark.parametrize("card,free,host,moved", [
    (8.0, 7.6, 64.0, True), (8.0, 7.95, 64.0, True), (8.0, 7.6, 30.0, False),
    (10.0, 9.6, 64.0, False)])
def test_an_8_gb_card_takes_the_tables_place_it_was_measured_with(card, free, host, moved):
    """Nearly empty, before CUDA's own context is there, an 8 GB card has room for them by the
    estimate; 40 updates at 7.5 and 8.0 GiB ran with them in host RAM. Not where the host has no
    room for them, nor where the user set their place."""
    cfg, found = _checked(2048, 8, host, 1019, card=card, free=free)
    assert bool(cfg.offload_embeddings_and_head) is moved and bool(found.offload) is moved
    assert not (found.vram or found.warning or found.host)
    if moved:
        assert "measured" in cfg.offload_reason
        cfg, found = _checked(2048, 8, host, 1019, card=card, free=free,
                              offload_embeddings_and_head=False)
        assert cfg.offload_embeddings_and_head is False


@pytest.mark.parametrize("path", [None, "sequential"])
@pytest.mark.parametrize("told", [{"loop": "classic"}, {"recipe": "dpo"}, {"loop": "sft"}])
def test_every_loop_and_path_of_glimmer_takes_one_layer_a_block(told, path):
    """Plain text (the classic loop), pairs and path=sequential too: four at 4,096 tokens ran a
    24 GB card out of memory. A block_size you set stays, and Qwen3.5 keeps its rule."""
    from types import SimpleNamespace

    from poros.preflight import fit

    def block(set_to=None, config=CONFIG, length=4096):
        cfg = PorosConfig(model_name_or_path="m", max_seq_length=length, lora_dropout=0.0,
                          block_size=set_to, path=path,
                          **({"recipe": "dpo"} if "recipe" in told else {}))
        if "loop" in told:
            cfg.tell_loop(told["loop"])
        plan = SimpleNamespace(entry="dense", gpu=_plan().gpu)

        def planner(c):
            return plan

        planner.model_config = config
        said = fit.graphed_block(cfg, planner)
        assert not (path and length <= 2048 and said) or said == fit.SEQUENTIAL_BLOCK_REASON
        return cfg.block_size

    assert block() == block(length=1024) == 1 and block(4) == 4
    assert block(config={"model_type": "qwen3_5_text", "layer_types": ["linear_attention"]}) is None


def test_a_pairs_two_rows_are_both_counted():
    """DPO passes a pair's chosen and rejected together: twice the saved inputs in host RAM, and
    two rows' activations where the graphs' room is sized."""
    one = _plan(grad_accum=4, length=1024).peak_host_ram.value
    pair = _plan(grad_accum=4, length=1024, recipe="dpo").peak_host_ram.value
    assert pair - one == pytest.approx(4 * 1024 * 52 * 6656 * 4 / 2**30, abs=0.11)


def test_the_ssd_stores_own_figure_is_not_added_to():
    """It has the saved inputs, the tables and the process already: over the measured run (path
    efficient, 1 x 4, rows of up to 743 tokens, 10.39 GiB), and under the RAM store's."""
    for tables in (False, True):
        one, two = (_plan(length=1024, grad_accum=8, store="ssd", store_path="x", longest=1200,
                          offload_embeddings_and_head=tables, **pair).peak_host_ram.value
                    for pair in ({}, {"recipe": "dpo"}))  # a pair's second row is not in it
        assert two - one == pytest.approx(8 * 1024 * 52 * 6656 * 4 / 2**30, abs=0.11)
        p = _plan(length=743, store="ssd", store_path="x", longest=690,
                  offload_embeddings_and_head=tables)
        own = next(x for x in p.stores if x.store == "ssd").peak_host_ram.value
        assert p.peak_host_ram.value == own and 10.39 <= own, tables


@pytest.mark.parametrize("loop,micro", [("run", 2), ("chunked", 8)])
def test_fewer_rows_than_an_update_takes(loop, micro):
    """Two rows at 1 x 8: a recipe's update ends with its data, the classic loop goes round."""
    from poros.plan.make import _glimmer_tokens

    cfg = PorosConfig(model_name_or_path="m", max_seq_length=2048, gradient_accumulation_steps=8,
                      per_device_batch_size=1)
    cfg._head, cfg._longest_rows = loop, (3000, 3000)
    assert _glimmer_tokens(cfg, 2048) == micro * 2048


def test_rows_proven_to_fill_the_length_are_charged_it():
    """Token-dense rows (code, numbers) the scan reads as 1,400 tokens, one proven to fill 2,048:
    the others are read as much too short as it was."""
    from poros.plan.make import _glimmer_tokens

    cfg = PorosConfig(model_name_or_path="m", max_seq_length=2048, gradient_accumulation_steps=8,
                      per_device_batch_size=1)
    cfg._head, cfg._longest_rows = "run", (1400,) * 7 + (700,)
    assert _glimmer_tokens(cfg, 2048) < 8 * 1600
    cfg._reached_length = 2048
    assert _glimmer_tokens(cfg, 2048) == 7 * 2048 + 1025


def test_a_pair_is_scanned_by_its_longer_side(tmp_path):
    """A row's length stays all its text, as every plan has read it; an update's memory is sized by
    the longer of the two sequences a pair trains, each its prompt and one answer."""
    from poros.cli.verbs.train_data import scan

    pair = {"prompt": "p" * 400, "chosen": "c" * 1200, "rejected": "r" * 800}
    turns = {"prompt": [{"role": "user", "content": "p" * 400}],
             "chosen": [{"role": "assistant", "content": "c" * 1200}],
             "rejected": [{"role": "assistant", "content": "r" * 2000}]}
    for name, text in (("a.jsonl", "".join(json.dumps(r) + "\n" for r in (pair, turns))),
                       ("a.json", json.dumps([pair, turns]))):
        (tmp_path / name).write_text(text)
        got = scan(str(tmp_path / name), tmp_path)
        assert got.longest_rows[1] == 400 and 600 <= got.longest_rows[0] <= 605
        assert got.longest_tokens >= 900
    (tmp_path / "a.csv").write_text("prompt,chosen,rejected\n%s,%s,%s\n" % tuple(pair.values()))
    got = scan(str(tmp_path / "a.csv"), tmp_path)
    assert got.longest_rows == (400,) and got.longest_tokens == 600
