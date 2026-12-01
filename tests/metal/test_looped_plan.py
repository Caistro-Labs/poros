"""A looped decoder's plan on a Mac (Inkling 2 Mini's released config): what it counts and keeps.

Arithmetic on the config alone (an empty skeleton on the meta device), as ``poros arch`` and the
Mac's table read it: its fp32 attention adapters and their Adam state counted beside the experts'
at the run's rank, 48 saved boundaries a token (one per visit), a loop whose schedule would be too
long refused from its arithmetic before any schedule is built, and the release's own formats
alone exempt from the Mac's bf16-only rule.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros.core.arch_registry import asserted  # noqa: E402
from poros.metal import layout, reads_release, table  # noqa: E402

RELEASED = json.loads((Path(__file__).parent / "real_configs" / "inkling_2_mini.json").read_text())
TEXT = RELEASED["text_config"]


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(RELEASED))
    return str(tmp_path)


def test_its_layout_counts_the_attention_adapters_and_a_boundary_a_visit():
    found = layout.layout_of(RELEASED)
    h, heads, kv, d = (TEXT["hidden_size"], TEXT["num_attention_heads"],
                       TEXT["num_key_value_heads"], TEXT["head_dim"])
    q, k = heads * d, kv * d
    # q, k, v and o, rank 16, fp32: 16 * (in + out) * 4 bytes each, on every layer
    per_layer = 16 * 4 * ((h + q) + 2 * (h + k) + (q + h))
    assert found.attention_adapter_bytes_16 == TEXT["num_hidden_layers"] * per_layer
    loop = TEXT["loop_config"]
    visits = TEXT["num_hidden_layers"] + (loop["num_passes"] - 1) * (
        loop["core_end"] - loop["core_start"])
    assert visits == 48
    assert found.per_token_gb * 1e9 == 3 * 4 * TEXT["vocab_size"] + 4 * h * visits
    plain = layout.layout_of({"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2,
                              "num_attention_heads": 4, "num_key_value_heads": 2,
                              "intermediate_size": 128, "vocab_size": 100})
    assert plain.attention_adapter_bytes_16 == 0  # no other model counts any


def test_a_loop_too_long_for_a_schedule_is_refused_from_its_arithmetic():
    raw = copy.deepcopy(RELEASED)
    raw["text_config"]["loop_config"]["num_passes"] = 10**9
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="decoder-layer calls"):
        layout.layout_of(raw)
    assert time.perf_counter() - t0 < 30  # nothing a pass long was built
    assert table._layout(json.dumps(raw, sort_keys=True)) is None  # no row, no crash
    from poros.moe.inkling2.config import text_config_of

    assert text_config_of(raw).visits_per_forward > 10**9  # the family's own config reads it


def test_the_kept_layers_are_sized_at_the_run_s_rank(folder):
    """A folder of the release trains as the catalog's model (its family has Mac rows): at the
    measured length and rank the measured run's count, elsewhere the arithmetic's at the run's
    rank."""
    size = table._size(folder)
    assert size.attention_adapter > 0
    at = {rank: table.layers_to_keep(folder, 128, table.REFERENCE, rank=rank)
          for rank in (8, 16, 32, 64)}
    assert at[16] == 4 and at[8] == 4  # a lower rank is not counted as freeing room
    assert at[32] < at[16] and at[64] == 0
    assert table.layers_to_keep(folder, 512, table.REFERENCE) == 2
    assert table.layers_to_keep(folder, 128, "apple-m4-10gpu") == 0  # memory unread


INKLING = "thinkingmachines/Inkling-2-Mini"


def test_a_measured_row_keeps_the_loop_layers_its_run_kept(monkeypatch):
    """At the measured row's length and rank on its Mac (run C, 128 tokens, rank 16: layers 6 to
    9), a run keeps that count, whatever the arithmetic would give; the arithmetic is not asked."""
    assert table.kept_measured(INKLING, 128, table.REFERENCE) == 4
    monkeypatch.setattr(table, "held", lambda *a, **k: pytest.fail("arithmetic asked"))
    assert table.layers_to_keep(INKLING, 128, table.REFERENCE) == 4


@pytest.mark.parametrize("seq, rank, device_class_", [
    (512, 16, table.REFERENCE),  # no measured row at this length
    (128, 32, table.REFERENCE),  # nor at this rank
    (128, 16, "apple-m4-10gpu-24gb"),  # nor on this Mac
    (128, 16, "apple-m4-pro-20gpu-48gb"),
])
def test_elsewhere_the_kept_layers_are_the_arithmetic_s(seq, rank, device_class_):
    """Without a measured row there, the count is the arithmetic's: the model's floor times the
    margin measured runs needed, as with no run of it at all (a run's own peak holds the layers it
    kept, so it never sizes them)."""
    assert table.kept_measured(INKLING, seq, device_class_, rank) is None
    size, room = table._size(INKLING), table.budget(device_class_)
    need = size.memory * table.margin("moe") + size.per_token * seq
    extra = max(0.0, rank / 16 - 1) * (table.EXPERT_ADAPTER_COPIES * size.adapter
                                       + table.ATTENTION_ADAPTER_COPIES * size.attention_adapter)
    want = max(0, int((min(room.pool, room.gpu) - need - extra - table.KEEP_HEADROOM_GB)
                      // size.slab))
    assert table.layers_to_keep(INKLING, seq, device_class_, rank) == want
    if (seq, rank, device_class_) == (512, 16, table.REFERENCE):
        assert want == 2  # run D's own count, which the arithmetic gave it


def test_a_looped_decoder_s_runs_set_no_other_model_s_margin():
    """The MoE margin is the most any MoE model's runs held past their floor, the looped decoder
    left out: its runs' peaks include the loop layers they kept on the GPU."""
    from poros.cli.words.models import catalog

    seen = [table._measured_held(e.id) / table._SIZES[e.id].memory for e in catalog()
            if e.entry == "moe" and e.id in table._SIZES and e.id != INKLING
            and table._measured_held(e.id) is not None]
    assert table.margin("moe") == max([1.0, *seen])
    assert table._measured_held(INKLING) / table._SIZES[INKLING].memory > table.margin("moe")


@pytest.mark.parametrize("mark, fmt, reads", [
    (RELEASED["quantization_config"], "U8", True),  # the release: NVFP4 codes are bytes
    (RELEASED["quantization_config"], "F8_E4M3", True),
    (RELEASED["quantization_config"], None, False),  # unread: its own reason stands
    (RELEASED["quantization_config"], "unknown", False),
    (None, "BF16", True),  # a bf16 save of the decoder
    (None, "U8", False),  # an unmarked bytes conversion
    (None, "F8_E4M3", False),  # an unmarked float8 one
    (None, None, False),  # no safetensors read (a GGUF repo)
    (None, "unknown", False),
    (None, "F16", False),  # an F16 conversion
    (None, "F32", False),
    ({"quant_method": "awq", "bits": 4}, "I32", False),  # another quantizer's
    ({"quant_method": "gptq", "bits": 4}, "U8", False),
])
def test_only_what_the_mac_s_pack_reads_is_exempt_from_its_bf16_rule(mark, fmt, reads):
    raw = copy.deepcopy(RELEASED)
    raw.pop("quantization_config")
    if mark is not None:
        raw["quantization_config"] = mark
    assert reads_release(raw, fmt) is reads
    assert not reads_release({"model_type": "qwen3_moe"}, "BF16")


# -- moe_expert_format on a Mac -------------------------------------------------------------------


QWEN = {"model_type": "qwen2", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 100,
        "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 128}


@pytest.mark.parametrize("which", ["inkling", "qwen2", "unread"])
def test_a_mac_takes_moe_expert_format_nf4_for_the_looped_family_alone(tmp_path, which):
    """nf4 (what a Mac Inkling run records) passes the Mac's validator for the family whose
    visits it runs; any other model, whether its config.json reads (the route would see its
    type) or not (nothing after would), is refused it here, in the validator's own words, as
    before. released is refused every model on a Mac."""
    from poros import metal
    from poros.core.config import PorosConfig
    from poros.core.errors import PorosConfigError

    folder = tmp_path / which
    folder.mkdir()
    if which != "unread":
        (folder / "config.json").write_text(json.dumps(RELEASED if which == "inkling" else QWEN))
    config = PorosConfig(model_name_or_path=str(folder), moe_expert_format="nf4")
    if which == "inkling":
        metal.validate(config)
    else:
        with pytest.raises(PorosConfigError, match=r"cannot honour moe_expert_format='nf4'"):
            metal.validate(config)
    with pytest.raises(PorosConfigError, match=r"cannot honour moe_expert_format='released'"):
        metal.validate(PorosConfig(model_name_or_path=str(folder), moe_expert_format="released"))


# -- A loop too long: the Mac's bound, not the family's -----------------------------------------


def test_a_long_loop_constructs_as_before_and_the_mac_refuses_it_from_arithmetic(tmp_path):
    """The tests' six-layer decoder repeating layers 2-3 for 2,047 passes (4,098 layer calls a
    forward) is a config the family reads, as it did (CUDA's route); a Mac refuses it from its
    arithmetic, in its plan (no row) and before its own setup packs anything."""
    from types import SimpleNamespace

    from poros.core.errors import PorosConfigError
    from poros.metal.layout import MOST_VISITS
    from poros.train.trainer import PorosTrainer
    from tests.moe import inkling2_tiny as tiny

    long = tiny.config(loop_num_passes=2047)
    assert long.visits_per_forward == 4098 > MOST_VISITS
    raw = {**long.to_dict(), "model_type": "inkling2_loop_text"}
    with pytest.raises(ValueError, match="requires 4098 decoder-layer calls"):
        layout.layout_of(raw)
    (tmp_path / "config.json").write_text(json.dumps(raw))
    holder = SimpleNamespace(config=SimpleNamespace(model_name_or_path=str(tmp_path)),
                             _routed_type="inkling2_loop_text")
    with asserted("inkling2_loop_text"):
        with pytest.raises(PorosConfigError, match="requires 4098 decoder-layer calls"):
            PorosTrainer._check_resolved_on_metal(holder, tmp_path)
        ok = {**tiny.config().to_dict(), "model_type": "inkling2_loop_text"}
        (tmp_path / "config.json").write_text(json.dumps(ok))
        PorosTrainer._check_resolved_on_metal(holder, tmp_path)  # the tests' own loop: 10 calls


GEMMA2 = {"model_type": "gemma2", "architectures": ["Gemma2ForCausalLM"], "hidden_size": 64,
          "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
          "head_dim": 16, "intermediate_size": 128, "vocab_size": 100, "torch_dtype": "bfloat16"}


def test_a_field_named_visits_per_forward_means_nothing_to_another_family(tmp_path):
    """A bf16 Gemma 2 config carrying ``visits_per_forward: 4098`` as extra metadata plans and
    sets up on a Mac as it did: the bound reads a looped decoder's arithmetic alone."""
    from types import SimpleNamespace

    from poros.train.trainer import PorosTrainer

    marked = {**GEMMA2, "visits_per_forward": 4098}
    assert layout.visits_past_bound(marked) is None
    assert layout.layout_of(marked) == layout.layout_of(GEMMA2)
    folder = tmp_path / "gemma"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(marked))
    PorosTrainer._check_resolved_on_metal(
        SimpleNamespace(config=SimpleNamespace(model_name_or_path=str(folder)),
                        _routed_type="gemma2"), folder)
    with asserted("gemma2"):
        made = table.derived(str(folder))
    assert made is not None and made.entry.metal  # its row, derived from its config, as before


def test_the_30b_moe_s_mac_plan_is_unchanged():
    """Qwen3-30B-A3B on the 16 GB M4: its row, its measured plan and the margin that sizes MoE
    models no run measured, as on the base (9bdf01a31)."""
    from poros.core.config import PorosConfig
    from poros.plan.make import make_plan

    model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    (row,) = table.rows(model, table.REFERENCE)
    assert (row.seq, row.tier, row.default, row.evidence) == (128, "ssd", True, "checked")
    assert table.margin("moe") == 1.6780200832000003
    assert table.layers_to_keep(model, 128, table.REFERENCE) == 0  # not a looped decoder
    cfg = PorosConfig(model_name_or_path=model, dataset="synthetic", lora_dropout=0.0,
                      store_path="/x")
    table.fill(cfg, table.REFERENCE)
    p = make_plan(cfg, model_type="qwen3_moe", support="validated", entry="moe",
                  gpu=table.plan_gpu(table.REFERENCE))
    assert p.fits is True and p.support == "validated"
    assert (p.peak_vram_allocated.value, p.gpu_visible.value, p.s_per_step.value) == (
        7.966, 5.822, 20.971)


def _kept_by_trainer(monkeypatch, **config):
    """What the trainer's Mac step keeps and records for Inkling 2 Mini's schedule on the 16 GB M4
    (an mps device, as a Mac's run has), with no device behind it: (layers, reason)."""
    from types import SimpleNamespace

    import poros.metal as metal
    from poros.train.trainer import PorosTrainer

    monkeypatch.setattr(metal, "device_class", lambda: table.REFERENCE)
    monkeypatch.delenv(metal.KEEP_LAYERS_ENV, raising=False)
    noted = {}
    source = SimpleNamespace(keep=None)
    manager = SimpleNamespace(source=source, keep=lambda layers: list(layers))
    source.keep = manager.keep
    cfg = SimpleNamespace(model_name_or_path=INKLING, max_seq_length=128, lora_rank=16,
                          per_device_batch_size=1, gradient_accumulation_steps=1)
    for k, v in config.items():
        setattr(cfg, k, v)
    me = SimpleNamespace(device=SimpleNamespace(type="mps"), config=cfg, block_manager=manager,
                         compute=SimpleNamespace(note=lambda **kw: noted.update(kw)))
    visits = [0, 1, 2, 3, 4, 5] + list(range(6, 18)) * 2 + list(range(18, 24))
    PorosTrainer._keep_loop_layers_on_metal(me, visits)
    return noted["mac_kept_layers"], noted["mac_kept_layers_reason"]


def test_the_measured_batch_shape_keeps_the_measured_count(monkeypatch):
    kept, why = _kept_by_trainer(monkeypatch)
    assert len(kept) == 4 and why == table.KEPT_AS_MEASURED


@pytest.mark.parametrize("shape", [{"per_device_batch_size": 2},
                                   {"gradient_accumulation_steps": 8}])
def test_another_batch_shape_keeps_the_arithmetic_s_count(monkeypatch, shape):
    """Batch 2 (or 8 micro-batches an update) at 128 tokens on the 16 GB M4: no run measured that
    shape, so the count and its reason are the arithmetic's, as on the base."""
    batch = shape.get("per_device_batch_size", 1)
    accum = shape.get("gradient_accumulation_steps", 1)
    assert table.kept_measured(INKLING, 128, table.REFERENCE, 16, batch, accum) is None
    want = table.layers_to_keep(INKLING, 128, table.REFERENCE, 16, batch, accum)
    size, room = table._size(INKLING), table.budget(table.REFERENCE)
    need = size.memory * table.margin("moe") + size.per_token * 128
    assert want == max(0, int((min(room.pool, room.gpu) - need - table.KEEP_HEADROOM_GB)
                              // size.slab))
    kept, why = _kept_by_trainer(monkeypatch, **shape)
    assert len(kept) == want and why == table.KEPT_BY_PLAN
