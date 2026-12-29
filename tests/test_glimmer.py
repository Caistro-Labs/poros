"""Muse Glimmer 1.5 (``muse_glimmer``) on the dense engine, on the CPU: a tiny random model of
its real config.json (``tests/metal/real_configs/muse_glimmer_1_5_30b.json``) through
PorosTrainer's blockwise forward and backward against transformers' own forward, bit for bit,
and the four things that check rests on, each shown to matter: the wrapper loads as a causal LM,
the sliding layers take their own mask, the NoPE layers no rotary, and the head multiplies its
logits by ``output_multiplier`` before the soft cap (also in the chunked heads)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
if not hasattr(__import__("transformers"), "MuseGlimmerConfig"):  # pragma: no cover
    pytest.skip("this transformers has no Muse Glimmer", allow_module_level=True)

from poros.core.arch_registry import architectures, registry_type  # noqa: E402
from poros.train import forward, head  # noqa: E402
from poros.validate import tiny_route  # noqa: E402

RAW = json.loads((Path(__file__).parent / "metal" / "real_configs"
                  / "muse_glimmer_1_5_30b.json").read_text())


def test_the_registry_trains_its_text_model_on_the_dense_engine():
    spec = architectures()[registry_type(RAW)]
    assert (spec.model_type, spec.status, spec.entry) == ("muse_glimmer", "validated", "dense")
    assert spec.text_unreached == ("vision_tower", "vision_adapter", "vision_projection")


def test_the_wrapper_builds_as_a_causal_lm():
    from transformers import AutoModelForCausalLM

    from poros.metal import tiny

    model = AutoModelForCausalLM.from_config(tiny.shrink(RAW, hidden=32))
    assert type(model).__name__ == "MuseGlimmerForConditionalGeneration"


@pytest.mark.usefixtures("cpu_only")
def test_the_trainer_route_is_transformers_bit_for_bit():
    out = tiny_route.prove(RAW)
    route = out["routes"]["trainer"]
    assert out["ok"] and route["bitwise"] and out["compared"] == out["nonzero"] > 0, out


@pytest.mark.usefixtures("cpu_only")
@pytest.mark.parametrize("broken", ["nope", "scale"])
def test_each_glimmer_rule_is_one_the_check_sees(broken, monkeypatch):
    """Without the NoPE layers' missing rotary, or without the logit multiplier, the same check
    fails: it is not passing by accident."""
    if broken == "nope":
        monkeypatch.setattr(forward._Forward, "_nope_layer", lambda self, layer, index: False)
    else:
        monkeypatch.setattr(head._Head, "_logit_scale", lambda self: None)
    out = tiny_route.prove(RAW)
    assert not out["ok"] and out["routes"]["trainer"]["max_abs_diff"] > 1e-4, out


def test_the_chunked_head_multiplies_then_caps_as_transformers(monkeypatch):
    """HeadCrossEntropy over the scaled hidden state (DeviceHead.scaled) is the cross-entropy of
    transformers' head, ``c * tanh(l * m / c)``, to fp32 rounding: the loss and the hidden
    state's gradient."""
    from poros.core.fused import head as fused_head

    monkeypatch.setattr(fused_head, "CHUNK_ROWS", 64)
    m, cap, V = RAW["text_config"]["output_multiplier"], 20.0, 301
    g = torch.Generator().manual_seed(0)
    h = torch.randn(2, 150, 40, generator=g) * 3
    W = torch.randn(V, 40, generator=g) * 2
    labels = torch.randint(0, V, (2, 150), generator=g)
    labels[0, :30] = -100

    x = h.clone().requires_grad_(True)
    z = torch.tanh(torch.nn.functional.linear(x, W) * m / cap) * cap
    shift = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    want = torch.nn.functional.cross_entropy(z.reshape(-1, V), shift.reshape(-1))
    want.backward()

    trainer = type("T", (), {"_logit_scale": lambda self: m})()
    y = h.clone().requires_grad_(True)
    got = fused_head.HeadCrossEntropy.apply(head.DeviceHead(trainer).scaled(y), W, labels, cap)
    got.backward()
    torch.testing.assert_close(got, want.detach(), rtol=1e-5, atol=0)
    torch.testing.assert_close(y.grad, x.grad, rtol=1e-4, atol=1e-7)


def test_the_default_adapters_are_the_text_models_alone():
    """all-linear (the default) adapts every linear of the 52 text layers (attention q/k/v/o and
    its output gate, the MLP's three) and nothing of the vision tower, whose q_proj a list of names
    or a pattern reaches too."""
    from transformers import AutoModelForCausalLM

    from poros.metal import tiny
    from poros.train.model import _attach_peft_lora

    def adapted(targets):
        model = AutoModelForCausalLM.from_config(tiny.shrink(RAW, hidden=32))
        _, peft_model = _attach_peft_lora(model, lora_rank=4, lora_alpha=8, lora_dropout=0.0,
                                          lora_bias="none", target_modules=targets)
        return {n.rsplit(".lora_A", 1)[0] for n, _ in peft_model.named_parameters()
                if ".lora_A" in n}

    names = adapted("all-linear")
    assert names and not any("vision" in n for n in names)
    assert {n.split("layers.0.")[1] for n in names if ".layers.0." in n} == {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "self_attn.gate_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
    for named in (["q_proj", "v_proj"], r".*\.(q|v)_proj"):
        assert {n.rsplit(".", 1)[1] for n in adapted(named)} == {"q_proj", "v_proj"}
        assert not any("vision" in n for n in adapted(named))


def _tiny(folder):
    """A tiny random Muse Glimmer (its wrapper, vision tower too) saved in bf16."""
    from transformers import MuseGlimmerForConditionalGeneration

    from poros.metal import tiny

    torch.manual_seed(0)
    MuseGlimmerForConditionalGeneration(tiny.shrink(RAW, hidden=32)).to(
        torch.bfloat16).save_pretrained(folder)
    return folder


def _unregistered(monkeypatch):
    """transformers as another process has it: no wrapper Poros registered."""
    from transformers import AutoModelForCausalLM

    monkeypatch.setattr(AutoModelForCausalLM._model_mapping, "_extra_content", {})


def test_an_exports_load_line_runs_in_plain_transformers(tmp_path, monkeypatch):
    from poros.cli.verbs import export
    from poros.plan import configs

    out = _tiny(tmp_path / "m")
    _unregistered(monkeypatch)
    scope: dict = {}
    exec(export._load_line("merged", out, "hub/glimmer", None), scope)  # noqa: S102 - our line
    assert type(scope["model"]).__name__ == "MuseGlimmerForConditionalGeneration"
    monkeypatch.setattr(configs, "cached_model_config", lambda base, revision=None: {
        ("hub/glimmer", "abc"): RAW, ("hub/qwen", None): {"model_type": "qwen2"}}.get(
            (base, revision)))
    said = export._load_line("adapter", tmp_path / "a", "hub/glimmer", "abc")
    assert "AutoModelForImageTextToText as M" in said and "CausalLM" not in said
    # a base this process's Hub cache does not hold (a Mac's store on another disk): the catalog's
    said = export._load_line("adapter", tmp_path / "a", "meta-models/Muse-Glimmer-1.5-30B", None)
    assert "AutoModelForImageTextToText as M" in said
    for base in ("hub/qwen", "hub/unknown"):
        assert "AutoModelForCausalLM as M" in export._load_line("adapter", tmp_path, base, None)


@pytest.mark.usefixtures("cpu_only")
def test_a_merged_export_leaves_the_vision_tower_as_the_base_has_it(tmp_path):
    """Its run never read the tower and put no adapter on it, its q_proj named or not: byte for
    byte the base's, not its NF4 round trip. The text linears are merged as ever."""
    from safetensors.torch import load_file
    from transformers import MuseGlimmerForConditionalGeneration

    from poros.core.config import PorosConfig
    from poros.train.export import export_merged_dense
    from poros.train.model import _attach_peft_lora

    base, run = _tiny(tmp_path / "base"), tmp_path / "run"
    peft = _attach_peft_lora(MuseGlimmerForConditionalGeneration.from_pretrained(base), lora_rank=2,
                             lora_alpha=2, lora_dropout=0.0, lora_bias="none",
                             target_modules=["q_proj", "down_proj"])[1]
    with torch.no_grad():
        for n, p in peft.named_parameters():
            if "lora_" in n:
                p.normal_(0, 0.05)
    peft.save_pretrained(run)
    cfg = PorosConfig(model_name_or_path=str(base), quantization="nf4", lora_rank=2,
                      adapter_backend="peft")
    export_merged_dense(cfg, run, str(tmp_path / "out"), nf4_device="cpu")
    before, after = (load_file(p / "model.safetensors") for p in (base, tmp_path / "out"))
    towers = [k for k in before if ".vision" in k]
    assert towers and all(torch.equal(before[k], after[k]) for k in towers)
    moved = {k for k in before if not torch.equal(before[k], after[k])}
    assert any("q_proj" in k for k in moved) and any("up_proj" in k for k in moved)  # NF4's too


def test_the_standard_loader_registers_a_hub_ids_wrapper(monkeypatch):
    """nf4_load_strategy: gpu on the Hub id: its type is read from its config.json first."""
    from transformers import AutoModelForCausalLM, MuseGlimmerConfig

    from poros.plan import configs
    from poros.train import model

    _unregistered(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(configs, "read_model_config", lambda m, revision=None: RAW)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *a, **k:
                        MuseGlimmerConfig in AutoModelForCausalLM._model_mapping)
    assert model._load_model("meta-models/Muse-Glimmer-1.5-30B", torch.bfloat16,
                             nf4_load_strategy="gpu") is True


def _packing_trainer(monkeypatch, attention="sdpa", graphs=True):
    import types

    from poros.core import fused
    from poros.core.fused import layer_graphs

    MuseGlimmerTextDecoderLayer = type("MuseGlimmerTextDecoderLayer", (torch.nn.Module,), {})
    layer = MuseGlimmerTextDecoderLayer()
    layer._poros_orig_forward = None
    if graphs:
        setattr(layer, layer_graphs._ORIG, None)
    backbone = torch.nn.Module()
    backbone.layers = torch.nn.ModuleList([layer])
    backbone.config = types.SimpleNamespace(_attn_implementation=attention)
    monkeypatch.setattr(fused, "fixed_gemms", lambda m: True)
    monkeypatch.setenv("POROS_PACK_MICRO_BATCHES", "1")
    return types.SimpleNamespace(
        config=types.SimpleNamespace(lora_dropout=0.0, max_seq_length=1024), model=backbone,
        device=torch.device("cuda"), _get_decoder_backbone=lambda: backbone,
        trainable_parameters=[torch.nn.Parameter(torch.zeros(2))])


def _rows_of(*lengths, **more):
    return [{"input_ids": torch.zeros(1, n, dtype=torch.long), **more} for n in lengths]


@pytest.mark.parametrize("off", [None, "graphs", "eager", "not installed"])
def test_packing_needs_the_layer_graphs_row_lengths(off, monkeypatch):
    """The packed mask's row lengths come from layer_graphs.tag_rows, which a run with the graphs
    off or eager attention never reaches: there nothing packs, even with the switch on."""
    from poros.core.fused import layer_graphs
    from poros.train import block_major

    t = _packing_trainer(monkeypatch, attention="eager" if off == "eager" else "sdpa",
                         graphs=off != "not installed")
    monkeypatch.setenv(layer_graphs.ENV, "0" if off == "graphs" else "1")
    assert block_major._packs(t, _rows_of(100, 200)) is (off is None)


def test_packing_leaves_what_it_cannot_do_exactly(monkeypatch):
    from poros.train import block_major

    t = _packing_trainer(monkeypatch)
    assert block_major._packs(t, _rows_of(100, 200))
    # positions the caller gave may start a document over: its attention would cross into the next
    assert not block_major._packs(t, _rows_of(100, 200, position_ids=torch.zeros(1, 1)))
    # padding of a micro-batch's own: alone it runs at its real tokens' length, packed at another
    ones, held = torch.ones(1, 100), torch.ones(1, 100)
    held[0, 80:] = 0
    assert block_major._packs(t, [*_rows_of(100, attention_mask=ones), *_rows_of(200)])
    for mask in (held, held.flip(1), ones[None, None]):
        assert not block_major._packs(t, [*_rows_of(100, attention_mask=mask), *_rows_of(200)])
    # every row is padded to the longest: 32 x 1,024 held, however few of them are real tokens
    assert not block_major._packs(t, _rows_of(1024, *[64] * 31))
    # an earlier call's gradients: (P + g0) + g1 is not P + (g0 + g1)
    t.trainable_parameters[0].grad = torch.ones(2)
    assert not block_major._packs(t, _rows_of(100, 200))


@pytest.mark.parametrize("row", ["one document", "two documents", "no sliding layer"])
def test_a_long_rows_window_is_the_kernels_only_where_it_is_one_document(row, monkeypatch):
    """Past the window an unpadded row's sliding mask is marked, and the fused layers then take
    attn32's window in its place. transformers keeps documents packed in one row (position_ids that
    restart) apart by that mask alone: it stays unmarked, and is taken as it is."""
    import types

    from transformers import MuseGlimmerTextConfig

    from poros.core.fused import layer_graphs
    from poros.train.forward import _Forward

    kinds = ["full_attention" if row == "no sliding layer" else "sliding_attention",
             "full_attention"]
    cfg = MuseGlimmerTextConfig(num_hidden_layers=2, sliding_window=4, layer_types=kinds)
    cfg._attn_implementation = "sdpa"
    backbone = types.SimpleNamespace(config=cfg)
    trainer = types.SimpleNamespace(_get_decoder_backbone=lambda: backbone, _metal=False,
                                    _get_rotary_embedding_module=lambda: None)
    monkeypatch.setattr(layer_graphs, "takes_rows", lambda b: True)
    at = torch.arange(10)
    if row == "two documents":
        at = torch.cat([torch.arange(6), torch.arange(4)])
    masks = _Forward._prepare_decoder_attention(trainer, torch.zeros(1, 10, 8), None, at[None]).mask
    assert ("sliding_attention" in masks) is (row != "no sliding layer")
    marked = getattr(masks.get("sliding_attention"), "_poros_lg_rows", None)
    assert marked == ((10,) if row == "one document" else None)
    if row == "two documents":  # the second one's first token reads nothing of the first
        assert not masks["sliding_attention"][0, 0, 6, :6].any()


@pytest.mark.parametrize("ran", ["pinned", None])
def test_a_resume_keeps_the_frozen_gemms_its_run_multiplied_with(ran, monkeypatch):
    """POROS_PACK_MICRO_BATCHES pins them, and they give other bits: a checkpoint's own choice
    stands, whatever the variable says at the resume."""
    import types

    from poros.core import fused
    from poros.core.errors import PorosConfigError
    from poros.train.compute import RunCompute

    asked = []
    monkeypatch.setattr(fused, "pin_gemms", lambda model, on: asked.append(on) or on)
    t = types.SimpleNamespace(model=object(), config=types.SimpleNamespace())
    c = RunCompute(t)
    c.keep_checkpoint_gemms({"ran_compute": {"frozen_gemms": ran} if ran else {}})
    assert asked == [ran == "pinned"] and c.ran.get("frozen_gemms") == ran
    c.keep_checkpoint_gemms(None)  # no readable config: this run's own stands
    assert len(asked) == 1
    monkeypatch.setattr(fused, "pin_gemms", lambda model, on: False)
    if ran:
        with pytest.raises(PorosConfigError, match="pinned"):
            c.keep_checkpoint_gemms({"ran_compute": {"frozen_gemms": "pinned"}})


@pytest.mark.parametrize("bias", ["none", "all"])
def test_an_unread_vision_tower_only_where_nothing_of_it_trains(bias, monkeypatch):
    """PEFT trains every bias under lora_bias "all", the tower's too: then it is read."""
    from poros.train import model

    seen = {}

    def load(*a, **k):
        seen.update(k)
        raise RuntimeError("far enough")

    monkeypatch.setattr(model, "_load_model", load)
    with pytest.raises(RuntimeError, match="far enough"):
        model.PorosModel.from_pretrained("m", lora_target_modules=["q_proj"], lora_bias=bias,
                                         adapter_backend="peft")
    assert seen["text_only"] is (bias == "none")
