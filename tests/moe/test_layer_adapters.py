"""A MoE run's adapters beside its experts (``poros.moe.adapters.attach_layer_adapters``).

By default every standard MoE family also adapts its attention, linear attention (Gated
DeltaNet), Qwen4's hyper-connections, the shared expert and dense MLP layers; ``experts`` keeps
the experts alone, exactly as before 1.0.5; a list picks among the layers' linears. On tiny
random models, on CPU: what attaches, the planner's count of it, determinism (reruns and
streamed against resident, bit for bit), save, resume and merged export, and the refusals.
"""

from __future__ import annotations

import json
import types

import pytest

from tests.conftest import roomy_disk_on_a_mac
from tests.moe import require_tested_transformers

torch = pytest.importorskip("torch")
require_tested_transformers()

from transformers import AutoModelForCausalLM, Qwen3MoeConfig  # noqa: E402

from poros.core.errors import PorosConfigError, PorosOOMError  # noqa: E402
from poros.moe.arch import EXPERTS_ONLY, MoeArch  # noqa: E402
from poros.moe.prepare import MoeConfig, prepare_moe  # noqa: E402
from poros.plan.estimate import layer_lora_per_rank  # noqa: E402
from poros.train.adapters import NativeLoraLinear  # noqa: E402
from tests.moe.qwen4_tiny import tiny_config, write_tiny_checkpoint  # noqa: E402
from tests.moe.test_families import CONFIGS  # noqa: E402

RANK = 4


def _qwen3_moe_config():
    return Qwen3MoeConfig(vocab_size=96, hidden_size=64, intermediate_size=96,
                          moe_intermediate_size=40, num_hidden_layers=3, mlp_only_layers=[1],
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          num_experts=8, num_experts_per_tok=2)


def _build(config):
    torch.manual_seed(0)
    if getattr(config, "model_type", None) == "qwen4_moe":
        from poros.moe.qwen4.modeling import Qwen4MoeForCausalLM

        model = Qwen4MoeForCausalLM(config)
    else:
        model = AutoModelForCausalLM.from_config(config)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0, 0.05)
    return model


def _wrapped(model) -> dict:
    return {n: m for n, m in model.named_modules() if isinstance(m, NativeLoraLinear)}


FAMILIES = {"qwen3_moe": _qwen3_moe_config, "qwen4_moe": tiny_config, **CONFIGS}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_default_adapts_the_layers_and_the_plan_counts_them(family):
    """Each family's non-expert linears get adapters (never a router, an expert or anything
    outside the decoder layers), and config.json's arithmetic counts their parameters exactly
    (Gemma 4's mixed attention widths: a bound)."""
    config = FAMILIES[family]()
    model = _build(config)
    arch = MoeArch.from_config(model.config).on_model(model)
    prepare_moe(model, MoeConfig(streamed=False, look_ahead=0, lora_rank=RANK, lora_alpha=8))
    wrapped = _wrapped(model)
    assert wrapped and all(n.startswith(arch.layer_path + ".") for n in wrapped)
    assert not [n for n in wrapped if ".experts." in n or n.endswith((".gate", ".router"))]
    assert all(m.lora_A.dtype == torch.float32 and m.lora_A.requires_grad
               and not m.base_layer.weight.requires_grad for m in wrapped.values())
    attention = {n.rsplit(".", 1)[-1] for n in wrapped if ".self_attn." in n}
    assert attention & {"q_proj", "q_a_proj", "kv_a_proj_with_mqa"}
    counted = sum(p.numel() for m in wrapped.values() for p in (m.lora_A, m.lora_B))
    planned = RANK * layer_lora_per_rank(config.to_dict())
    if family == "gemma4_moe":
        assert counted <= planned
    else:
        assert counted == planned
    if family == "qwen4_moe":
        leaves = {n.rsplit(".", 1)[-1] for n in wrapped}
        assert {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
                "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight",
                "q_proj", "k_proj", "v_proj", "o_proj"} <= leaves
        assert [n for n in wrapped if ".shared_expert." in n]
        assert not [n for n in wrapped if "indexer" in n or ".ple." in n
                    or n.endswith("shared_expert_gate")]


def test_experts_alone_is_the_adapter_before_1_0_5():
    """``experts``: no linear is wrapped, only the experts' adapters train, and they are the
    default run's own (the layers' adapters draw from seed + 1 in a forked generator, so the
    experts' and the caller's random stream are untouched)."""
    runs = {}
    for targets in (None, EXPERTS_ONLY):
        model = _build(_qwen3_moe_config())
        torch.manual_seed(5)
        prepare_moe(model, MoeConfig(streamed=False, look_ahead=0, lora_rank=RANK,
                                     lora_target_modules=targets))
        after = torch.rand(4)  # the caller's stream, after the attach
        runs[targets] = (model, after)
    alone, _ = runs[EXPERTS_ONLY]
    assert not _wrapped(alone)
    trained = {n: p for n, p in alone.named_parameters() if p.requires_grad}
    assert trained and all(".adapter.lora_" in n for n in trained)
    default = dict(runs[None][0].named_parameters())
    for name, param in trained.items():
        assert torch.equal(param, default[name]), name
    assert torch.equal(runs[None][1], runs[EXPERTS_ONLY][1])


def test_a_list_picks_among_the_layers_and_a_name_that_matches_nothing_is_refused():
    model = _build(_qwen3_moe_config())
    prepare_moe(model, MoeConfig(streamed=False, look_ahead=0, lora_rank=RANK,
                                 lora_target_modules=["experts", "q_proj", "mlp.down_proj"]))
    assert sorted({n.split(".", 3)[-1] for n in _wrapped(model)}) == [
        "mlp.down_proj", "self_attn.q_proj"]
    assert [n for n in _wrapped(model) if n.endswith("mlp.down_proj")] == [
        "model.layers.1.mlp.down_proj"]  # the dense layer's; the experts are never wrapped
    with pytest.raises(PorosConfigError, match="q_poj"):
        prepare_moe(_build(_qwen3_moe_config()),
                    MoeConfig(streamed=False, look_ahead=0, lora_target_modules=["q_poj"]))
    with pytest.raises(PorosConfigError, match="gate"):  # a router is never a target
        prepare_moe(_build(_qwen3_moe_config()),
                    MoeConfig(streamed=False, look_ahead=0, lora_target_modules="gate"))


def _qwen4_steps(ckpt, *, streamed: bool, targets=None):
    from poros.moe.load import load_moe_streamed

    torch.manual_seed(123)
    model = load_moe_streamed(str(ckpt), dtype=torch.bfloat16)
    prepare_moe(model, MoeConfig(lora_rank=RANK, lora_alpha=8, lora_dropout=0.1,
                                 streamed=streamed, expert_compute="reference", seed=123,
                                 lora_target_modules=targets))
    model.train()
    ids = torch.randint(3, 250, (1, 16), generator=torch.Generator().manual_seed(9))
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    losses = []
    for step in range(3):
        torch.manual_seed(1000 + step)  # both arms draw the same dropout masks
        opt.zero_grad()
        out = model(input_ids=ids, labels=ids.clone())
        out.loss.backward()
        opt.step()
        losses.append(out.loss.detach().clone())
    adapters = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    model.model.layers[1].ple.ple_embedding.ple_store.close()
    return losses, adapters


def _bits(t):
    return t.reshape(-1).view(torch.uint8)


def test_qwen4_default_trains_bit_for_bit_streamed_resident_and_rerun(tmp_path):
    ckpt, _, _ = write_tiny_checkpoint(tmp_path / "q4")
    runs = [_qwen4_steps(ckpt, streamed=s) for s in (True, False, True)]
    first, _, _ = runs
    names = set(first[1])
    assert {n for n in names if "input_mix_weight_down.lora_B" in n}
    assert {n for n in names if "linear_attn.in_proj_qkv.lora_A" in n}
    for losses, adapters in runs[1:]:
        assert adapters.keys() == first[1].keys()
        for a, b in zip(losses, first[0], strict=True):
            assert torch.equal(_bits(a), _bits(b))
        for name, tensor in adapters.items():
            assert torch.equal(_bits(tensor), _bits(first[1][name])), name
    # the layers' adapters trained: B leaves zero once a step has a gradient for it
    moved = [n for n, t in first[1].items() if n.endswith("lora_B") and ".adapter." not in n
             and t.abs().sum() > 0]
    assert any("hyper_connection" in n for n in moved) and any("self_attn" in n for n in moved)


def _loader(n, seq=16, vocab=96):
    ids = torch.randint(0, vocab, (n, seq), generator=torch.Generator().manual_seed(1))
    rows = [{"input_ids": x, "labels": x.clone()} for x in ids]
    return torch.utils.data.DataLoader(rows, batch_size=1)


def _trainer(base, output_dir, **overrides):
    from poros.train.trainer import PorosTrainer

    knobs = dict(output_dir=str(output_dir), max_steps=2, save_steps=0, progress=False)
    return PorosTrainer.from_pretrained(str(base), **{**knobs, **overrides})


def test_the_default_saves_resumes_and_loads_bitwise(tmp_path):
    """A run with the default adapters saves them beside the experts' (adapter_weights.pt), a
    resumed run ends where the uninterrupted one did, at the default dropout, and a new run
    from the adapter (--init-adapter) loads every one of them."""
    base = tmp_path / "base"
    _build(CONFIGS["qwen2_moe"]()).to(torch.bfloat16).save_pretrained(base)
    full = _trainer(base, tmp_path / "a", max_steps=4, save_steps=2,
                    gradient_accumulation_steps=2)
    full.train(_loader(3))
    resumed = _trainer(base, tmp_path / "a", max_steps=4, gradient_accumulation_steps=2)
    resumed.train(_loader(3), resume_from=str(tmp_path / "a" / "checkpoint-2"))
    assert resumed.history.losses == full.history.losses[3:]
    trained = {n: p for n, p in full.model.named_parameters() if p.requires_grad}
    assert any(".self_attn.q_proj.lora_A" in n for n in trained)
    assert any(".shared_expert.gate_proj.lora_B" in n for n in trained)
    after = dict(resumed.model.named_parameters())
    for name, param in trained.items():
        assert torch.equal(param, after[name]), name
    resumed.save(str(tmp_path / "final"))
    saved = torch.load(tmp_path / "final" / "adapter_weights.pt", weights_only=True)
    assert saved.keys() == trained.keys()
    loaded = _trainer(base, tmp_path / "b")
    loaded.load_checkpoint(str(tmp_path / "final"), load_optimizer=False, load_rng=False)
    mine = dict(loaded.model.named_parameters())
    for name, tensor in saved.items():
        assert torch.equal(mine[name], tensor), name


def test_an_experts_adapter_does_not_load_into_a_default_run(tmp_path):
    base = tmp_path / "base"
    _build(CONFIGS["olmoe"]()).to(torch.bfloat16).save_pretrained(base)
    run = _trainer(base, tmp_path / "a", lora_target_modules="experts")
    run.train(_loader(2))
    run.save(str(tmp_path / "a"))
    other = _trainer(base, tmp_path / "b")
    with pytest.raises(Exception, match="lora"):
        other.load_checkpoint(str(tmp_path / "a"), load_optimizer=False, load_rng=False)


def test_export_folds_the_layers_adapters_in(tmp_path, monkeypatch):
    """``poros export`` merges the experts' and the other linears' LoRA; transformers reloads
    the result with the trained model's logits (fp32, so the merge is the only change)."""
    roomy_disk_on_a_mac(monkeypatch)
    from safetensors.torch import load_file
    from typer.testing import CliRunner

    from poros.cli.main import app

    base = tmp_path / "base"
    _build(CONFIGS["qwen2_moe"]()).save_pretrained(base)
    run = tmp_path / "run"
    trainer = _trainer(base, run, torch_dtype="float32", learning_rate=1e-2, warmup_steps=0)
    trainer.train(_loader(8))
    trainer.save(str(run))
    out = tmp_path / "merged"
    res = CliRunner().invoke(app, ["export", str(run), "-o", str(out)])
    assert res.exit_code == 0, res.output
    merged = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).to(trainer.device)
    ids = next(iter(_loader(1)))["input_ids"].to(trainer.device)
    trainer.model.eval()
    with torch.no_grad():
        assert torch.allclose(merged(input_ids=ids).logits, trainer.model(input_ids=ids).logits,
                              atol=1e-5)
    before = {k: v for f in base.glob("*.safetensors") for k, v in load_file(f).items()}
    after = {k: v for f in out.glob("*.safetensors") for k, v in load_file(f).items()}
    assert before.keys() == after.keys()
    changed = {n for n in before if not torch.equal(before[n], after[n])}
    assert any(".self_attn.o_proj." in n for n in changed)
    assert any(".shared_expert.down_proj." in n for n in changed)
    assert not [n for n in changed if "norm" in n or "embed" in n or ".gate.weight" in n]


def test_qwen4_export_folds_the_layers_adapters_in(tmp_path):
    from poros.moe.qwen4.export import export_merged

    ckpt, _, _ = write_tiny_checkpoint(tmp_path / "q4")
    _, adapters = _qwen4_steps(ckpt, streamed=False)
    # three tiny steps leave lora_B near 1e-9, a change no bf16 weight can hold: one that it can
    trained = "model.layers.0.attn_hyper_connection.input_mix_weight_down.lora_B"
    adapters[trained] = 0.1 * torch.randn(adapters[trained].shape, dtype=adapters[trained].dtype,
                                          generator=torch.Generator().manual_seed(5))
    export_merged(str(ckpt), adapters, str(tmp_path / "out"), scaling=2.0)
    from safetensors.torch import load_file

    merged = {k: v for f in (tmp_path / "out").glob("*.safetensors")
              for k, v in load_file(f).items()}
    base = {k: v for f in ckpt.glob("*.safetensors") for k, v in load_file(f).items()}
    name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"
    a = adapters["model.layers.0.attn_hyper_connection.input_mix_weight_down.lora_A"]
    b = adapters[trained]
    expected = (base[name].float() + 2.0 * (b.float() @ a.float())).to(base[name].dtype)
    assert torch.equal(merged[name], expected) and not torch.equal(expected, base[name])
    stray = dict(adapters, **{"model.layers.0.nowhere.lora_A": a,
                              "model.layers.0.nowhere.lora_B": b})
    with pytest.raises(ValueError, match="nowhere"):
        export_merged(str(ckpt), stray, str(tmp_path / "out2"), scaling=2.0)
    assert not (tmp_path / "out2").exists()


def _settings(**over):
    base = dict(model_name_or_path="m", torch_dtype="bfloat16", learning_rate=2e-4,
                adam_epsilon=1e-8, adam_beta2=0.999, lora_target_modules=None, lora_bias="none",
                adapter_backend="native", block_size=None, startup_parity_selfcheck="off")
    return types.SimpleNamespace(**{**base, **over})


def test_the_refusal_takes_the_new_option():
    from poros.preflight.start import moe_settings_refusal

    for ok in (None, "experts", ["q_proj", "o_proj"], "in_proj_qkv"):
        assert moe_settings_refusal(_settings(lora_target_modules=ok), False) is None
    err = moe_settings_refusal(_settings(lora_target_modules=["q_proj", "lm_head"]), False)
    assert "lm_head" in err.info.message and "experts" in err.info.remediation
    err = moe_settings_refusal(_settings(lora_target_modules="experts"), False, "inkling2_loop")
    assert err is not None and "inkling2_loop" in err.info.message
    assert moe_settings_refusal(_settings(), False, "inkling2_loop") is None
    for targets, metal in ((["lm_head"], False), (["q_proj"], True)):  # never "set experts"
        err = moe_settings_refusal(_settings(lora_target_modules=targets), metal, "inkling2_loop")
        assert err.info.remediation == "Remove lora_target_modules."
    for ok in (None, "experts", ["experts"]):  # a Mac trains the experts alone
        assert moe_settings_refusal(_settings(lora_target_modules=ok), True) is None
    err = moe_settings_refusal(_settings(lora_target_modules=["q_proj"]), True)
    assert "on a Mac" in err.info.message
    err = moe_settings_refusal(_settings(block_size=4), False)
    assert "block_size" in err.info.message and "lora_target_modules" not in err.info.message


def test_the_out_of_memory_hint_on_moe_names_the_sequential_path_and_the_length():
    from poros.train.compute import out_of_memory

    err = PorosOOMError(seq_len=1024, moe_path="fast")
    assert "path=sequential" in err.info.remediation and "--seq-len" in err.info.remediation
    assert "block_size" not in err.info.remediation
    assert err.info.fix == {"path": "sequential", "max_seq_length": 512}
    err = PorosOOMError(seq_len=1024, moe_path="sequential")
    assert "path=" not in err.info.remediation and "--seq-len" in err.info.remediation
    dense = PorosOOMError(block_size=4, seq_len=1024)
    assert "block_size" in dense.info.remediation
    trainer = types.SimpleNamespace(
        model=types.SimpleNamespace(_poros_moe_store=object()),
        config=types.SimpleNamespace(path="efficient"), compute=None)
    err = out_of_memory(trainer, block_size=None, seq_len=2048)
    assert "path=sequential" in err.info.remediation and "block_size" not in err.info.remediation
    assert "lora_target_modules" not in err.info.remediation  # the experts alone
    from poros.moe.adapters import LayerLoraLinear

    adapted = LayerLoraLinear(torch.nn.Linear(4, 4, bias=False), 2, 2)
    trainer.model = types.SimpleNamespace(_poros_moe_store=object(), modules=lambda: [adapted])
    trainer.config.path = "sequential"
    err = out_of_memory(trainer, block_size=None, seq_len=2048)
    assert err.info.remediation.startswith("Try a shorter --seq-len.")
    assert "lora_target_modules=experts" in err.info.remediation
    assert err.info.fix == {"max_seq_length": 1024}  # the length alone: the targets are a choice


def test_the_out_of_memory_hint_names_no_targets_a_resume_or_a_start_adapter_cannot_take():
    """A resumed run, or one from a starting adapter, keeps its adapter's shape: another
    lora_target_modules would fail its resume, so the hint names only the path and length."""
    from poros.moe.adapters import LayerLoraLinear
    from poros.train.compute import out_of_memory

    adapted = LayerLoraLinear(torch.nn.Linear(4, 4, bias=False), 2, 2)
    model = types.SimpleNamespace(_poros_moe_store=object(), modules=lambda: [adapted])
    for resumed, start in ((True, None), (False, "runs/a/checkpoint-10")):
        trainer = types.SimpleNamespace(model=model, compute=None, _resumed=resumed,
                                        config=types.SimpleNamespace(path="sequential",
                                                                     init_adapter=start))
        err = out_of_memory(trainer, block_size=None, seq_len=2048)
        # a resume keeps its max_seq_length (resume_verdict refuses another): no shorter one
        assert ("--from and a shorter --seq-len" in err.info.remediation) is resumed
        assert ("max_seq_length" in err.info.fix) is not resumed
        assert "lora_target_modules" not in err.info.remediation
    trainer.config.path, trainer._resumed = "fast", True
    err = out_of_memory(trainer, block_size=None, seq_len=2048)
    assert err.info.remediation == "Try path=sequential." and err.info.fix == {"path": "sequential"}


def test_the_plan_counts_the_new_adapters_state():
    from poros.plan.make import _layer_adapter_gib

    raw = json.loads(json.dumps(tiny_config().to_dict()))
    cfg = types.SimpleNamespace(lora_target_modules=None, lora_rank=16, per_device_batch_size=1,
                                max_seq_length=1024)
    from poros.plan.estimate import layer_lora_inputs

    weights, inputs = layer_lora_per_rank(raw), layer_lora_inputs(raw)
    assert weights > 0 and inputs > 0
    from poros.plan.make import LAYER_ADAPTER_BYTES

    assert LAYER_ADAPTER_BYTES == 21     # fp32 weight, grad, 2 moments; bf16 copy; sibling stacks
    assert _layer_adapter_gib(cfg, raw) == (21 * 16 * weights + 4 * 1024 * inputs) / 2**30
    cfg.lora_target_modules = "experts"
    assert _layer_adapter_gib(cfg, raw) == 0


def test_without_config_json_the_plan_quotes_no_experts_alone_peak_for_more_adapters(monkeypatch):
    """No config.json to size the adapters beside the experts: the peaks are unknown, never an
    experts-alone receipt's as measured; the experts alone still quote their receipt."""
    from poros.cli.schemas import PlanGpu
    from poros.core.config import PorosConfig
    from poros.plan.make import make_plan

    monkeypatch.setattr("poros.plan.configs.read_model_config", lambda model, revision=None: None)
    gpu = PlanGpu(name="NVIDIA GeForce RTX 3090", total_gib=24.0, free_gib=23.5, source="torch")

    def peak(targets):
        cfg = PorosConfig(model_name_or_path="Qwen/Qwen3-30B-A3B-Instruct-2507",
                          dataset="synthetic", max_seq_length=512, path="sequential",
                          moe_expert_compute="reference", lora_target_modules=targets)
        return make_plan(cfg, model_type="qwen3_moe", support="validated", entry="moe",
                         gpu=gpu).peak_vram_allocated

    assert peak("experts").source == "measured"
    assert peak(None).value is None and peak(["q_proj"]).value is None


def test_the_cli_out_of_memory_screen_on_moe_offers_the_sequential_path(monkeypatch):
    """``poros train``'s out-of-memory screen on a MoE run: path=sequential first, then a shorter
    --seq-len, never a block size (the MoE path refuses one)."""
    import typer

    from poros.cli import train_cmd

    seen = {}
    monkeypatch.setattr(train_cmd, "error_screen",
                        lambda *a, **k: seen.update(k) or [])
    monkeypatch.setattr(train_cmd, "out", lambda lines: None)
    monkeypatch.setattr(train_cmd.term, "current_argv",
                        lambda: ["train", "run.yaml", "--path", "fast"])
    cfg = types.SimpleNamespace(block_size=None, max_seq_length=2048)
    st = types.SimpleNamespace(step=3, vram_peak_gb=20.0, card_gb=24.0)
    with pytest.raises(typer.Exit):
        train_cmd._oom(PorosOOMError(seq_len=2048, moe_path="fast"), cfg, "run.yaml", st,
                       lambda exc: None)
    assert seen["fix"].label == "Retry with --path sequential"
    assert seen["fix"].command.endswith("train run.yaml --path sequential")
    assert seen["context"][0].startswith("path fast · seq 2048")


def test_the_model_forms_out_of_memory_screen_offers_path_as_a_setting(monkeypatch):
    """``poros train <model> ... path=fast`` (the model form) takes path as a setting: its retry
    replaces path=fast with path=sequential, never --path (which the model form refuses)."""
    import shlex

    import typer

    from poros.cli import train_cmd
    from poros.cli.words.grammar import parse

    seen = {}
    monkeypatch.setattr(train_cmd, "error_screen", lambda *a, **k: seen.update(k) or [])
    monkeypatch.setattr(train_cmd, "out", lambda lines: None)
    words = ["train", "Qwen/Qwen3-30B-A3B", "--data", "c.jsonl", "path=fast"]
    monkeypatch.setattr(train_cmd.term, "current_argv", lambda: list(words))
    cfg = types.SimpleNamespace(block_size=None, max_seq_length=2048)
    st = types.SimpleNamespace(step=3, vram_peak_gb=20.0, card_gb=24.0)
    with pytest.raises(typer.Exit):
        train_cmd._oom(PorosOOMError(seq_len=2048, moe_path="fast"), cfg, shlex.join(
            ["poros", *words]), st, lambda exc: None)
    assert seen["fix"].label == "Retry with path=sequential"
    again = parse(shlex.split(seen["fix"].command)[1:])
    assert again.clauses["path"].value == "sequential" and "--path" not in again.flags


@pytest.mark.parametrize("bias, alpha, dropout", [(False, 16, 0.0), (True, 8, 0.0),
                                                  (False, 8, 0.1)])
def test_the_layer_adapter_computes_the_fp32_adapters_math(bias, alpha, dropout):
    """``LayerLoraLinear`` is ``NativeLoraLinear``'s parameters and math in fewer kernels: in
    fp32 its output and every gradient are the reference's to rounding; a pass without grad is
    its grad pass bit for bit; its factors' casts follow every in-place update."""
    from poros.moe.adapters import LayerLoraLinear

    torch.manual_seed(0)
    base = torch.nn.Linear(32, 24, bias=bias)
    torch.manual_seed(1)
    mine = LayerLoraLinear(base, 16, alpha, dropout)
    torch.manual_seed(1)
    ref = NativeLoraLinear(base, 16, alpha, dropout)
    assert torch.equal(mine.lora_A, ref.lora_A)  # the same draws
    with torch.no_grad():
        mine.lora_B.normal_()
        ref.lora_B.copy_(mine.lora_B)
    x = torch.randn(2, 5, 32)
    xs = [x.clone().requires_grad_() for _ in range(2)]
    for m, xi in zip((mine, ref), xs):
        torch.manual_seed(7)  # the same dropout mask
        m(xi).square().sum().backward()
    tol = dict(rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(xs[0].grad, xs[1].grad, **tol)
    torch.testing.assert_close(mine.lora_A.grad, ref.lora_A.grad, **tol)
    torch.testing.assert_close(mine.lora_B.grad, ref.lora_B.grad, **tol)
    assert mine.lora_A.grad.dtype == mine.lora_B.grad.dtype == torch.float32
    mine.eval()
    with torch.no_grad():
        quiet = mine(x)
    assert torch.equal(quiet, mine(x).detach())
    with torch.no_grad():
        mine.lora_B.add_(1.0)  # an optimizer step: the cached casts are made again
        expected = base(x) + mine.scaling * (x @ mine.lora_A.t()) @ mine.lora_B.t()
    torch.testing.assert_close(mine(x).detach(), expected, **tol)


def test_siblings_on_one_input_run_as_one_node_with_the_same_math():
    """q, k and v (``SHARED_INPUT``) share one node: their outputs and every gradient are the
    fp32 reference's to rounding, a pass without grad is the grad pass bit for bit, and an
    output only ever serves the input it was computed from (another input, or a sibling called
    twice, computes again)."""
    import copy

    from poros.moe.adapters import LayerLoraLinear, share_inputs

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(32, 24, bias=False)
            self.k_proj = torch.nn.Linear(32, 8, bias=False)
            self.v_proj = torch.nn.Linear(32, 8, bias=False)

        def forward(self, x):
            return (self.q_proj(x).sum(-1) + self.k_proj(x).square().sum(-1)
                    + 2 * self.v_proj(x).sum(-1))

    torch.manual_seed(0)
    plain = Attention()
    pair = []
    for cls in (NativeLoraLinear, LayerLoraLinear):
        m = copy.deepcopy(plain)
        torch.manual_seed(3)
        for n in ("q_proj", "k_proj", "v_proj"):
            setattr(m, n, cls(getattr(m, n), 4, 8))
            with torch.no_grad():
                getattr(m, n).lora_B.normal_()
        pair.append(m)
    ref, mine = pair
    assert share_inputs(mine) == 1
    x = torch.randn(2, 5, 32)
    outs = []
    for m in (ref, mine):
        xi = x.clone().requires_grad_()
        out = m(xi)
        out.sum().backward()
        outs.append((out.detach(), xi.grad))
    tol = dict(rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(outs[1][0], outs[0][0], **tol)
    torch.testing.assert_close(outs[1][1], outs[0][1], **tol)
    for n in ("q_proj", "k_proj", "v_proj"):
        torch.testing.assert_close(getattr(mine, n).lora_A.grad, getattr(ref, n).lora_A.grad,
                                   **tol)
        torch.testing.assert_close(getattr(mine, n).lora_B.grad, getattr(ref, n).lora_B.grad,
                                   **tol)
    with torch.no_grad():
        assert torch.equal(mine(x), outs[1][0])
        y = torch.randn(2, 5, 32)
        q_of_x = mine.q_proj(x)
        torch.testing.assert_close(mine.k_proj(y), ref.k_proj(y), **tol)  # not x's
        torch.testing.assert_close(mine.q_proj(x), q_of_x, **tol)  # called twice: again
