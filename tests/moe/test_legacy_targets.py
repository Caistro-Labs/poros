"""A MoE run saved before 1.0.5 recorded lora_target_modules null for its experts alone: read back
as "experts", so eval, chat, --from and a resume rebuild the adapter it trained."""

import sys

import pytest

torch = pytest.importorskip("torch")

from poros.moe.legacy import recorded_targets  # noqa: E402


def test_an_experts_only_adapter_reads_back_as_experts(tmp_path):
    torch.save({"model.layers.0.mlp.adapter.lora_A_gate_up": torch.zeros(2, 2),
                "model.layers.0.mlp.adapter.lora_B_down": torch.zeros(2, 2)},
               tmp_path / "adapter_weights.pt")
    assert recorded_targets(None, tmp_path) == "experts"
    assert recorded_targets(["q_proj"], tmp_path) == ["q_proj"]       # a recorded value stays


def test_a_layer_adapter_or_no_adapter_leaves_it_unset(tmp_path):
    assert recorded_targets(None, tmp_path) is None                     # nothing saved there
    torch.save({"model.layers.0.mlp.adapter.lora_A_gate_up": torch.zeros(2, 2),
                "model.layers.0.self_attn.q_proj.lora_A": torch.zeros(2, 2)},
               tmp_path / "adapter_weights.pt")
    assert recorded_targets(None, tmp_path) is None                     # a 1.0.5 default run


def test_a_light_install_without_torch_leaves_it_unset(tmp_path, monkeypatch):
    """No torch (a light install): the value stays as given, so a start's rank clash is still
    E_CONFIG, not a missing dependency."""
    torch.save({"model.layers.0.mlp.adapter.lora_A_gate_up": torch.zeros(2, 2)},
               tmp_path / "adapter_weights.pt")
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch raises
    assert recorded_targets(None, tmp_path) is None


def test_chat_swaps_weights_with_a_tracked_write():
    from types import SimpleNamespace

    from poros.cli.verbs.chat import _put

    lin = torch.nn.Linear(2, 2)
    before = lin.weight._version
    _put(SimpleNamespace(model=lin), [torch.ones(2, 2), torch.ones(2)])
    assert lin.weight._version > before and torch.equal(lin.weight, torch.ones(2, 2))


def test_a_layer_routed_familys_expert_adapter_and_a_checkpoint_only_run(tmp_path):
    torch.save({"model.language_model.layers.0.adapter.lora_A_gate_up": torch.zeros(2, 2)},
               tmp_path / "adapter_weights.pt")                         # Gemma 4: on the layer
    assert recorded_targets(None, tmp_path) == "experts"
    run = tmp_path / "run"
    for step in (5, 10):                                                # no final save: the newest
        (run / f"checkpoint-{step}").mkdir(parents=True)
    torch.save({"model.layers.0.mlp.adapter.lora_A_gate_up": torch.zeros(2, 2)},
               run / "checkpoint-10" / "adapter_weights.pt")
    assert recorded_targets(None, run) == "experts"


def test_a_name_no_moe_linear_has_is_refused_before_the_load():
    from types import SimpleNamespace

    from poros.preflight.start import moe_settings_refusal

    base = dict(torch_dtype="bfloat16", learning_rate=2e-4, adam_beta2=0.999, adam_epsilon=1e-8,
                lora_bias="none", adapter_backend="native", block_size=None,
                startup_parity_selfcheck="off", model_name_or_path="m")
    err = moe_settings_refusal(SimpleNamespace(lora_target_modules="all-linear", **base), False)
    assert err is not None and "all-linear" in str(err)
    ok = moe_settings_refusal(SimpleNamespace(lora_target_modules=["q_proj", "experts"], **base),
                              False)
    assert ok is None
