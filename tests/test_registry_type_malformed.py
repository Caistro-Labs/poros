"""registry_type on a gemma4 config whose variant fields are not numbers: "unknown", which the
ordinary architecture refusal refuses, never a TypeError. Every well-formed config reads as
before (the rule as released, written out here)."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import pytest

from poros.core.arch_registry import registry_type


def _released_rule(config):
    def field(holder, name):
        return holder.get(name) if isinstance(holder, dict) else getattr(holder, name, None)

    model_type = field(config, "model_type")
    text = field(config, "text_config") or config
    if model_type in ("gemma4", "gemma4_text") and field(text, "enable_moe_block"):
        return "gemma4_moe"
    if model_type in ("gemma4", "gemma4_text") and any(
            (field(text, k) or 0) > 0
            for k in ("hidden_size_per_layer_input", "num_kv_shared_layers")):
        return "gemma4_per_layer"
    return model_type


def _well_formed():
    facts = json.loads(resources.files("poros.plan").joinpath("config_facts.json").read_text())
    configs = [dict(m["fields"]) for m in facts["models"].values()]
    real = Path(__file__).parent / "metal" / "real_configs"
    configs += [json.loads(p.read_text()) for p in sorted(real.glob("*.json"))]
    for kind in ("gemma4", "gemma4_text"):  # each variant, by its ints
        configs += [{"model_type": kind}, {"model_type": kind, "enable_moe_block": True},
                    {"model_type": kind, "hidden_size_per_layer_input": 256},
                    {"model_type": kind, "num_kv_shared_layers": 0},
                    {"model_type": kind, "text_config": {"num_kv_shared_layers": 20}}]
        # empty non-numbers: the release read them as 0, plain gemma4, and still does
        configs += [{"model_type": kind, "hidden_size_per_layer_input": empty}
                    for empty in ("", [], {})]
    return configs


def test_every_well_formed_config_reads_as_released():
    configs = _well_formed()
    assert len(configs) > 10
    assert registry_type({"model_type": "gemma4", "num_kv_shared_layers": ""}) == "gemma4"
    for config in configs:
        assert registry_type(config) == _released_rule(config), config


@pytest.mark.parametrize("bad", ["1", [256], {"n": 1}])
def test_a_variant_field_that_is_not_a_number_reads_as_unknown(bad):
    config = {"model_type": "gemma4", "hidden_size_per_layer_input": bad}
    assert registry_type(config) == "unknown"
    assert registry_type({"model_type": "gemma4_text",
                          "text_config": {"num_kv_shared_layers": bad}}) == "unknown"


def test_the_pinned_malformed_gemma4_gets_the_architecture_refusal(monkeypatch):
    """No config.json at the default branch, a malformed gemma4 at the pin: --unvalidated's
    family is "unknown", and the refusal is the ordinary one."""
    import poros.cli.train_cmd as train_cmd
    import poros.plan.configs as configs
    from poros.preflight import command

    monkeypatch.setattr(configs, "read_model_config", lambda model, revision=None: (
        {"model_type": "gemma4", "hidden_size_per_layer_input": "1"}
        if revision == "pinned" else None))
    kind = train_cmd._family_trained("org/m", None, "pinned")
    assert kind == "unknown"
    seen = type("Seen", (), {"refused": "its family could not be read", "model_type": "unknown"})
    refusal = command.unvalidated_refusal("org/m", kind, False, lambda m: seen(), "pinned")
    assert refusal is not None and refusal.code == "E_ARCH_UNSUPPORTED"


def test_the_real_reader_refuses_the_malformed_pinned_gemma4(monkeypatch):
    """The same repo through the command's own reader (poros.cli.verbs.arch.reading, the Hub
    stood in): --unvalidated is refused with E_ARCH_UNSUPPORTED, nothing asserted."""
    pytest.importorskip("transformers")
    import poros.cli.train_cmd as train_cmd
    import poros.plan.configs as configs
    from poros.cli import contract
    from poros.cli.verbs import arch

    malformed = {"model_type": "gemma4", "hidden_size_per_layer_input": "1"}
    monkeypatch.setattr(configs, "read_model_config", lambda model, revision=None: (
        malformed if revision == "pinned" else None))
    monkeypatch.setattr(arch, "_from_hub", lambda model, *revision: arch._Seen(
        malformed if revision == ("pinned",) else None))
    refused, asserted = [], []
    monkeypatch.setattr(contract, "refused", lambda r: refused.append(r.code))
    monkeypatch.setattr("poros.core.arch_registry.assert_this_command", asserted.append)
    kind = train_cmd._family_trained("org/m", None, "pinned")
    train_cmd._assert_family("org/m", kind, False, "pinned")
    assert refused == ["E_ARCH_UNSUPPORTED"]
