"""Inkling 2 Mini's experts on the Mac path: the Mac's expert module, one linear per expert, runs
the family's softcapped SwiGLU on both halves and sums the experts' shares in fp32, as the family's
own expert loop does, bit for bit on the CPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from tests.metal import looped_tiny as lt  # noqa: E402


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return lt.write_checkpoint(tmp_path_factory.mktemp("looped") / "source")


def _family(source):
    from poros.moe.inkling2.modeling import Inkling2LoopForCausalLM

    return Inkling2LoopForCausalLM.from_pretrained(source, dtype=torch.bfloat16)


def test_the_mac_s_experts_are_the_family_s(source):
    """The Mac's expert module (one linear per expert, the softcapped SwiGLU on both halves, the
    shares summed in fp32) against the family's own expert loop, on the same weights: equal."""
    from poros.metal.experts import Experts
    from poros.moe.adapters import ExpertLoraAdapter

    model = _family(source)
    gen = torch.Generator().manual_seed(9)
    for layer in model.model.layers:
        fused = layer.mlp.experts
        mac = Experts(fused).to(torch.bfloat16)
        assert mac.act_takes_up
        with torch.no_grad():
            for e in range(fused.num_experts):
                mac.gate_up_proj[e].weight.copy_(fused.gate_up_proj[e])
                mac.down_proj[e].weight.copy_(fused.down_proj[e])
        adapter = ExpertLoraAdapter(fused.num_experts, fused.hidden_dim, fused.intermediate_dim,
                                    rank=4, alpha=8)  # lora_B zero: no update
        object.__setattr__(mac, "adapter", adapter)
        hidden = torch.randn(32, 64, generator=gen).to(torch.bfloat16)
        _, weights, index = layer.mlp.gate(hidden)
        with torch.no_grad():
            assert torch.equal(mac(hidden, index, weights), fused(hidden, index, weights))


def test_the_reference_runs_the_family_s_own_experts(source):
    """With no LoRA its loop is the family's, on the weights training sees."""
    from poros.metal.tiny import _decoded

    model = _family(source)
    gen = torch.Generator().manual_seed(9)
    for layer in model.model.layers:
        fused = layer.mlp.experts
        fused.gate_up_proj.data = _decoded(fused.gate_up_proj.data)
        fused.down_proj.data = _decoded(fused.down_proj.data)
        zero = {"lora_A_gate_up": torch.zeros(8, 4, 64), "lora_B_gate_up": torch.zeros(8, 64, 4),
                "lora_A_down": torch.zeros(8, 4, 32), "lora_B_down": torch.zeros(8, 64, 4)}
        written = lt.LoopedExperts(fused, {k: v.to(torch.bfloat16) for k, v in zero.items()}, 2.0)
        written.gate_up_proj.data, written.down_proj.data = fused.gate_up_proj, fused.down_proj
        hidden = torch.randn(32, 64, generator=gen).to(torch.bfloat16)
        _, weights, index = layer.mlp.gate(hidden)
        with torch.no_grad():
            assert torch.equal(written(hidden, index, weights), fused(hidden, index, weights))

