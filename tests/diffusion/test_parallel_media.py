"""Exercise separate optimizers, packed routing, native reload and gradient isolation."""

import copy
import importlib
from types import SimpleNamespace

import pytest

from tests.diffusion.tiny_models import flux_net, qwen_net, script

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", minversion="0.38")
peft = pytest.importorskip("peft")
LoraConfig = peft.LoraConfig

route_adapters = importlib.import_module("poros.diffusion.parallel").route_adapters


@pytest.mark.parametrize("placement", ["resident", "streamed"])
@pytest.mark.parametrize("routing", ["peft", "batched"])
def test_parallel_jobs_match_isolated_updates(tmp_path, monkeypatch, placement, routing):
    p = script(monkeypatch, "media_visual_parallel")
    torch.manual_seed(51)
    net = flux_net().requires_grad_(False)
    cfg = LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "to_v", "to_qkv_mlp_proj"])
    jobs = {}
    for name, seed in [("studio", 13), ("tabletop", 37)]:
        net.add_adapter(copy.deepcopy(cfg), adapter_name=name)
        rows = [{"clean": torch.randn(1, 8, 4, 4), "text": torch.randn(1, 5, 12)} for _ in range(3)]
        jobs[name] = {"seed": seed, "train": rows[:2], "val": rows[2:]}
    net.set_adapters(list(jobs))
    # A loss for studio cannot update tabletop even when both examples share a batch.
    with route_adapters(net, list(jobs), batched=routing == "batched"):
        p.losses(net, list(jobs), jobs, "train", 0, torch.device("cpu"))[0].backward()
    for n, t in net.named_parameters():
        if ".tabletop." in n:
            assert t.grad is None or t.grad.count_nonzero() == 0
    assert any(
        t.grad is not None and t.grad.count_nonzero()
        for n, t in net.named_parameters()
        if ".studio." in n
    )
    initial = {name: p.weights(net, name) for name in jobs}
    args = SimpleNamespace(
        placement=placement, routing=routing, resident_blocks=0, lr=1e-4, steps=2, output=tmp_path
    )
    a, sa = p.train(args, net, jobs, "serial", torch.device("cpu"), initial)
    b, sb = p.train(args, net, jobs, "packed", torch.device("cpu"), initial)
    if routing == "batched":
        assert b["training_routing_layer_calls"]["batched_layer_calls"] > 0
        assert a["training_routing_layer_calls"]["batched_layer_calls"] == 0
    for name in jobs:
        torch.testing.assert_close(sa[name], sb[name], atol=2e-6, rtol=1e-5)
        assert a["after"][name] == pytest.approx(b["after"][name], abs=2e-6)
        assert (tmp_path / "packed" / name / "adapter_model.safetensors").is_file()


@pytest.mark.parametrize("routing", ["peft", "batched"])
def test_qwen_packed_unequal_prompts_match_native_updates(tmp_path, monkeypatch, routing):
    p = script(monkeypatch, "media_visual_parallel")
    q = importlib.import_module("media_qwen_qualification")
    torch.manual_seed(72)
    net = qwen_net().requires_grad_(False)
    config = LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "add_q_proj"])
    jobs = {}
    for i, name in enumerate(["orange", "blue"]):
        net.add_adapter(copy.deepcopy(config), adapter_name=name)
        row = {
            "clean": torch.randn(1, 2, 4, 4),
            "text": torch.randn(1, 3 + i, 12),
            "mask": torch.ones(1, 3 + i, dtype=torch.bool),
        }
        jobs[name] = {"seed": 51 + i, "train": [row], "val": [row]}
    net.set_adapters(list(jobs))
    initial = {name: p.weights(net, name) for name in jobs}
    # Each unbatched job must reproduce the published packed-latent velocity objective.
    for name, j in jobs.items():
        with route_adapters(net, [name]):
            pred, target = q.predict(net, j["train"][0], j["seed"] + 1)
            expected = (pred - target).square().mean()
            observed = p.losses(net, [name], jobs, "train", 0, torch.device("cpu"), "qwen-image")[0]
            torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    args = SimpleNamespace(
        model="qwen-image", routing=routing, placement="streamed", resident_blocks=0, lr=1e-4,
        steps=2, output=tmp_path,
    )
    a, sa = p.train(args, net, jobs, "serial", torch.device("cpu"), initial)
    b, sb = p.train(args, net, jobs, "packed", torch.device("cpu"), initial)
    for name in jobs:
        torch.testing.assert_close(sa[name], sb[name], atol=2e-6, rtol=1e-5)
        assert a["after"][name] == pytest.approx(b["reloaded"][name], abs=2e-6)
