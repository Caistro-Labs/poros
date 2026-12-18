"""Validate Qwen trial code on local, reduced-width official Diffusers modules."""

import copy
import json

import pytest

from tests.diffusion.tiny_models import qwen_net, qwen_vae, script

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("accelerate")


def qualification(monkeypatch):
    return script(monkeypatch, "media_qwen_qualification")


def trial_storage(net):
    """The trial's storage: an FP16 base with BF16 blocks under a trainable FP32 LoRA."""
    from peft import LoraConfig

    net.transformer_blocks.bfloat16()
    net.requires_grad_(False)
    net.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "add_q_proj"]))
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net


def trial_row():
    return {
        "clean": torch.randn(1, 2, 4, 4),
        "text": torch.randn(1, 3, 12).half(),
        "mask": torch.ones(1, 3, dtype=torch.long),
    }


@pytest.mark.parametrize("partial", [False, True])
def test_qwen_velocity_or_block_and_original_storage_roundtrip(monkeypatch, partial):
    from poros.diffusion.stream import execution

    qwen = qualification(monkeypatch)
    torch.manual_seed(721)
    model = qwen_net(2).half()
    if partial:
        model.transformer_blocks = model.transformer_blocks[:1]
        qwen.expose_block_output(model)
    trial_storage(model)
    row = trial_row()

    def arm(streamed):
        net = copy.deepcopy(model)
        if not streamed:
            for block in net.transformer_blocks:
                for p in block.parameters():
                    if not p.requires_grad:
                        p.data = p.data.half()
        trainable = [p for p in net.parameters() if p.requires_grad]
        original = {
            name: p.detach().clone() for name, p in net.named_parameters() if not p.requires_grad
        }
        opt = torch.optim.AdamW(trainable, lr=1e-4)
        with execution(net, torch.device("cpu"), streamed, stage_dtype=torch.float16):
            prediction, target = qwen.predict(net, row, 7282)
            if partial:
                with torch.no_grad():
                    first_block = []
                    handle = net.transformer_blocks[0].register_forward_hook(
                        lambda _module, _args, outputs: first_block.append(outputs[1].float())
                    )
                    qwen.predict(net, row, 7282)
                    handle.remove()
                    torch.testing.assert_close(prediction, first_block[0], atol=0, rtol=0)
                    target = qwen.predict(net, row, 7282, clean=True)[0]
            (prediction - target).square().mean().backward()
            gradients = [p.grad.clone() for p in trainable if p.grad is not None]
            opt.step()
        for name, p in net.named_parameters():
            if not p.requires_grad:
                torch.testing.assert_close(p, original[name], rtol=0, atol=0)
        return prediction, target, gradients, qwen.adapter_state(net)

    expected, observed = arm(False), arm(True)
    torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    assert any(g.count_nonzero() for g in observed[2])


def test_rejects_feature_checksum_before_loading_tensors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    qwen = qualification(monkeypatch)
    cache = tmp_path / "features"
    cache.mkdir()
    path = cache / "row.safetensors"
    path.write_bytes(b"incomplete")
    rows = {"train": [{"feature": path.name, "feature_sha256": "bad"}]}
    index = {"model": qwen.MODEL, "revision": qwen.REVISION, "rows": rows}
    (cache / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="Feature checksum failed"):
        qwen.load_data(SimpleNamespace(output=tmp_path))


def test_block_receipt_records_finite_update_reload_and_gradient_hash(tmp_path, monkeypatch):
    from types import SimpleNamespace

    qwen = qualification(monkeypatch)
    net = qwen_net().half()
    qwen.expose_block_output(net)
    trial_storage(net)
    data = {"train": [trial_row()], "val": [trial_row()]}
    monkeypatch.setattr(qwen, "load_data", lambda args: (data, {"size": 32}, "unit-test"))
    monkeypatch.setattr(qwen, "denoiser", lambda args, partial: copy.deepcopy(net))
    args = SimpleNamespace(
        seed=12, rank=2, lr=0.0001, loss_scale=32, steps=1, output=tmp_path, device="cpu"
    )
    native, a = qwen.run(args, True, False)
    streamed, b = qwen.run(args, True, True)
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    gradient = "unclipped_gradient_sha256"
    assert streamed["steps"][0][gradient] == native["steps"][0][gradient]
    assert native["held_out_adapter_mse"] == streamed["held_out_reload_mse"]
    assert streamed["max_adapter_update"] > 0 and streamed["peak_allocated_bytes"] is None
    assert streamed["reload_api"] == "QwenImagePipeline.load_lora_weights"
    assert (
        tmp_path / "block-streamed/diffusers_adapter/pytorch_lora_weights.safetensors"
    ).is_file()


@pytest.mark.parametrize("cfg", [1.0, 3.0])
def test_qwen_paired_samples_match_two_native_renders(monkeypatch, cfg):
    from peft import LoraConfig

    qwen = qualification(monkeypatch)
    torch.manual_seed(12)
    net = qwen_net().requires_grad_(False).eval()
    net.add_adapter(LoraConfig(r=2, lora_alpha=4, target_modules=["to_v", "add_v_proj"]))
    for name, param in net.named_parameters():
        if "lora_B." in name:
            torch.nn.init.normal_(param, std=0.4)
    vae = qwen_vae()
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    row = {"text": torch.randn(1, 4, 12), "mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)}
    neg = {"text": torch.randn(1, 2, 12), "mask": torch.ones(1, 2, dtype=torch.bool)}
    neg = neg if cfg > 1 else None
    inputs = (net, vae, scheduler, row, torch.device("cpu"), 32, 2, 34)
    serial, together = {}, {}
    latents = []

    def observe_latent(module, args, kwargs):
        latents.append(kwargs["hidden_states"].detach().clone())

    with net.register_forward_pre_hook(observe_latent, with_kwargs=True):
        baseline = qwen.render_pair(*inputs, negative=neg, cfg=cfg, stats=serial)
    first_pass_latents = latents.copy()
    latents.clear()
    net.disable_adapters()
    flags = {name: p.requires_grad for name, p in net.named_parameters()}
    with net.register_forward_pre_hook(observe_latent, with_kwargs=True):
        observed = qwen.render_pair(
            *inputs, negative=neg, cfg=cfg, paired_batch=True, resident_blocks=1, stats=together
        )
    assert flags == {name: p.requires_grad for name, p in net.named_parameters()}
    from peft.tuners.lora import LoraLayer

    assert all(layer.disable_adapters for layer in net.modules() if isinstance(layer, LoraLayer))
    calls = 2 if cfg == 1 else 4
    torch.testing.assert_close(first_pass_latents[0], first_pass_latents[calls], atol=0, rtol=0)
    torch.testing.assert_close(
        latents[0], first_pass_latents[0].expand_as(latents[0]), atol=0, rtol=0
    )
    assert serial["denoiser_calls_by_batch_size"] == {1: 2 * calls}
    assert together["denoiser_calls_by_batch_size"] == {2: calls}
    assert together["pipeline_calls"] == 1 and serial["pipeline_calls"] == 2
    assert together["resident_blocks"] == 1 and together["true_cfg_active"] == (cfg > 1)
    assert together["seconds_including_staging_and_decode"] > 0
    for name in ["base", "adapted"]:
        a = torch.tensor(list(observed[name].tobytes()), dtype=torch.int16)
        b = torch.tensor(list(baseline[name].tobytes()), dtype=torch.int16)
        assert (a - b).abs().max().item() <= 1
    assert baseline["base"].tobytes() != baseline["adapted"].tobytes()
    assert observed["base"].tobytes() != observed["adapted"].tobytes()


def test_frozen_base_sentinel_requires_explicit_inference_routing():
    from poros.diffusion.parallel import route_adapters

    with pytest.raises(ValueError, match="gradient-disabled"):
        with route_adapters(torch.nn.Linear(1, 1), ["__base__", "default"], allow_base=True):
            pass
