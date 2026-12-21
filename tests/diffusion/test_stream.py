"""Keep skip gradients, adapter updates and frozen weights intact across a window release."""

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("peft")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("media", ["image", "audio"])
def test_native_unet_parity(device, media):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig

    from poros.diffusion.stream import execution

    torch.manual_seed(33)
    audio = media == "audio"
    unet = UNet2DConditionModel(
        sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8, 16), norm_num_groups=4, attention_head_dim=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=16 if audio else 12, dropout=0.1,
        class_embed_type="simple_projection" if audio else None,
        projection_class_embeddings_input_dim=12 if audio else None,
    )
    unet.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["to_q", "to_v"]))
    original = copy.deepcopy(unet.state_dict())
    x = torch.randn(1, 4, 8, 8, device=device)
    t = torch.tensor([50], device=device)
    cond = torch.randn(1, 12, device=device) if audio else torch.randn(1, 3, 12, device=device)
    kwargs = {"encoder_hidden_states": None, "class_labels": cond} if audio else {
        "encoder_hidden_states": cond}

    def update(streamed):
        model = copy.deepcopy(unet)
        with execution(model, torch.device(device), streamed) as manager:
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.SGD(params, lr=0.01)
            torch.manual_seed(17)
            result = model(x, t, **kwargs).sample
            result.square().mean().backward()
            grads = [p.grad.clone() for p in params]
            assert any(g.count_nonzero() for g in grads)
            opt.step()
            if streamed:
                assert all(p.numel() == 0 for b in manager.blocks
                           for p in manager.get_block_parameters(b.block_id))
        weights = {k: v.cpu() for k, v in model.state_dict().items()}
        assert all(torch.equal(v, original[k]) for k, v in weights.items() if "lora_" not in k)
        return [result, *grads, *(v for k, v in weights.items() if "lora_" in k)]

    reference, streamed = update(False), update(True)
    for a, b in zip(reference, streamed, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5 if device == "cuda" else 0,
                                   atol=1e-6 if device == "cuda" else 0)


def test_a_retried_placement_starts_with_no_gradients():
    """An out-of-memory error after backward (before the first optimizer step) leaves gradients;
    the next placement's first update must not add to them (PR 9 review)."""
    import torch

    from poros.diffusion.stream import train_placed

    net, seen = torch.nn.Linear(2, 2), []

    def body(manager, updated):
        seen.append([p.grad is None for p in net.parameters()])
        net(torch.ones(1, 2)).sum().backward()
        if len(seen) == 1:
            raise torch.OutOfMemoryError("during the first update")
        return "trained"

    order = [("resident", False, {}), ("checkpointed", False, {})]
    train_placed(net, torch.device("cpu"), "resident", body, order=order)
    assert seen == [[True, True], [True, True]]
