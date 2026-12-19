"""Exercise the actual Diffusers denoisers using reduced dimensions and CPU FP32."""

import copy

import pytest

from tests.diffusion.tiny_models import flux_net, qwen_net

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
peft = pytest.importorskip("peft")


def flux2():
    model = flux_net(
        num_layers=2, num_single_layers=2, attention_head_dim=8, timestep_guidance_channels=16,
        mlp_ratio=3.0, axes_dims_rope=(2, 2, 2, 2), guidance_embeds=True,
    )
    inputs = dict(
        hidden_states=torch.randn(1, 4, 8),
        encoder_hidden_states=torch.randn(1, 3, 12),
        timestep=torch.tensor([0.7]),
        guidance=torch.tensor([3.0]),
        img_ids=torch.tensor([[0, h, w, 0] for h in range(2) for w in range(2)]),
        txt_ids=torch.tensor([[0, 0, 0, t] for t in range(3)]),
    )
    stacks = ["transformer_blocks", "single_transformer_blocks"]
    return model, inputs, stacks, ["to_q", "to_qkv_mlp_proj"]


def wan():
    model = diffusers.WanTransformer3DModel(
        in_channels=4, out_channels=4, num_layers=2, num_attention_heads=2, attention_head_dim=8,
        text_dim=12, freq_dim=16, ffn_dim=32, patch_size=(1, 2, 2), rope_max_seq_len=16,
    )
    inputs = dict(
        hidden_states=torch.randn(1, 4, 2, 4, 4),
        encoder_hidden_states=torch.randn(1, 3, 12),
        timestep=torch.tensor([700]),
    )
    return model, inputs, ["blocks"], ["to_q"]


def qwen_image():
    inputs = dict(
        hidden_states=torch.randn(1, 4, 8),
        encoder_hidden_states=torch.randn(1, 3, 12),
        encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.bool),
        img_shapes=[[(1, 2, 2)]],
        txt_seq_lens=[3],
        timestep=torch.tensor([0.7]),
    )
    return qwen_net(2), inputs, ["transformer_blocks"], ["to_q"]


def sana():
    model = diffusers.SanaTransformer2DModel(
        in_channels=4, out_channels=4, num_layers=2, num_attention_heads=2, attention_head_dim=8,
        num_cross_attention_heads=2, cross_attention_head_dim=8, cross_attention_dim=16,
        caption_channels=12, sample_size=4,
    )
    inputs = dict(
        hidden_states=torch.randn(1, 4, 4, 4),
        encoder_hidden_states=torch.randn(1, 3, 12),
        encoder_attention_mask=torch.tensor([[1, 1, 0]]),
        timestep=torch.tensor([700]),
    )
    return model, inputs, ["transformer_blocks"], ["to_q"]


@pytest.mark.parametrize("build", [flux2, wan, qwen_image, sana], ids=lambda build: build.__name__)
def test_denoiser_stream_and_adapter_optimizer_round_trip(build):
    from poros.diffusion.stream import execution

    torch.manual_seed(157)
    base, inputs, stacks, targets = build()
    base.requires_grad_(False)
    base.add_adapter(peft.LoraConfig(r=2, lora_alpha=2, target_modules=targets))
    block_names = [f"{stack}.{i}" for stack in stacks for i in range(len(getattr(base, stack)))]
    target = torch.randn_like(inputs["hidden_states"])

    def train(model, streamed, steps, optimizer_state=None):
        named = {name: p for name, p in model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(named.values(), lr=0.005)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        history = []
        with execution(model, torch.device("cpu"), streamed) as manager:
            if streamed:
                assert [name for name, _ in manager.transformer_layers] == block_names
            for step in steps:
                optimizer.zero_grad(set_to_none=True)
                x = (inputs["hidden_states"] + 0.1 * step).detach().requires_grad_()
                condition = inputs["encoder_hidden_states"].detach().requires_grad_()
                result = model(
                    **{**inputs, "hidden_states": x, "encoder_hidden_states": condition}
                ).sample
                (result - target).square().mean().backward()
                grads = {name: p.grad.clone() for name, p in named.items()}
                for block in block_names:
                    assert any(
                        g.count_nonzero()
                        for name, g in grads.items()
                        if name.startswith(block + ".")
                    )
                history.append((result.detach(), x.grad, condition.grad, grads))
                optimizer.step()
                if streamed:
                    for block in manager.blocks:
                        assert all(
                            p.numel() == 0 for p in manager.get_block_parameters(block.block_id)
                        )
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                assert torch.equal(parameter, base.get_parameter(name))
        return history, optimizer.state_dict()

    resident = copy.deepcopy(base)
    reference, reference_optimizer = train(resident, False, range(2))
    staged = copy.deepcopy(base)
    first, checkpoint = train(staged, True, [0])
    # The canonical adapter keys survive context teardown and reload on a fresh base.
    resumed = copy.deepcopy(base)
    saved = peft.get_peft_model_state_dict(staged)
    assert saved and all(".stage." not in key for key in saved)
    peft.set_peft_model_state_dict(resumed, saved)
    second, final_optimizer = train(resumed, True, [1], checkpoint)
    torch.testing.assert_close(first + second, reference, atol=0, rtol=0)
    torch.testing.assert_close(resumed.state_dict(), resident.state_dict(), atol=0, rtol=0)
    torch.testing.assert_close(final_optimizer, reference_optimizer, atol=0, rtol=0)
