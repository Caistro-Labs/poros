"""A batch of the caller's own embeddings, no input_ids and no positions, trains at positions 0 on,
as its input_ids would: a layer given no rotary may take it for one that has none (Muse Glimmer's
fused layers do), and says nothing."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")


@pytest.mark.usefixtures("cpu_only")
def test_embeddings_alone_get_the_positions_and_gradients_of_their_ids(tmp_path):
    from peft import LoraConfig, get_peft_model

    from tests.test_train_loop_cpu import _make_trainer

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    cfg._attn_implementation = "eager"
    model = get_peft_model(transformers.Qwen2ForCausalLM(cfg), LoraConfig(
        r=2, target_modules=["q_proj", "v_proj"], init_lora_weights=False))
    tr = _make_trainer(torch, model, str(tmp_path))
    ids = torch.randint(1, 64, (2, 9))
    embeds = model.get_input_embeddings()(ids).detach()

    def run(**batch):
        model.zero_grad(set_to_none=True)
        positions = tr._build_inputs(batch)[2]
        logits, labels = tr._forward_train_logits({**batch, "labels": ids})
        torch.nn.functional.cross_entropy(
            logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten()).backward()
        return positions, [p.grad.clone() for p in model.parameters() if p.grad is not None]

    want, got = run(input_ids=ids), run(inputs_embeds=embeds)
    assert torch.equal(got[0], torch.arange(9).expand(2, 9)) and torch.equal(got[0], want[0])
    assert len(want[1]) == 8 and all(torch.equal(a, b) for a, b in zip(got[1], want[1]))
