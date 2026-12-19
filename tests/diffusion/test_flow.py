import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("x_transformers")
pytest.importorskip("rjieba")
pytest.importorskip("pypinyin")
pytest.importorskip("torchaudio")
pytest.importorskip("torchdiffeq")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_native_flow_loss_and_adapter_gradients(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from poros.diffusion.f5.cfm import CFM
    from poros.diffusion.f5.dit import DiT
    from poros.diffusion.flow import loss

    torch.manual_seed(25)
    model = CFM(
        transformer=DiT(
            dim=64, depth=2, heads=2, dim_head=32, ff_mult=2, text_dim=32, text_num_embeds=8,
            mel_dim=100,
        ),
        vocab_char_map={" ": 0, "a": 1, "b": 2},
    ).to(device)
    mel = torch.randn(1, 24, 100, device=device)

    def run(native):
        random.seed(7)
        torch.manual_seed(7)
        model.zero_grad(set_to_none=True)
        out = model(mel, ["aba"])[0] if native else loss(model, mel, ["aba"], device == "cuda")
        out.backward()
        return out.detach(), model.transformer.proj_out.weight.grad.detach().clone()

    a, b = run(True), run(False)
    for reference, actual in zip(a, b, strict=True):
        torch.testing.assert_close(reference, actual, rtol=1.0e-5, atol=1.0e-6)
