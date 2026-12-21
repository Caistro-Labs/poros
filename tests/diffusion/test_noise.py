"""Multiple examples, distinct timesteps and a partial last tile for each DDPM target."""

import pytest


@pytest.mark.parametrize("prediction", ["epsilon", "v_prediction"])
def test_fused_training_pair(prediction, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("diffusers")

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    # Triton chooses its runner at module import; use a fresh interpreter for this test.
    import os
    import subprocess
    import sys

    script = """
import sys, torch
from diffusers import DDPMScheduler
from poros.diffusion.noise import training_pair
g = torch.Generator().manual_seed(5)
x = torch.randn(3, 4, 7, 9, generator=g)
e = torch.randn(x.shape, generator=g)
s = DDPMScheduler(prediction_type=sys.argv[1])
t = torch.tensor([0, 498, 999])
ref = training_pair(s, x, e, t, False)
for a, b in zip(ref, training_pair(s, x, e, t, True), strict=True):
    torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
"""
    subprocess.run([sys.executable, "-c", script, prediction], check=True, env=os.environ.copy())


@pytest.mark.gpu
@pytest.mark.parametrize("prediction", ["epsilon", "v_prediction"])
def test_cuda_noising_against_native_scheduler(prediction):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from diffusers import DDPMScheduler

    from poros.diffusion.noise import training_pair

    scheduler = DDPMScheduler(prediction_type=prediction)
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.cuda()
    x = torch.randn(3, 4, 7, 9, device="cuda")
    noise = torch.randn_like(x)
    t = torch.tensor([0, 498, 999], device="cuda")
    ref = training_pair(scheduler, x, noise, t, False)
    for a, b in zip(ref, training_pair(scheduler, x, noise, t, True), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
