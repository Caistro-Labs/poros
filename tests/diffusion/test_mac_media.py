"""Media training on a Mac: the default device runs on its GPU (mps), a trainer written for CUDA
is refused by name, and a pipeline too large for its memory is refused before it loads."""

import json
import struct
import sys
from pathlib import Path

import pytest

from poros.core.errors import PorosConfigError
from poros.diffusion import accel

torch = pytest.importorskip("torch")
MAC = sys.platform == "darwin" and torch.backends.mps.is_available()
WATERMARKS = ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO")


def _present():
    return True


@pytest.fixture
def mac(monkeypatch):
    """A Mac with no CUDA, as torch and sys see it."""
    from poros import metal

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", _present)
    monkeypatch.setattr(metal, "watermarks", lambda: ("1.05", "0.95"))
    for name in WATERMARKS:
        monkeypatch.delenv(name, raising=False)


def test_the_default_device_runs_on_a_macs_gpu(mac):
    import os

    assert accel.device("cuda").type == "mps"
    assert [os.environ[n] for n in WATERMARKS] == ["1.05", "0.95"]
    assert accel.device("mps").type == "mps" and accel.device("cpu").type == "cpu"


def test_a_watermark_the_user_set_is_kept(mac, monkeypatch):
    import os

    monkeypatch.setenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    accel.device("cuda")
    assert os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] == "0.0"
    assert "PYTORCH_MPS_LOW_WATERMARK_RATIO" not in os.environ


def test_off_a_mac_cuda_is_still_required(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(PorosConfigError, match="CUDA is unavailable"):
        accel.device("cuda")
    with pytest.raises(PorosConfigError, match="no MPS device"):
        accel.device("mps")
    accel.mac_only("cuda", "LTX-2")  # refused by its own CUDA check, not as a Mac


def test_cuda_trainers_are_refused_by_name_on_a_mac(mac):
    with pytest.raises(PorosConfigError, match="LTX-2 does not train on a Mac's GPU.*cpu"):
        accel.mac_only("cuda", "LTX-2")
    accel.mac_only("cpu", "LTX-2")
    accel.mac_only(None, "VoxCPM2")


@pytest.mark.parametrize("family", ["flux", "wan"])
def test_flux_and_wan_refuse_a_macs_gpu_before_reading_data(mac, tmp_path, family):
    from poros import media

    (tmp_path / "rows.jsonl").write_text("")
    with pytest.raises(PorosConfigError, match="does not train on a Mac's GPU"):
        media.train(family, data=tmp_path / "rows.jsonl", output=tmp_path / "run")


def _pipeline(root, denoiser_params, encoder_params):
    def weights(folder, name, params):
        folder.mkdir(parents=True, exist_ok=True)
        header = json.dumps({"w": {"dtype": "F32", "shape": [params], "data_offsets": [0, 0]},
                             "__metadata__": {}}).encode()
        (folder / name).write_bytes(struct.pack("<Q", len(header)) + header)

    root.mkdir()
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionXLPipeline", "unet": ["diffusers", "UNet2DConditionModel"],
        "text_encoder": ["transformers", "CLIPTextModel"], "scheduler": ["diffusers", "X"],
        "feature_extractor": [None, None]}))
    weights(root / "unet", "diffusion_pytorch_model.safetensors", denoiser_params)
    weights(root / "unet", "diffusion_pytorch_model.fp16.safetensors", 10**12)  # a variant
    weights(root / "text_encoder", "model.safetensors", encoder_params)
    return root


def test_a_pipeline_too_large_for_the_mac_is_refused(tmp_path, monkeypatch):
    from poros.metal import machine

    monkeypatch.setattr(machine, "gpu_working_set", lambda: 12_000_000_000)
    small = _pipeline(tmp_path / "small", 2_500_000_000, 800_000_000)
    accel.check_size(small, "SDXL", 2, "unet")  # 5 GB of bf16 under 9 GB
    big = _pipeline(tmp_path / "big", 12_000_000_000, 800_000_000)
    with pytest.raises(PorosConfigError, match=r"FLUX.1 is too large for this Mac: its denoiser "
                                               r"needs 24.0 GB.*12.0 GB"):
        accel.check_size(big, "FLUX.1", 2, "unet")
    encoders = _pipeline(tmp_path / "t5", 600_000_000, 4_800_000_000)
    with pytest.raises(PorosConfigError, match="text encoders and VAE need 9.6 GB"):
        accel.check_size(encoders, "PixArt-Sigma", 2, "unet")
    monkeypatch.setattr(machine, "gpu_working_set", lambda: None)  # off a Mac: no check
    accel.check_size(big, "FLUX.1", 2, "unet")


def test_the_memory_plan_on_a_macs_gpu_is_its_one_memory(tmp_path, monkeypatch):
    """The plan's budget is the share of the Mac's one memory its GPU may hold; no CUDA cap, and
    no SSD store, which pins host memory for an NVIDIA GPU."""
    from poros import media
    from poros.diffusion import families, plan
    from poros.metal import machine

    monkeypatch.setattr(machine, "gpu_working_set", lambda: 12 * plan.GIB)
    mps = torch.device("mps")
    assert plan.budget(mps) == (12 * plan.GIB, 12 * plan.GIB)
    assert plan.budget(mps, 4) == (4 * plan.GIB, 12 * plan.GIB)
    plan.cap(mps, 4)  # nothing: the CUDA allocator's cap is CUDA's
    assert plan.budget(torch.device("cpu")) == (None, None)
    (tmp_path / "rows.jsonl").write_text("")
    monkeypatch.setattr(families, "_device", lambda name: mps)
    with pytest.raises(PorosConfigError, match="ssd streams blocks to an NVIDIA GPU"):
        media.train("sdxl", data=tmp_path / "rows.jsonl", output=tmp_path / "run",
                    execution="ssd")


@pytest.mark.skipif(not MAC, reason="needs an Apple silicon Mac")
def test_a_tiny_sdxl_trains_and_renders_on_the_macs_gpu(tmp_path):
    pytest.importorskip("diffusers")
    from poros import media
    from tests.diffusion.test_families import TINY, _dataset, _tiny

    root = _tiny(TINY["sdxl"])
    data, held = _dataset(tmp_path, False)
    metrics = media.train("sdxl", data=data, output=tmp_path / "run", local_model=root,
                          validation_data=held, size=32, steps=2, rank=4, learning_rate=1e-2)
    receipt = json.loads((tmp_path / "run" / "receipt.json").read_text())
    assert receipt["placement"] == "resident" and metrics["mac_peak_footprint_bytes"] > 0
    assert metrics["held_out_loss_before"] != metrics["held_out_loss_after"]
    for base in (False, True):
        media.sample(tmp_path / "run", prompt="a red cube", output=tmp_path / f"{base}.png",
                     steps=2, base=base)
    assert Path(tmp_path / "False.png").read_bytes() != Path(tmp_path / "True.png").read_bytes()


MPS_OOM = ("MPS backend out of memory (MPS allocated: 12.24 GiB, other allocations: 32.12 MiB, "
           "max allowed: 12.43 GiB). Tried to allocate 832.00 MiB on shared pool. Use "
           "PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 to disable upper limit for memory allocations "
           "(may cause system failure).")


def test_a_macs_out_of_memory_is_torchs_with_a_fix_a_person_can_take():
    with pytest.raises(torch.OutOfMemoryError) as caught, accel.mac_oom("Set batch_size to 4."):
        raise RuntimeError(MPS_OOM)
    assert str(caught.value) == ("This Mac's GPU ran out of memory: MPS backend out of memory (MPS "
                                 "allocated: 12.24 GiB, other allocations: 32.12 MiB, max allowed: "
                                 "12.43 GiB). Set batch_size to 4.")
    with pytest.raises(RuntimeError, match="^shape mismatch$"), accel.mac_oom():
        raise RuntimeError("shape mismatch")


def test_a_macs_out_of_memory_falls_back_to_gradient_checkpointing():
    from poros.diffusion.stream import train_placed

    class Net(torch.nn.Module):
        checkpointed = False

        def enable_gradient_checkpointing(self):
            self.checkpointed = True

        def disable_gradient_checkpointing(self):
            self.checkpointed = False

    tried = []

    def body(manager, updated):
        tried.append(net.checkpointed)
        if not net.checkpointed:
            raise RuntimeError(MPS_OOM)
        return "trained"

    net = Net()
    placed = train_placed(net, torch.device("cpu"), "auto", accel.mac_oom_body(body))
    assert placed == ("checkpointed", "trained") and tried == [False, True]


def test_a_mac_recomputes_a_latent_too_large_to_hold_resident():
    """SDXL's native 1024 (128x128 latents) swapped a 16 GB M4 resident instead of running out
    of memory: it trains with every block recomputed. 512 stays resident, as does 1024 on a Mac
    four times larger, or with execution resident."""
    from poros.diffusion.families import _mac_recompute

    m4 = 12_713_115_648
    assert "128x128 latent" in _mac_recompute(torch.Size([1, 4, 128, 128]), m4, "auto")
    assert _mac_recompute(torch.Size([1, 4, 64, 64]), m4, "auto") is None
    assert _mac_recompute(torch.Size([1, 4, 128, 128]), 4 * m4, "auto") is None
    assert _mac_recompute(torch.Size([1, 4, 128, 128]), m4, "resident") is None
    # FLUX.1's 1024 latent packed into 4096 tokens is not a 4096x64 grid (PR 9 review)
    assert _mac_recompute(torch.Size([1, 4096, 64]), 10 * m4, "auto") is None


def test_voxcpm2_refuses_a_macs_gpu_before_its_worker_starts(mac, tmp_path):
    from poros.diffusion import direct_vox

    with pytest.raises(PorosConfigError, match="VoxCPM2 does not train on a Mac's GPU"):
        direct_vox._worker({"device": "cuda", "phase": "train"}, tmp_path, None)
    assert not list(tmp_path.iterdir())


def test_the_receipt_records_the_device_that_ran(tmp_path, monkeypatch):
    """On a Mac the default device, cuda, runs on mps. Here cuda runs on the CPU instead, and
    each media trainer's receipt names the CPU."""
    pytest.importorskip("diffusers")
    from poros import media
    from poros.diffusion import run
    from tests.diffusion.test_asr import TINY as ASR
    from tests.diffusion.test_asr import _cached, _tone
    from tests.diffusion.test_families import TINY, _dataset, _tiny
    from tests.diffusion.test_music import _music_recipe

    monkeypatch.setattr(accel, "device", lambda name, *_: torch.device("cpu"))
    for name in ("sdxl", "whisper", "music"):
        (tmp_path / name).mkdir()
    data, _ = _dataset(tmp_path / "sdxl", False)
    media.train("sdxl", data=data, output=tmp_path / "sdxl/run", local_model=_tiny(TINY["sdxl"]),
                size=32, steps=1, rank=4)
    _tone(tmp_path / "whisper/a.wav", 0.5)
    (tmp_path / "whisper/rows.jsonl").write_text(json.dumps({"audio": "a.wav", "text": "a"}))
    media.train("whisper", data=tmp_path / "whisper/rows.jsonl", output=tmp_path / "whisper/run",
                local_model=_cached(ASR["whisper"]), steps=1, batch_size=1)
    recipe = _music_recipe(tmp_path / "music", monkeypatch, [])
    run.train(recipe.model_copy(update={"device": "cuda"}))
    for out in (tmp_path / "sdxl/run", tmp_path / "whisper/run", recipe.output):
        assert json.loads((out / "receipt.json").read_text())["device"] == "cpu"
