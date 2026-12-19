"""Verify the qualification script's native objective, file-backed weights and artifact reload."""

from types import SimpleNamespace

import pytest

from tests.diffusion.tiny_models import flux_net, load_script, script

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers", minversion="0.38.0")
peft = pytest.importorskip("peft")
LoraConfig = peft.LoraConfig
set_peft_model_state_dict = peft.set_peft_model_state_dict
safetensors = pytest.importorskip("safetensors.torch")
load_file, save_file = safetensors.load_file, safetensors.save_file
runner = load_script("media_visual_qualification")


@pytest.mark.parametrize("family,condition", [("flux", False), ("wan", False), ("wan", True)])
def test_native_checkpoint_roundtrip(tmp_path, monkeypatch, family, condition):
    torch.manual_seed(12)
    if family == "flux":
        net = flux_net()
        clean = torch.randn(1, 8, 4, 4)
    else:
        net = diffusers.WanTransformer3DModel(
            in_channels=8, out_channels=8, num_layers=1, num_attention_heads=2,
            attention_head_dim=16, text_dim=12, freq_dim=8, ffn_dim=64, rope_max_seq_len=16,
        )
        clean = torch.randn(1, 8, 3, 4, 4)
    native = tmp_path / "native"
    net.to(torch.bfloat16).save_pretrained(native / "transformer")
    monkeypatch.setattr(runner, "get_files", lambda *_: native)
    args = SimpleNamespace(model=family, output=tmp_path, rank=2)
    seed = 84
    feature = {"clean": clean, "text": torch.randn(1, 5, 12)}
    if condition:
        feature["first_frame"] = clean[:, :, :1].clone()
    if family == "flux":
        feature = {name: value.half() for name, value in feature.items()}
    results = []
    for streamed, keep_count in ((False, 0), (True, 0), (True, 1)):
        torch.manual_seed(seed)
        migrated = runner.denoiser(args)
        if family == "wan":
            assert migrated.blocks[0].scale_shift_table.dtype == torch.float32
            assert migrated.blocks[0].attn1.to_q.base_layer.weight.dtype == torch.bfloat16
            # CPU Wan uses FP32 matmuls. Preserve the native source dtype of staged matrices.
            migrated._poros_transfer_dtype = torch.float32
            for name, p in migrated.named_parameters():
                if not name.startswith("blocks."):
                    p.data = p.data.float()
        if not streamed:
            migrated.enable_gradient_checkpointing()
        trainable = [p for p in migrated.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=3e-4)
        initial = runner.adapter_state(migrated)
        with runner.visual_execution(
            migrated, torch.device("cpu"), streamed, keep_count
        ) as manager:
            loss = runner.objective(migrated, family, feature, 5, condition, "cpu")
            if streamed:
                assert len(manager.resident_block_ids) == keep_count
            loss.backward()
            opt.step()
        if family == "flux":
            assert not list((args.output / "base-weights").rglob("*.f16"))
            frozen = next(
                p for p in migrated.transformer_blocks[0].parameters() if not p.requires_grad
            )
            assert frozen.dtype == (torch.bfloat16 if streamed else torch.float16)
        trained = runner.adapter_state(migrated)
        assert any(not torch.equal(v, initial[k]) for k, v in trained.items())
        results.append((loss.item(), trained))
        config_dir = tmp_path / f"export-{streamed}-{keep_count}"
        migrated.peft_config["default"].save_pretrained(config_dir)
        save_file(trained, str(config_dir / "adapter_model.safetensors"))
        migrated.delete_adapters("default")
        migrated.add_adapter(LoraConfig.from_pretrained(config_dir))
        for parameter in migrated.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        set_peft_model_state_dict(
            migrated, load_file(str(config_dir / "adapter_model.safetensors"))
        )
        assert all(torch.equal(v, runner.adapter_state(migrated)[k]) for k, v in trained.items())
    for loss, adapter in results[1:]:
        assert results[0][0] == pytest.approx(loss, abs=1e-6)
        for k, v in results[0][1].items():
            torch.testing.assert_close(v, adapter[k], rtol=1e-5, atol=1e-7)


def test_strict_math_restores_process_state(monkeypatch):
    import os

    training_math = script(monkeypatch, "media_visual_qualification").training_math

    old_cache = torch.is_autocast_cache_enabled()
    old_deterministic = torch.get_deterministic_debug_mode()
    original_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    with pytest.raises(RuntimeError, match="stop"):
        with training_math(True):
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_autocast_cache_enabled()
            with torch.autocast("cpu", torch.bfloat16):
                assert not torch.is_autocast_cache_enabled()
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            assert not torch.backends.cuda.flash_sdp_enabled()
            assert not torch.backends.cuda.mem_efficient_sdp_enabled()
            raise RuntimeError("stop")
    assert torch.is_autocast_cache_enabled() == old_cache
    assert torch.get_deterministic_debug_mode() == old_deterministic
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == original_workspace


def test_phone_photos_are_upright_before_cropping(tmp_path):
    from PIL import Image

    image = Image.new("RGB", (40, 20), (255, 0, 0))
    image.paste((0, 0, 255), (20, 0, 40, 20))  # stored: red left, blue right
    exif = Image.Exif()
    exif[0x0112] = 6  # shown rotated 90 degrees clockwise: red on top
    image.save(tmp_path / "phone.jpg", exif=exif, quality=95)
    args = SimpleNamespace(model="flux", width=20, height=40)
    upright = runner.pixels({"path": str(tmp_path / "phone.jpg")}, args)[0]
    assert upright[0, 2, 10] > 0.8 and upright[2, 2, 10] < -0.8  # red at the top
    assert upright[2, -3, 10] > 0.8 and upright[0, -3, 10] < -0.8  # blue at the bottom
