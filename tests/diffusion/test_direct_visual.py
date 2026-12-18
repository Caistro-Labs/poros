"""Train and sample reduced, native FLUX/Wan snapshots with real codecs and JSONL media."""

import json
import shutil

import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")
pytest.importorskip("peft")
if not hasattr(diffusers, "Flux2KleinPipeline"):
    pytest.skip("FLUX.2 Klein requires the visual runtime", allow_module_level=True)


def _tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen2TokenizerFast

    chars = dict.fromkeys(["<|endoftext|>", *"abcdefghijklmnopqrstuvwxyz "])
    raw = Tokenizer(
        models.BPE({word: i for i, word in enumerate(chars)}, [], unk_token="<|endoftext|>")
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = Qwen2TokenizerFast(tokenizer_object=raw)
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    return tokenizer


def _checkpoint(family, path):
    from transformers import Qwen3Config, Qwen3ForCausalLM, UMT5Config, UMT5EncoderModel

    tokenizer = _tokenizer()
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=family == "flux")
    if family == "flux":
        vae = diffusers.AutoencoderKLFlux2(
            block_out_channels=(8, 8), down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=2, norm_num_groups=2,
            layers_per_block=1, mid_block_add_attention=False,
        )
        encoder = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
                num_hidden_layers=27, num_attention_heads=2, num_key_value_heads=2, head_dim=4,
            )
        )
        net = diffusers.Flux2Transformer2DModel(
            in_channels=8, out_channels=8, num_layers=1, num_single_layers=1,
            num_attention_heads=2, attention_head_dim=8, joint_attention_dim=24,
            timestep_guidance_channels=8, axes_dims_rope=(2, 2, 2, 2), guidance_embeds=False,
        )
        pipe = diffusers.Flux2KleinPipeline(
            scheduler=scheduler, vae=vae, text_encoder=encoder, tokenizer=tokenizer, transformer=net
        )
    else:
        vae = diffusers.AutoencoderKLWan(
            base_dim=4, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1, latents_mean=[0] * 4,
            latents_std=[1] * 4,
        )
        encoder = UMT5EncoderModel(
            UMT5Config(
                vocab_size=len(tokenizer), d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2
            )
        )
        net = diffusers.WanTransformer3DModel(
            in_channels=4, out_channels=4, num_layers=1, num_attention_heads=2,
            attention_head_dim=8, text_dim=8, freq_dim=8, ffn_dim=32, rope_max_seq_len=32,
        )
        pipe = diffusers.WanPipeline(
            scheduler=scheduler, vae=vae, text_encoder=encoder, tokenizer=tokenizer,
            transformer=net, expand_timesteps=True,
        )
    pipe.save_pretrained(path)


def _training_asset(tmp_path, family, frame):
    """An image, or for Wan a 5-frame 12 fps clip of it with the first frame as the condition.
    Returns the asset, its train options and its sample condition."""
    first = tmp_path / "first.png"
    frame.save(first)
    if family == "flux":
        return first, {}, {}
    import numpy as np

    iio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    if not shutil.which("ffmpeg"):
        pytest.skip("Writing MP4 requires FFmpeg")
    clip = tmp_path / "clip.mp4"
    iio.mimwrite(clip, [np.roll(np.asarray(frame), i, axis=1) for i in range(5)], fps=12)
    return clip, {"video_frames": 5, "video_fps": 12}, {"first_frame": first}


def _pixels(path, family):
    """Decoded RGB bytes of a rendered image, or of every frame of a rendered clip."""
    if family == "flux":
        from PIL import Image

        with Image.open(path) as image:
            assert image.size == (32, 32)
            return image.convert("RGB").tobytes()
    frames = pytest.importorskip("imageio.v2").mimread(path)
    assert len(frames) == 5 and frames[0].shape == (32, 32, 3)
    return b"".join(frame.tobytes() for frame in frames)


@pytest.mark.parametrize("family,kind,suffix", [("flux", "image", "png"), ("wan", "video", "mp4")])
def test_native_direct_training_and_relocated_adapter_sampling(tmp_path, family, kind, suffix):
    from PIL import Image, ImageDraw
    from safetensors.torch import load_file

    from poros import media
    from poros.core.errors import PorosConfigError
    from poros.diffusion import direct_visual

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(256)
        snapshot = tmp_path / "checkpoint"
        _checkpoint(family, snapshot)
        frame = Image.new("RGB", (32, 32), (200, 70, 35))
        ImageDraw.Draw(frame).rectangle((3, 5, 13, 16), fill=(80, 90, 220))
        asset, extra, condition = _training_asset(tmp_path, family, frame)
        data = tmp_path / "train.jsonl"
        data.write_text(json.dumps({kind: asset.name, "caption": "red bottle"}) + "\n")
        run = tmp_path / "run"
        settings = dict(
            local_model=snapshot, height=32, width=32, text_tokens=8, steps=2, rank=2,
            learning_rate=0.01, device="cpu", feature_cache=tmp_path / "features", **extra,
        )
        metrics = media.train(family, data=data, output=run, execution="streamed", **settings)
        resident = tmp_path / "resident"
        reused = media.train(family, data=data, output=resident, **settings)  # auto: resident
        assert json.loads((resident / "receipt.json").read_text())["placement"] == "resident"
        assert (metrics["feature_cache_hit"], reused["feature_cache_hit"]) == (0, 1)
        assert (metrics["vae_encodes"], metrics["text_encodes"]) == (1, 1)
        assert (reused["vae_encodes"], reused["text_encodes"]) == (0, 0)
        assert metrics["loss"] == pytest.approx(reused["loss"], abs=1e-5)
        data.write_text(json.dumps({kind: asset.name, "caption": "blue bottle"}) + "\n")
        edited = media.train(family, data=data, output=tmp_path / "edited", **settings)
        clean = media.train(
            family, data=data, output=tmp_path / "clean", **{**settings, "feature_cache": None}
        )
        assert (edited["vae_encodes"], edited["text_encodes"]) == (0, 1)
        assert (clean["vae_encodes"], clean["text_encodes"]) == (1, 1)
        assert edited["loss"] == clean["loss"]
        weights_path = "adapter/adapter_model.safetensors"
        assert (tmp_path / "edited" / weights_path).read_bytes() == (
            tmp_path / "clean" / weights_path
        ).read_bytes()
        assert metrics["trainable_parameters"] > 0 and metrics["steps"] == 2
        assert metrics["steps_per_second"] > 0 and metrics["cache_bytes"] > 0
        assert json.loads((run / "receipt.json").read_text())["metrics"] == metrics
        assert not any(p.is_dir() and p.name != "adapter" for p in run.iterdir())
        weights = load_file(run / "adapter" / "adapter_model.safetensors")
        assert any(w.count_nonzero() for key, w in weights.items() if "lora_B" in key)
        with pytest.raises(FileExistsError):
            direct_visual.train(family, data=data, output=run, device="cpu")
        copied = tmp_path / "moved"
        run.rename(copied)
        args = dict(prompt="a blue bottle", seed=81, steps=2, device="cpu")
        if family == "wan":
            with pytest.raises(PorosConfigError, match="first_frame"):
                direct_visual.sample(
                    "wan", copied, output=tmp_path / "missing.mp4", base=False, **args
                )
        samples = []
        for base in (False, True):
            output = tmp_path / f"render-{base}.{suffix}"
            assert media.sample(copied, output=output, base=base, **args, **condition) == kind
            samples.append(_pixels(output, family))
        assert samples[0] != samples[1]
        # A staged prompt must produce the same decoded base pixels as the complete pipeline.
        native = tmp_path / f"resident-base.{suffix}"
        media.sample(resident, output=native, base=True, **args, **condition)
        assert _pixels(native, family) == samples[1]
    finally:
        torch.set_num_threads(threads)


def test_shared_cache_content_identity_concurrent_writers_and_corruption(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from poros.core.errors import PorosDataError
    from poros.diffusion import visual_cache
    from poros.diffusion.data import fingerprint_rows
    from poros.diffusion.direct_visual import _settings

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model_index.json").write_text("{}")
    asset = tmp_path / "asset"
    asset.write_bytes(b"first")
    rows = [(asset, "the bottle")]
    cfg = _settings(
        "flux", {"device": "cpu", "feature_cache": tmp_path / "cache", "local_model": snapshot}
    )
    from contextlib import contextmanager
    from pathlib import Path
    from tempfile import mkdtemp

    @contextmanager
    def writer(kind):
        def encode(value, dest):
            dest.write_bytes(value.read_bytes() if kind == "latent" else value.encode())

        yield encode

    def acquire(*, cfg=cfg, rows=rows, count=1, factory=writer):
        view = Path(mkdtemp(dir=tmp_path))
        key, encoded = visual_cache.features(
            cfg,
            "flux",
            snapshot,
            str(snapshot),
            None,
            rows,
            count,
            view,
            torch.device("cpu"),
            torch.float32,
            factory,
            fingerprint_rows(rows, count),
        )
        return view, encoded, key

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(acquire) for _ in range(2)]
        results = [f.result() for f in futures]
    assert sum(item[1]["latent"] for item in results) == 1
    assert sum(item[1]["text"] for item in results) == 1
    view, _, fingerprint = results[0]
    duplicate, encodes, _ = acquire(
        cfg=cfg.model_copy(update={"feature_cache": None}), rows=rows * 2, count=2
    )
    assert encodes == {"latent": 1, "text": 1}
    assert (duplicate / "1.safetensors").samefile(duplicate / "0.safetensors")
    assert (duplicate / "text-1.safetensors").samefile(duplicate / "text-0.safetensors")
    _, recaption, changed = acquire(rows=[(asset, "another caption")])
    assert changed != fingerprint and recaption == {"latent": 0, "text": 1}
    _, encodes, split_key = acquire(count=0)
    assert encodes == {"latent": 0, "text": 0} and split_key != fingerprint
    assert acquire(cfg=cfg.model_copy(update={"width": 640}))[1] == {"latent": 1, "text": 0}
    assert acquire(cfg=cfg.model_copy(update={"text_tokens": 128}))[1] == {"latent": 0, "text": 1}
    asset.write_bytes(b"another image")
    assert acquire()[1] == {"latent": 1, "text": 0}
    asset.write_bytes(b"first")
    assert acquire()[2] == fingerprint
    (view / "text-0.safetensors").write_bytes(b"altered feature")
    with pytest.raises(PorosDataError, match="checksum mismatch"):
        acquire()
    (snapshot / "model_index.json").write_text('{"format":"new"}')
    assert acquire()[2] != fingerprint

    @contextmanager
    def interrupted(kind):
        def encode(value, dest):
            dest.write_bytes(b"incomplete")
            raise RuntimeError("interrupted")

        yield encode

    with pytest.raises(RuntimeError, match="interrupted"):
        acquire(rows=[(asset, "new prompt")], factory=interrupted)
    assert acquire(rows=[(asset, "new prompt")])[1] == {"latent": 0, "text": 1}
    with pytest.raises(PorosDataError, match="validation"):
        fingerprint_rows(rows * 2, 1)


def test_killed_feature_writer_can_retry_without_leaking_a_partial_tensor(tmp_path):
    import subprocess
    import sys

    from filelock import FileLock

    from poros.diffusion.visual_cache import _pending_entry

    entry = tmp_path / "fingerprint"
    child = """import os, sys
from pathlib import Path
from filelock import FileLock
from poros.diffusion.visual_cache import _pending_entry
entry = Path(sys.argv[1])
with FileLock(str(entry) + '.lock'), _pending_entry(entry) as stage:
    (stage / 'broken').write_bytes(b'incomplete')
    os._exit(13)
"""
    assert subprocess.run([sys.executable, "-c", child, str(entry)]).returncode == 13
    assert not entry.exists()
    with FileLock(str(entry) + ".lock", timeout=1), _pending_entry(entry) as stage:
        assert not (stage / "broken").exists()
        (stage / "complete").write_bytes(b"complete")
    assert (entry / "complete").read_bytes() == b"complete"
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize(
    "execution,method",
    [("streamed", "enable_sequential_cpu_offload"), ("resident", "enable_model_cpu_offload")],
)
def test_cuda_sampler_selects_offload_granularity(execution, method):
    from unittest.mock import Mock

    from poros.diffusion.direct_visual import _place_sampler

    pipeline = Mock()
    _place_sampler(pipeline, torch.device("cuda"), execution)
    getattr(pipeline, method).assert_called_once_with(device=torch.device("cuda"))
    assert len(pipeline.mock_calls) == 1


def test_wan_resamples_input_timebase_and_rejects_short_clips(tmp_path):
    from types import SimpleNamespace

    import numpy as np

    from poros.diffusion.direct_visual import _lab

    iio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    video = tmp_path / "source.mp4"
    iio.mimwrite(video, [np.full((32, 32, 3), i * 20, np.uint8) for i in range(10)], fps=10)
    geometry = SimpleNamespace(model="wan", height=32, width=32, frames=5, fps=5)
    decoded = _lab("media_visual_qualification").pixels({"path": str(video)}, geometry)
    intensity = decoded[0, 0, :, 0, 0].add(1).mul(127.5)
    assert (intensity.diff() - 40).abs().max().item() < 8
    geometry.frames = 9
    with pytest.raises(ValueError, match="at 5 fps"):
        _lab("media_visual_qualification").pixels({"path": str(video)}, geometry)


@pytest.mark.parametrize(
    "family,kind,extension", [("flux", "image", "png"), ("wan", "video", "mp4")]
)
def test_offline_hub_adapter_uses_filtered_pinned_snapshot(
    tmp_path, monkeypatch, family, kind, extension
):
    import hashlib
    from pathlib import Path

    from huggingface_hub import HfApi, constants
    from PIL import Image

    from poros import media
    from poros.core.errors import PorosConfigError

    repo = f"poros-test/reduced-{family}"
    revision = "a" * 40
    cache = tmp_path / "hub"
    storage = cache / f"models--poros-test--reduced-{family}"
    root = storage / "snapshots" / revision
    _checkpoint(family, root)
    (storage / "refs").mkdir()
    ref = storage / "refs" / "experiment"
    ref.write_text(revision)
    # The upstream tree lists unused variants absent from the filtered training snapshot.
    files = {
        str(p.relative_to(root)): {
            "blob_id": hashlib.sha1(p.read_bytes()).hexdigest(),
            "size": p.stat().st_size,
        }
        for p in root.rglob("*")
        if p.is_file()
    }
    files["unrelated-variant/unused.safetensors"] = {"blob_id": "c" * 40, "size": 17}
    (storage / "trees").mkdir()
    (storage / "trees" / f"{revision}.json").write_text(
        json.dumps({"format_version": 1, "files": files})
    )
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(
        HfApi, "repo_info", lambda *a, **k: pytest.fail("unexpected Hub metadata request")
    )
    frame = Image.new("RGB", (32, 32), (11, 22, 33))
    asset, options, condition = _training_asset(tmp_path, family, frame)
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps({kind: asset.name, "caption": "red bottle"}))
    run = tmp_path / "run"
    media.train(
        family, data=manifest, output=run, steps=1, rank=2, height=32, width=32, text_tokens=8,
        checkpoint=repo, revision="experiment", device="cpu", **options,
    )
    meta = run / "adapter" / "recipe.json"
    saved = json.loads(meta.read_text())
    assert saved["base"] == repo and saved["revision"] == revision
    ref.write_text("b" * 40)
    pipeline = (
        diffusers.Flux2KleinPipeline if family == "flux" else diffusers.WanImageToVideoPipeline
    )
    load = pipeline.from_pretrained

    def load_cached(checkpoint, **kwargs):
        assert Path(checkpoint) == root and kwargs["local_files_only"] is True
        return load(checkpoint, **kwargs)

    monkeypatch.setattr(pipeline, "from_pretrained", load_cached)
    output = tmp_path / f"held-out.{extension}"
    args = dict(prompt="blue bottle", steps=2, device="cpu", **condition)
    assert media.sample(run, output=output, **args) == kind
    _pixels(output, family)
    saved["base"] = "poros-test/other-checkpoint"
    meta.write_text(json.dumps(saved))
    with pytest.raises(PorosConfigError, match="pinned Hub checkpoint"):
        media.sample(
            run, output=tmp_path / f"other.{extension}", prompt="bottle", device="cpu", **condition
        )


def test_training_images_follow_their_exif_orientation(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image, ImageOps

    from poros.diffusion.direct_visual import _lab

    photo = Image.new("RGB", (64, 32), (220, 40, 40))
    photo.paste((40, 40, 220), (32, 0, 64, 32))  # a landscape photo, right half blue
    exif = Image.Exif()
    exif[0x0112] = 6  # the phone held upright: turn 90 degrees clockwise to view
    photo.save(tmp_path / "phone.jpg", exif=exif, quality=95)
    engine = _lab("media_visual_qualification")
    got = engine.pixels({"path": str(tmp_path / "phone.jpg")},
                        SimpleNamespace(model="flux", width=32, height=64))
    with Image.open(tmp_path / "phone.jpg") as im:
        upright = ImageOps.exif_transpose(im).convert("RGB")
    assert upright.size == (32, 64)
    expected = torch.from_numpy(np.asarray(upright).copy()).permute(2, 0, 1)
    assert torch.equal(got[0], expected.float().div_(127.5).sub_(1.0))


def test_settings_errors_name_the_setting():
    from poros.core.errors import PorosConfigError
    from poros.diffusion.direct_visual import _settings

    with pytest.raises(PorosConfigError, match="stpes is not a setting") as caught:
        _settings("wan", {"stpes": 2})
    assert "dataset to adapter" in caught.value.info.doc_url
