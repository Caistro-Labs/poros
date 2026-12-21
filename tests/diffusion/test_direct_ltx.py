"""Exercise Poros on local reduced LTX-2 model weights, including actual AAC/H.264 output."""

import json
import shutil
import subprocess

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers", minversion="0.38.0")
pytest.importorskip("peft")

from poros import media  # noqa: E402
from poros.diffusion import direct_ltx as ltx  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="requires FFmpeg"
)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", *map(str, args)], check=True)


def _av_clip(path, video, hz):
    """Half a second of a 32x32 test pattern over a sine tone, in H.264 and AAC."""
    _ffmpeg("-f", "lavfi", "-i", f"{video}=size=32x32:rate=24", "-f", "lavfi", "-i",
            f"sine=frequency={hz}:sample_rate=16000", "-t", "0.5", "-c:v", "libx264",
            "-threads", "1", "-c:a", "aac", path)


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory):
    path = tmp_path_factory.mktemp("ltx-pipeline")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return _local_pipeline(path)


def _local_pipeline(path):
    from diffusers import (
        AutoencoderKLLTX2Audio,
        AutoencoderKLLTX2Video,
        FlowMatchEulerDiscreteScheduler,
        LTX2Pipeline,
        LTX2VideoTransformer3DModel,
    )
    from diffusers.pipelines.ltx2 import LTX2TextConnectors
    from diffusers.pipelines.ltx2.vocoder import LTX2Vocoder
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Gemma3Config, Gemma3ForConditionalGeneration, GemmaTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<eos>", "<bos>", "<unk>", "rising", "tone"])}
    tokens = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokens.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = GemmaTokenizerFast(tokenizer_object=tokens)
    gemma = Gemma3ForConditionalGeneration(
        Gemma3Config(
            text_config=dict(
                hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=16, vocab_size=len(vocab), sliding_window=16,
                sliding_window_pattern=2,
            ),
            vision_config=dict(
                hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                image_size=32, patch_size=8,
            ),
            mm_tokens_per_image=4,
        )
    )
    transformer = LTX2VideoTransformer3DModel(
        in_channels=4, out_channels=4, num_attention_heads=2, attention_head_dim=8,
        cross_attention_dim=16, audio_in_channels=4, audio_out_channels=4,
        audio_num_attention_heads=2, audio_attention_head_dim=4, audio_cross_attention_dim=8,
        num_layers=1, caption_channels=32, rope_double_precision=False, rope_type="split",
    )
    connectors = LTX2TextConnectors(
        caption_channels=32, text_proj_in_factor=2, video_connector_num_attention_heads=4,
        video_connector_attention_head_dim=8, video_connector_num_layers=1,
        video_connector_num_learnable_registers=None, audio_connector_num_attention_heads=4,
        audio_connector_attention_head_dim=8, audio_connector_num_layers=1,
        audio_connector_num_learnable_registers=None, connector_rope_base_seq_len=32,
        rope_double_precision=False, rope_type="split",
    )
    vae = AutoencoderKLLTX2Video(
        latent_channels=4, block_out_channels=(8,), decoder_block_out_channels=(8,),
        layers_per_block=(1,), decoder_layers_per_block=(1, 1), spatio_temporal_scaling=(True,),
        decoder_spatio_temporal_scaling=(True,), decoder_inject_noise=(False, False),
        downsample_type=("spatiotemporal",), upsample_residual=(False,), upsample_factor=(1,),
        timestep_conditioning=False, patch_size=1, patch_size_t=1,
    )
    audio_vae = AutoencoderKLLTX2Audio(
        base_channels=4, ch_mult=(1, 2, 4), latent_channels=2, num_res_blocks=1, resolution=32,
        mel_bins=8, attn_resolutions=None,
    )
    vocoder = LTX2Vocoder(
        in_channels=16, hidden_channels=32, out_channels=2, upsample_kernel_sizes=[8, 8, 20],
        upsample_factors=[4, 4, 10], resnet_kernel_sizes=[3], resnet_dilations=[[1, 3, 5]],
        output_sampling_rate=16000,
    )
    pipe = LTX2Pipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(), tokenizer=tokenizer, text_encoder=gemma,
        transformer=transformer, vae=vae, audio_vae=audio_vae, connectors=connectors,
        vocoder=vocoder, processor=None,
    )
    pipe.save_pretrained(path)
    return path


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["joint", "audio-to-video"])
def test_train_sample_real_av(tiny_base, tmp_path, mode):
    from safetensors.torch import load_file

    source = tmp_path / "clip.mp4"
    _av_clip(source, "testsrc2", 400)
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps({"video": source.name, "caption": "rising tone"}))
    held_source = tmp_path / "held.mp4"
    _av_clip(held_source, "testsrc", 730)
    validation = tmp_path / "held.jsonl"
    validation.write_text(json.dumps({"video": held_source.name, "caption": "a different tone"}))
    run = tmp_path / "run"
    options = dict(
        steps=1, rank=2, local_model=tiny_base, device="cpu", width=32, height=32, frames=9,
        fps=24, max_sequence_length=8, audio_mode=mode,
    )
    metrics = media.train("ltx-2", data=manifest, output=run, validation_data=validation,
                          execution="streamed", **options)
    assert metrics["video_loss"] > 0
    assert metrics["validation_rows"] == 1
    for stamp in ("before", "after"):
        video = metrics[f"held_out_video_loss_{stamp}"]
        audio = metrics.get(f"held_out_audio_loss_{stamp}")
        assert video > 0 and (audio is not None) == (mode == "joint")
        assert metrics[f"held_out_loss_{stamp}"] == pytest.approx(video + (audio or 0))
    duplicate = tmp_path / "renamed.mp4"
    shutil.copyfile(source, duplicate)
    copied_manifest = tmp_path / "copied.jsonl"
    copied_manifest.write_text(json.dumps({"video": duplicate.name, "caption": "new caption"}))
    for overlap in (manifest, copied_manifest):
        with pytest.raises(ltx.PorosDataError, match="training media by content"):
            media.train("ltx-2", data=manifest, output=tmp_path / "overlap",
                        validation_data=overlap, **options)
    assert (metrics["audio_loss"] is not None) == (mode == "joint")
    state = load_file(run / "adapter" / "pytorch_lora_weights.safetensors")
    for component in ("attn1", "audio_to_video_attn") + (
        ("audio_attn1",) if mode == "joint" else ()
    ):
        assert any(
            f".{component}." in k and "lora_B" in k and v.abs().max() > 0 for k, v in state.items()
        )
    baseline = tmp_path / "resident"
    resident_metrics = media.train("ltx-2", data=manifest, output=baseline, **options)  # auto
    assert json.loads((baseline / "receipt.json").read_text())["placement"] == "resident"
    assert resident_metrics["staged_base_bytes"] == 0 < metrics["staged_base_bytes"]
    assert resident_metrics["validation_rows"] == 0
    assert resident_metrics["audio_loss"] == metrics["audio_loss"]
    assert resident_metrics["video_loss"] == metrics["video_loss"]
    resident = load_file(baseline / "adapter" / "pytorch_lora_weights.safetensors")
    assert resident.keys() == state.keys()
    for key in state:
        torch.testing.assert_close(resident[key], state[key], rtol=0, atol=0)
    moved = run.rename(tmp_path / "moved")
    generated = tmp_path / "output.mp4"
    condition = {"reference_audio": source} if mode == "audio-to-video" else {}
    sample = dict(prompt="rising tone", steps=2, seed=42, device="cpu")
    assert media.sample(moved, output=generated, base=False, **sample, **condition) == "video"
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(generated)]
    )
    streams = {s["codec_type"]: s for s in json.loads(probe)["streams"]}
    assert streams["audio"]["codec_name"] == "aac" and streams["video"]["codec_name"] == "h264"
    assert int(streams["video"]["nb_frames"]) == 9
    assert abs(float(streams["audio"]["duration"]) - 9 / 24) < 0.05
    receipt = json.loads((moved / "receipt.json").read_text())
    assert receipt["train_dtype"] == "fp32"
    assert receipt["audio_mode"] == mode and all(
        isinstance(v, (int, float)) or v is None for v in metrics.values()
    )
    if mode == "audio-to-video":
        # Keep the seed, caption and weights fixed. Only the sound changes.
        second = tmp_path / "other.wav"
        _ffmpeg("-f", "lavfi", "-i", "sine=frequency=2800:sample_rate=16000", "-t", "0.5", second)
        rendered = tmp_path / "other.mp4"
        media.sample(moved, output=rendered, reference_audio=second, **sample)

        def rgb(path):
            raw = ("-map", "0:v:0", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo")
            return ltx._ffmpeg("-i", path, *raw, "pipe:1")

        assert rgb(generated) != rgb(rendered)
        original = ltx._waveform(source, ltx.Settings(**options), 16000)
        decoded = ltx._waveform(generated, ltx.Settings(**options), 16000)
        assert torch.nn.functional.cosine_similarity(original, decoded, dim=-1).min() > 0.97


def test_audio_condition_is_fixed_each_denoiser_call():
    class Probe(torch.nn.Module):
        def forward(self, *, audio_hidden_states, timestep, audio_timestep, audio_sigma):
            return audio_hidden_states, audio_timestep + audio_sigma

    probe = Probe()
    clean = torch.randn(1, 3, 4)
    with ltx._fixed_audio(probe, clean):
        for t in (1000, 530, 15):
            time = torch.full((2,), t)
            audio, sigma = probe(
                audio_hidden_states=torch.randn(2, 3, 4),
                timestep=time,
                audio_timestep=time,
                audio_sigma=time,
            )
            torch.testing.assert_close(audio, clean.expand(2, -1, -1))
            assert not sigma.any()


@needs_ffmpeg
def test_invalid_track_alignment_and_missing_audio_rejected(tmp_path):
    from poros.core.errors import PorosDataError

    for offset in (None, "0.2"):
        path = tmp_path / f"source-{offset}.mkv"
        inputs = ["-f", "lavfi", "-i", "color=c=black:size=32x32:rate=24:duration=1"]
        if offset:
            inputs.extend(
                ["-itsoffset", offset, "-f", "lavfi", "-i", "sine=frequency=400:duration=1"]
            )
        _ffmpeg(*inputs, "-c:v", "ffv1", "-threads", "1", "-c:a", "pcm_s16le", path)
        with pytest.raises(PorosDataError, match="timestamps" if offset else "Missing audio"):
            ltx._check_streams(path, ltx.Settings(width=32, height=32, frames=9), paired=True)


def _interruptible_ltx_run(manifest, output, ready):
    # No codec or model load is needed to exercise a process dying during a staged write.
    import time

    def pause_after_partial(cfg, device, rows, held, stage):
        (stage / "adapter").write_bytes(b"incomplete optimizer step")
        ready.send(str(stage))
        ready.close()
        time.sleep(120)

    ltx._check_streams = lambda *args, **kwargs: None
    ltx._train = pause_after_partial
    ltx.train("ltx-2", data=manifest, output=output, device="cpu")


def test_killed_ltx_writer_releases_run_and_retry_reclaims_only_its_workspace(
    tmp_path, monkeypatch
):
    import multiprocessing
    from pathlib import Path

    source = tmp_path / "clip.mp4"
    source.touch()
    manifest = tmp_path / "clips.jsonl"
    manifest.write_text(json.dumps({"video": source.name, "caption": "test"}))
    output = tmp_path / "run"
    neighbor = tmp_path / "run-other"
    neighbor.mkdir()
    (neighbor / "adapter").write_bytes(b"other completed run")
    monkeypatch.setattr(ltx, "_check_streams", lambda *args, **kwargs: None)

    def finish(cfg, device, rows, held, stage):
        assert not (stage / "adapter").exists()
        (stage / "adapter").write_bytes(b"finished")
        return {"steps": 1}

    monkeypatch.setattr(ltx, "_train", finish)
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_interruptible_ltx_run, args=(manifest, output, writer))
    child.start()
    writer.close()
    try:
        assert reader.poll(90), "LTX writer did not reach its first staged write"
        partial = Path(reader.recv())
        assert not output.exists() and (partial / "adapter").is_file()
        with pytest.raises(ltx.PorosConfigError, match="Another process"):
            ltx.train("ltx-2", data=manifest, output=output, device="cpu")
    finally:
        reader.close()
        child.kill()
        child.join(20)
    assert child.exitcode and partial.exists()
    assert ltx.train("ltx-2", data=manifest, output=output, device="cpu") == {"steps": 1}
    assert not partial.parent.exists()
    assert (neighbor / "adapter").read_bytes() == b"other completed run"
    assert (output / "adapter").read_bytes() == b"finished"
    assert json.loads((output / "poros-media.json").read_text())["family"] == "ltx-2"
    with pytest.raises(ltx.PorosConfigError, match="already exists"):
        ltx.train("ltx-2", data=manifest, output=output, device="cpu")


def test_settings_errors_name_the_setting(tmp_path):
    for bad, said in (({"stpes": 2}, "stpes is not a setting"), ({"frames": 10}, "8k\\+1")):
        with pytest.raises(ltx.PorosConfigError, match=said) as caught:
            ltx.train("ltx-2", data=tmp_path / "rows.jsonl", output=tmp_path / "run", **bad)
        assert "dataset to adapter" in caught.value.info.doc_url
