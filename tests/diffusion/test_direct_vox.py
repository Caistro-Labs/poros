"""VoxCPM2-specific regression coverage, including optional upstream model execution."""

import json
import shutil
import sys
from pathlib import Path

import pytest
from filelock import FileLock

from poros.core.errors import PorosConfigError, PorosDataError
from poros.diffusion import direct_vox as vox


def test_rejects_invalid_manifest_or_settings_before_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(vox, "_worker", lambda *args: pytest.fail("unexpected launch"))
    source = tmp_path / "clips.jsonl"
    source.write_text('{"audio":"missing.wav","text":"hello"}\n')
    for settings in ({"steps": 0}, {"execcution": "resident"}):
        with pytest.raises(PorosConfigError):
            vox.train("voxcpm2", data=source, output=tmp_path / "run", **settings)
    with pytest.raises(PorosDataError, match="missing.wav"):
        vox.train("voxcpm2", data=source, output=tmp_path / "run")


def test_failed_or_busy_worker_preserves_existing_output(tmp_path, monkeypatch):
    source = tmp_path / "clips.jsonl"
    source.write_text('{"audio":"actor.wav","text":"hello"}\n')
    (tmp_path / "actor.wav").touch()
    run = tmp_path / "run"

    def fail(job, tmp, interpreter):
        assert job["learning_rate"] == 0.012
        assert json.loads((Path(job["recordings"]) / "train.jsonl").read_text())["audio"] == str(
            tmp_path / "actor.wav"
        )
        (Path(job["work"]) / "partial").touch()
        raise RuntimeError("native worker failed")

    monkeypatch.setattr(vox, "_worker", fail)
    with (
        FileLock(str(tmp_path / ".run.lock")),
        pytest.raises(PorosConfigError, match="Another process"),
    ):
        vox.train("voxcpm2", data=source, output=run)
    with pytest.raises(RuntimeError, match="worker failed"):
        vox.train("voxcpm2", data=source, output=run, lr=0.012)
    assert not run.exists()
    run.mkdir()
    with pytest.raises(PorosConfigError, match="already exists"):
        vox.train("voxcpm2", data=source, output=run)


def test_identical_audio_in_validation_is_rejected_before_worker(tmp_path, monkeypatch):
    from poros import media

    monkeypatch.setattr(vox, "_worker", lambda *args: pytest.fail("unexpected worker launch"))
    recording = tmp_path / "actor.wav"
    recording.write_bytes(b"recording bytes")
    duplicate = tmp_path / "renamed.wav"
    shutil.copyfile(recording, duplicate)
    training = tmp_path / "training.jsonl"
    validation = tmp_path / "validation.jsonl"
    training.write_text(json.dumps({"audio": recording.name, "text": "recorded line"}))
    validation.write_text(json.dumps({"audio": duplicate.name, "text": "corrected transcript"}))
    run = tmp_path / "run"
    for overlap in (training, validation):
        with pytest.raises(PorosDataError, match="training media by content"):
            media.train("voxcpm2", data=training, output=run, validation_data=overlap)
    assert not run.exists()


def test_worker_exposes_only_poros_from_host_wheel(tmp_path, monkeypatch):
    host = tmp_path / "site-packages"
    package = host / "poros"
    (package / "diffusion").mkdir(parents=True)
    (package / "__init__.py").write_text("source = 'poros-wheel'")
    (host / "worker_shadow.py").write_text("raise RuntimeError('host dependency leaked')")
    monkeypatch.setattr(vox, "__file__", str(package / "diffusion/direct_vox.py"))
    monkeypatch.setenv("PYTHONPATH", str(host))
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import importlib.util, poros\n"
        "assert poros.source == 'poros-wheel'\n"
        "assert importlib.util.find_spec('worker_shadow') is None\n"
    )
    monkeypatch.setattr(vox, "runner", lambda *args: [sys.executable, str(probe)])
    vox._worker({"phase": "train"}, tmp_path, sys.executable)


def test_native_reduced_vox_roundtrip(tmp_path):
    """Real upstream classes, small random weights. Exercises plumbing independent of Hub or GPU."""
    pytest.importorskip("voxcpm")
    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaTokenizerFast
    from voxcpm.model.voxcpm2 import VoxCPM2Model, VoxCPMConfig
    from voxcpm.modules.audiovae import AudioVAEV2

    from poros import media

    torch.manual_seed(123)
    base = tmp_path / "local"
    base.mkdir()
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "warm": 4}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = LlamaTokenizerFast(tokenizer_object=tok)
    tokenizer.save_pretrained(str(base))
    layer = dict(hidden_dim=32, ffn_dim=64, num_heads=2, num_layers=1, kv_channels=16)
    config = VoxCPMConfig(
        lm_config=dict(
            bos_token_id=1, eos_token_id=2, hidden_size=32, intermediate_size=64,
            max_position_embeddings=256, num_attention_heads=2, num_hidden_layers=1,
            num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=128, scale_emb=1.0,
            dim_model_base=32, scale_depth=1.0, rope_theta=10000, kv_channels=16,
            rope_scaling=dict(
                type="longrope", long_factor=[1.0] * 8, short_factor=[1.0] * 8,
                original_max_position_embeddings=128,
            ),
        ),
        encoder_config=layer,
        dit_config=dict(**layer, cfm_config={}),
        patch_size=4, feat_dim=8, scalar_quantization_latent_dim=8, residual_lm_num_layers=1,
        device="cpu", max_length=256,
        audio_vae_config=dict(
            encoder_dim=8, encoder_rates=[2, 4], decoder_dim=32, decoder_rates=[4, 2],
            latent_dim=8, sample_rate=16000, out_sample_rate=16000, cond_dim=8,
        ),
    )
    (base / "config.json").write_text(config.model_dump_json())
    vae = AudioVAEV2(config.audio_vae_config)
    net = VoxCPM2Model(config, tokenizer, vae, device="cpu")
    save_file(
        {k: v.contiguous() for k, v in net.state_dict().items() if not k.startswith("audio_vae.")},
        str(base / "model.safetensors"),
    )
    torch.save(vae.state_dict(), base / "audiovae.pth")
    audio = tmp_path / "recording.wav"
    sf.write(audio, 0.15 * np.sin(np.arange(512) / 18), 16000)
    data = tmp_path / "actor.jsonl"
    data.write_text(json.dumps(dict(audio=audio.name, text="hello")) + "\n")
    run = tmp_path / "run"
    native = dict(device="cpu", steps=2, interpreter=sys.executable)
    result = media.train(
        "voxcpm2", data=data, output=run, local_model=base, rank=2, reference_audio=audio, **native
    )
    assert result["steps"] == 2 and result["adapter_delta_l2"] > 0
    training = json.loads((run / "training.json").read_text())
    assert training["cache"] == {"hits": 1, "misses": 1}
    assert len(training["poros_streamed_blocks"]) == 4
    assert (run / "adapter/lora_weights.safetensors").is_file()
    events = (run / "events.jsonl").read_text().splitlines()
    assert [json.loads(line)["event_type"] for line in events] == ["setup", "step", "step"]
    moved = run.rename(tmp_path / "moved")
    out = tmp_path / "line.wav"
    kind = media.sample(
        moved, output=out, prompt="hello", reference_audio=audio, direction="warm", seed=33,
        **native,
    )
    assert kind == "voice"
    samples, rate = sf.read(out)
    assert rate == 16000 and len(samples) and np.isfinite(samples).all() and samples.any()
    base_out = tmp_path / "base.wav"
    media.sample(moved, output=base_out, prompt="hello", base=True, seed=33, **native)
    assert sf.info(base_out).frames > 0
