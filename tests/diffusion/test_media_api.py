"""Public media SDK, third-party stages and a frozen-weight port outside the built-in layouts."""

import copy
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from poros import media
from poros.core.errors import PorosConfigError
from tests.conftest import checkout_env


def test_catalog_and_status_are_public_without_torch():
    script = (
        "import sys, poros; m = poros.media.model('wan'); "
        "assert m.workflow == 'adapter' and 'streamed' in m.stages and 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-P", "-c", script], env=checkout_env(), check=True)
    assert media.model("f5-tts").workflow == "adapter"
    for unknown in ("unlisted-checkpoint", "sana"):
        with pytest.raises(PorosConfigError):
            media.train(unknown)


def test_settings_errors_are_poros_errors_that_name_the_docs(tmp_path):
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("")
    with pytest.raises(PorosConfigError, match="size is not a setting") as caught:
        media.train("sd15", data=manifest, output=tmp_path / "run", size=64)
    assert caught.value.info.doc_url == "poros docs media custom runs"
    with pytest.raises(PorosConfigError, match="family is not a setting"):
        media.train("sdxl", data=manifest, output=tmp_path / "run", family="sdxl")


def test_missing_manifest_is_dataset_not_found(tmp_path):
    from poros.core.errors import PorosDatasetNotFoundError

    with pytest.raises(PorosDatasetNotFoundError):
        media.train("sdxl", data=tmp_path / "absent.jsonl", output=tmp_path / "run")


def test_an_output_that_exists_says_to_choose_a_new_one(tmp_path):
    """The way forward is a new -o, not the configuration docs."""
    manifest = tmp_path / "rows.jsonl"
    manifest.write_text("")
    (tmp_path / "run").mkdir()
    with pytest.raises(PorosConfigError, match="already exists") as said:
        media.train("sdxl", data=manifest, output=tmp_path / "run")
    assert said.value.info.remediation == "Choose a new output folder."
    run = tmp_path / "portable"
    run.mkdir()
    media._mark_run(run, "wan")
    (tmp_path / "shot.mp4").write_bytes(b"x")
    with pytest.raises(PorosConfigError, match="already exists") as said:
        media.sample(run, output=tmp_path / "shot.mp4", prompt="Lift the cap")
    assert said.value.info.remediation == "Choose a new -o file."


def test_only_recognition_runs_transcribe(tmp_path):
    media._mark_run(tmp_path, "dia")
    with pytest.raises(PorosConfigError, match="does not transcribe"):
        media.transcribe(tmp_path, tmp_path / "take.wav")


def test_failed_or_competing_render_preserves_the_destination(tmp_path, monkeypatch):
    run = tmp_path / "portable"
    run.mkdir()
    media._mark_run(run, "wan")
    dest = tmp_path / "shot.mp4"

    def interrupted(family, action, run_path, **options):
        assert (family.id, action, run_path) == ("wan", "sample", run)
        assert options["first_frame"] == "first.png"
        options["output"].write_bytes(b"partial")
        raise RuntimeError("decode interrupted")

    monkeypatch.setattr(media, "_native", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        media.sample(run, output=dest, prompt="Lift the cap", first_frame="first.png")
    assert not dest.exists()

    def overlap(family, action, run_path, **options):
        dest.write_bytes(b"other writer")
        options["output"].write_bytes(b"this writer")
        return "video"

    monkeypatch.setattr(media, "_native", overlap)
    with pytest.raises(PorosConfigError, match="already exists"):
        media.sample(run, output=dest, prompt="Lift the cap")
    assert dest.read_bytes() == b"other writer"


@pytest.mark.parametrize("metadata", [[], {"family": "other", "schema": "poros.media-run.v1"},
                                      {"family": "wan", "schema": "poros.media-run.v2"}])
def test_unknown_run_format_refuses_before_loading_models(tmp_path, metadata):
    (tmp_path / "poros-media.json").write_text(json.dumps(metadata))
    with pytest.raises(PorosConfigError, match="descriptor"):
        media.sample(tmp_path, output=tmp_path / "result.mp4", prompt="Lift the cap")


def test_installed_extension_discovery_execution_and_cli(tmp_path, monkeypatch):
    from poros import _media_plugins

    dist = tmp_path / "poros_fixture-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: poros-fixture\nVersion: 1.0\n")
    (dist / "entry_points.txt").write_text(
        "[poros.media.audio]\nfixture-voice.train = fixture_trainer:train\n"
        "f5-tts.shadow = fixture_trainer:train\n"
    )
    loaded = tmp_path / "loaded"
    (tmp_path / "fixture_trainer.py").write_text(
        f"from pathlib import Path\nimport json\nPath({str(loaded)!r}).touch()\n"
        "def train(args):\n    print(json.dumps(args))\n    return 17\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(tmp_path), os.getenv("PYTHONPATH", ""))))
    _media_plugins.installed.cache_clear()
    try:
        family = media.model("fixture-voice")
        assert family.workflow == "extension" and family.stages == ("train",)
        assert media.model("f5-tts").stages == ()
        assert not loaded.exists()
        cmd = [sys.executable, "-P", "-m", "poros.cli.main", "agents"]
        run = dict(env=checkout_env(), capture_output=True, text=True)
        result = subprocess.run([*cmd, "media", "models", "audio"], check=True, **run)
        assert json.loads(result.stdout)["lab"][family.id] == ["train"] and not loaded.exists()
        result = subprocess.run([*cmd, "media", "lab", "run", family.id, "train", "--", "--data",
                                 "a b"], **run)
        assert result.returncode == json.loads(result.stdout)["exit_code"] == 17
        assert json.loads(result.stderr) == ["--data", "a b"] and loaded.exists()
    finally:
        _media_plugins.installed.cache_clear()


def test_custom_audio_block_layout_matches_resident_updates_and_unwinds():
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = nn.Linear(4, 4).requires_grad_(False)
            self.adapter = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.base(x) + self.adapter(x).tanh()

    class CustomEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.acoustic = nn.Sequential(Stage(), Stage())

        def forward(self, x):
            return self.acoustic(x)

    torch.manual_seed(32)
    resident = CustomEncoder()
    streamed = copy.deepcopy(resident)
    audio = torch.randn(2, 8, 4)
    paths = ["acoustic.0", "acoustic.1"]

    def update(model):
        optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.01)
        for _ in range(3):
            optimizer.zero_grad()
            model(audio).square().mean().backward()
            optimizer.step()

    update(resident)
    with media.stream_blocks(streamed, paths, device="cpu") as manager:
        assert manager.num_blocks == 2
        update(streamed)
    torch.testing.assert_close(resident.state_dict(), streamed.state_dict(), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="interrupt"):
        with media.stream_blocks(streamed, paths, device="cpu"):
            raise RuntimeError("interrupt")
    for path in paths:
        assert isinstance(streamed.get_submodule(path), Stage)
    for invalid in ([], [paths[0], paths[0]], ["acoustic", paths[1]], ["missing"]):
        with pytest.raises(ValueError), media.stream_blocks(streamed, invalid, device="cpu"):
            pytest.fail("invalid layout mutated the model")
    streamed.acoustic[1].base.weight = streamed.acoustic[0].base.weight
    with (
        pytest.raises(ValueError, match="Shared"),
        media.stream_blocks(streamed, paths, device="cpu"),
    ):
        pytest.fail("shared frozen parameters cannot be parked independently")


def test_cards_without_bf16_train_only_the_media_models_proven_there(monkeypatch):
    torch = pytest.importorskip("torch")

    from poros import media
    from poros.core.errors import PorosGpuUnsupportedError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    with pytest.raises(PorosGpuUnsupportedError, match="flux1 needs a GPU with bf16.*Tesla T4 "
                                                       "is 7.5. On 7.5 Poros trains sdxl"):
        media._gpu_gate("flux1", "cuda")
    media._gpu_gate("sdxl", "cuda")
    media._gpu_gate("flux1", "cpu")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    with pytest.raises(PorosGpuUnsupportedError, match="sdxl needs a GPU with bf16"):
        media._gpu_gate("sdxl", "cuda")


def test_media_errors_say_what_is_wrong_in_plain_words(tmp_path):
    import pytest

    from poros import media
    from poros.core.errors import PorosConfigError

    with pytest.raises(PorosConfigError, match="size is not a setting; this model's is "
                                               "image_size") as said:
        media.train("sd15", data=tmp_path / "d.jsonl", output=tmp_path / "run", size=64)
    assert said.value.__cause__ is None and said.value.__suppress_context__  # no library trace
    with pytest.raises(PorosConfigError, match="No run at .*nothing"):
        media.sample(tmp_path / "nothing", prompt="a cube", output=tmp_path / "x.png")


def test_the_download_size_counts_what_the_run_fetches_at_its_pinned_commit(monkeypatch):
    """LTX-2 was counted at 314 GB: every safetensors file in the repository at its head. Each
    direct backend counts the files it fetches, at the commit it pins."""
    pytest.importorskip("torch")
    import huggingface_hub
    from huggingface_hub import constants

    from poros.diffusion import direct_visual, direct_vox, families

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    seen = {}
    monkeypatch.setattr(families, "_pending", lambda repo, revision, **passed: seen.setdefault(
        repo, (revision, passed)) and 7)

    files = {"model_index.json": 1, "transformer/w.safetensors": 10,
             "text_encoder/w.safetensors": 20, "transformer/old.bin": 40,
             "flux-2-klein-base-4b.safetensors": 80}

    def dry(repo, revision=None, dry_run=False, allow_patterns=None, ignore_patterns=None, **k):
        import fnmatch

        assert dry_run
        seen[repo] = revision
        return [SimpleNamespace(filename=n, file_size=b, will_download=True)
                for n, b in files.items()
                if (allow_patterns is None or any(fnmatch.fnmatch(n, p) for p in allow_patterns))
                and not any(fnmatch.fnmatch(n, p) for p in ignore_patterns or ())]

    monkeypatch.setattr(huggingface_hub, "snapshot_download", dry)
    assert media.download_bytes("flux") == 31
    repo, pinned = direct_visual._pins()["flux"]
    assert seen[repo] == pinned
    # AnimateDiff: Stable Diffusion 1.5 without the safety checker it never loads (1.2 GB),
    # and the motion adapter's fp16 weights (1.8 GB) the count missed
    files["diffusion_pytorch_model.fp16.safetensors"] = 640
    files["diffusion_pytorch_model.safetensors"] = 1280
    assert media.download_bytes("animatediff") == 7 + 640
    assert seen["stable-diffusion-v1-5/stable-diffusion-v1-5"][1] == {
        "safety_checker": None, "feature_extractor": None}
    files["audiovae.pth"] = 160  # VoxCPM2 fetches its audio VAE's PyTorch file too
    files["config.json"] = 320
    assert media.download_bytes("voxcpm2") == 1 + 160 + 320  # with its JSON files
    assert seen["openbmb/VoxCPM2"] == direct_vox.REVISION


def test_ltx2_fetches_one_copy_of_its_text_encoder(monkeypatch):
    """Diffusers fetched the Gemma text encoder twice (model-* for Transformers, which loads it,
    and an unread diffusion_pytorch_model-* copy, 51.6 GB) and the latent upsampler no component
    names (1 GB). LTX-2 fetches, counts and loads only what its pipeline opens, at its commit."""
    pytest.importorskip("torch")
    import huggingface_hub
    from huggingface_hub import constants

    from poros.diffusion import direct_ltx

    files = {"model_index.json": 1, "scheduler/scheduler_config.json": 1,
             "tokenizer/tokenizer.json": 2, "text_encoder/config.json": 4,
             "text_encoder/model.safetensors.index.json": 8,
             "text_encoder/model-00001-of-00011.safetensors": 16,
             "text_encoder/diffusion_pytorch_model.safetensors.index.json": 1000,
             "text_encoder/diffusion_pytorch_model-00001-of-00012.safetensors": 2000,
             "latent_upsampler/config.json": 3000,
             "latent_upsampler/diffusion_pytorch_model.safetensors": 4000,
             "ltx-2-19b-dev.safetensors": 5000, "README.md": 6000}
    for part in ("transformer", "vae", "audio_vae", "connectors", "vocoder"):
        files[f"{part}/config.json"] = 32
        files[f"{part}/diffusion_pytorch_model-00001-of-00008.safetensors"] = 64
    seen = {}

    def hub(repo, revision=None, dry_run=False, allow_patterns=None, **k):
        import fnmatch

        seen[repo] = revision, allow_patterns
        kept = [n for n in files if any(fnmatch.fnmatch(n, p) for p in allow_patterns)]
        return ([SimpleNamespace(filename=n, file_size=files[n], will_download=True)
                 for n in kept] if dry_run else f"/snapshots/{revision}")

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", hub)
    assert media.download_bytes("ltx-2") == 1 + 1 + 2 + 4 + 8 + 16 + 5 * (32 + 64)
    assert seen["Lightricks/LTX-2"] == (direct_ltx.REVISION, direct_ltx.FILES)

    diffusers = pytest.importorskip("diffusers")
    calls = []
    monkeypatch.setattr(diffusers.LTX2Pipeline, "from_pretrained",
                        lambda path, **k: calls.append((path, k)))
    direct_ltx._pipeline(direct_ltx.Settings())
    assert calls[0][0] == f"/snapshots/{direct_ltx.REVISION}"  # the pipeline loads that folder
    assert calls[0][1]["local_files_only"]  # and downloads nothing more
