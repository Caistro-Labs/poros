"""The one family trainer on the Hub's reduced test pipelines: train, reload in the sampler,
render with and without the adapter."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("diffusers")
pytest.importorskip("peft")

from poros import media  # noqa: E402
from poros.core.errors import PorosConfigError  # noqa: E402
from poros.diffusion.families import FAMILIES  # noqa: E402
from tests.conftest import checkout_env  # noqa: E402

TINY = {"sdxl": "tiny-stable-diffusion-xl-pipe", "sd3": "tiny-sd3-pipe",
        "flux1": "tiny-flux-pipe", "pixart-sigma": "tiny-pixart-sigma-pipe",
        "wan-t2v": "tiny-wan-pipe"}


def _tiny(name):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(f"hf-internal-testing/{name}")
    except Exception as exc:  # offline without the cached copy
        pytest.skip(f"{name} is not cached: {exc}")


def _dataset(tmp_path, video):
    import numpy as np
    from PIL import Image

    if video and not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg")
    names = []
    for i, source in enumerate(("testsrc2", "testsrc", "smptebars")):
        name = f"{i}.{'mp4' if video else 'png'}"
        if video:
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            f"{source}=size=32x32:rate=16", "-t", "1", str(tmp_path / name)],
                           check=True)
        else:
            pixels = np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(tmp_path / name)
        names.append(name)
    key = "video" if video else "image"
    lines = [json.dumps({key: n, "caption": f"a red cube {i}"}) + "\n" for i, n in enumerate(names)]
    (tmp_path / "train.jsonl").write_text("".join(lines[:2]))
    (tmp_path / "held.jsonl").write_text(lines[2])
    return tmp_path / "train.jsonl", tmp_path / "held.jsonl"


@pytest.mark.parametrize("family", TINY)
def test_family_trains_reloads_and_renders(tmp_path, family):
    root = _tiny(TINY[family])
    video = FAMILIES[family].media == "video"
    data, held = _dataset(tmp_path, video)
    extra = {"frames": 9} if video else {}
    metrics = media.train(family, data=data, output=tmp_path / "run", local_model=root,
                          validation_data=held, device="cpu", size=32, steps=2, rank=4,
                          learning_rate=1e-2, **extra)
    assert metrics["trainable_parameters"] > 0 and metrics["steps"] == 2
    assert metrics["held_out_loss_before"] != metrics["held_out_loss_after"]
    receipt = json.loads((tmp_path / "run" / "receipt.json").read_text())
    assert receipt["pipeline"] in FAMILIES[family].pipelines
    suffix = ".mp4" if video else ".png"
    renders = {}
    for base in (False, True):
        out = tmp_path / f"{base}{suffix}"
        kind = media.sample(tmp_path / "run", prompt="a red cube", output=out, steps=2, seed=1,
                            device="cpu", base=base)
        assert kind == FAMILIES[family].media
        renders[base] = out.read_bytes()
    assert renders[False] != renders[True]


def test_wrong_pipeline_is_refused_by_name(tmp_path):
    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)
    with pytest.raises(PorosConfigError, match="flux1 trains FluxPipeline, not "
                                               "StableDiffusion3Pipeline"):
        media.train("flux1", data=data, output=tmp_path / "run", local_model=root, device="cpu")
    assert not (tmp_path / "run").exists()


def test_interrupted_run_resumes_to_the_same_adapter(tmp_path, monkeypatch):
    from poros.diffusion import families

    root = _tiny(TINY["sd3"])
    data, held = _dataset(tmp_path, False)
    options = dict(local_model=root, validation_data=held, device="cpu", size=32, steps=4,
                   rank=4, checkpoint_every=2)
    media.train("sd3", data=data, output=tmp_path / "a" / "run", **options)
    loss = families._loss

    def stop_at_step_three(net, objective, sched, row, seed, device):
        if seed == 42 + 3 + 1:
            raise KeyboardInterrupt
        return loss(net, objective, sched, row, seed, device)

    monkeypatch.setattr(families, "_loss", stop_at_step_three)
    with pytest.raises(KeyboardInterrupt):
        media.train("sd3", data=data, output=tmp_path / "b" / "run", **options)
    assert (tmp_path / "b" / ".run.resume.pt").exists() and not (tmp_path / "b" / "run").exists()
    monkeypatch.setattr(families, "_loss", loss)
    with pytest.raises(PorosConfigError, match="other settings or data"):
        media.train("sd3", data=data, output=tmp_path / "b" / "run", **{**options, "rank": 8})
    # The optimizer state loads once the placement holds, so its moments follow the parameters.
    import torch

    from poros.diffusion import stream

    order, placed, load = [], stream.train_placed, torch.optim.AdamW.load_state_dict

    def tracked(net, device, execution, body, **kwargs):
        return placed(net, device, execution,
                      lambda *a: (order.append("placed"), body(*a))[1], **kwargs)

    monkeypatch.setattr(stream, "train_placed", tracked)
    monkeypatch.setattr(torch.optim.AdamW, "load_state_dict",
                        lambda self, state: (order.append("load"), load(self, state))[1])
    media.train("sd3", data=data, output=tmp_path / "b" / "run", **options)
    assert order == ["placed", "load"]
    weights = "run/adapter/pytorch_lora_weights.safetensors"
    assert (tmp_path / "a" / weights).read_bytes() == (tmp_path / "b" / weights).read_bytes()
    assert not (tmp_path / "b" / ".run.resume.pt").exists()


def test_resident_and_streamed_train_the_same_adapter(tmp_path):
    root = _tiny(TINY["sd3"])
    data, held = _dataset(tmp_path, False)
    weights = {}
    for execution in ("resident", "streamed", "auto"):
        media.train("sd3", data=data, output=tmp_path / execution, local_model=root,
                    validation_data=held, device="cpu", size=32, steps=2, rank=4,
                    execution=execution)
        receipt = json.loads((tmp_path / execution / "receipt.json").read_text())
        assert receipt["placement"] == ("streamed" if execution == "streamed" else "resident")
        weights[execution] = (tmp_path / execution / "adapter/pytorch_lora_weights.safetensors"
                              ).read_bytes()
    assert weights["resident"] == weights["streamed"] == weights["auto"]


def test_out_of_memory_before_the_first_update_moves_to_the_next_placement():
    import torch

    from poros.diffusion.stream import train_placed

    class Net(torch.nn.Linear):
        checkpointed = False

        def enable_gradient_checkpointing(self):
            self.checkpointed = True

        def disable_gradient_checkpointing(self):
            self.checkpointed = False

    net, tries = Net(2, 2), []

    def body(manager, updated):
        tries.append(net.checkpointed)
        if len(tries) == 1:
            raise torch.OutOfMemoryError("first placement")
        return "trained"

    assert train_placed(net, torch.device("cpu"), "resident", body) == ("checkpointed", "trained")
    assert tries == [False, True] and not net.checkpointed

    def late(manager, updated):
        updated.append(0)
        raise torch.OutOfMemoryError("after an update")

    with pytest.raises(torch.OutOfMemoryError):
        train_placed(net, torch.device("cpu"), "resident", late)


def test_failed_placement_frees_its_tensors_before_the_next_one():
    import weakref

    import torch

    from poros.diffusion.stream import train_placed

    held, seen = [], []

    class Net(torch.nn.Linear):
        def to(self, *args, **kwargs):  # the fallback parks the net, then empties the cache
            seen.extend(ref() for ref in held)
            return super().to(*args, **kwargs)

    def body(manager, updated):
        if not held:
            activation = torch.ones(4)
            held.append(weakref.ref(activation))
            raise torch.OutOfMemoryError("resident")
        return "trained"

    net = Net(2, 2)
    net.enable_gradient_checkpointing = net.disable_gradient_checkpointing = lambda: None
    assert train_placed(net, torch.device("cpu"), "resident", body)[0] == "checkpointed"
    assert seen and all(t is None for t in seen)


def test_out_of_memory_while_encoding_is_not_a_data_error(tmp_path, monkeypatch):
    import torch

    from poros.diffusion import families

    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)

    def full(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(families, "_posterior", full)
    with pytest.raises(torch.OutOfMemoryError):
        media.train("sd3", data=data, output=tmp_path / "run", local_model=root, device="cpu",
                    size=32)


def test_offline_training_uses_the_cached_snapshot(tmp_path):
    # A pipeline download caches only the files it loads, not the repo's README or extras.
    repo = Path(_tiny(TINY["sd3"])).parents[1]
    hub = tmp_path / "hub"
    shutil.copytree(repo, hub / repo.name, symlinks=True)
    (snapshot,) = (hub / repo.name / "snapshots").iterdir()
    (snapshot / "README.md").unlink()
    script = ("from poros.diffusion.families import _Settings, _source; "
              "print(_source('sd3', _Settings(checkpoint='hf-internal-testing/tiny-sd3-pipe'))[0])")
    result = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True,
                            env=checkout_env({**os.environ, "HF_HUB_OFFLINE": "1",
                                              "HF_HUB_CACHE": str(hub)}))
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == str(snapshot)


def test_pipeline_index_is_checked_before_any_weights_download(tmp_path, monkeypatch):
    import huggingface_hub
    from diffusers import DiffusionPipeline
    from huggingface_hub import constants
    from huggingface_hub.errors import GatedRepoError

    from poros.diffusion.families import _Settings, _source

    snapshot = tmp_path / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({"_class_name": "QwenImagePipeline"}))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda *a, **k: str(snapshot / "model_index.json"))
    monkeypatch.setattr(DiffusionPipeline, "download",
                        lambda *a, **k: pytest.fail("downloaded before the pipeline check"))
    with pytest.raises(PorosConfigError, match="sdxl trains StableDiffusionXLPipeline"):
        _source("sdxl", _Settings(checkpoint="Qwen/Qwen-Image-2512"))

    def gated(*args, **kwargs):
        raise GatedRepoError("gated", response=SimpleNamespace(
            headers={}, status_code=401, request=None, url="", json=lambda: {}))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", gated)
    with pytest.raises(GatedRepoError):  # the CLI reports E_HUB_AUTH for it
        _source("flux1", _Settings())


def test_two_denoiser_snapshots_are_refused(tmp_path):
    from poros.diffusion.families import _Settings, _source

    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"],
        "transformer_2": ["diffusers", "WanTransformer3DModel"]}))
    with pytest.raises(PorosConfigError, match="two denoisers"):
        _source("wan-t2v", _Settings(local_model=tmp_path))


def test_a_snapshot_without_its_denoiser_folder_is_refused(tmp_path):
    from poros.diffusion.families import _Settings, _source

    (tmp_path / "model_index.json").write_text(json.dumps({
        "_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"]}))
    with pytest.raises(PorosConfigError, match="no denoiser folder"):
        _source("wan-t2v", _Settings(local_model=tmp_path))


def test_video_calls_carry_the_frame_rate():
    from poros.diffusion.families import _call, _Settings

    assert _call("ltx-video", _Settings(fps=12), "a cyclist", 2, 0)["frame_rate"] == 12
    assert "frame_rate" not in _call("sdxl", _Settings(), "a cyclist", 2, 0)


def test_streaming_keeps_the_fp32_modules_resident(tmp_path, monkeypatch):
    from poros.diffusion import stream

    root = _tiny(TINY["wan-t2v"])
    data, _ = _dataset(tmp_path, True)
    seen = {}

    def placed(net, device, execution, body, **kwargs):
        seen.update(kwargs, keep=net._keep_in_fp32_modules)
        raise KeyboardInterrupt

    monkeypatch.setattr(stream, "train_placed", placed)
    with pytest.raises(KeyboardInterrupt):
        media.train("wan-t2v", data=data, output=tmp_path / "run", local_model=root,
                    device="cpu", size=32, frames=9, execution="streamed")
    assert seen["keep"] and seen["resident_modules"] == seen["keep"]


@pytest.mark.parametrize("execution", ["resident", "streamed"])
def test_runs_on_one_base_train_what_each_trains_alone(tmp_path, execution):
    root = _tiny(TINY["sd3"])
    data, held = _dataset(tmp_path, False)
    other = tmp_path / "other.jsonl"  # a second run's own rows
    other.write_text("".join(reversed(data.read_text().splitlines(keepends=True))))
    runs = [dict(data=data, output=tmp_path / "many" / "a", validation_data=held),
            dict(data=other, output=tmp_path / "many" / "b", seed=7, learning_rate=3e-3),
            dict(data=data, output=tmp_path / "many" / "c", seed=9, rank=2)]
    shared = dict(local_model=root, device="cpu", size=32, steps=3, rank=4,
                  execution=execution)
    result = media.train("sd3", runs=runs, **shared)
    assert len(result["runs"]) == 3
    weights = "adapter/pytorch_lora_weights.safetensors"
    for i, run in enumerate(runs):
        alone = tmp_path / "alone" / str(i)
        media.train("sd3", **{**shared, **run, "output": alone})
        assert (run["output"] / weights).read_bytes() == (alone / weights).read_bytes()
        receipt = json.loads((run["output"] / "receipt.json").read_text())
        assert receipt["multi_run"]["index"] == i and receipt["placement"] == execution


def test_runs_refuse_settings_they_must_share(tmp_path):
    data, _ = _dataset(tmp_path, False)
    with pytest.raises(PorosConfigError, match="Each run sets only"):
        media.train("sd3", runs=[dict(data=data, output=tmp_path / "a", steps=3),
                                 dict(data=data, output=tmp_path / "b")], device="cpu")
    with pytest.raises(PorosConfigError, match="its own output"):
        media.train("sd3", runs=[dict(data=data, output=tmp_path / "a"),
                                 dict(data=data, output=tmp_path / "a")], device="cpu")


def test_cli_runs_and_check_print_the_plan_and_train_nothing(tmp_path):
    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)
    for name in ("a", "b"):
        (tmp_path / f"{name}.yaml").write_text(f"data: {data.name}\noutput: out/{name}\n")
    (tmp_path / "s.json").write_text(json.dumps({"local_model": root, "size": 32, "rank": 4}))
    start = ("import poros.cli.media_setup as m; m.missing = list\n"
             "from poros.cli.main import cli; cli()")
    result = subprocess.run(
        [sys.executable, "-P", "-c", start, "agents", "media", "train", "sd3",
         "--runs", "a.yaml", "b.yaml", "--settings", "s.json", "--device", "cpu",
         "--placement", "stream", "--keep-blocks", "1", "--check"],
        capture_output=True, text=True, cwd=tmp_path, stdin=subprocess.DEVNULL,
        env=checkout_env({**os.environ, "HF_HUB_OFFLINE": "1"}))
    assert result.returncode == 0, result.stderr[-2000:]
    out = json.loads(result.stdout)
    assert out["action"] == "check" and out["plan"]["runs"] == 2
    assert (out["plan"]["plan"]["placement"], out["plan"]["plan"]["keep"]) == ("streamed", 1)
    assert not (tmp_path / "out").exists()


def test_a_mapped_text_encoder_encodes_as_the_loaded_one():
    import torch
    import transformers

    from poros.diffusion.families import _mapped

    folder = Path(_tiny(TINY["wan-t2v"])) / "text_encoder"  # fp32 files
    ids = torch.randint(0, 50, (1, 7))
    for dtype in (torch.float32, torch.bfloat16):  # as stored, and cast layer by layer
        loaded = transformers.T5EncoderModel.from_pretrained(folder, dtype=dtype).eval()
        mapped = _mapped(folder, "T5EncoderModel", dtype, torch.device("cpu"))
        with torch.no_grad():
            assert torch.equal(loaded(ids)[0], mapped(ids)[0])


@pytest.mark.parametrize("family", ["sd3", "wan-t2v"])
def test_the_ssd_store_trains_the_same_adapter_and_is_reused(tmp_path, family, monkeypatch):
    from poros.sss import dense
    from poros.sss.source import RamSource

    # the store's reader over the committed file in host memory: the same bytes the SSD reader
    # gives, without CUDA
    real = dense.DenseStore.__init__
    monkeypatch.setattr(dense.DenseStore, "__init__", lambda self, path, **kw: real(
        self, path, source_factory=RamSource.from_sss))
    commit, built = dense.DenseStore.commit, []
    monkeypatch.setattr(dense.DenseStore, "commit", lambda self, *a: (built.append(1),
                                                                      commit(self, *a))[1])
    root = _tiny(TINY[family])
    video = FAMILIES[family].media == "video"
    data, held = _dataset(tmp_path, video)
    common = dict(local_model=root, validation_data=held, device="cpu", size=32, steps=2, rank=4,
                  **({"frames": 9} if video else {}))
    weights = {}
    for run, execution in (("ram", "streamed"), ("build", "ssd"), ("reuse", "ssd")):
        media.train(family, data=data, output=tmp_path / run, execution=execution,
                    store_path=tmp_path / "store", **common)
        receipt = json.loads((tmp_path / run / "receipt.json").read_text())
        assert receipt["placement"] == ("ssd" if execution == "ssd" else "streamed")
        weights[run] = next((tmp_path / run / "adapter").glob("*.safetensors")).read_bytes()
    assert weights["ram"] == weights["build"] == weights["reuse"]
    assert len(list((tmp_path / "store").glob("*.dense.sss"))) == 1 and built == [1]


def test_the_ssd_store_loads_the_rest_as_a_full_load_does(tmp_path):
    import torch

    from poros.diffusion.families import _denoiser, _ssd_denoiser

    root = Path(_tiny(TINY["wan-t2v"]))  # rotary buffers, fp32-kept norms
    full = _denoiser(root, torch.bfloat16)
    net, store = _ssd_denoiser(root, torch.bfloat16, tmp_path, None)
    store.close()
    ours = dict(net.named_parameters()) | dict(net.named_buffers())
    for name, t in [*full.named_parameters(), *full.named_buffers()]:
        mine = ours[name]
        if store.view(mine) is not None:  # in the store: compared by the training tests
            continue
        assert mine.dtype == t.dtype and torch.equal(mine, t), name


def test_host_ram_picks_the_ssd_store_or_refuses_with_what_it_needs(monkeypatch):
    import psutil

    from poros.diffusion.families import HOST_BASE, SSD_RING, _host_ram, _Settings

    def free(n):
        monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=n))

    weights = 10 * 2**30
    free(HOST_BASE + weights)
    assert _host_ram("wan-t2v", _Settings(), weights) == "auto"
    free(HOST_BASE + SSD_RING)  # the denoiser cannot sit in RAM: its blocks go to a store
    assert _host_ram("wan-t2v", _Settings(), weights) == "ssd"
    with pytest.raises(PorosConfigError, match=r"needs about 14\.0 GB of free host RAM to hold "
                                               r"its 10\.7 GB denoiser") as said:
        _host_ram("wan-t2v", _Settings(execution="streamed"), weights)
    assert "--placement ssd" in said.value.info.remediation
    free(HOST_BASE)
    with pytest.raises(PorosConfigError, match=r"needs about 7\.5 GB .* SSD store; 3\.2 GB"):
        _host_ram("wan-t2v", _Settings(), weights)


def test_the_default_size_is_the_checkpoints_own(tmp_path):
    """PixArt-Sigma 1024-MS renders garbled blocks at 512: the default size is the one its
    transformer config states (sample size times the VAE's downscale), else 512."""
    from poros.diffusion.families import _native_size

    def snapshot(name, transformer, vae):
        root = tmp_path / name
        for part, config in (("transformer", transformer), ("vae", vae)):
            (root / part).mkdir(parents=True)
            (root / part / "config.json").write_text(json.dumps(config))
        return root

    kl = {"block_out_channels": [128, 256, 512, 512]}  # 8x down
    assert _native_size(snapshot("pixart", {"sample_size": 128}, kl)) == 1024
    assert _native_size(snapshot("sana", {"sample_size": 32},  # DC-AE, 32x down
                                 {"encoder_block_out_channels": [1] * 6})) == 1024
    assert _native_size(snapshot("sana512", {"sample_size": 16},
                                 {"encoder_block_out_channels": [1] * 6})) == 512
    assert _native_size(snapshot("flux", {}, kl)) == 512  # trained at several sizes
    assert _native_size(tmp_path / "unet-only") == 512

    root = _tiny(TINY["pixart-sigma"])
    data, _ = _dataset(tmp_path, False)
    media.train("pixart-sigma", data=data, output=tmp_path / "run", local_model=root,
                device="cpu", steps=1, rank=4)
    recipe = json.loads((tmp_path / "run" / "adapter" / "recipe.json").read_text())
    assert recipe["settings"]["size"] == _native_size(Path(root))  # and sampling reads it there


def test_a_unet_defaults_to_its_own_size_and_an_explicit_size_wins(tmp_path):
    """SDXL renders a coloured band at 512: a UNet's config states its size as a transformer's
    does (SDXL 1024, Stable Diffusion 1.5 512). The check and the plan's probe use it."""
    from poros.diffusion.families import _native_size

    kl = {"block_out_channels": [128, 256, 512, 512]}  # 8x down
    for name, sample, size in (("sdxl", 128, 1024), ("sd15", 64, 512)):
        for part, config in (("unet", {"sample_size": sample}), ("vae", kl)):
            (tmp_path / name / part).mkdir(parents=True)
            (tmp_path / name / part / "config.json").write_text(json.dumps(config))
        assert _native_size(tmp_path / name) == size

    root = _tiny(TINY["sdxl"])  # sample size 32, 2x down
    data, _ = _dataset(tmp_path, False)
    assert media.train("sdxl", data=data, output=tmp_path / "a", local_model=root,
                       device="cpu", rank=4, check=True)["size"] == _native_size(Path(root)) == 64
    assert media.train("sdxl", data=data, output=tmp_path / "b", local_model=root,
                       device="cpu", rank=4, size=32, check=True)["size"] == 32


def _fp16_only(root, folder):
    """A copy of a snapshot whose components ship only fp16-variant weights, as community
    checkpoints such as RunDiffusion/Juggernaut-XL-v9 do."""
    shutil.copytree(root, folder)
    for path in folder.glob("*/*.safetensors"):
        path.rename(path.with_name(path.name.replace(".safetensors", ".fp16.safetensors")))
    return folder


def test_a_checkpoint_with_only_fp16_weights_trains_and_renders(tmp_path):
    from poros.diffusion.families import _local_variant, _variant

    root = _fp16_only(Path(_tiny(TINY["sd3"])), tmp_path / "fp16")
    assert _local_variant(root) == "fp16"
    index = {"unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
             "tokenizer": ["transformers", "CLIPTokenizer"]}
    assert _variant(["unet/diffusion_pytorch_model.safetensors", "vae/x.json",
                     "vae/diffusion_pytorch_model.fp16.safetensors"], index) == "fp16"
    assert _variant(["unet/diffusion_pytorch_model.safetensors",
                     "unet/diffusion_pytorch_model.fp16.safetensors",
                     "extra/model.fp16.safetensors"], index) is None  # defaults load as before
    data, _ = _dataset(tmp_path, False)
    media.train("sd3", data=data, output=tmp_path / "run", local_model=root, device="cpu",
                size=32, steps=1, rank=4)
    kind = media.sample(tmp_path / "run", prompt="a red cube", output=tmp_path / "a.png",
                        steps=1, seed=1, device="cpu")
    assert kind == "image" and (tmp_path / "a.png").stat().st_size


def test_the_download_size_counts_the_variant_files_that_will_download(tmp_path, monkeypatch):
    """Juggernaut-XL-v9 ships each component in fp16 alone: the count and the download take that
    variant. Before, the count was its 3 MB of configs and the load failed."""
    import diffusers.pipelines.pipeline_utils as pipeline_utils
    import huggingface_hub
    from diffusers import DiffusionPipeline
    from huggingface_hub import constants

    from poros.diffusion.families import _Settings, _source

    snapshot = tmp_path / "snapshots" / "abc123"
    (snapshot / "unet").mkdir(parents=True)
    (snapshot / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionXLPipeline", "unet": ["diffusers", "UNet2DConditionModel"],
        "text_encoder": ["transformers", "CLIPTextModel"], "tokenizer": ["transformers", "x"]}))
    files = {"model_index.json": 1, "unet/config.json": 2, "tokenizer/vocab.json": 3,
             "unet/diffusion_pytorch_model.fp16.safetensors": 5000,
             "text_encoder/model.fp16.safetensors": 250,
             "Juggernaut-XL_v9.safetensors": 7000}  # a single-file copy the pipeline never reads
    asked = []

    def listing(repo, revision=None, dry_run=False, allow_patterns=None, **kwargs):
        assert dry_run, "downloaded"
        return [SimpleNamespace(filename=n, file_size=b, will_download=True)
                for n, b in files.items() if allow_patterns is None or n in allow_patterns]

    def download(cls, repo, revision=None, variant=None, **kwargs):  # Diffusers' own choice
        asked.append(variant)
        weights = [n for n in files if n.endswith(f".{variant}.safetensors")] if variant else []
        return pipeline_utils.snapshot_download(repo, revision=revision, allow_patterns=[
            *weights, *(n for n in files if not n.endswith(".safetensors"))])

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, name, **k: str(snapshot / name))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", listing)
    monkeypatch.setattr(pipeline_utils, "snapshot_download", listing)
    monkeypatch.setattr(DiffusionPipeline, "download", classmethod(download))
    _, revision, pending = _source("sdxl", _Settings(checkpoint="community/xl"), fetch=False)
    assert (revision, pending, asked) == ("abc123", 1 + 2 + 3 + 5000 + 250, ["fp16"])


def test_a_base_render_is_the_stock_pipelines_for_the_same_seed(tmp_path):
    """The encode pass runs the pipeline up to its denoiser, which draws the starting noise: it
    drew from the render's generator, so --seed 7 rendered the seed's second draw. HunyuanVideo
    at 256 px renders a flat texture for most draws, the stock one too; seed 7's first is a can."""
    import numpy as np
    import torch
    from diffusers import StableDiffusion3Pipeline
    from PIL import Image

    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)
    media.train("sd3", data=data, output=tmp_path / "run", local_model=root, device="cpu",
                size=32, steps=1, rank=4)
    media.sample(tmp_path / "run", prompt="a red cube", output=tmp_path / "ours.png", steps=2,
                 seed=7, device="cpu", base=True)
    stock = StableDiffusion3Pipeline.from_pretrained(root)(
        "a red cube", height=32, width=32, num_inference_steps=2,
        generator=torch.Generator("cpu").manual_seed(7)).images[0]
    ours = np.asarray(Image.open(tmp_path / "ours.png"), dtype=int)
    assert np.abs(ours - np.asarray(stock, dtype=int)).max() <= 1


def test_one_run_given_as_runs_returns_the_runs_list(tmp_path):
    """`poros media train sdxl --runs one.yaml` read result["runs"] after publishing: one run
    passed as runs comes back as a list of one (PR 9 review)."""
    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)
    result = media.train("sd3", runs=[dict(data=data, output=tmp_path / "a")], local_model=root,
                         device="cpu", size=32, steps=1, rank=4)
    assert len(result["runs"]) == 1 and "loss" in result["runs"][0]


def test_the_ssd_store_takes_one_weight_variant_of_a_full_snapshot(tmp_path):
    """A complete local snapshot holds the default and the .fp16 denoiser files: the store is
    built from the ones a full load takes, not both (overlapping writes, PR 9 review)."""
    import torch

    from poros.diffusion.families import _ssd_denoiser

    root = tmp_path / "both"
    shutil.copytree(_tiny(TINY["sd3"]), root, symlinks=False)
    for path in (root / "transformer").glob("*.safetensors"):
        shutil.copy(path, path.with_name(path.name.replace(".safetensors", ".fp16.safetensors")))
    net, store = _ssd_denoiser(root, torch.bfloat16, tmp_path / "store", None)
    store.close()


def test_a_resume_is_not_refused_for_another_placement(tmp_path, monkeypatch):
    """On CUDA the free host RAM at launch can move execution from auto to ssd: the placement
    changes where blocks live, not what trains, so a resume point does not hold it against a
    retry (PR 9 review). Shown here with two placements set by hand."""
    from poros.diffusion import families

    root = _tiny(TINY["sd3"])
    data, _ = _dataset(tmp_path, False)
    options = dict(local_model=root, device="cpu", size=32, steps=4, rank=4, checkpoint_every=2)
    media.train("sd3", data=data, output=tmp_path / "a" / "run", **options)
    loss = families._loss

    def stop_at_step_three(net, objective, sched, row, seed, device):
        if seed == 42 + 3 + 1:
            raise KeyboardInterrupt
        return loss(net, objective, sched, row, seed, device)

    monkeypatch.setattr(families, "_loss", stop_at_step_three)
    with pytest.raises(KeyboardInterrupt):
        media.train("sd3", data=data, output=tmp_path / "b" / "run", execution="streamed",
                    **options)
    monkeypatch.setattr(families, "_loss", loss)
    media.train("sd3", data=data, output=tmp_path / "b" / "run", **options)
    weights = "run/adapter/pytorch_lora_weights.safetensors"
    assert (tmp_path / "a" / weights).read_bytes() == (tmp_path / "b" / weights).read_bytes()
