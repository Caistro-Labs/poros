"""One install: a media command installs what it needs once, before it runs, after one yes."""

import json
import os
import sys
from pathlib import Path

import pytest
import typer

from poros import media_env
from poros.cli import contract, media_setup
from poros.cli.commands import update

REPO = Path(__file__).resolve().parents[2]


def test_one_media_set_and_the_extra_is_it():
    import tomllib

    extras = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
        "optional-dependencies"]
    assert "voice" not in extras  # F5-TTS's packages are in the one set
    said = media_setup.requirements()
    assert said == extras["media"]
    assert {"diffusers==0.38.0", "vocos==0.1.0", "torchdiffeq==0.2.5"} <= set(said)


def test_what_is_missing_is_read_from_the_installed_versions(monkeypatch):
    from importlib import metadata

    have = {"diffusers": "0.38.0", "torchaudio": "2.11.1+cpu", "imageio": "2.37.0"}

    def version(name):
        if name in have:
            return have[name]
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", version)
    monkeypatch.setattr(metadata, "requires", lambda name: ['imageio-ffmpeg; extra == "ffmpeg"'])
    monkeypatch.setattr(media_setup, "requirements",
                        lambda: ["diffusers==0.38.0", "torchaudio>=2.10", "vocos==0.1.0",
                                 "imageio[ffmpeg]>=2.34"])
    assert media_setup.missing() == ["vocos==0.1.0", "imageio[ffmpeg]>=2.34"]
    have["diffusers"] = "0.37.0"
    assert media_setup.missing()[0] == "diffusers==0.38.0"


@pytest.mark.parametrize(("by", "head"), [
    ("pip", [sys.executable, "-P", "-m", "pip", "install"]),
    ("uv", ["uv", "pip", "install", "--python", sys.executable]),
    ("uv tool", ["uv", "pip", "install", "--python", sys.executable]),
    ("pipx", ["pipx", "runpip", "poros-train", "install"]),
])
def test_it_installs_the_way_poros_was_installed(monkeypatch, by, head):
    monkeypatch.setattr(update, "_installed_by", lambda: by)
    monkeypatch.setattr(media_setup, "_held", lambda: (["torch==2.14.1"], None))
    assert media_setup.install_argv(["vocos==0.1.0"]) == [*head, "vocos==0.1.0", "torch==2.14.1"]


@pytest.mark.parametrize(("torch", "held", "index"), [
    ("2.14.1", "torch==2.14.1", None),
    ("2.14.1+cpu", "torch==2.14.1", "https://download.pytorch.org/whl/cpu"),
    ("2.9.0+cu126", "torch==2.9.0", "https://download.pytorch.org/whl/cu126"),
])
def test_torch_stays_and_its_build_brings_torchaudio_of_the_same_build(monkeypatch, torch, held,
                                                                       index):
    from importlib import metadata

    monkeypatch.setattr(metadata, "version", lambda name: torch)
    monkeypatch.setattr(update, "_installed_by", lambda: "pip")
    argv = media_setup.install_argv(["torchaudio>=2.10"])
    assert argv[-2:] == ["torchaudio>=2.10", held]
    assert (argv[argv.index("--extra-index-url") + 1] if index else "--extra-index-url" not in
            argv) == (index or True)
    monkeypatch.setattr(update, "_installed_by", lambda: "uv")
    argv = media_setup.install_argv(["torchaudio>=2.10"])
    assert ("unsafe-best-match" in argv) == bool(index)  # newest of each, as pip picks


def test_the_retry_adds_yes_before_a_stages_own_arguments(monkeypatch):
    monkeypatch.setattr(contract, "_argv", ["media", "lab", "run", "flux", "prepare", "--json",
                                            "--", "--steps", "2"])
    assert media_setup.again() == "poros media lab run flux prepare --yes -- --steps 2"
    monkeypatch.setenv("POROS_AGENT", "1")
    monkeypatch.setattr(contract, "_argv", ["media", "train", "flux", "--data", "a b.jsonl",
                                            "-o", "run", "--json"])
    assert media_setup.again() == ("poros agents media train flux --data 'a b.jsonl' -o run "
                                   "--yes")


def _missing(monkeypatch, names=("vocos==0.1.0",)):
    left = list(names)
    monkeypatch.setattr(media_setup, "missing", lambda: list(left))
    monkeypatch.setattr(media_env, "chosen", lambda interpreter=None: "/vox/python")
    monkeypatch.setattr(media_setup, "_loads", lambda: "")
    return left


def test_an_agent_gets_the_question_with_the_command_to_run(monkeypatch, capsys):
    _missing(monkeypatch)
    monkeypatch.setenv("POROS_AGENT", "1")
    monkeypatch.setattr(contract, "_argv", ["media", "train", "flux", "--data", "m.jsonl", "-o",
                                            "run", "--json"])
    monkeypatch.setattr(update, "stream", lambda *a: pytest.fail("installed without a yes"))
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        media_setup.ensure(False, "Training")
    assert stop.value.exit_code == 2
    said = json.loads(capsys.readouterr().out)
    assert said["schema"] == "poros.needs_input.v1" and said["verb"] == "media"
    choice = said["questions"][0]["choices"][0]
    assert choice["command"] == "poros agents media train flux --data m.jsonl -o run --yes"
    assert "vocos" in said["questions"][0]["prompt"]


def test_one_question_covers_the_install_and_the_download_with_their_sizes(monkeypatch, capsys):
    """A first training run: the packages and the model's weights in one question, one --yes."""
    from poros import media
    from poros.cli.commands import media as cli

    _missing(monkeypatch)
    counted = []
    monkeypatch.setattr(media, "download_bytes",
                        lambda model_id, **kw: counted.append(model_id) or 13_900_000_000)
    monkeypatch.setenv("POROS_AGENT", "1")
    monkeypatch.setattr(contract, "_argv", ["media", "train", "sdxl", "--data", "m.jsonl", "-o",
                                            "run", "--json"])
    monkeypatch.setattr(update, "stream", lambda *a: pytest.fail("installed without a yes"))
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        cli._ready(False, "Training", "sdxl", None, "cuda", ("sdxl", {}))
    assert stop.value.exit_code == 2
    said = json.loads(capsys.readouterr().out)
    (ask,) = said["questions"]
    assert "vocos" in ask["prompt"] and "130 MB" in ask["prompt"]
    assert "sdxl's weights (13.9 GB to download" in ask["prompt"]
    (choice,) = ask["choices"]
    assert choice["value"] == "--yes"
    assert choice["command"] == "poros agents media train sdxl --data m.jsonl -o run --yes"
    left = _missing(monkeypatch)  # the yes: installed once, the size not even counted again
    monkeypatch.setattr(update, "stream", lambda argv, title: left.clear() or 0)
    counted.clear()
    cli._ready(True, "Training", "sdxl", None, "cuda", ("sdxl", {}))
    assert not left and not counted
    with pytest.raises(typer.Exit):  # installed, weights not on disk: the download alone
        cli._ready(False, "Training", "sdxl", None, "cuda", ("sdxl", {}))
    (ask,) = json.loads(capsys.readouterr().out)["questions"]
    assert ask["id"] == "download" and "packages" not in ask["prompt"]
    monkeypatch.setattr(media, "download_bytes", lambda model_id, **kw: 0)
    cli._ready(False, "Training", "sdxl", None, "cuda", ("sdxl", {}))  # all here: no question


def test_a_download_past_the_free_disk_is_refused_before_the_question(monkeypatch, capsys):
    """14.2 GB to fetch and 8.6 GB free: E_DISK with both sizes and the folder, never a yes."""
    import shutil
    from collections import namedtuple

    from poros import media

    monkeypatch.setattr(media_setup, "missing", lambda: [])
    monkeypatch.setattr(media, "download_bytes", lambda model_id, **kw: 14_200_000_000)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**12, 10**12, 8_600_000_000))
    monkeypatch.setenv("POROS_AGENT", "1")
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        media_setup.ensure(False, "Training", download=("stabilityai/sdxl", {}))
    said = json.loads(capsys.readouterr().out)
    assert stop.value.exit_code == 5 and said["error"]["code"] == "E_DISK", said
    words = said["error"]["message"]
    assert "14.2 GB download and 8.6 GB is free at the Hugging Face cache (" in words, words


def test_a_pipe_is_told_to_say_yes_and_nothing_installs(monkeypatch, capsys):
    _missing(monkeypatch)
    monkeypatch.delenv("POROS_AGENT", raising=False)
    monkeypatch.setattr(contract, "_argv", ["media", "sample", "run", "--prompt", "hi", "-o",
                                            "a.png", "--json"])
    monkeypatch.setattr(update, "stream", lambda *a: pytest.fail("installed without a yes"))
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        media_setup.ensure(False, "Sampling")
    assert stop.value.exit_code == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "E_CONFIRM_REQUIRED" and error["hint"].endswith("a.png --yes")


def test_yes_installs_once_then_runs(monkeypatch):
    left = _missing(monkeypatch)
    ran = []

    def stream(argv, title):
        ran.append(argv)
        left.clear()  # installed
        return 0

    monkeypatch.setattr(update, "stream", stream)
    media_setup.ensure(True, "Training")
    assert len(ran) == 1 and "vocos==0.1.0" in ran[0]
    media_setup.ensure(True, "Training")  # nothing missing now: nothing runs
    assert len(ran) == 1


def test_a_failed_install_names_the_command(monkeypatch, capsys):
    _missing(monkeypatch)
    monkeypatch.setattr(update, "stream", lambda argv, title: 1)
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        media_setup.ensure(True)
    assert stop.value.exit_code == 5
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "E_DEPS" and "vocos==0.1.0" in error["hint"]


def test_packages_that_install_but_do_not_load_are_refused(monkeypatch, capsys):
    left = _missing(monkeypatch)
    monkeypatch.setattr(update, "stream", lambda argv, title: left.clear() or 0)
    monkeypatch.setattr(media_setup, "_loads", lambda: "OSError: libcudart.so.13: cannot open")
    contract.force_json()
    with pytest.raises(typer.Exit) as stop:
        media_setup.ensure(True)
    assert stop.value.exit_code == 5
    assert "libcudart" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_nothing_missing_asks_nothing(monkeypatch):
    _missing(monkeypatch, ())
    monkeypatch.setattr(update, "stream", lambda *a: pytest.fail("installed"))
    media_setup.ensure(False)


def test_voxcpm2_gets_its_own_environment_once(monkeypatch, tmp_path):
    monkeypatch.setenv("POROS_HOME", str(tmp_path))
    monkeypatch.delenv("POROS_VOXCPM_PYTHON", raising=False)
    monkeypatch.setattr(media_env.importlib.util, "find_spec", lambda name: None)
    assert media_env.chosen() is None and not media_env.ready()
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        python = Path(argv[2]) / "vox-env" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.touch()
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(media_env.subprocess, "run", run)
    made = media_env.python()
    assert calls[0][0] == "bash" and calls[0][1].endswith("install_voxcpm2.sh")
    assert Path(calls[0][2]) == tmp_path / "media" / "voxcpm2"
    assert made == str(tmp_path / "media" / "voxcpm2" / "vox-env" / "bin" / "python")
    assert media_env.ready() and media_env.python() == made and len(calls) == 1
    monkeypatch.setenv("POROS_VOXCPM_PYTHON", "/elsewhere/python")
    assert media_env.chosen() == "/elsewhere/python"


def test_a_voxcpm2_run_on_a_macs_gpu_makes_no_environment(monkeypatch):
    """VoxCPM2 is refused on a Mac's GPU once its data checks pass: no environment is made first."""
    torch = pytest.importorskip("torch")
    from poros.cli.commands import media

    made = []
    monkeypatch.setattr(media_setup, "ensure", lambda yes, what, voxcpm, download:
                        made.append((voxcpm, download)))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for device in ("cuda", "mps", "cpu", None):
        media._ready(True, "Training", "voxcpm2", None, device, ("voxcpm2", {}))
    assert made == [(False, None), (False, None), (True, ("voxcpm2", {})),
                    (True, ("voxcpm2", {}))]


def test_a_failed_voxcpm2_environment_is_made_again_next_time(monkeypatch, tmp_path):
    from poros.core.errors import PorosConfigError

    monkeypatch.setenv("POROS_HOME", str(tmp_path))
    monkeypatch.delenv("POROS_VOXCPM_PYTHON", raising=False)
    monkeypatch.setattr(media_env.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(media_env.subprocess, "run",
                        lambda argv, **kw: type("Done", (), {"returncode": 1})())
    with pytest.raises(PorosConfigError, match="failed"):
        media_env.create()
    assert not media_env.ready()


def test_the_voxcpm2_trainer_runs_in_the_environment_poros_made(monkeypatch, tmp_path):
    from poros.diffusion import direct_vox

    monkeypatch.setattr(media_env, "python", lambda interpreter=None: "/made/vox/python")
    seen = []

    def run(argv, **kw):
        seen.append(argv)
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(direct_vox.subprocess, "run", run)
    direct_vox._worker({"phase": "train"}, tmp_path, None)
    assert seen[0][0] == "/made/vox/python"


def test_the_installer_runs_without_pip_in_the_parent():
    script = (REPO / "scripts/media_voice_qualification/install_voxcpm2.sh").read_text()
    assert 'uv pip install --python "$py" pip' in script
    assert os.access(REPO / "scripts/media_voice_qualification/install_voxcpm2.sh", os.R_OK)
