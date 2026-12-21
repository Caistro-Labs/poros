"""Compatibility at the public entry points and the subprocess argument boundary."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from poros import media as sdk
from poros.cli import media
from poros.cli.context import Context
from poros.diffusion.qualification import RECIPES
from tests.conftest import checkout_env


def call(*args):
    return subprocess.run(
        [sys.executable, "-P", "-m", "poros.cli.main", *args],
        capture_output=True, text=True, stdin=subprocess.DEVNULL,
        env=checkout_env({**os.environ, "HF_HUB_OFFLINE": "1"}),
    )


@pytest.mark.parametrize("kind", ["audio", "visual"])
def test_both_catalogs_cover_the_trainers(kind):
    human = call("media", "models", kind, "--json")
    agent = call("agents", "media", "models", kind)
    assert human.returncode == agent.returncode == 0
    result = json.loads(agent.stdout)
    assert result == json.loads(human.stdout)
    assert result["schema"] == "poros.media-models.v1"
    items = sdk.models(kind)
    assert result["adapters"] == {m.id: m.base for m in items if m.workflow == "adapter"}
    assert {m.id for m in sdk.models() if m.stages} == set(RECIPES) - {"kernels"}
    assert result["lab"] == {m.id: list(m.stages) for m in items if m.stages}


def test_every_media_model_lists_once_and_a_model_id_shows_its_own():
    every = json.loads(call("agents", "media", "models").stdout)
    assert every["modality"] is None and {"flux", "f5-tts"} <= set(every["adapters"])
    one = json.loads(call("agents", "media", "models", "flux").stdout)
    assert one["modality"] == "visual" and list(one["adapters"]) == ["flux"]
    for argv in (("media", "models", "no-such-model", "--json"),
                 ("media", "models", "audio", "flux", "--json")):
        result = call(*argv)
        assert result.returncode == 2 and json.loads(result.stdout)["error"]["code"] == "E_USAGE"


@pytest.mark.parametrize("model", ["voxcpm2", "flux", "wan", "ltx-2"])
def test_direct_train_is_an_ordinary_agent_command(model):
    from poros.cli import media_cards

    catalog = media.catalog(media.kind_of(model))
    assert model in catalog.adapters
    items = media_cards.model_list(catalog).items
    assert sum(item.actions[0][2][-1] == model for item in items) == 1
    result = call("agents", "media", "train", model, "--data", "absent.jsonl", "-o", "unused")
    assert result.returncode == 6
    error = json.loads(result.stdout)["error"]
    assert "Manifest" in error["message"] and error["code"] == "E_DATASET_NOT_FOUND"


@pytest.mark.parametrize("model", ["sd15", "musicgen-small"])
def test_recipe_models_train_by_their_id(model, tmp_path):
    result = call("agents", "media", "train", model, "--data", str(tmp_path / "absent.jsonl"),
                  "-o", str(tmp_path / "run"), "--device", "cpu")
    error = json.loads(result.stdout)["error"]  # read as a model, not as a recipe file
    assert error["code"].startswith("E_DATASET") and "Cannot read" not in error["message"]


def test_routed_json_flag_is_never_an_option_value(tmp_path):
    result = subprocess.run(
        [sys.executable, "-P", "-m", "poros.cli.main", "agents", "media", "train", "sdxl",
         "--data", "absent.jsonl", "-o"], capture_output=True, text=True, cwd=tmp_path,
        stdin=subprocess.DEVNULL, env=checkout_env({**os.environ, "HF_HUB_OFFLINE": "1"}))
    assert json.loads(result.stdout)["error"]["code"] == "E_USAGE"
    assert not (tmp_path / "--json").exists()


def test_agent_usage_names_the_media_flags():
    from poros.cli.verbs.agents import COMMANDS

    for name, flags in {
        "media train": ("--settings", "--placement", "--keep-blocks", "--prefetch",
                        "--vram-budget", "--runs", "--check", "--yes", "--local-model"),
        "media sample": ("--base", "--reference-audio", "--reference-text", "--first-frame",
                         "--direction", "--yes"),
    }.items():
        assert all(flag in COMMANDS[name][0] for flag in flags), name


def test_media_lives_under_one_command():
    """`poros media` is the media command: no `diffusion`, no `train audio|visual`, no
    `models audio|visual`, no `agents model list audio`."""
    from poros.cli import registry
    from poros.cli.verbs.agents import COMMANDS

    assert registry.by_name("diffusion") is None and registry.by_name("media").agent
    assert not any(name.startswith("diffusion") for name in COMMANDS)
    assert call("diffusion", "lab", "list", "--json").returncode == 2
    for argv in (("--json", "train", "visual", "flux", "-o", "x"), ("--json", "models", "audio")):
        result = call(*argv)
        assert result.returncode != 0 or json.loads(result.stdout)["schema"] != (
            "poros.media-models.v1")
    listed = json.loads(call("agents", "model", "list", "audio").stdout)
    assert listed["schema"] == "poros.models.v1" and listed["models"] == []


def test_llm_alias_preserves_agent_filter_and_legacy_config():
    assert call("agents", "model", "list", "llm").stdout == call("agents", "model", "list").stdout
    assert json.loads(call("agents", "model", "list", "qwen").stdout)["schema"] == "poros.models.v1"
    result = call("train", "absent.yaml", "--json")
    assert result.returncode != 0 and "absent.yaml" in json.loads(result.stdout)["error"]["message"]


@pytest.mark.parametrize("args", [
    ("agents", "media", "lab", "run", "wan", "no-such-stage"),
    ("--json", "media", "models", "visual", "wan", "streamed"),
])
def test_invalid_command_refuses_before_execution(args):
    result = call(*args)
    assert result.returncode in (2, 3)
    assert json.loads(result.stdout)["error"]["code"] in ("E_USAGE", "E_CONFIG")


def test_child_argv_exit_code_and_json_boundary(tmp_path):
    # A real subprocess with a stand-in interpreter verifies argv and fd routing without torch.
    interpreter = tmp_path / "python with spaces"
    interpreter.write_text(
        f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\nsys.exit(17)\n"
    )
    interpreter.chmod(0o755)
    payload = ["--json", "-f", "table", "--help", "path with spaces"]
    for prefix in (["--json", "media", "lab", "run"], ["agents", "-f", "json", "media", "lab",
                                                       "run"]):
        result = call(*prefix, "wan", "prepare", "--python", str(interpreter), "--", *payload)
        assert result.returncode == 17
        assert json.loads(result.stdout)["exit_code"] == 17
        assert json.loads(result.stderr)[1:] == ["wan", "prepare", *payload]


def test_the_picker_chooses_trains_then_samples(monkeypatch, tmp_path):
    context = Context(cwd=tmp_path, fixed_interactive=True)
    (tmp_path / "speech.jsonl").write_text("{}\n")
    (tmp_path / "ref.wav").write_bytes(b"")
    from poros.cli.media_cards import ModelPicker
    from poros.cli.ui import sheet

    def choose(listing):
        picker = ModelPicker(listing)
        assert picker.key("char", "1") == "go"  # Audio, then its first model: F5-TTS
        return picker.argv

    def configure(form):
        card = sheet.Sheet(form)
        if form.tag == "media-train":
            assert not card.view.ready
            assert card.key("enter") is None
            assert card.view.ready and card.view.go == "Start training"
            assert card.key("enter") == "go"
        else:
            assert form.tag == "media-sample" and not card.view.ready
            form.values.update({"--prompt": "A new line.", "--reference-audio": "ref.wav",
                                "--reference-text": "Its words."})
            assert sheet.Sheet(form).view.ready
        return form.values

    ran = []
    monkeypatch.setattr(media, "_choose", choose)
    monkeypatch.setattr(sheet, "run", configure)
    monkeypatch.setattr(media, "_run", lambda argv: ran.append(argv) or 0)
    assert media.pick(context) == 0
    train, render = ran
    assert train[:5] == ["media", "train", "f5-tts", "--data", "speech.jsonl"]
    assert train[5] == "-o" and train[6].startswith("f5-tts-")
    assert render[:3] == ["media", "sample", train[6]] and "--reference-audio" in render
    assert render[render.index("-o") + 1] == "f5-tts-sample.wav"
    ran.clear()
    monkeypatch.setattr(media, "_run", lambda argv: ran.append(argv) or 1)
    assert media.pick(context) == 1 and len(ran) == 1  # a failed run asks for no sample
    monkeypatch.setattr(media, "_choose", lambda listing: None)
    assert media.pick(context) == 130


def test_the_picker_offers_a_transcription_after_speech_recognition(tmp_path):
    from poros.cli import media_cards
    from poros.cli.ui import sheet

    form = media_cards.sample_form(Context(cwd=tmp_path), "whisper", "runs/asr")
    assert not sheet.Sheet(form).view.ready
    (tmp_path / "take.wav").touch()
    form.values["audio"] = "take.wav"
    view = sheet.Sheet(form).view
    assert view.ready and view.go == "Transcribe" and "media transcribe runs/asr take.wav" in (
        view.command)


def test_bare_media_without_a_terminal_shows_its_help():
    result = call("media")
    assert result.returncode == 0
    for word in ("train", "sample", "transcribe", "repair", "lab", "models"):
        assert word in result.stdout


def test_voice_extra_uses_vendored_f5(monkeypatch):
    from poros import diffusion
    from poros.media import _runtime

    marker = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "diffusers", marker)
    monkeypatch.setitem(sys.modules, "vocos", marker)
    monkeypatch.setitem(sys.modules, "f5_tts", None)
    monkeypatch.setattr(diffusion, "run", marker, raising=False)
    assert _runtime("voice") is marker


def test_search_screen_and_missing_manifest(tmp_path):
    from poros.cli import media_cards
    from poros.cli.ui import sheet
    from poros.cli.ui.text import plain

    listing = media_cards.model_list(media.catalog("visual"))
    picker = media_cards.ModelPicker(listing)
    for ch in "qwen":
        picker.key("char", ch)
    assert [item.actions[0][2] for item in picker.shown()] == [["media", "visual", "qwen-image"]]
    for w in (38, 70, 100):
        lines = [plain(line) for line in picker.render(w)]
        assert any("Qwen-Image" in line for line in lines)
    ctx = Context(cwd=tmp_path)
    form = media_cards.adapter_form(ctx, "audio", "f5-tts", "voice")
    form.values.update({"--data": "absent.jsonl"})
    assert not sheet.Sheet(form).view.ready
    (tmp_path / "voice take.jsonl").touch()
    form.values.update({"--data": "voice take.jsonl", "-o": "."})
    assert not sheet.Sheet(form).view.ready
    form.values["-o"] = "my voice"
    assert "'my voice'" in sheet.Sheet(form).view.command


def test_a_check_before_the_download_says_so(monkeypatch, tmp_path):
    """`poros media train sdxl --check` with the weights not on disk yet: the plan needs a probe
    of them, so the check says what training would fetch instead of crashing (Mac, Dec 18)."""
    from typer.testing import CliRunner

    from poros.cli.commands import media as cmd

    (tmp_path / "d.jsonl").write_text("{}\n")
    monkeypatch.setattr(cmd, "_ready", lambda *a, **k: None)
    monkeypatch.setattr(sdk, "train", lambda *a, **k: {
        "plan": None, "download_bytes": 6_938_000_000, "execution": "auto",
        "denoiser_bytes": 5_135_000_000, "runs": 1,
        "reason": "the weights are not downloaded yet; a probe needs them"})
    said = CliRunner().invoke(cmd.media_app, ["train", "sdxl", "--data", str(tmp_path / "d.jsonl"),
                                              "-o", str(tmp_path / "out"), "--check"])
    assert said.exit_code == 0, said.output
    assert "No plan yet: the weights are not downloaded yet" in said.output
    assert "downloads 6.9 GB" in said.output


def test_refusals_come_before_anything_installs(monkeypatch, tmp_path):
    """A T4 refuses VoxCPM2 and F5-TTS, and Whisper takes no --check, before the one question
    installs the media packages or makes VoxCPM2's environment (PR 9 review); --device cpu
    still trains there."""
    torch = pytest.importorskip("torch")
    from typer.testing import CliRunner

    from poros.cli.commands import media as cmd

    (tmp_path / "d.jsonl").write_text("{}\n")
    asked = []
    monkeypatch.setattr(cmd, "_ready", lambda *a, **k: asked.append(a))
    monkeypatch.setattr(sdk, "_native", lambda *a, **k: {"loss": 1.0})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "Tesla T4")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))
    for args in (["voxcpm2", "--yes"], ["f5-tts", "--yes"], ["whisper", "--check"],
                 ["voxcpm2", "--device", "cpu", "--yes"]):
        said = CliRunner().invoke(cmd.media_app, ["train", *args, "--data",
                                                  str(tmp_path / "d.jsonl"), "-o",
                                                  str(tmp_path / args[0])])
        assert (said.exit_code == 0) == ("cpu" in args), (args, said.output)
        assert len(asked) == ("cpu" in args), args


def test_the_picker_asks_wan_for_its_first_frame(tmp_path):
    """Wan 2.2 TI2V samples from a first frame: the picker's sample form asks for one and the
    command carries it (PR 9 review: sampling after training always failed)."""
    from poros.cli import media_cards
    from poros.cli.ui import sheet

    form = media_cards.sample_form(Context(cwd=tmp_path), "wan", "runs/turn")
    form.values.update({"--prompt": "It turns.", "-o": "turn.mp4"})
    assert not sheet.Sheet(form).view.ready
    form.values["--first-frame"] = "frame.png"
    view = sheet.Sheet(form).view
    assert view.ready and "--first-frame frame.png" in view.command


@pytest.mark.parametrize("verb, bars", [("media", "None"), ("train", "1")])
def test_a_media_command_in_a_terminal_shows_the_hubs_download_bar(verb, bars):
    """`poros media` has no download line of its own: in a terminal the Hub's bar shows on
    stderr. Every other command keeps it off (it draws over their screens)."""
    import pty

    script = (f"import sys; sys.argv = ['poros', '{verb}']; import os, poros.cli.root; "
              "print(os.environ.get('HF_HUB_DISABLE_PROGRESS_BARS'))")
    env = checkout_env()
    env.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
    main, tty = pty.openpty()
    try:
        said = subprocess.run([sys.executable, "-P", "-c", script], stdout=subprocess.PIPE,
                              stderr=tty, text=True, env=env, check=True).stdout
    finally:
        os.close(main)
        os.close(tty)
    assert said.strip() == bars


def test_a_media_run_in_a_terminal_shows_its_steps_on_stderr(capsys):
    """The first step with where the live events.jsonl is, then a step at most each 10% of the
    run or each 10 s; never on stdout."""
    from pathlib import Path

    from poros.cli.commands import media as command
    from poros.core.events import PorosEvent

    show = command._steps_shown(100)
    for step in range(100):
        show(Path("/stage/events.jsonl"),
             PorosEvent(event_type="step", step=step, timestamp=0.5 * step, data={"loss": 0.25}))
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert out == "" and len(lines) == 11, lines
    assert lines[0] == "step 1/100 · loss 0.25 · live events: /stage/events.jsonl"
    assert lines[1] == "step 10/100 · loss 0.25 · 0.50 s/step"
    assert lines[-1] == "step 100/100 · loss 0.25 · 0.50 s/step"
