"""A carried MoE family validated on CUDA alone: the checks that do not depend on which family.

Inkling 2 Mini is the only family Poros carries its own code for (``poros.moe.carried``), so it
stands in, set validated with ``mac`` False in both of the registry's tables (``cuda_only``)
whatever the built-in registry says of it. Off a Mac such a family keeps its own checks before the
download (``poros.preflight.start.route``, the train verb, a config run): only the on-card
comparison is an asserted run's alone. arch try's CPU rung (``poros.validate.tiny_route``) names
its MoE exit by the status this machine reads. Config-only folders and the simulated CUDA card of
tests/cli/test_unvalidated.py: no weights, no GPU, no network. The registry's own Inkling entry:
tests/cli/test_validated_inkling.py."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.cli import test_unvalidated as dense  # noqa: E402

REAL = Path(__file__).parent.parent / "metal" / "real_configs"
TYPES = ("inkling2_loop", "inkling2_loop_text")
say, _config_run = dense.say, dense._config_run


@pytest.fixture(autouse=True)
def cuda_only(monkeypatch):
    """The stand-in validated on CUDA alone (``ArchSpec.mac`` False), for each test here."""
    import poros.core.arch_registry as registry

    for name in TYPES:
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated",
                                   parity="0.00e+00", mac=False)
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


@pytest.fixture
def home(tmp_path, monkeypatch):
    """test_unvalidated's: a simulated RTX 4090, JSON out, no Hub, nothing asserted."""
    yield from dense.home.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def roomy_host(monkeypatch):
    import poros.core.env

    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 64.0)


def _inkling(where: Path) -> Path:
    where.mkdir()
    shutil.copy(REAL / "inkling_2_mini.json", where / "config.json")
    return where


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_arch_try_says_the_status_this_machine_reads(monkeypatch, platform):
    """poros.validate.tiny_route (arch try's CPU rung) names the MoE exit by the status here: a
    validated family off a Mac, a target one on a Mac (where it is not validated)."""
    import json

    from poros.preflight.arch import MOE_TARGET
    from poros.validate import tiny_route

    monkeypatch.setattr("sys.platform", platform)
    got = tiny_route.prove(json.loads((REAL / "inkling_2_mini.json").read_text()))
    assert got["moe"] and got["ok"] is None
    if platform == "darwin":
        assert got["why"] == MOE_TARGET and got["status"] == "user_asserted"
    else:
        assert got["why"] == tiny_route.MOE_VALIDATED and got["status"] == "validated"


# A validated family Poros carries its own code for keeps its own checks before the download
# (poros.preflight.start.route): only the on-card comparison is an asserted run's alone.
_EXPERTS = "model.llm.layers.{}.mlp.experts.w13_weight"
NOT_ITS_WEIGHTS = ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.self_attn.q_proj.weight"]
MIXED = [_EXPERTS.format(0), _EXPERTS.format(0) + "_scale", _EXPERTS.format(1)]
RELEASED = [n for i in range(24) for n in (_EXPERTS.format(i), _EXPERTS.format(i) + "_scale")]
CASES = [
    ("weights", dict(names=NOT_ITS_WEIGHTS),
     "the checkpoint's tensor names do not match any of its experts"),
    ("mixed", dict(names=MIXED), "quantized on some layers and unquantized on others"),
    ("loop", dict(names=RELEASED, core_end=7), "could not read it (ValueError)"),
]


def _with_names(where: Path, names: list, **loop) -> Path:
    import json

    model = _inkling(where)
    if loop:
        raw = json.loads((model / "config.json").read_text())
        raw["text_config"]["loop_config"].update(loop)
        (model / "config.json").write_text(json.dumps(raw))
    index = {"weight_map": dict.fromkeys(names, "model-00001-of-00001.safetensors")}
    (model / "model.safetensors.index.json").write_text(json.dumps(index))
    return model


@pytest.fixture
def no_download(monkeypatch):
    """Anything that would load or download weights fails the test."""
    import huggingface_hub

    import poros.moe.load

    def never(*a, **k):
        raise AssertionError("weights were asked for before the refusal")

    monkeypatch.setattr(poros.moe.load, "load_moe_streamed", never)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", never)


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
@pytest.mark.parametrize("name, made, words", CASES, ids=[c[0] for c in CASES])
def test_its_own_checks_refuse_a_checkpoint_that_is_not_it_before_the_download(
        home, capsys, monkeypatch, no_download, name, made, words):
    monkeypatch.setattr("sys.platform", "linux")
    model = _with_names(home / name, made["names"], **{k: v for k, v in made.items()
                                                        if k != "names"})
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     "--allow-unvalidated"], home, capsys)
    assert code == 4 and obj["error"]["code"] == "E_ARCH_UNSUPPORTED", obj
    assert words in obj["error"]["message"]
    code, obj = _config_run(home, model)
    assert code == 4 and words in obj["error"]["message"], obj
    # --unvalidated asserts nothing for a validated family, and lifts none of its own checks;
    # with --detach they refuse before any job is submitted
    for flags in (["--unvalidated"], ["--unvalidated", "--detach"]):
        code, obj = _config_run(home, model, *flags)
        assert code == 4 and words in obj["error"]["message"], (flags, obj)


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_the_release_s_own_layout_trains(home, capsys, monkeypatch, no_download):
    monkeypatch.setattr("sys.platform", "linux")
    model = _with_names(home / "released", RELEASED)
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     "--allow-unvalidated"], home, capsys)
    assert code == 0 and obj["support"] != "user_asserted", obj


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_the_route_refuses_it_too_for_poros_run_and_the_trainer(home, monkeypatch, no_download):
    """poros.Run and PorosTrainer reach poros.preflight.start.route without the CLI: a validated
    carried family's own checks refuse there as well."""
    from poros.preflight.arch import CarriedRefusedError
    from poros.preflight.start import Startup, route

    monkeypatch.setattr("sys.platform", "linux")
    model = _with_names(home / "dense-weights", NOT_ITS_WEIGHTS)

    class Trainer:  # what route reads of a CUDA trainer
        _metal = False

        class config:
            model_revision = None
            moe_expert_format = None
            store = "ram"
            blockwise_arch_check = "error"

        class compute:
            @staticmethod
            def preflight(entry, model_json, model_type):
                pass

    with pytest.raises(CarriedRefusedError,
                       match="the checkpoint's tensor names do not match any of its experts"):
        route(Trainer, str(model), Startup())
    assert route(Trainer, str(_with_names(home / "released", RELEASED)), Startup()) == "moe"
    assert Trainer._routed_asserted is None  # validated: no on-card check


# A pinned config (model_revision): the family checks read the family the run trains, the
# pinned revision's, not the default branch's (V1). A Hub id whose default branch and pinned
# revision name different families, read from a Hugging Face cache with both snapshots, offline.
PINNED_ID = "someone/two-families"
MAIN, PINNED = "a" * 40, "b" * 40


def _two_snapshots(hub: Path, main: dict, pinned: dict) -> None:
    import json

    repo = hub / f"models--{PINNED_ID.replace('/', '--')}"
    for rev, raw in ((MAIN, main), (PINNED, pinned)):
        (repo / "snapshots" / rev).mkdir(parents=True)
        (repo / "snapshots" / rev / "config.json").write_text(json.dumps(raw))
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(MAIN)


def _pinned_run(home: Path, *flags: str, mode: str = "warn"):
    import json

    from typer.testing import CliRunner

    from poros.cli.main import app as typer_app

    shutil.rmtree(home / "out", ignore_errors=True)
    config = home / "pinned.yaml"
    config.write_text(json.dumps({"model_name_or_path": PINNED_ID, "model_revision": PINNED,
                                  "dataset": "synthetic", "max_steps": 2,
                                  "blockwise_arch_check": mode,
                                  "output_dir": str(home / "out")}))
    said = CliRunner().invoke(typer_app, ["train", str(config), "--yes", "--json", *flags])
    lines = [x for x in said.stdout.splitlines() if x.startswith("{")]
    return said.exit_code, json.loads(lines[-1])


@pytest.fixture
def two_families(home, monkeypatch):
    """The cache the pinned runs read: HF_HUB_CACHE and huggingface_hub's own constant."""
    from huggingface_hub import constants

    hub = home / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    return hub


def _qwen3_moe() -> dict:
    from tests.conftest import _shipped_facts

    return dict(_shipped_facts()["models"]["Qwen/Qwen3-30B-A3B-Instruct-2507"]["fields"])


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_a_pin_of_another_family_than_the_default_branch_trains_as_it_did(
        home, two_families, monkeypatch, no_download):
    """Inkling 2 Mini on the default branch, a valid qwen3_moe pinned: the run trains the pinned
    qwen3_moe as it did before Inkling was validated (blockwise_arch_check warn), never refused
    by Inkling's own checks read against the pin."""
    monkeypatch.setattr("sys.platform", "linux")
    import json

    _two_snapshots(two_families, json.loads((REAL / "inkling_2_mini.json").read_text()),
                   _qwen3_moe())
    code, obj = _pinned_run(home)
    assert code == 0 and obj["schema"] == "poros.train.v1", obj


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
@pytest.mark.parametrize("flags", [[], ["--detach"]], ids=["foreground", "detach"])
def test_a_malformed_inkling_pin_is_refused_whatever_the_default_branch(
        home, two_families, monkeypatch, no_download, flags):
    """qwen3_moe on the default branch, an Inkling 2 Mini pinned whose loop its config class
    refuses: the family's own checks read the pin and refuse it, before any --detach submit."""
    monkeypatch.setattr("sys.platform", "linux")
    import json

    bad = json.loads((REAL / "inkling_2_mini.json").read_text())
    bad["text_config"]["loop_config"]["core_end"] = 7
    _two_snapshots(two_families, _qwen3_moe(), bad)
    code, obj = _pinned_run(home, *flags)
    assert code == 4 and "could not read it (ValueError)" in obj["error"]["message"], obj


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
@pytest.mark.parametrize("flags", [[], ["--detach"]], ids=["foreground", "detach"])
def test_a_pin_past_the_bound_at_the_default_sha_is_refused_before_the_submit(
        home, two_families, monkeypatch, no_download, flags):
    """An uncatalogued qwen2 whose label count passes the bounded resolver's limit, pinned at the
    default branch's own snapshot: refused as an unknown family before any submit, as on
    a8d784071 (the added check reads the pin by the same bounded rule: "unknown", not qwen2)."""
    monkeypatch.setattr("sys.platform", "linux")
    import json

    from huggingface_hub import constants

    raw = {**_qwen3_moe(), "model_type": "qwen2", "num_labels": 10**6}
    repo = Path(constants.HF_HUB_CACHE) / f"models--{PINNED_ID.replace('/', '--')}"
    (repo / "snapshots" / MAIN).mkdir(parents=True)
    (repo / "snapshots" / MAIN / "config.json").write_text(json.dumps(raw))
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(MAIN)
    config = home / "pinned.yaml"
    config.write_text(json.dumps({"model_name_or_path": PINNED_ID, "model_revision": MAIN,
                                  "dataset": "synthetic", "max_steps": 2,
                                  "output_dir": str(home / "out")}))
    from typer.testing import CliRunner

    from poros.cli.main import app as typer_app

    said = CliRunner().invoke(typer_app, ["train", str(config), "--yes", "--json", *flags])
    obj = json.loads([x for x in said.stdout.splitlines() if x.startswith("{")][-1])
    assert said.exit_code == 4 and obj["error"]["code"] == "E_ARCH_UNSUPPORTED", obj


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_an_inkling_pin_past_the_bound_is_refused_before_the_submit(
        home, two_families, monkeypatch, no_download):
    """A pin whose config.json names the validated carried family but whose numbers pass the
    bound (the bounded resolver reads it as "unknown"): the added check refuses it before a
    --detach submit, in the bounded resolver's words, where it would have skipped it."""
    monkeypatch.setattr("sys.platform", "linux")
    import json

    big = json.loads((REAL / "inkling_2_mini.json").read_text())
    big["text_config"]["n_layers_per_attn_res_block"] = 2048
    _two_snapshots(two_families, _qwen3_moe(), big)
    code, obj = _pinned_run(home, "--detach")
    assert code == 4 and "more memory than a model can hold" in obj["error"]["message"], obj
