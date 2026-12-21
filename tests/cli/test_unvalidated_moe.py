"""A carried MoE family Poros has not validated (Inkling 2 Mini's config, status target) on a
simulated 24 GB CUDA card: --unvalidated trains it, sized as the MoE run it is, and every result
says user_asserted; without the flag it is refused exactly as before; prove still refuses it.
Config-only folders: no weights."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from poros import runs  # noqa: E402
from tests.cli import test_unvalidated as dense  # noqa: E402

REAL = Path(__file__).parent.parent / "metal" / "real_configs"
INKLING = "inkling2_loop,inkling2_loop_text"
# Inkling stands in for a carried family here, validated or not (tests/conftest.py)
pytestmark = pytest.mark.usefixtures("inkling_carried")
say, _config_run = dense.say, dense._config_run


@pytest.fixture
def home(tmp_path, monkeypatch):
    """test_unvalidated's: a simulated RTX 4090, JSON out, no Hub, nothing asserted."""
    yield from dense.home.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def roomy_host(monkeypatch):
    """A host with room for every expert in RAM, whatever this one has free (the MoE run's host
    RAM is checked; ``test_the_plan_and_the_fit_size_it_as_the_moe_run_it_is`` sets less)."""
    import poros.core.env

    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 64.0)


def _inkling(where: Path) -> Path:
    where.mkdir()
    shutil.copy(REAL / "inkling_2_mini.json", where / "config.json")
    return where


def test_without_the_flag_it_is_refused_as_before(home, capsys):
    from poros.core.arch_registry import architectures
    from poros.preflight.arch import MOE_TARGET

    model = _inkling(home / "ink")
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3"], home, capsys)
    assert code == 4 and obj["error"]["code"] == "E_ARCH_UNSUPPORTED", obj
    notes = architectures()["inkling2_loop"].notes
    said = f"{model}: {MOE_TARGET}: {notes}; model_type inkling2_loop: no flag trains it"
    assert obj["error"]["message"] == said
    code, obj = _config_run(home, model)
    assert code == 4 and obj["error"]["message"].startswith(
        "architecture inkling2_loop is not in the validated set")


def test_the_flag_trains_it_and_every_result_says_so(home, capsys):
    model = _inkling(home / "ink")
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     "--unvalidated"], home, capsys)
    assert code == 0 and obj["schema"] == "poros.train.v1", obj
    assert (obj["support"], obj["model_type"]) == ("user_asserted", "inkling2_loop")
    assert obj["command"].endswith("--unvalidated")
    folder = runs.root() / obj["run"]
    assert json.loads((folder / "action.json").read_text())["unvalidated"] == "inkling2_loop"
    receipt = json.loads((Path(obj["output_dir"]) / "receipt.json").read_text())
    assert (receipt["support"], receipt["model_type"]) == ("user_asserted", "inkling2_loop")
    code, info = say(["runs", obj["run"]], home, capsys)
    assert info["runs"][0]["support"] == "user_asserted"


def test_a_config_file_takes_the_flag_and_the_environment_alike(home, monkeypatch):
    model = _inkling(home / "ink")
    code, obj = _config_run(home, model, "--unvalidated")
    assert code == 0 and (obj["support"], obj["model_type"]) == ("user_asserted", "inkling2_loop")
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    code, obj = _config_run(home, model)
    assert code == 0 and obj["support"] == "user_asserted", obj


def test_the_environment_on_the_verb_trains_it_too(home, capsys, monkeypatch):
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    model = _inkling(home / "ink")
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3"], home, capsys)
    assert code == 0 and obj["support"] == "user_asserted", obj


def test_the_plan_and_the_fit_size_it_as_the_moe_run_it_is(home, capsys, monkeypatch):
    from poros.cli.verbs import shared
    from poros.preflight.arch import support_of
    from poros.preflight.start import Startup, route

    assert support_of("inkling2_loop") == ("unsupported", "dense")  # not asserted: as before
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    assert support_of("inkling2_loop") == ("user_asserted", "moe")
    assert shared.support("inkling2_loop") == ("user_asserted", "moe")
    model = _inkling(home / "route")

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
                Trainer.entry = entry

    assert route(Trainer, str(model), Startup()) == "moe" and Trainer.entry == "moe"
    # the pre-run check sizes the MoE run: every released expert in host RAM, the store's remedy
    import poros.core.env

    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 20.0)
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3"], home, capsys)
    assert code == 2 and obj["questions"][0]["id"] == "wont_fit", obj
    assert "store: ssd keeps the frozen weights" in obj["questions"][0]["prompt"]


def test_prove_still_refuses_it(home, capsys):
    model = _inkling(home / "ink")
    code, obj = say(["prove", str(model), "--unvalidated"], home, capsys)
    assert code == 4 and "mixture of experts" in obj["error"]["message"], obj


# What the assertion does not lift: every reason but the family's not being validated, read with
# its own rules, before anything downloads.
def _with_names(where: Path, names: list[str], **loop) -> Path:
    model = _inkling(where)
    if loop:
        raw = json.loads((model / "config.json").read_text())
        raw["text_config"]["loop_config"].update(loop)
        (model / "config.json").write_text(json.dumps(raw))
    if names:
        index = {"weight_map": dict.fromkeys(names, "model-00001-of-00001.safetensors")}
        (model / "model.safetensors.index.json").write_text(json.dumps(index))
    return model


_EXPERTS = "model.llm.layers.{}.mlp.experts.w13_weight"
NOT_ITS_WEIGHTS = ["model.layers.0.mlp.gate_proj.weight", "model.layers.0.self_attn.q_proj.weight"]
MIXED = [_EXPERTS.format(0), _EXPERTS.format(0) + "_scale", _EXPERTS.format(1)]
RELEASED = [n for i in range(24) for n in (_EXPERTS.format(i), _EXPERTS.format(i) + "_scale")]


@pytest.fixture
def no_download(monkeypatch):
    """Anything that would load or download weights fails the test."""
    import huggingface_hub

    import poros.moe.load

    def never(*a, **k):
        raise AssertionError("weights were asked for before the refusal")

    monkeypatch.setattr(poros.moe.load, "load_moe_streamed", never)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", never)


CASES = [
    ("weights", dict(names=NOT_ITS_WEIGHTS),
     "the checkpoint's tensor names do not match any of its experts"),
    ("mixed", dict(names=MIXED), "quantized on some layers and unquantized on others"),
    ("loop", dict(names=RELEASED, core_end=7), "could not read it (ValueError)"),
]


@pytest.mark.parametrize("name, made, words", CASES, ids=[c[0] for c in CASES])
def test_the_flag_lifts_only_its_not_being_validated(home, capsys, monkeypatch, no_download,
                                                     name, made, words):
    model = _with_names(home / name, made["names"], **{k: v for k, v in made.items()
                                                        if k != "names"})
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     "--unvalidated"], home, capsys)
    assert code == 4 and obj["error"]["code"] == "E_ARCH_UNSUPPORTED", obj
    assert words in obj["error"]["message"]
    code, obj = _config_run(home, model, "--unvalidated")
    assert code == 4 and words in obj["error"]["message"], obj
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3"], home, capsys)
    assert code == 4 and words in obj["error"]["message"], obj
    code, obj = _config_run(home, model)
    assert code == 4 and words in obj["error"]["message"], obj


def test_the_release_s_own_layout_passes(home, capsys, no_download):
    model = _with_names(home / "released", RELEASED)
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     "--unvalidated"], home, capsys)
    assert code == 0 and obj["support"] == "user_asserted", obj


@pytest.mark.parametrize("path", ["fast", "efficient"])
def test_a_block_major_path_on_it_is_refused_before_its_card(home, capsys, monkeypatch, path):
    """Asserted, with path fast or efficient: refused with the run's own refusal (E_CONFIG, the
    family's words: its block-major loop is off in this release) before any plan or card is
    made of a path it cannot train; unset, it plans as before."""
    import poros.plan.make
    from poros.core.config import PorosConfig, sequential_reason

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    model = _inkling(home / "ink")
    planned = []
    real = poros.plan.make.make_plan

    def counting(cfg, **kw):
        planned.append(cfg.path)
        return real(cfg, **kw)

    monkeypatch.setattr(poros.plan.make, "make_plan", counting)
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3",
                     f"path={path}"], home, capsys)
    why = sequential_reason(PorosConfig(model_name_or_path="x"), {"model_type": "inkling2_loop"})
    assert code == 2 and obj["error"]["code"] == "E_CONFIG", obj
    assert why and why in obj["error"]["message"] and f"path: {path}" in obj["error"]["message"]
    assert path not in planned


def test_the_path_picker_leaves_a_refused_path_out(home, monkeypatch):
    """Asserted, path unset: the card's path picker (shared.path_plans) compares each path, and
    leaves out the block-major ones the run would refuse instead of failing; sequential is
    listed. Set by you, a block-major path is still refused first
    (``test_a_block_major_path_on_it_is_refused_before_its_card``)."""
    from poros.cli.context import Context
    from poros.cli.verbs import shared
    from tests.cli.test_path_fit import CARD

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    model = _inkling(home / "ink")
    ctx = Context(cwd=home, fixed_gpu=CARD, fixed_cached=frozenset(), fixed_interactive=True)
    ctx.__dict__["host_free_gib"] = 64.0
    plans = shared.path_plans(str(model), ctx, config_json=True, seq_len=512, rank=16,
                              dropout=0.0)
    assert list(plans) == ["sequential"] and plans["sequential"].path == "sequential"


def test_the_early_refusal_gives_the_run_s_reason(home, capsys, monkeypatch):
    """With a model draw in config.json (attention dropout), the run refuses a block-major
    path for that reason, ahead of the layer visits: the card's early refusal reads the same
    config.json and says the same."""
    from poros.core.config import PorosConfig, sequential_reason

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    model = _inkling(home / "ink")
    config = json.loads((model / "config.json").read_text())
    text = config.get("text_config", config)
    text["attention_dropout"] = 0.1
    (model / "config.json").write_text(json.dumps(config))
    why = sequential_reason(PorosConfig(model_name_or_path="x"), config)
    assert why and "random draws" in why
    code, obj = say(["train", str(model), "--data", "notes.jsonl", "--steps", "3", "path=fast"],
                    home, capsys)
    assert code == 2 and obj["error"]["code"] == "E_CONFIG", obj
    assert why in obj["error"]["message"]


class _Stop(Exception):
    """The plan's own call reached: what came before it is all that is checked."""


def _reads(monkeypatch, order):
    """Record each config.json read and the Mac's store survey, in order; stop at the plan."""
    import poros.metal.store
    import poros.plan.configs
    import poros.plan.make

    for name in ("read_model_config", "cached_model_config"):
        monkeypatch.setattr(poros.plan.configs, name,
                            lambda *a, _n=name, **k: order.append("read") or None)
    monkeypatch.setattr(poros.metal.store, "survey",
                        lambda model, given=None: order.append("survey") or (None, ""))

    def plan(cfg, **kw):
        raise _Stop()

    monkeypatch.setattr(poros.plan.make, "make_plan", plan)


@pytest.mark.parametrize("path", [None, "fast"])
def test_a_mac_card_reads_its_files_where_and_when_the_release_did(monkeypatch, path):
    """On a Mac (which does not apply the looped family's refusal) the card makes no config
    read of its own: the Mac's store is chosen first, then the plan reads config.json, as at the
    release, whatever path is set."""
    from poros.cli.context import Context
    from poros.cli.schemas import PlanGpu
    from poros.cli.verbs import shared

    order = []
    _reads(monkeypatch, order)
    monkeypatch.setattr(shared, "mac_row", lambda model, ctx, **kw: object())
    mac = Context(fixed_gpu=PlanGpu(name="Apple M4", total_gib=16.0, free_gib=None,
                                    source="spec", unified=True), fixed_cached=frozenset())
    with pytest.raises(_Stop):
        shared.plan_for("some/looped", mac, download=True, model_type="inkling2_loop",
                        path_settings={"path": path} if path else None)
    assert order == ["survey", "read"]


@pytest.mark.parametrize("model_type", ["qwen3_moe", "llama"])
def test_another_family_s_card_reads_its_config_once_in_the_plan(monkeypatch, model_type):
    """Off a Mac, any other family with a block-major path set: the card's only config.json read
    is the plan's own, as at the release (no read of its own before it)."""
    from poros.cli.context import Context
    from poros.cli.verbs import shared
    from tests.cli.test_path_fit import CARD

    order = []
    _reads(monkeypatch, order)
    ctx = Context(fixed_gpu=CARD, fixed_cached=frozenset(), fixed_interactive=True)
    ctx.__dict__["host_free_gib"] = 64.0
    with pytest.raises(_Stop):
        shared.plan_for("some/model", ctx, download=True, model_type=model_type,
                        path_settings={"path": "fast"})
    assert order == ["read"]
