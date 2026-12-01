"""On a Mac, a decoder that runs its layers as visits (Inkling 2 Mini's loop).

The Mac's path runs Inkling 2 Mini's visits (``poros.metal.VISIT_FAMILIES``), and on a Mac the
family trains with no flag (the 16 GB M4's row, checked by a repeat gate); nothing says the
Mac's path does not run it. As a carried family Poros has not validated (``inkling_carried``) it
is any other such family: it trains on --unvalidated. A looped decoder whose visits the Mac's
path does not run (here: the same family with ``VISIT_FAMILIES`` emptied) is refused before
anything downloads, by check, arch and train alike, --unvalidated or not, validated or not, in
words true to the family's registry status: a validated family trains on Linux with an NVIDIA
GPU; a target is not validated on any machine yet, and nothing is said of Linux (where it does
not train either). The fixture Mac of tests/cli/test_mac.py: no Mac, no GPU, no network."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from tests.cli.test_mac import (  # noqa: F401 - the fixture Mac
    _check,
    as_json,
    ctx,
    hub,
    mac,
    trained,
)
from tests.conftest import needs_ml

RELEASED = json.loads((Path(__file__).parents[1] / "metal" / "real_configs"
                       / "inkling_2_mini.json").read_text())
LINUX = "trains on Linux with an NVIDIA GPU"
TARGET = "has not validated it on any machine yet"


def words(status):
    """What the refusal must say, and what it must not, for the family's status."""
    return (LINUX, TARGET) if status == "validated" else (TARGET, "Linux")


@pytest.fixture
def folder(tmp_path):
    here = tmp_path / "inkling"
    here.mkdir()
    (here / "config.json").write_text(json.dumps(RELEASED))
    with open(here / "model.safetensors", "wb") as f:
        f.truncate(10**6)
    return str(here)


@pytest.fixture
def not_run(monkeypatch):
    """A looped decoder whose visits the Mac's path does not run: the same family, its entry
    taken out of ``poros.metal.VISIT_FAMILIES``."""
    import poros.metal

    monkeypatch.setattr(poros.metal, "VISIT_FAMILIES", frozenset())


@pytest.fixture(params=["target", "validated"])
def status(request, monkeypatch):
    """The family as a carried one Poros has not validated (target: the inkling_carried stand-in of
    tests/conftest.py, whatever the registry says), and as validated on Linux."""
    import poros.core.arch_registry as registry

    if request.param == "target":
        request.getfixturevalue("inkling_carried")
    if request.param == "validated":
        for name in ("inkling2_loop", "inkling2_loop_text"):
            spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
            monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
            monkeypatch.setitem(registry._ARCHITECTURES, name, spec)
    return request.param


def test_the_family_declares_its_visits_and_the_recorded_list_agrees():
    from poros.moe import carried

    for kind in carried.CARRIED:
        assert carried.declares_visits(kind) == (kind in carried.LOOPED)
    assert carried.declares_visits(RELEASED) and not carried.declares_visits("qwen2")


def test_check_says_it_does_not_train_on_a_mac(mac, folder, status, not_run):  # noqa: F811
    code, said, then, drawn = _check(folder)
    assert (code, said, then) == (4, "not-on-this-device", [])
    must, never = words(status)
    assert must in " ".join(drawn.split()) and never not in drawn


@needs_ml
@pytest.mark.parametrize("flag", [[], ["--unvalidated"]])
def test_train_refuses_it_before_anything_downloads(mac, ctx, capsys, folder, status,  # noqa: F811
                                                    flag, not_run):
    code, obj = as_json(["train", folder, "--data", "notes.jsonl", "--yes", *flag], ctx, capsys)
    assert code == 4 and obj["error"]["code"] == "E_ARCH_UNSUPPORTED", obj
    must, never = words(status)
    assert must in json.dumps(obj) and never not in json.dumps(obj), obj


@needs_ml
def test_arch_refuses_it(mac, ctx, capsys, folder, status, not_run):  # noqa: F811
    code, obj = as_json(["arch", folder], ctx, capsys)
    assert code == 4 and obj["refused"]["code"] == "E_ARCH_UNSUPPORTED", obj
    must, never = words(status)
    assert must in obj["refused"]["reason"] and never not in obj["refused"]["reason"]


@needs_ml
def test_the_trainer_refuses_it_on_a_mac(mac, folder, status, not_run):  # noqa: F811
    """poros.Run and PorosTrainer reach the route without the CLI: refused there too."""
    from poros.preflight.arch import LoopedOnAMacError
    from poros.preflight.start import Startup, route

    class _Trainer:
        _metal = True
        config = type("C", (), {"model_revision": None, "moe_expert_format": None})()

    must, never = words(status)
    with pytest.raises(LoopedOnAMacError, match=must) as err:
        route(_Trainer(), folder, Startup())
    told = str(err.value) + str(err.value.info.remediation)
    assert never not in told


def test_the_metal_path_and_the_mac_gate_say_the_same(mac, folder, status,  # noqa: F811
                                                       not_run):
    """The Mac path's own refusal (poros.metal) and the agent verbs' gate say it alike."""
    from types import SimpleNamespace

    from poros.metal import _refuse_a_looped_decoder
    from poros.preflight.arch import LoopedOnAMacError

    must, never = words(status)
    with pytest.raises(LoopedOnAMacError, match=must) as err:
        _refuse_a_looped_decoder(SimpleNamespace(model_name_or_path=folder, model_revision=None))
    assert never not in str(err.value) + str(err.value.info.remediation)


# -- the looped family the Mac's path runs ------------------------------------------------------

LOOPED_WORDS = "which the Mac's path does not run"


@needs_ml
def test_the_family_the_mac_runs_is_never_refused_as_looped(mac, ctx, capsys, folder,  # noqa: F811
                                                            status):
    """check, arch and the Mac's agent gate say nothing of a loop the Mac's path does not run; a
    target family is what any family no one validated is here (check: --unvalidated trains it)."""
    from poros.cli.verbs.mac import mac_gate

    code, said, then, drawn = _check(folder)
    assert LOOPED_WORDS not in drawn
    if status == "target":
        assert (code, said) == (4, "target") and "--unvalidated" in drawn
    code, obj = as_json(["arch", folder], ctx, capsys)
    assert LOOPED_WORDS not in ((obj.get("refused") or {}).get("reason") or ""), obj
    if status == "target":
        assert code == 0 and obj.get("refused") is None, obj
        from poros.core.arch_registry import asserted

        with asserted("inkling2_loop"):
            mac_gate(folder, ctx)  # its row, derived from its config


@needs_ml
@pytest.mark.usefixtures("inkling_carried")
def test_train_trains_it_with_unvalidated_as_a_carried_family(mac, ctx, capsys, folder,  # noqa: F811
                                                              trained, monkeypatch):  # noqa: F811
    """As a family no one validated: without --unvalidated train asks for it; with it the run is
    user_asserted, on its family's row (128 tokens, 20 steps)."""
    from poros.cli.schemas import Figure
    from poros.metal import store

    monkeypatch.setattr(store, "_holds", lambda s, m: s == mac / "poros")
    monkeypatch.setattr("poros.plan.configs.download_size",
                        lambda cfg: Figure(value=0.0, unit="GiB", source="local"))
    code, obj = as_json(["train", folder, "--data", "notes.jsonl"], ctx, capsys)
    assert code == 2 and "model_type inkling2_loop" in obj["questions"][0]["prompt"], obj
    assert "--unvalidated" in obj["questions"][0]["choices"][0]["command"].split()
    assert LOOPED_WORDS not in json.dumps(obj) and not trained
    code, obj = as_json(["train", folder, "--data", "notes.jsonl", "--unvalidated"], ctx, capsys)
    assert code == 0 and obj["support"] == "user_asserted", obj
    assert "--seq-len 128" in obj["command"] and "--steps 20 " in obj["command"], obj
    cfg, kw = trained[0]
    assert kw["unvalidated"] is True and cfg.model_name_or_path == folder


@needs_ml
def test_the_family_trains_on_a_mac_with_no_flag(mac, ctx, capsys, folder,  # noqa: F811
                                                 trained, monkeypatch):  # noqa: F811
    """The real registry (Inkling 2 Mini's status holds on a Mac too, its row checked): check's
    status is the registry's, train asks nothing of the family and the run is not user_asserted;
    --unvalidated is accepted and changes nothing, as for any family that trains without it."""
    from poros.cli.schemas import Figure
    from poros.core.arch_registry import arch_status
    from poros.metal import store

    assert arch_status("inkling2_loop") == "validated"
    monkeypatch.setattr(store, "_holds", lambda s, m: s == mac / "poros")
    monkeypatch.setattr("poros.plan.configs.download_size",
                        lambda cfg: Figure(value=0.0, unit="GiB", source="local"))
    code, said, then, drawn = _check(folder)
    assert (code, said) == (0, "validated") and "--unvalidated" not in drawn
    for flag in ([], ["--unvalidated"]):
        trained.clear()
        code, obj = as_json(["train", folder, "--data", "notes.jsonl", *flag], ctx, capsys)
        assert code == 0 and obj["support"] != "user_asserted", obj
        assert "--unvalidated" not in obj["command"].split()
        cfg, kw = trained[0]
        assert not kw.get("unvalidated")


# The release's Hub id: a catalog entry with a checked Mac row (the 16 GB M4, 128 tokens: its
# repeat gate passed; its figures are run C's).
ID = "thinkingmachines/Inkling-2-Mini"


@pytest.fixture
def released_hub(hub):  # noqa: F811 - tests/cli/test_mac.py's Hub, read with no token
    from poros.cli.verbs import arch

    hub[ID] = arch._Seen(raw=dict(RELEASED), counts={"U8": 10**9})
    return hub


@needs_ml
def test_the_hub_id_trains_on_a_mac_on_its_checked_row(mac, ctx, capsys, trained,  # noqa: F811
                                                       released_hub):
    from poros.metal import table

    asked = ["train", ID, "--data", "notes.jsonl", "--store", str(mac / "poros"), "--download"]
    code, obj = as_json(asked, ctx, capsys)
    assert code == 0 and obj["support"] != "user_asserted", obj
    cfg, kw = trained[0]
    assert not kw.get("unvalidated") and cfg.model_name_or_path == ID
    assert (cfg.max_seq_length, cfg.max_steps) == (128, 20)
    row = table.pick(ID, "apple-m4-10gpu-16gb")
    assert (row.seq, row.tier, row.evidence, row.derived) == (128, "ssd", "checked", False)
    assert row.receipt.endswith("receipts/inkling-2-mini-s128/gate-repeat.json")


@needs_ml
def test_on_a_mac_no_run_measured_its_rows_are_planned_from_the_m4(mac, released_hub):  # noqa: F811
    """Another Mac: the 16 GB M4's rows planned for its memory (``replan``), evidence derived, as
    for any model the table trains; one too small is refused in words."""
    from poros.metal import table

    rows = table.rows(ID, "apple-m4-10gpu-24gb")
    assert rows and all(r.evidence == "derived" and r.planned_from for r in rows)
    assert not table.rows(ID, "apple-m2-8gpu-8gb")
    assert "too large for this Mac's 8 GB" in table.refusal(ID, "apple-m2-8gpu-8gb")


@needs_ml
def test_a_local_folder_of_it_trains_as_the_catalog_s_model(
        mac, ctx, capsys, folder, trained, monkeypatch):  # noqa: F811
    """A folder of the release on a Mac trains as the catalog's model of its family (its row,
    128 tokens), with no flag, as a folder of any family the table trains."""
    from poros.cli.schemas import Figure
    from poros.metal import store, table

    monkeypatch.setattr(store, "_holds", lambda s, m: s == mac / "poros")
    monkeypatch.setattr("poros.plan.configs.download_size",
                        lambda cfg: Figure(value=0.0, unit="GiB", source="local"))
    code, obj = as_json(["train", folder, "--data", "notes.jsonl"], ctx, capsys)
    assert code == 0 and obj["support"] != "user_asserted", obj
    assert "--seq-len 128" in obj["command"], obj
    assert table._as_catalog(folder).id == ID and table.derived(folder) is None


@needs_ml
def test_the_plan_of_the_hub_id_reads_its_measured_run(mac, released_hub):  # noqa: F811
    """At 128 tokens the plan reads run C (100 updates); at 512 nothing measured it."""
    from poros.core.config import PorosConfig
    from poros.metal import table
    from poros.plan.make import make_plan
    from tests.cli.test_mac import M4

    def plan(**kw):
        cfg = PorosConfig(model_name_or_path=ID, dataset="synthetic", lora_dropout=0.0,
                          store_path="/x", **kw)
        table.fill(cfg, "apple-m4-10gpu-16gb")
        return make_plan(cfg, model_type="inkling2_loop", support="validated", entry="moe",
                         gpu=M4)

    p = plan()
    assert p.fits is True and p.peak_vram_allocated.source == "measured"
    assert (p.peak_vram_allocated.value, p.gpu_visible.value, p.s_per_step.value) == (
        10.367, 7.607, 29.983)
    p = plan(max_seq_length=512)
    assert p.fits is None and p.peak_vram_allocated.value is None
