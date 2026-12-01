"""A carried MoE family Poros has not validated (Inkling 2 Mini, status target), asserted: it
trains through its own MoE route, never the dense one, after the on-card check (streamed
against resident, bit for bit, ``poros.moe.card_check``); a failed check stops the run before
training. On the CPU, on the tiny released checkpoint."""

from __future__ import annotations

import dataclasses
import json

import pytest

torch = pytest.importorskip("torch")
from tests.moe import hidden_card, require_tested_transformers  # noqa: E402

require_tested_transformers()

import poros.core.arch_registry as registry  # noqa: E402
from tests.moe import inkling2_tiny as tiny  # noqa: E402

INKLING = "inkling2_loop,inkling2_loop_text"
# Inkling stands in for a carried family here, validated or not (tests/conftest.py)
pytestmark = pytest.mark.usefixtures("inkling_carried")


@pytest.fixture(autouse=True)
def _on_the_cpu():
    """Every test here runs on the CPU, a card present or not (``tests.moe.hidden_card``)."""
    card = hidden_card()
    yield
    card.undo()


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS", raising=False)
    monkeypatch.delenv("POROS_INKLING_EXPERTS", raising=False)
    folder = tmp_path / "base"
    folder.mkdir()
    tiny.write_released(folder)
    return folder


def _loader(n, seq=16):
    rows = [{"input_ids": x, "labels": x.clone()} for x in tiny.ids(n, seq)]
    return torch.utils.data.DataLoader(rows, batch_size=1)


def _trainer(base, output_dir, **overrides):
    from poros.train.trainer import PorosTrainer

    knobs = dict(output_dir=str(output_dir), max_steps=2, save_steps=0, progress=False)
    return PorosTrainer.from_pretrained(str(base), **{**knobs, **overrides})


def _validated(monkeypatch):
    for name in ("inkling2_loop", "inkling2_loop_text"):
        spec = dataclasses.replace(registry._BUILTIN_ARCHITECTURES[name], status="validated")
        monkeypatch.setitem(registry._BUILTIN_ARCHITECTURES, name, spec)
        monkeypatch.setitem(registry._ARCHITECTURES, name, spec)


def test_the_sets_name_the_carried_family_and_only_when_asserted(monkeypatch):
    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS", raising=False)
    assert registry.carried_moe_types() == {"inkling2_loop", "inkling2_loop_text"}
    assert registry.asserted_moe_types() == set()
    assert registry.moe_route_types() == registry.validated_arch_types("moe")
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    assert registry.asserted_moe_types() == {"inkling2_loop", "inkling2_loop_text"}
    assert registry.moe_route_types() == (registry.validated_arch_types("moe")
                                          | {"inkling2_loop", "inkling2_loop_text"})
    registry.register_architecture("phi3")  # a runtime registration is never a carried MoE
    try:
        assert "phi3" not in registry.moe_route_types()
    finally:
        del registry._ARCHITECTURES["phi3"]


def test_the_environment_takes_the_moe_route_and_the_check_runs_first(base, tmp_path,
                                                                      monkeypatch):
    """Asserted by the environment alone, the family trains on poros.moe (no block manager, its
    visits installed, guarantee experimental) after a passing check; the run's losses are
    exactly those of the same run with the family marked validated, so the check changed
    nothing the run computes."""
    from poros.moe import card_check

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    asserted = _trainer(base, tmp_path / "a")
    assert asserted.block_manager is None and getattr(asserted.model, "poros_visits", False)
    assert asserted.model._poros_moe_report.guarantee == "experimental_moe_streamed"
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    assert check["passed"] and check["model_type"] == "inkling2_loop", check
    assert check["form"] == "whole" and "slice" not in check  # no card to size: the whole model
    assert (check["steps"], check["tokens"]) == (2, card_check.ROWS * card_check.LENGTH)
    assert check["resident_peak_bytes_predicted"] == card_check.resident_bytes(
        json.loads((base / "config.json").read_text()), "released")
    assert "resident_peak_bytes_measured" not in check  # measured on a CUDA card only
    assert check["losses_streamed"] == check["losses_resident"] and check["adapters_compared"]
    asserted.train(_loader(2))

    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS")
    _validated(monkeypatch)
    plain = _trainer(base, tmp_path / "v")
    assert not (tmp_path / "v" / "card_check.json").exists()  # a validated run: no check
    plain.train(_loader(2))
    assert asserted.history.losses == plain.history.losses


def test_a_card_on_the_machine_leaves_the_check_and_the_run_on_the_cpu(base, tmp_path,
                                                                     monkeypatch):
    """As on a host with a GPU, the card hidden as every test here runs: the trainer computes
    on the CPU, and the check measures no card's peak (resident_peak_bytes_measured is a CUDA
    card's alone)."""
    from poros.moe import card_check

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)  # a card, under the fixture
    card = hidden_card()
    try:
        monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
        trainer = _trainer(base, tmp_path / "a")
        assert trainer.device.type == "cpu" and card_check._free_bytes(trainer.device) is None
        check = json.loads((tmp_path / "a" / "card_check.json").read_text())
        assert check["passed"] and "resident_peak_bytes_measured" not in check
    finally:
        card.undo()

def test_the_python_assertion_takes_the_same_route(base, tmp_path):
    with registry.asserted("inkling2_loop"):
        trainer = _trainer(base, tmp_path / "a")
    assert trainer.block_manager is None and getattr(trainer.model, "poros_visits", False)
    assert json.loads((tmp_path / "a" / "card_check.json").read_text())["passed"]


def test_a_check_that_differs_stops_the_run_before_training(base, tmp_path, monkeypatch):
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    real = card_check.arm

    def off_by_one_bit(load, moe_config, streamed, seed, device):
        got = real(load, moe_config, streamed, seed, device)
        if streamed:
            got["losses"][-1] = torch.nextafter(got["losses"][-1], torch.tensor(1e9))
        return got

    monkeypatch.setattr(card_check, "arm", off_by_one_bit)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(PorosStepCheckError) as err:
        _trainer(base, tmp_path / "a")
    assert err.value.code == "E_STEP_CHECK" and err.value.witness["differs"] == ["losses"]
    assert err.value.info.message == card_check.FAILED.format(model_type="inkling2_loop",
                                                              what="losses")
    assert not list((tmp_path / "a").glob("checkpoint-*"))


def test_a_card_without_room_for_the_resident_arm_is_refused(base, tmp_path, monkeypatch):
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    monkeypatch.setattr(card_check, "_free_bytes", lambda device: 2**20)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    loads = []
    monkeypatch.setattr(card_check, "arm", lambda *a: loads.append(a))
    with pytest.raises(PorosStepCheckError) as err:
        _trainer(base, tmp_path / "a")
    assert not loads and err.value.witness["differs"] == ["no room"]


def test_without_an_assertion_it_never_takes_the_dense_route(base, tmp_path):
    """Not asserted, the carried family is refused in every arch-check mode: warn and off used
    to send it down the dense route."""
    from poros.core.errors import PorosArchNotValidatedError

    for mode in ("error", "warn", "off"):
        with pytest.raises(PorosArchNotValidatedError):
            _trainer(base, tmp_path / mode, blockwise_arch_check=mode)


# Once per run, at the start of training only (evaluation and export take none), and what the
# check opens and allocates does not outlive it.
@pytest.fixture
def counted(monkeypatch):
    from poros.moe import card_check

    real, calls = card_check.arm, []

    def arm(*a):
        calls.append(a[2])
        return real(*a)

    monkeypatch.setattr(card_check, "arm", arm)
    return calls


def test_a_trainer_for_evaluation_or_export_runs_no_check_and_takes_no_update(
        base, tmp_path, monkeypatch, counted):
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "card_check.json").write_text('{"kept": true}\n')
    trainer = _trainer(base, folder, for_training=False)
    assert counted == [] and trainer.card_check is None
    assert (folder / "card_check.json").read_text() == '{"kept": true}\n'
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(1))
    assert err.value.info.message == card_check.UNCHECKED.format(model_type="inkling2_loop")


def test_eval_and_export_of_an_asserted_run_leave_its_check_alone(base, tmp_path, monkeypatch,
                                                                  counted):
    from typer.testing import CliRunner

    from poros.cli.main import app
    from poros.cli.verbs import evaluate_pass
    from poros.core.config import PorosConfig

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    run = tmp_path / "run"
    trainer = _trainer(base, run)
    trainer.train(_loader(2))
    trainer.save(str(run))
    assert counted == [True, False]
    said = (run / "card_check.json").read_bytes()
    evaluate_pass.engine(PorosConfig(model_name_or_path=str(base), output_dir=str(run)))
    res = CliRunner().invoke(app, ["export", str(run), "-o", str(tmp_path / "merged")])
    assert res.exit_code == 0, res.output
    assert counted == [True, False] and (run / "card_check.json").read_bytes() == said


def test_a_resume_reuses_a_matching_check_and_runs_it_again_on_a_difference(
        base, tmp_path, monkeypatch, counted):
    import os

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    first = _trainer(base, tmp_path / "a", max_steps=2, save_steps=1)
    first.train(_loader(2))
    assert counted == [True, False]
    resumed = _trainer(base, tmp_path / "a", max_steps=3)  # the same model, card, software
    assert counted == [True, False] and resumed.card_check["passed"]
    resumed.train(_loader(2), resume_from=str(tmp_path / "a" / "checkpoint-1"))
    shard = sorted(base.glob("*.safetensors"))[0]
    os.utime(shard, ns=(shard.stat().st_atime_ns, shard.stat().st_mtime_ns + 10**9))
    _trainer(base, tmp_path / "a")  # its weights' files changed: checked again
    assert counted == [True, False, True, False]
    _trainer(base, tmp_path / "a", lora_dropout=0.0)  # another setting the check ran with
    assert counted == [True, False, True, False, True, False]


def test_an_unsized_model_out_of_memory_is_no_room_and_lets_go_of_what_it_held(tmp_path):
    import weakref

    from poros.core.config import PorosConfig
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    held = []

    def load():
        partly = torch.ones(1 << 20)  # what a load had made before it ran out
        held.append(weakref.ref(partly))
        raise MemoryError

    config = PorosConfig(model_name_or_path=str(tmp_path), output_dir=str(tmp_path / "run"))
    with pytest.raises(PorosStepCheckError) as err:
        card_check.run("inkling2_loop", config, torch.device("cpu"), load=load,
                       moe_config=lambda m, s: None, model_json=None)
    said = err.value.witness
    assert said["differs"] == ["no room"] and said["error"] == "MemoryError"
    assert err.value.info.message == card_check.NO_ROOM_UNSIZED.format(model_type="inkling2_loop")
    assert held and held[0]() is None  # released, though the error's frames held it


def _open_files() -> set:
    import os

    return {os.readlink(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd")
            if os.path.exists(f"/proc/self/fd/{fd}")}


@pytest.mark.skipif(not __import__("os").path.isdir("/proc/self/fd"), reason="Linux /proc")
def test_no_thread_or_file_of_the_check_outlives_it_on_the_ssd_store(base, tmp_path,
                                                                     monkeypatch):
    import threading

    from poros.moe import card_check

    real, seen = card_check.run, {}

    def watched(*a, **k):
        before = (set(threading.enumerate()), _open_files())
        out = real(*a, **k)
        seen["threads"] = set(threading.enumerate()) - before[0]
        seen["files"] = {f for f in _open_files() - before[1] if f.endswith(".sss")}
        return out

    monkeypatch.setattr(card_check, "run", watched)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    _trainer(base, tmp_path / "a", store="ssd", store_path=str(tmp_path / "sss"))
    assert list((tmp_path / "sss").rglob("*.sss"))  # the arms read their experts from the SSD
    assert seen == {"threads": set(), "files": set()}, seen


# Where the whole model's resident arm cannot fit the card: the comparison on a slice of the
# user's own checkpoint, the loop kept whole.
REAL = __import__("pathlib").Path(__file__).parent.parent / "metal" / "real_configs"


#: Resident-arm peaks measured on an RTX 4090 (GiB allocated; scripts/moe_absolute_gate.py
#: --loader streamed --steps 4 --lora-dropout 0.05, one row a step, real Inkling 2 Mini weights,
#: tree 527bfc578): (layers, experts, tokens, expert format) -> peak.
MEASURED = {
    (18, 9, 256, "released"): 7.68,
    (18, 9, 512, "released"): 11.76,
    (18, 9, 512, "nf4"): 11.70,
    (24, 9, 256, "released"): 8.42,
    (24, 9, 512, "released"): 12.54,
}
#: The full model's resident arm ran out of memory there: allocated, plus what it asked for.
FULL_OUT_OF_MEMORY = {256: 21.4 + 782 / 1024, 512: 21.4 + 1.53}


@pytest.mark.parametrize("shape", sorted(MEASURED), ids=lambda s: "-".join(map(str, s)))
def test_the_arithmetic_reproduces_the_measured_slice_peaks(shape):
    """Never below a measured peak, and at most 5% above it."""
    from poros.moe import card_check

    raw = json.loads((REAL / "inkling_2_mini.json").read_text())
    layers, experts, tokens, held = shape
    predicted = card_check.resident_bytes(raw, held, layers, experts, tokens) / 2**30
    assert MEASURED[shape] <= predicted <= MEASURED[shape] * 1.05, (predicted, MEASURED[shape])


def test_the_arithmetic_says_the_full_mini_does_not_fit_a_24_gb_card_resident():
    """Measured on an RTX 4090 (24 GB): the full Inkling 2 Mini's resident arm ran out of memory
    in its first backward at every setting tried. At the check's settings the arithmetic must say
    it does not fit there and sends the check to a slice with the loop; a 48 GB card holds it."""
    from poros.moe import card_check

    raw = json.loads((REAL / "inkling_2_mini.json").read_text())
    for tokens, failed_at in FULL_OUT_OF_MEMORY.items():
        assert card_check.resident_bytes(raw, "released", tokens=tokens) / 2**30 > failed_at
    rtx_4090, card_48 = int(23.5 * 2**30), int(47 * 2**30)  # free, with nothing else on them
    for held in ("released", "nf4"):
        assert card_check.resident_bytes(raw, held) > rtx_4090 * card_check.SAFETY, held
        form, (layers, experts), planned = card_check.decide(raw, held, rtx_4090)
        assert form == "slice" and layers >= 18 and 9 <= experts < 128 and planned < rtx_4090
        assert card_check.decide(raw, held, card_48)[0] == "whole", held


def test_a_slice_keeps_the_loop_and_its_formats(base, tmp_path):
    from safetensors import safe_open

    from poros.moe.inkling2 import formats
    from poros.moe.inkling2.config import text_config_of
    from poros.moe.inkling2.slice import cut, prefixes

    raw = json.loads((base / "config.json").read_text())
    assert prefixes(raw["text_config"]) == [6, 4]  # the loop is 2-4: never cut inside it
    kept = cut(base, tmp_path / "s", 4, 3)
    assert kept["loop"] == [2, 4] and kept["passes"] == 3
    text = text_config_of(json.loads((tmp_path / "s" / "config.json").read_text()))
    assert (text.num_hidden_layers, text.n_routed_experts, text.num_experts_per_tok) == (4, 3, 2)
    assert (text.loop_layer_index_start, text.loop_layer_index_end) == (2, 4)
    names = formats.checkpoint_names(str(tmp_path / "s"))
    assert formats.checkpoint_state(names) == formats.QUANTIZED  # released bytes, kept
    assert not any(".layers.4." in n or ".layers.5." in n or "visual" in n for n in names)
    with safe_open(str(next((tmp_path / "s").glob("*.safetensors"))), "pt") as f:
        for name in f.keys():
            if name.endswith("experts.w13_weight") or name.endswith("gate.weight"):
                assert f.get_tensor(name).shape[0] == 3, name


def _slices(run_folder):
    """The slice folders the check left in a run's folder."""
    from poros.moe import card_check

    return sorted(run_folder.glob(card_check.SLICE_FOLDER + "-*"))


def _cut_here(run_folder, path):
    """``path`` is a slice folder the check made in ``run_folder``."""
    from pathlib import Path

    from poros.moe import card_check

    path = Path(path)
    return path.parent == run_folder and path.name.startswith(card_check.SLICE_FOLDER + "-")


@pytest.fixture
def small_card(base, monkeypatch):
    """A card whose free memory holds a slice's resident arm but not the whole model's."""
    from poros.moe import card_check

    raw = json.loads((base / "config.json").read_text())
    whole = card_check.resident_bytes(raw, "released")
    free = int(card_check.resident_bytes(raw, "released", 6, 7) / card_check.SAFETY) + 1
    assert whole > free * card_check.SAFETY
    monkeypatch.setattr(card_check, "_free_bytes", lambda device: free)
    loads = []
    import poros.moe.load

    real = poros.moe.load.load_moe_streamed
    monkeypatch.setattr(poros.moe.load, "load_moe_streamed",
                        lambda path, *a, **k: loads.append(str(path)) or real(path, *a, **k))
    return loads


def test_a_card_too_small_for_the_whole_model_checks_a_slice_and_removes_it(
        base, tmp_path, monkeypatch, small_card):
    from poros.moe import card_check

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a")
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    assert check["passed"] and check["form"] == "slice", check
    assert check["slice"]["loop"] == [2, 4] and check["slice"]["layers"] >= 4
    assert (check["slice"]["layers"], check["slice"]["experts"]) != (6, 8)
    assert check["tokens"] == card_check.ROWS * card_check.LENGTH and check["steps"] == 2
    sliced = small_card[0]
    assert _cut_here(tmp_path / "a", sliced)
    assert small_card == [sliced, sliced, str(base)]  # both arms on it, then the run
    assert _slices(tmp_path / "a") == []  # removed after the check
    trainer.train(_loader(2))


def test_a_checkpoint_where_the_slice_would_go_is_never_deleted(base, tmp_path, monkeypatch,
                                                                small_card):
    """The slice goes into a folder its attempt made: a checkpoint (and anything else) at
    <output_dir>/card_check_slice is read, never removed."""
    import shutil

    from poros.moe import card_check

    there = tmp_path / "a" / card_check.SLICE_FOLDER
    shutil.copytree(base, there)
    (there / "notes.txt").write_text("mine")
    before = sorted(p.name for p in there.iterdir())
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    _trainer(there, tmp_path / "a")
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    assert check["passed"] and check["form"] == "slice", check
    assert sorted(p.name for p in there.iterdir()) == before
    assert (there / "notes.txt").read_text() == "mine"
    assert _cut_here(tmp_path / "a", small_card[0]) and small_card[0] != str(there)
    assert _slices(tmp_path / "a") == []


def test_the_slice_is_kept_where_asked(base, tmp_path, monkeypatch, small_card):
    from poros.moe import card_check

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    monkeypatch.setenv(card_check.KEEP_SLICE_ENV, "1")
    _trainer(base, tmp_path / "a")
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    (kept,) = _slices(tmp_path / "a")
    assert (kept / "config.json").is_file()
    assert check["slice"]["kept_at"] == str(kept)


def test_a_one_bit_difference_on_the_slice_stops_the_run(base, tmp_path, monkeypatch,
                                                         small_card):
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    real = card_check.arm

    def off_by_one_bit(load, moe_config, streamed, seed, device):
        got = real(load, moe_config, streamed, seed, device)
        if streamed:
            got["losses"][0] = torch.nextafter(got["losses"][0], torch.tensor(1e9))
        return got

    monkeypatch.setattr(card_check, "arm", off_by_one_bit)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(PorosStepCheckError) as err:
        _trainer(base, tmp_path / "a")
    assert err.value.witness["form"] == "slice" and err.value.witness["differs"] == ["losses"]
    assert _cut_here(tmp_path / "a", small_card[0])
    assert small_card == [small_card[0]] * 2  # the run: never
    assert _slices(tmp_path / "a") == []


def test_no_room_on_the_disk_for_the_slice_is_refused_before_it_is_cut(base, tmp_path,
                                                                        monkeypatch, small_card):
    import shutil
    from collections import namedtuple

    from poros.core.errors import PorosDiskError
    from poros.moe import card_check

    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10, 10, 0))
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(PorosDiskError):
        _trainer(base, tmp_path / "a")
    assert small_card == [] and _slices(tmp_path / "a") == []


# The slice goes on every way out; the disk check counts its own SSD store; out of memory in
# any of torch's forms is no room.
@pytest.mark.parametrize("stop", [OSError(28, "No space left on device"), KeyboardInterrupt()],
                         ids=["full disk", "interrupt"])
def test_a_cut_that_stops_leaves_no_slice_behind(base, tmp_path, monkeypatch, small_card, stop):
    from poros.moe import card_check
    from poros.moe.inkling2 import slice as slicer

    def partly(src, dst, layers, experts):
        dst.mkdir(parents=True, exist_ok=True)  # the check made it; the slicer may too
        (dst / "model-00001-of-00003.safetensors").write_bytes(b"\0" * 4096)  # partly written
        raise stop

    monkeypatch.setattr(slicer, "cut", partly)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(type(stop)):
        _trainer(base, tmp_path / "a")
    assert small_card == [] and _slices(tmp_path / "a") == []


def test_the_disk_check_counts_the_slice_s_own_ssd_store(base, tmp_path, monkeypatch,
                                                         small_card):
    from poros.core.errors import PorosDiskError
    from poros.moe import card_check

    raw = json.loads((base / "config.json").read_text())
    _, (layers, experts), _ = card_check.decide(raw, "released", card_check._free_bytes(None))
    alone = card_check.slice_bytes(base, layers, experts)
    with_store = card_check.slice_bytes(base, layers, experts, ssd=True)
    assert with_store > alone * 1.05 + 1
    monkeypatch.setattr(card_check, "_disk_free", lambda path: int(alone * 1.05) + 1)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(PorosDiskError):  # room for the cut, not for the cut and its store
        _trainer(base, tmp_path / "a", store="ssd", store_path=str(tmp_path / "sss"))
    assert small_card == [] and _slices(tmp_path / "a") == []
    _trainer(base, tmp_path / "b")  # the RAM store: the cut alone, which fits
    assert json.loads((tmp_path / "b" / "card_check.json").read_text())["form"] == "slice"


@pytest.mark.parametrize("error, no_room", [
    (RuntimeError("CUDA error: out of memory"), True),  # what a cuBLAS allocation raises
    (RuntimeError("CUBLAS_STATUS_ALLOC_FAILED: out of memory"), True),
    (RuntimeError("an unrelated failure"), False),
])
def test_out_of_memory_as_a_plain_runtime_error_is_no_room(tmp_path, error, no_room):
    from poros.core.config import PorosConfig
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    def load():
        raise error

    config = PorosConfig(model_name_or_path=str(tmp_path), output_dir=str(tmp_path / "run"))
    expected = PorosStepCheckError if no_room else RuntimeError
    with pytest.raises(expected) as err:
        card_check.run("inkling2_loop", config, torch.device("cpu"), load=load,
                       moe_config=lambda m, s: None, model_json=None)
    if no_room:
        assert err.value.witness["differs"] == ["no room"]
    else:
        assert err.value is error


# The witness: every visit's recompute against its forward, every step, for an asserted run.
def test_the_witness_sees_every_visit_of_every_micro_batch(base, tmp_path, monkeypatch):
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", gradient_accumulation_steps=2)
    runner = trainer.model.get_decoder().poros_visit_runner
    assert trainer._witness is runner.witness and runner.witness is not None
    assert trainer.config.ran_compute["visit_witness"] == "on"
    trainer.train(_loader(4))
    visits = len(runner.schedule)  # 6 layers, layers 2 and 3 three times: 10
    assert visits == 10
    # every visit's outputs, and every expert function's second evaluation (one per visit)
    assert trainer._witness.remats_per_forward == visits
    assert trainer._witness.forwards == 2 * 2 * visits
    assert trainer._witness.compared == 2 * 2 * (visits + visits)
    assert trainer._witness.mismatches == 0


def _flip_once(monkeypatch, trainer, visit, occurrence):
    """Flip one bit of one frozen weight of ``visit``'s layer for its recompute number
    ``occurrence`` (from 1), and put it back after: that visit's forward and recompute differ."""
    from poros.moe.inkling2.visits import VisitRunner

    layer = trainer.model.get_decoder().layers[visit[0]]
    weight = next(p for p in layer.parameters()
                  if not p.requires_grad and p.dtype == torch.bfloat16 and p.dim() == 2)
    real, seen = VisitRunner.run_visit, []

    def run_visit(self, key, tensors):
        hit = torch.is_grad_enabled() and (key.layer, key.pass_idx) == visit
        if hit:
            seen.append(key)
        flip = hit and len(seen) == occurrence
        if flip:
            weight.data.view(torch.int16)[0, 0] ^= 0x0040
        try:
            return real(self, key, tensors)
        finally:
            if flip:
                weight.data.view(torch.int16)[0, 0] ^= 0x0040

    monkeypatch.setattr(VisitRunner, "run_visit", run_visit)


def test_a_corrupted_recompute_stops_the_run_at_that_visit(base, tmp_path, monkeypatch):
    from poros.core.errors import PorosStepCheckError

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", max_steps=3)
    # the second step's first micro-batch
    _flip_once(monkeypatch, trainer, (3, 1), trainer.config.gradient_accumulation_steps + 1)
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(3))
    said = err.value.witness
    assert said["step"] == 2 and said["first_visit"] == {"layer": 3, "pass": 1}, said
    assert said["mismatches"] == 1 and len(trainer.history.losses) == 1  # step 2 not applied
    events = [json.loads(x) for x in (tmp_path / "a" / "events.jsonl").read_text().splitlines()]
    assert any(e["event_type"] == "error" and e["data"]["witness"]["first_visit"]
               == {"layer": 3, "pass": 1} for e in events)


def test_the_witness_changes_no_bit_and_a_validated_run_has_none(base, tmp_path, monkeypatch):
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    on = _trainer(base, tmp_path / "on", gradient_accumulation_steps=2)
    on.train(_loader(4))
    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS")
    _validated(monkeypatch)
    off = _trainer(base, tmp_path / "off", gradient_accumulation_steps=2)
    assert off._witness is None and off.model.get_decoder().poros_visit_runner.witness is None
    assert "visit_witness" not in (off.config.ran_compute or {})
    off.train(_loader(4))
    assert on.history.losses == off.history.losses
    assert on.history.grad_norms == off.history.grad_norms
    trained = dict(off.model.named_parameters())
    for name, param in on.model.named_parameters():
        if param.requires_grad:
            assert torch.equal(param, trained[name]), name


# Third pass: the witness's gaps (W1-W3), the adapters in the arithmetic and one retry (F1),
# and the facts the arithmetic must never be under (F2).
def test_a_recompute_whose_forward_was_not_kept_stops_the_step_naming_it(base, tmp_path,
                                                                           monkeypatch):
    from poros.core.errors import PorosStepCheckError
    from poros.moe.inkling2.witness import VisitWitness

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", max_steps=3, gradient_accumulation_steps=2)
    real, kept = VisitWitness.saw, []

    def saw(self, key, outs, recompute):
        real(self, key, outs, recompute)
        if not recompute and (key.layer, key.pass_idx) == (3, 1):
            kept.append(key)
            if len(kept) == 3:  # the second update's first micro-batch: dropped
                self._kept.pop((3, 1))

    monkeypatch.setattr(VisitWitness, "saw", saw)
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(4))
    said = err.value.witness
    assert said["step"] == 2 and said["missing_visits"] == [{"layer": 3, "pass": 1}], said
    assert said["first_visit"] == {"layer": 3, "pass": 1} and said["first_check"] == "missing"
    assert (said["compared"], said["expected"]) == (39, 40)  # 2 x (10 visits + 10 remats)
    assert len(trainer.history.losses) == 1
    # the record follows each update: the one that failed compared 39
    assert trainer.config.ran_compute["visit_witness_compared_per_update"] == 39


def test_a_failure_mid_backward_lets_go_of_what_the_witness_kept(base, tmp_path, monkeypatch):
    from poros.moe.inkling2.visits import VisitRunner

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a")
    witness, real, held = trainer._witness, VisitRunner.run_visit, []

    def run_visit(self, key, tensors):
        if torch.is_grad_enabled() and (key.layer, key.pass_idx) == (3, 0):
            held.append(len(witness._kept))
            raise RuntimeError("injected, mid-backward")
        return real(self, key, tensors)

    monkeypatch.setattr(VisitRunner, "run_visit", run_visit)
    with pytest.raises(RuntimeError, match="injected"):
        trainer.train(_loader(2))
    assert held and held[0] > 0  # it held the forward's outputs when the backward failed
    assert witness._kept == {} and witness._flags == [] and witness._passes == 0


def test_with_the_witness_on_the_output_reuse_stays_off_and_says_why(base, tmp_path,
                                                                     monkeypatch):
    import poros.sss.tune

    monkeypatch.setattr(poros.sss.tune, "growth_room", lambda *a, **k: 2**40)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    asserted = _trainer(base, tmp_path / "a")
    asserted.compute._full = (1, 1, 16)
    assert asserted.compute._visit_reuse(asserted.model, 0) == 0
    ran = asserted.config.ran_compute
    assert ran["moe_visit_reuse"] is False and "visit witness" in ran["moe_visit_reuse_reason"]
    assert "expert compute" in ran["visit_witness_covers"]
    runner = asserted.model.get_decoder().poros_visit_runner
    assert not any(b.reuse_remat_output for layer in range(6) for b in runner._managed_blocks(
        layer))
    monkeypatch.delenv("POROS_USER_ASSERTED_ARCHS")
    _validated(monkeypatch)
    validated = _trainer(base, tmp_path / "v")  # untouched: the reuse goes on where it fits
    validated.compute._full = (1, 1, 16)
    assert validated.compute._visit_reuse(validated.model, 0) > 0
    assert validated.config.ran_compute["moe_visit_reuse"] is True


def test_a_flipped_expert_weight_in_a_recompute_stops_the_run(base, tmp_path, monkeypatch):
    """One bit of a decoded expert weight of layer 3, flipped for one recompute of (3, 1) only:
    the visit's expert compute differs from its forward's, and the witness sees it."""
    import poros.moe.store
    from poros.core.errors import PorosStepCheckError
    from poros.moe.inkling2.visits import VisitRunner

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", max_steps=3)
    real_visit, real_decode, state = VisitRunner.run_visit, poros.moe.store.decode_experts, {}
    state["n"] = 0
    second = trainer.config.gradient_accumulation_steps + 1  # the second update's first pass

    def run_visit(self, key, tensors):
        hit = torch.is_grad_enabled() and (key.layer, key.pass_idx) == (3, 1)
        state["n"] += hit
        state["flip"] = hit and state["n"] == second
        try:
            return real_visit(self, key, tensors)
        finally:
            state["flip"] = False

    def decode_experts(block, keys, tensor_name):
        out = real_decode(block, keys, tensor_name)
        if state.get("flip") and block.layer_idx == 3:
            out = out.clone()
            out.view(torch.int16).view(-1)[0] ^= 0x0040
        return out

    monkeypatch.setattr(VisitRunner, "run_visit", run_visit)
    monkeypatch.setattr(poros.moe.store, "decode_experts", decode_experts)
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(3))
    assert err.value.witness["first_visit"] == {"layer": 3, "pass": 1}
    assert err.value.witness["step"] == 2


def test_the_arithmetic_rises_with_rank_and_experts():
    from poros.moe import card_check

    raw = json.loads((REAL / "inkling_2_mini.json").read_text())
    at = [card_check.resident_bytes(raw, "released", 24, k, rank=r)
          for r in (16, 64) for k in (9, 91)]
    assert at[0] < at[1] and at[2] < at[3] and at[0] < at[2] and at[1] < at[3]
    # the expert adapters and their gradients: rank 16 -> 64 at 91 experts is gigabytes
    assert at[3] - at[1] > 3 * 2**30


def test_a_slice_out_of_memory_is_tried_once_smaller(base, tmp_path, monkeypatch, small_card):
    from poros.moe import card_check

    real, tried = card_check._compare_arms, []

    def compare(model_type, config, device, load, moe_config):
        tried.append(1)
        if len(tried) == 1:
            return {"passed": False, "differs": ["no room"], "error": "OutOfMemoryError",
                    "seconds": 0.0}
        return real(model_type, config, device, load, moe_config)

    monkeypatch.setattr(card_check, "_compare_arms", compare)
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    _trainer(base, tmp_path / "a")
    check = json.loads((tmp_path / "a" / "card_check.json").read_text())
    first, second = check["attempts"]
    assert first["error"] == "OutOfMemoryError" and second["passed"] and check["passed"]
    assert second["slice"]["layers"] == first["slice"]["layers"]  # the loop and formats stay
    assert 3 <= second["slice"]["experts"] < first["slice"]["experts"]  # floor: top-k + 1
    assert check["slice"] == second["slice"] and "error" not in check
    assert _slices(tmp_path / "a") == []


def test_a_second_out_of_memory_refuses(base, tmp_path, monkeypatch, small_card):
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    monkeypatch.setattr(card_check, "_compare_arms", lambda *a: {
        "passed": False, "differs": ["no room"], "error": "OutOfMemoryError", "seconds": 0.0})
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    with pytest.raises(PorosStepCheckError) as err:
        _trainer(base, tmp_path / "a")
    assert len(err.value.witness["attempts"]) == 2
    assert err.value.info.message == card_check.NO_ROOM_UNSIZED.format(model_type="inkling2_loop")


@pytest.mark.parametrize("tokens, held", [(256, "released"), (512, "released"), (512, "nf4")])
def test_the_full_model_is_never_predicted_under_its_measured_failure(tokens, held):
    """The full model's resident arm ran out of memory on the RTX 4090 with 21.4 to 21.9 GiB
    allocated (released at 256 and 512 tokens, NF4 at 512): never predicted under 21.9."""
    from poros.moe import card_check

    raw = json.loads((REAL / "inkling_2_mini.json").read_text())
    assert card_check.resident_bytes(raw, held, tokens=tokens) / 2**30 > 21.9


# Fourth pass: a caught failure in poros.Run cannot let a flagged gradient through (P1), and the
# expert function's second evaluation, the one the gradients come from, is compared (P2).
def _run(base, folder, monkeypatch):
    from poros.train.run import Run

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, folder)
    return trainer, Run.from_trainer(trainer)


def _batch(seed):
    from poros.train.batch import Batch, Datum

    return Batch([Datum.from_sequence(tiny.ids(1, 16, seed=seed)[0].tolist())])


def _refuses_after(monkeypatch):
    """A loss function that raises, as a user's might: after the forward, before the backward."""
    def loss(lp, sub, **_):
        raise ValueError("a loss that fails")

    return loss


def _adapters(trainer):
    return {n: p.detach().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}


@pytest.mark.parametrize("flagged", [True, False], ids=["flagged first", "nothing flagged"])
def test_a_swallowed_failure_in_run_cannot_let_an_update_through(base, tmp_path, monkeypatch,
                                                                 flagged):
    from poros.core.errors import PorosStepCheckError

    trainer, run = _run(base, tmp_path / "a", monkeypatch)
    before = _adapters(trainer)
    if flagged:
        _flip_once(monkeypatch, trainer, (3, 1), 1)  # b1's recompute of (3, 1) differs
    run.forward_backward(_batch(1))
    with pytest.raises(ValueError, match="a loss that fails"):
        run.forward_backward(_batch(2), loss=_refuses_after(monkeypatch))  # the caller catches it
    with pytest.raises(PorosStepCheckError) as err:
        run.optim_step()
    said = err.value.witness
    if flagged:  # the flag from b1 is still there
        assert said["first_visit"] == {"layer": 3, "pass": 1}
        assert said["first_check"] == "visit outputs"
    else:  # b2's forward ran and nothing of it was compared: the full count is still demanded
        assert said["first_check"] == "fewer than expected" and said["compared"] == 20
        assert said["expected"] == 40
    after = _adapters(trainer)
    assert all(torch.equal(before[n], after[n]) for n in before)  # nothing applied


def test_the_classic_loop_stops_at_a_failed_pass_and_applies_nothing(base, tmp_path,
                                                                      monkeypatch):
    from poros.moe.inkling2.visits import VisitRunner

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", gradient_accumulation_steps=2)
    before, real, seen = _adapters(trainer), VisitRunner.run_visit, []

    def run_visit(self, key, tensors):
        if torch.is_grad_enabled() and (key.layer, key.pass_idx) == (3, 0):
            seen.append(key)
            if len(seen) == 2:  # the second micro-batch's backward
                raise ValueError("failed pass")
        return real(self, key, tensors)

    monkeypatch.setattr(VisitRunner, "run_visit", run_visit)
    with pytest.raises(ValueError, match="failed pass"):
        trainer.train(_loader(4))
    assert trainer.history.losses == [] and trainer.global_step == 0
    after = _adapters(trainer)
    assert all(torch.equal(before[n], after[n]) for n in before)


def test_a_flipped_expert_weight_in_the_backward_s_second_evaluation_stops_the_run(
        base, tmp_path, monkeypatch):
    """One bit of a decoded expert weight of layer 3, flipped between the recompute of (3, 1)
    and its expert function's second evaluation (the one the gradients come from): the visit's
    outputs agree, and the rematerialization's compare stops the run, naming the visit."""
    import poros.moe.modules
    from poros.core.errors import PorosStepCheckError
    from poros.moe.inkling2.visits import VisitRunner

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", max_steps=3)
    cache = poros.moe.modules.EXPERT_DQ_CACHE
    real_scope, real_get, state = VisitRunner.backward_scope, cache.get, {"n": 0, "in": None}
    second = trainer.config.gradient_accumulation_steps + 1  # the second update's first pass

    def backward_scope(self, key):
        visit = (key.layer, key.pass_idx)
        state["n"] += visit == (3, 1)
        state["in"] = visit if visit != (3, 1) or state["n"] == second else None
        return real_scope(self, key)

    def get(block, keys, tensor_name):
        out = real_get(block, keys, tensor_name)
        if torch.is_grad_enabled() and state["in"] == (3, 1) and block.layer_idx == 3:
            out = out.clone()  # the second evaluation runs under grad, the recompute's does not
            out.view(torch.int16).view(-1)[0] ^= 0x0040
        return out

    monkeypatch.setattr(VisitRunner, "backward_scope", backward_scope)
    monkeypatch.setattr(cache, "get", get)
    with pytest.raises(PorosStepCheckError) as err:
        trainer.train(_loader(3))
    said = err.value.witness
    assert said["first_visit"] == {"layer": 3, "pass": 1} and said["step"] == 2
    assert said["first_check"] == "expert rematerialization"
    assert "second evaluation" in trainer.config.ran_compute["visit_witness_covers"]


# Fifth pass: a stop is final for its update (P1b), in poros.Run and in the classic loop, and a
# caller can drop an update on purpose (Run.discard).
def _flip_toggle(monkeypatch, trainer, visit):
    """Like _flip_once, but on every recompute of ``visit`` while ``state["on"]``."""
    from poros.moe.inkling2.visits import VisitRunner

    layer = trainer.model.get_decoder().layers[visit[0]]
    weight = next(p for p in layer.parameters()
                  if not p.requires_grad and p.dtype == torch.bfloat16 and p.dim() == 2)
    real, state = VisitRunner.run_visit, {"on": True}

    def run_visit(self, key, tensors):
        flip = state["on"] and torch.is_grad_enabled() and (key.layer, key.pass_idx) == visit
        if flip:
            weight.data.view(torch.int16)[0, 0] ^= 0x0040
        try:
            return real(self, key, tensors)
        finally:
            if flip:
                weight.data.view(torch.int16)[0, 0] ^= 0x0040

    monkeypatch.setattr(VisitRunner, "run_visit", run_visit)
    return state


def _only_clean(base, folder, monkeypatch):
    """The adapters of a run that saw only the clean micro-batch, then one update."""
    trainer, run = _run(base, folder, monkeypatch)
    run.forward_backward(_batch(3))
    run.optim_step()
    return _adapters(trainer)


def _same(a, b):
    return all(torch.equal(a[n], b[n]) for n in a) and a.keys() == b.keys()


def test_a_caught_stop_in_run_drops_the_flagged_update(base, tmp_path, monkeypatch):
    from poros.core.errors import PorosStepCheckError

    trainer, run = _run(base, tmp_path / "a", monkeypatch)
    state = _flip_toggle(monkeypatch, trainer, (3, 1))
    run.forward_backward(_batch(1))  # flagged
    state["on"] = False
    with pytest.raises(PorosStepCheckError):
        run.optim_step()  # the caller catches it, and goes on
    assert run._pending == [] and all(p.grad is None for p in trainer.model.parameters())
    assert trainer._witness._flags == [] and trainer._witness._passes == 0
    run.forward_backward(_batch(3))
    run.optim_step()  # passes: only the clean micro-batch's gradient is applied
    assert _same(_adapters(trainer), _only_clean(base, tmp_path / "clean", monkeypatch))


def test_an_intentional_discard_clears_the_update(base, tmp_path, monkeypatch):
    trainer, run = _run(base, tmp_path / "a", monkeypatch)
    state = _flip_toggle(monkeypatch, trainer, (3, 1))
    run.forward_backward(_batch(1))  # flagged, and dropped on purpose
    state["on"] = False
    run.discard()
    assert run._pending == [] and all(p.grad is None for p in trainer.model.parameters())
    witness = trainer._witness
    assert (witness._flags, witness._kept, witness._passes, witness._expected) == ([], {}, 0, 0)
    run.forward_backward(_batch(3))
    run.optim_step()
    assert _same(_adapters(trainer), _only_clean(base, tmp_path / "clean", monkeypatch))


def test_in_the_classic_loop_a_stop_is_final_and_a_new_train_starts_clean(base, tmp_path,
                                                                         monkeypatch):
    """train() zeroes the gradients as it starts: after a caught stop, training again applies
    nothing of the flagged update."""
    from poros.core.errors import PorosStepCheckError

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    trainer = _trainer(base, tmp_path / "a", max_steps=1, gradient_accumulation_steps=1)
    state = _flip_toggle(monkeypatch, trainer, (3, 1))
    with pytest.raises(PorosStepCheckError):
        trainer.train(_loader(1))
    state["on"] = False
    assert trainer.history.losses == []
    trainer.train(_loader(1))
    clean = _trainer(base, tmp_path / "clean", max_steps=1, gradient_accumulation_steps=1)
    clean.train(_loader(1))
    assert _same(_adapters(trainer), _adapters(clean))


# The routed family is carried into setup: a second read of config.json that fails cannot skip
# the check; a carried family loaded without one takes no update.
def test_a_failed_second_read_of_the_config_still_runs_the_check_and_the_witness(
        base, tmp_path, monkeypatch, counted):
    from poros.moe import card_check

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    monkeypatch.setattr(card_check, "needed", lambda config: None)  # offline by then
    trainer = _trainer(base, tmp_path / "a")
    assert counted == [True, False] and trainer.card_check["passed"]
    assert trainer._witness is not None


def test_a_carried_family_loaded_without_the_check_takes_no_update(base, tmp_path, monkeypatch,
                                                                  counted):
    import poros.preflight.start as start
    from poros.core.errors import PorosStepCheckError
    from poros.moe import card_check

    real = start.route

    def unread(trainer, model, startup):  # as if config.json had not been read before the load
        routed = real(trainer, model, startup)
        trainer._routed_asserted = None
        return routed

    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", INKLING)
    monkeypatch.setattr(start, "route", unread)
    monkeypatch.setattr(card_check, "needed", lambda config: None)
    with pytest.raises(PorosStepCheckError) as err:
        _trainer(base, tmp_path / "a")
    carried = registry.carried_moe_types()  # what loaded: the decoder's own type
    assert err.value.info.message in {card_check.NOT_SEEN.format(model_type=t) for t in carried}
    assert counted == []
    evaluating = _trainer(base, tmp_path / "e", for_training=False)  # loads, takes no update
    assert evaluating._card_check_due in carried


def test_a_checkpoint_under_other_names_is_not_cut(base, tmp_path):
    """A checkpoint whose tensors are not under the released names would be copied whole
    beside a config that says it was cut: refused before anything is written."""
    import shutil

    from safetensors.torch import load_file, save_file

    from poros.moe.inkling2 import slice as slicer

    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(base / "config.json", other / "config.json")
    for shard in base.glob("*.safetensors"):
        save_file({k.replace("model.llm.", "model."): v for k, v in load_file(shard).items()},
                  str(other / shard.name))
    raw = json.loads((base / "config.json").read_text())
    layers = slicer.prefixes(slicer.text_of(raw))[0]
    with pytest.raises(ValueError, match="model.llm.layers"):
        slicer.cut(other, tmp_path / "s", layers, 3)
    assert not (tmp_path / "s").exists()
