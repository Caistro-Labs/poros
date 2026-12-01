"""poros/catalog.toml: every name Poros offers is backed by a committed receipt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from poros import catalog as catalog_file
from poros.cli.words.models import by_id, catalog
from poros.core.arch_registry import architectures, validated_status
from tests.benchmark_logs import benchmark_log

ENTRIES = catalog()
PENDING = "PENDING"  # a receipt the release commit's run has to give (data/pending_values.json)
PENDING_VALUES = Path(__file__).parent / "data" / "pending_values.json"


def gate_result_problem(text: str):
    """Why a family gate's result does not back a validated entry, or None: it must end FAILS=0
    and hold no FAIL line. A gate result is known by its content (a FAILS= line), never its
    file's name."""
    fails = [x for x in text.splitlines() if x.startswith("FAILS=")]
    if not fails or fails[-1] != "FAILS=0":
        return f"ends {fails[-1] if fails else 'with no FAILS line'}"
    failed = [x for x in text.splitlines() if x.startswith("FAIL ")]
    return f"{len(failed)} FAIL line(s)" if failed else None


def test_a_gate_result_backs_an_entry_only_with_no_failure():
    ok = "PASS  x:check\nend 2026-11-27\nFAILS=0\n"
    assert gate_result_problem(ok) is None
    assert gate_result_problem(ok.replace("FAILS=0", "FAILS=1")) == "ends FAILS=1"
    assert gate_result_problem("PASS  x:check\n") == "ends with no FAILS line"
    assert gate_result_problem("FAIL  x:moe-gate rc=1\n" + ok) == "1 FAIL line(s)"


def test_ids_are_unique():
    ids = [e.id.lower() for e in ENTRIES]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("e", ENTRIES, ids=[e.id for e in ENTRIES])
def test_entry_is_backed(e):
    assert e.entry in ("dense", "moe") and e.variant in ("base", "instruct", "coder")
    # the registry's own status, whatever this machine is; and validated on each machine the
    # entry trains on: CUDA always, a Mac where it (or its base) has Mac rows (ArchSpec.mac)
    spec = architectures()[e.arch]
    assert validated_status(e.arch) == "validated" and spec.entry == e.entry, e.arch
    base = by_id(e.via) if e.via else None
    if e.metal or (base is not None and base.metal):
        assert spec.mac, f"{e.id} has Mac rows, and {e.arch} is validated on CUDA alone"
    if e.evidence in ("validated", "measured"):  # a parity receipt, or a measured run, of it
        assert not e.via
    elif e.evidence == "none":
        assert not e.via
    else:
        assert e.evidence == "same-shape"
        base = by_id(e.via)
        assert base is not None and base.evidence in ("validated", "measured"), e.via
        assert (base.arch, base.size, base.entry) == (e.arch, e.size, e.entry)
    if e.receipt == PENDING:  # test_no_value_ships_pending refuses it; nothing to read yet
        return
    # the benchmark logs last: without them (poros-benchmarks) the checks above still ran
    if e.evidence in ("validated", "measured"):
        receipt = benchmark_log(e.receipt)
        assert receipt.is_file(), e.receipt
        assert e.id in receipt.read_text(), f"{e.receipt} never names {e.id}"
    text = benchmark_log(e.receipt).read_text(errors="replace") if e.evidence == "validated" \
        else ""
    if any(x.startswith("FAILS=") for x in text.splitlines()):  # a family gate's result
        why = gate_result_problem(text)
        assert why is None, f"{e.receipt}: {why}"
    if e.receipt and e.evidence != "validated":
        assert benchmark_log(e.receipt).is_file()


@pytest.mark.parametrize(
    "e, row",
    [(e, r) for e in ENTRIES for r in e.metal if r.receipt],
    ids=lambda x: getattr(x, "receipt", getattr(x, "id", "")),
)
def test_a_mac_row_with_a_receipt_is_that_receipt(e, row):
    import json

    from poros.metal.table import class_of
    from poros.metal.verify import RECEIPT_SCHEMA

    receipt = json.loads(benchmark_log(row.receipt).read_text())
    pin = receipt["pin"]
    assert receipt["pass"] is True and receipt["schema"] == RECEIPT_SCHEMA
    assert row.device_class.startswith(class_of(f"{pin['chip']} {pin['gpu_cores']}-core GPU"))
    assert receipt["model"] == e.id and (receipt["seq"], receipt["g"]) == (row.seq, row.grad_accum)


def test_no_value_ships_pending():
    """A value the release commit's own run has to give (a catalog receipt, a plan cell, a shape)
    is named in tests/data/pending_values.json with that run until it is filled. While one is
    pending, this fails: nothing ships with one."""
    listed = json.loads(PENDING_VALUES.read_text())["pending"]
    receipts = [e.id for e in ENTRIES if e.receipt == PENDING]
    assert set(receipts) <= {p["model"] for p in listed if p["table"] == "poros/catalog.toml"}, \
        receipts  # a PENDING receipt is listed with the run that fills it
    assert not listed and not receipts, "pending, each from its run:\n" + "\n".join(
        f"  {p['table']}: {p['model']} {p['field']} <- {p['run']}" for p in listed)


# The released config.json of a model whose shape signature the catalog requires, as the tests
# hold it (tests/metal/real_configs): the stored signature must be this file's.
REAL_CONFIGS = {"thinkingmachines/Inkling-2-Mini": "inkling_2_mini.json"}
REQUIRING = [m for m in catalog_file.raw()["model"] if m.get("requires")]


def whole_model_gate_problem(text: str, model: str, row: str, commit: str):
    """Why a family gate's result is not the passing whole-model ``row`` of ``model`` that ran on
    ``commit``, or None. scripts/family_gate.sh writes, in order: an ``env`` line naming the
    tree's commit (``sha <first 12> dirty=0``), each row's header (``--- <row> (<model> @ <rev>
    <mode> <layers>)``, layers 0 for the whole model), the row's checks, and a last line
    ``FAILS=<n>``. Required: that commit, clean; the whole-model row with a passing moe-gate; no
    FAIL line; the file's last non-blank line FAILS=0 (a FAILS=0 followed by an unfinished row's
    header is not a result)."""
    import re

    lines = [x.rstrip() for x in text.splitlines()]
    filled = [x for x in lines if x.strip()]
    if not filled or filled[-1] != "FAILS=0":
        return f"its last line is {filled[-1] if filled else 'nothing'!r}, not FAILS=0"
    if any(x.startswith("FAIL ") for x in lines):
        return "it holds a FAIL line"
    if commit in ("", PENDING):
        return "gate_commit is PENDING: the commit the gate ran on is not named"
    env = [x for x in lines if re.match(r"PASS +env ", x)]
    if not env or f"sha {commit[:12]} dirty=0" not in env[0]:
        seen = env[0][:60] if env else "no env line"
        return f"it did not run on {commit[:12]} with a clean tree ({seen})"
    header = re.compile(rf"^--- {re.escape(row)} \({re.escape(model)} @ \w+ (\S+) (\d+)\)")
    starts = [n for n, x in enumerate(lines) if header.match(x)]
    whole = [n for n in starts if header.match(lines[n]).group(2) == "0"]
    if not whole:
        return f"no whole-model {row} row"
    end = next((n for n in range(whole[0] + 1, len(lines)) if lines[n].startswith("--- ")),
               len(lines))
    if not any(re.match(rf"PASS +{re.escape(row)}:moe-gate ", x) for x in lines[whole[0]:end]):
        return f"its whole-model {row} row has no passing moe-gate"
    return None


@pytest.mark.parametrize("m", REQUIRING, ids=[m["id"] for m in REQUIRING])
def test_a_catalog_model_ships_what_it_requires(m):
    """A model's ``[model.requires]`` (poros/catalog.toml), the evidence behind its values:
    its receipt the family gate's passing whole-model row of it (whole_model_gate_problem),
    run on ``gate_commit``; its plan cell at the full key ``cell`` names with every
    ``cell_fields`` value numeric; its shape signature in poros/plan/shapes.json equal to its
    released config.json's. Fails until the release commit's runs fill them (TONIGHT.md b1, b2),
    whatever the pending list says. (scripts/release.py check-pending reads the tree alone: that
    the records are there, not this evidence.)"""
    from poros.plan.cells import CELLS, SHAPES, shape_signature

    needs, model = m["requires"], m["id"]
    problems = []
    if needs.get("gate"):
        receipt = m.get("receipt", "")
        path = benchmark_log(receipt) if receipt not in ("", PENDING) else None
        if path is None or not path.is_file():
            problems.append(f"receipt {receipt}: no gate result")
        else:
            why = whole_model_gate_problem(path.read_text(errors="replace"), model, m["arch"],
                                           needs.get("gate_commit", ""))
            if why:
                problems.append(f"receipt {receipt}: {why}")
    want = needs.get("cell")
    if want:
        from poros.plan.receipts import Request

        asked = Request(**{**{k: v for k, v in want.items() if k != "gpu"},
                           **dict.fromkeys(needs.get("cell_null", []))})

        def matches(c: dict) -> bool:  # the plan's own match: a key it cannot read is no match
            try:
                return c["key"].get("gpu") == want["gpu"] and asked.matches(c["key"])
            except KeyError:
                return False

        hits = [c for c in CELLS if c["key"].get("model") == model and matches(c)]
        full = [c for c in hits if all(
            isinstance(c["fields"].get(n, {}).get("value"), (int, float))
            for n in needs.get("cell_fields", []))]
        if not full:
            problems.append(f"no cell at {want} with every {needs.get('cell_fields')} measured"
                            " in poros/plan/cells.json")
    if needs.get("shape"):
        stored = SHAPES["models"].get(model)
        if stored is None:
            problems.append("no shape signature in poros/plan/shapes.json")
        elif model in REAL_CONFIGS:
            real = json.loads((Path(__file__).parent / "metal" / "real_configs"
                               / REAL_CONFIGS[model]).read_text())
            if stored["signature"] != shape_signature(real):
                problems.append("its stored shape signature is not its released config's")
    assert not problems, f"{model}: " + "; ".join(problems)


def _release_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "release_under_test", Path(__file__).resolve().parents[1] / "scripts" / "release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("m", REQUIRING, ids=[m["id"] for m in REQUIRING])
def test_the_required_cell_is_the_default_request_s_whole_key(m, monkeypatch, tmp_path):
    """[model.requires.cell] and cell_null name every field the plan's match reads (Request's,
    but ``released``, never a key's, and the GPU), each as make_plan's own request has it for the
    plain command on CUDA (a chat file's recipe, the data's 1,024 tokens, the attention the run's
    setup decides), so a cell with a non-default value (an offload, a cache cap) never stands for
    the plain run; and scripts/release.py's own list of those fields and their defaults is the
    planner's."""
    import dataclasses

    from poros import recipes
    from poros.core.config import PorosConfig
    from poros.core.schemas import PlanGpu
    from poros.plan import make, receipts

    monkeypatch.delenv("POROS_INKLING_ATTENTION", raising=False)
    cell, null = m["requires"]["cell"], m["requires"].get("cell_null", [])
    names = {f.name for f in dataclasses.fields(receipts.Request)} - {"released"}
    assert set(cell) | set(null) == names | {"gpu"}
    made = []

    class Seen(receipts.Request):  # the request make_plan builds, as it builds it
        @classmethod
        def of(cls, *args, **kwargs):
            made.append(receipts.Request.of(*args, **kwargs))
            return made[-1]

    monkeypatch.setattr(make, "Request", Seen)
    chats = tmp_path / "chats.jsonl"  # a chat file: the plain command's sft recipe
    chats.write_text(json.dumps({"messages": [{"role": "user", "content": "hi"},
                                              {"role": "assistant", "content": "hello"}]}) + "\n")
    cfg = PorosConfig(model_name_or_path=m["id"], dataset=str(chats))
    choice = recipes.choose(cfg)  # poros train's order: the loop told, then the recipe applied
    cfg.tell_loop(choice.name)
    recipes.apply(cfg, choice)
    cfg = cfg.model_copy(update={"max_seq_length": cell["seq_len"]})
    gpu = PlanGpu(name=cell["gpu"], total_gib=23.99, free_gib=None, source="spec")
    config = json.loads((Path(__file__).parent / "metal" / "real_configs"
                         / REAL_CONFIGS[m["id"]]).read_text())
    make.make_plan(cfg, model_type=config["model_type"], support="validated", entry=m["entry"],
                   gpu=gpu, model_config=config, looped_attention=cell.get("looped_attention"))
    default = made[0]
    if make._told(cfg):  # make_plan's head, as it keys it
        default = dataclasses.replace(default, head=make._head_key(cfg, config, gpu, default))
    assert {k: getattr(default, k) for k in names} == {**{k: v for k, v in cell.items()
                                                         if k != "gpu"}, **dict.fromkeys(null)}
    release = _release_module()
    assert set(release._KEY_GIVEN) | set(release._KEY_DEFAULT) == names | {"gpu"}
    for name, value in release._KEY_DEFAULT.items():  # what the match reads where a key is silent
        assert receipts._key_value({"path": "sequential"} if name != "path" else {}, name) in (
            value, bool(value)), name


SHA = "0123456789ab" + "c" * 28
WHOLE = ("family_gate: tree t -> o\n"
         f"PASS  env                                sha {SHA[:12]} dirty=0 x\n"
         "--- inkling2_loop (thinkingmachines/Inkling-2-Mini @ 7a67ae23 snapshot 0)\n"
         "PASS  inkling2_loop:check                  validated\n"
         "PASS  inkling2_loop:moe-gate               streamed==resident\n"
         "end 2026-11-27\nFAILS=0\n")


@pytest.mark.parametrize(("text", "commit", "said"), [
    (WHOLE, SHA, None),
    (WHOLE + "--- inkling2_loop (thinkingmachines/Inkling-2-Mini @ 7a67ae23 snapshot 0)\n",
     SHA, "not FAILS=0"),  # a FAILS=0 followed by an unfinished row
    (WHOLE.replace("FAILS=0", "FAILS=5"), SHA, "not FAILS=0"),
    (WHOLE.replace("PASS  inkling2_loop:check", "FAIL  inkling2_loop:check"), SHA, "FAIL line"),
    (WHOLE.replace("snapshot 0", "snapshot 4"), SHA, "no whole-model inkling2_loop row"),
    (WHOLE.replace("PASS  inkling2_loop:moe-gate", "SKIP  inkling2_loop:moe-gate"), SHA,
     "no passing moe-gate"),
    (WHOLE, "f" * 40, "did not run on ffffffffffff"),
    (WHOLE.replace("dirty=0", "dirty=1"), SHA, "did not run on"),
    (WHOLE, PENDING, "gate_commit is PENDING"),
], ids=["passes", "unfinished-row", "fails", "fail-line", "truncated-row", "no-moe-gate",
        "other-commit", "dirty-tree", "commit-pending"])
def test_the_whole_model_gate_check_on_made_up_results(text, commit, said):
    why = whole_model_gate_problem(text, "thinkingmachines/Inkling-2-Mini", "inkling2_loop",
                                   commit)
    assert (why is None) if said is None else (why is not None and said in why), why


def test_the_requirement_check_refuses_what_it_should(monkeypatch):
    """The check above, on made-up records: a failed gate result under another name, a cell at
    another length (or rank), and a stored signature that is not the release's each fail it."""
    from poros.plan import cells

    model = "thinkingmachines/Inkling-2-Mini"
    m = {"id": model, "arch": "inkling2_loop",
         "receipt": "docs/validation/x/fg2_RESULT_harness_before_fix.txt",
         "requires": {**REQUIRING[0]["requires"], "gate_commit": SHA,
                      "cell_fields": ["peak_vram_allocated"]}}
    failed = WHOLE.replace("FAILS=0", "FAILS=5")
    monkeypatch.setattr("tests.test_catalog.benchmark_log", lambda p: _Text(failed))
    key = {**m["requires"]["cell"], **dict.fromkeys(m["requires"]["cell_null"]), "seq_len": 128}
    cell = {"key": key, "fields": {"peak_vram_allocated": {"value": 9.0}}}
    monkeypatch.setattr(cells, "CELLS", [cell])
    monkeypatch.setattr(cells, "SHAPES", {"models": {model: {"signature": {"model_type": "x"}}}})
    with pytest.raises(AssertionError) as said:
        test_a_catalog_model_ships_what_it_requires(m)
    text = str(said.value)
    assert "not FAILS=0" in text and "no cell at" in text and "not its released" in text


class _Text:
    """A stand-in benchmark log: is a file, reads as ``text``."""

    def __init__(self, text: str) -> None:
        self.text = text

    def is_file(self) -> bool:
        return True

    def read_text(self, errors=None) -> str:
        return self.text
