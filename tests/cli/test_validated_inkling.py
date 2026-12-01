"""Inkling 2 Mini validated on CUDA, and on a Mac trained without the flag (``ArchSpec.mac`` True).

On a CUDA host the family is validated: a run takes its MoE route with no flag, no on-card
check and no visit witness, and its results carry no assertion. On a Mac the same registry entry
reads the same (``poros.core.arch_registry.status_here``), so it trains without --unvalidated
(``INKLING_MAC_EVIDENCE``; the catalog's 16 GB M4 row: checked, by a repeat gate).
Config-only folders and the simulated CUDA card of tests/cli/test_unvalidated.py (the Mac's side:
tests/cli/test_mac_looped.py, on its fixture Mac): no weights, no GPU, no network. What holds
for any carried family validated on CUDA alone (its own checks before the download, arch try's
words): tests/cli/test_carried_validated.py."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.cli import test_unvalidated as dense  # noqa: E402

REAL = Path(__file__).parent.parent / "metal" / "real_configs"
TYPES = ("inkling2_loop", "inkling2_loop_text")
say, _config_run = dense.say, dense._config_run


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


def test_off_a_mac_the_registry_says_validated_and_carries_nothing(monkeypatch):
    import poros.core.arch_registry as registry

    monkeypatch.setattr("sys.platform", "linux")
    for name in TYPES:
        assert registry.arch_status(name) == "validated"
        assert registry.validated_status(name) == "validated"
        assert name in registry.validated_arch_types("moe")
    assert not set(TYPES) & registry.carried_moe_types()
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", ",".join(TYPES))
    assert not set(TYPES) & registry.asserted_moe_types()  # nothing to assert: no card check
    assert registry.arch_status("inkling2_loop") == "validated"  # the env never downgrades it


def test_the_status_names_evidence_that_is_in_the_repo():
    import poros.core.arch_registry as registry
    from tests.benchmark_logs import benchmark_log  # the logs live in the companion repository

    assert benchmark_log(registry.INKLING_EVIDENCE).is_file()
    assert benchmark_log(registry.INKLING_MAC_EVIDENCE).is_file()
    for name in TYPES:
        spec = registry._BUILTIN_ARCHITECTURES[name]
        assert (spec.status, spec.parity, spec.entry, spec.mac) == ("validated", "0.00e+00",
                                                                    "moe", True)
        assert registry.INKLING_EVIDENCE in spec.notes


def test_on_a_mac_the_same_entry_reads_as_on_cuda(monkeypatch):
    import poros.core.arch_registry as registry

    monkeypatch.setattr("sys.platform", "darwin")
    for name in TYPES:
        assert registry.arch_status(name) == "validated"
        assert registry.validated_status(name) == "validated"
        assert name in registry.validated_arch_types("moe")
    assert not set(TYPES) & registry.carried_moe_types()
    monkeypatch.setenv("POROS_USER_ASSERTED_ARCHS", ",".join(TYPES))
    assert registry.arch_status("inkling2_loop") == "validated"  # the env never downgrades it


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_cuda_trains_it_without_the_flag(home, capsys):
    """No --unvalidated: a model folder outside the catalog asks only what any validated family's
    does (--allow-unvalidated: no receipt covers that model), and trains with it."""
    from poros.preflight.arch import support_of

    assert support_of("inkling2_loop") == ("validated", "moe")
    model = _inkling(home / "ink")
    argv = ["train", str(model), "--data", "notes.jsonl", "--steps", "3"]
    code, obj = say(argv, home, capsys)
    assert code == 2 and [q["id"] for q in obj["questions"]] == ["not_in_catalog"], obj
    assert "--unvalidated" not in obj["questions"][0]["choices"][0]["command"].split()
    code, obj = say(argv + ["--allow-unvalidated"], home, capsys)
    assert code == 0 and obj["schema"] == "poros.train.v1", obj
    assert obj["support"] != "user_asserted" and "--unvalidated" not in obj["command"].split()
    code, obj = _config_run(home, model)
    assert code == 0 and obj["support"] != "user_asserted", obj


@pytest.mark.cuda_host(reason="a CUDA host's route: the Mac's is tests/cli/test_mac_looped.py")
def test_cuda_runs_no_on_card_check_for_it(tmp_path):
    from types import SimpleNamespace

    from poros.core.arch_registry import asserted
    from poros.moe import card_check

    config = SimpleNamespace(model_name_or_path=str(_inkling(tmp_path / "ink")),
                             model_revision=None)
    with asserted("inkling2_loop"):  # even asserted: a validated family has nothing to check
        assert card_check.needed(config) is None
