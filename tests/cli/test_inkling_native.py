"""Inkling 2 Mini in the catalog: its Hub id trains on CUDA with no flag and no question.

`poros train thinkingmachines/Inkling-2-Mini --data FILE` on a CUDA host: the family is validated
there (tests/cli/test_validated_inkling.py) and the id is a catalog entry, so the train verb asks
nothing (no --unvalidated, no --allow-unvalidated) and the run carries no assertion. The id is
read from a Hugging Face cache holding its real config.json alone, offline, on the simulated RTX
4090 of tests/cli/test_unvalidated.py: no weights, no GPU, no network. On a Mac (no Mac rows) it
trains on its user's assertion alone, on a row derived from its config, as before it was in the
catalog (tests/cli/test_mac_looped.py, tests/cli/test_mac.py)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from tests.cli import test_unvalidated as dense  # noqa: E402

ID = "thinkingmachines/Inkling-2-Mini"
REVISION = "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"  # the release's snapshot
REAL = Path(__file__).parent.parent / "metal" / "real_configs" / "inkling_2_mini.json"
CUDA = pytest.mark.cuda_host(reason="a CUDA host's catalog: a Mac does not offer it")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """test_unvalidated's (a simulated RTX 4090, JSON out, offline, nothing asserted), and a Hub
    cache that holds the release's config.json alone."""
    repo = tmp_path / "hf" / "hub" / f"models--{ID.replace('/', '--')}"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(REVISION)
    (repo / "snapshots" / REVISION).mkdir(parents=True)
    shutil.copy(REAL, repo / "snapshots" / REVISION / "config.json")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    # huggingface_hub reads its cache folder once, at import: the variables alone would leave
    # the run reading this machine's own cache (a runner's is empty, a developer's may hold it)
    import huggingface_hub.constants

    monkeypatch.setattr(huggingface_hub.constants, "HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    import poros.core.env

    monkeypatch.setattr(poros.core.env, "host_ram_free", lambda: 64.0)
    yield from dense.home.__wrapped__(tmp_path, monkeypatch)


def test_it_is_a_catalog_entry_on_the_validated_moe_route():
    from poros.cli.words.models import by_id, by_name

    entry = by_id(ID)
    assert entry is not None and by_name("Inkling-2-Mini") == entry
    assert (entry.arch, entry.entry, entry.variant) == ("inkling2_loop", "moe", "instruct")
    assert [(r.device_class, r.seq, r.evidence) for r in entry.metal] == [
        ("apple-m4-10gpu-16gb", 128, "checked")]


@CUDA
def test_the_hub_id_trains_with_no_flag_and_no_question(home, capsys):
    code, obj = dense.say(["train", ID, "--data", "notes.jsonl", "--steps", "3"], home, capsys)
    assert code == 0 and obj["schema"] == "poros.train.v1", obj
    assert obj["support"] != "user_asserted", obj
    said = obj["command"].split()
    assert "--unvalidated" not in said and "--allow-unvalidated" not in said, obj["command"]
    assert said[:2] == ["train", ID] or ID in said, obj["command"]
