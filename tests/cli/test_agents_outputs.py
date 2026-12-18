"""What `poros agents` answers in one call that used to take several: a fit check that starts
nothing, the length that fits offered first, another trainer's setting names, and results cut to
what an agent reads. The real entry point in a subprocess, on the simulated card."""

from __future__ import annotations

import json

import pytest

from poros import runs
from tests.cli.test_agents import _again, _agent, home  # noqa: F401 (a fixture)
from tests.conftest import hub_holding_configs

CHAT = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}


@pytest.fixture
def work(home, monkeypatch):  # noqa: F811
    (home / "work" / "d.jsonl").write_text((json.dumps(CHAT) + "\n") * 50)
    hub_holding_configs(monkeypatch, home / "hub", "Qwen/Qwen2.5-0.5B-Instruct")
    return home


def test_check_gives_the_verdict_and_the_download_and_starts_nothing(work):
    out = _agent("train", "qwen2.5-0.5b-instruct", "--data", "d.jsonl", "--check")
    assert out["schema"] == "poros.train_check.v1" and out["fits"] is True, out
    assert "download_gib" in out and out["plan"]["steps"] > 0 and out["questions"] == []
    assert out["next"] == ["poros agents train qwen2.5-0.5b-instruct --data d.jsonl"]
    assert runs.all_runs() == []


def test_check_of_a_dense_model_on_the_ssd_store_says_its_host_ram_and_disk(work):
    """Whether it fits depends on this machine's host RAM now; what the store takes does not."""
    out = _agent("train", "qwen2.5-0.5b-instruct", "--data", "d.jsonl", "--store", "ssd",
                 "--check")
    assert out["schema"] == "poros.train_check.v1", out
    store = out["plan"]["store"]
    assert store["store"] == "ssd" and store["store_path"].endswith("sss")
    assert store["peak_host_ram_gib"] > 0 and 0.1 < store["disk_gib"] < 1  # 0.5B: its layers
    assert runs.all_runs() == []


def test_train_help_names_the_ssd_store_for_dense_models():
    from poros.cli.verbs.agents import _help

    page = _help(["train"])
    assert "--store WHERE" in page and "a dense model's" in page and "~/.poros/sss" in page


def test_a_run_that_may_not_fit_offers_the_length_that_does_first(work):
    out = _agent("train", "qwen2.5-0.5b-instruct", "--data", "d.jsonl", "--seq-len", "32768",
                 "--check")
    assert out["fits"] is False and out["next"] == [], out
    (asked,) = out["questions"]
    shorter, force = asked["choices"]
    assert asked["id"] == "wont_fit" and force["value"] == "--force"
    assert shorter["command"].endswith(f"--seq-len {shorter['value']}")
    assert "--force" not in shorter["command"] and int(shorter["value"]) < 32768
    again = json.loads(_again(shorter["command"] + " --check").stdout)
    assert again["fits"] is not False and again["questions"] == [], again
    assert runs.all_runs() == []


@pytest.mark.parametrize("said, real", [
    (["lr=1e-6"], "learning_rate=1e-6"), (["--lr", "1e-6"], "learning_rate=1e-6"),
    (["beta=0.2"], "dpo_beta=0.2"), (["--learning-rate", "1e-6"], "learning_rate=1e-6"),
    (["max_seq_length=512"], "--seq-len 512")])
def test_another_trainers_name_is_answered_with_the_whole_command(work, said, real):
    error = _agent("train", "qwen2.5-0.5b-instruct", "--data", "d.jsonl", *said, code=2)["error"]
    assert error["hint"] == f"poros agents train qwen2.5-0.5b-instruct --data d.jsonl {real}"
    assert json.loads(_again(error["hint"] + " --check").stdout)["schema"] == (
        "poros.train_check.v1")


def test_recipes_lists_compact_rows_and_show_says_only_its_recipe(work):
    listed = _agent("recipes")
    assert listed["setups"] and all(
        {"key", "model", "data", "by"} <= row.keys() <= {"key", "model", "data", "by", "here",
                                                          "support"} for row in listed["setups"])
    key = listed["setups"][-1]["key"]
    shown = _agent("recipes", "show", key)
    assert shown["recipe"]["key"] == key and not {"setups", "recipes", "losses"} & shown.keys()
    assert len(json.dumps(listed)) < 8192 and len(json.dumps(shown)) < 4096


def test_data_says_each_row_once_and_counts_them_all(work):
    rows = [CHAT, {"messages": [{"role": "user", "content": "only user"}]}] * 30
    (work / "work" / "odd.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = _agent("data", "odd.jsonl")
    assert out["counts"] == {"dropped": 30} and out["issues_more"] == 10
    assert out["issues"][0] == {"row": 2, "kind": "dropped"} and out["problems"]


def test_an_agent_reads_rounded_figures_and_no_step_by_step_curve(monkeypatch):
    from poros.cli import contract
    from poros.cli.schemas import JobOutput

    monkeypatch.setenv("POROS_AGENT", "1")
    said = contract._as_agent_result({"schema": "poros.train.v1", "metrics": {
        "loss": 1.1464160429704815, "steps": 30, "loss_history": [2.0, 1.5]}})
    assert said["metrics"] == {"loss": 1.146, "steps": 30}
    job = JobOutput(job_id="j", state="queued", model="m", job_dir="/j", config="/c",
                    output_dir="/o", log="/l", gpu="0", attempt=1, queued_at="t")
    assert job.model_dump(by_alias=True)["run"] == "j"
