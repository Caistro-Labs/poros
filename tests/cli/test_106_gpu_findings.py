"""What Poros 1.0.6's real-GPU test found on the LLM side (RTX 4060 Laptop, A100, T4), each held
here on the CPU: the words, verdicts and commands a person or an agent meets."""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from poros.cli.context import Context
from poros.cli.schemas import PlanGpu
from tests.conftest import checkout_env, hub_holding_configs

LAPTOP = PlanGpu(name="NVIDIA GeForce RTX 4060 Laptop GPU", total_gib=7.65, free_gib=7.0,
                 source="nvidia-smi")


# -- 1. a Hub id is that model ----------------------------------------------------------------

@pytest.mark.parametrize("said", ["Qwen/Qwen3-8B", "Qwen/Qwen3-4B"])
def test_a_hub_id_is_taken_as_itself(tmp_path, said):
    """`train Qwen/Qwen3-8B` asked "Which Qwen/Qwen3-8B?" and offered only Qwen4-35B-A3B-FP8:
    "8b" was read as 8 and b, both in that name."""
    from poros.cli.verbs import shared

    ctx = Context(cwd=tmp_path, fixed_gpu=LAPTOP, fixed_cached=frozenset(),
                  fixed_interactive=False)
    assert shared.resolve_model([said], ctx, verb="train") == (said, said, None)


def test_a_size_names_only_that_size():
    from poros.cli.words.models import matching

    assert matching("qwen3-8b") == [] and matching("Qwen3-4B") == []
    assert {e.id for e in matching("qwen 7b")} == {"Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"}
    assert {e.id for e in matching("qwen 7")} == {"Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"}
    assert {e.id for e in matching("72b")} == {"Qwen/Qwen2.5-72B", "Qwen/Qwen2.5-72B-Instruct"}


# -- 2. the check's verdict, its reason and what it offers --------------------------------------

def _check(tmp_path, model, gpu, host, *extra):
    """`poros agents train <model> --check` on a card of ``gpu`` "name:total:free" GiB, with Triton
    found (as on a real card) and ``host`` GiB of host RAM available."""
    code = ("import sys\n"
            "from poros.cli import context\n"
            "from poros.cli.schemas import PlanGpu\n"
            "import poros.core.compute as cc\n"
            "cc.triton_installed = lambda: True\n"
            f"n, t, f = {gpu!r}.split(':')\n"
            "context.Context.gpu = property(lambda self: PlanGpu(name=n, total_gib=float(t), "
            "free_gib=float(f), source='nvidia-smi'))\n"
            f"context.Context.host_free_gib = property(lambda self: {host})\n"
            "from poros.cli.main import cli; cli()")
    (tmp_path / "d.jsonl").write_text("".join(json.dumps({"messages": [
        {"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}) + "\n"
        for i in range(60)))
    proc = subprocess.run(
        [sys.executable, "-P", "-c", code, "agents", "train", model, "--data", "d.jsonl",
         "--check", *extra], capture_output=True, text=True, stdin=subprocess.DEVNULL,
        cwd=tmp_path, env=checkout_env({**os.environ, "POROS_DEV_SIMULATE": "1",
                                        "POROS_HOME": str(tmp_path / "home")}))
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_a_card_short_of_memory_is_offered_a_smaller_block_before_force(tmp_path, monkeypatch):
    """The only answer was --force; a smaller block the check does not refuse comes first, as a
    command that runs as written."""
    hub_holding_configs(monkeypatch, tmp_path / "hub", "Qwen/Qwen2.5-7B-Instruct")
    out = _check(tmp_path, "Qwen/Qwen2.5-7B-Instruct", "NVIDIA GeForce RTX 4080:16:8.3", 60)
    (q,) = [q for q in out["questions"] if q["id"] == "wont_fit"]
    commands = [c["command"] for c in q["choices"]]
    assert "--block-size 1 is not refused" in q["prompt"]
    assert commands[0].endswith("--block-size 1") and commands[-1].endswith("--force")
    again = _check(tmp_path, "Qwen/Qwen2.5-7B-Instruct", "NVIDIA GeForce RTX 4080:16:8.3", 60,
                   *shlex.split(commands[0])[6:])
    assert not [q for q in again["questions"] if q["id"] == "wont_fit"]


OLMOE = {"revision": "6d84c48581ece794365f2b8e9cfb043c68ade9c5", "fields": {
    "hidden_act": "silu", "hidden_size": 2048, "intermediate_size": 1024, "model_type": "olmoe",
    "num_attention_heads": 16, "num_experts": 64, "num_experts_per_tok": 8,
    "num_hidden_layers": 16, "num_key_value_heads": 16, "output_router_logits": False,
    "router_aux_loss_coef": 0.01, "tie_word_embeddings": False, "vocab_size": 50304}}


def test_a_verdict_refused_for_host_ram_says_host_ram(tmp_path, monkeypatch):
    """OLMoE on the laptop: fits false, and its reason said only that the GPU took it."""
    model = "allenai/OLMoE-1B-7B-0924"
    hub_holding_configs(monkeypatch, tmp_path / "hub", model, more={model: OLMOE})
    out = _check(tmp_path, model, "NVIDIA GeForce RTX 4060 Laptop GPU:7.65:7", 7.64)
    assert out["fits"] is False and out["fit_basis"].startswith("peak host RAM ")
    assert "> 7.64 GiB available" in out["fit_basis"]


# -- 3. the certified card on a machine whose driver reads it a little smaller ------------------

@pytest.mark.parametrize("vram, said", [(7.65, "certified"), (7.68, "certified"), (7.6, None)])
def test_the_same_card_is_certified_within_one_percent(vram, said):
    from poros.recipes.certified import Machine, entries, match

    here = Machine("cuda", "RTX 4060 Laptop GPU", vram, 14.9, os="Linux")
    found = match(entries("first-run"), here)
    assert (found[1] if found else None) == said


# -- 4. the out-of-memory hint never offers a longer length ---------------------------------------

def test_the_oom_hint_offers_only_a_shorter_length():
    from poros.core.errors import PorosOOMError

    said = PorosOOMError(block_size=4, seq_len=55)
    assert "try seq_len" not in said.info.remediation and "max_seq_length" not in said.info.fix
    said = PorosOOMError(block_size=4, seq_len=512)
    assert "try seq_len=256" in said.info.remediation
    run = (Path(__file__).parents[2] / "poros" / "train" / "run.py").read_text()
    assert "seq_len=batch.length" not in run and "seq_len=b.length" not in run


# -- 5. eval short of host RAM says how much, and what to run -----------------------------------

def test_eval_short_of_host_ram_says_how_much_and_the_command(tmp_path, monkeypatch):
    from poros.cli.verbs import evaluate_pass as ep
    from poros.core.errors import PorosHostRamError

    monkeypatch.setenv("POROS_AGENT", "1")
    exc = PorosHostRamError("allenai/OLMoE-1B-7B-0924", 10.7, 7.98, "estimated")
    run = tmp_path / "1217-1511-4f45"
    said = ep.eval_host_remedy(exc, 7.3, None, str(run))
    assert said.startswith("Eval needs about 8.3 GiB of host RAM: this run peaked at 7.3 GiB")
    assert "7.98 GiB is available now: free about 0.3 GiB more" in said
    assert said.endswith("then run `poros agents eval 1217-1511-4f45` again.")
    unmeasured = ep.eval_host_remedy(exc, None, None, str(run))
    assert "10.7" not in unmeasured and "7.98 GiB is available now" in unmeasured


# -- 6. every command a flow prints runs as printed ----------------------------------------------

def test_the_merged_export_a_config_eval_prints_runs_as_printed(monkeypatch):
    """`poros agents eval <job>/config.yaml` ended with an export command that was refused
    ("'adapter' is not one")."""
    from poros.cli import contract
    from poros.cli.verbs import agents

    source = (Path(__file__).parents[2] / "poros" / "cli" / "commands" / "export.py").read_text()
    then = re.search(r'then=f"(poros export [^"]+)"', source)[1].replace("{adapter_dir}", "/r/a")
    monkeypatch.setenv("POROS_AGENT", "1")  # what enter sets, each put back after the test
    monkeypatch.setenv("HF_HUB_VERBOSITY", "error")
    monkeypatch.delenv("POROS_OUTPUT", raising=False)
    monkeypatch.setattr(contract, "force_json", lambda: None)
    monkeypatch.setattr(contract, "isolate_stdout", lambda: None)
    monkeypatch.setattr(agents.signal, "signal", lambda *a: None)
    words = shlex.split(contract.as_agent(then))
    argv = agents.enter(words[2:])
    assert argv[argv.index("--format") + 1] == "merged"


def test_every_command_the_agent_flow_offers_runs(tmp_path):
    """Train, watch, eval and export in the simulator, then each command their results offer,
    run exactly as offered: none is a usage error."""
    from tests.cli.test_agents import _poros

    env = {"POROS_HOME": str(tmp_path / "home"), "POROS_DEV_SIMULATE_STEP": "0.001",
           "POROS_DEV_SIMULATE_LOAD": "0", "HF_HUB_OFFLINE": "1"}
    (tmp_path / "d.jsonl").write_text("".join(json.dumps({"messages": [
        {"role": "user", "content": f"q {i}"}, {"role": "assistant", "content": f"a {i}"}]})
        + "\n" for i in range(60)))

    def run(*args):
        proc = _poros(*args, env=env, cwd=tmp_path)
        return proc.returncode, json.loads(proc.stdout.strip().splitlines()[-1])

    code, out = run("agents", "train", "Qwen/Qwen2.5-0.5B-Instruct", "--data", "d.jsonl",
                    "--steps", "4", "--wait")
    assert code == 0, out
    rid = out["run"]
    folder = tmp_path / "home" / "runs" / rid  # the simulator writes no weights
    (folder / "adapter_model.safetensors").write_bytes(b"f" * 100)
    (folder / "adapter_config.json").write_text("{}")
    offered = set(out.get("next", []))
    for args in (("run", "watch", rid), ("eval", rid)):
        offered |= set(run("agents", *args)[1].get("next", []))
    assert offered
    for command in sorted(offered):
        words = shlex.split(command)
        assert words[:2] == ["poros", "agents"], command
        code, said = run(*words[1:])
        assert code != 2, (command, said)


# -- 7. host RAM nearly gone warns, at the check and the start -----------------------------------

def test_a_run_that_leaves_under_a_gib_of_host_ram_warns(tmp_path):
    out = _check(tmp_path, "Qwen/Qwen2.5-7B-Instruct", "NVIDIA GeForce RTX 4090:24:23", 12.5)
    warning = out["plan"]["warning"]
    assert "may run short of host RAM" in warning and "--store ssd" in warning
    assert "12.5 GiB available" in warning
    roomy = _check(tmp_path, "Qwen/Qwen2.5-7B-Instruct", "NVIDIA GeForce RTX 4090:24:23", 60)
    assert "host RAM" not in roomy["plan"].get("warning", "")


def test_the_start_says_it_too():
    """The start's own warning (poros.preflight.fit's host_warning) is the plan's."""
    from poros.core.schemas import PlanOutput
    from poros.plan.make import HOST_TIGHT, host_tight

    said = HOST_TIGHT.format(model="m", how="its measured peak", free=12.5)
    assert host_tight(PlanOutput.model_construct(warnings=["another", said])) == said
    fit = (Path(__file__).parents[2] / "poros" / "preflight" / "fit.py").read_text()
    assert "if past_host else host_tight(p))" in fit


# -- 8. update --check, and a Poros newer than PyPI's --------------------------------------------

def _update(home, *args, latest="1.0.3.1"):
    fake = ("import poros.cli.commands.update as u\n"
            f"u.latest_release = lambda: {latest!r}\n"
            "u._upgrade = lambda argv: (_ for _ in ()).throw(SystemExit('upgraded'))\n"
            "from poros.cli.main import cli; cli()")
    proc = subprocess.run([sys.executable, "-P", "-c", fake, *args], capture_output=True,
                          text=True, stdin=subprocess.DEVNULL,  # its own home: what it keeps
                          env=checkout_env({**os.environ, "POROS_HOME": str(home)}))
    return proc.returncode, proc.stdout


def test_agents_update_check_changes_nothing(tmp_path):
    code, out = _update(tmp_path, "agents", "update", "--check", latest="99.0")
    said = json.loads(out)
    assert code == 0 and said["to"] == "99.0" and said.get("ok") is None


def test_a_poros_newer_than_pypi_is_not_downgraded(tmp_path):
    code, out = _update(tmp_path, "agents", "update")
    said = json.loads(out)
    assert code == 0 and said["to"] == "1.0.3.1" and said["command"] == ""
    assert "newer than PyPI's latest release, 1.0.3.1: nothing to do" in said["note"]
    code, out = _update(tmp_path, "update", "--check")
    assert code == 0 and "command" not in out and "pip" not in out


# -- 9. `poros machine` on a T4 --------------------------------------------------------------------

def test_a_card_that_cannot_train_shows_its_whole_reason_and_no_train_command():
    from poros.cli.schemas import DoctorCheck
    from poros.cli.verbs.machine import MachineOutput
    from poros.cli.views.machine_screens import _machine_rows

    why = ("Tesla T4 (14.7 GiB): sm_75 (Turing) has no native bf16; Poros supports Ampere (sm_80 /"
           " sm_86), Ada (sm_89), Hopper (sm_90) and Blackwell (sm_100 / sm_103 / sm_120)")
    r = MachineOutput(verdict="not ready", reason=why, version="1.0.6",
                      gpu=PlanGpu(name="Tesla T4", total_gib=14.7, free_gib=14.5,
                                  source="nvidia-smi"),
                      host_ram_free_gib=10.0,
                      checks=[DoctorCheck(name="torch", value="2.14.1+cu130", status="ok"),
                              DoctorCheck(name="GPU 0", value=why, status="error")])
    rows = _machine_rows(r, 100)
    text = " ".join(" ".join(s for s, _ in line).replace("│", " ") for line in rows)
    assert "sm_120)" in re.sub(r"\s+", " ", text) and "poros train" not in text


# -- 10. a stopped run's checkpoint, named as its listing names it -------------------------------

def test_a_stopped_foreground_run_names_its_checkpoint_by_its_steps(tmp_path, monkeypatch):
    from poros.cli.train_cmd import stop_said

    monkeypatch.setenv("POROS_HOME", str(tmp_path))
    monkeypatch.setenv("POROS_AGENT", "1")
    ckpt = tmp_path / "runs" / "1217-1511-4f45" / "checkpoint-54"
    assert stop_said(55, str(ckpt)) == ("stopped after step 55; poros://1217-1511-4f45/weights/55 "
                                        "holds the run so far")


# -- 11. a resumed run's curve counts the run's own steps ---------------------------------------

def test_a_resumed_card_counts_from_the_resumed_step_and_keeps_its_labels_apart():
    from poros.cli.ui import screens as sc

    losses = [2.4 * 0.99 ** i + 0.3 + (3.0 if i % 9 == 0 and i > 5 else 0) for i in range(239)]
    r = sc.TrainResult(steps=300, wall_s=312.0, final_loss=losses[-1], first_loss=losses[0],
                       losses=losses, peak_vram_gb=18.1, card_gb=24.0, peak_ram_gb=31.0,
                       ram_total_gb=64.0, output_dir="./r", receipt=None, offset=61)
    axis = next("".join(s for s, _ in row) for row in sc.train_done(r, 100)
                if "▲" in "".join(s for s, _ in row))
    assert re.search(r"\s300\s", axis) and "239" not in axis
    assert not re.search(r"\+\d+\d{3}", axis.replace(" ", "")) or re.search(r"\+\d+\s+300", axis)
    assert int(re.findall(r"▲ (\d+)", axis)[0]) > 61


# -- 12. agent-mode words name agent commands ------------------------------------------------

def test_agent_words_name_agent_commands(monkeypatch, tmp_path):
    from poros.cli.verbs import shared
    from poros.cli.verbs.train_run import keeps

    monkeypatch.setenv("POROS_AGENT", "1")
    ctx = Context(cwd=tmp_path, fixed_gpu=LAPTOP, fixed_cached=frozenset(),
                  fixed_interactive=False)
    assert "poros agents model list" in shared.pick_model_question(ctx).prompt
    for said in (keeps(500, 190), keeps(0, 10), keeps(50, 190, 2)):
        assert "poros agents run stop" in said and "jobs cancel" not in said
    monkeypatch.delenv("POROS_AGENT")
    assert "poros runs stop or poros jobs cancel" in keeps(500, 190)


# -- 13. no noise: a block size nobody set, release jargon, torch's Enum note ----------------------

def test_the_words_carry_no_release_jargon_and_no_your():
    from poros.preflight import fit

    for said in (fit.CAP_CLAUSE, fit.CAP_WARNING, fit.CAP_WOULD, fit.RELEASE_FLOOR,
                 fit.BLOCK_SIZE_YOURS):
        assert "1.0.0" not in said and "your" not in said


def test_torchs_enum_note_is_dropped_and_nothing_else():
    import poros  # noqa: F401  (the package's import sets the filters)

    log = logging.getLogger("torch.utils._pytree")

    def kept(msg, *args):
        record = log.makeRecord(log.name, logging.WARNING, __file__, 0, msg, args, None)
        return all(f.filter(record) for f in log.filters)

    assert not kept("%s is an Enum subclass and is now natively supported by torch.compile as an "
                    "opaque value type.", "<enum 'KernelPreference'>")
    assert kept("something else")
