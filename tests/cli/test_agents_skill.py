"""The agent skill: one folder at the repository's root (a Claude Code marketplace, `npx skills
add`) that the wheel ships through a link, and `poros agents skill install` copies where agents
read skills. Nothing in it changes between releases, so an old copy never contradicts a new CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import poros
from tests.cli.test_agents import _agent, home  # noqa: F401 (a fixture)

REPO = Path(__file__).resolve().parents[2]
SKILL = REPO / "skills" / "poros" / "SKILL.md"


def test_the_skill_is_small_named_for_its_folder_and_says_no_version():
    text = SKILL.read_text()
    assert len(text.encode()) < 2048
    head = text.split("---")[1]
    assert re.search(r"^name: poros$", head, re.M) and "description: " in head
    assert not re.search(r"\b\d+\.\d+\.\d+\b", text)  # no release, so no release makes it stale
    shipped = Path(poros.__file__).parent / "agent_docs" / "skills" / "poros" / "SKILL.md"
    assert shipped.read_bytes() == SKILL.read_bytes()
    market = json.loads((REPO / ".claude-plugin" / "marketplace.json").read_text())
    assert market["plugins"][0]["source"] == "./"
    assert json.loads((REPO / ".claude-plugin" / "plugin.json").read_text())["name"] == "poros"


def test_install_writes_both_homes_and_keeps_an_edited_copy_without_force(home):  # noqa: F811
    out = _agent("skill", "install")
    claude, codex = (home / "me" / d / "skills" / "poros" / "SKILL.md"
                     for d in (".claude", ".agents"))
    assert out["wrote"] == [str(claude), str(codex)] and "poros:start" in out["agents_md"]
    assert claude.read_bytes() == codex.read_bytes() == SKILL.read_bytes()
    assert _agent("skill", "install")["wrote"]  # this version's copy: written again, no question
    claude.write_text("my own rules")
    refused = _agent("skill", "install", code=2)["error"]
    assert refused["hint"] == "poros agents skill install --overwrite"
    assert claude.read_text() == "my own rules"
    _agent("skill", "install", "--overwrite")
    assert claude.read_bytes() == SKILL.read_bytes()
