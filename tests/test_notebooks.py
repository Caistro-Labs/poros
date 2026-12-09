"""The Colab notebooks: each command a cell runs is one Poros reads, on a model it validated; a
failed step stops the notebook, and eval and export take the run it just trained, never "last"."""

import json
import re
import shlex
from pathlib import Path

import pytest

from poros.cli.words import models as model_words
from poros.cli.words.grammar import parse

NOTEBOOKS = sorted((Path(__file__).parents[1] / "notebooks").glob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_each_notebook_runs_poros_commands_on_a_validated_model(path):
    nb = json.loads(path.read_text())
    gpu = nb["metadata"]["colab"]["gpuType"]
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    lines = code.splitlines()
    model = re.search(r'^MODEL = "([^"]+)"', code, re.M).group(1)
    said = [shlex.split(c.replace("{MODEL}", model).replace("{NAME}", "n").replace("{RUN}", "r1"))
            for c in re.findall(r'\bporos\(f?"([^"]+)"\)', code)]  # each step's command
    assert [w[0] for w in said] == ["machine", "data", "train", "runs", "eval", "export"]
    assert all(parse(w).verb for w in said)
    assert [w[1] for w in said if w[0] in ("runs", "eval", "export")] == ["r1"] * 3  # never "last"
    assert "set -o pipefail" in code and "raise RuntimeError" in code  # a failed step stops it
    train = parse(next(w for w in said if w[0] == "train"))
    assert model_words.by_id(train.subject[0]).evidence == "validated"
    assert set(train.flags) <= {"--data", "--steps", "--download", "--yes", "--name"}  # no form
    assert any(f"Change runtime type > {gpu}" in line for line in lines)  # a T4 is told the fix
