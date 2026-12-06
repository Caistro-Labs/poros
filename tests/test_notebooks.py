"""The Colab notebooks: each command a cell runs is one Poros reads, on a model it validated."""

import json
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
    lines = [line for c in nb["cells"] if c["cell_type"] == "code"
             for line in "".join(c["source"]).splitlines()]
    said = [shlex.split(line[len("!poros "):].removesuffix(" | cat"))  # plain lines in a cell
            for line in lines if line.startswith("!poros ")]
    assert [w[0] for w in said] == ["machine", "data", "train", "runs", "eval", "export"]
    assert all(parse(w).verb for w in said)
    train = parse(next(w for w in said if w[0] == "train"))
    assert model_words.by_id(train.subject[0]).evidence == "validated"
    assert set(train.flags) <= {"--data", "--steps", "--download", "--yes"}  # no form to answer
    assert any(f"Change runtime type > {gpu}" in line for line in lines)  # a T4 is told the fix
