"""The packaged lab can be discovered without loading a training runtime."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from poros.core.errors import PorosConfigError
from poros.diffusion.qualification import RECIPES, runner


def test_registered_scripts_exist_and_model_arguments_are_fixed():
    for family, stages in RECIPES.items():
        for stage in stages:
            command = runner(family, stage)
            assert Path(command[1]).is_file()
    assert runner("wan", "streamed")[2:] == ["wan", "streamed"]
    assert runner("ming", "stage")[2:] == ["ming"]
    with pytest.raises(PorosConfigError):
        runner("flux", "unknown")


def test_discovery_schema(capsys):
    from poros.cli import contract
    from poros.cli.commands.media import lab_list
    from poros.cli.schemas import MediaLabOutput

    with patch.object(contract, "emit", lambda value: print(value.model_dump_json(by_alias=True))):
        lab_list(as_json=True)
    output = MediaLabOutput.model_validate(json.loads(capsys.readouterr().out))
    assert set(output.recipes) == set(RECIPES)
    assert output.recipes["sana"] == ["train"]


@pytest.mark.parametrize("name", ["media/ycb_sku/motion.py", "media/score_song.py",
                                  "media_acoustic_qualification.py"])
def test_runner_help_needs_no_optional_scoring_packages(name):
    import subprocess
    import sys

    from poros.diffusion.qualification import script_path

    pytest.importorskip("soundfile")
    blocked = ("cv2", "librosa", "scipy", "jiwer")
    code = ("import runpy, sys; sys.modules.update(dict.fromkeys(%r)); sys.path.insert(0, %r); "
            "sys.argv = [%r, '--help']; runpy.run_path(%r, run_name='__main__')")
    path = str(script_path(name))
    result = subprocess.run([sys.executable, "-c", code % (blocked, str(Path(path).parent),
                                                           path, path)],
                            capture_output=True, text=True)
    assert result.returncode == 0 and "usage" in result.stdout, result.stderr[-1500:]


def test_flux_text_stage_encodes_as_many_tokens_as_preparation():
    import ast

    from poros.diffusion.qualification import script_path

    def default(script, flag):
        tree = ast.parse(script_path(script).read_text())
        return next(ast.literal_eval(k.value) for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and node.args
                    and isinstance(node.args[0], ast.Constant) and node.args[0].value == flag
                    for k in node.keywords if k.arg == "default")

    assert default("media_visual_flux_text.py", "--tokens") == default(
        "media_visual_qualification.py", "--text-tokens")
