"""The media block engine on CUDA: resident with CUDA graphs and eagerly, streamed with any
read-ahead depth or kept blocks, the SSD store, and several runs on one base all train the same
adapter as one resident run, byte for byte."""

import hashlib
import json

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
pytest.importorskip("diffusers")

from tests.diffusion.test_families import _dataset, _tiny  # noqa: E402


def _sha(run):
    return hashlib.sha256(next((run / "adapter").glob("*.safetensors")).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _math_attention():
    """Fused attention's backward adds in no fixed order (an RTX 4090 in bf16 gave two resident
    runs two adapters): the math kernel, so any difference left is the engine's."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        yield


def test_every_placement_and_runs_on_one_base_train_the_same_adapter(tmp_path):
    from poros import media

    root = _tiny("tiny-sd3-pipe")
    data, held = _dataset(tmp_path, False)
    common = dict(local_model=root, validation_data=held, device="cuda", size=32, steps=3,
                  rank=4, learning_rate=1e-2)
    arms = {"resident": dict(execution="resident"),
            "eager": dict(execution="resident", cuda_graphs=False),
            "ahead0": dict(execution="streamed", keep_blocks=0, prefetch=0),
            "ahead2": dict(execution="streamed", keep_blocks=0, prefetch=2),
            "kept1": dict(execution="streamed", keep_blocks=1),
            "ssd": dict(execution="ssd", store_path=tmp_path / "store")}
    shas = {}
    for name, extra in arms.items():
        media.train("sd3", data=data, output=tmp_path / name, **common, **extra)
        shas[name] = _sha(tmp_path / name)
    receipt = json.loads((tmp_path / "resident" / "receipt.json").read_text())
    assert receipt["metrics"]["cuda_graphs"] == 1
    assert len(set(shas.values())) == 1, shas
    for execution in ("resident", "streamed"):
        runs = [dict(data=data, output=tmp_path / execution / "a", validation_data=held),
                dict(data=data, output=tmp_path / execution / "b", seed=7)]
        media.train("sd3", runs=runs, **{**common, "execution": execution})
        alone = tmp_path / f"alone-{execution}"
        media.train("sd3", data=data, output=alone, **{**common, "execution": execution,
                                                         "seed": 7})
        assert _sha(tmp_path / execution / "a") == shas["resident"]
        assert _sha(tmp_path / execution / "b") == _sha(alone)
