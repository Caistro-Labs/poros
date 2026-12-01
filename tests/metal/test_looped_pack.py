"""Inkling 2 Mini's checkpoints in the Mac's pack: the modules the family keeps in fp32 stay fp32,
and the released layout (its own names, NVFP4 and MXFP8 experts, a vision tower) packs to the
same bytes as the model the family's own conversion makes of it. The experts are decoded to bf16
and quantized to NF4: a second rounding of the released weights, whose quality is not measured
here or anywhere."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from tests.metal import looped_tiny as lt  # noqa: E402


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    return lt.write_released_pair(tmp_path_factory.mktemp("released"))


def _slabs(path) -> dict:
    from poros.sss.format import SssFile

    out = {}
    with SssFile.open(path / "model.sss") as file:
        for entry in file.entries:
            buf = torch.empty(entry.nbytes, dtype=torch.uint8)
            file.read_into(entry.key, buf, verify=True)
            out[entry.key] = buf
    return out


def test_the_released_layout_packs_to_its_decoded_model_s_bytes(released, tmp_path):
    """The released names and formats, packed, are byte for byte the pack of the model the
    family's own conversion makes of them: every slab and every small tensor, its dtype too (the
    fp32 ones fp32). The vision tensor is left behind."""
    from safetensors.torch import load_file

    from poros.metal.pack import pack

    source, decoded = released
    got = pack(source, tmp_path / "a", model_id="tiny/released", revision="0" * 16)
    want = pack(decoded, tmp_path / "b", model_id="tiny/decoded", revision="0" * 16)
    got_slabs, want_slabs = _slabs(got), _slabs(want)
    assert got_slabs.keys() == want_slabs.keys()
    assert all(torch.equal(got_slabs[k], want_slabs[k]) for k in want_slabs)
    small, want_small = load_file(got / "small.safetensors"), load_file(want / "small.safetensors")
    assert small.keys() == want_small.keys()
    assert not [n for n in small if "visual" in n]
    for name, tensor in want_small.items():
        assert small[name].dtype == tensor.dtype and torch.equal(small[name], tensor), name
    assert small["model.message_input.query"].dtype == torch.float32
    assert small["model.layers.2.q_message_gate.forget_gate_proj.weight"].dtype == torch.float32



def test_what_the_family_keeps_in_fp32_is_packed_in_fp32(tmp_path):
    """The checkpoint's fp32 tensors (``poros_keep_fp32``, as ``modeling.cast`` keeps them) are
    small tensors of the pack, in fp32 and equal to the checkpoint's; a linear among them (a
    message gate's) is no slab matrix; everything else small is bf16."""
    from safetensors.torch import load_file
    from transformers import AutoConfig

    from poros.metal.pack import pack, parts_of, skeleton
    from poros.moe.inkling2.modeling import FP32_MODULES

    source = lt.write_checkpoint(tmp_path / "source")
    stored = load_file(source / "model.safetensors")
    small = load_file(pack(source, tmp_path / "store", model_id="tiny/looped",
                           revision="0" * 16) / "small.safetensors")
    kept = [n for n in small if any(key in n for key in FP32_MODULES)]
    assert "model.layers.2.mlp_message_gate.message_gate_proj.weight" in kept
    assert "model.final_input.query" in kept and "model.layers.0.mlp.gate.weight" in kept
    for name, tensor in small.items():
        want = torch.float32 if name in kept else torch.bfloat16
        assert tensor.dtype == want, name
        if name in stored:
            assert torch.equal(tensor, stored[name].to(want)), name
    parts = parts_of(skeleton(AutoConfig.from_pretrained(source)))
    assert not [m for ms in parts.matrices for m in ms if m.endswith("gate_proj")
                and ("forget" in m or "message_gate_proj" in m)]


def test_an_unquantized_release_packs_to_the_family_s_own_checkpoint_s_bytes(tmp_path):
    """The released layout with its experts left in bf16 (names, interleaved gate and up rows, a
    padded head, split message queries, a vision tensor) packs byte for byte as the same model
    saved under the decoder's own names: no conversion of the family's is in the comparison."""
    from safetensors.torch import load_file

    from poros.metal.pack import pack
    from tests.moe import inkling2_tiny as tiny

    (tmp_path / "released").mkdir()
    tiny.write_released(tmp_path / "released", quantize=False)
    own = lt.write_checkpoint(tmp_path / "own")
    got = pack(tmp_path / "released", tmp_path / "a", model_id="tiny/r", revision="0" * 16)
    want = pack(own, tmp_path / "b", model_id="tiny/o", revision="0" * 16)
    got_slabs, want_slabs = _slabs(got), _slabs(want)
    assert got_slabs.keys() == want_slabs.keys()
    assert all(torch.equal(got_slabs[k], want_slabs[k]) for k in want_slabs)
    small, want_small = load_file(got / "small.safetensors"), load_file(want / "small.safetensors")
    assert small.keys() == want_small.keys()
    for name, tensor in want_small.items():
        assert small[name].dtype == tensor.dtype and torch.equal(small[name], tensor), name
