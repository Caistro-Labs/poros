"""Muse Glimmer trains the same bits however much the GPU keeps between block-major's two passes
(poros.core.fused.frozen_keep): nothing, some values, all of them with the next forward's blocks
beside them, its micro-batches all together or a few at a time, in rows that replay layer graphs
and rows that do not. A tiny random checkpoint, trained as a run trains it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("NF4 needs CUDA", allow_module_level=True)
pytest.importorskip("bitsandbytes")
if not hasattr(pytest.importorskip("transformers"), "MuseGlimmerConfig"):  # pragma: no cover
    pytest.skip("this transformers has no Muse Glimmer", allow_module_level=True)

from poros.core.fused import frozen_keep  # noqa: E402
from poros.train import compute  # noqa: E402

RAW = Path(__file__).parents[1] / "metal" / "real_configs" / "muse_glimmer_1_5_30b.json"
MIB = 1 << 20


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from poros.metal import tiny

    raw = json.loads(RAW.read_text())
    layers = 8  # two of the NoPE ones
    cfg, real = tiny.shrink(raw, hidden=256, vocab=32000), raw["text_config"]
    text = cfg.text_config
    text.num_hidden_layers, text.head_dim, text.sliding_window = layers, 64, 4096
    text.max_position_embeddings, text.layer_types = 4096, real["layer_types"][:layers]
    text.layer_rope_theta = real["layer_rope_theta"][:layers]
    path = tmp_path_factory.mktemp("glimmer_tiny")
    tiny.write_random(path, cfg)
    return str(path)


def _train(checkpoint, out, monkeypatch, room, seq, **knobs):
    from poros.train.trainer import PorosTrainer

    monkeypatch.setattr(compute.RunCompute, "_keep_room", lambda self, longer: room)
    # room past what the values take would keep every block of this tiny model for good
    monkeypatch.setattr("poros.core.residency.resident_block_ids", lambda blocks, n: [])
    base = dict(output_dir=str(out), quantization="nf4", block_size=1, max_steps=4, save_steps=0,
                progress=False, lora_dropout=0.0, learning_rate=1e-3, warmup_steps=0, lora_rank=16,
                gradient_accumulation_steps=4, per_device_batch_size=1, max_seq_length=seq,
                blockwise_arch_check="off", eval_split=0, path="efficient")
    tr = PorosTrainer.from_pretrained(checkpoint, **{**base, **knobs})
    held = []
    hold = frozen_keep.FrozenKeep.hold

    def held_one(self, block):
        place = hold(self, block)
        held.append(place is not None)
        return place

    monkeypatch.setattr(frozen_keep.FrozenKeep, "hold", held_one)
    metrics = tr.train("synthetic", steps=4, seq_len=seq)
    monkeypatch.setattr(frozen_keep.FrozenKeep, "hold", hold)
    adapters = {n: p.detach().cpu().clone() for n, p in tr.model.named_parameters()
                if p.requires_grad}
    keep = getattr(tr, "_frozen_keep", None)
    used = (0, 0) if keep is None else (keep.used, sum(held))
    tr.close()
    return metrics["loss_history"], adapters, used


@pytest.mark.parametrize("seq", [200, 1500], ids=["graphs", "eager"])
def test_what_is_kept_changes_no_bit(checkpoint, tmp_path, monkeypatch, seq):
    want = _train(checkpoint, tmp_path / "seq", monkeypatch, 0, seq, path="sequential")
    # values (short rows' attention is computed again) x layers x micro-batches, an update
    everything = (14 if seq < frozen_keep.LONG else 16) * 8 * 4
    one = [range(g, g + 1) for g in range(4)]
    arms = {"nothing": (0, None, {}), "some": (12 * MIB, None, {}), "all": (400 * MIB, None, {}),
            "one at a time": (400 * MIB, one, {}), "some, one at a time": (12 * MIB, one, {}),
            "some in host RAM": (12 * MIB, one, {}),
            "some in host RAM, refused": (12 * MIB, one, {}),
            "fast": (400 * MIB, None, dict(path="fast")),
            "rows together": (400 * MIB, None, dict(gradient_accumulation_steps=1,
                                                    per_device_batch_size=4))}
    counts = {}
    for name, (room, spans, knobs) in arms.items():
        if name == "rows together":  # another update: its own sequential run
            want = _train(checkpoint, tmp_path / "seq4", monkeypatch, 0, seq, path="sequential",
                          **knobs)
        with monkeypatch.context() as m:
            if spans:  # the host may hold what the rows not at once would take of block inputs
                m.setattr(frozen_keep.FrozenKeep, "spans", lambda self, tokens, length: spans)
            m.setattr(frozen_keep.FrozenKeep, "slot_for", lambda self, tokens, room:
                      room // 6 if "in host RAM" in name else 0)
            if "refused" in name:  # a container that locks no memory
                m.setattr("poros.core.boundary_offload.BoundaryOffload.send", lambda self, t: None)
            loss, adapters, (used, held) = _train(checkpoint, tmp_path / name, m, room, seq,
                                                  **knobs)
        assert loss == want[0], name
        assert all(torch.equal(adapters[k], want[1][k]) for k in want[1]), name
        assert (used > 0) == (room > 0), (name, used, held)
        assert (held > 0) == (room > 0) or "in host RAM" in name, (name, used, held)
        counts[name] = used
        if room == 400 * MIB:  # every value of updates 2 to 4, a block of every backward but one
            assert used == 3 * everything // (4 if name == "rows together" else 1), (name, used)
    assert counts["some in host RAM"] > counts["some, one at a time"] * (seq >= frozen_keep.LONG)
    assert counts["some in host RAM, refused"] > 0


LAST = r".*layers\.[2-7]\..*_proj"


@pytest.mark.parametrize("seq", [200, 1500], ids=["graphs", "eager"])
@pytest.mark.parametrize("knobs", [
    dict(lora_target_modules=LAST), dict(lora_target_modules=["q_proj", "v_proj"]),
    dict(lora_dropout=0.05), dict(torch_dtype="float16"), dict(resident_blocks=8)],
    ids=["last layers", "two linears", "dropout", "fp16", "resident"])
def test_a_run_outside_the_proof_keeps_the_down_outputs_alone(checkpoint, tmp_path, monkeypatch,
                                                              seq, knobs):
    """What RunCompute.two_passes refuses trains as before it: the sequential path's bits, the down
    linears' outputs alone kept, whatever room there is."""
    monkeypatch.setattr(compute.RunCompute, "_dense_room", lambda self, longer: 40 * MIB)
    want = _train(checkpoint, tmp_path / "seq", monkeypatch, 0, seq, path="sequential", **knobs)
    loss, adapters, used = _train(checkpoint, tmp_path / "run", monkeypatch, 400 * MIB, seq,
                                  **knobs)
    assert used == (0, 0) and loss == want[0]
    assert all(torch.equal(adapters[k], want[1][k]) for k in want[1])
