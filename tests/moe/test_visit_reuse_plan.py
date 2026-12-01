"""The planner's figures for a looped decoder (Inkling 2 Mini's release config, no weights) with
its expert-output reuse counted: on path efficient, the default and lowest-VRAM path, the reuse
never runs (poros.train.compute), so its figures are what they were before the reuse existed
(pinned below, from the tree before it); on fast and sequential they grow by exactly its bytes."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from poros.plan import estimate  # noqa: E402

TEXT = {"model_type": "inkling2_loop_text", "hidden_size": 2304, "num_hidden_layers": 24,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "intermediate_size": 1152, "moe_intermediate_size": 1152, "n_routed_experts": 128,
        "num_experts_per_tok": 8, "vocab_size": 200064,
        "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}}
MODEL = {"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt"},
         "text_config": TEXT}


def _key(seq, cache=None):
    return {"block_size": 1, "entry": "moe", "batch": 1, "grad_accum": 8, "seq_len": seq,
            "lora_rank": 16, "lora_dropout": 0.0, "expert_cache": cache, "offload": False}


@pytest.mark.parametrize("seq", [512, 4096, 8192])
def test_efficient_holds_what_it_did_before_the_reuse(seq):
    s = estimate._sizes(MODEL)
    before = estimate._variable(estimate._knobs(_key(seq), "efficient", s), s, "efficient")
    kn = estimate._knobs(_key(seq), "efficient", s)
    assert kn.reuse == 0
    # the same figure with the reuse term taken out: nothing else moved
    assert before == estimate._variable(estimate.dataclasses.replace(kn, reuse=0), s,
                                        "efficient")
    shapes = [(1, seq)] * 8
    assert estimate.token_bytes(TEXT, path="efficient", entry="moe", block_size=None,
                                shapes=shapes) == estimate.token_bytes(
        TEXT, path="efficient", entry="moe", block_size=None, shapes=shapes, visit_reuse=False)


def test_the_figures_before_the_reuse_are_unchanged_on_efficient():
    """Pinned from the tree before the reuse was counted, for a small card's recipe (1 x 8,
    rank 16) at 512 and 4096 tokens."""
    s = estimate._sizes(MODEL)
    got = {seq: estimate._variable(estimate._knobs(_key(seq), "efficient", s), s, "efficient")
           for seq in (512, 4096)}
    assert got == {512: PINNED_EFFICIENT[512], 4096: PINNED_EFFICIENT[4096]}
    tb = {seq: estimate.token_bytes(TEXT, path="efficient", entry="moe", block_size=None,
                                    shapes=[(1, seq)] * 8) for seq in (512, 4096)}
    assert tb == PINNED_TOKEN_BYTES


@pytest.mark.parametrize("path", ["fast", "sequential"])
def test_where_the_reuse_may_run_its_bytes_count(path):
    s = estimate._sizes(MODEL)
    kn = estimate._knobs(_key(4096), path, s)
    assert kn.reuse == 48 * 4096 * 2 * 4 * 2304  # two fp32-bounded states, each of 48 visits
    without = estimate._variable(estimate.dataclasses.replace(kn, reuse=0), s, path)
    assert estimate._variable(kn, s, path) - without == kn.reuse
    shapes = [(1, 4096)] * 8
    on = estimate.token_bytes(TEXT, path=path, entry="moe", block_size=None, shapes=shapes,
                              visit_reuse=True)
    off = estimate.token_bytes(TEXT, path=path, entry="moe", block_size=None, shapes=shapes)
    assert on - off == estimate.visit_reuse_bytes(TEXT, shapes) > 0
    # a set expert cache lets it run on efficient too: counted there then
    assert estimate._knobs(_key(4096, cache=4), "efficient", s).reuse == kn.reuse


def test_a_decoder_without_a_loop_counts_no_reuse():
    plain = {k: v for k, v in TEXT.items() if k != "loop_config"}
    assert estimate.visit_reuse_bytes(plain, [(1, 4096)]) == 0
    s = estimate._sizes({**MODEL, "text_config": plain})
    assert estimate._knobs(_key(4096), "fast", s).reuse == 0


#: The figures before the reuse was counted (poros/plan/estimate.py at the tree before it).
PINNED_EFFICIENT = {512: 17834934272.0, 4096: 34103885824.0}
PINNED_TOKEN_BYTES = {512: 490733568.0, 4096: 8153726976.0}
