"""The windowed path on padded rows against transformers' own Gated DeltaNet module, bit for bit:
a single unpadded row, a single left-padded row, a single right-padded row and a padded batch of
3, at the rule level and the module level (outputs, the input's gradient, every parameter's).

The installed transformers masks a padded row whenever the model hands the layer a mask, a
single row included (``apply_mask_to_padding_states``; 5.14 had a batch > 1 condition, every
version Poros supports, 5.20 to 5.22, has none), and the windowed path masks the same way."""

from __future__ import annotations

import inspect

import pytest

torch = pytest.importorskip("torch")
modeling = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

from tests.linear_attention_padding_cases import CASES, T_PARTIAL, T, both  # noqa: E402


def _check(batch, left, right, level, length):
    (want, want_dh, want_dp), (got, got_dh, got_dp), mask = both(
        "windowed", level, batch, left, right, length=length)
    padded = sum(left) + sum(right) > 0
    assert (mask is not None) == padded  # transformers hands the layer a mask only when padded
    assert torch.equal(got, want)
    assert torch.equal(got_dh, want_dh)
    assert want_dp.keys() == got_dp.keys()
    for n in want_dp:
        assert torch.equal(got_dp[n], want_dp[n]), n


def test_the_installed_transformers_masks_a_single_padded_row():
    src = inspect.getsource(modeling.apply_mask_to_padding_states)
    assert "if attention_mask is not None:" in src and "shape[0] > 1" not in src
    h = torch.ones(1, 4, 2)
    m = torch.tensor([[0, 1, 1, 1]])
    assert torch.equal(modeling.apply_mask_to_padding_states(h, m)[0, 0], torch.zeros(2))


@pytest.mark.parametrize("level", ["rule", "module"])
@pytest.mark.parametrize("name,batch,left,right", CASES, ids=[c[0] for c in CASES])
def test_windowed_matches_transformers_module_bit_for_bit(name, batch, left, right, level):
    _check(batch, left, right, level, T)


@pytest.mark.parametrize("name,batch,left,right", CASES, ids=[c[0] for c in CASES])
def test_windowed_rule_level_matches_on_a_partial_last_chunk(name, batch, left, right):
    _check(batch, left, right, "rule", T_PARTIAL)


@pytest.mark.parametrize("name,batch,left,right",
                         [c for c in CASES if c[0] != "one_right_padded_row"],
                         ids=[c[0] for c in CASES if c[0] != "one_right_padded_row"])
@pytest.mark.xfail(strict=True, reason="known: the module-level windowed path is not bitwise "
                   "when the length is not a multiple of 64 (out about 1e-7); opt-in only")
def test_windowed_module_level_on_a_partial_last_chunk_is_not_bitwise_yet(name, batch, left,
                                                                          right):
    _check(batch, left, right, "module", T_PARTIAL)
