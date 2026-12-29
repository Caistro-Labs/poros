"""The mask of a sliding layer whose rows are exactly the window's length: transformers' own for
every released family (Gemma 3 and 4), the full layers' (None: causal) for Muse Glimmer alone,
whose fused layers take no mask."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

SMALL = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
             num_attention_heads=2, num_key_value_heads=1, head_dim=16, sliding_window=8,
             layer_types=["sliding_attention", "full_attention"])


@pytest.mark.usefixtures("cpu_only")
@pytest.mark.parametrize("family", ["Gemma3Text", "Gemma4Text", "MuseGlimmerText"])
def test_rows_of_exactly_the_window(family, tmp_path):
    from transformers.masking_utils import create_sliding_window_causal_mask

    from tests.test_train_loop_cpu import _make_trainer

    config = getattr(transformers, f"{family}Config", None)
    if config is None:
        pytest.skip(f"this transformers has no {family}")
    cfg = config(**SMALL)
    cfg._attn_implementation = "sdpa"
    kind = {"Gemma3Text": "Gemma3ForCausalLM", "Gemma4Text": "Gemma4ForCausalLM",
            "MuseGlimmerText": "MuseGlimmerTextModel"}[family]
    model = getattr(transformers, kind)(cfg)
    if family == "MuseGlimmerText":
        model = torch.nn.ModuleDict({"model": model, "lm_head": torch.nn.Linear(32, 64)})
        model.config, model.model, model.lm_head = cfg, model["model"], model["lm_head"]
    from peft import LoraConfig, get_peft_model

    if family != "MuseGlimmerText":
        model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"]))
    tr = _make_trainer(torch, model, str(tmp_path))
    for length in (7, 8, 9):
        x, pos = torch.zeros(1, length, 32), torch.arange(length)[None]
        got = tr._prepare_decoder_attention(x, None, pos).mask["sliding_attention"]
        want = create_sliding_window_causal_mask(
            config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None,
            position_ids=pos)
        if family == "MuseGlimmerText" and length == 8:
            want = None
        assert (got is None) == (want is None), length
        assert got is None or torch.equal(got, want), length
