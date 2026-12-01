"""Shared cases: transformers' own Qwen3_5GatedDeltaNet against the same module with
poros.core.linear_attention installed, on padded and unpadded rows (outputs, the input's gradient
and every parameter's).

The padding mask reaches the layer as transformers' model hands it
(``masking_utils.create_recurrent_attention_mask``: None for an unpadded batch, else the 2-D
mask), and the module masks whenever it is given one (``apply_mask_to_padding_states``, in every
transformers version Poros supports, 5.20 to 5.22: no batch or length condition)."""

from __future__ import annotations

import copy

import torch
import transformers
from transformers.masking_utils import create_recurrent_attention_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

from poros.core import linear_attention as la

T = 256  # two windows of WINDOW
T_PARTIAL = 300  # three windows, a partial last chunk
WINDOW = 128
PAD = 37

#: (name, batch, left padding per row, right padding per row)
CASES = [
    ("one_unpadded_row", 1, [0], [0]),
    ("one_left_padded_row", 1, [PAD], [0]),
    ("one_right_padded_row", 1, [0], [PAD]),
    ("padded_batch_of_3", 3, [PAD, 0, 5], [0, 11, 0]),
]


def config(head_dim: int = 16):
    return transformers.models.qwen3_5.configuration_qwen3_5.Qwen3_5TextConfig(
        vocab_size=64, hidden_size=64, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_key_head_dim=head_dim, linear_value_head_dim=head_dim,
        linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention"], tie_word_embeddings=False)


def module(device: str = "cpu", head_dim: int = 16):
    torch.manual_seed(0)
    return modeling.Qwen3_5GatedDeltaNet(config(head_dim), layer_idx=0).to(device)


def inputs(batch, left, right, device="cpu", length=T):
    gen = torch.Generator().manual_seed(batch * 1000 + sum(left) + 7 * sum(right))
    hidden = torch.randn(batch, length, 64, generator=gen).to(device)
    full = torch.ones(batch, length, dtype=torch.long)
    for i, (lp, rp) in enumerate(zip(left, right)):
        full[i, :lp] = 0
        if rp:
            full[i, length - rp:] = 0
    mask = create_recurrent_attention_mask(config=config(), inputs_embeds=hidden,
                                           attention_mask=full.to(device))
    grad = torch.randn(batch, length, 64, generator=gen).to(device)
    return hidden, mask, grad


def run(mod, hidden, mask, grad):
    h = hidden.clone().requires_grad_(True)
    out = mod(h, attention_mask=mask)
    out.backward(grad)
    params = {n: p.grad.clone() for n, p in mod.named_parameters()}
    mod.zero_grad(set_to_none=True)
    return out.detach(), h.grad, params


def both(mode, level, batch, left, right, device="cpu", head_dim=16, length=T):
    """The plain module's (out, d_hidden, d_params) and the installed copy's, and the mask."""
    plain = module(device, head_dim)
    routed = copy.deepcopy(plain)
    VERDICTS.clear()
    rec = la.install(routed, mode, level=level, window_size=WINDOW,
                     device=device if device != "cpu" else None,
                     on_verdict=lambda path, why: VERDICTS.append(path))
    assert rec["mode"] == mode, rec
    hidden, mask, grad = inputs(batch, left, right, device, length)
    return run(plain, hidden, mask, grad), run(routed, hidden, mask, grad), mask


#: the routed model's verdicts in the last ``both`` (kernel mode: one, at its first call)
VERDICTS: list = []
