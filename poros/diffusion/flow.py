"""F5's masked conditional-flow objective with a fused clean/noise interpolation."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F


def terms(clean, noise, time, mask, fused=False):
    if fused:
        from poros.diffusion.noise_kernel import flow_terms

        return flow_terms(clean, noise, time, mask)
    t = time[:, None, None]
    mixed = (1 - t) * noise + t * clean
    return mixed, clean - noise, torch.where(mask[:, :, None], torch.zeros_like(clean), clean)


def loss(model, clean, text, fused):
    from poros.diffusion.f5.utils import lens_to_mask, list_str_to_idx, mask_from_frac_lengths

    # Each microbatch is one complete utterance. Match the draw order in F5-TTS 1.2.0.
    size, frames, _ = clean.shape
    lens = torch.full((size,), frames, device=clean.device, dtype=torch.long)
    valid = lens_to_mask(lens, length=frames)
    frac = torch.empty(size, device=clean.device).uniform_(*model.frac_lengths_mask)
    span = mask_from_frac_lengths(lens, frac) & valid
    noise = torch.randn_like(clean)
    time = torch.rand(size, device=clean.device, dtype=clean.dtype)
    mixed, flow, cond = terms(clean, noise, time, span, fused=fused)
    drop_audio = random.random() < model.audio_drop_prob
    drop_text = random.random() < model.cond_drop_prob
    tokens = list_str_to_idx(text, model.vocab_char_map).to(clean.device)
    pred = model.transformer(
        x=mixed,
        cond=cond,
        text=tokens,
        time=time,
        mask=valid,
        drop_audio_cond=drop_audio or drop_text,
        drop_text=drop_text,
    )
    return F.mse_loss(pred.float(), flow, reduction="none")[span].mean()
