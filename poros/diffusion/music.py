"""Text-conditioned music adaptation with an EnCodec tokenizer and delayed LM targets."""

from __future__ import annotations

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file, save_file

from poros.core.errors import PorosConfigError, PorosDataError
from poros.core.tokenizer import load_tokenizer


def teacher_forcing(codes, special):
    """Every frame of each mono codebook contributes one next-token label."""
    batch, books, frames = codes.shape
    length = frames + books - 1
    labels = codes.new_full((batch, length, books), -100)
    for book in range(books):
        labels[:, book : book + frames, book] = codes[:, book]
    inputs = codes.new_full((batch, books, length), special)
    prior = labels[:, :-1].transpose(1, 2)
    inputs[:, :, 1:] = prior.masked_fill(prior == -100, special)
    return inputs.reshape(batch * books, length), labels


def load(r, dtype):
    from transformers import MusicgenForConditionalGeneration

    source, rev = r.source()
    model = MusicgenForConditionalGeneration.from_pretrained(source, revision=rev)
    model.requires_grad_(False).eval()
    if model.decoder.config.audio_channels != 1:
        raise PorosConfigError("The music recipe expects a mono MusicGen checkpoint")
    model.poros_tokenizer = load_tokenizer(source, revision=rev)
    model.decoder.to(dtype=dtype)
    targets = ["q_proj", "k_proj", "v_proj", "out_proj"]
    if r.music_target == "codec_heads":
        targets = [f"lm_heads.{i}" for i in range(model.decoder.num_codebooks)]
    inject_adapter_in_model(
        LoraConfig(r=r.rank, lora_alpha=r.rank, target_modules=targets),
        model.decoder,
    )
    for p in model.decoder.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


@torch.no_grad()
def encode(model, r, rows, cache, device):
    import soundfile as sf
    import torchaudio.functional as af

    model.audio_encoder.to(device)
    model.text_encoder.to(device)
    projection = getattr(model, "enc_to_dec_proj", None)
    if projection is not None:
        projection.to(device)
    counts = []
    for i, (asset, caption) in enumerate(rows):
        try:
            with sf.SoundFile(asset) as file:
                audio = file.read(
                    round(r.music_seconds * file.samplerate), dtype="float32", always_2d=True
                )
                rate = file.samplerate
        except sf.SoundFileError as exc:
            raise PorosDataError(f"Cannot read music clip {asset}: {exc}") from exc
        if len(audio) < rate // 4:
            raise PorosDataError(f"Music clip is shorter than 250 ms: {asset}")
        wave = af.resample(torch.from_numpy(audio).mean(1), rate, 32000)
        if not torch.isfinite(wave).all():
            raise PorosDataError(f"Non-finite waveform in {asset}")
        codes = model.audio_encoder.encode(wave[None, None].to(device)).audio_codes
        if codes.shape[0] != 1 or codes.shape[2] != model.decoder.num_codebooks:
            raise PorosConfigError(f"Unexpected EnCodec code shape: {tuple(codes.shape)}")
        text = model.poros_tokenizer(caption, return_tensors="pt").to(device)
        condition = model.text_encoder(**text).last_hidden_state
        if projection is not None:
            condition = projection(condition)
        save_file(
            {"codes": codes[0].cpu().contiguous(), "condition": condition.cpu().contiguous()},
            cache / f"{i}.safetensors",
        )
        counts.append(codes.numel())
    model.audio_encoder.cpu()
    model.text_encoder.cpu()
    if projection is not None:
        projection.cpu()
    return counts


def _hidden(decoder, inputs, condition):
    return decoder.model(
        input_ids=inputs, use_cache=False, encoder_hidden_states=condition.to(decoder.dtype)
    ).last_hidden_state


@torch.no_grad()
def cache_hidden(decoder, paths, device, streamed):
    from poros.diffusion.stream import execution

    decoder.model.eval()
    with execution(decoder, device, streamed):
        for path in paths:
            original = load_file(path, device=str(device))
            inputs, labels = teacher_forcing(original["codes"], decoder.config.pad_token_id)
            hidden = _hidden(decoder, inputs, original["condition"])
            save_file(
                {"hidden": hidden.cpu().contiguous(), "labels": labels.cpu().contiguous()}, path
            )
    decoder.cpu()


def loss(model, row, fused=False, heads_only=False):
    if "hidden" in row:
        hidden, labels = row["hidden"], row["labels"]
    else:
        inputs, labels = teacher_forcing(row["codes"], model.decoder.config.pad_token_id)
        if heads_only:
            model.decoder.model.eval()
            with torch.no_grad():
                hidden = _hidden(model.decoder, inputs, row["condition"])
    if heads_only:
        # Only the output adapters change. Keep the frozen decoder in eval mode in both arms.
        losses = [
            torch.nn.functional.cross_entropy(
                head(hidden).float().flatten(0, 1), labels[:, :, book].reshape(-1)
            )
            for book, head in enumerate(model.decoder.lm_heads)
        ]
        return torch.stack(losses).mean()
    if fused:
        from poros.core.fused.head import aligned_head_loss

        hidden = _hidden(model.decoder, inputs, row["condition"])
        losses = [
            aligned_head_loss(hidden, head.weight, labels[:, :, book])
            for book, head in enumerate(model.decoder.lm_heads)
        ]
        return torch.stack(losses).mean()
    return model.decoder(
        input_ids=inputs,
        labels=labels,
        use_cache=False,
        encoder_hidden_states=row["condition"].to(model.decoder.dtype),
    ).loss


@torch.no_grad()
def generate(model, r, device, prompt, seed):
    from poros.diffusion.stream import execution, placements

    model.text_encoder.to(device)
    model.audio_encoder.to(device)
    proj = getattr(model, "enc_to_dec_proj", None)
    if proj is not None:
        proj.to(device)
    batch = model.poros_tokenizer(prompt, return_tensors="pt").to(device)
    torch.manual_seed(seed)
    frame_rate = model.audio_encoder.config.frame_rate
    tokens = round(r.music_seconds * frame_rate) + model.decoder.num_codebooks - 1
    with (
        execution(model.decoder, device,
                  placements(model.decoder, device, r.execution)[0] == "streamed"),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=r.train_dtype == "bf16"),
    ):
        audio = model.generate(**batch, max_new_tokens=tokens, do_sample=True, guidance_scale=3.0)
    return audio[0, 0].float().cpu().numpy()
