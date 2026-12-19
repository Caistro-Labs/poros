"""Reference-conditioned 24 kHz F5-TTS v1 speaker adaptation."""

from __future__ import annotations

import random
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import (
    LoraConfig,
    get_peft_model_state_dict,
    inject_adapter_in_model,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file, save_file

from poros.core.errors import PorosConfigError, PorosStepCheckError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion.data import read_splits
from poros.diffusion.resume import Resume, stamped
from poros.diffusion.stream import execution, placements
from poros.diffusion.voice_features import prepare_mels, recording_mel
from poros.runs import write_json

VOCODER = ("charactr/vocos-mel-24khz", "0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21")


def _file(repo, rev, local, name):
    return str(Path(local) / name) if local else hf_hub_download(repo, name, revision=rev)


def _model(r):
    from poros.diffusion.f5.cfm import CFM
    from poros.diffusion.f5.dit import DiT
    from poros.diffusion.recipe import BASES

    repo, rev = BASES["voice"]

    def file(name):
        return _file(repo, rev, r.local_model, "F5TTS_v1_Base/" + name)

    with open(file("vocab.txt"), encoding="utf-8") as vocabulary:
        vocab = {line.removesuffix("\n"): idx for idx, line in enumerate(vocabulary)}
    model = CFM(
        transformer=DiT(
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            text_dim=512,
            text_mask_padding=True,
            conv_layers=4,
            text_num_embeds=len(vocab),
            mel_dim=100,
        ),
        vocab_char_map=vocab,
        odeint_kwargs={"method": "euler"},
    )
    weights = load_file(file("model_1250000.safetensors"))
    state = {
        k.removeprefix("ema_model."): v for k, v in weights.items() if k not in {"step", "initted"}
    }
    for key in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
        state.pop(key, None)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    if r.train_dtype == "bf16":
        model.transformer.bfloat16()
    inject_adapter_in_model(
        LoraConfig(
            r=r.rank, lora_alpha=r.rank, target_modules=["to_q", "to_k", "to_v", "to_out.0"]
        ),
        model.transformer,
    )
    for parameter in model.transformer.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    return model


def _amp(r, device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=r.train_dtype == "bf16")


def train(r, device, out):
    import tempfile

    rows, held = read_splits(r.data, r.validation_data, "voice")
    from poros.diffusion.f5.utils import convert_char_to_pinyin
    from poros.diffusion.run import host_peak

    torch.manual_seed(r.seed)
    random.seed(r.seed)
    started = time.perf_counter()
    model = _model(r)
    events = EventWriter(out)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        preparing = time.perf_counter()
        records = rows + held
        mel_paths, cache_hits = prepare_mels(
            model, (source for source, _ in records), Path(tmp), r.voice_feature_cache
        )
        texts = [convert_char_to_pinyin([text]) for _, text in records]
        prepare_seconds = time.perf_counter() - preparing

        def loss(i):
            mel = load_file(mel_paths[i])["mel"].to(device)
            with _amp(r, device):
                if r.kernel == "triton":
                    from poros.diffusion.flow import loss as fused_loss

                    value = fused_loss(model, mel, texts[i], fused=True)
                else:
                    value = model(mel, texts[i])[0]
            return value, mel.shape[1] * 256 / 24000

        @torch.no_grad()
        def validate():
            # CFM uses both Python and torch RNG, including during evaluation.
            py_state = random.getstate()
            model.eval()
            try:
                with torch.random.fork_rng(
                    devices=[device.index or 0] if device.type == "cuda" else []
                ):
                    random.seed(r.seed + 1)
                    torch.manual_seed(r.seed + 1)
                    return sum(loss(i)[0].item() for i in range(len(rows), len(texts))) / len(held)
            finally:
                random.setstate(py_state)
                model.train()

        trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        params = [p for _, p in trained]
        opt = torch.optim.AdamW(params, lr=r.learning_rate)
        order_rng = torch.Generator().manual_seed(r.seed)
        resume = Resume(r.output, {"recipe": r.model_dump(mode="json"),
                                   "rows": stamped(rows), "held": stamped(held)},
                        r.checkpoint_every)
        placement = placements(model.transformer, device, r.execution)[0]
        with execution(model.transformer, device, placement == "streamed") as manager:
            point = resume.load()
            first, idx, seconds, order, last = 0, 0, 0.0, None, 0.0
            if point is None:
                before = validate() if held else None
            else:  # the adapter, its moments, the data order and every random state it saved
                with torch.no_grad():
                    for name, param in trained:
                        param.copy_(point["adapter"][name])
                opt.load_state_dict(point["optimizer"])
                order_rng.set_state(point["order_rng"])
                first, idx, order, before = point["step"], point["idx"], point["order"], \
                    point["before"]
                last = point["last"]  # a point saved after the final update trains no more
            model.train()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            for step in range(first, r.steps):
                last = 0.0
                for _ in range(r.gradient_accumulation):
                    if idx % len(rows) == 0:
                        order = torch.randperm(len(rows), generator=order_rng).tolist()
                    value, duration = loss(order[idx % len(rows)])
                    (value / r.gradient_accumulation).backward()
                    last += value.item() / r.gradient_accumulation
                    seconds += duration
                    idx += 1
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                if not torch.isfinite(norm) or not torch.isfinite(torch.tensor(last)):
                    raise PorosStepCheckError(f"Non-finite voice update at {step + 1}")
                opt.step()
                opt.zero_grad(set_to_none=True)
                events.emit(
                    PorosEvent(
                        event_type="step", step=step, data={"loss": last, "grad_norm": norm.item()}
                    )
                )
                if resume.due(step):
                    resume.save(step, idx=idx, order=order, before=before, last=last,
                                order_rng=order_rng.get_state(), optimizer=opt.state_dict(),
                                adapter={n: p.detach() for n, p in trained})
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - begin
            after = validate() if held else None
            staged = sum(b.weight_size_bytes for b in manager.blocks) if manager else 0
    adapter = out / "adapter"
    adapter.mkdir()
    state = get_peft_model_state_dict(model.transformer)
    save_file(
        {k: v.cpu().contiguous() for k, v in state.items()}, adapter / "adapter_model.safetensors"
    )
    model.transformer.peft_config["default"].save_pretrained(adapter)
    base, revision = r.source()
    write_json(
        adapter / "recipe.json",
        {"base": base, "revision": revision, "recipe": r.model_dump(mode="json")},
    )
    metrics = dict(
        steps=r.steps,
        loss=last,
        train_recordings=len(rows),
        validation_recordings=len(held),
        held_out_loss_before=before,
        held_out_loss_after=after,
        audio_seconds_per_second=seconds / elapsed,
        voice_feature_cache_enabled=r.voice_feature_cache is not None,
        voice_feature_cache_hits=cache_hits,
        voice_feature_cache_misses=len(mel_paths) - cache_hits,
        voice_feature_prepare_seconds=prepare_seconds,
        training_seconds=elapsed,
        total_seconds=time.perf_counter() - started,
        steps_per_second=(r.steps - first) / elapsed,
        trainable_parameters=sum(p.numel() for p in params),
        host_peak_rss_bytes=host_peak(),
        staged_base_bytes=staged,
        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    )
    write_json(
        out / "receipt.json",
        {**metrics, "media": "voice", "device": str(device), "execution": r.execution,
         "placement": placement},
    )
    return metrics


@torch.no_grad()
def synthesize(r, run, prompt, ref_audio, ref_text, device, steps, seed, base):
    from vocos import Vocos

    from poros.diffusion.f5.utils import convert_char_to_pinyin

    if not ref_audio or not ref_text or not ref_text.strip():
        raise PorosConfigError("Voice synthesis needs --reference-audio and --reference-text")
    m = _model(r).eval()
    if not base:
        weights = load_file(run / "adapter" / "adapter_model.safetensors")
        if weights.keys() != get_peft_model_state_dict(m.transformer).keys():
            raise PorosConfigError("Voice adapter keys differ from F5-TTS v1")
        set_peft_model_state_dict(m.transformer, weights)
    ref = recording_mel(m, ref_audio).to(device)
    n = ref.shape[1]
    duration = n + max(12, round(n * len(prompt.encode()) / len(ref_text.strip().encode())))
    if duration > 3000:
        raise PorosConfigError("Split the requested speech and reference into shorter segments")
    text = convert_char_to_pinyin([ref_text.strip() + " " + prompt])
    streamed = placements(m.transformer, device, r.execution)[0] == "streamed"
    with execution(m.transformer, device, streamed), _amp(r, device):
        mel, _ = m.sample(
            cond=ref,
            text=text,
            duration=duration,
            steps=steps,
            cfg_strength=2.0,
            sway_sampling_coef=-1.0,
            seed=seed,
        )
    config = _file(*VOCODER, r.local_vocoder, "config.yaml")
    vocoder = Vocos.from_hparams(config)
    vocoder.load_state_dict(
        torch.load(
            _file(*VOCODER, r.local_vocoder, "pytorch_model.bin"),
            weights_only=True,
            map_location="cpu",
        )
    )
    return (
        vocoder.eval().to(device).decode(mel[:, n:].transpose(1, 2).float()).flatten().cpu().numpy()
    )
