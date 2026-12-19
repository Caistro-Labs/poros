"""Speech LoRA through a Transformers processor: Whisper (encoder-decoder) and wav2vec 2.0 (CTC)
recognize speech, Dia speaks text. One recipe.

Rows are the voice manifest's `{"audio": "take.wav", "text": "what was said"}`. Recognition
reports the held-out word error rate before and after, and `transcribe` reloads the adapter for
new audio. Dia reports the held-out loss, and `sample` speaks a new line.
"""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from poros.core.errors import PorosConfigError, PorosDataError
from poros.core.events import EventWriter, PorosEvent
from poros.diffusion.data import read_manifest, read_splits
from poros.diffusion.recipe import settings_error
from poros.runs import write_json


@dataclass(frozen=True)
class Family:
    name: str
    checkpoint: str
    kind: Literal["seq2seq", "ctc", "tts"]


FAMILIES = {
    "whisper": Family("Whisper", "openai/whisper-large-v3-turbo", "seq2seq"),
    "wav2vec2": Family("wav2vec 2.0", "facebook/wav2vec2-base-960h", "ctc"),
    "dia": Family("Dia", "nari-labs/Dia-1.6B-0626", "tts"),
}


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    device: Literal["cpu", "cuda", "mps"] = "cuda"
    steps: int = Field(200, gt=0)
    checkpoint_every: int = Field(0, ge=0)  # 0: no resume point
    batch_size: int = Field(8, gt=0)
    rank: int = Field(16, gt=0)
    learning_rate: float = Field(1e-4, gt=0)
    seed: int = Field(42, ge=0, lt=2**32)
    language: str | None = "en"  # Whisper only; None lets a multilingual model detect it
    validation_data: Path | None = None
    local_model: Path | None = None
    checkpoint: str | None = None
    revision: str | None = None


def _load(family, cfg, device):
    """The processor and model at a pinned commit (or a local folder), and that commit."""
    import torch
    import transformers
    from transformers import AutoProcessor

    if cfg.local_model:
        source, revision = str(cfg.local_model.expanduser().resolve()), None
    else:
        from huggingface_hub import constants, snapshot_download
        from huggingface_hub.errors import GatedRepoError

        repo = cfg.checkpoint or FAMILIES[family].checkpoint
        skip = ["*.h5", "*.msgpack", "*.onnx*", "*.ckpt", "*.pt", "*.pth"]
        try:
            source = snapshot_download(repo, revision=cfg.revision,
                                       ignore_patterns=[*skip, "*.bin"],
                                       local_files_only=constants.HF_HUB_OFFLINE)
            if not any(Path(source).glob("*.safetensors")):  # PyTorch weights only
                source = snapshot_download(repo, revision=Path(source).name, ignore_patterns=skip,
                                           local_files_only=constants.HF_HUB_OFFLINE)
        except GatedRepoError:  # the CLI names it E_HUB_AUTH
            raise
        except OSError as exc:
            raise PorosConfigError(f"Cannot get {repo}: {exc}. Or pass local_model.") from exc
        revision = Path(source).name
    kind = FAMILIES[family].kind
    cls = getattr(transformers, {"seq2seq": "AutoModelForSpeechSeq2Seq", "ctc": "AutoModelForCTC",
                                 "tts": "DiaForConditionalGeneration"}[kind])
    dtype = (torch.bfloat16 if device.type == "mps" or device.type == "cuda"
             and torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32)
    try:
        model = cls.from_pretrained(source, torch_dtype=dtype)
    except ValueError as exc:  # the auto class has no mapping for this checkpoint
        raise PorosConfigError(f"{family} trains {kind} speech models, not {source}") from exc
    return AutoProcessor.from_pretrained(source), model.requires_grad_(False).to(device), revision


def _audio(path, rate):
    import soundfile as sf
    import torch
    import torchaudio.functional as F

    try:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise PorosDataError(f"Cannot read {path}: {exc}") from exc
    wav = torch.from_numpy(wav.mean(axis=1))
    return (F.resample(wav, sr, rate) if sr != rate else wav).numpy()


def _seconds(path):
    import soundfile as sf

    try:
        return sf.info(str(path)).duration
    except (OSError, RuntimeError) as exc:
        raise PorosDataError(f"Cannot read {path}: {exc}") from exc


def _features(proc, kind, paths, model):
    fe = proc.feature_extractor
    audio = [_audio(p, fe.sampling_rate) for p in paths]
    # Whisper reads a fixed 30 s window, or long-form audio whole; CTC models read the longest
    # clip of the batch.
    options = {"padding": True}
    if kind == "seq2seq":
        options = ({"truncation": False, "padding": "longest", "return_attention_mask": True}
                   if max(map(len, audio)) > fe.n_samples else {})
    feats = fe(audio, sampling_rate=fe.sampling_rate, return_tensors="pt", **options)
    return {k: v.to(model.device, model.dtype if v.is_floating_point() else None)
            for k, v in feats.items()}


def _labels(proc, kind, texts, model):
    if kind == "ctc":  # a character vocabulary is one case: LibriSpeech's is upper case
        vocab = proc.tokenizer.get_vocab()
        upper = any(c.isupper() for c in vocab)
        # Words split at punctuation as WER splits them. Other characters outside the
        # vocabulary would train as unknown tokens.
        texts = [" ".join(_words(t)) for t in texts]
        texts = [" ".join("".join(c for c in (t.upper() if upper else t) if c == " " or c in vocab)
                          .split()) for t in texts]
        if not all(texts):
            raise PorosDataError("A transcript has no characters the model can spell. "
                                 "Write numbers and symbols as words.")
    tok = proc.tokenizer(texts, padding=True, return_tensors="pt")
    labels = tok.input_ids.masked_fill(tok.attention_mask == 0, -100)
    start = getattr(model.config, "decoder_start_token_id", None)
    if kind == "seq2seq" and (labels[:, 0] == start).all():
        labels = labels[:, 1:]  # the model prepends it when it shifts the labels
    return labels.to(model.device)


def _spoken(proc, rows, model):
    """Dia's training batch: speaker-tagged text in, the recording's codec frames as labels."""
    rate = proc.feature_extractor.sampling_rate
    texts = [t if t.startswith("[S") else f"[S1] {t}" for _, t in rows]
    inputs = proc(text=texts, audio=[_audio(a, rate) for a, _ in rows], generation=False,
                  output_labels=True, padding=True, return_tensors="pt")
    return {k: v.to(model.device) for k, v in inputs.items()}


def _decode(proc, kind, model, feats, language):
    import torch

    with torch.no_grad():
        if kind == "seq2seq":
            # Long-form audio is transcribed in timestamped 30 s segments.
            options = ({"return_timestamps": True} if feats["input_features"].shape[-1]
                       > proc.feature_extractor.nb_max_frames else {})
            if _multilingual(model):  # English-only checkpoints take neither
                options.update(task="transcribe", **({"language": language} if language else {}))
            ids = model.generate(**feats, max_new_tokens=225, **options)
            return proc.batch_decode(ids, skip_special_tokens=True)
        return proc.batch_decode(model(**feats).logits.argmax(-1))


def _multilingual(model):
    return getattr(model.generation_config, "is_multilingual", False)


def _words(text):
    # Punctuation only: vowel signs and other marks belong to the word.
    return "".join(" " if c != "'" and unicodedata.category(c).startswith("P") else c
                   for c in text.lower()).split()


def wer(references, hypotheses):
    """Word error rate: edits over reference words, after lower case and punctuation removal."""
    edits = words = 0
    for ref, hyp in zip(references, hypotheses):
        r, h = _words(ref), _words(hyp)
        row = list(range(len(h) + 1))
        for i, rw in enumerate(r, 1):
            prev, row[0] = row[0], i
            for j, hw in enumerate(h, 1):
                prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (rw != hw))
        edits, words = edits + row[-1], words + len(r)
    return edits / max(words, 1)


def _transcribe_rows(proc, kind, model, paths, language, batch_size):
    out = []
    for i in range(0, len(paths), batch_size):
        feats = _features(proc, kind, paths[i:i + batch_size], model)
        out += [t.strip() for t in _decode(proc, kind, model, feats, language)]
    return out


def _device(name):
    from poros.diffusion import accel

    return accel.device(name)


def train(family, *, data: Path, output: Path, **settings) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    from poros.diffusion import accel
    from poros.diffusion.output import stage_directory
    from poros.diffusion.resume import Resume, stamped
    from poros.media import _mark_run

    try:
        cfg = _Settings.model_validate(settings)
    except ValidationError as exc:
        raise settings_error(exc, "speech-recognition-and-dia", _Settings.model_fields) from None
    kind = FAMILIES[family].kind
    device = _device(cfg.device)
    rows, held = read_splits(Path(data), cfg.validation_data, "voice")
    if kind == "seq2seq" and (long := [str(a) for a, _ in rows if _seconds(a) > 30]):
        raise PorosDataError(f"Whisper trains on recordings of 30 s or less. Split these: "
                             f"{', '.join(long[:5])}")
    smaller = (f"Set batch_size to {cfg.batch_size // 2} or lower." if cfg.batch_size > 1
               else "Choose a smaller checkpoint.")
    with accel.mac_oom(smaller), stage_directory(Path(output)) as stage:
        proc, model, revision = _load(family, cfg, device)
        if kind == "seq2seq" and cfg.language and not _multilingual(model):
            if cfg.language != "en":
                raise PorosConfigError("This Whisper checkpoint is English only. Set language "
                                       "to en, or choose a multilingual checkpoint.")
        elif kind == "seq2seq" and cfg.language:
            try:
                proc.tokenizer.set_prefix_tokens(language=cfg.language, task="transcribe")
            except ValueError as exc:
                raise PorosConfigError(f"Whisper has no language {cfg.language!r}. Use a code "
                                       "such as en or sw.") from exc
        set_seed(cfg.seed)  # NumPy too: wav2vec 2.0 draws its SpecAugment masks there
        lora = LoraConfig(r=cfg.rank, lora_alpha=cfg.rank,
                          target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "o_proj"])
        try:
            model = get_peft_model(model, lora)
        except ValueError as exc:
            raise PorosConfigError(f"No attention projections to adapt: {exc}") from exc
        params = [p for p in model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate)
        events = EventWriter(stage)
        metrics = {"steps": cfg.steps, "train_rows": len(rows), "validation_rows": len(held),
                   "trainable_parameters": sum(p.numel() for p in params)}

        def evaluate(when):
            model.eval()
            if kind == "tts":
                with torch.no_grad():
                    losses = [model(**_spoken(proc, held[i:i + cfg.batch_size], model)).loss.item()
                              for i in range(0, len(held), cfg.batch_size)]
                metrics[f"held_out_loss_{when}"] = sum(losses) / len(losses)
            else:
                heard = _transcribe_rows(proc, kind, model, [a for a, _ in held], cfg.language,
                                         cfg.batch_size)
                metrics[f"held_out_wer_{when}"] = wer([t for _, t in held], heard)
            model.train()

        trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        resume = Resume(output, {"settings": cfg.model_dump(mode="json"),
                                 "rows": stamped(rows), "held": stamped(held)},
                        cfg.checkpoint_every)
        point = resume.load()
        first = 0
        if point is not None:
            with torch.no_grad():
                for name, param in trained:
                    param.copy_(point["adapter"][name])
            optimizer.load_state_dict(point["optimizer"])
            first, metrics = point["step"], point["metrics"]
        elif held:
            evaluate("before")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(cfg.seed))

        summed = getattr(model.config, "ctc_loss_reduction", "mean") == "sum"  # wav2vec2's

        def accumulate(batch, micro, step):
            """One update's gradients, in micro-batches of ``micro`` rows; their mean loss.
            Whisper's loss averages tokens: each micro-batch weighs by its share of them."""
            tokens = (_labels(proc, kind, [t for _, t in batch], model).ne(-100).sum().item()
                      if kind == "seq2seq" else 0)
            total = 0.0
            for i in range(0, len(batch), micro):
                part = batch[i:i + micro]
                if kind == "tts":
                    loss = model(**_spoken(proc, part, model)).loss
                else:
                    labels = _labels(proc, kind, [t for _, t in part], model)
                    loss = model(**_features(proc, kind, [a for a, _ in part], model),
                                 labels=labels).loss
                if not torch.isfinite(loss):
                    raise PorosDataError(f"Non-finite loss at step {step}")
                share = (1.0 if summed else labels.ne(-100).sum().item() / tokens if tokens
                         else len(part) / len(batch))
                (loss * share).backward()
                total += loss.item() * share
            return total

        # A card short of memory (Whisper small in fp32 on a 16 GB T4) halves the micro-batch;
        # every update still averages batch_size rows.
        micro = metrics.get("micro_batch_size", cfg.batch_size)  # a resume's, as it was halved
        model.train()
        clock = time.perf_counter()
        for step in range(first, cfg.steps):
            batch = [rows[order[(step * cfg.batch_size + k) % len(rows)]]
                     for k in range(cfg.batch_size)]
            while True:
                try:
                    metrics["loss"] = accumulate(batch, micro, step)
                    break
                except torch.OutOfMemoryError:
                    if micro == 1:
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    micro = metrics["micro_batch_size"] = micro // 2
                if device.type == "cuda":  # the peak of the micro-batch that trains
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            events.emit(PorosEvent(event_type="step", step=step,
                                   data={"loss": metrics["loss"], "grad_norm": norm}))
            if resume.due(step):
                resume.save(step, metrics=metrics, optimizer=optimizer.state_dict(),
                            adapter={n: p.detach() for n, p in trained})
        accel.synchronize(device)
        metrics["training_seconds"] = time.perf_counter() - clock  # this process's steps
        metrics["steps_per_second"] = (cfg.steps - first) / metrics["training_seconds"]
        if device.type == "cuda":
            metrics["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        metrics.update(accel.mac_peak(device))
        if held:
            evaluate("after")
        adapter = stage / "adapter"
        model.save_pretrained(adapter)
        proc.save_pretrained(adapter)
        recipe = {"model_id": family, "media": "voice" if kind == "tts" else "text", "kind": kind,
                  "base": str(cfg.local_model.expanduser().resolve()) if cfg.local_model
                  else cfg.checkpoint or FAMILIES[family].checkpoint,
                  "revision": revision, "settings": cfg.model_dump(mode="json")}
        write_json(adapter / "recipe.json", recipe)
        write_json(stage / "receipt.json", {**recipe, "device": device.type, "metrics": metrics})
        _mark_run(stage, family)
    resume.clear()
    return metrics


def transcribe(family, run: Path, audio: Path, *, output=None, base=False, device=None) -> dict:
    """One file's words, or a manifest's word error rate for the base and the adapter."""
    from peft import PeftModel

    adapter = Path(run) / "adapter"
    saved = json.loads((adapter / "recipe.json").read_text())
    cfg = _Settings.model_validate(saved["settings"])
    cfg = cfg.model_copy(update={"local_model": Path(saved["base"])} if cfg.local_model else
                         {"checkpoint": saved["base"], "revision": saved["revision"]})
    proc, model, _ = _load(family, cfg, _device(device or cfg.device))
    model = PeftModel.from_pretrained(model, adapter).eval()
    kind, audio = saved["kind"], Path(audio)
    batch = cfg.batch_size
    if audio.suffix == ".jsonl":
        rows = read_manifest(audio.expanduser().resolve(), "voice")
        paths, refs = [a for a, _ in rows], [t for _, t in rows]
        heard = _transcribe_rows(proc, kind, model, paths, cfg.language, batch)
        with model.disable_adapter():
            plain = _transcribe_rows(proc, kind, model, paths, cfg.language, batch)
        if output is not None:
            Path(output).write_text("".join(
                json.dumps({"audio": str(p), "text": r, "base": b, "adapter": h}) + "\n"
                for p, r, b, h in zip(paths, refs, plain, heard)))
        return {"rows": len(rows), "wer_base": wer(refs, plain), "wer_adapter": wer(refs, heard)}
    if base:
        with model.disable_adapter():
            text = _transcribe_rows(proc, kind, model, [audio], cfg.language, 1)[0]
    else:
        text = _transcribe_rows(proc, kind, model, [audio], cfg.language, 1)[0]
    if output is not None:
        Path(output).write_text(text + "\n")
    return {"text": text}


def sample(family, run: Path, *, prompt, output: Path, seed, steps, device, base,
           **conditioning) -> str:
    """Dia speaks a new line; recognition models refuse by name."""
    import tempfile
    from contextlib import nullcontext

    import soundfile as sf
    import torch
    from peft import PeftModel

    from poros.diffusion.publish import publish

    if FAMILIES[family].kind != "tts":
        raise PorosConfigError(f"{family} transcribes speech: poros media transcribe RUN AUDIO")
    if conditioning:
        raise PorosConfigError(f"{family} takes no options: {', '.join(sorted(conditioning))}")
    adapter = Path(run) / "adapter"
    saved = json.loads((adapter / "recipe.json").read_text())
    cfg = _Settings.model_validate(saved["settings"])
    cfg = cfg.model_copy(update={"local_model": Path(saved["base"])} if cfg.local_model else
                         {"checkpoint": saved["base"], "revision": saved["revision"]})
    proc, model, _ = _load(family, cfg, _device(device or cfg.device))
    model = PeftModel.from_pretrained(model, adapter).eval()
    text = prompt if prompt.startswith("[S") else f"[S1] {prompt}"
    inputs = {k: v.to(model.device) for k, v in
              proc(text=[text], padding=True, return_tensors="pt").items()}
    torch.manual_seed(seed)
    with torch.no_grad(), (model.disable_adapter() if base else nullcontext()):
        # Dia's published sampling settings
        codes = model.generate(**inputs, max_new_tokens=3072, guidance_scale=3.0, temperature=1.8,
                               top_p=0.90, top_k=45)
    wav = proc.batch_decode(codes)[0]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        rendered = Path(tmp) / output.name
        rate = proc.feature_extractor.sampling_rate
        sf.write(rendered, wav.float().cpu().numpy().squeeze(), rate)
        publish(rendered, output)
    return "voice"
