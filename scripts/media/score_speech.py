"""Render held-out utterances and compare intelligibility and reference-speaker similarity."""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from jiwer import process_words
from transformers import (
    AutoFeatureExtractor,
    WavLMForXVector,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

ASR = ("openai/whisper-tiny.en", "87c7102498dcde7456f24cfd30239ca606ed9063")
SPEAKER = ("microsoft/wavlm-base-plus-sv", "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e")


def load(cls, spec, local):
    return cls.from_pretrained(str(local or spec[0]), revision=None if local else spec[1])


def audio(path):
    samples, rate = sf.read(path, always_2d=True, dtype="float32")
    return AF.resample(torch.from_numpy(samples).mean(1), rate, 16000).numpy()


@torch.inference_mode()
def score(items, reference, asr_local, speaker_local):
    asr = load(WhisperForConditionalGeneration, ASR, asr_local).eval()
    processor = load(WhisperProcessor, ASR, asr_local)
    sv = load(WavLMForXVector, SPEAKER, speaker_local).eval()
    features = load(AutoFeatureExtractor, SPEAKER, speaker_local)

    def embed(wav):
        inputs = features(wav, sampling_rate=16000, return_tensors="pt")
        return torch.nn.functional.normalize(sv(**inputs).embeddings.float())

    enrolled = embed(audio(reference))
    results = []
    for item in items:
        wav = audio(item["file"])
        feats = processor.feature_extractor(
            wav, sampling_rate=16000, return_tensors="pt"
        ).input_features
        tokens = asr.generate(
            input_features=feats, do_sample=False, num_beams=1, max_new_tokens=180
        )
        hypothesis = processor.batch_decode(tokens, skip_special_tokens=True)[0].strip()
        norm = processor.tokenizer.normalize
        errors = process_words(norm(item["text"]), norm(hypothesis))
        results.append(
            {
                **item,
                "transcription": hypothesis,
                "speaker_cosine": float((embed(wav) * enrolled).sum()),
                "substitutions": errors.substitutions,
                "deletions": errors.deletions,
                "insertions": errors.insertions,
                "words": errors.hits + errors.substitutions + errors.deletions,
            }
        )
    summary = {}
    for arm in sorted({r["arm"] for r in results}):
        rows = [r for r in results if r["arm"] == arm]
        errors = sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in rows)
        summary[arm] = {
            "corpus_wer": errors / sum(r["words"] for r in rows),
            "speaker_cosine_mean": sum(r["speaker_cosine"] for r in rows) / len(rows),
        }
    return {
        "asr": ASR,
        "speaker_encoder": SPEAKER,
        "reference": str(reference),
        "rows": results,
        "summary": summary,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "manifest",
        type=Path,
        help="JSONL with arm, text, and file for each rendered or human recording",
    )
    ap.add_argument("reference", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--local-asr", type=Path)
    ap.add_argument("--local-speaker", type=Path)
    args = ap.parse_args()
    items = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    for item in items:
        item["file"] = str((args.manifest.parent / item["file"]).resolve())
    report = score(items, args.reference, args.local_asr, args.local_speaker)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["summary"], indent=2))
