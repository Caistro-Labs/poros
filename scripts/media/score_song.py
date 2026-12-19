"""Score held-out sung lyrics and tempo against the recording and calibrated click tracks."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def estimate_tempo(wave):
    import librosa  # here, so --help works without it
    sr, hop = 16000, 160
    onset = librosa.onset.onset_strength(y=wave, sr=sr, hop_length=hop)
    _, beats = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, trim=False)
    intervals = np.diff(beats) * hop / sr
    return {
        "beats_seconds": (beats * hop / sr).tolist(),
        "bpm": float(60 / np.median(intervals)) if len(intervals) >= 3 else None,
    }


@torch.inference_mode()
def score(args):
    import librosa
    from jiwer import process_words
    from score_speech import ASR, audio, load
    run = json.loads((args.run / "report.json").read_text())
    if run["stage"] != "passed" or len(run["valid_rows"]) != 1:
        raise ValueError("Song scoring requires one completed held-out generation")
    rows = json.loads(args.manifest.read_text())
    (target,) = [row for row in rows if row["split"] == "valid" and not row["is_instrumental"]]
    if Path(run["valid_rows"][0]["recording"]).name != Path(target["audio_path"]).name:
        raise ValueError("The evaluation recording differs from the generated prompt")
    original = args.manifest.parent / target["audio_path"]
    with original.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != run["valid_rows"][0]["audio_sha256"]
        ):
            raise ValueError("The scored reference recording differs from the training receipt")
    altered = run["tempo_counterfactual"]["changed_bpm"]
    arms = [
        ("recorded", original, target["bpm"]),
        ("base", args.run / "base-heldout.wav", target["bpm"]),
        ("adapted", args.run / "generated-heldout.wav", target["bpm"]),
        ("adapted_tempo", args.run / "adapted-tempo-counterfactual.wav", altered),
    ]
    processor = load(WhisperProcessor, ASR, args.local_asr)
    recognizer = load(WhisperForConditionalGeneration, ASR, args.local_asr).eval()
    normalize = processor.tokenizer.normalize
    metrics = []
    for name, path, bpm in arms:
        samples = audio(path)
        inputs = processor.feature_extractor(samples, sampling_rate=16000, return_tensors="pt")
        ids = recognizer.generate(
            input_features=inputs.input_features, do_sample=False, num_beams=1, max_new_tokens=80
        )
        transcription = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        errors = process_words(normalize(target["lyrics"]), normalize(transcription))
        counts = dict(
            hits=errors.hits,
            substitutions=errors.substitutions,
            deletions=errors.deletions,
            insertions=errors.insertions,
        )
        beat = estimate_tempo(samples)
        metrics.append(
            dict(
                arm=name,
                file=path.name,
                requested_bpm=bpm,
                measured=beat,
                transcript=transcription,
                wer=errors.wer,
                **counts,
            )
        )
    controls = []
    for bpm in [target["bpm"], altered]:
        pulses = librosa.clicks(times=np.arange(0.2, 8, 60 / bpm), sr=16000, length=128000)
        controls.append({"reference_bpm": bpm, **estimate_tempo(pulses)})
    return dict(
        asr=ASR,
        librosa=importlib.metadata.version("librosa"),
        lyrics=target["lyrics"],
        click_controls=controls,
        rows=metrics,
        scope=(
            "Short a cappella recording. The beat tracker can select another metrical level. "
            "Check the recorded control before interpreting generated tempo."
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--local-asr", type=Path)
    ns = parser.parse_args()
    ns.output.write_text(json.dumps(score(ns), indent=2, allow_nan=False) + "\n")
