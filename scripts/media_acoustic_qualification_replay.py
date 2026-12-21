"""Synthesize new text using a trained Poros Pocket qualification checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import media_acoustic_qualification as training
import soundfile as sf
import torch
import yaml
from safetensors.torch import load_file


def run(args):
    training.verify_source(args.source)
    sys.path.insert(0, str(args.source.resolve()))
    from pocket_tts.modules.stateful_module import init_states
    from pocket_tts.utils.config import Config

    ckpt = args.checkpoint
    report = json.loads((ckpt / "report.json").read_text())
    if report.get("status") != "passed":
        raise ValueError("Expected a completed generator training report")
    torch.set_num_threads(args.threads)
    if training.digest(ckpt / "generator.safetensors") != report["checkpoint_sha256"]:
        raise ValueError("Generator checksum does not match this run")
    if training.digest(args.tokenizer) != training.TOKENIZER_SHA:
        raise ValueError("Tokenizer checksum does not match the published English tokenizer")
    native = args.pocket_weights is not None
    weights_file = args.pocket_weights if native else args.open_mimi / "model.safetensors"
    if training.digest(weights_file) != report["codec_sha256"]:
        raise ValueError("Codec checksum does not match this generator")
    cfg = yaml.safe_load((args.source / "pocket_tts/config/english.yaml").read_text())
    cfg["flow_lm"]["lookup_table"]["tokenizer_path"] = str(args.tokenizer.resolve())
    cfg["flow_lm"]["transformer"]["num_layers"] = report["layers"]
    config = Config(**cfg)
    model = training.fresh_generator(config, args.source, args.device).eval()
    model.load_state_dict(load_file(ckpt / "generator.safetensors"), strict=True)
    bridge = load_file(ckpt / "codec-bridge.safetensors")
    codec = training.load_codec(args, config)
    with torch.inference_mode():
        if args.reference:
            feat = training.acoustic(
                codec, training.waveform(args.reference).to(args.device), native
            )
            ref = (feat - bridge["center"]) @ bridge["basis"]
        else:
            ref = load_file(ckpt / "reference.safetensors")["reference"]
        tokens = torch.tensor(
            model.flow_lm.conditioner.tokenizer.encode(args.text), device=args.device
        )
        torch.manual_seed(args.seed)
        latent = model.generate(
            [tokens],
            [ref[:62].to(args.device)],
            max_frames=args.max_frames,
            eos_threshold=float("inf") if args.fixed_length else -1.0,
        )[0].cpu()
        if latent.shape[0] < 8:
            raise RuntimeError(
                f"Model stopped at {len(latent)} frames. Mimi needs at least 8 to decode."
            )
        raw = ((latent @ bridge["basis"].T) + bridge["center"]).to(args.device)[None]
        if native:
            ratio = round(codec.encoder_frame_rate / codec.frame_rate)
            wav = codec.decode_from_latent(raw, init_states(codec, 1, (raw.shape[1] + 8) * ratio))[
                0, 0
            ]
        else:
            wav = codec.decoder(raw.transpose(1, 2).contiguous()).audio_values[0, 0]
    if not torch.isfinite(wav).all():
        raise ValueError("Non-finite decoder output")
    sf.write(args.wav, wav.cpu().float().numpy(), 24000, subtype="FLOAT")
    print(
        json.dumps(
            {"frames": len(latent), "sample_rate": 24000, "sha256": training.digest(args.wav)}
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "source", "tokenizer", "wav"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    codec = parser.add_mutually_exclusive_group(required=True)
    codec.add_argument("--pocket-weights", type=Path)
    codec.add_argument("--open-mimi", type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=50)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--fixed-length", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.max_frames) < 1:
        parser.error("Threads and frame count must be positive")
    run(args)
