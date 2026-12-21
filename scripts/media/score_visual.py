"""Score a matched caption and image or video pair with OpenAI CLIP ViT-B/32."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

SPEC = ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")


def read_clip(path):
    if path.suffix.lower() == ".png":
        return [Image.open(path).convert("RGB")], {}
    info = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ]
    )
    stream = json.loads(info)["streams"][0]
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(-1, stream["height"], stream["width"], 3)
    changes = np.abs(np.diff(frames.astype(np.float32) / 255, axis=0))
    return [Image.fromarray(frame) for frame in frames], {
        "mean_adjacent_rgb_difference": float(changes.mean()) if len(changes) else None
    }


@torch.inference_mode()
def score(base, adapter, prompt, local):
    source, revision = (str(local), None) if local else SPEC
    model = CLIPModel.from_pretrained(source, revision=revision).eval()
    processor = CLIPProcessor.from_pretrained(source, revision=revision)
    rows = []
    for arm, path in (("base", base), ("adapter", adapter)):
        frames, metrics = read_clip(path)
        cosines = []
        for start in range(0, len(frames), 16):
            inputs = processor(
                text=[prompt], images=frames[start : start + 16], return_tensors="pt", padding=True
            )
            features = model(**inputs)
            cosines.extend((features.image_embeds @ features.text_embeds.T).flatten().tolist())
        rows.append(
            {
                "arm": arm,
                "frames": len(frames),
                "clip_text_cosine": sum(cosines) / len(cosines),
                **metrics,
            }
        )
    return {"model": SPEC, "prompt": prompt, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-model", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(score(args.base, args.adapter, args.prompt, args.local_model), indent=2)
    )
