"""Score image/video predictions against fixed Poros YCB references.

JSONL input, one row per prediction: {"file":"product.png", "id":"base-seed1",
"ocr_targets":["CHEEZ-IT"]}. Optionally include "reference_id" and "mask" for
a registered, independently segmented prediction. For videos, supply a decoded
clip file. Paths are relative to the predictions JSONL. Output is JSONL.
"""

import argparse
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def ocr(im, targets):
    def normalize(s):
        return re.sub("[^A-Z0-9]", "", s.upper())

    rotation_hits = []
    for angle in (0, 90, 180, 270):
        rotated = im.rotate(angle, expand=True)
        rotated.thumbnail((800, 800))
        if max(rotated.size) < 600:
            factor = 600 / max(rotated.size)
            rotated = rotated.resize(
                tuple(round(x * factor) for x in rotated.size), Image.Resampling.LANCZOS
            )
        buf = io.BytesIO()
        rotated.save(buf, "PNG")
        p = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "11"],
            input=buf.getvalue(),
            capture_output=True,
            check=True,
        )
        rotation_hits.append(normalize(p.stdout.decode(errors="replace")))
    return {t: any(normalize(t) in text for text in rotation_hits) for t in targets if normalize(t)}


def iou(pred, truth):
    if pred.size != truth.size:
        raise ValueError("Pair registered masks at identical resolution")
    a = np.asarray(pred.convert("L")) >= 128
    b = np.asarray(truth.convert("L")) >= 128
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else None


def decode(file):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(file),
            "-vf",
            "fps=8,scale=112:112:flags=area",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 112, 112, 3)
    if len(frames) < 2:
        raise ValueError(f"Need 2 decoded frames at 8fps, got {len(frames)}")
    return frames


def features(encoder, device):
    import torch
    from transformers import CLIPImageProcessor, CLIPModel

    model = CLIPModel.from_pretrained(encoder, local_files_only=True).to(device).eval()
    prep = CLIPImageProcessor.from_pretrained(encoder, local_files_only=True)

    def embed(images):
        chunks = []
        for start in range(0, len(images), 8):
            pixels = prep(images=images[start : start + 8], return_tensors="pt")["pixel_values"].to(
                device
            )
            with torch.inference_mode():
                out = model.get_image_features(pixel_values=pixels)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output
                chunks.append(torch.nn.functional.normalize(out, dim=-1).cpu().numpy())
        return np.concatenate(chunks)

    return embed


def object_view(image_path, mask_path=None):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if mask_path is None:
        return image
    with Image.open(mask_path) as mask:
        if mask.size != image.size:
            raise ValueError("Identity mask and image dimensions differ.")
        return Image.composite(
            image, Image.new("RGB", image.size, (127, 127, 127)), mask.convert("L")
        )


def reference_views(root, records, masked):
    return [
        object_view(root / row["image"], root / row["mask"] if masked else None) for row in records
    ]


def score(args):
    positive = rows(args.sku / f"image-{args.split}-metadata.jsonl")
    negatives = rows(args.sku / f"negative-{args.split}.jsonl")
    refs = {r["id"]: r for r in positive}
    embed = features(args.clip, args.device) if args.clip else None
    if embed:
        bank = embed(reference_views(args.sku, positive + negatives, args.foreground))
    for row in rows(args.predictions):
        file = args.predictions.parent / row["file"]
        records = {"id": row["id"], "file": row["file"], "split": args.split}
        video = file.suffix.lower() in {".mp4", ".mov", ".mkv", ".gif", ".webm"}
        if video:
            frames = decode(file)
            deltas = np.abs(np.diff(frames.astype(np.float32), axis=0)).mean(axis=(1, 2, 3)) / 255
            records.update(
                frames_8fps=len(frames),
                mean_adjacent_rgb_delta=float(deltas.mean()),
                near_frozen_pair_fraction=float(np.mean(deltas < 1 / 255)),
            )
            ims = [Image.fromarray(f) for f in frames]
        else:
            ims = [Image.open(file).convert("RGB")]
        if "ocr_targets" in row:
            if video:
                raise ValueError("Supply individual full-size frames to score OCR.")
            records["ocr_exact_normalized"] = ocr(ims[0], row["ocr_targets"])
        if "mask" in row:
            ref = refs[row["reference_id"]]
            with (
                Image.open(args.predictions.parent / row["mask"]) as pred,
                Image.open(args.sku / ref["mask"]) as truth,
            ):
                records["registered_visible_mask_iou"] = iou(pred, truth)
        if embed:
            queries = ims
            if args.foreground:
                if video or not row.get("identity_mask"):
                    raise ValueError(
                        "Foreground scoring needs a still and its independent identity_mask."
                    )
                queries = [object_view(file, args.predictions.parent / row["identity_mask"])]
            sims = embed(queries) @ bank.T
            pos = sims[:, : len(positive)].max(axis=1)
            neg = sims[:, len(positive) :].max(axis=1)
            records.update(
                sku_max_cosine=float(pos.mean()),
                distractor_max_cosine=float(neg.mean()),
                sku_minus_distractor_cosine=float((pos - neg).mean()),
            )
        print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sku", type=Path, required=True)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument(
        "--clip", type=Path, help="Optional local snapshot of openai/clip-vit-base-patch32"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--foreground",
        action="store_true",
        help="Replace background with gray using supplied object masks.",
    )
    score(p.parse_args())
