"""Reproduce the product-retrieval positive and hard-negative controls across recordings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import ycb_archive
from build_fixture import make_negatives
from download import SPLITS
from score import features, reference_views, rows

ENCODER = "openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"


def calibrate(args, temp):
    positives = rows(args.sku / "image-train-metadata.jsonl")
    refs = rows(args.sku / "image-val-metadata.jsonl")
    hard_refs = rows(args.sku / "negative-val.jsonl")
    for directory in ("images", "masks"):
        (temp / directory).mkdir()
    negatives = [row for scene in SPLITS["train"] for row in make_negatives(scene, temp)]
    queries = reference_views(args.sku, positives, args.foreground)
    queries.extend(reference_views(temp, negatives, args.foreground))
    embed = features(args.clip, args.device)
    bank = embed(reference_views(args.sku, refs + hard_refs, args.foreground))
    similarities = embed(queries) @ bank.T
    margins = similarities[:, : len(refs)].max(1) - similarities[:, len(refs) :].max(1)
    pos, neg = margins[: len(positives)], margins[len(positives) :]
    auc = np.mean(pos[:, None] > neg) + 0.5 * np.mean(pos[:, None] == neg)
    records = [
        {
            "scene": r["scene"],
            "frame": r["source_frame"],
            "object": r["product"],
            "same_sku": i < len(positives),
            "cosine_margin": float(margins[i]),
        }
        for i, r in enumerate(positives + negatives)
    ]
    return dict(
        encoder=ENCODER,
        foreground_masked=args.foreground,
        threshold=0,
        num_positive=len(pos),
        num_negative=len(neg),
        true_positive=int((pos > 0).sum()),
        false_positive=int((neg > 0).sum()),
        pairwise_auroc=float(auc),
        rows=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sku", type=Path, required=True)
    p.add_argument(
        "--cache", type=Path, required=True, help="Source members retained by the builder."
    )
    p.add_argument(
        "--clip", type=Path, required=True, help="Pinned local OpenAI ViT-B/32 snapshot."
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--foreground", action="store_true")
    args = p.parse_args()
    ycb_archive.CACHE = args.cache.resolve()
    with TemporaryDirectory() as tmp:
        print(json.dumps(calibrate(args, Path(tmp)), indent=2))
