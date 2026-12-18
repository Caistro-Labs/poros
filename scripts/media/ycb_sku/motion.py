"""Compare visible camera motion in a generated clip with a held-out product shoot."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


def frames(path, width, height):
    """Center crop to the evaluation aspect ratio, preserving each source frame."""
    vf = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}"
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ]
    )
    data = np.frombuffer(raw, np.uint8).reshape(-1, height, width)
    if len(data) < 2:
        raise ValueError(f"Need two frames in {path}")
    return data


def trajectory(video, samples):
    """Track adjacent frames and compare cumulative motion at common relative times."""
    import cv2  # here, so --help works without OpenCV
    height, width = video.shape[1:]
    selected = set(np.linspace(0, len(video) - 1, samples).round().astype(int)[1:])
    landmarks = np.array(
        [[x * width, y * height, 1] for x in (0.2, 0.5, 0.8) for y in (0.2, 0.5, 0.8)]
    ).T
    transform = np.eye(3)
    fields, support = [], []
    for right in range(1, len(video)):
        left = right - 1
        # Exact exposure shifts can send a corner tracker drifting on repeated frames.
        # Test textured, unsaturated pixels so a blank background cannot dominate.
        before = video[left]
        after = video[right]
        edges = np.abs(cv2.Laplacian(before, cv2.CV_16S)) > 8
        selected_pixels = edges & (before > 8) & (before < 247) & (after > 8) & (after < 247)
        if selected_pixels.sum() >= 100:
            change = after[selected_pixels].astype(np.int16) - before[selected_pixels]
            if np.quantile(np.abs(change - np.median(change)), 0.95) < 1.0:
                support.append(None)
                if right in selected:
                    fields.append((transform @ landmarks - landmarks)[:2].T / [width, height])
                continue
        p = cv2.goodFeaturesToTrack(video[left], 250, 0.01, 5)
        if p is None or len(p) < 12:
            return None, support
        q, found, _ = cv2.calcOpticalFlowPyrLK(video[left], video[right], p, None)
        if q is None or found is None:
            return None, support
        back, valid, _ = cv2.calcOpticalFlowPyrLK(video[right], video[left], q, None)
        if back is None or valid is None:
            return None, support
        keep = found.ravel().astype(bool) & valid.ravel().astype(bool)
        keep &= np.linalg.norm(back - p, axis=2).ravel() < 1.0
        if keep.sum() < 12:
            return None, support
        affine, inliers = cv2.estimateAffinePartial2D(
            p[keep], q[keep], method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if affine is None or int(inliers.sum()) < 12 or inliers.mean() < 0.5:
            return None, support
        support.append(int(inliers.sum()))
        transform = np.vstack([affine, [0, 0, 1]]) @ transform
        if right in selected:
            displacement = (transform @ landmarks - landmarks)[:2].T / [width, height]
            fields.append(displacement)
    return np.array(fields), support


def compare(reference, generated):
    # Match relative times even when a faster preview contains fewer frames.
    count = min(9, len(reference), len(generated))
    paths = [trajectory(v, count) for v in (reference, generated)]
    ref, pred = [row[0] for row in paths]
    result = {"reference_inliers": paths[0][1], "prediction_inliers": paths[1][1]}
    if ref is None or pred is None:
        return {**result, "status": "insufficient_coherent_tracks"}
    r = float(np.sqrt(np.square(ref).mean()))
    p = float(np.sqrt(np.square(pred).mean()))
    result.update(reference_motion_rms=r, predicted_motion_rms=p)
    if r < 0.002:
        return {**result, "status": "insufficient_reference_motion"}
    if p < 0.002:
        return {**result, "status": "near_static", "motion_amplitude_ratio": p / r}
    cosine = float(np.sum(ref * pred) / (np.linalg.norm(ref) * np.linalg.norm(pred)))
    return {
        **result,
        "status": "measured",
        "trajectory_cosine": cosine,
        "motion_amplitude_ratio": p / r,
        "relative_trajectory_rmse": float(np.sqrt(np.square(pred - ref).mean()) / r),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", nargs="?", type=Path)
    parser.add_argument(
        "--controls",
        action="store_true",
        help="Also score static, flicker and reversed reference clips",
    )
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--height", type=int, default=240)
    args = parser.parse_args()
    if not args.controls and args.prediction is None:
        parser.error("Provide a prediction or --controls")
    if min(args.width, args.height) < 32:
        parser.error("Use an evaluation size of at least 32 pixels on each side")
    import cv2

    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    ref = frames(args.reference, args.width, args.height)
    results = {"reference": str(args.reference), "evaluation_size": [args.width, args.height]}
    if args.prediction:
        results["prediction"] = str(args.prediction)
        results["result"] = compare(ref, frames(args.prediction, args.width, args.height))
    if args.controls:
        still = np.repeat(ref[:1], len(ref), axis=0)
        flicker = still.copy()
        flicker[1::2] = (flicker[1::2].astype(np.int16) + 24).clip(0, 255)
        results["controls"] = {
            k: compare(ref, v)
            for k, v in [
                ("replay", ref),
                ("frozen", still),
                ("flicker", flicker),
                ("reversed", ref[::-1]),
            ]
        }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
