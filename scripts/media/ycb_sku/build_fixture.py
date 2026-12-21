"""Build fixed YCB-Video scene splits and a small set of real product clips."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import ycb_archive
from download import CLIP_FRAMES, SPLITS, download, start, stills
from PIL import Image

PRODUCT = "003_cracker_box"
CAPTION = "A red Cheez-It Original cracker box in a real tabletop scene."
MOVING = "A moving camera films a red Cheez-It Original cracker box on a tabletop."
OBJECTS = {
    1: "master_chef_can",
    3: "sugar_box",
    4: "tomato_soup_can",
    5: "mustard_bottle",
    6: "tuna_fish_can",
    7: "pudding_box",
    8: "gelatin_box",
    9: "potted_meat_can",
    10: "banana",
    12: "bleach_cleanser",
    13: "bowl",
    14: "mug",
    15: "power_drill",
    16: "wood_block",
    17: "scissors",
    18: "large_marker",
}
SIDE = 256


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw(scene, frame, kind):
    return ycb_archive.CACHE / f"{scene:04d}/{frame:06d}-{kind}.png"


def read_mask(scene, frame, label):
    with Image.open(raw(scene, frame, "label")) as im:
        return Image.fromarray(np.where(np.asarray(im) == label, 255, 0).astype("uint8"))


def square(box, canvas=(640, 480)):
    x1, y1, x2, y2 = box
    side = min(min(canvas), int(np.ceil(max(x2 - x1, y2 - y1) * 1.18)))
    left = max(0, min(canvas[0] - side, (x1 + x2 - side) // 2))
    top = max(0, min(canvas[1] - side, (y1 + y2 - side) // 2))
    return left, top, left + side, top + side


def make_image(scene, frame, label, root, suffix=""):
    mask = read_mask(scene, frame, label)
    box = mask.getbbox()
    if not box or np.count_nonzero(np.asarray(mask)) < 900:
        return None
    view = f"{scene:04d}-{frame:06d}{suffix}"
    crop = square(box)
    pic = "images/" + view + ".jpg"
    seg = "masks/" + view + ".png"
    with Image.open(raw(scene, frame, "color")) as im:
        im.convert("RGB").crop(crop).resize((SIDE, SIDE), Image.Resampling.LANCZOS).save(
            root / pic, quality=93, subsampling=0
        )
    mask.crop(crop).resize((SIDE, SIDE), Image.Resampling.NEAREST).save(root / seg, optimize=True)
    return dict(
        id=view,
        image=pic,
        mask=seg,
        scene=f"{scene:04d}",
        source_frame=frame,
        ycb_label_id=label,
        product=PRODUCT if label == 2 else OBJECTS[label],
        visible_bbox=box,
        crop_xyxy=crop,
        source_rgb_sha256=digest(raw(scene, frame, "color")),
        source_labels_sha256=digest(raw(scene, frame, "label")),
        label_visibility="unreviewed",
    )


def make_video(scene, root):
    first = start(scene)
    indices = list(range(first, first + CLIP_FRAMES))
    boxes = [read_mask(scene, frame, 2).getbbox() for frame in indices[::8]]
    boxes = [x for x in boxes if x is not None]
    if not boxes:
        raise ValueError(f"No target visible in video scene {scene}")
    tube = square(
        (
            min(x[0] for x in boxes),
            min(x[1] for x in boxes),
            max(x[2] for x in boxes),
            max(x[3] for x in boxes),
        )
    )
    clip_id = f"{scene:04d}-{first:06d}-{indices[-1]:06d}"
    video = "clips/" + clip_id + ".mp4"
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "640x480",
        "-framerate",
        "30",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(root / video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    hashes = []
    for frame in indices:
        source = raw(scene, frame, "color")
        hashes.append(digest(source))
        with Image.open(source) as im:
            crop = im.convert("RGB")
            if crop.size != (640, 480):
                raise ValueError("Unexpected camera resolution")
        proc.stdin.write(crop.tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffmpeg failed for scene {scene}")
    return dict(
        id=clip_id,
        video=video,
        scene=f"{scene:04d}",
        source_frames=indices,
        source_rgb_sha256=hashes,
        fps=30,
        native_width=640,
        native_height=480,
        target_tube_xyxy=tube,
        crop_xyxy=[0, 0, 640, 480],
        product=PRODUCT,
        action="camera motion around a stationary product",
    )


def make_negatives(scene, root):
    frame = stills(scene)[4]
    with Image.open(raw(scene, frame, "label")) as im:
        labels = np.asarray(im)
    choices = sorted(((int((labels == n).sum()), n) for n in OBJECTS), reverse=True)
    negatives = []
    for _, label in choices[:3]:
        row = make_image(scene, frame, label, root, f"-negative-{label}")
        if row:
            negatives.append(row)
    return negatives


def build(root):
    for name in ("images", "masks", "clips"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for split, scenes in SPLITS.items():
        images, videos, negatives = [], [], []
        for scene in scenes:
            for frame in stills(scene):
                row = make_image(scene, frame, 2, root)
                if row:
                    images.append(row)
            if split in ("val", "test"):
                negatives.extend(make_negatives(scene, root))
            videos.append(make_video(scene, root))
        write_rows(
            root / f"image-{split}.jsonl",
            [{"image": r["image"], "caption": CAPTION} for r in images],
        )
        write_rows(root / f"image-{split}-metadata.jsonl", images)
        if negatives:
            write_rows(root / f"negative-{split}.jsonl", negatives)
        write_rows(
            root / f"video-{split}.jsonl",
            [{"video": r["video"], "caption": MOVING} for r in videos],
        )
        write_rows(root / f"video-{split}-metadata.jsonl", videos)
    source = Path(__file__).resolve().parent
    assets = source if (source / "ocr-reviewed.jsonl").exists() else source.parent
    for name in (
        "README.md",
        "ocr-reviewed.jsonl",
        "YCB-Video-LICENSE.txt",
        "YCB-Video-README.txt",
    ):
        shutil.copyfile(assets / name, root / name)
    tools_dir = root / "tools"
    tools_dir.mkdir(exist_ok=True)
    for script in source.glob("*.py"):
        shutil.copyfile(script, tools_dir / script.name)


if __name__ == "__main__":
    from verify import pack, verify

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", default=ycb_archive.CACHE, type=Path)
    parser.add_argument(
        "--offline", action="store_true", help="Read only previously downloaded source members."
    )
    parser.add_argument(
        "--archive", type=Path, help="Optionally write a portable ZIP rooted at sku/."
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use an empty output directory.")
    ycb_archive.CACHE = args.cache.resolve()
    if not args.offline:
        download(args.workers)
    build(args.output)
    verify(args.output)
    if args.archive:
        pack(args.output, args.archive)
