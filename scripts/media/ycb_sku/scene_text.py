"""Independent scene-text metric. pip install rapidocr-onnxruntime==1.4.4
Input JSONL: {"id": "...", "file":"image.png", "ocr_targets":["CHEEZ-IT"]}.
Paths resolve from the JSONL. Prints all recognized tokens/confidences by rotation.
"""

import argparse
import json
import re
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR


def normalized(s):
    return re.sub("[^A-Z0-9]", "", s.upper())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--predictions", type=Path, help="JSONL of generated predictions.")
    inputs.add_argument(
        "--controls", type=Path, help="Fixture root for reviewed real-photo controls."
    )
    args = parser.parse_args()
    engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    cv2.setNumThreads(1)
    if args.controls:
        examples = [
            json.loads(line)
            for line in (args.controls / "ocr-reviewed.jsonl").read_text().splitlines()
        ]
        records = [
            {"id": row["id"], "file": "images/" + row["id"] + ".jpg", "ocr_targets": row["targets"]}
            for row in examples
        ]
        root = args.controls
    else:
        records = [
            json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()
        ]
        root = args.predictions.parent
    for record in records:
        file = root / record["file"]
        source = cv2.imread(str(file))
        if source is None:
            raise ValueError(f"Cannot decode {file}")
        scale = 576 / max(source.shape[:2])
        source = cv2.resize(source, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        views = []
        for angle in [0, 90, 180, 270]:
            result, _ = engine(source)
            words = [[x[1], float(x[2])] for x in (result or [])]
            views.append({"degrees_clockwise": angle, "words": words})
            source = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)
        targets = {
            t: any(normalized(t) in normalized(" ".join(x[0] for x in v["words"])) for v in views)
            for t in record["ocr_targets"]
        }
        print(
            json.dumps(
                {
                    "id": record["id"],
                    "file": record["file"],
                    "ocr_exact_normalized": targets,
                    "rotation_results": views,
                }
            )
        )


if __name__ == "__main__":
    main()
