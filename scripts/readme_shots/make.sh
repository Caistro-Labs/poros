#!/usr/bin/env bash
# Rebuild the README's images: two bar charts and two screens of the real `poros` CLI, each in a
# light and a dark version, written to docs/assets/ as WebP.
#
#   POROS_PYTHON=<python with poros's dependencies> SHOTS_PYTHON=<python with pyte and Pillow> \
#   FONTS=<folder with the Geist fonts and caistro-lockup.svg> \
#   NODE_PATH=<node_modules with playwright> PW_CHROME=<chromium, optional> \
#   bash scripts/readme_shots/make.sh
#
# The screens:
#   readme-cli-home   `poros` alone: the session's start screen, in an 80 x 24 terminal.
#   readme-cli-run    `poros runs <id>`: the screen Poros draws for a finished run, from the run
#                     folder of the big-72b recipe's certified run on the RTX 4090
#                     (RUN_DIR, default docs/validation/recipes/rtx4090/big-72b/main). A run folder
#                     under ~/.poros/runs holds a status.json that the certified copy left out; the
#                     one written here says only what the run's own files say: its id, that it
#                     succeeded (it wrote its receipt), when its first event and its receipt were
#                     written.
# Each runs under a throwaway HOME, so the paths it shows are ~/finetune and ~/.poros/runs.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
: "${POROS_PYTHON:?}" "${SHOTS_PYTHON:?}" "${FONTS:?}"
RUN_DIR=${RUN_DIR:-$REPO/docs/validation/recipes/rtx4090/big-72b/main}
WORK=$(mktemp -d "${TMPDIR:-/tmp}/readme-shots.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
OUT=$REPO/docs/assets

# a throwaway home with the certified run in it
RUN_ID=$("$SHOTS_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"].rsplit("/",1)[1])' "$RUN_DIR/receipt.json")
mkdir -p "$WORK/home/finetune" "$WORK/home/.poros/runs/$RUN_ID"
cp "$RUN_DIR"/{action.json,config.resolved.json,events.jsonl,receipt.json} "$WORK/home/.poros/runs/$RUN_ID/"
"$SHOTS_PYTHON" - "$WORK/home/.poros/runs/$RUN_ID" "$RUN_ID" <<'EOF'
import datetime as dt, json, sys
folder, run_id = sys.argv[1:]
first = json.loads(open(f"{folder}/events.jsonl").readline())
began = dt.datetime.fromtimestamp(first["timestamp"], dt.timezone.utc).isoformat(timespec="seconds")
receipt = json.load(open(f"{folder}/receipt.json"))
json.dump({"schema": "poros.run.status.v1", "id": run_id, "state": "succeeded", "output_dir": folder,
           "created_at": began, "started_at": began, "finished_at": receipt["finished_at"]},
          open(f"{folder}/status.json", "w"), indent=2)
EOF

capture() {  # name theme cols rows argv...
  local name=$1 theme=$2 cols=$3 rows=$4; shift 4
  local ink=22,22,22 ground=252,252,252
  [ "$theme" = dark ] && ink=236,236,234 ground=22,22,22
  (cd "$WORK/home/finetune" && "$SHOTS_PYTHON" "$HERE/capture.py" --python "$POROS_PYTHON" \
    --cols "$cols" --rows "$rows" --ink "$ink" --ground "$ground" --settle 4 --timeout 60 \
    --env HOME="$WORK/home" POROS_IMAGES=1 --out "$WORK/$name-$theme.json" -- "$@" >/dev/null)
}

for theme in light dark; do
  capture home "$theme" 80 24
  # rows 5-16, columns 1-76: the start box, as the session draws it
  node "$HERE/screens.mjs" "$WORK/home-$theme.json" "$WORK/readme-cli-home-$theme.png" --fonts "$FONTS" --rows 5:17 --cols 1:77
  capture run "$theme" 80 30 runs "$RUN_ID"
  # rows 0-18: the run's title, loss chart and measures (the settings it ran at and its folder follow)
  node "$HERE/screens.mjs" "$WORK/run-$theme.json" "$WORK/readme-cli-run-$theme.png" --fonts "$FONTS" --rows 0:19
done
node "$HERE/charts.mjs" "$WORK" --fonts "$FONTS"

"$SHOTS_PYTHON" - "$WORK" "$OUT" <<'EOF'
import pathlib, sys
from PIL import Image
work, out = map(pathlib.Path, sys.argv[1:])
for png in sorted(work.glob("readme-*.png")):
    dest = out / (png.stem + ".webp")
    Image.open(png).save(dest, "WEBP", quality=90, method=6)
    print(f"{dest.name}  {dest.stat().st_size // 1024} KB")
EOF
