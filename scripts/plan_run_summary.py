"""Write a training run's summary.json: its step time as the certifications measure it.

A plan source (docs/validation/plan_sources.yaml) reads every figure from a committed log by a
pointer. A run's receipt.json says its mean step time over every update, the first's warm-up
included; the certification runs plan from the median of updates 2..N instead
(scripts/certify/generate.py). This script reads that median from the run's own events.jsonl
(the teardown event's step_time_history) and writes it beside it, so a plain run plans the way
a certified one does.

    python scripts/plan_run_summary.py RUN_FOLDER [RUN_FOLDER ...]
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def summary(folder: Path) -> dict:
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()
              if line.strip()]
    (teardown,) = [e for e in events if e.get("event_type") == "teardown"]
    times = teardown["data"]["step_time_history"]
    if len(times) < 2:
        raise SystemExit(f"{folder}: {len(times)} update(s); the median of updates 2..N needs 2")
    return {"source": "events.jsonl teardown step_time_history",
            "method": "median of updates 2..N",
            "updates": len(times),
            "s_per_step": round(statistics.median(times[1:]), 4)}


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    for name in argv:
        folder = Path(name)
        out = summary(folder)
        (folder / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"{folder}: {out['s_per_step']} s per update ({out['method']}, {out['updates']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
