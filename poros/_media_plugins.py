"""Installed package entry points for adding model-specific stages to Poros media."""

from __future__ import annotations

import re
import sys
from functools import lru_cache
from importlib.metadata import entry_points

ENTRY_POINT_GROUPS = {"audio": "poros.media.audio", "visual": "poros.media.visual"}
_NAME = re.compile(r"([a-z0-9]+(?:-[a-z0-9]+)*)\.([a-z0-9]+(?:-[a-z0-9]+)*)")


@lru_cache(maxsize=1)
def installed():
    """Discover names from package metadata. Loading a plugin is reserved for its own child."""
    entries = entry_points()
    found = {}
    for kind, group in ENTRY_POINT_GROUPS.items():
        for ep in entries.select(group=group):
            match = _NAME.fullmatch(ep.name)
            if match:
                model, stage = match.groups()
                found.setdefault((kind, model), {}).setdefault(stage, []).append(ep)
    return found


def main():
    kind, model, stage, *args = sys.argv[1:]
    candidates = installed().get((kind, model), {}).get(stage, [])
    if len(candidates) != 1:
        print(
            f"Expected one installed provider for {kind}/{model}/{stage}, found {len(candidates)}",
            file=sys.stderr,
        )
        return 2
    # No shell or dynamic import from a manifest. Only the selected installed entry point runs.
    try:
        run = candidates[0].load()
    except ImportError as exc:
        print(f"Cannot load {kind}/{model}/{stage}: {exc}", file=sys.stderr)
        return 5
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
