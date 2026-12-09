"""Poros on Omarchy (omarchy.org): the current theme's colors for the CLI, and a desktop
notification when a run ends. Both act only where OMARCHY_PATH is set, as every Omarchy shell
and session sets it, and read or run only what Omarchy itself puts there: off Omarchy they read
nothing and do nothing. ``poros omarchy`` (poros.cli.commands.omarchy) adds the bar widget and
the launcher entry. Torch-free, stdlib only."""

from __future__ import annotations

import os
import re
import shutil
import subprocess

# The current theme's colors: Omarchy 4 keeps them under ~/.local/state, Omarchy 3 under ~/.config
THEMES = ("~/.local/state/omarchy/current/theme/colors.toml",
          "~/.config/omarchy/current/theme/colors.toml")
# a CLI color role: the theme's key for it, then the ANSI key an older theme names it by
ROLES = {"accent": ("accent", "color4"), "text": ("foreground", "color7"),
         "dim": ("muted", "color8"), "ok": ("green", "color2"), "warn": ("yellow", "color3"),
         "error": ("red", "color1")}


def colors() -> dict[str, str]:
    """The current Omarchy theme's colors by CLI role, each ``#rrggbb``; empty off Omarchy."""
    for path in THEMES if "OMARCHY_PATH" in os.environ else ():
        try:
            with open(os.path.expanduser(path), "rb") as f:
                import tomllib

                theme = tomllib.load(f)
        except (OSError, ValueError):  # no such file, or not TOML
            continue
        hexes = {k: v for k, v in theme.items()
                 if isinstance(v, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", v)}
        found = {role: next((hexes[k] for k in keys if k in hexes), None)
                 for role, keys in ROLES.items()}
        return {role: c for role, c in found.items() if c}
    return {}


def ended(run: str, state: str) -> None:
    """Say on the desktop that a run ended, through Omarchy's own notification command."""
    send = "OMARCHY_PATH" in os.environ and shutil.which("omarchy-notification-send")
    if not send:
        return
    from poros.runs import ENDED

    try:
        subprocess.run([send, "Poros", f"{run} {ENDED[state]}"], timeout=5,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):  # a notification is never worth a failed run
        pass
