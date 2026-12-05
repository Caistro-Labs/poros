"""Run a real `poros` command in a pseudo-terminal and keep the screen it drew.

The README's terminal images are the program's own output: this script starts the command in a
pseudo-terminal of a fixed size, answers the questions a terminal answers (its foreground and
background colors, OSC 10 and 11, and its device attributes), types the keys it is given, and
writes what the screen shows at the end as JSON: one cell per character, with the exact colors
and weight the program asked for. Nothing the program printed is changed; render.py draws it.

    python scripts/readme_shots/capture.py --cols 100 --rows 30 --ground 252,252,252 \
        --ink 22,22,22 --out home-light.json -- poros

    # keys: after the first screen settles, type "/models" and Enter, then wait 3 s
    python scripts/readme_shots/capture.py ... --keys '2:/models' '0.3:\r' '3:' -- poros

``--keys`` takes ``SECONDS:TEXT`` pairs: wait, then type TEXT (Python escapes allowed). The
command is a `poros` argv; it runs as ``python -c 'poros.cli.main.cli()'`` with the interpreter
given by ``--python`` (default: this one) and the checkout on PYTHONPATH.

Needs pyte.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import sys
import termios
import time
from pathlib import Path

import pyte

REPO = Path(__file__).resolve().parents[2]


def _answer(chunk: bytes, ink: tuple, ground: tuple) -> bytes:
    """The replies a terminal sends to the questions in ``chunk``."""
    out = b""
    hexc = lambda c: "/".join(f"{v:02x}{v:02x}" for v in c)  # noqa: E731
    for m in re.finditer(rb"\x1b\](1[01]);\?(?:\x07|\x1b\\)", chunk):
        c = ink if m.group(1) == b"10" else ground
        out += f"\x1b]{m.group(1).decode()};rgb:{hexc(c)}\x1b\\".encode()
    if re.search(rb"\x1b\[0?c", chunk):  # DA1: a VT220 with no sixel
        out += b"\x1b[?62;22c"
    return out


def capture(argv: list[str], cols: int, rows: int, ink: tuple, ground: tuple,
            keys: list[tuple[float, str]], settle: float, timeout: float, python: str,
            env_extra: dict) -> tuple[pyte.Screen, bytes]:
    screen = pyte.Screen(cols, rows)
    stream = pyte.ByteStream(screen)
    env = {k: v for k, v in os.environ.items()
           if k not in ("COLORFGBG", "NO_COLOR", "POROS_AGENT", "CLAUDECODE", "POROS_OUTPUT")}
    env.update({"TERM": "xterm-256color", "COLORTERM": "truecolor", "COLUMNS": str(cols),
                "LINES": str(rows), "PYTHONPATH": str(REPO), "POROS_NO_ANIM": "1"})
    env.update(env_extra)
    code = ("import sys; from poros.cli.main import cli; sys.argv[0] = 'poros'; "
            "sys.exit(cli())")
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(python, [python, "-c", code, *argv], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, cols * 10, rows * 20))
    raw = b""
    start = time.monotonic()
    last = start
    pending = list(keys)
    due = None
    done = False
    while time.monotonic() - start < timeout:
        now = time.monotonic()
        if pending and due is None and now - last >= 0.05:
            due = now + pending[0][0]
        if pending and due is not None and now >= due:
            text = pending.pop(0)[1]
            if text:
                os.write(fd, text.encode())
            due = None
        if not pending and due is None and now - last > settle:
            break
        r, _, _ = select.select([fd], [], [], 0.05)
        if r:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                done = True
                break
            if not chunk:
                done = True
                break
            raw += chunk
            last = time.monotonic()
            reply = _answer(chunk, ink, ground)
            if reply:
                os.write(fd, reply)
            # pyte does not know APC (graphics probes) or OSC queries: drop them before it reads
            clean = re.sub(rb"\x1b_[^\x1b]*\x1b\\", b"", chunk)
            clean = re.sub(rb"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", b"", clean)
            stream.feed(clean)
    if not done:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    return screen, raw


def cells(screen: pyte.Screen) -> list[list[dict]]:
    out = []
    for y in range(screen.lines):
        row = []
        line = screen.buffer[y]
        for x in range(screen.columns):
            ch = line[x]
            row.append({"c": ch.data, "fg": ch.fg, "bg": ch.bg, "b": ch.bold,
                        "i": ch.italics, "u": ch.underscore, "r": ch.reverse})
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, default=100)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--ink", default="22,22,22")
    ap.add_argument("--ground", default="252,252,252")
    ap.add_argument("--keys", nargs="*", default=[])
    ap.add_argument("--settle", type=float, default=2.5)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--env", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("argv", nargs="*")
    a = ap.parse_args()
    ink = tuple(int(v) for v in a.ink.split(","))
    ground = tuple(int(v) for v in a.ground.split(","))
    keys = []
    for k in a.keys:
        sec, _, text = k.partition(":")
        keys.append((float(sec), text.encode().decode("unicode_escape")))
    env_extra = dict(e.split("=", 1) for e in a.env)
    screen, raw = capture(a.argv, a.cols, a.rows, ink, ground, keys, a.settle, a.timeout,
                          a.python, env_extra)
    Path(a.out).write_text(json.dumps({"cols": a.cols, "rows": a.rows, "ink": ink,
                                       "ground": ground, "argv": a.argv,
                                       "cells": cells(screen)}))
    Path(a.out).with_suffix(".raw").write_bytes(raw)
    for row in screen.display:
        print(row.rstrip())


if __name__ == "__main__":
    main()
