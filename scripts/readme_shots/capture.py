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
    size = struct.pack("HHHH", rows, cols, cols * CELL[0], rows * CELL[1])
    fcntl.ioctl(fd, termios.TIOCSWINSZ, size)
    raw = b""
    start = time.monotonic()
    last = start
    pending = list(keys)
    due = None
    done = False
    carry = b""
    images: dict = {}  # kitty image id: where it stands and the PNG it carries
    sending: dict = {}  # a PNG still arriving in chunks (m=1)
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
            # pyte does not know APC (kitty images) or OSC queries: each image is kept where the
            # cursor stood when it was placed, and both are dropped before pyte reads
            carry += chunk
            cut = carry.rfind(b"\x1b_")
            if cut >= 0 and carry.find(b"\x1b\\", cut) < 0:
                carry, rest = carry[cut:], carry[:cut]
            else:
                carry, rest = b"", carry
            pos = 0
            for m in re.finditer(rb"\x1b_G([^\x1b]*)\x1b\\", rest):
                stream.feed(_text(rest[pos:m.start()]))
                _image(m.group(1), screen, images, sending)
                pos = m.end()
            stream.feed(_text(rest[pos:]))
    if not done:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        os.waitpid(pid, 0)
    except ChildProcessError:
        pass
    screen.images = list(images.values())
    return screen, raw


def _text(data: bytes) -> bytes:
    data = re.sub(rb"\x1b_[^\x1b]*\x1b\\", b"", data)
    return re.sub(rb"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", b"", data)


def _image(body: bytes, screen: pyte.Screen, images: dict, sending: dict) -> None:
    """A kitty graphics command, as Poros sends its images: ``a=T`` places a PNG (in chunks while
    ``m=1``) at the cursor over ``c`` by ``r`` cells; ``a=d`` takes one (``d=I``) or every
    (``d=A``) away."""
    keys, _, payload = body.partition(b";")
    kv = dict(p.split(b"=", 1) for p in keys.split(b",") if b"=" in p)
    if kv.get(b"a") == b"d":
        if kv.get(b"d") in (b"A", b"a"):
            images.clear()
        else:
            images.pop(kv.get(b"i"), None)
        return
    if kv.get(b"a") == b"T":
        sending.clear()
        sending.update(id=kv.get(b"i"), row=screen.cursor.y, col=screen.cursor.x, png=b"",
                       kv=kv)
    if not sending:
        return
    sending["png"] += payload
    if kv.get(b"m", b"0") == b"0":
        images[sending["id"]] = _placed(sending)
        sending.clear()


CELL = (10, 22)  # the cell's pixels this pty reports (TIOCSWINSZ above)


def _placed(sent: dict) -> dict:
    """Where an image stands, in cells: its ``c`` and ``r``, else its PNG's own pixels (a width
    alone keeps the PNG's shape), moved by the ``X``/``Y`` pixel offsets inside its cell."""
    import base64

    kv = sent["kv"]
    png = sent["png"].decode()
    w, h = struct.unpack(">II", base64.b64decode(png[:44])[16:24])
    cols = float(kv[b"c"]) if b"c" in kv else w / CELL[0]
    rows = (float(kv[b"r"]) if b"r" in kv
            else cols * CELL[0] * h / w / CELL[1] if b"c" in kv else h / CELL[1])
    return {"row": sent["row"] + int(kv.get(b"Y", b"0")) / CELL[1],
            "col": sent["col"] + int(kv.get(b"X", b"0")) / CELL[0],
            "cols": cols, "rows": rows, "z": int(kv.get(b"z", b"0")), "png": png}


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
                                       "cells": cells(screen), "images": screen.images}))
    Path(a.out).with_suffix(".raw").write_bytes(raw)
    for row in screen.display:
        print(row.rstrip())


if __name__ == "__main__":
    main()
