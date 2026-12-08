"""Every key the session answers, in one table: the ``/keybindings`` card (also ``/keys``, and ``?``
on an empty prompt) and the statusline's hints are both drawn from it, so neither can say a key
the session does not have. A key is written as the decoder names it (poros.cli.ui.keys) and said
the way every hint says keys (``say``: ctrl+w on Linux, ⌥W on a Mac)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from poros.cli.ui import components as c
from poros.cli.ui.sheet.frame import _fit
from poros.cli.ui.text import Line, S, ln


@dataclass(frozen=True)
class Key:
    keys: str  # the keys, space-separated, as ``say`` takes them
    does: str  # what it does, on the card
    hint: str = ""  # its word on the statusline, where it is one of the few that matter


# -- the session's keys, by where they work -------------------------------------------------------

KEYS = Key("?", "This card, on an empty prompt", "keys")
RUN = Key("⏎", "Run, or list commands when empty", "run")
HISTORY = Key("↑↓", "Command history", "history")
CLEAR = Key("ctrl-u", "Clear the line", "clear")
QUIT = Key("ctrl-d", "Quit; confirms while work runs", "quit")
SESSION = (
    KEYS, RUN,
    Key("/", "Commands, filtered as you type"),
    Key("tab →", "Complete, or accept suggestion"),
    HISTORY,
    Key("esc", "Close list; twice clears the line"),
    CLEAR,
    Key("ctrl-w", "Delete the previous word"),
    Key("ctrl-k", "Delete to the end of the line"),
    Key("home end", "Start or end of the line"),
    Key("ctrl-l", "Redraw the screen"),
    Key("ctrl-c", "Clear the line; twice to quit"),
    QUIT,
)

TO_TAB = Key("1-9", "Go to a tab, on an empty prompt", "switch tabs")
NEW_TAB = Key("ctrl-n", "New empty tab", "new tab")
CLOSE_TAB = Key("ctrl-w", "Close the tab, on an empty prompt", "close")
HERE = Key("⏎", "Run in place of a finished tab", "here")
NEW_RUN = Key("alt-⏎", "Run in a new tab", "new tab")
SCROLL = Key("pgup pgdn", "Scroll the tab", "scroll")
TABS = (
    TO_TAB,
    Key("alt-1-9", "Go to a tab"),
    Key("alt-←→", "Previous or next tab"),
    NEW_TAB, CLOSE_TAB, HERE, NEW_RUN, SCROLL,
    Key("home end", "Tab top or bottom when empty"),
)

STOP = Key("ctrl-c", "Twice: stop this tab's command", "twice to stop")
RUNNING = (
    STOP,
    Key("ctrl-w", "Twice: stop it and close the tab"),
    Key("ctrl-d", "Twice: stop everything and quit"),
)

SLASH_OVER = Key("/", "Run a command (closes the card)")
LISTS = (
    Key("↑↓", "Move"),
    Key("⏎", "Choose, change or run"),
    Key("←→", "Cycle a setting, or a list's tabs"),
    Key("type", "Filter, or find a setting"),
    Key("backspace", "Reset a setting to default"),
    Key("esc", "Back, then close"),
    SLASH_OVER,
    Key("ctrl-letter", "Card actions, shown at the bottom"),
)

GROUPS: Tuple[Tuple[str, Sequence[Key]], ...] = (
    ("Session", SESSION), ("Tabs", TABS), ("Running a command", RUNNING),
    ("Lists & sheets", LISTS),
)

# The hints the statusline gives, by what is on screen (Session._hints picks one).
AT_REST = (KEYS, HISTORY, QUIT)
WITH_TABS = (KEYS, TO_TAB, QUIT)
FINISHED = (KEYS, HERE, NEW_TAB, TO_TAB)
WHILE_RUNNING = (STOP, SCROLL, TO_TAB)
HINTS_MIN = 60  # narrower, the statusline keeps its facts and says no keys


def say(keys: str) -> str:
    """``ctrl-w alt-⏎`` as the hints say them here (components.key_name): ``ctrl+w alt+⏎`` on
    Linux, ``⌥W ⌥⏎`` on a Mac."""
    def one(k: str) -> str:
        if k.startswith("alt-"):
            return ("⌥" if c.mac_glyphs() else "alt+") + k[4:]
        if k == "ctrl-letter":  # a card's own letters: the modifier the hints pair them with
            return c.key_name("ctrl-s")[:-1] + "letter"
        return c.key_name(k) if k.startswith("ctrl-") else k
    return " ".join(one(k) for k in keys.split())


def pairs(keys: Sequence[Key]) -> List[Tuple[str, str]]:
    """``(key, word)`` for the statusline (components.key_segs)."""
    return [(say(k.keys), k.hint) for k in keys]


# -- the card -------------------------------------------------------------------------------------


class Card:
    """``/keybindings``: the table, grouped; two columns where they fit, ↑↓ scroll it when it is
    taller than the terminal, esc (or ⏎, q, ?) closes it."""

    TWO = 88  # columns from which the groups sit side by side

    def __init__(self, tabs: bool = True) -> None:
        # off the tabbed screen (POROS_TABS=0) there are no tabs, and a card reads its own keys
        self.groups = GROUPS if tabs else (
            ("Session", SESSION), ("Lists & sheets", [k for k in LISTS if k is not SLASH_OVER]))
        self.top = 0

    def takes_slash(self) -> bool:
        return True  # a / typed over the card starts a command, as over every card in a tab

    def key(self, kind: str, ch: str = "") -> Optional[str]:
        if kind in ("esc", "ctrl-c", "enter") or ch in ("q", "?"):
            return "cancel"
        step = {"up": -1, "down": 1, "page-up": -10, "page-down": 10, "home": -10**6,
                "end": 10**6}.get(kind, 0)
        self.top = max(0, self.top + step)
        return None

    def body(self, w: int) -> List[Line]:
        kw = max(len(say(k.keys)) for _, keys in self.groups for k in keys) + 2

        def column(groups, cw: int) -> List[Line]:
            out: List[Line] = []
            for title, keys in groups:
                out += [[S(title, "hi")]] + [
                    ln(S(say(k.keys).ljust(kw), "tx"), S(_fit(k.does, cw - kw), "dm"))
                    for k in keys] + [[]]
            return out[:-1]

        room = w - len(c.RAIL)
        if w < self.TWO or len(self.groups) < 4:
            return [c.rail(*r) for r in column(self.groups, room)]
        cw = (room - 3) // 2
        left = column([self.groups[0], self.groups[2]], cw)
        right = column([self.groups[1], self.groups[3]], cw)
        left += [[]] * (len(right) - len(left))
        right += [[]] * (len(left) - len(right))
        return [c.rail(*a, S(" " * (cw + 3 - sum(len(t) for t, _ in a))), *b)
                for a, b in zip(left, right)]

    def render(self, w: int) -> List[Line]:
        w = min(w, c.CAP)
        body = self.body(w)
        # the rows under the session's tab row, less the title and its rail, and the floor: a
        # blank where other cards say their command, the rule and the keys (tui.card_canvas)
        room = max(3, shutil.get_terminal_size((w, 30)).lines - 3 - 5)
        self.top = min(self.top, max(0, len(body) - room))
        more = len(body) > room
        where = f"{self.top + 1}–{min(len(body), self.top + room)} of {len(body)}" if more else ""
        title = c.titled(ln(S("● ", "tx"), S("Keys", "hi"),
                            S(" " * (w - 6 - len(where)) + where, "rl") if where else None))
        keys = ([("↑↓", "scroll")] if more else []) + [("esc", "close")]
        return [title, c.rail(), *body[self.top:self.top + room], [], *c.keyline(keys, w)]


def show() -> None:
    """Open the card until esc: over the open tab on the tabbed screen, else in place."""
    from poros.cli.ui import tui
    from poros.cli.ui.sheet.frame import _loop, fullscreen

    with fullscreen():
        _loop(Card(tabs=tui.current is not None))
