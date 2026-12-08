"""Every key the session answers is in one table (session.keymap): /keybindings shows it, the
statusline's hints come from it, and the keys it adds work without changing any key there was."""

from __future__ import annotations

import os
import sys

import pytest

from poros.cli import session as sm
from poros.cli.session import keymap as km
from poros.cli.ui import components as c
from poros.cli.ui import keys, tui
from poros.cli.ui.text import plain
from tests.cli.test_session_keys_tabs_and_cards import _drive, session, work  # noqa: F401


@pytest.fixture(autouse=True)
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(c, "mac_glyphs", lambda: False)
    monkeypatch.delenv("POROS_KEYS", raising=False)


@pytest.fixture
def sess(request):
    return request.getfixturevalue("session")  # the session the other key tests drive


@pytest.fixture
def job(request):
    return request.getfixturevalue("work")


def _rows(lines):
    return [plain(x) for x in lines]


def _size(monkeypatch, rows):
    size = os.terminal_size((120, rows))
    monkeypatch.setattr(km.shutil, "get_terminal_size", lambda *_, **__: size)


# -- the table ------------------------------------------------------------------------------------


def test_every_hint_is_a_key_of_the_table_with_a_word():
    table = {k for _, keys in km.GROUPS for k in keys}
    for ctx in (km.AT_REST, km.WITH_TABS, km.FINISHED, km.WHILE_RUNNING,
                (km.CLEAR, km.HERE, km.NEW_RUN)):
        assert set(ctx) <= table and all(k.hint for k in ctx)
    assert [g for g, _ in km.GROUPS] == ["Session", "Tabs", "Running a command", "Lists & sheets"]


def test_keys_are_said_the_way_every_hint_says_them(monkeypatch):
    assert km.say("ctrl-w alt-⏎ pgup") == "ctrl+w alt+⏎ pgup"
    assert km.say("ctrl-letter") == "ctrl+letter"
    monkeypatch.setattr(c, "mac_glyphs", lambda: True)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert km.say("ctrl-w alt-←→ ctrl-c ctrl-letter") == "⌥W ⌥←→ ⌃C ⌥letter"
    assert tui.close_hint() == "⌥W close "  # the tab row's hint comes from the table too


# -- /keybindings ---------------------------------------------------------------------------------


def test_the_card_lists_every_key_by_group_in_two_columns_where_they_fit(monkeypatch):
    _size(monkeypatch, 34)
    rows = _rows(km.Card().render(120))
    text = "\n".join(rows)
    assert rows[0].startswith("▛▜ Keys") and rows[-1].strip() == "esc close"  # nothing to scroll
    assert all(len(r) <= c.CAP for r in rows)
    for title, group in km.GROUPS:
        assert title in text
        for k in group:
            assert km.say(k.keys) in text and k.does in text
    head = next(r for r in rows if "Session" in r)
    assert "Tabs" in head  # side by side


def test_a_short_narrow_terminal_scrolls_the_card_and_esc_closes_it(monkeypatch):
    _size(monkeypatch, 24)
    card = km.Card()
    first = _rows(card.render(70))
    assert len(first) <= 24 - 3 and all(len(r) <= 70 for r in first)
    assert first[-1].strip() == "↑↓ scroll   esc close" and "1–16 of" in first[0]
    assert "Tabs" not in "\n".join(first[2:-2]).split("Session")[0]  # one column, Session first
    card.key("end")
    last = _rows(card.render(70))
    assert "Card actions, shown at the bottom" in "\n".join(last)  # the last group's last row
    card.key("home")
    assert _rows(card.render(70)) == first
    for kind, ch in (("esc", ""), ("ctrl-c", ""), ("enter", ""), ("char", "q"), ("char", "?")):
        assert km.Card().key(kind, ch) == "cancel"
    assert km.Card().takes_slash()  # a / typed over it starts a command


def test_off_the_tabbed_screen_the_card_says_no_tab_keys(monkeypatch):
    _size(monkeypatch, 60)
    text = "\n".join(_rows(km.Card(tabs=False).render(100)))
    assert "Session" in text and "Lists & sheets" in text
    assert "Tabs" not in text and "Running a command" not in text
    assert "Run a command (closes the card)" not in text  # off the tabs a card reads its own keys


def test_keybindings_and_keys_are_commands_listed_once_and_open_over_the_tab(sess,
                                                                             monkeypatch):
    from poros.cli.session import parts

    assert "keybindings" in dict(parts.MENU) and "keys" not in dict(parts.MENU)
    assert {"keybindings", "keys"} <= parts._known() and {"keybindings", "keys"} <= parts.OVER
    rows = [r for r in sm._command_rows() if r[0] in dict(parts.MENU)]
    assert ("keybindings", "", "Every key, and where it works", "shell") in rows  # /help
    shown = []
    monkeypatch.setattr(km, "show", lambda: shown.append(1))
    sess.screen = None
    assert sess.dispatch("/keybindings") and sess.dispatch("/keys") and shown == [1, 1]


def test_question_mark_on_an_empty_prompt_opens_the_card_and_types_anywhere_else(sess,
                                                                                 monkeypatch):
    assert _drive(monkeypatch, sess, [("char", "?")]) == "/keybindings"
    out = _drive(monkeypatch, sess, [("char", "/"), ("char", "h"), ("char", " "),
                                        ("char", "?"), "esc", "esc", "ctrl-d"])
    assert out is None and sess.s.buf == ""
    seen = []
    _drive(monkeypatch, sess, [("char", "/"), ("char", "?"), "ctrl-u", "ctrl-d"],
           look=lambda i: seen.append(sess.s.buf))
    assert seen[2] == "/?"  # typed into a command, never the card


# -- the hints ------------------------------------------------------------------------------------


def _hint(sess, w=120):
    rows, _ = sess._tab_footer(w)
    return plain(rows[-1]).rstrip()


def test_the_hints_follow_what_is_on_screen(sess, job):
    sess.s.closed_for = ""
    scr = sess.screen
    assert _hint(sess).endswith("? keys   ↑↓ history   ctrl+d quit")
    th, _ = job
    running = scr.open(tui.Tab("train"))
    running.thread = th
    assert _hint(sess).endswith("ctrl+c twice to stop   pgup pgdn scroll   1-9 switch tabs")
    scr.switch(0)
    assert _hint(sess).endswith("? keys   1-9 switch tabs   ctrl+d quit")
    scr.open(tui.Tab("machine", lines=[[("done", None)]]))
    sess.s.buf, sess.s.caret, sess.s.closed_for = "/runs x", 7, "/runs x"
    assert _hint(sess).endswith("⏎ here   alt+⏎ new tab   ctrl+u clear")
    scr.switch(0)
    assert _hint(sess).endswith("alt+⏎ new tab   ctrl+u clear")


def test_off_the_tabbed_screen_the_hints_say_no_tab_keys(sess):
    sess.screen = None
    sess.s.closed_for = ""
    row = plain(sess.footer(100)[0][3]).rstrip()
    assert row.endswith("? keys   ↑↓ history   ctrl+d quit")


def test_a_narrow_terminal_drops_hints_from_the_right_then_all_of_them(sess):
    sess.s.closed_for = ""
    gpu = "NVIDIA GeForce RTX 4090 24.0 GiB"
    sess._status_cache = (1e18, [gpu, "train.yaml", "~/bot"])
    wide = _hint(sess, 120)
    assert wide.startswith(f"{gpu} · train.yaml · ~/bot ") and wide.endswith(
        "? keys   ↑↓ history   ctrl+d quit")
    assert _hint(sess, 70).endswith(f"{gpu}     ? keys   ↑↓ history   ctrl+d quit")
    assert _hint(sess, 64) == f"{gpu}" + " " * 13 + "? keys   ↑↓ history"  # the GPU stays
    for w in range(60, 121):
        assert len(_hint(sess, w)) <= w
    assert _hint(sess, 59) == f"{gpu} · train.yaml · ~/bot"  # no keys at all
    assert "?" not in _hint(sess, 40)


def test_a_note_on_a_running_tab_says_itself_over_the_hints(sess, monkeypatch, job):
    th, seen = job
    tab = sess.screen.open(tui.Tab("train"))
    tab.thread = th
    sess._quiet = True  # the list under the prompt waits closed
    said = []
    _drive(monkeypatch, sess, ["ctrl-w", "ctrl-d", "ctrl-d"],
           look=lambda i: said.append(_hint(sess)) if i == 1 else None)
    assert said[0].endswith("still running · ctrl+w again stops it and closes the tab")


# -- the keys it adds -----------------------------------------------------------------------------


def _decoded(seq: bytes):
    r, w = os.pipe()
    os.write(w, seq)
    try:
        return keys.read_key(r)
    finally:
        os.close(r)
        os.close(w)


def test_every_key_the_decoder_knew_still_decodes_the_same_and_ctrl_page_keys_are_new():
    known = {b"\x1b[A": "up", b"\x1b[B": "down", b"\x1b[C": "right", b"\x1b[D": "left",
             b"\x1b[H": "home", b"\x1b[F": "end", b"\x1b[1~": "home", b"\x1b[4~": "end",
             b"\x1b[3~": "delete", b"\x1b[5~": "page-up", b"\x1b[6~": "page-down",
             b"\x1b[1;5C": "ctrl-right", b"\x1b[1;5D": "ctrl-left", b"\x1b[1;3C": "ctrl-right",
             b"\x1b[1;3D": "ctrl-left", b"\x1b[1;2C": "ctrl-right", b"\x1b[1;2D": "ctrl-left",
             b"\x1b[13;2u": "shift-enter", b"\x1b\r": "shift-enter", b"\r": "enter",
             b"\t": "tab", b"\x7f": "backspace", b"\x04": "ctrl-d", b"\x15": "ctrl-u",
             b"\x17": "ctrl-w", b"\x0e": "ctrl-n", b"\x0c": "ctrl-l", b"\x01": "ctrl-a",
             b"\x05": "ctrl-e", b"\x0b": "ctrl-k",
             b"\x1b[5;5~": "ctrl-page-up", b"\x1b[6;5~": "ctrl-page-down"}
    for seq, kind in known.items():
        assert _decoded(seq) == (kind, ""), seq
    assert _decoded(b"\x1b3") == ("alt", "3") and _decoded(b"?") == ("char", "?")


def test_ctrl_page_keys_step_through_the_tabs_as_the_arrows_do(sess):
    scr = sess.screen
    scr.open(tui.Tab("runs"))
    scr.open(tui.Tab("data"))
    scr.switch(0)
    for kind, want in (("ctrl-page-down", 1), ("ctrl-right", 2), ("ctrl-page-down", 0),
                       ("ctrl-page-up", 2), ("ctrl-left", 1)):
        assert sess._tab_key(kind, "") and scr.active == want


def test_home_and_end_on_an_empty_prompt_take_the_tab_to_its_top_and_back(sess):
    scr = sess.screen
    tab = scr.open(tui.Tab("runs", lines=[[(str(i), None)] for i in range(200)]))
    tui.canvas(tab, 80, 20)
    assert sess._tab_key("home", "")
    tui.canvas(tab, 80, 20)
    assert tab.scroll == 180  # the first row at the top
    assert sess._tab_key("end", "") and tab.scroll == 0
    sess._tab_key("page-up", "")
    assert tab.scroll == 10  # pgup as it was
    sess.s.buf, sess.s.caret = "/runs", 2
    assert not sess._tab_key("end", "")  # typing: end moves the caret, as it did
    sess.s.buf = ""
    tab.listening = 1
    assert not sess._tab_key("home", "")  # a card reading keys keeps them
