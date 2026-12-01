"""poros.core.errors.CONTROL: the characters that can steer a terminal or that a reader cannot
see, removed from what Poros prints. Its ranges are written as escapes the regex engine reads,
so a scanner reads each range as written; the set of characters it matches is pinned here."""
from poros.core.errors import CONTROL

RANGES = [(0x00, 0x1F), (0x7F, 0x9F), (0xAD, 0xAD), (0x600, 0x605), (0x61C, 0x61C),
          (0x6DD, 0x6DD), (0x70F, 0x70F), (0x890, 0x891), (0x8E2, 0x8E2), (0x180E, 0x180E),
          (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0xFEFF, 0xFEFF),
          (0xFFF9, 0xFFFB), (0x110BD, 0x110BD), (0x110CD, 0x110CD), (0x13430, 0x1343F),
          (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0000, 0xE007F)]


def test_the_control_pattern_matches_exactly_its_ranges_over_every_code_point():
    want = {cp for lo, hi in RANGES for cp in range(lo, hi + 1)}
    got = {cp for cp in range(0x110000) if CONTROL.match(chr(cp))}
    assert got == want and len(got) == 267
