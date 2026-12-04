"""Look and feel of the explainer video: colors, type, layout, captions, number formats.

Run the unit tests:  uv run --group video python video/style.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).parent))

import math  # noqa: E402

from manim import DOWN, SEMIBOLD, UP, Mobject, Text, VGroup, config  # noqa: E402

from chapters import CHAPTERS, STOPS, VIDEO, get  # noqa: E402,F401

config.media_dir = str(VIDEO / "media")  # keep Text caches out of the repo root (git-ignored)

# colors (spec section 7)
BG = "#191919"
INK = "#efefef"
INK2 = "#9c9c9c"
GRID = "#303030"
AXIS = "#474747"
MARKET = INK
MODEL = "#d28e05"
QUOTES = TUNED = "#338ced"
ORIGINAL = "#e76624"
BASELINE = "#9c9c9c"
TREND = "#9887ef"
GAIN = "#0aac23"
LOSS = "#dc3c3d"

# type
FONT = "Segoe UI"
TITLE_SIZE = 64
CAPTION_SIZE = 32
LABEL_SIZE = 24
HEADER_SIZE = 22
NOTE_SIZE = 20

# layout (frame is 14.222 x 8 units, centered at the origin)
MARGIN = 0.5
HEADER_Y = 3.5
HAIRLINE_Y = -2.33
CAPTION_Y = -2.96
CAPTION_MAX_W = 12.2
STAGE_TOP = 3.05
STAGE_BOTTOM = -2.18
STAGE_HALF_W = 6.6

_HALF_W, _HALF_H = 7.111, 4.0


def hold_seconds(text: str) -> float:
    """Minimum time a caption stays up after its animations finish."""
    return max(2.5, 0.35 * len(text.split()))


def label(s: str, size: float = LABEL_SIZE, color: str = INK, bold: bool = False) -> Text:
    if bold:
        return Text(s, font=FONT, font_size=size, color=color, weight=SEMIBOLD)
    return Text(s, font=FONT, font_size=size, color=color)


def caption(s: str) -> VGroup:
    """Greedy word wrap at CAPTION_SIZE to CAPTION_MAX_W; at most 2 lines, centered at CAPTION_Y."""
    lines: list[str] = []
    current = ""
    for word in s.split():
        if label(word, CAPTION_SIZE).width > CAPTION_MAX_W:
            raise ValueError(f"word wider than the caption limit: {word!r}")
        trial = f"{current} {word}" if current else word
        if not current or label(trial, CAPTION_SIZE).width <= CAPTION_MAX_W:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > 2:
        raise ValueError(f"caption needs {len(lines)} lines (max 2): {s!r}")
    block = VGroup(*(label(line, CAPTION_SIZE) for line in lines))
    block.arrange(DOWN, buff=0.12)  # arrange() centers each line horizontally
    block.move_to([0, CAPTION_Y, 0])
    return block


def header(n: int) -> VGroup:
    """Top bar: '<n> · <title>' on the left, the five stops on the right (current one bold)."""
    ch = get(n)
    left = label(f"{ch.number} · {ch.title}", HEADER_SIZE, INK2)
    stops = VGroup(*(
        label(stop, HEADER_SIZE, INK if stop == ch.stop else INK2, bold=stop == ch.stop)
        for stop in STOPS
    ))
    stops.arrange(buff=0.4)
    # arrange() centers the words, and "Testing" alone has a descender (g), so it would ride
    # high. Put every stop on one baseline instead: each word's first glyph is a capital that
    # sits on it (G, M, T, R, N), so match their bottoms to the first stop's.
    base = stops[0][0].get_bottom()[1]
    for stop in stops[1:]:
        stop.shift(UP * (base - stop[0].get_bottom()[1]))
    # HEADER_Y is the top edge of the bar: centering text on it would poke past the safe area.
    left.move_to([-STAGE_HALF_W, HEADER_Y, 0], aligned_edge=[-1, 1, 0])
    stops.move_to([STAGE_HALF_W, HEADER_Y, 0], aligned_edge=[1, 1, 0])
    return VGroup(left, stops)


def _round_half_up(x: float, decimals: int) -> float:
    f = 10 ** decimals
    return math.floor(abs(x) * f + 0.5 + 1e-9) / f


def money(x: float, sign: bool = True) -> str:
    """'+$46.44', '−$2.22' (true minus), or '$0.40' when sign=False."""
    v = _round_half_up(x, 2)
    body = f"${v:.2f}"
    if not sign:
        return body
    if v == 0:
        return body
    return ("+" if x > 0 else "−") + body


def _signed(x: float, decimals: int, unit: str) -> str:
    """Shared by cents/pct: half-up rounding, U+2212 for negatives, no negative zero."""
    v = _round_half_up(x, decimals)
    return ("−" if x < 0 and v != 0 else "") + f"{v:.{decimals}f}" + unit


def cents(x: float, decimals: int = 0) -> str:
    return _signed(x, decimals, "¢")


def pct(x: float, decimals: int = 0) -> str:
    """A fraction in, a percent out: pct(0.695) == '70%'."""
    return _signed(x * 100, decimals, "%")


def in_safe_area(m: Mobject, margin: float = MARGIN) -> bool:
    """True when the bounding box lies within the frame minus `margin` on every side."""
    lim_x, lim_y = _HALF_W - margin, _HALF_H - margin
    return (m.get_left()[0] >= -lim_x and m.get_right()[0] <= lim_x
            and m.get_bottom()[1] >= -lim_y and m.get_top()[1] <= lim_y)




def test_hold_seconds():
    assert hold_seconds("a b c") == 2.5
    assert hold_seconds(" ".join(["w"] * 20)) == 7.0

def test_caption_lines():
    one = caption("A market maker posts both a bid and an ask.")   # ~0.2 units/char at size 32
    assert len(one) == 1 and abs(one.get_center()[0]) < 0.05
    two = caption("The danger: a basket moves the fair price to 70¢ before we update, "
                  "and fast traders buy from our old 64¢ ask.")
    assert len(two) == 2 and all(line.width <= CAPTION_MAX_W for line in two)

def test_caption_rejects_three_lines():
    try:
        caption(" ".join(["contract"] * 45))
    except ValueError:
        return
    raise AssertionError("3-line caption accepted")

def test_money():
    assert money(46.444) == "+$46.44" and money(-2.2183) == "−$2.22"
    assert money(0.4, sign=False) == "$0.40" and cents(62) == "62¢" and pct(0.695) == "70%"

def test_money_signs():
    assert cents(-5) == "−5¢" and cents(-0.4) == "0¢"
    assert pct(-0.12) == "−12%" and pct(-0.0004) == "0%"
    assert cents(4.25, 1) == "4.3¢" and money(0.125) == "+$0.13"

def test_caption_safe_area():
    cap = caption("Indiana's (IND) bid at 64¢ (about $0.64) gets filled quickly, "
                  "so the quoting rule pulls back and quietly reprices.")
    assert len(cap) == 2, len(cap)
    assert in_safe_area(cap) and cap.get_top()[1] < HAIRLINE_Y - 0.05
    assert in_safe_area(caption("A market maker posts both a bid and an ask."))

def test_header():
    for ch in CHAPTERS:
        assert in_safe_area(header(ch.number))
        stops = header(ch.number)[1]
        # label() gives one glyph per letter, first letter first, so [0] is each stop's capital
        assert [len(s) for s in stops] == [len(s) for s in STOPS]
        assert all(abs(s[0].get_left()[0] - s.get_left()[0]) < 1e-9 for s in stops)
        # one baseline: "Testing" (the only descender) no longer rides high
        bottoms = [s[0].get_bottom()[1] for s in stops]
        assert max(bottoms) - min(bottoms) < 1e-3, (ch.number, bottoms)
        assert abs(header(ch.number).get_top()[1] - HEADER_Y) < 1e-9  # the bar's top edge

def test_chapters():
    assert [c.number for c in CHAPTERS] == list(range(12))
    assert 840 <= sum(c.target for c in CHAPTERS) <= 1020
    assert {c.stop for c in CHAPTERS} == set(STOPS)


TESTS = [test_hold_seconds, test_caption_lines, test_caption_rejects_three_lines,
         test_money, test_money_signs, test_caption_safe_area, test_header, test_chapters]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (style): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
