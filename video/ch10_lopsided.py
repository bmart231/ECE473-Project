"""Chapter 10 · Why lopsided games lose (~60 s). Spec section 6, Ch 10 [ALL + A], exploratory.

Chapter 9 ended on a puzzle: on held-out games the tuned rule about breaks even in close games but
loses in lopsided ones. This chapter explains that result. It is not a new test, and an INK2
"Exploratory" tag in the stage's top-left corner says so the whole time. Close games stay on the
left and lopsided games on the right in every picture.

1. The split [ALL]: profit = spread earned + position result − fees. A stacked bar per contract
   for close games: the spread we earn (TUNED blue, up) and the position result, where the market
   price went after we traded (MARKET ink, down; chapters 6 and 7 call what we hold our
   "position"). The formula's swatches key the two colors.
2. The lopsided bar beside it: a thinner spread and a bigger loss on the position.
3. [A] Two made-up, seeded price paths side by side: a close game's mean-reverting zig-zag and a
   lopsided game's steady slide. Both fall for 2 minutes (a TREND violet band), we buy (a QUOTES
   marker), and an arrow shows where each path goes next: back up, or further down.
4. [ALL] Profit per game: all fills, the tuned rule's held-out profit (TUNED blue, as chapter 9
   drew the same numbers; data.by_game_type), next to fills against the 2-minute trend (TREND
   violet, data.fill_split), each with a signed money label.
5. The next idea: tell the two kinds of game apart from the score and the clock. Untested.

Numbers come from video/data.py (fill_split, by_game_type) through style.cents / style.money.
fill_split has no fee column, so the fees stay a word in the formula, not a bar, with "not shown"
under it where a color key would be. The made-up paths are seeded and stand for no model or rule
output, and an outline tag says "made-up example" while they are up; their look-back is
fill_anatomy.TREND_SECS, the window that labels a fill "against the trend".

Render:              uv run --group video python video/render.py --chapters 10 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch10_lopsided.py
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

import charts  # noqa: E402  (imports style before manim)
import data  # noqa: E402  (puts src/ on sys.path)
import icons  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, BG, CAPTION_SIZE, INK, INK2, LABEL_SIZE, MARKET,  # noqa: E402
                   NOTE_SIZE, QUOTES, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, TREND, TUNED,
                   caption, cents, header, in_safe_area, label, money)
from manim import (DOWN, LEFT, RIGHT, UL, UP, AnimationGroup, Arrow, Axes,  # noqa: E402
                   CapStyleType, Create, CurvedArrow, FadeIn, FadeOut, GrowArrow, GrowFromCenter,
                   GrowFromEdge, Line, Mobject, Rectangle, ReplacementTransform, RoundedRectangle,
                   Succession, Text, Triangle, VGroup, VMobject, Write, linear)

import fill_anatomy  # noqa: E402  (src/, read-only: the trend's look-back)

TREND_MIN = fill_anatomy.TREND_SECS / 60  # 2: a fill is "against the trend" when it trades
                                          # against the price's move over this many minutes
GAP = 0.12                                # mark to text
KEYS = ("close", "lopsided")              # data's index, in screen order (left, right)

# ---------------------------------------------------------------- text helpers


def base_dy(t: Text) -> float:
    """How far t's baseline sits above its bottom (an 'H' sits on the baseline)."""
    ref = label("H" + t.original_text, t.font_size)
    return ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])


def put(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_x()
    t.shift(np.array([x - edge, base_y - t.get_bottom()[1] - base_dy(t), 0.0]))
    return t


def cap(size: float) -> float:
    """Cap height at `size`: a baseline cap / 2 under a line centers capitals on it."""
    return label("H", size).height


def outline_tag(text: str, size: float = NOTE_SIZE) -> VGroup:
    """VGroup(box, text): INK2 text in a rounded INK2 outline, the box centered on its capitals."""
    t = put(label(text, size, INK2), 0.0, 0.0)
    h = cap(size)
    box = RoundedRectangle(width=t.width + 0.4, height=h + 0.3, corner_radius=0.12)
    box.set_stroke(INK2, 2).set_fill(opacity=0).move_to([t.get_x(), h / 2, 0])
    return VGroup(box, t)


def trim(a: Text, b: Text) -> AnimationGroup:
    """b is a without its last letters: a's first letters become b's, glyph for glyph, and the
    extra ones fade out riding along with the word's end (ch01's drop_sign, at the other end).
    A plain ReplacementTransform pairs the letters off by one and scrambles the word mid-move."""
    keep = VGroup(*a[:len(b)])
    return AnimationGroup(ReplacementTransform(keep, b),
                          FadeOut(VGroup(*a[len(b):]), shift=b.get_right() - keep.get_right()))


def extend(a: Text, b: Text) -> ReplacementTransform:
    """b is a with letters added at the end: invisible copies of a's last letters fly along and
    fade in as them (as ch01 does: visible copies would sit doubled on a's letters until the move
    starts, since a Succession puts them on stage when the beat begins)."""
    extra = len(b) - len(a)
    return ReplacementTransform(VGroup(*a, *(g.copy().set_opacity(0) for g in a[-extra:])), b)


TAG_TEXT = "Exploratory: an explanation, not a new test"
TAG_TOP = STAGE_TOP - 0.08  # a little more air under the header
# beat 2's caption: "position", as chapters 6 and 7 call what we hold (not "inventory")
CAPTION_LOPSIDED = ("Lopsided games earn a thinner spread and lose more on the position we hold, "
                    "per contract.")


def exploratory_tag() -> VGroup:
    """The chapter's tag, in the stage's top-left corner, left-aligned with the header."""
    return outline_tag(TAG_TEXT).move_to([-STAGE_HALF_W, TAG_TOP, 0], aligned_edge=UL)


# ---------------------------------------------------------------- the split (beats 1-2) [ALL]

FORMULA = ("profit", "=", "spread earned", "+", "position result", "−", "fees")
FORMULA_BASE = 1.92                  # the formula's baseline
SWATCH_DROP = 0.17                   # its color keys sit this far under the baseline
BAR_X = (-1.6, 1.6)                  # bar (or bar pair) centers: close games, lopsided games
SPLIT_W = 1.1                        # a stacked bar's width
CHART_TOP = 1.35                     # the highest value label's top, in both bar charts
CHART_BOTTOM = STAGE_BOTTOM + 0.1    # the lowest value label's bottom
NAMES = ("close games", "lopsided games")


def build_formula() -> SimpleNamespace:
    """The word equation, centered over the split chart: .row (its Texts in FORMULA order, on one
    baseline) and the swatches under the two terms the bars show: .spread (TUNED) and .inventory
    (MARKET, under "position result": fill_split's inventory_c). The text stays INK; the swatch
    carries the color. Fees get no bar (fill_split has no fee column), so .fees_note says "not
    shown" under "fees", in the swatches' row: without it the bars' sum (spread + position)
    reads as the profit, which is net of fees."""
    row, x = VGroup(), 0.0
    for s in FORMULA:
        t = put(label(s, CAPTION_SIZE), x, FORMULA_BASE, align=-1)
        row.add(t)
        x = t.get_right()[0] + 0.2
    row.shift(np.array([-row.get_x(), 0.0, 0.0]))
    y = FORMULA_BASE - SWATCH_DROP

    def swatch(t: Text, color: str) -> Line:
        return Line([t.get_left()[0], y, 0], [t.get_right()[0], y, 0], color=color,
                    stroke_width=6, cap_style=CapStyleType.ROUND)

    fees_note = put(label("not shown", NOTE_SIZE, INK2), row[6].get_x(), y - cap(NOTE_SIZE) - 0.02)
    return SimpleNamespace(row=row, spread=swatch(row[2], TUNED), inventory=swatch(row[4], MARKET),
                           fees_note=fees_note)


def signed_cents(x: float) -> str:
    """style.cents to 0.1¢, signed either way: '+3.4¢', '−5.0¢' ('0.0¢' stays unsigned)."""
    s = cents(x, 1)
    return s if s.startswith("−") or float(s.rstrip("¢")) == 0 else "+" + s


def bar_shape(x: float, y0: float, h: float, w: float, color: str) -> VMobject:
    """A bar centered on x from y0 to y0 + h: square at y0, with charts.bars' small rounded data
    end. (charts.bars draws one bar per value from its own zero line; these bars stack and pair.)"""
    d = 1.0 if h >= 0 else -1.0
    r = min(0.03, abs(h) / 2, w / 2)
    k = 0.5523 * r                    # cubic handle length for a quarter circle
    xl, xr, end = x - w / 2, x + w / 2, y0 + h
    b = VMobject(stroke_width=0, fill_color=color, fill_opacity=1)
    b.start_new_path(np.array([xl, y0, 0.0]))
    b.add_line_to(np.array([xl, end - d * r, 0.0]))
    b.add_cubic_bezier_curve_to(np.array([xl, end - d * (r - k), 0.0]),
                                np.array([xl + r - k, end, 0.0]), np.array([xl + r, end, 0.0]))
    b.add_line_to(np.array([xr - r, end, 0.0]))
    b.add_cubic_bezier_curve_to(np.array([xr - r + k, end, 0.0]),
                                np.array([xr, end - d * (r - k), 0.0]), np.array([xr, end - d * r, 0.0]))
    b.add_line_to(np.array([xr, y0, 0.0]))
    b.add_line_to(np.array([xl, y0, 0.0]))
    return b


def value_label(s: str, x: float, end: float, up: bool) -> Text:
    """An INK value just past a bar's end: above a bar that grows up, below one that hangs down."""
    return label(s, LABEL_SIZE).next_to(np.array([x, end, 0.0]), UP if up else DOWN, buff=GAP)


def scale(values: list[float], label_h: float) -> tuple[float, float]:
    """(units per value, zero line's y): the bars and their value labels fill CHART_TOP down to
    CHART_BOTTOM, whatever the data."""
    up, down = max(max(values), 0.0), max(-min(values), 0.0)
    unit = (CHART_TOP - CHART_BOTTOM - 2 * (label_h + GAP)) / (up + down)
    return unit, CHART_TOP - label_h - GAP - up * unit


def side_names(left: float, right: float, zero: float) -> VGroup:
    """'close games' just left of the zero line, 'lopsided games' just right, centered on it."""
    base = zero - cap(LABEL_SIZE) / 2
    return VGroup(put(label(NAMES[0], LABEL_SIZE), left - 0.22, base, align=1),
                  put(label(NAMES[1], LABEL_SIZE), right + 0.22, base, align=-1))


def unit_note(text: str, names: VGroup) -> Text:
    """A bar chart's unit, INK2, top-left: over 'close games', level with the top value labels."""
    note = label(text, NOTE_SIZE, INK2)
    return note.move_to([names[0].get_left()[0], CHART_TOP, 0], aligned_edge=UL)


def build_split() -> SimpleNamespace:
    """Beats 1-2: the formula, then a stacked bar per game type in cents per contract: .bars[key]
    has .spread, .inventory and their .spread_value / .inventory_value labels."""
    split = data.fill_split()
    if (split["spread_c"] < 0).any() or (split["inventory_c"] > 0).any():
        raise ValueError("fill_split: the stacked bars assume spread_c >= 0 and inventory_c <= 0 "
                         "(a gain from the spread, a loss on the position)")
    s = SimpleNamespace(split=split, formula=build_formula(), bars={})
    s.unit, s.zero = scale([*split["spread_c"], *split["inventory_c"]],
                           label(signed_cents(-1.0), LABEL_SIZE).height)
    left, right = BAR_X[0] - SPLIT_W / 2 - 0.3, BAR_X[1] + SPLIT_W / 2 + 0.3
    s.zero_line = Line([left, s.zero, 0], [right, s.zero, 0], color=AXIS, stroke_width=2)
    s.zero_line.set_z_index(1)  # over the bars' square ends
    for key, x in zip(KEYS, BAR_X):
        sp, inv = (float(split.loc[key, c]) for c in ("spread_c", "inventory_c"))
        s.bars[key] = SimpleNamespace(
            spread=bar_shape(x, s.zero, sp * s.unit, SPLIT_W, TUNED),
            inventory=bar_shape(x, s.zero, inv * s.unit, SPLIT_W, MARKET),
            spread_value=value_label(signed_cents(sp), x, s.zero + sp * s.unit, up=True),
            inventory_value=value_label(signed_cents(inv), x, s.zero + inv * s.unit, up=False))
    s.names = side_names(left, right, s.zero)
    s.unit_note = unit_note("¢ per contract", s.names)
    return s


# ---------------------------------------------------------------- made-up price paths (beat 3) [A]

SEED = 473
PATH_T = np.round(np.linspace(0.0, 10.0, 201), 6)  # minutes, a point every 3 s
BUY_AT = 6.0                                        # the made-up fill, right after the drop
CLOSE_KNOTS = ((0.0, 50), (1.3, 58), (2.6, 44), (4.0, 56), (6.0, 43), (7.4, 56), (8.7, 53),
               (10.0, 55))                          # (minute, ¢): a zig-zag around 50¢
SLIDE = (76.0, 23.0)                                # ¢ at minutes 0 and 10: a steady slide
WIGGLE = 0.8                                        # ¢: SD of the seeded wiggle on both paths

PANEL_W, PANEL_H = 4.6, 2.45         # each plot area
PANEL_LEFT = (-5.55, 1.35)           # the plot areas' left edges: close game, lopsided game
PANEL_BOTTOM = -1.05
PRICES = (20, 80)                    # ¢ shown
TITLES = ("close game", "lopsided game")
BENDS = (0.9, -0.9)                  # the arrows' arcs: under the close path, over the slide
OUTCOMES = ("bounces back", "keeps sliding")
BAND_FILL = 0.2                      # the 2-minute band's violet


def made_up_paths() -> SimpleNamespace:
    """The made-up market (seeded): .t (minutes), .close and .slide (¢), .buy (index of BUY_AT)
    and .start (index of BUY_AT - TREND_MIN, where the drop before the buy starts)."""
    rng = np.random.default_rng(SEED)

    def wiggle() -> np.ndarray:
        w = gaussian_filter1d(rng.normal(0.0, 1.0, len(PATH_T)), 2.0, mode="nearest")
        return WIGGLE * w / w.std()

    knot_t, knot_p = zip(*CLOSE_KNOTS)
    close = gaussian_filter1d(np.interp(PATH_T, knot_t, knot_p), 1.5, mode="nearest") + wiggle()
    slide = np.interp(PATH_T, [PATH_T[0], PATH_T[-1]], SLIDE) + wiggle()
    return SimpleNamespace(t=PATH_T, close=close, slide=slide,
                           buy=int(np.searchsorted(PATH_T, BUY_AT)),
                           start=int(np.searchsorted(PATH_T, BUY_AT - TREND_MIN)))


def panel_axes(left: float) -> Axes:
    """charts.axes for one made-up panel, its plot area's lower-left corner at (left, PANEL_BOTTOM)."""
    ax = charts.axes((0, 10, 2), (PRICES[0], PRICES[1], 30), PANEL_W, PANEL_H, "minutes", "",
                     x_ticks=[0, 2, 4, 6, 8, 10], y_ticks=[20, 50, 80], fmt=cents)
    corner = ax.c2p(0, PRICES[0])
    return ax.shift(np.array([left - corner[0], PANEL_BOTTOM - corner[1], 0.0]))


def buy_marker(point: np.ndarray) -> VMobject:
    """Our fill, as in chapter 1: a QUOTES ▲ (we bought) ringed in the background color."""
    return Triangle().set_fill(QUOTES, 1).set_stroke(BG, 3).scale_to_fit_height(0.2).move_to(point)


def build_panel(i: int, p: SimpleNamespace, prices: np.ndarray) -> SimpleNamespace:
    """One made-up panel: .ax, .title, .past and .future (the path up to and after the buy), .band
    (the drop before the buy) and its .drop label, .marker and .buy_label, .arrow (from the buy
    to where the path ends) and its .outcome label."""
    g = SimpleNamespace(ax=panel_axes(PANEL_LEFT[i]))
    (x0, y0, _), (x1, y1, _) = g.ax.c2p(0, PRICES[0]), g.ax.c2p(10, PRICES[1])
    g.title = put(label(TITLES[i], LABEL_SIZE), (x0 + x1) / 2, y1 + 0.42)
    b, s = p.buy, p.start
    g.past = charts.line(g.ax, p.t[:b + 1], prices[:b + 1], MARKET).set_z_index(1)
    g.future = charts.line(g.ax, p.t[b:], prices[b:], MARKET).set_z_index(1)
    bx0, bx1 = g.ax.c2p(p.t[s], PRICES[0])[0], g.ax.c2p(p.t[b], PRICES[0])[0]
    g.band = Rectangle(width=bx1 - bx0, height=y1 - y0, stroke_width=0, fill_color=TREND,
                       fill_opacity=BAND_FILL).move_to([(bx0 + bx1) / 2, (y0 + y1) / 2, 0])
    g.band.set_z_index(-1)  # behind the grid and the path
    g.drop = label(f"{TREND_MIN:g}-min drop", NOTE_SIZE, INK2)
    g.drop.move_to([(bx0 + bx1) / 2, y1 - 0.1, 0], aligned_edge=UP)
    buy = g.ax.c2p(p.t[b], prices[b])
    g.marker = buy_marker(buy).set_z_index(3)
    g.buy_label = label("we buy", NOTE_SIZE, INK2)  # lower left of the marker: the path is above
    g.buy_label.move_to([g.marker.get_left()[0] - 0.06, g.marker.get_bottom()[1] - 0.06, 0],
                        aligned_edge=UP + RIGHT)
    end = g.ax.c2p(p.t[-1], prices[-1])
    d = (end - buy) / np.linalg.norm(end - buy)
    bow = np.array([d[1], -d[0], 0.0]) * np.sign(BENDS[i])  # the side the arc bulges to
    g.arrow = CurvedArrow(buy + 0.16 * d + 0.1 * bow, end - 0.1 * d, angle=BENDS[i],
                          stroke_width=3, tip_length=0.16).set_color(INK).set_z_index(2)
    # the outcome, right-aligned in the plot's upper right, just over the marks beneath it
    g.outcome = label(OUTCOMES[i], LABEL_SIZE)
    pts = np.concatenate([m.get_all_points() for m in (g.future, g.arrow, g.marker)])
    under = pts[(pts[:, 0] >= x1 - g.outcome.width - 0.05) & (pts[:, 0] <= x1 + 0.05)]
    g.outcome.move_to([x1, under[:, 1].max() + 0.22, 0], aligned_edge=DOWN + RIGHT)
    return g


def build_paths() -> SimpleNamespace:
    """Beat 3: the made-up paths and their two panels (.panels: close game, lopsided game)."""
    p = made_up_paths()
    p.panels = (build_panel(0, p, p.close), build_panel(1, p, p.slide))
    return p


def made_up_tag(tag: VGroup) -> VGroup:
    """'made-up example' as an outline tag at LABEL_SIZE (the 'untested' tag's look), top right and
    level with the exploratory tag: it is what keeps the [A] paths from being read as data."""
    return outline_tag("made-up example", LABEL_SIZE).move_to([STAGE_HALF_W, tag.get_y(), 0],
                                                               aligned_edge=RIGHT)


# ---------------------------------------------------------------- against the trend (beat 4) [ALL]

PAIR_W, PAIR_GAP = 0.8, 0.3          # each bar of a pair, and the air between them: room for a
                                     # hanging bar's label beside its longer neighbour
LEGEND_Y = 1.95                      # the legend row, where the formula was
ALL_FILLS = "all fills (tuned rule)"  # the blue bars: the tuned rule's whole held-out profit


def build_trend() -> SimpleNamespace:
    """Beat 4: profit per game ($) by game type: all fills (TUNED blue: the tuned rule's
    held-out profit, the numbers chapter 9 drew in blue beside the gray baseline) and fills
    against the TREND_MIN trend (violet). .tuned / .violet hold the bars (close, lopsided),
    .tuned_values / .violet_values their labels, .grow the edge each grows from."""
    split, games = data.fill_split(), data.by_game_type()
    t = SimpleNamespace(all={k: float(games.loc[k, "tuned"]) for k in KEYS},
                        against={k: float(split.loc[k, "against_trend"]) for k in KEYS},
                        tuned=VGroup(), violet=VGroup(), tuned_values=VGroup(),
                        violet_values=VGroup(), grow={})
    t.unit, t.zero = scale([*t.all.values(), *t.against.values()],
                           label(money(-1.0), LABEL_SIZE).height)
    off = (PAIR_W + PAIR_GAP) / 2
    left, right = BAR_X[0] - off - PAIR_W / 2 - 0.25, BAR_X[1] + off + PAIR_W / 2 + 0.25
    t.zero_line = Line([left, t.zero, 0], [right, t.zero, 0], color=AXIS, stroke_width=2)
    t.zero_line.set_z_index(1)
    for key, x in zip(KEYS, BAR_X):
        for v, bx, bars, values, color in ((t.all[key], x - off, t.tuned, t.tuned_values, TUNED),
                                           (t.against[key], x + off, t.violet, t.violet_values,
                                            TREND)):
            bar = bar_shape(bx, t.zero, v * t.unit, PAIR_W, color)
            t.grow[id(bar)] = DOWN if v >= 0 else UP
            bars.add(bar)
            values.add(value_label(money(v), bx, t.zero + v * t.unit, up=v >= 0))
    t.names = side_names(left, right, t.zero)
    t.unit_note = unit_note("$ per game", t.names)
    t.legend = charts.legend_row([(ALL_FILLS, TUNED),
                                  (f"fills against the {TREND_MIN:g}-min trend", TREND)])
    t.legend.move_to([0, LEGEND_Y, 0])
    t.solo = -t.legend[0].get_x()  # the shift that centers the blue item while it is alone
    return t


# ---------------------------------------------------------------- next idea (beat 5)

NEXT_Y = 0.75                        # the icons' center line
RING_LEFT = 0.7                      # the clock icon: the share of its ring still to run


def build_next() -> SimpleNamespace:
    """Beat 5: score + clock → 'close or lopsided?', and an 'untested' tag under it."""
    n = SimpleNamespace(ball=icons.basketball(0.34), ring=icons.countdown_ring(0.36))
    n.ring.ring.pointwise_become_partial(n.ring.ring.copy(), 0, RING_LEFT)
    n.plus = label("+", CAPTION_SIZE)
    n.arrow = Arrow(LEFT * 0.6, RIGHT * 0.6, buff=0, stroke_width=3, tip_length=0.18, color=INK2)
    n.question = label("close or lopsided?", CAPTION_SIZE)
    VGroup(n.ball, n.plus, n.ring, n.arrow, n.question).arrange(RIGHT, buff=0.45).move_to(
        [0, NEXT_Y, 0])
    put(n.question, n.question.get_left()[0], NEXT_Y - cap(CAPTION_SIZE) / 2, align=-1)
    put(n.plus, n.plus.get_x(), NEXT_Y - cap(CAPTION_SIZE) / 2)
    base = NEXT_Y - 0.36 - 0.25 - cap(LABEL_SIZE)
    n.words = VGroup(put(label("score", LABEL_SIZE, INK2), n.ball.get_x(), base),
                     put(label("clock", LABEL_SIZE, INK2), n.ring.get_x(), base))
    n.untested = outline_tag("untested", LABEL_SIZE).move_to([0, -0.95, 0])
    return n


# ---------------------------------------------------------------- the scene

class Ch10Lopsided(ExplainerScene):
    chapter = 10

    def construct(self):
        self.open_chapter()
        self.tag = exploratory_tag()
        s = build_split()
        self.part_split(s)
        self.clear(*s.names)
        p = build_paths()
        self.part_paths(s, p)
        self.clear(*(g.title for g in p.panels))
        t = build_trend()
        self.part_trend(p, t)
        self.clear()
        self.part_next(build_next())
        self.close_chapter()

    def clear(self, *keep: Mobject) -> None:
        """clear_stage, always keeping the exploratory tag."""
        self.clear_stage(*self.tag, *keep)

    def part_split(self, s: SimpleNamespace) -> None:
        f, close, lop = s.formula, s.bars["close"], s.bars["lopsided"]
        self.beat("Nothing re-tuned: split each contract's profit into the spread we earn and "
                  "where the price went after.",
                  Succession(AnimationGroup(Create(self.tag[0]), FadeIn(self.tag[1]), run_time=0.6),
                             Write(f.row, run_time=0.9),
                             AnimationGroup(Create(f.spread), Create(f.inventory),
                                            FadeIn(f.fees_note), run_time=0.4),
                             AnimationGroup(Create(s.zero_line), FadeIn(s.names[0]),
                                            FadeIn(s.unit_note), run_time=0.5),
                             AnimationGroup(GrowFromEdge(close.spread, DOWN),
                                            FadeIn(close.spread_value), lag_ratio=0.6,
                                            run_time=0.75),
                             AnimationGroup(GrowFromEdge(close.inventory, UP),
                                            FadeIn(close.inventory_value), lag_ratio=0.6,
                                            run_time=0.75)))
        self.beat(CAPTION_LOPSIDED,
                  Succession(FadeIn(s.names[1], run_time=0.4),
                             AnimationGroup(GrowFromEdge(lop.spread, DOWN), FadeIn(lop.spread_value),
                                            lag_ratio=0.6, run_time=0.8),
                             AnimationGroup(GrowFromEdge(lop.inventory, UP),
                                            FadeIn(lop.inventory_value), lag_ratio=0.6,
                                            run_time=0.9)))

    def part_paths(self, s: SimpleNamespace, p: SimpleNamespace) -> None:
        a, b = p.panels
        made_up = made_up_tag(self.tag)
        self.beat(f"Made-up example: both prices just fell for {TREND_MIN:g} minutes, and we buy "
                  "anyway, against the trend.",
                  Succession(AnimationGroup(trim(s.names[0], a.title), trim(s.names[1], b.title),
                                            FadeIn(a.ax), FadeIn(b.ax), Create(made_up[0]),
                                            FadeIn(made_up[1]), run_time=0.9),
                             AnimationGroup(Create(a.past, rate_func=linear),
                                            Create(b.past, rate_func=linear), run_time=1.8),
                             AnimationGroup(FadeIn(a.band), FadeIn(b.band), FadeIn(a.drop),
                                            FadeIn(b.drop), run_time=0.5),
                             AnimationGroup(GrowFromCenter(a.marker), GrowFromCenter(b.marker),
                                            FadeIn(a.buy_label), FadeIn(b.buy_label),
                                            run_time=0.5)))
        self.beat("So our buy recovers in the close game, and keeps losing in the lopsided one.",
                  Succession(AnimationGroup(Create(a.future, rate_func=linear),
                                            Create(b.future, rate_func=linear),
                                            Create(a.arrow), Create(b.arrow), run_time=1.6),
                             AnimationGroup(FadeIn(a.outcome), FadeIn(b.outcome), run_time=0.5)))

    def part_trend(self, p: SimpleNamespace, t: SimpleNamespace) -> None:
        a, b = p.panels
        t.legend[0].shift(np.array([t.solo, 0.0, 0.0]))  # centered until the violet item joins
        self.beat("Back to the held-out games: per game, about break-even in close games, a loss "
                  "in lopsided ones.",
                  Succession(AnimationGroup(extend(a.title, t.names[0]),
                                            extend(b.title, t.names[1]),
                                            Create(t.zero_line), FadeIn(t.legend[0]), run_time=1.0),
                             AnimationGroup(FadeIn(t.unit_note),  # after the title passes its spot
                                            *(GrowFromEdge(bar, t.grow[id(bar)]) for bar in t.tuned),
                                            run_time=0.8),
                             FadeIn(t.tuned_values, run_time=0.4)))
        self.beat(f"Fills against the {TREND_MIN:g}-minute trend: {money(t.against['close'])} a "
                  f"game in close games, {money(t.against['lopsided'])} in lopsided ones.",
                  Succession(AnimationGroup(t.legend[0].animate.shift(np.array([-t.solo, 0.0, 0.0])),
                                            run_time=0.35),   # make room first: no crossing
                             FadeIn(t.legend[1], run_time=0.35),
                             AnimationGroup(*(GrowFromEdge(bar, t.grow[id(bar)])
                                              for bar in t.violet), run_time=0.8),
                             FadeIn(t.violet_values, run_time=0.4)))

    def part_next(self, n: SimpleNamespace) -> None:
        self.beat("Next idea: a future version could tell the two apart from the score and the "
                  "clock. Untested.",
                  Succession(AnimationGroup(FadeIn(n.ball), FadeIn(n.words[0]), run_time=0.4),
                             FadeIn(n.plus, run_time=0.25),
                             AnimationGroup(FadeIn(n.ring), FadeIn(n.words[1]), run_time=0.4),
                             GrowArrow(n.arrow, run_time=0.4),
                             FadeIn(n.question, run_time=0.45),
                             AnimationGroup(Create(n.untested[0]), FadeIn(n.untested[1]),
                                            run_time=0.55)))


# ---------------------------------------------------------------- unit tests

def _on_stage(m: Mobject) -> bool:
    """Inside the safe area and between the header and the caption band."""
    return (in_safe_area(m) and m.get_top()[1] <= STAGE_TOP + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _apart(*mobs: Mobject) -> bool:
    """No two of `mobs` overlap (bounding boxes, 0.05 padding)."""
    return not any(_overlap(p, q) for i, p in enumerate(mobs) for q in mobs[i + 1:])


def _clear(box: Mobject, *lines: Mobject, pad: float = 0.05) -> bool:
    """No point of `lines` falls inside box's bounding box (padded)."""
    pts = np.concatenate([ln.get_all_points() for ln in lines])
    x0, x1 = box.get_left()[0] - pad, box.get_right()[0] + pad
    y0, y1 = box.get_bottom()[1] - pad, box.get_top()[1] + pad
    return not ((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)).any()


def _distance(a: Mobject, b: Mobject) -> float:
    """The smallest distance between the points of a and b."""
    pa, pb = a.get_all_points(), b.get_all_points()
    return float(np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(axis=2)).min())


def test_numbers():
    """The on-screen numbers match spec section 9, read from data.py."""
    s, g = data.fill_split(), data.by_game_type()
    assert [signed_cents(s.loc[k, "spread_c"]) for k in KEYS] == ["+3.4¢", "+1.9¢"]
    assert [signed_cents(s.loc[k, "inventory_c"]) for k in KEYS] == ["−3.0¢", "−5.0¢"]
    assert [round(s.loc[k, "against_trend"], 2) for k in KEYS] == [1.15, -2.32]
    assert [round(g.loc[k, "tuned"], 2) for k in KEYS] == [-0.16, -3.57]
    assert [money(s.loc[k, "against_trend"])[0] for k in KEYS] == ["+", "−"]  # signed labels
    assert signed_cents(0.04) == signed_cents(-0.04) == "0.0¢"
    assert TREND_MIN == 2


def test_claims():
    """What the captions say follows from the data."""
    s, g = data.fill_split(), data.by_game_type()
    assert s.loc["lopsided", "spread_c"] < s.loc["close", "spread_c"]          # a thinner spread
    assert s.loc["lopsided", "inventory_c"] < s.loc["close", "inventory_c"]    # more lost on the position
    assert abs(g.loc["close", "tuned"]) < g.loc["close", "tuned_ci95"]         # about breaks even
    assert g.loc["lopsided", "tuned"] + g.loc["lopsided", "tuned_ci95"] < 0    # loses
    assert s.loc["close", "against_trend"] > 0 > s.loc["lopsided", "against_trend"]


def test_paths():
    """The made-up paths tell the story: the same 2-minute drop and price at the buy, then the
    close game's zig-zag comes back and the slide keeps going; both stay inside the panel."""
    p = made_up_paths()
    b, s = p.buy, p.start
    assert p.t[b] == BUY_AT and p.t[b] - p.t[s] == TREND_MIN
    for path in (p.close, p.slide):
        assert path[b] - path[s] <= -8                                 # a clear drop before the buy
        assert PRICES[0] + 2 <= path.min() and path.max() <= PRICES[1] - 2
    assert abs(p.close[b] - p.slide[b]) <= 3                           # the same price at the buy
    assert p.close[-1] - p.close[b] >= 5 and p.close[b:].max() - p.close[b] >= 8   # bounces back
    assert int((np.diff(np.sign(p.close - 50)) != 0).sum()) >= 4       # a zig-zag around 50¢
    assert p.slide[-1] - p.slide[b] <= -15 and (p.slide[b + 1:] < p.slide[b]).all()  # keeps sliding
    assert np.allclose(made_up_paths().close, p.close)                 # seeded


def test_layout():
    """Everything sits on the stage, clear of the header, and no two labels (or a label and a
    mark) collide."""
    tag = exploratory_tag()
    assert _on_stage(tag) and tag.get_top()[1] < header(10)[0].get_bottom()[1] - 0.15
    s = build_split()
    f = s.formula
    marks = [f.row, f.spread, f.inventory, f.fees_note, s.zero_line, s.names, s.unit_note,
             *(m for bar in s.bars.values() for m in vars(bar).values())]
    assert all(_on_stage(m) for m in marks)
    values = [m for bar in s.bars.values() for m in (bar.spread_value, bar.inventory_value)]
    assert _apart(tag, f.row) and _apart(VGroup(f.spread, f.inventory), *values, s.unit_note)
    assert _apart(*s.names, s.unit_note, *values, s.zero_line)
    assert f.spread.get_left()[0] >= f.row[2].get_left()[0] - 1e-6  # each swatch under its term
    assert abs(f.inventory.get_x() - f.row[4].get_x()) < 1e-6
    # "not shown" sits under "fees", in the swatches' row, clear of the formula and the chart
    assert abs(f.fees_note.get_x() - f.row[FORMULA.index("fees")].get_x()) < 1e-6
    assert _apart(f.fees_note, f.row) and _apart(f.fees_note, f.inventory, *values, *s.names)

    p = build_paths()
    note = made_up_tag(tag)
    head = header(10)
    assert _on_stage(note) and _apart(tag, note)
    assert note.get_top()[1] < head.get_bottom()[1] - 0.15  # clear of the header, like the tag
    for g in p.panels:
        parts = [g.ax, g.title, g.past, g.future, g.band, g.drop, g.marker, g.buy_label, g.arrow,
                 g.outcome]
        assert all(_on_stage(m) for m in parts)
        assert _apart(tag, note, g.title) and _apart(g.title, g.ax)
        assert _apart(g.drop, g.buy_label, g.outcome, g.marker)
        for text in (g.drop, g.buy_label, g.outcome):
            assert _clear(text, g.past, g.future, g.arrow), text.original_text
        # the arrow's arc keeps clear of the path it points along (its tail and tip aside)
        arc = VMobject().set_points(g.arrow.points)
        middle = VMobject().pointwise_become_partial(arc, 0.15, 0.85)
        assert _distance(middle, g.future) >= 0.1
    assert _apart(p.panels[0].ax, p.panels[1].ax)

    t = build_trend()
    parts = [t.zero_line, t.names, t.unit_note, t.legend, t.tuned, t.violet, t.tuned_values,
             t.violet_values]
    assert all(_on_stage(m) for m in parts) and _apart(tag, t.legend)
    assert _apart(t.legend, t.unit_note, *t.tuned_values, *t.violet_values, *t.names)
    assert _apart(*t.tuned, *t.violet)
    # the blue item alone, centered (beat 4), stays clear of the unit note too
    alone = t.legend[0].copy().shift(np.array([t.solo, 0.0, 0.0]))
    assert _apart(alone, t.unit_note, tag) and _on_stage(alone)
    # a value label keeps real air (more than GAP) from every bar but its own: a hanging label
    # sits beside its pair's longer bar
    bars, values = [*t.tuned, *t.violet], [*t.tuned_values, *t.violet_values]
    assert not any(_overlap(v, b, pad=0.15) for i, v in enumerate(values)
                   for j, b in enumerate(bars) if i != j)

    n = build_next()
    assert all(_on_stage(m) for m in (n.ball, n.ring, n.plus, n.arrow, n.question, n.words,
                                      n.untested))
    assert _apart(n.ball, n.plus, n.ring, n.arrow, n.question) and _apart(*n.words, n.untested)


def test_morphs():
    """The name <-> title morphs pair each letter with its twin: a panel title is its side name
    without the plural s, glyph for glyph, so trim and extend never scramble a word."""
    for name, title in zip(NAMES, TITLES):
        assert name == title + "s"
        n, t = label(name, LABEL_SIZE), label(title, LABEL_SIZE)
        assert len(n) == len(t) + 1
        assert all(abs(g.width - h.width) < 1e-3 and abs(g.height - h.height) < 1e-3
                   for g, h in zip(n, t))


def _fill_hex(m: VMobject) -> str:
    return m.get_fill_color().to_hex().lower()


def test_trend_colors():
    """Beat 4's "all fills" bars are the tuned rule's held-out profit, so they are TUNED blue
    (chapter 9 drew the same numbers blue, beside the gray baseline), and so is their legend
    swatch; the legend names the rule. No baseline gray in the chart: it isn't the baseline."""
    t = build_trend()
    assert all(_fill_hex(bar) == TUNED for bar in t.tuned)
    assert all(_fill_hex(bar) == TREND for bar in t.violet)
    swatch, text = t.legend[0]
    assert swatch.get_stroke_color().to_hex().lower() == TUNED
    assert text.original_text == ALL_FILLS == "all fills (tuned rule)"
    assert t.legend[1][0].get_stroke_color().to_hex().lower() == TREND
    marks = [*t.tuned, *t.violet, t.zero_line, *(item[0] for item in t.legend)]
    assert not any(BASELINE.lower() in (_fill_hex(m), m.get_stroke_color().to_hex().lower())
                   for m in marks if m.has_points())
    for m in (*t.tuned_values, *t.violet_values, *t.names, t.unit_note, *(i[1] for i in t.legend)):
        assert m.get_fill_color().to_hex().lower() in (INK, INK2)  # text stays ink
    # the bars show the tuned rule's per-game result by game type, as chapter 9 does
    g = data.by_game_type()
    assert [money(v) for v in t.all.values()] == [money(g.loc[k, "tuned"]) for k in KEYS]


def test_position_wording():
    """M1: chapters 6 and 7 call what we hold our "position", so this chapter does too: the
    formula's term and beat 2's caption. No "inventory" on screen."""
    s = build_split()
    assert s.formula.row[4].original_text == "position result"
    assert "inventory" not in " ".join(FORMULA) and "inventory" not in CAPTION_LOPSIDED
    assert "position we hold" in CAPTION_LOPSIDED
    lines = caption(CAPTION_LOPSIDED)
    assert len(lines) == 2 and len(lines[-1].original_text.split()) >= 3  # no stray word


TESTS = [test_numbers, test_claims, test_paths, test_layout, test_morphs, test_trend_colors,
         test_position_wording]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch10_lopsided): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
