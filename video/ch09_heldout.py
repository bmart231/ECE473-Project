"""Chapter 9 · The held-out test (~105 s). Spec section 6, Ch 9 [ALL].

The results payoff. The vault of held-out games opens, once, and its games pour out. Then:
profit per game for the three rules; each game's gain over the baseline, with their average and
95% interval (H3); how big the win is; why it still isn't profit (conservative vs optimistic
fills); that tuning carried over from training; and three quick breakdowns (feed delay, quarter,
close vs lopsided games).

Honesty is the point. "H3 supported" means the tuned rule beats the simple baseline. It does not
mean the rule makes money: on its own it still loses a little per game, and every caption about
its own profit says so (spec section 2's anti-goals).

Every result comes from video/data.py and is printed with style.money / style.pct. The held-out
months come from batch_compare.HELDOUT_WINDOW and the close-game definition from
backtest.CLUTCH_MARGIN / CLUTCH_SECS (src/, read-only). Colors: baseline gray, first guesses
orange, tuned blue. No MODEL yellow in this chapter, because the orange is on screen (R7).

Render:              uv run --group video python video/render.py --chapters 9 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch09_heldout.py
"""

import math
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import charts  # noqa: E402  (imports style before manim)
import data  # noqa: E402  (puts src/ on sys.path)
import icons  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, CAPTION_SIZE, INK, INK2, LABEL_SIZE, MODEL,  # noqa: E402
                   NOTE_SIZE, ORIGINAL, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, TUNED, caption,
                   in_safe_area, label, money, pct)
from manim import (DOWN, LEFT, PI, RIGHT, UP, AnimationGroup, Create, DashedLine,  # noqa: E402
                   DoubleArrow, Dot, FadeIn, FadeOut, GrowFromCenter, GrowFromEdge,
                   GrowFromPoint, LaggedStart, Line, Mobject, Rectangle, ReplacementTransform,
                   RoundedRectangle, Succession, Text, Transform, TransformFromCopy, VGroup,
                   VMobject, Wait, Write, smooth)

import backtest as bt  # noqa: E402  (src/, read-only: what counts as a close game)
import batch_compare as bc  # noqa: E402  (src/, read-only: the held-out window)

STAGE_MID = (STAGE_TOP + STAGE_BOTTOM) / 2   # 0.435: the stage's vertical center
DIM = 0.3                                    # what's no longer the focus

ORDER = ("baseline", "original", "tuned")    # left to right on the headline chart
NAMES = {"baseline": "baseline", "original": "first guesses", "tuned": "tuned"}
COLORS = {"baseline": BASELINE, "original": ORIGINAL, "tuned": TUNED}
QUARTERS = ("q1", "q2", "q3", "q4")


# ---- text placed by its baseline, so a row of labels lines up whatever their descenders ------

def _text(s: str, size: float = LABEL_SIZE, color: str = INK, bold: bool = False) -> Text:
    """style.label, plus .base_dy (its baseline's height above its bottom) and .cap (cap height)."""
    t = label(s, size, color, bold)
    ref = label("H" + s, size, color, bold)  # an 'H' sits on the baseline, one cap tall
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    t.cap = ref[0].height
    return t


def _base(t: Text) -> float:
    return t.get_bottom()[1] + t.base_dy


def _place(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    t.shift(np.array([x - edge, base_y - _base(t), 0.0]))
    return t


# ---- the numbers ------------------------------------------------------------------------------

def numbers() -> SimpleNamespace:
    """Every held-out result the chapter shows, from data.py: dollars per game, conservative
    fills, our 12.9 s feed, unless a name says otherwise."""
    h, o = data.headline(), data.optimistic()
    t = h.loc["tuned"]
    train = data.locked_setting()["train"]
    return SimpleNamespace(
        games=int(t["games"]),
        pnl=[float(h.loc[r, "pnl"]) for r in ORDER],
        pnl_ci=[float(h.loc[r, "pnl_ci95"]) for r in ORDER],
        tuned=float(t["pnl"]), tuned_ci=float(t["pnl_ci95"]),
        gain=float(t["vs_baseline"]), gain_ci=float(t["vs_baseline_ci95"]),
        gains=np.asarray(data.paired_gains(), dtype=float),
        win=float(data.win_share()),
        erased=float(t["vs_baseline"] / -h.loc["baseline", "pnl"]),  # share of its loss removed
        opt=float(o.loc["tuned", "pnl"]), opt_ci=float(o.loc["tuned", "pnl_ci95"]),
        vs_default=float(t["vs_default"]), vs_default_ci=float(t["vs_default_ci95"]),
        train_vs_default=float(train["vs_default"]),
        train_vs_default_ci=float(train["vs_default_ci95"]),
        train_games=int(train["games"]),
    )


def held_out_months() -> str:
    """The held-out window as 'Mon – Mon YYYY' (batch_compare.HELDOUT_WINDOW)."""
    start, end = bc.HELDOUT_WINDOW
    return f"{start:%b} – {end:%b %Y}"


def lost(x: float) -> str:
    """A loss as a plain amount, for captions that say 'loses ...'. Raises if x isn't a loss."""
    if not x < 0:
        raise ValueError(f"expected a loss, got {x}")
    return money(-x, sign=False)


def delay_name(delay: float) -> str:
    """A feed delay's bar name: 'instant', '3 s', '12.9 s (ours)'."""
    name = "instant" if delay == 0 else f"{delay:g} s"
    return f"{name} (ours)" if delay == data.FEED_DELAY else name


def captions(n: SimpleNamespace) -> dict[str, str]:
    """One caption per beat. Worded to fit on one line, or to break at a clause on two (the
    caption wrap is greedy); the held-out months are on screen, so the first caption skips them."""
    q, g = data.by_quarter(), data.by_game_type()
    return {
        "vault": f"Now the vault opens, just once: {n.games} games tuning never saw.",
        "bars": "All three rules lose money, but the tuned rule loses far less.",
        "strip": "Each dot is one game: tuned profit minus the baseline's.",
        "mean": f"Their average: {money(n.gain)} a game.",
        "inset": "Zoomed in, the whole 95% bar sits right of 0.",
        "h3": "So H3 is supported: the tuned rule beats the baseline.",
        "win": f"The tuned rule beat the baseline in {pct(n.win)} of the games.",
        "erased": f"That erases about {pct(n.erased)} of the baseline's loss per game.",
        "zoom": "But beating the baseline is not the same as making money: the tuned rule still "
                f"loses {lost(n.tuned)} a game.",
        "fills": f"With optimistic fills, the tuned rule just breaks even ({money(n.opt)}). The "
                 "truth is between these two: not yet profitable.",
        "carried": f"Tuning carried over: {money(n.vs_default)} a game over the first guesses, "
                   f"close to training's {money(n.train_vs_default)}.",
        "delay": "Same settings, faster feed: with an instant feed it breaks even. A late feed "
                 "costs money.",
        "quarter": f"Gains grow each quarter: Q4 alone is {money(q.loc['q4', 'gain'])} of the "
                   f"{money(n.gain)}.",
        "close": f"In close games, the baseline loses {lost(g.loc['close', 'baseline'])} a game. "
                 "Meanwhile, the tuned rule is about break-even.",   # its interval spans 0
        "lopsided": f"In lopsided games the tuned rule still loses {lost(g.loc['lopsided', 'tuned'])} "
                    "a game: that's where its losses come from.",
    }


# ---- 1. the vault ------------------------------------------------------------------------------

VAULT_SIZE = 1.275   # the chest's width, and VAULT_AT its center: chapter 8 leaves its vault
VAULT_AT = np.array([3.4, 0.7, 0.0])   # shut right here, so this chapter opens the same one
GRID_X = -2.0        # the grid's center, left of the vault
GRID_ROWS = 20       # 580 games = 29 columns x 20 rows
GRID_STEP = 0.135
GAME_R = 0.045       # a game's dot
GRID_TEXT_GAP = 0.4  # grid bottom to the count's top
POUR_TIME, FLIGHT = 2.6, 0.8   # all the dots, and each one's arc out of the vault (s)
POUR_ARC = PI / 2    # a quarter turn: up out of the chest, over and down into the grid


def vault_stage(games: int) -> SimpleNamespace:
    """The vault (closed), its open padlock, the games' dots (hidden inside it, invisible until
    they leave), where each one lands in the grid, and the count and months under the grid."""
    cols = math.ceil(games / GRID_ROWS)
    rows = math.ceil(games / cols)
    count = _text(f"{games} held-out games", CAPTION_SIZE, INK)
    when = _text(held_out_months(), LABEL_SIZE, INK2)
    grid_w, grid_h = (cols - 1) * GRID_STEP, (rows - 1) * GRID_STEP
    block = grid_h + 2 * GAME_R + GRID_TEXT_GAP + count.height + 0.18 + when.height
    grid_top = STAGE_MID + block / 2 - GAME_R
    grid_bottom = grid_top - grid_h
    # bottom row first, the column nearest the vault first: the grid fills up like a tray
    side = 1.0 if VAULT_AT[0] > GRID_X else -1.0
    targets = [np.array([GRID_X + side * (grid_w / 2 - (k % cols) * GRID_STEP),
                         grid_bottom + (k // cols) * GRID_STEP, 0.0]) for k in range(games)]
    count.next_to(np.array([GRID_X, grid_bottom - GAME_R, 0.0]), DOWN, buff=GRID_TEXT_GAP)
    when.next_to(count, DOWN, buff=0.18)
    v = icons.vault(VAULT_SIZE).move_to(VAULT_AT)
    opened = icons.padlock(closed=False, size=0.375 * VAULT_SIZE).move_to(v.lock, aligned_edge=DOWN)
    v.set_z_index(1)      # the chest is filled with the background: dots behind it are "inside"
    opened.set_z_index(1)
    inside = v.box[0].get_center()
    dots = VGroup(*(Dot(inside, radius=GAME_R, color=INK).set_opacity(0) for _ in range(games)))
    return SimpleNamespace(vault=v, opened=opened, dots=dots, targets=targets, count=count,
                           when=when)


def pour(s: SimpleNamespace) -> LaggedStart:
    """Each game arcs out of the vault into its place in the grid, appearing as it leaves: up and
    over, counterclockwise when it heads left, clockwise when it heads right."""
    lag = (POUR_TIME / FLIGHT - 1) / max(len(s.dots) - 1, 1)
    x0 = s.vault.get_x()
    return LaggedStart(*(d.animate(path_arc=POUR_ARC if p[0] < x0 else -POUR_ARC, rate_func=smooth)
                         .move_to(p).set_opacity(1) for d, p in zip(s.dots, s.targets)),
                       lag_ratio=lag, run_time=POUR_TIME)


# ---- bar charts --------------------------------------------------------------------------------

TITLE_GAP = 0.34     # the chart's top (names or values) to its title's baseline
NOTE_GAP = 0.28      # the chart's bottom to its note's top


def framed(ch: charts.BarChart, title: str, note: str | None = None, x: float = 0.0,
           y: float = STAGE_MID) -> charts.BarChart:
    """A charts.bars chart with .title (INK2, over it) and .note (INK2, under it, or None), the
    whole block centered at (x, y). The title and note are not part of the chart's VGroup."""
    content = VGroup(ch.bars, ch.zero_line, ch.whiskers, ch.labels, ch.value_labels)
    ch.title = _place(_text(title, LABEL_SIZE, INK2), ch.zero_line.get_x(),
                      content.get_top()[1] + TITLE_GAP)
    ch.note = None
    if note:
        ch.note = _text(note, NOTE_SIZE, INK2).next_to(content, DOWN, buff=NOTE_GAP)
        ch.note.set_x(ch.zero_line.get_x())
    extras = [m for m in (ch.title, ch.note) if m is not None]
    block = VGroup(content, *extras)
    shift = np.array([x - ch.zero_line.get_x(), y - block.get_y(), 0.0])
    for m in (ch, *extras):
        m.shift(shift)
    return ch


def grow(bar: VMobject, value: float) -> GrowFromEdge:
    """A bar grows out of the zero line: down for a loss, up for a gain."""
    return GrowFromEdge(bar, UP if value < 0 else DOWN)


def flat(bar: VMobject, value: float) -> VMobject:
    """The bar squashed onto the zero line and transparent: Transform it into the bar to grow it
    with a non-introducer, so a later Transform in the same beat can dim it without a flash (a
    Transform's mobject is on screen from the start of its beat, hence transparent: make it
    opaque, under the drawn zero line, just before it grows)."""
    return bar.copy().stretch(1e-3, 1, about_edge=UP if value < 0 else DOWN).set_opacity(0)


def parts(ch: charts.BarChart, i: int) -> list[Mobject]:
    """Bar i's name, bar, whisker and value label."""
    return [ch.labels[i], ch.bars[i], ch.whiskers[i], ch.value_labels[i]]


def build_up(ch: charts.BarChart, values: list[float], lag: float = 0.35) -> Succession:
    """Title, zero line and names; then the bars grow one after another; then whiskers and
    values; then the note."""
    steps = [AnimationGroup(FadeIn(ch.title), Create(ch.zero_line), FadeIn(ch.labels), run_time=0.6),
             LaggedStart(*(grow(b, v) for b, v in zip(ch.bars, values)), lag_ratio=lag,
                         run_time=0.8 + 0.4 * len(values)),
             AnimationGroup(*(Create(w) for w in ch.whiskers if len(w)), FadeIn(ch.value_labels),
                            run_time=0.6)]
    if ch.note is not None:
        steps.append(FadeIn(ch.note, run_time=0.4))
    return Succession(*steps)


# ---- 2. the headline, and 5b. the share of the baseline's loss erased ---------------------------

HEAD_W, HEAD_H = 7.2, 3.0
HEAD_X = -0.75       # a little left: the "95% erased" marks need the room on the right


def headline_chart(n: SimpleNamespace) -> charts.BarChart:
    """Profit per game for the three rules, with 95% whiskers; plus the marks for "how much of
    the baseline's loss is gone": .was (a dashed guide at the baseline's depth, carried under the
    tuned bar), .span (a double arrow from the tuned bar's end down to that depth: the gain) and
    .span_text (the gain, and its share of the baseline's loss)."""
    ch = charts.bars(n.pnl, [NAMES[r] for r in ORDER], [COLORS[r] for r in ORDER], ci=n.pnl_ci,
                     width=HEAD_W, height=HEAD_H)
    framed(ch, f"profit per game · {n.games} held-out games",
           f"conservative fills · {data.FEED_DELAY:g} s feed · whiskers: 95% intervals", x=HEAD_X)
    base_bar, ours = ch.bars[0], ch.bars[2]
    depth = base_bar.get_bottom()[1]
    x = ours.get_right()[0] + 0.32
    ch.was = DashedLine([base_bar.get_right()[0] + 0.12, depth, 0], [x + 0.12, depth, 0],
                        color=INK2, stroke_width=2, dash_length=0.08)
    ch.span = DoubleArrow([x, ours.get_bottom()[1], 0], [x, depth, 0], buff=0, color=INK,
                          stroke_width=3, tip_length=0.16, max_tip_length_to_length_ratio=0.2)
    gain = _text(f"{money(n.gain)} a game", LABEL_SIZE, INK)
    share = _text(f"= {pct(n.erased)} of the baseline's loss", NOTE_SIZE, INK2)
    ch.span_text = VGroup(gain, share).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    ch.span_text.next_to(ch.span, RIGHT, buff=0.22)
    return ch


def head_atoms(ch: charts.BarChart) -> list[Mobject]:
    """The headline chart's pieces, each added to the scene on its own (so any one can leave)."""
    return [ch.title, ch.zero_line, *ch.labels, *ch.bars, *(w for w in ch.whiskers if len(w)),
            *ch.value_labels, ch.note]


# ---- 3-5a. game by game -------------------------------------------------------------------------

STRIP_RANGE = (-25.0, 350.0)   # $ per game: every game's gain fits (the widest is under 350)
STRIP_W = 12.0
LINE_Y = 1.25                  # the number line
STRIP_LIFT = 0.8               # number line to the strip's center
TICKS = (100, 200, 300)        # extra number-line ticks: how wide the spread is
TICK_LEN = 0.09
STRIP_TITLE = "tuned profit − baseline's profit ($ per game)"
ZOOM_RANGE = (-5.0, 55.0)      # what the inset magnifies: 0, and the average's whole interval
INSET_W = 6.6                  # the inset's number line
INSET_X, INSET_Y = -2.7, -0.78  # its center
CAP = 0.13                     # half the height of the interval's end caps
PASS_RULE = "to pass, the whole bar must sit right of 0"   # chapter 2's rule, word for word
FRAME_PAD = 0.15               # a frame's room around what it rings


def _at(value: float) -> float:
    """Scene x of a gain on the number line and the strip (both centered on x = 0)."""
    a, b = STRIP_RANGE
    return (value - a) / (b - a) * STRIP_W - STRIP_W / 2


def _no_numbers(value: float) -> str:
    return ""


def _zero_tick(g: VGroup) -> Line:
    """A charts.ci_line's emphasized 0 tick."""
    return next(m for m in g.submobjects if isinstance(m, Line) and m is not g.line)


def _named(g: VGroup) -> dict[str, Text]:
    """g's texts by what they say."""
    return {t.original_text: t for t in g.get_family() if isinstance(t, Text)}


def frame(m: Mobject, pad: float = FRAME_PAD) -> RoundedRectangle:
    """A thin INK2 rounded frame around m, `pad` clear of it."""
    f = RoundedRectangle(width=m.width + 2 * pad, height=m.height + 2 * pad, corner_radius=0.12)
    return f.set_stroke(INK2, 2).set_fill(opacity=0).move_to(m)


def inset(n: SimpleNamespace) -> SimpleNamespace:
    """The number line magnified over ZOOM_RANGE, framed: a charts.ci_line of the games' average
    gain (line, tick, zero, interval, dot, mean, ends: the interval's two ends, or one "lo to hi"
    text) with end caps on the interval and chapter 2's pass rule under it (rule)."""
    lo, hi = n.gain - n.gain_ci, n.gain + n.gain_ci
    g = charts.ci_line(n.gain, lo, hi, ZOOM_RANGE, PASS_RULE, color=TUNED, width=INSET_W)
    g.shift(np.array([INSET_X, INSET_Y, 0.0]))
    texts = _named(g)
    z = SimpleNamespace(passes=g.passes, line=g.line, interval=g.interval, dot=g.dot,
                        tick=_zero_tick(g), zero=texts["0"], mean=texts[money(n.gain)],
                        rule=texts[PASS_RULE])
    z.ends = texts.get(f"{money(lo)} to {money(hi)}")
    if z.ends is None:  # ci_line printed the two ends apart
        z.ends = VGroup(texts[money(lo)], texts[money(hi)])
    y = z.line.get_y()
    z.caps = VGroup(*(Line([x, y - CAP, 0], [x, y + CAP, 0], color=TUNED, stroke_width=4)
                      for x in (z.interval.get_left()[0], z.interval.get_right()[0])))
    z.interval.set_z_index(1)  # drawn in parts, so keep ci_line's layering: bar under the dot
    z.caps.set_z_index(1)
    z.dot.set_z_index(2)
    z.frame = frame(VGroup(z.line, z.tick, z.zero, z.mean, z.ends, z.rule, z.caps))
    return z


def strip_stage(n: SimpleNamespace) -> SimpleNamespace:
    """The games' gains as a dot strip over a number line (a charts.ci_line without numbers, the
    same width and range) and its magnified inset, split into the parts the beats show one at a
    time:
      axis: line, zero tick, "0", the extra ticks and their numbers, the title
      start (every dot at 0), strip (each dot at its gain), dot (their average, on the line)
      window (frames the part of the line the inset magnifies), piece (that part of the line),
      zoom (the inset)
      badge (✓ H3 supported) and badge_sub (what that means), losers (indices of games the
      tuned rule didn't win), bracket and bracket_text (the share of games it won)."""
    lo, hi = n.gain - n.gain_ci, n.gain + n.gain_ci
    g = charts.ci_line(n.gain, lo, hi, STRIP_RANGE, STRIP_TITLE, color=TUNED, width=STRIP_W,
                       fmt=_no_numbers)
    g.shift(UP * LINE_Y)
    s = SimpleNamespace(passes=g.passes, line=g.line, dot=g.dot, tick=_zero_tick(g))
    texts = _named(g)
    s.zero, s.title = texts["0"], texts[STRIP_TITLE]
    s.dot.set_z_index(2)
    # the extra ticks: under the line, their numbers on the "0" label's baseline
    base = _base(_text("0", NOTE_SIZE, INK2).move_to(s.zero))
    s.ticks = VGroup()
    for v in TICKS:
        x = _at(v)
        s.ticks.add(VGroup(Line([x, LINE_Y, 0], [x, LINE_Y - TICK_LEN, 0], color=AXIS, stroke_width=2),
                           _place(_text(f"{v:g}", NOTE_SIZE, INK2), x, base)))
    s.axis = VGroup(s.line, s.tick, s.zero, s.ticks, s.title)

    s.strip = charts.dot_strip(n.gains, STRIP_RANGE, TUNED, width=STRIP_W)
    s.strip.shift(UP * (LINE_Y + STRIP_LIFT))
    s.start = s.strip.copy()
    for d in s.start:
        d.set_x(_at(0.0))
    kept = n.gains[np.isfinite(n.gains)]  # dot_strip drops non-finite values: keep indices aligned
    s.losers = [i for i, v in enumerate(kept) if not v > 0]

    # the inset magnifies the line from ZOOM_RANGE's start to its end; the window frames that
    # stretch of the line (its 0 tick and "0" included) and the average's dot on it
    a, b = ZOOM_RANGE
    s.piece = Line([_at(a), LINE_Y, 0], [_at(b), LINE_Y, 0], color=AXIS, stroke_width=2)
    s.window = frame(VGroup(s.piece, s.tick, s.zero), pad=0.1)
    s.zoom = inset(n)

    # ✓ H3 supported, and what it means, beside the inset
    check = icons.checkmark(0.42)
    words = _text("H3 supported", CAPTION_SIZE, INK, bold=True)
    s.badge = VGroup(check, words).arrange(RIGHT, buff=0.24)
    s.badge_sub = _text("beats the baseline, not a profit", LABEL_SIZE, INK2)
    s.badge_sub.next_to(s.badge, DOWN, buff=0.22)
    right = s.zoom.frame.get_right()[0]
    VGroup(s.badge, s.badge_sub).move_to([(right + STAGE_HALF_W) / 2, s.zoom.frame.get_y(), 0])

    top = s.strip.get_top()[1] + 0.16
    x0, x1 = _at(0.0), max(d.get_x() for d in s.strip)
    s.bracket = VGroup(Line([x0, top, 0], [x1, top, 0]), Line([x0, top, 0], [x0, top - 0.1, 0]),
                       Line([x1, top, 0], [x1, top - 0.1, 0])).set_stroke(INK2, 2)
    s.bracket_text = _place(_text(f"{pct(n.win)} of games: the tuned rule did better", LABEL_SIZE, INK),
                            (x0 + x1) / 2, top + 0.2)
    return s


# ---- 6. conservative vs optimistic fills ---------------------------------------------------------

ZOOM_W, ZOOM_H = 5.8, 2.4   # wide enough that the two names, one row, read as two
ZOOM_X = -0.6
MIN_BAR = 0.05       # a bar never drawn shorter than this, so a near-zero result still shows
NAME_GAP = 0.24      # the lowest bar, whisker or value to the names' tops
APPROX_GAP = 0.14    # a floored bar's right edge to its "≈ 0" tag
APPROX_LIFT = 0.1    # the zero line to the tag's baseline: the tag sits just over the line


def zoom_chart(n: SimpleNamespace) -> charts.BarChart:
    """The tuned rule's own profit per game under both fill rules, with 95% whiskers, and .even
    ("break-even") at the zero line's right end. The names share one row under the chart
    (charts.bars would put them on opposite sides of the zero line, the bars pointing opposite
    ways), and the optimistic bar, a cent above zero, is drawn MIN_BAR tall so it shows: .approx
    ("≈ 0", INK2, just right of it, over the zero line) says that height isn't to scale (None
    when that bar needs no floor)."""
    values = [n.tuned, n.opt]
    z = charts.bars(values, ["conservative fills", "optimistic fills"], [TUNED, TUNED],
                    ci=[n.tuned_ci, n.opt_ci], width=ZOOM_W, height=ZOOM_H)
    z.floored = [bar.height < MIN_BAR for bar in z.bars]
    for bar, v, low in zip(z.bars, values, z.floored):
        if low:
            bar.become(Rectangle(width=bar.width, height=MIN_BAR, stroke_width=0, fill_color=TUNED,
                                 fill_opacity=1).move_to(bar, aligned_edge=DOWN if v >= 0 else UP))
    marks = [*z.bars, *(w for w in z.whiskers if len(w)), *(t for t in z.value_labels if len(t))]
    names = [_text(s, LABEL_SIZE, INK) for s in ("conservative fills", "optimistic fills")]
    base = min(m.get_bottom()[1] for m in marks) - NAME_GAP - max(t.get_top()[1] - _base(t)
                                                                  for t in names)
    for t, bar in zip(names, z.bars):
        _place(t, bar.get_x(), base)
    z.remove(z.labels)
    z.labels = VGroup(*names)
    z.add(z.labels)
    framed(z, "tuned rule: profit per game",
           f"{n.games} held-out games · {data.FEED_DELAY:g} s feed · whiskers: 95% intervals",
           x=ZOOM_X)
    even = _text("break-even", NOTE_SIZE, INK2)
    z.even = _place(even, z.zero_line.get_right()[0] + 0.18, z.zero_line.get_y() - even.cap / 2,
                    align=-1)
    z.approx = None
    if z.floored[1]:  # the optimistic bar (beat "fills"); the conservative one is never near 0
        z.approx = _place(_text("≈ 0", NOTE_SIZE, INK2), z.bars[1].get_right()[0] + APPROX_GAP,
                          z.zero_line.get_y() + APPROX_LIFT, align=-1)
    return z


# ---- 7-10. tuning carried over, and the breakdowns ----------------------------------------------

def carried_chart(n: SimpleNamespace) -> charts.BarChart:
    """The tuned rule's gain over the first guesses, training vs held-out, and .guide (a dashed
    line at the training bar's height, carried over to the held-out bar)."""
    c = charts.bars([n.train_vs_default, n.vs_default],
                    [f"training ({n.train_games} games)", f"held-out ({n.games} games)"],
                    [TUNED, TUNED], ci=[n.train_vs_default_ci, n.vs_default_ci], width=5.8, height=2.8)
    framed(c, "tuned rule's gain over the first guesses ($ per game)")
    train, held = c.bars
    c.guide = DashedLine([train.get_right()[0] + 0.12, train.get_top()[1], 0],
                         [held.get_left()[0] - 0.12, train.get_top()[1], 0],
                         color=INK2, stroke_width=2, dash_length=0.08)
    return c


def delay_chart(n: SimpleNamespace) -> charts.BarChart:
    """The tuned rule's profit per game at each feed delay: replays of the same locked settings,
    which were tuned at our delay only (HeldOut_Results section 6). What a faster feed would do,
    not a rule tuned for each delay."""
    d = data.by_delay()
    c = charts.bars([float(v) for v in d["pnl"]], [delay_name(x) for x in d.index],
                    [TUNED] * len(d), ci=[float(v) for v in d["pnl_ci95"]], width=6.6, height=2.9)
    return framed(c, "tuned rule: profit per game, by how late the score feed is",
                  f"same settings, tuned at {data.FEED_DELAY:g} s only · conservative fills · "
                  "whiskers: 95% intervals")


def quarter_chart(n: SimpleNamespace) -> SimpleNamespace:
    """The tuned rule's gain over the baseline in each quarter (per game, every game), with
    .flats (the bars squashed: they grow by Transform) and .dimmed (Q1-Q3 at DIM opacity)."""
    q = data.by_quarter()
    values = [float(q.loc[s, "gain"]) for s in QUARTERS]
    c = charts.bars(values, [s.upper() for s in QUARTERS], [TUNED] * len(QUARTERS),
                    ci=[float(q.loc[s, "gain_ci95"]) for s in QUARTERS], width=7.0, height=2.9)
    framed(c, "tuned rule's gain over the baseline, by quarter ($ per game)",
           f"overtime ({int(q.loc['ot', 'games'])} games) adds the rest of the {money(n.gain)}")
    c.values = values
    c.flats = [flat(b, v) for b, v in zip(c.bars, values)]
    c.dimmed = [b.copy().set_opacity(DIM) for b in c.bars[:-1]]
    return c


PANEL_W, PANEL_H = 3.8, 2.12   # 2.12, not 2.3: pays for NAME_AIR, so the block keeps its height
PANEL_DX = 3.2       # each panel's center, either side of x = 0
NAME_AIR = 0.3       # the zero line, or a whisker poking over it, to the names' row
# what the split means: a close game is the NBA's "clutch" test, as backtest.is_clutch and
# HeldOut_Results section 8 define it
SUBTITLES = {"close": (f"within {bt.CLUTCH_MARGIN} points at some point",
                       f"in the last {bt.CLUTCH_SECS // 60} minutes of Q4 or in overtime"),
             "lopsided": ("all the others",)}
SUB_LEAD = 1.9       # a subtitle's line spacing, in cap heights


def game_type_panels() -> SimpleNamespace:
    """Close and lopsided games, side by side on one scale: each panel the baseline's and the
    tuned rule's profit per game with 95% whiskers, a title (with the games) and a subtitle (what
    the split means, one or two lines). The subtitles' first lines share a baseline, and so do
    the titles. .box rings the lopsided panel's tuned bar."""
    g = data.by_game_type()
    kinds = ("close", "lopsided")
    ends = [float(g.loc[k, c] + sign * g.loc[k, f"{c}_ci95"])
            for k in kinds for c in ("baseline", "tuned") for sign in (-1, 1)]
    y_range = (min(0.0, *ends), max(0.0, *ends))
    p = SimpleNamespace(panels=[])
    for k, x in zip(kinds, (-PANEL_DX, PANEL_DX)):
        ch = charts.bars([float(g.loc[k, "baseline"]), float(g.loc[k, "tuned"])], ["baseline", "tuned"],
                         [BASELINE, TUNED], ci=[float(g.loc[k, "baseline_ci95"]),
                                                float(g.loc[k, "tuned_ci95"])],
                         width=PANEL_W, height=PANEL_H, y_range=y_range)
        ch.shift(np.array([x - ch.zero_line.get_x(), 0.0, 0.0]))
        ch.values = [float(g.loc[k, "baseline"]), float(g.loc[k, "tuned"])]
        p.panels.append(ch)
    # one row of names across both panels, NAME_AIR over the zero line and over any whisker that
    # pokes past it (the close games' tuned one does). charts.bars leaves only its GAP there, so
    # "tuned" sat on the line, crowded by that whisker and its value.
    floor = max(max([ch.zero_line.get_y()] + [w.get_top()[1] for w in ch.whiskers if len(w)])
                for ch in p.panels)
    for ch in p.panels:
        ch.labels.shift(UP * (floor + NAME_AIR - ch.labels.get_bottom()[1]))
    names_top = max(ch.labels.get_top()[1] for ch in p.panels)
    # the longest subtitle ends 0.3 over the names; every title sits 0.2 over the subtitles
    depth = max(len(SUBTITLES[k]) for k in kinds)
    for ch, k in zip(p.panels, kinds):
        lines = [_text(s, NOTE_SIZE, INK2) for s in SUBTITLES[k]]
        lead = SUB_LEAD * lines[0].cap
        first = names_top + 0.3 + (depth - 1) * lead
        ch.sub = VGroup(*(_place(t, ch.zero_line.get_x(), first - i * lead)
                          for i, t in enumerate(lines)))
    title_base = max(ch.sub.get_top()[1] for ch in p.panels) + 0.2
    for ch, k in zip(p.panels, kinds):
        ch.title = _place(_text(f"{k} games ({int(g.loc[k, 'games'])})", LABEL_SIZE, INK),
                          ch.zero_line.get_x(), title_base)
    p.note = _text("profit per game · whiskers: 95% intervals", NOTE_SIZE, INK2)
    p.note.next_to(VGroup(*(VGroup(ch.value_labels, ch.bars) for ch in p.panels)), DOWN, buff=NOTE_GAP)
    p.note.set_x(0)
    block = VGroup(*p.panels, *(ch.title for ch in p.panels), *(ch.sub for ch in p.panels), p.note)
    shift = np.array([0.0, STAGE_MID - block.get_y(), 0.0])
    for m in (*p.panels, *(ch.title for ch in p.panels), *(ch.sub for ch in p.panels), p.note):
        m.shift(shift)
    lop = p.panels[1]
    column = VGroup(*parts(lop, 1))
    p.box = RoundedRectangle(width=column.width + 0.36, height=column.height + 0.3, corner_radius=0.12)
    p.box.set_stroke(INK2, 2).set_fill(opacity=0).move_to(column)
    return p


# ---- the scene ----------------------------------------------------------------------------------

class Ch09Heldout(ExplainerScene):
    chapter = 9

    def construct(self):
        n = numbers()
        cap = captions(n)
        self.open_chapter()
        self.part_vault(n, cap)
        self.clear_stage()
        head = headline_chart(n)
        self.part_headline(head, cap)
        self.clear_stage()
        self.part_game_by_game(n, cap)
        self.clear_stage()
        self.part_not_profit(n, head, cap)
        self.clear_stage()
        self.part_carried(n, cap)
        self.clear_stage()
        self.part_delay(n, cap)
        self.clear_stage()
        self.part_quarter(n, cap)
        self.clear_stage()
        self.part_game_type(cap)
        self.close_chapter()

    def part_vault(self, n: SimpleNamespace, cap: dict) -> None:
        s = vault_stage(n.games)
        # the vault fades in first: a Transform's mobject (the lock) is on screen from the start
        # of its beat, so it can't open in the same beat the vault arrives
        self.play(FadeIn(s.vault), run_time=0.6)
        self.add(s.dots)  # invisible, behind the chest
        self.beat(cap["vault"],
                  Succession(Wait(0.2),
                             Transform(s.vault.lock, s.opened, run_time=0.8),
                             pour(s),
                             FadeIn(VGroup(s.count, s.when), run_time=0.5)))

    def part_headline(self, ch: charts.BarChart, cap: dict) -> None:
        self.beat(cap["bars"], build_up(ch, [-1.0] * len(ch.bars)))

    def part_game_by_game(self, n: SimpleNamespace, cap: dict) -> None:
        s = strip_stage(n)
        # the dots appear at 0 (no difference), then each slides to its game's gain
        self.beat(cap["strip"],
                  Succession(AnimationGroup(Create(s.line), FadeIn(s.tick), FadeIn(s.zero),
                                            FadeIn(s.ticks), FadeIn(s.title), FadeIn(s.start),
                                            run_time=0.8),
                             Wait(0.2),
                             ReplacementTransform(s.start, s.strip, run_time=2.0)))
        self.beat(cap["mean"], GrowFromCenter(s.dot, run_time=0.6))
        # zoom: a window frames the line around 0, and copies of its pieces grow into the inset
        # (TransformFromCopy as an introducer, so the inset isn't on screen before its turn).
        # Then the 95% interval grows out of the average with its end caps, under chapter 2's rule.
        z = s.zoom
        self.beat(cap["inset"],
                  Succession(Create(s.window, run_time=0.5),
                             AnimationGroup(*(TransformFromCopy(a, b, introducer=True) for a, b in
                                              ((s.window, z.frame), (s.piece, z.line),
                                               (s.tick, z.tick), (s.dot, z.dot))), run_time=1.0),
                             AnimationGroup(GrowFromPoint(z.interval, z.dot.get_center()),
                                            *(GrowFromPoint(c, z.dot.get_center()) for c in z.caps),
                                            FadeIn(z.zero), FadeIn(z.mean), run_time=0.7),
                             AnimationGroup(FadeIn(z.ends), FadeIn(z.rule), run_time=0.5)))
        self.beat(cap["h3"],
                  Succession(AnimationGroup(Create(s.badge[0]), Write(s.badge[1]), run_time=0.8),
                             FadeIn(s.badge_sub, run_time=0.4)))
        self.beat(cap["win"],
                  Succession(AnimationGroup(*(s.strip[i].animate.set_opacity(0.15) for i in s.losers),
                                            run_time=0.6),
                             AnimationGroup(Create(s.bracket), FadeIn(s.bracket_text), run_time=0.7)))

    def part_not_profit(self, n: SimpleNamespace, head: charts.BarChart, cap: dict) -> None:
        # the headline chart comes back, and the tuned rule's gain is measured on it
        atoms = head_atoms(head)
        self.beat(cap["erased"],
                  Succession(AnimationGroup(*(FadeIn(m) for m in atoms), run_time=0.6),
                             Create(head.was, run_time=0.6),
                             GrowFromCenter(head.span, run_time=0.6),
                             FadeIn(head.span_text, run_time=0.5)))
        # zoom in on the tuned bar: its own profit, which is still a loss
        z = zoom_chart(n)
        keep = [head.zero_line, head.bars[2], head.whiskers[2], head.value_labels[2]]
        gone = [m for m in atoms if all(m is not k for k in keep)] + [head.was, head.span, head.span_text]
        self.beat(cap["zoom"],
                  Succession(AnimationGroup(*(FadeOut(m) for m in gone), run_time=0.5),
                             AnimationGroup(*(ReplacementTransform(a, b) for a, b in
                                              zip(keep, [z.zero_line, z.bars[0], z.whiskers[0],
                                                         z.value_labels[0]])), run_time=1.2),
                             AnimationGroup(FadeIn(z.title), FadeIn(z.labels[0]), FadeIn(z.even),
                                            FadeIn(z.note), run_time=0.5)))
        self.beat(cap["fills"],
                  Succession(GrowFromEdge(z.bars[1], DOWN, run_time=0.4),
                             AnimationGroup(Create(z.whiskers[1]), FadeIn(z.value_labels[1]),
                                            FadeIn(z.labels[1]),
                                            *([FadeIn(z.approx)] if z.approx else []),
                                            run_time=0.7)))

    def part_carried(self, n: SimpleNamespace, cap: dict) -> None:
        c = carried_chart(n)
        train, held = 0, 1
        self.beat(cap["carried"],
                  Succession(AnimationGroup(FadeIn(c.title), Create(c.zero_line), FadeIn(c.labels),
                                            run_time=0.6),
                             grow(c.bars[train], 1.0).set_run_time(0.7),
                             AnimationGroup(Create(c.whiskers[train]), FadeIn(c.value_labels[train]),
                                            run_time=0.4),
                             Create(c.guide, run_time=0.5),
                             grow(c.bars[held], 1.0).set_run_time(0.7),
                             AnimationGroup(Create(c.whiskers[held]), FadeIn(c.value_labels[held]),
                                            run_time=0.4)))

    def part_delay(self, n: SimpleNamespace, cap: dict) -> None:
        c = delay_chart(n)
        self.beat(cap["delay"], build_up(c, [-1.0] * len(c.bars)))

    def part_quarter(self, n: SimpleNamespace, cap: dict) -> None:
        c = quarter_chart(n)
        # the bars grow from flat copies (Transforms), so the same beat can then dim Q1-Q3; the
        # copies turn opaque only once the zero line is drawn over them, so the bars grow solid
        self.beat(cap["quarter"],
                  Succession(AnimationGroup(FadeIn(c.title), Create(c.zero_line), FadeIn(c.labels),
                                            run_time=0.6),
                             AnimationGroup(*(f.animate.set_opacity(1) for f in c.flats), run_time=0.1),
                             LaggedStart(*(Transform(f, b) for f, b in zip(c.flats, c.bars)),
                                         lag_ratio=0.35, run_time=2.0),
                             AnimationGroup(*(Create(w) for w in c.whiskers), FadeIn(c.value_labels),
                                            FadeIn(c.note), run_time=0.6),
                             AnimationGroup(*(Transform(f, d) for f, d in zip(c.flats, c.dimmed)),
                                            run_time=0.6)))

    def part_game_type(self, cap: dict) -> None:
        p = game_type_panels()

        def panel(ch) -> Succession:
            return Succession(AnimationGroup(FadeIn(ch.title), FadeIn(ch.sub), Create(ch.zero_line),
                                             FadeIn(ch.labels), run_time=0.6),
                              LaggedStart(*(grow(b, v) for b, v in zip(ch.bars, ch.values)),
                                          lag_ratio=0.4, run_time=1.1),
                              AnimationGroup(*(Create(w) for w in ch.whiskers), FadeIn(ch.value_labels),
                                             run_time=0.5))

        close, lop = p.panels
        self.beat(cap["close"], Succession(panel(close), FadeIn(p.note, run_time=0.4)))
        self.beat(cap["lopsided"], Succession(panel(lop), Create(p.box, run_time=0.6)))


# ---- tests --------------------------------------------------------------------------------------

def _on_stage(m: Mobject) -> bool:
    """Inside the safe area and between the header and the caption band."""
    return (in_safe_area(m) and m.get_left()[0] >= -STAGE_HALF_W - 1e-6
            and m.get_right()[0] <= STAGE_HALF_W + 1e-6
            and m.get_top()[1] <= STAGE_TOP + 1e-6 and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _apart(*mobs: Mobject, pad: float = 0.05) -> bool:
    """No two of `mobs` overlap (bounding boxes, padded)."""
    return not any(_overlap(p, q, pad) for i, p in enumerate(mobs) for q in mobs[i + 1:])


def _texts(m: Mobject) -> list[Text]:
    return [t for t in m.get_family() if isinstance(t, Text)]


def _colors(m: Mobject) -> set[str]:
    """Every stroke and fill color in m's family, as lowercase hex."""
    out = set()
    for f in m.get_family():
        if isinstance(f, VMobject) and f.has_points():
            out.add(f.get_stroke_color().to_hex().lower())
            out.add(f.get_fill_color().to_hex().lower())
    return out


def _everything(n: SimpleNamespace) -> list[Mobject]:
    """Every stage the chapter builds, placed as it's shown."""
    v = vault_stage(n.games)
    grid = VGroup(*(Dot(p, radius=GAME_R) for p in v.targets))
    h, s, z = headline_chart(n), strip_stage(n), zoom_chart(n)
    c, d, q, p = carried_chart(n), delay_chart(n), quarter_chart(n), game_type_panels()
    i = s.zoom
    return [v.vault, v.opened, grid, v.count, v.when,
            h, h.title, h.note, h.was, h.span, h.span_text,
            s.axis, s.strip, s.start, s.dot, s.window, s.badge, s.badge_sub, s.bracket,
            s.bracket_text, i.frame, i.line, i.tick, i.zero, i.interval, i.caps, i.dot, i.mean,
            i.ends, i.rule, z, z.title, z.note, z.even, *([z.approx] if z.approx else []),
            c, c.title, c.guide, d, d.title, d.note,
            q, q.title, q.note, *p.panels, *(ch.title for ch in p.panels),
            *(ch.sub for ch in p.panels), p.note, p.box]


def test_numbers():
    """What the chapter prints matches spec section 9 (computed, never typed into the scene)."""
    n = numbers()
    assert n.games == 580 and len(n.gains) == 580 and n.train_games == 792
    assert [round(v, 2) for v in n.pnl] == [-48.66, -12.05, -2.22]
    assert [round(v, 2) for v in (n.gain, n.gain - n.gain_ci, n.gain + n.gain_ci)] == [46.44, 41.69, 51.20]
    assert (pct(n.win), pct(n.erased)) == ("91%", "95%")
    assert (round(n.tuned, 2), round(n.tuned_ci, 2), round(n.opt, 2)) == (-2.22, 0.97, 0.01)
    assert (round(n.vs_default, 2), round(n.train_vs_default, 2)) == (9.83, 9.42)
    assert abs(np.mean(n.gains) - n.gain) < 1e-9
    assert [round(v, 2) for v in data.by_delay()["pnl"]] == [-0.02, -1.77, -2.22]
    assert held_out_months() == "Feb – Jun 2026"
    assert [delay_name(x) for x in data.DELAYS] == ["instant", "3 s", "12.9 s (ours)"]
    g = data.by_game_type()
    assert (lost(g.loc["close", "tuned"]), lost(g.loc["lopsided", "tuned"])) == (
        money(0.16, sign=False), money(3.57, sign=False))
    assert SUBTITLES["close"] == ("within 5 points at some point",
                                  "in the last 5 minutes of Q4 or in overtime")


def test_quarters_add_up():
    """Q1-Q4's gains plus overtime's (spread over every game) make the whole gain: the note
    "overtime adds the rest" is right, and Q4 carries more than half."""
    n, q = numbers(), data.by_quarter()
    total = sum(q.loc[s, "gain"] for s in QUARTERS) + q.loc["ot", "gain"] * q.loc["ot", "games"] / n.games
    assert abs(total - n.gain) < 0.01
    assert round(q.loc["q4", "gain"], 2) == 25.88 and q.loc["q4", "gain"] > n.gain / 2
    assert list(q.loc[list(QUARTERS), "gain"]) == sorted(q.loc[list(QUARTERS), "gain"])  # grows


def test_captions():
    """Every caption fits in two lines, with no stray word or two alone on the second, and
    none calls the rule profitable (spec section 2)."""
    for key, text in captions(numbers()).items():
        lines = caption(text)
        assert 1 <= len(lines) <= 2, key
        assert len(lines) == 1 or len(lines[-1].original_text.split()) >= 3, key
        assert len(text.split()) <= 24, key
        if "profitable" in text:
            assert "not yet profitable" in text, key
    # M3: close games' -0.16 a game, its interval spanning 0, is "about" break-even (as ch10 says)
    close = captions(numbers())["close"]
    assert "about break-even" in close and "breaks even" not in close
    g = data.by_game_type()
    assert g.loc["close", "tuned"] < 0 < g.loc["close", "tuned"] + g.loc["close", "tuned_ci95"]


def _inside(outer: Mobject, *mobs: Mobject) -> bool:
    """Every one of mobs lies within outer's bounding box."""
    return all(outer.get_left()[0] <= m.get_left()[0] and m.get_right()[0] <= outer.get_right()[0]
               and outer.get_bottom()[1] <= m.get_bottom()[1] and m.get_top()[1] <= outer.get_top()[1]
               for m in mobs)


def test_layout():
    """Everything sits on the stage, labels never collide, the strip lines up with its number
    line, and the inset shows the whole interval, caps and all, clear of 0."""
    n = numbers()
    for m in _everything(n):
        assert _on_stage(m), m
    h = headline_chart(n)
    assert _apart(h.title, *h.labels) and _apart(h.note, *h.value_labels)
    assert _apart(h.span_text, *h.value_labels, *h.bars, h.note)
    assert h.was.get_left()[0] > h.bars[0].get_right()[0] and h.span.get_left()[0] > h.bars[2].get_right()[0]
    s, a, b = strip_stage(n), *ZOOM_RANGE
    assert s.passes and s.losers and len(s.strip) == len(n.gains)
    assert abs(s.strip[int(np.argmax(n.gains))].get_x() - _at(float(np.max(n.gains)))) < 1e-6
    assert abs(s.dot.get_x() - _at(n.gain)) < 1e-6 and abs(s.tick.get_x() - _at(0.0)) < 1e-6
    assert _apart(s.zero, *(t[1] for t in s.ticks), pad=0.15)  # only 0/100/200/300 under the line
    assert s.strip.get_bottom()[1] > s.window.get_top()[1] + 0.1 and _apart(s.bracket_text, s.strip)
    assert _apart(s.window, s.title, *(t[1] for t in s.ticks))
    assert s.window.get_left()[0] <= _at(a) and _at(b) <= s.window.get_right()[0]
    assert _inside(s.window, s.dot, s.tick, s.zero)
    z = s.zoom
    assert z.passes and z.tick.get_x() < z.caps[0].get_x() < z.dot.get_x() < z.caps[1].get_x()
    assert abs(z.caps[0].get_x() - z.interval.get_left()[0]) < 1e-9
    assert abs(z.caps[1].get_x() - z.interval.get_right()[0]) < 1e-9
    assert z.interval.width > 3 * z.dot.width  # the bar shows well past the dot on both sides
    ends = list(z.ends) if isinstance(z.ends, VGroup) else [z.ends]
    assert _apart(z.zero, *ends, pad=0.15) and _apart(z.mean, z.rule, *ends)
    assert _inside(z.frame, z.line, z.tick, z.zero, z.mean, z.rule, z.caps, *ends)
    assert _apart(z.frame, s.title, *s.ticks, s.badge, s.badge_sub) and _apart(s.badge, s.badge_sub)
    z = zoom_chart(n)
    assert _apart(z.even, *z.value_labels, *z.labels, *z.whiskers) and _apart(z.title, *z.labels)
    marks = [*z.bars, *(w for w in z.whiskers if len(w)), *(t for t in z.value_labels if len(t))]
    assert abs(_base(z.labels[0]) - _base(z.labels[1])) < 1e-9  # one row of names...
    assert max(t.get_top()[1] for t in z.labels) < min(m.get_bottom()[1] for m in marks)  # ...under all
    assert min(bar.height for bar in z.bars) >= MIN_BAR - 1e-9  # a near-zero result still shows
    # the floored bar (optimistic fills, a cent) carries "≈ 0" just right of it, over the zero
    # line, so its MIN_BAR height isn't read as a value; its own value label stays
    assert z.floored == [False, True] and z.approx is not None
    assert z.approx.original_text == "≈ 0" and len(z.value_labels[1]) > 0
    assert abs(z.approx.get_left()[0] - z.bars[1].get_right()[0] - APPROX_GAP) < 1e-9
    assert z.zero_line.get_y() < z.approx.get_bottom()[1] < z.bars[1].get_top()[1] + 0.1
    assert all(_apart(z.approx, m) for m in (z.even, z.title, z.note, *z.value_labels, *z.labels,
                                             *z.whiskers, *z.bars))
    for c in (carried_chart(n), delay_chart(n), quarter_chart(n)):
        assert _apart(c.title, *c.labels, *c.value_labels)
        if c.note is not None:
            assert _apart(c.note, *c.labels, *c.value_labels)
    p = game_type_panels()
    close, lop = p.panels
    assert abs(close.zero_line.get_y() - lop.zero_line.get_y()) < 1e-9  # one scale, one zero line
    assert abs(close.labels.get_top()[1] - lop.labels.get_top()[1]) < 1e-9  # one row of names
    # ...with NAME_AIR (not charts.bars' GAP) over the zero line and the close tuned whisker,
    # the one that pokes over it: "tuned" no longer sits on the line
    for ch in p.panels:
        floor = max([ch.zero_line.get_y()] + [w.get_top()[1] for w in ch.whiskers if len(w)])
        assert ch.labels.get_bottom()[1] - floor >= NAME_AIR - 1e-9
        assert all(_apart(name, m, pad=0.25) for name in ch.labels
                   for m in (*ch.value_labels, *(w for w in ch.whiskers if len(w)), *ch.bars))
    assert close.whiskers[1].get_top()[1] > close.zero_line.get_y()  # the whisker that pokes over
    # the ring around the lopsided tuned column keeps the name inside it, clear of the line
    # and of the subtitle above
    assert _inside(p.box, lop.labels[1], lop.bars[1], lop.value_labels[1])
    assert p.box.get_top()[1] < lop.sub.get_bottom()[1] - 0.2
    assert abs(close.bars[0].height / lop.bars[0].height
               - close.values[0] / lop.values[0]) < 0.01
    texts = [t for ch in p.panels for t in (ch.title, ch.sub, *ch.labels, *ch.value_labels)] + [p.note]
    assert _apart(*texts)


def test_colors():
    """No MODEL yellow anywhere: the first guesses' orange is on screen (R7). Text is ink."""
    n = numbers()
    for m in _everything(n):
        assert MODEL.lower() not in _colors(m), m
        for t in _texts(m):
            assert t.get_fill_color().to_hex().lower() in (INK, INK2), t.text


TESTS = [test_numbers, test_quarters_add_up, test_captions, test_layout, test_colors]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch09_heldout): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
