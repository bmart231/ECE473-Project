"""Chapter 6 · The quoting rule (~135 s). Spec section 6, Ch 6 [A → G6].

The rule's five steps (center, width, skew, guard, round & check), each one a transformation of
the same picture: a price line with Kalshi's price (white), our model (yellow) and our quote
band (blue), on the worked example (Q4, 5:00 left, Kalshi 61 / 63, model 66, long 30). A strip
of the five steps tracks where we are, and each step's result collects under it. Width gets a
picture of its own: the basket-sensitivity heat map, whose tied row grows into a made-up band
that widens as the clock runs down [A]. Then the tuned rule on all of Game 6 [G6]: the band,
a zoom on one of its guard gaps, our fills, and no quotes in Q4 above the cutoff. Last, the
baseline: the same code with the extras off, a fixed ±1¢ band.

Every number comes from video/data.py (locked_setting, worked_example, sensitivity,
sensitivity_grid, game6), or from src/quoting.py for the made-up bands (half_spread with the
tuned settings and with the baseline's). The ghost of the first-guess quotes is INK2 dashed,
never ORIGINAL orange: the yellow model price shares the picture (ruling R7).

Render:              uv run --group video python video/render.py --chapters 6 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch06_rule.py
"""

import sys
import warnings
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import charts  # noqa: E402  (imports style before manim)
import data  # noqa: E402  (puts src/ on sys.path)
import icons  # noqa: E402
import mathtex  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, BG, HEADER_SIZE, INK, INK2, LABEL_SIZE, MARKET,  # noqa: E402
                   MODEL, NOTE_SIZE, ORIGINAL, QUOTES, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP,
                   caption, cents, in_safe_area, pct)
from manim import (DOWN, LEFT, PI, RIGHT, UP, Animation, AnimationGroup, Arrow,  # noqa: E402
                   Circle, Create, DashedLine, DashedVMobject, Dot, FadeIn, FadeOut, GrowFromEdge,
                   LaggedStart, Line, ManimColor, Mobject, Rectangle, Restore, RoundedRectangle,
                   Succession, Text, Transform, Triangle, Uncreate, ValueTracker, VGroup,
                   VMobject, Write, always_redraw, interpolate_color, linear, smooth,
                   squish_rate_func)

import backtest  # noqa: E402  (src/, read-only: the baseline's settings)
import quoting  # noqa: E402  (src/, read-only: the rule's half-width)

# ---------------------------------------------------------------- the rule's numbers

PARAMS = data.locked_setting()["params"]  # the tuned settings (tuned_params.json)
TUNED = quoting.Params(**PARAMS)
EX = data.EXAMPLE_STATE                   # Q4, 5:00 left, Kalshi 61 / 63 (62), model 66, long 30
CUTOFF = 100 - PARAMS["edge"]             # quote() posts nothing above this price (or below edge)
TIED = 50.0                               # cents: the made-up tied game of the width example


@lru_cache(maxsize=None)
def example_numbers() -> SimpleNamespace:
    """The worked example a step at a time, from data.worked_example (src/quoting.py): c (center),
    h (half-width), skew; the band's (bid, ask) edges once opened and once skewed; the quote
    (whole cents); the first guesses' quote; move (cents one basket would move 62¢ with 5:00
    left, which sets h); minutes and quarter of the example's clock."""
    tuned, first = data.worked_example("tuned"), data.worked_example("original")
    c, h, skew = tuned["center"], tuned["h"], tuned["skew"]
    minutes = EX.secs_left / 60
    return SimpleNamespace(
        c=c, h=h, skew=skew, opened=(c - h, c + h), skewed=(c + skew - h, c + skew + h),
        quote=(tuned["bid"], tuned["ask"]), first=(first["bid"], first["ask"]),
        move=data.sensitivity(EX.p_market, minutes), minutes=minutes,
        quarter=4 - int(EX.secs_left // 720))


def half_width(minutes_left, params: quoting.Params) -> np.ndarray:
    """quoting.half_spread at the tied price for each value of minutes left:
    max(h_min, a + b · sensitivity(50¢, t))."""
    return np.array([quoting.half_spread(quoting.MarketState(
        p_market=TIED, best_bid=TIED, best_ask=TIED, p_model=None, secs_left=60 * float(m)), params)
        for m in np.atleast_1d(minutes_left)])


@lru_cache(maxsize=None)
def game6_numbers() -> SimpleNamespace:
    """Game 6 under the tuned rule (data.game6, 12.9 s late, strict fills): minutes (real time
    since tip-off), market, bid, ask; fills; per quarter (1-4, the frame's own periods) its
    start / end minute, the median half-width while quoting (NaN: never quoted), the share of
    seconds quoted and Kalshi's lowest / highest price."""
    r = data.game6("tuned")
    f = r.frame
    period = f["period"].to_numpy()
    half = ((f["ask"] - f["bid"]) / 2).to_numpy(dtype=float)
    minutes = f["second"].to_numpy(dtype=float) / 60
    quarters = {}
    for q in (1, 2, 3, 4):
        rows = period == q
        quoted = np.isfinite(half[rows])
        quarters[q] = SimpleNamespace(
            start=float(minutes[rows][0]), end=float(minutes[rows][-1] + 1 / 60),
            half=float(np.median(half[rows][quoted])) if quoted.any() else np.nan,
            quoted=float(quoted.mean()),
            lo=float(f.loc[rows, "p_market"].min()), hi=float(f.loc[rows, "p_market"].max()))
    return SimpleNamespace(minutes=minutes, market=f["p_market"].to_numpy(dtype=float),
                           bid=f["bid"].to_numpy(dtype=float), ask=f["ask"].to_numpy(dtype=float),
                           fills=r.fills, quarters=quarters)


def price_range(lo: float, hi: float) -> str:
    """'98–99¢': two prices through style.cents, sharing one ¢."""
    return f"{cents(lo)[:-1]}–{cents(hi)}"


def captions() -> dict[str, str]:
    p, n = PARAMS, example_numbers()
    g = game6_numbers().quarters
    h_base = half_width(0, backtest.BASELINE)[0]
    return {
        "pipeline": "Each second, five steps set our bid and ask (settings tuned in chapter 8).",
        "example": f"Example: Kalshi {cents(EX.p_market)}, our model {cents(EX.p_model)}, now with "
                   f"σ = {p['sigma']:g}: the swing Kalshi's prices imply (chapter 4).",
        # chapter 2's plan quoted around our own model: say that it changed (chapters 4 and 5)
        "center": f"So the plan changed. Center: now mostly Kalshi's price, nudged {pct(p['w'])} "
                  "of the way toward our model.",
        "stale": f"For {data.FEED_DELAY:g} s after Kalshi jumps, our late model is stale: w "
                 "drops to 0.",
        "heat": f"Width: a basket moves a tied price about {cents(data.sensitivity(TIED, TIP))} "
                f"at tip-off, about {cents(data.sensitivity(TIED, LATE))} with {LATE} minutes "
                "left.",
        "widens": f"Bigger move per basket, wider band: h is {pct(p['b'])} of that move plus "
                  f"{cents(p['a'], 1)}, so it widens late.",
        "opens": f"Here a basket would move the price {cents(n.move, 1)}, so h = "
                 f"{cents(n.h, 1)} on each side.",
        "skew": f"Skew: holding {EX.position:g}, both quotes slide down {cents(-n.skew, 1)} "
                f"({pct(EX.position / p['q_max'])} of h): likelier to sell, back toward flat.",
        "guard": f"Jump guard: if Kalshi moves {cents(p['jump'])} or more in {p['lookback']:g} s, "
                 f"our quotes vanish for {p['cooldown']:g} s.",
        "round": f"Round the bid down and ask up, never cross the book, stay within "
                 f"{price_range(p['edge'], CUTOFF)}, {p['size']} contracts each.",
        "recap": f"So we bid {cents(n.quote[0])} and ask {cents(n.quote[1])}. First-guess "
                 f"settings (dashed) give a narrower {cents(n.first[0])} / {cents(n.first[1])}.",
        "g6": "Now the whole of Game 6, a blowout: first, Kalshi's price that Indiana wins.",
        "g6_band": "Our band hugs Kalshi's price; the zoom shows a gap where the guard fired. "
                   "▲ bought, ▼ sold.",
        "g6_width": f"Widest in Q2 (±{cents(g[2].half, 1)}), the band thinned in Q3 "
                    f"(±{cents(g[3].half, 1)}): near 100¢ a basket barely moves the price.",
        "g6_q4": f"In Q4 Indiana sat at {price_range(g[4].lo, g[4].hi)}, above our "
                 f"{cents(CUTOFF)} cutoff: no quotes at all.",
        "baseline": f"Baseline: the same code, extras off: a fixed ±{cents(h_base)} band, no "
                    "model, no guard.",
    }


# ---------------------------------------------------------------- helpers

def text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    """style.label that knows its baseline (charts._text), so rows of labels line up."""
    return charts._text(s, size, color)


def put_cap(t: Text, x: float, y: float, align: int = 0) -> Text:
    """t with its capitals centered on y, and its left (-1), center (0) or right (1) at x."""
    return charts._put(t, x, y - t.cap / 2, align)


def swap(old: Mobject, new: Mobject) -> list[Animation]:
    """old fades out over the first half, then new fades in: a morph between texts of different
    lengths scrambles the letters, and a plain cross-fade stacks two texts for a moment."""
    return [FadeOut(old, rate_func=squish_rate_func(smooth, 0, 0.45)),
            FadeIn(new, rate_func=squish_rate_func(smooth, 0.55, 1))]


def in_turn(anim: Animation) -> Animation:
    """anim, marked as an introducer. A Succession puts the mobject of every step that is not an
    introducer on stage when the beat starts; marked, a step whose mobject a previous step of
    the same Succession brought in (or that moves a ValueTracker) waits for its turn."""
    anim.introducer = True
    return anim


# ---------------------------------------------------------------- the pipeline and the strip

STEPS = ("Center", "Width", "Skew", "Guard", "Round & check")
BOX_W, BOX_GAP = 2.3, 0.4
BIG = SimpleNamespace(y=0.65, h=0.9, size=28)            # beat 1: the five steps, center stage
STRIP = SimpleNamespace(y=2.72, h=0.44, size=HEADER_SIZE)  # then: the step tracker on top
SETTING_Y = BIG.y - BIG.h / 2 - 0.42                    # the tuned settings, under the big boxes
RESULT_Y = 2.2                                          # each step's result, under the strip


def box_x(i: int) -> float:
    return -(5 * BOX_W + 4 * BOX_GAP) / 2 + BOX_W / 2 + i * (BOX_W + BOX_GAP)


def step_name(i: int, spec: SimpleNamespace, color: str) -> Text:
    """Step i's name, cap-centered in its box; on two centered lines when one is too wide (the
    same glyphs in the same order, so the big name morphs letter by letter into the strip's)."""
    t = text(STEPS[i], spec.size, color)
    if t.width <= BOX_W - 0.2:
        return put_cap(t, box_x(i), spec.y)
    head, tail = STEPS[i].rsplit(" ", 1)
    t = text(f"{head}\n{tail}", spec.size, color).move_to([box_x(i), spec.y, 0])
    n_head = len(head.replace(" ", ""))
    for line in (t[:n_head], t[n_head:]):
        line.set_x(box_x(i))
    return t


def pipeline(spec: SimpleNamespace, lit: int | None = None) -> SimpleNamespace:
    """The five steps as boxes joined by arrows: .boxes, .names, .arrows, .group. With `lit`, the
    strip's look: step `lit` bright, the others gray."""
    boxes, names, arrows = VGroup(), VGroup(), VGroup()
    for i in range(len(STEPS)):
        on = lit is None or i == lit
        box = RoundedRectangle(width=BOX_W, height=spec.h, corner_radius=0.1)
        box.set_stroke(INK if on else AXIS, 3 if on else 2).set_fill(opacity=0)
        boxes.add(box.move_to([box_x(i), spec.y, 0]))
        names.add(step_name(i, spec, INK if on else INK2))
        if i:
            x0 = box_x(i - 1) + BOX_W / 2 + 0.07
            arrows.add(Arrow([x0, spec.y, 0], [x0 + BOX_GAP - 0.14, spec.y, 0], buff=0,
                             stroke_width=2, tip_length=0.1, max_tip_length_to_length_ratio=0.5,
                             color=INK2))
    return SimpleNamespace(boxes=boxes, names=names, arrows=arrows,
                           group=VGroup(boxes, names, arrows))


def light(strip: SimpleNamespace, lit: int | None) -> list:
    """Animations that light step `lit` of the strip (None: all of them) and gray the rest."""
    anims = []
    for i, (box, name) in enumerate(zip(strip.boxes, strip.names)):
        on = lit is None or i == lit
        anims += [box.animate.set_stroke(INK if on else AXIS, 3 if on else 2),
                  name.animate.set_color(INK if on else INK2)]
    return anims


def setting_texts(p: dict = PARAMS) -> list[str]:
    """Each step's tuned settings, as shown under its box."""
    return [f"w = {p['w']:g}",
            f"A = {cents(p['a'], 1)} · B = {p['b']:g}",
            f"limit ±{p['q_max']} contracts",
            f"{cents(p['jump'])} in {p['lookback']:g} s → {p['cooldown']:g} s off",
            f"{price_range(p['edge'], 100 - p['edge'])} · {p['size']} each"]


def settings_row() -> VGroup:
    return VGroup(*(put_cap(text(s, NOTE_SIZE, INK2), box_x(i), SETTING_Y)
                    for i, s in enumerate(setting_texts())))


def results_row(n: SimpleNamespace) -> VGroup:
    """Each step's result on the worked example, under its strip box."""
    values = [cents(n.c, 1), f"±{cents(n.h, 1)}", cents(n.skew, 1), "no jump here",
              f"{cents(n.quote[0])} / {cents(n.quote[1])}"]
    return VGroup(*(put_cap(text(v, LABEL_SIZE, INK), box_x(i), RESULT_Y)
                    for i, v in enumerate(values)))


# ---------------------------------------------------------------- the worked example's picture

P_LO, P_HI = 52, 72               # cents on the example's price line
PX_LO, PX_HI = -5.8, 5.8          # ... and where they sit
LANE_Y, BAND_H = 1.0, 0.6         # the lane of dots, knob and quote band
MARKET_Y = 1.62                   # Kalshi's and the model's labels, over the lane
DIM_Y = 0.57                      # the half-width's dimension line, under the band
UNDER_Y = 0.3                     # one row of labels under the lane
AXIS_Y = -0.15                    # the price line
WIDGET_Y = -1.3                   # each step's math, meter, countdown or checklist
BAND_FILL = 0.25                  # a quote band's fill
DIM = 0.35                        # a stale model's opacity
KNOB_R = 0.07                     # the center's knob: smaller than the price dots (0.09), so it
                                  # reads apart from Kalshi's once the skew puts it 0.46¢ below
METER_X = (-3.0, 2.4)             # the position meter's -q_max .. +q_max


def px(p: float) -> float:
    return PX_LO + (p - P_LO) * (PX_HI - PX_LO) / (P_HI - P_LO)


def price_line() -> VGroup:
    """The example's price axis: a tick per cent, a label every 5¢, the title at its right end."""
    axis = Line([px(P_LO), AXIS_Y, 0], [px(P_HI), AXIS_Y, 0], color=AXIS, stroke_width=2)
    ticks = VGroup(*(Line([px(p), AXIS_Y, 0], [px(p), AXIS_Y - (0.13 if p % 5 == 0 else 0.07), 0],
                          color=AXIS, stroke_width=2) for p in range(P_LO, P_HI + 1)))
    labels = VGroup(*(put_cap(text(cents(p), NOTE_SIZE, INK2), px(p), AXIS_Y - 0.36)
                      for p in range(P_LO, P_HI + 1) if p % 5 == 0))
    title = put_cap(text("price", NOTE_SIZE, INK2), px(P_HI) + 0.15, AXIS_Y, align=-1)
    return VGroup(axis, ticks, labels, title)


def lane_dot(p: float, color: str, radius: float = 0.09) -> Dot:
    return Dot([px(p), LANE_Y, 0], radius=radius, color=color).set_stroke(BG, 3)


def model_label(stale: bool = False) -> Text:
    s = "our model: stale" if stale else f"our model {cents(EX.p_model)}"
    return put_cap(text(s), px(EX.p_model), MARKET_Y)


def band(lo: float, hi: float, visible: bool = True) -> VGroup:
    """Our quotes from lo to hi: [0] the translucent area, [1] the bid edge, [2] the ask edge."""
    x0, x1 = px(lo), max(px(hi), px(lo) + 1e-3)
    area = Rectangle(width=x1 - x0, height=BAND_H).set_stroke(width=0)
    area.set_fill(QUOTES, BAND_FILL if visible else 0).move_to([(x0 + x1) / 2, LANE_Y, 0])
    edges = [Line([x, LANE_Y - BAND_H / 2, 0], [x, LANE_Y + BAND_H / 2, 0], color=QUOTES,
                  stroke_width=4, stroke_opacity=1 if visible else 0) for x in (x0, x1)]
    return VGroup(area, *edges)


def quote_labels(lo: float, hi: float, decimals: int) -> VGroup:
    """'bid 56.7¢' left of the band, 'ask 70.5¢' right of it, on the lane."""
    return VGroup(put_cap(text(f"bid {cents(lo, decimals)}"), px(lo) - 0.16, LANE_Y, align=1),
                  put_cap(text(f"ask {cents(hi, decimals)}"), px(hi) + 0.16, LANE_Y, align=-1))


def dimension(p0: float, p1: float, y: float) -> VGroup:
    """A thin INK2 dimension line from price p0 to p1 with end ticks."""
    x0, x1 = px(p0), px(p1)
    return VGroup(Line([x0, y, 0], [x1, y, 0]), Line([x0, y - 0.07, 0], [x0, y + 0.07, 0]),
                  Line([x1, y - 0.07, 0], [x1, y + 0.07, 0])).set_stroke(INK2, 2)


def checklist(items: list[str], y: float) -> VGroup:
    """One row of checked items: VGroup(VGroup(check, text), ...), centered."""
    row = VGroup()
    for s in items:
        t = put_cap(text(s), 0, y, align=-1)
        mark = icons.checkmark(0.24)
        row.add(VGroup(mark.next_to(t, LEFT, buff=0.14).set_y(y), t))
    return row.arrange(RIGHT, buff=0.55).set_y(y)


def example_picture(n: SimpleNamespace) -> SimpleNamespace:
    """Every part of the worked example's picture, placed but not on screen yet."""
    e = SimpleNamespace(n=n)
    e.axis = price_line()
    e.note = put_cap(text(f"example: Q{n.quarter} · {n.minutes:g}:00 left · holding "
                          f"{EX.position:g}", NOTE_SIZE, INK2), px(P_LO), MARKET_Y, align=-1)
    e.kalshi = lane_dot(EX.p_market, MARKET).set_z_index(3)
    e.kalshi_label = put_cap(text(f"Kalshi {cents(EX.p_market)}"), px(EX.p_market), MARKET_Y)
    e.model = lane_dot(EX.p_model, MODEL).set_z_index(3)
    e.model_label = model_label()
    e.results = results_row(n)

    # step 1: the center slides from Kalshi's price toward the model
    e.rail = Line([px(EX.p_market), LANE_Y, 0], [px(EX.p_model), LANE_Y, 0], color=INK2,
                  stroke_width=3).set_z_index(1)
    e.knob = lane_dot(EX.p_market, QUOTES, KNOB_R).set_z_index(4)
    w = PARAMS["w"]
    e.center_math = put_cap(text(f"center = {pct(1 - w)} × {cents(EX.p_market)} + {pct(w)} × "
                                 f"{cents(EX.p_model)} = {cents(n.c, 1)}"), 0, WIDGET_Y)
    e.stale_math = put_cap(text(f"model stale: center = Kalshi's {cents(EX.p_market)}"), 0, WIDGET_Y)

    # step 2: the band opens around the center
    e.band = band(n.c, n.c, visible=False)
    e.opened = band(*n.opened)
    e.labels_opened = quote_labels(*n.opened, 1)
    e.dim = dimension(n.c, n.opened[1], DIM_Y)
    e.dim_label = put_cap(text(f"h = {cents(n.h, 1)}"), (px(n.c) + px(n.opened[1])) / 2, UNDER_Y)
    e.width_math = put_cap(text(f"h = {cents(PARAMS['a'], 1)} + {PARAMS['b']:g} × "
                                f"{cents(n.move, 1)} = {cents(n.h, 1)}"), 0, WIDGET_Y)

    # step 3: skew, on a position meter
    lo, hi = METER_X
    mid = (lo + hi) / 2
    q_max = PARAMS["q_max"]
    e.meter = VGroup(
        Line([lo, WIDGET_Y, 0], [hi, WIDGET_Y, 0], color=AXIS, stroke_width=3),
        *(Line([x, WIDGET_Y - 0.1, 0], [x, WIDGET_Y + 0.1, 0], color=AXIS, stroke_width=2)
          for x in (lo, mid, hi)),
        *(put_cap(text(s, NOTE_SIZE, INK2), x, WIDGET_Y - 0.36)
          for s, x in ((f"−{q_max}", lo), ("0", mid), (f"+{q_max}", hi))),
        put_cap(text("position", LABEL_SIZE, INK2), lo - 0.25, WIDGET_Y, align=1))
    x_pos = mid + (hi - mid) * EX.position / q_max
    e.holding = Rectangle(width=x_pos - mid, height=0.16).set_stroke(width=0).set_fill(QUOTES, 1)
    e.holding.move_to([(mid + x_pos) / 2, WIDGET_Y, 0])
    e.holding_label = put_cap(text(f"long {EX.position:g}"), x_pos, WIDGET_Y + 0.36)
    e.skew_math = put_cap(text(f"{EX.position:g}/{q_max} × {cents(n.h, 1)} = "
                               f"{cents(-n.skew, 1)}"), hi + 0.6, WIDGET_Y, align=-1)
    e.skewed = band(*n.skewed)
    e.labels_skewed = quote_labels(*n.skewed, 1)
    c1 = n.c + n.skew
    e.slide = Arrow([px(n.c), DIM_Y, 0], [px(c1), DIM_Y, 0], buff=0, stroke_width=3,
                    tip_length=0.14, max_tip_length_to_length_ratio=0.4, color=INK2)
    e.slide_label = put_cap(text(cents(n.skew, 1)), (px(n.c) + px(c1)) / 2, UNDER_Y)

    # step 4: the jump guard, as if Kalshi had just dropped to its price (from above: our center
    # sits just under Kalshi's price after the skew, and the trail keeps clear of it)
    jump, look = PARAMS["jump"], PARAMS["lookback"]
    from_p = EX.p_market + jump
    e.ghost_dot = Dot([px(from_p), LANE_Y, 0], radius=0.09).set_fill(opacity=0)
    e.ghost_dot.set_stroke(INK2, 2).set_z_index(3)
    e.jump_arrow = Arrow([px(from_p) - 0.11, LANE_Y, 0], [px(EX.p_market) + 0.12, LANE_Y, 0],
                         buff=0, stroke_width=3, tip_length=0.13,
                         max_tip_length_to_length_ratio=0.5, color=INK).set_z_index(3)
    e.jump_label = put_cap(text(f"{cents(-jump)} in {look:g} s"), px((from_p + EX.p_market) / 2),
                           UNDER_Y)
    e.ring = icons.countdown_ring(radius=0.3).move_to([0, WIDGET_Y, 0])
    e.ring_label = put_cap(text(f"{PARAMS['cooldown']:g} s with no quotes"),
                           e.ring.get_right()[0] + 0.2, WIDGET_Y, align=-1)
    VGroup(e.ring, e.ring_label).set_x(0)

    # step 5: round outward, then check
    bid, ask = n.quote
    e.rounded = band(bid, ask)
    e.labels_rounded = quote_labels(bid, ask, 0)
    e.drops = VGroup(*(DashedLine([px(p), LANE_Y - BAND_H / 2, 0], [px(p), AXIS_Y, 0],
                                  dash_length=0.07, dashed_ratio=0.5, color=QUOTES,
                                  stroke_width=2) for p in (bid, ask)))
    e.book = VGroup(*(Line([px(p), LANE_Y - 0.2, 0], [px(p), LANE_Y + 0.2, 0], color=INK2,
                           stroke_width=3) for p in (EX.best_bid, EX.best_ask))).set_z_index(2)
    e.book_label = put_cap(text(f"Kalshi's book: {cents(EX.best_bid)} / {cents(EX.best_ask)}",
                                LABEL_SIZE, INK2), px(EX.p_market), UNDER_Y)
    e.checks = checklist(["never crosses the book",
                          f"only {price_range(PARAMS['edge'], CUTOFF)}",
                          f"{PARAMS['size']} contracts per quote"], WIDGET_Y)

    # the first guesses' quote, as a dashed ghost (INK2, never ORIGINAL: ruling R7)
    f0, f1 = n.first
    e.ghost = DashedVMobject(Rectangle(width=px(f1) - px(f0), height=BAND_H - 0.12)
                             .set_stroke(INK2, 3).move_to([(px(f0) + px(f1)) / 2, LANE_Y, 0]),
                             num_dashes=34, dashed_ratio=0.55).set_z_index(2)
    e.ghost_label = put_cap(text(f"first guesses: {cents(f0)} / {cents(f1)}", LABEL_SIZE, INK2),
                            (px(f0) + px(f1)) / 2, UNDER_Y)
    return e


GUARD_LEFT = 0.5  # share of the countdown ring still left when the guard beat holds


def drain_to(left: float):
    """A rate function for Create on a full ring: it empties linearly down to `left` of it."""
    return lambda t: 1 - (1 - left) * t


def guard_held(e: SimpleNamespace) -> list[Mobject]:
    """What the guard beat holds on: the jump that tripped the guard and the running countdown.
    Our quotes, their center and the guard's result are off screen until the next beat."""
    return [e.ghost_dot, e.jump_arrow, e.jump_label, e.ring, e.ring_label]


# ---------------------------------------------------------------- width: heat map, then the band

HM_PRICES = np.arange(5, 96, 5)            # cents (the brief's grid)
HM_MINUTES = np.arange(48, -1, -2)         # minutes left
HM_PLOT = (-5.6, -1.2, 6.3, 2.9)           # plot area: left, bottom, width, height
HM_X = (-1.0, 49.0)                        # minutes played (48 - left): cells centered on 0..48
HM_Y = (2.5, 97.5)                         # cents: cells centered on 5..95
HEAT_LO, HEAT_HI = "#1757ac", "#84b9f3"    # ruling R21: the plan's validated sequential ramp
HEAT_TOP = 20.0                            # cents at the ramp's light end (more is clipped to it)
TIP, LATE = 48, 2                          # minutes left at the two marked cells
RIGHT_X = 1.55                             # the panel right of the plot (scale, formula)
BAND_MINUTES = np.linspace(48, 0, 961)     # minutes left, every 3 s, for the made-up band


def heat_fraction(v: float) -> float:
    """Where v cents sits on the ramp: by its square root, so the few cents of most of the game
    still differ; clipped at HEAT_TOP."""
    return float(np.sqrt(min(max(v, 0.0), HEAT_TOP) / HEAT_TOP))


def heat_color(v: float) -> ManimColor:
    """More cents = lighter."""
    return interpolate_color(ManimColor(HEAT_LO), ManimColor(HEAT_HI), heat_fraction(v))


def width_axes():
    """Axes for price × time left: x is minutes played, labeled as minutes left (48 → 0)."""
    left, bottom, w, h = HM_PLOT
    ax = charts.axes((HM_X[0], HM_X[1], 12), (HM_Y[0], HM_Y[1], 25), w, h, "", "price (¢)",
                     x_ticks=[], y_ticks=[25, 50, 75], fmt=cents)
    corner = ax.c2p(HM_X[0], HM_Y[0])
    ax.shift(np.array([left - corner[0], bottom - corner[1], 0.0]))
    marks, labels = VGroup(), VGroup()
    for m in (48, 36, 24, 12, 0):
        x = ax.c2p(48 - m, HM_Y[0])[0]
        marks.add(Line([x, bottom, 0], [x, bottom - 0.08, 0], color=AXIS, stroke_width=2))
        t = text(str(m), NOTE_SIZE, INK2)
        labels.add(charts._put(t, x, bottom - 0.2 - t.cap))
    title = text("minutes left in the game", LABEL_SIZE, INK2)
    title.next_to(labels, DOWN, buff=0.18).set_x(left + w / 2)
    ax.add(marks, labels, title)
    return ax


def heat_map(ax) -> SimpleNamespace:
    """The basket-sensitivity heat map on ax: .cells (one VGroup per column, tip-off first), the
    two marked cells' rings and tags, and the color scale."""
    grid = data.sensitivity_grid(HM_PRICES, HM_MINUTES)  # (minutes, prices), cents per basket
    _, _, w, h = HM_PLOT
    cw = w / (HM_X[1] - HM_X[0]) * 2
    ch = h / (HM_Y[1] - HM_Y[0]) * 5
    k = SimpleNamespace(grid=grid, cw=cw, ch=ch)
    k.cells = VGroup()
    for j, m in enumerate(HM_MINUTES):
        col = VGroup()
        for i, p in enumerate(HM_PRICES):
            color = heat_color(grid[j, i])
            col.add(Rectangle(width=cw, height=ch).set_fill(color, 1).set_stroke(color, 1)
                    .move_to(ax.c2p(48 - m, p)))
        k.cells.add(col)
    k.row = int(np.flatnonzero(HM_PRICES == TIED)[0])
    k.rings, k.tags = VGroup(), VGroup()
    for m in (TIP, LATE):
        center = ax.c2p(48 - m, TIED)
        halo = Rectangle(width=cw + 0.08, height=ch + 0.08).set_stroke(BG, 9).move_to(center)
        ring = Rectangle(width=cw + 0.08, height=ch + 0.08).set_stroke(INK, 3).move_to(center)
        k.rings.add(VGroup(halo, ring))
        t = text(cents(data.sensitivity(TIED, m)))
        box = RoundedRectangle(width=t.width + 0.22, height=t.height + 0.18, corner_radius=0.06)
        box.set_stroke(AXIS, 1.5).set_fill(BG, 1)
        tag = VGroup(box, t.move_to(box))
        x = max(center[0], ax.c2p(HM_X[0], 0)[0] + box.width / 2)
        k.tags.add(tag.move_to([x, ring.get_top()[1] + 0.08 + box.height / 2, 0]))
    # the color scale: a gradient bar, 0¢ to HEAT_TOP+
    n_slices, bar_w, bar_h, y_bar = 48, 2.6, 0.18, 1.45
    shades = [interpolate_color(ManimColor(HEAT_LO), ManimColor(HEAT_HI), (s + 0.5) / n_slices)
              for s in range(n_slices)]
    bar = VGroup(*(Rectangle(width=bar_w / n_slices, height=bar_h).set_fill(c, 1).set_stroke(c, 1)
                   for c in shades)).arrange(RIGHT, buff=0)
    bar.move_to([RIGHT_X + 0.1 + bar_w / 2, y_bar, 0])
    ticks = VGroup()
    for v, s in ((0, cents(0)), (HEAT_TOP / 4, cents(HEAT_TOP / 4)),
                 (HEAT_TOP, f"{cents(HEAT_TOP)}+")):
        t = text(s, NOTE_SIZE, INK2)
        ticks.add(charts._put(t, bar.get_left()[0] + bar_w * heat_fraction(v),
                              y_bar - bar_h / 2 - 0.14 - t.cap))
    title = text("cents one basket moves", NOTE_SIZE, INK2)
    charts._put(title, bar.get_left()[0], y_bar + bar_h / 2 + 0.16, align=-1)
    hint = text("more cents = lighter", NOTE_SIZE, INK2)
    charts._put(hint, bar.get_left()[0], ticks.get_bottom()[1] - 0.14 - hint.cap, align=-1)
    k.scale = VGroup(bar, ticks, title, hint)
    return k


def tied_band(ax, params: quoting.Params, color: str, fill: float = BAND_FILL) -> VGroup:
    """A made-up band around a tied price over the whole game, half-width from quoting.py:
    [0] the area, [1] the ask edge, [2] the bid edge."""
    h = half_width(BAND_MINUTES, params)
    xs = 48 - BAND_MINUTES
    top, bot = charts._c2p(ax, xs, TIED + h), charts._c2p(ax, xs, TIED - h)
    area = VMobject(stroke_width=0, fill_color=color, fill_opacity=fill)
    area.set_points_as_corners([*top, *bot[::-1], top[0]])
    return VGroup(area, charts.line(ax, xs, TIED + h, color, width=2),
                  charts.line(ax, xs, TIED - h, color, width=2))


def width_screen(ax, k: SimpleNamespace) -> SimpleNamespace:
    """The formula panel, the columns the tied row grows into, the band and its labels."""
    p = PARAMS
    s = SimpleNamespace()
    s.formula = mathtex.math(r"h = \max(1,\ A + B\,s)", size=36)
    s.formula.move_to([RIGHT_X + 0.1 + s.formula.width / 2, 0.15, 0])
    s.legend = VGroup(
        text("s: cents one basket moves", LABEL_SIZE, INK2),
        text(f"A = {cents(p['a'], 1)},  B = {p['b']:g},  at least {cents(p['h_min'])}",
             LABEL_SIZE, INK2))
    s.legend.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    s.legend.next_to(s.formula, DOWN, buff=0.35, aligned_edge=LEFT)
    # the tied row's cells grow into columns as tall as the band they set
    unit = HM_PLOT[3] / (HM_Y[1] - HM_Y[0])
    s.columns = VGroup(*(Rectangle(width=k.cw, height=2 * hh * unit).set_stroke(width=0)
                         .set_fill(QUOTES, BAND_FILL).move_to(ax.c2p(48 - m, TIED))
                         for m, hh in zip(HM_MINUTES, half_width(HM_MINUTES, TUNED))))
    s.band = tied_band(ax, TUNED, QUOTES)
    s.market = Line(ax.c2p(0, TIED), ax.c2p(48, TIED), color=MARKET, stroke_width=3).set_z_index(2)
    s.market_label = put_cap(text(f"Kalshi, tied at {cents(TIED)}"), ax.c2p(1, 0)[0],
                             ax.c2p(0, TIED)[1] - 0.48, align=-1)
    s.band_label = put_cap(text("our bid and ask, ±h"), ax.c2p(1, 0)[0],
                           ax.c2p(0, TIED)[1] + 0.44, align=-1)
    return s


# ---------------------------------------------------------------- Game 6

G6_PLOT = (-5.5, -1.15, 9.6, 3.5)  # the plot area of chapter 4's whole-game chart
G6_X = (0, 151, 30)
G6_Y = (0, 100, 25)
FILL_H = 0.17                      # a fill marker's height
Q_NAME, Q_WIDTH, Q_LINE = 5, 13.5, 20  # cents: the quarter names, their widths, separators' top
G6_FILL = 0.45                     # the band's fill here: a few cents tall on a 0-100¢ axis
GAP_PAD = (22, 23)                 # seconds the zoom shows before and after its gap
INSET = (-0.4, -0.85, 4.3, 2.15)   # the zoom's panel (left, bottom, width, height): the empty
                                   # lower right, under Kalshi's 85-99¢ in Q3-Q4
ZOOM_R = 0.15                      # the ring around the zoomed spot (40-48¢), clear of our fills


def fill_marker(side: int, point, height: float = FILL_H) -> VMobject:
    """Our fill: a QUOTES triangle ringed in the background, its tip on the fill's price
    (▲ we bought, hanging under its price; ▼ we sold, standing on it)."""
    tri = Triangle().set_fill(QUOTES, 1).set_stroke(BG, 3)
    if side < 0:
        tri.rotate(PI)
    tri.scale_to_fit_height(height)
    return tri.move_to(point, aligned_edge=UP if side > 0 else DOWN)


def band_areas(ax, xs, lo, hi, budget: int = 3000, fill: float = G6_FILL) -> VGroup:
    """One translucent QUOTES area per run of quoted seconds (NaN = no quotes, a gap),
    downsampled to about `budget` points in all."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]
    total = sum(b - a for a, b in runs)
    areas = VGroup()
    for a, b in runs:
        n = max(2, int(round((b - a) * budget / total)))
        idx = np.unique(np.linspace(a, b - 1, n).round().astype(int))
        top, bot = charts._c2p(ax, xs[idx], hi[idx]), charts._c2p(ax, xs[idx], lo[idx])
        area = VMobject(stroke_width=0, fill_color=QUOTES, fill_opacity=fill)
        areas.add(area.set_points_as_corners([*top, *bot[::-1], top[0]]))
    return areas


@lru_cache(maxsize=None)
def guard_gap() -> SimpleNamespace:
    """One real guard gap of Game 6, for the zoom: the first unquoted run in Q1-Q2 that lasts
    exactly the cooldown, right after Kalshi moved at least `jump`, with the price still and
    inside the edges all through it (so the guard pulled the quotes, not the cutoff), and quoted
    for GAP_PAD seconds on both sides. .start / .end (seconds, end exclusive), .drop (the move
    into it), and the frame's market, bid and ask."""
    f = data.game6("tuned").frame
    pm, bid, ask = (f[c].to_numpy(dtype=float) for c in ("p_market", "bid", "ask"))
    period = f["period"].to_numpy()
    cool, look, edge = int(PARAMS["cooldown"]), int(PARAMS["lookback"]), PARAMS["edge"]
    ok = np.isfinite(bid) & np.isfinite(ask)
    edges = np.flatnonzero(np.diff(np.r_[1, ok.astype(int), 1]))
    for a, b in zip(edges[::2], edges[1::2]):
        if a < GAP_PAD[0] or period[a] > 2 or b - a != cool:
            continue
        move = pm[a] - pm[a - look - 1]
        if (pm[a:b].min() == pm[a:b].max() and edge <= pm[a] <= 100 - edge
                and abs(move) >= PARAMS["jump"] and ok[a - GAP_PAD[0]:a].all()
                and ok[b:b + GAP_PAD[1]].all()):
            return SimpleNamespace(start=int(a), end=int(b), drop=float(move), market=pm,
                                   bid=bid, ask=ask)
    raise ValueError("Game 6 has no clean guard gap in Q1-Q2")


def gap_zoom(ax) -> SimpleNamespace:
    """The zoom on guard_gap(): .marker, a ring around it on the whole-game chart; .connector, an
    elbow from the ring down under the band and across to the panel; .inset, the panel: Kalshi's
    price and our band, second by second, the gap bracketed with its length."""
    gap = guard_gap()
    s0, s1 = gap.start - GAP_PAD[0], gap.end + GAP_PAD[1]
    secs = np.arange(s0, s1, dtype=float)
    pm, lo, hi = gap.market[s0:s1], gap.bid[s0:s1], gap.ask[s0:s1]
    left, bottom, w, h = INSET
    panel = Rectangle(width=w, height=h).set_stroke(INK2, 1.5).set_fill(BG, 1)
    panel.move_to([left + w / 2, bottom + h / 2, 0])
    c_lo, c_hi = np.nanmin(lo) - 1, np.nanmax(hi) + 1
    x0, x1, y0, y1 = left + 0.3, left + w - 0.3, bottom + 0.3, bottom + h - 0.75

    def steps(t: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Corners of a step line: each second's value held flat across that second."""
        tt, cc = np.repeat(t, 2) + np.tile([0.0, 1.0], len(t)), np.repeat(c, 2)
        return np.c_[x0 + (tt - s0) / (s1 - s0) * (x1 - x0),
                     y0 + (cc - c_lo) / (c_hi - c_lo) * (y1 - y0), np.zeros(len(tt))]

    def line(pts: np.ndarray, color: str, width: float) -> VMobject:
        return VMobject(stroke_color=color, stroke_width=width).set_points_as_corners(pts)

    z = SimpleNamespace(gap=gap)
    z.band = VGroup()
    ok = np.isfinite(lo) & np.isfinite(hi)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        top, bot = steps(secs[a:b], hi[a:b]), steps(secs[a:b], lo[a:b])
        area = VMobject(stroke_width=0, fill_color=QUOTES, fill_opacity=G6_FILL)
        z.band.add(VGroup(area.set_points_as_corners([*top, *bot[::-1], top[0]]),
                          line(top, QUOTES, 2), line(bot, QUOTES, 2)))
    z.price = line(steps(secs, pm), MARKET, 3)
    gx0 = x0 + (gap.start - s0) / (s1 - s0) * (x1 - x0)
    gx1 = x0 + (gap.end - s0) / (s1 - s0) * (x1 - x0)
    yb = y1 + 0.2
    z.bracket = VGroup(Line([gx0, yb, 0], [gx1, yb, 0]), Line([gx0, yb - 0.07, 0], [gx0, yb + 0.07, 0]),
                       Line([gx1, yb - 0.07, 0], [gx1, yb + 0.07, 0])).set_stroke(INK2, 2)
    z.label = put_cap(text(f"no quotes: {gap.end - gap.start:g} s", NOTE_SIZE, INK),
                      (gx0 + gx1) / 2, yb + 0.26)
    z.inset = VGroup(panel, z.band, z.price, z.bracket, z.label)
    center = ax.c2p((gap.start + gap.end) / 2 / 60, gap.market[gap.start])
    z.marker = Circle(radius=ZOOM_R).set_stroke(INK2, 2).move_to(center)
    y_c = bottom + 0.45
    z.connector = line(np.array([[center[0], center[1] - ZOOM_R, 0], [center[0], y_c, 0],
                                 [left, y_c, 0]]), INK2, 1.5)
    return z


def legend_line(mark: Mobject, s: str) -> VGroup:
    """A legend row: mark, then INK2 text cap-centered on it."""
    return VGroup(mark, put_cap(text(s, LABEL_SIZE, INK2), mark.get_right()[0] + 0.14,
                                mark.get_y(), align=-1))


def game6_chart() -> SimpleNamespace:
    """Every part of the Game 6 chart, placed but not on screen yet."""
    g = game6_numbers()
    left, bottom, w, h = G6_PLOT
    ax = charts.axes(G6_X, G6_Y, w, h, "minutes since tip-off (real time)",
                     "chance Indiana wins (¢)", x_ticks=[0, 30, 60, 90, 120, 150],
                     y_ticks=[0, 25, 50, 75, 100], fmt=cents)
    corner = ax.c2p(G6_X[0], G6_Y[0])
    ax.shift(np.array([left - corner[0], bottom - corner[1], 0.0]))
    k = SimpleNamespace(g=g, ax=ax)
    k.market = charts.line(ax, g.minutes, g.market, MARKET).set_z_index(2)
    k.band = band_areas(ax, g.minutes, g.bid, g.ask).set_z_index(1)
    k.fills = VGroup(*(fill_marker(int(s), ax.c2p(t / 60, p)) for t, s, p in
                       zip(g.fills["second"], g.fills["side"], g.fills["price"]))).set_z_index(3)
    # quarters: a short dashed separator where each starts, the name and (later) the band's
    # median half-width over it
    q = g.quarters
    k.q_lines = VGroup(*(DashedLine(ax.c2p(q[i].start, 0), ax.c2p(q[i].start, Q_LINE),
                                    dash_length=0.06, dashed_ratio=0.5, color=AXIS, stroke_width=2)
                         for i in (2, 3, 4)))
    end4 = min(q[4].end, G6_X[1])
    mid = {i: (q[i].start + (end4 if i == 4 else q[i].end)) / 2 for i in q}
    k.q_names = VGroup(*(put_cap(text(f"Q{i}", NOTE_SIZE, INK2), ax.c2p(mid[i], 0)[0],
                                 ax.c2p(0, Q_NAME)[1]) for i in q))
    k.q_widths = VGroup(*(put_cap(text(f"±{cents(q[i].half, 1)}" if np.isfinite(q[i].half)
                                       else "none"), ax.c2p(mid[i], 0)[0], ax.c2p(0, Q_WIDTH)[1])
                          for i in q))
    x0, x1 = ax.c2p(q[4].start, 0)[0], ax.c2p(end4, 0)[0]
    k.q4_shade = Rectangle(width=x1 - x0, height=h).set_stroke(width=0).set_fill(INK, 0.07)
    k.q4_shade.move_to([(x0 + x1) / 2, bottom + h / 2, 0]).set_z_index(-1)
    callout = VGroup(text(f"Indiana at {price_range(q[4].lo, q[4].hi)}:"),
                     text(f"no quotes above {cents(CUTOFF)}"))
    callout.arrange(DOWN, buff=0.14, aligned_edge=LEFT)
    cx = (x0 + x1) / 2  # over Q4, its top a little under Kalshi's lowest price beneath it
    pts = charts._c2p(ax, g.minutes, g.market)
    under = np.abs(pts[:, 0] - cx) < callout.width / 2 + 0.1
    k.callout = callout.move_to([cx, np.nanmin(pts[under, 1]) - 0.28, 0], aligned_edge=UP)
    # legend, stacked in the empty upper left (Kalshi stays under 60¢ for the first 45 minutes)
    swatch = Rectangle(width=0.3, height=0.18).set_stroke(QUOTES, 2).set_fill(QUOTES, G6_FILL)
    marks = VGroup(fill_marker(1, [0, 0, 0]), fill_marker(-1, [0, 0, 0])).arrange(RIGHT, buff=0.06)
    k.legend = VGroup(charts.legend_row([("Kalshi", MARKET)])[0],
                      legend_line(swatch, "our bid and ask"), legend_line(marks, "our fills"))
    k.legend.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    k.legend.move_to([left + 0.3, bottom + h - 0.12, 0], aligned_edge=LEFT + UP)
    k.zoom = gap_zoom(ax)
    return k


# ---------------------------------------------------------------- the baseline

def baseline_screen() -> SimpleNamespace:
    """The made-up tied game again: our band, and the baseline's fixed band (quoting.py with
    backtest.BASELINE), with the half-width formula as the baseline sets it."""
    ax = width_axes()
    b = backtest.BASELINE
    h_base = half_width(0, b)[0]
    s = SimpleNamespace(ax=ax)
    s.ours = tied_band(ax, TUNED, QUOTES).set_z_index(1)
    s.base = tied_band(ax, b, BASELINE, fill=0.9).set_z_index(2)
    s.ours_label = put_cap(text("our bid and ask"), ax.c2p(1, 0)[0], ax.c2p(0, TIED)[1] + 0.36,
                           align=-1)
    s.base_label = charts.end_label(s.base[1], f"baseline ±{cents(h_base)}", BASELINE)
    s.formula = mathtex.math(r"h = \max(1,\ A + B\,s)", size=36)
    s.formula.move_to([RIGHT_X + 0.1 + s.formula.width / 2, 2.2, 0])  # over the end label
    s.note = VGroup(text(f"baseline: B = {b.b:g}, so h = {cents(h_base)}", LABEL_SIZE, INK2),
                    text(f"no model (w = {b.w:g}), no guard", LABEL_SIZE, INK2))
    s.note.arrange(DOWN, aligned_edge=LEFT, buff=0.2)
    s.note.next_to(s.formula, DOWN, buff=0.35, aligned_edge=LEFT)
    return s


# ---------------------------------------------------------------- the scene

class Ch06Rule(ExplainerScene):
    chapter = 6

    def construct(self):
        self.cap = captions()
        self.n = example_numbers()
        self.open_chapter()
        self.part_pipeline()
        self.part_center()
        self.part_width()
        self.part_skew_guard_round()
        self.part_game6()
        self.part_baseline()
        self.close_chapter()

    def keep_strip(self) -> list[Mobject]:
        """The strip, down to each glyph: whatever group a beat left it in, it stays."""
        return self.strip.group.get_family()

    def part_pipeline(self) -> None:
        big = pipeline(BIG)
        settings = settings_row()
        self.beat(self.cap["pipeline"], Succession(
            LaggedStart(*(AnimationGroup(Create(b), Write(t), *([Create(a)] if a else []))
                          for b, t, a in zip(big.boxes, big.names, [None, *big.arrows])),
                        lag_ratio=0.35, run_time=2.0),
            FadeIn(settings, run_time=0.6)))
        self.strip, self.settings = big, settings

    def part_center(self) -> None:
        e = self.e = example_picture(self.n)
        self.beat(self.cap["example"], Succession(
            AnimationGroup(FadeOut(self.settings),
                           Transform(self.strip.group, pipeline(STRIP, lit=0).group),
                           run_time=1.0),
            AnimationGroup(FadeIn(e.axis), FadeIn(e.note), FadeIn(e.kalshi, scale=0.5),
                           FadeIn(e.kalshi_label), FadeIn(e.model, scale=0.5),
                           FadeIn(e.model_label), run_time=1.0)))

        # the center: a knob on the rail from Kalshi's price to the model's, at w
        w = ValueTracker(0.0)

        def at(v: float) -> float:
            return px((1 - v) * EX.p_market + v * EX.p_model)

        e.knob.add_updater(lambda m: m.move_to([at(w.get_value()), LANE_Y, 0]))
        w_label = always_redraw(lambda: put_cap(text(f"w = {round(w.get_value(), 1):g}"),
                                                e.knob.get_x(), UNDER_Y))
        self.beat(self.cap["center"], Succession(
            AnimationGroup(Create(e.rail), FadeIn(e.knob, scale=0.5), FadeIn(w_label),
                           run_time=0.6),
            in_turn(w.animate(run_time=1.5).set_value(PARAMS["w"]).build()),
            FadeIn(e.center_math, run_time=0.5)))
        self.beat(self.cap["stale"], e.model.animate.set_opacity(DIM),
                  *swap(e.model_label, model_label(stale=True)),
                  in_turn(w.animate.set_value(0.0).build()),
                  *swap(e.center_math, e.stale_math), run_time=1.5)
        e.knob.clear_updaters()
        w_label.clear_updaters()
        self.clear_stage(*self.keep_strip())
        # back to normal while off screen: the model is fresh again, the center at w
        e.knob.move_to([px(self.n.c), LANE_Y, 0])
        e.model.set_opacity(1)
        e.model_label = model_label()

    def part_width(self) -> None:
        strip = self.strip
        ax = width_axes()
        k = heat_map(ax)
        s = width_screen(ax, k)
        self.beat(self.cap["heat"], Succession(
            AnimationGroup(*light(strip, 1), FadeIn(ax), run_time=0.6),
            LaggedStart(*(FadeIn(col) for col in k.cells), lag_ratio=0.12, run_time=1.6),
            FadeIn(k.scale, run_time=0.4),
            AnimationGroup(Create(k.rings), FadeIn(k.tags), run_time=0.6)))

        row = VGroup(*(col[k.row] for col in k.cells))
        others = VGroup(*(cell for col in k.cells for i, cell in enumerate(col) if i != k.row))
        self.beat(self.cap["widens"], Succession(
            AnimationGroup(Write(s.formula), FadeIn(s.legend), run_time=0.8),
            AnimationGroup(FadeOut(others), FadeOut(k.scale), FadeOut(k.rings), FadeOut(k.tags),
                           run_time=0.5),
            AnimationGroup(*(Transform(c, t) for c, t in zip(row, s.columns)), run_time=1.0),
            AnimationGroup(*(FadeOut(c) for c in row), FadeIn(s.band), Create(s.market),
                           FadeIn(s.market_label), FadeIn(s.band_label), run_time=0.9)))
        self.clear_stage(*self.keep_strip())

        # back to the example: the band opens around the center
        e = self.e
        self.beat(self.cap["opens"], Succession(
            AnimationGroup(FadeIn(e.axis), FadeIn(e.note), FadeIn(e.kalshi),
                           FadeIn(e.kalshi_label), FadeIn(e.model), FadeIn(e.model_label),
                           FadeIn(e.knob), run_time=0.8),
            AnimationGroup(Transform(e.band, e.opened), FadeIn(e.labels_opened), run_time=1.0),
            AnimationGroup(Create(e.dim), FadeIn(e.dim_label), FadeIn(e.width_math),
                           FadeIn(e.results[0]), FadeIn(e.results[1]), run_time=0.6)))

    def part_skew_guard_round(self) -> None:
        strip, e, n = self.strip, self.e, self.n
        # skew: we hold 30, so both quotes slide down
        self.beat(self.cap["skew"], Succession(
            AnimationGroup(*light(strip, 2), FadeOut(e.dim), FadeOut(e.dim_label),
                           FadeOut(e.width_math), FadeIn(e.meter), run_time=0.7),
            AnimationGroup(GrowFromEdge(e.holding, LEFT), FadeIn(e.holding_label), run_time=0.7),
            AnimationGroup(Transform(e.band, e.skewed), *swap(e.labels_opened, e.labels_skewed),
                           e.knob.animate.move_to([px(n.c + n.skew), LANE_Y, 0]),
                           GrowFromEdge(e.slide, RIGHT), FadeIn(e.slide_label),
                           FadeIn(e.skew_math), FadeIn(e.results[2]), run_time=1.2)))

        # the jump guard: Kalshi jumps, our quotes and their center vanish, and the beat holds
        # there with the countdown part run
        quotes = VGroup(e.band, e.labels_skewed)
        quotes.save_state()
        self.beat(self.cap["guard"], Succession(
            AnimationGroup(*light(strip, 3), FadeOut(e.meter), FadeOut(e.holding),
                           FadeOut(e.holding_label), FadeOut(e.slide), FadeOut(e.slide_label),
                           FadeOut(e.skew_math), run_time=0.6),
            AnimationGroup(FadeIn(e.ghost_dot), GrowFromEdge(e.jump_arrow, RIGHT),
                           FadeIn(e.jump_label), run_time=0.6),
            AnimationGroup(quotes.animate.fade(1), FadeOut(e.knob), FadeIn(e.ring),
                           FadeIn(e.ring_label), run_time=0.5),
            Create(e.ring.ring, rate_func=drain_to(GUARD_LEFT), run_time=1.5)))
        self.check_guard_hold()

        # the countdown ends and the quotes return (no jump in the example); then round outward
        # to whole cents, and check
        self.beat(self.cap["round"], Succession(
            AnimationGroup(*light(strip, 4), Uncreate(e.ring.ring, rate_func=linear),
                           run_time=0.6),
            AnimationGroup(FadeOut(e.ring.track), FadeOut(e.ring_label),
                           *(FadeOut(m) for m in (e.ghost_dot, e.jump_arrow, e.jump_label)),
                           Restore(quotes), FadeIn(e.knob), FadeIn(e.results[3]), run_time=0.5),
            AnimationGroup(Transform(e.band, e.rounded),
                           *swap(e.labels_skewed, e.labels_rounded), run_time=1.0),
            Create(e.drops, run_time=0.5),
            AnimationGroup(FadeIn(e.book), FadeIn(e.book_label), run_time=0.5),
            LaggedStart(*(FadeIn(item) for item in e.checks), lag_ratio=0.4, run_time=1.0),
            FadeIn(e.results[4], run_time=0.4)))

        # the whole example, and the first guesses' ghost
        self.beat(self.cap["recap"], Succession(
            AnimationGroup(*light(strip, None), FadeOut(e.drops), FadeOut(e.book),
                           FadeOut(e.book_label), FadeOut(e.checks), run_time=0.6),
            AnimationGroup(Create(e.ghost), FadeIn(e.ghost_label), run_time=1.0)))
        self.clear_stage()

    def check_guard_hold(self) -> None:
        """The guard beat's held frame shows what its caption says: the jump and the countdown
        on screen; no quotes, no center, no result for the guard yet."""
        e = self.e
        on = self.get_mobject_family_members()
        assert all(m in on for m in guard_held(e)), "guard: the jump or the countdown is missing"
        assert e.knob not in on and e.results[3] not in on, "guard: the center or result shows"
        gone = VGroup(e.band, e.labels_skewed).family_members_with_points()
        assert max(max(m.get_fill_opacity(), m.get_stroke_opacity()) for m in gone) == 0

    def part_game6(self) -> None:
        k = game6_chart()
        self.beat(self.cap["g6"], Succession(
            AnimationGroup(FadeIn(k.ax), FadeIn(k.legend[0]), run_time=0.8),
            Create(k.market, rate_func=linear, run_time=1.8)))
        self.beat(self.cap["g6_band"], Succession(
            AnimationGroup(FadeIn(k.band, lag_ratio=0.05), FadeIn(k.legend[1]), run_time=1.5),
            AnimationGroup(LaggedStart(*(FadeIn(f, scale=0.5) for f in k.fills), lag_ratio=0.3),
                           FadeIn(k.legend[2]), run_time=1.0),
            LaggedStart(Create(k.zoom.marker), Create(k.zoom.connector), FadeIn(k.zoom.inset),
                        lag_ratio=0.45, run_time=1.4)))
        self.beat(self.cap["g6_width"], Succession(
            AnimationGroup(FadeOut(k.zoom.marker), FadeOut(k.zoom.connector),
                           FadeOut(k.zoom.inset), run_time=0.4),
            AnimationGroup(FadeIn(k.q_lines), FadeIn(k.q_names),
                           LaggedStart(*(FadeIn(t) for t in k.q_widths[:3]), lag_ratio=0.3),
                           run_time=1.2)))
        self.beat(self.cap["g6_q4"], AnimationGroup(FadeIn(k.q4_shade), FadeIn(k.q_widths[3]),
                                                    FadeIn(k.callout), run_time=1.0))
        self.clear_stage()

    def part_baseline(self) -> None:
        s = baseline_screen()
        self.beat(self.cap["baseline"], Succession(
            AnimationGroup(FadeIn(s.ax), FadeIn(s.ours), FadeIn(s.ours_label), run_time=0.8),
            GrowFromEdge(s.base, LEFT, run_time=1.0),
            AnimationGroup(FadeIn(s.base_label), Write(s.formula), FadeIn(s.note), run_time=0.8)))


# ---------------------------------------------------------------- unit tests

def _on_stage(m: Mobject) -> bool:
    """Inside the safe area and between the header and the caption band."""
    return (in_safe_area(m) and m.get_top()[1] <= STAGE_TOP + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6
            and m.get_left()[0] >= -STAGE_HALF_W - 1e-6 and m.get_right()[0] <= STAGE_HALF_W + 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.04) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _crosses(box: Mobject, curve: Mobject, pad: float = 0.08) -> bool:
    """Whether any point of curve lies inside box's bounding box (grown by pad)."""
    pts = curve.get_all_points()
    (x0, y0, _), (x1, y1, _) = box.get_corner(LEFT + DOWN), box.get_corner(RIGHT + UP)
    return bool(np.any((pts[:, 0] > x0 - pad) & (pts[:, 0] < x1 + pad)
                       & (pts[:, 1] > y0 - pad) & (pts[:, 1] < y1 + pad)))


def _near(path: Mobject, curve: Mobject, gap: float, skip: tuple | None = None) -> bool:
    """Whether path (sampled along its length) comes within `gap` of any point of curve; points
    of path within skip = (center, radius) are left out."""
    pts = np.array([path.point_from_proportion(t) for t in np.linspace(0, 1, 240)])
    if skip is not None:
        pts = pts[np.linalg.norm(pts - skip[0], axis=1) > skip[1]]
    other = curve.get_all_points()
    return bool(np.min(np.linalg.norm(pts[:, None, :2] - other[None, :, :2], axis=2)) < gap)


def _texts(*mobs: Mobject) -> list[Text]:
    return [t for m in mobs for t in m.get_family() if isinstance(t, Text)]


def _clashes(texts: list[Text]) -> list[tuple[str, str]]:
    return [(a.text, b.text) for i, a in enumerate(texts) for b in texts[i + 1:] if _overlap(a, b)]


def test_numbers():
    """Spec section 9: the tuned settings, the worked example, the heat map's two cells, the
    cutoff, and Game 6 by quarter."""
    p = PARAMS
    assert (p["w"], p["a"], p["b"], p["jump"], p["lookback"], p["cooldown"], p["edge"],
            p["size"], p["sigma"], p["q_max"]) == (0.4, 0.5, 0.6, 2.0, 2, 15.0, 3.0, 10, 22.0, 100)
    n = example_numbers()
    assert (cents(n.c, 1), cents(n.h, 1), cents(n.skew, 1)) == ("63.6¢", "6.9¢", "−2.1¢")
    assert n.quote == (54, 69) and n.first == (58, 66) and (n.minutes, n.quarter) == (5, 4)
    assert abs(p["a"] + p["b"] * n.move - n.h) < 1e-9  # h comes from one basket's move at 62¢
    assert abs((1 - p["w"]) * EX.p_market + p["w"] * EX.p_model - n.c) < 1e-9  # the knob's path
    assert abs(n.skew + EX.position / p["q_max"] * n.h) < 1e-9  # slide = position / q_max · h
    q = quoting.quote(EX, TUNED)
    assert (q.bid, q.ask) == n.quote  # the whole rule, run on the example
    assert (cents(data.sensitivity(TIED, TIP)), cents(data.sensitivity(TIED, LATE))) == ("4¢", "17¢")
    assert cents(CUTOFF) == "97¢" and quoting.quote(
        quoting.MarketState(p_market=CUTOFF + 0.5, best_bid=CUTOFF, best_ask=CUTOFF + 1,
                            p_model=None, secs_left=600), TUNED) is None
    g = game6_numbers()
    qs = g.quarters
    assert [cents(qs[i].half, 1) for i in (1, 2, 3)] == ["3.0¢", "3.5¢", "2.5¢"]
    assert np.isnan(qs[4].half) and qs[4].quoted == 0 and price_range(qs[4].lo, qs[4].hi) == "98–99¢"
    assert qs[4].lo > CUTOFF
    assert [pct(qs[i].quoted) for i in (1, 2, 3, 4)] == ["91%", "86%", "71%", "0%"]
    assert [(int(s), float(p)) for s, p in zip(g.fills["side"], g.fills["price"])] == [
        (-1, 44), (1, 44), (1, 41), (1, 43), (1, 64), (-1, 95)]  # +1 = we bought
    cap = captions()
    # I4: why width tracks one basket's move, in numbers built from the tuned settings
    assert f"{pct(p['b'])} of that move plus {cents(p['a'], 1)}" in cap["widens"]
    assert (pct(p["b"]), cents(p["a"], 1)) == ("60%", "0.5¢")
    # I2: the rule's sigma is the one Kalshi's prices imply, said as a change; never 19.64
    assert p["sigma"] == data.SIGMA_MARKET != data.SIGMA_FIT
    assert f"now with σ = {p['sigma']:g}" in cap["example"]
    assert not any(f"{data.SIGMA_FIT:g}" in c for c in cap.values())
    # I1: the zoom's gap is a real guard gap: the cooldown long, after a move of at least `jump`,
    # inside the edges, quoted on both sides
    z = guard_gap()
    assert z.end - z.start == p["cooldown"] and abs(z.drop) >= p["jump"]
    assert p["edge"] <= z.market[z.start] <= 100 - p["edge"]
    assert np.isnan(z.bid[z.start:z.end]).all() and np.isfinite(z.bid[z.start - 1])
    assert np.isfinite(z.bid[z.end]) and (z.start // 60, z.drop) == (29, -2)


def test_half_width():
    """The made-up bands are quoting.py's half-width: max(h_min, a + b · sensitivity(50¢, t))
    for the tuned rule, a fixed 1¢ for the baseline."""
    for m in (48, 12, 2, 0.5):
        want = max(PARAMS["h_min"], PARAMS["a"] + PARAMS["b"] * data.sensitivity(TIED, m))
        assert abs(half_width(m, TUNED)[0] - want) < 1e-9
    assert np.all(half_width(BAND_MINUTES, backtest.BASELINE) == 1.0)
    assert np.all(np.diff(half_width(BAND_MINUTES, TUNED)) >= -1e-9)  # widens as time runs down


def test_heat_colors():
    """More cents = lighter; the two ends are the R21 ramp."""
    assert heat_color(0).to_hex().lower() == HEAT_LO
    assert heat_color(HEAT_TOP).to_hex().lower() == HEAT_HI
    lum = [sum(heat_color(v).to_rgb()) for v in (1, 5, 10, 17)]
    assert lum == sorted(lum)


def test_layout():
    """Everything sits on the stage, and no two labels on screen together overlap."""
    n = example_numbers()
    e = example_picture(n)
    strip, big = pipeline(STRIP, lit=0), pipeline(BIG)
    assert all(name.width < BOX_W - 0.15 for name in big.names)
    common = [strip.group, e.axis, e.note, e.kalshi_label, e.model_label]
    screens = {
        "pipeline": [big.group, settings_row()],
        "center": common + [e.center_math],
        "stale": common[:-1] + [model_label(stale=True), e.stale_math],
        "opens": common + [e.results[:2], e.labels_opened, e.dim_label, e.width_math],
        "skew": common + [e.results[:3], e.labels_skewed, e.meter, e.holding_label, e.slide_label,
                          e.skew_math],
        "guard": common + [e.results[:3], *guard_held(e)],
        "round": common + [e.results, e.labels_rounded, e.book_label, e.checks],
        "recap": common + [e.results, e.labels_rounded, e.ghost_label],
    }
    for name, parts in screens.items():
        assert not _clashes(_texts(*parts)), (name, _clashes(_texts(*parts)))
        for part in parts:
            assert _on_stage(part), (name, part)
    assert not _overlap(e.ring, e.ring_label)
    assert e.jump_arrow.get_left()[0] > e.kalshi.get_right()[0]  # the jump stops at Kalshi's dot
    assert not _overlap(e.ghost_dot, e.kalshi) and not _overlap(e.ghost_dot, e.model)
    ax = width_axes()
    k = heat_map(ax)
    s = width_screen(ax, k)
    for part in (ax, k.cells, k.rings, k.tags, k.scale, s.formula, s.legend, s.columns, s.band,
                 s.market_label, s.band_label):
        assert _on_stage(part), part
    assert not _clashes(_texts(ax, k.tags, k.scale, s.legend))
    assert not _clashes(_texts(ax, s.legend, s.market_label, s.band_label))
    assert not _overlap(s.formula, k.scale, pad=0.15) and not _overlap(s.formula, s.legend)
    assert not _overlap(s.legend, k.scale)  # the scale (and its hint) fades under the formula
    for label in (s.market_label, s.band_label):  # room between the tied band and its labels
        assert not _crosses(label, s.band, pad=0.15), label.text
    assert s.formula.get_left()[0] > HM_PLOT[0] + HM_PLOT[2] + 0.3  # the panel clears the plot
    g = game6_chart()
    for part in (g.ax, g.market, g.band, g.fills, g.q_lines, g.q_names, g.q_widths, g.callout,
                 g.legend):
        assert _on_stage(part), part
    assert not _clashes(_texts(g.ax, g.q_names, g.q_widths, g.callout, g.legend))
    assert not _overlap(g.callout, g.legend) and not _crosses(g.callout, g.market)
    assert not _crosses(g.legend, g.market) and not _crosses(g.legend, g.band)
    for t in (*g.q_names, *g.q_widths):  # clear of Kalshi's early dip, and above the axis
        assert not (_crosses(t, g.market, pad=0.2) or _crosses(t, g.band, pad=0.2)), t.text
        assert t.get_bottom()[1] > G6_PLOT[1] + 0.05, t.text
    z = g.zoom
    for part in (z.marker, z.connector, z.inset):
        assert _on_stage(part), part
    panel = z.inset[0]
    assert not _crosses(panel, g.market) and not _crosses(panel, g.band)
    assert not _overlap(panel, g.legend) and not any(_overlap(panel, f) for f in g.fills)
    assert not _clashes(_texts(g.ax, z.inset, g.legend))
    assert all(_overlap(part, panel, pad=-0.05) for part in z.inset[1:])  # inside the panel
    assert not any(_near(z.marker, f, 0.08) for f in g.fills)  # the ring clears our fills
    ring = (z.marker.get_center(), ZOOM_R + 0.06)  # the elbow keeps clear, beyond the ring
    assert not any(_near(z.connector, c, 0.06, ring) for c in (g.market, g.band))
    corners = z.connector.get_anchors()
    legs = [Line(corners[0], corners[-1] * [0, 1, 1] + corners[0] * [1, 0, 0]),
            Line(corners[-1] * [0, 1, 1] + corners[0] * [1, 0, 0], corners[-1])]
    assert not any(_overlap(leg, f) for leg in legs for f in g.fills)
    b = baseline_screen()
    for part in (b.ax, b.ours, b.base, b.ours_label, b.base_label, b.formula, b.note):
        assert _on_stage(part), part
    assert not _clashes(_texts(b.ax, b.ours_label, b.base_label, b.note))
    assert not _overlap(b.formula, b.base_label) and not _overlap(b.formula, b.note)


def test_guard_hold():
    """I3: the guard beat holds the jump and a part-run countdown, with the quotes, their center
    and the guard's result off screen (the scene asserts the same at render time); the trail
    keeps clear of our center, which keeps clear of Kalshi's dot."""
    n = example_numbers()
    e = example_picture(n)
    drain = drain_to(GUARD_LEFT)
    assert drain(0) == 1 and abs(drain(1) - GUARD_LEFT) < 1e-12 and 0 < GUARD_LEFT < 1
    held = guard_held(e)
    assert not any(m in held for m in (e.knob, e.band, e.labels_skewed, e.results[3]))
    parts = [pipeline(STRIP, lit=3).group, e.axis, e.note, e.kalshi, e.kalshi_label, e.model,
             e.model_label, e.results[:3], *held]
    assert not _clashes(_texts(*parts)) and all(_on_stage(m) for m in parts)
    knob = e.knob.copy().move_to([px(n.c + n.skew), LANE_Y, 0])  # the center after the skew
    assert not _overlap(knob, VGroup(e.ghost_dot, e.jump_arrow, e.jump_label), pad=0.05)
    assert e.kalshi.get_left()[0] - knob.get_right()[0] > 0.1  # the knob reads apart from Kalshi
    assert e.results[3].text.replace(" ", "") == "nojumphere"


def test_colors():
    """Ruling R7: the first guesses' ghost is INK2 dashed, never ORIGINAL (the yellow model is on
    screen); every label is INK or INK2."""
    e = example_picture(example_numbers())
    ghost = {m.get_stroke_color().to_hex().lower() for m in e.ghost.family_members_with_points()}
    assert ghost == {INK2}
    k, b = game6_chart(), baseline_screen()
    ax = width_axes()
    s = width_screen(ax, heat_map(ax))
    parts = [v for ns in (e, k, k.zoom, s, b) for v in vars(ns).values() if isinstance(v, Mobject)]
    for t in _texts(*parts, pipeline(BIG).group, pipeline(STRIP, lit=2).group, settings_row()):
        colors = {g.get_fill_color().to_hex().lower() for g in t.family_members_with_points()}
        assert colors <= {INK, INK2}, (t.text, colors)
    assert ORIGINAL.lower() not in {m.get_stroke_color().to_hex().lower()
                                    for m in e.ghost.get_family()}


def test_captions_fit():
    for key, s in captions().items():
        assert 1 <= len(caption(s)) <= 2, key
    # M18: b03 says the plan changed (chapter 2 quoted around our own model), in two lines with
    # no stray word on the second
    center = captions()["center"]
    assert center.startswith("So the plan changed. Center: now mostly Kalshi's price")
    lines = caption(center)
    assert len(lines) == 2 and len(lines[1].original_text.split()) >= 3


TESTS = [test_numbers, test_half_width, test_heat_colors, test_layout, test_guard_hold,
         test_colors, test_captions_fit]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch06_rule): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
