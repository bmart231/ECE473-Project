"""Chapter 4 · Surprise 1: the model ties Kalshi (~75 s). Spec section 6, Ch 4.

Game 6 first [G6]: Kalshi's price draws over our live model (σ = 19.64, started from Kalshi's
tip-off price, as in the 799-game comparison) and the average gap between them; then a zoom on
the minute where the model is most extreme next to Kalshi. Then the 799 games [ALL]: the in-game
log-loss tie, calibration side by side, Elo vs Kalshi before tip-off, and the takeaway card.

Every number comes from video/data.py: game6 / game6_model / game6_gap for Game 6, and
model_vs_market for the 799 games. Log-loss values have no style formatter, so log_loss_text
writes them here (sign, true minus, fixed decimals).

Render:              uv run --group video python video/render.py --chapters 4 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch04_ties.py
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import charts  # noqa: E402  (imports style before manim)
import data  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, BG, CAPTION_SIZE, INK, INK2, LABEL_SIZE, MARKET,  # noqa: E402
                   MODEL, NOTE_SIZE, STAGE_BOTTOM, STAGE_TOP, TITLE_SIZE, cents, in_safe_area,
                   label, pct)
from manim import (DOWN, LEFT, ORIGIN, RIGHT, UP, AnimationGroup, Axes, CapStyleType,  # noqa: E402
                   Circle, Create, DashedLine, Dot, FadeIn, FadeOut, GrowFromCenter, GrowFromPoint,
                   LaggedStart, Line, Mobject, Rectangle, ReplacementTransform, RoundedRectangle,
                   Succession, Transform, VGroup, VMobject, Wait, linear, smooth, squish_rate_func)

# the zoom: the whole game's chart leaves in its first half, the zoomed axes arrive in its second,
# so the two sets of ticks never show at once
EARLY = squish_rate_func(smooth, 0.0, 0.45)
LATE = squish_rate_func(smooth, 0.55, 1.0)

# ---------------------------------------------------------------- Game 6 [G6]

PLOT_W, PLOT_H = 9.6, 3.5            # the plot area; ~2.3 units stay free on the right for end labels
PLOT_LEFT, PLOT_BOTTOM = -5.5, -1.15
X_TITLE = "minutes since tip-off (real time, includes breaks)"  # why it runs to ~150, not 48 (R27)
Y_TITLE = "chance Indiana wins (¢)"
# (x_range, y_range, x_ticks, y_ticks): the whole game, then the zoom around the extreme minute
FULL = ((0, 151, 30), (0, 100, 25), [0, 30, 60, 90, 120, 150], [0, 25, 50, 75, 100])
ZOOM = ((48, 66, 6), (50, 100, 25), [48, 54, 60, 66], [50, 75, 100])
WINDOW = 60                          # seconds: the highlighted stretch
QUARTER = {1: "first", 2: "second", 3: "third", 4: "fourth"}


def game6_series() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(minutes, model, market) for each second of Game 6: our live model (σ = SIGMA_FIT from
    Kalshi's tip-off price, the score 0 s late) and Kalshi's price, both in cents on game6's
    frame clock."""
    frame = data.game6().frame
    model = np.asarray(data.game6_model(data.SIGMA_FIT), dtype=float)
    market = frame["p_market"].to_numpy(dtype=float)
    if len(model) != len(market):
        raise ValueError(f"Game 6: {len(model)} model seconds but {len(market)} market seconds")
    return frame["second"].to_numpy(dtype=float) / 60, model, market


def extreme_moment(model: np.ndarray, market: np.ndarray) -> tuple[int, int, int]:
    """(first, last, peak) seconds: the WINDOW-second stretch where our model is most extreme
    next to Kalshi (the highest mean of |model − 50| − |market − 50|), and the second inside it
    where that difference is largest (the dots and their values sit there)."""
    ext = np.abs(model - 50) - np.abs(market - 50)
    first = int(np.argmax(np.convolve(ext, np.ones(WINDOW) / WINDOW, mode="valid")))
    last = first + WINDOW - 1
    return first, last, first + int(np.argmax(ext[first:last + 1]))


def g6_axes(spec) -> Axes:
    """charts.axes for Game 6 with its plot area's lower-left corner at (PLOT_LEFT, PLOT_BOTTOM),
    so the full and zoomed charts share one plot area."""
    x_range, y_range, x_ticks, y_ticks = spec
    ax = charts.axes(x_range, y_range, PLOT_W, PLOT_H, X_TITLE, Y_TITLE, x_ticks=x_ticks,
                     y_ticks=y_ticks, fmt=cents)
    corner = ax.c2p(x_range[0], y_range[0])
    return ax.shift(np.array([PLOT_LEFT - corner[0], PLOT_BOTTOM - corner[1], 0.0]))


def plot_rect(ax: Axes, x0: float, x1: float, y0: float, y1: float) -> Rectangle:
    """An INK2 outline around a region of ax, given in data coordinates."""
    lo, hi = ax.c2p(x0, y0), ax.c2p(x1, y1)
    box = Rectangle(width=hi[0] - lo[0], height=hi[1] - lo[1]).move_to((lo + hi) / 2)
    return box.set_stroke(INK2, 2).set_fill(opacity=0)


def gap_ribbon(ax: Axes, xs: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 1500) -> VMobject:
    """The faint area between two series: how far apart they are, second by second."""
    idx = np.unique(np.linspace(0, len(xs) - 1, n).round().astype(int))
    top = [ax.c2p(x, y) for x, y in zip(xs[idx], a[idx])]
    bottom = [ax.c2p(x, y) for x, y in zip(xs[idx], b[idx])]
    ribbon = VMobject(stroke_width=0, fill_color=INK, fill_opacity=0.22)
    return ribbon.set_points_as_corners([*top, *bottom[::-1], top[0]])


def build_game6() -> SimpleNamespace:
    """Everything the Game 6 beats draw: the full chart, the zoomed chart, and the marks on the
    most extreme minute."""
    minutes, model, market = game6_series()
    first, last, peak = extreme_moment(model, market)
    (zx0, zx1, _), (zy0, zy1, _), _, _ = ZOOM
    inside = (minutes >= zx0) & (minutes <= zx1)
    span = np.flatnonzero(inside)
    if not (zx0 <= minutes[first] and minutes[last] <= zx1
            and min(model[span].min(), market[span].min()) >= zy0):
        raise ValueError(f"Game 6: the zoom {ZOOM[:2]} misses the extreme minute or its lines")
    # the live score (home = Indiana): the captions say the zoom is one quarter in which
    # Indiana's lead grows, and the tag gives the score at the peak second
    live = data.game6("tuned", 0.0).frame
    periods, leads = live["period"].to_numpy()[span], live["margin"].to_numpy()[span]
    if not (periods.min() == periods.max() and leads.min() > 0 and leads[-1] > leads[0]):
        raise ValueError("Game 6: the zoom isn't one quarter of a growing Indiana lead")
    period, margin = int(live["period"].iloc[peak]), int(live["margin"].iloc[peak])

    g = SimpleNamespace(minutes=minutes, model=model, market=market, first=first, last=last,
                        peak=peak, period=period, margin=margin, gap=data.game6_gap(data.SIGMA_FIT))
    g.ax = g6_axes(FULL)
    g.model_line = charts.line(g.ax, minutes, model, MODEL)
    g.market_line = charts.line(g.ax, minutes, market, MARKET)
    g.solo = charts.end_label(g.model_line, "Our model", MODEL)
    g.labels = charts.end_labels([(g.model_line, "Our model", MODEL),
                                  (g.market_line, "Kalshi", MARKET)])
    # the legend, stacked in the plot's empty upper-left corner (Indiana's price stays under 60¢
    # for the first half hour, and the zoomed lines stay under 75¢ there too)
    g.legend = charts.legend_row([("Our model", MODEL), ("Kalshi", MARKET)])
    g.legend.arrange(DOWN, aligned_edge=LEFT, buff=0.16)
    g.legend.move_to([PLOT_LEFT + 0.3, PLOT_BOTTOM + PLOT_H - 0.12, 0], aligned_edge=LEFT + UP)
    g.ribbon = gap_ribbon(g.ax, minutes, model, market)
    g.note = label(f"average gap: {cents(g.gap, 1)}", LABEL_SIZE, INK)
    g.note.move_to(g.ax.c2p(112, 28))  # lower right: empty once Indiana pulls away
    g.zoom_box = plot_rect(g.ax, zx0, zx1, zy0, zy1)

    g.zax = g6_axes(ZOOM)
    g.zoom_frame = plot_rect(g.zax, zx0, zx1, zy0, zy1).set_stroke(opacity=0)
    # the zoomed stretch, drawn on both axes: the same points, so a Transform reads as a zoom
    g.seg_full = [charts.line(g.ax, minutes[span], s[span], c)
                  for s, c in ((model, MODEL), (market, MARKET))]
    g.seg_zoom = [charts.line(g.zax, minutes[span], s[span], c)
                  for s, c in ((model, MODEL), (market, MARKET))]
    g.zoom_labels = charts.end_labels([(g.seg_zoom[0], "Our model", MODEL),
                                       (g.seg_zoom[1], "Kalshi", MARKET)])

    x0 = g.zax.c2p(minutes[first], zy0)[0]
    x1 = g.zax.c2p(minutes[last] + 1 / 60, zy0)[0]
    g.band = Rectangle(width=x1 - x0, height=PLOT_H, stroke_width=0, fill_color=INK,
                       fill_opacity=0.08).move_to([(x0 + x1) / 2, PLOT_BOTTOM + PLOT_H / 2, 0])
    g.band.set_z_index(-1)  # behind the lines and the grid
    t = minutes[peak]
    g.dots = VGroup(*(Dot(g.zax.c2p(t, v), radius=0.08, color=c).set_stroke(BG, 3)
                      for v, c in ((model[peak], MODEL), (market[peak], MARKET))))
    g.values = VGroup(label(cents(model[peak]), LABEL_SIZE).next_to(g.dots[0], UP, buff=0.14),
                      label(cents(market[peak]), LABEL_SIZE).next_to(g.dots[1], DOWN, buff=0.14))
    g.tag = label(f"Indiana up {margin} · Q{period}", NOTE_SIZE, INK2)
    g.tag.move_to([g.band.get_x(), PLOT_BOTTOM + PLOT_H - 0.25, 0])
    return g


# ---------------------------------------------------------------- log-loss number lines [ALL]

LINE_W = 10      # number line length
LINE_Y = 0.55    # its height on the stage


def log_loss_text(mean: float, half: float, decimals: int) -> str:
    """'+0.0003 ± 0.0037': a log-loss difference and its 95% half-width (sign, true minus)."""
    body = f"{abs(mean):.{decimals}f}"
    sign = "" if float(body) == 0 else ("+" if mean > 0 else "−")
    return f"{sign}{body} ± {half:.{decimals}f}"


def loss_line(mean: float, half: float, x_range: tuple[float, float], title: str, color: str,
              decimals: int, rival: str, games: int, verdict: str | None = None) -> SimpleNamespace:
    """charts.ci_line for a log-loss difference (lower is better), without its automatic numbers.

    Parts: .line, .ticks (the 0 tick, its label, the title, the side labels, the games note),
    .interval, .dot, .value (mean ± half-width over the dot) and .verdict (a word over the value,
    or None). The side labels share the 0 label's baseline: '← <rival> better' at the left end,
    'Kalshi better →' at the right. The number line sits at y = LINE_Y."""
    g = charts.ci_line(mean, mean - half, mean + half, x_range, title, color=color, width=LINE_W,
                       fmt=lambda v: "")
    zero_tick, zero_row, name = [m for m in g.submobjects if m not in (g.line, g.interval, g.dot)]
    zero_tick.set_z_index(1)   # over the interval, which arrives later
    g.dot.set_z_index(2)
    base = zero_row.get_bottom()[1]   # no descenders in "0" or the side labels: bottoms = baselines
    left = label(f"← {rival} better", LABEL_SIZE, INK2)
    left.shift(np.array([-LINE_W / 2 - left.get_left()[0], base - left.get_bottom()[1], 0.0]))
    right = label("Kalshi better →", LABEL_SIZE, INK2)
    right.shift(np.array([LINE_W / 2 - right.get_right()[0], base - right.get_bottom()[1], 0.0]))
    note = label(f"{games} games · 95% interval", NOTE_SIZE, INK2).next_to(name, DOWN, buff=0.12)
    value = label(log_loss_text(mean, half, decimals), LABEL_SIZE, INK)
    value.shift(np.array([g.dot.get_x() - value.get_x(), 0.3 - value.get_bottom()[1], 0.0]))
    parts = SimpleNamespace(line=g.line, ticks=VGroup(zero_tick, zero_row, name, left, right, note),
                            interval=g.interval, dot=g.dot, value=value, verdict=None)
    if verdict:
        parts.verdict = label(verdict, CAPTION_SIZE, INK, bold=True).next_to(value, UP, buff=0.2)
    for m in (parts.line, parts.ticks, parts.interval, parts.dot, parts.value, parts.verdict):
        if m is not None:
            m.shift(np.array([0.0, LINE_Y, 0.0]))
    return parts


# ---------------------------------------------------------------- calibration [ALL]

CAL_SIDE = 3.5                      # the square plot's side
CAL_LEFT, CAL_BOTTOM = -3.9, -1.1   # its lower-left corner
DOT_R, RING_R = 0.075, 0.1          # our model's dots; Kalshi's rings, wide enough to hold a dot


def calibration_reading(calib, says: float = 0.25) -> tuple[float, float]:
    """(predicted, actual) of the model's calibration bin nearest `says` (0-1)."""
    rows = calib[calib["source"] == "model"]
    i = (rows["predicted"] - says).abs().idxmin()
    return float(rows.loc[i, "predicted"]), float(rows.loc[i, "actual"])


def model_dot(point) -> Dot:
    """Our model's calibration mark: a MODEL dot with a BG edge, drawn over Kalshi's rings."""
    return Dot(point, radius=DOT_R, color=MODEL).set_stroke(BG, 3).set_z_index(1)


def market_ring(point) -> Circle:
    """Kalshi's calibration mark: an INK ring. Where the two agree, our dot shows inside it;
    where they don't, the dot sits off the ring."""
    return Circle(radius=RING_R, color=MARKET, stroke_width=2.5).move_to(point)


def key_row(marker: Mobject, text: str) -> VGroup:
    """A legend row: the marker centered in a 0.4-wide slot, then INK2 text. Rows arranged with
    aligned_edge=LEFT line up both their markers and their text."""
    slot = Rectangle(width=0.4, height=0.2, stroke_opacity=0, fill_opacity=0)
    return VGroup(VGroup(slot, marker.move_to(slot)),
                  label(text, LABEL_SIZE, INK2).next_to(slot, RIGHT, buff=0.22))


def build_calibration(m: dict) -> SimpleNamespace:
    """The calibration panel: axes, the INK2 diagonal, our model's MODEL dots over Kalshi's INK
    rings, the reading at the model's 25% bin, and the legend on the right."""
    calib = m["calib"]
    c = SimpleNamespace()
    c.ax = charts.axes((0, 100, 50), (0, 100, 50), CAL_SIDE, CAL_SIDE,
                       "predicted chance home wins (%)", "home team actually won (%)",
                       x_ticks=[0, 50, 100], y_ticks=[0, 50, 100])
    corner = c.ax.c2p(0, 0)
    c.ax.shift(np.array([CAL_LEFT - corner[0], CAL_BOTTOM - corner[1], 0.0]))
    c.diagonal = DashedLine(c.ax.c2p(0, 0), c.ax.c2p(100, 100), color=INK2, stroke_width=2,
                            dash_length=0.09)

    def marks(source: str, make) -> VGroup:
        rows = calib[calib["source"] == source]
        return VGroup(*(make(c.ax.c2p(100 * p, 100 * a))
                        for p, a in zip(rows["predicted"], rows["actual"])))

    c.model_dots, c.market_rings = marks("model", model_dot), marks("market", market_ring)
    c.says, c.wins = calibration_reading(calib)
    point = c.ax.c2p(100 * c.says, 100 * c.wins)
    c.drops = VGroup(Line(c.ax.c2p(100 * c.says, 0), point),
                     Line(c.ax.c2p(0, 100 * c.wins), point)).set_stroke(INK2, 2)
    c.drops.set_z_index(-1)  # under the dots
    # the reading's two numbers sit in the tick-label rows: under the x axis, left of the y axis
    says = label(pct(c.says), LABEL_SIZE).move_to([point[0], c.ax.x_tick_labels[0].get_y(), 0])
    wins = label(pct(c.wins), LABEL_SIZE)
    wins.move_to([c.ax.c2p(0, 0)[0] - 0.15 - wins.width / 2, point[1], 0])
    c.readings = VGroup(says, wins)
    diag_key = DashedLine(LEFT * 0.2, RIGHT * 0.2, color=INK2, stroke_width=2, dash_length=0.09)
    c.keys = VGroup(key_row(model_dot(ORIGIN), f"Our model (σ = {data.SIGMA_FIT:g})"),
                    key_row(market_ring(ORIGIN), f"Kalshi (as if σ ≈ {data.SIGMA_MARKET:g})"),
                    key_row(diag_key, "perfectly calibrated"))
    c.keys.arrange(DOWN, aligned_edge=LEFT, buff=0.36)
    c.keys.move_to([c.ax.c2p(100, 0)[0] + 1.1, c.ax.c2p(0, 62)[1], 0], aligned_edge=LEFT)
    # which games: the Kalshi-era sample, not the seasons chapter 3 fit and checked σ on
    c.note = label(f"{m['n_games']} games with Kalshi prices · {len(c.model_dots)} bins", NOTE_SIZE,
                   INK2)
    c.note.next_to(c.keys, DOWN, buff=0.45, aligned_edge=LEFT)
    return c


# ---------------------------------------------------------------- takeaway

CARD_SIZE = TITLE_SIZE   # the card's headline is the chapter's conclusion: title type


def takeaway_card() -> SimpleNamespace:
    """'Our model ≈ Kalshi' with each name's color swatch, a gray sentence under it, in a card."""
    def named(color: str, text: str) -> VGroup:
        swatch = Line(LEFT * 0.3, RIGHT * 0.3, color=color, stroke_width=10,
                      cap_style=CapStyleType.ROUND)
        return VGroup(swatch, label(text, CARD_SIZE, INK, bold=True)).arrange(RIGHT, buff=0.25)

    k = SimpleNamespace(model=named(MODEL, "Our model"), approx=label("≈", CARD_SIZE, INK, bold=True),
                        market=named(MARKET, "Kalshi"))
    row = VGroup(k.model, k.approx, k.market).arrange(RIGHT, buff=0.5)
    k.sub = label("it matches the market, but doesn't lead it", LABEL_SIZE, INK2)
    body = VGroup(row, k.sub).arrange(DOWN, buff=0.5).move_to([0, 0.45, 0])
    k.card = RoundedRectangle(width=body.width + 1.4, height=body.height + 1.0, corner_radius=0.2)
    k.card.set_stroke(AXIS, 2).set_fill(opacity=0).move_to(body)
    return k


# ---------------------------------------------------------------- the scene

class Ch04Ties(ExplainerScene):
    chapter = 4

    def construct(self):
        self.open_chapter()
        self.part_game6()
        self.clear_stage()
        self.part_tie()
        self.clear_stage()
        self.part_calibration()
        self.clear_stage()
        self.part_pregame()
        self.clear_stage()
        self.part_takeaway()
        self.close_chapter()

    def part_game6(self) -> None:
        g = build_game6()
        self.beat("Back to Game 6: our model's chance that Indiana wins.",
                  Succession(FadeIn(VGroup(g.ax, g.legend[0]), run_time=0.8),
                             Create(g.model_line, run_time=2.0, rate_func=linear),
                             FadeIn(g.solo, run_time=0.4)))
        self.beat(f"Kalshi's price (white) draws on top. They track closely: {cents(g.gap, 1)} "
                  "apart on average.",
                  Succession(AnimationGroup(Create(g.market_line, rate_func=linear),
                                            FadeIn(g.legend[1]), run_time=2.2),
                             AnimationGroup(ReplacementTransform(g.solo, g.labels[0]),
                                            FadeIn(g.labels[1]), FadeIn(g.ribbon), FadeIn(g.note),
                                            run_time=0.8)))
        self.add(*g.seg_full)  # the zoomed stretch, on top of the same lines: it carries the zoom
        self.beat(f"Zoom in on the {QUARTER[g.period]} quarter, as Indiana's lead grows.",
                  Succession(Create(g.zoom_box, run_time=0.6), Wait(0.3),
                             AnimationGroup(*(FadeOut(mob, rate_func=EARLY)
                                              for mob in (g.ax, g.model_line, g.market_line,
                                                          g.ribbon, g.note)),
                                            FadeIn(g.zax, rate_func=LATE),
                                            *(ReplacementTransform(a, b)
                                              for a, b in zip(g.seg_full, g.seg_zoom)),
                                            *(ReplacementTransform(a, b)
                                              for a, b in zip(g.labels, g.zoom_labels)),
                                            Transform(g.zoom_box, g.zoom_frame), run_time=1.8)))
        self.remove(g.zoom_box)
        self.beat(f"Our model is more extreme: {cents(g.model[g.peak])} to Kalshi's "
                  f"{cents(g.market[g.peak])}. It trusts leads more than the market does.",
                  Succession(FadeIn(g.band, run_time=0.5),
                             AnimationGroup(*(GrowFromCenter(d) for d in g.dots), run_time=0.5),
                             AnimationGroup(FadeIn(g.values), FadeIn(g.tag), run_time=0.5)))

    def part_tie(self) -> None:
        m = data.model_vs_market()
        t = loss_line(m["diff"], m["diff_ci95"], (-0.01, 0.01), "in-game log loss: our model − Kalshi",
                      MODEL, 4, "our model", m["n_games"], verdict="tie")
        self.beat(f"Now all {m['n_games']} games. Our model starts at Kalshi's tip-off price; "
                  "we compare log loss.",
                  Succession(Create(t.line, run_time=0.8), FadeIn(t.ticks, run_time=0.8)))
        self.beat("The interval covers 0: a tie. Our model is no better than Kalshi at "
                  "predicting winners.",
                  Succession(GrowFromPoint(t.interval, t.dot.get_center(), run_time=1.0),
                             AnimationGroup(GrowFromCenter(t.dot), FadeIn(t.value), run_time=0.5),
                             FadeIn(t.verdict, run_time=0.5)))

    def part_calibration(self) -> None:
        m = data.model_vs_market()
        c = build_calibration(m)
        self.beat(f"On the {m['n_games']} newer games, our model is a bit too extreme: when it says "
                  f"{pct(c.says)}, the home team wins {pct(c.wins)}.",
                  Succession(FadeIn(VGroup(c.ax, c.diagonal, c.keys[2], c.note), run_time=0.8),
                             AnimationGroup(LaggedStart(*(GrowFromCenter(d) for d in c.model_dots),
                                                        lag_ratio=0.15),
                                            FadeIn(c.keys[0]), run_time=1.0),
                             AnimationGroup(Create(c.drops), FadeIn(c.readings), run_time=0.6)))
        self.beat(f"Kalshi's rings sit closer to the diagonal, as if σ ≈ {data.SIGMA_MARKET:g}, "
                  f"not {data.SIGMA_FIT:g}.",
                  AnimationGroup(FadeOut(c.drops), FadeOut(c.readings),
                                 LaggedStart(*(GrowFromCenter(r) for r in c.market_rings),
                                             lag_ratio=0.15),
                                 FadeIn(c.keys[1]), run_time=1.2))

    def part_pregame(self) -> None:
        m = data.model_vs_market()
        p = loss_line(m["elo_minus_kalshi"], m["elo_minus_kalshi_ci95"], (-0.05, 0.05),
                      "log loss before tip-off: Elo − Kalshi", BASELINE, 3, "Elo", m["n_games"])
        self.beat("Before tip-off, Kalshi's price clearly beats our Elo ratings, so our model "
                  "starts from Kalshi's.",
                  Succession(AnimationGroup(Create(p.line), FadeIn(p.ticks), run_time=0.8),
                             GrowFromPoint(p.interval, p.dot.get_center(), run_time=1.0),
                             AnimationGroup(GrowFromCenter(p.dot), FadeIn(p.value), run_time=0.5)))

    def part_takeaway(self) -> None:
        k = takeaway_card()
        self.beat("No prediction edge: any profit has to come from the spread.",
                  Succession(Create(k.card, run_time=0.6),
                             AnimationGroup(FadeIn(k.model, shift=RIGHT * 0.5),
                                            FadeIn(k.market, shift=LEFT * 0.5), run_time=0.7),
                             FadeIn(k.approx, run_time=0.4),
                             FadeIn(k.sub, run_time=0.5)))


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


def _clear(text: Mobject, *lines: Mobject, pad: float = 0.05) -> bool:
    """No point of `lines` falls inside text's bounding box (padded)."""
    pts = np.concatenate([ln.get_all_points() for ln in lines])
    x0, x1 = text.get_left()[0] - pad, text.get_right()[0] + pad
    y0, y1 = text.get_bottom()[1] - pad, text.get_top()[1] + pad
    return not ((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)).any()


def test_numbers():
    """The on-screen results match spec section 9, computed from data.py."""
    m = data.model_vs_market()
    assert m["n_games"] == 799
    assert log_loss_text(m["diff"], m["diff_ci95"], 4) == "+0.0003 ± 0.0037"
    assert log_loss_text(m["elo_minus_kalshi"], m["elo_minus_kalshi_ci95"], 3) == "+0.027 ± 0.017"
    says, wins = calibration_reading(m["calib"])
    assert (pct(says), pct(wins)) == ("25%", "31%")
    assert cents(data.game6_gap(data.SIGMA_FIT), 1) == "2.9¢"  # the README's "about 3¢"
    assert log_loss_text(-0.00341, 0.0037, 4) == "−0.0034 ± 0.0037"
    assert log_loss_text(0.00004, 0.0037, 4) == "0.0000 ± 0.0037"


def test_extreme_moment():
    """The highlighted minute: Q2, Indiana leading, our model further from 50¢ than Kalshi."""
    minutes, model, market = game6_series()
    first, last, peak = extreme_moment(model, market)
    assert last - first + 1 == WINDOW and first <= peak <= last
    live = data.game6("tuned", 0.0).frame.iloc[peak]
    assert live["period"] == 2 and live["margin"] > 0
    assert model[peak] > market[peak] > 50
    # a toy series: the model is most extreme exactly where it sits furthest above the market
    flat = np.full(500, 50.0)
    toy = flat.copy()
    toy[300:360] = 70.0
    assert extreme_moment(toy, flat)[:2] == (300, 359)


def test_layout():
    """Every chart, line and label sits on the stage, and no two labels (or a label and a line)
    collide; the zoomed lines use the same points as the stretch they grow from."""
    g = build_game6()
    for mob in [g.ax, g.zax, g.model_line, g.market_line, g.solo, *g.labels, g.legend, g.ribbon,
                g.note, g.zoom_box, *g.seg_zoom, *g.zoom_labels, g.band, g.dots, g.values, g.tag]:
        assert _on_stage(mob), mob
    assert [len(a.get_all_points()) for a in g.seg_full] == [len(b.get_all_points()) for b in g.seg_zoom]
    # the whole game: legend, gap note and end labels apart, and the text clear of both lines
    assert _apart(g.legend, g.note, VGroup(*g.labels))
    assert all(_clear(t, g.model_line, g.market_line) for t in (*g.legend, g.note))
    # the zoom: legend, score tag, the two values and the end labels apart, all clear of the lines
    assert _apart(g.legend, g.tag, *g.values, VGroup(*g.zoom_labels))
    assert all(_clear(t, *g.seg_zoom) for t in (*g.legend, g.tag, *g.values))
    m = data.model_vs_market()
    for t in (loss_line(m["diff"], m["diff_ci95"], (-0.01, 0.01), "x", MODEL, 4, "our model", 799, "tie"),
              loss_line(m["elo_minus_kalshi"], m["elo_minus_kalshi_ci95"], (-0.05, 0.05), "x",
                        BASELINE, 3, "Elo", 799)):
        parts = [p for p in (t.line, t.ticks, t.interval, t.dot, t.value, t.verdict) if p is not None]
        assert all(_on_stage(p) for p in parts)
        zero_label, left, right = t.ticks[1], t.ticks[3], t.ticks[4]
        assert _apart(left, zero_label, right, t.value)
        assert t.value.get_bottom()[1] > t.line.get_y() + 0.2  # the value floats over the line
        assert t.verdict is None or _apart(t.verdict, t.value, left, right)
    c = build_calibration(m)
    for mob in (c.ax, c.diagonal, c.model_dots, c.market_rings, c.drops, c.readings, c.keys, c.note):
        assert _on_stage(mob), mob
    assert c.keys.get_left()[0] > c.ax.c2p(100, 0)[0] + 0.5  # the legend clears the plot
    assert _apart(*c.ax.x_tick_labels, c.readings[0]) and _apart(*c.ax.y_tick_labels, c.readings[1])
    assert _apart(*c.keys, c.note)
    # the legend's markers share one column and its text starts at one x
    assert np.ptp([row[0][1].get_x() for row in c.keys]) < 1e-6
    assert np.ptp([row[1].get_left()[0] for row in c.keys]) < 1e-6
    # both series stay visible: our dots draw over Kalshi's rings, and a ring is wider than a dot
    assert all(d.z_index > r.z_index for d in c.model_dots for r in c.market_rings)
    assert RING_R > DOT_R + 0.02
    k = takeaway_card()
    assert _on_stage(VGroup(k.card, k.model, k.approx, k.market, k.sub))


TESTS = [test_numbers, test_extreme_moment, test_layout]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch04_ties): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
