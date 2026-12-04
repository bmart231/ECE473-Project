"""Chapter 5 · Surprise 2: we're 13 s late.

Kalshi's price reacts to a scoring play within seconds (the lead-lag study's S-curve over 150
games). Our free play-by-play feed delivers the play 12.9 s late, when about 89% of the move is
done. One real Game 6 basket, drawn as cents moved, shows the stale gap: Kalshi has moved and our
late model hasn't, so quotes centered on it would get picked off.

Time 0 on both charts is the play's official timestamp (ProjectSummary.md §5.3-5.4).

Render:  uv run --group video python video/render.py --chapters 5 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch05_speed.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import style  # noqa: E402  (first: it sets Manim's media folder)
from style import (BG, CAPTION_SIZE, INK, INK2, LABEL_SIZE, LOSS, MARKET, MODEL,  # noqa: E402
                   NOTE_SIZE, QUOTES)
import charts  # noqa: E402
import data  # noqa: E402
import icons  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from manim import (DOWN, LEFT, RIGHT, UP, AnimationGroup, Circle, Create, DashedLine,  # noqa: E402
                   DoubleArrow, Dot, FadeIn, FadeOut, GrowFromEdge, Line, Mobject, Polygon,
                   Rectangle, ReplacementTransform, Succession, Text, VGroup, VMobject, linear,
                   smooth)

# ---------------------------------------------------------------- the live feed (ruling R8)

# Measured by live logging on one night (8 games). No data file holds these numbers, so they
# are typed here (ruling R8). Source: ProjectSummary.md §5.4 (notebooks/live_lag.pdf).
# Everywhere else in this chapter, 12.9 s is data.FEED_DELAY.
DELAY_STEPS = (4.8, 8.7, 12.9)  # s after the play: the scorer logs it, the feed file is
                                # republished, our logger receives it (a cache adds the rest)
DELAY_RANGE = (8.0, 17.8)       # the feed delay's 10th-90th percentile, s
NIGHT_SHARE = 0.95              # share of Kalshi's move already done when the feed delivered
LIVE_GAMES = 8                  # games logged live that night

# ---------------------------------------------------------------- layout

TIME_AXIS = "seconds from the play's timestamp"  # both charts' x axis

SC_X = (-5, 20)                     # the S-curve's time axis: seconds from the play's timestamp
SC_LANE = 0.46                      # our feed's lane under the curve, in share units below 0%
SC_PLOT = (-5.2, -1.27, 11.4, 3.74)  # plot area: left, bottom, width, height (the axis titles
                                     # then just fit between the header and the hairline)
BEFORE0 = (-4.8, 0.26)              # where the "moving before 0" note starts: s, share (baseline)
G6_X = (-20, 30)                    # the Game 6 window, s (from -20 s, not -30 s: at -22.6 s the
                                    # late model catches up on the previous basket, a second
                                    # story this chart doesn't tell; ruling R25)
G6_REF = -10                        # each Game 6 line is drawn as cents moved since its own value
                                    # here: before the play the two already disagreed by ~2-3¢,
                                    # and that offset would hide the reaction to the play
G6_Y = (-2, 8)                      # cents moved
GAP_MIN = 1.0                       # ¢: the stale gap starts where Kalshi first leads our model
                                    # by this much after G6_REF
G6_PLOT = (-5.9, -1.27, 9.8, 3.74)  # narrower than the curve chart: the end labels need ~2.6
                                    # units right of the plot
BAR_H = 0.12                       # the feed bar's thickness
BALL_R = 0.14                      # the basketball icon's radius
SEG_GAP = 0.03                     # air between the delay breakdown's segments
SEG_SHADES = (0.45, 0.7, 1.0)      # their fill opacities, in time order


# ---------------------------------------------------------------- numbers

def curve_marks() -> dict:
    """The lead-lag S-curve over SC_X and the marks on it, all from data.lead_lag_curve():
    peak (s: the trade-rate peak) and at_peak (the curve's share then), half (s: the first
    crossing of 50%, interpolated), at_feed (the curve's own share at data.FEED_DELAY)."""
    c = data.lead_lag_curve()
    off, share = c["offset"].to_numpy(float), c["share"].to_numpy(float)
    i = int(np.argmax(share >= 0.5))  # the first second at or past half
    half = off[i - 1] + (0.5 - share[i - 1]) / (share[i] - share[i - 1]) * (off[i] - off[i - 1])
    peak = float(off[int(np.argmax(c["trade_rate"].to_numpy(float)))])
    shown = (off >= SC_X[0]) & (off <= SC_X[1])
    return {"offset": off[shown], "share": share[shown], "peak": peak,
            "at_peak": float(np.interp(peak, off, share)), "half": float(half),
            "at_feed": float(np.interp(data.FEED_DELAY, off, share))}


def steps(x, y, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Samples about 1 s apart (x ascending) as the vertices of a step line over [lo, hi]: each
    value holds from halfway after the previous sample to halfway before the next. NaN samples
    are skipped and runs of one value merge into one step."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    mid = (x[1:] + x[:-1]) / 2
    start = np.concatenate([[-np.inf], mid])
    end = np.concatenate([mid, [np.inf]])
    keep = (end > lo) & (start < hi)
    y, start, end = y[keep], np.clip(start[keep], lo, hi), np.clip(end[keep], lo, hi)
    first = np.flatnonzero(np.concatenate([[True], y[1:] != y[:-1]]))  # where each run starts
    run_start = start[first]
    run_end = np.concatenate([run_start[1:], [end[-1]]])
    return np.column_stack([run_start, run_end]).ravel(), np.repeat(y[first], 2)


def _runs(line) -> list[tuple[float, float, float]]:
    """A step line from steps() as (start, end, value) runs."""
    xs, ys = line
    return list(zip(xs[0::2], xs[1::2], ys[0::2]))


def _at(line, x: float, side: str = "right") -> float:
    """A step line's value at x: the run starting at x (side="right") or ending at x ("left")."""
    for s, e, v in _runs(line):
        if (s <= x < e) if side == "right" else (s < x <= e):
            return float(v)
    raise ValueError(f"x = {x} is outside the line")


def _clip(line, a: float, b: float) -> list[tuple[float, float]]:
    """A step line's vertices over [a, b] (risers included), left to right."""
    return [pt for s, e, v in _runs(line) if max(s, a) < min(e, b)
            for pt in ((max(s, a), v), (min(e, b), v))]


def g6_window() -> dict:
    """Kalshi and our late model around the basket of data.game6_basket(), over G6_X (seconds
    from the play's timestamp), each as cents moved since its own value at G6_REF, as step lines.

    Kalshi is the last trade at or before each second of Game 6's frame clock
    (data.game6_trades()): the price the lead-lag study uses (ruling R24). The backtest's own
    p_market (a 5 s median) runs a few seconds behind the trades, which would hide the race this
    chart shows. The model is data.game6_model(SIGMA_FIT, delay=FEED_DELAY), as in chapters 3-4
    but fed 12.9 s late. Before this play the two already disagreed by about 2-3¢; measuring
    each from its own value at G6_REF leaves only their reactions to the play.

    Keys: basket; market and model ((xs, ys) step lines, ¢ moved); jump (s: the model's big
    step); start (s: where Kalshi first leads the model by GAP_MIN); moved (Kalshi's ¢ moved
    just before the jump); gap (the vertices around the region between the lines, start to
    jump: Kalshi has moved, our model hasn't)."""
    b = data.game6_basket()
    t0 = b["second"]
    model = data.game6_model(data.SIGMA_FIT, delay=data.FEED_DELAY)
    secs = np.arange(len(model), dtype=float)
    near = (secs >= t0 + G6_X[0] - 2) & (secs <= t0 + G6_X[1] + 2)
    trades = data.game6_trades()
    k = np.searchsorted(trades["second"].to_numpy(float), secs[near], side="right") - 1
    last = np.where(k >= 0, trades["price"].to_numpy(float)[np.maximum(k, 0)], np.nan)
    late = model[near]
    x = secs[near] - t0
    ref = int(np.argmin(np.abs(x - G6_REF)))  # the sample nearest G6_REF
    market = steps(x, last - last[ref], *G6_X)
    moved = steps(x, late - late[ref], *G6_X)
    j = int(np.argmax(np.abs(np.diff(moved[1]))))  # the biggest riser: vertex j to j + 1
    jump = float(moved[0][j])
    start = next(s for s, _, v in _runs(market)
                 if G6_REF < s < jump and v - _at(moved, s) >= GAP_MIN)
    return {"basket": b, "market": market, "model": moved, "jump": jump, "start": start,
            "moved": _at(market, jump, side="left"),
            "gap": _clip(market, start, jump) + _clip(moved, start, jump)[::-1]}


# ---------------------------------------------------------------- drawing helpers

def _axes(x_range, y_range, plot, **kwargs):
    """charts.axes with its plot area's bottom-left corner at (left, bottom)."""
    left, bottom, width, height = plot
    ax = charts.axes(x_range, y_range, width, height, **kwargs)
    corner = ax.c2p(x_range[0], y_range[0])
    return ax.shift(np.array([left - corner[0], bottom - corner[1], 0.0]))


def _text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    return charts._text(s, size, color)  # a label that knows its baseline (for rows of labels)


def _dot(point, color: str = INK) -> Dot:
    return Dot(point, radius=0.08, color=color).set_stroke(BG, 4)


def _dash(start, end, color: str = INK2, width: float = 2) -> DashedLine:
    return DashedLine(start, end, dash_length=0.08, dashed_ratio=0.5, color=color,
                      stroke_width=width)


def _ball() -> VGroup:
    """The basketball icon on a background disc, so nothing behind it shows through."""
    disc = Circle(radius=BALL_R).set_fill(BG, 1).set_stroke(width=0)
    return VGroup(disc, icons.basketball(BALL_R))


def _bar(x0: float, x1: float, y: float, color: str, opacity: float = 1.0,
         height: float = BAR_H) -> Rectangle:
    return (Rectangle(width=x1 - x0, height=height).set_fill(color, opacity).set_stroke(width=0)
            .move_to([(x0 + x1) / 2, y, 0]))


def _row(t: Text, x: float, base: float) -> Text:
    """t centered on x with its baseline at `base` (labels in a row line up)."""
    return charts._put(t, x, base)


def _between(a: float, b: float):
    """A rate function that holds 0 until fraction a of the run, then eases to 1 by fraction b."""
    return lambda t: smooth(min(max((t - a) / (b - a), 0.0), 1.0))


# ---------------------------------------------------------------- the S-curve and our feed

def curve_chart() -> dict:
    """Every part of the race chart (beats 1-6), placed but not on screen yet: Kalshi's average
    move above 0%, our feed's lane below it, on one time axis."""
    m = curve_marks()
    feed = data.FEED_DELAY
    ax = _axes((SC_X[0], SC_X[1], 5), (-SC_LANE, 1.0, 0.5), SC_PLOT,
               x_label=TIME_AXIS, y_label="share of Kalshi's move done",
               x_ticks=list(range(SC_X[0], SC_X[1] + 1, 5)), y_ticks=[0, 0.5, 1.0],
               fmt=style.pct)
    p = ax.c2p

    def at(s: float) -> float:  # the scene x of s seconds
        return p(s, 0)[0]

    games, plays = data.lead_lag_counts()
    k = {"marks": m, "ax": ax}
    k["study"] = charts._put(_text(f"{games} games · {plays:,} scoring plays", NOTE_SIZE, INK2),
                             at(SC_X[1]), charts._base(ax.y_title), align=1)
    k["curve"] = charts.line(ax, m["offset"], m["share"], MARKET, width=4)
    # an observation, no cause claimed: the curve is already rising before the timestamp
    # (ProjectSummary.md §5.3: 20% of the move is done at it)
    k["before0"] = charts._put(_text("moving before 0", NOTE_SIZE, INK2), at(BEFORE0[0]),
                               p(0, BEFORE0[1])[1], align=-1)

    lane_y = p(0, -SC_LANE / 2)[1]
    k["ball"] = _ball().move_to([at(0), lane_y, 0]).set_z_index(3)
    k["basket"] = _text("basket").next_to(k["ball"], LEFT, buff=0.15)

    # the market is fast: trading peaks, then half the move is done
    a, b = p(m["peak"], m["at_peak"]), p(m["half"], 0.5)
    k["dot_a"] = _dot(a)
    k["label_a"] = _text(f"trading peaks: +{m['peak']:g} s").move_to([a[0], p(0, 0.8)[1], 0])
    k["lead_a"] = _dash(k["label_a"].get_bottom() + 0.1 * DOWN, a + 0.12 * UP)
    k["dot_b"] = _dot(b)
    k["guide_b"] = _dash(b + 0.12 * DOWN, p(m["half"], 0))
    label_b = _text(f"half done: +{m['half']:.1f} s")
    k["label_b"] = label_b.move_to(b + np.array([0.22 + label_b.width / 2, -0.32, 0]))

    # our feed's lane: the bar grows with the ball to FEED_DELAY
    lane = _text("our feed")
    k["lane_label"] = charts._put(lane, SC_PLOT[0] - 0.15, lane_y - lane.cap / 2, align=1)
    k["bar"] = _bar(at(0), at(feed), lane_y, MODEL).set_z_index(2)
    k["ball_end"] = np.array([at(feed), lane_y, 0.0])
    top, bottom = p(0, 0)[1], p(0, -SC_LANE)[1]
    lo, hi = at(DELAY_RANGE[0]), at(DELAY_RANGE[1])
    k["band"] = (Rectangle(width=hi - lo, height=top - bottom - 0.12).set_fill(MODEL, 0.18)
                 .set_stroke(width=0).move_to([(lo + hi) / 2, (top + bottom) / 2, 0])
                 .set_z_index(1))
    above = lane_y + BAR_H / 2 + 0.14                     # baseline of the labels over the bar
    below = lane_y - BAR_H / 2 - 0.18                     # top of the labels under it
    k["range_label"] = _row(_text(f"most arrive {DELAY_RANGE[0]:.1f}–{DELAY_RANGE[1]:.1f} s",
                                  NOTE_SIZE, INK2), (lo + hi) / 2, above + 0.06)  # clear of the ball
    t_feed = _text(f"{feed:g} s")
    k["t_feed"] = _row(t_feed, at(feed), below - t_feed.cap)

    # where the time goes: three segments, named over the bar, timed under it
    edges = (0.0, DELAY_STEPS[0], DELAY_STEPS[1], feed)
    k["segments"] = VGroup(*(
        _bar(at(s0) + (SEG_GAP if i else 0), at(s1) - (SEG_GAP if i < 2 else 0), lane_y, MODEL,
             SEG_SHADES[i]) for i, (s0, s1) in enumerate(zip(edges, edges[1:])))).set_z_index(2)
    names = ("scorer", "feed file", "cache")  # where the time goes (the caption says how)
    k["names"] = VGroup(*(_row(_text(n), (at(s0) + at(s1)) / 2, above)
                          for n, s0, s1 in zip(names, edges, edges[1:])))
    k["times"] = VGroup()
    for s in DELAY_STEPS[:2]:
        t = _text(f"{s:g} s", LABEL_SIZE, INK2)
        k["times"].add(_row(t, at(s), below - t.cap))

    # too late: the curve's own share when our feed delivers
    c = p(feed, m["at_feed"])
    k["dot_c"] = _dot(c)
    k["rise"] = _dash(np.array([at(feed), lane_y + BALL_R + 0.06, 0.0]), c + 0.12 * DOWN, MODEL, 3)
    label_c = _text(f"{style.pct(m['at_feed'])} done")
    k["label_c"] = label_c.move_to(c + np.array([0.22 + label_c.width / 2, -0.32, 0]))
    return k


# ---------------------------------------------------------------- one Game 6 basket

def g6_chart() -> dict:
    """Every part of the Game 6 chart (beats 7-9), placed but not on screen yet: both lines as
    cents moved since G6_REF, so they start level and the gap between them is the stale part."""
    w = g6_window()
    feed = data.FEED_DELAY
    ref = f"−{abs(G6_REF):g} s"  # G6_REF is negative (test_g6_window); U+2212 as everywhere
    ax = _axes((G6_X[0], G6_X[1], 10), (G6_Y[0], G6_Y[1], 2), G6_PLOT,
               x_label=TIME_AXIS, y_label=f"¢ moved since {ref}",
               x_ticks=list(range(G6_X[0], G6_X[1] + 1, 10)), y_ticks=[0, 2, 4, 6],
               fmt=style.cents)
    p = ax.c2p
    k = {"window": w, "ax": ax}
    # what the white line is (ruling R24): not the 5 s median "Kalshi" of the other chapters
    k["note"] = charts._put(_text("Kalshi: last trade each second", NOTE_SIZE, INK2),
                            ax.y_title.get_left()[0], p(0, G6_Y[1])[1] - 0.3, align=-1)
    k["market"] = charts.line(ax, *w["market"], MARKET).set_z_index(2)
    k["model"] = charts.line(ax, *w["model"], MODEL, dashed=True).set_z_index(2)
    k["ends"] = charts.end_labels([(k["market"], "Kalshi trades", MARKET),
                                   (k["model"], "our model", MODEL)])
    legend = charts.legend_row([("Kalshi trades", MARKET), (f"our model, {feed:g} s late", MODEL)])
    legend.shift(np.array([p(G6_X[1], 0)[0] - legend.get_right()[0],
                           charts._base(ax.y_title) - charts._base(legend[0][1]), 0.0]))
    k["legend"] = legend

    # x = 0 is the play's timestamp (Kalshi moves before it, so not "when it scored")
    k["ball"] = _ball().move_to(p(0, G6_Y[0]) + (BALL_R + 0.12) * UP).set_z_index(3)
    k["play_line"] = _dash(k["ball"].get_top() + 0.04 * UP, p(0, G6_Y[1]))
    k["play_label"] = _text(f"{w['basket']['team']} basket's timestamp").next_to(
        k["ball"], RIGHT, buff=0.15)

    # 12.9 s late, and the stale gap: Kalshi has moved, our model hasn't yet
    y = p(0, G6_Y[1] - 1.5)[1]
    k["lag"] = DoubleArrow([p(0, 0)[0], y, 0], [p(feed, 0)[0], y, 0], buff=0, stroke_width=2,
                           tip_length=0.12, color=INK2)
    k["lag_label"] = _text(f"{feed:g} s").next_to(k["lag"], UP, buff=0.08)
    k["gap"] = (Polygon(*(p(gx, gy) for gx, gy in w["gap"])).set_fill(LOSS, 0.25)
                .set_stroke(width=0).set_z_index(0))
    return k


# ---------------------------------------------------------------- the takeaway

def takeaway() -> dict:
    """Two ways to win that are closed (struck through) and the one left open."""
    feed = data.FEED_DELAY
    rows = [("out-predict Kalshi", "our model only ties it"),
            ("out-run Kalshi", f"our feed is {feed:g} s late"),
            ("→  how we quote", "the rule in chapter 6")]
    x_main, x_note, ys = -4.6, 0.9, (1.45, 0.45, -0.75)
    k = {"mains": VGroup(), "notes": VGroup(), "strikes": VGroup()}
    for (main, note), y in zip(rows, ys):
        t = _text(main, CAPTION_SIZE, INK)
        charts._put(t, x_main, y - t.cap / 2, align=-1)
        n = _text(note, LABEL_SIZE, INK2)
        charts._put(n, x_note, y - n.cap / 2, align=-1)
        k["mains"].add(t)
        k["notes"].add(n)
    for t in k["mains"][:2]:
        mid = charts._base(t) + 0.45 * t.cap
        k["strikes"].add(Line([t.get_left()[0] - 0.08, mid, 0], [t.get_right()[0] + 0.08, mid, 0],
                              color=INK2, stroke_width=4))
    # a quote band in miniature beside the answer: our bid and ask riding along Kalshi's price
    path = np.array([[0.0, -0.04], [0.22, 0.03], [0.4, -0.01], [0.62, 0.08], [0.85, 0.05]])
    start = k["notes"][2].get_right() + np.array([0.45, -0.02, 0.0])
    price = VMobject(stroke_color=MARKET, stroke_width=3).set_points_as_corners(
        [start + np.array([x, y, 0.0]) for x, y in path])
    k["icon"] = VGroup(price.copy().shift(0.15 * UP).set_stroke(QUOTES, 3), price,
                       price.copy().shift(0.15 * DOWN).set_stroke(QUOTES, 3))
    return k


# ---------------------------------------------------------------- the scene

class Ch05Speed(ExplainerScene):
    chapter = 5

    def construct(self):
        self.open_chapter()
        feed = f"{data.FEED_DELAY:g} s"
        games, plays = data.lead_lag_counts()
        c = curve_chart()
        m = c["marks"]

        # 1. how fast does the market react? (the lead-lag study)
        self.beat("When a team scores, how fast does Kalshi's price react?",
                  FadeIn(c["ax"]), FadeIn(c["ball"]), FadeIn(c["basket"]), run_time=1.2)
        self.beat(f"On average ({plays:,} scoring plays), Kalshi's move fills in like this.",
                  Create(c["curve"], rate_func=linear, run_time=3.0),
                  FadeIn(c["study"], run_time=1.0),
                  FadeIn(c["before0"], run_time=3.0, rate_func=_between(0.4, 0.7)))  # once drawn
        # 2. markers: trading peaks, then half the move is done
        self.beat(f"Trading peaks at +{m['peak']:g} s, and half the move is done by "
                  f"+{m['half']:.1f} s.",
                  Succession(
                      AnimationGroup(FadeIn(c["dot_a"], scale=0.5), Create(c["lead_a"]),
                                     FadeIn(c["label_a"]), run_time=1.0),
                      AnimationGroup(FadeIn(c["dot_b"], scale=0.5), Create(c["guide_b"]),
                                     FadeIn(c["label_b"]), run_time=1.0)))
        # 3. our feed: the basket travels to us
        self.beat(f"Our free feed reports the basket a median {feed} late (measured live over "
                  f"{LIVE_GAMES} games).",
                  Succession(
                      AnimationGroup(FadeOut(c["basket"]), FadeIn(c["lane_label"]), run_time=0.5),
                      AnimationGroup(c["ball"].animate.move_to(c["ball_end"]),
                                     GrowFromEdge(c["bar"], LEFT), rate_func=linear,
                                     run_time=2.2),
                      AnimationGroup(FadeIn(c["t_feed"]), FadeIn(c["band"]),
                                     FadeIn(c["range_label"]), run_time=0.7)))
        # 4. where the time goes
        cache = round(data.FEED_DELAY - DELAY_STEPS[1])
        self.beat("The scorer logs the play, the file is republished, then a cache adds about "
                  f"{cache} s.",
                  Succession(
                      AnimationGroup(FadeOut(c["band"]), FadeOut(c["range_label"]),
                                     ReplacementTransform(c["bar"], c["segments"]), run_time=0.8),
                      AnimationGroup(FadeIn(c["names"]), FadeIn(c["times"]), run_time=0.8)))
        # 5. too late: the curve's own value when our feed delivers
        about = style.pct(round(m["at_feed"], 1))
        dim = VGroup(c["before0"], c["dot_a"], c["lead_a"], c["label_a"], c["dot_b"],
                     c["guide_b"], c["label_b"], c["names"], c["times"])
        self.beat(f"When our feed delivers, about {about} of Kalshi's move is already over "
                  f"({style.pct(NIGHT_SHARE)} the night we measured).",
                  Succession(
                      dim.animate(run_time=0.5).set_opacity(0.3),
                      Create(c["rise"], run_time=1.0),
                      AnimationGroup(FadeIn(c["dot_c"], scale=0.5), FadeIn(c["label_c"]),
                                     run_time=0.6)))
        self.clear_stage()

        # 6. one real basket in Game 6
        g = g6_chart()
        self.beat("A real Game 6 basket: Kalshi's trades move up, starting even before the play's "
                  "timestamp.",
                  Succession(
                      AnimationGroup(FadeIn(g["ax"]), FadeIn(g["note"]), FadeIn(g["ball"]),
                                     Create(g["play_line"]), FadeIn(g["play_label"]),
                                     run_time=0.9),
                      AnimationGroup(Create(g["market"], rate_func=linear),
                                     FadeIn(g["legend"][0]), FadeIn(g["ends"][0]),
                                     run_time=2.0)))
        self.beat(f"Our model, fed {feed} late, jumps only after Kalshi has moved.",
                  Succession(
                      AnimationGroup(Create(g["model"], rate_func=linear),
                                     FadeIn(g["legend"][1]), run_time=2.0),
                      AnimationGroup(FadeIn(g["ends"][1]), GrowFromEdge(g["lag"], LEFT),
                                     FadeIn(g["lag_label"]), run_time=0.8)))
        self.beat("In the red gap, quotes centered on our model would sit at the old price: "
                  "easy pick-offs.",
                  FadeIn(g["gap"]), run_time=1.0)
        self.clear_stage()

        # 7. takeaway
        t = takeaway()
        self.beat("We can't out-predict Kalshi or out-run it. The edge has to come from how we "
                  "quote.",
                  # only introducers (FadeIn, Create) in here: a Succession adds the mobject of
                  # any other step to the scene when it starts, before that step's turn
                  Succession(*(
                      step for i in range(2) for step in (
                          AnimationGroup(FadeIn(t["mains"][i]), FadeIn(t["notes"][i]),
                                         run_time=0.6),
                          Create(t["strikes"][i], run_time=0.5))),
                      AnimationGroup(FadeIn(t["mains"][2]), FadeIn(t["notes"][2]),
                                     Create(t["icon"]), run_time=0.8)))
        self.close_chapter()


# ---------------------------------------------------------------- tests

def _texts(*mobs: Mobject) -> list[Text]:
    return [t for m in mobs for t in m.get_family() if isinstance(t, Text)]


def _overlap(a: Mobject, b: Mobject, pad: float = 0.04) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _clashes(texts: list[Text]) -> list[tuple[str, str]]:
    return [(a.text, b.text) for i, a in enumerate(texts) for b in texts[i + 1:] if _overlap(a, b)]


def test_live_constants():
    """The typed live-feed numbers agree with data.FEED_DELAY (ruling R8)."""
    assert DELAY_STEPS[-1] == data.FEED_DELAY
    assert list(DELAY_STEPS) == sorted(DELAY_STEPS) and DELAY_STEPS[0] > 0
    assert DELAY_RANGE[0] < data.FEED_DELAY < DELAY_RANGE[1]
    assert 0 < NIGHT_SHARE < 1 and LIVE_GAMES > 0


def test_curve_marks():
    """Spec section 9: trading peaks at +1 s, half by +3.1 s, ~89% done at +12.9 s."""
    m = curve_marks()
    assert m["peak"] == 1 and f"{m['half']:.1f}" == "3.1"
    assert style.pct(m["at_feed"]) == "89%" and style.pct(round(m["at_feed"], 1)) == "90%"
    assert m["offset"][0] == SC_X[0] and m["offset"][-1] == SC_X[1]


def test_steps():
    xs, ys = steps([0, 1, 2, 3, 4], [5, 5, 7, 7, 6], -0.5, 4.5)
    assert list(xs) == [-0.5, 1.5, 1.5, 3.5, 3.5, 4.5] and list(ys) == [5, 5, 7, 7, 6, 6]
    xs, ys = steps([0, 1, 2], [1, np.nan, 3], 0, 2)  # a NaN sample is skipped
    assert list(xs) == [0, 1, 1, 2] and list(ys) == [1, 1, 3, 3]


def test_step_helpers():
    line = steps([0, 1, 2, 3], [0, 0, 2, 5], -0.5, 3.5)  # 0 until 1.5, 2 until 2.5, then 5
    assert _at(line, 1.5) == 2 and _at(line, 1.5, side="left") == 0 and _at(line, 3.5, "left") == 5
    assert _clip(line, 1.0, 3.0) == [(1.0, 0), (1.5, 0), (1.5, 2), (2.5, 2), (2.5, 5), (3.0, 5)]


def test_g6_window():
    """What beats 7-9 say: Kalshi's trades start moving before the timestamp; our late model
    doesn't move until +12.9 s, by when Kalshi has moved 3+ cents; the gap lies between them."""
    w = g6_window()
    assert G6_X[0] < G6_REF < 0
    assert abs(w["jump"] - data.FEED_DELAY) < 0.51  # per-second samples: within half a second
    assert w["start"] < 0 and w["moved"] >= 3
    xs, ys = w["model"]
    assert np.abs(ys[xs < w["jump"]]).max() < 0.5    # flat until its jump
    for xs, ys in (w["market"], w["model"]):
        assert xs[0] == G6_X[0] and xs[-1] == G6_X[1] and np.all(np.diff(xs) >= 0)
        assert G6_Y[0] < ys.min() and ys.max() < G6_Y[1]
    gx = np.array([x for x, _ in w["gap"]])
    assert gx.min() == w["start"] and gx.max() == w["jump"]
    edges = np.unique(gx)
    mids = (edges[1:] + edges[:-1]) / 2  # between vertices, so off every riser
    assert all(_at(w["model"], x) < _at(w["market"], x) for x in mids)  # Kalshi above throughout


def test_layout():
    """Nothing leaves the stage, and no two labels that share the screen overlap."""
    c, g, t = curve_chart(), g6_chart(), takeaway()
    screens = {  # what is on screen together, per beat (the curve chart's labels accumulate)
        "curve 2": [c["ax"], c["study"], c["basket"], c["before0"], c["dot_a"], c["label_a"],
                    c["label_b"]],
        "curve 3": [c["ax"], c["study"], c["before0"], c["label_a"], c["label_b"],
                    c["lane_label"], c["t_feed"], c["range_label"]],
        "curve 5": [c["ax"], c["study"], c["before0"], c["label_a"], c["label_b"],
                    c["lane_label"], c["t_feed"], c["names"], c["times"], c["label_c"]],
        "g6": [g["ax"], g["note"], g["legend"], g["ends"], g["play_label"], g["lag_label"]],
        "takeaway": [t["mains"], t["notes"]],
    }
    for name, parts in screens.items():
        assert not _clashes(_texts(*parts)), (name, _clashes(_texts(*parts)))
    for k in (c, g, t):
        for name, part in k.items():
            if isinstance(part, Mobject):
                box = VGroup(part)
                assert box.get_top()[1] <= style.STAGE_TOP + 0.01, (name, box.get_top()[1])
                assert box.get_bottom()[1] >= style.STAGE_BOTTOM - 0.01, (name, box.get_bottom()[1])
                assert style.in_safe_area(box), name
    for seg, name in zip(c["segments"], c["names"]):  # each name fits over its own segment
        assert name.width <= seg.width + 2 * SEG_GAP + 0.3, name.text
    ball_top, ball_bottom = c["ball_end"][1] + BALL_R, c["ball_end"][1] - BALL_R
    assert c["range_label"].get_bottom()[1] > ball_top + 0.08  # the labels by the arriving ball
    assert c["t_feed"].get_top()[1] < ball_bottom - 0.03       # stay clear of it
    # the curve stays under "moving before 0", and left of the trading-peak leader
    m, at = c["marks"], (lambda s: c["ax"].c2p(s, 0)[0])
    right = (c["before0"].get_right()[0] - at(0)) / (at(1) - at(0))  # in seconds
    assert c["ax"].c2p(0, np.interp(right, m["offset"], m["share"]))[1] < \
        c["before0"].get_bottom()[1] - 0.1
    assert c["before0"].get_right()[0] < c["lead_a"].get_left()[0] - 0.15
    # Game 6: the lag arrow clears Kalshi's line under it; the play label sits below the lines
    w, p = g["window"], g["ax"].c2p
    xs, ys = w["market"]
    assert g["lag"].get_bottom()[1] > p(0, ys[(xs >= 0) & (xs <= w["jump"])].max())[1] + 0.2
    assert g["play_label"].get_top()[1] < p(0, min(0.0, *w["model"][1]))[1] - 0.15
    assert g["note"].get_right()[0] < p(0, 0)[0] - 0.3                # left of the play line


TESTS = [test_live_constants, test_curve_marks, test_steps, test_step_helpers, test_g6_window,
         test_layout]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch05_speed): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
