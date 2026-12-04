"""Chapter 3: how the model works.

The score margin as a random walk (Stern, 1994). Fifty made-up futures fan out from "home +5 with
12 min left", pile up at the buzzer and smooth into a bell curve, and the bell's area above 0 is
the win probability. Less time left narrows the bell; a bigger sigma widens it. The fan then
smooths into a cone and the formula is built from the picture one symbol at a time. Then sigma's
fit on 2015-23, its check and calibration on 2024-25 (only there: chapter 4 shows the same sigma
running too extreme on the Kalshi-era games), and the model live on Game 6 of the 2025 Finals.

Every probability on screen is data.stern_prob (src/stern.py) through style.pct; the fit numbers
are data.sigma_fit(); Game 6 is data.game6("tuned", 0.0).frame (the live score) and
data.game6_model(SIGMA_FIT).

Render:  uv run --group video python video/render.py --chapters 3 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch03_model.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.special import ndtri  # noqa: E402

import charts  # noqa: E402
import data  # noqa: E402
import mathtex  # noqa: E402
from scene import ExplainerScene  # noqa: E402  (imports style, then manim)
from style import (AXIS, BASELINE, BG, INK, INK2, LABEL_SIZE, MODEL, NOTE_SIZE,  # noqa: E402
                   STAGE_HALF_W, in_safe_area, label, pct)
from manim import (DL, DOWN, LEFT, RIGHT, UL, UP, Animation, AnimationGroup, Arrow,  # noqa: E402
                   Create, DashedLine, Dot, DoubleArrow, FadeIn, FadeOut, GrowArrow, GrowFromCenter,
                   GrowFromEdge, Line, Mobject, ReplacementTransform, RoundedRectangle, Succession,
                   Text, Transform, TransformFromCopy, ValueTracker, VGroup, VMobject, Wait,
                   linear)

# ---- the made-up example (spec "[A]"): its inputs are typed here; every probability it shows
# ---- comes from data.stern_prob

SIGMA = data.SIGMA_FIT       # 19.64, fitted on 2015-23 (data.sigma_fit)
GAME = 48                    # minutes in regulation
STEP = 0.25                  # minutes per random-walk step
N_PATHS = 50
SEED = 473                   # np.random.default_rng(473): the fan of futures
LEAD_A, LEFT_A = 5, 12       # home +5 with 12 min left
LEFT_B = 2                   # the same lead with 2 min left
LEAD_C, LEFT_C = 10, 24      # home +10 at halftime
SIGMAS = (12, 16, SIGMA)     # the sigma slider's stops
TILT_PRE = 0.75              # pregame odds for the "what a favorite's drift does" tilt
PAST_SEED = 54               # the made-up game so far: a random-walk bridge from 0 to +5
BIN = 8                      # points of final margin per histogram bin

FORMULA = r"P(\mathrm{home\ wins}) = \Phi\left(\frac{m + \mu\tau}{\sigma\sqrt{\tau}}\right)"
LHS = r"P(\mathrm{home\ wins})"
# FORMULA's glyph indices (printed and checked in test_formula_glyphs): 0-10 "P(home wins)",
# 11 "=", 12 Phi, 13 "(", 14 m, 15 "+", 16 mu, 17 tau (numerator), 18 sigma, 19 root sign,
# 20 tau (under the root), 21 ")", 22 fraction bar, 23 the root's overline
G_EQ, G_PHI, G_LPAR, G_M, G_PLUS, G_MU, G_TAU_TOP = 11, 12, 13, 14, 15, 16, 17
G_SIGMA, G_ROOT, G_TAU, G_RPAR, G_BAR, G_ROOT_BAR = 18, 19, 20, 21, 22, 23

# ---- layout of the margin chart (beats 1-14), in scene units

X0, X1 = -5.9, 2.5           # plot left / right: minute 0 and the buzzer
Y0, Y1 = -1.25, 1.9          # plot bottom / top: margins M_LO and M_HI
M_LO, M_HI = -40, 40
Y_TITLE = "score margin, home − away (pts)"
Y_TITLE_SHORT = "margin (pts)"  # from beat 7, so the slider / formula row has room
PEAK = 1.3                   # every bell's width at its peak
FAN_OP, FAN_DIM = 0.35, 0.12
BELL_FILL, SHADE_FILL, SHADE_BRIGHT = 0.16, 0.6, 0.9
CONE_FILL = 0.1
COUNTER_SIZE = 40
COUNTER_X, COUNTER_Y = X1 + PEAK + 0.3, 0.95
ROW_Y = 2.62                 # the slider / formula row, right of the y-axis title
FORMULA_SIZE = 36

# ---- Game 6 (beat 19)

HOME, AWAY = "IND", "OKC"    # Game 6: OKC at Indiana (checked in test_game6_ticker)

# ---- calibration (beats 17-18)

# The caption's example, from sigma_results.md ("When the model says 75%, the home team wins
# about 75% of the time"): its four 0.7-0.8 buckets predict 0.75 and land within 3 points
# (checked in test_calibration_example).
CALIB_SAYS = 75


def calibration_misses(buckets):
    """The calibration buckets more than 3 points off the diagonal (data.sigma_fit's within-3
    rule, so there are 40 - within_3 of them), and those in the tenth of predicted probability
    that holds the most of them (sigma_results.md: "The 0.2–0.3 bucket is the one repeat miss")."""
    off = np.round((buckets["actual"] - buckets["predicted"]).abs() * 1000) > 30
    misses = buckets[off]
    tenth = np.floor(misses["predicted"] * 10)
    return misses, misses[tenth == tenth.mode().iloc[0]]


def signed(v: float) -> str:
    """A margin tick: "+20", "0", "−20"."""
    return "0" if v == 0 else f"+{v:g}" if v > 0 else f"−{-v:g}"


def mx(minute):
    """Scene x of a game minute on the margin chart."""
    return X0 + np.asarray(minute, dtype=float) / GAME * (X1 - X0)


def my(margin):
    """Scene y of a margin on the margin chart."""
    return Y0 + (np.asarray(margin, dtype=float) - M_LO) / (M_HI - M_LO) * (Y1 - Y0)


def pt(minute: float, margin: float) -> np.ndarray:
    return np.array([float(mx(minute)), float(my(margin)), 0.0])


def corners(xs, ys, color: str, width: float = 2.0, opacity: float = 1.0) -> VMobject:
    """A polyline through scene points (xs, ys)."""
    pts = np.column_stack([xs, ys, np.zeros(len(xs))])
    return VMobject(stroke_color=color, stroke_width=width,
                    stroke_opacity=opacity).set_points_as_corners(pts)


def redraw(build, *trackers: ValueTracker) -> Mobject:
    """always_redraw that rebuilds only when one of `trackers` has moved, so holds stay cheap.

    The last-drawn tracker values live on each mobject, not in the closure: animations copy the
    mobject (FadeIn's start and target), and a shared memo would let a copy's rebuild mark the
    real mobject as current."""
    def key() -> tuple[float, ...]:
        return tuple(t.get_value() for t in trackers)

    def update(m):
        k = key()
        if getattr(m, "drawn_at", None) != k:
            m.become(build())
            m.drawn_at = k

    mob = build()
    mob.drawn_at = key()
    return mob.add_updater(update)


def fly(source: Mobject, glyph: Mobject, **kwargs) -> TransformFromCopy:
    """A copy of `source` flies into a formula glyph that isn't on stage yet.

    An introducer, so the glyph joins the stage when this step of a Succession starts. Otherwise
    the Succession adds it at the start of the whole beat, and it shows in its final spot early."""
    return TransformFromCopy(source, glyph, introducer=True, **kwargs)


class Drive(Animation):
    """Move a ValueTracker to `target`, starting from wherever it is when the animation begins.

    `tracker.animate` inside a Succession / AnimationGroup puts the tracker in a Group on stage,
    and a tracker's value is its x coordinate, so beat()'s safe-area check trips on it. Drive
    animates an empty Mobject instead (no points, never drawn) and sets the tracker itself."""

    def __init__(self, tracker: ValueTracker, target: float, **kwargs):
        self.tracker, self.target, self.start = tracker, float(target), tracker.get_value()
        super().__init__(Mobject(), **kwargs)

    def begin(self) -> None:
        self.start = self.tracker.get_value()
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        self.tracker.set_value(self.start + (self.target - self.start) * self.rate_func(alpha))


# ---- the random walk ----------------------------------------------------------------------------

def walk_steps() -> np.ndarray:
    """Standard-normal steps, 50 paths x 96 (24 min of 0.25-min steps).

    The brief's walk: default_rng(473), per-step SD 19.64 sqrt(0.25 / 48), mu = 0. Its first 48
    columns are the 12-min fan; 48 more from the same generator extend it for the halftime
    example. Divided by that SD, so any sigma can scale them."""
    rng = np.random.default_rng(SEED)
    sd = SIGMA * np.sqrt(STEP / GAME)
    first = rng.normal(0.0, sd, size=(N_PATHS, round(LEFT_A / STEP)))
    more = rng.normal(0.0, sd, size=(N_PATHS, round((LEFT_C - LEFT_A) / STEP)))
    return np.hstack([first, more]) / sd


def fan_xy(z: np.ndarray, lead: float, left: float, sigma: float, pre: float):
    """(minutes, margins) of the fan from (48 - left, lead) to the buzzer: minutes (n + 1,),
    margins (paths, n + 1). The last step is partial when `left` isn't whole steps, so the fan
    changes smoothly with `left`; the drift is mu = sigma Phi^-1(pre) points per game."""
    n = max(1, int(np.ceil(left / STEP - 1e-9)))
    dt = np.full(n, STEP)
    dt[-1] = left - STEP * (n - 1)
    mu = sigma * ndtri(pre)
    steps = z[:, :n] * sigma * np.sqrt(dt / GAME) + mu * dt / GAME
    ys = lead + np.hstack([np.zeros((len(z), 1)), np.cumsum(steps, axis=1)])
    xs = GAME - left + np.concatenate([[0.0], np.cumsum(dt)])
    return xs, ys


def past_path():
    """The made-up game so far: a random walk (sigma 19.64, 0.25-min steps) bridged from a tie at
    tip-off to home +5 with 12 min left. Minutes and margins."""
    rng = np.random.default_rng(PAST_SEED)
    end = GAME - LEFT_A
    n = round(end / STEP)
    w = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, SIGMA * np.sqrt(STEP / GAME), n))])
    t = np.linspace(0.0, end, n + 1)
    return t, w + t / end * (LEAD_A - w[-1])


# ---- bells and piles ----------------------------------------------------------------------------

def bell_ys(mean: float, sd: float, n: int = 241) -> np.ndarray:
    return np.linspace(max(M_LO, mean - 3.6 * sd), min(M_HI, mean + 3.6 * sd), n)


def bell_width(ys: np.ndarray, mean: float, sd: float) -> np.ndarray:
    """The bell drawn sideways at the buzzer: the same width PEAK at every bell's peak."""
    return PEAK * np.exp(-0.5 * ((ys - mean) / sd) ** 2)


def outline(ys: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """A closed shape on the buzzer line: up the line, out along `widths`, back down."""
    x = float(mx(GAME))
    yy = my(ys)
    pts = [[x, yy[0], 0.0], *([x + w, y, 0.0] for w, y in zip(widths, yy)), [x, yy[-1], 0.0],
           [x, yy[0], 0.0]]
    return np.array(pts)


def shape(points: np.ndarray, fill: str, fill_opacity: float, stroke: str | None = None,
          stroke_width: float = 0.0) -> VMobject:
    m = VMobject().set_points_as_corners(points)
    return m.set_fill(fill, fill_opacity).set_stroke(stroke or fill, stroke_width,
                                                     opacity=1 if stroke_width else 0)


def pile(ends: np.ndarray, sd: float):
    """Where each path's final margin sits in the pile at the buzzer, and the pile's width at any
    margin. Bins of BIN points; two rows of dots per bin; spaced so the pile's expected peak is
    PEAK wide, like the bell's."""
    dx = 2 * PEAK * sd * np.sqrt(2 * np.pi) / (len(ends) * BIN)
    dy = 0.36 * (my(BIN) - my(0))
    bins = np.floor((ends - M_LO) / BIN).astype(int)
    spots = np.zeros((len(ends), 3))
    for b in np.unique(bins):
        members = np.flatnonzero(bins == b)
        members = members[np.argsort(ends[members])]
        center = float(my(M_LO + BIN * (b + 0.5)))
        for k, i in enumerate(members):
            spots[i] = [float(mx(GAME)) + (k // 2 + 0.5) * dx, center + (0.5 - k % 2) * dy, 0.0]
    counts = np.bincount(bins, minlength=(M_HI - M_LO) // BIN + 1)

    def width(ys: np.ndarray) -> np.ndarray:
        b = np.clip(np.floor((ys - M_LO) / BIN).astype(int), 0, len(counts) - 1)
        return counts[b] * dx / 2
    return spots, width


# ---- the margin chart and its state --------------------------------------------------------------

class Picture:
    """The margin chart of beats 1-14: the axes, ValueTrackers for the example's state, and
    builders that draw each piece from that state."""

    def __init__(self):
        ax = charts.axes((0, GAME, 12), (M_LO, M_HI, 10), X1 - X0, Y1 - Y0, "game time (min)",
                         Y_TITLE, x_ticks=[0, 12, 24, 36, 48], y_ticks=[-40, -20, 0, 20, 40],
                         fmt=signed)
        ax.shift(pt(GAME / 2, 0) - ax.c2p(GAME / 2, 0))
        self.ax = ax
        self.lead, self.left = ValueTracker(LEAD_A), ValueTracker(LEFT_A)
        self.sigma, self.pre = ValueTracker(SIGMA), ValueTracker(0.5)
        self.cut = ValueTracker(M_HI)          # the shading covers final margins above this
        self.fan_op = ValueTracker(FAN_OP)
        self.shade_op = ValueTracker(SHADE_FILL)
        self.z = walk_steps()

    def trackers(self) -> tuple[ValueTracker, ...]:
        return (self.lead, self.left, self.sigma, self.pre)

    def state(self) -> tuple[float, float, float, float]:
        return tuple(t.get_value() for t in self.trackers())

    def mean_sd(self) -> tuple[float, float]:
        """Center and spread of the final margin: m + mu tau and sigma sqrt(tau)."""
        lead, left, sigma, pre = self.state()
        return lead + sigma * ndtri(pre) * left / GAME, sigma * np.sqrt(left / GAME)

    def prob(self) -> float:
        """The shaded share: P(final margin > cut), from src/stern.py."""
        lead, left, sigma, pre = self.state()
        return data.stern_prob(lead - self.cut.get_value(), left, sigma, pre)

    def fan(self) -> VGroup:
        xs, ys = fan_xy(self.z, *self.state())
        op = self.fan_op.get_value()
        return VGroup(*(corners(mx(xs), my(y), INK2, 1.5, op) for y in ys))

    def bell_fill(self) -> VMobject:
        mean, sd = self.mean_sd()
        ys = bell_ys(mean, sd)
        return shape(outline(ys, bell_width(ys, mean, sd)), INK2, BELL_FILL)

    def bell_line(self) -> VMobject:
        mean, sd = self.mean_sd()
        ys = bell_ys(mean, sd)
        return shape(outline(ys, bell_width(ys, mean, sd)), INK2, 0.0, INK2, 2)

    def shade(self) -> VMobject:
        mean, sd = self.mean_sd()
        ys = bell_ys(mean, sd)
        lo = max(self.cut.get_value(), ys[0])
        if lo >= ys[-1] - 1e-6:
            return VMobject()
        part = np.linspace(lo, ys[-1], 121)
        return shape(outline(part, bell_width(part, mean, sd)), MODEL, self.shade_op.get_value())

    def counter(self) -> Text:
        t = label(pct(self.prob()), COUNTER_SIZE)
        return t.move_to([COUNTER_X + t.width / 2, COUNTER_Y, 0])

    def dot(self) -> Dot:
        lead, left, _, _ = self.state()
        return Dot(pt(GAME - left, lead), radius=0.08, color=INK).set_stroke(BG, 3)

    def cone_curves(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Minutes, then the fan's upper edge, center and lower edge (mean +- one SD)."""
        lead, left, sigma, pre = self.state()
        s = np.linspace(0.0, left, round(left / STEP) + 1)
        mean = lead + sigma * ndtri(pre) * s / GAME
        half = sigma * np.sqrt(s / GAME)
        return GAME - left + s, mean + half, mean, mean - half

    def cone(self) -> VGroup:
        xs, hi, mid, lo = self.cone_curves()
        px = mx(xs)
        ring = np.column_stack([np.concatenate([px, px[::-1]]), my(np.concatenate([hi, lo[::-1]])),
                                np.zeros(2 * len(px))])
        fill = shape(np.vstack([ring, ring[:1]]), INK2, CONE_FILL)
        return VGroup(fill, *(corners(px, my(c), INK2, 1.5) for c in (hi, mid, lo)))

    def drift(self) -> VGroup:
        """The fan's center line, dashed: m + mu s over the time left."""
        xs, _, mid, _ = self.cone_curves()
        return DashedLine(pt(xs[0], mid[0]), pt(xs[-1], mid[-1]), color=MODEL, stroke_width=4,
                          dash_length=0.12)


def dot_tag(text: str, dot_point: np.ndarray) -> Text:
    """A label just above-left of the example's dot."""
    t = label(text)
    return t.move_to(dot_point + np.array([-0.12 - t.width / 2, 0.24 + t.height / 2, 0.0]))


def pregame_tag(pre: float) -> Text:
    """Home's pregame chance, under the cone (beat 13), live while the demo tilt runs. It ends
    well short of the buzzer line."""
    t = label(f"home's pregame chance: {pct(pre)}", LABEL_SIZE, INK2)
    return t.move_to(pt(GAME - LEFT_C - 6, -30) + RIGHT * t.width / 2)


class Slider(VGroup):
    """A sigma slider: track, ticks at SIGMAS with their values, and a knob that follows a
    tracker."""

    LO, HI, LENGTH = 10.0, 22.0, 3.6

    def __init__(self, sigma: ValueTracker, x_left: float, y: float):
        super().__init__()
        sym = mathtex.math(r"\sigma", FORMULA_SIZE)
        sym.move_to([x_left + sym.width / 2, y, 0])
        self.x0 = sym.get_right()[0] + 0.3
        track = Line([self.x0, y, 0], [self.x0 + self.LENGTH, y, 0], color=AXIS, stroke_width=4)
        ticks, values = VGroup(), VGroup()
        for s in SIGMAS:
            x = self.sx(s)
            ticks.add(Line([x, y - 0.08, 0], [x, y + 0.08, 0], color=INK2, stroke_width=2))
            values.add(label(f"{s:g}", NOTE_SIZE, INK2).next_to([x, y + 0.08, 0], UP, buff=0.08))
        # The knob moves rather than redraws, so FadeIn's faded copy of it stays faded.
        self.knob = Dot([self.sx(sigma.get_value()), y, 0], radius=0.1, color=INK)
        self.knob.set_stroke(BG, 3).add_updater(
            lambda d: d.move_to([self.sx(sigma.get_value()), y, 0]))
        self.add(sym, track, ticks, values, self.knob)

    def sx(self, s: float) -> float:
        return self.x0 + (s - self.LO) / (self.HI - self.LO) * self.LENGTH


def place_formula(eq: VGroup, after: Mobject) -> VGroup:
    """The formula on the top row, just right of `after` (the y-axis title)."""
    return eq.move_to([after.get_right()[0] + 0.55 + eq.width / 2, ROW_Y, 0])


def axes_in(ax) -> AnimationGroup:
    """Draw a charts.axes: lines first, then its text fades in."""
    texts = [m for m in (ax.x_tick_labels, ax.y_tick_labels, ax.x_title, ax.y_title)
             if m is not None]
    lines = [m for m in ax.submobjects if all(m is not t for t in texts)]
    return AnimationGroup(Create(VGroup(*lines)), FadeIn(VGroup(*texts)), run_time=1.0)


# ---- Game 6 --------------------------------------------------------------------------------------

def ticker_text(margin: int, period: int, secs_left: float) -> str:
    """Scoreboard line from the live score: "IND +7 · Q3 5:12" (only the margin is known)."""
    lead = "Tied" if margin == 0 else f"{HOME} +{margin}" if margin > 0 else f"{AWAY} +{-margin}"
    if secs_left <= 0:
        return f"{lead} · Final"
    whole = int(secs_left - (4 - period) * 720)  # seconds left in the quarter (no OT in Game 6)
    return f"{lead} · Q{period} {whole // 60}:{whole % 60:02d}"


def game6_series():
    """The live score and our model on Game 6, per frame second: elapsed game minutes (never
    decreasing), margin, period, secs_left, model (P(IND wins), %)."""
    frame = data.game6("tuned", 0.0).frame  # delay 0: the live score, not the late feed
    model = data.game6_model(SIGMA)
    elapsed = np.maximum.accumulate((GAME * 60 - frame["secs_left"].to_numpy()) / 60)
    return (elapsed, frame["margin"].to_numpy(), frame["period"].to_numpy(),
            frame["secs_left"].to_numpy(), np.asarray(model, dtype=float))


# ---- the scene -----------------------------------------------------------------------------------

class Ch03Model(ExplainerScene):
    chapter = 3

    def construct(self):
        self.open_chapter()
        pic = Picture()
        parts = self.random_walk(pic)
        self.sigma_beats(pic, parts)
        eq = self.formula_beats(pic, parts)
        self.clear_stage(eq[G_SIGMA])  # the formula's sigma stays: the fit gives its value
        self.fit_beats(eq[G_SIGMA])
        self.clear_stage()
        self.calibration_beat()
        self.clear_stage()
        self.game6_beat()
        self.close_chapter()

    # beats 1-6: the walk, the pile, the bell, the share above 0, less time left
    def random_walk(self, pic: Picture) -> dict:
        ax = pic.ax
        t, y = past_path()
        past = corners(mx(t), my(y), INK, 3)
        dot = redraw(pic.dot, *pic.trackers())
        tag = redraw(lambda: dot_tag(f"home +{LEAD_A}, {round(pic.left.get_value())} min left",
                                     pt(GAME - pic.left.get_value(), pic.lead.get_value())),
                     *pic.trackers())
        dot.set_z_index(2)  # above the fan, the cone and the label arrows
        tag.set_z_index(2)
        self.beat("The model needs only the margin and the time left.",
                  Succession(axes_in(ax), Create(past, run_time=1.5, rate_func=linear),
                             AnimationGroup(FadeIn(dot), FadeIn(tag), run_time=0.5)))
        self.add(ax)  # regroup the axes parts the animation added one by one

        fan = redraw(pic.fan, *pic.trackers(), pic.fan_op)
        self.beat("Treat the rest of the game as a random walk (Stern, 1994).",
                  Create(fan, lag_ratio=0, run_time=2.0, rate_func=linear))

        xs, ys = fan_xy(pic.z, LEAD_A, LEFT_A, SIGMA, 0.5)
        mean, sd = pic.mean_sd()
        spots, pile_width = pile(ys[:, -1], sd)
        ends = VGroup(*(Dot(pt(GAME, e), radius=0.05, color=INK) for e in ys[:, -1]))
        self.beat("Pile up each future's final margin at the buzzer.",
                  Succession(AnimationGroup(FadeIn(ends), Drive(pic.fan_op, FAN_DIM),
                                            run_time=0.7),
                             AnimationGroup(*(d.animate.move_to(s) for d, s in zip(ends, spots)),
                                            run_time=1.4)))

        grid_ys = bell_ys(mean, sd)
        hist = shape(outline(grid_ys, pile_width(grid_ys)), INK2, BELL_FILL, INK2, 2)
        bell = shape(outline(grid_ys, bell_width(grid_ys, mean, sd)), INK2, BELL_FILL, INK2, 2)
        self.beat("With endless futures, the pile becomes a smooth bell curve.",
                  Succession(AnimationGroup(FadeIn(hist), FadeOut(ends), run_time=0.6),
                             Transform(hist, bell, run_time=1.3)))
        bell_fill = redraw(pic.bell_fill, *pic.trackers())
        shade = redraw(pic.shade, *pic.trackers(), pic.cut, pic.shade_op)
        bell_line = redraw(pic.bell_line, *pic.trackers())
        self.remove(hist)
        self.add(bell_fill, shade, bell_line)

        zero = DashedLine(pt(GAME, 0), pt(GAME, 0) + RIGHT * (PEAK + 0.15), color=INK2,
                          stroke_width=2, dash_length=0.07)
        count = redraw(pic.counter, *pic.trackers(), pic.cut)
        sub = mathtex.math(LHS, 24, INK2)
        sub.move_to([COUNTER_X + sub.width / 2, COUNTER_Y - 0.5, 0])
        self.beat("Win probability: the share of futures where home ends ahead.",
                  Succession(AnimationGroup(Create(zero), FadeIn(count), FadeIn(sub), run_time=0.6),
                             Drive(pic.cut, 0, run_time=2.0)))

        # the game so far belongs to the 12-min example: it goes before the dot moves on
        self.beat(f"Same +{LEAD_A} lead with {LEFT_B} minutes left: narrower fan, bigger share.",
                  Succession(AnimationGroup(Drive(pic.fan_op, FAN_OP), FadeOut(past), run_time=0.5),
                             Drive(pic.left, LEFT_B, run_time=2.5)))
        return {"dot": dot, "tag": tag, "fan": fan, "sub": sub, "count": count, "zero": zero,
                "bell_fill": bell_fill, "shade": shade, "bell_line": bell_line}

    # beats 7-8: sigma
    def sigma_beats(self, pic: Picture, parts: dict) -> None:
        tag = dot_tag(f"home +{LEAD_C} at halftime", pt(GAME - LEFT_C, LEAD_C))
        slider = Slider(pic.sigma, place_formula(mathtex.math(FORMULA, FORMULA_SIZE),
                                                 pic.ax.y_title).get_left()[0], ROW_Y - 0.08)
        # A faded-out redraw still sits on stage until the beat ends: freeze it, or the moving
        # trackers rebuild it at full opacity.
        parts["tag"].clear_updaters()
        # The slider and then the formula share the top row with the y-axis title: shorten it.
        short_title = label(Y_TITLE_SHORT, LABEL_SIZE, INK2)
        short_title.move_to(pic.ax.y_title, aligned_edge=LEFT)
        self.beat(f"Now home +{LEAD_C} at halftime. σ: how far the margin can swing.",
                  Succession(AnimationGroup(FadeOut(parts["tag"]), FadeOut(pic.ax.y_title),
                                            run_time=0.4),  # one title at a time: no overlap
                             AnimationGroup(Drive(pic.lead, LEAD_C),
                                            Drive(pic.left, LEFT_C),
                                            Drive(pic.sigma, SIGMAS[0]), run_time=1.8),
                             AnimationGroup(FadeIn(tag), FadeIn(slider), FadeIn(short_title),
                                            run_time=0.5)))
        self.beat("A bigger σ makes a lead worth less.",
                  Succession(Drive(pic.sigma, SIGMAS[1], run_time=1.2), Wait(0.4),
                             Drive(pic.sigma, SIGMAS[2], run_time=1.2)))
        parts.update(halftime_tag=tag, slider=slider)

    # beats 9-14: the formula, one symbol at a time
    def formula_beats(self, pic: Picture, parts: dict) -> VGroup:
        eq = place_formula(mathtex.math(FORMULA, FORMULA_SIZE), pic.ax.y_title)
        fan, dot, sub = parts["fan"], parts["dot"], parts["sub"]
        fan.clear_updaters()
        dot.clear_updaters()
        xs, hi, mid, lo = pic.cone_curves()
        order = np.argsort(np.argsort(fan_xy(pic.z, *pic.state())[1][:, -1]))  # rank by end
        third = N_PATHS / 3
        targets = [corners(mx(xs), my(lo if r < third else hi if r >= 2 * third else mid), INK2,
                           1.5, FAN_OP) for r in order]
        cone_fill = pic.cone()[0]
        self.beat("Now build the formula from the picture, piece by piece.",
                  Succession(AnimationGroup(FadeOut(parts["slider"]), FadeIn(cone_fill),
                                            *(Transform(p, q) for p, q in zip(fan, targets)),
                                            run_time=1.5),
                             AnimationGroup(*(fly(sub[i], eq[i]) for i in range(11)),
                                            FadeIn(eq[G_EQ]), Create(eq[G_BAR]), run_time=1.2)))
        cone = redraw(pic.cone, *pic.trackers())
        self.remove(fan, cone_fill)
        self.add(cone)

        # m: where the paths start
        m_lab = mathtex.math("m", FORMULA_SIZE, MODEL).move_to(dot.get_center() + LEFT * 0.85
                                                             + DOWN * 0.1)
        m_arrow = Arrow(m_lab.get_right() + RIGHT * 0.1, dot.get_left() + LEFT * 0.05, buff=0,
                        color=MODEL, stroke_width=3, tip_length=0.14,
                        max_tip_length_to_length_ratio=0.5)
        mathtex.color_glyphs(eq, {G_M: MODEL})
        self.beat("m: the margin now, where the paths start.",
                  Succession(AnimationGroup(FadeIn(m_lab), GrowArrow(m_arrow),
                                            dot.animate.set_fill(MODEL), run_time=0.7),
                             fly(m_lab, eq[G_M], run_time=0.9)))

        # tau: how long they run
        span = DoubleArrow(pt(GAME - LEFT_C, -33), pt(GAME, -33), buff=0, color=MODEL,
                           stroke_width=3, tip_length=0.14)
        t_lab = mathtex.math(r"\tau", FORMULA_SIZE, MODEL).next_to(span, UP, buff=0.12)
        mathtex.color_glyphs(eq, {G_TAU: MODEL})
        self.beat("τ: the fraction of the game left (here, half).",
                  Succession(AnimationGroup(eq[G_M].animate.set_fill(INK), FadeOut(m_lab),
                                            FadeOut(m_arrow), dot.animate.set_fill(INK),
                                            run_time=0.5),
                             AnimationGroup(GrowFromCenter(span), FadeIn(t_lab),
                                            run_time=0.7),
                             fly(t_lab, eq[G_TAU], run_time=0.9)))

        # sigma: how wide they fan
        edges = VGroup(corners(mx(xs), my(hi), MODEL, 3), corners(mx(xs), my(lo), MODEL, 3))
        x_s = GAME - LEFT_C / 2 + 2
        s_lab = mathtex.math(r"\sigma", FORMULA_SIZE, MODEL).move_to(pt(x_s, 0) * RIGHT + UP * 1.64)
        top = np.interp(x_s, xs, hi)
        s_arrow = Arrow(s_lab.get_bottom() + DOWN * 0.06, pt(x_s, top) + UP * 0.05, buff=0,
                        color=MODEL, stroke_width=3, tip_length=0.12,
                        max_tip_length_to_length_ratio=0.5)
        mathtex.color_glyphs(eq, {G_SIGMA: MODEL})
        self.beat("σ: the swing, how wide the paths fan out.",
                  Succession(AnimationGroup(eq[G_TAU].animate.set_fill(INK), FadeOut(t_lab),
                                            FadeOut(span), run_time=0.5),
                             AnimationGroup(Create(edges), FadeIn(s_lab), GrowArrow(s_arrow),
                                            run_time=0.7),
                             AnimationGroup(fly(s_lab, eq[G_SIGMA]),
                                            FadeIn(eq[G_ROOT]), Create(eq[G_ROOT_BAR]),
                                            run_time=0.9)))

        # mu: the favorite's drift. Zero here (even odds); a live tag of home's pregame chance
        # explains the demo tilt to a TILT_PRE favorite and back.
        drift = redraw(pic.drift, *pic.trackers())
        x_mu = GAME - LEFT_C / 2 + 5

        def mu_label():
            xs_, _, mid_, _ = pic.cone_curves()
            lab = mathtex.math(r"\mu", FORMULA_SIZE, MODEL)
            return lab.move_to(pt(x_mu, np.interp(x_mu, xs_, mid_)) + UP * 0.24)
        mu_lab = redraw(mu_label, *pic.trackers())
        pre_tag = redraw(lambda: pregame_tag(pic.pre.get_value()), pic.pre)
        mathtex.color_glyphs(eq, {G_MU: MODEL})
        self.beat("μ: drift toward the pregame favorite (0 here: even odds).",
                  Succession(AnimationGroup(eq[G_SIGMA].animate.set_fill(INK), FadeOut(s_lab),
                                            FadeOut(s_arrow), FadeOut(edges), run_time=0.5),
                             AnimationGroup(Create(drift), FadeIn(mu_lab), FadeIn(pre_tag),
                                            run_time=0.6),
                             AnimationGroup(fly(mu_lab, eq[G_MU]),
                                            FadeIn(eq[G_PLUS]), FadeIn(eq[G_TAU_TOP]),
                                            run_time=0.9),
                             Drive(pic.pre, TILT_PRE, run_time=0.8), Wait(0.5),
                             Drive(pic.pre, 0.5, run_time=0.8)))

        # Phi: the bell's area above 0
        phi_lab = mathtex.math(r"\Phi", FORMULA_SIZE, MODEL)
        phi_lab.move_to([COUNTER_X + 0.3, COUNTER_Y + 0.72, 0])
        mean, sd = pic.mean_sd()
        aim = mean + 0.7 * sd
        aim_x = float(mx(GAME)) + 0.5 * bell_width(np.array([aim]), mean, sd)[0]
        phi_arrow = Arrow(phi_lab.get_left() + LEFT * 0.08, [aim_x, float(my(aim)), 0], buff=0,
                          color=MODEL, stroke_width=3, tip_length=0.14,
                          max_tip_length_to_length_ratio=0.4)
        mathtex.color_glyphs(eq, {G_PHI: MODEL})
        for m in (mu_lab, drift, pre_tag):
            m.clear_updaters()  # frozen while they fade (see sigma_beats)
        self.beat("Φ: the bell's area above 0, the win probability.",
                  Succession(AnimationGroup(eq[G_MU].animate.set_fill(INK), FadeOut(mu_lab),
                                            FadeOut(drift), FadeOut(pre_tag), run_time=0.5),
                             AnimationGroup(FadeIn(phi_lab), GrowArrow(phi_arrow),
                                            Drive(pic.shade_op, SHADE_BRIGHT),
                                            run_time=0.7),
                             AnimationGroup(fly(phi_lab, eq[G_PHI]),
                                            FadeIn(eq[G_LPAR]), FadeIn(eq[G_RPAR]), run_time=0.9)))
        return eq

    # beats 15-16: fitting sigma
    def fit_beats(self, sigma_glyph: Mobject) -> None:
        f = data.sigma_fit()
        tiles = VGroup(*(RoundedRectangle(width=0.8, height=0.42, corner_radius=0.06)
                         for _ in range(10)))
        x = -5.4
        for i, tile in enumerate(tiles):
            tile.move_to([x + 0.4, 2.55, 0])
            x += 0.9 + (0.5 if i == 8 else 0.0)
        fit_tiles, check_tile = tiles[:9], tiles[9]
        fit_tiles.set_fill(INK2, 0.3).set_stroke(INK2, 1.5)
        check_tile.set_fill(BG, 0).set_stroke(INK, 2)
        fit_lab = label("2015–23 seasons: fit", LABEL_SIZE, INK2)
        fit_lab.next_to(fit_tiles, DOWN, buff=0.15)
        check_lab = label("2024–25: check", LABEL_SIZE, INK2).next_to(check_tile, DOWN, buff=0.15)
        sig = mathtex.color_glyphs(mathtex.math(rf"\sigma = {f['sigma']:.2f}", 56), {0: MODEL})
        sig.move_to([fit_tiles.get_center()[0], 0.55, 0])
        fit_arrow = Arrow(fit_lab.get_bottom() + DOWN * 0.08, sig.get_top() + UP * 0.12, buff=0,
                          color=INK2, stroke_width=3, tip_length=0.14)
        self.beat("We fit σ on the 2015–23 seasons, where we know who won.",
                  Succession(ReplacementTransform(sigma_glyph, sig[0], run_time=0.7),
                             AnimationGroup(FadeIn(fit_tiles, lag_ratio=0.08), FadeIn(fit_lab),
                                            run_time=0.8),
                             AnimationGroup(GrowArrow(fit_arrow),
                                            FadeIn(sig[1:], shift=LEFT * 0.15),
                                            run_time=0.7)))

        chart = charts.bars([f["val_elo"], f["val_live"]], ["pregame Elo", "live model"],
                            [BASELINE, MODEL], fmt=lambda v: f"{v:.2f}", width=4.6, height=1.7,
                            y_range=(0.0, 0.7))
        title = label("log loss on 2024–25 (lower is better)", LABEL_SIZE, INK2)
        group = VGroup(title, chart).arrange(DOWN, buff=0.35)
        group.move_to([check_lab.get_center()[0], 0, 0])
        group.shift(UP * (check_lab.get_bottom()[1] - 0.7 - title.get_top()[1]))
        check_arrow = Arrow(check_lab.get_bottom() + DOWN * 0.08,
                            [check_lab.get_center()[0], title.get_top()[1] + 0.1, 0], buff=0,
                            color=INK2, stroke_width=3, tip_length=0.14)
        self.beat("On unseen 2024–25 games: lower log loss than pregame Elo.",
                  Succession(AnimationGroup(FadeIn(check_tile), FadeIn(check_lab), run_time=0.6),
                             AnimationGroup(GrowArrow(check_arrow), FadeIn(title),
                                            Create(chart.zero_line), FadeIn(chart.labels),
                                            run_time=0.7),
                             AnimationGroup(*(GrowFromEdge(b, DOWN) for b in chart.bars),
                                            run_time=0.9),
                             FadeIn(chart.value_labels, run_time=0.4)))

    # beats 17-18: calibration, on the 2024-25 check season only (chapter 4 shows the same sigma
    # leaning too extreme on the Kalshi-era games, so the claim stays scoped)
    def calibration_beat(self) -> None:
        f = data.sigma_fit()
        b = f["buckets"]
        ax = charts.axes((0, 100, 25), (0, 100, 25), 3.4, 3.4, "model's chance (%)",
                         "home win rate (%)", x_ticks=[0, 50, 100], y_ticks=[0, 50, 100])
        ax.shift(np.array([-2.9, Y0 + 1.7, 0]) - ax.c2p(50, 50))
        band = shape(np.array([ax.c2p(0, 0), ax.c2p(0, 3), ax.c2p(97, 100), ax.c2p(100, 100),
                               ax.c2p(100, 97), ax.c2p(3, 0), ax.c2p(0, 0)]), INK2, 0.22)
        band.set_z_index(-1)  # under the gridlines, the diagonal and the dots
        diag = Line(ax.c2p(0, 0), ax.c2p(100, 100), color=INK2, stroke_width=2)
        dots = VGroup(*(Dot(ax.c2p(100 * p, 100 * a), radius=0.06, color=MODEL).set_stroke(BG, 1.5)
                        for p, a in zip(b["predicted"], b["actual"])))
        big = label(f"{f['within_3']} of {len(b)}", 48, INK, bold=True)
        note = VGroup(label("groups land within", LABEL_SIZE, INK2),
                      label("3 points of the line", LABEL_SIZE, INK2))
        note.arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        scope = label("2024–25 season, by quarter", NOTE_SIZE, INK2)
        column = VGroup(big, note, scope).arrange(DOWN, buff=0.22, aligned_edge=LEFT)
        column.move_to([0.6 + column.width / 2, ax.c2p(50, 50)[1], 0])
        self.beat(f"On 2024–25 games, when it says {CALIB_SAYS}%, home wins about {CALIB_SAYS}%.",
                  Succession(AnimationGroup(axes_in(ax), Create(diag), run_time=1.0),
                             FadeIn(dots, lag_ratio=0.03, run_time=1.2),
                             AnimationGroup(FadeIn(band), FadeIn(column), run_time=0.6)))

        # The misses, so chapter 4's "says 25%, home wins ~31%" (Kalshi-era games) isn't news.
        misses, near = calibration_misses(b)
        said, won = near["predicted"].mean(), near["actual"].mean()
        miss_note = VGroup(label(f"says {pct(said)},", NOTE_SIZE, INK2),
                           label(f"home wins {pct(won)}", NOTE_SIZE, INK2))
        miss_note.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        miss_note.move_to(ax.c2p(40, 20), aligned_edge=UL)  # under the diagonal, clear of the dots
        cluster = ax.c2p(100 * said, 100 * won)
        start = miss_note.get_corner(UL) + np.array([-0.06, 0.06, 0.0])
        toward = (cluster - start) / np.linalg.norm(cluster - start)
        miss_arrow = Arrow(start, cluster - 0.11 * toward, buff=0, color=INK2, stroke_width=2,
                           tip_length=0.12, max_tip_length_to_length_ratio=0.35)
        self.beat(f"The {len(misses)} misses: {len(near)} sit near {pct(said)}, where home wins "
                  f"about {pct(won)}.",
                  AnimationGroup(GrowArrow(miss_arrow), FadeIn(miss_note), run_time=0.7))

    # beat 19: Game 6, live
    def game6_beat(self) -> None:
        elapsed, margin, period, secs, model = game6_series()
        grid = np.linspace(0.0, GAME, 961)
        rows = np.clip(np.searchsorted(elapsed, grid, side="right") - 1, 0, len(elapsed) - 1)
        ax = charts.axes((0, GAME, 12), (0, 100, 25), 8.8, Y1 - Y0, "game time (min)",
                         "chance Indiana wins (%)", x_ticks=[0, 12, 24, 36, 48],
                         y_ticks=[0, 50, 100])
        ax.shift(np.array([-1.2, (Y0 + Y1) / 2, 0]) - ax.c2p(GAME / 2, 50))
        full = charts.line(ax, grid, model[rows], MODEL)[0]
        g = ValueTracker(0.0)
        part = redraw(lambda: full.copy().pointwise_become_partial(full, 0, g.get_value() / GAME),
                      g)

        def ticker():
            i = int(np.clip(np.searchsorted(elapsed, g.get_value(), side="right") - 1, 0,
                            len(elapsed) - 1))
            t = label(ticker_text(int(margin[i]), int(period[i]), float(secs[i])), 30)
            return t.move_to(ax.c2p(27, 22) + RIGHT * t.width / 2)
        tick = redraw(ticker, g)
        title = label("2025 Finals · Game 6 · OKC at Indiana", LABEL_SIZE, INK2)
        title.move_to(ax.c2p(27, 22) + UP * 0.5 + RIGHT * title.width / 2)
        end = charts.end_label(full, "our model", MODEL)
        # Not a contradiction of "needs only the margin and the time left": at tip-off (tied,
        # all 48 min left) the formula gives back the pregame chance, which comes in through mu.
        start_note = VGroup(label("starts at Kalshi's tip-off", NOTE_SIZE, INK2),
                            label("price, which sets μ", NOTE_SIZE, INK2))
        start_note.arrange(DOWN, buff=0.08, aligned_edge=LEFT)
        start_note.move_to(ax.c2p(1.2, 92), aligned_edge=UL)
        start_arrow = Arrow(start_note.get_corner(DL) + np.array([0.1, -0.06, 0.0]),
                            ax.c2p(0.25, model[rows][0] + 3), buff=0, color=INK2, stroke_width=2,
                            tip_length=0.12, max_tip_length_to_length_ratio=0.3)
        part.set_z_index(1)  # above the gridlines the axes animation adds later
        self.add(part)
        self.beat("Real data: our model, live through Game 6. Indiana won.",
                  Succession(AnimationGroup(axes_in(ax), FadeIn(title), FadeIn(tick),
                                            FadeIn(start_note), GrowArrow(start_arrow),
                                            run_time=1.0),
                             Drive(g, GAME, run_time=5.5, rate_func=linear),
                             FadeIn(end, run_time=0.5)))


# ---- tests ---------------------------------------------------------------------------------------

def test_formula_glyphs():
    eq = mathtex.math(FORMULA, FORMULA_SIZE)
    assert len(eq) == 24
    x = [g.get_center()[0] for g in eq]
    y = [g.get_center()[1] for g in eq]
    assert x[:G_PHI + 1] == sorted(x[:G_PHI + 1])        # "P(home wins) = Phi" left to right
    bar = eq[G_BAR].get_center()[1]
    assert eq[G_BAR].width == max(g.width for g in eq)    # the fraction bar is the widest
    assert all(y[i] > bar for i in (G_M, G_PLUS, G_MU, G_TAU_TOP))      # numerator
    assert all(y[i] < bar for i in (G_SIGMA, G_ROOT, G_TAU, G_ROOT_BAR))  # denominator
    assert x[G_M] < x[G_PLUS] < x[G_MU] < x[G_TAU_TOP] and x[G_SIGMA] < x[G_ROOT] < x[G_TAU]
    assert x[G_LPAR] < x[G_M] and x[G_RPAR] > x[G_TAU_TOP] and x[G_EQ] < x[G_PHI] < x[G_LPAR]
    assert len(mathtex.math(LHS, 24)) == G_EQ              # the counter's label = glyphs 0-10


def test_walk():
    z = walk_steps()
    assert z.shape == (N_PATHS, 96)
    sd = SIGMA * np.sqrt(STEP / GAME)
    brief = np.random.default_rng(473).normal(0.0, sd, size=(50, 48))
    assert np.allclose(z[:, :48] * sd, brief)              # the brief's 50 paths, exactly
    xs, ys = fan_xy(z, LEAD_A, LEFT_A, SIGMA, 0.5)
    assert len(xs) == 49 and np.isclose(xs[0], 36) and np.isclose(xs[-1], 48)
    assert np.allclose(ys[:, 0], LEAD_A)
    xs2, ys2 = fan_xy(z, LEAD_A, LEFT_B, SIGMA, 0.5)
    assert np.allclose(ys2, ys[:, :9])                     # 2 min left: the same first 8 steps
    _, yc = fan_xy(z, LEAD_C, LEFT_C, SIGMAS[-1], 0.5)
    assert M_LO <= yc.min() and yc.max() <= M_HI           # the widest fan fits the chart
    t, y = past_path()
    assert np.isclose(y[0], 0) and np.isclose(y[-1], LEAD_A) and np.isclose(t[-1], GAME - LEFT_A)


def test_numbers():
    """Spec section 9: 0.695 / 0.894 and 0.881 / 0.812 / 0.764, through style.pct."""
    assert [round(data.stern_prob(LEAD_A, m), 3) for m in (LEFT_A, LEFT_B)] == [0.695, 0.894]
    assert [round(data.stern_prob(LEAD_C, LEFT_C, s), 3) for s in SIGMAS] == [0.881, 0.812, 0.764]
    assert [pct(data.stern_prob(LEAD_C, LEFT_C, s)) for s in SIGMAS] == ["88%", "81%", "76%"]
    assert pct(data.stern_prob(LEAD_A, LEFT_B)) == "89%"
    f = data.sigma_fit()
    assert (f["sigma"], f["within_3"], len(f["buckets"])) == (SIGMA, 35, 40)


def test_bell_matches_stern():
    """The shaded share of the drawn bell is the number shown: P(final margin > 0)."""
    pic = Picture()
    mean, sd = pic.mean_sd()
    ys = np.linspace(mean - 12 * sd, mean + 12 * sd, 200001)
    w = bell_width(ys, mean, sd)
    share = w[ys > 0].sum() / w.sum()
    pic.cut.set_value(0)
    assert abs(share - pic.prob()) < 1e-4
    pic.pre.set_value(TILT_PRE)
    mean, sd = pic.mean_sd()
    w = bell_width(ys, mean, sd)
    assert abs(w[ys > 0].sum() / w.sum() - pic.prob()) < 1e-4


def test_chart_mapping():
    pic = Picture()
    for minute, margin in ((0, -40), (24, 10), (48, 40), (36, 5)):
        assert np.allclose(pic.ax.c2p(minute, margin), pt(minute, margin))


def test_pile():
    z = walk_steps()
    _, ys = fan_xy(z, LEAD_A, LEFT_A, SIGMA, 0.5)
    sd = SIGMA * np.sqrt(LEFT_A / GAME)
    spots, width = pile(ys[:, -1], sd)
    assert len({tuple(np.round(s, 6)) for s in spots}) == N_PATHS   # no two dots share a spot
    assert (spots[:, 0] > mx(GAME)).all()
    assert width(np.array([M_LO - 5, M_HI + 5])).shape == (2,)


def test_layout():
    pic = Picture()
    eq = place_formula(mathtex.math(FORMULA, FORMULA_SIZE), pic.ax.y_title)
    slider = Slider(pic.sigma, eq.get_left()[0], ROW_Y - 0.08)
    for m in (pic.ax, eq, slider, pic.counter(), pic.bell_line()):
        assert in_safe_area(m), type(m).__name__
    assert eq.get_left()[0] > pic.ax.y_title.get_right()[0] + 0.3
    assert eq.get_bottom()[1] > Y1 + 0.2 and slider.get_bottom()[1] > Y1 + 0.2
    assert eq.get_right()[0] < STAGE_HALF_W and slider.get_right()[0] < STAGE_HALF_W


def test_game6_ticker():
    assert ticker_text(7, 3, 720 + 312) == "IND +7 · Q3 5:12"
    assert ticker_text(-4, 1, 2707) == "OKC +4 · Q1 9:07"
    assert ticker_text(0, 1, 2880) == "Tied · Q1 12:00"
    assert ticker_text(17, 4, 0) == "IND +17 · Final"
    assert (data._game6_info()["home"], data._game6_info()["away"]) == (HOME, AWAY)
    elapsed, margin, period, secs, model = game6_series()
    assert period.max() == 4 and margin[-1] > 0 and secs[-1] == 0  # no OT; Indiana won
    assert len(model) == len(elapsed) and np.isclose(elapsed[-1], GAME)


def test_calibration_example():
    """The caption's "when it says 75%, home wins about 75%" (2024-25): the 0.7-0.8 bucket of
    every quarter predicts 75% and lands within 3 points."""
    b = data.sigma_fit()["buckets"]
    near = b[(b["predicted"] >= 0.7) & (b["predicted"] < 0.8)]
    assert sorted(near["quarter"]) == [1, 2, 3, 4]
    assert all(pct(p) == f"{CALIB_SAYS}%" for p in near["predicted"])
    assert ((near["actual"] - near["predicted"]).abs() <= 0.03).all()


def test_redraw_copies():
    """A copy's rebuild must not mark the original as current (the slider-knob bug)."""
    t = ValueTracker(1.0)
    mob = redraw(lambda: Dot([t.get_value(), 0, 0]), t)
    twin = mob.copy()
    t.set_value(2.0)
    twin.update(0)
    mob.update(0)
    assert np.allclose(mob.get_center(), [2, 0, 0]) and np.allclose(twin.get_center(), [2, 0, 0])


def test_calibration_misses():
    """Beat 18: the 5 misses (40 - within_3); 3 sit in the 0.2-0.3 tenth, quarters 1-3, where
    the model says 25% and home wins 30% (sigma_results.md: "about 25% actually win about 30%")."""
    f = data.sigma_fit()
    misses, near = calibration_misses(f["buckets"])
    assert len(misses) == len(f["buckets"]) - f["within_3"] == 5
    assert len(near) == 3 and sorted(near["quarter"]) == [1, 2, 3]
    assert (pct(near["predicted"].mean()), pct(near["actual"].mean())) == ("25%", "30%")


def test_game6_start():
    """Beat 19's note: the line starts at Kalshi's tip-off price. At tip-off the game is tied with
    48 min left, and there the formula returns the pregame chance it was given."""
    elapsed, margin, period, secs, model = game6_series()
    assert elapsed[0] == 0 and margin[0] == 0 and secs[0] == GAME * 60
    assert np.isclose(model[0], 100 * data.ll.tipoff_price(data.GAME6_ID))
    assert np.isclose(data.stern_prob(0, GAME, SIGMA, 0.35), 0.35)


def test_new_labels():
    """The pregame tag reads 50% / 75%; the short y title leaves the top row its room."""
    assert pregame_tag(0.5).text.endswith("50%") and pregame_tag(TILT_PRE).text.endswith("75%")
    pic = Picture()
    eq = place_formula(mathtex.math(FORMULA, FORMULA_SIZE), pic.ax.y_title)
    short = label(Y_TITLE_SHORT, LABEL_SIZE, INK2).move_to(pic.ax.y_title, aligned_edge=LEFT)
    assert short.get_right()[0] < eq.get_left()[0] - 2.5
    assert in_safe_area(pregame_tag(TILT_PRE)) and pregame_tag(TILT_PRE).get_right()[0] < X1 - 0.5


TESTS = [test_formula_glyphs, test_walk, test_numbers, test_bell_matches_stern, test_chart_mapping,
         test_pile, test_layout, test_game6_ticker, test_calibration_example, test_redraw_copies,
         test_calibration_misses, test_game6_start, test_new_labels]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch03_model): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
