"""Chapter 2: the original plan, and the test that decides whether a quoting rule works.

The plan in one made-up, seeded picture: Kalshi's price (white) and our model (yellow), which
updates after every play and was expected to lead Kalshi by a few seconds. Our quotes (blue) sit
around the model, the baseline's (gray) around Kalshi's price. Then the test (H3): our profit minus
the baseline's, with a 95% interval drawn as an illustration with no numbers. The real result
waits for chapter 9.

The made-up values come from the project's code: both lines from stern (data.stern_prob; Kalshi's
is the same model fed each score a few seconds late), the baseline's half-width from
quoting.half_spread with backtest.BASELINE.

Render:  uv run --group video python video/render.py --chapters 2 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch02_plan.py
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
from style import (BASELINE, INK, INK2, LABEL_SIZE, MODEL, NOTE_SIZE, QUOTES,  # noqa: E402
                   STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, caption, cents, label)
from manim import (DOWN, UP, AnimationGroup, Create, FadeIn, FadeOut,  # noqa: E402
                   GrowFromCenter, Line, Mobject, Polygon, Rectangle, Succession, Text,
                   Transform, VGroup, Write, linear, smooth, squish_rate_func)

import backtest  # noqa: E402  (src/, read-only: the baseline's settings)
import quoting  # noqa: E402  (src/, read-only: the baseline's half-width)

# ---- the made-up example (seeded) ---------------------------------------------------------------

SEED = 473
WINDOW = 40.0                       # seconds of play on screen
DT = 0.05                           # sample step (s): a model update draws as a vertical jump
START_LEAD, START_MINUTES = 1, 9.0  # at second 0: home up 1, 9:00 left in the game
PLAYS = ((8.0, 2), (26.0, -2))      # (second, points to home): a home basket, then an away one
LAG, RAMP = 3.0, 0.6                # Kalshi's move is half done LAG s after a play (logistic, RAMP s)
CATCH_UP = 5.0                      # s after a play by which Kalshi has all but caught up
WIGGLE, MEMORY, SMOOTH = 0.45, 1.0, 0.3  # Kalshi's own noise: SD (cents), memory, smoothing (s)
PLAN_HALF = 2.0                     # our quotes' half-width, cents: the plan had no width rule yet


def example() -> SimpleNamespace:
    """The made-up market, sampled every DT s: t; lead (the score our model saw) and heard (the
    score Kalshi had priced in); model and market (cents); our band (our_lo, our_hi) around the
    model and the baseline's (base_lo, base_hi, base_half) around the market."""
    t = np.round(np.arange(0.0, WINDOW + DT / 2, DT), 6)
    minutes = START_MINUTES - t / 60
    lead = START_LEAD + sum(pts * (t >= sec) for sec, pts in PLAYS)
    # the plan's bet: Kalshi learns each score a few seconds after our model, smoothly
    heard = START_LEAD + sum(pts / (1 + np.exp(-(t - sec - LAG) / RAMP)) for sec, pts in PLAYS)
    z = np.random.default_rng(SEED).normal(0.0, 1.0, len(t))
    keep = np.exp(-DT / MEMORY)
    wiggle = np.empty_like(t)
    wiggle[0] = z[0]
    for i in range(1, len(t)):  # AR(1): a slow, seeded wobble...
        wiggle[i] = keep * wiggle[i - 1] + np.sqrt(1 - keep ** 2) * z[i]
    wiggle = gaussian_filter1d(wiggle, SMOOTH / DT, mode="nearest")  # ...without the fizz
    wiggle *= WIGGLE / wiggle.std()
    model = 100 * np.array([data.stern_prob(m, mins) for m, mins in zip(lead, minutes)])
    market = 100 * np.array([data.stern_prob(m, mins) for m, mins in zip(heard, minutes)]) + wiggle
    base_half = np.array([
        quoting.half_spread(quoting.MarketState(p_market=p, best_bid=p - 1, best_ask=p + 1,
                                                p_model=None, secs_left=60 * mins), backtest.BASELINE)
        for p, mins in zip(market, minutes)])
    return SimpleNamespace(t=t, lead=lead, heard=heard, model=model, market=market,
                           our_lo=model - PLAN_HALF, our_hi=model + PLAN_HALF,
                           base_lo=market - base_half, base_hi=market + base_half,
                           base_half=float(base_half.max()))


# ---- the plan chart -----------------------------------------------------------------------------

Y0, Y1 = 48, 72                     # cents shown
PLOT_LEFT, PLOT_RIGHT, PLOT_BOTTOM, PLOT_TOP = -6.0, 3.95, -1.2, 2.4  # end labels need the right
BAND_FILL = 0.22                    # a quote band's fill; its edges (bid, ask) are solid
STRIP_FILL = 0.08                   # the head-start shading
DIM = 0.3                           # what's no longer the focus
BALL_Y = 49.8                       # cents: a play's basketball, just above the time axis
HEAD_Y = 68.1                       # cents: the "head start" label, between our band and 70
EXAMPLE_NOTE = "made-up example: what we expected"


def _points(ax, xs, ys) -> np.ndarray:
    """ax.c2p for arrays (linear axes): one row per point."""
    o = ax.c2p(0, Y0)
    ux, uy = (ax.c2p(WINDOW, Y0) - o) / WINDOW, (ax.c2p(0, Y1) - o) / (Y1 - Y0)
    return o + np.outer(np.asarray(xs, float), ux) + np.outer(np.asarray(ys, float) - Y0, uy)


def band(ax, t, lo, hi, color: str) -> VGroup:
    """A quote band: [0] a translucent area from lo to hi, [1] its ask edge, [2] its bid edge."""
    area = Polygon(*_points(ax, np.concatenate([t, t[::-1]]), np.concatenate([hi, lo[::-1]])),
                   stroke_width=0, fill_color=color, fill_opacity=BAND_FILL)
    return VGroup(area, charts.line(ax, t, hi, color, width=2), charts.line(ax, t, lo, color, width=2))


def _strip(ax, t0: float, t1: float) -> Rectangle:
    """Shading over the whole plot height from second t0 to t1."""
    (x0, y0, _), (x1, y1, _) = ax.c2p(t0, Y0), ax.c2p(t1, Y1)
    return Rectangle(width=x1 - x0, height=y1 - y0, stroke_width=0, fill_color=INK,
                     fill_opacity=STRIP_FILL).move_to([(x0 + x1) / 2, (y0 + y1) / 2, 0])


def _base_dy(t: Text) -> float:
    """How far t's baseline sits above its bottom (an 'H' sits on the baseline)."""
    ref = label("H" + t.original_text, t.font_size)
    return ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])


def plan_chart(ex: SimpleNamespace) -> SimpleNamespace:
    """Every mobject of the plan chart, placed. Layers: strips < axes < our band < the baseline's
    band < model < market < balls. The bands start as zero-width copies (ours_live on the model
    line, base_live on the market line) that Transform into ours / base."""
    ax = charts.axes((0, WINDOW, 10), (Y0, Y1, 2), PLOT_RIGHT - PLOT_LEFT, PLOT_TOP - PLOT_BOTTOM,
                     "time (s)", "price (¢)", x_ticks=[0, 10, 20, 30, 40], y_ticks=[50, 60, 70])
    ax.shift(np.array([PLOT_LEFT, PLOT_BOTTOM, 0.0]) - ax.c2p(0, Y0))
    market = charts.line(ax, ex.t, ex.market, INK).set_z_index(4)
    model = charts.line(ax, ex.t, ex.model, MODEL).set_z_index(3)
    ours = band(ax, ex.t, ex.our_lo, ex.our_hi, QUOTES).set_z_index(1)
    base = band(ax, ex.t, ex.base_lo, ex.base_hi, BASELINE).set_z_index(2)
    # Transparent until they open: a Succession puts a Transform's mobject on screen from the
    # start of its beat, and a visible zero-width band would trace the model's path early.
    ours_live = band(ax, ex.t, ex.model, ex.model, QUOTES).set_opacity(0).set_z_index(1)
    base_live = band(ax, ex.t, ex.market, ex.market, BASELINE).set_opacity(0).set_z_index(2)
    balls = VGroup(*(icons.basketball(0.16).move_to(ax.c2p(sec, BALL_Y)) for sec, _ in PLAYS))
    balls.set_z_index(5)
    strips = VGroup(*(_strip(ax, sec, sec + CATCH_UP) for sec, _ in PLAYS)).set_z_index(-1)
    head = label("our head start", LABEL_SIZE, INK).move_to(ax.c2p(PLAYS[0][0] + CATCH_UP / 2, HEAD_Y))
    # the note shares the y title's baseline, right-aligned over the plot
    note = label(EXAMPLE_NOTE, NOTE_SIZE, INK2)
    y_base = ax.y_title.get_bottom()[1] + _base_dy(ax.y_title)
    note.shift(np.array([PLOT_RIGHT - note.get_right()[0],
                         y_base - (note.get_bottom()[1] + _base_dy(note)), 0.0]))
    named = [(market, "Kalshi price", INK), (model, "our model", MODEL), (ours[1], "our quotes", QUOTES)]
    labels = charts.end_labels(named)
    labels_all = charts.end_labels(named + [(base[2], f"baseline ±{cents(ex.base_half)}", BASELINE)])
    return SimpleNamespace(ax=ax, market=market, model=model, ours=ours, ours_live=ours_live,
                           base=base, base_live=base_live, balls=balls, strips=strips, head=head,
                           note=note, labels=labels, labels_all=labels_all)


# ---- the test (H3), an illustration with no numbers ---------------------------------------------

CI_RANGE = (-10.0, 20.0)            # $ per game, made up: only the 0 is labeled
CI_FAIL = (2.0, -3.0, 7.0)          # (mean, lo, hi): an interval that still touches 0
CI_PASS = (9.0, 4.0, 14.0)          # the same interval, slid clear of 0
CI_Y = 0.75                         # the number line's height on the stage
PASS_RULE = "to pass, the whole bar must sit right of 0"
TEST_TITLE = "our profit − baseline's profit ($ per game)"
TEST_NOTE = "illustration only: the real result is in chapter 9"


def _no_numbers(v: float) -> str:
    return ""


def _ci_parts(ci: VGroup) -> tuple[Line, VGroup, Text]:
    """(the 0 tick, the row holding its "0", the rule text) of a ci_line drawn without numbers."""
    tick = next(m for m in ci.submobjects if isinstance(m, Line) and m is not ci.line)
    rule = next(m for m in ci.submobjects if isinstance(m, Text) and m.original_text == PASS_RULE)
    zero = next(m for m in ci.submobjects if type(m) is VGroup
                and any(isinstance(f, Text) and f.original_text == "0" for f in m.get_family()))
    return tick, zero, rule


def h3_stage() -> SimpleNamespace:
    """The H3 number line: ci (the failing illustration, built in parts), target (the passing
    one, for its interval and dot), title, note, and ci's tick, zero and rule."""
    ci = charts.ci_line(*CI_FAIL, CI_RANGE, PASS_RULE, fmt=_no_numbers).shift(UP * CI_Y)
    target = charts.ci_line(*CI_PASS, CI_RANGE, PASS_RULE, fmt=_no_numbers).shift(UP * CI_Y)
    tick, zero, rule = _ci_parts(ci)
    for z, parts in enumerate([(ci.line,), (ci.interval, target.interval), (tick,),
                               (ci.dot, target.dot)]):
        for m in parts:
            m.set_z_index(z)  # drawn in parts, so keep ci_line's layering: bar under 0 under dot
    title = label(TEST_TITLE, LABEL_SIZE, INK).next_to(ci.line, UP, buff=0.75)
    note = label(TEST_NOTE, NOTE_SIZE, INK2).next_to(ci, DOWN, buff=0.45)
    return SimpleNamespace(ci=ci, target=target, title=title, note=note, tick=tick, zero=zero,
                           rule=rule)


def captions(ex: SimpleNamespace) -> list[str]:
    return [
        "The original plan: quote around our own live win probability, updated after every play.",
        "The bet: if our model knows the fair price first, fast traders can't pick us off.",
        f"The baseline to beat: plain mid-quoting, {cents(ex.base_half)} either side of Kalshi's "
        "price. No game information, no protection.",
        "The test (H3): our profit minus the baseline's, in dollars per game, with a 95% interval.",
        "To pass, the whole bar must sit right of zero, on games never used to build the rule.",
    ]


# ---- the scene ----------------------------------------------------------------------------------

class Ch02Plan(ExplainerScene):
    chapter = 2

    def construct(self):
        ex = example()
        c = plan_chart(ex)
        plan, bet, baseline, test, rule = captions(ex)
        self.open_chapter()

        # 1. Kalshi's price and our model play out together: at each basket the model jumps at
        #    once, Kalshi a few seconds later. Then our quotes open up around the model.
        sweep = 3.6
        pops = [FadeIn(ball, scale=0.5, rate_func=squish_rate_func(smooth, sec / WINDOW,
                                                                   sec / WINDOW + 0.1))
                for ball, (sec, _) in zip(c.balls, PLAYS)]
        self.beat(plan, Succession(
            AnimationGroup(Create(c.ax), FadeIn(c.note), run_time=1.0),
            AnimationGroup(Create(c.market, rate_func=linear), Create(c.model, rate_func=linear),
                           *pops, run_time=sweep),
            Transform(c.ours_live, c.ours, run_time=1.2),
            FadeIn(c.labels, run_time=0.6)))

        # 2. The bet: shade each head start, from the play until Kalshi has caught up.
        self.beat(bet, Succession(FadeIn(c.strips, run_time=0.8), FadeIn(c.head, run_time=0.6)))

        # 3. The baseline: dim ours, then a 1-cent band opens around Kalshi's price.
        moved = c.labels_all  # all four labels, re-spread; ours dimmed like their series
        for i in (1, 2):
            moved[i].set_opacity(DIM)
        self.beat(baseline, Succession(
            AnimationGroup(FadeOut(c.strips), FadeOut(c.head),
                           c.model.animate.set_stroke(opacity=DIM),
                           c.ours_live[0].animate.set_fill(opacity=BAND_FILL * DIM),
                           c.ours_live[1].animate.set_stroke(opacity=DIM),
                           c.ours_live[2].animate.set_stroke(opacity=DIM), run_time=0.8),
            AnimationGroup(Transform(c.base_live, c.base),
                           *(Transform(c.labels[i], moved[i]) for i in range(3)),
                           FadeIn(moved[3]), run_time=1.2)))

        # 4. The test (H3): a number line of our gain over the baseline, an illustrative interval.
        self.clear_stage()
        s = h3_stage()
        self.beat(test, Succession(
            AnimationGroup(Write(s.title), Create(s.ci.line), run_time=1.0),
            AnimationGroup(Create(s.tick), FadeIn(s.zero), run_time=0.5),
            AnimationGroup(GrowFromCenter(s.ci.interval), FadeIn(s.ci.dot, scale=0.5),
                           FadeIn(s.note), run_time=1.0)))

        # 5. To pass, the whole bar must clear 0: it slides right until it does.
        self.beat(rule, Succession(
            Write(s.rule, run_time=1.0),
            AnimationGroup(Transform(s.ci.interval, s.target.interval),
                           Transform(s.ci.dot, s.target.dot), run_time=1.5)))
        self.close_chapter()


# ---- tests --------------------------------------------------------------------------------------

def _in_stage(m: Mobject) -> bool:
    return (m.get_left()[0] >= -STAGE_HALF_W - 1e-6 and m.get_right()[0] <= STAGE_HALF_W + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6 and m.get_top()[1] <= STAGE_TOP + 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def test_example_values():
    """The lines come from stern, the baseline's 1-cent half-width from quoting.py, and our band
    is centered on the model."""
    ex = example()
    for i in (0, len(ex.t) // 2, len(ex.t) - 1):
        assert abs(ex.model[i] - 100 * data.stern_prob(ex.lead[i], START_MINUTES - ex.t[i] / 60)) < 1e-9
    assert np.allclose(ex.base_hi - ex.market, 1.0) and ex.base_half == 1.0
    assert np.allclose((ex.our_lo + ex.our_hi) / 2, ex.model)
    assert np.all(ex.our_lo > Y0 + 3) and np.all(ex.our_hi < 70)  # room for balls and label


def test_model_leads_market():
    """At each play the model jumps at once; Kalshi's priced-in score is under 20% of the way a
    second later and over 95% by CATCH_UP s."""
    ex = example()
    for sec, pts in PLAYS:
        i = int(round(sec / DT))
        assert np.sign(ex.model[i] - ex.model[i - 1]) == np.sign(pts)
        assert abs(ex.model[i] - ex.model[i - 1]) > 5
        share = lambda s: (ex.heard[int(round(s / DT))] - ex.heard[i - 1]) / pts  # noqa: E731
        assert share(sec + 1) < 0.2 and share(sec + CATCH_UP) > 0.95


def test_layout():
    """Everything on the stage, and no text touches other text."""
    c, s = plan_chart(example()), h3_stage()
    for m in [c.ax, c.market, c.model, c.ours, c.base, c.balls, c.strips, c.head, c.note,
              c.labels, c.labels_all, s.title, s.ci, s.target, s.note]:
        assert _in_stage(m), type(m).__name__
    texts = [lab[1] for lab in c.labels_all] + [c.head, c.note, c.ax.y_title, c.ax.x_title]
    assert not any(_overlap(a, b) for i, a in enumerate(texts) for b in texts[i + 1:])
    # the head-start label clears our band below it and the 70-cent gridline above it
    assert c.head.get_bottom()[1] > c.ax.c2p(0, max(example().our_hi))[1] + 0.12
    assert c.head.get_top()[1] < c.ax.c2p(0, 70)[1] - 0.12
    assert not any(_overlap(ball, c.head) for ball in c.balls)
    for part in (s.title, s.note):
        assert not _overlap(part, s.ci, pad=0.2) and not _overlap(part, s.target, pad=0.2)


def test_bands_open_from_nothing():
    """The live bands start invisible and zero-width on their center lines, then become the
    full bands (same shape, so Transform moves points one to one)."""
    ex = example()
    c = plan_chart(ex)
    for live, full, center in ((c.ours_live, c.ours, c.model), (c.base_live, c.base, c.market)):
        assert all(m.get_fill_opacity() == 0 and m.get_stroke_opacity() == 0
                   for m in live.family_members_with_points())
        assert [len(m.points) for m in live.family_members_with_points()] == \
               [len(m.points) for m in full.family_members_with_points()]
        assert np.allclose(live[1][0].points, center[0].points)  # the ask edge sits on the line
    assert c.ours[0].get_fill_opacity() == BAND_FILL and c.ours[1][0].get_stroke_opacity() == 1


def test_illustration_shows_no_result():
    """The H3 bar is made up: it carries no number but the 0, first touches 0, then clears it."""
    s = h3_stage()
    for ci in (s.ci, s.target):
        texts = {t.original_text for t in ci.get_family() if isinstance(t, Text)}
        assert texts == {"0", PASS_RULE}, texts
    assert not s.ci.passes and s.target.passes


def test_captions_fit():
    for text in captions(example()):
        assert 1 <= len(caption(text)) <= 2, text


TESTS = [test_example_values, test_model_leads_market, test_layout, test_bands_open_from_nothing,
         test_illustration_shows_no_result, test_captions_fit]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch02_plan): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
