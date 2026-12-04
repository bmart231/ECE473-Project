"""Chapter 8: training vs. held-out games, where the first-guess rule's gain came from, and tuning.

The games split by date (batch_compare's two windows): the training games build and tune the
rule, and the held-out games drop into a vault (icons.vault) that stays shut, a small badge in the
corner, until chapter 9 opens it. On training games the first-guess rule beats the baseline; the
gap between their bars becomes the total bar of a waterfall (gray steps, the orange total), and
the model's small step grows into what the model adds at each feed delay. Tuning: one tile per
setting, lit by profit, flies into a scatter of fills against profit; a zoom shows the trap (the
most profitable settings barely trade), then the 15-fill floor and the pick (blue). The earlier
and later halves of training rank the settings alike, and the pick is locked before the vault
opens.

Colors (R7): ORIGINAL orange is on screen, so this chapter uses no MODEL yellow at all; the model's
step and the by-delay bars are INK2. The tiles' sequential ramp RAMP_LO -> RAMP_HI is a
chapter-local constant (R21), assigned by profit rank. Every number comes from data.py.

Render:  uv run --group video python video/render.py --chapters 8 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch08_tuning.py
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import charts  # noqa: E402  (imports style before manim)
import data  # noqa: E402  (puts src/ on sys.path)
import icons  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, BG, GRID, INK, INK2, LABEL_SIZE, NOTE_SIZE,  # noqa: E402
                   ORIGINAL, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, TUNED, caption, cents,
                   label, money)
from manim import (DOWN, LEFT, UP, Animation, AnimationGroup, Arrow, Create,  # noqa: E402
                   DashedLine, Dot, FadeIn, FadeOut, GrowFromEdge, LaggedStart, Line, ManimColor,
                   Mobject, Rectangle, RoundedRectangle, Square, Succession, Text, Transform,
                   TransformFromCopy, VGroup, interpolate_color)

import backtest  # noqa: E402  (src/, read-only: the baseline's settings)
import backtest_batch as bb  # noqa: E402  (src/, read-only: the baseline's row in the training table)
import batch_compare as bc  # noqa: E402  (src/, read-only: the training and held-out date windows)
import tune  # noqa: E402  (src/, read-only: the settings in the order the sweep lists them)

# ---- the numbers ----------------------------------------------------------------------------------

ORIGINAL_KEY = ("sensitivity", "blend", "on")  # the first-guess rule's row in training_versions()
TOP = 5                                         # rows in each half's ranking


def numbers() -> SimpleNamespace:
    """Every number the chapter shows, from data.py: game counts, the training bars, the build-up,
    the model's value by delay, the sweep (rows in knob order), the floor, the pick and its
    training result, the two halves' top-5 lists and their rank agreement."""
    versions = data.training_versions()
    games = versions["games"].unique()
    if len(games) != 1:
        raise ValueError(f"training versions ran on different game counts: {games}")
    build = data.training_buildup()
    base_key = tuple(bb.BASELINE.values())
    summary = data.tuning_summary()
    locked = data.locked_setting()
    floor = locked["min_fills"]
    eligible = summary[summary["fills"] >= floor]  # the settings that could be picked (tune.eligible)
    early = eligible.sort_values("pnl_early", ascending=False, kind="stable").head(TOP)
    late = eligible.sort_values("pnl_late", ascending=False, kind="stable").head(TOP)
    order = [tune.name(p) for p in tune.settings()]  # w, then B, J, T, staleness; the baseline last
    return SimpleNamespace(
        train=int(games[0]), held=int(data.headline().loc["tuned", "games"]),
        base_pnl=build["baseline_pnl"], base_ci=float(versions.loc[base_key, "pnl_ci95"]),
        orig_pnl=build["original_pnl"], orig_ci=float(versions.loc[ORIGINAL_KEY, "pnl_ci95"]),
        steps=[build["width"], build["guard"], build["model"]], total=build["total"],
        by_delay=data.model_value_by_delay(),
        rows=summary.set_index("setting").loc[order].reset_index(), settings=len(summary),
        floor=floor, n_eligible=len(eligible),
        early=list(early["setting"]), late=list(late["setting"]),
        pick=locked["setting"], params=locked["params"], train_pnl=locked["train"]["pnl"],
        train_ci=locked["train"]["pnl_ci95"],
        best=summary.iloc[0]["setting"], best_fills=float(summary.iloc[0]["fills"]),
        agreement=data.rank_agreement())


def captions(n: SimpleNamespace) -> dict[str, str]:
    return {
        "split": f"We split the games by date: {n.train} training games, then {n.held} "
                 "held-out games.",
        "vault": "The held-out games go into a vault, sealed until the very end.",
        "bars": f"On training games, first guesses lose {money(n.orig_pnl, sign=False)} a game, "
                f"the baseline {money(n.base_pnl, sign=False)}. Better, but still losing.",
        "waterfall": f"Where the {money(n.total)} came from: mostly sizing the spread to basket "
                     "risk.",
        "delay": "The model's nudge is worth less the later our feed is.",
        # one line: "Then we tuned: ..." left "games." alone on a second line
        "grid": f"Tuning: {n.settings} settings, each replayed on all {n.train} training games.",
        "scatter": "Each setting becomes a dot: fills per game across, profit per game up.",
        "trap": "The trap: ranked by profit alone, the winners barely trade. Their results rest "
                f"on about {round(n.best_fills)} fills a game.",
        "floor": f"So we required at least {n.floor} fills a game, and took the best setting past "
                 "that line.",
        "pick": f"The pick's training result: {money(n.train_pnl)} ± "
                f"{money(n.train_ci, sign=False)} a game. The real test comes later.",
        "halves": "Overfitting check: both halves of training rank the settings alike "
                  f"({n.agreement:.2f}). The pick is #1 in both.",
        "lock": "Locked: these settings were saved and committed before any held-out game was "
                "read.",
    }


# ---- text placed by its baseline ------------------------------------------------------------------

def _text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    """style.label, plus .base_dy: its baseline's height above its bottom (an 'H' sits on it)."""
    t = label(s, size, color)
    ref = label("H" + s, size, color)
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    return t


def _put(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x.
    The left is the ink above the baseline (_ink_left), so left-aligned columns line up."""
    edge = _ink_left(t) if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    t.shift(np.array([x - edge, base_y - _base(t), 0.0]))
    return t


def _base(t: Text) -> float:
    return t.get_bottom()[1] + t.base_dy


def _ink_left(t: Text) -> float:
    """The left edge of t's ink above its baseline: a j's hook hangs into the margin, as in
    print, instead of pushing the word right of the column."""
    pts = t.get_all_points()
    above = pts[pts[:, 1] > _base(t) + 0.01]
    return float(above[:, 0].min()) if len(above) else t.get_left()[0]


def _cap(size: float = LABEL_SIZE) -> float:
    """Cap height at a font size (an 'H')."""
    return label("H", size).height


# ---- 1. the calendar and the vault ----------------------------------------------------------------

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
STRIP_X0 = -6.0          # the calendar's left edge
MONTH_W = 0.8            # one month
RULER_Y = 1.85           # the month ruler: names above it, the blocks below
BLOCK_H = 0.62
BLOCK_GAP = 0.06         # air between the training and the held-out block
VAULT_SIZE = 1.5
VAULT_AT = np.array([4.0, -0.5, 0.0])
SLOT = (0.9, 0.26)       # the held-out block, shrunk to drop into the vault
CORNER_SCALE = 0.45      # the vault badge, beats 3-11: top right of the stage
CORNER_AT = np.array([6.05, 2.62, 0.0])


def _x_of(t: pd.Timestamp, first: pd.Timestamp) -> float:
    months = (t.year - first.year) * 12 + (t.month - first.month)
    return STRIP_X0 + MONTH_W * (months + (t.day - 1) / t.days_in_month)


def _block(x0: float, x1: float, color: str, fill: float) -> RoundedRectangle:
    top = RULER_Y - 0.14
    return RoundedRectangle(width=x1 - x0, height=BLOCK_H, corner_radius=0.08).set_stroke(
        color, 2).set_fill(color, fill).move_to([(x0 + x1) / 2, top - BLOCK_H / 2, 0])


def calendar(n: SimpleNamespace) -> SimpleNamespace:
    """The months from the first training game's month to the last held-out one (batch_compare's
    windows), a block for each set with its game count inside, and what training is for."""
    (first, train_last), (held_first, last) = bc.WINDOW, bc.HELDOUT_WINDOW
    first = first.replace(day=1)
    months = pd.date_range(first, last, freq="MS")
    x_end = STRIP_X0 + MONTH_W * len(months)
    ruler = VGroup(Line([STRIP_X0, RULER_Y, 0], [x_end, RULER_Y, 0], color=AXIS, stroke_width=2),
                   *(Line([STRIP_X0 + MONTH_W * i, RULER_Y, 0], [STRIP_X0 + MONTH_W * i, RULER_Y + 0.1, 0],
                          color=AXIS, stroke_width=2) for i in range(len(months) + 1)))
    names = VGroup(*(_put(_text(MONTHS[m.month - 1], NOTE_SIZE, INK2), STRIP_X0 + MONTH_W * (i + 0.5),
                          RULER_Y + 0.2) for i, m in enumerate(months)))
    years = VGroup(*(_put(_text(str(m.year), NOTE_SIZE, INK2), STRIP_X0 + MONTH_W * i + 0.06,
                          RULER_Y + 0.58, align=-1)
                     for i, m in enumerate(months) if i == 0 or m.month == 1))
    day = pd.Timedelta(days=1)
    tx0, tx1 = _x_of(first, first), _x_of(train_last + day, first) - BLOCK_GAP / 2
    hx0, hx1 = _x_of(held_first, first) + BLOCK_GAP / 2, _x_of(last + day, first)
    train = _block(tx0, tx1, INK2, 0.28)
    held = _block(hx0, hx1, INK, 0.14)
    train_text = _text(f"training · {n.train} games")
    held_text = _text(f"held-out · {n.held} games")
    for t, b in ((train_text, train), (held_text, held)):
        _put(t, b.get_x(), b.get_y() - _cap() / 2)
    use = _text("to build, test and tune the rule", NOTE_SIZE, INK2)
    _put(use, train.get_x(), train.get_bottom()[1] - 0.2 - _cap(NOTE_SIZE))
    return SimpleNamespace(ruler=ruler, names=names, years=years, train=train, held=held,
                           train_text=train_text, held_text=held_text, use=use,
                           x_end=x_end, months=months)


def lock_size(v: icons.Vault) -> float:
    """The size of a vault's closed padlock (icons.vault: a fixed share of the chest's width)."""
    return icons.vault(1.0).lock.height * v.box.width


def open_vault() -> icons.Vault:
    """icons.vault at VAULT_AT, its padlock open (the same padlock, shackle raised)."""
    v = icons.vault(VAULT_SIZE).move_to(VAULT_AT)
    v.lock.become(icons.padlock(closed=False, size=lock_size(v)).move_to(v.lock, aligned_edge=DOWN))
    return v.set_z_index(3)


def vault_stage(n: SimpleNamespace, cal: SimpleNamespace) -> SimpleNamespace:
    """The open vault, the held-out block shrunk above it and inside it, the padlock shut, the
    vault's label, and the badge it becomes in the corner (a closed vault and 'held-out: sealed')."""
    v = open_vault()
    shut = icons.padlock(closed=True, size=lock_size(v)).move_to(v.lock, aligned_edge=DOWN)
    above = cal.held.copy().stretch_to_fit_width(SLOT[0]).stretch_to_fit_height(SLOT[1])
    above.move_to(v.get_top() + np.array([0, 0.45, 0]))
    inside = above.copy().move_to(v.box.get_center())
    name = _text(f"{n.held} held-out games")
    _put(name, v.get_x(), v.get_bottom()[1] - 0.25 - _cap())
    sealed = _text("sealed until the final test", NOTE_SIZE, INK2)
    _put(sealed, v.get_x(), _base(name) - 0.38)
    corner = icons.vault(VAULT_SIZE * CORNER_SCALE).move_to(CORNER_AT).set_z_index(3)
    badge = _text("held-out: sealed", NOTE_SIZE, INK2)
    _put(badge, corner.get_left()[0] - 0.15, CORNER_AT[1] - _cap(NOTE_SIZE) / 2, align=1)
    return SimpleNamespace(vault=v, shut=shut, above=above, inside=inside, name=name,
                           sealed=sealed, corner=corner, badge=badge)


# ---- 2-4. the training bars, the waterfall, the model by delay ------------------------------------

BARS_W, BARS_H = 4.4, 3.0
BARS_ZERO = np.array([-1.6, 1.55, 0.0])   # the zero line's center
GAP_W = 0.12                              # the gap bar between the two bars' ends
FALL_SLOT = 2.15
FALL_X = -1.2                             # the waterfall's center
FALL_ZERO_Y = -1.25
FALL_BAR_W = 1.0
DELAY_ZERO = np.array([-1.0, -1.0, 0.0])
DELAY_W, DELAY_H = 7.8, 2.5               # wide enough for '12.9 s late (ours)' on one line


def first_bars(n: SimpleNamespace) -> SimpleNamespace:
    """The baseline's and the first guesses' training profit (95% whiskers), and the gap between
    their ends as a thin orange bar with its size."""
    ch = charts.bars([n.base_pnl, n.orig_pnl], ["baseline", "first guesses"], [BASELINE, ORIGINAL],
                     ci=[n.base_ci, n.orig_ci], width=BARS_W, height=BARS_H)
    ch.shift(BARS_ZERO - ch.zero_line.get_center())
    base_bar, orig_bar = ch.bars
    y_base, y_orig = ch.y_to_point(n.base_pnl), ch.y_to_point(n.orig_pnl)
    gx = orig_bar.get_right()[0] + 0.6
    gap = Rectangle(width=GAP_W, height=y_orig - y_base, stroke_width=0, fill_color=ORIGINAL,
                    fill_opacity=1).move_to([gx, (y_base + y_orig) / 2, 0])
    guides = VGroup(DashedLine([base_bar.get_right()[0] + 0.1, y_base, 0], [gx - 0.08, y_base, 0],
                               color=INK2, stroke_width=2, dash_length=0.08),
                    DashedLine([orig_bar.get_right()[0] + 0.1, y_orig, 0], [gx - 0.08, y_orig, 0],
                               color=INK2, stroke_width=2, dash_length=0.08))
    size = _text(money(n.total))
    better = _text("better per game", NOTE_SIZE, INK2)
    mid = (y_base + y_orig) / 2
    _put(size, gx + 0.25, mid + 0.06, align=-1)
    _put(better, gx + 0.25, mid - 0.08 - _cap(NOTE_SIZE), align=-1)
    title = _text(f"profit per game · {n.train} training games", LABEL_SIZE, INK2)
    _put(title, BARS_ZERO[0], ch.labels.get_top()[1] + 0.3)
    return SimpleNamespace(chart=ch, gap=gap, guides=guides, size=VGroup(size, better), title=title,
                           unit=ch.y_to_point(1.0) - ch.y_to_point(0.0))


def _rect(x: float, y0: float, y1: float, w: float, color: str) -> Rectangle:
    return Rectangle(width=w, height=y1 - y0, stroke_width=0, fill_color=color,
                     fill_opacity=1).move_to([x, (y0 + y1) / 2, 0])


def waterfall(n: SimpleNamespace, unit: float) -> SimpleNamespace:
    """The first guesses' gain over the baseline built up a step at a time, at the bar chart's
    scale (`unit` per dollar): gray steps that float on the running total, an orange total."""
    xs = [FALL_X + (i - 1.5) * FALL_SLOT for i in range(4)]
    levels = np.concatenate([[0.0], np.cumsum(n.steps)])
    y = lambda v: FALL_ZERO_Y + v * unit  # noqa: E731
    steps = VGroup(*(_rect(x, y(levels[i]), y(levels[i + 1]), FALL_BAR_W, INK2)
                     for i, x in enumerate(xs[:3])))
    total = _rect(xs[3], y(0), y(n.total), FALL_BAR_W, ORIGINAL)
    links = VGroup(*(DashedLine([xs[i] + FALL_BAR_W / 2 + 0.04, y(levels[i + 1]), 0],
                                [xs[i + 1] - FALL_BAR_W / 2 - 0.04, y(levels[i + 1]), 0],
                                color=INK2, stroke_width=2, dash_length=0.06) for i in range(3)))
    values = VGroup(*(_text(money(v)).next_to(bar, UP, buff=0.12)
                      for v, bar in zip([*n.steps, n.total], [*steps, total])))
    zero = Line([xs[0] - FALL_SLOT / 2, y(0), 0], [xs[3] + FALL_SLOT / 2, y(0), 0], color=AXIS,
                stroke_width=2)
    base = y(0) - 0.2 - _cap()
    names = VGroup(*(_put(_text(s), x, base) for s, x in
                     zip(["spread width", "jump guard", "model nudge", "first guesses"], xs)))
    title = _text("gain over the baseline ($ per game)", LABEL_SIZE, INK2)
    _put(title, FALL_X, y(n.total) + 0.95)
    return SimpleNamespace(steps=steps, total=total, links=links, values=values, zero=zero,
                           names=names, title=title)


def delay_bars(n: SimpleNamespace) -> SimpleNamespace:
    """What the model's nudge adds at each feed delay (training games), gray like its step."""
    delays = list(n.by_delay)
    names = ["instant feed" if d == 0 else f"{d:g} s late" + (" (ours)" if d == data.FEED_DELAY else "")
             for d in delays]
    ch = charts.bars([n.by_delay[d] for d in delays], names, [INK2] * len(delays), width=DELAY_W,
                     height=DELAY_H)
    ch.shift(DELAY_ZERO - ch.zero_line.get_center())
    title = _text("what the model nudge adds ($ per game)", LABEL_SIZE, INK2)
    _put(title, DELAY_ZERO[0], max(v.get_top()[1] for v in ch.value_labels) + 0.45)
    return SimpleNamespace(chart=ch, title=title, ours=delays.index(data.FEED_DELAY))


# ---- 5. the tiles ---------------------------------------------------------------------------------

RAMP_LO, RAMP_HI = "#1757ac", "#84b9f3"   # R21: the tiles' sequential ramp, low profit -> high
GRID_COLS = 24
TILE_PITCH = 0.185
TILE_SIDE = 0.15
GRID_AT = np.array([-1.8, 0.45, 0.0])     # the grid's center
UNLIT = GRID                              # a tile before its setting has been replayed
# the note's knob list: J and T get their words here, the first time they're named (the pick
# label in beat 10 and the tables' heads in beat 11 use the bare letters)
KNOBS_NOTE = "w, B, jump J, pause T and staleness"


def ramp(pnl) -> list[str]:
    """One ramp color per value, by rank: the lowest profit RAMP_LO, the highest RAMP_HI."""
    rank = pd.Series(np.asarray(pnl, dtype=float)).rank(method="average").to_numpy()
    t = (rank - 1) / max(len(rank) - 1, 1)
    lo, hi = ManimColor(RAMP_LO), ManimColor(RAMP_HI)
    return [interpolate_color(lo, hi, float(x)).to_hex().lower() for x in t]


def tile_grid(n: SimpleNamespace) -> SimpleNamespace:
    """One unlit tile per setting in knob order, GRID_COLS to a row; .colors (lit), a ramp key and
    a note on what a tile is."""
    count = len(n.rows)
    rows = -(-count // GRID_COLS)
    x0 = GRID_AT[0] - (GRID_COLS - 1) * TILE_PITCH / 2
    y0 = GRID_AT[1] + (rows - 1) * TILE_PITCH / 2
    tiles = VGroup(*(Square(TILE_SIDE).set_stroke(width=0).set_fill(UNLIT, 1)
                     .move_to([x0 + (i % GRID_COLS) * TILE_PITCH, y0 - (i // GRID_COLS) * TILE_PITCH, 0])
                     for i in range(count)))
    tiles.set_z_index(2)
    key = VGroup(*(Square(0.22).set_stroke(width=0).set_fill(c, 1)
                   for c in ramp(np.arange(6))[::-1])).arrange(DOWN, buff=0.06)
    key.move_to([tiles.get_right()[0] + 1.0, GRID_AT[1] + 0.35, 0])
    hi = _put(_text("higher profit", NOTE_SIZE, INK2), key.get_right()[0] + 0.18,
              key[0].get_y() - _cap(NOTE_SIZE) / 2, align=-1)
    lo = _put(_text("lower profit", NOTE_SIZE, INK2), key.get_right()[0] + 0.18,
              key[-1].get_y() - _cap(NOTE_SIZE) / 2, align=-1)
    note = VGroup(_text("1 tile = 1 setting of", NOTE_SIZE, INK2),
                  _text(KNOBS_NOTE, NOTE_SIZE, INK2))
    _put(note[0], key.get_left()[0], key.get_bottom()[1] - 0.45 - _cap(NOTE_SIZE), align=-1)
    _put(note[1], key.get_left()[0], _base(note[0]) - 0.36, align=-1)
    return SimpleNamespace(tiles=tiles, colors=ramp(n.rows["pnl"]), key=VGroup(key, hi, lo),
                           note=note)


# ---- 6-9. the scatter, the zoom, the floor and the pick -------------------------------------------

PLOT_LEFT, PLOT_BOTTOM, PLOT_W, PLOT_H = -4.8, -1.2, 8.4, 3.45
PLOT_TOP = PLOT_BOTTOM + PLOT_H
FULL = ((0, 300, 100), (-60, 5, 20), [0, 100, 200, 300], [-60, -40, -20, 0])
ZOOM = ((0, 40, 10), (-4, 1.5, 1), [0, 10, 20, 30, 40], [-4, -3, -2, -1, 0, 1])
DOT_R = 0.05
PICK_R = 0.095
DIM = 0.22                                # dots out of the running
REST = 0.4                                # dots still in the running, while the pick is shown


def scatter_axes(spec) -> charts.Axes:
    xr, yr, xt, yt = spec
    ax = charts.axes(xr, yr, PLOT_W, PLOT_H, "fills per game", "profit ($ per game)",
                     x_ticks=xt, y_ticks=yt)
    ax.shift(np.array([PLOT_LEFT, PLOT_BOTTOM, 0.0]) - ax.c2p(xr[0], yr[0]))
    ax.marks = ax.submobjects[ax.submobjects.index(ax.x_tick_labels) - 1]  # the x tick marks
    return ax


def _inside(spec, x: float, y: float) -> bool:
    (x0, x1, _), (y0, y1, _) = spec[0], spec[1]
    return x0 <= x <= x1 and y0 <= y <= y1


def scatter(n: SimpleNamespace) -> SimpleNamespace:
    """Both views of fills against profit: the dots (full view), where the dots inside the zoom
    window go, the zoom box, the trap's ring and label, the floor and the pick with its label."""
    full, zoom = scatter_axes(FULL), scatter_axes(ZOOM)
    fills, pnl = n.rows["fills"].to_numpy(), n.rows["pnl"].to_numpy()
    dots = [Dot(full.c2p(x, y), radius=DOT_R, color=c).set_stroke(width=0)
            for x, y, c in zip(fills, pnl, ramp(pnl))]
    shown = np.array([_inside(ZOOM, x, y) for x, y in zip(fills, pnl)])
    zoomed = {int(i): zoom.c2p(fills[i], pnl[i]) for i in np.flatnonzero(shown)}
    (x0, x1, _), (y0, y1, _) = ZOOM[0], ZOOM[1]
    box = Rectangle(width=full.c2p(x1, y0)[0] - full.c2p(x0, y0)[0],
                    height=full.c2p(x0, y1)[1] - full.c2p(x0, y0)[1]).set_stroke(INK, 2)
    box.move_to((full.c2p(x0, y0) + full.c2p(x1, y1)) / 2)
    frame = Rectangle(width=PLOT_W, height=PLOT_H).set_stroke(INK, 2)
    frame.move_to([PLOT_LEFT + PLOT_W / 2, PLOT_BOTTOM + PLOT_H / 2, 0])

    names = list(n.rows["setting"])
    base = names.index(tune.name(backtest.BASELINE))
    dots[base].set_fill(BASELINE, 1)  # the baseline's gray, as everywhere else; its tile stays on the ramp
    base_label = _put(_text("baseline", NOTE_SIZE, INK2), dots[base].get_left()[0] - 0.15,
                      dots[base].get_y() - _cap(NOTE_SIZE) / 2, align=1)

    # The top setting sits a little above zero on very few fills: a trap, not a profit.
    best = names.index(n.best)
    at = zoomed[best]
    ring = Dot(at, radius=0.15).set_fill(opacity=0).set_stroke(INK, 2)
    trap = _put(_text(f"the trap: only {round(n.best_fills)} fills a game, too few to trust"),
                at[0] + 0.3, at[1] - _cap() / 2, align=-1)

    fx = zoom.c2p(n.floor, y0)[0]
    floor = DashedLine([fx, PLOT_BOTTOM, 0], [fx, PLOT_TOP + 0.12, 0], color=INK, stroke_width=3,
                       dash_length=0.1)
    floor_label = _put(_text(f"at least {n.floor} fills a game"), fx + 0.15,
                       _base(zoom.y_title), align=-1)  # on the y title's baseline, over the plot

    pick = names.index(n.pick)
    pick_dot = Dot(zoomed[pick], radius=PICK_R, color=TUNED).set_stroke(BG, 4)
    p = n.params
    lines = VGroup(_text("the pick"),
                   _text(f"w {p['w']:g} · B {p['b']:g} · J {cents(p['jump'])} · T {p['cooldown']:g} s",
                         NOTE_SIZE, INK),
                   _text(f"{money(n.train_pnl)} ± {money(n.train_ci, sign=False)} a game, training",
                         NOTE_SIZE, INK2))
    lx = zoomed[pick][0] + 0.6
    _put(lines[0], lx, PLOT_TOP - 0.3 - _cap(), align=-1)
    _put(lines[1], lx, _base(lines[0]) - 0.36, align=-1)
    _put(lines[2], lx, _base(lines[1]) - 0.33, align=-1)
    leader = Line(zoomed[pick] + np.array([0.1, 0.1, 0]), [lx - 0.1, lines[1].get_y(), 0],
                  color=INK2, stroke_width=2)
    for m in (base_label, trap, floor_label, lines):
        m.set_z_index(4)
    return SimpleNamespace(full=full, zoom=zoom, dots=dots, shown=shown, zoomed=zoomed, box=box,
                           frame=frame, base=base, base_label=base_label, best=best, ring=ring,
                           trap=trap, floor=floor, floor_label=floor_label, pick=pick,
                           pick_dot=pick_dot, pick_label=VGroup(lines, leader),
                           left=np.flatnonzero(shown & (fills < n.floor)))


# ---- 10. the two halves ---------------------------------------------------------------------------

LIST_X = (-5.3, 1.1)        # each list's left edge (its rank numbers)
COLS = (1.15, 1.9, 2.6, 3.4)  # w, B, J, T: cell centers from a list's left edge
LIST_TOP = 0.95             # the first row's center
ROW_PITCH = 0.48


def _cells(row: pd.Series) -> list[str]:
    return [f"{row['w']:g}", f"{row['b']:g}", cents(row["jump"]), f"{row['cooldown']:g} s"]


def halves(n: SimpleNamespace, colors: list[str]) -> SimpleNamespace:
    """The top TOP settings by profit in the earlier and in the later half of the training games
    (of those with at least the floor's fills), as two small tables: rank, a dot in the setting's
    tile color (the pick's blue) and its w, B, J, T (a 'stale 1¢' tag for that option). A link
    joins each setting that is in both lists."""
    names = list(n.rows["setting"])
    rows = n.rows.set_index("setting")
    lists, dots = [], []
    for x0, order, head in zip(LIST_X, (n.early, n.late),
                               ("earlier half of training", "later half of training")):
        cells_mid = x0 + (COLS[0] + COLS[-1]) / 2
        title = _put(_text(head, LABEL_SIZE, INK2), cells_mid, LIST_TOP + 0.9)
        heads = VGroup(*(_put(_text(k, LABEL_SIZE, INK2), x0 + c, LIST_TOP + 0.42)
                         for k, c in zip("wBJT", COLS)))
        block = VGroup()
        for k, s in enumerate(order):
            y = LIST_TOP - k * ROW_PITCH
            mine = s == n.pick
            ink = INK if mine else INK2
            rank = _put(_text(str(k + 1), LABEL_SIZE, ink), x0 + 0.2, y - _cap() / 2, align=1)
            dot = Dot([x0 + 0.5, y, 0], radius=PICK_R if mine else 0.075,
                      color=TUNED if mine else colors[names.index(s)]).set_stroke(BG, 3)
            cells = VGroup(*(_put(_text(v, LABEL_SIZE, ink), x0 + c, y - _cap() / 2)
                             for v, c in zip(_cells(rows.loc[s]), COLS)))
            stale = rows.loc[s, "stale_jump"]
            if not pd.isna(stale):
                cells.add(_put(_text(f"stale {cents(stale)}", NOTE_SIZE, INK2),
                               x0 + COLS[-1] + 0.5, y - _cap(NOTE_SIZE) / 2, align=-1))
            block.add(VGroup(rank, dot, cells))
            dots.append((names.index(s), dot))
        lists.append(SimpleNamespace(title=title, heads=heads, rows=block))
    left_end = lists[0].rows.get_right()[0] + 0.15
    right_end = min(r[0].get_left()[0] for r in lists[1].rows) - 0.15  # clear of the widest rank
    links = VGroup()
    for i, s in enumerate(n.early):
        if s in n.late:
            a, b = lists[0].rows[i], lists[1].rows[n.late.index(s)]
            mine = s == n.pick
            links.add(Line([left_end, a[1].get_y(), 0], [right_end, b[1].get_y(), 0],
                           color=TUNED if mine else INK2, stroke_width=3 if mine else 2))
    agree = _text(f"rank agreement between the halves, all {n.settings} settings: "
                  f"{n.agreement:.2f}")
    _put(agree, 0.0, LIST_TOP - (TOP - 1) * ROW_PITCH - 0.72)
    note = _text(f"top {TOP} of the {n.n_eligible} settings with at least {n.floor} fills a game",
                 NOTE_SIZE, INK2)
    _put(note, 0.0, _base(agree) - 0.38)
    return SimpleNamespace(lists=lists, dots=dots, links=links, agree=agree, note=note)


# ---- 11. the lock ---------------------------------------------------------------------------------

CARD_AT = np.array([-2.4, 0.45, 0.0])
CARD_W, CARD_H = 5.0, 3.3
LOCKED_VAULT_AT = np.array([3.4, 0.7, 0.0])


def settings_card(n: SimpleNamespace) -> SimpleNamespace:
    """The locked settings on a card: what each knob does, and where they were saved; a padlock
    on its corner (open, and its shut twin) and the vault to its right, still sealed."""
    p = n.params
    card = RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.15).set_stroke(INK2, 2)
    card.set_fill(BG, 1).move_to(CARD_AT).set_z_index(1)
    x0, top = card.get_left()[0] + 0.4, card.get_top()[1]
    swatch = Dot([x0 + 0.1, top - 0.5, 0], radius=PICK_R, color=TUNED).set_stroke(BG, 3)
    title = _put(_text("tuned settings"), x0 + 0.4, top - 0.5 - _cap() / 2, align=-1)
    knobs = [(f"w = {p['w']:g}", "model weight"),
             (f"B = {p['b']:g}", "width per basket risk"),
             (f"J = {cents(p['jump'])}", "jump guard trigger"),
             (f"T = {p['cooldown']:g} s", "jump guard pause")]
    rows = VGroup()
    for k, (knob, what) in enumerate(knobs):
        y = top - 1.08 - k * 0.42
        rows.add(VGroup(_put(_text(knob), x0, y - _cap() / 2, align=-1),
                        _put(_text(what, NOTE_SIZE, INK2), x0 + 1.6, y - _cap(NOTE_SIZE) / 2,
                             align=-1)))
    saved = _put(_text(f"saved to {tune.LOCKED_PATH.name}", NOTE_SIZE, INK2), x0,
                 card.get_bottom()[1] + 0.32, align=-1)
    for m in (swatch, title, rows, saved):
        m.set_z_index(2)
    shut = icons.padlock(closed=True, size=0.6)
    shut.move_to(card.get_corner(UP + np.array([1.0, 0, 0])) + np.array([-0.45, 0.08, 0]))
    lock = icons.padlock(closed=False, size=0.6).move_to(shut, aligned_edge=DOWN)
    for m in (lock, shut):
        m.set_z_index(4)
    v = icons.vault(VAULT_SIZE * 0.85).move_to(LOCKED_VAULT_AT).set_z_index(3)
    under = VGroup(_text(f"{n.held} held-out games"),
                   _text("opened once, in chapter 9", NOTE_SIZE, INK2))
    _put(under[0], v.get_x(), v.get_bottom()[1] - 0.25 - _cap())
    _put(under[1], v.get_x(), _base(under[0]) - 0.38)
    arrow = Arrow([card.get_right()[0] + 0.2, v.get_y(), 0], [v.get_left()[0] - 0.25, v.get_y(), 0],
                  buff=0, color=INK2, stroke_width=3, max_tip_length_to_length_ratio=0.12)
    return SimpleNamespace(card=card, swatch=swatch, title=title, rows=rows, saved=saved, lock=lock,
                           shut=shut, vault=v, under=under, arrow=arrow)


# ---- the scene ------------------------------------------------------------------------------------

class Pulse(Animation):
    """Scale a mobject up by `factor` and back once, about its center: the padlock's click. It
    restores the mobject exactly (an .animate with there_and_back would re-apply the scale)."""

    def __init__(self, mobject: Mobject, factor: float = 1.2, **kwargs):
        self.factor = factor
        super().__init__(mobject, **kwargs)

    def interpolate_mobject(self, alpha: float) -> None:
        self.mobject.become(self.starting_mobject)
        self.mobject.scale(1 + (self.factor - 1) * np.sin(np.pi * self.rate_func(alpha)))


class Ch08Tuning(ExplainerScene):
    chapter = 8

    def construct(self):
        n = numbers()
        cap = captions(n)
        self.open_chapter()

        # 1. The calendar: the months, then the two blocks of games.
        cal = calendar(n)
        self.beat(cap["split"], Succession(
            AnimationGroup(Create(cal.ruler), FadeIn(cal.names), FadeIn(cal.years), run_time=0.8),
            GrowFromEdge(cal.train, LEFT, run_time=0.8),
            AnimationGroup(FadeIn(cal.train_text), FadeIn(cal.use), run_time=0.5),
            GrowFromEdge(cal.held, LEFT, run_time=0.6),
            FadeIn(cal.held_text, run_time=0.4)))

        # 2. The held-out block shrinks and drops into the vault, and the padlock shuts.
        vs = vault_stage(n, cal)
        cal.held.set_z_index(1)  # under the vault, which hides it once it is inside
        self.beat(cap["vault"], Succession(
            FadeIn(vs.vault, run_time=0.6),
            AnimationGroup(FadeOut(cal.held_text, run_time=0.3), Transform(cal.held, vs.above),
                           run_time=0.9),
            Transform(cal.held, vs.inside, run_time=0.7),
            Transform(vs.vault.lock, vs.shut, run_time=0.5),
            Pulse(vs.vault.lock, run_time=0.35),
            AnimationGroup(FadeIn(vs.name), FadeIn(vs.sealed), run_time=0.5)))
        self.remove(cal.held)  # inside the vault, out of sight
        badge = (vs.vault, vs.badge)

        # 3. The vault shrinks to a badge; the training bars, and the gap between their ends.
        fb = first_bars(n)
        ch = fb.chart
        self.beat(cap["bars"], Succession(
            FadeOut(VGroup(cal.ruler, cal.names, cal.years, cal.train, cal.train_text, cal.use,
                           vs.name, vs.sealed), run_time=0.5),
            AnimationGroup(Transform(vs.vault, vs.corner), FadeIn(vs.badge), lag_ratio=0.5,
                           run_time=1.0),
            AnimationGroup(Create(ch.zero_line), FadeIn(VGroup(ch.labels, fb.title)), run_time=0.5),
            AnimationGroup(*(GrowFromEdge(b, UP) for b in ch.bars), run_time=0.8),
            AnimationGroup(Create(ch.whiskers), FadeIn(ch.value_labels), run_time=0.5),
            AnimationGroup(Create(fb.guides), GrowFromEdge(fb.gap, DOWN), run_time=0.8),
            FadeIn(fb.size, run_time=0.4)))

        # 4. The gap becomes the waterfall's total; the gray steps build up to it.
        wf = waterfall(n, fb.unit)
        self.beat(cap["waterfall"], Succession(
            AnimationGroup(FadeOut(VGroup(ch.bars, ch.whiskers, ch.labels, ch.value_labels, fb.guides,
                                          fb.size, fb.title)),
                           Transform(ch.zero_line, wf.zero), Transform(fb.gap, wf.total),
                           run_time=1.0),
            AnimationGroup(FadeIn(wf.names[3]), FadeIn(wf.values[3]), FadeIn(wf.title), run_time=0.4),
            *(AnimationGroup(GrowFromEdge(wf.steps[i], DOWN), FadeIn(wf.values[i]),
                             FadeIn(wf.names[i]), run_time=0.7 if i == 0 else 0.5)
              for i in range(3)),
            Create(wf.links, run_time=0.5)))

        # 5. The model's step grows into what the model adds at each feed delay.
        db = delay_bars(n)
        dc = db.chart
        others = [i for i in range(len(dc.bars)) if i != db.ours]
        self.beat(cap["delay"], Succession(
            AnimationGroup(FadeOut(VGroup(wf.steps[0], wf.steps[1], fb.gap, wf.links, wf.names,
                                          wf.title, wf.values[0], wf.values[1], wf.values[3])),
                           Transform(ch.zero_line, dc.zero_line),
                           Transform(wf.steps[2], dc.bars[db.ours]),
                           Transform(wf.values[2], dc.value_labels[db.ours]), run_time=1.2),
            AnimationGroup(FadeIn(dc.labels[db.ours]), FadeIn(db.title), run_time=0.4),
            AnimationGroup(*(GrowFromEdge(dc.bars[i], DOWN) for i in others), run_time=0.8),
            AnimationGroup(*(FadeIn(dc.value_labels[i]) for i in others),
                           *(FadeIn(dc.labels[i]) for i in others), run_time=0.5)))

        # 6. Tuning: a tile per setting, lit by its profit on the training games.
        self.clear_stage(*badge)
        tg = tile_grid(n)
        tiles = tg.tiles
        self.beat(cap["grid"], Succession(
            FadeIn(tiles, lag_ratio=0.002, run_time=1.0),
            LaggedStart(*(t.animate.set_fill(c, 1) for t, c in zip(tiles, tg.colors)),
                        lag_ratio=0.004, run_time=2.2),
            AnimationGroup(FadeIn(tg.key), FadeIn(tg.note), run_time=0.5)))

        # 7. Each tile flies to its dot: fills per game across, profit up.
        sc = scatter(n)
        full, zoom = sc.full, sc.zoom
        self.beat(cap["scatter"], Succession(
            AnimationGroup(FadeOut(tg.key), FadeOut(tg.note), Create(full), run_time=0.9),
            LaggedStart(*(Transform(t, d) for t, d in zip(tiles, sc.dots)), lag_ratio=0.003,
                        run_time=2.4),
            FadeIn(sc.base_label, run_time=0.4)))

        # 8. Zoom into the top-left corner: the most profitable settings hardly trade.
        self.beat(cap["trap"], Succession(
            Create(sc.box, run_time=0.6),
            AnimationGroup(*(tiles[i].animate.set_fill(opacity=0) for i in np.flatnonzero(~sc.shown)),
                           FadeOut(sc.base_label), FadeOut(full.grid), FadeOut(full.marks),
                           FadeOut(full.x_tick_labels), FadeOut(full.y_tick_labels), run_time=0.5),
            AnimationGroup(Transform(sc.box, sc.frame),
                           *(tiles[i].animate.move_to(p) for i, p in sc.zoomed.items()),
                           FadeIn(zoom.grid), FadeIn(zoom.marks), FadeIn(zoom.x_tick_labels),
                           FadeIn(zoom.y_tick_labels), run_time=1.6),
            AnimationGroup(FadeOut(sc.box), Create(sc.ring), FadeIn(sc.trap), run_time=0.7)))

        # 9. The floor: at least so many fills a game; everything left of it is out.
        self.beat(cap["floor"], Succession(
            AnimationGroup(FadeOut(sc.ring), FadeOut(sc.trap), run_time=0.4),
            AnimationGroup(Create(sc.floor), FadeIn(sc.floor_label), run_time=0.9),
            AnimationGroup(*(tiles[i].animate.set_fill(opacity=DIM) for i in sc.left), run_time=0.7)))

        # 10. The pick: the best setting right of the floor, in blue.
        left = set(sc.left.tolist())
        rest = [i for i in sc.zoomed if i not in left and i != sc.pick]
        pick = tiles[sc.pick]
        pick.set_z_index(5)
        self.beat(cap["pick"], Succession(
            AnimationGroup(*(tiles[i].animate.set_fill(opacity=REST) for i in rest),
                           Transform(pick, sc.pick_dot), run_time=0.8),
            AnimationGroup(Create(sc.pick_label[1]), FadeIn(sc.pick_label[0]), run_time=0.6)))

        # 11. The halves of training agree: two top-5 tables with the pick first in both.
        hv = halves(n, tg.colors)
        plot = VGroup(full.x_axis, full.y_axis, full.x_title, full.y_title, zoom.grid, zoom.marks,
                      zoom.x_tick_labels, zoom.y_tick_labels, sc.floor, sc.floor_label, sc.pick_label)
        self.beat(cap["halves"], Succession(
            AnimationGroup(*(TransformFromCopy(tiles[i], dot) for i, dot in hv.dots), FadeOut(plot),
                           FadeOut(tiles), run_time=1.2),
            AnimationGroup(*(FadeIn(VGroup(lst.title, lst.heads, *(VGroup(r[0], r[2]) for r in lst.rows)))
                             for lst in hv.lists), run_time=0.7),
            Create(hv.links, run_time=0.6),
            AnimationGroup(FadeIn(hv.agree), FadeIn(hv.note), run_time=0.5)))

        # 12. Locked: the pick's knobs on a card, a padlock shuts, the vault waits for chapter 9.
        sd = settings_card(n)
        first = hv.lists[0].rows[0][1]  # the pick's dot, first in the earlier half
        first.set_z_index(2)
        self.clear_stage(first, *badge)
        self.beat(cap["lock"], Succession(
            AnimationGroup(Transform(first, sd.swatch), FadeIn(sd.card), FadeIn(sd.title),
                           run_time=0.8),
            AnimationGroup(FadeIn(sd.rows, lag_ratio=0.2), FadeIn(sd.saved), run_time=0.8),
            FadeIn(sd.lock, run_time=0.4),
            # introducer: a Succession puts a non-introducer's mobject on stage when the beat
            # starts, and this padlock must only appear with its FadeIn
            Transform(sd.lock, sd.shut, run_time=0.5, introducer=True),
            Pulse(sd.lock, run_time=0.35, introducer=True),
            AnimationGroup(FadeOut(vs.badge), Transform(vs.vault, sd.vault), run_time=0.9),
            AnimationGroup(Create(sd.arrow), FadeIn(sd.under), run_time=0.6)))
        self.close_chapter()


# ---- tests ----------------------------------------------------------------------------------------

def _in_stage(m: Mobject) -> bool:
    return (m.get_left()[0] >= -STAGE_HALF_W - 1e-6 and m.get_right()[0] <= STAGE_HALF_W + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6 and m.get_top()[1] <= STAGE_TOP + 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _texts(*ms: Mobject) -> list[Text]:
    return [t for m in ms for t in m.get_family() if isinstance(t, Text)]


def _stages(n: SimpleNamespace) -> dict[str, list[Mobject]]:
    """What is on the stage at the end of each beat; the badge (last two) from beat 3 to 11."""
    cal = calendar(n)
    vs = vault_stage(n, cal)
    fb, tg, sc = first_bars(n), tile_grid(n), scatter(n)
    wf, db, hv, sd = waterfall(n, fb.unit), delay_bars(n), halves(n, tg.colors), settings_card(n)
    zoomed = VGroup(*(Dot(p, radius=DOT_R) for p in sc.zoomed.values()))
    tables = [VGroup(lst.title, lst.heads, lst.rows) for lst in hv.lists]
    badge = [vs.corner, vs.badge]
    return {
        "split": [cal.ruler, cal.names, cal.years, cal.train, cal.held, cal.train_text,
                  cal.held_text, cal.use],
        "vault": [cal.ruler, cal.names, cal.years, cal.train, cal.train_text, cal.use, vs.vault,
                  vs.above, vs.name, vs.sealed],
        "bars": [fb.chart, fb.gap, fb.guides, fb.size, fb.title, *badge],
        "waterfall": [wf.steps, wf.total, wf.links, wf.values, wf.zero, wf.names, wf.title, *badge],
        "delay": [db.chart, db.title, *badge],
        "grid": [tg.tiles, tg.key, tg.note, *badge],
        "scatter": [sc.full, VGroup(*sc.dots), sc.base_label, *badge],
        "trap": [sc.zoom, zoomed, sc.ring, sc.trap, *badge],
        "floor": [sc.zoom, zoomed, sc.floor, sc.floor_label, *badge],
        "pick": [sc.zoom, zoomed, sc.floor, sc.floor_label, sc.pick_dot, sc.pick_label, *badge],
        "halves": [*tables, hv.links, hv.agree, hv.note, *badge],
        "lock": [sd.card, sd.swatch, sd.title, sd.rows, sd.saved, sd.shut, sd.vault, sd.under,
                 sd.arrow],
    }


def test_numbers():
    """The chapter's numbers are spec section 9's."""
    n = numbers()
    assert (n.train, n.held, n.settings, n.floor) == (792, 580, 568, 15)
    assert [round(s, 2) for s in n.steps] == [39.40, 4.16, 1.75] and round(n.total, 2) == 45.31
    assert round(sum(n.steps), 2) == round(n.total, 2)  # the waterfall's labels add up
    assert (round(n.base_pnl, 2), round(n.orig_pnl, 2)) == (-55.33, -10.01)
    assert [round(v, 2) for v in n.by_delay.values()] == [8.70, 5.08, 1.75]
    assert (round(n.train_pnl, 2), round(n.train_ci, 2)) == (-0.60, 0.84)
    assert round(n.agreement, 2) == 0.99 and round(n.best_fills) == 5
    assert n.early[0] == n.late[0] == n.pick  # the pick is #1 in both halves


def test_tiles_in_knob_order():
    """One tile per setting, 24 to a row, in the sweep's order; lit by profit rank."""
    n = numbers()
    tg = tile_grid(n)
    assert len(tg.tiles) == len(n.rows) == 568
    assert list(n.rows["setting"]) == [tune.name(p) for p in tune.settings()]
    assert len({round(t.get_x(), 6) for t in tg.tiles}) == GRID_COLS
    order = np.argsort(n.rows["pnl"].to_numpy(), kind="stable")
    light = [ManimColor(tg.colors[i]).to_rgb().sum() for i in order]
    assert all(b >= a - 1e-9 for a, b in zip(light, light[1:]))  # lighter = more profit
    assert tg.colors[order[0]] == RAMP_LO and tg.colors[order[-1]] == RAMP_HI


def test_calendar_windows():
    """The blocks span batch_compare's windows, month by month."""
    cal = calendar(numbers())
    assert [m.strftime("%Y-%m") for m in (cal.months[0], cal.months[-1])] == ["2025-04", "2026-06"]
    assert abs(cal.train.get_left()[0] - STRIP_X0) < 1e-6
    assert abs(cal.held.get_right()[0] - cal.x_end) < 1e-6
    split = STRIP_X0 + MONTH_W * 10  # February 2026
    assert cal.train.get_right()[0] < split < cal.held.get_left()[0]


def test_scatter_story():
    """The trap's dot is the most profitable one and is under the floor; the pick clears the floor
    and no setting that does is more profitable; nothing else sits under the labels; the
    baseline's dot is the baseline's gray."""
    n = numbers()
    sc = scatter(n)
    fills, pnl = n.rows["fills"].to_numpy(), n.rows["pnl"].to_numpy()
    assert sc.best == int(np.argmax(pnl)) and fills[sc.best] < n.floor
    assert sc.dots[sc.base].get_fill_color().to_hex().lower() == BASELINE.lower()
    ok = fills >= n.floor
    assert ok[sc.pick] and pnl[sc.pick] == pnl[ok].max()
    labels = [sc.trap, sc.floor_label, *sc.pick_label[0]]
    for i, p in sc.zoomed.items():
        dot = Dot(p, radius=DOT_R)
        for lab in labels:
            if not (lab is sc.trap and i == sc.best):
                assert not _overlap(dot, lab, pad=0.04), (n.rows["setting"][i], lab.text)


def test_layout():
    """Every beat's stage fits, no text touches other text, and the corner badge stays clear."""
    n = numbers()
    for name, parts in _stages(n).items():
        for m in parts:
            assert _in_stage(m), (name, type(m).__name__)
        texts = _texts(*parts)
        for i, a in enumerate(texts):
            for b in texts[i + 1:]:
                assert not _overlap(a, b, pad=0.03), (name, a.text, b.text)
        if name not in ("split", "vault", "lock"):
            badge = VGroup(*parts[-2:])
            for m in parts[:-2]:
                for f in m.get_family():
                    if f.has_points():
                        assert not _overlap(f, badge, pad=0.1), (name, type(f).__name__)


def test_columns_line_up():
    """The card's columns line up on their ink (a j's hook hangs left), the halves' links all end
    at one x, and the delay chart's names each fit on one line."""
    n = numbers()
    rows = settings_card(n).rows
    for col in (0, 1):
        assert len({round(_ink_left(r[col]), 6) for r in rows}) == 1, col
    links = halves(n, tile_grid(n).colors).links
    assert len(links) >= 2 and len({round(ln.get_end()[0], 6) for ln in links}) == 1
    for name in delay_bars(n).chart.labels:
        assert len(name) == 1, [t.text for t in name]


def test_no_model_yellow():
    """R7: ORIGINAL orange is on screen, so nothing in this chapter is MODEL yellow."""
    from style import MODEL
    for name, parts in _stages(numbers()).items():
        for m in parts:
            for f in m.get_family():
                if f.has_points():
                    for c in (f.get_fill_color(), f.get_stroke_color()):
                        assert c.to_hex().lower() != MODEL.lower(), name


def test_captions_fit():
    for text in captions(numbers()).values():
        lines = caption(text)
        assert 1 <= len(lines) <= 2, text
        assert len(lines) == 1 or len(lines[-1].original_text.split()) >= 2, text  # no lone word
    assert len(caption(captions(numbers())["grid"])) == 1


def test_knobs_named():
    """M2: beat 6's note gives J and T their words (jump, pause) before beat 10's pick label and
    beat 11's table heads use the bare letters; beat 12's card defines them in full."""
    note = tile_grid(numbers()).note
    assert [t.original_text for t in note] == ["1 tile = 1 setting of", KNOBS_NOTE]
    assert KNOBS_NOTE == "w, B, jump J, pause T and staleness"


TESTS = [test_numbers, test_tiles_in_knob_order, test_calendar_windows, test_scatter_story,
         test_layout, test_columns_line_up, test_no_model_yellow, test_captions_fit,
         test_knobs_named]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch08_tuning): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
