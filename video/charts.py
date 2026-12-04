"""Shared chart builders for the explainer video: axes, lines, end labels, legends, bars, intervals.

The dataviz rules, in Manim units (1 unit = 135 px at 1080p; stroke_width w draws w / 100 units):
- Text is INK or INK2, never a series color: the colored swatch or mark beside it carries identity.
- Axes AXIS and gridlines GRID, thin, with few ticks; tick labels that would collide are thinned.
- Bars grow from a zero line (negatives hang down), with a small rounded data end and air between
  bars; each value sits just past its bar's end, or past its whisker.
- Text is never below size 20, so charts still read in the 854 x 480 draft.

Run the unit tests (icons.py's too):  uv run --group video python video/charts.py
"""

import re
import sys
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from style import (AXIS, BASELINE, BG, GRID, INK, INK2, LABEL_SIZE, NOTE_SIZE,  # noqa: E402
                   ORIGINAL, QUOTES, TUNED, in_safe_area, label, money)  # (imports style before manim)
from manim import (DOWN, ORIGIN, UP, Axes, CapStyleType, DashedVMobject, Dot, Line,  # noqa: E402
                   LineJointType, Mobject, RoundedRectangle, Text, VGroup, VMobject)

GAP = 0.12        # mark to text
SWATCH = 0.3      # legend / end-label dash length
SWATCH_W = 6      # its stroke: 0.06 units, 8 px at 1080p
_NICE = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)


# ---- text placed by its baseline, so a row of labels lines up whatever their descenders --------

def _text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    """style.label, plus .base_dy (its baseline's height above its bottom) and .cap (cap height)."""
    t = label(s, size, color)
    ref = label("H" + s, size, color)  # an 'H' sits on the baseline and is one cap height tall
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    t.cap = ref[0].height
    return t


def _base(t: Text) -> float:
    return t.get_bottom()[1] + t.base_dy


def _put(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    t.shift(np.array([x - edge, base_y - _base(t), 0.0]))
    return t


def _minus(s: str) -> str:
    return "−" + s[1:] if s.startswith("-") else s  # a true minus, as style.money writes


# ---- axes and lines -----------------------------------------------------------------------------

def _ticks(r: Sequence[float]) -> list[float]:
    lo, hi, step = r
    return [round(lo + i * step, 10) for i in range(int(round((hi - lo) / step)) + 1)
            if lo + i * step <= hi + 1e-9]


def _thin(values: list[float], pos: list[float], ext: list[float], gap: float,
          step: float | None = None, max_n: int | None = None) -> list[int]:
    """Indices of the tick labels to keep: the smallest nice stride that leaves `gap` between
    neighbors. Automatic ticks (step given) keep round multiples and at most max_n labels."""
    keep: list[int] = []
    for k in _NICE:
        start = 0
        if step:
            start = next((i for i, v in enumerate(values)
                          if abs(v / (k * step) - round(v / (k * step))) < 1e-6), 0)
        keep = list(range(start, len(values), k))
        if max_n and len(keep) > max_n:
            continue
        if all(abs(pos[j] - pos[i]) >= (ext[i] + ext[j]) / 2 + gap for i, j in zip(keep, keep[1:])):
            return keep
    return keep[:1]


def axes(x_range: tuple[float, float, float], y_range: tuple[float, float, float], width: float,
         height: float, x_label: str, y_label: str, x_ticks: list[float] | None = None,
         y_ticks: list[float] | None = None,
         fmt: Callable[[float], str] = lambda v: f"{v:g}") -> Axes:
    """Quiet axes, `width` x `height` for the plot area.

    An AXIS baseline runs along the bottom with short ticks. GRID lines mark the y ticks (AXIS at
    0) and carry the y scale, so there is no vertical axis line. Tick labels are INK2 at size 20:
    fmt writes the y ticks, the x ticks print as plain numbers. Without explicit ticks, the range
    steps are thinned to at most 8 x and 6 y labels. The axis titles are INK2: y above the
    top-left corner, x centered below. Adds .grid, .x_tick_labels, .y_tick_labels, .x_title and
    .y_title (a title is None when its label is "").

    ax.c2p, ax.plot and line() work as usual. Manim's add_coordinates / get_axis_labels need LaTeX:
    don't call them.
    """
    (x0, x1, xs), (y0, y1, ys) = x_range, y_range
    ax = Axes(x_range=[x0, x1, xs], y_range=[y0, y1, ys], x_length=width, y_length=height,
              tips=False, axis_config={"color": AXIS, "stroke_width": 2, "include_ticks": False})
    ax.y_axis.set_stroke(width=0)  # kept for c2p; width 0 (not opacity 0) survives set_opacity dimming
    left, right = ax.c2p(x0, y0)[0], ax.c2p(x1, y0)[0]
    bottom, top = ax.c2p(x0, y0)[1], ax.c2p(x0, y1)[1]
    ax.x_axis.shift(np.array([0.0, bottom - ax.x_axis.get_center()[1], 0.0]))  # c2p is unchanged

    yv = list(y_ticks) if y_ticks is not None else _ticks(y_range)
    ytext = [_minus(fmt(v)) for v in yv]
    ypos = [ax.c2p(x0, v)[1] for v in yv]
    auto = y_ticks is None  # label heights estimated at 0.25 (a '$' label at size 20)
    keep = _thin(yv, ypos, [0.0125 * NOTE_SIZE] * len(yv), 0.15, ys if auto else None,
                 6 if auto else None)
    ax.grid, ax.y_tick_labels = VGroup(), VGroup()
    for i in keep:
        if abs(ypos[i] - bottom) > 1e-6:  # the baseline already draws the bottom line
            zero = abs(yv[i]) < 1e-12
            ax.grid.add(Line([left, ypos[i], 0], [right, ypos[i], 0], color=AXIS if zero else GRID,
                             stroke_width=2 if zero else 1.5))
        if ytext[i]:
            t = _text(ytext[i], NOTE_SIZE, INK2)
            ax.y_tick_labels.add(_put(t, left - 0.15, ypos[i] - t.cap / 2, align=1))

    xv = list(x_ticks) if x_ticks is not None else _ticks(x_range)
    xtext = [_minus(f"{v:g}") for v in xv]
    xpos = [ax.c2p(v, y0)[0] for v in xv]
    auto = x_ticks is None  # label widths estimated at 0.136 per character, a little generous
    keep = _thin(xv, xpos, [0.0068 * NOTE_SIZE * len(s) for s in xtext], 0.3, xs if auto else None,
                 8 if auto else None)
    tick_marks, ax.x_tick_labels = VGroup(), VGroup()
    for i in keep:
        tick_marks.add(Line([xpos[i], bottom, 0], [xpos[i], bottom - 0.08, 0], color=AXIS,
                            stroke_width=2))
        t = _text(xtext[i], NOTE_SIZE, INK2)
        ax.x_tick_labels.add(_put(t, xpos[i], bottom - 0.2 - t.cap))

    ax.x_title = ax.y_title = None
    if x_label:
        ax.x_title = _text(x_label, LABEL_SIZE, INK2)
        ax.x_title.next_to(ax.x_tick_labels if len(ax.x_tick_labels) else tick_marks, DOWN,
                           buff=0.18).set_x((left + right) / 2)
    if y_label:
        edge = min([t.get_left()[0] for t in ax.y_tick_labels] + [left])
        ax.y_title = _put(_text(y_label, LABEL_SIZE, INK2), edge, top + 0.32, align=-1)
    ax.add_to_back(ax.grid)
    ax.add(tick_marks, ax.x_tick_labels, ax.y_tick_labels,
           *(t for t in (ax.x_title, ax.y_title) if t is not None))
    return ax


def _c2p(ax: Axes, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """ax.c2p for arrays (linear axes): one row per point."""
    (x0, x1), (y0, y1) = ax.x_range[:2], ax.y_range[:2]
    o = ax.c2p(x0, y0)
    return (o + np.outer(xs - x0, (ax.c2p(x1, y0) - o) / (x1 - x0))
            + np.outer(ys - y0, (ax.c2p(x0, y1) - o) / (y1 - y0)))


def line(ax: Axes, xs, ys, color: str, width: float = 3, dashed: bool = False,
         max_points: int = 1500) -> VGroup:
    """A series on `ax`, one sub-path per run of finite points: a NaN is a gap, and a lone point
    between gaps is dropped. Runs are downsampled evenly to about max_points in all."""
    x, y = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    ok = np.concatenate([[False], np.isfinite(x) & np.isfinite(y), [False]])
    edges = np.flatnonzero(ok[1:] != ok[:-1])
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]
    total = sum(b - a for a, b in runs)
    paths = VGroup()
    for a, b in runs:
        n = b - a if total <= max_points else max(2, int((b - a) * max_points / total))
        idx = np.unique(np.linspace(a, b - 1, n).round().astype(int))
        pts = _c2p(ax, x[idx], y[idx])
        path = VMobject(stroke_color=color, stroke_width=width, joint_type=LineJointType.ROUND,
                        cap_style=CapStyleType.ROUND).set_points_as_corners(pts)
        if dashed:
            length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
            path = DashedVMobject(path, num_dashes=max(2, int(length / 0.18)), dashed_ratio=0.55)
        paths.add(path)
    return paths


def _swatch(x: float, y: float, color: str) -> Line:
    return Line([x, y, 0], [x + SWATCH, y, 0], color=color, stroke_width=SWATCH_W,
                cap_style=CapStyleType.ROUND)


def _line_end(mob: Mobject, text: str, who: str) -> np.ndarray:
    """mob's rightmost finite point (a line's end)."""
    pts = mob.get_all_points()
    pts = pts[np.isfinite(pts).all(axis=1)] if len(pts) else pts
    if not len(pts):
        raise ValueError(f"{who}: {text}: the line has no points")
    return pts[np.argmax(pts[:, 0])]


def _label_at(end: np.ndarray, text: str, color: str) -> VGroup:
    """VGroup(dash, text): the dash starts just right of `end`, the text is cap-centered on it."""
    dash = _swatch(end[0] + 0.14, end[1], color)
    t = _text(text, LABEL_SIZE, INK)
    return VGroup(dash, _put(t, dash.get_right()[0] + 0.14, end[1] - t.cap / 2, align=-1))


def end_label(mob: Mobject, text: str, color: str) -> VGroup:
    """A short `color` dash, then INK text, just right of mob's rightmost point (a line's end).

    Leave about 0.6 units plus the text's width free right of the plot (about 1.6 for a short name
    like "Our bid"); size the axes for it. For several lines, use end_labels, which keeps labels
    apart.
    """
    return _label_at(_line_end(mob, text, "end_label"), text, color)


def _spread(ys: list[float], gap: float) -> list[float]:
    """Positions as close to ys (sorted high to low) as possible, at least `gap` apart, same order.

    Neighbors that collide merge into a stack centered on their targets, until no stacks collide.
    """
    stacks = [[i] for i in range(len(ys))]

    def top(s: list[int]) -> float:  # least-squares top for a stack spaced `gap` apart
        return float(np.mean([ys[i] + gap * k for k, i in enumerate(s)]))

    merged = True
    while merged:
        merged = False
        for a in range(len(stacks) - 1):
            if top(stacks[a]) - gap * (len(stacks[a]) - 1) - top(stacks[a + 1]) < gap - 1e-9:
                stacks[a:a + 2] = [stacks[a] + stacks[a + 1]]
                merged = True
                break
    out = list(ys)
    for s in stacks:
        for k, i in enumerate(s):
            out[i] = top(s) - gap * k
    return out


def end_labels(items: list[tuple[Mobject, str, str]], min_gap: float | None = None) -> VGroup:
    """end_label for several (line, text, color) items, returned in input order.

    Labels keep the top-to-bottom order of their lines' ends. Labels that would collide are spread
    vertically, each stack centered on its lines' ends, at least min_gap apart (default: the
    tallest label plus 0.1). When any label moves, every label shifts 0.2 right and gets a thin
    INK2 leader from its line's end as item [2]; [0] and [1] stay the dash and the text. Leave
    about 0.8 units plus the longest text's width free right of the plot.
    """
    ends = [_line_end(m, text, "end_labels") for m, text, _ in items]
    labels = [_label_at(e, text, color) for e, (_, text, color) in zip(ends, items)]
    if not labels:
        return VGroup()
    up = max(lab.get_top()[1] - e[1] for lab, e in zip(labels, ends))
    down = max(e[1] - lab.get_bottom()[1] for lab, e in zip(labels, ends))
    gap = min_gap if min_gap is not None else up + down + 0.1
    order = sorted(range(len(items)), key=lambda i: -ends[i][1])  # stable: ties keep input order
    ys = dict(zip(order, _spread([ends[i][1] for i in order], gap)))
    if all(abs(ys[i] - e[1]) < 1e-6 for i, e in enumerate(ends)):
        return VGroup(*labels)
    for i, (lab, e) in enumerate(zip(labels, ends)):
        lab.shift(np.array([0.2, ys[i] - e[1], 0.0]))
        lab.add(Line([e[0] + 0.06, e[1], 0], [lab[0].get_left()[0] - 0.08, ys[i], 0], color=INK2,
                     stroke_width=2))
    return VGroup(*labels)


def _is_color(s) -> bool:
    return isinstance(s, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", s) is not None


def legend_row(items: list[tuple[str, str]]) -> VGroup:
    """One row of (text, color) items, left to right: a color dash, then INK2 text. Either tuple
    order is accepted. Each item is a VGroup(dash, text)."""
    row, x = VGroup(), 0.0
    for a, b in items:
        text, color = (b, a) if _is_color(a) else (a, b)
        t = _text(text, LABEL_SIZE, INK2)
        row.add(VGroup(_swatch(x, 0.0, color), _put(t, x + SWATCH + 0.14, -t.cap / 2, align=-1)))
        x = t.get_right()[0] + 0.5
    return row


# ---- bars ---------------------------------------------------------------------------------------

class BarChart(VGroup):
    """bars(): .bars, .whiskers, .labels (category names), .value_labels, .zero_line, y_to_point."""

    def y_to_point(self, v: float) -> float:
        """Scene y of value v; follows the chart when it is moved or scaled."""
        return self.zero_line.get_center()[1] + v * self._unit * self.zero_line.width / self._width


def _bar(x: float, h: float, w: float, color: str) -> VMobject:
    """A bar centered on x from y = 0 to y = h: square at the zero line, rounded at the data end."""
    d = 1.0 if h >= 0 else -1.0
    r = min(0.03, abs(h) / 2, w / 2)  # 4 px at 1080p
    k = 0.5523 * r                     # cubic handle length for a quarter circle
    xl, xr = x - w / 2, x + w / 2
    b = VMobject(stroke_width=0, fill_color=color, fill_opacity=1)
    b.start_new_path(np.array([xl, 0.0, 0.0]))
    b.add_line_to(np.array([xl, h - d * r, 0.0]))
    b.add_cubic_bezier_curve_to(np.array([xl, h - d * (r - k), 0.0]), np.array([xl + r - k, h, 0.0]),
                                np.array([xl + r, h, 0.0]))
    b.add_line_to(np.array([xr - r, h, 0.0]))
    b.add_cubic_bezier_curve_to(np.array([xr - r + k, h, 0.0]), np.array([xr, h - d * (r - k), 0.0]),
                                np.array([xr, h - d * r, 0.0]))
    b.add_line_to(np.array([xr, 0.0, 0.0]))
    b.add_line_to(np.array([xl, 0.0, 0.0]))
    return b


def _whisker(x: float, y_lo: float, y_hi: float) -> VGroup:
    """A thin interval with short caps. INK, not INK2: INK2 is the baseline bar's own gray, and a
    background halo to rescue it doubles every cap (checked in the Task 4 gallery)."""
    c = 0.09
    return VGroup(Line([x, y_lo, 0], [x, y_hi, 0]), Line([x - c, y_hi, 0], [x + c, y_hi, 0]),
                  Line([x - c, y_lo, 0], [x + c, y_lo, 0])).set_stroke(INK, 2)


def _wrap(s: str, max_w: float, size: float) -> list[str]:
    """s on one line, or split at its most balanced space when wider than max_w."""
    if label(s, size).width <= max_w or " " not in s:
        return [s]
    words = s.split()
    return list(min(((" ".join(words[:k]), " ".join(words[k:])) for k in range(1, len(words))),
                    key=lambda p: max(label(p[0], size).width, label(p[1], size).width)))


def _fits(strings: list[str], max_w: float, size: float) -> bool:
    return all(label(s, size).width <= max_w for s in strings if s)


def _name(lines: list[str], x: float, size: float) -> VGroup:
    """A category name centered on x, its first baseline at y = 0; .last_base is its last."""
    block = VGroup()
    for i, ln in enumerate(lines):
        t = _text(ln, size)
        block.add(_put(t, x, -i * 1.75 * t.cap))
    block.last_base = _base(block[-1])
    return block


def bars(values: list[float], labels: list[str], colors: list[str], ci: list[float] | None = None,
         fmt: Callable[[float], str] = money, width: float = 8, height: float = 4,
         y_range: tuple[float, float] | None = None) -> VGroup:
    """One bar per value: `width` wide, with `height` spanning y_range (default: the values and
    their whiskers, plus 0). Labels sit outside that span.

    Bars grow from the zero line and negatives hang down. Each has a small rounded data end and air
    on both sides. ci gives 95% half-widths (None: no whisker); .whiskers keeps one entry per bar
    (empty when it has none). Values print in INK just past each bar's end or whisker (fmt
    returning "" hides one). Category names sit in INK on the far side of the zero line.
    """
    n = len(values)
    if len(labels) != n or len(colors) != n:
        raise ValueError(f"bars: {n} values, {len(labels)} labels, {len(colors)} colors")
    if ci is not None and len(ci) == 0:
        ci = None  # [] means no intervals, like None
    if ci is not None and len(ci) != n:
        raise ValueError(f"bars: {len(ci)} ci for {n} values")
    v = np.asarray(values, dtype=float)
    e = np.array([0.0 if c is None else float(c) for c in (ci if ci is not None else [None] * n)])
    lo, hi = y_range if y_range is not None else (min(0.0, (v - e).min()), max(0.0, (v + e).max()))
    unit = height / ((hi - lo) or 1.0)
    slot = width / n
    bw = min(0.55 * slot, 1.2)
    xs = [-width / 2 + slot * (i + 0.5) for i in range(n)]

    ch = BarChart()
    ch._unit, ch._width = unit, width
    ch.zero_line = Line([-width / 2, 0, 0], [width / 2, 0, 0], color=AXIS, stroke_width=2)
    ch.bars = VGroup(*(_bar(x, val * unit, bw, c) for x, val, c in zip(xs, v, colors)))
    ch.whiskers = VGroup(*(_whisker(x, (val - err) * unit, (val + err) * unit) if err > 0 else VGroup()
                           for x, val, err in zip(xs, v, e))) if ci is not None else VGroup()
    # One text size per row: 24, or 20 when a label would not fit its slot.
    texts = [fmt(val) for val in v]
    size = LABEL_SIZE if _fits(texts, slot - 0.12, LABEL_SIZE) else NOTE_SIZE
    ch.value_labels = VGroup()
    for x, val, err, s in zip(xs, v, e, texts):
        if not s:
            ch.value_labels.add(VGroup())
            continue
        up = val >= 0
        far = (val + err if up else val - err) * unit
        ch.value_labels.add(_text(s, size).next_to(np.array([x, far, 0.0]), UP if up else DOWN,
                                                   buff=GAP))

    # Names go on the side of the zero line away from their bar, one shared baseline per side,
    # clear of any whisker that pokes past zero.
    wrapped = [_wrap(s, slot - 0.2, LABEL_SIZE) for s in labels]
    size = LABEL_SIZE
    if not _fits([ln for w in wrapped for ln in w], slot - 0.2, LABEL_SIZE):
        size, wrapped = NOTE_SIZE, [_wrap(s, slot - 0.2, NOTE_SIZE) for s in labels]
    names = [_name(w, x, size) for w, x in zip(wrapped, xs)]
    above = [b for b, val in zip(names, v) if val < 0]
    below = [b for b, val in zip(names, v) if val >= 0]
    if above:
        reach = max([0.0] + [(val + err) * unit for val, err in zip(v, e) if val < 0])
        base = reach + GAP + max(b.last_base - b.get_bottom()[1] for b in above)
        for b in above:
            b.shift(np.array([0.0, base - b.last_base, 0.0]))
    if below:
        reach = max([0.0] + [-(val - err) * unit for val, err in zip(v, e) if val >= 0])
        base = -reach - GAP - max(b.get_top()[1] for b in below)  # first baselines are at 0
        for b in below:
            b.shift(np.array([0.0, base, 0.0]))
    ch.labels = VGroup(*names)
    ch.add(ch.bars, ch.zero_line, ch.whiskers, ch.labels, ch.value_labels)
    return ch


# ---- intervals and strips -----------------------------------------------------------------------

class CILine(VGroup):
    """ci_line(): .passes (the whole interval is right of 0), .line, .interval, .dot."""


def ci_line(mean: float, lo: float, hi: float, x_range: tuple[float, float], label: str,
            color: str = TUNED, width: float = 9, fmt=money) -> VGroup:
    """A number line over x_range, `width` long, with an emphasized 0 tick, a bar from lo to hi and
    a dot at the mean.

    fmt prints the mean above the dot, and lo and hi under the bar's ends (merged into "lo to hi"
    when they would collide). fmt returning "" shows no numbers, but the 0 stays. `label` names
    the line, centered underneath.
    """
    a, b = x_range

    def at(val: float) -> float:
        return (val - a) / (b - a) * width - width / 2

    g = CILine()
    g.passes = lo > 0
    g.line = Line([-width / 2, 0, 0], [width / 2, 0, 0], color=AXIS, stroke_width=2)
    span = max(at(hi) - at(lo), 0.08)
    g.interval = RoundedRectangle(width=span, height=0.08, corner_radius=0.04, stroke_width=0,
                                  fill_color=color, fill_opacity=1)
    g.interval.move_to([(at(lo) + at(hi)) / 2, 0, 0])
    g.dot = Dot([at(mean), 0, 0], radius=0.12, color=color).set_stroke(BG, 4)  # ringed, 3x the bar
    g.add(g.line, g.interval)
    zero_label = None
    if a <= 0 <= b:
        g.add(Line([at(0), -0.22, 0], [at(0), 0.22, 0], color=INK, stroke_width=3))
        zero_label = _text("0", NOTE_SIZE, INK2)
    g.add(g.dot)

    s = fmt(mean)
    if s:
        t = _text(s, LABEL_SIZE, INK)
        g.add(_put(t, at(mean), 0.32 + t.base_dy))
    under = []  # (text, x) pairs that share one baseline below the line
    s_lo, s_hi = fmt(lo), fmt(hi)
    if s_lo and s_hi:
        t_lo, t_hi = _text(s_lo, NOTE_SIZE, INK2), _text(s_hi, NOTE_SIZE, INK2)
        if at(hi) - at(lo) < (t_lo.width + t_hi.width) / 2 + 0.2:
            under.append((_text(f"{s_lo} to {s_hi}", NOTE_SIZE, INK2), (at(lo) + at(hi)) / 2))
        else:
            under += [(t_lo, at(lo)), (t_hi, at(hi))]
    if zero_label is not None and all(abs(x - at(0)) >= (t.width + zero_label.width) / 2 + 0.15
                                      for t, x in under):
        under.append((zero_label, at(0)))
    row = VGroup()
    if under:
        ascent = max(t.get_top()[1] - _base(t) for t, _ in under)
        for t, x in under:
            row.add(_put(t, x, -0.32 - ascent))
        g.add(row)
    if label:
        title = _text(label, LABEL_SIZE, INK2)
        g.add(title.next_to(row if under else g.line, DOWN, buff=0.2 if under else 0.38).set_x(0))
    return g


def dot_strip(values, x_range: tuple[float, float], color: str, width: float = 10,
              seed: int = 473) -> VGroup:
    """One dot per finite value (radius 0.03, opacity 0.6): x_range maps onto `width` around x = 0,
    with a seeded vertical jitter of +-0.3. The VGroup holds only the dots, in input order."""
    a, b = x_range
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    jitter = np.random.default_rng(seed).uniform(-0.3, 0.3, len(v))
    return VGroup(*(Dot([(val - a) / (b - a) * width - width / 2, y, 0], radius=0.03, color=color,
                        fill_opacity=0.6) for val, y in zip(v, jitter)))


# ---- tests --------------------------------------------------------------------------------------

from icons import basketball, checkmark, countdown_ring, vault  # noqa: E402  (icon tests live here)


def test_bars_zero_baseline():
    ch = bars([-48.66, -12.05, -2.22], ["Baseline", "First guesses", "Tuned"], [BASELINE, ORIGINAL, TUNED])
    zero = ch.zero_line.get_center()[1]
    assert all(abs(b.get_top()[1] - zero) < 1e-3 for b in ch.bars)
    assert abs(ch.bars[0].height / ch.bars[2].height - 48.66 / 2.22) / (48.66 / 2.22) < 0.01

def test_bars_whiskers():
    ch = bars([-2.22], ["Tuned"], [TUNED], ci=[0.97])
    w = ch.whiskers[0]
    assert abs(w.get_top()[1] - ch.y_to_point(-2.22 + 0.97)) < 1e-2
    assert abs(w.get_bottom()[1] - ch.y_to_point(-2.22 - 0.97)) < 1e-2

def test_ci_line_passes():
    assert ci_line(46.44, 41.69, 51.20, (-10, 60), "gain").passes
    assert not ci_line(0.0003, -0.0034, 0.0040, (-0.01, 0.01), "log loss").passes

def test_line_nan_gaps():
    ax = axes((0, 10, 1), (0, 100, 10), 8, 4, "t", "¢")
    ln = line(ax, range(10), [1, 2, 3, float("nan"), float("nan"), 6, 7, 8, 9, 10], QUOTES)
    assert len(ln) >= 2 and not np.isnan(np.concatenate([s.points for s in ln])).any()

def test_in_safe_area():
    ax = axes((0, 10, 1), (0, 100, 10), 11, 5, "t", "¢")
    for m in [ax, bars([1, -1], ["a", "b"], [TUNED, BASELINE]), ci_line(1, 0.5, 1.5, (-1, 2), "x"),
              basketball(), vault(), countdown_ring(), checkmark()]:
        assert in_safe_area(m.move_to(ORIGIN)), type(m).__name__

def test_text_style():
    """Text wears INK / INK2 only (the swatch or mark beside it carries identity), never below 20."""
    ax = axes((0, 48, 12), (-20, 60, 20), 8, 4, "game time (min)", "P&L ($)", fmt=money)
    ln = line(ax, [0, 12, 24, 36, 48], [0, 10, -5, 30, 45], TUNED)
    for m in [ax, bars([-48.66, 3.1], ["Baseline", "Tuned"], [BASELINE, TUNED], ci=[4.6, 0.97]),
              ci_line(46.44, 41.69, 51.20, (-10, 60), "gain vs baseline"),
              legend_row([("Market", INK), ("Tuned", TUNED)]), end_label(ln, "Tuned", TUNED)]:
        texts = [t for t in m.get_family() if isinstance(t, Text)]
        assert texts, type(m).__name__
        for t in texts:
            assert t.get_fill_color().to_hex().lower() in (INK, INK2), t.text
            assert t.font_size >= NOTE_SIZE - 1e-6, t.text

def test_dot_strip():
    vals = [-50, 0, 25, 50, 120, float("nan")]
    a, b = dot_strip(vals, (-100, 150), TUNED), dot_strip(vals, (-100, 150), TUNED)
    assert len(a) == 5 and np.allclose(a.get_all_points(), b.get_all_points())  # NaN dropped; seeded
    assert all(abs(d.width - 0.06) < 1e-6 and abs(d.get_fill_opacity() - 0.6) < 1e-6 for d in a)
    xs = [d.get_x() for d in a]
    assert abs((xs[4] - xs[0]) - 10 * 170 / 250) < 1e-6

def _overlap(a, b, pad=0.05):
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)

def test_dense_ticks_thinned():
    ax = axes((0, 48, 1), (0, 100, 1), 8, 4, "game time (min)", "¢")
    for row in (ax.x_tick_labels, ax.y_tick_labels):
        assert 3 <= len(row) <= 13, len(row)
        assert not any(_overlap(p, q) for i, p in enumerate(row) for q in row[i + 1:])

def test_legend_and_end_label():
    ax = axes((0, 10, 1), (0, 100, 10), 8, 4, "t", "¢")
    ln = line(ax, range(11), [50 + 3 * i for i in range(11)], QUOTES)
    lab = end_label(ln, "Our quotes", QUOTES)
    end = ax.c2p(10, 80)
    assert lab[0].get_left()[0] > end[0] and abs(lab[0].get_center()[1] - end[1]) < 1e-6
    assert lab[1].get_left()[0] > lab[0].get_right()[0]
    row = legend_row([("Market", INK), (TUNED, "Tuned")])  # either tuple order
    assert [sw.get_stroke_color().to_hex().lower() for sw, _ in row] == [INK, TUNED]
    assert row[0].get_right()[0] < row[1].get_left()[0]


def test_end_labels_spread():
    ax = axes((0, 10, 1), (0, 100, 10), 8, 4, "t", "¢")  # 0.04 units per cent
    a = line(ax, range(11), [50 + i for i in range(11)], INK)       # ends at 60
    b = line(ax, range(11), [47.5 + i for i in range(11)], QUOTES)  # ends 0.1 units lower
    labs = end_labels([(a, "Kalshi", INK), (b, "Our bid", QUOTES)])
    assert not _overlap(labs[0][:2], labs[1][:2])  # dash + text (a leader may follow)
    assert labs[0][1].get_y() > labs[1][1].get_y()  # order kept
    c = line(ax, range(11), [10 + i for i in range(11)], QUOTES)  # far apart: left alone
    far = end_labels([(a, "Kalshi", INK), (c, "Our bid", QUOTES)])
    assert len(far[0]) == 2 and abs(far[0][0].get_y() - ax.c2p(10, 60)[1]) < 1e-6

def _raises(build, message):
    try:
        build()
    except ValueError as err:
        assert message in str(err), err
        return
    raise AssertionError(f"no ValueError ({message})")

def test_bad_inputs():
    assert len(bars([1, -1], ["a", "b"], [TUNED, BASELINE], ci=[]).whiskers) == 0  # [] = no CIs
    _raises(lambda: bars([1, -1], ["a", "b"], [TUNED, BASELINE], ci=[0.5]), "bars: 1 ci for 2 values")
    ax = axes((0, 10, 1), (0, 100, 10), 8, 4, "t", "¢")
    empty = line(ax, range(3), [float("nan")] * 3, QUOTES)
    _raises(lambda: end_label(empty, "Our bid", QUOTES), "end_label: Our bid: the line has no points")
    _raises(lambda: end_labels([(empty, "Our bid", QUOTES)]),
            "end_labels: Our bid: the line has no points")


TESTS = [test_bars_zero_baseline, test_bars_whiskers, test_ci_line_passes, test_line_nan_gaps,
         test_in_safe_area, test_text_style, test_dot_strip, test_dense_ticks_thinned,
         test_legend_and_end_label, test_end_labels_spread, test_bad_inputs]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (charts): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
