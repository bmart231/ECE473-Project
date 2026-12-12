"""The extra charts in final/RESULTS.ipynb, beyond the page's four (make_report.py).

Read only, like the page: every number comes from make_report.collect(), which reads the saved
results. Each chart checks its headline against the numbers before drawing, so a title can't say
more than the data does. Same colors as the page; faded marks are the training games.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

import make_report as mr
from make_report import BASE, BENCH, DELAY, INK, INK2, OFF, OURS, RULE_NAMES, RULES, STD

SHADE = "#f3f3f3"   # background band: the playoffs, or a conclusion that changed


def show(fig: plt.Figure) -> None:
    """Draw a chart in the notebook once, then free it."""
    display(fig)
    plt.close(fig)


def show_tables(tables: dict, *names: str) -> None:
    """Show tables from RESULTS.md, kept by make_report.results_page(..., keep=tables): the
    same numbers, with the first column as row labels (its header in the top-left corner, so
    the table keeps one header row) and the page's bold marks removed."""
    for name in names:
        frame = tables[name].replace(r"\*\*", "", regex=True)
        first = frame.columns[0]
        display(frame.set_index(first).rename_axis(index=None, columns=first or None))


def bullets(items: list[str]) -> Markdown:
    """A bulleted list that wraps like the notebook's text ($ escaped, so it can't turn into
    math)."""
    return Markdown("\n".join(f"- {item}".replace("$", r"\$") for item in items))


def faded(color: str, amount: float = 0.5) -> str:
    """color mixed with white: the training-games version of a mark."""
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
    mixed = np.round(rgb + (255 - rgb) * amount).astype(int)
    return "#" + "".join(f"{v:02x}" for v in mixed)


def _legend(fig, entries: list[tuple], ncol: int | None = None, gap: float = 0.15) -> None:
    """A legend centered under the panels, gap inches below their lowest label. entries are
    (handle, label) pairs; a tuple of handles is drawn side by side."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2 / fig.bbox.width
    y = (min(b.y0 for b in boxes) - gap * fig.dpi) / fig.bbox.height
    handles, labels = zip(*entries)
    fig.legend(handles, labels, loc="upper center", ncol=ncol or len(entries),
               bbox_to_anchor=(x, y), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)})


def _marker(color: str, marker: str = "o", hollow: bool = False) -> Line2D:
    return Line2D([], [], ls="", marker=marker, ms=7, mfc="white" if hollow else color,
                  mec=color if hollow else "white", mew=1.6 if hollow else 1.5)


# ---------------------------------------------------------------- the playoffs

def playoffs(t: dict, tr: dict) -> plt.Figure:
    """Playoff games' share of the games and of the real makers' volume, and the real makers'
    cents per contract after fees in regular-season and playoff games, on both sets."""
    sets = [("Training", tr["playoffs"], faded(BENCH)), ("Test", t["playoffs"], BENCH)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.6})

    mr._frame(left, "x")
    rows = [(f"{name}: {what}", po["playoff"][key], color) for name, po, color in sets
            for what, key in (("games", "games"), ("volume", "volume"))]
    for i, (_, value, color) in enumerate(rows):
        left.plot([0, value], [i, i], color=color, lw=2, solid_capstyle="butt", zorder=2)
        left.plot(value, i, "D", ms=6.5, mfc=color, mec="white", mew=1.5, zorder=3)
        left.annotate(f"{value:.0%}", (value, i), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK)
    left.set_yticks(range(len(rows)), [r[0] for r in rows])
    left.invert_yaxis()
    left.tick_params(axis="y", labelcolor=INK)
    left.set_xlim(0, max(r[1] for r in rows) * 1.3)
    left.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    left.set_title("Playoff games' share of the games\nand of the real makers' volume",
                   fontsize=9.5)

    mr._frame(right, "x")
    right.axvline(0, color=BASE, lw=1, zorder=1)
    for i, part in enumerate(("regular", "playoff")):
        for dy, (_, po, color) in zip((-0.17, 0.17), sets):
            v, lo, hi = po[part]["after_fees"]
            mr._dot(right, v, i + dy, lo, hi, color, marker="D", size=6.5)
    right.set_yticks([0, 1], ["Regular season", "Playoffs"])
    right.invert_yaxis()
    right.tick_params(axis="y", labelcolor=INK)
    right.set_xlabel("cents per contract")
    right.set_title("Real makers' profit per contract\n(after fees, held to the buzzer)",
                    fontsize=9.5)
    _legend(fig, [(_marker(faded(BENCH), "D"), "training games"),
                  (_marker(BENCH, "D"), "test games")])
    po = t["playoffs"]["playoff"]
    mr._headline(fig, f"Playoff games are {po['games']:.0%} of the test games but "
                      f"{po['volume']:.0%} of the real makers' volume")
    return fig


# ---------------------------------------------------------------- the test season

def season_totals(d: dict, rule: str) -> pd.DataFrame:
    """Running total ($) by game date over a split's games, 12.9 s feed: ours, our rule with
    the forecast off and the picked standard maker."""
    dates = d["widths_raw"].drop_duplicates("game_id").set_index("game_id")["date"]
    games = pd.DataFrame({"ours": mr.key_series(d, "our model", DELAY, rule),
                          "off": mr.key_series(d, "no forecast", DELAY, rule),
                          "std": mr.std_series(d, rule)})
    assert games.notna().all().all() and games.index.isin(dates.index).all()
    return games.groupby(dates.reindex(games.index).to_numpy()).sum().cumsum()


def _end_labels(ax, ends: dict, x, gap: float) -> None:
    """Label each line at its right end, nudged apart so no two labels overlap."""
    placed = []
    for label, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = max(y, placed[-1] + gap) if placed else y
        placed.append(y)
        ax.annotate(label, (x, y), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK, annotation_clip=False)


def season(t: dict) -> plt.Figure:
    """Running total over the test season for ours, our rule with the forecast off and the
    standard maker, playoffs shaded."""
    totals = {r: season_totals(t, r) for r in RULES}
    for r, s in totals.items():   # the headline
        assert s["std"].iloc[-1] < min(s["ours"].iloc[-1], s["off"].iloc[-1]), r
    games = t["widths_raw"].drop_duplicates("game_id")
    playoff_start = games.loc[games["game_id"].astype(str).str.startswith("004"), "date"].min()
    series = [("ours", "Ours", OURS), ("off", "Forecast off", OFF),
              ("std", f"{t['chosen']:g}¢ maker", STD)]
    lo = min(s.min().min() for s in totals.values())
    hi = max(s.max().max() for s in totals.values())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    fig.subplots_adjust(wspace=0.35)
    for ax, rule in zip(axes, RULES):
        s = totals[rule]
        mr._frame(ax, "y")
        ax.axhline(0, color=BASE, lw=1, zorder=1)
        ax.axvspan(playoff_start, s.index.max(), color=SHADE, lw=0, zorder=0)
        ax.text(playoff_start, 0.97, " playoffs", transform=ax.get_xaxis_transform(), va="top",
                ha="left", fontsize=7.5, color=INK2)
        for key, _, color in series:
            ax.plot(s.index, s[key], color=color, lw=1.8, zorder=2)
        _end_labels(ax, {label: s[key].iloc[-1] for key, label, _ in series}, s.index.max(),
                    gap=0.07 * (hi - lo))
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.set_title(f"{RULE_NAMES[rule].capitalize()} fills", fontsize=9.5)
    axes[0].set_ylabel("running total ($)")
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace("-", "−"))
    _legend(fig, [(Line2D([], [], color=OURS, lw=1.8), "ours"),
                  (Line2D([], [], color=OFF, lw=1.8), "our rule, forecast off (w = 0)"),
                  (Line2D([], [], color=STD, lw=1.8), f"standard maker ({t['chosen']:g}¢)")])
    mr._headline(fig, "Across the test season, the standard maker's losses pile up fastest")
    return fig


# ---------------------------------------------------------------- the delay's cost

def delay_cost(t: dict) -> plt.Figure:
    """What the 12.9 s feed costs (instant feed minus 12.9 s, paired, $ per game) for each
    forecast, in order of how much the bot trusts it."""
    c = t["cmp"]
    rows = [("Forecast off (w = 0)", "late_off", OFF, "s"),
            ("Our model (w = 0.4)", "late_ours", OURS, "o"),
            ("Answer key (w = 0.4)", "late_key", BENCH, "o"),
            ("Answer key, fully trusted (w = 1)", "late_trusted", BENCH, "o")]
    for r in RULES:   # the headline
        assert c[("late_off", r)][0] < min(c[("late_ours", r)][0], c[("late_key", r)][0]), r
        assert max(c[("late_ours", r)][0], c[("late_key", r)][0]) < c[("late_trusted", r)][0], r
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    mr._frame(ax, "x")
    ax.axvline(0, color=BASE, lw=1, zorder=1)
    right = 0.0
    for i, (_, key, color, marker) in enumerate(rows):
        for dy, rule in ((-0.17, "strict"), (0.17, "touch")):
            v, h = c[(key, rule)]
            mr._dot(ax, v, i + dy, v - h, v + h, color, hollow=rule == "touch", marker=marker,
                    size=6.5 if marker == "s" else 7)
            ax.annotate(f"${v:.2f}", (v + h, i + dy), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK)
            right = max(right, v + h)
    ax.set_xlim(right=right * 1.15)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlabel(f"$ per game the {DELAY:g} s delay costs (instant feed − {DELAY:g} s feed, "
                  "paired)")
    _legend(fig, [(_marker(INK2), "strict fills"), (_marker(INK2, hollow=True), "optimistic fills")])
    mr._headline(fig, f"The more the bot trusts its forecast, the more the {DELAY:g} s delay costs")
    return fig


# ---------------------------------------------------------------- training vs test

def train_vs_test(t: dict, tr: dict) -> plt.Figure:
    """Every paired comparison on the page on both sets (faded = training, solid = test) with
    95% intervals; shaded rows reached a different conclusion on the two."""
    flips = set(mr.changed(t, tr))
    assert all(mr.involves_ours(k) for k, _ in flips)   # the headline
    keys = list(mr.COMPARISONS)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 0.33 * len(keys) + 1.2), sharey=True)
    for ax, rule in zip(axes, RULES):
        mr._frame(ax, "x")
        ax.axvline(0, color=BASE, lw=1, zorder=1)
        for i, k in enumerate(keys):
            color = OURS if mr.involves_ours(k) else OFF
            if (k, rule) in flips:
                ax.axhspan(i - 0.46, i + 0.46, color=SHADE, lw=0, zorder=0)
            for dy, d, tint in ((-0.17, tr, faded(color)), (0.17, t, color)):
                v, h = d["cmp"][(k, rule)]
                mr._dot(ax, v, i + dy, v - h, v + h, tint, size=6)
        ax.set_title(f"{RULE_NAMES[rule].capitalize()} fills", fontsize=9.5)
        ax.set_xlabel("$ per game (each panel has its own scale)")
    axes[0].set_yticks(range(len(keys)), [mr.COMPARISONS[k][0] for k in keys])
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", labelcolor=INK, labelsize=8)
    # filled column by column: row 1 = what the colors and shading mean, row 2 = faded vs solid
    _legend(fig, [(_marker(OURS), "involves our model"),
                  ((_marker(faded(OURS)), _marker(faded(OFF))), "faded: training games"),
                  (_marker(OFF), "doesn't involve our model"),
                  ((_marker(OURS), _marker(OFF)), "solid: test games"),
                  (Patch(color=SHADE), "shaded: conclusion changed")], ncol=3)
    mr._headline(fig, "Only comparisons that involve our model changed between training and test")
    return fig
