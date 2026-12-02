"""Charts for the tuning and held-out results (notebooks/backtest_results.ipynb, the report).

Static PNGs. Color follows the setting in every chart: the tuned rule blue, the original
(explainer default) rule orange, the baseline gray, as the reference everything is
compared with. Every color also has a direct label or legend entry (orange is below 3:1
contrast on white).

    uv run python src/results_plots.py     # tests, then every figure into FIGURE_DIR
"""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

import backtest as bt
import batch_compare as bc
import heldout as ho
import tune
from quoting import Params

FIGURE_DIR = bc.ROOT / "figures" / "results"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"
COLORS = {"locked": "#257de0", "default": "#f47230", "baseline": "#8c8c8c"}  # palette slots 1, 2
NAMES = {"locked": "Tuned rule", "default": "Original rule", "baseline": "Baseline"}
ORDER = ["baseline", "default", "locked"]
NBSP = " "  # keeps "-2.22 ± 0.97" on one line in tables
DELAY = bt.DELAYS[-1]
SEGMENT_NAMES = {"q1": "Q1", "q2": "Q2", "q3": "Q3", "q4": "Q4", "ot": "Overtime"}
RC = {"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": "#b3b3b3",
      "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
      "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
      "axes.axisbelow": True, "legend.frameon": False, "text.parse_math": False, "savefig.dpi": 200, "figure.dpi": 110}


def money(x: float) -> str:
    """-2.2 -> '-$2.22' (with a real minus sign)."""
    return f"{'−' if x < 0 else ''}${abs(x):,.2f}"


def _header(fig: Figure, title: str, subtitle: str, room: float = 0.0) -> None:
    """Bold title and a gray subtitle at the top left; the axes start below them
    (plus `room` inches, e.g. for a legend)."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.16 / h, title, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.012, 1 - 0.44 / h, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT2,
             linespacing=1.4)
    lines = subtitle.count("\n") + 1
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.5 + 0.2 * lines + room) / h))


def _zero(ax, axis: str = "y") -> None:
    (ax.axhline if axis == "y" else ax.axvline)(0, color=TEXT2, linewidth=1, zorder=1)


# ---------------------------------------------------------------- data

def load() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(held-out results, tuning results, the locked setting's name) from the saved runs."""
    return (pd.read_parquet(ho.RESULTS_PATH), pd.read_parquet(tune.RESULTS_PATH),
            tune.name(tune.load_locked()))


def training_rows(tuning: pd.DataFrame, locked: str) -> pd.DataFrame:
    """tune.summarize for the three compared settings (strict), indexed locked/default/baseline."""
    names = {locked: "locked", tune.name(tune.DEFAULT): "default", tune.name(bt.BASELINE): "baseline"}
    table = tune.summarize(tuning)
    table = table[(table["rule"] == "strict") & table["setting"].isin(names)]
    return table.assign(setting=table["setting"].map(names)).set_index("setting")


def headline_table(results: pd.DataFrame) -> pd.DataFrame:
    """The H3 table for the notebook: the three settings, 12.9 s delay, both fill rules."""
    summary = ho.summarize(results).xs(DELAY, level="delay")
    rows = summary.reindex([(s, r) for s in ORDER[::-1] for r in ("strict", "touch")])
    rows.index = [f"{NAMES[s]}, {'conservative' if r == 'strict' else 'optimistic'} fills"
                  for s, r in rows.index]
    return rows[["games", "pnl", "pnl_ci95", "vs_baseline", "vs_baseline_ci95", "vs_default",
                 "vs_default_ci95", "fills", "markout_cents"]].round(2)


def readable(table: pd.DataFrame) -> pd.DataFrame:
    """A summary table for people: each value merged with its 95% interval ("-2.22 ± 0.97"),
    plain column names, fills and markout rounded. Columns it doesn't know are dropped."""
    pairs = {"pnl": "profit / game ($)", "vs_baseline": "vs baseline ($)",
             "vs_default": "vs original rule ($)"}
    out = pd.DataFrame(index=table.index)
    if "games" in table:
        out["games"] = table["games"].astype(int)
    for column, label in pairs.items():
        if column in table:
            ci = table.get(f"{column}_ci95", pd.Series(np.nan, index=table.index))
            out[label] = ["—" if v == 0 and c == 0 else  # a setting compared with itself
                          f"{v:+.2f}{NBSP}±{NBSP}{c:.2f}" if np.isfinite(c) else f"{v:+.2f}"
                          for v, c in zip(table[column], ci)]
    if "fills" in table:
        out["fills / game"] = table["fills"].round(1)
    if "markout_cents" in table:
        out["markout (¢)"] = table["markout_cents"].round(2)
    return out


# ---------------------------------------------------------------- charts

def headline_chart(results: pd.DataFrame) -> Figure:
    """Fig 1: held-out profit per game for the three settings (bars: conservative fills with
    95% intervals; diamonds: optimistic fills)."""
    summary = ho.summarize(results).xs(DELAY, level="delay")
    games = int(summary["games"].max())
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for y, s in enumerate(ORDER):
            strict, touch = summary.loc[(s, "strict")], summary.loc[(s, "touch")]
            ax.barh(y, strict["pnl"], height=0.56, color=COLORS[s], zorder=2)
            ax.errorbar(strict["pnl"], y, xerr=strict["pnl_ci95"], color=TEXT, lw=1.2, capsize=3,
                        zorder=3)
            ax.plot(touch["pnl"], y, "D", ms=7, mfc="white", mec=COLORS[s], mew=2, zorder=4)
            left = strict["pnl"] - strict["pnl_ci95"]
            ax.text(left - 1.2, y, money(strict["pnl"]), ha="right", va="center",
                    fontsize=10.5, fontweight="bold")
        _zero(ax, "x")
        ax.set_yticks(range(3), [NAMES[s] for s in ORDER], fontsize=10.5)
        ax.set_xlim(summary["pnl"].min() * 1.35, 6)
        ax.set_xlabel("profit per game after fees ($)")
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[Line2D([], [], color=TEXT2, lw=6, label="conservative fills (± 95% CI)"),
                           Line2D([], [], marker="D", ls="", ms=7, mfc="white", mec=TEXT2, mew=2,
                                  label="optimistic fills")], loc="upper left", fontsize=9)
        _header(fig, "Held-out test: the tuned rule loses $2 a game; the baseline loses $49",
                f"{games} held-out games (Feb–Jun 2026), our free feed (12.9 s late). "
                "Bars below zero are losses.")
    return fig


def gain_chart(results: pd.DataFrame, tuning: pd.DataFrame, locked: str) -> Figure:
    """Fig 2: the paired gains (same games) on training vs held-out games."""
    held = ho.summarize(results).xs((DELAY, "strict"), level=("delay", "rule"))
    train = training_rows(tuning, locked)
    rows = [("Tuned rule vs baseline", "locked", "vs_baseline"),
            ("Original rule vs baseline", "default", "vs_baseline"),
            ("Tuned rule vs original rule", "locked", "vs_default")]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 3.6))
        for y, (label, s, column) in enumerate(rows):
            for offset, table, filled in ((-0.14, train, False), (0.14, held, True)):
                value, ci = table.loc[s, column], table.loc[s, f"{column}_ci95"]
                ax.errorbar(value, y + offset, xerr=ci, fmt="o", ms=8, lw=1.6, capsize=0,
                            color=COLORS[s], mfc=COLORS[s] if filled else "white", mew=2, zorder=3)
                ax.text(value + ci + 1, y + offset, money(value).replace("$", "+$", 1)
                        if value >= 0 else money(value), va="center", fontsize=9.5,
                        fontweight="bold" if filled else "normal")
        _zero(ax, "x")
        ax.set_yticks(range(3), [r[0] for r in rows], fontsize=10.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(held["vs_baseline"].max(), train["vs_baseline"].max()) * 1.22)
        ax.set_xlabel("extra profit per game, same games compared ($, ± 95% CI)")
        ax.grid(axis="y", visible=False)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=TEXT2, mew=2,
                                  label=f"training games ({int(train['games'].max())})"),
                           Line2D([], [], marker="o", ls="", ms=8, color=TEXT2,
                                  label=f"held-out games ({int(held['games'].max())})")],
                  loc="lower right", fontsize=9)
        _header(fig, "The gains held up on games the rule had never seen",
                "Conservative fills, 12.9 s feed delay. The gain from tuning didn't shrink "
                "at all; the gain over the baseline shrank by $8.")
    return fig


def delay_chart(results: pd.DataFrame) -> Figure:
    """Fig 3: profit per game vs feed delay, tuned and original rule (the baseline is flat)."""
    summary = ho.summarize(results).xs("strict", level="rule")
    base = summary.loc[("baseline", DELAY), "pnl"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for s in ("default", "locked"):
            rows = summary.loc[s].sort_index()
            ax.errorbar(rows.index, rows["pnl"], yerr=rows["pnl_ci95"], color=COLORS[s], lw=2,
                        marker="o", ms=8, capsize=0, zorder=3)
            for d, value in rows["pnl"].items():
                ax.annotate(money(value), (d, value), textcoords="offset points",
                            xytext=(0, 11 if s == "locked" else -19), ha="center", fontsize=9.5,
                            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            ax.text(DELAY + 1.9, rows["pnl"].iloc[-1], NAMES[s], color=TEXT, fontsize=10.5,
                    fontweight="bold", va="center")
        _zero(ax)
        ax.set_xticks(list(bt.DELAYS), ["0 s\ninstant feed", "3 s\npaid feed",
                                        "12.9 s\nour free feed"])
        ax.set_xlim(-1, DELAY + 5.5)
        ax.set_ylim(summary.loc["default", "pnl"].min() * 1.25, 3)
        ax.set_ylabel("profit per game after fees ($)")
        ax.set_xlabel("how late our score feed is")
        _header(fig, "A faster feed is worth about $2 a game to the tuned rule",
                f"Held-out games, conservative fills, ± 95% CI. The baseline ignores the feed: "
                f"{money(base)} at every delay (off this scale).")
    return fig


def quarter_chart(results: pd.DataFrame) -> Figure:
    """Fig 4: profit per game by quarter. Left: all three settings. Right: the tuned rule alone,
    zoomed in."""
    table = ho.by_segment(results).xs((DELAY, "strict"), level=("delay", "rule"))
    segments = list(SEGMENT_NAMES)
    ot_games = int(table.loc[("locked", "ot"), "games"])
    labels = [SEGMENT_NAMES[s] if s != "ot" else f"Overtime\n({ot_games} games)" for s in segments]
    x = np.arange(len(segments))
    with plt.rc_context(RC):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[3, 2])
        width = 0.26
        for k, s in enumerate(ORDER):
            rows = table.loc[s].reindex(segments)
            left.bar(x + (k - 1) * (width + 0.02), rows["pnl"], width, color=COLORS[s],
                     label=NAMES[s], zorder=2)
            left.errorbar(x + (k - 1) * (width + 0.02), rows["pnl"], yerr=rows["pnl_ci95"],
                          fmt="none", color=TEXT, lw=1, zorder=3)
        _zero(left)
        left.set_xticks(x, labels)
        left.set_ylabel("profit per game after fees ($)")
        left.set_title("All three settings", loc="left", fontsize=10.5, color=TEXT2)
        left.legend(loc="lower left", fontsize=9)
        left.grid(axis="x", visible=False)

        rows = table.loc["locked"].reindex(segments)
        right.bar(x, rows["pnl"], 0.56, color=COLORS["locked"], zorder=2)
        right.errorbar(x, rows["pnl"], yerr=rows["pnl_ci95"], fmt="none", color=TEXT, lw=1,
                       capsize=3, zorder=3)
        for xi, value, ci in zip(x, rows["pnl"], rows["pnl_ci95"]):
            right.text(xi, min(value - ci, 0) - 0.35, money(value), ha="center", va="top",
                       fontsize=9.5, fontweight="bold")
        _zero(right)
        right.set_xticks(x, labels)
        right.set_ylim((rows["pnl"] - rows["pnl_ci95"]).min() - 1.6, 2)
        right.set_title("Tuned rule only (zoomed in)", loc="left", fontsize=10.5, color=TEXT2)
        right.grid(axis="x", visible=False)
        _header(fig, "Losses pile up late in games, and that's where the tuned rule helps most",
                "Held-out games, conservative fills, 12.9 s feed delay, ± 95% CI. "
                "Overtime is per overtime game.")
    return fig


def game_type_chart(results: pd.DataFrame) -> Figure:
    """Fig 5: profit per game in close vs lopsided games."""
    table = ho.by_game_type(results).xs((DELAY, "strict"), level=("delay", "rule"))
    kinds = ["close", "lopsided"]
    games = {k: int(table.loc[("locked", k), "games"]) for k in kinds}
    labels = [f"Close games ({games['close']})\nwithin 5 points in the last 5 min",
              f"Lopsided games ({games['lopsided']})\neverything else"]
    x = np.arange(2)
    width = 0.26
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 4.4))
        for k, s in enumerate(ORDER):
            rows = table.loc[s].reindex(kinds)
            pos = x + (k - 1) * (width + 0.02)
            ax.bar(pos, rows["pnl"], width, color=COLORS[s], label=NAMES[s], zorder=2)
            ax.errorbar(pos, rows["pnl"], yerr=rows["pnl_ci95"], fmt="none", color=TEXT, lw=1,
                        zorder=3)
            for p, value, ci in zip(pos, rows["pnl"], rows["pnl_ci95"]):
                ax.text(p, min(value - ci, 0) - 2, money(value), ha="center", va="top",
                        fontsize=9.5, fontweight="bold")
        _zero(ax)
        ax.set_xticks(x, labels)
        ax.set_ylim((table["pnl"] - table["pnl_ci95"]).min() - 12, 4)
        ax.set_ylabel("profit per game after fees ($)")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(axis="x", visible=False)
        _header(fig, "Close games sink the baseline; the tuned rule breaks even in them",
                "Held-out games, conservative fills, 12.9 s feed delay, ± 95% CI. "
                "The tuned rule's remaining losses come from lopsided games.")
    return fig


def knob_chart(tuning: pd.DataFrame, locked: Params) -> Figure:
    """Fig 6: each knob's effect on training games: mean profit over every combination of
    the other knobs, the locked value highlighted. Same y scale, so the panels compare."""
    summary = tune.summarize(tuning)
    margins = tune.marginals(summary)
    titles = {"b": "B: spread width", "w": "w: weight on our model", "jump": "J: guard trips at (¢)",
              "cooldown": "T: guard pause (s)", "stale_jump": "model marked stale after"}
    chosen = {"b": locked.b, "w": locked.w, "jump": locked.jump, "cooldown": locked.cooldown,
              "stale_jump": "= jump" if locked.stale_jump is None else locked.stale_jump}
    knobs = list(titles)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(knobs), figsize=(12, 3.9), sharey=True,
                                 width_ratios=[2.2, 1.2, 1, 1, 0.9])
        for ax, k in zip(axes, knobs):
            means = margins[k]["mean"]
            labels = [("guard size" if v == "= jump" else "any 1¢") if k == "stale_jump"
                      else f"{v:g}" for v in means.index]
            x = np.arange(len(means))
            ax.plot(x, means.to_numpy(), color=TEXT2, lw=1.5, marker="o", ms=6, zorder=2)
            pick = list(means.index).index(chosen[k])
            ax.plot(pick, means.iloc[pick], "o", ms=11, color=COLORS["locked"], zorder=3)
            ax.annotate(f"tuned\n{money(means.iloc[pick])}", (pick, means.iloc[pick]),
                        textcoords="offset points", xytext=(0, -30), ha="center", fontsize=8.5,
                        color=TEXT, fontweight="bold")
            ax.set_xticks(x, labels, fontsize=9)
            ax.set_xlim(-0.6, len(x) - 0.4)
            ax.set_title(titles[k], loc="left", fontsize=10, color=TEXT)
            ax.grid(axis="x", visible=False)
            _zero(ax)
        axes[0].set_ylabel("mean profit per game ($)")
        _header(fig, "Spread width matters far more than any other setting",
                f"Training games ({int(summary['games'].max())}), conservative fills, 12.9 s delay. "
                "Each point averages every combination of the other settings; "
                "blue = the locked value.")
    return fig


def floor_chart(tuning: pd.DataFrame, locked: str) -> Figure:
    """Fig 7: all 568 tuned settings, fills per game vs profit, and the 15-fill floor."""
    summary = tune.summarize(tuning)
    strict = summary[summary["rule"] == "strict"].set_index("setting")
    best_any = strict.index[0]
    points = {locked: ("locked", "Tuned rule (locked)"),
              tune.name(tune.DEFAULT): ("default", "Original rule"),
              tune.name(bt.BASELINE): ("baseline", "Baseline"),
              best_any: (None, "Best with no floor")}
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        rest = strict.drop(index=list(points))
        below = rest["fills"] < tune.MIN_FILLS
        ax.scatter(rest.loc[~below, "fills"], rest.loc[~below, "pnl"], s=14, color="#9a9a9a",
                   alpha=0.6, lw=0, zorder=2, label="other settings")
        ax.scatter(rest.loc[below, "fills"], rest.loc[below, "pnl"], s=14, color="#c8c8c8",
                   alpha=0.6, lw=0, zorder=2, label="other settings, below the floor")
        ax.axvline(tune.MIN_FILLS, color=TEXT2, lw=1.2, ls="--", zorder=1)
        ax.text(tune.MIN_FILLS * 1.04, strict["pnl"].min() * 0.97,
                f"floor: {tune.MIN_FILLS} fills per game", color=TEXT2, fontsize=9, va="bottom")
        offsets = {"locked": (12, 16), "default": (-16, -44), "baseline": (-12, 10), None: (-10, 14)}
        for name, (s, label) in points.items():
            row = strict.loc[name]
            ax.scatter(row["fills"], row["pnl"], s=90, color=COLORS.get(s, TEXT), zorder=4,
                       edgecolor="white", lw=1.5)
            dx, dy = offsets[s]
            ax.annotate(f"{label}\n{money(row['pnl'])}, {row['fills']:.0f} fills",
                        (row["fills"], row["pnl"]), textcoords="offset points", xytext=(dx, dy),
                        ha="right" if dx < 0 else "left", fontsize=9, fontweight="bold")
        _zero(ax)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("fills per game (log scale)")
        ax.set_ylabel("profit per game after fees ($)")
        ax.legend(loc="lower left", fontsize=9, markerscale=1.5)
        _header(fig, "Under conservative fills, trading less always loses less",
                f"All {len(strict)} settings tried on training games. The pick is the most "
                f"profitable setting that still averages at least {tune.MIN_FILLS} fills a game.")
    return fig


TREND_COLORS = {"against the trend": "#1757ac", "with the trend": "#84b9f3",  # tuned-rule blues
                "no trend": "#c8c8c8"}


def trend_chart(fills: pd.DataFrame) -> Figure:
    """Fig 8 (exploratory, fill_anatomy.py): the tuned rule's profit per game split by whether
    each fill went against or with the price's previous 2-minute move, close vs lopsided games,
    training and held-out side by side."""
    import fill_anatomy as fa

    kinds = ["close", "lopsided"]
    trends = list(TREND_COLORS)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
        for ax, name in zip(axes, ["training", "held-out"]):
            part = fills[fills["games"] == name]
            table = fa.per_game(part.assign(trend=fa.trend_label(part)), ["trend"])["profit_dollars"]
            games = part.groupby("close")["game_id"].nunique()
            x = np.arange(len(kinds))
            width = 0.26
            for k, trend in enumerate(trends):
                values = [table.get((kind, trend), 0.0) for kind in kinds]
                pos = x + (k - 1) * (width + 0.02)
                ax.bar(pos, values, width, color=TREND_COLORS[trend], label=f"fills {trend}"
                       if trend != "no trend" else "fills with no trend", zorder=2)
                for p, v in zip(pos, values):
                    ax.text(p, v + (0.12 if v >= 0 else -0.12), money(v), ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=9, fontweight="bold")
            _zero(ax)
            ax.set_xticks(x, [f"Close games ({games[True]})", f"Lopsided games ({games[False]})"])
            ax.set_title(f"{name.capitalize()} games", loc="left", fontsize=10.5, color=TEXT2)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("tuned rule's profit per game ($)")
        axes[0].set_ylim(min(axes[0].get_ylim()[0], -3) - 0.4, 2)
        axes[1].legend(loc="lower left", fontsize=9)
        _header(fig, "Trading against a trend pays in close games and loses in blowouts",
                "Exploratory, tuned rule, conservative fills, 12.9 s delay. Trend = the market's "
                "move over the 2 minutes before each fill (known at the time).")
    return fig


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_all(results: pd.DataFrame, tuning: pd.DataFrame, locked: str,
             folder: Path = FIGURE_DIR, fills: pd.DataFrame | None = None) -> list[Path]:
    """Every figure, numbered in report order (8: only with fill_anatomy's fills)."""
    summary = tune.summarize(tuning)
    params = tune.from_row(summary[(summary["setting"] == locked) & (summary["rule"] == "strict")].iloc[0])
    figures = [("1_heldout_headline", headline_chart(results)),
               ("2_gains_train_vs_heldout", gain_chart(results, tuning, locked)),
               ("3_feed_delay", delay_chart(results)),
               ("4_by_quarter", quarter_chart(results)),
               ("5_close_vs_lopsided", game_type_chart(results)),
               ("6_tuning_knobs", knob_chart(tuning, params)),
               ("7_fill_floor", floor_chart(tuning, locked))]
    if fills is not None:
        figures.append(("8_trend_exploratory", trend_chart(fills)))
    return [save(fig, folder / f"{name}.png") for name, fig in figures]


# ---------------------------------------------------------------- unit tests

def _fake_heldout(n: int = 6) -> pd.DataFrame:
    """Made-up held-out results with every column the charts read: n games, half close,
    one with overtime."""
    rng = np.random.default_rng(0)
    level = {"locked": -2.0, "default": -12.0, "baseline": -48.0}
    rows = []
    for g in range(n):
        for s, base in level.items():
            for d in bt.DELAYS:
                for rule in bt.RULES:
                    pnl = base * (1 + d / 50 if s != "baseline" else 1) + rng.normal()
                    quarters = {f"q{q}": pnl / 4 for q in range(1, 5)} | {"ot": np.nan}
                    if g == 0:
                        quarters = {k: pnl / 5 for k in quarters}
                    rows.append({"setting": s, "delay": d, "rule": rule, "game_id": f"g{g}",
                                 "pnl_dollars": pnl, "fills": 20, "contracts": 100.0,
                                 "markout_cents": -1.0, "drawdown_dollars": 5.0,
                                 "close": g % 2 == 0,
                                 **{f"pnl_{k}": v for k, v in quarters.items()},
                                 **{f"{c}_{k}": (np.nan if np.isnan(v) else c_val)
                                    for k, v in quarters.items()
                                    for c, c_val in (("fills", 4), ("contracts", 20.0),
                                                     ("markout_cents", -1.0))}})
    return pd.DataFrame(rows)


def test_charts() -> None:
    results = _fake_heldout()
    locked = Params(b=1.0)
    pnls = {tune.name(p): list(v) for p, v in [(tune.DEFAULT, [-10] * 4), (bt.BASELINE, [-50] * 4),
                                               (locked, [-1, -2, -1, -2]),
                                               (Params(b=1.5), [0, 0, 1, 1])]}
    tuning = pd.concat([tune._results(pnls), tune._results(pnls, rule="touch")])
    tuning.loc[tuning["setting"] == tune.name(Params(b=1.5)), "fills"] = 3
    table = headline_table(results)
    assert len(table) == 6 and table.index[0] == "Tuned rule, conservative fills"
    shown = readable(table)
    assert list(shown.columns) == ["games", "profit / game ($)", "vs baseline ($)",
                                   "vs original rule ($)", "fills / game", "markout (¢)"]
    assert shown.iloc[0]["vs original rule ($)"].count("±") == 1
    assert shown.loc["Baseline, conservative fills", "vs baseline ($)"] == "—"
    assert readable(pd.DataFrame({"pnl": [-2.219], "pnl_ci95": [0.97]}))["profit / game ($)"].item() == f"-2.22{NBSP}±{NBSP}0.97"
    assert training_rows(tuning, tune.name(locked)).loc["locked", "vs_baseline"] == 48.5
    figures = [headline_chart(results), gain_chart(results, tuning, tune.name(locked)),
               delay_chart(results), quarter_chart(results), game_type_chart(results),
               knob_chart(tuning, locked), floor_chart(tuning, tune.name(locked))]
    assert all(isinstance(f, Figure) for f in figures)
    for f in figures:
        plt.close(f)
    assert money(-2.219) == "−$2.22" and money(46.4) == "$46.40"
    # the trend chart, from made-up fills: one per trend in a close and a lopsided game
    fills = pd.DataFrame({"games": ["training", "training", "held-out", "held-out"],
                          "game_id": ["a", "b", "c", "d"], "close": [True, False, True, False],
                          "side": [1.0, -1.0, 1.0, 1.0], "spread_dollars": 1.0,
                          "inventory_dollars": [1.0, -3.0, 0.5, -2.0], "fee_dollars": 0.1,
                          "contracts": 10.0, "against_trend": [True, True, False, True],
                          "with_trend": [False, False, True, False]})
    plt.close(trend_chart(fills))


TESTS = [test_charts]


def run_unit_tests() -> None:
    for test in TESTS:
        test()
    print(f"unit tests (results_plots): all {len(TESTS)} pass")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_unit_tests()
    import fill_anatomy as fa
    fills = pd.read_parquet(fa.FILLS_PATH) if fa.FILLS_PATH.exists() else None
    paths = save_all(*load(), fills=fills)
    print(f"saved {len(paths)} figures to {paths[0].parent}")
