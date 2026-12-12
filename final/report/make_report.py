"""Charts and RESULTS.md for the final report, from the saved results in final/results.

Reads only: nothing here runs a backtest or touches a game. Our own test numbers come from the
held-out run (heldout_results.parquet) through the analysis modules' own readers. This folder
sits outside the frozen code (final/*.py), so editing it never changes a run's fingerprint.

Run:  uv run --group video python final/report/make_report.py                  # final/RESULTS.md
      uv run --group video python final/report/make_report.py --out <folder>   # preview elsewhere
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

if "ipykernel" not in sys.modules:   # a script draws off screen; a notebook keeps its inline charts
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

FINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL))

import answer_key as ak    # noqa: E402
import common as cm        # noqa: E402
import fixed_spread as fs  # noqa: E402
import real_makers as rm   # noqa: E402

# Colors, validated all-pairs with the dataviz palette script: ours = the deck's orange; outside
# benchmarks (real makers, answer key) = blue; the standard market maker = light gray; our rule
# with the forecast off = dark gray, drawn with squares. The grays are context, not categories.
OURS, BENCH, STD, OFF = "#F2562B", "#1D5FA8", "#8A8A8A", "#3D3D3D"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DELAY = 12.9
RULES = cm.bt.RULES                                   # ("strict", "touch")
RULE_NAMES = {"strict": "strict", "touch": "optimistic"}
TITLES = {  # takeaways; check_claims tests each against the test numbers
    "fig1": "Our two fill rules bracket the real makers' markout; the standard maker does worst",
    "fig2": "Real makers lose in the 3 s after a basket; over the whole game they break even",
    "fig3": "No fixed width saves the standard maker; our rule beats it even with the forecast off",
    "fig4": "A forecast pays only with a fast feed: at 12.9 s neither one reliably beats our rule "
            "with the forecast off",
}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": BASE, "axes.linewidth": 0.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
    "legend.frameon": False, "legend.fontsize": 8.5, "svg.fonttype": "none",
})


# ---------------------------------------------------------------- data (read only)

def makers_summary(split: str) -> pd.DataFrame:
    return rm.summarize(cm.load(rm.NAME, split), rm.ours(split)).set_index("who")


def standard_maker(split: str, games: list) -> tuple[float, dict]:
    """The picked width per rule: cents per contract after fees and 60 s markout, pooled over
    the same games as the makers' table, with 95% bootstrap intervals."""
    results = cm.load(fs.NAME, split)
    chosen = fs.pick_of(split)
    out = {}
    for rule in RULES:
        part = results[(results["half_spread"] == chosen) & (results["rule"] == rule)]
        part = part.set_index("game_id")
        missing = set(games) - set(part.index)
        assert not missing, f"standard maker lacks {len(missing)} of the makers' games"
        part = part.loc[games]
        contracts = part["contracts"].to_numpy(float)
        gross = 100 * (part["pnl_dollars"] + part["fees_dollars"]).to_numpy(float)
        out[rule] = {
            "before_fees": gross.sum() / contracts.sum(),
            "contracts_per_game": contracts.mean(),
            "per_contract": cm.ratio_ci(100 * part["pnl_dollars"].to_numpy(float), contracts),
            "markout": cm.ratio_ci(part["markout_cents"].fillna(0).to_numpy(float) * contracts,
                                   contracts)}
    return chosen, out


def record(name: str, split: str) -> dict:
    return json.loads((cm.RESULTS / f"{split}_{name}.json").read_text())


def key_series(d: dict, forecast: str, delay: float, rule: str,
               horizon: float = ak.HORIZON) -> pd.Series:
    """$ per game, indexed by game, for one forecast run (ours included, from the saved test)."""
    k = d["keys"]
    s = k[(k["forecast"] == forecast) & (k["delay"] == delay) & (k["rule"] == rule)]
    if forecast.startswith("answer key"):
        s = s[s["horizon"] == horizon]
    return s.set_index("game_id")["pnl_dollars"]


def std_series(d: dict, rule: str) -> pd.Series:
    r = d["widths_raw"]
    return r[(r["half_spread"] == d["chosen"]) & (r["rule"] == rule)].set_index("game_id")["pnl_dollars"]


def paired(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    """Mean of a - b over the games both have, ± 95%."""
    games = a.index.intersection(b.index)
    assert len(games) == len(a) == len(b), (len(games), len(a), len(b))
    return cm.mean_ci((a[games] - b[games]).to_numpy())


def _run(forecast: str, delay: float, horizon: float = ak.HORIZON):
    return lambda d, r: key_series(d, forecast, delay, r, horizon)


def _std(d: dict, r: str) -> pd.Series:
    return std_series(d, r)


# every paired comparison the page uses: key -> (label, first, minus second)
COMPARISONS = {
    "ours_std": ("Ours − standard maker", _run("our model", DELAY), _std),
    "off_std": ("Forecast off − standard maker", _run("no forecast", DELAY), _std),
    "late_ours": ("Late feed (0 s − 12.9 s): our model", _run("our model", 0.0),
                  _run("our model", DELAY)),
    "late_key": ("Late feed: answer key", _run("answer key", 0.0), _run("answer key", DELAY)),
    "late_trusted": ("Late feed: answer key, fully trusted (w = 1)",
                     _run("answer key, trusted", 0.0), _run("answer key, trusted", DELAY)),
    "late_off": ("Late feed: forecast off (w = 0)", _run("no forecast", 0.0),
                 _run("no forecast", DELAY)),
    "fast3_ours": ("3 s feed − 12.9 s feed: our model", _run("our model", 3.0),
                   _run("our model", DELAY)),
    **{f"ours_off_{x:g}": (f"Our model − forecast off, {x:g} s", _run("our model", x),
                           _run("no forecast", x)) for x in (0.0, 3.0, DELAY)},
    **{f"key_off_{x:g}": (f"Answer key − forecast off, {x:g} s", _run("answer key", x),
                          _run("no forecast", x)) for x in (0.0, 3.0, DELAY)},
    "trusted_off_12.9": ("Answer key, fully trusted − forecast off, 12.9 s",
                         _run("answer key, trusted", DELAY), _run("no forecast", DELAY)),
    **{f"key_ours_{x:g}": (f"Answer key − our model, {x:g} s", _run("answer key", x),
                           _run("our model", x)) for x in (0.0, 3.0, DELAY)},
    "trusted_ours_0": ("Answer key, fully trusted − our model, 0 s",
                       _run("answer key, trusted", 0.0), _run("our model", 0.0)),
}


def involves_ours(key: str) -> bool:
    label = COMPARISONS[key][0].lower()
    return "our model" in label or label.startswith("ours")


def playoff_split(split: str) -> dict:
    """The real makers' quoted trades split into regular season and playoffs (NBA game ids
    starting 004): share of games and volume, cents per contract after fees, markout."""
    rows = cm.load(rm.NAME, split)
    q = rows[rows["scope"] == "quoted"].copy()
    q["playoff"] = q["game_id"].astype(str).str.zfill(10).str.startswith("004")
    out = {}
    for playoff, part in q.groupby("playoff"):
        net = (part["pnl_cents"] - part["fee_cents"]).to_numpy(float)
        out["playoff" if playoff else "regular"] = {
            "games": part["game_id"].nunique() / q["game_id"].nunique(),
            "volume": part["contracts"].sum() / q["contracts"].sum(),
            "after_fees": cm.ratio_ci(net, part["contracts"].to_numpy(float)),
            "markout": part["markout_x"].sum() / part["contracts"].sum()}
    return out


def reproduction_gap() -> float:
    """Largest $ gap between our model rerun in the training answer-key run and the saved
    tuning sweep (locked settings, 12.9 s, strict), over the training games."""
    saved = pd.read_parquet(cm.TUNE_PATH)
    saved = saved[(saved["setting"] == cm.tune.name(cm.locked())) & (saved["rule"] == "strict")]
    mine = cm.load(ak.NAME, "train")
    mine = mine[(mine["forecast"] == "our model") & (mine["delay"] == DELAY)
                & (mine["rule"] == "strict")]
    both = mine.merge(saved, on="game_id", suffixes=("", "_saved"))
    assert len(both) == len(saved) == len(mine)
    return float((both["pnl_dollars"] - both["pnl_dollars_saved"]).abs().max())


def collect(split: str) -> dict:
    """Every number the page and the charts use, for one split, read from the saved results."""
    makers = makers_summary(split)
    mine = rm.ours(split)
    games = sorted(set(cm.load(rm.NAME, split)["game_id"]) & set(mine["game_id"]))
    chosen, std = standard_maker(split, games)
    widths_raw = cm.load(fs.NAME, split)
    keys = ak.with_ours(cm.load(ak.NAME, split), split)
    d = {"split": split, "makers": makers, "mine": mine, "games": games, "chosen": chosen,
         "std": std, "widths_raw": widths_raw, "widths": fs.summarize(widths_raw),
         "versus": fs.versus_ours(widths_raw, mine, chosen).set_index("rule"),
         "keys": keys, "key_summary": ak.summarize(keys), "playoffs": playoff_split(split),
         "records": {n: record(n, split) for n in (rm.NAME, fs.NAME, ak.NAME)}}
    d["cmp"] = {(k, r): paired(a(d, r), b(d, r)) for k, (_, a, b) in COMPARISONS.items()
                for r in RULES}
    for r in RULES:   # two routes to ours − standard maker must agree
        assert np.isclose(d["cmp"][("ours_std", r)][0], d["versus"].loc[r, "diff"]), r
    d["horizons"] = {(h, r): {"late": paired(_run("answer key", 0.0, h)(d, r),
                                             _run("answer key", DELAY, h)(d, r)),
                              "vs_off": paired(_run("answer key", DELAY, h)(d, r),
                                               _run("no forecast", DELAY)(d, r))}
                     for h in ak.HORIZONS for r in RULES}
    return d


# ---------------------------------------------------------------- chart helpers

def _frame(ax, value_axis: str = "x") -> None:
    for side in ("top", "right", "left" if value_axis == "x" else "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=value_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _dot(ax, x, y, low, high, color, hollow=False, horizontal=True, size=7.5,
         marker="o") -> None:
    if horizontal:
        ax.plot([low, high], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    else:
        ax.plot([x, x], [low, high], color=color, lw=1.6, solid_capstyle="round", zorder=2)
    ax.plot(x, y, marker, ms=size, zorder=3, mfc="white" if hollow else color,
            mec=color if hollow else "white", mew=1.6 if hollow else 1.5)


def _headline(fig, text: str) -> None:
    """The chart's takeaway above every panel title, left-aligned with the leftmost label: as
    few lines as fit across the panels, of even length so no word is left alone on a line."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    y1 = max(b.y1 for b in boxes)
    title = fig.text(x0 / fig.bbox.width, y1 / fig.bbox.height + 0.03, text, ha="left",
                     va="bottom", fontsize=11, fontweight="bold", color=INK, linespacing=1.25)
    for lines in range(1, 6):
        width = -(-len(text) // lines)
        while len(textwrap.wrap(text, width)) > lines:
            width += 1
        title.set_text(textwrap.fill(text, width))
        if title.get_window_extent(renderer).width <= x1 - x0:
            return


def _save(fig, folder: Path, name: str) -> list[Path]:
    paths = [folder / f"{name}.png", folder / f"{name}.svg"]
    fig.savefig(paths[0], dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def _cents(v: float) -> str:
    return f"{v:+.2f}¢".replace("-", "−")


# ---------------------------------------------------------------- figures

def fig_vs_makers(table: pd.DataFrame, chosen: float, std: dict) -> plt.Figure:
    """Cents per contract (held to the final buzzer, after fees) and 60 s markout: the real
    makers, ours and the standard market maker, with 95% intervals."""
    rows = [  # label, color, hollow, marker, key
        ("Real Kalshi makers", BENCH, False, "D", "real makers: quoted"),
        ("Ours, strict fills", OURS, False, "o", f"ours: locked, {DELAY:g} s, strict"),
        ("Ours, optimistic fills", OURS, True, "o", f"ours: locked, {DELAY:g} s, touch"),
        (f"Standard maker ({chosen:g}¢), strict", STD, False, "o", "strict"),
        (f"Standard maker ({chosen:g}¢), optimistic", STD, True, "o", "touch"),
    ]

    def values(key: str, measure: str) -> tuple[float, float, float]:
        if key in std:
            return std[key]["per_contract" if measure == "settle" else "markout"]
        r = table.loc[key]
        return ((r["per_contract"], r["low"], r["high"]) if measure == "settle"
                else (r["markout"], r["markout_low"], r["markout_high"]))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    titles = ["Profit per contract, held to the final buzzer\n(after fees)",
              "Price move 60 s after each trade\n(markout, before fees)"]
    for ax, measure, title in zip(axes, ["settle", "markout"], titles):
        _frame(ax, "x")
        ax.axvline(0, color=BASE, lw=1, zorder=1)
        for i, (_, color, hollow, marker, key) in enumerate(rows):
            v, lo, hi = values(key, measure)
            _dot(ax, v, i, lo, hi, color, hollow, size=7 if marker == "D" else 7.5, marker=marker)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("cents per contract (each panel has its own scale)" if measure == "settle"
                      else "cents per contract")
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows])
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", labelcolor=INK)
    handles = [Line2D([], [], ls="", marker="D", ms=6.5, mfc=BENCH, mec="white",
                      label="real trades"),
               Line2D([], [], ls="", marker="o", ms=7, mfc=INK2, mec="white",
                      label="simulated, strict fills"),
               Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=INK2, mew=1.6,
                      label="simulated, optimistic fills")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.6, -0.06))
    fig.text(0.0, -0.17, "Lines: 95% intervals (games resampled).", color=INK2, fontsize=7.5)
    _headline(fig, TITLES["fig1"])
    return fig


def fig_after_baskets(table: pd.DataFrame) -> plt.Figure:
    """The real makers' 60 s markout by time since the last basket, with each bin's share of
    their volume."""
    labels = list(rm.SINCE_LABELS[:4])          # 'no score yet' (under 1% of volume): table only
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    _frame(ax, "y")
    ax.axhline(0, color=BASE, lw=1, zorder=1)
    ax.axvspan(-0.5, 1.5, color="#f3f3f3", zorder=0, lw=0)
    ax.text(0.5, 0.97, f"our feed hasn't shown\nthe basket yet (0–{DELAY:g} s)", ha="center",
            va="top", transform=ax.get_xaxis_transform(), color=INK2, fontsize=7.5)
    lows, highs = [], []
    for i, label in enumerate(labels):
        r = table.loc[f"real makers: quoted, {label}"]
        lows.append(r["markout_low"])
        highs.append(r["markout_high"])
        _dot(ax, i, r["markout"], r["markout_low"], r["markout_high"], BENCH, horizontal=False,
             size=8)
        ax.annotate(f"{_cents(r['markout'])}\n{r['share']:.0%} of volume", (i, r["markout"]),
                    xytext=(10, 0), textcoords="offset points", va="center", fontsize=7.5,
                    color=INK)
    span = max(highs) - min(lows)
    ax.set_ylim(min(lows) - 0.08 * span, max(highs) + 0.3 * span)
    ax.set_xticks(range(len(labels)), [f"{s.replace('-', '–')} after" for s in labels])
    ax.tick_params(axis="x", labelcolor=INK)
    ax.set_xlim(-0.5, len(labels) - 0.05)
    ax.set_ylabel("markout, cents per contract")
    ax.set_xlabel("time since the last basket", labelpad=6)
    _headline(fig, TITLES["fig2"])
    return fig


def fig_standard_maker(d: dict) -> plt.Figure:
    """Profit per game against contracts per game: every fixed width, ours, and our rule with
    the forecast off."""
    table, summary, chosen = d["widths"], d["key_summary"], d["chosen"]
    # direct labels, placed clear of the curve and of each other: offset (points), ha, va
    width_spots = {1.0: ((6, 6), "left", "bottom"), 2.0: ((6, 6), "left", "bottom"),
                   4.0: ((6, 6), "left", "bottom"), chosen: ((-4, -11), "right", "baseline"),
                   10.0: ((-7, 0), "right", "center")}
    spots = {("strict", "our model"): ((7, 0), "left", "center"),
             ("strict", "no forecast"): ((0, 7), "center", "bottom"),
             ("touch", "our model"): ((7, 0), "left", "center"),
             ("touch", "no forecast"): ((-4, 7), "right", "bottom")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, rule, name in zip(axes, RULES, ("Strict fills", "Optimistic fills")):
        _frame(ax, "y")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.axhline(0, color=BASE, lw=1, zorder=1)
        t = table[table["rule"] == rule].sort_values("half_spread")
        ax.plot(t["contracts"], t["pnl"], color=STD, lw=1.6, zorder=2)
        for _, r in t.iterrows():
            picked = r["half_spread"] == chosen
            ax.plot(r["contracts"], r["pnl"], "o", ms=8 if picked else 5.5, mfc=STD,
                    mec="white", mew=1.5, zorder=3)
            if r["half_spread"] in width_spots:
                offset, ha, va = width_spots[r["half_spread"]]
                ax.annotate(f"{r['half_spread']:g}¢" + (" (picked)" if picked else ""),
                            (r["contracts"], r["pnl"]), xytext=offset, textcoords="offset points",
                            ha=ha, va=va, fontsize=7.5, color=INK2)
        for forecast, color, marker, text in (("our model", OURS, "o", "Ours"),
                                              ("no forecast", OFF, "s", "forecast off")):
            s = summary[(summary["forecast"] == forecast) & (summary["delay"] == DELAY)
                        & (summary["rule"] == rule)].iloc[0]
            ax.plot(s["contracts"], s["pnl"], marker, ms=8.5 if marker == "o" else 7.5,
                    mfc=color, mec="white", mew=1.5, zorder=5)
            offset, ha, va = spots[(rule, forecast)]
            ax.annotate(text, (s["contracts"], s["pnl"]), xytext=offset, ha=ha, va=va,
                        textcoords="offset points", fontsize=8.5, color=INK, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlim(t["contracts"].min() / 2.2, t["contracts"].max() * 1.8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("contracts traded per game (log scale)")
        ax.set_title(name, fontsize=9.5)
    axes[0].set_ylim(top=6)
    axes[0].set_ylabel("profit per game ($)")
    handles = [Line2D([], [], color=STD, lw=1.6, marker="o", ms=5.5, mec="white",
                      label="standard maker, one point per half-spread (1–10¢)"),
               Line2D([], [], ls="", marker="o", ms=8, mfc=OURS, mec="white", label="ours"),
               Line2D([], [], ls="", marker="s", ms=7, mfc=OFF, mec="white",
                      label="our rule, forecast off (w = 0)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.text(0.5, -0.16, "Intervals for every point are in the table below the chart.",
             color=INK2, fontsize=7.5, ha="center")
    _headline(fig, TITLES["fig3"])
    return fig


def fig_delay(summary: pd.DataFrame) -> plt.Figure:
    """Profit per game against the feed delay: our rule with the forecast off, our model and the
    answer key."""
    series = [("Our rule, forecast off (w = 0)", "no forecast", OFF, "s"),
              ("Answer key (Kalshi's later price)", "answer key", BENCH, "o"),
              ("Our model", "our model", OURS, "o")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, rule, name in zip(axes, RULES, ("Strict fills", "Optimistic fills")):
        _frame(ax, "y")
        ax.axhline(0, color=BASE, lw=1, zorder=1)
        for k, (_, forecast, color, marker) in enumerate(series):
            dodge = (k - 1) * 0.35
            s = summary[(summary["forecast"] == forecast) & (summary["rule"] == rule)]
            if forecast == "answer key":
                s = s[s["horizon"] == ak.HORIZON]
            s = s.sort_values("delay")
            ax.plot(s["delay"] + dodge, s["pnl"], color=color, lw=1.8, zorder=2)
            for _, r in s.iterrows():
                ax.plot([r["delay"] + dodge] * 2,
                        [r["pnl"] - r["pnl_ci95"], r["pnl"] + r["pnl_ci95"]],
                        color=color, lw=1.2, alpha=0.6, zorder=2)
                ax.plot(r["delay"] + dodge, r["pnl"], marker, ms=7 if marker == "o" else 6.5,
                        mfc=color, mec="white", mew=1.5, zorder=3)
        ax.set_xticks([0, 3, DELAY], ["0 s\n(instant)", "3 s", f"{DELAY:g} s\n(our free feed)"])
        ax.set_xlim(-1.0, DELAY + 1.0)
        ax.set_xlabel("delay of the game feed", labelpad=4)
        ax.set_title(name, fontsize=9.5)
    axes[0].set_ylabel("profit per game ($)")
    handles = [Line2D([], [], color=c, lw=1.8, marker=m, ms=7, mec="white", label=lab)
               for lab, _, c, m in reversed(series)]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.19, "Bars: 95% intervals for each line on its own; the paired differences "
             "in the table are tighter. Points at each delay are nudged apart.",
             color=INK2, fontsize=7.5, ha="center")
    _headline(fig, TITLES["fig4"])
    return fig


def figures(d: dict) -> dict:
    """The page's four charts by file name (final/RESULTS.ipynb shows them inline)."""
    return {"fig1_vs_real_makers": fig_vs_makers(d["makers"], d["chosen"], d["std"]),
            "fig2_makers_after_baskets": fig_after_baskets(d["makers"]),
            "fig3_standard_maker": fig_standard_maker(d),
            "fig4_feed_delay": fig_delay(d["key_summary"])}


def charts(d: dict, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    return [path for name, fig in figures(d).items() for path in _save(fig, folder, name)]


# ---------------------------------------------------------------- claims

def _sig_pos(v: tuple[float, float]) -> bool:
    return v[0] - v[1] > 0


def _sig_neg(v: tuple[float, float]) -> bool:
    return v[0] + v[1] < 0


def verdict(v: tuple[float, float]) -> str:
    """'+' ahead (95% interval above zero), '−' behind (below zero), '0' can't tell."""
    return "+" if _sig_pos(v) else ("−" if _sig_neg(v) else "0")


def changed(t: dict, tr: dict) -> list[tuple[str, str]]:
    """(comparison, rule) pairs whose verdict differs between training and test."""
    return [(k, r) for k in COMPARISONS for r in RULES
            if verdict(tr["cmp"][(k, r)]) != verdict(t["cmp"][(k, r)])]


def check_claims(t: dict, tr: dict) -> list[str]:
    """Every claim the page and the chart titles make, tested on the numbers; raises if one
    fails, so the words can't drift from the results."""
    m = t["makers"]
    real = m.loc["real makers: quoted"]
    ours = {r: m.loc[f"ours: locked, {DELAY:g} s, {r}"] for r in RULES}
    std, w, c, ctr, po = t["std"], t["widths"], t["cmp"], tr["cmp"], t["playoffs"]
    delays = [f"{x:g}" for x in cm.bt.DELAYS]
    claims = {
        "markout: ours minus the real makers is below zero with strict fills and above zero with "
        "optimistic fills (paired intervals)":
            ours["strict"]["mvs_high"] < 0 < ours["touch"]["mvs_low"],
        "held to the end, ours minus the real makers can't be ranked (paired intervals include "
        "zero)": all(ours[r]["vs_low"] < 0 < ours[r]["vs_high"] for r in RULES),
        "the standard maker does worst under each fill rule, after fees and in markout (point "
        "estimates)": all(
            std[r]["per_contract"][0] < min(ours[r]["per_contract"], real["per_contract"])
            and std[r]["markout"][0] < min(ours[r]["markout"], real["markout"]) for r in RULES),
        "real makers lose in the 3 s after a basket (interval below zero)":
            m.loc["real makers: quoted, 0-3 s", "markout_high"] < 0,
        "over the whole game the real makers break even (markout interval includes zero)":
            real["markout_low"] < 0 < real["markout_high"],
        "the real makers' markout differs by under 0.05¢ between playoff and regular-season "
        "games (point estimates)": abs(po["playoff"]["markout"] - po["regular"]["markout"]) < 0.05,
        "in regular-season games the real makers' after-fee result differs by under 0.1¢ between "
        "training and test (point estimates)":
            abs(po["regular"]["after_fees"][0] - tr["playoffs"]["regular"]["after_fees"][0]) < 0.1,
        "every width loses money (whole interval below zero)":
            bool(((w["pnl"] + w["pnl_ci95"]) < 0).all()),
        "wider widths lose less only by trading less (profit rises as contracts fall)": all(
            (g.sort_values("contracts")["pnl"].diff().dropna() < 0).all()
            for _, g in w.groupby("rule")),
        "ours beats the picked standard maker under both fill rules":
            all(_sig_pos(c[("ours_std", r)]) for r in RULES),
        "our rule with the forecast off beats it too, under both fill rules":
            all(_sig_pos(c[("off_std", r)]) for r in RULES),
        "at 12.9 s ours and the forecast-off rule can't be told apart (paired intervals include "
        "zero)": all(verdict(c[("ours_off_12.9", r)]) == "0" for r in RULES),
        "the late feed costs both forecasts at w = 0.4 (both fill rules)": all(
            _sig_pos(c[(k, r)]) for k in ("late_ours", "late_key") for r in RULES),
        "the late feed costs more the more the bot trusts its forecast, w = 0 < 0.4 < 1 (point "
        "estimates)": all(
            c[("late_off", r)][0] < min(c[("late_ours", r)][0], c[("late_key", r)][0])
            and max(c[("late_ours", r)][0], c[("late_key", r)][0]) < c[("late_trusted", r)][0]
            for r in RULES),
        "with an instant feed both forecasts beat our rule with the forecast off": all(
            _sig_pos(c[(f"{k}_off_0", r)]) for k in ("ours", "key") for r in RULES),
        "at 12.9 s no forecast (ours, the key, the fully trusted key) reliably beats it": all(
            not _sig_pos(c[(k, r)]) for k in ("ours_off_12.9", "key_off_12.9", "trusted_off_12.9")
            for r in RULES),
        "cutting the delay to 3 s recovers under half of what it costs our model (point "
        "estimates)": all(c[("fast3_ours", r)][0] < c[("late_ours", r)][0] / 2 for r in RULES),
        "test games: with an instant feed the fully trusted key beats our model (both rules)":
            all(_sig_pos(c[("trusted_ours_0", r)]) for r in RULES),
        "test games: the answer key is ahead of our model with strict fills and behind with "
        "optimistic fills, at every delay (point estimates)": all(
            c[(f"key_ours_{x}", "strict")][0] > 0 > c[(f"key_ours_{x}", "touch")][0]
            for x in delays),
        "training games: our model beat the forecast-off rule and the answer key at every delay, "
        "both fill rules": all(_sig_pos(ctr[(f"ours_off_{x}", r)]) and _sig_neg(ctr[(f"key_ours_{x}", r)])
                               for x in delays for r in RULES),
        "every comparison that doesn't involve our model reached the same conclusion on training "
        "and test": all(involves_ours(k) for k, _ in changed(t, tr)),
        "the 10 s and 30 s answer keys agree: the delay costs, no edge at 12.9 s": all(
            _sig_pos(t["horizons"][(h, r)]["late"]) and not _sig_pos(t["horizons"][(h, r)]["vs_off"])
            for h in ak.HORIZONS for r in RULES),
    }
    failed = [claim for claim, ok in claims.items() if not ok]
    if failed:
        raise SystemExit("claims that don't hold on the numbers:\n  " + "\n  ".join(failed))
    return list(claims)


# ---------------------------------------------------------------- the page

def money(v: float) -> str:
    return "$0.00" if abs(v) < 0.005 else f"{'−' if v < 0 else '+'}${abs(v):.2f}"


def pm(v: tuple[float, float] | float, half: float | None = None) -> str:
    if half is None:
        v, half = v
    return f"{money(v)} ± {half:.2f}"


def amt(v: tuple[float, float]) -> str:
    """A positive difference as a plain amount, for 'ahead by …' and 'costs …'."""
    assert v[0] > 0, v
    return f"${v[0]:.2f} ± {v[1]:.2f}"


def dollars(v: float) -> str:
    assert v > 0, v
    return f"${v:.2f}"


def cents(v: float) -> str:
    return "0.00¢" if abs(v) < 0.005 else f"{'−' if v < 0 else '+'}{abs(v):.2f}¢"


def size(v: float, sign: int) -> str:
    """A cents amount without its sign, for 'lose …' (sign −1) and 'gain …' (sign +1)."""
    assert np.sign(v) == sign, (v, sign)
    return f"{abs(v):.2f}¢"


def span(lo: float, hi: float) -> str:
    return f"{cents(lo)} to {cents(hi)}"


def loss(v: float) -> str:
    """A loss as a plain amount: 'loses $4.89', never 'loses −$4.89'."""
    assert v < 0, v
    return f"${abs(v):.2f}"


def zero_fill_share(d: dict, rule: str) -> tuple[float, float]:
    """Share of games with no fill at all: the picked standard maker, and ours."""
    r = d["widths_raw"]
    theirs = r[(r["half_spread"] == d["chosen"]) & (r["rule"] == rule)]
    mine = d["mine"]
    mine = mine[(mine["setting"] == "locked") & (mine["delay"] == DELAY) & (mine["rule"] == rule)]
    return float((theirs["fills"] == 0).mean()), float((mine["contracts"] == 0).mean())


def _summary_row(d: dict, forecast: str, rule: str, delay: float = DELAY) -> pd.Series:
    s = d["key_summary"]
    s = s[(s["forecast"] == forecast) & (s["delay"] == delay) & (s["rule"] == rule)]
    if forecast.startswith("answer key"):
        s = s[s["horizon"] == ak.HORIZON]
    assert len(s) == 1, (forecast, rule, delay)
    return s.iloc[0]


def fingerprints_match() -> bool:
    """All six runs (training and test) recorded one fingerprint, equal to the code now."""
    prints = [record(n, s)["code_sha256"] for n in (rm.NAME, fs.NAME, ak.NAME)
              for s in ("train", "test")]
    return all(p == prints[0] for p in prints) and prints[0] == cm.code_hashes()


def results_page(t: dict, tr: dict, claims: list[str], keep: dict | None = None) -> str:
    """The page. If keep is given, every table on the page is also put in it by name, as a
    DataFrame (final/RESULTS.ipynb shows them under its charts)."""
    kept = {} if keep is None else keep

    def table(name: str, rows: list[list], header: list[str]) -> str:
        kept[name] = pd.DataFrame(rows, columns=header)
        return cm.markdown(kept[name])

    m, chosen, std, vs, c, ctr = t["makers"], t["chosen"], t["std"], t["versus"], t["cmp"], tr["cmp"]
    real = m.loc["real makers: quoted"]
    real_tr = tr["makers"].loc["real makers: quoted"]
    ours = {r: m.loc[f"ours: locked, {DELAY:g} s, {r}"] for r in RULES}
    o_s, o_t = ours["strict"], ours["touch"]
    p = cm.locked()
    rec = t["records"]
    n_games = rec[rm.NAME]["games"]
    n_all = n_games + rec[rm.NAME]["failed"]
    n_train = tr["records"][rm.NAME]["games"]
    bins = {lab: m.loc[f"real makers: quoted, {lab}"] for lab in rm.SINCE_LABELS}
    first, second = bins["0-3 s"], bins["3-13 s"]
    recovered = (second["markout"] * second["share"]) / abs(first["markout"] * first["share"])
    po, po_tr = t["playoffs"], tr["playoffs"]
    idle, idle_ours = zero_fill_share(t, "strict")
    w = t["widths"].set_index(["half_spread", "rule"])
    lead = ak.HORIZON - DELAY                 # between baskets the key sees this far ahead
    gap = reproduction_gap()
    off = {r: _summary_row(t, "no forecast", r) for r in RULES}
    our_row = {r: _summary_row(t, "our model", r) for r in RULES}
    late_o, late_k = c[("late_ours", "strict")], c[("late_key", "strict")]
    key_gaps = [c[(f"key_ours_{x:g}", r)] for x in cm.bt.DELAYS for r in RULES]
    clear = sum(verdict(g) != "0" for g in key_gaps)
    flips = changed(t, tr)
    # our model's leads on the training games (checked in check_claims), and how many held on test
    leads = [(f"ours_off_{x:g}", r, "+") for x in cm.bt.DELAYS for r in RULES] + \
            [(f"key_ours_{x:g}", r, "−") for x in cm.bt.DELAYS for r in RULES]
    held = sum(verdict(c[(k, r)]) == want for k, r, want in leads)
    edge = f"{p.edge:g}–{100 - p.edge:g}¢"
    horizon = f"{ak.HORIZON:g} s"

    # -- tables
    t_makers = table("makers", [
        ["Real Kalshi makers", f"{real['contracts_per_game']:,.0f}",
         f"{cents(real['per_contract'])} ({span(real['low'], real['high'])})",
         cents(real["before_fees"]),
         f"{cents(real['markout'])} ({span(real['markout_low'], real['markout_high'])})"],
        *[[f"Ours, {RULE_NAMES[r]} fills", f"{ours[r]['contracts_per_game']:,.0f}",
           f"{cents(ours[r]['per_contract'])} ({span(ours[r]['low'], ours[r]['high'])})",
           cents(ours[r]["before_fees"]),
           f"{cents(ours[r]['markout'])} ({span(ours[r]['markout_low'], ours[r]['markout_high'])})"]
          for r in RULES],
        *[[f"Standard maker ({chosen:g}¢), {RULE_NAMES[r]} fills",
           f"{std[r]['contracts_per_game']:,.0f}",
           f"{cents(std[r]['per_contract'][0])} ({span(*std[r]['per_contract'][1:])})",
           cents(std[r]["before_fees"]),
           f"{cents(std[r]['markout'][0])} ({span(*std[r]['markout'][1:])})"] for r in RULES],
    ], ["", "Contracts per game", "After fees (95% interval)", "Before fees",
        "60 s markout (95% interval)"])
    t_paired_makers = table("paired_makers",
        [[f"Ours ({RULE_NAMES[r]}) − real makers",
          f"{cents(ours[r]['vs_makers'])} ({span(ours[r]['vs_low'], ours[r]['vs_high'])})",
          f"{cents(ours[r]['markout_vs_makers'])} ({span(ours[r]['mvs_low'], ours[r]['mvs_high'])})"]
         for r in RULES],
        ["Paired game by game, ¢ per contract", "Held to the end, after fees",
         "60 s markout"])
    t_bins = table("bins", [[lab.replace("-", "–") + ("" if lab == "no score yet" else " after"),
                     f"{b['share']:.1%}",
                     f"{cents(b['markout'])} ({span(b['markout_low'], b['markout_high'])})",
                     cents(b["per_contract"])] for lab, b in bins.items()],
                   ["Time since the last basket", "Share of their volume", "60 s markout (95%)",
                    "After fees, held to the end"])
    shown = [1.0, 2.0, 3.0, 4.0, 5.0, chosen, 8.0, 10.0]
    t_widths = table("widths",
        [[f"Standard maker, {h:g}¢" + (" (picked)" if h == chosen else ""),
          *[x for r in RULES for x in (pm(w.loc[(h, r), "pnl"], w.loc[(h, r), "pnl_ci95"]),
                                       f"{w.loc[(h, r), 'fills']:.1f}")]] for h in shown]
        + [["**Ours (locked)**", *[x for r in RULES for x in (
            f"**{pm(our_row[r]['pnl'], our_row[r]['pnl_ci95'])}**", f"{our_row[r]['fills']:.1f}")]],
           ["Our rule, forecast off (w = 0)", *[x for r in RULES for x in (
               pm(off[r]["pnl"], off[r]["pnl_ci95"]), f"{off[r]['fills']:.1f}")]]],
        ["", "Strict: $ per game", "fills per game", "Optimistic: $ per game", "fills per game"])
    t_vs_std = table("vs_std", [[COMPARISONS[k][0] + f" ({chosen:g}¢)",
                       *[pm(c[(k, r)]) for r in RULES]] for k in ("ours_std", "off_std")],
                     ["Paired game by game, $ per game", "Strict", "Optimistic"])
    decomp_keys = ["late_ours", "late_key", "late_off", "late_trusted", "fast3_ours",
                   "ours_off_0", "key_off_0", "ours_off_3", "key_off_3", "ours_off_12.9",
                   "key_off_12.9", "trusted_off_12.9", "key_ours_0", "key_ours_3",
                   "key_ours_12.9", "trusted_ours_0"]
    t_decomp = table("decomp",
                     [[COMPARISONS[k][0], *[pm(c[(k, r)]) for r in RULES]] for k in decomp_keys],
                     ["Paired game by game, $ per game", "Strict", "Optimistic"])
    forecasts = [("Our rule, forecast off (w = 0)", "no forecast"), ("Our model", "our model"),
                 (f"Answer key ({horizon})", "answer key"),
                 ("Answer key, fully trusted (w = 1)", "answer key, trusted")]
    t_delay = table("delay", [[name, f"{x:g} s", *[pm(_summary_row(t, f, r, x)["pnl"],
                                             _summary_row(t, f, r, x)["pnl_ci95"]) for r in RULES]]
                     for name, f in forecasts for x in sorted(cm.bt.DELAYS)],
                    ["Forecast", "Feed delay", "Strict: $ per game", "Optimistic: $ per game"])
    t_horizon = table("horizon", [[f"{h:g} s", *[pm(t["horizons"][(h, r)]["late"]) for r in RULES],
                        *[pm(t["horizons"][(h, r)]["vs_off"]) for r in RULES]]
                       for h in ak.HORIZONS],
                      ["Answer key looks ahead", "Late-feed cost, strict", "optimistic",
                       "Key − forecast off at 12.9 s, strict", "optimistic"])

    # -- training vs test, every paired comparison, with a computed verdict
    t_tt = table("tt", [[label, *[x for r in RULES for x in (pm(ctr[(k, r)]), pm(c[(k, r)]))],
                   "yes" if not any(f[0] == k for f in flips) else "**no** (" + ", ".join(
                       RULE_NAMES[r] for kk, r in flips if kk == k) + ")"]
                  for k, (label, _, _) in COMPARISONS.items()],
                 ["Paired comparison, $ per game", "Strict: training", "Strict: test",
                  "Optimistic: training", "Optimistic: test", "Same conclusion?"])
    if flips:
        intro = ("Every comparison that doesn't involve our model reached the same conclusion on "
                 "both sets. The ones that changed all involve our model"
                 if all(involves_ours(k) for k, _ in flips)
                 else "Conclusions that changed from training to test")
        changed_text = (f"{intro}:\n\n" + "\n".join(
            f"- {COMPARISONS[k][0]}, {RULE_NAMES[r]} fills: {pm(ctr[(k, r)])} on training, "
            f"{pm(c[(k, r)])} on test." for k, r in flips)
            + f"\n\nOn the training games our model beat both the forecast-off rule and the "
              f"answer key at every delay, under both fill rules: {len(leads)} leads. On the test "
              f"games {held} of the {len(leads)} held.")
    else:
        changed_text = "Every paired comparison reached the same conclusion on both sets."
    better = {d_["split"]: [d_["versus"].loc[r, "ours_better_share"] for r in RULES]
              for d_ in (tr, t)}
    t_other = table("other", [
        ["Standard maker's width, picked on training", f"{tr['chosen']:g}¢", f"{chosen:g}¢"],
        ["Games where ours beats it (strict / optimistic)",
         *[f"{a:.0%} / {b:.0%}" for a, b in (better["train"], better["test"])]],
        ["Real makers, after fees (¢ per contract)", cents(real_tr["per_contract"]),
         cents(real["per_contract"])],
        ["… regular-season games only",
         *[cents(d_["playoffs"]["regular"]["after_fees"][0]) for d_ in (tr, t)]],
        ["Playoff games' share of the real makers' volume",
         *[f"{d_['playoffs']['playoff']['volume']:.0%}" for d_ in (tr, t)]],
        ["Ours after fees, strict / optimistic (¢ per contract)",
         *[f"{cents(d_['makers'].loc[f'ours: locked, {DELAY:g} s, strict', 'per_contract'])} / "
           f"{cents(d_['makers'].loc[f'ours: locked, {DELAY:g} s, touch', 'per_contract'])}"
           for d_ in (tr, t)]],
        ["Real makers' 60 s markout, whole game / 0–3 s after a basket (¢)",
         *[f"{cents(d_['makers'].loc['real makers: quoted', 'markout'])} / "
           f"{cents(d_['makers'].loc['real makers: quoted, 0-3 s', 'markout'])}" for d_ in (tr, t)]],
    ], ["", f"Training ({n_train} games)", f"Test ({n_games} games)"])
    claim_list = "\n".join(f"- {x}" for x in claims)
    reproduced = (f"exactly, on all {n_train} games" if gap < 1e-9
                  else f"to within {money(gap)} a game on all {n_train} games")
    fingerprints = ("all six runs (training and test) recorded the same fingerprint, and it "
                    "matches the code as it is now" if fingerprints_match()
                    else "THE RECORDED FINGERPRINTS DO NOT ALL MATCH")

    return f"""# Final-report results: what the TA asked for

*Generated by `final/report/make_report.py` from the saved results in `final/results/`; every
number below is read from those files. Test runs: {rec[rm.NAME]['ran_at'][:10]}, {n_games} of the {n_all}
test games ({n_all - n_games} have no Kalshi trade before tip-off and are skipped, as in our main test).*

**Fill rules.** *Strict* counts a fill only when a real trade prints through our price
(pessimistic). *Optimistic* also counts trades at our price. The truth is somewhere between them.

**Our rule.** We quote around w × our model's forecast + (1 − w) × Kalshi's price, with a
half-spread that grows with how far one basket would move the price (most late in close games),
and we pull our quotes for {p.cooldown:g} s after Kalshi's price moves {p.jump:g}¢ or more within
{p.lookback:g} s. The locked settings are w = {p.w:g}, b = {p.b:g}. **Our rule with the forecast
off (w = 0)** keeps all of that except the forecast, so it's the fairest baseline for what the
model adds. Unless a delay is given, our own numbers use the {DELAY:g} s free feed; all of them
are read from the saved test run (never rerun).

## The short version

| The TA asked | What we did | What we found on the test games |
|---|---|---|
| A stronger baseline than quoting 1¢ around Kalshi | Gave the standard market maker the same tuning chance we had: it picked its best fixed width on the training games ({chosen:g}¢) | It still loses {loss(vs.loc['strict', 'theirs'])} a game with strict fills; we lose {loss(vs.loc['strict', 'ours'])}, so we're ahead by {amt(c[('ours_std', 'strict')])} a game (strict) and {amt(c[('ours_std', 'touch')])} (optimistic). But our rule with the forecast off beats it by about as much ({amt(c[('off_std', 'strict')])} and {amt(c[('off_std', 'touch')])}), so the edge comes from how we quote, not from the forecast. |
| Compare with real trades on Kalshi in the same games | Scored every real Kalshi trade from the side of the resting order (the "maker"), the way we score our own fills | In the minute after a trade, the real makers break even ({cents(real['markout'])} a contract); we lose {size(o_s['markout'], -1)} (strict) and gain {size(o_t['markout'], 1)} (optimistic), so our two fill rules bracket them. Held to the end of the game, the comparison is too noisy to rank. |
| Separate forecast accuracy from feed delay | Our version of the TA's simulation: swapped our forecast for an "answer key" (Kalshi's actual price {horizon} later), delayed like our feed, and ran everything at 0, 3 and {DELAY:g} s | The late feed costs our model {amt(late_o)} a game and the answer key {amt(late_k)} (strict). With an instant feed, both beat our rule with the forecast off; at {DELAY:g} s neither reliably does. |

**Bottom line:** at the free feed's {DELAY:g} s delay, no forecast we tried, not even Kalshi's own
later price, reliably beats our rule with the forecast switched off. Forecasts pay when the feed
is fast, and most of the payoff needs a near-instant feed: cutting the delay from {DELAY:g} s to
3 s recovers only {amt(c[('fast3_ours', 'strict')])} of the {dollars(late_o[0])} a game that the
delay costs our model (strict). So feed speed comes first, and a better model helps only on top
of it.

## 1. Against the real traders on Kalshi

![Real makers vs ours vs the standard maker](charts/fig1_vs_real_makers.png)

- **Who the "real makers" are:** every resting Kalshi order that got filled in the same
  {n_games} games: anyone's limit order, not only professional market makers. We count trades
  only while Kalshi's price was {edge}, the prices our rule quotes at. Their profit is held to
  the end of the game like ours, after the same maker fee rate.
- **The 60 s markout** (how the price moves in the minute after a trade, before fees) is the
  sharp comparison. Real makers: {cents(real['markout'])} a contract. Ours: {cents(o_s['markout'])}
  (strict) and {cents(o_t['markout'])} (optimistic). Paired game by game, the gaps are
  {cents(o_s['markout_vs_makers'])} ({span(o_s['mvs_low'], o_s['mvs_high'])}) and
  {cents(o_t['markout_vs_makers'])} ({span(o_t['mvs_low'], o_t['mvs_high'])}), so the real
  makers sit between our two fill rules.
- **Held to the end of the game,** the real makers' result is too uncertain to rank against ours
  ({cents(real['per_contract'])}, {span(real['low'], real['high'])}), because their positions ride
  on who wins.
- **Playoffs:** on the test games, playoff games are {po['playoff']['games']:.0%} of the games but
  {po['playoff']['volume']:.0%} of the real makers' volume ({po_tr['playoff']['volume']:.0%} on the
  training games). In regular-season games the makers' after-fee result is about the same on both
  sets ({cents(po['regular']['after_fees'][0])} a contract on test, {cents(po_tr['regular']['after_fees'][0])}
  on training). Their overall average differs ({cents(real_tr['per_contract'])} training,
  {cents(real['per_contract'])} test) because of the playoff games, whose own result is very uncertain
  ({cents(po['playoff']['after_fees'][0])}, {span(*po['playoff']['after_fees'][1:])}). Their markout is
  about the same in both kinds of game ({cents(po['regular']['markout'])} regular season,
  {cents(po['playoff']['markout'])} playoffs), so the markout comparison doesn't depend on the mix.
- **Fees:** our fee is rounded up per 10-contract order, theirs isn't (we can't see their order
  sizes). The code review measured that at about 0.06¢ a contract on training games, so the
  before-fee column is the like-for-like one.

{t_makers}

Real makers' contracts per game is every maker's volume added together.

{t_paired_makers}

![Real makers' markout after baskets](charts/fig2_makers_after_baskets.png)

- In the **3 seconds after a basket**, real makers lose {size(first['markout'], -1)} a
  contract within a minute ({span(first['markout_low'], first['markout_high'])}), on
  {first['share']:.0%} of their volume. That's consistent with fast traders picking off quotes
  that haven't caught up yet, which is what happens to us when our feed is late. Our feed shows a
  basket about {DELAY:g} s after it happens, so we can't see this window at all.
- The 3–13 s window wins back about {recovered:.0%} of that ({cents(second['markout'])} on
  {second['share']:.0%} of volume), and over the whole game they break even
  ({cents(real['markout'])}, {span(real['markout_low'], real['markout_high'])}).

{t_bins}

## 2. Against a tuned standard market maker

![The standard market maker at every width](charts/fig3_standard_maker.png)

- Same rule as the old baseline (quote a fixed width around Kalshi's price: no forecast, no
  basket-sized width, no guard), but now it picks its width the way our settings were picked: on
  the training games, the most profitable fixed half-spread that still averaged
  {cm.tune.MIN_FILLS}+ fills a game (the bar our settings had to clear) was **{chosen:g}¢**. That
  width then ran once on the test games.
- **Every width loses money on the test games.** Wider quotes lose less only because they trade
  less. At about the same volume ({std['strict']['contracts_per_game']:.0f} vs
  {o_s['contracts_per_game']:.0f} contracts a game), the {chosen:g}¢ maker loses
  {loss(vs.loc['strict', 'theirs'])} a game and we lose {loss(vs.loc['strict', 'ours'])}.
- Paired game by game, we're ahead by {amt(c[('ours_std', 'strict')])} (strict) and
  {amt(c[('ours_std', 'touch')])} (optimistic). We do better in
  {vs.loc['strict', 'ours_better_share']:.0%} (strict) and {vs.loc['touch', 'ours_better_share']:.0%}
  (optimistic) of games: with strict fills the {chosen:g}¢ maker never trades at all in
  {idle:.0%} of the test games (we trade in {1 - idle_ours:.0%}), so it breaks even there and loses
  heavily in the games where it does trade.
- **Where the edge comes from:** our rule with the forecast off beats the {chosen:g}¢ maker by
  {amt(c[('off_std', 'strict')])} (strict) and {amt(c[('off_std', 'touch')])} (optimistic), about
  as much as the full strategy: at {DELAY:g} s the two can't be told apart (ours − forecast off:
  {pm(c[('ours_off_12.9', 'strict')])} strict, {pm(c[('ours_off_12.9', 'touch')])} optimistic). So
  against the standard maker, the edge comes from how we quote (a width sized to how far a basket
  would move the price, and pausing after jumps), not from the forecast.

{t_widths}

{t_vs_std}

## 3. Forecast vs feed delay

![Profit per game vs feed delay](charts/fig4_feed_delay.png)

- **The answer key** is our version of the TA's suggested simulation (actual market price
  moves, delayed by the feed's latency). For the game state our feed is showing, the key is
  Kalshi's price {horizon} later, stopping {ak.LEAD:g} s before the next basket so that basket
  doesn't leak in. It reaches the bot with the same delay as our model; everything else
  (w = {p.w:g}, width, guard) is unchanged. So between baskets, the key at a {DELAY:g} s delay
  still sees Kalshi's price about {lead:.0f} s into the future. What it can't see is the next
  basket before our feed shows it.
- **The delay's cost depends on how much the bot trusts its forecast.** At our locked weight
  (w = {p.w:g}) the late feed costs our model {amt(late_o)} a game and the answer key
  {amt(late_k)} (strict; optimistic {amt(c[('late_ours', 'touch')])} and
  {amt(c[('late_key', 'touch')])}). With the forecast off it costs almost nothing
  ({pm(c[('late_off', 'strict')])}); trusting the answer key fully (w = 1), it costs
  {amt(c[('late_trusted', 'strict')])} ({amt(c[('late_trusted', 'touch')])} optimistic).
- **With an instant feed, a forecast pays:** our model beats our rule with the forecast off by
  {amt(c[('ours_off_0', 'strict')])} a game and the answer key beats it by
  {amt(c[('key_off_0', 'strict')])} (strict; optimistic {amt(c[('ours_off_0', 'touch')])} and
  {amt(c[('key_off_0', 'touch')])}).
- **At {DELAY:g} s, no forecast reliably beats it:** against the forecast-off rule, the answer key
  is {pm(c[('key_off_12.9', 'strict')])}, our model {pm(c[('ours_off_12.9', 'strict')])} and the
  fully trusted answer key {pm(c[('trusted_off_12.9', 'strict')])} a game (strict; optimistic in
  the table).
- **Most of the payoff needs a near-instant feed:** cutting the delay from {DELAY:g} s to 3 s
  recovers only {amt(c[('fast3_ours', 'strict')])} of the {dollars(late_o[0])} a game the delay
  costs our model (strict; {amt(c[('fast3_ours', 'touch')])} of
  {dollars(c[('late_ours', 'touch')][0])} optimistic).
- **Our model vs the answer key:** on the test games the leader flips with the fill rule (the
  answer key is ahead with strict fills, our model with optimistic fills), and only {clear} of the
  {len(key_gaps)} gaps have intervals that exclude zero. On the training games our model was ahead
  at every delay under both rules. So at our weight, tuned for our model, our forecast is about as
  useful as knowing Kalshi's price {horizon} ahead. But with an instant feed and full trust, the
  answer key beats our model on the test games by {amt(c[('trusted_ours_0', 'strict')])} (strict)
  and {amt(c[('trusted_ours_0', 'touch')])} (optimistic; on the training games the same
  comparison was {pm(ctr[('trusted_ours_0', 'strict')])} and {pm(ctr[('trusted_ours_0', 'touch')])}).
  Once the feed is fast, a better forecast can pay.

{t_decomp}

Profit per game for each forecast and delay:

{t_delay}

The answer key's look-ahead was fixed at {horizon} before the test run. 10 s and 30 s tell the
same story (at a {DELAY:g} s delay the 10 s key is just Kalshi's price {DELAY - 10:.1f} s late):

{t_horizon}

## Training vs test

Every design choice was made on the {n_train} training games, and our settings were tuned on
them, so our model's training numbers are flattering by design: the test numbers are the ones to
quote. Below, every paired comparison on this page on both sets. "Same conclusion" means the same
verdict on both: ahead (the 95% interval is above zero), behind (below zero), or can't tell (it
includes zero).

{t_tt}

{changed_text}

Other headline numbers on both sets:

{t_other}

## How we kept it honest

- Every choice was fixed on the training games before these analyses touched a test game: the
  standard maker's width grid and pick rule, the answer key's {horizon} look-ahead and
  {ak.LEAD:g} s stop, the time-since-basket bins and the statistics. Each script ran once on the
  test games and refuses to run again.
- Added after the test runs, from those same saved runs (nothing new was run on a test game):
  comparing the forecast-off rule with the standard maker, the delay's cost at w = 0 and w = 1,
  the 3 s comparison, the playoff split and the training-vs-test table. These came from a review
  of the first draft of this page.
- Our own test numbers come from the saved test run (`data/processed/heldout_results.parquet`),
  never recomputed. On the training games, the new code reproduces our tuning results
  {reproduced}, so the new runs and the saved ones are the same backtest.
- Fingerprints (sha256) of `final/*.py`, `src/*.py` and `tuned_params.json` were recorded with
  each run: {fingerprints}.
- 95% intervals: ±1.96 standard errors across games for $ per game; for cents per contract, a
  bootstrap that resamples games ({cm.N_BOOT:,} draws). Paired differences compare the same games.
- A separate AI code review (not the one that wrote the code) checked it before the test runs.
  Its fixes (the {ak.LEAD:g} s stop before the next basket, the one-run guard checked before
  running, the frozen pick) were made and rerun on the training games first. A second review
  checked this page against the saved results.
- The script that writes this page tests every claim against the numbers and refuses to write
  the page if one fails. The checks were written after seeing the test results, to keep the words
  consistent with the numbers; the ones marked "point estimates" compare averages without their
  intervals.

<details><summary>The {len(claims)} checks</summary>

{claim_list}

</details>

## Files

| Path | What it is |
|---|---|
| `final/real_makers.py` | Real Kalshi makers vs ours (section 1) |
| `final/fixed_spread.py` | The tuned standard market maker (section 2) |
| `final/answer_key.py` | Forecast vs feed delay, including the forecast-off runs (section 3) |
| `final/common.py` | Shared loading, statistics and the one-run guard |
| `final/results/` | Saved results (`.parquet`), run records with fingerprints (`.json`), logs |
| `final/report/make_report.py` | This page and the charts |
| `final/charts/` | The four charts as PNG (for Word) and SVG |

Rerun any analysis table without touching a game: `uv run --group video python final/<script>.py test --report`.
"""


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description="Charts and RESULTS.md for the final report.")
    parser.add_argument("--out", type=Path, default=FINAL,
                        help="folder for RESULTS.md (charts go in its charts/ subfolder)")
    args = parser.parse_args()
    test, train = collect("test"), collect("train")
    claims = check_claims(test, train)
    paths = charts(test, args.out / "charts")
    page = args.out / "RESULTS.md"
    page.write_text(results_page(test, train, claims), encoding="utf-8")
    for p in [page, *paths]:
        print(p)


if __name__ == "__main__":
    main()
