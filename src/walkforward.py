"""Walk-forward test of six dynamic spread rules against our locked market maker, over every
game we have (Apr 2025 - Dec 2026, about 1,780 games).

  baseline  the locked rule (dynamic.LOCKED), unchanged
  fixed     the locked rule with b re-picked each month (k = 0)
  sv        surprise-volatility scaling, b and k re-picked each month (dynamic.sv_quoter)
  opt       the per-second optimizer, its table re-learned each month (dynamic.opt_quoter)
  reg_vol   A1: b per volatility regime (calm / normal / jumpy, from v)
  reg_tox   A2: per side, b_normal or b_toxic when recent taker flow is one-sided against it
  hmm       B:  b per hidden state (calm / jumpy / toxic) from a 3-state HMM, fitted once on
            the burn-in games and frozen

Walk-forward: games before 2025-11-01 are burn-in (learned from, never scored). For each later
month, every rule's setting is picked using only games played before that month, then scored
on that month's games. Pick = highest mean strict profit with at least 5 fills a game.

Run:  uv run --no-sync python src/walkforward.py                  # unit tests
      uv run --no-sync python src/walkforward.py --pass1          # ~25 min: every setting, every game
      uv run --no-sync python src/walkforward.py --select         # monthly picks
      uv run --no-sync python src/walkforward.py --pass2          # OPT + optimistic fills
      uv run --no-sync python src/walkforward.py --report         # final/DYNAMIC_RESULTS.md + chart
"""

import argparse
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import batch_compare as bc
import dynamic as dy
import lead_lag as ll
import regimes as rg
import this_season

OUT = bc.PROCESSED / "walkforward"
PASS1 = OUT / "pass1.parquet"
STATS = OUT / "opt_stats.npz"
HMM_PATH = OUT / "hmm.json"
SETTINGS = OUT / "settings.json"
CHOICES = OUT / "choices.csv"
TABLES = OUT / "opt_tables.npz"
SCORED = OUT / "scored.parquet"
REPORT = bc.ROOT / "final" / "DYNAMIC_RESULTS.md"
CHART = bc.ROOT / "final" / "charts" / "fig5_dynamic_walkforward"
RULE_ORDER = ("fixed", "sv", "opt", "reg_vol", "reg_tox", "hmm")
LABELS = {"fixed": "Wider fixed spread (C)", "sv": "Volatility scaling, SV (C)", "opt": "Per-second optimizer, OPT (C)",
          "reg_vol": "Volatility regimes (A1)", "reg_tox": "Toxic-flow regimes (A2)", "hmm": "Hidden Markov regimes (B)"}
SET_LABELS = {"train": "Nov 2025 - Jan 2026 (training period)", "heldout": "Feb - Jun 2026 (held-out period)",
              "season": "Oct - Dec 2026 (this season)"}
CAVEATS = (
    "The baseline was tuned on Apr 2025–Jan 2026, so in Nov 2025–Jan 2026 it is scored on games it was tuned on; "
    "that favors the baseline.",
    "The Feb–Jun 2026 games were the report's one-shot held-out test; reusing them here makes this a fresh analysis, "
    "not a second one-shot test.",
    "Six rules are compared with one baseline and no correction for multiple comparisons; an interval that barely "
    "excludes zero is weak evidence.",
    "The HMM was fitted once, on the {hmm_games} burn-in games that loaded, and frozen.",
)
BURN_IN_END = pd.Timestamp("2025-11-01")
SETS = (("train", bc.GAMES_PATH, ll.CACHE_DIR),
        ("heldout", bc.HELDOUT_PATH, bc.CACHE_DIR / "heldout"),
        ("season", this_season.GAMES_PATH, this_season.FOLDER))
REGIME_FAMILIES = ("reg_vol", "reg_tox", "hmm")
ROW_COLUMNS = ["game_id", "family", "setting_id", "rule", "pnl_dollars", "fills", "contracts", "markout_cents"]
STATES = ("calm", "jumpy", "toxic")            # the HMM is saved with its states in this order


# ---------------------------------------------------------------- games and settings

def pool() -> pd.DataFrame:
    """Every game we have, oldest first: game_id, ticker, home_won, date, set, folder, month."""
    parts = [pd.read_parquet(path, columns=["game_id", "ticker", "home_won", "date"]).assign(set=name, folder=str(folder))
             for name, path, folder in SETS]
    p = pd.concat(parts, ignore_index=True).astype({"game_id": str, "ticker": str})
    if p["game_id"].duplicated().any():
        raise ValueError(f"game in more than one list: {sorted(p.loc[p['game_id'].duplicated(), 'game_id'])[:5]}")
    p["month"] = p["date"].dt.to_period("M")
    return p.sort_values(["date", "game_id"], kind="stable").reset_index(drop=True)


def settings() -> dict[str, list[dict]]:
    """Every family's candidate settings, in grid order; "id" is the index in the family's list
    (fixed = sv's k = 0 settings, keeping sv's ids: pass 1 runs them once, as sv)."""
    sv = [{"id": i, "b": b, "k": k} for i, (b, k) in enumerate(itertools.product(dy.SV_GRID["b"], dy.SV_GRID["k"]))]
    three = [{"id": i, "b0": b0, "b1": b1, "b2": b2}
             for i, (b0, b1, b2) in enumerate(itertools.product(rg.B_CHOICES, repeat=3))]
    tox = [{"id": i, "b_normal": n, "b_toxic": t} for i, (n, t) in enumerate(itertools.product(rg.B_CHOICES, repeat=2))]
    return {"fixed": [d for d in sv if d["k"] == 0], "sv": sv, "reg_vol": three, "reg_tox": tox,
            "hmm": [dict(d) for d in three]}


GRID = settings()


def setting(family: str, sid: int) -> dict:
    """A family's setting by id (fixed's ids are sv's)."""
    return GRID["sv" if family == "fixed" else family][sid]


def describe(family: str, sid: int) -> str:
    """A setting in a few characters: its b values (k for sv), "off" = don't quote."""
    d = setting(family, sid)
    keys = {"fixed": ("b",), "sv": ("b", "k")}.get(family, [k for k in d if k.startswith("b")])
    return "/".join("off" if d[k] != d[k] else f"{d[k]:g}" for k in keys)


def b_arrays(family: str, setting: dict, labels: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-second (b_bid, b_ask) of one regime setting on one game."""
    if family == "reg_tox":
        n, t = setting["b_normal"], setting["b_toxic"]
        return np.where(labels["bid_toxic"], t, n), np.where(labels["ask_toxic"], t, n)
    b = np.array([setting["b0"], setting["b1"], setting["b2"]])[labels["vol" if family == "reg_vol" else "hmm"]]
    return b, b


# ---------------------------------------------------------------- one game

def game_signals(row: dict, hmm: rg.HMM) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict[str, np.ndarray]]:
    """(trades, frame, features, labels): labels are each second's volatility regime (0..2),
    which sides the flow is toxic for, and the HMM state (0 calm, 1 jumpy, 2 toxic)."""
    trades, frame, f = dy._load(row, Path(row["folder"]))
    I = rg.taker_imbalance(frame, trades)
    bid_toxic, ask_toxic = rg.toxic_sides(I)
    return trades, frame, f, {"vol": rg.vol_regime(f["v"]), "bid_toxic": bid_toxic, "ask_toxic": ask_toxic,
                              "hmm": rg.hmm_filter(rg.hmm_symbols(f["p"], I), hmm).argmax(axis=1)}


def game_symbols(job: tuple) -> np.ndarray:
    (row,) = job
    trades, frame, f = dy._load(row, Path(row["folder"]))
    return rg.hmm_symbols(f["p"], rg.taker_imbalance(frame, trades))


def run_setting(family: str, d: dict, game: tuple, rule: str = "strict") -> pd.DataFrame:
    """Fills of one family's setting on one game (game = game_signals' result)."""
    trades, frame, f, labels = game
    if family in ("fixed", "sv"):
        params = replace(dy.LOCKED, b=d["b"])
        return dy.simulate(frame, trades, dy.sv_quoter(f, params, d["k"]), params, rule)
    return dy.simulate(frame, trades, rg.regime_quoter(f, dy.LOCKED, *b_arrays(family, d, labels)), dy.LOCKED, rule)


def _row(gid: str, family: str, sid: int, rule: str, s: dict) -> tuple:
    return (gid, family, sid, rule, s["pnl_dollars"], s["fills"], s["contracts"], s["markout_cents"])


def game_pass1(job: tuple) -> tuple[list[tuple], tuple]:
    """Every candidate setting on one game (strict; the baseline also optimistic), and OPT's
    evidence. Regime settings that quote identically on this game are simulated once."""
    row, hmm = job
    game = trades, frame, f, labels = game_signals(row, hmm)
    gid, hw = row["game_id"], int(row["home_won"])
    rows = [_row(gid, "baseline", 0, rule, bt.score(bt.simulate(frame, trades, dy.LOCKED, rule), f["p"], hw))
            for rule in bt.RULES]
    for d in GRID["sv"]:
        rows.append(_row(gid, "sv", d["id"], "strict", bt.score(run_setting("sv", d, game), f["p"], hw)))
    seen: dict[bytes, dict] = {}
    for family in REGIME_FAMILIES:
        for d in GRID[family]:
            b_bid, b_ask = b_arrays(family, d, labels)
            key = hashlib.blake2b(b_bid.tobytes() + b_ask.tobytes(), digest_size=16).digest()
            if key not in seen:
                fills = dy.simulate(frame, trades, rg.regime_quoter(f, dy.LOCKED, b_bid, b_ask), dy.LOCKED)
                seen[key] = bt.score(fills, f["p"], hw)
            rows.append(_row(gid, family, d["id"], "strict", seen[key]))
    return rows, (row["date"].strftime("%Y-%m"), *dy.opt_stats(frame, trades, hw, f))


def run_pass1(games: pd.DataFrame, hmm: rg.HMM, workers: int) -> tuple[list[tuple], dict, list[dict]]:
    """(rows, OPT evidence summed per month {"YYYY-MM": (value, fills, seconds)}, failures)."""
    results, failures = dy.run_parallel(game_pass1, [(r, hmm) for r in games.to_dict("records")], workers, "pass 1")
    rows, stats = [], {}
    for game_rows, (month, *evidence) in results:
        rows += game_rows
        stats[month] = [a + b for a, b in zip(stats[month], evidence)] if month in stats else evidence
    return rows, stats, failures


# ---------------------------------------------------------------- the HMM

def fit_hmm(games: pd.DataFrame, workers: int, out: Path = OUT) -> rg.HMM:
    """Fit the 3-state HMM on these games, order its states calm, jumpy, toxic, save it."""
    seqs, failures = dy.run_parallel(game_symbols, [(r,) for r in games.to_dict("records")], workers, "HMM symbols")
    fit = rg.hmm_fit(seqs, rg.PI0, rg.A0, rg.B0)
    names = rg.hmm_name_states(fit.B)
    order = [names[s] for s in STATES]
    hmm = rg.HMM(fit.pi[order], fit.A[np.ix_(order, order)], fit.B[order], fit.loglik, fit.iters)
    share = np.bincount(np.concatenate([rg.hmm_filter(s, hmm).argmax(1) for s in seqs]), minlength=3)
    record = {"states": STATES, "pi": hmm.pi.tolist(), "A": hmm.A.tolist(), "B": hmm.B.tolist(),
              "loglik": hmm.loglik, "iters": hmm.iters, "games": len(seqs), "failed": len(failures),
              "share_of_seconds": (share / share.sum()).tolist()}
    out.mkdir(parents=True, exist_ok=True)
    (out / HMM_PATH.name).write_text(json.dumps(record, indent=1))
    print(f"HMM: {hmm.iters} iterations on {len(seqs)} games; share of seconds "
          + ", ".join(f"{s} {x:.2f}" for s, x in zip(STATES, record["share_of_seconds"])))
    return hmm


def load_hmm(out: Path = OUT) -> rg.HMM:
    r = json.loads((out / HMM_PATH.name).read_text())
    return rg.HMM(np.array(r["pi"]), np.array(r["A"]), np.array(r["B"]), r["loglik"], r["iters"])


# ---------------------------------------------------------------- walk-forward selection

def test_months(p: pd.DataFrame) -> list[pd.Period]:
    """Months after the burn-in that have games."""
    return sorted(m for m in p["month"].unique() if m.start_time >= BURN_IN_END)


def _base_like(family: str) -> int:
    """The setting that is the locked rule (b = 0.6 everywhere, k = 0)."""
    b = dy.LOCKED.b
    return next(d["id"] for d in GRID[family]
                if all(v == b for key, v in d.items() if key.startswith("b")) and d.get("k", 0) == 0)


def select(pass1: pd.DataFrame, p: pd.DataFrame, family: str, month: pd.Period) -> dict:
    """The family's setting for `month`, from games played before it: best mean strict profit
    among settings averaging >= dynamic.MIN_FILLS fills; none qualify -> the locked setting."""
    learn = set(p.loc[p["date"] < month.start_time, "game_id"])
    ids = [d["id"] for d in GRID[family]]
    rows = pass1[(pass1["family"] == ("sv" if family == "fixed" else family)) & (pass1["rule"] == "strict")
                 & pass1["setting_id"].isin(ids) & pass1["game_id"].isin(learn)]
    table = rows.groupby("setting_id").agg(pnl=("pnl_dollars", "mean"), fills=("fills", "mean"))
    ok = table[table["fills"] >= dy.MIN_FILLS]
    learn_max = p.loc[p["game_id"].isin(rows["game_id"]), "date"].max()
    assert pd.isna(learn_max) or learn_max < month.start_time, (family, month, learn_max)
    return {"setting_id": _base_like(family) if ok.empty else int(ok["pnl"].idxmax()), "fallback": ok.empty,
            "learn_games": rows["game_id"].nunique(), "learn_max_date": str(learn_max.date()) if pd.notna(learn_max) else ""}


def load_stats(out: Path = OUT) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """OPT's evidence per month: {"YYYY-MM": (value, fills)}."""
    z = np.load(out / STATS.name)
    return {k.split("_", 1)[1]: (z[k], z["fills_" + k.split("_", 1)[1]]) for k in z.files if k.startswith("value_")}


def opt_table(stats: dict, month: pd.Period) -> np.ndarray:
    """OPT's table for `month`, learned from every earlier month's evidence."""
    earlier = [v for m, v in stats.items() if pd.Period(m) < month]
    return dy.choose(sum(v for v, _ in earlier), sum(f for _, f in earlier))


# ---------------------------------------------------------------- pass 2 and results

def game_pass2(job: tuple) -> list[dict]:
    """One scored game: OPT with its month's table (both fill rules) and each family's chosen
    setting under optimistic fills (strict ones come from pass 1)."""
    row, hmm, picks, table = job
    game = trades, frame, f, _ = game_signals(row, hmm)
    hw = int(row["home_won"])
    runs = [("opt", rule, dy.simulate(frame, trades, dy.opt_quoter(f, table), dy.LOCKED, rule)) for rule in bt.RULES]
    runs += [(family, "touch", run_setting(family, setting(family, sid), game, "touch")) for family, sid in picks.items()]
    return [{"game_id": row["game_id"], "rule_name": name, "rule": rule, **bt.score(fills, f["p"], hw)}
            for name, rule, fills in runs]


def pass2(workers: int, out: Path) -> None:
    pass1_rows, choices = pd.read_parquet(out / PASS1.name), pd.read_csv(out / CHOICES.name)
    tables, hmm = np.load(out / TABLES.name), load_hmm(out)
    p = pool()
    p = p[p["game_id"].isin(pass1_rows["game_id"]) & (p["date"] >= BURN_IN_END)]
    picks = {m: dict(zip(g["family"], g["setting_id"])) for m, g in choices.groupby("month")}
    jobs = [(r, hmm, picks[str(r["month"])], tables[str(r["month"])]) for r in p.to_dict("records")]
    results, failures = dy.run_parallel(game_pass2, jobs, workers, "pass 2")
    month_of = dict(zip(p["game_id"], p["month"].astype(str)))
    strict = pass1_rows[pass1_rows["game_id"].isin(month_of) & (pass1_rows["rule"] == "strict")]
    keep = [strict[(strict["family"] == ("sv" if fam == "fixed" else fam)) & (strict["setting_id"] == sid)
                   & strict["game_id"].map(month_of).eq(m)].assign(rule_name=fam)
            for m, fam_ids in picks.items() for fam, sid in fam_ids.items()]
    base = pass1_rows[pass1_rows["game_id"].isin(month_of) & (pass1_rows["family"] == "baseline")]
    scored = pd.concat([*keep, base.assign(rule_name="baseline"), pd.DataFrame([r for g in results for r in g])],
                       ignore_index=True).drop(columns=["family", "setting_id"])
    scored = scored[scored["game_id"].isin({r["game_id"] for g in results for r in g})]   # pass-2 failures out
    scored = scored.merge(p[["game_id", "set"]], on="game_id").assign(month=lambda d: d["game_id"].map(month_of))
    scored.to_parquet(out / SCORED.name)
    print(f"pass 2: {scored['game_id'].nunique()} games scored; {len(failures)} failed")
    print(summary(scored, "strict").to_string())


def summary(scored: pd.DataFrame, rule: str, by: str | None = None) -> pd.DataFrame:
    """dynamic.paired per fill rule, optionally per group (set, month)."""
    s = scored[scored["rule"] == rule]
    if by is None:
        return dy.paired(s)
    return pd.concat({k: dy.paired(g) for k, g in s.groupby(by)}, names=[by])


def _money(x: float) -> str:
    return ("+" if x >= 0 else "−") + f"${abs(x):.2f}"


def _gain(t: pd.DataFrame, name: str) -> str:
    if name not in t.index:
        return "–"
    r = t.loc[name]
    return f"{_money(r['vs_baseline'])} ± {r['vs_baseline_ci95']:.2f}"


def takeaway(t: pd.DataFrame, vs_fixed: pd.DataFrame) -> str:
    """The headline, from the strict tables against the current rule and against the wider fixed spread."""
    n = int(t.loc["baseline", "games"])
    rules = t.drop(index="baseline")
    low = rules["vs_baseline"] - rules["vs_baseline_ci95"]
    if (low <= 0).all():
        return f"No dynamic rule beats our current rule by more than chance over {n:,} walk-forward games"
    gains = rules.loc[low > 0, "vs_baseline"]
    who = "Every rule beats" if (low > 0).all() else f"{len(gains)} of {len(rules)} rules beat"
    head = f"{who} our current rule, by ${gains.min():.2f}–{gains.max():.2f} a game over {n:,} walk-forward games"
    dyn = vs_fixed.drop(index=["baseline", "fixed"], errors="ignore")
    if dyn.empty:
        return head
    best = dyn["vs_baseline"].idxmax()
    return (f"{head}; the best dynamic rule ({LABELS[best].split(' (')[0].split(',')[0]}) adds "
            f"{_money(dyn.loc[best, 'vs_baseline'])} ± {dyn.loc[best, 'vs_baseline_ci95']:.2f} over a plain wider spread")


def render_report(scored: pd.DataFrame, choices: pd.DataFrame, hmm_record: dict) -> str:
    strict, touch = summary(scored, "strict"), summary(scored, "touch")
    by_set = summary(scored, "strict", by="set")
    order = [r for r in RULE_ORDER if r in strict.index]
    b = strict.loc["baseline"]
    sets = [s for s in SET_LABELS if s in by_set.index.get_level_values(0)]
    on_strict = scored[scored["rule"] == "strict"]
    vs_fixed = dy.paired(on_strict, base="fixed")
    vs_fixed_set = {s: dy.paired(g, base="fixed") for s, g in on_strict.groupby("set")}
    lines = [
        "# Dynamic spreads: walk-forward results", "",
        "Generated by `src/walkforward.py --report`. Each rule's setting for a month is picked using only games "
        "played before that month (games before Nov 2025 are burn-in), then scored on that month's games. "
        "Gains are per game versus our current (locked) market maker on the same games, with 95% intervals. "
        "Strict fills are the headline; optimistic fills also count trades at our price.", "",
        f"**{takeaway(strict, vs_fixed)}.**", "",
        "## 1. The short version", "",
        f"Baseline (current rule): {_money(b['pnl'])} ± {b['pnl_ci95']:.2f} a game, {b['fills']:.1f} fills a game, "
        f"over {int(b['games']):,} games.", "",
        "| rule | gain, strict | gain, optimistic | fills a game (strict) | markout ¢ (strict) |",
        "|---|---|---|---|---|",
        *[f"| {LABELS[r]} | {_gain(strict, r)} | {_gain(touch, r)} | {strict.loc[r, 'fills']:.1f} | "
          f"{strict.loc[r, 'markout_cents']:.2f} |" for r in order], "",
        "### Compared with just widening the spread", "",
        "The same strict gains, measured against the wider fixed spread instead of the current rule: "
        "the part of each rule's gain that comes from changing the spread second by second.", "",
        "| rule | all games | " + " | ".join(SET_LABELS[s] for s in sets) + " |", "|---|---|" + "---|" * len(sets),
        *[f"| {LABELS[r]} | {_gain(vs_fixed, r)} | " + " | ".join(_gain(vs_fixed_set[s], r) for s in sets) + " |"
          for r in order if r != "fixed"], "",
        "## 2. By period (strict)", "",
        "| rule | " + " | ".join(SET_LABELS[s] for s in SET_LABELS if s in by_set.index.get_level_values(0)) + " |",
        "|---|" + "---|" * sum(s in by_set.index.get_level_values(0) for s in SET_LABELS),
        *[f"| {LABELS.get(r, 'Baseline, $ a game')} | " + " | ".join(
            (_gain(by_set.loc[s], r) if r != "baseline" else f"{_money(by_set.loc[(s, r), 'pnl'])} "
             f"({int(by_set.loc[(s, r), 'games'])} games)")
            for s in SET_LABELS if s in by_set.index.get_level_values(0)) + " |" for r in ["baseline", *order]], "",
        "## 3. What each rule chose, month by month", "",
        "fixed: b; sv: b/k; reg_vol: b when calm/normal/jumpy; hmm: b when calm/jumpy/toxic; reg_tox: b when "
        "normal/toxic; off = don't quote; * = no setting reached 5 fills a game, so the current rule's was used.", "",
    ]
    shown = choices.assign(pick=[describe(r.family, r.setting_id) + ("*" if r.fallback else "")
                                 for r in choices.itertuples()]).pivot(index="month", columns="family", values="pick")
    shown = shown[[c for c in RULE_ORDER if c in shown.columns]]
    lines += ["| month | " + " | ".join(shown.columns) + " |", "|---|" + "---|" * len(shown.columns),
              *[f"| {m} | " + " | ".join(r) + " |" for m, r in shown.iterrows()], ""]
    A, B = np.array(hmm_record["A"]), np.array(hmm_record["B"])
    states = hmm_record["states"]
    lines += ["## 4. The hidden Markov model", "",
              f"Fitted on {hmm_record['games']} burn-in games in {hmm_record['iters']} Baum–Welch iterations. "
              "Symbols each second: price moved ≥ 1¢ (yes/no) × taker flow over the last 60 s lopsided, |I| ≥ 0.5 "
              "(yes/no).", "",
              "| state | share of seconds | start | stays next second | P(still, balanced) | P(still, lopsided) "
              "| P(moved, balanced) | P(moved, lopsided) |", "|---|---|---|---|---|---|---|---|",
              *[f"| {s} | {hmm_record['share_of_seconds'][i]:.2f} | {hmm_record['pi'][i]:.2f} | {A[i, i]:.4f} | "
                + " | ".join(f"{x:.3f}" for x in B[i]) + " |" for i, s in enumerate(states)], "",
              "## 5. Caveats", "", *[f"- {c.format(hmm_games=hmm_record['games'])}" for c in CAVEATS], ""]
    return "\n".join(lines)


def chart(strict: pd.DataFrame, vs_fixed: pd.DataFrame, path: Path) -> None:
    """Strict gain per rule against the current rule (left) and against the wider fixed spread
    (right), 95% whiskers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ours, ink, ink2, base = "#F2562B", "#191919", "#666666", "#c2c2c2"   # final/report/make_report.py
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": ink, "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.edgecolor": base, "axes.linewidth": 0.8,
                         "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5,
                         "axes.titlelocation": "left", "svg.fonttype": "none"})
    order = [r for r in RULE_ORDER if r in strict.index][::-1]
    y = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, table, title in ((axes[0], strict, "Against our current rule"),
                             (axes[1], vs_fixed, "Against a plain wider spread (b = 0.8)")):
        rows = [r for r in order if r in table.index and not (table is vs_fixed and r == "fixed")]
        yy = [order.index(r) for r in rows]
        t = table.loc[rows]
        ax.barh(yy, t["vs_baseline"], color=ours, height=0.55)
        ax.errorbar(t["vs_baseline"], yy, xerr=t["vs_baseline_ci95"], fmt="none", ecolor=ink, elinewidth=1, capsize=3)
        ax.axvline(0, color=ink2, linewidth=0.8)
        ax.set_title(title, color=ink2)
        ax.set_xlabel("$ a game (strict fills, 95% interval)")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [LABELS[r] for r in order])
    fig.suptitle(textwrap.fill(takeaway(strict, vs_fixed), 110), x=0.01, ha="left", fontsize=10, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


def report(out: Path) -> None:
    scored, choices = pd.read_parquet(out / SCORED.name), pd.read_csv(out / CHOICES.name)
    hmm_record = json.loads((out / HMM_PATH.name).read_text())
    check = out != OUT
    path = out / REPORT.name if check else REPORT
    path.write_text(render_report(scored, choices, hmm_record), encoding="utf-8")
    on_strict = scored[scored["rule"] == "strict"]
    chart(dy.paired(on_strict), dy.paired(on_strict, base="fixed"), out / CHART.name if check else CHART)
    print(f"wrote {path} and {CHART.name}.png/.svg")


# ---------------------------------------------------------------- the runs

def select_all(out: Path) -> None:
    p, pass1_rows, stats = pool(), pd.read_parquet(out / PASS1.name), load_stats(out)
    p = p[p["game_id"].isin(pass1_rows["game_id"])]
    choices, tables = [], {}
    for month in test_months(p):
        for family in ("fixed", "sv", *REGIME_FAMILIES):
            pick = select(pass1_rows, p, family, month)
            choices.append({"family": family, "month": str(month), **pick,
                            **{k: v for k, v in setting(family, pick["setting_id"]).items() if k != "id"}})
        tables[str(month)] = opt_table(stats, month)
    table = pd.DataFrame(choices)
    table.to_csv(out / CHOICES.name, index=False)
    np.savez(out / TABLES.name, **tables)
    show = table.assign(pick=[describe(r.family, r.setting_id) + ("*" if r.fallback else "")
                              for r in table.itertuples()])
    print(show.pivot(index="month", columns="family", values="pick").to_string())
    print("(fixed: b; sv: b/k; reg_vol: calm/normal/jumpy; hmm: calm/jumpy/toxic; reg_tox: normal/toxic;"
          " * = fallback to the locked setting)")
    print("OPT: share of states that post nothing, by month:",
          {m: round(float((t == 0).mean()), 2) for m, t in tables.items()})


def pass1(workers: int, out: Path, n: int | None = None) -> None:
    p = pool()
    if n:
        p = p.groupby("set", group_keys=False).head(n)
    hmm = fit_hmm(p[p["date"] < BURN_IN_END], workers, out)
    rows, stats, failures = run_pass1(p, hmm, workers)
    pd.DataFrame(rows, columns=ROW_COLUMNS).to_parquet(out / PASS1.name)
    np.savez(out / STATS.name, **{f"{part}_{m}": a for m, arrays in stats.items()
                                  for part, a in zip(("value", "fills", "seconds"), arrays)})
    (out / SETTINGS.name).write_text(json.dumps(GRID))
    pd.DataFrame(failures, columns=["game_id", "error"]).to_csv(out / "pass1_failures.csv", index=False)
    print(f"pass 1: {len({r[0] for r in rows})} games, {len(rows):,} rows; {len(failures)} failed")
    if failures:
        print(pd.Series([f["error"].split(":")[0] + ": " + f["error"].split(":")[-1].strip() for f in failures])
              .value_counts().to_string())


# ---------------------------------------------------------------- tests

def _fake_games_with_one_bad() -> pd.DataFrame:
    """Two made-up games cached in a temp folder; "g_bad" has no trade before tip-off."""
    folder = Path(tempfile.mkdtemp())
    for gid in ("g_good", "g_bad"):
        plays, trades = bt._game(bt.FLAT, noise=0.05)
        if gid == "g_bad":
            trades = trades[trades["time"] >= plays["time"].min()]
        plays.to_parquet(folder / f"{gid}_plays.parquet")
        trades.to_parquet(folder / f"{gid}_trades.parquet")
    return pd.DataFrame({"game_id": ["g_good", "g_bad"], "ticker": "T", "home_won": 1,
                         "date": pd.Timestamp("2025-10-01"), "set": "train", "folder": str(folder)})


def _tiny_hmm() -> rg.HMM:
    return rg.HMM(rg.PI0, rg.A0, rg.B0, 0.0, 0)


def test_pool():
    p = pool()
    assert set(p["set"]) == {"train", "heldout", "season"} and not p["game_id"].duplicated().any()
    assert p["date"].is_monotonic_increasing and (p["date"] < BURN_IN_END).sum() == 160


def test_settings():
    s = settings()
    assert [len(s[k]) for k in ("fixed", "sv", "reg_vol", "reg_tox", "hmm")] == [5, 30, 216, 36, 216]
    assert all(d["k"] == 0 for d in s["fixed"])
    assert all(setting("fixed", d["id"]) == d for d in s["fixed"])
    assert len([d for d in s["reg_vol"] if d["b0"] == d["b1"] == d["b2"] == 0.6]) == 1


def test_pass1_skips_bad_game():
    games = _fake_games_with_one_bad()
    try:
        rows, stats, failures = run_pass1(games, _tiny_hmm(), workers=1)
    finally:
        shutil.rmtree(games["folder"].iloc[0], ignore_errors=True)
    assert len(failures) == 1 and "no Kalshi trade before tip-off" in failures[0]["error"], failures
    assert {r[0] for r in rows} == {"g_good"}
    assert len(rows) == 2 + 30 + 216 + 36 + 216
    assert set(stats) == {"2025-10"}


def _toy_pass1(best_has_few_fills: bool = False, all_few_fills: bool = False):
    """Learning games g1, g2 (Oct 2025) and test-month games g3, g4 (Nov 2025); sv settings 0-2.
    In Oct setting 0 earns most; setting 1 earns most only in Nov (a look-ahead trap)."""
    p = pd.DataFrame({"game_id": ["g1", "g2", "g3", "g4"],
                      "date": pd.to_datetime(["2025-10-10", "2025-10-20", "2025-11-02", "2025-11-09"])})
    pnl = {0: (1.0, 1.0, 0.0, 0.0), 1: (0.0, 0.0, 5.0, 5.0), 2: (-1.0, -1.0, 0.0, 0.0)}
    fills = {0: 10, 1: 10, 2: 10}
    if best_has_few_fills:
        pnl[2], fills[2] = (3.0, 3.0, 0.0, 0.0), 3
    if all_few_fills:
        fills = {0: 3, 1: 3, 2: 3}
    rows = [(g, "sv", sid, "strict", pnl[sid][i], fills[sid], 10.0, 1.0)
            for sid in pnl for i, g in enumerate(p["game_id"])]
    return p, pd.DataFrame(rows, columns=ROW_COLUMNS)


def test_test_months():
    assert [str(m) for m in test_months(pool())] == [
        "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
        "2026-10", "2026-11", "2026-12"]


def test_select_no_lookahead():
    p, pass1 = _toy_pass1()
    pick = select(pass1, p, "sv", pd.Period("2025-11"))
    assert pick["setting_id"] == 0 and pick["learn_max_date"] < "2025-11-01" and pick["learn_games"] == 2


def test_select_min_fills():
    p, pass1 = _toy_pass1(best_has_few_fills=True)
    assert select(pass1, p, "sv", pd.Period("2025-11"))["setting_id"] == 0


def test_select_fallback():
    p, pass1 = _toy_pass1(all_few_fills=True)
    pick = select(pass1, p, "sv", pd.Period("2025-11"))
    chosen = setting("sv", pick["setting_id"])
    assert pick["fallback"] and chosen["b"] == 0.6 and chosen["k"] == 0.0
    p, pass1 = _toy_pass1()
    assert not select(pass1, p, "sv", pd.Period("2025-11"))["fallback"]


def _toy_scored(one_rule_never_fills: bool = False) -> pd.DataFrame:
    """Two games in each set; baseline, fixed and reg_vol under both fill rules."""
    rng = np.random.default_rng(0)
    rows = []
    for i, part in enumerate(np.repeat(["train", "heldout", "season"], 2)):
        for name in ("baseline", "fixed", "reg_vol"):
            for rule in bt.RULES:
                none = one_rule_never_fills and name == "reg_vol"
                rows.append({"game_id": f"g{i}", "rule_name": name, "rule": rule, "set": part, "month": "2025-11",
                             "pnl_dollars": 0.0 if none else float(rng.normal()), "fills": 0 if none else 5,
                             "contracts": 0.0 if none else 50.0, "markout_cents": np.nan if none else 0.5})
    return pd.DataFrame(rows)


def _toy_choices() -> pd.DataFrame:
    return pd.DataFrame([{"family": f, "month": "2025-11", "setting_id": _base_like(f), "fallback": False,
                          "learn_games": 2} for f in ("fixed", "sv", *REGIME_FAMILIES)])


def _toy_hmm_record() -> dict:
    return {"states": STATES, "pi": rg.PI0.tolist(), "A": rg.A0.tolist(), "B": rg.B0.tolist(), "loglik": -1.0,
            "iters": 3, "games": 160, "failed": 0, "share_of_seconds": [0.5, 0.3, 0.2]}


def test_summary_zero_fill_rule():
    t = summary(_toy_scored(one_rule_never_fills=True), "strict")
    assert t.loc["reg_vol", "fills"] == 0 and np.isnan(t.loc["reg_vol", "markout_cents"])
    assert np.isfinite(t.loc["reg_vol", "vs_baseline"])


def test_summary_by_set():
    t = summary(_toy_scored(), "strict", by="set")
    assert set(t.index.get_level_values("set")) == {"train", "heldout", "season"}


def test_report_caveats():
    text = render_report(_toy_scored(), _toy_choices(), _toy_hmm_record())
    for line in CAVEATS:
        assert line.format(hmm_games=160) in text
    assert "on the 150 burn-in games that loaded" in render_report(
        _toy_scored(), _toy_choices(), _toy_hmm_record() | {"games": 150})
    assert "## 1." in text and "## 5." in text
    assert "### Compared with just widening the spread" in text and "| Wider fixed spread (C) |" in text


def test_takeaway():
    idx = ["baseline", "fixed", "reg_vol"]
    t = pd.DataFrame({"games": 100, "vs_baseline": [0, 1.6, 1.9], "vs_baseline_ci95": [0, .3, .4]}, index=idx)
    f = pd.DataFrame({"games": 100, "vs_baseline": [-1.6, 0, .3], "vs_baseline_ci95": [.3, 0, .32]}, index=idx)
    assert takeaway(t, f) == ("Every rule beats our current rule, by $1.60–1.90 a game over 100 walk-forward games; "
                              "the best dynamic rule (Volatility regimes) adds +$0.30 ± 0.32 over a plain wider spread")
    t["vs_baseline_ci95"] = [0, 2, 2]
    assert takeaway(t, f) == "No dynamic rule beats our current rule by more than chance over 100 walk-forward games"


TESTS = [test_takeaway, test_pool, test_settings, test_pass1_skips_bad_game, test_test_months, test_select_no_lookahead,
         test_select_min_fills, test_select_fallback, test_summary_zero_fill_rule, test_summary_by_set,
         test_report_caveats]


def run_unit_tests() -> None:
    for t in TESTS:
        t()
    print(f"unit tests (walkforward): all {len(TESTS)} pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for stage in ("pass1", "select", "pass2", "report"):
        parser.add_argument(f"--{stage}", action="store_true")
    parser.add_argument("--games", type=int, default=None, help="first N games of each set, into walkforward/check")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    out = OUT / "check" if args.games else OUT
    out.mkdir(parents=True, exist_ok=True)
    if not any((args.pass1, args.select, args.pass2, args.report)):
        run_unit_tests()
    if args.pass1:
        pass1(args.workers, out, args.games)
    if args.select:
        select_all(out)
    if args.pass2:
        pass2(args.workers, out)
    if args.report:
        report(out)
