"""Step 5 of Backtest_Plan.md: tune the quoting rule on the training games only.

Run:  uv run python src/tune.py              # the sweep (parallel), summary, lock the pick
      uv run python src/tune.py --games 40   # quick check on the first 40 games (no lock)
      uv run python src/tune.py --saved      # summarize the saved sweep again

Every setting in GRID runs at the measured feed delay (12.9 s) under the conservative
("strict") fill rule, the headline. The FINALISTS best, the explainer's default and the
baseline are then rerun under the optimistic ("touch") rule as an upper bound. The pick is
the highest mean strict profit per game, written to LOCKED_PATH for the one held-out run.

Held-out games are never read here. Two checks on overfitting the training games: profit in
the earlier and later halves of the training games (by date), and how well the settings'
ranks agree between the halves.
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import batch_compare as bc
import lead_lag as ll
from backtest_batch import TRAIN_DIR, _cache_game
from quoting import Params

DELAY = bt.DELAYS[-1]  # 12.9 s, the free feed we have
GRID = {
    "w": (0.0, 0.1, 0.2, 0.4),                                # model weight in the center
    "b": (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5),       # width per cent of sensitivity
    "jump": (2.0, 3.0, 5.0),                                   # guard trip, cents in 2 s
    "cooldown": (10.0, 15.0, 20.0),                            # guard pause, seconds
    "stale_jump": (None, 1.0),  # model stale after: the guard's jump / any 1c move
}
KNOBS = list(GRID)
DEFAULT = Params()                       # the explainer's starting guesses
FINALISTS = 10                           # top strict settings rerun under "touch"
MIN_FILLS = 15                           # a pick must still make markets: fills per game
RESULTS_PATH = bc.PROCESSED / "tune_train.parquet"         # one row per game x setting x rule
CHECK_PATH = bc.PROCESSED / "tune_train_check.parquet"     # --games runs
LOCKED_PATH = bc.PROCESSED / "tuned_params.json"           # what the held-out run uses


def name(params: Params) -> str:
    """A setting's label, e.g. 'w=0.2 b=0.3 J=3 T=15 stale=J'."""
    stale = "J" if params.stale_jump is None else f"{params.stale_jump:g}"
    return (f"w={params.w:g} b={params.b:g} J={params.jump:g} T={params.cooldown:g} "
            f"stale={stale}")


def settings() -> list[Params]:
    """Every GRID combination, plus the baseline. With w = 0 the model is unused, so its
    staleness doesn't matter: only one stale_jump there."""
    grid = [Params(w=w, b=b, jump=j, cooldown=t, stale_jump=s)
            for w in GRID["w"] for b in GRID["b"] for j in GRID["jump"]
            for t in GRID["cooldown"] for s in GRID["stale_jump"]
            if not (w == 0 and s is not None)]
    return grid + [bt.BASELINE]


def from_row(row: pd.Series) -> Params:
    """The Params behind a results or summary row (stale_jump NaN -> None)."""
    stale = row["stale_jump"]
    return Params(w=float(row["w"]), b=float(row["b"]), jump=float(row["jump"]),
                  cooldown=float(row["cooldown"]),
                  stale_jump=None if pd.isna(stale) else float(stale))


def run_game_grid(plays: pd.DataFrame, trades: pd.DataFrame, home_won: int,
                  grid: list[Params], rule: str) -> pd.DataFrame:
    """One game under every setting: setting, the knobs, rule and backtest.score's columns.
    Same as backtest.run_game per setting, but each per-second frame is built once and
    shared by the settings that see the same frame (it depends only on the detectors)."""
    frames: dict[tuple, pd.DataFrame] = {}
    rows = []
    for params in grid:
        key = (params.jump, params.lookback, params.stale_jump, params.sigma)
        if key not in frames:
            frames[key] = bt.game_seconds(plays, trades, DELAY, params)
        frame = frames[key]
        fills = bt.simulate(frame, trades, params, rule)
        rows.append({"setting": name(params), **{k: getattr(params, k) for k in KNOBS},
                     "rule": rule, **bt.score(fills, frame["p_market"].to_numpy(), home_won)})
    return pd.DataFrame(rows)


def _one_game(job: tuple) -> pd.DataFrame:
    """A worker's job: one cached game (never downloads) under every setting."""
    row, folder, grid, rule = job
    plays, trades = ll.load_game(row["game_id"], row["ticker"], allowed=False, folder=folder)
    return run_game_grid(plays, trades, int(row["home_won"]), grid, rule).assign(
        game_id=row["game_id"], date=row["date"])


def collect(games: pd.DataFrame, folder: Path, grid: list[Params], rule: str,
            workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """run_game_grid for every game cached in folder, over `workers` processes
    -> (results, failed games with the reason)."""
    jobs = [(row, folder, grid, rule) for row in games.to_dict("records")]
    tables, failures = [], []

    def record(row: dict, job_result) -> None:
        try:
            tables.append(job_result())
        except Exception as error:
            failures.append({"game_id": row["game_id"], "error": f"{type(error).__name__}: {error}"})
        done = len(tables) + len(failures)
        if done % 25 == 0 or done == len(jobs):
            print(f"  {rule}: {done}/{len(jobs)} games ({len(failures)} failed)", flush=True)

    if workers <= 1:
        for job in jobs:
            record(job[0], lambda job=job: _one_game(job))
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_one_game, job): job[0] for job in jobs}
            for future in as_completed(futures):
                record(futures[future], future.result)
    results = (pd.concat(tables, ignore_index=True).sort_values(["game_id", "setting"], kind="stable")
               .reset_index(drop=True) if tables else pd.DataFrame())
    return results, pd.DataFrame(failures, columns=["game_id", "error"])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per rule and setting, best mean profit first: games, profit per game ($) with its 95%
    interval, the same paired game by game with the default and the baseline, profit in the
    earlier / later half of the games by date, fills per game, contract-weighted markout,
    mean drawdown. Only games where both references ran are kept."""
    keys = ["game_id", "rule"]

    def reference(params: Params, column: str) -> pd.DataFrame:
        rows = results[results["setting"] == name(params)]
        return rows[keys + ["pnl_dollars"]].rename(columns={"pnl_dollars": column})

    paired = (results.merge(reference(DEFAULT, "pnl_default"), on=keys)
              .merge(reference(bt.BASELINE, "pnl_base"), on=keys))
    game_dates = paired.drop_duplicates("game_id")["date"].sort_values()
    cut = game_dates.iloc[(len(game_dates) - 1) // 2]  # the middle game's date
    early = paired["date"] <= cut
    paired = paired.assign(
        vs_default=paired["pnl_dollars"] - paired["pnl_default"],
        vs_baseline=paired["pnl_dollars"] - paired["pnl_base"],
        pnl_early=paired["pnl_dollars"].where(early), pnl_late=paired["pnl_dollars"].where(~early),
        markout_x=paired["markout_cents"].fillna(0) * paired["contracts"])
    table = paired.groupby(["rule", "setting"]).agg(
        **{k: (k, "first") for k in KNOBS},
        games=("game_id", "nunique"), pnl=("pnl_dollars", "mean"), pnl_sd=("pnl_dollars", "std"),
        vs_default=("vs_default", "mean"), default_sd=("vs_default", "std"),
        vs_baseline=("vs_baseline", "mean"), base_sd=("vs_baseline", "std"),
        pnl_early=("pnl_early", "mean"), pnl_late=("pnl_late", "mean"),
        fills=("fills", "mean"), contracts=("contracts", "sum"), markout_x=("markout_x", "sum"),
        drawdown=("drawdown_dollars", "mean"))
    root_n = np.sqrt(table["games"])
    table = table.assign(pnl_ci95=1.96 * table["pnl_sd"] / root_n,
                         vs_default_ci95=1.96 * table["default_sd"] / root_n,
                         vs_baseline_ci95=1.96 * table["base_sd"] / root_n,
                         markout_cents=table["markout_x"] / table["contracts"].replace(0, np.nan))
    table = table.drop(columns=["pnl_sd", "default_sd", "base_sd", "markout_x", "contracts"])
    return table.reset_index().sort_values(["rule", "pnl"], ascending=[True, False],
                                           kind="stable").reset_index(drop=True)


def split_agreement(summary: pd.DataFrame, rule: str = "strict") -> float:
    """Rank correlation of the settings' profits in the earlier vs later half of the games:
    near 1, the ranking is real; near 0, the pick is luck on these games."""
    rows = summary[summary["rule"] == rule]
    return float(rows["pnl_early"].rank().corr(rows["pnl_late"].rank()))


def marginals(summary: pd.DataFrame, rule: str = "strict") -> dict[str, pd.DataFrame]:
    """For each knob: the mean and the best profit per game over the settings with each value."""
    rows = summary[(summary["rule"] == rule) & (summary["setting"] != name(bt.BASELINE))]
    return {k: rows.assign(**{k: rows[k].fillna(-1) if k == "stale_jump" else rows[k]})
            .groupby(k)["pnl"].agg(["mean", "max"]).rename(index={-1: "= jump"}) for k in KNOBS}


def eligible(summary: pd.DataFrame, min_fills: float = MIN_FILLS) -> pd.DataFrame:
    """Strict-rule settings that still trade: at least min_fills fills per game on average.
    Without a floor, conservative fills reward quoting so wide that almost nothing fills."""
    strict = summary[summary["rule"] == "strict"]
    return strict[strict["fills"] >= min_fills]


def pick(summary: pd.DataFrame, min_fills: float = MIN_FILLS) -> pd.Series:
    """The chosen setting: the highest mean strict profit per game among eligible ones."""
    rows = eligible(summary, min_fills)
    if rows.empty:
        raise ValueError(f"no setting averages {min_fills} fills per game")
    return rows.iloc[0]


def lock(row: pd.Series, path: Path = LOCKED_PATH) -> None:
    """Write the pick, with its training numbers, for the held-out run (load_locked)."""
    record = {
        "params": asdict(from_row(row)),
        "setting": row["setting"],
        "chosen_by": f"highest mean profit per game with at least {MIN_FILLS} fills per game, "
                     f"strict fills, feed delay {DELAY:g} s, training games only",
        "min_fills": MIN_FILLS,
        "locked_on": date.today().isoformat(),
        "train": {k: float(row[k]) for k in ["games", "pnl", "pnl_ci95", "vs_default",
                                              "vs_default_ci95", "vs_baseline",
                                              "vs_baseline_ci95", "fills", "markout_cents"]},
    }
    path.write_text(json.dumps(record, indent=2) + "\n")


def load_locked(path: Path = LOCKED_PATH) -> Params:
    """The locked Params (for the held-out run)."""
    saved = json.loads(path.read_text())["params"]
    return Params(**{f.name: saved[f.name] for f in fields(Params) if f.name in saved})


def report(summary: pd.DataFrame, top: int = 15) -> None:
    columns = ["setting", "games", "pnl", "pnl_ci95", "vs_default", "vs_default_ci95",
               "vs_baseline", "vs_baseline_ci95", "pnl_early", "pnl_late", "fills",
               "markout_cents", "drawdown"]
    strict = summary[summary["rule"] == "strict"].reset_index(drop=True)
    references = strict[strict["setting"].isin([name(DEFAULT), name(bt.BASELINE)])]
    trading = eligible(summary)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"\nstrict fills, delay {DELAY:g} s: top {top} of the {len(trading)} settings with "
              f">= {MIN_FILLS} fills per game ({len(strict)} in all; profit and differences "
              "in $ per game)")
        print(trading[columns].head(top).round(2).to_string())
        print(f"\nfor comparison, the top {top // 3} with no fill floor:")
        print(strict[columns].head(top // 3).round(2).to_string())
        print("\ndefault and baseline (rank = row above):")
        print(references[columns].round(2).to_string())
        for k, table in marginals(summary).items():
            print(f"\n{k}: mean / best profit per game over the other knobs")
            print(table.round(2).T.to_string())
        touch = summary[summary["rule"] == "touch"]
        if not touch.empty:
            print("\noptimistic ('touch') fills, the finalists:")
            print(touch[columns].round(2).to_string(index=False))
    rows = trading.set_index("setting")  # ranks among the settings that could be picked
    best = pick(summary)["setting"]
    print(f"\nrank agreement, earlier vs later half of the games: {split_agreement(summary):.2f}")
    print(f"the pick ranks {int(rows['pnl_early'].rank(ascending=False)[best])} in the earlier "
          f"half and {int(rows['pnl_late'].rank(ascending=False)[best])} in the later half")


# ---------------------------------------------------------------- unit tests

def test_settings() -> None:
    grid = settings()
    assert len(grid) == 4 * 9 * 3 * 3 * 2 - 9 * 3 * 3 + 1 == len(set(grid)) == 568
    assert DEFAULT in grid and bt.BASELINE in grid
    assert not any(p.w == 0 and p.stale_jump is not None for p in grid)
    assert len({name(p) for p in grid}) == len(grid)
    assert name(DEFAULT) == "w=0.2 b=0.3 J=3 T=15 stale=J"


def test_run_game_grid() -> None:
    # the shared frames give exactly what backtest.run_game gives for each setting, on a game
    # whose slide trips the guard and makes the model stale
    plays, trades = bt._game(bt.SLIDE, noise=0.05)
    grid = [DEFAULT, bt.BASELINE, Params(stale_jump=1.0), Params(jump=5, w=0.4)]
    rows = run_game_grid(plays, trades, 0, grid, "strict").set_index("setting")
    for params in grid:
        expected = bt.run_game(plays, trades, 0, params, DELAY, "strict")
        assert rows.loc[name(params), list(expected)].to_dict() == expected
        assert from_row(rows.loc[name(params)]) == params
    flat = run_game_grid(*bt._game(bt.FLAT, noise=0.05), 1, [DEFAULT, bt.BASELINE], "strict")
    assert np.allclose(flat["pnl_dollars"], [179.70, 59.90])  # as in backtest_batch's test


def test_collect() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        for g in ("g1", "g2"):
            _cache_game(tmp, g, path=bt.FLAT, noise=0.05)
        games = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "ticker": "T", "home_won": 1,
                              "date": pd.Timestamp("2026-01-01")})
        with contextlib.redirect_stdout(io.StringIO()):
            serial, failures = collect(games, tmp, [DEFAULT], "strict", workers=1)
            parallel, _ = collect(games, tmp, [DEFAULT], "strict", workers=2)
        assert serial.equals(parallel) and serial["game_id"].tolist() == ["g1", "g2"]
        assert failures["game_id"].tolist() == ["g3"] and "not downloaded" in failures["error"].item()
    finally:
        shutil.rmtree(tmp)


def _results(pnls: dict[str, list[float]], rule: str = "strict",
             fills: dict[str, int] | None = None) -> pd.DataFrame:
    """Made-up results: setting name -> profit in games a, b (Jan 1), c, d (Jan 2);
    20 fills per game unless `fills` says otherwise."""
    grid = {name(p): p for p in settings() + [Params(b=1.0), Params(w=0.4, stale_jump=1.0)]}
    return pd.DataFrame([{"setting": s, **{k: getattr(grid[s], k) for k in KNOBS}, "rule": rule,
                          "game_id": g, "date": pd.Timestamp(d), "pnl_dollars": pnl,
                          "fills": (fills or {}).get(s, 20), "contracts": 10.0, "markout_cents": -1.0,
                          "drawdown_dollars": 1.0}
                         for s, values in pnls.items()
                         for g, d, pnl in zip("abcd", ["2026-01-01"] * 2 + ["2026-01-02"] * 2, values)])


def test_summarize() -> None:
    wide, model = name(Params(b=1.0)), name(Params(w=0.4))
    results = _results({name(DEFAULT): [-10, -10, -10, -10], name(bt.BASELINE): [-50, -50, -50, -50],
                        wide: [-2, -4, -6, -8], model: [-20, -2, -3, -5]}, fills={wide: 2})
    table = summarize(results).set_index("setting")
    assert list(table.index[:2]) == [wide, model]             # best first
    row = table.loc[wide]
    assert row["pnl"] == -5 and row["vs_default"] == 5 and row["vs_baseline"] == 45
    assert row["pnl_early"] == -3 and row["pnl_late"] == -7 and row["games"] == 4
    # paired: differences 8, 6, 4, 2 -> sd 2.58, 1.96 * 2.58 / 2
    assert np.isclose(row["vs_default_ci95"], 1.96 * np.std([8, 6, 4, 2], ddof=1) / 2)
    assert table.loc[name(DEFAULT), "vs_default"] == 0 and row["markout_cents"] == -1
    # wide is best but trades too little: the pick is the best with MIN_FILLS a game
    assert pick(summarize(results))["setting"] == model
    assert pick(summarize(results), min_fills=0)["setting"] == wide
    assert wide not in eligible(summarize(results))["setting"].tolist()
    too_quiet = _results({name(DEFAULT): [0] * 4, name(bt.BASELINE): [0] * 4},
                         fills={name(DEFAULT): 2, name(bt.BASELINE): 2})
    assert bc.lp.g6._raises(ValueError, pick, summarize(too_quiet))
    # ranks (baseline, default, model, wide): earlier half 1, 3, 2, 4; later half 1, 2, 4, 3
    # -> squared rank differences 6 -> Spearman 1 - 6 * 6 / (4 * 15) = 0.4
    assert np.isclose(split_agreement(summarize(results)), 0.4)
    assert marginals(summarize(results))["b"].loc[1.0, "max"] == -5


def test_lock() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        for params in (Params(b=1.0), Params(w=0.4, stale_jump=1.0)):
            results = _results({name(DEFAULT): [0] * 4, name(bt.BASELINE): [0] * 4,
                                name(params): [5] * 4})
            lock(pick(summarize(results)), tmp / "locked.json")
            assert load_locked(tmp / "locked.json") == params
        record = json.loads((tmp / "locked.json").read_text())
        assert record["train"]["pnl"] == 5 and record["min_fills"] == MIN_FILLS
    finally:
        shutil.rmtree(tmp)


TESTS = [test_settings, test_run_game_grid, test_collect, test_summarize, test_lock]


def run_unit_tests() -> None:
    for test in TESTS:
        test()
    print(f"unit tests (tune): all {len(TESTS)} pass")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the quoting rule on the training games.")
    parser.add_argument("--games", type=int, help="only the first N training games (no lock)")
    parser.add_argument("--saved", action="store_true", help="summarize the saved sweep again")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="processes (default: all cores but 2)")
    args = parser.parse_args()

    bt.run_unit_tests()
    run_unit_tests()
    games = bc.build_game_list()  # the training list; the held-out list is never loaded here
    full = args.games is None
    path = RESULTS_PATH if full else CHECK_PATH
    if not args.saved:
        games = games if full else games.head(args.games)
        grid = settings()
        print(f"{len(grid)} settings x {len(games)} training games, delay {DELAY:g} s, "
              f"{args.workers} workers")
        strict, failures = collect(games, TRAIN_DIR, grid, "strict", args.workers)
        top = eligible(summarize(strict))["setting"].head(FINALISTS).tolist()
        finalists = [p for p in grid if name(p) in top] + [DEFAULT, bt.BASELINE]
        touch, _ = collect(games, TRAIN_DIR, list(dict.fromkeys(finalists)), "touch", args.workers)
        results = pd.concat([strict, touch], ignore_index=True)
        results.to_parquet(path)
        print(f"saved {path} ({results['game_id'].nunique()} games, {len(results):,} rows)")
        if not failures.empty:
            print(f"{len(failures)} games failed:\n{failures['error'].value_counts().to_string()}")
    summary = summarize(pd.read_parquet(path))
    report(summary)
    if full:
        lock(pick(summary))
        print(f"\nlocked {pick(summary)['setting']} -> {LOCKED_PATH}")
    else:
        print("\n(a check on a subset: nothing locked)")


if __name__ == "__main__":
    main()
