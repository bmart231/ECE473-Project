"""Step 6 of Backtest_Plan.md: the one held-out run (H3) of the locked settings.

Run:  uv run python src/heldout.py                  # says what it would do, runs nothing
      uv run python src/heldout.py --confirm        # THE run: once, on Feb - Jun 2026
      uv run python src/heldout.py --saved          # summarize the saved run again
      uv run python src/heldout.py --dry-run 20     # the same pipeline on 20 TRAINING games

The settings are fixed before any held-out game is read: the locked pick from tune.py
(tuned_params.json), the explainer's default and the baseline, each at every feed delay
under both fill rules. The headline (H3) is the locked setting minus the baseline, paired
game by game, strict fills, 12.9 s delay: supported if its 95% interval is above zero.

Run it once. The run writes RESULTS_PATH and RECORD_PATH (with a hash of the locked file);
while either exists the script refuses to run again. Changing settings after seeing these
numbers and rerunning would make the test meaningless, so rerunning means deleting the
files by hand and saying so in the report.
"""

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import backtest_batch as bb
import batch_compare as bc
from downloads import _raises
from quoting import Params
from tune import DEFAULT, LOCKED_PATH, load_locked

RESULTS_PATH = bc.PROCESSED / "heldout_results.parquet"  # one row per game x setting x delay x rule
RECORD_PATH = bc.PROCESSED / "heldout_run.json"          # when, with what, and the headline
DRY_PATH = bc.PROCESSED / "heldout_dryrun.parquet"       # --dry-run, on training games
HEADLINE = {"setting": "locked", "delay": bt.DELAYS[-1], "rule": "strict"}
LABELS = ["setting", "delay", "rule"]


def settings(locked: Params) -> list[tuple[dict, Params]]:
    """The fixed comparison: locked, default and baseline at every delay (labels, params)."""
    named = {"locked": locked, "default": DEFAULT, "baseline": bt.BASELINE}
    return [({"setting": s, "delay": d}, p) for s, p in named.items() for d in bt.DELAYS]


def summarize(results: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Per setting, delay and rule (and the `by` columns): games, profit per game ($) and 95%
    interval, the same paired with the baseline and with the default on each game, fills per
    game, contract-weighted markout (cents), mean drawdown ($)."""
    by = by or []
    keys = ["game_id", "delay", "rule", *by]

    def reference(setting: str, column: str) -> pd.DataFrame:
        rows = results[results["setting"] == setting]
        return rows[keys + ["pnl_dollars"]].rename(columns={"pnl_dollars": column})

    paired = (results.merge(reference("baseline", "pnl_base"), on=keys)
              .merge(reference("default", "pnl_default"), on=keys))
    paired = paired.assign(vs_baseline=paired["pnl_dollars"] - paired["pnl_base"],
                           vs_default=paired["pnl_dollars"] - paired["pnl_default"],
                           markout_x=paired["markout_cents"].fillna(0) * paired["contracts"])
    table = paired.groupby(LABELS + by).agg(
        games=("game_id", "nunique"), pnl=("pnl_dollars", "mean"), pnl_sd=("pnl_dollars", "std"),
        vs_baseline=("vs_baseline", "mean"), base_sd=("vs_baseline", "std"),
        vs_default=("vs_default", "mean"), default_sd=("vs_default", "std"),
        fills=("fills", "mean"), contracts=("contracts", "sum"), markout_x=("markout_x", "sum"),
        drawdown=("drawdown_dollars", "mean"))
    root_n = np.sqrt(table["games"])
    return table.assign(pnl_ci95=1.96 * table["pnl_sd"] / root_n,
                        vs_baseline_ci95=1.96 * table["base_sd"] / root_n,
                        vs_default_ci95=1.96 * table["default_sd"] / root_n,
                        markout_cents=table["markout_x"] / table["contracts"].replace(0, np.nan)
                        ).drop(columns=["pnl_sd", "base_sd", "default_sd", "markout_x", "contracts"])


def by_segment(results: pd.DataFrame) -> pd.DataFrame:
    """summarize() per quarter (q1..q4, ot), from backtest.breakdown's columns. Per game
    means are over the games that had the segment (overtime: only overtime games)."""
    parts = [results[["game_id", *LABELS]].assign(
        segment=s, pnl_dollars=results[f"pnl_{s}"], fills=results[f"fills_{s}"],
        contracts=results[f"contracts_{s}"], markout_cents=results[f"markout_cents_{s}"],
        drawdown_dollars=np.nan) for s in bt.SEGMENTS]
    return summarize(pd.concat(parts, ignore_index=True).dropna(subset=["pnl_dollars"]),
                     by=["segment"])


def by_game_type(results: pd.DataFrame) -> pd.DataFrame:
    """summarize() for close games (backtest.close_game) and the rest ("lopsided")."""
    kind = np.where(results["close"].astype(bool), "close", "lopsided")
    return summarize(results.assign(game_type=kind), by=["game_type"])


def h3(summary: pd.DataFrame) -> dict:
    """The headline: locked minus baseline (strict, 12.9 s), its interval and the verdict."""
    row = summary.loc[tuple(HEADLINE[k] for k in LABELS)]
    diff, ci = float(row["vs_baseline"]), float(row["vs_baseline_ci95"])
    return {"games": int(row["games"]), "pnl": float(row["pnl"]), "pnl_ci95": float(row["pnl_ci95"]),
            "vs_baseline": diff, "vs_baseline_ci95": ci, "low": diff - ci, "high": diff + ci,
            "supported": bool(diff - ci > 0)}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_fresh(results_path: Path, record_path: Path) -> None:
    """Refuse a second held-out run."""
    done = [p for p in (results_path, record_path) if p.exists()]
    if done:
        raise RuntimeError(f"the held-out run already happened ({', '.join(map(str, done))}). "
                           "Use --saved to see it. Rerunning invalidates the test.")


def run(games: pd.DataFrame, folder: Path, locked: Params, results_path: Path,
        record_path: Path | None = None, locked_path: Path | None = None
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every game cached in folder under settings(locked); saves the results and, for the
    real run (record_path given), the record. Returns (summary, failed games)."""
    if record_path is not None:
        check_fresh(results_path, record_path)
    results, failures = bb.collect(games, folder, settings(locked), detail=True)
    results.to_parquet(results_path)
    summary = summarize(results)
    if record_path is not None:
        record = {"ran_at": datetime.now().isoformat(timespec="seconds"),
                  "games": int(results["game_id"].nunique()), "failed": len(failures),
                  "failures": failures["error"].value_counts().to_dict(),
                  "locked_params": {k: getattr(locked, k) for k in Params.__dataclass_fields__},
                  "locked_file": None if locked_path is None else str(locked_path),
                  "locked_sha256": None if locked_path is None else sha256(locked_path),
                  "h3": h3(summary)}
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    return summary, failures


def report(summary: pd.DataFrame, results: pd.DataFrame | None = None) -> None:
    """The full table, the breakdowns at the headline delay (if results given), then H3."""
    short = ["games", "pnl", "pnl_ci95", "vs_baseline", "vs_baseline_ci95", "fills", "markout_cents"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(2).to_string())
        if results is not None:
            for title, table in [("by quarter", by_segment(results)),
                                 ("close (within 5 in the last 5 min) vs lopsided games",
                                  by_game_type(results))]:
                print(f"\n{title}, feed delay {HEADLINE['delay']:g} s ($ per game):")
                print(table.xs(HEADLINE["delay"], level="delay")[short].round(2).to_string())
    result = h3(summary)
    verdict = "SUPPORTED" if result["supported"] else "NOT supported"
    print(f"\nH3 ({result['games']} games, strict fills, {HEADLINE['delay']:g} s delay): locked "
          f"minus baseline = ${result['vs_baseline']:+.2f} per game, 95% CI "
          f"[{result['low']:+.2f}, {result['high']:+.2f}] -> {verdict}")
    print(f"locked setting's own profit: ${result['pnl']:+.2f} +- {result['pnl_ci95']:.2f} per game")


# ---------------------------------------------------------------- unit tests

def test_settings() -> None:
    grid = settings(Params(b=0.6))
    assert len(grid) == 3 * len(bt.DELAYS)
    by_label = {(labels["setting"], labels["delay"]): p for labels, p in grid}
    assert by_label[("locked", 12.9)] == Params(b=0.6) and by_label[("baseline", 0.0)] == bt.BASELINE
    assert by_label[("default", 3.0)] == DEFAULT


def _rows(pnls: dict[str, list[float]]) -> pd.DataFrame:
    """Made-up results at the headline delay and rule: setting -> profit in games a, b, c."""
    return pd.DataFrame([{"setting": s, "delay": 12.9, "rule": "strict", "game_id": g,
                          "pnl_dollars": pnl, "fills": 20, "contracts": 10.0,
                          "markout_cents": -1.0, "drawdown_dollars": 1.0}
                         for s, values in pnls.items() for g, pnl in zip("abc", values)])


def test_summarize_h3() -> None:
    table = summarize(_rows({"baseline": [-50, -40, -60], "default": [-10, -10, -10],
                             "locked": [-1, 0, 1]}))
    row = table.loc[("locked", 12.9, "strict")]
    assert row["pnl"] == 0 and row["vs_baseline"] == 50 and row["vs_default"] == 10
    assert np.isclose(row["vs_baseline_ci95"], 1.96 * np.std([49, 40, 61], ddof=1) / np.sqrt(3))
    result = h3(table)
    assert result["supported"] and result["low"] > 0 and result["games"] == 3
    # a difference whose interval spans zero is not support
    noisy = h3(summarize(_rows({"baseline": [0, 0, 0], "default": [0, 0, 0], "locked": [9, -8, 1]})))
    assert noisy["low"] < 0 < noisy["vs_baseline"] and not noisy["supported"]


def test_run_once() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        for g in ("g1", "g2"):
            bb._cache_game(tmp, g, path=bt.FLAT, noise=0.05)
        games = pd.DataFrame({"game_id": ["g1", "g2"], "ticker": "T", "home_won": 1,
                              "date": pd.Timestamp("2026-03-01")})
        locked_file = tmp / "locked.json"
        locked_file.write_text("{}")
        paths = (tmp / "results.parquet", tmp / "record.json")
        with contextlib.redirect_stdout(io.StringIO()):
            summary, failures = run(games, tmp, Params(), *paths, locked_path=locked_file)
        assert failures.empty and summary.loc[("locked", 12.9, "strict"), "games"] == 2
        # flat game: full rule $179.70, baseline $59.90 (backtest_batch's test)
        assert np.isclose(summary.loc[("locked", 12.9, "strict"), "vs_baseline"], 119.80)
        record = json.loads(paths[1].read_text())
        assert record["h3"]["supported"] is True and record["h3"]["low"] == record["h3"]["high"]
        assert record["locked_sha256"] == sha256(locked_file) and record["games"] == 2
        # the breakdowns: these made-up games are all first quarter and never close
        results = pd.read_parquet(paths[0])
        quarters = by_segment(results).xs(("locked", 12.9, "strict"))
        assert quarters.index.tolist() == ["q1"] and np.isclose(quarters.loc["q1", "pnl"], 179.70)
        assert np.isclose(quarters.loc["q1", "vs_baseline"], 119.80)
        kinds = by_game_type(results).xs(("locked", 12.9, "strict"))
        assert kinds.index.tolist() == ["lopsided"] and kinds.loc["lopsided", "games"] == 2
        # a second run is refused before touching anything
        assert _raises(RuntimeError, run, games, tmp, Params(), *paths)
    finally:
        shutil.rmtree(tmp)


TESTS = [test_settings, test_summarize_h3, test_run_once]


def run_unit_tests() -> None:
    for test in TESTS:
        test()
    print(f"unit tests (heldout): all {len(TESTS)} pass")


def main() -> None:
    parser = argparse.ArgumentParser(description="The one held-out run of the locked settings.")
    parser.add_argument("--confirm", action="store_true", help="really run on the held-out games")
    parser.add_argument("--saved", action="store_true", help="summarize the saved run again")
    parser.add_argument("--dry-run", type=int, metavar="N",
                        help="the same pipeline on the first N training games (not held-out)")
    args = parser.parse_args()

    bt.run_unit_tests()
    run_unit_tests()

    if args.dry_run:
        locked = load_locked() if LOCKED_PATH.exists() else DEFAULT
        print(f"dry run on {args.dry_run} TRAINING games with "
              f"{'the locked settings' if LOCKED_PATH.exists() else 'the default (nothing locked yet)'}")
        games = bc.build_game_list().head(args.dry_run)
        summary, failures = run(games, bb.TRAIN_DIR, locked, DRY_PATH)
        report(summary, pd.read_parquet(DRY_PATH))
        print(f"{len(failures)} games failed" if len(failures) else "")
        return

    if args.saved:
        record = json.loads(RECORD_PATH.read_text())
        print(f"held-out run of {record['ran_at']}, {record['games']} games, {record['failed']} failed")
        if LOCKED_PATH.exists() and sha256(LOCKED_PATH) != record["locked_sha256"]:
            print("WARNING: tuned_params.json has changed since the held-out run")
        saved = pd.read_parquet(RESULTS_PATH)
        report(summarize(saved), saved)
        return

    if not LOCKED_PATH.exists():
        raise SystemExit(f"nothing locked yet: run tune.py on all training games first ({LOCKED_PATH})")
    check_fresh(RESULTS_PATH, RECORD_PATH)
    locked = load_locked()
    locked_record = json.loads(LOCKED_PATH.read_text())
    if not args.confirm:
        print(f"would run ONCE on the held-out games (Feb - Jun 2026) with the locked setting "
              f"{locked_record['setting']} (locked {locked_record['locked_on']}), the default "
              f"and the baseline. Add --confirm to run it.")
        return
    games = bc.build_game_list(window=bc.HELDOUT_WINDOW, seasons=bc.HELDOUT_SEASONS,
                               path=bc.HELDOUT_PATH)
    print(f"held-out: {len(games)} games, {games['date'].min():%Y-%m-%d} to {games['date'].max():%Y-%m-%d}")
    summary, failures = run(games, bb.HELDOUT_DIR, locked, RESULTS_PATH, RECORD_PATH, LOCKED_PATH)
    report(summary, pd.read_parquet(RESULTS_PATH))
    if not failures.empty:
        print(f"\n{len(failures)} games failed:\n{failures['error'].value_counts().to_string()}")
    print(f"\nsaved {RESULTS_PATH} and {RECORD_PATH}")


if __name__ == "__main__":
    main()
