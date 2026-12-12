"""TA ask 1, part two: the standard market maker, given the same tuning we got.

The baseline on slide 10 always quotes 1c either side of Kalshi's price and loses $48.66 a
game. Here it picks its width the way our settings were picked: every fixed half-spread in
WIDTHS on the training games, strict fills, 12.9 s, and the highest mean profit per game among
the widths that still average 15+ fills a game (tune.MIN_FILLS). That width then runs once on
the test games, paired game by game with our locked settings. It still uses no game
information and no guard: the same rule with w = 0, b = 0, cooldown = 0.

Run:  uv run --group video python final/fixed_spread.py train           # sweep and pick (saved)
      uv run --group video python final/fixed_spread.py test            # once: the picked width
      uv run --group video python final/fixed_spread.py test --report   # the saved run again
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import common as cm
from common import bt, tune
from quoting import Params
from real_makers import ours

# half-spreads, cents either side; wide enough that the 15-fill floor, not the grid, sets the pick
WIDTHS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 10.0)
NAME = "fixed_spread"
PICK_FILE = "fixed_spread_pick.json"   # the training pick; frozen once the test run uses it


def setting(half_spread: float) -> Params:
    """The standard market maker at a fixed half-spread: market only, no guard."""
    return Params(w=0, b=0, cooldown=0, a=half_spread)


def game_rows(plays: pd.DataFrame, trades: pd.DataFrame, row: dict) -> pd.DataFrame:
    """One game at every width and both fill rules: half_spread, rule, backtest.score's columns."""
    # with w = 0 and no guard the frame's model and jump columns are unused: build it once
    frame = bt.game_seconds(plays, trades, tune.DELAY, setting(WIDTHS[0]))
    p_market = frame["p_market"].to_numpy()
    rows = []
    for rule in bt.RULES:
        for width in WIDTHS:
            fills = bt.simulate(frame, trades, setting(width), rule)
            rows.append({"half_spread": width, "rule": rule,
                         **bt.score(fills, p_market, int(row["home_won"]))})
    return pd.DataFrame(rows)


def pick(results: pd.DataFrame, min_fills: float = tune.MIN_FILLS) -> float:
    """The width with the highest mean strict profit per game among those averaging at least
    min_fills fills a game."""
    strict = results[results["rule"] == "strict"].groupby("half_spread").agg(
        pnl=("pnl_dollars", "mean"), fills=("fills", "mean"))
    eligible = strict[strict["fills"] >= min_fills]
    if eligible.empty:
        raise ValueError(f"no width averages {min_fills} fills per game")
    return float(eligible["pnl"].idxmax())


def write_pick(chosen: float, train_row: dict, folder: Path = cm.RESULTS) -> Path:
    """Save the training pick; refuses once a test run exists (the pick is frozen then)."""
    if (folder / f"test_{NAME}.parquet").exists() or (folder / f"test_{NAME}.json").exists():
        raise RuntimeError("the test run already used the pick: it can't change now")
    path = folder / PICK_FILE
    path.write_text(json.dumps({"half_spread": chosen, "min_fills": tune.MIN_FILLS,
                                "train": train_row}, indent=2, default=float) + "\n")
    return path


def pick_of(split: str, folder: Path = cm.RESULTS) -> float:
    """The pick a split's results go with: for the test games the one recorded with the test
    run (never the pick file, which a later training run could change)."""
    if split == "test":
        return float(json.loads((folder / f"test_{NAME}.json").read_text())["pick"])
    return float(json.loads((folder / PICK_FILE).read_text())["half_spread"])


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per width and rule: games, profit per game ($, ± 95%), fills and contracts per game,
    cents per contract after fees, markout (cents, contract-weighted)."""
    r = results.assign(net=100 * results["pnl_dollars"],
                       markout_x=results["markout_cents"].fillna(0) * results["contracts"])
    table = r.groupby(["half_spread", "rule"]).agg(
        games=("game_id", "nunique"), pnl=("pnl_dollars", "mean"), sd=("pnl_dollars", "std"),
        fills=("fills", "mean"), contracts=("contracts", "mean"), total=("contracts", "sum"),
        net=("net", "sum"), markout_x=("markout_x", "sum"))
    table = table.assign(pnl_ci95=1.96 * table["sd"] / np.sqrt(table["games"]),
                         per_contract=table["net"] / table["total"],
                         markout=table["markout_x"] / table["total"])
    columns = ["games", "pnl", "pnl_ci95", "fills", "contracts", "per_contract", "markout"]
    return table[columns].reset_index()


def versus_ours(results: pd.DataFrame, mine: pd.DataFrame, half_spread: float) -> pd.DataFrame:
    """Ours (locked, 12.9 s) minus the standard market maker at half_spread, paired game by game
    per rule: games, ours, theirs and the difference ($ per game, ± 95%)."""
    theirs = results.loc[results["half_spread"] == half_spread, ["game_id", "rule", "pnl_dollars"]]
    locked = mine[(mine["setting"] == "locked") & (mine["delay"] == tune.DELAY)]
    locked = locked.assign(ours=locked["pnl_cents"] / 100)[["game_id", "rule", "ours"]]
    rows = []
    for rule, paired in theirs.merge(locked, on=["game_id", "rule"]).groupby("rule", sort=False):
        diff = (paired["ours"] - paired["pnl_dollars"]).to_numpy()
        mean, half = cm.mean_ci(diff)
        rows.append({"rule": rule, "games": len(paired), "ours": paired["ours"].mean(),
                     "theirs": paired["pnl_dollars"].mean(), "diff": mean, "diff_ci95": half,
                     "ours_better_share": float((diff > 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- unit tests

def test_setting() -> None:
    from quoting import MarketState, quote
    state = MarketState(p_market=50, best_bid=50, best_ask=50, p_model=70, secs_left=60)
    assert quote(state, setting(1.0)) == quote(state, bt.BASELINE)   # width 1 is the baseline
    q = quote(state, setting(3.0))
    assert (q.bid, q.ask) == (47, 53)                                  # ignores the model's 70
    assert quote(MarketState(**{**state.__dict__, "seconds_since_jump": 0}), setting(3.0)) is not None


def test_game_rows() -> None:
    # flat 50c market with takers selling at 45c and buying at 55c every second (bt._game)
    plays, trades = bt._game(bt.FLAT, noise=0.05)
    rows = game_rows(plays, trades, {"home_won": 1}).set_index(["half_spread", "rule"])
    assert len(rows) == 2 * len(WIDTHS)
    # 1c: buy 10 at 49 and sell 10 at 51 each of 599 seconds; 20c captured, two 5c fees
    assert np.isclose(rows.loc[(1.0, "strict"), "pnl_dollars"], 599 * (20 - 10) / 100)
    assert rows.loc[(5.0, "strict"), "fills"] == 0                     # 45/55 never print through
    assert rows.loc[(5.0, "touch"), "fills"] == 2 * 599                # but they touch 45 and 55


def test_pick() -> None:
    results = pd.DataFrame({"half_spread": [1.0, 2.0, 3.0] * 2, "rule": "strict",
                            "pnl_dollars": [-10.0, -1.0, 0.5, -12.0, -1.0, 0.7],
                            "fills": [100, 30, 10, 90, 20, 12]})
    assert pick(results) == 2.0                    # 3.0 earns more but averages only 11 fills
    assert pick(results, min_fills=5) == 3.0
    touch = results.assign(rule="touch", pnl_dollars=99.0)
    assert pick(pd.concat([results, touch])) == 2.0                     # strict decides


def test_summarize() -> None:
    results = pd.DataFrame({"game_id": ["a", "b"], "half_spread": 2.0, "rule": "strict",
                            "pnl_dollars": [1.0, 3.0], "fills": [10, 30],
                            "contracts": [100.0, 300.0], "markout_cents": [1.0, -1.0]})
    row = summarize(results).iloc[0]
    assert row["pnl"] == 2 and row["fills"] == 20 and row["contracts"] == 200
    assert row["per_contract"] == 400 / 400 and row["markout"] == (100 - 300) / 400


def test_versus_ours() -> None:
    results = pd.DataFrame({"game_id": ["a", "b", "c"], "half_spread": 2.0, "rule": "strict",
                            "pnl_dollars": [1.0, 2.0, 3.0]})
    mine = pd.DataFrame({"game_id": ["a", "b", "c", "a"], "setting": ["locked"] * 3 + ["baseline"],
                         "delay": 12.9, "rule": "strict", "pnl_cents": [200.0, 400.0, 600.0, 0.0]})
    row = versus_ours(results, mine, 2.0).iloc[0]
    assert row["games"] == 3 and row["ours"] == 4 and row["theirs"] == 2 and row["diff"] == 2
    assert np.isclose(row["diff_ci95"], 1.96 * 1 / np.sqrt(3))


def test_frozen_pick() -> None:
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        write_pick(6.0, {"pnl": -5.9}, folder)
        write_pick(6.0, {"pnl": -5.9}, folder)                 # before the test run: rerun freely
        assert pick_of("train", folder) == 6.0
        # the test run records the pick it used; the report reads that, never the pick file
        (folder / f"test_{NAME}.json").write_text(json.dumps({"pick": 6.0}))
        (folder / PICK_FILE).write_text(json.dumps({"half_spread": 2.0}))   # a later edit
        assert pick_of("test", folder) == 6.0
        assert cm._raises(RuntimeError, write_pick, 7.0, {}, folder)        # frozen after the test


TESTS = [test_setting, test_game_rows, test_pick, test_summarize, test_versus_ours, test_frozen_pick]


def report(split: str) -> str:
    results = cm.load(NAME, split)
    chosen = pick_of(split)
    return (f"Widths ({split} games):\n\n{cm.markdown(summarize(results))}\n\n"
            f"Ours (locked, 12.9 s) minus the {chosen:g}c standard market maker picked on the "
            f"training games:\n\n{cm.markdown(versus_ours(results, ours(split), chosen))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="The standard market maker at its best width.")
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--report", action="store_true", help="the saved run's tables again")
    args = parser.parse_args()
    cm.run_unit_tests(TESTS, NAME)
    if not args.report:
        hashes = cm.preflight(NAME, args.split)
        chosen = pick_of("train") if args.split == "test" else None   # frozen before the run
        results, failures = cm.run_games(args.split, game_rows)
        if args.split == "train":
            chosen = pick(results)
            row = summarize(results).set_index(["half_spread", "rule"]).loc[(chosen, "strict")]
            print(f"picked half-spread {chosen:g}c -> {write_pick(chosen, row.to_dict())}")
        cm.save(results, failures, NAME, args.split, hashes, widths=WIDTHS, pick=chosen)
    print(report(args.split))


if __name__ == "__main__":
    main()
