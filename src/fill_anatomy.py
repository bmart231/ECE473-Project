"""Exploratory: where does the locked rule lose money? (HeldOut_Results.md section 8)

The held-out test found the locked rule breaks even in close games but loses $3.57 per
lopsided game. This splits every fill's profit exactly in two (each contract is held to
the $1 / $0 settlement, so a game's profit is the sum over its fills):

    spread     = side * (market price when we traded - our price) * contracts   (>= 0: what quoting earns)
    inventory  = side * (settlement - market price when we traded) * contracts  (where the price went after)
    profit     = spread + inventory - fees                                      (= backtest.score's pnl)

and labels each fill by game type (backtest.close_game), price zone and trend: did we trade
against the market's move over the previous TREND_SECS (buying while it fell, selling while
it rose)?

This changes nothing: same locked settings, same 12.9 s delay, conservative fills. It's an
explanation of the held-out result, not a new test.

Run:  uv run python src/fill_anatomy.py     # tests, then training and held-out games
"""

import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

import backtest as bt
import backtest_batch as bb
import batch_compare as bc
import downloads
import lead_lag as ll
from quoting import Params
from tune import load_locked

TREND_SECS = 120                  # how far back "the recent trend" looks
ZONES = [0, 15, 30, 50.01]        # distance of the price from 50c: 0-15 middle, ... 30+ extreme
ZONE_NAMES = ["middle (35-65¢)", "leaning (20-35 / 65-80¢)", "extreme (<20 / >80¢)"]
FILLS_PATH = bc.PROCESSED / "fill_anatomy.parquet"


def anatomy(fills: pd.DataFrame, p_market: np.ndarray, home_won: int) -> pd.DataFrame:
    """One game's fills with spread / inventory / fee in dollars, the price zone and whether
    the fill went against the trend."""
    s = fills["second"].to_numpy()
    side, price, size = (fills[c].to_numpy() for c in ("side", "price", "contracts"))
    mid = p_market[s]
    before = p_market[np.maximum(s - TREND_SECS, 0)]
    trend = mid - before
    return fills.assign(
        mid=mid,
        spread_dollars=side * (mid - price) * size / 100,
        inventory_dollars=side * (100.0 * home_won - mid) * size / 100,
        fee_dollars=fills["fee"] / 100,
        zone=pd.cut(np.abs(mid - 50), ZONES, labels=ZONE_NAMES, right=False),
        against_trend=(side * trend < 0),
        with_trend=(side * trend > 0))


def game_fills(plays: pd.DataFrame, trades: pd.DataFrame, home_won: int, params: Params,
               delay: float = bt.DELAYS[-1]) -> pd.DataFrame:
    """anatomy() for one game under params (conservative fills), plus close and pnl check."""
    frame = bt.game_seconds(plays, trades, delay, params)
    fills = bt.simulate(frame, trades, params, "strict")
    return anatomy(fills, frame["p_market"].to_numpy(), home_won).assign(
        close=bt.close_game(plays))


def collect(games: pd.DataFrame, folder: Path, params: Params) -> pd.DataFrame:
    """game_fills for every cached game; games with no fills still count (for per-game means)."""
    def load_one(row: dict, _allowed: bool) -> pd.DataFrame:
        plays, trades = ll.load_game(row["game_id"], row["ticker"], allowed=False, folder=folder)
        fills = game_fills(plays, trades, int(row["home_won"]), params)
        if fills.empty:  # keep the game: one empty row with its type
            fills = pd.DataFrame({"close": [bt.close_game(plays)]})
        return fills.assign(game_id=row["game_id"])

    with contextlib.redirect_stdout(io.StringIO()):
        tables, _ = downloads.for_each_game(games, load_one)
    return pd.concat(tables, ignore_index=True)


def per_game(fills: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Spread, inventory, fees and profit in dollars per game (all games of that type,
    including games with no fills), by `by`."""
    money = ["spread_dollars", "inventory_dollars", "fee_dollars"]
    games = fills.groupby("close")["game_id"].nunique()
    traded = fills.dropna(subset=["side"])
    table = traded.groupby(["close", *by], observed=True)[money + ["contracts"]].sum()
    table = table.div(games, level="close", axis=0)
    table["profit_dollars"] = table["spread_dollars"] + table["inventory_dollars"] - table["fee_dollars"]
    table = table.rename(index={True: "close", False: "lopsided"}, level="close")
    return table.round(2)


def report(fills: pd.DataFrame, name: str) -> None:
    games = fills.groupby("close")["game_id"].nunique()
    print(f"\n=== {name}: {games.get(True, 0)} close, {games.get(False, 0)} lopsided games "
          "($ per game of that type) ===")
    with pd.option_context("display.width", 200):
        print(per_game(fills.assign(all="all fills"), ["all"]).to_string())
        print("\nby where the price was when we traded:")
        print(per_game(fills, ["zone"]).to_string())
        print(f"\nby the price's move over the previous {TREND_SECS} s:")
        print(per_game(fills.assign(trend=trend_label(fills)), ["trend"]).to_string())


def trend_label(fills: pd.DataFrame) -> np.ndarray:
    """'against the trend' / 'with the trend' / 'no trend' per fill (empty rows: no trend)."""
    against = fills["against_trend"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    with_ = fills["with_trend"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    return np.where(against, "against the trend", np.where(with_, "with the trend", "no trend"))


# ---------------------------------------------------------------- unit tests

def test_anatomy() -> None:
    # the long position from backtest's test_score: buy 10 at 48 (fee 5c) at second 10, price
    # 50, settles at 0: spread +$0.20, inventory -$5.00, fee $0.05 -> score's -$4.85
    p_market = np.full(200, 50.0)
    p_market[150:] = 40
    fills = bt.fill_table([(10, 1, 48, 10, 5)])
    a = anatomy(fills, p_market, 0).iloc[0]
    assert np.isclose(a["spread_dollars"], 0.20) and np.isclose(a["inventory_dollars"], -5.0)
    assert np.isclose(a["spread_dollars"] + a["inventory_dollars"] - a["fee_dollars"],
                      bt.score(fills, p_market, 0)["pnl_dollars"])
    assert a["zone"] == ZONE_NAMES[0] and not a["against_trend"] and not a["with_trend"]
    # buying at second 170 after the drop from 50 to 40 is against the trend; selling is with it
    late = anatomy(bt.fill_table([(170, 1, 38, 10, 4), (171, -1, 42, 10, 4)]), p_market, 0)
    assert late["against_trend"].tolist() == [True, False] and late["with_trend"].tolist() == [False, True]


def test_game_fills() -> None:
    # every game's fills add back up to backtest.run_game's profit
    plays, trades = bt._game(bt.SLIDE, noise=0.05)
    fills = game_fills(plays, trades, 0, Params(), delay=3)
    total = (fills["spread_dollars"] + fills["inventory_dollars"] - fills["fee_dollars"]).sum()
    assert np.isclose(total, bt.run_game(plays, trades, 0, Params(), 3, "strict")["pnl_dollars"])
    assert len(fills) > 0 and (fills["spread_dollars"] >= 0).all()


def test_per_game() -> None:
    # a lopsided game with no fills still counts: -$4 over 2 lopsided games is -$2 per game
    fills = pd.DataFrame({"game_id": ["a", "b", "c"], "close": [False, False, True],
                          "side": [1.0, np.nan, -1.0], "spread_dollars": [1.0, np.nan, 2.0],
                          "inventory_dollars": [-5.0, np.nan, 0.0], "fee_dollars": [0.0, np.nan, 0.5],
                          "contracts": [10.0, np.nan, 10.0], "all": "all",
                          "against_trend": [True, None, False], "with_trend": [False, None, True]})
    table = per_game(fills, ["all"])
    assert table.loc[("lopsided", "all"), "profit_dollars"] == -2.0
    assert table.loc[("close", "all"), "profit_dollars"] == 1.5
    assert trend_label(fills).tolist() == ["against the trend", "no trend", "with the trend"]


TESTS = [test_anatomy, test_game_fills, test_per_game]


def run_unit_tests() -> None:
    for test in TESTS:
        test()
    print(f"unit tests (fill_anatomy): all {len(TESTS)} pass")


def main() -> None:
    bt.run_unit_tests()
    run_unit_tests()
    locked = load_locked()
    lists = {"training": (bc.build_game_list(), bb.TRAIN_DIR),
             "held-out": (bc.build_game_list(window=bc.HELDOUT_WINDOW, seasons=bc.HELDOUT_SEASONS,
                                             path=bc.HELDOUT_PATH), bb.HELDOUT_DIR)}
    tables = []
    for name, (games, folder) in lists.items():
        fills = collect(games, folder, locked).assign(games=name)
        report(fills, name)
        tables.append(fills)
    pd.concat(tables, ignore_index=True).to_parquet(FILLS_PATH)
    print(f"\nsaved {FILLS_PATH}")


if __name__ == "__main__":
    main()
