"""TA ask 1: how did the real market makers on Kalshi do, in the same games we simulate?

Every real trade has a taker (who crossed the spread) and a maker (whose resting order was
hit: anyone's limit order, not only professional market makers). From each trade's price,
size, taker side and the game's result we get the maker side's profit, held to the end of the
game like our own positions, after the same maker fee rate we pay, and its 60 s markout,
measured the way backtest.py measures ours. We compare per contract: the real makers trade
far more than our 10-contract quotes. Their fee is not rounded (order sizes are unknown); ours
is rounded up per 10-contract order, about 0.06c a contract more, so the before-fee column is
the like-for-like one.

The window is the backtest's own (from the first play to the last); the main scope is the
trades at moments when Kalshi's price was within 3-97c, the prices our rule quotes at.

Run:  uv run --group video python final/real_makers.py train
      uv run --group video python final/real_makers.py test           # once
      uv run --group video python final/real_makers.py test --report  # the saved run again
"""

import argparse
import sys

import numpy as np
import pandas as pd

import common as cm
from common import bt, ll, tune
from quoting import MAKER_FEE, Params

EDGE = Params().edge                       # our rule quotes only while 3 <= price <= 97
SINCE_EDGES = (3.0, 13.0, 30.0)            # seconds since the last score change
# fast traders / before our feed hears it / after / quiet / before the game's first score
SINCE_LABELS = ("0-3 s", "3-13 s", "13-30 s", "30 s+", "no score yet")
NAME = "real_makers"


def maker_side(taker_home: np.ndarray) -> np.ndarray:
    """+1 where the maker bought the home team (the taker sold it), -1 where the maker sold."""
    return np.where(np.asarray(taker_home, dtype=bool), -1.0, 1.0)


def _seconds(times) -> np.ndarray:
    """UTC timestamps -> float seconds since 1970."""
    return ((pd.Series(times) - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1)).to_numpy(float)


def since_score(times: pd.Series, plays: pd.DataFrame) -> np.ndarray:
    """Seconds from the last score change at or before each time (inf before the first)."""
    t = _seconds(times)
    scores = np.sort(_seconds(ll.scoring_events(plays)["time"]))
    if not len(scores):
        return np.full(len(t), np.inf)
    last = np.searchsorted(scores, t, side="right") - 1
    return np.where(last >= 0, t - scores[np.maximum(last, 0)], np.inf)


def since_bin(since: np.ndarray) -> np.ndarray:
    """Index into SINCE_LABELS for seconds since the last score (inf: no score yet)."""
    since = np.asarray(since, dtype=float)
    return np.where(np.isinf(since), len(SINCE_LABELS) - 1, np.digitize(since, SINCE_EDGES))


def trade_table(plays: pd.DataFrame, trades: pd.DataFrame, home_won: int) -> pd.DataFrame:
    """The real trades in the backtest's window, from the maker's side, in cents.

    Columns: second, contracts, quoted (Kalshi's price, as our quote would have seen it, was
    within EDGE..100-EDGE), since (index into SINCE_LABELS), pnl (held to settlement, before
    fees), fee (MAKER_FEE * P * (1 - P) per contract, unrounded), markout_x (60 s markout x
    contracts, against the settlement if the game ends first).
    """
    start = plays["time"].min().floor("s")                    # bt.game_seconds' grid
    n = int((plays["time"].max() - start).total_seconds()) + 1
    p_market = bt.market_price(trades, start, n)
    if np.isnan(p_market[0]):
        raise ValueError("no Kalshi trade before tip-off")      # bt.game_seconds skips these too
    second = ((trades["time"] - start) // pd.Timedelta(seconds=1)).to_numpy()
    live = (second >= bt.LATENCY) & (second < n)              # bt.simulate's window
    second = second[live]
    cents = bt._cents(trades)[live]
    contracts = trades["contracts"].to_numpy(dtype=float)[live]
    side = maker_side(trades["taker_home"].to_numpy()[live])
    settle = 100.0 * home_won
    later = np.where(second + bt.MARKOUT_SECS < n,
                     p_market[np.minimum(second + bt.MARKOUT_SECS, n - 1)], settle)
    seen = p_market[second - bt.LATENCY]                      # what our quote would have used
    return pd.DataFrame({
        "second": second, "contracts": contracts,
        "quoted": (seen >= EDGE) & (seen <= 100 - EDGE),
        "since": since_bin(since_score(trades["time"][live], plays)),
        "pnl": side * (settle - cents) * contracts,
        "fee": MAKER_FEE * contracts * cents * (100 - cents) / 100,
        "markout_x": side * (later - cents) * contracts,
    })


def game_rows(plays: pd.DataFrame, trades: pd.DataFrame, row: dict) -> pd.DataFrame:
    """One game's totals per scope: 'all', 'quoted', and 'quoted, <since label>'.
    Columns: scope, trades, contracts, pnl_cents, fee_cents, markout_x."""
    table = trade_table(plays, trades, int(row["home_won"]))
    quoted = table[table["quoted"]]
    parts = [("all", table), ("quoted", quoted)] + [
        (f"quoted, {label}", quoted[quoted["since"] == k]) for k, label in enumerate(SINCE_LABELS)]
    return pd.DataFrame([{"scope": scope, "trades": len(part), "contracts": part["contracts"].sum(),
                          "pnl_cents": part["pnl"].sum(), "fee_cents": part["fee"].sum(),
                          "markout_x": part["markout_x"].sum()} for scope, part in parts])


def ours(split: str) -> pd.DataFrame:
    """Our saved per-game results on the same games, never recomputed: training from the tuning
    sweep (12.9 s; strict, and touch for the locked and baseline settings), test from the one
    held-out run. Columns: game_id, setting ('locked'/'baseline'), delay, rule, contracts,
    pnl_cents (after fees), fee_cents, markout_x."""
    if split == "train":
        names = {tune.name(cm.locked()): "locked", tune.name(bt.BASELINE): "baseline"}
        saved = pd.read_parquet(cm.TUNE_PATH)
        saved = saved[saved["setting"].isin(names)].assign(
            setting=lambda d: d["setting"].map(names), delay=tune.DELAY)
    else:
        saved = pd.read_parquet(cm.HELDOUT_RESULTS)
        saved = saved[saved["setting"].isin(["locked", "baseline"])]
    return pd.DataFrame({
        "game_id": saved["game_id"], "setting": saved["setting"], "delay": saved["delay"],
        "rule": saved["rule"], "contracts": saved["contracts"],
        "pnl_cents": 100 * saved["pnl_dollars"], "fee_cents": 100 * saved["fees_dollars"],
        "markout_x": saved["markout_cents"].fillna(0) * saved["contracts"],
    }).reset_index(drop=True)


def _cents_per_game(frame: pd.DataFrame, makers: bool) -> dict[str, np.ndarray]:
    """net (after fees), gross (before), contracts and markout_x per game, in cents. The
    makers' pnl_cents is before fees; ours (from backtest.score) is after."""
    pnl, fee = frame["pnl_cents"].to_numpy(float), frame["fee_cents"].to_numpy(float)
    return {"net": pnl - fee if makers else pnl, "gross": pnl if makers else pnl + fee,
            "contracts": frame["contracts"].to_numpy(float),
            "markout_x": frame["markout_x"].to_numpy(float)}


def summarize(rows: pd.DataFrame, mine: pd.DataFrame) -> pd.DataFrame:
    """Cents per contract (pooled over games, 95% bootstrap interval): the real makers per scope
    and ours per setting, delay and rule, on the games both have. Also contracts per game,
    share of contracts (bins: of the quoted scope), and ours minus the makers' quoted scope."""
    games = sorted(set(rows["game_id"]) & set(mine["game_id"]))

    def per_game(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.set_index("game_id").reindex(games)

    quoted = _cents_per_game(per_game(rows[rows["scope"] == "quoted"]), makers=True)
    entries = []

    def add(who: str, v: dict[str, np.ndarray], share_of: float | None = None,
            paired: bool = False) -> None:
        value, low, high = cm.ratio_ci(v["net"], v["contracts"])
        mark, mark_low, mark_high = cm.ratio_ci(v["markout_x"], v["contracts"])
        nan = (np.nan,) * 3
        diff = (cm.paired_ratio_diff(v["net"], v["contracts"], quoted["net"], quoted["contracts"])
                if paired else nan)
        mdiff = (cm.paired_ratio_diff(v["markout_x"], v["contracts"],
                                      quoted["markout_x"], quoted["contracts"]) if paired else nan)
        entries.append({"who": who, "games": len(games), "contracts_per_game": v["contracts"].mean(),
                        "share": v["contracts"].sum() / share_of if share_of else np.nan,
                        "per_contract": value, "low": low, "high": high,
                        "before_fees": v["gross"].sum() / v["contracts"].sum(),
                        "markout": mark, "markout_low": mark_low, "markout_high": mark_high,
                        "vs_makers": diff[0], "vs_low": diff[1], "vs_high": diff[2],
                        "markout_vs_makers": mdiff[0], "mvs_low": mdiff[1], "mvs_high": mdiff[2]})

    for scope in ["quoted", "all"] + [f"quoted, {label}" for label in SINCE_LABELS]:
        part = rows[rows["scope"] == scope]
        if len(part):
            add(f"real makers: {scope}", _cents_per_game(per_game(part), makers=True),
                share_of=quoted["contracts"].sum() if scope.startswith("quoted, ") else None)
    order = mine.assign(_s=mine["setting"].map({"locked": 0, "baseline": 1}),
                        _r=mine["rule"].map({"strict": 0, "touch": 1}))
    order = order.sort_values(["_s", "delay", "_r"], ascending=[True, False, True], kind="stable")
    for (setting, delay, rule), part in order.groupby(["setting", "delay", "rule"], sort=False):
        add(f"ours: {setting}, {delay:g} s, {rule}", _cents_per_game(per_game(part), makers=False),
            paired=True)
    return pd.DataFrame(entries)


# ---------------------------------------------------------------- unit tests

def test_maker_side() -> None:
    assert maker_side(np.array([True, False])).tolist() == [-1, 1]


def test_since_score() -> None:
    plays = pd.DataFrame({"time": bt._at([0, 10, 20, 30, 40]), "period": 1,
                          "margin": [0, 0, 2, 2, 5], "secs_left": [2880.0, 2870, 2860, 2850, 2840]})
    since = since_score(bt._at([5, 20, 25, 45.5]), plays)    # scores at 20 and 40
    assert np.isinf(since[0]) and since[1:].tolist() == [0, 5, 5.5]


def test_since_bin() -> None:
    since = np.array([0, 2.9, 3, 12.9, 13, 29.9, 30, 500, np.inf])
    assert since_bin(since).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4]
    assert SINCE_LABELS[4] == "no score yet"


def test_trade_table() -> None:
    # bt._game: plays every 10 s for 600 s (n = 601 seconds); each second a trade at 50c (taker
    # buying), one at 45c (taker selling) and one at 55c (taker buying), 50 contracts each
    plays, trades = bt._game(bt.FLAT, noise=0.05)
    won = trade_table(plays, trades, home_won=1)
    assert len(won) == 3 * 599 and won["second"].min() == bt.LATENCY and won["quoted"].all()
    # home won: sold at 50 loses 50, bought at 45 makes 55, sold at 55 loses 45 (x 50 contracts)
    assert sorted(set(won["pnl"])) == [-2500, -2250, 2750]
    lost = trade_table(plays, trades, home_won=0)
    assert sorted(set(lost["pnl"])) == [-2250, 2500, 2750]
    # flat market: 60 s later the price is still 50, so the 45 buy and 55 sale mark out +5 each;
    # the last minute's trades are judged against the settlement instead
    early = won[won["second"] + 60 < 601]
    assert early.groupby("second")["markout_x"].sum().eq((0 + 5 + 5) * 50).all()
    assert np.isclose(won["fee"].iloc[0], MAKER_FEE * 50 * 50 * 50 / 100)
    assert (won["since"] == len(SINCE_LABELS) - 1).all()      # a tied game never scores


def test_game_rows() -> None:
    plays, trades = bt._game(bt.FLAT, noise=0.05)
    rows = game_rows(plays, trades, {"home_won": 1}).set_index("scope")
    assert rows.loc["all", "trades"] == rows.loc["quoted", "trades"] == 3 * 599
    bins = rows.loc[[f"quoted, {label}" for label in SINCE_LABELS]]
    assert bins["contracts"].sum() == rows.loc["quoted", "contracts"]
    assert np.isclose(rows.loc["all", "pnl_cents"], 599 * (-2500 + 2750 - 2250))


def test_ours() -> None:
    test = ours("test")
    head = test[(test["setting"] == "locked") & (test["delay"] == 12.9) & (test["rule"] == "strict")]
    assert len(head) == 580 and np.isclose(head["pnl_cents"].mean(), -221.90813793103445)
    train = ours("train")
    assert set(train["delay"]) == {12.9} and train.groupby(["setting", "rule"]).size().eq(792).all()


def test_summarize() -> None:
    makers = pd.DataFrame({"game_id": ["a", "b"], "scope": "quoted", "trades": 1,
                           "contracts": [100.0, 300.0], "pnl_cents": [100.0, 300.0],
                           "fee_cents": [40.0, 40.0], "markout_x": [0.0, 400.0]})
    mine = pd.DataFrame({"game_id": ["a", "b"], "setting": "locked", "delay": 12.9,
                         "rule": "strict", "contracts": [10.0, 10.0], "pnl_cents": [-10.0, -30.0],
                         "fee_cents": [5.0, 5.0], "markout_x": [0.0, -20.0]})
    table = summarize(makers, mine).set_index("who")
    m = table.loc["real makers: quoted"]
    assert m["per_contract"] == (400 - 80) / 400 and m["before_fees"] == 1 and m["markout"] == 1
    assert m["contracts_per_game"] == 200
    o = table.loc["ours: locked, 12.9 s, strict"]
    assert o["per_contract"] == -2 and o["before_fees"] == -1.5 and o["markout"] == -1
    assert np.isclose(o["vs_makers"], -2 - 0.8) and np.isclose(o["markout_vs_makers"], -1 - 1)
    assert np.isnan(m["markout_vs_makers"])


TESTS = [test_maker_side, test_since_score, test_since_bin, test_trade_table, test_game_rows,
         test_ours, test_summarize]


def report(split: str) -> str:
    """The saved run's table as text (markdown)."""
    return cm.markdown(summarize(cm.load(NAME, split), ours(split)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Kalshi makers vs our rule, per contract.")
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--report", action="store_true", help="the saved run's table again")
    parser.add_argument("--limit", type=int, help="first N games only (training check, not saved)")
    args = parser.parse_args()
    cm.run_unit_tests(TESTS, NAME)
    if not args.report:
        if args.limit and args.split == "test":
            sys.exit("--limit is for training checks only")
        hashes = cm.preflight(NAME, args.split)
        rows, failures = cm.run_games(args.split, game_rows, limit=args.limit)
        if args.limit:
            print(cm.markdown(summarize(rows, ours(args.split))))
            return
        cm.save(rows, failures, NAME, args.split, hashes, edge=EDGE, since_edges=SINCE_EDGES)
    print(report(args.split))


if __name__ == "__main__":
    main()
