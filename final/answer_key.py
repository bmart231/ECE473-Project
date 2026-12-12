"""TA ask 2: how much of our loss is the forecast, and how much is the late feed?

Following the TA's suggestion, our model's forecast is swapped for Kalshi's actual later price
moves, delayed by the feed: the "answer key". For the game state the feed is showing, the key
is Kalshi's price HORIZON seconds later, stopping LEAD seconds before the next score change if
that comes sooner (Kalshi starts moving a little before a basket's timestamp, so later baskets
stay out), and never older than the state itself. The bot gets the key with the same delay as
the model: at 12.9 s it learns the price for the state of 12.9 s ago. Everything else is our
locked settings, guard and stale mask included.

The key knows more than the state alone (the market's reaction to fouls, turnovers and drift
in the next HORIZON seconds), but it is not an upper bound on profit: our width and weight were
tuned for our model, and positions are held to the end of the game, where Kalshi's own price
has no edge over the result. Read the result as:
- the same forecast at 0 s minus at 12.9 s: what the late feed costs (the headline);
- the key minus our model, same delay: whether a perfect forecast of Kalshi's price would help;
- our model minus no forecast (w = 0), same delay: what our model adds.

Run:  uv run --group video python final/answer_key.py train
      uv run --group video python final/answer_key.py test            # once
      uv run --group video python final/answer_key.py test --report   # the saved run again
"""

import argparse
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

import common as cm
from common import bt, ll, tune
from quoting import Params

HORIZON = 20.0                    # s: the key is the price this long after the state (main)
HORIZONS = (10.0, 20.0, 30.0)     # the key's sensitivity check
LEAD = 5.0                        # s: the key stops this long before the next score change
FORECASTS = ("our model", "no forecast", "answer key", "answer key, trusted")
NAME = "answer_key"


def score_seconds(plays: pd.DataFrame, start: pd.Timestamp) -> np.ndarray:
    """Every score change's time in seconds after start, sorted."""
    events = ll.scoring_events(plays)
    return np.sort(((events["time"] - start) / pd.Timedelta(seconds=1)).to_numpy(float))


def answer_key(p_market: np.ndarray, scores: np.ndarray, delay: float, horizon: float
               ) -> np.ndarray:
    """For each second i, with s = i - delay the moment the feed is showing: p_market at
    max(s, min(s + horizon, the first score change after s - LEAD)), floored to a whole second
    and clipped to the game. p_market[k] is the price known at the start of second k."""
    n = len(p_market)
    state = np.arange(n) - delay
    if len(scores):
        after = np.searchsorted(scores, state, side="right")
        nxt = np.where(after < len(scores), scores[np.minimum(after, len(scores) - 1)], np.inf)
    else:
        nxt = np.full(n, np.inf)
    target = np.maximum(state, np.minimum(state + horizon, nxt - LEAD))
    return p_market[np.clip(np.floor(target), 0, n - 1).astype(int)]


def key_frame(frame: pd.DataFrame, plays: pd.DataFrame, delay: float, horizon: float
              ) -> pd.DataFrame:
    """bt.game_seconds' frame with p_model replaced by the answer key, keeping its stale mask."""
    key = answer_key(frame["p_market"].to_numpy(), score_seconds(plays, frame["time"].iloc[0]),
                     delay, horizon)
    return frame.assign(p_model=np.where(frame["p_model"].isna(), np.nan, key))


def game_rows(plays: pd.DataFrame, trades: pd.DataFrame, row: dict, include_ours: bool = True,
              params: Params | None = None) -> pd.DataFrame:
    """One game, every forecast at every delay under both fill rules (params: the locked
    settings by default). Columns: forecast, w, horizon (NaN unless a key), delay, rule and
    backtest.score's columns. include_ours=False leaves out our model (the test games take it
    from the saved held-out run instead)."""
    params = params or cm.locked()
    home_won = int(row["home_won"])
    rows = []
    for delay in bt.DELAYS:
        frame = bt.game_seconds(plays, trades, delay, params)
        keyed = {h: key_frame(frame, plays, delay, h) for h in HORIZONS}
        runs = ([("our model", params, np.nan, frame)] if include_ours else []) + [
            ("no forecast", replace(params, w=0.0), np.nan, frame)] + [
            ("answer key", params, h, keyed[h]) for h in HORIZONS] + [
            ("answer key, trusted", replace(params, w=1.0), HORIZON, keyed[HORIZON])]
        p_market = frame["p_market"].to_numpy()
        for forecast, setting, horizon, run_frame in runs:
            for rule in bt.RULES:
                fills = bt.simulate(run_frame, trades, setting, rule)
                rows.append({"forecast": forecast, "w": setting.w, "horizon": horizon,
                             "delay": delay, "rule": rule, **bt.score(fills, p_market, home_won)})
    return pd.DataFrame(rows)


def with_ours(results: pd.DataFrame, split: str) -> pd.DataFrame:
    """results plus our model's rows: on the test games from the saved held-out run (never
    recomputed); training results already have them."""
    if split == "train":
        return results
    saved = pd.read_parquet(cm.HELDOUT_RESULTS)
    mine = saved[saved["setting"] == "locked"].assign(forecast="our model", w=cm.locked().w,
                                                      horizon=np.nan)
    mine = mine[[c for c in results.columns if c in mine.columns]]
    return mine.reset_index(drop=True) if results.empty else pd.concat([results, mine], ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Per forecast, horizon, delay and rule: games, profit per game ($, ± 95%), fills and
    contracts per game, cents per contract after fees, markout (cents, contract-weighted)."""
    r = results.assign(net=100 * results["pnl_dollars"], horizon=results["horizon"].fillna(-1),
                       markout_x=results["markout_cents"].fillna(0) * results["contracts"])
    table = r.groupby(["forecast", "horizon", "delay", "rule"]).agg(
        games=("game_id", "nunique"), pnl=("pnl_dollars", "mean"), sd=("pnl_dollars", "std"),
        fills=("fills", "mean"), contracts=("contracts", "mean"), total=("contracts", "sum"),
        net=("net", "sum"), markout_x=("markout_x", "sum"))
    table = table.assign(pnl_ci95=1.96 * table["sd"] / np.sqrt(table["games"]),
                         per_contract=table["net"] / table["total"],
                         markout=table["markout_x"] / table["total"])
    out = table[["games", "pnl", "pnl_ci95", "fills", "contracts", "per_contract", "markout"]]
    out = out.reset_index().assign(horizon=lambda d: d["horizon"].replace(-1, np.nan))
    rank = {f: i for i, f in enumerate(FORECASTS)}
    return (out.assign(_f=out["forecast"].map(rank), _r=out["rule"].map({"strict": 0, "touch": 1}))
            .sort_values(["_r", "_f", "horizon", "delay"], ascending=[True, True, True, False])
            .drop(columns=["_f", "_r"]).reset_index(drop=True))


def decompose(results: pd.DataFrame, rule: str = "strict", horizon: float = HORIZON
              ) -> pd.DataFrame:
    """The paired differences in $ per game (± 95%) that split forecast from feed delay."""
    r = results[results["rule"] == rule]

    def pnl(forecast: str, delay: float) -> pd.Series:
        sel = r[(r["forecast"] == forecast) & (r["delay"] == delay)]
        if forecast == "answer key":
            sel = sel[sel["horizon"] == horizon]
        return sel.set_index("game_id")["pnl_dollars"]

    rows = []

    def add(label: str, a: pd.Series, b: pd.Series) -> None:
        both = a.index.intersection(b.index)
        mean, half = cm.mean_ci((a[both] - b[both]).to_numpy())
        rows.append({"rule": rule, "comparison": label, "games": len(both), "diff": mean, "ci95": half})

    add("our model: 0 s - 12.9 s", pnl("our model", 0.0), pnl("our model", 12.9))
    add("answer key: 0 s - 12.9 s", pnl("answer key", 0.0), pnl("answer key", 12.9))
    for delay in bt.DELAYS:
        add(f"answer key - our model, {delay:g} s", pnl("answer key", delay), pnl("our model", delay))
    for delay in bt.DELAYS:
        add(f"our model - no forecast, {delay:g} s", pnl("our model", delay), pnl("no forecast", delay))
        add(f"answer key - no forecast, {delay:g} s", pnl("answer key", delay), pnl("no forecast", delay))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- unit tests

LOCKED_LIKE = Params(w=0.4, b=0.6, jump=2.0, cooldown=15.0)   # the locked values, spelled out


def _scored(path: list[float], score_at: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """bt._game's made-up game, with the home team scoring 2 at score_at seconds."""
    plays, trades = bt._game(path, noise=0.05)
    seconds = (plays["time"] - bt.T0) / pd.Timedelta(seconds=1)
    return plays.assign(margin=np.where(seconds >= score_at, 2, 0)), trades


def test_score_seconds() -> None:
    plays = pd.DataFrame({"time": bt._at([0, 10, 20, 30, 40]), "period": 1,
                          "margin": [0, 0, 2, 2, 5], "secs_left": [2880.0, 2870, 2860, 2850, 2840]})
    assert score_seconds(plays, bt.T0).tolist() == [20, 40]


def test_answer_key() -> None:
    p = np.r_[np.full(103, 50.0), np.full(97, 60.0)]          # a score at 100; priced in by 103
    now = answer_key(p, np.array([100.0]), delay=0, horizon=20)
    # before the score the key is the pre-score price, capped at 100 so the score can't leak in;
    # from the score on, the post-score price 20 s ahead
    assert (now[:100] == 50).all() and (now[100:] == 60).all()
    late = answer_key(p, np.array([100.0]), delay=12.9, horizon=20)
    assert (late[:113] == 50).all() and (late[113:] == 60).all()   # learned at 100 + 12.9 s
    # without scores: the price 20 s after the state the feed shows, clipped to the game
    flat = answer_key(np.arange(200.0), np.array([]), delay=12.9, horizon=20)
    assert flat[0] == 7 and flat[100] == 107 and flat[-1] == 199
    assert answer_key(np.arange(200.0), np.array([]), delay=30, horizon=20)[0] == 0


def test_answer_key_stops_before_the_next_score() -> None:
    # Kalshi starts moving a little before a basket's timestamp (here 50 -> 51 at 98 s for a
    # score at 100 s). The key must not carry that early move back to earlier states: it stops
    # LEAD seconds before the next score, and never uses a price older than the state itself
    p = np.r_[np.full(98, 50.0), [51.0, 51.0, 51.0, 51.0, 51.0], np.full(97, 60.0)]
    now = answer_key(p, np.array([100.0]), delay=0, horizon=20)
    assert (now[:98] == 50).all() and (now[98:100] == 51).all() and (now[100:] == 60).all()
    late = answer_key(p, np.array([100.0]), delay=12.9, horizon=20)
    assert (late[:111] == 50).all() and (late[111:113] == 51).all() and (late[113:] == 60).all()


def test_key_frame() -> None:
    plays, trades = _scored([0.50] * 103 + [0.60] * 97, score_at=100)
    for delay in bt.DELAYS:
        frame = bt.game_seconds(plays, trades, delay, LOCKED_LIKE)
        keyed = key_frame(frame, plays, delay, HORIZON)
        stale = frame["p_model"].isna()
        assert stale.equals(keyed["p_model"].isna())                  # the same stale mask
        want = answer_key(frame["p_market"].to_numpy(), np.array([100.0]), delay, HORIZON)
        assert np.allclose(keyed["p_model"][~stale], want[~stale])
        assert keyed.drop(columns="p_model").equals(frame.drop(columns="p_model"))
    assert stale.any() and (~stale).any()                             # the step trips the mask


def test_game_rows() -> None:
    plays, trades = _scored([0.50] * 103 + [0.60] * 97, score_at=100)
    rows = game_rows(plays, trades, {"home_won": 1}, params=LOCKED_LIKE)
    assert len(rows) == len(bt.DELAYS) * (3 + len(HORIZONS)) * len(bt.RULES)
    assert set(rows["forecast"]) == set(FORECASTS)
    keys = rows[rows["forecast"] == "answer key"]
    # only our model and no forecast lack a horizon: 2 forecasts x 3 delays x 2 rules
    assert set(keys["horizon"]) == set(HORIZONS) and rows["horizon"].isna().sum() == 2 * 3 * 2
    assert set(rows.loc[rows["forecast"] == "answer key, trusted", "w"]) == {1.0}
    assert set(rows.loc[rows["forecast"] == "no forecast", "w"]) == {0.0}
    # our model's rows are exactly the backtest's own
    for delay in bt.DELAYS:
        for rule in bt.RULES:
            mine = rows[(rows["forecast"] == "our model") & (rows["delay"] == delay)
                        & (rows["rule"] == rule)].iloc[0]
            assert mine["pnl_dollars"] == bt.run_game(plays, trades, 1, LOCKED_LIKE, delay, rule)["pnl_dollars"]
    without = game_rows(plays, trades, {"home_won": 1}, include_ours=False, params=LOCKED_LIKE)
    assert len(without) == len(rows) - len(bt.DELAYS) * len(bt.RULES)
    assert "our model" not in set(without["forecast"])


def test_with_ours() -> None:
    test = with_ours(pd.DataFrame(columns=["game_id", "forecast", "w", "horizon", "delay", "rule",
                                           "pnl_dollars"]), "test")
    head = test[(test["forecast"] == "our model") & (test["delay"] == 12.9) & (test["rule"] == "strict")]
    assert len(head) == 580 and np.isclose(head["pnl_dollars"].mean(), -2.2190813793103445)
    assert set(test["delay"]) == set(bt.DELAYS) and test["horizon"].isna().all()
    train = pd.DataFrame({"game_id": ["a"], "forecast": ["our model"], "pnl_dollars": [1.0]})
    assert with_ours(train, "train").equals(train)


def _made_up() -> pd.DataFrame:
    """Two games: our model makes 1 and 3 at every delay, the key 2 and 5 at 12.9 s and 4 and
    8 at 0 s, no forecast 0 and 1."""
    rows = []
    for game, (ours, key0, key12, none) in {"a": (1, 4, 2, 0), "b": (3, 8, 5, 1)}.items():
        for delay in bt.DELAYS:
            key = {0.0: key0, 3.0: key12, 12.9: key12}[delay]
            rows += [{"game_id": game, "forecast": "our model", "horizon": np.nan, "delay": delay,
                      "rule": "strict", "pnl_dollars": float(ours)},
                     {"game_id": game, "forecast": "no forecast", "horizon": np.nan, "delay": delay,
                      "rule": "strict", "pnl_dollars": float(none)},
                     {"game_id": game, "forecast": "answer key", "horizon": HORIZON, "delay": delay,
                      "rule": "strict", "pnl_dollars": float(key)}]
    return pd.DataFrame(rows)


def test_decompose() -> None:
    table = decompose(_made_up()).set_index("comparison")
    gap = table.loc["answer key - our model, 12.9 s"]
    assert gap["games"] == 2 and gap["diff"] == 1.5 and np.isclose(gap["ci95"], 1.96 * np.sqrt(0.5) / np.sqrt(2))
    assert table.loc["answer key: 0 s - 12.9 s", "diff"] == 2.5          # (2 + 3) / 2
    assert table.loc["our model: 0 s - 12.9 s", "diff"] == 0
    assert table.loc["our model - no forecast, 12.9 s", "diff"] == 1.5


def test_summarize() -> None:
    results = pd.DataFrame({"game_id": ["a", "b"], "forecast": "answer key", "w": 0.4,
                            "horizon": HORIZON, "delay": 0.0, "rule": "strict",
                            "pnl_dollars": [1.0, 3.0], "fills": [10, 30],
                            "contracts": [100.0, 300.0], "markout_cents": [1.0, -1.0]})
    row = summarize(results).iloc[0]
    assert row["pnl"] == 2 and row["fills"] == 20 and row["contracts"] == 200
    assert row["per_contract"] == 1 and row["markout"] == -0.5


TESTS = [test_score_seconds, test_answer_key, test_answer_key_stops_before_the_next_score,
         test_key_frame, test_game_rows, test_with_ours, test_decompose, test_summarize]


def report(split: str) -> str:
    results = with_ours(cm.load(NAME, split), split)
    parts = [f"All runs ({split} games):\n\n{cm.markdown(summarize(results))}"]
    for rule in bt.RULES:
        parts.append(f"Paired differences, {rule} fills, $ per game (key horizon {HORIZON:g} s):"
                     f"\n\n{cm.markdown(decompose(results, rule))}")
    return "\n\n".join(parts)


def check_reproduces(results: pd.DataFrame) -> None:
    """Training only: our model at 12.9 s under strict fills must equal the tuning sweep's
    locked row on every game, or this runner is not the backtest we tested."""
    saved = pd.read_parquet(cm.TUNE_PATH)
    saved = saved[(saved["setting"] == tune.name(cm.locked())) & (saved["rule"] == "strict")]
    mine = results[(results["forecast"] == "our model") & (results["delay"] == tune.DELAY)
                   & (results["rule"] == "strict")]
    both = mine.merge(saved, on="game_id", suffixes=("", "_saved"))
    worst = float((both["pnl_dollars"] - both["pnl_dollars_saved"]).abs().max())
    assert len(both) == len(saved) == len(mine) and worst < 1e-9, (len(both), len(saved), worst)
    print(f"check: our model reproduces the tuning sweep on all {len(both)} games (max diff {worst:g})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecast vs feed delay: the answer-key runs.")
    parser.add_argument("split", choices=["train", "test"])
    parser.add_argument("--report", action="store_true", help="the saved run's tables again")
    args = parser.parse_args()
    cm.run_unit_tests(TESTS, NAME)
    if not args.report:
        hashes = cm.preflight(NAME, args.split)
        train = args.split == "train"
        results, failures = cm.run_games(args.split, partial(game_rows, include_ours=train))
        if train:
            check_reproduces(results)
        cm.save(results, failures, NAME, args.split, hashes, horizon=HORIZON, horizons=HORIZONS,
                lead=LEAD, delays=bt.DELAYS)
    print(report(args.split))


if __name__ == "__main__":
    main()
