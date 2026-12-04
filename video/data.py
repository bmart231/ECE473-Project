"""Every real number the explainer video shows, read-only from src/ and data/processed/.

Run the unit tests:  uv run --group video python video/data.py

Thin accessors over the project's own code in src/. Each function's docstring names the src/
helper (or the notebook cell or doc table) its numbers come from:
  - Game 6 (2025 Finals, OKC at IND) replayed second by second: game6, game6_trades,
    game6_model, game6_gap, game6_basket
  - model and rule math: stern_prob, sensitivity, sensitivity_grid, worked_example, fee_cents
  - market studies: sigma_fit, model_vs_market, lead_lag_curve, lead_lag_counts
  - training and tuning: training_versions, training_buildup, model_value_by_delay,
    tuning_summary, rank_agreement, locked_setting
  - held-out test: headline, optimistic, paired_gains, win_share, by_delay, by_quarter,
    by_game_type, fill_split

Rule names: "tuned" (tune.load_locked()), "original" (the first guesses, quoting.Params()) and
"baseline" (bt.BASELINE). The saved results call them locked / default / baseline.
Money is in dollars, prices in cents, unless a name says otherwise.

Nothing here downloads (loaders get allowed=False) or writes outside video/cache/. Functions
that read data files keep their result in video/cache/data/ (json, plus a parquet file per
table), keyed by function and arguments. An entry is rebuilt when a file it depends on (its data
files, the src/ modules used here, or this file) is newer than it. Writes are atomic, so
parallel renders can share the cache.
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chapters import CACHE, ROOT  # noqa: E402

sys.path.insert(1, str(ROOT / "src"))  # the project's modules (read-only)

import functools  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass, fields  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # src modules import pyplot; never open a window
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import backtest as bt  # noqa: E402
import backtest_batch as bb  # noqa: E402
import batch_compare as bc  # noqa: E402
import compare_plots as cp  # noqa: E402
import fill_anatomy as fa  # noqa: E402
import heldout as ho  # noqa: E402
import lead_lag as ll  # noqa: E402
import quoting  # noqa: E402
import stern  # noqa: E402
import tune  # noqa: E402

FEED_DELAY = bt.DELAYS[-1]   # 12.9 s: our free feed (chapters use this, never a typed 12.9)
DELAYS = bt.DELAYS           # 0, 3, 12.9 s
SIGMA_FIT = bc.SIGMA         # 19.64: fitted on 2015-23 (sigma_results.md); chapters 3-5
SIGMA_MARKET = quoting.Params().sigma  # 22: what Kalshi prices at; the rule uses it

RULES = ("tuned", "original", "baseline")
SAVED_NAMES = {"locked": "tuned", "default": "original", "baseline": "baseline"}

GAME6_ID, GAME6_TICKER = "0042400406", "KXNBAGAME-25JUN19OKCIND-IND"
GAME6_FILES = (bb.TRAIN_DIR / f"{GAME6_ID}_plays.parquet", bb.TRAIN_DIR / f"{GAME6_ID}_trades.parquet")
TIPOFF_FILE = bc.CACHE_DIR / f"{GAME6_ID}.parquet"  # the 799-game comparison's copy of Game 6
SIGMA_RESULTS = ROOT / "sigma_results.md"

# the spec's worked example (the same state as quoting.py's tests): Q4 with 5:00 left, Kalshi
# 61 / 63, our model 66, long 30 contracts
EXAMPLE_STATE = quoting.MarketState(p_market=62, best_bid=61, best_ask=63, p_model=66,
                                    secs_left=300, position=30)


@dataclass(frozen=True)
class GameReplay:
    """One game under one rule. frame: one row per second (second, period, margin, secs_left,
    p_market, p_model, bid, ask, position, pnl); fills: second, side (+1 we bought), price,
    contracts, fee (cents); result: backtest.run_game's totals."""
    frame: pd.DataFrame
    fills: pd.DataFrame
    result: dict


# ---------------------------------------------------------------- cache

DATA_CACHE = CACHE / "data"
CODE = [Path(__file__).resolve(),
        *(Path(m.__file__) for m in (bt, bb, bc, cp, fa, ho, ll, quoting, stern, tune))]
_MISS = object()


def cached(*sources: Path):
    """Keep the function's result in DATA_CACHE, keyed by its name and arguments, and rebuild it
    when any of `sources` (the data files it reads) or CODE is newer than the entry."""
    def decorate(func):
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            arguments = {k: v.item() if isinstance(v, np.generic) else v
                         for k, v in bound.arguments.items()}
            key = f"{func.__name__}-{hashlib.sha1(repr(arguments).encode()).hexdigest()[:12]}"
            value = _read(key, [*sources, *CODE])
            if value is _MISS:
                built = time.time()  # before reading anything: a file changed meanwhile is newer
                value = func(*args, **kwargs)
                _write(key, func.__name__, arguments, built, value)
            return value
        return wrapper
    return decorate


def _read(key: str, sources: list[Path]):
    """The cached value, or _MISS if there is none or a source is newer than it."""
    try:
        entry = json.loads((DATA_CACHE / f"{key}.json").read_text(encoding="utf-8"))
        if max(s.stat().st_mtime for s in sources) > entry["built"]:
            return _MISS
        return _decode(entry["value"])
    except (OSError, ValueError, KeyError, TypeError):  # no entry yet, or unreadable: rebuild it
        return _MISS


def _write(key: str, name: str, arguments: dict, built: float, value) -> None:
    tables: dict[str, bytes] = {}
    entry = {"function": name, "arguments": repr(arguments), "built": built,
             "value": _encode(value, key, tables)}
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    for file, data in tables.items():  # the tables first, then the json that names them
        _replace(DATA_CACHE / file, data)
    _replace(DATA_CACHE / f"{key}.json", json.dumps(entry).encode("utf-8"))


def _replace(path: Path, data: bytes) -> None:
    """Write via a temp file in the same folder and os.replace, so a reader never sees half a
    file. On Windows the replace fails while another process has the target open: that copy
    stays (tables are named by their content, so it's the same; a stale json is rebuilt on
    the next call)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        try:
            os.replace(tmp, path)
        except PermissionError:
            if not path.exists():
                raise
    finally:
        tmp.unlink(missing_ok=True)


def _encode(value, key: str, tables: dict[str, bytes]):
    """value as json; each DataFrame or array goes into `tables` as parquet bytes, named by
    the key and a hash of its content."""
    def table(frame: pd.DataFrame) -> str:
        buffer = io.BytesIO()
        frame.to_parquet(buffer)
        data = buffer.getvalue()
        file = f"{key}.{hashlib.sha1(data).hexdigest()[:16]}.parquet"
        tables[file] = data
        return file

    def encode(v):
        if isinstance(v, GameReplay):
            return {"replay": {f.name: encode(getattr(v, f.name)) for f in fields(v)}}
        if isinstance(v, pd.DataFrame):
            return {"frame": table(v)}
        if isinstance(v, np.ndarray) and v.ndim == 1:
            return {"array": table(pd.DataFrame({"value": v}))}
        if isinstance(v, tuple):
            return {"tuple": [encode(x) for x in v]}
        if isinstance(v, list):
            return [encode(x) for x in v]
        if isinstance(v, dict):  # as pairs, so float and tuple keys survive
            return {"dict": [[encode(k), encode(x)] for k, x in v.items()]}
        if isinstance(v, np.generic):
            return v.item()
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise TypeError(f"can't cache a {type(v).__name__}")
    return encode(value)


def _decode(v):
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if not isinstance(v, dict):
        return v
    (tag, body), = v.items()
    if tag == "frame":
        return pd.read_parquet(DATA_CACHE / body)
    if tag == "array":
        return pd.read_parquet(DATA_CACHE / body)["value"].to_numpy()
    if tag == "tuple":
        return tuple(_decode(x) for x in body)
    if tag == "dict":
        return {_decode(k): _decode(x) for k, x in body}
    if tag == "replay":
        return GameReplay(**{k: _decode(x) for k, x in body.items()})
    raise ValueError(f"unknown cache entry {tag!r}")


# ---------------------------------------------------------------- Game 6

def _params(rule: str) -> quoting.Params:
    """The knobs behind a rule name."""
    if rule == "tuned":
        return tune.load_locked()
    if rule == "original":
        return quoting.Params()
    if rule == "baseline":
        return bt.BASELINE
    raise ValueError(f"rule must be one of {RULES}, not {rule!r}")


def _game6_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(plays, trades), from the backtest's training cache; never downloads."""
    return ll.load_game(GAME6_ID, GAME6_TICKER, allowed=False, folder=bb.TRAIN_DIR)


def _game6_info() -> pd.Series:
    """Game 6's row of the game list: home, away, home_won, ..."""
    return pd.read_parquet(bc.GAMES_PATH).set_index("game_id").loc[GAME6_ID]


def _clock(plays: pd.DataFrame, trades: pd.DataFrame) -> tuple[pd.Timestamp, int]:
    """The frame clock bt.game_seconds uses: (its first second, number of seconds)."""
    times = bt.game_seconds(plays, trades, 0.0, quoting.Params())["time"]
    return times.iloc[0], len(times)


@cached(*GAME6_FILES, bc.GAMES_PATH, tune.LOCKED_PATH)
def game6(rule: str = "tuned", delay: float = FEED_DELAY) -> GameReplay:
    """Game 6 replayed under a rule with the feed `delay` s late, conservative ("strict") fills.

    frame columns: second (0, 1, ...); period, margin (home - away), secs_left: the score as
    the bot saw it, `delay` s late (with delay 0 it's the live score); p_market (Kalshi's price
    the bot knew, cents); p_model (the rule's model, sigma 22; NaN while stale); bid, ask (the
    quotes live that second, NaN = none); position (contracts held as the second starts); pnl
    (dollars to date: cash from fills after fees, plus the position at that second's price;
    the last row is settled at 100 or 0, so it equals result["pnl_dollars"]).
    """
    params = _params(rule)
    plays, trades = _game6_tables()
    home_won = int(_game6_info()["home_won"])
    frame = bt.game_seconds(plays, trades, delay, params)
    fills = bt.simulate(frame, trades, params, "strict")
    path = bt.quote_path(frame, fills, params)
    result = bt.run_game(plays, trades, home_won, params, delay, "strict")
    if result["fills"] != len(fills):
        raise RuntimeError(f"Game 6, {rule}: run_game and simulate disagree")
    # bt._marks is the value path behind bt.score (same fees and settlement), in cents: 0 before
    # the game, then cash + position x p_market after each second, then the settlement
    value = bt._marks(fills, frame["p_market"].to_numpy(), home_won)[0] / 100
    pnl = value[1:-1].copy()
    pnl[-1] = value[-1]
    table = pd.concat([frame[["period", "margin"]].astype("int64"),
                       frame[["secs_left", "p_market", "p_model"]], path[["bid", "ask", "position"]]],
                      axis=1)
    table.insert(0, "second", np.arange(len(table)))
    return GameReplay(frame=table.assign(pnl=pnl), fills=fills, result=result)


@cached(*GAME6_FILES)
def game6_trades() -> pd.DataFrame:
    """Every Kalshi trade in Game 6 (incl. 2 min either side): second (float, on game6's frame
    clock; negative = before the first play), price (cents, P(IND wins)), contracts."""
    plays, trades = _game6_tables()
    start, _ = _clock(plays, trades)
    return pd.DataFrame({"second": (trades["time"] - start).dt.total_seconds(),
                         "price": bt._cents(trades),  # the backtest's cents (rounded like it)
                         "contracts": trades["contracts"]})


@cached(*GAME6_FILES, TIPOFF_FILE)
def game6_model(sigma: float = SIGMA_FIT, delay: float = 0.0) -> np.ndarray:
    """Our model's P(IND wins) in cents for each second of game6's frame: stern.stern_p from
    Kalshi's tip-off price (as in the 799-game comparison), the score `delay` s late
    (bt.feed_as_of)."""
    plays, trades = _game6_tables()
    start, n = _clock(plays, trades)
    feed = bt.feed_as_of(plays, start, n, delay)
    return 100 * stern.stern_p(feed["margin"], feed["secs_left"], ll.tipoff_price(GAME6_ID), sigma)


@cached(*GAME6_FILES, TIPOFF_FILE)
def game6_gap(sigma: float = SIGMA_FIT) -> float:
    """Mean |Kalshi's price - our live model| over Game 6's seconds, in cents."""
    plays, trades = _game6_tables()
    start, n = _clock(plays, trades)
    return float(np.mean(np.abs(bt.market_price(trades, start, n) - game6_model(sigma, 0.0))))


@cached(*GAME6_FILES, bc.GAMES_PATH)
def game6_basket(min_jump: float = 3.0) -> dict:
    """A Game 6 basket that Kalshi visibly reacts to, for the "we're 13 s late" example.

    Candidates: score changes of 2+ points the lead-lag study could time (ll.usable: in order,
    no other score within 20 s), in Q1-Q2. Kalshi's price is the last trade at or before each
    moment (ll.price_paths, as in the lead-lag study). Picked: the earliest whose price 5 s
    before is 30-70 cents and moves at least min_jump cents toward the scorer by 5 s after.
    Keys: second (float, frame clock), team ("IND" / "OKC"), before / after (price 5 s before /
    10 s after, cents), model_second (when the FEED_DELAY-late feed shows it).
    """
    plays, trades = _game6_tables()
    start, _ = _clock(plays, trades)
    scores = ll.scoring_events(plays)
    scores = scores[ll.usable(scores)].reset_index(drop=True)
    points = (scores["margin"] - scores["margin_before"]).to_numpy()
    prices = ll.price_paths(scores["time"], trades, np.array([-5, 5, 10]))
    before, soon, after = np.round(100 * prices, 2).T
    picked = ((np.abs(points) >= 2) & (scores["period"].to_numpy() <= 2)
              & (before >= 30) & (before <= 70) & (np.sign(points) * (soon - before) >= min_jump))
    if not picked.any():
        raise ValueError(f"no Q1-Q2 basket moves Kalshi {min_jump:g} cents within 5 s")
    i = scores.loc[picked, "time"].idxmin()
    second = (scores.loc[i, "time"] - start).total_seconds()
    info = _game6_info()
    return {"second": second, "team": info["home"] if points[i] > 0 else info["away"],
            "before": float(before[i]), "after": float(after[i]), "model_second": second + FEED_DELAY}


# ---------------------------------------------------------------- model and rule math (no files)

def stern_prob(lead: float, minutes_left: float, sigma: float = SIGMA_FIT, p_pre: float = 0.5) -> float:
    """P(home wins), 0-1, when the home team leads by `lead` with `minutes_left` to play."""
    return float(stern.stern_p(lead, 60 * minutes_left, p_pre, sigma))


def sensitivity(p_cents: float, minutes_left: float, sigma: float = SIGMA_MARKET) -> float:
    """Cents one 2-point basket would move a price of p_cents now (stern.basket_sensitivity)."""
    return 100 * float(stern.basket_sensitivity(p_cents / 100, 60 * minutes_left, sigma))


def sensitivity_grid(prices: np.ndarray, minutes_left: np.ndarray, sigma: float = SIGMA_MARKET
                     ) -> np.ndarray:
    """sensitivity() for every (minutes_left, price in cents) pair: shape
    (len(minutes_left), len(prices))."""
    p = np.asarray(prices, dtype=float)[None, :] / 100
    secs = 60 * np.asarray(minutes_left, dtype=float)[:, None]
    return 100 * stern.basket_sensitivity(p, secs, sigma)


def worked_example(rule: str = "tuned") -> dict:
    """The quoting rule's steps on EXAMPLE_STATE, from quoting.py: center, h (half-width),
    skew (shift of both quotes for the position), bid, ask (cents)."""
    params = _params(rule)
    c = quoting.center(EXAMPLE_STATE, params)
    h = quoting.half_spread(EXAMPLE_STATE, params)
    skew = quoting.skewed_center(c, h, EXAMPLE_STATE.position, params) - c
    q = quoting.quote(EXAMPLE_STATE, params)
    return {"center": c, "h": h, "skew": skew, "bid": q.bid, "ask": q.ask}


def fee_cents(price: float, contracts: int) -> int:
    """Kalshi's maker fee in cents for one order (quoting.kalshi_fee)."""
    return quoting.kalshi_fee(price, contracts)


# ---------------------------------------------------------------- market studies

def _md_table(text: str, first_header: str) -> pd.DataFrame:
    """The markdown table whose first header cell is first_header, as strings."""
    lines = text.splitlines()
    top = next((i for i, line in enumerate(lines)
                if re.match(rf"\|\s*{re.escape(first_header)}\s*\|", line)), None)
    if top is None:
        raise ValueError(f"no table starting with {first_header!r}")

    def cells(line: str) -> list[str]:
        return [c.strip().replace("−", "-") for c in line.strip().strip("|").split("|")]

    body = []
    for line in lines[top + 2:]:  # skip the |---| row
        if not line.startswith("|"):
            break
        body.append(cells(line))
    return pd.DataFrame(body, columns=cells(lines[top]))


@cached(SIGMA_RESULTS)
def sigma_fit() -> dict:
    """The sigma fit, from sigma_results.md's tables: sigma (pooled 2015-23), val_live /
    val_elo (2024-25 log loss: live model / pregame Elo alone), within_3 (calibration buckets
    within 3 points of the diagonal, of 40) and buckets (quarter, predicted, actual)."""
    text = SIGMA_RESULTS.read_text(encoding="utf-8")
    pooled = re.search(r"Pooled \([^)]*\): \*\*([\d.]+)\*\*", text)
    if pooled is None:
        raise ValueError(f"{SIGMA_RESULTS.name}: no 'Pooled (...): **sigma**' line")
    scores = _md_table(text, "Set")
    valid = scores[scores["Set"].str.startswith("Valid")].set_index("Model")["Log loss"].astype(float)
    calibration = _md_table(text, "Quarter")
    gap = calibration["Gap"].astype(float)
    return {"sigma": float(pooled.group(1)), "val_live": float(valid["Live"]),
            "val_elo": float(valid["Baseline"]),
            "within_3": int((np.round(gap.abs() * 1000) <= 30).sum()),  # in thousandths: exact
            "buckets": pd.DataFrame({"quarter": calibration["Quarter"].astype(int),
                                     "predicted": calibration["Predicted"].astype(float),
                                     "actual": calibration["Actual"].astype(float)})}


@cached(bc.MINUTES_PATH)
def model_vs_market() -> dict:
    """The 799-game comparison (the model from Kalshi's tip-off price, sigma 19.64): n_games;
    diff, diff_ci95 (log loss, model - market, each game counted once); elo_minus_kalshi(_ci95)
    (pregame log loss, Elo - Kalshi's tip-off price, one row per game as in
    compare_plots.per_game); calib (source "model" / "market", predicted, actual, actual_ci95:
    10 bins of the prediction, home win rate in each)."""
    df = bc.load_results()
    diff = bc.score_table(df).set_index("value").loc["model, tip-off prior - market"]
    games = cp.per_game(df)
    y = games["home_won"].to_numpy()
    pregame = (bc.log_loss_rows(y, games["prior_elo"].to_numpy())
               - bc.log_loss_rows(y, games["prior_tipoff"].to_numpy()))
    calib = []
    for source, column in (("model", "p_model_tipoff"), ("market", "mid")):
        table = bc.calibration(df, column)
        calib.append(pd.DataFrame({"source": source, "predicted": table[("mean", "predicted")],
                                   "actual": table[("mean", "actual")],
                                   "actual_ci95": table[("ci95", "actual")]}))
    return {"n_games": int(diff["games"]), "diff": float(diff["mean"]),
            "diff_ci95": float(diff["ci95"]), "elo_minus_kalshi": float(pregame.mean()),
            "elo_minus_kalshi_ci95": float(1.96 * pregame.std(ddof=1) / np.sqrt(len(pregame))),
            "calib": pd.concat(calib, ignore_index=True)}


@cached(ll.EVENTS_PATH)
def lead_lag_curve() -> pd.DataFrame:
    """Kalshi's average reaction to a scoring play (lead-lag event study), per offset -20..20 s
    from our play timestamp: share (of the move done by +20 s) with its 95% band share_lo /
    share_hi, and trade_rate (trades per second, x the rate at the window's start). The same
    curves lead_lag_plots.response / activity draw (ll.response_curve, ll.activity_curve)."""
    events = ll.load_events()
    response, activity = ll.response_curve(events), ll.activity_curve(events)
    return pd.DataFrame({"offset": response["offset"], "share": response["share"],
                         "share_lo": response["share_lo"], "share_hi": response["share_hi"],
                         "trade_rate": activity["ratio"]})


@cached(ll.EVENTS_PATH)
def lead_lag_counts() -> tuple[int, int]:
    """(games, scoring plays) in the lead-lag event study."""
    events = ll.load_events()
    return int(events["game_id"].nunique()), len(events)


# ---------------------------------------------------------------- training and tuning

@cached(bb.RESULTS_PATH)
def training_versions() -> pd.DataFrame:
    """bb.summarize of the training backtest at FEED_DELAY, strict fills, indexed by (width,
    center, guard): games, pnl, vs_baseline (with _ci95), fills, markout_cents, ..."""
    return bb.summarize(pd.read_parquet(bb.RESULTS_PATH)).xs((FEED_DELAY, "strict"),
                                                             level=("delay", "rule"))


@cached(bb.RESULTS_PATH)
def training_buildup() -> dict:
    """The original rule's gain over the baseline on training games, built up a step at a time
    ($ per game): width (sensitivity width alone), guard (+ the jump guard), model (+ the model
    in the center), total; and baseline_pnl, original_pnl (each one's own profit).

    The four build-up values are in whole cents, each step the difference of the rounded running
    totals (width alone, then + guard, then + model), so a waterfall's labels add up to its total
    on screen. Spec section 9 derives its steps this way (unrounded, the guard's step is 4.1675).
    """
    versions = training_versions()
    steps = [("sensitivity", "market", "off"), ("sensitivity", "market", "on"),
             ("sensitivity", "blend", "on")]
    width, guarded, full = (round(float(versions.loc[k, "vs_baseline"]), 2) for k in steps)
    return {"width": width, "guard": round(guarded - width, 2), "model": round(full - guarded, 2),
            "total": full, "baseline_pnl": float(versions.loc[tuple(bb.BASELINE.values()), "pnl"]),
            "original_pnl": float(versions.loc[steps[-1], "pnl"])}


@cached(bb.RESULTS_PATH)
def model_value_by_delay() -> dict[float, float]:
    """What the model in the center adds ($ per game, training games, strict fills): the blend
    minus the market-only center, sensitivity width and guard on, at each feed delay."""
    pnl = bb.summarize(pd.read_parquet(bb.RESULTS_PATH)).xs("strict", level="rule")["pnl"]
    return {d: float(pnl[("sensitivity", "blend", "on", d)] - pnl[("sensitivity", "market", "on", d)])
            for d in DELAYS}


@cached(tune.RESULTS_PATH)
def tuning_summary() -> pd.DataFrame:
    """tune.summarize of the 568 tuned settings (strict fills, FEED_DELAY), best first: the knob
    columns (w, b, jump, cooldown, stale_jump), setting, games, pnl (with pnl_ci95), pnl_early,
    pnl_late, fills, vs_default, vs_baseline, markout_cents, ..."""
    results = pd.read_parquet(tune.RESULTS_PATH)
    return tune.summarize(results[results["rule"] == "strict"])


@cached(tune.RESULTS_PATH)
def rank_agreement() -> float:
    """Rank correlation of the settings' profits, earlier vs later half of the training games."""
    return tune.split_agreement(tuning_summary())


def locked_setting() -> dict:
    """The contents of tuned_params.json: params, setting, chosen_by, train (its training
    numbers), ..."""
    return json.loads(tune.LOCKED_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- held-out test

HEADLINE_COLUMNS = ["games", "pnl", "pnl_ci95", "vs_baseline", "vs_baseline_ci95", "vs_default",
                    "vs_default_ci95", "fills", "markout_cents"]


def _heldout() -> pd.DataFrame:
    """The saved held-out run, one row per game x setting x delay x fill rule."""
    return pd.read_parquet(ho.RESULTS_PATH)


def _three_rules(rule: str) -> pd.DataFrame:
    """ho.summarize at FEED_DELAY under a fill rule, indexed tuned / original / baseline."""
    summary = ho.summarize(_heldout()).xs((FEED_DELAY, rule), level=("delay", "rule"))
    return summary.rename(index=SAVED_NAMES).reindex(list(RULES))[HEADLINE_COLUMNS]


@cached(ho.RESULTS_PATH)
def headline() -> pd.DataFrame:
    """Held-out results per game, FEED_DELAY, conservative fills, index tuned / original /
    baseline: games, pnl, vs_baseline, vs_default (each with _ci95), fills, markout_cents."""
    return _three_rules("strict")


@cached(ho.RESULTS_PATH)
def optimistic() -> pd.DataFrame:
    """headline() under optimistic ("touch") fills."""
    return _three_rules("touch")


@cached(ho.RESULTS_PATH)
def paired_gains() -> np.ndarray:
    """Each held-out game's tuned minus baseline profit ($, FEED_DELAY, strict), by game id.
    Their mean is headline()'s vs_baseline."""
    rows = _heldout()
    rows = rows[(rows["delay"] == FEED_DELAY) & (rows["rule"] == "strict")]
    pnl = rows.pivot(index="game_id", columns="setting", values="pnl_dollars")[["locked", "baseline"]]
    return (pnl["locked"] - pnl["baseline"]).dropna().to_numpy()


@cached(ho.RESULTS_PATH)
def win_share() -> float:
    """Share of held-out games where the tuned rule made more than the baseline."""
    return float((paired_gains() > 0).mean())


@cached(ho.RESULTS_PATH)
def by_delay() -> pd.DataFrame:
    """The tuned rule's held-out profit per game at each feed delay (index 0, 3, 12.9), strict
    fills: pnl, pnl_ci95, markout_cents."""
    summary = ho.summarize(_heldout()).xs(("locked", "strict"), level=("setting", "rule"))
    return summary[["pnl", "pnl_ci95", "markout_cents"]]


@cached(ho.RESULTS_PATH)
def by_quarter() -> pd.DataFrame:
    """Held-out profit per game by quarter (ho.by_segment; FEED_DELAY, strict), index q1..q4, ot
    (ot: per overtime game): games, tuned, baseline, gain (tuned - baseline), gain_ci95."""
    table = ho.by_segment(_heldout()).xs((FEED_DELAY, "strict"), level=("delay", "rule"))
    tuned, base = table.loc["locked"], table.loc["baseline"]
    return pd.DataFrame({"games": tuned["games"], "tuned": tuned["pnl"], "baseline": base["pnl"],
                         "gain": tuned["vs_baseline"], "gain_ci95": tuned["vs_baseline_ci95"]}
                        ).reindex(list(bt.SEGMENTS))


@cached(ho.RESULTS_PATH)
def by_game_type() -> pd.DataFrame:
    """Held-out profit per game in close and lopsided games (ho.by_game_type; FEED_DELAY,
    strict), index close / lopsided: games, tuned, tuned_ci95, baseline, baseline_ci95."""
    table = ho.by_game_type(_heldout()).xs((FEED_DELAY, "strict"), level=("delay", "rule"))
    tuned, base = table.loc["locked"], table.loc["baseline"]
    return pd.DataFrame({"games": tuned["games"], "tuned": tuned["pnl"],
                         "tuned_ci95": tuned["pnl_ci95"], "baseline": base["pnl"],
                         "baseline_ci95": base["pnl_ci95"]}).reindex(["close", "lopsided"])


@cached(fa.FILLS_PATH)
def fill_split() -> pd.DataFrame:
    """Exploratory (fill_anatomy.py), held-out games, tuned rule, index close / lopsided:
    spread_c, inventory_c (cents per contract: spread earned, and where the price went after
    we traded) and against_trend ($ per game from fills against the previous 2-minute move).
    Computed as notebooks/backtest_results.ipynb does, from fa.per_game."""
    fills = pd.read_parquet(fa.FILLS_PATH)
    held = fills[fills["games"] == "held-out"]
    split = fa.per_game(held.assign(all="all fills"), ["all"]).xs("all fills", level="all")
    trend = fa.per_game(held.assign(trend=fa.trend_label(held)), ["trend"])["profit_dollars"]
    return pd.DataFrame({"spread_c": 100 * split["spread_dollars"] / split["contracts"],
                         "inventory_c": 100 * split["inventory_dollars"] / split["contracts"],
                         "against_trend": trend.xs("against the trend", level="trend")}
                        ).reindex(["close", "lopsided"]).rename_axis("game_type")


# ---------------------------------------------------------------- unit tests (spec section 9)

def test_game6():
    r = {k: game6(k).result for k in ("tuned", "original", "baseline")}
    assert (round(r["tuned"]["pnl_dollars"], 2), r["tuned"]["fills"]) == (14.44, 6)
    assert (round(r["original"]["pnl_dollars"], 2), r["original"]["fills"]) == (9.54, 39)
    assert (round(r["baseline"]["pnl_dollars"], 2), r["baseline"]["fills"]) == (-10.01, 202)
    t = game6("tuned")
    assert abs(t.frame["pnl"].iloc[-1] - r["tuned"]["pnl_dollars"]) < 0.01
    assert t.frame.loc[t.frame["period"] == 4, "bid"].isna().all()       # no Q4 quotes
    assert (t.fills["side"] * t.fills["contracts"]).sum() == 20           # ends long 20


def test_model_numbers():
    assert round(stern_prob(5, 12), 3) == 0.695 and round(stern_prob(5, 2), 3) == 0.894
    assert [round(stern_prob(10, 24, s), 3) for s in (12, 16, 19.64)] == [0.881, 0.812, 0.764]
    assert 3.5 <= sensitivity(50, 48) <= 4.5 and 16 <= sensitivity(50, 2) <= 18
    assert 2.0 <= game6_gap() <= 4.0
    f = sigma_fit()
    assert (f["sigma"], round(f["val_live"], 4), round(f["val_elo"], 4), f["within_3"]) == (19.64, 0.4603, 0.6145, 35)


def test_rule_numbers():
    assert {k: worked_example("tuned")[k] for k in ("bid", "ask")} == {"bid": 54, "ask": 69}
    assert {k: worked_example("original")[k] for k in ("bid", "ask")} == {"bid": 58, "ask": 66}
    assert round(worked_example("tuned")["h"], 2) == 6.86


def test_market_studies():
    m = model_vs_market()
    assert (round(m["diff"], 4), round(m["diff_ci95"], 4)) == (0.0003, 0.0037)
    c = lead_lag_curve()
    i = int(np.argmax(c["share"].to_numpy() >= 0.5))       # first offset at or past half
    s0, s1 = c["share"].iloc[i - 1], c["share"].iloc[i]
    half = c["offset"].iloc[i - 1] + (0.5 - s0) / (s1 - s0)  # interpolate the crossing
    assert 2.8 <= half <= 3.5 and 0.15 <= np.interp(0, c["offset"], c["share"]) <= 0.25
    assert lead_lag_counts() == (150, 8105)


def test_training_and_tuning():
    b = training_buildup()
    assert [round(b[k], 2) for k in ("width", "guard", "model", "total")] == [39.40, 4.16, 1.75, 45.31]
    assert [round(v, 2) for v in model_value_by_delay().values()] == [8.70, 5.08, 1.75]
    t = tuning_summary()
    assert len(t) == 568 and round(rank_agreement(), 2) == 0.99


def test_heldout_numbers():
    h = headline()
    assert [round(h.loc[k, "pnl"], 2) for k in ("tuned", "original", "baseline")] == [-2.22, -12.05, -48.66]
    assert (round(h.loc["tuned", "vs_baseline"], 2), round(h.loc["tuned", "vs_baseline_ci95"], 2)) == (46.44, 4.76)
    assert len(paired_gains()) == 580 and 0.905 <= win_share() <= 0.915
    assert [round(v, 2) for v in by_delay()["pnl"]] == [-0.02, -1.77, -2.22]
    assert round(by_quarter().loc["q4", "gain"], 2) == 25.88
    g = by_game_type()
    assert (g.loc["close", "games"], g.loc["lopsided", "games"]) == (230, 350)
    assert (round(g.loc["close", "tuned"], 2), round(g.loc["lopsided", "tuned"], 2)) == (-0.16, -3.57)
    s = fill_split()
    assert (round(s.loc["lopsided", "against_trend"], 2), round(s.loc["close", "against_trend"], 2)) == (-2.32, 1.15)


TESTS = [test_game6, test_model_numbers, test_rule_numbers, test_market_studies,
         test_training_and_tuning, test_heldout_numbers]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (data): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
