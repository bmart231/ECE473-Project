"""Two dynamic quoting rules, compared with our current (locked) market maker as the baseline.

  SV   surprise-volatility scaling. The locked rule, but its half-spread is multiplied by v^k,
       where v = how much Kalshi's price actually moved over the last WINDOW seconds / how much
       the Stern model expected it to move given the price and the clock. k = 0 is the locked
       rule exactly. Tuned: b (spread width) and k.
  OPT  per-second optimizer. Every second, for each side separately, post the half-spread h in
       1..H_MAX cents with the highest expected profit in the current state, or nothing on that
       side if no h is expected to make money:
           h* = argmax_h  E[ contracts filled(h) * (price 60 s later - our price) - fee | state ]
       (mirrored for the ask). The expectation is the average over every second of the
       training games in the same state, for every h, using real trades for the fills.
       State = basket sensitivity, seconds since a 2c jump, v, and our model's lean toward this
       side (model price - market price). The jump guard is replaced: right after a jump, if
       nothing is expected to pay, OPT simply posts nothing.
  FIXED the locked rule with b retuned the same way as SV but k = 0: shows how much of SV's
       change is the dynamic part and how much is just a different fixed width.

Both keep the locked center (w), lean (q_max), size and price limits, so only the spread
decision changes. Everything runs at the measured 12.9 s feed delay.

Run:  uv run python src/dynamic.py --cv            # 5-fold check on the training games
      uv run python src/dynamic.py --lock          # choose on ALL training games, save
      uv run python src/dynamic.py --test          # says what it would do
      uv run python src/dynamic.py --test --confirm  # THE one run on the 2026-27 games

Fair comparison on training games: SV/FIXED settings are picked on 4/5 of the games and scored
on the other 1/5 (rotating); OPT's table is learned the same way. The baseline was tuned on all
792 training games, which if anything flatters it there.
"""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

import backtest as bt
import batch_compare as bc
import lead_lag as ll
import stern
import this_season
from quoting import EPS, MAKER_FEE, Params, Quote
from tune import load_locked

LOCKED = load_locked()                  # the baseline: w=0.4 b=0.6 J=2 T=15
DELAY = bt.DELAYS[-1]                   # 12.9 s
WINDOW = 300                            # seconds of price history in v
V_CLIP = (0.25, 4.0)                    # v is kept in this range
MIN_EXPECTED = 1.0                      # cents^2 of expected movement in the window; below: v = 1
H_MAX = 20                              # OPT tries h = 1..H_MAX cents
MIN_CELL_FILLS = 300                    # OPT: fewer fills than this in a state -> use a coarser state
SV_GRID = {"b": (0.4, 0.6, 0.8, 1.0, 1.25), "k": (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)}
MIN_FILLS = 5                           # SV/FIXED picks must average at least this many fills a game
FOLDS, SEED = 5, 473

# OPT's state bins (edges set from 24 training games: roughly equal shares)
SENS_EDGES = (1.3, 2.7, 3.8, 4.8)       # basket sensitivity, cents
SINCE_EDGES = (5.0, 15.0, 60.0)         # seconds since a 2c jump
V_EDGES = (0.6, 1.0)
LEAN_EDGES = (-1.0, 1.0)                # model - market toward this side, cents (+ = favors us)
SHAPE = (len(SENS_EDGES) + 1, len(SINCE_EDGES) + 1, len(V_EDGES) + 1, len(LEAN_EDGES) + 2)  # +1: stale
N_CELLS = int(np.prod(SHAPE))

OUT = bc.PROCESSED / "dynamic"
CV_PATH = OUT / "cv_results.parquet"
PASS1_PATH = OUT / "pass1_results.parquet"     # training: baseline + every SV setting, per game
LOCK_PATH = OUT / "dynamic_locked.json"
TABLE_PATH = OUT / "opt_table.npz"
TEST_PATH = OUT / "test_results.parquet"
TEST_RECORD = OUT / "test_run.json"


# ---------------------------------------------------------------- the state, every second

def surprise_vol(p_market: np.ndarray, secs_left: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """v for each second: sqrt(sum of squared 1 s price changes / the Stern model's expected
    variance) over the last `window` seconds, clipped to V_CLIP. Expected variance per second
    is (100 phi(z))^2 * (game clock that ran) / secs_left, z = Phi^-1(p) (stern.p_volatility).
    When the clock barely ran (halftime, long stoppages) v = 1."""
    p = np.asarray(p_market, dtype=float)
    left = np.asarray(secs_left, dtype=float)
    q = np.clip(p / 100, 0.005, 0.995)
    ran = np.r_[0.0, np.maximum(left[:-1] - left[1:], 0.0)]  # OT resets the clock up: 0
    expected = (100 * np.exp(-ndtri(q) ** 2 / 2) / math.sqrt(2 * math.pi)) ** 2 * ran / np.maximum(left, 30.0)
    realized = np.r_[0.0, np.diff(p)] ** 2

    def rolling(x: np.ndarray) -> np.ndarray:
        c = np.cumsum(x)
        return c - np.r_[np.zeros(window), c[:-window]][:len(c)]

    e, r = rolling(expected), rolling(realized)
    v = np.where(e > MIN_EXPECTED, np.sqrt(r / np.maximum(e, 1e-12)), 1.0)
    return np.clip(v, *V_CLIP)


def features(frame: pd.DataFrame, params: Params = LOCKED) -> dict[str, np.ndarray]:
    """Per-second arrays both rules read: price, center, sensitivity, v, since_jump, lean."""
    p = frame["p_market"].to_numpy(dtype=float)
    model = frame["p_model"].to_numpy(dtype=float)
    sens = 100 * stern.basket_sensitivity(p / 100, frame["secs_left"].to_numpy(dtype=float), params.sigma)
    center = np.where(np.isnan(model), p, params.w * model + (1 - params.w) * p)
    return {"p": p, "center": center, "sens": sens,
            "v": surprise_vol(p, frame["secs_left"].to_numpy()),
            "since": frame["since_jump"].to_numpy(dtype=float), "lean": model - p}


def cells(f: dict[str, np.ndarray], side: int) -> np.ndarray:
    """OPT's state cell of every second for one side (+1 bid, -1 ask)."""
    lean = side * f["lean"]
    lean_bin = np.where(np.isnan(lean), 0, 1 + np.digitize(np.nan_to_num(lean), LEAN_EDGES))
    idx = (np.digitize(f["sens"], SENS_EDGES), np.digitize(f["since"], SINCE_EDGES),
           np.digitize(f["v"], V_EDGES), lean_bin)
    return np.ravel_multi_index(idx, SHAPE)


# ---------------------------------------------------------------- quotes and the simulator

def make_quote(center: float, p: float, h_bid: float | None, h_ask: float | None, skew_h: float,
               position: float, params: Params) -> Quote | None:
    """quoting.quote's steps 3 and 5 with a half-spread per side (None: that side not posted).
    With h_bid = h_ask = skew_h = half_spread it returns exactly what quoting.quote does."""
    lean = max(-1.0, min(1.0, position / params.q_max))
    c = center - lean * skew_h
    bid = ask = None
    if h_bid is not None and position < params.q_max:
        bid = max(min(math.floor(c - h_bid + EPS), math.ceil(p - EPS) - 1), 1)
    if h_ask is not None and position > -params.q_max:
        ask = min(max(math.ceil(c + h_ask - EPS), math.floor(p + EPS) + 1), 99)
    if bid is None and ask is None:
        return None
    return Quote(bid=bid, ask=ask, size=params.size)


def sv_quoter(f: dict[str, np.ndarray], params: Params, k: float):
    """SV: the locked rule (guard, price limits) with half-spread (a + b sens) v^k."""
    h = np.maximum(params.h_min, (params.a + params.b * f["sens"]) * f["v"] ** k)
    ok = (f["since"] >= params.cooldown) & (f["p"] >= params.edge) & (f["p"] <= 100 - params.edge)

    def quote_at(r: int, position: float) -> Quote | None:
        if not ok[r]:
            return None
        return make_quote(f["center"][r], f["p"][r], h[r], h[r], h[r], position, params)
    return quote_at


def opt_quoter(f: dict[str, np.ndarray], table: np.ndarray, params: Params = LOCKED):
    """OPT: each side's h from table[cell] (0: don't post); the lean uses the locked width."""
    hb, ha = table[cells(f, +1)], table[cells(f, -1)]
    skew = np.maximum(params.h_min, params.a + params.b * f["sens"])
    ok = (f["p"] >= params.edge) & (f["p"] <= 100 - params.edge)

    def quote_at(r: int, position: float) -> Quote | None:
        if not ok[r]:
            return None
        return make_quote(f["center"][r], f["p"][r], hb[r] or None, ha[r] or None, skew[r], position, params)
    return quote_at


def _trade_arrays(frame: pd.DataFrame, trades: pd.DataFrame):
    """Each live trade's second (from the frame's start), cents, contracts, taker_home."""
    second = ((trades["time"] - frame["time"].iloc[0]) // pd.Timedelta(seconds=1)).to_numpy()
    live = (second >= bt.LATENCY) & (second < len(frame))
    return (second[live], bt._cents(trades)[live], trades["contracts"].to_numpy(dtype=float)[live],
            trades["taker_home"].to_numpy()[live])


def simulate(frame: pd.DataFrame, trades: pd.DataFrame, quote_at, params: Params,
             rule: str = "strict") -> pd.DataFrame:
    """backtest.simulate with the quote for second s from quote_at(s - LATENCY, position)."""
    second, cents, contracts, taker_buys = _trade_arrays(frame, trades)
    seconds, first = np.unique(second, return_index=True)
    position, fills = 0.0, []
    for s, lo, hi in zip(seconds, first, np.r_[first[1:], len(second)]):
        q = quote_at(s - bt.LATENCY, position)
        if q is None:
            continue
        bought, sold = bt.matched(q, cents[lo:hi], contracts[lo:hi], taker_buys[lo:hi], position, params, rule)
        for side, price, size in ((1, q.bid, bought), (-1, q.ask, sold)):
            if price is not None and size > 0:
                fills.append((s, side, price, size, _fee(price, size)))
                position += side * size
    return bt.fill_table(fills)


def _fee(price, contracts):
    """quoting.kalshi_fee for arrays: maker fee in cents, rounded up per order (0 if no fill)."""
    raw = MAKER_FEE * np.asarray(contracts, dtype=float) * np.asarray(price) * (100 - np.asarray(price)) / 100
    return np.ceil(raw - EPS)


# ---------------------------------------------------------------- learning OPT's table

def opt_stats(frame: pd.DataFrame, trades: pd.DataFrame, home_won: int, f: dict[str, np.ndarray],
              params: Params = LOCKED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One game's evidence for OPT, both sides pooled (an ask is a mirrored bid):
    value[cell, h-1]: sum over seconds of contracts filled * (markout) - fee, in cents, for a
    flat bot quoting at half-spread h; fills[cell, h-1]: seconds with a fill; seconds[cell]:
    seconds in that state (the denominator of expected profit per second). Strict fills."""
    n = len(frame)
    value = np.zeros((N_CELLS, H_MAX))
    fills = np.zeros((N_CELLS, H_MAX))
    seconds = np.zeros(N_CELLS)
    rows = np.arange(n - bt.LATENCY)                               # decision rows
    active = rows[(f["p"][rows] >= params.edge) & (f["p"][rows] <= 100 - params.edge)]
    second, cents, contracts, _ = _trade_arrays(frame, trades)
    r_of_trade = second - bt.LATENCY
    settle = 100.0 * home_won
    p = f["p"]
    later = np.where(np.arange(n) + bt.MARKOUT_SECS < n,
                     p[np.minimum(np.arange(n) + bt.MARKOUT_SECS, n - 1)], settle)  # by fill second
    hs = np.arange(1, H_MAX + 1)
    for side in (+1, -1):
        cell = cells(f, side)
        np.add.at(seconds, cell[active], 1)
        c, pr = f["center"][:, None], p[:, None]
        if side == 1:
            price = np.maximum(np.minimum(np.floor(c - hs + EPS), np.ceil(pr - EPS) - 1), 1)
        else:
            price = np.minimum(np.maximum(np.ceil(c + hs - EPS), np.floor(pr + EPS) + 1), 99)
        quoted = np.zeros(n, dtype=bool)
        quoted[active] = True
        t_ok = quoted[r_of_trade]
        r, cts = r_of_trade[t_ok], contracts[t_ok]
        through = (cents[t_ok, None] < price[r]) if side == 1 else (cents[t_ok, None] > price[r])
        volume = np.zeros((n, H_MAX))
        np.add.at(volume, r, through * cts[:, None])
        filled = np.minimum(volume, params.size)
        hit = filled[active] > 0
        if not hit.any():
            continue
        rr = active
        gain = side * (later[rr + bt.LATENCY][:, None] - price[rr])
        val = filled[rr] * gain - _fee(price[rr], filled[rr])
        np.add.at(value, cell[rr], np.where(hit, val, 0.0))
        np.add.at(fills, cell[rr], hit)
    return value, fills, seconds


def choose(value: np.ndarray, fills: np.ndarray, min_fills: int = MIN_CELL_FILLS) -> np.ndarray:
    """OPT's table: best h (cents) per cell, 0 = don't post. A state with fewer than min_fills
    fills (at the tightest h) borrows a coarser state: drop v, then the model lean, then the
    time since a jump."""
    v, n = value.reshape(*SHAPE, H_MAX), fills.reshape(*SHAPE, H_MAX)
    levels = [(v, n)]
    for axes in ((2,), (2, 3), (1, 2, 3)):
        levels.append((v.sum(axis=axes, keepdims=True) + 0 * v, n.sum(axis=axes, keepdims=True) + 0 * n))
    best = np.zeros(SHAPE, dtype=int)
    done = np.zeros(SHAPE, dtype=bool)
    for lv, ln in levels:
        use = ~done & (ln[..., 0] >= min_fills)
        h = lv.argmax(axis=-1)
        pick = np.where(np.take_along_axis(lv, h[..., None], -1)[..., 0] > 0, h + 1, 0)
        best[use], done[use] = pick[use], True
    lv = levels[-1][0]                                     # whatever is left: coarsest level
    h = lv.argmax(axis=-1)
    pick = np.where(np.take_along_axis(lv, h[..., None], -1)[..., 0] > 0, h + 1, 0)
    best[~done] = pick[~done]
    return best.ravel()


# ---------------------------------------------------------------- one game, many rules

def _load(row: dict, folder: Path):
    plays, trades = ll.load_game(row["game_id"], row["ticker"], allowed=False, folder=folder)
    frame = bt.game_seconds(plays, trades, DELAY, LOCKED)
    return trades, frame, features(frame)


def _score(name: str, fills: pd.DataFrame, f, home_won: int, rule: str, **labels) -> dict:
    return {"rule_name": name, "rule": rule, **labels, **bt.score(fills, f["p"], home_won)}


def game_pass1(job: tuple) -> tuple[list[dict], tuple]:
    """Training pass: the baseline, every SV grid point (strict), and OPT's evidence."""
    row, folder = job
    trades, frame, f = _load(row, folder)
    hw = int(row["home_won"])
    rows = [_score("baseline", bt.simulate(frame, trades, LOCKED), f, hw, "strict")]
    for b in SV_GRID["b"]:
        params = replace(LOCKED, b=b)
        for k in SV_GRID["k"]:
            fills = simulate(frame, trades, sv_quoter(f, params, k), params)
            rows.append(_score("sv", fills, f, hw, "strict", b=b, k=k))
    for r in rows:
        r["game_id"] = row["game_id"]
    return rows, (row["game_id"], *opt_stats(frame, trades, hw, f))


def game_opt(job: tuple) -> list[dict]:
    """OPT with a given table on one game, under the given fill rules."""
    row, folder, table, rules, label = job
    trades, frame, f = _load(row, folder)
    out = []
    for rule in rules:
        fills = simulate(frame, trades, opt_quoter(f, table), LOCKED, rule)
        out.append(_score("opt", fills, f, int(row["home_won"]), rule, fold=label) | {"game_id": row["game_id"]})
    return out


def run_parallel(func, jobs: list, workers: int, label: str) -> tuple[list, list]:
    results, failures = [], []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(func, job): job[0]["game_id"] for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                results.append(future.result())
            except Exception as error:
                failures.append({"game_id": futures[future], "error": f"{type(error).__name__}: {error}"})
            if i % 50 == 0 or i == len(jobs):
                print(f"  {label}: {i}/{len(jobs)} games ({len(failures)} failed)", flush=True)
    return results, failures


# ---------------------------------------------------------------- picking SV / FIXED settings

def pick_sv(results: pd.DataFrame, games: set, fixed: bool) -> tuple[float, float]:
    """(b, k) with the highest mean strict profit over `games` among settings averaging at
    least MIN_FILLS fills; fixed=True only looks at k = 0."""
    sv = results[(results["rule_name"] == "sv") & results["game_id"].isin(games)]
    if fixed:
        sv = sv[sv["k"] == 0]
    table = sv.groupby(["b", "k"]).agg(pnl=("pnl_dollars", "mean"), fills=("fills", "mean"))
    table = table[table["fills"] >= MIN_FILLS]
    b, k = table["pnl"].idxmax()
    return float(b), float(k)


def folds(game_ids: list[str]) -> dict[str, int]:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(sorted(game_ids))
    return {g: i % FOLDS for i, g in enumerate(order)}


def paired(table: pd.DataFrame, base: str = "baseline") -> pd.DataFrame:
    """Per rule: games, mean profit ($/game) with 95% interval, mean difference with the
    baseline on the same games with its 95% interval, fills, markout. table: one row per
    game_id x rule_name (one fill rule)."""
    wide = table.pivot_table(index="game_id", columns="rule_name", values="pnl_dollars")
    out = []
    for name in wide.columns:
        g = table[table["rule_name"] == name]
        diff = (wide[name] - wide[base]).dropna()
        size = g["contracts"].sum()
        out.append({"rule": name, "games": len(g), "pnl": g["pnl_dollars"].mean(),
                    "pnl_ci95": 1.96 * g["pnl_dollars"].std() / math.sqrt(len(g)),
                    "vs_baseline": diff.mean(), "vs_baseline_ci95": 1.96 * diff.std() / math.sqrt(len(diff)),
                    "fills": g["fills"].mean(),
                    "markout_cents": (g["markout_cents"].fillna(0) * g["contracts"]).sum() / size if size else np.nan})
    return pd.DataFrame(out).set_index("rule").round(3)


# ---------------------------------------------------------------- the three runs

def training_games() -> pd.DataFrame:
    return pd.read_parquet(bc.GAMES_PATH)


def cv(workers: int, n: int | None = None) -> None:
    games = training_games()
    if n:
        games = games.head(n)
    jobs = [(row, ll.CACHE_DIR) for row in games.to_dict("records")]
    print(f"pass 1: baseline + {len(SV_GRID['b']) * len(SV_GRID['k'])} SV settings + OPT evidence on {len(jobs)} games")
    out, failures = run_parallel(game_pass1, jobs, workers, "pass 1")
    results = pd.DataFrame([r for rows, _ in out for r in rows])
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_parquet(PASS1_PATH)
    stats = {gid: (v, fl, s) for _, (gid, v, fl, s) in out}
    fold_of = folds(list(stats))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "train_stats.npz", ids=np.array(list(stats)),
                        value=np.stack([s[0] for s in stats.values()]),
                        fills=np.stack([s[1] for s in stats.values()]),
                        seconds=np.stack([s[2] for s in stats.values()]))

    # SV and FIXED: pick on the other folds, score on this one
    picked, chosen = [], []
    for k in range(FOLDS):
        held = {g for g, f in fold_of.items() if f == k}
        rest = set(fold_of) - held
        for name, fixed in (("fixed", True), ("sv", False)):
            b, kk = pick_sv(results, rest, fixed)
            chosen.append({"fold": k, "rule": name, "b": b, "k": kk})
            sel = results[(results["rule_name"] == "sv") & (results["b"] == b) & (results["k"] == kk)
                          & results["game_id"].isin(held)]
            picked.append(sel.assign(rule_name=name, fold=k))
    # OPT: learn on the other folds, run on this one
    tables, opt_jobs = {}, []
    by_id = {r["game_id"]: r for r in games.to_dict("records")}
    for k in range(FOLDS):
        rest = [g for g, f in fold_of.items() if f != k]
        tables[k] = choose(sum(stats[g][0] for g in rest), sum(stats[g][1] for g in rest))
        opt_jobs += [(by_id[g], ll.CACHE_DIR, tables[k], ("strict",), k) for g, f in fold_of.items() if f == k]
    print(f"pass 2: OPT on each held-out fold ({len(opt_jobs)} games)")
    opt_out, opt_fail = run_parallel(game_opt, opt_jobs, workers, "pass 2")
    opt = pd.DataFrame([r for rows in opt_out for r in rows])

    base = results[results["rule_name"] == "baseline"].assign(fold=lambda d: d["game_id"].map(fold_of))
    cv_table = pd.concat([base, *picked, opt], ignore_index=True)
    cv_table.to_parquet(CV_PATH)
    pd.DataFrame(chosen).to_csv(OUT / "cv_choices.csv", index=False)
    print("\nSettings picked in each fold (on the other 4/5):")
    print(pd.DataFrame(chosen).pivot(index="fold", columns="rule", values=["b", "k"]).to_string())
    print(f"\nOPT: states quoted (of {N_CELLS}) per fold, bid side:",
          [int((t > 0).sum()) for t in tables.values()])
    print("\nTraining games, each scored by settings chosen without it (strict fills, 12.9 s):")
    print(paired(cv_table).to_string())
    print(f"\nfailed games: pass 1 {len(failures)}, pass 2 {len(opt_fail)}")
    if failures:
        print(pd.DataFrame(failures)["error"].str[:60].value_counts().to_string())


def lock() -> None:
    """Pick SV and FIXED on all training games and learn OPT's table on all of them; save.
    Reads what --cv saved, so it never touches a test game."""
    results = pd.read_parquet(PASS1_PATH)
    stats = np.load(OUT / "train_stats.npz")
    games = set(results["game_id"])
    picks = {name: pick_sv(results, games, fixed) for name, fixed in (("fixed", True), ("sv", False))}
    table = choose(stats["value"].sum(0), stats["fills"].sum(0))
    np.savez_compressed(TABLE_PATH, table=table)
    record = {
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "baseline": asdict(LOCKED),
        "fixed": {"b": picks["fixed"][0], "k": 0.0},
        "sv": {"b": picks["sv"][0], "k": picks["sv"][1], "window_s": WINDOW, "v_clip": V_CLIP},
        "opt": {"h_max": H_MAX, "min_cell_fills": MIN_CELL_FILLS, "states": N_CELLS,
                "states_quoted_bid": int((table > 0).sum()), "table": str(TABLE_PATH.name),
                "bins": {"sens": SENS_EDGES, "since": SINCE_EDGES, "v": V_EDGES, "lean": LEAN_EDGES}},
        "chosen_by": f"highest mean strict profit per game with >= {MIN_FILLS} fills/game, 12.9 s "
                     f"delay, all {len(games)} training games; OPT table learned on the same games",
        "training_games": len(games),
    }
    LOCK_PATH.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


def _fingerprint() -> str:
    return hashlib.sha256(LOCK_PATH.read_bytes() + TABLE_PATH.read_bytes()).hexdigest()[:16]


def game_test(job: tuple) -> list[dict]:
    """THE test: every rule on one 2026-27 game, both fill rules."""
    row, folder, rec, table = job
    trades, frame, f = _load(row, folder)
    hw, out = int(row["home_won"]), []
    for rule in bt.RULES:
        out.append(_score("baseline", bt.simulate(frame, trades, LOCKED, rule), f, hw, rule))
        for name in ("fixed", "sv"):
            params = replace(LOCKED, b=rec[name]["b"])
            out.append(_score(name, simulate(frame, trades, sv_quoter(f, params, rec[name]["k"]), params, rule),
                              f, hw, rule))
        out.append(_score("opt", simulate(frame, trades, opt_quoter(f, table), LOCKED, rule), f, hw, rule))
    return [r | {"game_id": row["game_id"]} for r in out]


def test(workers: int, confirm: bool) -> None:
    if TEST_PATH.exists() or TEST_RECORD.exists():
        print(f"Already run ({TEST_RECORD.name}). Summary of the saved run:")
        saved = pd.read_parquet(TEST_PATH)
        for rule in bt.RULES:
            print(f"\n{rule} fills:\n" + paired(saved[saved["rule"] == rule]).to_string())
        return
    rec = json.loads(LOCK_PATH.read_text())
    games = pd.read_parquet(this_season.GAMES_PATH)
    print(f"Would run baseline, fixed (b={rec['fixed']['b']}), SV (b={rec['sv']['b']}, k={rec['sv']['k']}) "
          f"and OPT on {len(games)} 2026-27 games, strict and touch fills, 12.9 s delay. "
          f"Locked file fingerprint {_fingerprint()}.")
    if not confirm:
        print("Nothing run. Add --confirm for the one real run.")
        return
    table = np.load(TABLE_PATH)["table"]
    jobs = [(row, this_season.FOLDER, rec, table) for row in games.to_dict("records")]
    out, failures = run_parallel(game_test, jobs, workers, "test")
    results = pd.DataFrame([r for rows in out for r in rows])
    results.to_parquet(TEST_PATH)
    TEST_RECORD.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"), "fingerprint": _fingerprint(),
        "games": int(results["game_id"].nunique()), "failed": failures}, indent=2))
    for rule in bt.RULES:
        print(f"\n2026-27 test games, {rule} fills, 12.9 s delay:\n" + paired(results[results["rule"] == rule]).to_string())
    print(f"\nfailed games: {len(failures)}")
    if failures:
        print(pd.DataFrame(failures)["error"].str[:60].value_counts().to_string())


def run_unit_tests() -> None:
    import quoting
    # make_quote with one h on both sides is quoting.quote
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = float(rng.uniform(3, 97))
        st = quoting.MarketState(p_market=p, best_bid=p, best_ask=p, p_model=float(rng.uniform(0, 100)),
                                 secs_left=float(rng.uniform(1, 2880)), position=float(rng.integers(-120, 120)))
        h = quoting.half_spread(st, LOCKED)
        c = quoting.center(st, LOCKED)
        assert make_quote(c, p, h, h, h, st.position, LOCKED) == quoting.quote(st, LOCKED)
    # _fee matches kalshi_fee
    for price, n in ((50, 100), (60, 10), (99, 1), (37, 3.5)):
        assert _fee(price, n) == quoting.kalshi_fee(price, n)
    # v: a price that moves exactly as the model expects has v ~ 1; a frozen one hits the floor
    n = 4000
    left = 2880.0 - np.arange(n) * 0.5
    rng = np.random.default_rng(1)
    q = np.full(n, 0.5)
    for t in range(1, n):
        sd = 100 * np.exp(-ndtri(q[t - 1]) ** 2 / 2) / math.sqrt(2 * math.pi) * math.sqrt(0.5 / left[t])
        q[t] = np.clip(q[t - 1] + sd / 100 * rng.standard_normal(), 0.01, 0.99)
    v = surprise_vol(100 * q, left)
    assert 0.85 < np.median(v[WINDOW:]) < 1.15, np.median(v[WINDOW:])
    assert (surprise_vol(np.full(n, 50.0), left)[WINDOW:] == V_CLIP[0]).all()
    assert (surprise_vol(np.full(n, 50.0), np.full(n, 1000.0)) == 1).all()   # clock stopped
    # SV with k = 0 reproduces the locked rule's fills; OPT's cells are in range
    plays, trades = bt._game([0.50] * 200 + [0.56] * 100 + [0.50] * 300, noise=0.05)
    frame = bt.game_seconds(plays, trades, DELAY, LOCKED)
    f = features(frame)
    for rule in bt.RULES:
        assert simulate(frame, trades, sv_quoter(f, LOCKED, 0.0), LOCKED, rule).equals(
            bt.simulate(frame, trades, LOCKED, rule))
    assert cells(f, 1).max() < N_CELLS and cells(f, -1).min() >= 0
    # OPT's evidence: a flat market with sellers at 45 and buyers at 55 fills h = 1..4 every
    # second on both sides and never h >= 6; the best h is 4 (49 -> 46 bid ... 50 - 4 = 46 > 45)
    plays, trades = bt._game(bt.FLAT, noise=0.05)
    frame = bt.game_seconds(plays, trades, DELAY, LOCKED)
    f = features(frame)
    value, fills, seconds = opt_stats(frame, trades, 1, f)
    total_v, total_f = value.sum(0), fills.sum(0)
    assert total_f[0] > 0 and total_f[3] > 0 and total_f[5] == 0
    assert seconds.sum() == 2 * (len(frame) - bt.LATENCY)
    table = choose(value, fills, min_fills=1)
    used = np.unique(cells(f, 1))
    assert (table[used] == 4).all(), table[used]
    # with that table OPT quotes 46/54 and earns the same as a fixed 4c half-spread
    fills_opt = simulate(frame, trades, opt_quoter(f, table), LOCKED)
    assert set(fills_opt["price"]) == {46, 54}
    print("unit tests (dynamic): all pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv", action="store_true")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--games", type=int, default=None, help="--cv on the first N games only")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    run_unit_tests()
    if args.cv:
        cv(args.workers, args.games)
    if args.lock:
        lock()
    if args.test:
        test(args.workers, args.confirm)
