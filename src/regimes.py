"""Regime signals for dynamic spreads, and a small discrete hidden Markov model in numpy.

  taker_imbalance  one-sidedness of the last 60 s of taker flow, -1 (all selling home) .. +1
  vol_regime       calm / normal / jumpy from surprise volatility v (dynamic.surprise_vol)
  toxic_sides      which side of our book the one-sided flow would run over
  hmm_*            a 3-state HMM (calm / jumpy / toxic) on one symbol per second:
                   2 * (price moved >= 1c) + (flow lopsided, |I| >= 0.5)
  regime_quoter    the locked rule with a per-second, per-side b (NaN = don't post that side)

Run:  uv run --no-sync python src/regimes.py      # unit tests
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

import backtest as bt
import dynamic as dy
from quoting import Params, Quote

B_CHOICES = (0.4, 0.6, 0.8, 1.0, 1.25, float("nan"))   # b per regime; NaN = don't quote
TOX = 0.5                                      # |I| at or above this: flow is one-sided
FLOW_WINDOW = 60                               # seconds of taker flow in I
V_EDGES = (0.6, 1.0)                           # v below 0.6 calm, 0.6-1 normal, 1+ jumpy
FLOOR = 1e-6                                   # no probability in the HMM goes below this
PI0 = np.array([0.8, 0.1, 0.1])
A0 = np.full((3, 3), 0.005) + np.eye(3) * 0.985
B0 = np.array([[0.90, 0.05, 0.04, 0.01],       # calm:  rarely moves, rarely lopsided
               [0.55, 0.05, 0.30, 0.10],       # jumpy: moves
               [0.55, 0.30, 0.05, 0.10]])      # toxic: lopsided flow


class HMM(NamedTuple):
    pi: np.ndarray
    A: np.ndarray
    B: np.ndarray
    loglik: float
    iters: int


# ---------------------------------------------------------------- signals

def taker_imbalance(frame: pd.DataFrame, trades: pd.DataFrame, window: int = FLOW_WINDOW) -> np.ndarray:
    """Per frame second t: (taker home-buying - home-selling contracts) / all taker contracts
    over seconds t-window .. t-1 (second t's own trades print after its quote); 0 if none."""
    n = len(frame)
    second = ((trades["time"] - frame["time"].iloc[0]) // pd.Timedelta(seconds=1)).to_numpy()
    keep = (second >= 0) & (second < n)
    size = trades["contracts"].to_numpy(dtype=float)[keep]
    sign = np.where(trades["taker_home"].to_numpy()[keep], 1.0, -1.0)
    signed, total = np.zeros(n + 1), np.zeros(n + 1)
    np.add.at(signed, second[keep] + 1, sign * size)       # cumulative: [k] = seconds < k
    np.add.at(total, second[keep] + 1, size)
    signed, total = signed.cumsum(), total.cumsum()
    t = np.arange(n)
    lo = np.maximum(t - window, 0)
    net, vol = signed[t] - signed[lo], total[t] - total[lo]
    return np.divide(net, vol, out=np.zeros(n), where=vol > 0)


def vol_regime(v: np.ndarray) -> np.ndarray:
    """0 calm (v < 0.6), 1 normal, 2 jumpy (v >= 1)."""
    return np.digitize(v, V_EDGES)


def toxic_sides(I: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(bid_toxic, ask_toxic): takers selling home would hit our bid; buying, lift our ask."""
    return I <= -TOX, I >= TOX


def hmm_symbols(p: np.ndarray, I: np.ndarray) -> np.ndarray:
    """2 * (price moved >= 1c since the last second) + (|I| >= TOX), in 0..3."""
    moved = np.r_[False, np.abs(np.diff(p)) >= 1]
    return 2 * moved + (np.abs(I) >= TOX)


def regime_quoter(f: dict[str, np.ndarray], params: Params, b_bid: np.ndarray, b_ask: np.ndarray):
    """The locked rule (guard, price limits, lean) with half-spread max(h_min, a + b sens) on
    each side from that second's b; a NaN b leaves that side empty. The lean uses the mean of
    the posted sides' h, so equal b on both sides is the locked rule at that b."""
    h_bid = np.maximum(params.h_min, params.a + b_bid * f["sens"])
    h_ask = np.maximum(params.h_min, params.a + b_ask * f["sens"])
    ok = (f["since"] >= params.cooldown) & (f["p"] >= params.edge) & (f["p"] <= 100 - params.edge)
    center, p = f["center"], f["p"]

    def quote_at(r: int, position: float) -> Quote | None:
        if not ok[r]:
            return None
        hb, ha = h_bid[r], h_ask[r]
        hb, ha = (None if hb != hb else hb), (None if ha != ha else ha)        # NaN: off
        if hb is None and ha is None:
            return None
        skew = hb if ha is None else ha if hb is None else (hb + ha) / 2
        return dy.make_quote(center[r], p[r], hb, ha, skew, position, params)
    return quote_at


# ---------------------------------------------------------------- the HMM

def _floored(m: np.ndarray) -> np.ndarray:
    m = np.maximum(m, FLOOR)
    return m / m.sum(axis=-1, keepdims=True)


def _forward(E: np.ndarray, valid: np.ndarray, pi: np.ndarray, A: np.ndarray):
    """Scaled forward pass over sequences side by side. E: (T, G, K) emission probabilities,
    valid: (T, G). Returns alpha (T, G, K), each row the filter's posterior, and the scales c
    (T, G); past a sequence's end alpha is carried and c = 1."""
    T, G, K = E.shape
    alpha, c = np.empty((T, G, K)), np.ones((T, G))
    a = pi * E[0]
    for t in range(T):
        if t:
            a = (alpha[t - 1] @ A) * E[t]
        s = a.sum(axis=1)
        a = a / s[:, None]
        if t and not valid[t].all():
            a = np.where(valid[t][:, None], a, alpha[t - 1])
            s = np.where(valid[t], s, 1.0)
        alpha[t], c[t] = a, s
    return alpha, c


def hmm_fit(seqs: list[np.ndarray], pi0: np.ndarray, A0: np.ndarray, B0: np.ndarray,
            max_iter: int = 60, tol: float = 1e-5) -> HMM:
    """Baum-Welch on several symbol sequences at once (scaled forward-backward)."""
    T = max(len(s) for s in seqs)
    obs = np.zeros((T, len(seqs)), dtype=int)
    valid = np.zeros((T, len(seqs)), dtype=bool)
    for g, s in enumerate(seqs):
        obs[:len(s), g], valid[:len(s), g] = s, True
    onehot = np.stack([(obs == k) & valid for k in range(B0.shape[1])], axis=-1)   # (T, G, S)
    pi, A, B = _floored(pi0), _floored(A0), _floored(B0)
    prev, it = -np.inf, 0
    for it in range(1, max_iter + 1):
        E = B[:, obs].transpose(1, 2, 0)                                           # (T, G, K)
        alpha, c = _forward(E, valid, pi, A)
        beta = np.ones_like(alpha)
        for t in range(T - 2, -1, -1):
            nb = ((E[t + 1] * beta[t + 1]) @ A.T) / c[t + 1][:, None]
            beta[t] = np.where(valid[t + 1][:, None], nb, beta[t + 1])
        gamma = alpha * beta
        gamma /= gamma.sum(axis=2, keepdims=True)
        gamma *= valid[..., None]
        nxt = E[1:] * beta[1:] / c[1:, :, None] * valid[1:, :, None]
        xi = A * np.einsum("tgi,tgj->ij", alpha[:-1], nxt)
        pi = _floored(gamma[0].mean(axis=0))
        A = _floored(xi / xi.sum(axis=1, keepdims=True))
        B = _floored(np.einsum("tgk,tgs->ks", gamma, onehot) / gamma.sum(axis=(0, 1))[:, None])
        ll = float(np.log(c).sum())
        if np.isfinite(prev) and (ll - prev) / abs(prev) < tol:
            break
        prev = ll
    return HMM(pi, A, B, ll, it)


def hmm_filter(obs: np.ndarray, model: HMM) -> np.ndarray:
    """P(state at t | symbols up to and including t), shape (T, K)."""
    B = _floored(model.B)
    E = B[:, np.asarray(obs, dtype=int)].T[:, None, :]
    alpha, _ = _forward(E, np.ones(E.shape[:2], dtype=bool), _floored(model.pi), _floored(model.A))
    return alpha[:, 0]


def hmm_name_states(B: np.ndarray) -> dict[str, int]:
    """calm = least likely to move; of the rest, toxic = more often lopsided; jumpy = the other."""
    moved, lopsided = B[:, 2] + B[:, 3], B[:, 1] + B[:, 3]
    calm = int(np.argmin(moved))
    rest = [s for s in range(len(B)) if s != calm]
    toxic = max(rest, key=lambda s: lopsided[s])
    return {"calm": calm, "jumpy": next(s for s in rest if s != toxic), "toxic": toxic}


def _sample(m: HMM, n_seq: int, length: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_seq):
        s, obs = rng.choice(len(m.pi), p=m.pi), np.empty(length, dtype=int)
        for t in range(length):
            obs[t] = rng.choice(m.B.shape[1], p=m.B[s])
            s = rng.choice(len(m.pi), p=m.A[s])
        out.append(obs)
    return out


# ---------------------------------------------------------------- tests

def test_hmm_recovers():
    true = HMM(np.array([.5, .5]), np.array([[.99, .01], [.02, .98]]),
               np.array([[.95, .05], [.30, .70]]), 0.0, 0)
    seqs = _sample(true, n_seq=40, length=2000, seed=1)
    fit = hmm_fit(seqs, np.array([.5, .5]), np.array([[.9, .1], [.1, .9]]), np.array([[.8, .2], [.5, .5]]))
    order = np.argsort(fit.B[:, 1])
    assert np.allclose(fit.B[order], true.B, atol=0.03), fit.B
    assert np.diag(fit.A[np.ix_(order, order)]).min() > 0.96, fit.A


def test_hmm_filter_causal():
    m = HMM(PI0, A0, B0, 0.0, 0)
    obs = np.array([0, 0, 2, 2, 2, 0, 1, 1, 0])
    full = hmm_filter(obs, m)
    changed = obs.copy()
    changed[6:] = 3
    assert np.allclose(hmm_filter(changed, m)[:6], full[:6])
    assert np.allclose(full.sum(1), 1)


def test_hmm_floor():
    B = B0.copy()
    B[2] = [1, 0, 0, 0]
    post = hmm_filter(np.array([1, 1, 3]), HMM(PI0, A0, B, 0.0, 0))
    assert np.isfinite(post).all() and (post > 0).all()
    fit = hmm_fit([np.zeros(500, int)], PI0, A0, B0, max_iter=5)
    assert (fit.A > 0).all() and (fit.B > 0).all() and np.allclose(fit.B.sum(1), 1)


def test_hmm_name_states():
    B = np.array([[.5, .3, .1, .1], [.9, .05, .04, .01], [.5, .05, .35, .10]])
    assert hmm_name_states(B) == {"calm": 1, "jumpy": 2, "toxic": 0}


def _flow_game() -> tuple[pd.DataFrame, pd.DataFrame]:
    """40 s frame; seconds 0-9 a taker buys 10 a second, 10-19 a taker sells 10, then nothing."""
    start = pd.Timestamp("2026-01-01")
    frame = pd.DataFrame({"time": start + pd.to_timedelta(np.arange(40), unit="s")})
    s = np.arange(20)
    trades = pd.DataFrame({"time": start + pd.to_timedelta(s + 0.5, unit="s"), "price": 0.5,
                           "contracts": 10.0, "taker_home": s < 10})
    return frame, trades


def _locked_game(path: list[float]):
    plays, trades = bt._game(path, noise=0.05)
    frame = bt.game_seconds(plays, trades, dy.DELAY, dy.LOCKED)
    return frame, trades, dy.features(frame)


def test_taker_imbalance():
    frame, trades = _flow_game()
    I = taker_imbalance(frame, trades, window=60)
    assert I[0] == 0 and I[10] == 1.0 and I[20] == 0.0 and I[35] == 0.0, I
    assert taker_imbalance(frame, trades, window=10)[20] == -1.0


def test_vol_regime_and_sides():
    assert vol_regime(np.array([.5, .6, .99, 1.0, 2.0])).tolist() == [0, 1, 1, 2, 2]
    bid, ask = toxic_sides(np.array([-.6, -.5, 0, .5, .6]))
    assert bid.tolist() == [True, True, False, False, False]
    assert ask.tolist() == [False, False, False, True, True]
    assert hmm_symbols(np.array([50, 50, 51, 51.5, 53]), np.array([0, .6, 0, -.7, .1])).tolist() == [0, 1, 2, 1, 2]


def test_regime_quoter_equals_locked():
    frame, trades, f = _locked_game([0.50] * 200 + [0.56] * 100 + [0.50] * 300)
    b = np.full(len(frame), dy.LOCKED.b)
    for rule in bt.RULES:
        assert dy.simulate(frame, trades, regime_quoter(f, dy.LOCKED, b, b), dy.LOCKED, rule).equals(
            bt.simulate(frame, trades, dy.LOCKED, rule))


def test_regime_quoter_all_off():
    frame, trades, f = _locked_game(bt.FLAT)
    off, on = np.full(len(frame), np.nan), np.full(len(frame), 0.6)
    none = dy.simulate(frame, trades, regime_quoter(f, dy.LOCKED, off, off), dy.LOCKED)
    assert none.empty and bt.score(none, f["p"], 1)["pnl_dollars"] == 0
    sells = dy.simulate(frame, trades, regime_quoter(f, dy.LOCKED, off, on), dy.LOCKED)
    assert len(sells) > 0 and (sells["side"] == -1).all()


TESTS = [test_hmm_recovers, test_hmm_filter_causal, test_hmm_floor, test_hmm_name_states,
         test_taker_imbalance, test_vol_regime_and_sides, test_regime_quoter_equals_locked,
         test_regime_quoter_all_off]


def run_unit_tests() -> None:
    for t in TESTS:
        t()
    print(f"unit tests (regimes): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
