# Dynamic pricing: what we found

*ECE 473 NBA Kalshi market maker, run on 2026-12-18. This is a plain-language summary of the walk-forward run. The full generated tables are in [`DYNAMIC_RESULTS.md`](DYNAMIC_RESULTS.md), which `src/walkforward.py --report` rewrites every time it runs, so edit this file, not that one.*

![Walk-forward gains per game, and gains over a plain wider spread](charts/fig5_dynamic_walkforward.png)

## The one-sentence answer

Every new rule beats our current market maker by about **$1.50 to $1.90 a game**, but almost all of that gain comes from **simply quoting a wider spread** (b = 0.8 instead of 0.6). Changing the spread second by second adds very little on top, and nothing we can call reliable.

## What we tested

All six rules were scored on the same 1,616 games, from November 2025 to December 2026, against our current (locked) rule.

| Rule | Part | What it does |
|---|---|---|
| Wider fixed spread | C | One spread width (b) for the whole game, re-picked each month |
| Volatility scaling, SV | C | Widens the spread smoothly as recent price surprises grow |
| Per-second optimizer, OPT | C | Looks up the best spread for the current state from a table built on past games |
| Volatility regimes | A1 | Sorts each second into calm / normal / jumpy, with one width per regime |
| Toxic-flow regimes | A2 | Widens one side when recent taker trades lean heavily that way |
| Hidden Markov regimes | B | A 3-state hidden Markov model (calm / jumpy / toxic) guesses the regime each second |

### How it was scored: walk-forward

- Games before November 2025 are a **burn-in**: they are only used for learning, never scored.
- For each month from Nov 2025 to Dec 2026, each rule picks its setting using **only games played before that month**, then is scored on that month's games.
- So no rule ever sees the games it is scored on.

```
burn-in ──┬── pick on everything before Nov ──► score Nov
          ├── pick on everything before Dec ──► score Dec
          └── ...                             ──► ... (11 months scored)
```

- **Strict fills** (the main number) only count a fill when the market trades *through* our price.
- **Optimistic fills** also count trades *at* our price.
- ± values are 95% intervals.

## Result 1: every rule beats our current rule

Our current rule loses **$2.10 ± 0.58 a game**, with 20 fills a game.

| Rule | Gain a game (strict) | Gain a game (optimistic) | Fills a game |
|---|---|---|---|
| Wider fixed spread (C) | +$1.60 ± 0.29 | +$0.56 ± 0.29 | 8.7 |
| Volatility scaling, SV (C) | +$1.65 ± 0.29 | +$0.58 ± 0.29 | 8.4 |
| Per-second optimizer, OPT (C) | +$1.88 ± 0.58 | +$0.27 ± 0.62 | 3.7 |
| **Volatility regimes (A1)** | **+$1.91 ± 0.43** | **+$1.07 ± 0.43** | 6.8 |
| Toxic-flow regimes (A2) | +$1.51 ± 0.36 | +$0.45 ± 0.36 | 7.6 |
| Hidden Markov regimes (B) | +$1.62 ± 0.35 | +$0.45 ± 0.35 | 7.8 |

The wider rules trade less than half as often as our current rule, but they lose less on each trade.

## Result 2: most of the gain is just a wider spread

This is the most important table. It measures each dynamic rule against the **wider fixed spread** instead of our current rule. What's left is what changing the spread second by second actually buys.

| Rule | All games | Nov 2025 – Jan 2026 | Feb – Jun 2026 | Oct – Dec 2026 |
|---|---|---|---|---|
| Volatility scaling, SV | +$0.05 ± 0.04 | +$0.00 ± 0.00 | +$0.00 ± 0.00 | +$0.20 ± 0.18 |
| Per-second optimizer, OPT | +$0.27 ± 0.46 | −$0.85 ± 0.72 | +$0.68 ± 0.72 | +$1.49 ± 1.00 |
| **Volatility regimes (A1)** | **+$0.31 ± 0.32** | +$0.01 ± 0.56 | +$0.32 ± 0.52 | +$0.77 ± 0.58 |
| Toxic-flow regimes (A2) | −$0.09 ± 0.24 | −$0.20 ± 0.31 | −$0.19 ± 0.34 | +$0.22 ± 0.70 |
| Hidden Markov regimes (B) | +$0.01 ± 0.23 | −$0.69 ± 0.46 | +$0.52 ± 0.27 | +$0.41 ± 0.38 |

- **Volatility regimes are the best**, at +$0.31 a game. That is just short of significant, because the interval (−$0.01 to +$0.63) still includes zero.
- **SV matches the fixed spread exactly** in the first two periods, because its tuning picked "no scaling" (k = 0) until December 2026.
- **The optimizer improves as it learns:** −$0.85, then +$0.68, then +$1.49 as more past games feed its table. The trend is suggestive, but the intervals are wide.
- **Toxic-flow regimes add nothing.** See "Why toxic flow didn't work" below.

## Result 3: the gain holds in every period, and grows

| Period | Games | Current rule | Wider fixed spread | Best dynamic rule |
|---|---|---|---|---|
| Nov 2025 – Jan 2026 (training period) | 639 | −$1.04 | +$1.05 ± 0.48 | Volatility regimes, +$1.06 ± 0.68 |
| Feb – Jun 2026 (held-out period) | 580 | −$2.22 | +$1.65 ± 0.45 | Optimizer, +$2.33 ± 0.94 |
| Oct – Dec 2026 (this season) | 397 | −$3.62 | +$2.42 ± 0.59 | Optimizer, +$3.92 ± 1.30 |

Our current rule gets worse each period, and the wider rules help most where it does worst. In the first period the current rule is scored on games it was tuned on, which favors it.

## What each rule chose

- **Wider fixed spread:** b = 0.8 in every one of the 11 months. This matches last night's cross-validation.
- **SV:** b = 0.8 with no scaling every month, except December 2026 (b = 1, k = 0.25).
- **Volatility regimes:** usually *wider* in calm seconds (b = 1 to 1.25) and *narrower* in jumpy seconds (b = 0.4 to 0.6). That is the opposite of the intuition we started with.
- **No month fell back** to the current rule's setting: every pick reached at least 5 fills a game.

## The hidden Markov model

The model was fitted once, on 153 burn-in games (52 iterations), then frozen.

| State | Share of seconds | What it looks like |
|---|---|---|
| calm | 8% | price still, flow balanced |
| jumpy | 23% | price moves about 12% of seconds, flow balanced |
| toxic | 70% | flow lopsided almost all the time |

### Why toxic flow didn't work

"Lopsided flow" counts as true whenever 60 seconds of taker trades lean at least 75/25 one way. Volume is thin, so even two or three trades in the same direction qualify. As a result the "toxic" state covers **70% of all seconds**: it really means "the last few trades leaned one way", not "an informed trader is hitting us". That most likely explains why the toxic-flow regimes and the HMM's toxic state add nothing.

The fix would be a minimum-volume threshold, which would need a new run.

## What this means for the report

1. **Main finding:** our current spread is too narrow. Widening b from 0.6 to 0.8 recovers about **$1.60 a game**, and that holds up in every period, including this season.
2. **Dynamic spreads don't reliably beat a well-chosen fixed spread** yet. The best, volatility regimes, adds +$0.31 ± 0.32.
3. **Promising direction:** the per-second optimizer gets better as it sees more data (+$1.49 this season). Report it as future work, not as a result.
4. **Honest limitation:** our toxic-flow signal is too loose to measure informed trading.

## Caveats

- The current rule was tuned on Apr 2025 – Jan 2026, so in Nov 2025 – Jan 2026 it is scored on games it was tuned on. This favors the current rule.
- The Feb – Jun 2026 games were the report's one-shot held-out test. Reusing them here makes this a new analysis, not a second one-shot test.
- Six rules are compared with no correction for multiple comparisons, so an interval that barely excludes zero is weak evidence.
- The HMM was fitted once, on the 153 burn-in games that loaded, and frozen.
- 13 of 1,769 games could not run (no Kalshi trade before tip-off). After the burn-in, 1,616 games were scored.

## Checks

- Our current rule on the held-out games: −$2.219 a game here, which matches the −$2.22 in `RESULTS.md`.
- The wider spread's gain in Nov 2025 – Jan 2026 is +$1.05, close to the cross-validation result of +$0.90.
- Unit tests pass: `regimes.py` 8/8, `walkforward.py` 11/11.
- A separate reviewer agent checked the code for look-ahead, the HMM math and the scoring, and found no critical or important issues. CodeRabbit wasn't used because its CLI isn't installed.

## Files

| File | What it is |
|---|---|
| `src/regimes.py` | Regime signals, the per-side quoter and the hidden Markov model |
| `src/walkforward.py` | The walk-forward pipeline: `--pass1`, `--select`, `--pass2`, `--report` |
| `final/DYNAMIC_RESULTS.md` | Full generated tables (overwritten by `--report`) |
| `final/charts/fig5_dynamic_walkforward.png` / `.svg` | The chart above |
| `data/processed/walkforward/` | Raw run outputs (git-ignored) |
| `docs/superpowers/plans/2026-12-18-dynamic-regimes-walkforward.md` | The plan that was executed |
| `video/dynamic/out/final/DynamicPricing.mp4` | Narrated explainer video for the team |
