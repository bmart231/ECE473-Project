# ECE 473 Project: Full Status Briefing (as of 12/1/2026)

**Project:** Domain-Specialized Market Making for NBA Prediction Markets
**Team:** Angel Chang Liu, Arjav Akkole, Bryan Martinez · **Final report due:** 12/15/2026

> **For a reviewer (e.g. a Claude chat reviewing our slides):** this document is the
> complete, current state of the project. It's written to stand alone: every number here
> comes from our code and saved results. Use it to check that the slides:
> (1) state our goal and hypothesis correctly, (2) report numbers that match the numbers here
> (with their uncertainty), (3) explain *why* the design changed, (4) don't claim anything we
> haven't done (see section 10), and (5) are honest about the caveats (section 9).
> Section 13 lists common mistakes to look for.

---

## 1. One-paragraph summary

We are building an automated **market maker** for **Kalshi's NBA game-winner contracts**. We
began by planning to quote around our own live win-probability model. Testing showed two
things. First, our model is **no more accurate** than Kalshi's price (799 games). Second, our
free NBA data feed is **~13 s slower** than the market reacts. So we redesigned the quoting rule:
it quotes around **Kalshi's price**, uses our model only as a small nudge, and protects itself
from being picked off. It does that by sizing the spread to how much a basket would move the
price, leaning quotes to unload inventory, and pulling quotes for 15 s after a sudden price
jump. We tuned its settings on **792 training games** (Apr 2025 – Jan 2026), locked them, and
ran **one** final test on **580 held-out games** (Feb – Jun 2026). **H3 is supported:** the
tuned rule beats a standard mid-quoting market maker by **$46.44 per game (95% CI $41.69 to
$51.20)**, cutting its losses by about 95%. But it **still loses $2.22 ± $0.97 per game** under
our conservative fill assumption (break-even under the optimistic one). So it's a much better
market maker than the naive one, but not yet a profitable one. The remaining losses come
mostly from lopsided games (section 8.3).

---

## 2. Background and terms

- **Kalshi:** a regulated US prediction market. An NBA game-winner contract pays **$1 if the
  team wins, $0 if it loses**, so its price in cents is the market's probability (62¢ = 62%).
  Prices move in 1¢ ticks.
- **Bid / ask:** the price someone will buy at / sell at. **Mid** = (best bid + best ask) / 2.
- **Market maker:** keeps both a bid and an ask posted. It earns the **spread** when uninformed
  traders trade on both sides.
- **Adverse selection / being "picked off":** traders who know something we don't (e.g. a
  basket was just scored) trade against our now-wrong price.
  **Profit = spread earned − losses to informed traders − fees.**
- **Maker / taker:** a maker's order rests in the book; a taker's order trades against it.
  Kalshi fees: taker 7% × P × (1−P) per contract; maker 1.75% × P × (1−P), where charged. Both
  are rounded up per order. We assume the maker fee always applies (conservative).
- **Markout:** our fill price compared with the price 60 s later. Negative = we were picked off.
- **Log loss / Brier score:** accuracy scores for probabilities against what actually happened;
  lower is better.
- **Calibration:** when the model says 70%, does the team win ~70% of the time?
- **Held-out (test) set:** games set aside and never looked at during development, then
  used **once** at the end for an honest out-of-sample result.

---

## 3. Goal and hypothesis

- **Proposal (Oct 2026):** build a market maker that quotes around a calibrated live win
  probability. Test whether it beats a market maker quoting around the market mid on
  **out-of-sample calibration and profit (PnL)**.
- **Hypothesis H3 (current wording, from our quoting-rule explainer):** the full quoting rule
  beats the baseline (plain mid-quoting) on **profit after fees** on held-out games, with an
  interval across games that excludes zero. **Result: supported** (section 8.2).
- **Baseline:** "plain mid-quoting": quote 1¢ either side of the market price, no
  game-state information, no protection after jumps.

---

## 4. Data

| Source | What | Used for |
|---|---|---|
| NBA play-by-play (nbastats dump) | 10 seasons, 2015-16 to 2024-25, ~13,000 games | fitting the model (σ) |
| `nba_api` live play-by-play | every play with real UTC timestamps, 2025 playoffs – 2026 | game state during the market's life |
| Kalshi public API | every trade (ms timestamps, taker side) and 1-minute candles, Apr 2025 onward | market price, simulated fills |
| Our live logger (11/15/2026) | when the free NBA feed delivered each play, 8 games | measuring feed delay |

**Split by date:**
- **Model fitting:** 2015–23 seasons, checked on 2024–25.
- **Market studies and backtest (training):** 803 Kalshi games, Apr 2025 – Jan 2026.
- **Held-out test:** 582 games, Feb – Jun 2026. Kept in a separate list and folder, and
  nothing reads them until the final run.

---

## 5. Studies, methods and results (in the order we did them)

### 5.1 The live win-probability model and its σ (`sigma_results.md`)

**Model:** Stern (1994). The score margin is a random walk with drift:

`P(home wins) = Φ( (margin + μτ) / (σ√τ) )`, where τ = fraction of the game left and
`μ = σ·Φ⁻¹(p_pre)` (drift set by the pregame win probability p_pre).

**σ** is how far the margin can still swing over a game (points, 1 standard deviation). It
decides how much a lead is worth, and it's the model's only free parameter. Example: home up
10 at halftime, p_pre = 0.5 → σ = 12 gives 0.88, σ = 16 gives 0.81, σ = 19.64 gives 0.76.

**Method:**
- **Rows:** every game from 2015–23 is cut into one row per 15 s of regulation clock (margin
  as of the last score).
- **Fit:** we try σ values and keep the one whose probabilities best match who actually won
  (lowest log loss, scipy scalar minimizer).
- **Check:** we then score it on the 2024–25 season, which the fit never saw, against a
  baseline that only uses the pregame Elo probability.

**Results:**
- **σ = 19.64,** pooled. Per season it ranges from 17.85 to 20.32, and is stable after 2015.

| Set | Model | Log loss | Brier |
|---|---|---|---|
| Train 2015–23 | Live model | 0.4693 | 0.1575 |
| Train 2015–23 | Pregame Elo only | 0.6289 | 0.2196 |
| **Validation 2024–25** | **Live model** | **0.4603** | **0.1546** |
| Validation 2024–25 | Pregame Elo only | 0.6145 | 0.2136 |

- **Calibration (2024–25):** 35 of 40 buckets (4 quarters × 10 probability bins) are within 3
  points, and the worst is 5.4 points. It's tightest in Q3–Q4.

### 5.2 Model vs. Kalshi's price (799 games; `notebooks/kalshi_comparison.pdf`)

**Method:**
- **Each game:** every in-game minute's Kalshi mid vs. our model's probability, both scored
  against the real winner.
- **Two model versions:** one starts from the Elo prior. The other starts from **Kalshi's own
  tip-off price**, so both begin at the same number and any difference is purely in-game
  updating.
- **Counting games once:** minutes within a game are correlated, so each game counts once in
  every average and 95% intervals are across games.
- **Coverage:** 803 eligible games; 4 were dropped for feed problems (backwards clock,
  timestamp jumps, no pregame quote).

**Results:**
1. **No model edge.** Log loss of the model minus the market's = **+0.0003 ± 0.0037**.
   No regulation quarter differs from zero. (An apparent edge of −0.007 in an earlier 100-game
   run shrank to zero as games were added: it was noise.)
2. **The Elo prior hurts:** +0.013 ± 0.010 behind the market, mostly in Q1. Before tip-off,
   Kalshi's price beats Elo by 0.027 ± 0.017 log loss.
3. **The model is too extreme; the market is better calibrated.** When the model says 25%, the
   home team wins ~31%. The market stays within its error bars.
4. **The market acts as if σ ≈ 22 (22.5), not 19.64.** The σ that best predicts results is 21.0,
   but anything from 19.5 to 22.5 is within 0.0006 log loss. By quarter the market's σ falls
   from 26 (Q1) to 21.5 (Q4).
5. **Overtime is a weak spot:** the model is 0.11 ± 0.10 behind the market in OT (42 games only).

**Takeaway:** any profit has to come from the spread, not from predicting winners better.
Use Kalshi's pregame price and σ ≈ 22.

### 5.3 Lead-lag: does Kalshi move before or after the play? (150 games, 8,105 scoring plays; `notebooks/lead_lag.pdf`)

**Method:** an event study.
- **Plays:** scoring plays with no other score within 20 s either side.
- **Window:** Kalshi's last trade price every second from −20 s to +20 s around the play's
  official timestamp.
- **Averaging:** moves are signed toward the scoring team, averaged per game then across games,
  with bootstrap intervals over games.

**Results:**
- Kalshi reacts **after** the timestamp: 20% (±2%) of the move is done at the timestamp, and
  **half by +3.1 s** (2.8–3.5 s).
- Trading peaks 1 s after the play at 2.1× the normal rate.
- **Q4 is faster and bigger:** half done at +2.2 s and a 4.0¢ move, vs. +4.5 s and 1.5¢ in Q1.
- **The market moves about half as much as the model** within 20 s: 2.4¢ vs. the model's 4.6¢
  per scoring play.

### 5.4 Live feed delay (8 games, 290 made field goals, 11/15/2026; `notebooks/live_lag.pdf`)

**Method:**
- **Logger:** polled the free NBA live feed every ~2 s per game, with the clock synced to
  internet time (NTP).
- **Delay:** when each play reached us minus when it happened.
- **Market side:** compared with Kalshi trades, which carry exchange timestamps.

**Results:**
- **The free feed delivers a basket a median 12.9 s after it happens** (10th–90th percentile
  8.0–17.8 s). None arrived within 3.1 s.
- **Where the time goes:** scorer logging ~4.8 s, file republished by ~8.7 s, CDN cache ~4 s more.
- **By then the market has finished:** that night, by the time our feed delivered a basket,
  about **95% of Kalshi's move was already done**.
- **The public REST order book was ~13 s stale too** (12.5–14 s in all 7 games with enough
  trades). A live bot would need Kalshi's WebSocket feed (requires an API key).

**Takeaway:** we can't win the race with the free feed. The edge has to come from *how* we
quote.

---

## 6. How the design changed, and why

| | Original plan (proposal) | Current design |
|---|---|---|
| Quote center | our model's probability | **mostly Kalshi's price**; model weight w = 0.4 (tuned; started at 0.2) |
| Pregame prior | Elo + sportsbook line | **Kalshi's pregame price** (beat Elo) |
| σ | 19.64 (fitted on results) | **22** (what the market prices) |
| Defense against news | widen after scoring runs (from our feed) | **detect jumps in Kalshi's own price** (our feed is 13 s late) |

**Reason:** sections 5.2 + 5.4. Our model is as accurate as the market but 13 s slower, so
centering on it means quoting a stale price after every basket.

---

## 7. The quoting rule (`src/quoting.py`; full explanation in `QuotingRule_Explainer.pdf`)

Every second, for each game, five steps (prices in cents):

1. **Center:** `c = w·p_model + (1−w)·p_market`. w = 0.2, and w = 0 while the model is stale
   (an unexplained price jump younger than the feed delay).
2. **Width:** `h = max(1¢, A + B·sensitivity)`. Sensitivity is how many cents one 2-point basket
   would move the price now (from the Stern model with σ = 22): ~3.7¢ in a tied Q1, ~17¢ tied
   with 2 min left. A = 0.5¢, B = 0.3.
3. **Inventory skew:** `c′ = c − (q / Q_max)·h`, position limit Q_max = 100 contracts.
   (A simple version of Avellaneda–Stoikov.)
4. **Jump guard:** if the market moved ≥ J = 3¢ within 2 s, post nothing for T = 15 s.
5. **Round and check:** bid = ⌊c′ − h⌋, ask = ⌈c′ + h⌉. Never cross the market. No quotes below
   3¢ or above 97¢. 10 contracts per quote.

**Worked example** (Q4, 5:00 left, Kalshi 61/63, model 66¢, long 30):
center 62.8 → h = 3.7 → skew −1.1 → **bid 58¢, ask 66¢**.

**The baseline is the same code** with w = 0, B = 0 (fixed 1¢ half-spread) and the guard off.

**Tuned values (locked 12/1, section 8.2): w = 0.4, B = 0.6, J = 2¢, T = 15 s;** A, Q_max and
the rest are unchanged. The values in steps 1–4 above are the original starting guesses
(the "original rule"), which the worked example uses.

---

## 8. Backtest (`src/backtest.py`, `src/backtest_batch.py`)

### Method
- **Replay:** each game second by second, from the first play to the last.
- **What the bot knows at second t:**
  - Kalshi's price: the median of the last 5 s of trades, using only trades already printed.
  - The score and clock as our feed would show them, **feed delay seconds late:** 0 s (ideal),
    3 s (a paid feed) or 12.9 s (measured).
- **Latency:** a quote decided at second t is live during second t + 1.
- **Fills:** a real Kalshi trade **strictly through** our price counts as a fill at our price
  (the **conservative** rule). The **optimistic** rule also counts trades *at* our price from a
  taker on the other side.
- **Accounting:** maker fee on every fill; contracts settle at $1 / $0; position marked to the
  market each second.
- **Measures:** profit after fees per game, 60 s markout, fills, drawdown, peak position.
- **Experiment:**
  - **Versions:** the 2×2 of {fixed width, sensitivity width} × {market-only center, blended
    center}, each with the guard on and off, at 3 delays, under both fill rules.
  - **Comparison:** each version vs. the baseline **on the same game** (paired). The 95% CI is
    1.96 × SD / √n across games.
- **Coverage:** 803 training games; 792 used. 11 had no Kalshi trade before tip-off, so there's
  no pregame price.
- **Testing:** every function has a unit test, including made-up games with known answers. We
  also deliberately broke the code in 13 ways and confirmed the tests catch each one.

### 8.1 Before tuning: which parts of the rule matter (792 training games, feed delay 12.9 s, per game)

These are the explainer's starting settings ("full rule" = the **original rule** in the
results notebook), compared on training games before any tuning.

| Version | Fill rule | Profit ± 95% CI | vs. baseline (paired) | Fills | Markout (¢/contract) | Avg. drawdown |
|---|---|---|---|---|---|---|
| **Full rule** (sensitivity width, blend, guard on) | conservative | **−$10.01 ± 1.02** | **+$45.31 ± 3.40** | 68 | −1.40 | $17.73 |
| Full rule | optimistic | −$4.02 ± 1.09 | +$39.59 ± 2.96 | 232 | +0.07 | $16.49 |
| Sensitivity width, market center, guard on | conservative | −$11.76 ± 0.96 | +$43.56 ± 3.18 | 67 | −1.48 | $16.92 |
| Sensitivity width, blend, guard **off** | conservative | −$14.42 ± 1.13 | +$40.90 ± 3.07 | 88 | −1.50 | $19.99 |
| Fixed width, market center, guard on | conservative | −$38.70 ± 2.47 | +$16.63 ± 1.75 | 224 | −1.48 | $41.60 |
| **Baseline** (plain mid-quoting) | conservative | **−$55.33 ± 3.69** | — | 291 | −1.65 | $56.23 |
| Baseline | optimistic | −$43.61 ± 3.31 | — | 844 | −0.18 | $48.86 |

**Feed speed vs. the model** (full rule, conservative; blended minus market-only center, paired):

| Feed delay | Full rule profit | Gain from using our model |
|---|---|---|
| 0 s | −$2.58 | **+$8.70 ± 0.90** |
| 3 s | −$6.43 | **+$5.08 ± 0.81** |
| 12.9 s | −$10.01 | **+$1.75 ± 0.75** |

What this comparison showed (training games, before tuning):
1. **The original rule beat plain mid-quoting** by ~$45 per game with a tight interval.
   The out-of-sample test of H3 is in 8.2.
2. **Spread width matters most.** Sizing the spread by basket sensitivity is worth ~$39 of
   the $45. The jump guard adds ~$4–5. Fixed-width versions do far worse.
3. **Our model adds value only in proportion to feed speed:** $8.70 per game with an instant
   feed, $1.75 with ours. This is concrete evidence for "speed matters more than prediction".
4. **No version is profitable yet** under the conservative rule, and markout is negative
   everywhere: we are still being picked off. Even the optimistic rule gives −$4 per game at
   our real delay. Only optimistic fills + a 0 s feed are positive (+$6.00 per game).
5. **Example (2025 Finals Game 6):** at the 12.9 s delay the model shows the old score after
   small baskets that don't trip the 3¢ guard, which drags our quotes toward the stale price.
   Fills roughly double and markout falls from +1.7¢ to 0¢ (`example_delay_12.9.png` vs
   `example_delay_0.png`).

### 8.2 Tuning, then the one held-out test (H3)

Code: `src/tune.py`, `src/heldout.py`. Full results with every chart:
`notebooks/backtest_results.ipynb` (and `.pdf`). Plain-language explanation of every
number: `HeldOut_Results.md`.

**Tuning (training games only, 12/1).**
- **What was tried:** 568 settings on the 792 training games, at the 12.9 s delay with
  conservative fills:
  - w ∈ {0, 0.1, 0.2, 0.4}
  - B ∈ {0.1 … 0.6, 0.8, 1.0, 1.5}
  - J ∈ {2, 3, 5}¢
  - T ∈ {10, 15, 20} s
  - the model marked stale after a guard-size jump or after any 1¢ move
- **Why a fill floor:** under conservative fills, *trading less always loses less*. The
  best settings with no floor fill only ~5 times per game. So the pick was set in advance:
  **the most profitable setting averaging at least 15 fills per game.**
- **Locked:** **w = 0.4, B = 0.6, J = 2¢, T = 15 s** (the rest unchanged). It was committed
  (`eb29e98`) before any held-out game was read.
- **Training result:** −$0.60 ± $0.84 per game, 15.0 fills per game.
- **Little sign of overfitting:** the settings rank almost identically on the earlier and
  later halves of the training games (rank agreement 0.99), and the pick ranks 1st in both.
- **Spread width (B) matters far more than any other setting.** The guard and the model weight
  help a little. Marking the model stale after any 1¢ move hurts.

**Held-out test (run once, 12/1, 580 of 582 games, Feb – Jun 2026; 2 had no pregame trade).**

| Conservative fills, 12.9 s delay | Profit / game ± 95% CI | vs. baseline (paired) | vs. original rule | Fills | Markout (¢) |
|---|---|---|---|---|---|
| **Tuned rule (locked)** | **−$2.22 ± 0.97** | **+$46.44 ± 4.76** | **+$9.83 ± 1.07** | 17.4 | −0.78 |
| Original rule | −$12.05 ± 1.16 | +$36.62 ± 4.06 | — | 73.9 | −1.35 |
| Baseline | −$48.66 ± 4.51 | — | | 265.7 | −1.54 |
| Tuned rule, optimistic fills | +$0.01 ± 1.01 | +$34.93 ± 4.16 | | 59.6 | +0.29 |

1. **H3 is supported:** the tuned rule beats plain mid-quoting by **$46.44 per game (95% CI
   $41.69 to $51.20)**, in 91% of games. That removes ~95% of the baseline's losses.
2. **Not yet profitable:** −$2.22 per game (conservative fills; the interval excludes zero) to
   +$0.01 (optimistic fills).
3. **Tuning generalized:** +$9.83 per game over the original settings on held-out games
   (training: +$9.42). Both rules lost ~$2 more per game than on training games, so the
   Feb – Jun period (with 80 playoff games) was harder overall, not overfit.
4. **Feed speed:** the tuned rule makes −$0.02 (instant feed), −$1.77 (3 s) and −$2.22
   (12.9 s). With an instant feed it breaks even, and its fills are good on average (markout
   +0.44¢).
5. **Where it matters:**
   - Losses grow through the game. The baseline loses $27 per game in Q4 alone, and the
     tuned rule's Q4 gain is +$25.88, more than half its advantage.
   - Overtime (22 games): −$3.21 per OT game for the tuned rule, with an interval that
     includes zero. We kept quoting in OT.
   - Close games (within 5 in the last 5 min, 230 games): the tuned rule breaks even
     (−$0.16) while the baseline loses $93. Lopsided games (350): −$3.57.

### 8.3 Exploratory: why lopsided games lose (`src/fill_anatomy.py`)

**An explanation, not a new test.** It uses the same locked settings, and nothing was
re-tuned.

**Method:** each fill's profit splits exactly into the spread earned, plus the inventory
result (the price when we traded vs. the settlement), minus fees.

**Findings (the same in training and held-out games):**
- **Lopsided games earn a thinner spread.** It's 1.9¢ vs 3.4¢ per contract, because a basket
  barely moves the price there.
- **They lose more on inventory:** −5.0¢ vs −3.0¢ per contract.
- **Most of the loss is from fills against the previous 2-minute trend:** −$2.32 of the
  −$3.57 per game (held-out). The *same kind* of fill makes **+$1.15 per game in close
  games**, where prices tend to bounce back. In blowouts, moves keep going.

**For a future version:** tell the two situations apart during the game (e.g. score margin
and time left) rather than using a blanket trend filter. That is untested. It would need new
tuning on training games and a new held-out period.

---

## 9. Caveats and limitations (should be stated honestly in slides)

- **One held-out period.** The held-out test was run once on Feb – Jun 2026, as planned. It
  includes playoffs, and the baseline did better on it than on training games. Paired
  (same-game) comparisons handle this; absolute profit levels compare less well across
  periods.
- **The 15-fill floor set how actively the bot trades.** The tuning search kept pushing
  toward trading as little as allowed. A different floor would trade off activity and
  profit differently.
- **Fill realism:** we don't know our place in Kalshi's order queue. The conservative rule is
  pessimistic: trades *through* our price are exactly the ones where the price is moving
  against us. The optimistic rule is generous. The truth is in between.
- **No real order book in the backtest:** Kalshi's trade history has no best bid / ask, so
  the recent trade price stands in for both.
- **We ignore our own market impact,** and assume Kalshi's maker fee always applies.
- **The feed delay (12.9 s) comes from one night (8 games).** The lead-lag (+3.1 s) and that
  night's −0.4 s differ in method and sample. The conclusion (we are far slower) holds either way.
- **The model in overtime** is weak (42 games). We decided to keep quoting in OT. On held-out
  games OT cost −$3.21 per OT game (22 games, interval includes zero).
- **Close vs. lopsided** is defined using how the game ended. It's a way to report results;
  a live bot couldn't know it in advance.
- **The proposal's motivation paragraph mentions weather markets.** That's a leftover from an
  earlier draft; the project is NBA only.

---

## 10. Proposal vs. what's done (don't let the slides over-claim)

| Proposal item | Status |
|---|---|
| Live win-probability model + calibration report | ✅ done (σ = 19.64, validation log loss 0.46) |
| Elo pregame prior | ✅ built; **worse than Kalshi's pregame price**, so the rule uses Kalshi's price |
| Compare to market price (Brier, log loss, calibration) | ✅ done, 799 games |
| Backtest engine + mid-quoting baseline | ✅ done, 792 games |
| Forecast-centered quoting rule | ✅ built, but **redesigned** to center on the market (section 6) |
| Fills from historical trades, PnL, adverse selection (60 s markout), max drawdown | ✅ done |
| Pregame-only baseline | ❌ not run as a market-making baseline yet |
| Pinnacle (sportsbook) odds baseline | ❌ not done |
| Polymarket data | ❌ not used |
| Injury reports / news windows | ❌ not done |
| Logistic-regression benchmark (Yeh et al.) | ❌ not done |
| Results split into calm vs. volatile windows / final minutes | ✅ done as by-quarter and close vs. lopsided splits (section 8.2) |
| Out-of-sample (held-out) test | ✅ done once, 580 games; H3 supported (section 8.2) |

Teammates' (Angel's, Arjav's) separate work may not be fully reflected here; this briefing
covers the shared repository.

---

## 11. What's next (timeline to 12/15)

| By | Step |
|---|---|
| 11/17 | ✅ Held-out download finished: all 582 games (the NBA feed throttles after ~700 requests, so it took a rerun) |
| 12/1 | ✅ **Tuned** on training games (568 settings, 15-fill floor) and **locked** w = 0.4, B = 0.6, J = 2¢, T = 15 s |
| 12/1 | ✅ **Held-out test, run once:** H3 supported (+$46.44 per game vs. baseline) |
| 12/1 | ✅ Results notebook and figures (`notebooks/backtest_results.ipynb`, `figures/results/`); by-quarter and close vs. lopsided splits; exploratory lopsided-game analysis |
| 12/2–12/12 | **Write the final report** (split sections across the team) |
| 12/12–12/15 | Edit, check numbers against this document, submit |

**Decided:**
- Keep quoting in overtime.
- Report conservative fills as the headline, with optimistic fills as the upper bound.

**Still open:** who owns which report sections.

---

## 12. Figures available for slides

**Final results** (`figures/results/`, made by `src/results_plots.py`; all in the results notebook):

| File | Shows |
|---|---|
| `1_heldout_headline.png` | **main result:** held-out profit per game, tuned vs. original vs. baseline |
| `2_gains_train_vs_heldout.png` | the paired gains on training vs. held-out games (they held up) |
| `3_feed_delay.png` | profit vs. feed delay: an instant feed is worth ~$2 per game |
| `4_by_quarter.png` | profit by quarter and in overtime |
| `5_close_vs_lopsided.png` | close vs. lopsided games |
| `6_tuning_knobs.png` | each tuning setting's effect (spread width dominates) |
| `7_fill_floor.png` | all 568 settings: fills vs. profit, and the 15-fill floor |
| `8_trend_exploratory.png` | exploratory: fills against the trend pay in close games and lose in blowouts |

**Earlier stages:**

| File | Shows |
|---|---|
| `figures/quoting/q_stale.png` | a real basket (11/15): a quote that doesn't move gets picked off (256 trades through it in 13 s) |
| `figures/quoting/q_race.png` | the race after a basket: Kalshi's price move vs. when our feed delivers it |
| `figures/quoting/q_sensitivity.png` | heat map: how many cents one basket moves the price, by price and time left |
| `figures/quoting/q_width_game.png` | one game: our bid-ask band widening late in the 4th |
| `figures/quoting/q_guard.png` | the jump guard pulling quotes on the same basket as q_stale |
| `figures/quoting/q_skew.png`, `q_fees.png`, `q_markout.png` | diagrams: inventory skew, Kalshi fees, markout |
| `figures/backtest/792_games/vs_baseline_strict.png` | **main result:** each version minus the baseline, per game, 3 delays, 95% CIs |
| `figures/backtest/792_games/pnl_strict.png`, `pnl_touch.png` | absolute profit per game (conservative / optimistic fills) |
| `figures/backtest/792_games/markout.png` | adverse selection by version (all negative) |
| `figures/backtest/792_games/example_delay_0.png`, `example_delay_12.9.png` | Finals Game 6, minutes 56–66: trades, model, our quotes and fills at 0 s vs. 12.9 s feed delay |
| `figures/kalshi_comparison/…`, `figures/lead_lag/…` | model vs. market and lead-lag charts (in the notebooks) |

---

## 13. Reviewer checklist: things slides often get wrong

- ❌ "Our model beats Kalshi" → ✅ it **ties** (+0.0003 ± 0.0037 log loss).
- ❌ "The market maker is profitable" → ✅ on held-out games it **beats the baseline by
  $46 per game** but **loses $2.22 per game** (conservative fills; break-even with
  optimistic fills).
- ❌ Training-game numbers presented as the final result → ✅ the headline is the **held-out**
  test (580 games); the training numbers (−$10 / +$45 before tuning, −$0.60 after) are not the
  final result.
- ❌ "We fixed the lopsided-game losses" → ✅ that analysis is **exploratory**; no fix was
  tested.
- ❌ Quoting around our model → ✅ quoting around **Kalshi's price**, model weight 0.4
  (tuned; 0.2 originally).
- ❌ σ = 19.64 in the quoting rule → ✅ the rule uses **σ = 22** (what the market prices);
  19.64 is the fit to game results.
- ❌ Numbers without uncertainty or sample sizes → ✅ give ± 95% CI and the number of games.
- ❌ Hiding the pivot → ✅ the redesign (section 6) is a finding in itself and a strong
  story: "we found we had no accuracy edge and were 13 s slow, so we changed what the edge
  had to be".
- ❌ Claiming the Pinnacle / Polymarket / injury-news parts → ✅ not done (section 10).
