# Held-Out Test Results (H3): What the Output Means

**Run:** 12/1/2026, `uv run python src/heldout.py --confirm` (finished 21:00)
**Games:** 580 of 582 held-out games, Feb 1 – Jun 13, 2026 (500 regular season,
80 playoff). 2 were skipped because Kalshi had no trade before tip-off, so there
was no pregame price. **Files:** `data/processed/heldout_results.parquet` (every
game × setting × delay × fill rule), `data/processed/heldout_run.json` (when it
ran, the settings it used, the headline).

## 1. The short version

- **H3 is supported.** On games the rule had never seen, the tuned rule beat
  plain mid-quoting by **$46.44 per game (95% CI $41.69 to $51.20)**. It did
  better than the baseline in **91% of the games**.
- **The rule still loses a little money on its own:** **−$2.22 per game (95% CI
  −$3.19 to −$1.25)** under the conservative fill rule. Under the optimistic
  fill rule it breaks even (+$0.01 ± $1.01). The truth is somewhere between, so
  roughly **−$2 to $0 per game**.
- **Tuning held up out of sample.** The tuned settings beat the explainer's
  original settings by $9.83 per game, the same as on training games ($9.42).
- **The rule's advantage shows up where the game is decided:** the 4th quarter,
  overtime and close games. A free feed that's 13 s late still costs money. With
  an instant feed the rule breaks even.

## 2. Was the test fair?

Yes. These conditions were checked:

1. **The settings were locked before the test.** `tuned_params.json` was
   committed and pushed in `eb29e98` at 20:49. The run finished at 21:00. The
   run record stores a fingerprint (SHA-256) of the locked settings file, and it
   matches the committed file exactly.
2. **The settings were chosen on training games only** (Apr 2025 – Jan 2026).
   The rule was: highest profit per game with at least 15 fills per game. That
   rule was fixed before the tuning results were seen.
3. **The held-out games are later in time** than every training game, as they
   would be for a real bot.
4. **It was run once.** The script refuses to run again while the results exist.

## 3. How to read the main table

Each row is one combination of three things:

- **setting:**
  - `locked`: the tuned rule (w = 0.4, B = 0.6, J = 2¢, T = 15 s)
  - `default`: the explainer's starting guess (w = 0.2, B = 0.3, J = 3¢, T = 15
    s)
  - `baseline`: plain mid-quoting, a fixed 1¢ either side of the market, no
    protection
- **delay:** how late our score feed is. 0 s is an ideal feed, 3 s a paid feed,
  12.9 s the free feed we actually measured.
- **rule:** how fills are counted.
  - `strict` (conservative): a real trade must go _through_ our price.
  - `touch` (optimistic): trades _at_ our price also count.

| Column          | Meaning                                                                                                                                                   |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `games`         | games in the average                                                                                                                                      |
| `pnl`           | average profit per game after fees, in dollars, with each position settled at the end                                                                     |
| `pnl_ci95`      | the 95% interval is `pnl ± pnl_ci95` (1.96 × SD / √games)                                                                                                 |
| `vs_baseline`   | this setting's profit minus the baseline's **on the same game**, averaged. This is the H3 number                                                          |
| `vs_default`    | the same, against the default settings: did tuning help?                                                                                                  |
| `fills`         | fills per game (each fill is up to 10 contracts)                                                                                                          |
| `markout_cents` | price 60 s after a fill minus our fill price, in cents per contract. **Negative = we were picked off** (the price moved against us right after we traded) |
| `drawdown`      | average worst drop from a high point within a game, in dollars                                                                                            |

**Why "same game" comparisons matter:** profit varies a lot from game to game.
Close playoff games swing much more than blowouts. Comparing each game with
itself removes that variation. That's why the interval on `vs_baseline` (±$4.76)
is small relative to the difference ($46.44).

**A built-in check:** the baseline's numbers are identical at every delay.
That's expected: the baseline ignores our model and has no jump guard, so feed
speed can't affect it.

## 4. The headline (H3)

> H3: the full quoting rule beats plain mid-quoting on profit after fees on
> held-out games, with an interval across games that excludes zero.

| Conservative fills, 12.9 s delay | Profit / game     | vs. baseline (paired) | Fills / game | Markout (¢) |
| -------------------------------- | ----------------- | --------------------- | ------------ | ----------- |
| **Locked (tuned)**               | **−$2.22 ± 0.97** | **+$46.44 ± 4.76**    | 17.4         | −0.78       |
| Default                          | −$12.05 ± 1.16    | +$36.62 ± 4.06        | 73.9         | −1.35       |
| Baseline                         | −$48.66 ± 4.51    | —                     | 265.7        | −1.54       |

The interval for the locked rule's gain over the baseline, **$41.69 to $51.20,
is entirely above zero**, so H3 is supported.

**What that does and doesn't mean:**

- ✅ The design choices beat naive market making by a wide margin on new games:
  quote around Kalshi's price, size the spread to how far a basket would move
  it, and pull quotes after jumps.
- ❌ It does **not** mean the bot makes money. It loses $2.22 per game under
  conservative fills. That interval (−$3.19 to −$1.25) excludes zero, so it is a
  real, small loss. In only 35% of games did the locked rule end up positive.
- **Markout is still negative (−0.78¢):** on average the price moves against us
  after a fill. Much less than the baseline (−1.54¢), but we're still being
  picked off slightly.

## 5. Training vs. held-out: did the results hold up?

| Conservative fills, 12.9 s | Training (792 games) | Held-out (580 games) | Change |
| -------------------------- | -------------------- | -------------------- | ------ |
| Locked profit / game       | −$0.60 ± 0.84        | −$2.22 ± 0.97        | −$1.62 |
| Default profit / game      | −$10.01 ± 1.02       | −$12.05 ± 1.16       | −$2.04 |
| Baseline profit / game     | −$55.33 ± 3.69       | −$48.66 ± 4.51       | +$6.67 |
| **Locked vs. baseline**    | +$54.73 ± 3.87       | **+$46.44 ± 4.76**   | −$8.29 |
| **Locked vs. default**     | +$9.42 ± 0.87        | **+$9.83 ± 1.07**    | +$0.41 |
| Locked fills / game        | 15.0                 | 17.4                 |        |
| Locked, optimistic fills   | +$2.13 ± 0.91        | +$0.01 ± 1.01        | −$2.12 |

How to read it:

- **Some shrinkage is normal.** The best of 568 settings on training games is
  partly lucky on those games, so it does a bit worse on new ones. But the
  locked rule and the _untuned_ default both lost about $2 more per game on
  held-out games. So most of the drop looks like the Feb–Jun market being harder
  (it includes 80 playoff games), not overfitting.
- **The gain over the baseline shrank** from $55 to $46, mostly because the
  baseline itself did _better_ on these games (−$48.66 vs −$55.33).
- **The gain from tuning didn't shrink at all** ($9.42 → $9.83). That's the
  clearest sign the tuned settings aren't overfit.
- **Break-even was a training result.** On training games the locked rule's
  interval included zero. On held-out games it doesn't. The honest statement:
  close to break-even, but still slightly negative under conservative fills.

## 6. Feed speed: how much does a faster feed help?

Locked rule, conservative fills (it was tuned at 12.9 s only):

| Feed delay             | Profit / game     | Fills / game | Markout (¢) |
| ---------------------- | ----------------- | ------------ | ----------- |
| 0 s (instant)          | **−$0.02 ± 0.85** | 7.6          | **+0.44**   |
| 3 s (paid feed)        | −$1.77 ± 0.93     | 13.4         | −0.71       |
| 12.9 s (our free feed) | −$2.22 ± 0.97     | 17.4         | −0.78       |

The default rule shows the same pattern, but stronger: −$5.53, −$9.98, −$12.05.

- **A late feed costs money.** With an instant feed the rule breaks even, and
  its fills are on average _good_ trades (positive markout).
- **A late feed means more fills, and worse ones.** When our model shows an old
  score, our quotes sit at a stale price and fast traders trade against them.
  That's the "picked off" effect we measured in the live-lag study, showing up
  in profit.
- This repeats the training finding: **speed matters more than prediction.** But
  the gap between 0 s and 12.9 s is now about $2 per game for the tuned rule,
  much smaller than the $6.52 for the default. Wider quotes and a more sensitive
  jump guard protect against a slow feed.

## 7. By quarter (12.9 s delay, conservative fills)

| Segment | Games | Locked profit / game | Locked vs. baseline | Locked fills | Baseline profit / game |
| ------- | ----- | -------------------- | ------------------- | ------------ | ---------------------- |
| Q1      | 580   | −$0.06 ± 0.18        | +$2.84 ± 0.30       | 2.4          | −$2.90                 |
| Q2      | 580   | −$0.40 ± 0.32        | +$4.99 ± 0.50       | 3.4          | −$5.39                 |
| Q3      | 580   | −$0.33 ± 0.49        | +$10.54 ± 1.15      | 5.3          | −$10.88                |
| Q4      | 580   | −$1.31 ± 0.73        | +$25.88 ± 3.40      | 5.9          | −$27.19                |
| OT      | 22    | −$3.21 ± 4.29        | +$57.54 ± 21.28     | 8.0          | −$60.75                |

How a quarter's profit is counted: the change in our position's value during
that quarter, so a position carried into the next quarter counts there. The
final payout counts in the last quarter played. The quarters add up exactly to
the whole-game number: −0.06 − 0.40 − 0.33 − 1.31, plus the OT loss spread over
all 580 games (−3.21 × 22/580 = −0.12), equals **−$2.22**.

How to read it:

- **Risk grows as the game goes on.** Late in a close game one basket moves the
  price the most, so that's where a stale quote costs most. The baseline loses
  $27 in Q4 alone.
- **That's exactly where the rule helps most.** More than half of its $46
  advantage comes from Q4 (+$25.88). The rule widens its spread when a basket
  would move the price more, and that pays off most late.
- **The rule's own losses are spread thin.** The largest is Q4 at −$1.31, and Q1
  is essentially zero.
- **Overtime (we kept quoting in OT):** only 22 games, so the numbers are noisy.
  The locked rule lost $3.21 per OT game, with an interval (−$7.50 to +$1.08)
  that includes zero. It costs $0.12 per game when averaged over all games.
  Quoting in OT doesn't significantly hurt, and the rule is far better than the
  baseline there (+$57.54). Keeping OT quoted was reasonable, but 22 games can't
  tell us much more.

## 8. Close vs. lopsided games (12.9 s delay, conservative fills)

A **close** game is one within 5 points at some point in the last 5 minutes of
the 4th quarter or in overtime. That's the NBA's "clutch" definition. The split
is only for reporting. It uses how the game turned out, so a bot couldn't know
it in advance.

|          | Games | Locked profit / game           | Locked vs. baseline | Locked fills | Baseline profit / game |
| -------- | ----- | ------------------------------ | ------------------- | ------------ | ---------------------- |
| Close    | 230   | **−$0.16 ± 1.92** (break-even) | **+$93.29 ± 8.29**  | 26.9         | −$93.45                |
| Lopsided | 350   | **−$3.57 ± 0.97**              | +$15.66 ± 2.50      | 11.1         | −$19.23                |

(Check: (230 × −0.16 + 350 × −3.57) / 580 = −$2.22.)

How to read it:

- **Close games are where naive market making falls apart.** The baseline loses
  $93 per close game. The locked rule breaks even in them, an advantage of $93
  per game.
- **Surprise: the locked rule's losses come from lopsided games.** It loses
  $3.57 per lopsided game but nothing in close games.
  - **Why (checked afterwards, exploratory: `src/fill_anatomy.py`, notebook section 7,
    `figures/results/8_trend_exploratory.png`).** Same locked settings, nothing re-tuned.
    Each fill's profit splits exactly into the spread earned (our price vs. the market
    price when we traded), the inventory result (that market price vs. the settlement),
    and fees. The same pattern shows in training and held-out games:
    - **Thinner spread:** lopsided games earn 1.9¢ per contract vs 3.4¢ in close
      games. A basket barely moves the price there, so the rule quotes narrower.
    - **Bigger inventory losses:** −5.0¢ vs −3.0¢ per contract.
    - **Most of the loss is from fills against the previous 2-minute trend:** −$2.32
      of the −$3.57 per game. The *same kind* of fill makes **+$1.15 per game in close
      games**, where prices tend to bounce back. In blowouts, moves keep going.
    - **Our first guess was partly wrong.** The losses aren't concentrated near 0¢ or
      100¢. They're spread across price levels. It's the trend that matters.
  - **For a future version:** tell the two situations apart during the game (e.g.
    score margin and time left). A blanket trend filter would give up the close-game
    profit. Untested; it would need new tuning on training games and a new held-out
    period.

## 9. Optimistic fills (the upper bound)

With optimistic fills, all three settings do better, because they get more fills
and the extra ones are "good" ones. The locked rule makes **+$0.01 ± 1.01** per
game at 12.9 s (break-even) and **+$2.66 ± 0.99** with an instant feed. It still
beats the baseline by **$34.93 ± 4.16** per game. That's the only fill rule and
feed combination where the locked rule is clearly profitable.

**Why we report the conservative number as the headline:** we don't know our
place in Kalshi's order queue. Counting only trades that go _through_ our price
is pessimistic, because those are mostly the trades where the price is moving
against us. Counting every trade at our price is generous. The true result is
somewhere in between.

## 10. Caveats to state in the report

- **Fill realism.** See section 9. The real answer is between the two fill
  rules.
- **No real order book.** Kalshi's trade history has no best bid and ask, so the
  recent trade price stands in for both. We also ignore our own effect on the
  market.
- **The 15-fill floor set how actively the bot trades.** The tuning search kept
  pushing toward "trade as little as allowed". The locked setting averaged
  exactly 15 fills per game in training (17.4 on held-out games). A different
  floor would give a different trade-off between how much it trades and how much
  it loses.
- **The 12.9 s feed delay comes from one night (8 games).** The conclusion that
  we're much slower than the market holds either way.
- **Overtime: 22 games.** Too few to say whether quoting in OT helps or hurts on
  its own.
- **The held-out period differs from training.** It includes playoffs, and the
  baseline did noticeably better on it. Comparing settings on the same games
  handles this. Absolute profit levels are less comparable across periods.

## 11. Numbers for slides

- **H3 supported:** tuned rule beats plain mid-quoting by **$46 per game (95% CI
  $42–$51)**, 580 held-out games. It wins in 91% of games.
- **Own profit:** **−$2.22 ± 0.97 per game** (conservative fills) to **+$0.01 ±
  1.01** (optimistic). That's roughly break-even, not yet profitable.
- **Tuning generalized:** **+$9.83 per game** over the starting settings
  (training: +$9.42).
- **Feed speed:** instant feed: break-even (−$0.02). Our 12.9 s free feed:
  −$2.22.
- **Where it matters:** Q4 gives +$25.88 of the $46. Close games: **+$93 per
  game** vs. the baseline.
- **Open problem:** the remaining losses come from lopsided games (−$3.57 per
  game), mostly from fills against a 2-minute trend. The same fills are profitable
  in close games (exploratory).
