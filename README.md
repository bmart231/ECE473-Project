# ECE473 Project

## Domain-Specialized Market Making for NBA Prediction Markets

### What we're doing:

We are building a market maker for Kalshi NBA game-winner contracts. We started
out planning to quote around our own live **win** probability. Testing showed
two things: our model is no more accurate than Kalshi's price, and our free NBA
feed is ~13 s behind the market. So the final rule quotes around **Kalshi's
price**, uses our model as a small nudge, and protects itself from being picked
off. The question (H3): does it beat a market maker that just follows the market
mid, on profit after fees, on games it has never seen?

**Result (12/1/2026):** yes. On 580 held-out games it beat plain mid-quoting by
**$46.44 per game (95% CI $41.69–$51.20)**. But it still loses **$2.22 per
game** under our conservative fill assumption, so it isn't profitable yet.

**Pivot** Given that we weren't able to out predict and get late feed, we
shifted towards quoting and centering a good mid price.

### For references

1. **Jupyter notebooks:** more in-depth explanations of the data and charts.
   Each one is also saved as a `.pdf`, so you can read it without running
   anything. In the order the project happened:
   - `notebooks/project_so_far.ipynb`: the Stern random-walk model, the Elo
     prior, fitting $\sigma$, and the first market test (2025 Finals Game 6).
     **How we used the random walk.**
   - `notebooks/kalshi_comparison.ipynb`: our model vs Kalshi on 799 games: who
     predicts better, calibration, and what $\sigma$ the market acts like it
     uses.
   - `notebooks/lead_lag.ipynb`: does Kalshi move before or after the NBA feed's
     timestamp for a play?
   - `notebooks/live_lag.ipynb`: how late the free NBA feed delivers plays
     during live games (~13 s).
   - `notebooks/backtest_results.ipynb`: tuning the quoting rule and the
     one-time held-out test (H3).
   - `final/RESULTS.ipynb`: the follow-up to the TA's feedback: real Kalshi
     traders, a tuned standard market maker, and forecast accuracy vs feed
     delay.
2. **Written explainers:**
   - `ProjectExplainer.pdf`: a plain-language walkthrough of the project.
   - `quoting_rule.md`, `QuotingRule_Explainer.pdf`,
     `QuotingRule_Parameters.pdf`: the quoting rule and what each setting does.
   - `sigma_results.md`: the $\sigma$ fit and calibration.
   - `RealMarketBaseline_Explainer.pdf`: how we compare against the real market
     makers on Kalshi.
   - `final/RESULTS.md` and `final/DYNAMIC_SUMMARY.md`: the final results, and
     the test of dynamic spreads.

Full proposal $\rightarrow$ `ECE473_Project.pdf`. Running log of results and
decisions: `ProgressLog.md`.

## How it works

1. **Pregame prior:** Kalshi's own price at tip-off. Elo ratings were tried and
   did worse.
2. **Live model:** the Stern (1994) random-walk model turns the score margin and
   the time left into $\mathbb{P}$(home wins). Its one free parameter, $\sigma$,
   sets how much a lead is worth.
3. **Quoting** (`src/quoting.py`, explained in `quoting_rule.md`):
   - **Center:** quote around Kalshi's price, nudged toward the model.
   - **Width:** a spread sized to how far one basket would move the price.
   - **Skew:** lean quotes to unload inventory.
   - **Jump guard:** pull quotes for 15 s after a sudden price jump.
4. **Backtest:** replay every second of past games against real Kalshi trades.
   Tune on training games, then test once on held-out games.

## What we've done so far (updated 12/1/2026)

- **Data:** 10 seasons of NBA play-by-play (2015-16 to 2024-25), plus the Kalshi
  and `nba_api` feeds checked on real games.
- **Model:** Stern model and Elo prior implemented.
- **Fit:** $\sigma$ = **19.64**, fitted on 2015-23 and checked on 2024-25. The
  live model cuts log loss from 0.61 (Elo alone) to 0.46 and is well calibrated
  (`sigma_results.md`).
- **First market test:** 2025 Finals Game 6, model vs Kalshi. They track closely
  (average gap about 3 cents), but the model trusts leads more than the market
  does.
- **799-game comparison** (Apr 2025 to Jan 2026,
  `notebooks/kalshi_comparison.pdf`):
  - The model predicts the winner **no better than Kalshi** (log loss +0.0003 ±
    0.0037), so any profit has to come from the spread.
  - Starting from **Elo is worse** than starting from Kalshi's pregame price.
  - The model is **too extreme**: the market acts as if $\sigma \approx 22$, not
    19.64, and is better calibrated.
- **Lead-lag** (150 games, 8,105 scoring plays, `notebooks/lead_lag.pdf`; method
  in `LeadLag_Plan.md`):
  - Kalshi reacts **after** the NBA feed's play timestamp, not before: 20% of
    the move is done by the timestamp, half by +3.1 s, and trading peaks at +1
    s.
  - The market reacts fastest in Q4 (half by +2.2 s) and moves about half as
    much as the model's jump.
- **Live feed delay** (8 games on 11/15, `notebooks/live_lag.pdf`): the free NBA
  feed delivers a basket a median **12.9 s** after it happens. By then about 95%
  of Kalshi's move is done, so we redesigned the rule to quote around Kalshi's
  price.
- **Backtest, tuning and the held-out test**
  (`notebooks/backtest_results.ipynb`, `HeldOut_Results.md`):
  - **Tuning:** 568 settings on 792 training games. Locked w = 0.4, B = 0.6, J =
    2¢, T = 15 s: the most profitable setting with at least 15 fills per game.
  - **Held-out test, run once on 580 games:** the tuned rule beats plain
    mid-quoting by **$46.44 per game** (H3 supported) but loses $2.22 per game
    itself. Tuning added $9.83 per game over the original settings on new games.
  - **Where it helps:** an instant feed would bring it to break-even. Its
    advantage is concentrated in Q4 and in close games.
  - **Exploratory:** the remaining losses come from lopsided games, from fills
    against the price's 2-minute trend.

## Repo layout

| Path                                | What it is                                                |
| ----------------------------------- | --------------------------------------------------------- |
| `src/download_pbp.py`               | Downloads the play-by-play data into `data/raw/pbp/`      |
| `src/play_by_play.py`               | Cleans play-by-play into scoring plays and a games table  |
| `src/prior.py`                      | Elo pregame prior                                         |
| `src/stern.py`                      | Stern win probability model                               |
| `src/fit_sigma.py`                  | Fits σ and reports log loss, Brier and calibration        |
| `src/prototype_game_6.py`           | Game 6: Kalshi vs model chart                             |
| `src/live_prototype.py`             | Kalshi vs model for any game from Apr 2025 on             |
| `src/batch_compare.py`              | Kalshi vs model over many games; saves data and charts    |
| `src/compare_plots.py`              | Charts for the batch comparison                           |
| `src/lead_lag.py`                   | Kalshi trades around scoring plays: who moves first       |
| `src/lead_lag_plots.py`             | Charts for the lead-lag study                             |
| `src/downloads.py`                  | Shared retries, per-game cache and batch download loop    |
| `src/feed_delay.py`                 | Live logger: when the NBA feed delivers each play         |
| `src/live_lag.py`                   | Feed delay vs Kalshi's reaction on the live-logged games  |
| `src/quoting.py`                    | The quoting rule (pure functions, unit-tested)            |
| `src/backtest.py`                   | Replays one game second by second; fills, profit, markout |
| `src/backtest_batch.py`             | Backtest over many games; downloads plays and trades      |
| `src/tune.py`                       | Tunes the rule on training games; locks the pick          |
| `src/heldout.py`                    | The one-time held-out test (H3); refuses to run twice     |
| `src/fill_anatomy.py`               | Exploratory: where the tuned rule's losses come from      |
| `src/results_plots.py`              | Charts for the final results (`figures/results/`)         |
| `notebooks/project_so_far.ipynb`    | Walkthrough of the model, fit and Game 6                  |
| `notebooks/kalshi_comparison.ipynb` | Batch comparison results and conclusions (also as `.pdf`) |
| `notebooks/lead_lag.ipynb`          | Lead-lag results and conclusions (also as `.pdf`)         |
| `notebooks/live_lag.ipynb`          | Live feed delay results (also as `.pdf`)                  |
| `notebooks/backtest_results.ipynb`  | **Final results:** tuning and held-out test (also `.pdf`) |
| `figures/kalshi_comparison/`        | Charts from each batch run, one folder per run size       |
| `figures/lead_lag/`                 | Charts from each lead-lag run, one folder per run size    |
| `figures/results/`                  | Final result charts, numbered in report order             |
| `data/processed/tuned_params.json`  | The locked settings (committed before the held-out run)   |
| `testing_docs/`                     | Small demos of the Kalshi and `nba_api` APIs              |

## Setup

### using uv for faster rust but i think pip should work fine too

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```
uv sync                                        # install dependencies
uv run python src/download_pbp.py              # download play-by-play (once)
uv run python src/fit_sigma.py                 # fit sigma
uv run python src/prototype_game_6.py          # Game 6 chart
uv run python src/batch_compare.py --n 803     # all games vs Kalshi (cached after the first run)
uv run python src/lead_lag.py                  # lead-lag on 150 games (needs batch_compare first)
uv run python src/feed_delay.py                # during live games; then add --summary for the numbers
uv run python src/backtest_batch.py --download # plays + trades for training and held-out games (~1.5 h, once)
uv run python src/backtest_batch.py            # the 2x2 comparison on training games
uv run python src/tune.py                      # tuning on training games (~35 min, parallel); locks the pick
uv run python src/heldout.py --saved           # show the held-out results (the run itself is done, once)
uv run python src/fill_anatomy.py              # exploratory: where the losses come from
uv run python src/results_plots.py             # every final chart into figures/results/
```

## Next steps

- **Future work (for work beyond this course):**
  - quote differently in lopsided games, using the score margin and time left
  - a faster score feed
  - Kalshi's WebSocket order book instead of the ~13 s stale REST order book
  - external factors we didn't go into further detail for this project
    (Pinnacle, Polymarket, injury news)
