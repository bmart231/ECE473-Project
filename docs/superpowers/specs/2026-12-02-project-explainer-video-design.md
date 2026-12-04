# Project explainer video: design (12/2/2026)

An animated, 3Blue1Brown-style video that walks the team through the whole project: the goal,
how the model works, how we tested it, the results, and what's next.

## 1. Why, and who it's for

- **Audience:** Angel and Arjav (and Bryan). They need to **catch up on where the project
  stands**.
  - It is *not* for assigning presentation parts, and it is not the presentation itself.
- **The team are visual learners, and this project is hard to picture.** Order books, random
  walks, a race between the market and our data feed, second-by-second replays: these need to
  be *seen*. **Animation is the point.** A slideshow with fades would fail even if every word
  were right.
- **How they'll watch:**
  - On their own laptops, silent, able to pause and rewind.
  - Bryan may also talk over it.
  - No audio.
- **Success:** after watching, a teammate can explain in their own words:
  1. what a market maker does and how it loses money (getting picked off)
  2. how our model turns score + time left into a win probability
  3. the two surprises that changed the design: the model ties Kalshi, and our feed is ~13 s late
  4. the five steps of the quoting rule
  5. how the backtest decides fills and profit
  6. why we tuned with a 15-fill floor and kept a held-out set
  7. the headline result, its limits, and what's next
- **Timing:** the presentation is Thursday 12/3, so the video should be ready **today (12/2)**.

## 2. Goals, non-goals, anti-goals

**Goals**
- **The full story, about 15 minutes** (14–17 is fine), in **12 chapters** (section 6). Each
  chapter is its own clip, and there is also one combined video, so people can watch in
  sittings.
- **Animation first:** every idea is *shown* happening. Captions are short and support the
  picture.
- **Clean and organized (Bryan's emphasis):**
  - one idea on screen at a time
  - the same layout, colors, type and pacing in every chapter
  - nothing overlapping, nothing crammed
- **The mix Bryan picked:**
  - introduce each idea with a **clean made-up example** (round numbers, simple shapes)
  - then show it on **real data**, using one real game (2025 Finals Game 6) as a recurring
    thread
  - the results chapters use the real totals over all games
- **Every number is right.** Numbers come from saved results or the project's own code, and
  match `ProjectSummary.md` and `HeldOut_Results.md`.

**Non-goals**
- Voiceover, music or sound.
- Presentation roles or the slide deck.
- New analysis.
  - Nothing is re-tuned, and the held-out test is never rerun (`heldout.py` refuses anyway).
  - The video only *reads* saved results, and replays Game 6 through the existing backtest
    functions. Game 6 is a training game, so this is read-only and fine.
- Changing anything in `src/`. The video code imports from `src/` without modifying it.
- Copying 3Blue1Brown's actual characters, art or music. We want the *style*: dark background,
  smooth transformations, color-coded math.

**Anti-goals: these would make it a failure even if it works**
- **Clutter:**
  - walls of text
  - several ideas on screen at once
  - overlapping labels
  - small fonts
- **Captions too fast to read.** It's silent, so the captions are the voice.
- **Slideshow feel:** static text slides, or charts that just fade in without building up.
- **Inconsistent colors,** e.g. Kalshi drawn in blue in one chapter and our model in blue in
  another.
- **Wrong numbers or over-claiming.** The video must never say or imply:
  - "our model beats Kalshi": it ties
  - "the market maker is profitable": it beats the baseline by $46 a game but still loses
    $2.22 a game (break-even with optimistic fills)
  - that Game 6's result is typical: it's one *training* game, and the averages are very
    different
  - training numbers as the final result: the headline is the held-out test
  - "we fixed the lopsided-game losses": that analysis is exploratory, and nothing was tested
  - that σ = 19.64 is used in the quoting rule: the rule uses σ = 22
  - that we quote around our model: we quote around Kalshi's price, with model weight 0.4

## 3. Constraints

- **Machine:** Windows 11, Python 3.13, uv.
  - Manim Community 0.22.x supports this. It encodes video itself (PyAV), so it needs no
    ffmpeg, and its Cairo and Pango pieces have Windows wheels for Python 3.13.
- **No LaTeX is installed.** Manim's `MathTex` / `Tex` need LaTeX, so they can't be used.
  - Equations are rendered with matplotlib's built-in math renderer (mathtext, `cm` fontset for
    the LaTeX look) to SVG, then loaded with `SVGMobject`.
  - Parts of an equation are colored by glyph index.
  - Don't install a TeX distribution without asking Bryan.
- **Fonts:** `Text` uses fonts installed on Windows. "Segoe UI" is always present. Viewers only
  get the MP4, so fonts don't need to travel.
- **Output:** 1920×1080 at 30 fps, MP4 (H.264). Drafts can render at low quality for checking.
- **Data is read-only.** Never write to `data/processed/`. Caches the video needs go under
  `video/` (git-ignored).
- **Git:**
  - Bryan commits and pushes himself. Don't commit unless he asks.
  - Rendered media stay out of git unless Bryan decides otherwise. GitHub rejects files over
    100 MB, so a large final MP4 goes to Google Drive.

## 4. Approaches

| | Approach | Trade-off |
|---|---|---|
| A | Clean made-up examples only | Easiest to read. But viewers never see what our real data looks like, and the jump to the results is abrupt. |
| B | One real game (Game 6) throughout | Concrete, and connects to the notebook charts. But some ideas are hard to see in noisy real data, and some (tuning, the data split) don't fit one game. |
| **A + B (picked by Bryan)** | **Clean example first, then the same idea on Game 6 where it fits; real totals for the results** | The clean example teaches the idea, and the real game shows it's ours. A bit more work than A. |
| (dropped) | Animate the existing notebook figures only | Fastest, but doesn't explain the hard-to-picture parts, which is the whole reason for the video. |

**Format:** we also considered narration (a computer voice or Bryan's own) and Bryan talking
over it live. **Bryan picked silent with on-screen captions.**

## 5. Who decided what

**Decided by Bryan:**
- Manim, 3Blue1Brown style.
- Silent with on-screen captions.
- A mix of clean examples and the real Game 6.
- Clean and organized visuals.
- Purpose: a run-down so everyone catches up, covering goal → model → testing → results →
  what's next, plus anything else worth explaining.

**Claude's calls (Bryan can change any of these):**
- Length (~15 min) and the 12-chapter outline below, including a short "where we are now"
  preview at the start.
- The look: dark background, the color map, fonts, layout grid, and pacing rules (section 7).
- Tech:
  - Manim Community in a uv dependency group `video`, so teammates' plain `uv sync` doesn't
    install it.
  - Equations through matplotlib mathtext.
  - All video code in `video/`.
- **Build order:** shared style + data modules, then **chapters 0–1 rendered first for Bryan's
  look-and-pacing check.**
  - The rest is built while he looks. Most look changes land in the shared style module and
    carry through.
- **Delivery:**
  - Each chapter's clip goes to Bryan as soon as it's finished, so even a hard cutoff leaves
    a usable, in-order set.
  - The complete story beats polish: if time runs short, simplify animations rather than drop
    chapters.
  - Bryan shares the video with Angel and Arjav himself. Claude uploads it to his Google Drive
    only if he asks.
- A `video/script.md` with every caption by chapter. It doubles as a script Bryan can read
  from.

## 6. The video, chapter by chapter

Each chapter is a sequence of **beats**: one caption plus the animation it describes. The
captions below are drafts. The builder may reword and split them (within the rules in section
7), but must keep the meaning and the numbers.

**Data tags:**
- **[A]** = a clean made-up example
- **[G6]** = real Game 6 data
- **[ALL]** = real totals over many games

The numbers are verified (section 9).

### Ch 0 · Title and road map (~0:30)
1. Title: "Market Making on Kalshi NBA Markets", with "ECE 473 · Angel Chang Liu ·
   Arjav Akkole · Bryan Martinez".
2. The question, centered: *Can a basketball model help a market maker on Kalshi?*
3. **Road map:** five stops on a path: **Goal → Model → Testing → Results → Next.** The 12
   chapters show as small ticks under their stops.
   - This map comes back, shrunk, as the progress indicator.
4. **Where we are now** (a one-line preview, since this is a catch-up):
   - The model doesn't beat the market's own price.
   - But our quoting rule cut a simple market maker's losses by about 95%.
   - The final test is done.

### Ch 1 · Kalshi and market making (~1:30) [A]
1. **The contract:** a card reading "Pays $1 if IND wins · $0 if OKC wins". A 62¢ price tag
   becomes a bar filled to 62%: *the price is the market's chance.*
2. **The order book** as a ladder of price rows: other traders' bids (willing to buy) below,
   asks (willing to sell) above. Best bid 61¢, best ask 63¢, and the market price (mid) 62¢
   between them.
3. **We post both sides:** our bid at 60¢ and ask at 64¢ appear in our color.
4. **Earning the spread:**
   - a buyer takes our ask and a seller hits our bid
   - a small ledger shows "bought 10 @ 60¢, sold 10 @ 64¢ → +$0.40"
   - *we earn the gap whoever wins*
5. **Fees:** a small fee nibbles at the ledger. Compute it with `quoting.kalshi_fee`: the maker
   fee is 1.75% × P × (1−P) per contract, rounded up per order.
6. **Getting picked off:**
   - a basket happens and the fair price jumps to 70¢ before we update
   - fast traders buy from our old 64¢ ask
   - we're now short contracts worth 70¢: −6¢ each, and the ledger turns red
7. **Markout:** a ruler from each fill's price to the price 60 s later. *If the price moved
   against us, it was a pick-off.*
8. **Summary:** three blocks, **profit = spread earned − pick-off losses − fees**.

### Ch 2 · The original plan and the test (~0:45) [A]
1. **The plan:** a white market line and a yellow model line. Our quotes are centered on the
   model: *quote around our own live win probability, updated after every play.*
2. **The bet:** if our model knows the fair price first, fast traders can't pick us off.
3. **The baseline to beat:** a gray band 1¢ either side of the market line, plain mid-quoting.
   No game information and no protection.
4. **The test (H3):**
   - a number line of "our profit − baseline's profit, $ per game" with a 95% interval bar
   - *to pass, the whole bar must sit right of zero, on games never used to build the rule*

### Ch 3 · How the model works (~2:00) [A → G6]
1. **Axes:** score margin (home − away) against game time. A made-up margin path runs up to
   "home +5, 12 min left". *The model needs only the margin and the time left.*
2. **Random walk (Stern, 1994):**
   - from that point, ~50 thin, faint future paths fan out to the final buzzer, drawn together
   - *treat the rest of the game as a random walk*
3. **Counting futures:**
   - the path ends pile into a bell curve at the buzzer, and the area above 0 is shaded
   - label it **70%** (up 5, 12 min left, σ = 19.64, even pregame odds = 0.695)
   - *the share of futures where home ends ahead is the win probability*
   - The curve and the % come from `stern.stern_p`, not from counting the drawn paths.
4. **Time matters:** the same +5 lead at 2 min left. The fan narrows and the shaded area grows
   to **89%**.
5. **σ is how far the margin can still swing.** A σ slider moves 12 → 16 → 19.64 and the fan
   widens: home up 10 at halftime goes **88% → 81% → 76%**. *A bigger σ makes a lead worth
   less.*
6. **The formula builds piece by piece, color-matched to the picture:**
   - P(home wins) = Φ((m + μτ) / (σ√τ))
   - m = current margin (where the paths start)
   - τ = fraction of the game left (how long they run)
   - σ = swing (how wide they fan)
   - μ = the pregame favorite's edge (a drift)
   - Φ = the bell curve's area
7. **Fitting σ:**
   - fit on earlier seasons (2015–23), giving **σ = 19.64**
   - checked on 2024–25, which the fit never saw
   - two bars: log loss with the pregame Elo rating alone **0.61** vs live model **0.46** (lower
     is better)
8. **Calibrated:**
   - predicted-vs-actual dots hug the diagonal
   - *when it says 70%, the home team wins about 70% of the time*
   - 35 of 40 buckets are within 3 points
9. **[G6]** The model's win-probability line draws across the real game, with a score ticker:
   2025 Finals Game 6, OKC at Indiana (Indiana won).
   - For chapters 3–4, the model line uses σ = 19.64, starting from Kalshi's tip-off price, as
     in our 799-game comparison.

### Ch 4 · Surprise 1: the model ties Kalshi (~1:15) [G6 → ALL]
1. **[G6]** Kalshi's price (white) draws over the model (yellow). *They track closely.*
   - Compute the average gap for Game 6; the README says about 3¢.
2. **[G6]** Highlight moments where the model is more extreme. *Our model trusts leads more than
   the market does.*
3. **[ALL] A tie:**
   - a number line of log loss (model minus market) over 799 games: **+0.0003 ± 0.0037**
   - the interval straddles zero
   - *no better than Kalshi at predicting winners*
4. **[ALL] Calibration side by side:**
   - when the model says 25%, the home team wins ~31%, while the market sits on the diagonal
   - *Kalshi prices games as if σ ≈ 22*
5. **[ALL] The pregame start:** Kalshi's pregame price beats our Elo ratings (0.027 ± 0.017
   log loss).
6. **Takeaway card:** *no prediction edge, so any profit has to come from the spread.*

### Ch 5 · Surprise 2: we're ~13 s late (~1:15) [ALL → G6]
1. **The market's reaction:**
   - a timeline from −5 s to +20 s with a basket at 0
   - the market's move fills in as an S-curve (from the lead-lag event study: 150 games, 8,105
     scoring plays)
2. **Markers:**
   - trading peaks at **+1 s**
   - **half the move is done by +3.1 s** (in Q4, by +2.2 s)
3. **Our feed:**
   - an icon travels the timeline and arrives at **+12.9 s** (median; the 10th–90th percentile
     range 8.0–17.8 s is shaded)
   - measured live on 11/15 over 8 games
4. **Where the time goes:** three stacked segments. The scorer logs the play (~4.8 s), the file
   is republished (by ~8.7 s), then the cache adds ~4 s more.
5. **Too late:**
   - mark the S-curve's own value at +12.9 s, read from the data (≈ 89% in the 150-game study)
   - *by the time our feed delivers a basket, about 90% of Kalshi's move is over (95% on the
     night we logged live)*
   - Don't put a single "95%" next to a curve that reads 89%.
6. **[G6] A real basket:**
   - Kalshi's price jumps
   - the model line, fed 12.9 s late, jumps later
   - shade the gap: *quotes centered on our model would sit at the old price and get picked
     off*
7. **Takeaway:** *we can't out-predict the market or out-run it. The edge has to come from how
   we quote.*

### Ch 6 · The quoting rule we built (~2:15) [A → G6]
Use the **final (tuned) settings** here. Chapter 8 explains how they were chosen, so say so
once ("settings chosen by tuning, chapter 8"). From here on the model uses **σ = 22**; say so
when it changes.

1. **A pipeline of five boxes:** Center → Width → Skew → Guard → Round & check. *Every second,
   the rule sets one bid and one ask.*
2. **Center:**
   - a slider between the market (white) and the model (yellow), set at **w = 0.4**
   - *mostly Kalshi's price, nudged toward our model*
   - when the market jumps and our feed hasn't caught up, the weight drops to 0 (the model is
     stale)
3. **Width:**
   - a "basket sensitivity" heat map (price × time left): how many cents one 2-point basket
     would move the price now
   - **~4¢** tied at tip-off, **~17¢** tied with 2 min left
4. **Width formula:**
   - **h = max(1¢, A + B·sensitivity)**, with A = 0.5¢ and **B = 0.6**
   - the quote band widens as the clock runs down
   - *one basket can't jump past our quotes*
5. **Skew:**
   - a position meter from −100 to +100
   - long 30 contracts → both quotes slide down by (position/100)·h
   - *more likely to sell and get back to flat*
6. **Jump guard:**
   - the market moves **≥ 2¢ within 2 s** → the quotes vanish → a **15 s** countdown ring → they
     return
7. **Round & check:**
   - bid rounds down, ask rounds up
   - never cross the market
   - no quotes below 3¢ or above 97¢
   - 10 contracts per quote
8. **Worked example (exact numbers from `src/quoting.py`):**
   - Q4, 5:00 left, Kalshi 61¢/63¢, model 66¢, long 30
   - center **63.6** → half-width **6.9** → skew **−2.1** → **bid 54¢ / ask 69¢**
   - optional: a faint ghost of the first-guess settings' 58¢/66¢ to show tuning made it wider
9. **[G6] The whole real game:**
   - the band hugs Kalshi's price, with gaps where the guard fired and fills as markers
   - Game 6 is a blowout, so it shows the *other* side of the width rule:
     - widest in Q2 (median half-width ~3.5¢)
     - narrowing as Indiana pulls away (~2.5¢ in Q3)
     - **no quotes at all in Q4**, where Indiana's price sits at 98–99¢ (above the 97¢ cutoff)
   - *near 0¢ or 100¢ a basket barely moves the price, so the band is thin, or we step out*
   - "Widens late in a close game" is carried by the clean example and the heat map (beats
     3–4), not by Game 6.
   - This also sets up chapter 10 (thin spreads in lopsided games).
10. **Baseline reminder:** the same code with the extras off: a gray 1¢ band, no model, no
    guard.

### Ch 7 · The backtest: replaying games (~1:30) [A → G6]
1. **The replay:** a clock ticks second by second. *We test by replaying past games, without
   risking money.*
2. **What the bot knows:** only what it would have known live:
   - Kalshi's recent price (median of the last 5 s of trades)
   - the score as our feed showed it, **12.9 s late** (we also tested 0 s and 3 s)
3. **Latency:** a quote decided at second t goes live at second t + 1.
4. **[A] The conservative fill rule:**
   - trade dots stream past our bid and ask
   - a trade that goes **through** our price counts as a fill
5. **[A] The optimistic fill rule:**
   - trades exactly **at** our price also count, giving more fills
   - *the truth is in between*
6. **Accounting:**
   - a fee on every fill
   - contracts pay $1 or $0 at the end
   - → profit per game
   - also: a 60 s markout per fill
7. **[G6] The real game** (final settings, 12.9 s, conservative fills):
   - fills pop onto the chart and a profit counter runs to **+$14.44 on 6 fills**
   - then bars: first guesses **+$9.54 (39 fills)**, baseline **−$10.01 (202 fills)**
8. **[G6] Where that $14.44 came from:**
   - the bot ended the game **holding 20 Indiana contracts** (bought at 41–64¢)
   - Indiana won, so they paid $1 each
   - *most of the profit was a lucky position, not spread*
9. **One game is noise:**
   - *so we compare each rule with the baseline on the same game, over hundreds of games*
   - average ± 1.96·SD/√n, a 95% interval

### Ch 8 · Training vs. held-out, and tuning (~1:30) [ALL]
1. **The split:**
   - a calendar strip from Apr 2025 to Jun 2026
   - training is Apr 2025 – Jan 2026 (**792 games**)
   - held-out is Feb – Jun 2026 (**580 games**), which slides into a locked vault
2. **First guesses on training:**
   - bars: baseline **−$55.33**, first guesses **−$10.01** per game
   - *already $45 a game better, but still losing*
3. **Spread width matters most:** a build-up (waterfall) of the first-guess rule's
   **+$45.31** over the baseline:
   - sizing the spread to basket risk **+$39.40**
   - then the jump guard **+$4.16**
   - then the model nudge **+$1.75**
   - These match `ProjectSummary.md`'s "~$39 of the $45".
4. **Speed vs. model:** our model's extra value falls with feed delay: **+$8.70** (instant) →
   **+$5.08** (3 s) → **+$1.75** (12.9 s).
5. **Tuning:**
   - a grid of **568** tiles, one per combination of w, B, J, T and the staleness option
   - they light up by profit as each is replayed on all 792 training games
6. **The trap:**
   - a scatter of fills per game vs. profit
   - *under conservative fills, trading less always loses less*
   - the "best" settings fill only ~5 times a game, so they barely make a market
7. **The floor:**
   - a line at **15 fills per game**, and the best setting to its right is picked:
     **w = 0.4, B = 0.6, J = 2¢, T = 15 s**
   - training result: **−$0.60 ± 0.84** per game
8. **Overfitting check:**
   - the rankings on the earlier and later halves of training agree (**0.99**)
   - the pick is **#1 in both**
9. **Locked:** a settings card and a padlock. *Saved and committed before any held-out game was
   read.*

### Ch 9 · The held-out test (~1:45) [ALL]
1. **The vault opens once:** 580 games, Feb – Jun 2026.
2. **Profit per game** (conservative fills, 12.9 s, with 95% CI whiskers):
   - baseline **−$48.66**
   - first guesses **−$12.05**
   - tuned **−$2.22**
3. **Game by game:**
   - a strip of 580 dots, each one game's gain over the baseline
   - the mean **+$46.44**, 95% CI **$41.69 to $51.20**, sits entirely right of 0
   - → **H3 supported** ✓
4. **Scale of the win:** beat the baseline in **91%** of games, erasing **~95%** of its losses.
5. **But not profitable:**
   - **−$2.22 ± 0.97** a game with conservative fills
   - **+$0.01** with optimistic fills (break-even)
6. **Tuning carried over:** **+$9.83** a game over first guesses (training: +$9.42).
7. **Feed speed:**
   - **−$0.02** (instant), **−$1.77** (3 s), **−$2.22** (12.9 s)
   - *speed matters more than prediction*
8. **Where:**
   - the gain grows through the game
   - **Q4 alone is +$25.88 of the $46.44**
9. **Close vs. lopsided:**
   - close games (**230**): tuned **−$0.16** vs. baseline **−$93**
   - lopsided games (**350**): tuned **−$3.57**
   - *the remaining losses come from lopsided games*

### Ch 10 · Why lopsided games still lose (~1:00) [ALL + A], labeled "exploratory"
1. **The split:**
   - a stacked bar: **profit = spread earned + inventory result − fees** (inventory result =
     where the price went after we traded)
   - a tag on screen: *exploratory, nothing re-tuned*
2. **Lopsided vs. close:**
   - spread earned **1.9¢ vs. 3.4¢** per contract
   - inventory **−5.0¢ vs. −3.0¢**
3. **[A] Two made-up price paths:**
   - a close game that zig-zags back, and a blowout that keeps sliding
   - a buy *after a 2-minute drop* (against the trend) recovers in the close game and keeps
     losing in the blowout
4. **[ALL] Fills against the trend:** **−$2.32** a game in lopsided games vs. **+$1.15** a game in
   close ones.
5. **Next idea:** *a future version could tell the two apart from the score and the clock.
   Untested.*

### Ch 11 · Where we are and what's next (~0:50)
1. **A checklist ticking through:**
   - model ✓
   - compared with Kalshi ✓
   - speed measured ✓
   - rule built ✓
   - backtest ✓
   - tuned & locked ✓
   - held-out test ✓
2. **Result card:**
   - **H3 supported: +$46 a game vs. the baseline**
   - **not yet profitable: −$2.22 a game**
3. **Keep in mind:**
   - fills are uncertain (the truth is between the two rules)
   - there's no real order book in the replay
   - there's one held-out period
   - the 12.9 s delay was measured on one night
   - the 15-fill floor is a choice
4. **Next:**
   - **final report due Dec 15**
   - future work:
     - quote differently in lopsided games
     - a faster feed
     - Kalshi's live order-book feed
     - the proposal items we didn't get to (Pinnacle, Polymarket, injury news)
5. **Closing line:** *smart quoting turned a $49-a-game loss into about $2.*

## 7. Look and feel (the style guide)

**Frame layout**: the same in every chapter:
```
┌──────────────────────────────────────────────────────────────────┐
│ 6 · The quoting rule                      Goal Model Test Res Next │ ← header: chapter + progress (small, gray)
│                                                                    │
│                                                                    │
│                  MAIN STAGE: one idea at a time                    │
│                                                                    │
│                                                                    │
│ ────────────────────────────────────────────────────────────────── │ ← hairline
│        Caption: one line, two at most, large and easy to read      │ ← caption band (fixed position)
└──────────────────────────────────────────────────────────────────┘
```
- **Chapter openers:** each chapter opens with a big number + title card (~2.5 s), which then
  shrinks into the header.
- **Safe margins:** keep everything ≥ 0.5 Manim units from the frame edge.
- **Header:** chapter number + title on the left. The road-map stops on the right, with the
  current stop highlighted.

**Colors** (on the dark surface `#191919`; the categorical hues are validated with the dataviz
validator in dark mode, and all checks pass):

| Entity | Color | Notes |
|---|---|---|
| Background | `#191919` | |
| Kalshi / market price | `#efefef` (primary ink) | the reference line |
| Our model | `#d28e05` (yellow) | dashed when it's the 12.9 s-late version |
| Our quotes and fills; the tuned rule | `#338ced` (blue) | fills are ▲ buy / ▼ sell markers with a 2 px background-colored ring |
| First-guess ("original") rule | `#e76624` (orange) | **never on the same chart as the yellow model line** (that pair fails the color checks) |
| Baseline | `#9c9c9c` (gray) | |
| Exploratory "against the trend" highlight | `#9887ef` (violet) | everything else in that chart gray |
| Money up / down | `#0aac23` / `#dc3c3d` | always with a +/− sign and a label, never color alone |
| Secondary text, ticks | `#9c9c9c` | |
| Gridlines / axes | `#303030` / `#474747` | |

**Color rules:**
- A color always means the same thing in every chapter.
- Captions and labels use the ink colors (white / gray), never series colors.
- Equations may color their *symbols* to match the picture element each one controls.

**Type:**
- Text font: Segoe UI (Semibold for titles).
- Math: matplotlib mathtext with the `cm` fontset.
- Sizes (Manim `font_size`, 1080p):

  | Use | Size |
  |---|---|
  | Chapter title card | ~64 |
  | Captions | ~32 |
  | On-chart labels | ~24 |
  | Header | ~22 |
  | Small notes (n, source) | ~20 |

- Nothing is smaller than 20.

**Captions and pacing** (silent video, so these matter most):
- **Length:** one caption per beat. One line preferred, two at most (~24 words). Split longer
  ones into two beats.
- **Hold time:** a caption stays up at least **max(2.5 s, 0.35 s × words)** *after* the
  animation it describes finishes.
- **Chapter end:** a 1 s pause, so viewers can pause between chapters.
- **Enforced in code:** a shared `beat()` helper enforces the hold rule, so no chapter can
  rush.

**Motion:**
- **New things:** they draw in (`Create`, `Write`) or fade in.
- **Things that change:** they *transform* rather than vanish, and numbers count up or down.
- **Speed:** mostly one thing moving at a time, 0.8–2 s per animation, smooth easing.
- **Between ideas:** clear the stage (keep the header and caption band). Or dim what's no
  longer the focus (~30% opacity) when the context still helps.
- **Avoid:** no spinning, bouncing, flashing, or gimmicks.

**Charts** (following the dataviz rules):
- **Marks and axes:**
  - thin lines (~3 px)
  - quiet axes with few ticks
  - units in every axis title (¢, $ per game, s)
  - bars start at zero
- **Labels and legends:**
  - charts with 2+ series get a compact legend row *and* labels at the line ends or bars
  - one-series charts need no legend
- **Uncertainty:** 95% intervals drawn as whiskers or bands, with the number of games in a
  small note.
- **Downsampling real data:** e.g. Game 6 has 10,907 trades, so draw a per-second line, and
  show individual trades only in short zoomed windows.

## 8. Data sources (all read-only)

| What | Where |
|---|---|
| Game 6 plays and trades | `lead_lag.load_game("0042400406", "KXNBAGAME-25JUN19OKCIND-IND", allowed=False, folder=backtest_batch.TRAIN_DIR)` (598 plays, 10,907 trades; date 2025-06-19, OKC at IND, IND won) |
| Game 6 per-second state | `backtest.game_seconds(plays, trades, delay, params)` → period, margin, secs_left, time, p_market, since_jump, p_model |
| Game 6 fills and quotes | `backtest.simulate(frame, trades, params, "strict")`; `backtest.quote_path(frame, fills, params)` → bid, ask, position; `backtest.run_game(...)` for totals |
| The three rules | tuned: `tune.load_locked()`; first guesses: `quoting.Params()`; baseline: `backtest.BASELINE` |
| Model math | `stern.stern_p(margin, secs_left, p_pre, sigma)`; `stern.basket_sensitivity(p, secs_left, sigma)` (p and output as probabilities 0–1) |
| Quoting math | `quoting.center / half_spread / skewed_center / quote` with `quoting.MarketState`; `quoting.kalshi_fee` |
| Model vs. Kalshi | `data/processed/kalshi_vs_model.parquet`; numbers in `ProjectSummary.md` §5.2 |
| Lead-lag S-curve | `data/processed/lead_lag_events.parquet` (check columns); numbers in §5.3 |
| Feed delay | numbers in §5.4 (`notebooks/live_lag.pdf`) |
| σ fit and calibration | `sigma_results.md` (tables) |
| Training comparison | `data/processed/backtest_train.parquet`; §8.1 |
| Tuning | `data/processed/tune_train.parquet` (568 settings), `tuned_params.json` |
| Held-out | `data/processed/heldout_results.parquet`; helpers in `src/heldout.py` (`summarize`, `by_segment`, `by_game_type`) and `src/results_plots.py` (`load`, `headline_table`) |
| Exploratory trend | `data/processed/fill_anatomy.parquet`; `fill_anatomy.per_game` |

## 9. Verified numbers (for cross-checking what's on screen)

**Model:**
- σ = 19.64.
- Validation log loss: live 0.4603 vs. Elo alone 0.6145.
- Calibration: 35 of 40 buckets within 3 points.
- Stern examples (σ = 19.64, even pregame odds):

  | Situation | Win probability |
  |---|---|
  | Up 5, 24 min left | 0.641 |
  | Up 5, 12 min left | 0.695 |
  | Up 5, 2 min left | 0.894 |
  | Up 10 at halftime, σ = 12 / 16 / 19.64 / 22 | 0.881 / 0.812 / 0.764 / 0.740 |

**Model vs. Kalshi (799 games):**
- Log loss difference: +0.0003 ± 0.0037.
- Model says 25% → home wins ~31%.
- The market acts as if σ ≈ 22.
- Kalshi's pregame price beats Elo by 0.027 ± 0.017.

**Lead-lag (150 games, 8,105 scoring plays):**
- 20% of the move is done at the timestamp, half by +3.1 s (Q4: +2.2 s).
- Trading peaks at +1 s, at 2.1× the normal rate.

**Feed delay (8 games, 290 made field goals, 11/15):**
- Median 12.9 s (10th–90th percentile 8.0–17.8 s).
- Where the time goes: scorer ~4.8 s, republished by ~8.7 s, cache ~4 s.
- About 95% of the move is done by the time the feed delivers.

**Rule settings:**

| Setting | First guesses | Tuned |
|---|---|---|
| w | 0.2 | 0.4 |
| A | 0.5¢ | 0.5¢ |
| B | 0.3 | 0.6 |
| J | 3¢ | 2¢ |
| T | 15 s | 15 s |

- Unchanged by tuning: Q_max 100, 10 contracts per quote, edges 3¢/97¢, σ = 22.
- Basket sensitivity (σ = 22): ≈ 4¢ tied at tip-off, ≈ 17¢ tied with 2 min left.

**Worked example** (Q4, 5:00 left, 61/63, model 66, long 30):

| Settings | Center | h | Skew | Quote |
|---|---|---|---|---|
| First guesses | 62.8 | 3.68 | −1.10 | 58 / 66 |
| Tuned | 63.6 | 6.86 | −2.06 | 54 / 69 |

**Training, before tuning** (12.9 s, conservative fills):
- First guesses: −$10.01 ± 1.02 per game, +$45.31 ± 3.40 vs. baseline.
- Baseline: −$55.33 ± 3.69.
- Build-up of the +$45.31 vs. the baseline (`backtest_train.parquet`):

  | Version | vs. baseline |
  |---|---|
  | Sensitivity width alone (market center, guard off) | +$39.40 ± 2.92 |
  | + guard | +$43.56 |
  | + model nudge | +$45.31 |

  So the steps are +$39.40, +$4.16 and +$1.75.
- The model's added value at 0 / 3 / 12.9 s delay: +$8.70 / +$5.08 / +$1.75.

**Tuning:**
- 568 settings, floor of 15 fills per game. Without the floor, the best settings average ~5
  fills.
- Locked: w = 0.4, B = 0.6, J = 2¢, T = 15 s.
- Training result: −$0.60 ± 0.84, 15.0 fills per game.
- Rank agreement between the training halves: 0.99, and the pick is #1 in both.
- Committed in `eb29e98` before the held-out run.

**Held-out (580 games, 12.9 s, conservative fills):**

| | Profit / game | Fills |
|---|---|---|
| Tuned | −$2.22 ± 0.97 | 17.4 |
| First guesses | −$12.05 ± 1.16 | 73.9 |
| Baseline | −$48.66 ± 4.51 | 265.7 |

- Tuned − baseline: +$46.44 (95% CI 41.69–51.20). Wins in 91% of games; ~95% of the
  baseline's losses removed.
- Tuned − first guesses: +$9.83 ± 1.07 (training: +$9.42).
- Optimistic fills: tuned +$0.01 ± 1.01; vs. baseline +$34.93 ± 4.16.
- Feed delay 0 / 3 / 12.9 s: tuned −$0.02 / −$1.77 / −$2.22.
- Q4 share of the gain: +$25.88.
- Close games (230): tuned −$0.16, baseline ~−$93.
- Lopsided games (350): tuned −$3.57.
- Overtime: 22 games, −$3.21 per OT game, with an interval that includes 0.

**Exploratory (held-out):**

| Per contract, unless noted | Lopsided | Close |
|---|---|---|
| Spread earned | 1.9¢ | 3.4¢ |
| Inventory result | −5.0¢ | −3.0¢ |
| Against-trend fills, $ per game | −$2.32 | +$1.15 |

**Game 6** (a training game; 12.9 s, conservative fills):

| Rule | Profit | Fills |
|---|---|---|
| Tuned | +$14.44 | 6 |
| First guesses | +$9.54 | 39 |
| Baseline | −$10.01 | 202 |

Tuned rule by quarter in Game 6:

| Quarter | Kalshi price | Seconds quoted | Median half-width |
|---|---|---|---|
| Q1 | 28–55¢ | 91% | 3.0¢ |
| Q2 | 39–88¢ | 86% | 3.5¢ |
| Q3 | 85.5–99¢ | 71% | 2.5¢ |
| Q4 | 98–99¢ | 0% | — |

- Fills: Q1 sell@44 and buy@44; Q2 buys@41, @43, @64; Q3 sell@95.
- It ends long 20, Indiana wins, and the final margin is +17.

Anything else shown on screen must be computed from the sources in section 8, never typed from
memory.

## 10. Output and files

```
video/
  style.py        colors, fonts, sizes, layout (header, progress, caption band), beat() pacing helper
  mathtex.py      equations via matplotlib mathtext → SVG → SVGMobject
  data.py         loads and caches everything the scenes need (Game 6, totals)
  ch00_title.py … ch11_next.py   one Scene per chapter
  render.py       renders chapters, joins them into one MP4, writes script.md
  script.md       every caption, by chapter (generated, not hand-copied)
  README.md       how to re-render
  out/            chapter MP4s + ProjectExplainer.mp4   (not committed by default)
  media/, cache/  Manim working files, data caches     (git-ignored)
```
- **Manim install:** Manim goes in a uv dependency group `video`:
  - `pyproject.toml` `[dependency-groups]`, run with `uv run --group video ...`
  - Teammates' plain `uv sync` stays unchanged.

## 11. Checks before handing it to Bryan

- **Look:** render a still at every caption change and look at it. Check:
  - no overlaps
  - nothing outside the safe margins
  - captions at most 2 lines
  - consistent colors
  - charts readable at 1080p on a laptop
- **Numbers:** a small check script asserts every on-screen number against the saved results
  or the list in section 9 (within rounding).
- **Claims:** go through the anti-goals list in section 2 (the same as `ProjectSummary.md`
  §13).
- **Pacing:** the `beat()` helper enforces hold times. Total length 14–17 min, and no chapter
  over ~2.5 min.
- **First check-in:** chapters 0–1 go to Bryan as soon as they render, for look and pacing.

## 12. Left to the builder

- **Choreography:** the exact animations in each beat, how they enter, and their timing
  (within section 7).
- **Wording:** captions, as long as the meaning and numbers stay.
- **Made-up example numbers:** the specific values in [A] beats. They must be computed with the
  project's code when they stand for a model or rule output.
- **Code:** organization inside `video/`.
- **Equations:** how equation glyphs are indexed for coloring.
- **Real data on screen:** how it's downsampled for drawing.
- **Joining chapters:** how they're combined into one MP4.
