# Caption script

Every caption in the explainer video, in order, with its time (mm:ss) in the joined video.
Generated from the caption logs by `uv run --group video python video/render.py --script`.

## 0 · Title and road map

- 00:06  The question behind the whole project.
- 00:10  Five stops; each tick is one chapter.
- 00:16  Up top, bold marks where we are.
- 00:20  Where we are now: our model only ties Kalshi's price.
- 00:26  But our rule cut a simple market maker's losses by about 95%. The final test is done.

## 1 · Kalshi and market making

- 00:40  A Kalshi contract pays $1.00 if IND wins, $0.00 if OKC wins.
- 00:46  It trades at 62¢: the market gives IND a 62% chance to win.
- 00:54  The order book lists other traders' orders: bids on the left, below the price; asks on the right, above it.
- 01:04  Best bid 61¢, best ask 63¢. Market price: the midpoint, 62¢.
- 01:09  A market maker posts both sides: we bid 60¢ and ask 64¢, 10 contracts each.
- 01:16  A buyer takes our ask, and a seller hits our bid.
- 01:24  Bought at 60¢, sold at 64¢: we keep the 4¢ gap on 10 contracts, whoever wins.
- 01:32  Kalshi takes a small fee on every fill, so we keep +$0.30.
- 01:38  We post again. Then IND scores: the fair price jumps to 70¢ before we update, and other traders pull their orders.
- 01:50  Fast traders buy our old 64¢ ask. We're now short 10 contracts worth 70¢: −6¢ each.
- 02:01  Markout: compare each fill with the price 60 s later. Against us means we were picked off.
- 02:11  A market maker's profit is the spread it earns, minus pick-off losses and fees.

## 2 · The original plan and the test

- 02:24  The original plan: quote around our own live win probability, updated after every play.
- 02:36  The bet: if our model knows the fair price first, fast traders can't pick us off.
- 02:43  The baseline to beat: plain mid-quoting, 1¢ either side of Kalshi's price. No game information, no protection.
- 02:51  The test (H3): our profit minus the baseline's, in dollars per game, with a 95% interval.
- 02:59  To pass, the whole bar must sit right of zero, on games never used to build the rule.

## 3 · How the model works

- 03:14  The model needs only the margin and the time left.
- 03:20  Treat the rest of the game as a random walk (Stern, 1994).
- 03:26  Pile up each future's final margin at the buzzer.
- 03:32  With endless futures, the pile becomes a smooth bell curve.
- 03:37  Win probability: the share of futures where home ends ahead.
- 03:43  Same +5 lead with 2 minutes left: narrower fan, bigger share.
- 03:50  Now home +10 at halftime. σ: how far the margin can swing.
- 03:57  A bigger σ makes a lead worth less.
- 04:02  Now build the formula from the picture, piece by piece.
- 04:09  m: the margin now, where the paths start.
- 04:13  τ: the fraction of the game left (here, half).
- 04:18  σ: the swing, how wide the paths fan out.
- 04:24  μ: drift toward the pregame favorite (0 here: even odds).
- 04:31  Φ: the bell's area above 0, the win probability.
- 04:37  We fit σ on the 2015–23 seasons, where we know who won.
- 04:43  On unseen 2024–25 games: lower log loss than pregame Elo.
- 04:50  On 2024–25 games, when it says 75%, home wins about 75%.
- 04:57  The 5 misses: 3 sit near 25%, where home wins about 30%.
- 05:02  Real data: our model, live through Game 6. Indiana won.

## 4 · Surprise 1: the model ties Kalshi

- 05:18  Back to Game 6: our model's chance that Indiana wins.
- 05:25  Kalshi's price (white) draws on top. They track closely: 2.9¢ apart on average.
- 05:33  Zoom in on the second quarter, as Indiana's lead grows.
- 05:39  Our model is more extreme: 72¢ to Kalshi's 63¢. It trusts leads more than the market does.
- 05:47  Now all 799 games. Our model starts at Kalshi's tip-off price; we compare log loss.
- 05:54  The interval covers 0: a tie. Our model is no better than Kalshi at predicting winners.
- 06:02  On the 799 newer games, our model is a bit too extreme: when it says 25%, the home team wins 31%.
- 06:12  Kalshi's rings sit closer to the diagonal, as if σ ≈ 22, not 19.64.
- 06:18  Before tip-off, Kalshi's price clearly beats our Elo ratings, so our model starts from Kalshi's.
- 06:26  No prediction edge: any profit has to come from the spread.

## 5 · Surprise 2: we're 13 s late

- 06:38  When a team scores, how fast does Kalshi's price react?
- 06:43  On average (8,105 scoring plays), Kalshi's move fills in like this.
- 06:50  Trading peaks at +1 s, and half the move is done by +3.1 s.
- 06:56  Our free feed reports the basket a median 12.9 s late (measured live over 8 games).
- 07:05  The scorer logs the play, the file is republished, then a cache adds about 4 s.
- 07:13  When our feed delivers, about 90% of Kalshi's move is already over (95% the night we measured).
- 07:21  A real Game 6 basket: Kalshi's trades move up, starting even before the play's timestamp.
- 07:29  Our model, fed 12.9 s late, jumps only after Kalshi has moved.
- 07:36  In the red gap, quotes centered on our model would sit at the old price: easy pick-offs.
- 07:44  We can't out-predict Kalshi or out-run it. The edge has to come from how we quote.

## 6 · The quoting rule

- 07:58  Each second, five steps set our bid and ask (settings tuned in chapter 8).
- 08:06  Example: Kalshi 62¢, our model 66¢, now with σ = 22: the swing Kalshi's prices imply (chapter 4).
- 08:14  So the plan changed. Center: now mostly Kalshi's price, nudged 40% of the way toward our model.
- 08:22  For 12.9 s after Kalshi jumps, our late model is stale: w drops to 0.
- 08:30  Width: a basket moves a tied price about 4¢ at tip-off, about 17¢ with 2 minutes left.
- 08:39  Bigger move per basket, wider band: h is 60% of that move plus 0.5¢, so it widens late.
- 08:49  Here a basket would move the price 10.6¢, so h = 6.9¢ on each side.
- 08:57  Skew: holding 30, both quotes slide down 2.1¢ (30% of h): likelier to sell, back toward flat.
- 09:05  Jump guard: if Kalshi moves 2¢ or more in 2 s, our quotes vanish for 15 s.
- 09:14  Round the bid down and ask up, never cross the book, stay within 3–97¢, 10 contracts each.
- 09:25  So we bid 54¢ and ask 69¢. First-guess settings (dashed) give a narrower 58¢ / 66¢.
- 09:33  Now the whole of Game 6, a blowout: first, Kalshi's price that Indiana wins.
- 09:40  Our band hugs Kalshi's price; the zoom shows a gap where the guard fired. ▲ bought, ▼ sold.
- 09:50  Widest in Q2 (±3.5¢), the band thinned in Q3 (±2.5¢): near 100¢ a basket barely moves the price.
- 09:58  In Q4 Indiana sat at 98–99¢, above our 97¢ cutoff: no quotes at all.
- 10:05  Baseline: the same code, extras off: a fixed ±1¢ band, no model, no guard.

## 7 · The backtest

- 10:18  Replaying past games second by second tests a rule without risking money.
- 10:25  Like live, the bot sees only Kalshi's last 5 s of trades and the score 12.9 s late.
- 10:34  A quote decided at second t goes live 1 s later, at t + 1.
- 10:42  Conservative fills: only a trade that goes through our price fills us, at our price.
- 10:51  Optimistic fills: trades exactly at our price count too. The truth is in between.
- 10:58  Each fill pays a fee. The sum is the profit.
- 11:06  Game 6, replayed with the tuned rule: feed 12.9 s late, conservative fills.
- 11:24  In this one game, the first guesses made +$9.54 on 39 fills; the baseline −$10.01 on 202.
- 11:32  The tuned rule ended the game holding 20 Indiana contracts, bought at 41–64¢.
- 11:41  Indiana won, so each paid $1.00. Most of the profit was that lucky position, not the spread.
- 11:49  One game is noise. So for each game, we take the rule's profit minus the baseline's.
- 11:57  Then we average over hundreds of games, with a 95% interval.

## 8 · Training, held-out and tuning

- 12:14  We split the games by date: 792 training games, then 580 held-out games.
- 12:21  The held-out games go into a vault, sealed until the very end.
- 12:29  On training games, first guesses lose $10.01 a game, the baseline $55.33. Better, but still losing.
- 12:39  Where the +$45.31 came from: mostly sizing the spread to basket risk.
- 12:47  The model's nudge is worth less the later our feed is.
- 12:54  Tuning: 568 settings, each replayed on all 792 training games.
- 13:01  Each setting becomes a dot: fills per game across, profit per game up.
- 13:10  The trap: ranked by profit alone, the winners barely trade. Their results rest on about 5 fills a game.
- 13:20  So we required at least 15 fills a game, and took the best setting past that line.
- 13:28  The pick's training result: −$0.60 ± $0.84 a game. The real test comes later.
- 13:34  Overfitting check: both halves of training rank the settings alike (0.99). The pick is #1 in both.
- 13:44  Locked: these settings were saved and committed before any held-out game was read.

## 9 · The held-out test

- 13:59  Now the vault opens, just once: 580 games tuning never saw.
- 14:07  All three rules lose money, but the tuned rule loses far less.
- 14:15  Each dot is one game: tuned profit minus the baseline's.
- 14:22  Their average: +$46.44 a game.
- 14:25  Zoomed in, the whole 95% bar sits right of 0.
- 14:31  So H3 is supported: the tuned rule beats the baseline.
- 14:36  The tuned rule beat the baseline in 91% of the games.
- 14:42  That erases about 95% of the baseline's loss per game.
- 14:48  But beating the baseline is not the same as making money: the tuned rule still loses $2.22 a game.
- 14:56  With optimistic fills, the tuned rule just breaks even (+$0.01). The truth is between these two: not yet profitable.
- 15:05  Tuning carried over: +$9.83 a game over the first guesses, close to training's +$9.42.
- 15:14  Same settings, faster feed: with an instant feed it breaks even. A late feed costs money.
- 15:23  Gains grow each quarter: Q4 alone is +$25.88 of the +$46.44.
- 15:32  In close games, the baseline loses $93.45 a game. Meanwhile, the tuned rule is about break-even.
- 15:40  In lopsided games the tuned rule still loses $3.57 a game: that's where its losses come from.

## 10 · Why lopsided games lose

- 15:54  Nothing re-tuned: split each contract's profit into the spread we earn and where the price went after.
- 16:04  Lopsided games earn a thinner spread and lose more on the position we hold, per contract.
- 16:12  Made-up example: both prices just fell for 2 minutes, and we buy anyway, against the trend.
- 16:22  So our buy recovers in the close game, and keeps losing in the lopsided one.
- 16:30  Back to the held-out games: per game, about break-even in close games, a loss in lopsided ones.
- 16:38  Fills against the 2-minute trend: +$1.15 a game in close games, −$2.32 in lopsided ones.
- 16:45  Next idea: a future version could tell the two apart from the score and the clock. Untested.

## 11 · Where we are and what's next

- 16:59  Where we are: all seven steps are done.
- 17:06  H3 is supported: about $46 a game better than the baseline.
- 17:12  But the tuned rule isn't profitable yet: it loses $2.22 a game.
- 17:18  Keep in mind: these numbers come with limits.
- 17:30  Next: the final report is due Dec 15.
- 17:35  Future work: what we'd add or try in a next version.
- 17:45  Smart quoting turned a $49-a-game loss into about a $2 loss.
