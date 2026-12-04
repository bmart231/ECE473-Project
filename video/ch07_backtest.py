"""Chapter 7 · The backtest: how we test a quoting rule without risking money.

Beats (spec section 6, Ch 7), in order:
  1-3  [A] the replay: a clock steps through a past game second by second; the bot sees only
       Kalshi's last 5 s of trades and the score from our feed, 12.9 s late; a quote decided at
       second t goes live at t + 1
  4-5  [A] the fill rules: a trade through our price fills us (conservative); trades exactly at
       our price count too (optimistic)
  6    accounting: a fee per fill, held contracts pay 100 or 0 cents at the end, the sum is the
       profit, and each fill's 60 s markout is logged
  7    [G6] Game 6 replayed (tuned rule, feed 12.9 s late, conservative fills), then the three
       rules on the same game
  8    [G6] where the tuned rule's Game 6 profit came from: it ended holding 20 Indiana contracts
       and Indiana won (the project's own spread / inventory split, fill_anatomy.anatomy)
  9    [A] the paired comparison: each game's profit minus the baseline's, averaged, with a
       95% interval

The made-up example runs through the project's own code: its trades go through
backtest.market_price (the bot's 5 s median), backtest.simulate with the tuned settings (both
fill rules) and backtest.quote_path; fees are quoting.kalshi_fee. The paired comparison shows
Game 6's real pair; its other games are made up, labeled "made-up game", and drawn without
numbers (chapter 9 has the real ones).

Manim notes: trackers inside a Succession are moved with Drive (a tracker.animate there would
put the tracker on stage, where beat()'s safe-area check reads its value as an x), and no
ReplacementTransform runs inside a Succession (the Succession's group would keep the old
mobject on stage). Each always_redraw is frozen (clear_updaters) before anything fades it.

Render:  uv run --group video python video/render.py --chapters 7 --quality draft --stills
Run the unit tests:  uv run --group video python video/ch07_backtest.py
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import style  # noqa: E402  (first: it sets Manim's media folder)
from style import (AXIS, BASELINE, BG, INK, INK2, LABEL_SIZE, LOSS, MARKET, NOTE_SIZE,  # noqa: E402
                   ORIGINAL, QUOTES, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, TUNED, caption,
                   cents, label, money)
import charts  # noqa: E402
import data  # noqa: E402  (puts src/ on sys.path)
import mathtex  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from manim import (DOWN, LEFT, RIGHT, UP, Animation, AnimationGroup, Create, DashedLine,  # noqa: E402
                   Dot, FadeIn, FadeOut, GrowFromEdge, Line, Mobject, Polygon, Rectangle,
                   RoundedRectangle, Square, Succession, Text, Transform, ValueTracker, VGroup,
                   VMobject, Write, always_redraw, linear, smooth, squish_rate_func)

import backtest as bt  # noqa: E402  (src/, read-only)
import fill_anatomy as fa  # noqa: E402
import quoting  # noqa: E402
import tune  # noqa: E402

TUNED_PARAMS = tune.load_locked()  # the locked settings (tuned_params.json)
FEED = f"{data.FEED_DELAY:g} s"
ONE, ZERO = money(1.0, sign=False), money(0.0, sign=False)  # what a contract pays at the end
MARK = 0.2          # a fill marker's width
DIM = 0.3           # what is no longer the focus
LIGHT = 0.45        # the split bar's position part


# ---------------------------------------------------------------- [A] the made-up replay

SEED = 456          # the made-up trades; test_example checks the quote then holds still
WINDOW = 30         # seconds of the example on screen
NOW = 14            # where the replay pauses: "what the bot knows"
TIPOFF = 2880       # seconds left in the game at the example's second 0 (Q1, 12:00)
START = pd.Timestamp("2025-01-01 19:00:00")  # any start time: trades need timestamps
# (second, price in cents, did the taker buy?): a seller through our bid, a buyer through our
# ask, a buyer exactly at our ask, a seller exactly at our bid; 3.5 s apart so the 5 s median
# never moves. The bid side's two trades sit at opposite ends of the window, so each has room
# for its tag ("through our bid", "exactly at our bid"). EVENT_SIZE contracts each, more than
# our quote's 10.
EVENTS = ((17.5, 45, False), (21.0, 55, True), (24.5, 53, True), (28.0, 47, False))
EVENT_SIZE = 25.0


def example() -> SimpleNamespace:
    """The made-up replay, run through the project's backtest with the tuned settings.

    t, price: the trades (seconds, cents); known: the bot's price at the start of each second
    (backtest.market_price: the median of the last 5 s of trades); bid, ask: the quote live from
    second NOW + LATENCY (backtest.quote_path); fills: backtest.simulate's fills per fill rule
    ("strict", "touch"), each with `at`, the time of the trade that filled it. The example has
    no score changes, so the model is left out (p_model NaN: the rule centers on Kalshi)."""
    rng = np.random.default_rng(SEED)
    t, price, taker_buys = [], [], []
    for s in range(WINDOW):
        for _ in range(int(rng.choice([1, 1, 2]))):
            t.append(s + rng.uniform(0.1, 0.9))
            price.append(50.0 + rng.choice([-1, 0, 0, 0, 1]))
            taker_buys.append(bool(rng.integers(2)))
    for sec, cents_, bought in EVENTS:
        t.append(sec)
        price.append(float(cents_))
        taker_buys.append(bought)
    order = np.argsort(t)
    t, price = np.asarray(t)[order], np.asarray(price)[order]
    taker_buys = np.asarray(taker_buys)[order]
    trades = pd.DataFrame({"time": START + pd.to_timedelta(t, unit="s"), "price": price / 100,
                           "contracts": EVENT_SIZE, "taker_home": taker_buys})
    known = bt.market_price(trades, START, WINDOW)
    frame = pd.DataFrame({"time": START + pd.to_timedelta(np.arange(WINDOW), unit="s"),
                          "p_market": known, "p_model": np.nan,
                          "secs_left": TIPOFF - np.arange(WINDOW, dtype=float),
                          "since_jump": quoting.seconds_since_jump(known, TUNED_PARAMS)})
    fills = {}
    for rule in bt.RULES:
        f = bt.simulate(frame, trades, TUNED_PARAMS, rule)
        at = []
        for s, side, p in zip(f["second"], f["side"], f["price"]):
            hit = (t >= s) & (t < s + 1) & ((price <= p) if side > 0 else (price >= p))
            at.append(float(t[hit][0]))
        fills[rule] = f.assign(at=at)
    path = bt.quote_path(frame, fills["strict"], TUNED_PARAMS)
    live = path.iloc[NOW + bt.LATENCY:]
    return SimpleNamespace(t=t, price=price, known=known, fills=fills,
                           bid=float(live["bid"].iloc[0]), ask=float(live["ask"].iloc[0]),
                           steady=bool(live["bid"].nunique() == 1 and live["ask"].nunique() == 1))


def receipt_numbers(ex: SimpleNamespace) -> dict:
    """The conservative fills' money (dollars): cash per fill, fees, contracts held at the end,
    and the profit (backtest.score; nothing is held, so the settlement adds nothing)."""
    f = ex.fills["strict"]
    cash = [-side * p * n / 100 for side, p, n in zip(f["side"], f["price"], f["contracts"])]
    score = bt.score(f.drop(columns="at"), np.nan_to_num(ex.known, nan=50.0), 1)
    return {"cash": cash, "fees": float(f["fee"].sum()) / 100,
            "held": float((f["side"] * f["contracts"]).sum()), "profit": score["pnl_dollars"]}


# ---------------------------------------------------------------- small helpers

class Drive(Animation):
    """Moves a ValueTracker to `value` without putting the tracker on stage (see the module
    notes). Its own mobject is an empty stand-in, there only while the animation runs."""

    def __init__(self, tracker: ValueTracker, value: float, **kwargs):
        self.tracker, self.value, self.start = tracker, float(value), 0.0
        super().__init__(Mobject(), introducer=True, remover=True, **kwargs)

    def begin(self) -> None:
        self.start = self.tracker.get_value()
        super().begin()

    def interpolate_mobject(self, alpha: float) -> None:
        self.tracker.set_value(self.start + (self.value - self.start) * self.rate_func(alpha))


def _text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    return charts._text(s, size, color)  # a label that knows its baseline (rows line up)


def _put(t: Text, x: float, base: float, align: int = 0) -> Text:
    return charts._put(t, x, base, align)


def _row_text(s: str, x: float, y: float, align: int = 0, size: float = LABEL_SIZE,
              color: str = INK) -> Text:
    """Text cap-centered on height y (labels in a row line up whatever their descenders)."""
    t = _text(s, size, color)
    return _put(t, x, y - t.cap / 2, align)


def _axes(x_range, y_range, plot, **kwargs):
    """charts.axes with its plot area's bottom-left corner at (left, bottom)."""
    left, bottom, width, height = plot
    ax = charts.axes(x_range, y_range, width, height, **kwargs)
    corner = ax.c2p(x_range[0], y_range[0])
    return ax.shift(np.array([left - corner[0], bottom - corner[1], 0.0]))


def marker(side: float, point, hollow: bool = False, size: float = MARK) -> Polygon:
    """A fill: ▲ (we bought) or ▼ (we sold), its tip on `point` and its body away from the
    price. Solid blue with a background ring, or an outline (an optimistic-only fill: the trade
    at its tip stays visible)."""
    h = 0.87 * size
    d = -1 if side > 0 else 1
    tri = Polygon([0, 0, 0], [-size / 2, d * h, 0], [size / 2, d * h, 0])
    if hollow:
        tri.set_fill(BG, 0).set_stroke(QUOTES, 3)
    else:
        tri.set_fill(QUOTES, 1).set_stroke(BG, 3)
    return tri.shift(np.asarray(point, dtype=float))


def bracket(x0: float, x1: float, y: float, tick: float = 0.12, color: str = INK2) -> VGroup:
    """A thin horizontal span from x0 to x1 with end ticks pointing up."""
    return VGroup(Line([x0, y, 0], [x1, y, 0]), Line([x0, y, 0], [x0, y + tick, 0]),
                  Line([x1, y, 0], [x1, y + tick, 0])).set_stroke(color, 2)


def window(at: float, width: float = 0.05):
    """A rate function that runs only from fraction `at` of the animation, for `width`."""
    a = min(max(at, 0.0), 1.0 - width)
    return squish_rate_func(smooth, a, a + width)


def reveal(mobs, times, t0: float, t1: float) -> list:
    """FadeIns timed so each mobject appears as a linear sweep from t0 to t1 passes its time."""
    return [FadeIn(m, scale=0.5, rate_func=window((tm - t0) / (t1 - t0)))
            for m, tm in zip(mobs, times)]


def pop(m: Mobject, at: float) -> FadeIn:
    """A fill marker popping in (from 2.5x its size) at fraction `at` of the animation."""
    return FadeIn(m, scale=2.5, rate_func=window(at))


class TextCache:
    """Copies of labels by (text, size, color): counters redraw every frame."""

    def __init__(self):
        self._made: dict = {}

    def __call__(self, s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
        key = (s, size, color)
        if key not in self._made:
            self._made[key] = label(s, size, color)
        return self._made[key].copy()


def signed(n: float) -> str:
    """A whole number with its sign: '+20', '−10', '0'."""
    n = int(round(n))
    return f"+{n}" if n > 0 else (f"−{-n}" if n < 0 else "0")


# ---------------------------------------------------------------- [A] the example chart

A_PLOT = (-5.6, -1.0, 8.2, 3.2)   # left, bottom, width, height
A_Y = (40, 58)                    # cents shown: room under our bid for the trades' tags
A_TICKS = (45, 50, 55)            # y ticks, each with a grid line the tags keep off
CLOCK_X, CLOCK_Y = 4.65, 2.08     # the game clock, right of the plot
TALLY_X = 3.15                    # the fill tally's left edge


def clock(t: float) -> str:
    """The game clock t seconds into the example: Q1 from 12:00."""
    left = (TIPOFF - 3 * 720) - int(t)
    return f"Q1 {left // 60}:{left % 60:02d}"


def a_chart(ex: SimpleNamespace) -> SimpleNamespace:
    """Every part of the made-up replay chart (beats 1-5), placed but not on screen yet."""
    left, bottom, width, height = A_PLOT
    ax = _axes((0, WINDOW, 5), (A_Y[0], A_Y[1], 1), A_PLOT, x_label="", y_label="price (¢)",
               x_ticks=[], y_ticks=list(A_TICKS), fmt=cents)
    p = ax.c2p

    def at(s: float) -> float:
        return p(s, A_Y[0])[0]

    k = SimpleNamespace(ax=ax)
    top = bottom + height
    k.note = _put(_text("made-up example", NOTE_SIZE, INK2), left + width,
                  charts._base(ax.y_title), align=1)
    k.x_title = _put(_text("time (s)", LABEL_SIZE, INK2), left + width, bottom - 0.42, align=1)
    k.dots = VGroup(*(Dot(p(s, c), radius=0.045, color=INK) for s, c in zip(ex.t, ex.price)))
    k.clock_title = _put(_text("game clock", NOTE_SIZE, INK2), CLOCK_X, 2.55)

    # beat 2: what the bot knows
    x0, x1 = at(NOW - bt.PRICE_WINDOW), at(NOW)
    k.now = _put(_text("now", NOTE_SIZE, INK2), x1, top + 0.14)
    k.strip = (Rectangle(width=x1 - x0, height=height).set_fill(INK, 0.08).set_stroke(width=0)
               .move_to([(x0 + x1) / 2, bottom + height / 2, 0]))
    k.strip_label = _put(_text(f"last {bt.PRICE_WINDOW} s", NOTE_SIZE, INK2), (x0 + x1) / 2,
                         top - 0.32)
    median = float(ex.known[NOW])
    k.median = Line(p(NOW - bt.PRICE_WINDOW, median), p(NOW, median)).set_stroke(INK, 5)
    k.median_label = _put(_text(f"median {cents(median)}"), (x0 + x1) / 2,
                          p(0, median - 3.6)[1])
    f0 = at(NOW - data.FEED_DELAY)
    k.feed = bracket(f0, x1, bottom - 0.30)
    k.feed_label = _put(_text(f"score: from our feed, {FEED} late"), (f0 + x1) / 2, bottom - 0.68)
    # the other delays are what-ifs (chapter 5: the scorer alone logs plays ~4.8 s late)
    others = " and ".join(f"{d:g} s" for d in data.DELAYS if d != data.FEED_DELAY)
    k.feed_note = _put(_text(f"(also replayed with what-if feeds of {others})", NOTE_SIZE, INK2),
                       (f0 + x1) / 2, bottom - 1.04)

    # beat 3: decided at t, live at t + 1
    live_from = NOW + bt.LATENCY
    k.decided = VGroup(*(DashedLine(p(NOW, c) + 0.13 * LEFT, p(NOW, c) + 0.13 * RIGHT,
                                    dash_length=0.05).set_stroke(QUOTES, 3, opacity=0.7)
                         for c in (ex.bid, ex.ask)))
    k.ask_line = Line(p(live_from, ex.ask), p(WINDOW, ex.ask)).set_stroke(QUOTES, 3)
    k.bid_line = Line(p(live_from, ex.bid), p(WINDOW, ex.bid)).set_stroke(QUOTES, 3)
    k.ends = charts.end_labels([(k.ask_line, f"our ask {cents(ex.ask)}", QUOTES),
                                (k.bid_line, f"our bid {cents(ex.bid)}", QUOTES)])
    # the two moments over the plot, where "now" was: decided at t, live from t + 1
    k.t_marks = VGroup(_put(_text("t", NOTE_SIZE, INK2), at(NOW) + 0.03, top + 0.14, align=1),
                       _put(_text(f"t + {bt.LATENCY}", NOTE_SIZE, INK2), at(live_from) - 0.03,
                            top + 0.14, align=-1))

    # beats 4-5: fills
    strict, touch = ex.fills["strict"], ex.fills["touch"]
    extra = touch[~touch["at"].isin(strict["at"])]
    trade_at = dict(zip(ex.t, ex.price))
    k.solid = VGroup(*(marker(s, p(a, c)) for s, a, c in zip(strict["side"], strict["at"],
                                                              strict["price"])))
    k.hollow = VGroup(*(marker(s, p(a, c), hollow=True)
                        for s, a, c in zip(extra["side"], extra["at"], extra["price"])))
    k.links = VGroup(*(DashedLine(p(a, trade_at[a]), p(a, c), dash_length=0.05)
                       .set_stroke(INK2, 2) for a, c in zip(strict["at"], strict["price"])))
    # the sell's label sits over its trade; the buy's is a block under its trade, right-aligned
    # just past it: the trade's tag ("seller at 45¢: through our bid"), then the fill
    k.fill_labels = VGroup()
    for side, a, c, n in zip(strict["side"], strict["at"], strict["price"], strict["contracts"]):
        words = _text(f"we {'buy' if side > 0 else 'sell'} {n:.0f} at {cents(c)}")
        x, dot_y = p(a, trade_at[a])[:2]
        if side > 0:
            tag = _put(_text(f"seller at {cents(trade_at[a])}: through our bid", NOTE_SIZE, INK2),
                       x + 0.25, dot_y - 0.31, align=1)
            k.fill_labels.add(VGroup(tag, _put(words, x + 0.25, charts._base(tag) - 0.38, align=1)))
        else:
            k.fill_labels.add(_put(words, x, dot_y + 0.2))
    # beat 5's tag on the seller exactly at our bid (an optimistic-only fill): two lines under
    # the grid line below the trade's marker, right-aligned short of the plot's right edge
    # (where the playhead rests after the sweep)
    k.at_tag = VGroup()
    for side, c in zip(extra["side"], extra["price"]):
        if side > 0:
            grid, right = p(0, max(v for v in A_TICKS if v < c))[1], left + width - 0.15
            first = _put(_text(f"seller at {cents(c)}:", NOTE_SIZE, INK2), right, grid - 0.26,
                         align=1)
            k.at_tag.add(first, _put(_text("exactly at our bid", NOTE_SIZE, INK2), right,
                                     charts._base(first) - 0.33, align=1))
    k.rings = VGroup(*(Dot(p(a, trade_at[a]), radius=0.1).set_fill(opacity=0).set_stroke(INK, 2)
                       for a in extra["at"]))
    k.strict_times = list(strict["at"])

    # the fill tally, bottom right: a row per rule, ▲▼ glyphs then the count
    k.tally_title = _put(_text("fills", NOTE_SIZE, INK2), TALLY_X, -0.62, align=-1)
    k.tally = []
    for i, (name, n, hollow) in enumerate((("conservative", len(strict), False),
                                           ("optimistic", len(touch), True))):
        y = -1.02 - 0.48 * i
        glyphs = VGroup(marker(1, [TALLY_X + 0.1, y + 0.08, 0], hollow, 0.17),
                        marker(-1, [TALLY_X + 0.33, y - 0.08, 0], hollow, 0.17))
        k.tally.append(VGroup(glyphs, _row_text(f"{name}: {n}", TALLY_X + 0.6, y, align=-1)))
    return k


# ---------------------------------------------------------------- [A] accounting

def receipt(ex: SimpleNamespace, r: dict) -> SimpleNamespace:
    """Beat 6: the conservative fills' account: a row per fill, the fees, the profit, then
    the end-of-game payout and the markout."""
    f = ex.fills["strict"]
    x_icon, x_what, x_amount = -3.7, -3.25, 3.55
    k = SimpleNamespace(icons=[], what=VGroup(), amounts=VGroup())
    for side, p, n, cash, y in zip(f["side"], f["price"], f["contracts"], r["cash"], (2.3, 1.7)):
        k.icons.append(marker(side, [x_icon, y + (0.09 if side > 0 else -0.09), 0]).get_center())
        k.what.add(_row_text(f"{'bought' if side > 0 else 'sold'} {n:.0f} contracts at {cents(p)}",
                             x_what, y, align=-1))
        k.amounts.add(_row_text(money(cash), x_amount, y, align=1))
    k.fee = VGroup(_row_text("fees, one per fill", x_what, 1.1, align=-1),
                   _row_text(money(-r["fees"]), x_amount, 1.1, align=1))
    k.rule = Line([x_what, 0.74, 0], [x_amount, 0.74, 0]).set_stroke(AXIS, 2)
    k.profit = VGroup(_row_text("profit", x_what, 0.38, align=-1),
                      _row_text(money(r["profit"]), x_amount, 0.38, align=1))
    k.payout = _row_text(f"Contracts still held at the end pay {ONE} each if the team wins, "
                         f"{ZERO} if it loses.", 0, -0.55)
    k.markout = _row_text(f"Also logged: each fill's markout, how far the price moved our way in "
                          f"the next {bt.MARKOUT_SECS} s.", 0, -1.05, size=NOTE_SIZE, color=INK2)
    return k


# ---------------------------------------------------------------- [G6] the real game

G6_PLOT = (-5.6, -1.0, 8.9, 3.15)
G6_X_TITLE = "minutes since tip-off (real time)"  # chapter 6's titles for this game's chart
G6_Y_TITLE = "chance Indiana wins (¢)"
G6_X_TICKS = [0, 30, 60, 90, 120, 150]            # minutes, as in chapter 6
Q_NAME = 6                        # cents: the quarter names' height, inside the plot (chapter 6)
G6_MARK = 0.26                    # fill markers on the busy game chart, a little bigger
PANEL_X = 5.05                    # the profit counter's center, right of the plot
COUNTER_Y, COUNT_Y = 0.55, -0.1   # the counter and the fill count under it
KEY_Y = -0.62                     # the fills' key (▲ buy ▼ sell) under the count
REPLAY_SECONDS = 12.0             # the whole game, compressed


def g6() -> SimpleNamespace:
    """Game 6 under the tuned rule (data.game6) and what the chapter shows about it.

    frame/fills/result: data.game6("tuned"); quarters: the first second of each real quarter
    (data.game6("tuned", 0.0): the live score, not the late one the bot saw); rules: each rule's
    (profit, fills) on the game; held: contracts held at the end; bought: the lowest and highest
    price we bought at; won: Indiana (home) won; split: the profit in fill_anatomy's three parts
    (spread, inventory = where the price went after we traded, fees), in dollars; positions:
    the position after each fill."""
    g = data.game6("tuned")
    live = data.game6("tuned", 0.0).frame
    quarters = [int(live.loc[live["period"] == q, "second"].min()) for q in (1, 2, 3, 4)]
    won = int(live["margin"].iloc[-1] > 0)
    parts = fa.anatomy(g.fills, g.frame["p_market"].to_numpy(), won)
    buys = g.fills[g.fills["side"] > 0]
    rules = {r: (data.game6(r).result["pnl_dollars"], data.game6(r).result["fills"])
             for r in data.RULES}
    return SimpleNamespace(
        frame=g.frame, fills=g.fills, result=g.result, quarters=quarters, rules=rules,
        held=float((g.fills["side"] * g.fills["contracts"]).sum()), won=won,
        bought=(float(buys["price"].min()), float(buys["price"].max())),
        split={"spread": float(parts["spread_dollars"].sum()),
               "inventory": float(parts["inventory_dollars"].sum()),
               "fees": float(parts["fee_dollars"].sum())},
        positions=[float(v) for v in (g.fills["side"] * g.fills["contracts"]).cumsum()])


def ribbon(ax, x: np.ndarray, lo: np.ndarray, hi: np.ndarray, max_points: int = 900) -> VMobject:
    """Our quotes as one filled band from bid to ask, a sub-path per run of quoted seconds."""
    ok = np.isfinite(lo) & np.isfinite(hi)
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 2]
    total = sum(b - a for a, b in runs)
    band = VMobject().set_fill(QUOTES, 0.5).set_stroke(width=0)
    for a, b in runs:
        n = b - a if total <= max_points else max(2, int((b - a) * max_points / total))
        idx = np.unique(np.linspace(a, b - 1, n).round().astype(int))
        upper, lower = charts._c2p(ax, x[idx], hi[idx]), charts._c2p(ax, x[idx], lo[idx])
        pts = np.vstack([upper, lower[::-1], upper[:1]])
        band.start_new_path(pts[0])
        band.add_points_as_corners(pts[1:])
    return band


def replay_chart(game: SimpleNamespace) -> SimpleNamespace:
    """The Game 6 chart's static parts (beat 7), placed but not on screen yet. Its x is real
    minutes since tip-off (the frame's seconds / 60), titled and ticked as chapter 6's."""
    left, bottom, width, height = G6_PLOT
    last = int(game.frame["second"].iloc[-1])
    ax = _axes((0, last / 60, 30), (0, 100, 10), G6_PLOT, x_label=G6_X_TITLE,
               y_label=G6_Y_TITLE, x_ticks=G6_X_TICKS, y_ticks=[0, 50, 100], fmt=cents)

    def p(sec: float, c: float) -> np.ndarray:
        return ax.c2p(sec / 60, c)  # the chart's point for (second, cents)

    k = SimpleNamespace(ax=ax, last=last, right=p(last, 0)[0])
    ends = game.quarters + [last]
    k.dividers = VGroup(*(DashedLine(p(s, 0), p(s, 100), dash_length=0.08).set_stroke(AXIS, 1.5)
                          for s in game.quarters[1:]))
    # the quarters' names inside the plot along its bottom (the axis carries the minutes)
    k.quarters = VGroup(*(_row_text(f"Q{i + 1}", p((a + b) / 2, 0)[0], p(0, Q_NAME)[1],
                                    size=NOTE_SIZE, color=INK2)
                          for i, (a, b) in enumerate(zip(ends, ends[1:]))))
    legend = charts.legend_row([("Kalshi", MARKET), ("our quotes", QUOTES)])
    k.legend = legend.shift(np.array([left + width - legend.get_right()[0],
                                      charts._base(ax.y_title) - charts._base(legend[0][1]), 0]))
    # which way each fill marker traded: a key under the panel's fill count (a third and fourth
    # legend item would crowd the y title)
    key, x = VGroup(), 0.0
    for side, word in ((1, "buy"), (-1, "sell")):
        t = _text(word, LABEL_SIZE, INK2)
        _put(t, x + 0.17 + 0.14, -t.cap / 2, align=-1)
        # the glyph's tip at +-0.074: a 0.17-wide triangle centered on the row
        key.add(VGroup(marker(side, [x + 0.085, 0.074 * side, 0], size=0.17), t))
        x = t.get_right()[0] + 0.4
    k.fills_key = key.shift(np.array([PANEL_X - key.get_center()[0], KEY_Y, 0]))
    # Q4: Indiana's price sat above the rule's edge (97 cents), so no quotes; the note keeps
    # clear of the Q4 divider
    edge = 100 - TUNED_PARAMS.edge
    q4 = p((game.quarters[3] + last) / 2, 0)[0]
    k.q4_note = VGroup(_row_text("no quotes", q4, p(0, 76)[1], size=NOTE_SIZE, color=INK2),
                       _row_text(f"above {cents(edge)}", q4, p(0, 76)[1] - 0.36,
                                 size=NOTE_SIZE, color=INK2))
    k.q4_divider = p(game.quarters[3], 0)[0]
    k.markers = VGroup(*(marker(s, p(sec, c), size=G6_MARK)
                         for s, sec, c in zip(game.fills["side"], game.fills["second"],
                                              game.fills["price"])))
    k.fill_at = [float(s) / last for s in game.fills["second"]]
    # the counter panel: whose profit, then the counter itself (drawn by the scene)
    swatch = Line([0, 0, 0], [charts.SWATCH, 0, 0]).set_stroke(TUNED, charts.SWATCH_W)
    rule_name = _text("tuned rule", NOTE_SIZE, INK2)
    _put(rule_name, charts.SWATCH + 0.14, -rule_name.cap / 2, align=-1)
    k.panel_rule = VGroup(swatch, rule_name).move_to([PANEL_X, 1.62, 0])
    k.profit_title = _put(_text("profit", LABEL_SIZE, INK2), PANEL_X, 1.05)
    return k


# ---------------------------------------------------------------- [G6] the three rules

RULE_NAMES = {"tuned": "tuned", "original": "first guesses", "baseline": "baseline"}
RULE_COLORS = {"tuned": TUNED, "original": ORIGINAL, "baseline": BASELINE}


def rule_bars(game: SimpleNamespace) -> SimpleNamespace:
    """charts.bars of each rule's Game 6 profit; each bar's fill count sits by its name, on the
    side away from the bar."""
    values = [game.rules[r][0] for r in data.RULES]
    ch = charts.bars(values, [RULE_NAMES[r] for r in data.RULES],
                     [RULE_COLORS[r] for r in data.RULES], fmt=money, width=7.2, height=3.0)
    ch.move_to([-0.4, 0.75, 0])
    fills = VGroup()
    for r, v, name in zip(data.RULES, values, ch.labels):  # from baselines, so the counts line up
        base = charts._base(name[-1]) - 0.34 if v >= 0 else charts._base(name[0]) + 0.34
        fills.add(_put(_text(f"{game.rules[r][1]} fills", NOTE_SIZE, INK2), name.get_center()[0],
                       base))
    return SimpleNamespace(chart=ch, fills=fills, values=values)


# ---------------------------------------------------------------- [G6] where the profit came from

METER = (0.9, 6.1, 1.35)          # the position meter: left x, right x, y
Q_MAX = TUNED_PARAMS.q_max        # its ends: the rule's position limit
BAR_X, BAR_ZERO, BAR_TOP = -4.6, -1.2, 1.75   # the tuned bar, moved left: x, zero y, top y
BAR_W = 0.9


def meter_x(pos: float) -> float:
    a, b, _ = METER
    return a + (pos + Q_MAX) / (2 * Q_MAX) * (b - a)


def position_meter() -> SimpleNamespace:
    a, b, y = METER
    k = SimpleNamespace()
    k.line = Line([a, y, 0], [b, y, 0]).set_stroke(AXIS, 3)
    k.ticks = VGroup(*(Line([meter_x(v), y - 0.1, 0], [meter_x(v), y + 0.1, 0]).set_stroke(AXIS, 2)
                       for v in (-Q_MAX, 0, Q_MAX)))
    k.tick_labels = VGroup(*(_put(_text(signed(v), NOTE_SIZE, INK2), meter_x(v), y - 0.42)
                             for v in (-Q_MAX, 0, Q_MAX)))
    k.title = _put(_text("contracts held (position)", LABEL_SIZE, INK2), (a + b) / 2, y + 0.95)
    return k


def needle(pos: float, texts=None) -> VGroup:
    """The meter's needle: a white knob on the line at `pos` (not a blue ▼: that means a sale
    here), its value above it (texts: a TextCache, for a needle redrawn every frame)."""
    x, y = meter_x(pos), METER[2]
    knob = Dot([x, y, 0], radius=0.11, color=INK).set_stroke(BG, 3)
    value = (texts or label)(signed(pos))
    # over the meter's line, which fades in after the needle is on stage
    return VGroup(knob, value.next_to(knob, UP, buff=0.1)).set_z_index(1)


def held_text(game: SimpleNamespace) -> Text:
    lo, hi = game.bought
    return _row_text(f"{game.held:.0f} Indiana contracts, bought at {lo:.0f}–{cents(hi)}",
                     (METER[0] + METER[1]) / 2, METER[2] - 1.05)


def won_text() -> Text:
    return _row_text(f"Indiana won → each paid {ONE}", (METER[0] + METER[1]) / 2,
                     METER[2] - 1.55)


def moved_bar(keep: VGroup) -> VGroup:
    """Where beat 8 moves VGroup(tuned bar, its value, its name): left and taller."""
    target = keep.copy()
    bar, value, name = target
    bar.stretch_to_fit_height(BAR_TOP - BAR_ZERO).stretch_to_fit_width(BAR_W)
    bar.move_to([BAR_X, (BAR_ZERO + BAR_TOP) / 2, 0])
    value.next_to(bar, UP, buff=0.14)
    name.next_to(bar, DOWN, buff=0.2)
    return target


def split_bar(game: SimpleNamespace) -> SimpleNamespace:
    """The moved tuned bar split by fill_anatomy: the spread earned (solid, bottom), then the
    position's share (light), with the fees taken off the top as a thin red cap above it."""
    sp, inv, fee = (game.split[k] for k in ("spread", "inventory", "fees"))
    profit = game.result["pnl_dollars"]
    unit = (BAR_TOP - BAR_ZERO) / profit

    def y(v: float) -> float:
        return BAR_ZERO + v * unit

    def rect(lo: float, hi: float, color: str) -> Rectangle:
        return (Rectangle(width=BAR_W, height=(hi - lo) * unit).set_fill(color, 1)
                .set_stroke(width=0).move_to([BAR_X, (y(lo) + y(hi)) / 2, 0]))

    k = SimpleNamespace()
    k.spread = rect(0, sp, TUNED)
    # the top part keeps charts' rounded data end, so it swaps in for the bar unseen
    k.inventory = (charts._bar(BAR_X, (profit - sp) * unit, BAR_W, TUNED)
                   .shift(UP * y(sp)).set_fill(TUNED, LIGHT))
    k.fees = rect(profit, sp + inv, LOSS)
    x = BAR_X + BAR_W / 2 + 0.3

    def keyed(color: str, opacity: float, s: str, at: float) -> VGroup:
        """A label in the column right of the bar, after a swatch of its part's color."""
        key = Square(0.2).set_fill(color, opacity).set_stroke(width=0).move_to([x + 0.1, at, 0])
        return VGroup(key, _row_text(s, x + 0.34, at, align=-1))

    # top to bottom like the stack; the fees label sits below the bar's value, its key says red.
    # The names are the caption's words, kept short so the column ends well left of the meter's
    # texts (test_layout checks the gap)
    k.labels = VGroup(keyed(LOSS, 1, f"fees: {money(-fee)}", y(profit) - 0.25),
                      keyed(TUNED, LIGHT, f"position: {money(inv)}", y(sp + inv / 2)),
                      keyed(TUNED, 1, f"spread: {money(sp)}", max(y(sp / 2), BAR_ZERO + 0.16)))
    return k


# ---------------------------------------------------------------- [A] the paired comparison

PAIRED_SEED = 7
PAIRED_N = 300                    # "hundreds of games" (an illustration)
PAIRED_RANGE = (-110.0, 170.0)    # profit per game on the illustrative line (only 0 is labeled)
COL_X = (-2.4, 0.5, 3.4)          # tuned, baseline, difference card centers
GAME_X = -6.2                     # the row names' left edge
ROW_Y = (1.75, 1.15, 0.55)        # Game 6, then two made-up games
HEAD_Y = 2.4
CARD_W, CARD_H = 2.1, 0.44
LINE_Y = -0.85                    # the number line
CI_W = 8.6                        # its length (the "made-up games" tag fits past its right end)
STRIP_Y = -0.2                    # the dots above it
CI_BAR_H = 0.2                    # the interval bar: taller than the mean's dot, so even the
MEAN_R = 0.04                     # narrow 95% interval reads as a bar around it


def paired_example(game: SimpleNamespace) -> SimpleNamespace:
    """Made-up per-game profits (seeded; drawn without numbers) behind the illustration, with
    Game 6's real pair first. diffs: rule minus baseline per game; mean, lo, hi: the average
    and its 95% interval, mean +- 1.96 SD / sqrt(n)."""
    rng = np.random.default_rng(PAIRED_SEED)
    rule = rng.normal(-3.0, 12.0, PAIRED_N)
    base = rule - rng.normal(35.0, 45.0, PAIRED_N)
    rule[0], base[0] = game.rules["tuned"][0], game.rules["baseline"][0]
    diffs = rule - base
    sd = float(diffs.std(ddof=1))
    half = 1.96 * sd / np.sqrt(len(diffs))
    return SimpleNamespace(rule=rule, base=base, diffs=diffs, sd=sd, mean=float(diffs.mean()),
                           lo=float(diffs.mean() - half), hi=float(diffs.mean() + half))


def _mini_bar(v: float, x: float, y: float, color: str, scale: float) -> VGroup:
    """A made-up value drawn as a short bar from a zero tick at x (no number)."""
    w = max(abs(v) * scale, 0.04)
    bar = Rectangle(width=w, height=0.16).set_fill(color, 1).set_stroke(width=0)
    bar.move_to([x + np.sign(v) * w / 2, y, 0])
    tick = Line([x, y - 0.14, 0], [x, y + 0.14, 0]).set_stroke(INK2, 2)
    return VGroup(tick, bar)


def paired_table(pe: SimpleNamespace) -> SimpleNamespace:
    """Beat 9a: a row of cards per game (tuned, baseline, their difference): Game 6's real
    numbers, then two made-up games as bars without numbers."""
    k = SimpleNamespace(heads=VGroup(), cards=VGroup(), contents=[], games=VGroup(),
                        signs=VGroup())
    for (name, color), x in zip((("tuned", TUNED), ("baseline", BASELINE),
                                 ("tuned − baseline", None)), COL_X):
        t = _row_text(name, 0, 0, color=INK2)
        head = VGroup(t)
        if color:
            sw = Line([0, 0, 0], [charts.SWATCH, 0, 0]).set_stroke(color, charts.SWATCH_W)
            t.shift(np.array([charts.SWATCH + 0.14 - t.get_left()[0], 0, 0]))
            head = VGroup(sw, t)
        k.heads.add(head.shift(np.array([x - head.get_center()[0], HEAD_Y, 0])))
    shown = [v for i in (1, 2) for v in (pe.rule[i], pe.base[i], pe.diffs[i])]
    scale = 0.85 / max(abs(v) for v in shown)  # the longest made-up bar fills most of a half card
    for i, y in enumerate(ROW_Y):
        k.games.add(_row_text("Game 6" if i == 0 else "made-up game", GAME_X, y, align=-1,
                              color=INK if i == 0 else INK2))
        k.cards.add(VGroup(*(RoundedRectangle(width=CARD_W, height=CARD_H, corner_radius=0.08)
                             .set_stroke(c, 2).set_fill(BG, 1).move_to([x, y, 0])
                             for c, x in zip((TUNED, BASELINE, INK2), COL_X))))
        values = (pe.rule[i], pe.base[i], pe.diffs[i])
        if i == 0:  # Game 6: its real numbers
            row = VGroup(*(_row_text(money(v), x, y) for v, x in zip(values, COL_X)))
        else:       # made-up games: bars only
            row = VGroup(*(_mini_bar(v, x, y, c, scale)
                           for v, x, c in zip(values, COL_X, (TUNED, BASELINE, INK))))
        k.contents.append(row)
        for x_sign, s in (((COL_X[0] + COL_X[1]) / 2, "−"), ((COL_X[1] + COL_X[2]) / 2, "=")):
            k.signs.add(_row_text(s, x_sign, y, color=INK2))
    k.more = _row_text("and hundreds more games", GAME_X, ROW_Y[-1] - 0.62, align=-1, color=INK2)
    # label size and well clear of the caption: the illustration looks like a real result
    k.note = _row_text("made-up games for illustration: the real results are in chapter 9",
                       GAME_X, ROW_Y[-1] - 1.3, align=-1, color=INK2)
    return k


def line_x(v: float) -> float:
    """Where `v` ($ per game) sits on the paired number line (ci_line's own mapping)."""
    a, b = PAIRED_RANGE
    return (v - a) / (b - a) * CI_W - CI_W / 2


def interval_bar(mean: float, half: float) -> RoundedRectangle:
    """The interval bar from mean - half to mean + half on the paired line: where ci_line puts
    its bar, but CI_BAR_H tall (ci_line's 0.08 hides under its own dot once the bar is narrow)."""
    x0, x1 = line_x(mean - half), line_x(mean + half)
    return (RoundedRectangle(width=max(x1 - x0, 0.08), height=CI_BAR_H, corner_radius=0.04,
                             stroke_width=0, fill_color=TUNED, fill_opacity=1)
            .move_to([(x0 + x1) / 2, LINE_Y, 0]))


def paired_line(pe: SimpleNamespace) -> SimpleNamespace:
    """Beat 9b: every game's difference as a dot over a number line, the average (a small
    white dot) and its 95% interval (an illustration: no numbers but the 0, tagged "made-up
    games" at the line's end), and the interval's formula with its symbols spelled out."""
    k = SimpleNamespace()
    k.ci = charts.ci_line(pe.mean, pe.lo, pe.hi, PAIRED_RANGE, "", color=TUNED, width=CI_W,
                          fmt=lambda v: "").shift(UP * LINE_Y)
    k.tick = next(m for m in k.ci.submobjects if isinstance(m, Line) and m is not k.ci.line)
    k.zero = next(m for m in k.ci.submobjects if type(m) is VGroup
                  and any(isinstance(f, Text) for f in m.get_family()))
    k.mean_dot = Dot([line_x(pe.mean), LINE_Y, 0], radius=MEAN_R, color=INK)
    k.dots = charts.dot_strip(pe.diffs, PAIRED_RANGE, INK2, width=CI_W).shift(UP * STRIP_Y)
    k.title = _row_text("each game's profit minus the baseline's", 0, LINE_Y - 0.78, color=INK2)
    k.tag = _row_text("made-up games", CI_W / 2 + 0.2, LINE_Y, align=-1, size=NOTE_SIZE,
                      color=INK2)
    tex = r"\mathrm{average}\ \pm\ 1.96\,\frac{\mathrm{SD}}{\sqrt{n}}"
    k.formula = mathtex.math(tex, 40).move_to([0, 1.75, 0])
    k.formula_note = _row_text("the 95% interval around the average", 0, 0.85, color=INK2)
    x = k.formula.get_right()[0] + 0.45  # beside the fraction: its top, then its bottom
    k.defs = VGroup(_row_text("SD: how much the games vary", x, 1.93, align=-1, size=NOTE_SIZE,
                              color=INK2),
                    _row_text("n: number of games", x, 1.57, align=-1, size=NOTE_SIZE,
                              color=INK2))
    return k


# ---------------------------------------------------------------- captions

def captions(game: SimpleNamespace) -> dict:
    o, b = game.rules["original"], game.rules["baseline"]
    lo, hi = game.bought
    return {
        "replay": "Replaying past games second by second tests a rule without risking money.",
        "knows": f"Like live, the bot sees only Kalshi's last {bt.PRICE_WINDOW} s of trades and "
                 f"the score {FEED} late.",
        "latency": f"A quote decided at second t goes live {bt.LATENCY} s later, at t + 1.",
        "strict": "Conservative fills: only a trade that goes through our price fills us, at "
                  "our price.",
        "touch": "Optimistic fills: trades exactly at our price count too. The truth is in "
                 "between.",
        "money": "Each fill pays a fee. The sum is the profit.",  # the payout is on screen
        "g6": f"Game 6, replayed with the tuned rule: feed {FEED} late, conservative fills.",
        "rules": f"In this one game, the first guesses made {money(o[0])} on {o[1]} fills; the "
                 f"baseline {money(b[0])} on {b[1]}.",
        "held": f"The tuned rule ended the game holding {game.held:.0f} Indiana contracts, "
                f"bought at {lo:.0f}–{cents(hi)}.",
        "luck": f"Indiana won, so each paid {ONE}. Most of the profit was that lucky position, "
                "not the spread.",
        "paired": "One game is noise. So for each game, we take the rule's profit minus the "
                  "baseline's.",
        "average": "Then we average over hundreds of games, with a 95% interval.",
    }


# ---------------------------------------------------------------- the scene

class Ch07Backtest(ExplainerScene):
    chapter = 7

    def construct(self):
        ex, game = example(), g6()
        cap = captions(game)
        texts = TextCache()
        self.open_chapter()
        self.made_up_replay(ex, cap, texts)
        self.accounting(ex, cap)
        self.game6_replay(game, cap, texts)
        self.paired(game, cap)
        self.close_chapter()

    def made_up_replay(self, ex, cap, texts):
        """Beats 1-5 on one chart: the replay, what the bot knows, latency, both fill rules."""
        a = self.a = a_chart(ex)
        t_a, shown = ValueTracker(0.0), ValueTracker(0.0)
        playhead = always_redraw(lambda: Line(a.ax.c2p(t_a.get_value(), A_Y[0]),
                                              a.ax.c2p(t_a.get_value(), A_Y[1]))
                                 .set_stroke(INK2, 2, opacity=shown.get_value()))
        clock_text = always_redraw(lambda: texts(clock(t_a.get_value()), 40)
                                   .move_to([CLOCK_X, CLOCK_Y, 0]).set_opacity(shown.get_value()))
        self.add(a.ax, playhead, clock_text)  # the axes first, so their grid lies underneath

        # 1. the replay: a clock ticks, trades appear second by second
        early = [i for i, s in enumerate(ex.t) if s <= NOW]
        self.beat(cap["replay"], Succession(
            AnimationGroup(Create(a.ax), FadeIn(a.note), FadeIn(a.x_title), FadeIn(a.clock_title),
                           Drive(shown, 1.0), run_time=0.8),
            AnimationGroup(Drive(t_a, NOW, rate_func=linear),
                           *reveal([a.dots[i] for i in early], ex.t[early], 0, NOW),
                           rate_func=linear, run_time=2.4)))

        # 2. what the bot knows: the last 5 s of trades, and the score 12.9 s late
        self.beat(cap["knows"], Succession(
            AnimationGroup(FadeIn(a.now), FadeIn(a.strip), FadeIn(a.strip_label), run_time=0.6),
            AnimationGroup(Create(a.median), FadeIn(a.median_label), run_time=0.8),
            AnimationGroup(Create(a.feed), FadeIn(a.feed_label), FadeIn(a.feed_note),
                           run_time=0.9)))

        # 3. latency: decided at t, live at t + 1
        nxt = [i for i, s in enumerate(ex.t) if NOW < s <= NOW + bt.LATENCY]
        self.beat(cap["latency"], Succession(
            AnimationGroup(*(FadeOut(m) for m in (a.strip, a.strip_label, a.median_label, a.feed,
                                                  a.feed_label, a.feed_note, a.now)),
                           a.median.animate.set_stroke(opacity=DIM), run_time=0.5),
            AnimationGroup(Create(a.decided), FadeIn(a.t_marks[0]), run_time=0.5),
            AnimationGroup(Drive(t_a, NOW + bt.LATENCY, rate_func=linear),
                           *reveal([a.dots[i] for i in nxt], ex.t[nxt], NOW, NOW + bt.LATENCY),
                           FadeIn(a.t_marks[1]), rate_func=linear, run_time=0.7),
            AnimationGroup(Create(a.ask_line), Create(a.bid_line), FadeIn(a.ends), run_time=0.9)))

        # 4. conservative fills: trades through our price
        t0, t1 = NOW + bt.LATENCY, WINDOW
        span = t1 - t0
        rest = [i for i, s in enumerate(ex.t) if s > t0]
        tally_on = ValueTracker(0.0)
        count = always_redraw(lambda: texts(
            f"conservative: {sum(s <= t_a.get_value() for s in a.strict_times)}")
            .move_to(a.tally[0][1], aligned_edge=LEFT).set_opacity(tally_on.get_value()))
        self.add(count)
        self.beat(cap["strict"], Succession(
            AnimationGroup(FadeOut(a.decided), FadeOut(a.t_marks[0]), FadeOut(a.t_marks[1]),
                           FadeIn(a.tally_title), FadeIn(a.tally[0][0]), Drive(tally_on, 1.0),
                           run_time=0.4),
            AnimationGroup(
                Drive(t_a, t1, rate_func=linear),
                *reveal([a.dots[i] for i in rest], ex.t[rest], t0, t1),
                *(pop(m, (s - t0) / span + 0.01) for m, s in zip(a.solid, a.strict_times)),
                *(FadeIn(m, rate_func=window((s - t0) / span, 0.06))
                  for m, s in zip(a.links, a.strict_times)),
                *(FadeIn(m, rate_func=window((s - t0) / span + 0.02, 0.1))
                  for m, s in zip(a.fill_labels, a.strict_times)),
                rate_func=linear, run_time=3.8)))

        # 5. optimistic fills: trades exactly at our price count too (each ring becomes an
        # outline marker; Create is the first step, so the rings start undrawn)
        self.beat(cap["touch"], Succession(
            AnimationGroup(Create(a.rings), FadeIn(a.at_tag), run_time=0.6),
            AnimationGroup(*(Transform(r, m) for r, m in zip(a.rings, a.hollow)),
                           FadeIn(a.tally[1]), run_time=0.8)))
        for m in (playhead, clock_text, count):
            m.clear_updaters()

    def accounting(self, ex, cap):
        """Beat 6: the two conservative fills fly into an account: fees, profit, the payout."""
        a = self.a
        rc = receipt(ex, receipt_numbers(ex))
        self.clear_stage(*a.solid)
        # the caption is short (the payout is on screen), but the hold leaves time to read it
        self.beat(cap["money"], Succession(
            AnimationGroup(*(m.animate.move_to(t) for m, t in zip(a.solid, rc.icons)),
                           run_time=0.8),
            FadeIn(rc.what, run_time=0.5),
            AnimationGroup(FadeIn(rc.amounts), FadeIn(rc.fee), run_time=0.6),
            AnimationGroup(Create(rc.rule), FadeIn(rc.profit), run_time=0.6),
            AnimationGroup(FadeIn(rc.payout), FadeIn(rc.markout), run_time=0.6)), hold=4.5)
        self.clear_stage()

    def game6_replay(self, game, cap, texts):
        """Beats 7-8: Game 6 in about 12 s, the three rules, where the tuned profit came from."""
        c = replay_chart(game)
        f = game.frame
        xs, pm = f["second"].to_numpy(float), f["p_market"].to_numpy(float)
        xs = xs / 60  # the chart's x: minutes since tip-off
        bid, ask, pnl = (f[k].to_numpy(float) for k in ("bid", "ask", "pnl"))
        fill_secs = game.fills["second"].to_numpy()
        sec, on = ValueTracker(0.0), ValueTracker(0.0)

        def upto() -> int:
            return int(round(sec.get_value()))

        band = always_redraw(lambda: ribbon(c.ax, xs[:upto() + 1], bid[:upto() + 1],
                                            ask[:upto() + 1]).set_fill(opacity=0.5 * on.get_value()))
        kalshi = always_redraw(lambda: charts.line(c.ax, xs[:upto() + 1], pm[:upto() + 1], MARKET,
                                                   width=2.5, max_points=900)
                               .set_stroke(opacity=on.get_value()))
        counter = always_redraw(lambda: texts(money(pnl[upto()]), 44)
                                .move_to([PANEL_X, COUNTER_Y, 0]).set_opacity(on.get_value()))
        n_fills = always_redraw(lambda: texts(f"{int((fill_secs <= upto()).sum())} fills",
                                              LABEL_SIZE, INK2)
                                .move_to([PANEL_X, COUNT_Y, 0]).set_opacity(on.get_value()))
        self.add(c.ax, band, kalshi, counter, n_fills)  # the axes first: their grid underneath
        q4 = game.quarters[3] / c.last

        # 7. the whole game, compressed: quotes hug Kalshi's price, fills pop, the profit runs
        self.beat(cap["g6"], Succession(
            AnimationGroup(Create(c.ax), FadeIn(c.legend), FadeIn(c.dividers), FadeIn(c.quarters),
                           FadeIn(c.panel_rule), FadeIn(c.profit_title), FadeIn(c.fills_key),
                           Drive(on, 1.0), run_time=1.0),
            AnimationGroup(Drive(sec, c.last, rate_func=linear),
                           *(pop(m, at) for m, at in zip(c.markers, c.fill_at)),
                           FadeIn(c.q4_note, rate_func=window(q4 + 0.02, 0.08)),
                           rate_func=linear, run_time=REPLAY_SECONDS)))
        for m in (band, kalshi, counter, n_fills):
            m.clear_updaters()

        # 7b. the three rules on the same game; the counter becomes the tuned bar's value
        rb = rule_bars(game)
        ch = rb.chart
        self.clear_stage(counter)
        self.beat(cap["rules"], Succession(
            AnimationGroup(Create(ch.zero_line), FadeIn(ch.labels), run_time=0.5),
            AnimationGroup(*(GrowFromEdge(bar, DOWN if v >= 0 else UP)
                             for bar, v in zip(ch.bars, rb.values)),
                           Transform(counter, ch.value_labels[0]),
                           *(FadeIn(m, rate_func=window(0.75, 0.25))  # once the counter has passed
                             for m in (ch.value_labels[1], ch.value_labels[2], rb.fills)),
                           run_time=1.4)))

        # 8. where the tuned profit came from: the position it held when Indiana won
        keep = VGroup(ch.bars[0], counter, ch.labels[0])
        target = moved_bar(keep)
        zero = Line([BAR_X - 0.65, BAR_ZERO, 0], [BAR_X + 0.65, BAR_ZERO, 0]).set_stroke(AXIS, 2)
        meter, sb = position_meter(), split_bar(game)
        pos, meter_on = ValueTracker(0.0), ValueTracker(0.0)
        hand = always_redraw(lambda: needle(pos.get_value(), texts)
                             .set_opacity(meter_on.get_value()))
        self.add(hand)
        self.beat(cap["held"], Succession(
            AnimationGroup(*(FadeOut(m) for m in (ch.bars[1], ch.bars[2], ch.value_labels[1],
                                                  ch.value_labels[2], ch.labels[1], ch.labels[2],
                                                  rb.fills)), run_time=0.5),
            AnimationGroup(Transform(keep, target), Transform(ch.zero_line, zero),
                           FadeIn(meter.line), FadeIn(meter.ticks), FadeIn(meter.tick_labels),
                           FadeIn(meter.title), Drive(meter_on, 1.0), run_time=1.0),
            Succession(*(Drive(pos, v, run_time=0.34) for v in game.positions)),
            FadeIn(held_text(game), run_time=0.5)))
        hand.clear_updaters()
        # the split's two parts take the bar's place, both solid for now: nothing changes on screen
        self.remove(ch.bars[0])
        self.add(sb.spread, sb.inventory.set_fill(opacity=1))

        self.beat(cap["luck"], Succession(
            AnimationGroup(FadeIn(won_text()), sb.inventory.animate.set_fill(opacity=LIGHT),
                           run_time=1.0),
            AnimationGroup(FadeIn(sb.fees), FadeIn(sb.labels), run_time=0.8)))
        self.clear_stage()

    def paired(self, game, cap):
        """Beat 9: per game, the rule minus the baseline; then the average and its interval."""
        pe = paired_example(game)
        tb, pl = paired_table(pe), paired_line(pe)
        self.beat(cap["paired"], Succession(
            AnimationGroup(FadeIn(tb.heads), FadeIn(tb.games[0]), FadeIn(tb.cards[0]),
                           run_time=0.6),
            AnimationGroup(FadeIn(tb.contents[0][0]), FadeIn(tb.contents[0][1]), run_time=0.5),
            AnimationGroup(FadeIn(tb.signs[0]), FadeIn(tb.signs[1]), FadeIn(tb.contents[0][2]),
                           run_time=0.6),
            AnimationGroup(*(FadeIn(m) for m in (*tb.games[1:], *tb.cards[1:], *tb.signs[2:],
                                                 *tb.contents[1:])), run_time=0.7),
            AnimationGroup(FadeIn(tb.more), FadeIn(tb.note), run_time=0.4)))

        # 9b. the differences drop onto a line; a bar spans where single games fall (average
        # +- 1.96 SD), then shrinks by sqrt(n) to the average's 95% interval (where ci_line puts
        # its bar, but tall enough to read around the average's dot). The densest beat: a slow
        # shrink and a longer hold
        diffs = [row[2] for row in tb.contents]
        rest = [*tb.heads[:2], *tb.games, *tb.cards, *tb.signs, tb.more, tb.note,
                *(part for row in tb.contents for part in row[:2])]
        half, bar_on = ValueTracker(0.0), ValueTracker(0.0)
        bar = always_redraw(lambda: interval_bar(pe.mean, half.get_value())
                            .set_fill(opacity=bar_on.get_value())).set_z_index(1)
        pl.mean_dot.set_z_index(2)
        self.add(bar)
        self.beat(cap["average"], Succession(
            AnimationGroup(*(FadeOut(m) for m in rest), Create(pl.ci.line), FadeIn(pl.title),
                           FadeIn(pl.tag), run_time=0.6),
            AnimationGroup(*(Transform(m, d) for m, d in zip(diffs, pl.dots[:3])),
                           FadeOut(tb.heads[2]), FadeIn(pl.tick), FadeIn(pl.zero), run_time=0.8),
            FadeIn(VGroup(*pl.dots[3:]), run_time=0.7),
            AnimationGroup(Drive(half, 1.96 * pe.sd), Drive(bar_on, 0.5),
                           FadeIn(pl.mean_dot, scale=0.5), run_time=1.0),
            # every part timed in this step's own 2 s (an AnimationGroup's clock is its longest
            # part), so the shrink takes the whole step; SD and n get their meanings as the
            # fraction is written
            AnimationGroup(Drive(half, pe.hi - pe.mean, run_time=2.0),
                           Drive(bar_on, 1.0, run_time=2.0), Write(pl.formula, run_time=2.0),
                           FadeIn(pl.formula_note, run_time=2.0, rate_func=window(0.0, 0.5)),
                           FadeIn(pl.defs, run_time=2.0, rate_func=window(0.55, 0.45)),
                           run_time=2.0)), hold=5.5)
        bar.clear_updaters()


# ---------------------------------------------------------------- tests

def _texts(*mobs: Mobject) -> list[Text]:
    return [t for m in mobs for t in m.get_family() if isinstance(t, Text)]


def _overlap(a: Mobject, b: Mobject, pad: float = 0.04) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _clashes(texts: list[Text]) -> list[tuple[str, str]]:
    return [(x.text, y.text) for i, x in enumerate(texts) for y in texts[i + 1:] if _overlap(x, y)]


def _in_stage(m: Mobject) -> bool:
    return (m.get_left()[0] >= -STAGE_HALF_W - 1e-6 and m.get_right()[0] <= STAGE_HALF_W + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6 and m.get_top()[1] <= STAGE_TOP + 1e-6)


def test_example():
    """The made-up replay through the backtest: the bot's price is 50 cents at NOW, the tuned
    quote holds still while live, conservative fills are the two trades through it and
    optimistic adds the two at it; the tags name those trades' prices."""
    ex = example()
    assert ex.known[NOW] == 50 and ex.steady and (ex.bid, ex.ask) == (47, 53)
    strict, touch = ex.fills["strict"], ex.fills["touch"]
    assert [(s, p) for s, p in zip(strict["side"], strict["price"])] == [(1, 47), (-1, 53)]
    assert list(strict["at"]) == [EVENTS[0][0], EVENTS[1][0]]
    assert sorted(touch["at"]) == [e[0] for e in EVENTS] and (touch["contracts"] == 10).all()
    a = a_chart(ex)
    through, at = EVENTS[0][1], EVENTS[3][1]
    assert through < ex.bid == at  # one seller through our bid, one exactly at it
    assert a.fill_labels[0][0].original_text == f"seller at {cents(through)}: through our bid"
    assert a.at_tag[0].original_text == f"seller at {cents(at)}:"
    r = receipt_numbers(ex)
    assert r["held"] == 0 and abs(sum(r["cash"]) - r["fees"] - r["profit"]) < 1e-9
    assert r["fees"] == (data.fee_cents(47, 10) + data.fee_cents(53, 10)) / 100
    assert clock(0) == "Q1 12:00" and clock(NOW) == "Q1 11:46"
    assert signed(-0.4) == "0" and signed(19.6) == "+20" and signed(-10) == "−10"


def test_game6():
    """Spec section 9: 6 / 39 / 202 fills; it ends long 20 bought at 41-64 cents with no Q4
    quotes; the project's split adds up to the profit, most of it the position; the counter
    ends on the profit."""
    game = g6()
    assert game.result["fills"] == 6 and len(game.fills) == 6
    assert game.held == 20 and game.bought == (41, 64) and game.won == 1
    assert game.positions[-1] == game.held and max(map(abs, game.positions)) <= Q_MAX
    s = game.split
    assert abs(s["spread"] + s["inventory"] - s["fees"] - game.result["pnl_dollars"]) < 1e-9
    assert s["inventory"] > 5 * s["spread"] > 0
    assert [game.rules[r][1] for r in data.RULES] == [6, 39, 202]
    f = game.frame
    assert f.loc[f["second"] >= game.quarters[3], "bid"].isna().all()  # no quotes in Q4
    assert f.loc[f["second"] >= game.quarters[3], "p_market"].min() > 100 - TUNED_PARAMS.edge
    assert money(f["pnl"].iloc[-1]) == money(game.result["pnl_dollars"])


def test_paired_example():
    game = g6()
    pe = paired_example(game)
    assert len(pe.diffs) == PAIRED_N and pe.lo > 0 > PAIRED_RANGE[0]
    assert abs(pe.diffs[0] - (game.rules["tuned"][0] - game.rules["baseline"][0])) < 1e-9
    assert PAIRED_RANGE[0] < pe.diffs.min() and pe.diffs.max() < PAIRED_RANGE[1]


def test_drive():
    """Drive moves its tracker (rate function included) and puts nothing but its empty
    stand-in on stage."""
    tracker = ValueTracker(2.0)
    anim = Drive(tracker, 10.0, rate_func=linear)
    anim.begin()
    anim.interpolate(0.25)
    assert tracker.get_value() == 4.0
    anim.finish()
    assert tracker.get_value() == 10.0
    assert anim.is_introducer() and anim.is_remover() and not anim.mobject.get_family()[0].points.size


def test_layout():
    """Nothing leaves the stage, and no two labels that share the screen overlap."""
    ex, game = example(), g6()
    a, c, rb = a_chart(ex), replay_chart(game), rule_bars(game)
    rc, sb, meter = receipt(ex, receipt_numbers(ex)), split_bar(game), position_meter()
    pe = paired_example(game)
    tb, pl = paired_table(pe), paired_line(pe)
    clock_text = label(clock(0), 40).move_to([CLOCK_X, CLOCK_Y, 0])
    pnl = game.frame["pnl"]
    counter = max((label(money(v), 44) for v in (pnl.min(), pnl.max())), key=lambda t: t.width)
    ch = rb.chart
    moved = moved_bar(VGroup(ch.bars[0], ch.value_labels[0], ch.labels[0]))
    screens = {
        "knows": [a.ax, a.note, a.clock_title, clock_text, a.now, a.strip_label, a.median_label,
                  a.feed_label, a.feed_note, a.x_title],
        "latency": [a.ax, a.note, a.clock_title, clock_text, a.t_marks, a.ends, a.x_title],
        "fills": [a.ax, a.note, a.clock_title, clock_text, a.ends, a.fill_labels, a.at_tag,
                  a.x_title, a.tally_title, *a.tally],
        "receipt": [rc.what, rc.amounts, rc.fee, rc.profit, rc.payout, rc.markout],
        "replay": [c.ax, c.legend, c.quarters, c.q4_note, c.panel_rule,
                   c.profit_title, counter.move_to([PANEL_X, COUNTER_Y, 0]),
                   label(f"{len(game.fills)} fills", LABEL_SIZE, INK2).move_to([PANEL_X, COUNT_Y, 0]),
                   c.fills_key],
        "rules": [ch, rb.fills],
        "split": [sb.labels, meter.tick_labels, meter.title, needle(game.held), held_text(game),
                  won_text(), moved[1], moved[2]],
        "table": [tb.heads, tb.games, *tb.contents, tb.signs, tb.more, tb.note],
        "line": [pl.ci, pl.title, pl.tag, pl.formula, pl.formula_note, pl.defs],
    }
    for name, parts in screens.items():
        assert not _clashes(_texts(*parts)), (name, _clashes(_texts(*parts)))
        for m in parts:
            assert _in_stage(VGroup(m)), (name, type(m).__name__, VGroup(m).get_bottom()[1])
    for m in (a.dots, a.solid, a.hollow, c.markers, sb.spread, sb.inventory, sb.fees, pl.dots,
              pl.formula, *(needle(v) for v in game.positions)):
        assert _in_stage(m)
    # the fill labels and tags clear the trades, markers and rings around them, stay inside the
    # plot, and keep off its grid lines; the two bid-side blocks stay well apart
    left, bottom, width, height = A_PLOT
    for lab in (*a.fill_labels, a.at_tag):
        assert not any(_overlap(lab, d, pad=0.0) for d in a.dots)
        assert not any(_overlap(lab, m, pad=0.0) for m in (*a.solid, *a.hollow, *a.rings))
        # inside the plot, short of its right edge: the playhead rests there after the sweep
        assert left <= lab.get_left()[0] and lab.get_right()[0] <= left + width - 0.1
        assert bottom < lab.get_bottom()[1] and lab.get_top()[1] < bottom + height
        for t in _texts(lab):
            assert not any(t.get_bottom()[1] - 0.03 < a.ax.c2p(0, v)[1] < t.get_top()[1] + 0.03
                           for v in A_TICKS), (t.text, "on a grid line")
    assert a.at_tag.get_left()[0] - a.fill_labels[0].get_right()[0] >= 0.5
    # Game 6: the Q4 note keeps clear of the Q4 divider and inside the plot; the legend of the
    # y title
    assert c.q4_note.get_left()[0] - c.q4_divider >= 0.2
    assert c.q4_note.get_right()[0] <= c.right - 0.05
    assert c.legend.get_left()[0] - c.ax.y_title.get_right()[0] >= 0.25
    # chapter 6's titles and minute ticks; the quarter names inside the plot, clear of the axis,
    # Kalshi's price and the fill markers
    assert (c.ax.x_title.original_text, c.ax.y_title.original_text) == (G6_X_TITLE, G6_Y_TITLE)
    assert [t.original_text for t in c.ax.x_tick_labels] == [f"{v:g}" for v in G6_X_TICKS]
    lowest = c.ax.c2p(0, float(np.nanmin(game.frame[["p_market", "bid"]].to_numpy())))[1]
    assert G6_PLOT[1] + 0.05 < c.quarters.get_bottom()[1] and c.quarters.get_top()[1] < lowest - 0.3
    assert c.quarters.get_top()[1] < c.markers.get_bottom()[1] - 0.3
    # the split: its labels clear the bar, and end well left of the meter's texts (b10 read the
    # position label and the held text as one line at a 0.25 gap)
    assert all(lab.get_left()[0] > sb.spread.get_right()[0] for lab in sb.labels)
    assert min(held_text(game).get_left()[0], won_text().get_left()[0]) \
        - max(lab.get_right()[0] for lab in sb.labels) >= 0.75
    # the needle is no fill marker (no triangle in it) and draws over the meter's line
    assert not any(isinstance(m, Polygon) for m in needle(game.held).get_family())
    assert all(m.z_index > meter.line.z_index for m in needle(game.held).get_family())
    whole = VGroup(sb.spread, sb.inventory)
    assert np.allclose([whole.get_left()[0], whole.get_right()[0], whole.get_bottom()[1],
                        whole.get_top()[1]],
                       [moved[0].get_left()[0], moved[0].get_right()[0], moved[0].get_bottom()[1],
                        moved[0].get_top()[1]], atol=1e-6)
    assert not _overlap(sb.labels[0], moved[1]) and not _overlap(sb.labels[0], sb.fees)
    # the made-up bars stay inside their cards, the row names well left of them; the formula
    # clears its note and its symbols' meanings, the dots the line
    for row, cards in zip(tb.contents[1:], tb.cards[1:]):
        for part, card in zip(row, cards):
            assert card.get_left()[0] < part.get_left()[0] and part.get_right()[0] < card.get_right()[0]
    assert tb.cards.get_left()[0] - tb.games.get_right()[0] >= 0.3
    assert not _overlap(pl.formula, pl.formula_note) and not _overlap(pl.dots, pl.formula_note)
    assert not _overlap(pl.formula, pl.defs) and not _overlap(pl.dots, pl.defs)
    assert not _overlap(pl.dots, pl.tag) and pl.tag.get_left()[0] > pl.ci.line.get_right()[0]
    # the shrinking bar: wide, it stays on the line, under the dots; at its end it spans
    # ci_line's interval, reads as a bar around the average's dot and sits clear of the 0
    wide, final = interval_bar(pe.mean, 1.96 * pe.sd), interval_bar(pe.mean, pe.hi - pe.mean)
    assert pl.ci.line.get_left()[0] < wide.get_left()[0] < wide.get_right()[0] < pl.ci.line.get_right()[0]
    assert pl.dots.get_bottom()[1] > wide.get_top()[1] + 0.1
    assert np.allclose(final.get_center(), pl.ci.interval.get_center(), atol=1e-6)
    assert abs(final.width - pl.ci.interval.width) < 1e-6
    assert final.height >= 2 * MEAN_R + 0.1 and final.width >= 2 * MEAN_R + 0.15
    assert abs(pl.mean_dot.get_center()[0] - final.get_center()[0]) < 1e-6
    assert final.get_left()[0] - pl.tick.get_center()[0] >= 0.4


def test_captions_fit():
    for text in captions(g6()).values():
        assert 1 <= len(caption(text)) <= 2, text


TESTS = [test_example, test_game6, test_paired_example, test_drive, test_layout, test_captions_fit]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch07_backtest): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
