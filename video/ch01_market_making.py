"""Chapter 1 · Kalshi and market making (~90 s).

The basics everything else rests on, taught with one clean made-up example ([A] in the spec): a
Kalshi game contract and its price as a chance, the order book as a ladder of price rows, a market
maker posting a bid and an ask, earning the spread, fees, getting picked off when the fair price
jumps before we update, markout, and profit = spread earned - pick-off losses - fees. The market
price (the book's midpoint, a solid box) and the fair price (what the contract is now worth, a
dashed box) are kept apart on screen, and the fair price is defined beside its box when it first
appears.

The ladder is built once and stays on screen from the order book to the markout, so the viewer
watches the same rows change: it starts centered and slides left when our ledger appears. The
example's prices and sizes are typed below (task 7 brief); money goes through style.money, the
fees come from data.fee_cents (quoting.kalshi_fee, what the backtest charges), and a unit test
checks the ledger against the backtest's own accounting.

Render:      uv run --group video python video/render.py --chapters 1 --quality draft --stills
Unit tests:  uv run --group video python video/ch01_market_making.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data  # noqa: E402  (also puts src/ on sys.path)
import icons  # noqa: E402
from scene import ExplainerScene  # noqa: E402  (imports style, then manim)
from style import (AXIS, BG, CAPTION_SIZE, GAIN, INK, INK2, LABEL_SIZE, LOSS,  # noqa: E402
                   NOTE_SIZE, QUOTES, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, cents, in_safe_area,
                   label, money, pct)
import backtest as bt  # noqa: E402  (src/, read-only: MARKOUT_SECS and the accounting check)
from manim import (DOWN, LEFT, PI, RIGHT, UP, AnimationGroup, Arrow, Brace, Circle,  # noqa: E402
                   Create, DashedVMobject, FadeIn, FadeOut, Group, GrowFromCenter, GrowFromEdge,
                   LaggedStart, Line, Rectangle, ReplacementTransform, RoundedRectangle, Succession,
                   Text, Transform, Triangle, ValueTracker, VGroup, VMobject, always_redraw)

# ---- the made-up example ([A] values from the task 7 brief) --------------------------------------

# the book's best bid / mid / best ask are the worked example's (chapter 6): 61 / 62 / 63
P_MID = data.EXAMPLE_STATE.p_market
BEST_BID, BEST_ASK = data.EXAMPLE_STATE.best_bid, data.EXAMPLE_STATE.best_ask
OUR_BID, OUR_ASK, SIZE = 60, 64, 10   # our quotes, 10 contracts each
P_AFTER = 70                          # the fair price right after IND's basket
LOW, HIGH, TOP = 58, 66, 70           # ladder rows: 58-66 at first, up to 70 once the price jumps
OTHERS = {58: 20, 59: 25, BEST_BID: 5, BEST_ASK: 15, 65: 25, 66: 20}  # other traders' sizes

# cents: the round trip earns the gap, each fill pays Kalshi's maker fee, the pick-off loses
SPREAD_C = (OUR_ASK - OUR_BID) * SIZE
FEES_C = data.fee_cents(OUR_BID, SIZE) + data.fee_cents(OUR_ASK, SIZE)   # two fills
PICKOFF_C = (OUR_ASK - P_AFTER) * SIZE                                    # sold at 64, worth 70
FEES3_C = FEES_C + data.fee_cents(OUR_ASK, SIZE)                         # + the picked-off fill
PROFIT2_C = SPREAD_C - FEES_C                                            # after the round trip
PROFIT3_C = SPREAD_C - FEES3_C + PICKOFF_C                               # after the pick-off

# the three fills in time order (the buyer came first, then the seller, then the fast traders after
# the basket): (side +1 bought / -1 sold, price, the price MARKOUT_SECS later)
FILLS = [(-1, OUR_ASK, P_MID), (+1, OUR_BID, P_MID), (-1, OUR_ASK, P_AFTER)]


def markout(side: int, price: float, later: float) -> float:
    """Cents per contract in our favor, as backtest._marks scores a fill."""
    return side * (later - price)


def signed_cents(c: float) -> str:
    return ("+" if c > 0 else "") + cents(c)


# ---- layout (Manim units; the stage is y in [-2.18, 3.05], |x| <= 6.6) ---------------------------

XP = -2.6            # x of the ladder's price column once the ledger is up
SLIDE = -XP          # until then the ladder sits this far right: centered
PITCH = 0.36         # one cent per row
Y_MID = -0.30        # the 62¢ row: rows 58..70 then sit evenly inside the stage
BAR_H = 0.24
INNER = 0.42         # from the price column to a bar's inner end
SLOT = 0.55          # from the price column to a label in a row's empty inner slot
K = 0.07             # bar length per contract
BID, ASK = -1, 1     # bids grow left of the prices, asks right

LX0, LX1 = 1.75, 6.35          # the ledger card's left and right edges
LTEXT, LAMT = 2.05, 6.05       # ledger labels start / amounts end here
L_TOP, L_PITCH = 1.05, 0.55    # the ledger's first entry row, and the row step
PNL_X0, PNL_SCALE = 4.05, 4.0  # profit bar: zero at this x, units per dollar


def row_y(p: float) -> float:
    return Y_MID + (p - P_MID) * PITCH


def lrow(i: float) -> float:
    """y of ledger entry row i (0 = the first under the title)."""
    return L_TOP - i * L_PITCH


# ---- text placed on a row: capitals centered on the row's y --------------------------------------

_CAP: dict[float, float] = {}


def cap(size: float) -> float:
    if size not in _CAP:
        _CAP[size] = label("H", size).height
    return _CAP[size]


def text(s: str, size: float = LABEL_SIZE, color: str = INK) -> Text:
    """style.label, plus .size and .base_dy (its baseline's height above its bottom edge)."""
    t = label(s, size, color)
    ref = label("H" + s, size, color)
    t.size = size
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    return t


def put(t: Text, x: float, y: float, align: int = 0) -> Text:
    """Move t so its capitals are centered on y and its left (-1) / center (0) / right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    base = t.get_bottom()[1] + t.base_dy
    t.shift(np.array([x - edge, y - cap(t.size) / 2 - base, 0.0]))
    return t


def amount(v: float, x: float, y: float, sign: bool = True, color: str = INK) -> Text:
    """money(v) right-aligned at x on row y. Cheap enough to redraw every frame: the baseline is
    the last glyph's bottom (always a digit)."""
    t = label(money(v, sign=sign), LABEL_SIZE, color)
    t.shift(np.array([x - t.get_right()[0], y - cap(LABEL_SIZE) / 2 - t[-1].get_bottom()[1], 0.0]))
    return t


def drop_sign(a: Text, b: Text) -> AnimationGroup:
    """a is b with a sign in front: the rest of a becomes b, the sign fades on the way."""
    rest = VGroup(*a[1:])
    return AnimationGroup(ReplacementTransform(rest, b),
                          FadeOut(a[0], shift=b.get_left() - rest.get_left()))


def extend(a: Text, b: Text) -> ReplacementTransform:
    """b is a with letters added at the end: invisible copies of a's last letters fly along and
    fade in as them. (Visible copies would double up on a's letters until the move starts: a
    Succession puts them on stage when the beat begins.)"""
    extra = len(b) - len(a)
    return ReplacementTransform(VGroup(*a, *(g.copy().set_opacity(0) for g in a[-extra:])), b)


def _nested(anim):
    """anim and every animation inside it."""
    yield anim
    for a in getattr(anim, "animations", ()):
        yield from _nested(a)


def steps(*anims) -> Succession:
    """A Succession whose steps bring their mobjects in when each step starts.

    Manim's Succession adds every mobject that a non-introducing step animates (a FadeOut, an
    .animate) to the scene when the whole Succession starts. So a trader arrow that fades in at
    step 3 and out at step 5 would sit on screen, fully drawn, from the first frame. Here the
    Succession's group holds only what is already on screen; FadeIn / Create / Grow steps add
    theirs when they begin, as usual."""
    s = Succession(*anims)
    leaves = [a for top in s.animations for a in _nested(top) if not hasattr(a, "animations")]
    new = {id(m) for a in leaves if a.is_introducer() for m in a.mobject.get_family()}
    moved: list = []
    for a in leaves:
        m = a.mobject
        if a.is_introducer() or m is None or id(m) in new or any(m is k for k in moved):
            continue
        moved.append(m)
    s.group = s.mobject = Group(*moved)
    return s


# ---- beat 1: the contract and its price ----------------------------------------------------------

class Card(VGroup):
    """contract_card(): .frame, .ball, .head, .lines"""


def contract_card() -> Card:
    pays = put(text("Pays", CAPTION_SIZE), 0, 0, -1)
    win = put(text(f"{money(1, sign=False)} if IND wins", CAPTION_SIZE), pays.get_right()[0] + 0.24,
              0, -1)
    lose = put(text(f"{money(0, sign=False)} if OKC wins", CAPTION_SIZE, INK2), win.get_left()[0],
               -0.62, -1)
    ball = icons.basketball(0.26).move_to([0.26, 0.92, 0])
    head = put(text("Kalshi · OKC at IND", LABEL_SIZE, INK2), ball.get_right()[0] + 0.24, 0.92, -1)
    body = VGroup(ball, head, pays, win, lose)
    frame = RoundedRectangle(width=body.width + 0.9, height=body.height + 0.8, corner_radius=0.18)
    frame.set_stroke(INK2, 2).set_fill(opacity=0).move_to(body)
    lines = VGroup(pays, win, lose)
    c = Card(frame, ball, head, lines)
    c.frame, c.ball, c.head, c.lines = frame, ball, head, lines
    return c


def price_tag(p: float) -> VGroup:
    """A price sticker: the price in a box filled with the background (it covers what's behind)."""
    t = put(text(cents(p), CAPTION_SIZE), 0, 0, 0)
    box = RoundedRectangle(width=t.width + 0.42, height=0.62, corner_radius=0.12)
    box.set_stroke(INK, 2.5).set_fill(BG, 1)
    return VGroup(box, t)


BAR_X, BAR_LO, BAR_HI, BAR_W = 3.0, -1.3, 2.1, 0.55   # the chance bar: 0% at BAR_LO, 100% at BAR_HI
LEVEL = BAR_LO + (BAR_HI - BAR_LO) * P_MID / 100


class ChanceBar(VGroup):
    """chance_bar(): .outline, .fill, .ends (price on the left, chance on the right), .chance"""


def chance_bar() -> ChanceBar:
    outline = Rectangle(width=BAR_W, height=BAR_HI - BAR_LO).set_stroke(INK2, 2)
    outline.move_to([BAR_X, (BAR_LO + BAR_HI) / 2, 0])
    fill = Rectangle(width=BAR_W, height=LEVEL - BAR_LO).set_stroke(width=0).set_fill(INK, 0.85)
    fill.move_to([BAR_X, (BAR_LO + LEVEL) / 2, 0])
    left, right = BAR_X - BAR_W / 2 - 0.15, BAR_X + BAR_W / 2 + 0.15
    ends = VGroup(put(text(money(1, sign=False), NOTE_SIZE, INK2), left, BAR_HI, 1),
                  put(text(money(0, sign=False), NOTE_SIZE, INK2), left, BAR_LO, 1),
                  put(text(pct(1), NOTE_SIZE, INK2), right, BAR_HI, -1),
                  put(text(pct(0), NOTE_SIZE, INK2), right, BAR_LO, -1))
    chance = VGroup(put(text(pct(P_MID / 100), CAPTION_SIZE), right, LEVEL + 0.2, -1),
                    put(text("chance IND wins", NOTE_SIZE, INK2), right, LEVEL - 0.27, -1))
    b = ChanceBar(outline, fill, ends, chance)
    b.outline, b.fill, b.ends, b.chance = outline, fill, ends, chance
    return b


# ---- the order book: a ladder of price rows ------------------------------------------------------

def side_of(p: float) -> int:
    return BID if p < P_MID else ASK


def price_label(p: int, color: str = INK2) -> Text:
    return put(text(cents(p), LABEL_SIZE, color), XP, row_y(p), 0)


def book_bar(p: int, size: int, side: int, color: str) -> RoundedRectangle:
    """`size` contracts resting at price p, growing out from the price column on `side`."""
    w = size * K
    b = RoundedRectangle(width=w, height=BAR_H, corner_radius=0.04)
    b.set_stroke(width=0).set_fill(color, 1)
    return b.move_to([XP + side * (INNER + w / 2), row_y(p), 0])


def size_label(p: int, size: int, side: int, color: str = INK2) -> Text:
    return put(text(str(size), NOTE_SIZE, color), XP + side * (INNER + size * K + 0.1), row_y(p),
               -side)


def slot_label(s: str, p: float, side: int, color: str = INK) -> Text:
    """A label in row p's empty inner slot on `side`: no bids rest above the mid, no asks below."""
    return put(text(s, LABEL_SIZE, color), XP + side * SLOT, row_y(p), -side)


BEST_SLOT = 0.78   # the best bid / ask labels sit further out than SLOT: room for a leader


def leader_label(s: str, p: int, side: int) -> VGroup:
    """A label in row p's empty slot on `side` with a short leader to the row's price. 'best ask'
    sits on the bid side; the leader shows that it names the row, not the side."""
    t = put(text(s), XP + side * BEST_SLOT, row_y(p), -side)
    lead = Line([XP + side * (BEST_SLOT - 0.08), row_y(p), 0], [XP + side * 0.33, row_y(p), 0],
                stroke_width=2, color=INK2)
    return VGroup(t, lead)


def price_box(p: float, dashed: bool = False) -> VMobject:
    """The box around a row's price: solid for the market price (the book's midpoint), dashed for
    the fair price (what the contract is now worth), so the two never read as the same thing."""
    box = RoundedRectangle(width=0.8, height=0.34, corner_radius=0.08).set_stroke(INK, 2.5)
    box.move_to([XP, row_y(p), 0])
    return DashedVMobject(box, num_dashes=18, dashed_ratio=0.6) if dashed else box


def fair_note() -> VGroup:
    """The fair price's definition, beside its box with a leader (b09). It leaves before the
    pick-off ruler climbs to the same row."""
    y, x0 = row_y(P_AFTER), XP + 0.4   # x0: the box's right edge
    lead = Line([x0 + 0.08, y, 0], [x0 + 0.4, y, 0], stroke_width=2, color=INK2)
    return VGroup(lead, put(text("what it's worth now", NOTE_SIZE, INK2), x0 + 0.48, y, -1))


def headers() -> VGroup:
    """'bids / willing to buy' over the left side of the ladder, 'asks / willing to sell' over
    the right."""
    y = row_y(HIGH)
    return VGroup(*(VGroup(put(text(name), XP + side * 1.3, y + 0.84, 0),
                           put(text(what, NOTE_SIZE, INK2), XP + side * 1.3, y + 0.5, 0))
                    for side, name, what in ((BID, "bids", "willing to buy"),
                                             (ASK, "asks", "willing to sell"))))


def inner_edge(side: int):
    return RIGHT if side == BID else LEFT


def consume(bar: VMobject, side: int) -> Transform:
    """The bar is traded away: it shrinks into the price column and leaves the scene."""
    gone = bar.copy().stretch_to_fit_width(1e-3, about_edge=inner_edge(side)).set_opacity(0)
    return Transform(bar, gone, remover=True)


def trader(y: float, side: int, name: str, head_at: float = 2.05, above: bool = False) -> VGroup:
    """An arrow coming in from outside `side` of the book at height y, with the trader's name at
    its tail (or above it)."""
    head, tail = XP + side * head_at, XP + side * (head_at + 0.8)
    arrow = Arrow([tail, y, 0], [head, y, 0], buff=0, stroke_width=3, tip_length=0.16, color=INK2)
    if above:
        name_t = put(text(name, LABEL_SIZE, INK2), (head + tail) / 2, y + 0.36, 0)
    else:
        name_t = put(text(name, LABEL_SIZE, INK2), tail + side * 0.12, y, -side)
    return VGroup(arrow, name_t)


def fill_marker(side: int, x: float, p: float) -> VMobject:
    """Our fill: a QUOTES triangle (up = we bought, down = we sold) ringed in the background."""
    tri = Triangle().set_fill(QUOTES, 1).set_stroke(BG, 3)
    if side < 0:
        tri.rotate(PI)
    return tri.scale_to_fit_height(0.24).move_to([x, row_y(p), 0])


def ruler(x: float, p_from: float, p_to: float, color: str) -> VGroup:
    """A ruler from price p_from to p_to: a spine, a tick at every cent, a cap at the far end."""
    y0, y1 = row_y(p_from), row_y(p_to)
    spine = Line([x, y0, 0], [x, y1, 0], stroke_width=4, color=color)
    lo, hi = sorted((p_from, p_to))
    ticks = VGroup(*(Line([x - 0.07, row_y(p), 0], [x + 0.07, row_y(p), 0], stroke_width=2,
                          color=color) for p in range(int(lo) + 1, int(hi))))
    end = Line([x - 0.13, y1, 0], [x + 0.13, y1, 0], stroke_width=4, color=color)
    return VGroup(spine, ticks, end)


MARKOUT_XS = (XP + 0.75, XP + 1.5, XP + 2.6)   # the three fills' rulers, left to right in time


class Timeline(VGroup):
    """timeline(): .axis, .ticks (one under each fill's ruler), .when ('time'), .basket (the ball
    and 'IND scores', between the second and the third fill)"""


def timeline() -> Timeline:
    """An earlier-to-later axis under the markout rulers: the first two fills came before IND
    scored, so the price 60 s after them was still the old one; the third came after."""
    xs, y = MARKOUT_XS, row_y(LOW + 0.5)
    axis = Arrow([xs[0] - 0.3, y, 0], [xs[2] + 0.75, y, 0], buff=0, stroke_width=2,
                 tip_length=0.14, color=INK2)
    ticks = VGroup(*(Line([x, y - 0.08, 0], [x, y + 0.08, 0], stroke_width=2, color=INK2)
                     for x in xs))
    when = put(text("time", NOTE_SIZE, INK2), axis.get_right()[0] + 0.12, y, -1)
    r = 0.13
    ball = VGroup(Circle(radius=r).set_fill(BG, 1).set_stroke(width=0), icons.basketball(r))
    ball.move_to([(xs[1] + xs[2]) / 2, y, 0])
    scored = put(text("IND scores", NOTE_SIZE, INK2), ball.get_center()[0], y - 0.33, 0)
    basket = VGroup(ball, scored)
    t = Timeline(axis, ticks, when, basket)
    t.axis, t.ticks, t.when, t.basket = axis, ticks, when, basket
    return t


# ---- the ledger ----------------------------------------------------------------------------------

def ledger_line(name: str, cents_value: float, row: float) -> VGroup:
    return VGroup(put(text(name), LTEXT, lrow(row), -1), amount(cents_value / 100, LAMT, lrow(row)))


# ---- the scene -----------------------------------------------------------------------------------

class Ch01MarketMaking(ExplainerScene):
    chapter = 1

    def construct(self):
        self.open_chapter()
        self.contract()
        self.price_is_chance()
        self.order_book()
        self.best_prices()
        self.post_quotes()
        self.fills()
        self.spread()
        self.fees()
        self.jump()
        self.pick_off()
        self.markouts()
        self.summary()
        self.close_chapter()

    # -- spec beat 1: the contract -----------------------------------------------------------------
    def contract(self):
        card = contract_card().move_to([0, 0.45, 0])
        self.card = card
        self.beat(f"A Kalshi contract pays {money(1, sign=False)} if IND wins, "
                  f"{money(0, sign=False)} if OKC wins.",
                  steps(AnimationGroup(Create(card.frame), FadeIn(card.ball), FadeIn(card.head),
                                       run_time=0.9),
                        FadeIn(card.lines, shift=UP * 0.15, run_time=0.8)))

    def price_is_chance(self):
        card, bar, tag = self.card, chance_bar(), price_tag(P_MID)
        self.bar, self.tag = bar, tag
        shift = LEFT * 2.25
        tag.move_to(card.frame.get_corner(UP + RIGHT) + shift + LEFT * 0.15 + DOWN * 0.05)
        level_tag = tag.copy().next_to([BAR_X - BAR_W / 2, LEVEL, 0], LEFT, buff=0.18)
        self.beat(f"It trades at {cents(P_MID)}: the market gives IND a {pct(P_MID / 100)} "
                  "chance to win.",
                  steps(AnimationGroup(card.animate.shift(shift), Create(bar.outline),
                                       FadeIn(bar.ends), run_time=0.8),
                        FadeIn(tag, scale=0.8, run_time=0.4),
                        AnimationGroup(tag.animate.move_to(level_tag), GrowFromEdge(bar.fill, DOWN),
                                       run_time=1.2),
                        FadeIn(bar.chance, shift=LEFT * 0.15, run_time=0.5)))

    # -- spec beat 2: the order book ---------------------------------------------------------------
    def order_book(self):
        self.prices = {p: price_label(p, INK if p in (P_MID, P_AFTER) else INK2)
                       for p in range(LOW, TOP + 1)}
        self.box = price_box(P_MID)
        self.bars = {p: book_bar(p, n, side_of(p), AXIS) for p, n in OTHERS.items()}
        self.sizes = {p: size_label(p, n, side_of(p)) for p, n in OTHERS.items()}
        self.headers = headers()
        for m in (*(self.prices[p] for p in range(LOW, HIGH + 1)), self.box, *self.bars.values(),
                  *self.sizes.values(), self.headers):
            m.shift(RIGHT * SLIDE)   # centered until the ledger needs the room
        out = sorted((p for p in range(LOW, HIGH + 1) if p != P_MID), key=lambda p: abs(p - P_MID))
        grow = sorted(OTHERS, key=lambda p: abs(p - P_MID))
        self.beat("The order book lists other traders' orders: bids on the left, below the price; "
                  "asks on the right, above it.",
                  steps(AnimationGroup(FadeOut(self.card), FadeOut(self.bar),
                                       ReplacementTransform(self.tag[0], self.box),
                                       ReplacementTransform(self.tag[1], self.prices[P_MID]),
                                       run_time=1.0),
                        LaggedStart(*(FadeIn(self.prices[p]) for p in out), lag_ratio=0.25,
                                    run_time=0.9),
                        LaggedStart(*(AnimationGroup(GrowFromEdge(self.bars[p], inner_edge(side_of(p))),
                                                     FadeIn(self.sizes[p]))
                                      for p in grow), lag_ratio=0.25, run_time=1.1),
                        FadeIn(self.headers, run_time=0.5)))

    def best_prices(self):
        self.best = VGroup(leader_label("best ask", BEST_ASK, BID),
                           leader_label("best bid", BEST_BID, ASK))
        self.market = slot_label("market price", P_MID, BID)
        for m in (self.best, self.market):
            m.shift(RIGHT * SLIDE)
        self.beat(f"Best bid {cents(BEST_BID)}, best ask {cents(BEST_ASK)}. Market price: the "
                  f"midpoint, {cents(P_MID)}.",
                  steps(AnimationGroup(self.bars[BEST_BID].animate.set_fill(INK2),
                                       self.bars[BEST_ASK].animate.set_fill(INK2),
                                       FadeIn(self.best), run_time=0.8),
                        FadeIn(self.market, run_time=0.6)))

    # -- spec beat 3: we post both sides -----------------------------------------------------------
    def quotes(self) -> None:
        """Our bid and ask bars, their sizes, and their names (each in the empty slot across the
        price column from its bar), at the ladder's final place."""
        where = ((BID, OUR_BID), (ASK, OUR_ASK))
        self.ours = {s: book_bar(p, SIZE, s, QUOTES) for s, p in where}
        self.our_sizes = {s: size_label(p, SIZE, s, INK) for s, p in where}
        self.our_names = {BID: slot_label("our bid", OUR_BID, ASK),
                          ASK: slot_label("our ask", OUR_ASK, BID)}

    def post(self) -> list:
        return [*(GrowFromEdge(self.ours[s], inner_edge(s)) for s in (BID, ASK)),
                *(FadeIn(self.our_sizes[s]) for s in (BID, ASK)),
                *(FadeIn(self.our_names[s]) for s in (BID, ASK))]

    def post_quotes(self):
        self.quotes()
        for m in (*self.ours.values(), *self.our_sizes.values(), *self.our_names.values()):
            m.shift(RIGHT * SLIDE)
        self.beat(f"A market maker posts both sides: we bid {cents(OUR_BID)} and ask "
                  f"{cents(OUR_ASK)}, {SIZE} contracts each.",
                  steps(AnimationGroup(self.bars[BEST_BID].animate.set_fill(AXIS),
                                       self.bars[BEST_ASK].animate.set_fill(AXIS),
                                       FadeOut(self.best), run_time=0.5),
                        AnimationGroup(*self.post(), run_time=1.0)))

    # -- spec beat 4: a buyer and a seller fill us; we earn the spread -----------------------------
    def fills(self):
        book = VGroup(*(self.prices[p] for p in range(LOW, HIGH + 1)), self.box, self.market,
                      self.headers, *self.bars.values(), *self.sizes.values(), *self.ours.values(),
                      *self.our_sizes.values(), *self.our_names.values())
        buyer = trader(row_y(BEST_ASK + 0.5), ASK, "buyer")
        seller = trader(row_y(BEST_BID - 0.5), BID, "seller")
        self.frame = RoundedRectangle(width=LX1 - LX0, height=3.5, corner_radius=0.15)
        self.frame.set_stroke(AXIS, 2).move_to([(LX0 + LX1) / 2, 0.25, 0])
        self.title = put(text("our ledger", LABEL_SIZE, INK2), LTEXT, 1.6, -1)
        sold = ledger_line(f"sold {SIZE} @ {cents(OUR_ASK)}", OUR_ASK * SIZE, 0)
        bought = ledger_line(f"bought {SIZE} @ {cents(OUR_BID)}", -OUR_BID * SIZE, 1)
        self.trades = (sold, bought)

        def take(side: int, theirs: int, line: VGroup, who: VGroup) -> list:
            """`who` trades through the other traders' best level, then through our quote."""
            return [FadeIn(who, shift=side * LEFT * 0.3, run_time=0.35),
                    AnimationGroup(consume(self.bars[theirs], side), FadeOut(self.sizes[theirs]),
                                   run_time=0.4),
                    AnimationGroup(consume(self.ours[side], side), FadeOut(self.our_sizes[side]),
                                   FadeOut(self.our_names[side]), run_time=0.4),
                    AnimationGroup(FadeOut(who), FadeIn(line, shift=RIGHT * 0.2), run_time=0.5)]

        self.beat("A buyer takes our ask, and a seller hits our bid.",
                  steps(AnimationGroup(book.animate.shift(LEFT * SLIDE), Create(self.frame),
                                       FadeIn(self.title), run_time=1.0),
                        *take(ASK, BEST_ASK, sold, buyer), *take(BID, BEST_BID, bought, seller)))

    def spread(self):
        span = Line([XP + 0.62, row_y(OUR_BID), 0], [XP + 0.62, row_y(OUR_ASK), 0])
        brace = Brace(span, direction=RIGHT, buff=0, color=INK2)
        gap = put(text(cents(OUR_ASK - OUR_BID)), brace.get_right()[0] + 0.15,
                  row_y((OUR_BID + OUR_ASK) / 2), -1)
        self.gap = VGroup(brace, gap)
        self.spread_line = ledger_line("spread earned", SPREAD_C, 0)
        sold, bought = self.trades
        self.beat(f"Bought at {cents(OUR_BID)}, sold at {cents(OUR_ASK)}: we keep the "
                  f"{cents(OUR_ASK - OUR_BID)} gap on {SIZE} contracts, whoever wins.",
                  steps(AnimationGroup(GrowFromCenter(brace), FadeIn(gap), run_time=0.7),
                        AnimationGroup(FadeOut(sold[0]), FadeOut(bought[0]), run_time=0.4),
                        AnimationGroup(ReplacementTransform(sold[1], self.spread_line[1]),
                                       FadeOut(bought[1], target_position=self.spread_line[1]),
                                       FadeIn(self.spread_line[0]), run_time=0.8)))

    # -- spec beat 5: fees -------------------------------------------------------------------------
    def fees(self):
        self.profit = ValueTracker(SPREAD_C / 100)
        self.below = ValueTracker(0.0)   # rows the totals have moved down (the pick-off's row)

        def profit_y() -> float:
            return lrow(2.05 + self.below.get_value())

        def pnl_bar() -> VGroup:
            v, y = self.profit.get_value(), profit_y() - 0.48
            w = max(abs(v) * PNL_SCALE, 1e-3)
            bar = Rectangle(width=w, height=0.18).set_stroke(width=0)
            bar.set_fill(GAIN if v >= 0 else LOSS, 1)
            bar.move_to([PNL_X0 + (w / 2 if v >= 0 else -w / 2), y, 0])
            zero = Line([PNL_X0, y - 0.16, 0], [PNL_X0, y + 0.16, 0], stroke_width=2, color=INK2)
            return VGroup(bar, zero)

        self.rule = Line([LTEXT, lrow(1.5), 0], [LAMT, lrow(1.5), 0], stroke_width=2, color=AXIS)
        self.profit_name = put(text("profit"), LTEXT, profit_y(), -1)
        self.profit_amt = always_redraw(lambda: amount(self.profit.get_value(), LAMT, profit_y()))
        self.pnl = always_redraw(pnl_bar)
        self.fee_line = ledger_line("fees", -FEES_C, 1)
        self.beat(f"Kalshi takes a small fee on every fill, so we keep {money(PROFIT2_C / 100)}.",
                  steps(AnimationGroup(FadeOut(self.gap), Create(self.rule), FadeIn(self.profit_name),
                                       FadeIn(self.profit_amt), FadeIn(self.pnl), run_time=0.8),
                        FadeIn(self.fee_line, shift=RIGHT * 0.2, run_time=0.6),
                        self.profit.animate(run_time=1.0).set_value(PROFIT2_C / 100)))

    # -- spec beat 6: the price jumps and we get picked off ----------------------------------------
    def jump(self):
        self.quotes()   # fresh bars: the old ones were traded away
        ball = icons.basketball(0.26).move_to([XP - 1.5, row_y(68), 0])
        scores = put(text("IND scores"), ball.get_left()[0] - 0.2, row_y(68), 1)
        self.basket = VGroup(ball, scores)
        # the market price (the midpoint, solid box) leaves with its label; the fair price (what the
        # contract is now worth) gets its own dashed box and label, so the two are never confused
        fair_box, fair = price_box(P_AFTER, dashed=True), slot_label("fair price", P_AFTER, BID)
        self.fair_note = fair_note()
        rise = UP * (row_y(P_AFTER) - row_y(P_MID))
        others = [p for p in OTHERS if p not in (BEST_BID, BEST_ASK)]   # the best levels were taken
        away = {p: (LEFT if side_of(p) == BID else RIGHT) * 0.4 for p in others}
        self.beat(f"We post again. Then IND scores: the fair price jumps to {cents(P_AFTER)} before "
                  "we update, and other traders pull their orders.",
                  steps(AnimationGroup(*self.post(), FadeOut(self.headers), run_time=0.9),
                        AnimationGroup(FadeIn(self.basket, scale=0.85),
                                       LaggedStart(*(FadeIn(self.prices[p])
                                                     for p in range(HIGH + 1, TOP + 1)), lag_ratio=0.3),
                                       run_time=0.9),
                        AnimationGroup(FadeOut(self.box, shift=rise), FadeIn(fair_box, shift=rise),
                                       FadeOut(self.market),
                                       self.prices[P_MID].animate.set_color(INK2), run_time=1.0),
                        AnimationGroup(FadeIn(fair), FadeIn(self.fair_note), run_time=0.8),
                        AnimationGroup(*(FadeOut(self.bars[p], shift=away[p]) for p in others),
                                       *(FadeOut(self.sizes[p], shift=away[p]) for p in others),
                                       run_time=0.9)))
        self.box, self.fair = fair_box, fair

    def pick_off(self):
        fast = trader(row_y(OUR_ASK), ASK, "fast traders", head_at=1.8, above=True)
        x = XP + 0.75
        self.pick = VGroup(fill_marker(-1, x, OUR_ASK), ruler(x, OUR_ASK, P_AFTER, LOSS))
        loss = cents(markout(*FILLS[2]))
        self.pick_text = put(text(f"{loss} each"), x + 0.25, row_y((OUR_ASK + P_AFTER) / 2), -1)
        self.pick_line = ledger_line("pick-off loss", PICKOFF_C, 1)
        fees3 = amount(-FEES3_C / 100, LAMT, lrow(2))
        step = DOWN * L_PITCH
        room = AnimationGroup(self.fee_line[0].animate.shift(step), Transform(self.fee_line[1], fees3),
                              self.rule.animate.shift(step), self.profit_name.animate.shift(step),
                              self.below.animate.set_value(1.0))   # the totals move down a row
        self.beat(f"Fast traders buy our old {cents(OUR_ASK)} ask. We're now short {SIZE} contracts "
                  f"worth {cents(P_AFTER)}: {loss} each.",
                  steps(AnimationGroup(FadeOut(self.basket), FadeOut(self.fair_note),
                                       FadeIn(fast, shift=LEFT * 0.3), run_time=0.8),
                        AnimationGroup(consume(self.ours[ASK], ASK), FadeOut(self.our_sizes[ASK]),
                                       FadeOut(self.our_names[ASK]), run_time=0.8),
                        AnimationGroup(FadeOut(fast), FadeIn(self.pick[0], scale=0.6), run_time=0.6),
                        AnimationGroup(Create(self.pick[1]), FadeIn(self.pick_text), run_time=1.0),
                        LaggedStart(room, FadeIn(self.pick_line, shift=RIGHT * 0.2), lag_ratio=0.5,
                                    run_time=1.2),
                        self.profit.animate(run_time=1.1).set_value(PROFIT3_C / 100)))

    # -- spec beat 7: markout ----------------------------------------------------------------------
    def markouts(self):
        for m in (self.profit_amt, self.pnl):
            m.clear_updaters()   # the ledger is final; a redraw would undo the dimming below
        xs = MARKOUT_XS
        rulers = []
        for x, (side, price, later) in zip(xs[:2], FILLS[:2]):
            m = markout(side, price, later)
            rulers.append(VGroup(fill_marker(side, x, price),
                                 ruler(x, price, later, GAIN if m > 0 else LOSS),
                                 put(text(signed_cents(m)), x + 0.22, row_y((price + later) / 2), -1)))
        third = put(text(signed_cents(markout(*FILLS[2]))), xs[2] + 0.22,
                    row_y((OUR_ASK + P_AFTER) / 2), -1)
        line = timeline()
        ledger = VGroup(self.frame, self.title, self.spread_line, self.pick_line, self.fee_line,
                        self.rule, self.profit_name, self.profit_amt, self.pnl)
        dx = RIGHT * (xs[2] - self.pick[0].get_center()[0])
        number, each = VGroup(*self.pick_text[:len(third)]), VGroup(*self.pick_text[len(third):])
        # the pick-off came last: its ruler moves right of the basket on a time axis, and the two
        # earlier fills' rulers appear left of it
        self.beat(f"Markout: compare each fill with the price {bt.MARKOUT_SECS} s later. Against us "
                  "means we were picked off.",
                  steps(AnimationGroup(FadeOut(self.ours[BID]), FadeOut(self.our_sizes[BID]),
                                       FadeOut(self.our_names[BID]), ledger.animate.fade(0.7),
                                       run_time=0.8),
                        AnimationGroup(self.pick.animate.shift(dx),
                                       ReplacementTransform(number, third),
                                       FadeOut(each, shift=dx), Create(line.axis),
                                       FadeIn(line.when), FadeIn(line.ticks[2]),
                                       FadeIn(line.basket), run_time=1.0),
                        LaggedStart(*(AnimationGroup(FadeIn(g[0], scale=0.6), Create(g[1]),
                                                     FadeIn(g[2]), FadeIn(tick))
                                      for g, tick in zip(rulers, line.ticks[:2])),
                                    lag_ratio=0.6, run_time=1.6)))

    # -- spec beat 8: the identity -----------------------------------------------------------------
    def summary(self):
        self.clear_stage(self.profit_name, self.profit_amt, self.spread_line, self.pick_line,
                         self.fee_line)
        terms = [("profit", INK, PROFIT3_C / 100, True),
                 ("spread earned", GAIN, SPREAD_C / 100, False),
                 ("pick-off losses", LOSS, -PICKOFF_C / 100, False),
                 ("fees", LOSS, FEES3_C / 100, False)]
        names = [text(s) for s, *_ in terms]
        boxes = [RoundedRectangle(width=n.width + 0.6, height=0.8, corner_radius=0.12)
                 .set_stroke(c, 3).set_fill(c, 0.12) for n, (_, c, *_) in zip(names, terms)]
        ops = [label(s, CAPTION_SIZE) for s in ("=", "−", "−")]
        row = VGroup(boxes[0], ops[0], boxes[1], ops[1], boxes[2], ops[2], boxes[3])
        row.arrange(RIGHT, buff=0.3).move_to([0, 0.85, 0])
        for n, b in zip(names, boxes):
            put(n, b.get_center()[0], b.get_center()[1], 0)
        values = []
        for (_, _, v, signed), b in zip(terms, boxes):
            t = amount(v, 0, 0, sign=signed, color=INK2)
            values.append(t.shift(np.array([b.get_center()[0] - t.get_center()[0],
                                            -0.1 - t.get_center()[1], 0.0])))
        # one term at a time, in reading order, so the flights don't cross
        moves = [(ReplacementTransform(self.profit_name, names[0]),
                  ReplacementTransform(self.profit_amt, values[0])),
                 (ReplacementTransform(self.spread_line[0], names[1]),
                  drop_sign(self.spread_line[1], values[1])),
                 (extend(self.pick_line[0], names[2]), drop_sign(self.pick_line[1], values[2])),
                 (ReplacementTransform(self.fee_line[0], names[3]),
                  drop_sign(self.fee_line[1], values[3]))]
        self.beat("A market maker's profit is the spread it earns, minus pick-off losses and fees.",
                  steps(LaggedStart(*(AnimationGroup(*m) for m in moves), lag_ratio=0.35,
                                    run_time=1.8),
                        AnimationGroup(*(Create(b) for b in boxes), *(FadeIn(o) for o in ops),
                                       run_time=0.9)))


# ---- tests ---------------------------------------------------------------------------------------

def test_example_money():
    """The brief's numbers, and the ledger equals the backtest's own accounting of the three fills."""
    assert (P_MID, BEST_BID, BEST_ASK) == (62, 61, 63)
    assert (SPREAD_C, FEES_C, FEES3_C, PICKOFF_C, PROFIT3_C) == (40, 10, 15, -60, -35)  # cents
    assert cents(markout(*FILLS[2])) == "−6¢"
    fees = [data.fee_cents(price, SIZE) for _, price, _ in FILLS]
    fills = pd.DataFrame({"second": [0, 10, 100], "side": [s for s, _, _ in FILLS],
                          "price": [float(p) for _, p, _ in FILLS], "contracts": [float(SIZE)] * 3,
                          "fee": [float(f) for f in fees]})
    n = 100 + bt.MARKOUT_SECS + 1        # the basket lands at second 100, just before the third fill
    p_market = np.where(np.arange(n) < 100, float(P_MID), float(P_AFTER))
    value, markout_x, _ = bt._marks(fills, p_market, home_won=1)
    assert value[-2] == PROFIT3_C                                    # marked to the market at the end
    assert list(markout_x / SIZE) == [markout(*f) for f in FILLS] == [2, 2, -6]


def test_ladder_fits_stage():
    """Rows 58-70, the bars, the centered start and the ledger stay on the stage."""
    bottom, top = row_y(LOW) - BAR_H / 2, price_label(TOP).get_top()[1]
    assert bottom >= STAGE_BOTTOM + 0.25 and top <= STAGE_TOP - 0.25, (bottom, top)
    assert headers().get_top()[1] <= STAGE_TOP
    widest = max(OTHERS.values()) * K + INNER + 0.5
    assert XP - widest >= -STAGE_HALF_W and LX1 <= STAGE_HALF_W
    assert XP + widest < LX0
    assert abs(XP + SLIDE) < 1e-9 and widest <= STAGE_HALF_W   # the centered start
    for m in (contract_card(), chance_bar(), trader(row_y(BEST_BID - 0.5), BID, "seller"),
              trader(row_y(BEST_ASK + 0.5), ASK, "buyer"), timeline(), fair_note()):
        assert in_safe_area(m)
    note = fair_note()   # right of the fair-price box, left of and above the ledger card
    assert note.get_left()[0] > XP + 0.4 and note.get_right()[0] <= LX0 - 0.2
    assert note.get_top()[1] <= STAGE_TOP - 0.25


def test_markout_timeline_and_leaders():
    """The time axis sits under the rulers and left of the ledger, the basket falls between the
    second and third fills, and each best bid / ask leader stops short of its label and price."""
    line = timeline()
    lowest_fill = row_y(min(price for _, price, _ in FILLS)) - 0.12   # a fill marker's bottom
    assert line.get_top()[1] < lowest_fill - 0.1 and line.get_bottom()[1] >= STAGE_BOTTOM + 0.1
    assert line.get_right()[0] <= LX0 - 0.2 and line.get_left()[0] > XP + 0.3
    assert MARKOUT_XS[1] < line.basket[0].get_center()[0] < MARKOUT_XS[2]
    for s, p, side in (("best ask", BEST_ASK, BID), ("best bid", BEST_BID, ASK)):
        name, lead = leader_label(s, p, side)
        near, far = sorted((lead.get_left()[0], lead.get_right()[0]), key=lambda x: abs(x - XP))
        assert abs(near - XP) > price_label(p).width / 2 + 0.05
        name_edge = name.get_right()[0] if side == BID else name.get_left()[0]
        assert abs(far - XP) < abs(name_edge - XP) - 0.05


def test_steps_brings_mobjects_in_late():
    """What a later step fades in (and then out) is not added when the Succession starts; what is
    already on screen and moves is."""
    from manim import Square
    on, late = Square(), Square()
    s = steps(on.animate.shift(RIGHT), FadeIn(late), AnimationGroup(FadeOut(late), run_time=0.5))
    family = s.mobject.get_family()
    assert any(m is on for m in family) and not any(m is late for m in family)
    assert abs(s.run_time - 2.5) < 1e-9   # the steps still run one after another


TESTS = [test_example_money, test_ladder_fits_stage, test_markout_timeline_and_leaders,
         test_steps_brings_mobjects_in_late]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch01): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
