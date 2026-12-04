"""Chapter 11: where we are and what's next (~50 s).

The video's last chapter: four groups, one at a time, then one closing line.
1. Done so far: a checklist of the seven steps the project has done (chapters 3 to 9). Each row
   starts gray and turns white as its check is drawn, one after another.
2. The result card, from the held-out test. Two equal panels, so neither claim swallows the
   other: "H3 supported" (the tuned rule's gain over the baseline per game, to the cent as
   chapter 9 shows it) and "not yet profitable" (the tuned rule's own profit per game).
3. Keep in mind: the five caveats, each with a short reason.
4. Next: the final report's due date, then future work.
5. The closing line, built from the baseline's and the tuned rule's held-out losses (each rounded
   to whole dollars), over the held-out profit bars: a bookend to chapter 0.

Every money value comes from data.headline() through style.money. The whole dollars in the
captions ("about ...") and the closing line go through style.money too, then drop its ".00"
(whole_dollars). The due date is typed: it's a date, not a result.

Render:      uv run --group video python video/render.py --chapters 11 --quality draft --stills
Unit tests:  uv run --group video python video/ch11_next.py
"""

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math  # noqa: E402

import numpy as np  # noqa: E402

import style  # noqa: E402  (imports style before manim)
import charts  # noqa: E402
import data  # noqa: E402
import icons  # noqa: E402
from chapters import CHAPTERS  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, CAPTION_SIZE, GAIN, INK, INK2, LABEL_SIZE,  # noqa: E402
                   MODEL, NOTE_SIZE, ORIGINAL, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP,
                   TITLE_SIZE, TUNED)
from manim import (RIGHT, UP, AnimationGroup, CapStyleType, Create, Dot,  # noqa: E402
                   FadeIn, GrowFromEdge, LaggedStart, Line, Mobject, RoundedRectangle,
                   Succession, Text, TransformFromCopy, VGroup, VMobject, Write)

STAGE_MID = (STAGE_TOP + STAGE_BOTTOM) / 2   # 0.435: the stage's vertical center
LIST_HOLD = 4.0     # s: a list stays up at least this long after its last row, to re-read it
ROW_IN = 0.6        # s: one list row fading in


# ---- whole dollars, through style.money ----------------------------------------------------------

def whole_dollars(x: float, sign: bool = True) -> str:
    """x rounded half-up (as style.money rounds cents) to whole dollars, formatted by
    style.money, without the ".00" it prints for a whole number."""
    whole = math.copysign(math.floor(abs(x) + 0.5 + 1e-9), x)
    s = style.money(whole, sign)
    if not s.endswith(".00"):
        raise ValueError(f"whole_dollars: style.money printed {s!r} for {whole}")
    return s[:-3]


# ---- text placed by its baseline, so a row of labels lines up whatever their descenders ---------

def _text(s: str, size: float = LABEL_SIZE, color: str = INK, bold: bool = False) -> Text:
    """style.label, plus .base_dy (its baseline's height above its bottom) and .cap (cap height)."""
    t = style.label(s, size, color, bold)
    ref = style.label("H" + s, size, color, bold)  # an 'H' sits on the baseline, one cap tall
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    t.cap = ref[0].height
    return t


def _base(t: Text) -> float:
    return t.get_bottom()[1] + t.base_dy


def _place(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    t.shift(np.array([x - edge, base_y - _base(t), 0.0]))
    return t


def _row_mids(n: int, gap: float, center: float = STAGE_MID) -> list[float]:
    """The cap-height middles of n rows `gap` apart, centered on `center`, top row first."""
    return [center + ((n - 1) / 2 - i) * gap for i in range(n)]


# ---- 1. the checklist ----------------------------------------------------------------------------

CHECKLIST = (  # (what's done, the chapter that shows it)
    ("win-probability model", 3),
    ("compared with Kalshi", 4),
    ("feed speed measured", 5),
    ("quoting rule built", 6),
    ("backtest", 7),
    ("tuned & locked", 8),
    ("held-out test", 9),
)
ROW_GAP = 0.63      # checklist rows, baseline to baseline
CHECKLIST_MID = STAGE_MID - 0.15  # the list's center, a little low: air under the header
BOX = 0.38          # a checkbox's side
BOX_GAP = 0.3       # box to its text
REF_GAP = 0.9       # the widest text to the chapter column
TICK = 0.3          # a check mark's width
TICK_IN = 0.32      # s: one check drawn (they run one after another)


class Checklist(VGroup):
    """checklist(): .boxes, .texts (INK2 until ticked), .refs ("chapter n") and .checks. The checks
    aren't part of the group: they're drawn in one at a time."""


def checklist() -> Checklist:
    """Seven rows centered on the stage: an empty box, what's done, and its chapter, right-aligned."""
    texts = VGroup(*(_text(s, CAPTION_SIZE, INK2) for s, _ in CHECKLIST))
    refs = VGroup(*(_text(f"chapter {n}", NOTE_SIZE, INK2) for _, n in CHECKLIST))
    width = BOX + BOX_GAP + max(t.width for t in texts) + REF_GAP + max(r.width for r in refs)
    x0 = -width / 2
    boxes, checks = VGroup(), VGroup()
    for t, r, mid in zip(texts, refs, _row_mids(len(CHECKLIST), ROW_GAP, CHECKLIST_MID)):
        base = mid - t.cap / 2
        _place(t, x0 + BOX + BOX_GAP, base, align=-1)
        _place(r, x0 + width, base, align=1)
        box = RoundedRectangle(width=BOX, height=BOX, corner_radius=0.06)
        boxes.add(box.set_stroke(INK2, 2.5).set_fill(opacity=0).move_to([x0 + BOX / 2, mid, 0]))
        checks.add(icons.checkmark(TICK).move_to(box.get_center()))
    cl = Checklist(boxes, texts, refs)
    cl.boxes, cl.texts, cl.refs, cl.checks = boxes, texts, refs, checks
    return cl


# ---- 2. the result card --------------------------------------------------------------------------

PANEL_W, PANEL_H = 5.0, 2.9
PANEL_GAP = 0.5     # between the two panels
PAD = 0.42          # panel edge to its heading
HEAD_GAP = 0.42     # heading baseline to the number's cap top
SUB_GAP = 0.34      # number baseline to the subline's cap top
CHECK_W = 0.42      # the H3 check mark: chapter 9's "✓ H3 supported" badge, same size and gap
CHECK_GAP = 0.24
FOOTER_GAP = 0.5    # panels' bottom to the footer's cap top


class Panel(VGroup):
    """panel(): .frame, .heading, .number, .sub (and .check, set by result_card, for H3)."""


def panel(heading: str, number: str, sub: str, cx: float, cy: float) -> Panel:
    """A rounded frame centered on (cx, cy) holding a heading, a big number and a gray subline,
    each centered."""
    frame = RoundedRectangle(width=PANEL_W, height=PANEL_H, corner_radius=0.16)
    frame.set_stroke(AXIS, 2.5).set_fill(opacity=0).move_to([cx, cy, 0])
    head = _text(heading, CAPTION_SIZE, INK, bold=True)
    num = _text(number, TITLE_SIZE, INK, bold=True)
    small = _text(sub, LABEL_SIZE, INK2)
    head_base = cy + PANEL_H / 2 - PAD - head.cap
    num_base = head_base - HEAD_GAP - num.cap
    _place(head, cx, head_base)
    _place(num, cx, num_base)
    _place(small, cx, num_base - SUB_GAP - small.cap)
    p = Panel(frame, head, num, small)
    p.frame, p.heading, p.number, p.sub = frame, head, num, small
    return p


def result_numbers() -> dict:
    """The held-out headline the card shows (data.headline(): 12.9 s feed, conservative fills).
    Raises if the data stop backing the card's two claims."""
    h = data.headline()
    r = {"gain": float(h.loc["tuned", "vs_baseline"]), "gain_ci": float(h.loc["tuned", "vs_baseline_ci95"]),
         "pnl": float(h.loc["tuned", "pnl"]), "pnl_ci": float(h.loc["tuned", "pnl_ci95"]),
         "base": float(h.loc["baseline", "pnl"]), "base_ci": float(h.loc["baseline", "pnl_ci95"]),
         "games": int(h.loc["tuned", "games"])}
    if r["gain"] - r["gain_ci"] <= 0:
        raise ValueError("ch11: the gain's 95% interval touches 0, so H3 is not supported")
    if r["pnl"] >= 0 or r["base"] >= 0:
        raise ValueError("ch11: the card and the closing line describe two losses")
    return r


def result_card() -> SimpleNamespace:
    """left (H3 supported, the gain vs. the baseline, with chapter 9's INK check), right (not yet
    profitable, the tuned rule's profit per game), and footer (the tuned rule's swatch and the
    test's scope). The two panels are built the same way: same frame, sizes, weights and colors.
    The check stays INK, not GAIN green: a green mark on one panel only would make that claim
    the louder one."""
    r = result_numbers()
    cy = STAGE_MID + 0.4
    dx = (PANEL_W + PANEL_GAP) / 2
    # to the cent, as chapter 9 shows the gain: a whole-dollar figure beside the right panel's
    # cents read as a different number
    left = panel("H3 supported", style.money(r["gain"]), "a game vs. the baseline", -dx, cy)
    right = panel("not yet profitable", style.money(r["pnl"]), "a game", dx, cy)
    # the check and the heading are centered together, as one heading row
    check = icons.checkmark(CHECK_W)
    head = left.heading
    head.shift(RIGHT * (CHECK_W + CHECK_GAP) / 2)
    check.move_to([head.get_left()[0] - CHECK_GAP - CHECK_W / 2, _base(head) + head.cap / 2, 0])
    left.check = check
    footer = charts.legend_row([(f"tuned rule · {r['games']} held-out games · conservative fills",
                                 TUNED)])
    note = footer[0][1]
    footer.shift(np.array([-footer.get_center()[0],
                           cy - PANEL_H / 2 - FOOTER_GAP - note.cap - _base(note), 0.0]))
    return SimpleNamespace(left=left, right=right, footer=footer)


# ---- 3. keep in mind -----------------------------------------------------------------------------

CAVEAT_GAP = 0.78   # a row's last baseline to the next row's baseline
REASON_LINE = 0.42  # a reason's second line, baseline to baseline
COL_GAP = 0.75      # the widest caveat to the reasons' column
CAVEAT_PACE = 1.6   # s between rows appearing: time to read one
CAVEAT_HOLD = 5.0   # s after the last row (LIST_HOLD + 1): longer reasons than the other lists


def caveats() -> list[tuple[str, tuple[str, ...]]]:
    """(caveat, its reason in one or two lines), per spec section 6, chapter 11, and
    ProjectSummary.md section 9. The fill reason names the headline profit (conservative fills,
    from data) as the cautious end of the range our two fill rules give."""
    floor = int(data.locked_setting()["min_fills"])
    headline = style.money(result_numbers()["pnl"])
    return [("fills are uncertain", ("the truth is between our two fill rules;",
                                     f"{headline} is the cautious end")),
            ("no real order book", ("the replay only sees trades",)),
            ("one held-out period", ("other seasons could differ",)),
            (f"the {data.FEED_DELAY:g} s delay", ("measured on one night",)),
            (f"the {floor}-fill floor", ("a choice that sets how actively the bot trades",))]


def caveat_rows() -> VGroup:
    """One VGroup(caveat, reason line, ...) per caveat: the caveat in INK, its reason in INK2
    starting on the same baseline (a second line right under the first), in two left-aligned
    columns centered on the stage. A two-line reason wraps rather than widening the table:
    on one line it would run off the stage."""
    rows_text = [(_text(a, CAPTION_SIZE, INK), [_text(s, LABEL_SIZE, INK2) for s in b])
                 for a, b in caveats()]
    main_w = max(a.width for a, _ in rows_text)
    note_w = max(t.width for _, lines in rows_text for t in lines)
    x0 = -(main_w + COL_GAP + note_w) / 2
    rows, base = VGroup(), 0.0
    for a, lines in rows_text:
        _place(a, x0, base, -1)
        for k, t in enumerate(lines):
            _place(t, x0 + main_w + COL_GAP, base - k * REASON_LINE, -1)
        rows.add(VGroup(a, *lines))
        base -= (len(lines) - 1) * REASON_LINE + CAVEAT_GAP
    return rows.shift(UP * (STAGE_MID - rows.get_center()[1]))


# ---- 4. next -------------------------------------------------------------------------------------

DUE = ("Dec", "15")  # the final report's due date: a date, not a result, so it's typed
FUTURE = ("quote differently in lopsided games", "a faster feed", "Kalshi's live order-book feed",
          "proposal items we didn't get to")
PROPOSAL = "Pinnacle, Polymarket, injury news"   # the 4th item's examples
TILE_W, TILE_H, TILE_BAND = 1.7, 1.9, 0.52
LABEL_TILE_GAP = 0.45   # the column heading's baseline to the tile's top edge
FUTURE_GAP = 0.66       # future-work rows, baseline to baseline
FIRST_ROW = 0.8         # heading baseline to the first row's baseline
BULLET = 0.32           # bullet dot to its text
COLUMN_GAP = 1.1        # the report column to the future-work column
FUTURE_PACE = 1.2       # s between future-work rows appearing


class Calendar(VGroup):
    """calendar(): .frame, .band (the line under the month), .rings, .month, .day."""


def calendar(month: str, day: str) -> Calendar:
    """A desk-calendar page: the month in a top band, the day big below it, two binder rings."""
    top, bottom = TILE_H / 2, -TILE_H / 2
    frame = RoundedRectangle(width=TILE_W, height=TILE_H, corner_radius=0.14)
    frame.set_stroke(INK, 3).set_fill(opacity=0)
    band = Line([-TILE_W / 2, top - TILE_BAND, 0], [TILE_W / 2, top - TILE_BAND, 0]).set_stroke(INK, 3)
    rings = VGroup(*(Line([x, top - 0.1, 0], [x, top + 0.14, 0], cap_style=CapStyleType.ROUND)
                     .set_stroke(INK, 5) for x in (-0.45, 0.45)))
    m = _text(month, LABEL_SIZE, INK, bold=True)
    _place(m, 0.0, top - TILE_BAND / 2 - m.cap / 2)
    d = _text(day, TITLE_SIZE, INK, bold=True)
    _place(d, 0.0, (top - TILE_BAND + bottom) / 2 - d.cap / 2)
    c = Calendar(frame, band, rings, m, d)
    c.frame, c.band, c.rings, c.month, c.day = frame, band, rings, m, d
    return c


def report_block() -> VGroup:
    """VGroup(heading "final report due", calendar on the due date), centered on the stage."""
    head = _text("final report due", CAPTION_SIZE, INK, bold=True)
    tile = calendar(*DUE)
    _place(head, 0.0, tile.frame.get_top()[1] + LABEL_TILE_GAP)
    block = VGroup(head, tile)
    block.heading, block.tile = head, tile
    return block.shift(UP * (STAGE_MID - block.get_center()[1]))


def next_stage() -> SimpleNamespace:
    """report (centered, for its own beat), report_at (where it moves: the left column), heading
    ("future work") and rows (VGroup(bullet, text[, the proposal note])) in the right column. The
    two column headings share a baseline."""
    report, report_at = report_block(), report_block()
    heading = _text("future work", CAPTION_SIZE, INK, bold=True)
    texts = [_text(s, CAPTION_SIZE, INK) for s in FUTURE]
    note = _text(PROPOSAL, LABEL_SIZE, INK2)
    right_w = BULLET + max(t.width for t in texts)
    x0 = -(report_at.width + COLUMN_GAP + right_w) / 2
    x1 = x0 + report_at.width + COLUMN_GAP                   # the right column's left edge
    head_base = STAGE_MID + 1.55
    report_at.shift(np.array([x0 - report_at.get_left()[0],
                              head_base - _base(report_at.heading), 0.0]))
    _place(heading, x1, head_base, align=-1)
    rows = VGroup()
    for i, t in enumerate(texts):
        base = head_base - FIRST_ROW - i * FUTURE_GAP
        _place(t, x1 + BULLET, base, align=-1)
        dot = Dot([x1 + 0.06, base + t.cap / 2, 0], radius=0.05, color=INK2)
        rows.add(VGroup(dot, t))
    last = rows[-1][1]
    rows[-1].add(_place(note, last.get_left()[0], _base(last) - 0.5, align=-1))
    return SimpleNamespace(report=report, report_at=report_at, heading=heading, rows=rows)


# ---- 5. the closing line -------------------------------------------------------------------------

ZERO_Y = 1.45       # the bars' zero line
NAME_LIFT = 0.1     # extra air between the bar names and the zero line
TITLE_GAP = 0.42    # the names' top to the chart title's baseline


def closing_line() -> str:
    """Both held-out losses as whole-dollar magnitudes, each named a loss: no double negative,
    and the smaller one can't be read as a profit. The baseline's loss per game, then the
    tuned rule's."""
    r = result_numbers()  # raises unless both are losses
    return (f"Smart quoting turned a {whole_dollars(-r['base'], sign=False)}-a-game loss "
            f"into about a {whole_dollars(-r['pnl'], sign=False)} loss.")


def closing_bars() -> charts.BarChart:
    """The held-out profit per game of the baseline (gray) and the tuned rule (blue), with 95%
    whiskers, plus .title (what, over how many games)."""
    r = result_numbers()
    ch = charts.bars([r["base"], r["pnl"]], ["baseline", "tuned rule"], [BASELINE, TUNED],
                     ci=[r["base_ci"], r["pnl_ci"]], width=7, height=2.9)
    ch.shift(np.array([-ch.zero_line.get_x(), ZERO_Y - ch.zero_line.get_y(), 0.0]))
    ch.labels.shift(UP * NAME_LIFT)  # the names sit tight on the zero line otherwise
    title = _text(f"profit per game, {r['games']} held-out games", LABEL_SIZE, INK2)
    ch.title = _place(title, 0.0, ch.labels.get_top()[1] + TITLE_GAP)
    return ch


# ---- captions ------------------------------------------------------------------------------------

def captions() -> dict[str, str]:
    r = result_numbers()
    return {
        "done": "Where we are: all seven steps are done.",
        "h3": f"H3 is supported: about {whole_dollars(r['gain'], sign=False)} a game better than "
              "the baseline.",
        "profit": f"But the tuned rule isn't profitable yet: it loses "
                  f"{style.money(-r['pnl'], sign=False)} a game.",
        "caveats": "Keep in mind: these numbers come with limits.",
        "report": f"Next: the final report is due {DUE[0]} {DUE[1]}.",
        "future": "Future work: what we'd add or try in a next version.",
        "close": closing_line(),
    }


# ---- the scene -----------------------------------------------------------------------------------

def _paced(rows: VGroup, pace: float) -> LaggedStart:
    """Each row's parts fade in together, one row every `pace` seconds."""
    return LaggedStart(*(AnimationGroup(*(FadeIn(m, shift=RIGHT * 0.12) for m in row),
                                        run_time=ROW_IN) for row in rows),
                       lag_ratio=pace / ROW_IN)


class Ch11Next(ExplainerScene):
    chapter = 11

    def construct(self):
        cap = captions()
        self.open_chapter()

        # 1. Done so far: the rows come in gray, then each check is drawn in turn and its row
        #    turns white. Two Succession traps, checked frame by frame in the draft:
        #    - a non-introducer's mobject is on screen from the Succession's start, so the texts'
        #      color change is safe only because their FadeIn is the first step;
        #    - the ticks are a Succession, not a LaggedStart: a LaggedStart begins every Create
        #      at once, and a round-capped check at 0% shows as a dot in its box.
        cl = checklist()
        rows_in = LaggedStart(*(AnimationGroup(FadeIn(b, shift=RIGHT * 0.12),
                                               FadeIn(t, shift=RIGHT * 0.12),
                                               FadeIn(r, shift=RIGHT * 0.12))
                                for b, t, r in zip(cl.boxes, cl.texts, cl.refs)),
                              lag_ratio=0.18, run_time=1.3)
        ticks = Succession(*(AnimationGroup(Create(c), t.animate.set_color(INK), run_time=TICK_IN)
                             for c, t in zip(cl.checks, cl.texts)))
        self.beat(cap["done"], Succession(rows_in, ticks))
        self.clear_stage()

        # 2. The result card: two equal frames, then H3 (its check drawn last, as in chapter 9) ...
        card = result_card()
        left, right = card.left, card.right
        self.beat(cap["h3"], Succession(
            AnimationGroup(Create(left.frame), Create(right.frame), FadeIn(card.footer),
                           run_time=0.8),
            AnimationGroup(FadeIn(left.heading), FadeIn(left.number, shift=UP * 0.12),
                           FadeIn(left.sub), run_time=0.7),
            Create(left.check, run_time=0.4)))
        # ... then "not yet profitable", built the same way
        self.beat(cap["profit"],
                  AnimationGroup(FadeIn(right.heading), FadeIn(right.number, shift=UP * 0.12),
                                 FadeIn(right.sub), run_time=0.7))
        self.clear_stage()

        # 3. Keep in mind: one caveat at a time, at reading pace
        rows = caveat_rows()
        self.beat(cap["caveats"], _paced(rows, CAVEAT_PACE),
                  hold=max(style.hold_seconds(cap["caveats"]), CAVEAT_HOLD))
        self.clear_stage()

        # 4. Next: the report's due date, which then moves aside for the future work
        nx = next_stage()
        tile = nx.report.tile
        self.beat(cap["report"], Succession(
            AnimationGroup(Create(tile.frame), Create(tile.band), Create(tile.rings), run_time=0.8),
            AnimationGroup(FadeIn(tile.month), FadeIn(tile.day), Write(nx.report.heading),
                           run_time=0.8)))
        self.beat(cap["future"], Succession(
            nx.report.animate(run_time=0.8).move_to(nx.report_at.get_center()),
            FadeIn(nx.heading, run_time=0.5),
            _paced(nx.rows, FUTURE_PACE)),
            hold=max(style.hold_seconds(cap["future"]), LIST_HOLD))
        self.clear_stage()

        # 5. The closing line, over the held-out loss bars: the baseline's bar hangs down, then a
        #    copy of it shrinks into the tuned rule's
        ch = closing_bars()
        gray, blue = ch.bars
        self.beat(cap["close"], Succession(
            AnimationGroup(Create(ch.zero_line), FadeIn(VGroup(ch.title, ch.labels)), run_time=0.5),
            GrowFromEdge(gray, UP, run_time=0.6),
            AnimationGroup(Create(ch.whiskers[0]), FadeIn(ch.value_labels[0]), run_time=0.4),
            TransformFromCopy(gray, blue, introducer=True, run_time=1.0),
            AnimationGroup(Create(ch.whiskers[1]), FadeIn(ch.value_labels[1]), run_time=0.4)),
            hold=max(style.hold_seconds(cap["close"]), LIST_HOLD + 0.5))
        self.close_chapter()


# ---- tests ---------------------------------------------------------------------------------------

def _in_stage(m: Mobject) -> bool:
    return (m.get_left()[0] >= -STAGE_HALF_W - 1e-6 and m.get_right()[0] <= STAGE_HALF_W + 1e-6
            and m.get_bottom()[1] >= STAGE_BOTTOM - 1e-6 and m.get_top()[1] <= STAGE_TOP + 1e-6)


def _overlap(a: Mobject, b: Mobject, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def _texts(*mobs: Mobject) -> list[Text]:
    return [t for m in mobs for t in m.get_family() if isinstance(t, Text)]


def _clashes(texts: list[Text], pad: float = 0.05) -> list[tuple[str, str]]:
    return [(a.text, b.text) for i, a in enumerate(texts) for b in texts[i + 1:] if _overlap(a, b, pad)]


def _hex(color) -> str:
    return color.to_hex().lower()


def _groups() -> dict[str, list[Mobject]]:
    """Every stage group of the chapter, as built for its beats."""
    cl, card, nx, ch = checklist(), result_card(), next_stage(), closing_bars()
    return {"checklist": [cl, cl.checks],
            "card": [card.left, card.left.check, card.right, card.footer],
            "caveats": [caveat_rows()],
            "report": [nx.report],
            "next": [nx.report_at, nx.heading, nx.rows],
            "close": [ch, ch.title]}


def test_whole_dollars():
    """Half-up to whole dollars (as style.money rounds cents), printed by style.money minus ".00"."""
    for x in (46.4437, -2.2191, -48.6628, 0.5, -0.5, 2.5, 0.49, -0.2):
        whole = math.copysign(math.floor(abs(x) + 0.5), x)
        assert whole_dollars(x) == style.money(whole)[:-3], x
        assert whole_dollars(x, sign=False) == style.money(abs(whole), sign=False)[:-3], x
        assert "." not in whole_dollars(x)
    assert whole_dollars(-48.6628, sign=False) == style.money(49, sign=False)[:-3]
    assert whole_dollars(2.5) == style.money(3)[:-3]       # half-up, not Python's half-even
    assert whole_dollars(-0.2) == style.money(0)[:-3]      # no "−" on a zero


def test_numbers_match_spec():
    """The card's numbers are spec section 9's held-out headline (compared as numbers: R9 bans
    money literals), and the card prints them through style.money."""
    r = result_numbers()
    assert (round(r["gain"], 2), round(r["pnl"], 2), round(r["base"], 2)) == (46.44, -2.22, -48.66)
    assert r["games"] == 580 and r["gain"] - r["gain_ci"] > 0        # H3: the interval clears 0
    card = result_card()
    # M4: the gain to the cent, as chapter 9 shows it (not whole dollars beside the right's cents)
    assert card.left.number.original_text == style.money(r["gain"]) == style.money(46.44)
    assert "about " + whole_dollars(r["gain"], sign=False) in captions()["h3"]  # the caption rounds
    assert card.right.number.original_text == style.money(r["pnl"])
    assert str(r["games"]) in card.footer[0][1].original_text
    ch = closing_bars()
    assert [v.original_text for v in ch.value_labels] == [style.money(r["base"]),
                                                         style.money(r["pnl"])]


def test_closing_line():
    """Built from the two losses rounded to whole dollars, as magnitudes: no minus sign, and the
    word "loss" carries the sign, for both amounts (the smaller one can't read as a profit)."""
    r = result_numbers()
    line = closing_line()
    base, tuned = whole_dollars(-r["base"], sign=False), whole_dollars(-r["pnl"], sign=False)
    assert line == f"Smart quoting turned a {base}-a-game loss into about a {tuned} loss."
    assert (int(base[1:]), int(tuned[1:])) == (round(-r["base"]), round(-r["pnl"])) == (49, 2)
    assert line.count(" loss") == 2 and line.endswith(f"{tuned} loss.")
    assert "−" not in line and "-$" not in line and "+" not in line


def test_equal_prominence():
    """The two claims get the same frame, heading size and weight, number size and color."""
    card = result_card()
    a, b = card.left, card.right
    assert (a.frame.width, a.frame.height) == (b.frame.width, b.frame.height)
    for x, y in ((a.heading, b.heading), (a.number, b.number), (a.sub, b.sub)):
        assert abs(x.font_size - y.font_size) < 1e-6 and x.weight == y.weight
        assert _hex(x.get_color()) == _hex(y.get_color())
        assert abs(_base(x) - _base(y)) < 1e-6                  # same baseline
    assert abs(a.frame.get_y() - b.frame.get_y()) < 1e-9
    assert abs(a.frame.get_x() + b.frame.get_x()) < 1e-9         # mirrored about the center


def test_layout():
    """Every group on the stage, no text touching other text, everything inside its frame."""
    for name, mobs in _groups().items():
        for m in mobs:
            assert _in_stage(m), (name, type(m).__name__)
        assert not _clashes(_texts(*mobs)), (name, _clashes(_texts(*mobs)))
    cl = checklist()
    air = style.header(Ch11Next.chapter).get_bottom()[1] - cl.get_top()[1]
    assert air > 0.8, air            # room under the header nav (centered on the stage it was ~0.6)
    for box, check, text in zip(cl.boxes, cl.checks, cl.texts):
        assert box.get_left()[0] < check.get_left()[0] and check.get_right()[0] < box.get_right()[0]
        assert box.get_bottom()[1] < check.get_bottom()[1] and check.get_top()[1] < box.get_top()[1]
        assert not _overlap(box, text, 0.1)
    card = result_card()
    for p in (card.left, card.right):
        inner = VGroup(p.heading, p.number, p.sub)
        assert p.frame.get_left()[0] + 0.3 < inner.get_left()[0]
        assert inner.get_right()[0] < p.frame.get_right()[0] - 0.3
        assert p.frame.get_bottom()[1] + 0.25 < inner.get_bottom()[1]
        assert inner.get_top()[1] < p.frame.get_top()[1] - 0.3
    check = card.left.check
    assert not _overlap(check, card.left.heading, 0.1) and check.get_left()[0] > card.left.frame.get_left()[0] + 0.3
    assert card.footer.get_top()[1] < card.left.frame.get_bottom()[1] - 0.3
    nx = next_stage()
    assert abs(_base(nx.report_at.heading) - _base(nx.heading)) < 1e-6  # column headings line up
    assert nx.report_at.get_right()[0] < nx.heading.get_left()[0] - 0.8
    assert not any(_overlap(nx.report_at, row, 0.3) for row in nx.rows)
    assert np.allclose(nx.report.get_center()[1], STAGE_MID)


def _visible_colors(m: Mobject) -> set[str]:
    """The stroke and fill colors that actually show (nonzero width / opacity) anywhere in m."""
    out: set[str] = set()
    for f in m.family_members_with_points():
        if not isinstance(f, VMobject):
            continue
        if f.get_stroke_width() > 0 and f.get_stroke_opacity() > 0:
            out.add(_hex(f.get_stroke_color()))
        if f.get_fill_opacity() > 0:
            out.add(_hex(f.get_fill_color()))
    return out


def test_colors():
    """Text is INK or INK2; no GAIN green (the H3 check is INK, as in chapter 9), no yellow
    (model) or orange (first guesses) anywhere; the tuned rule's blue only on its swatch and
    bar, the baseline's gray on its bar."""
    groups = _groups()
    for name, mobs in groups.items():
        for t in _texts(*mobs):
            assert _hex(t.get_color()) in {INK, INK2}, (name, t.text)
    colors: dict[str, set[str]] = {}
    for name, mobs in groups.items():
        for m in mobs:
            for c in _visible_colors(m):
                colors.setdefault(c, set()).add(name)
    assert MODEL.lower() not in colors and ORIGINAL.lower() not in colors
    assert GAIN.lower() not in colors
    assert _hex(result_card().left.check.get_stroke_color()) == INK
    assert colors.get(TUNED.lower()) == {"card", "close"}


def test_checklist_chapters():
    """Seven steps, each pointing at the chapter that shows it: chapters 3 to 9, in order."""
    numbers = [n for _, n in CHECKLIST]
    assert len(CHECKLIST) == 7 and numbers == list(range(3, 10))
    assert all(0 <= n < len(CHAPTERS) for n in numbers)
    cl = checklist()
    assert [r.original_text for r in cl.refs] == [f"chapter {n}" for n in numbers]
    assert all(_hex(t.get_color()) == INK2 for t in cl.texts)   # gray until ticked


def test_caveats_from_data():
    """The delay, the fill floor and the headline profit come from data, not typed. The fill
    caveat names the headline as the cautious end of the two fill rules' range, and the floor's
    reason says what it does (ProjectSummary section 9)."""
    cav = caveats()
    assert len(cav) == 5 and all(1 <= len(why) <= 2 for _, why in cav)
    text = " ".join(a + " " + " ".join(why) for a, why in cav)
    assert f"{data.FEED_DELAY:g} s" in text and f"{data.locked_setting()['min_fills']}-fill" in text
    assert data.FEED_DELAY == 12.9 and data.locked_setting()["min_fills"] == 15
    fills = " ".join(cav[0][1])
    assert cav[0][0] == "fills are uncertain" and "between our two fill rules" in fills
    assert f"{style.money(result_numbers()['pnl'])} is the cautious end" in fills
    assert style.money(result_numbers()["pnl"]) == result_card().right.number.original_text
    assert "how actively the bot trades" in " ".join(cav[4][1])
    rows = caveat_rows()
    assert [len(r) for r in rows] == [1 + len(why) for _, why in cav]
    first = rows[0]                                  # a two-line reason: lines stacked, left-aligned
    assert abs(first[1].get_left()[0] - first[2].get_left()[0]) < 1e-6
    assert abs(_base(first[1]) - _base(first[2]) - REASON_LINE) < 1e-6
    assert abs(_base(first[0]) - _base(first[1])) < 1e-6   # the reason starts on the caveat's baseline


def test_captions_fit():
    """Every caption fits on one line: a wrap would strand a word or two on line 2."""
    for key, text in captions().items():
        assert len(style.caption(text)) == 1, key


TESTS = [test_whole_dollars, test_numbers_match_spec, test_closing_line, test_equal_prominence,
         test_layout, test_colors, test_checklist_chapters, test_caveats_from_data, test_captions_fit]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch11_next): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
