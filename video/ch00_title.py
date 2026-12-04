"""Chapter 0: title and road map (~30 s).

The project's title and its question. Then the video's road map: the five stops on a path, one
tick per chapter. It unfolds out of the header's stop list and folds back into it, so the header
reads as the map, shrunk. Last, where the project stands: our model only ties Kalshi's price, but
our quoting rule cut a simple market maker's losses by about 95% in the final (held-out) test,
which is done.

Render:      uv run --group video python video/render.py --chapters 0 --quality draft --stills
Unit tests:  uv run --group video python video/ch00_title.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import style  # noqa: E402  (imports style before manim)
import charts  # noqa: E402
import data  # noqa: E402
from chapters import CHAPTERS, STOPS  # noqa: E402
from scene import ExplainerScene  # noqa: E402
from style import (AXIS, BASELINE, BG, CAPTION_SIZE, INK, INK2, LABEL_SIZE, MARKET,  # noqa: E402
                   MODEL, NOTE_SIZE, STAGE_BOTTOM, STAGE_HALF_W, STAGE_TOP, TITLE_SIZE, TUNED)
from manim import (DOWN, RIGHT, UP, AnimationGroup, Circle, Create, DashedLine, Dot,  # noqa: E402
                   FadeIn, FadeOut, GrowFromCenter, GrowFromEdge, LaggedStart, Line,
                   ReplacementTransform, Succession, Text, TransformFromCopy, VGroup, Write, linear)

STAGE_MID = (STAGE_TOP + STAGE_BOTTOM) / 2   # 0.435: the stage's vertical center

TITLE_LINES = ("Market Making", "on Kalshi NBA Markets")
BYLINE = "ECE 473 · Angel Chang Liu · Arjav Akkole · Bryan Martinez"
QUESTION_LINES = ("Can a basketball model help", "a market maker on Kalshi?")

# road map: the stops sit on a horizontal path; each stop's chapters are small numbered ticks
# under it, this chapter's in INK and the rest in INK2
ROAD_Y = 0.52        # the path
STOP_GAP = 2.75      # between stop centers
STOP_LIFT = 0.42     # path to the stop names' baseline
DOT_R = 0.12         # the stop rings
TICK_TOP = 0.32      # path to the top of the ticks
TICK_LEN = 0.22
TICK_GAP = 0.42      # between neighboring ticks: "9" and "10" must not read as "910"
NUMBER_GAP = 0.12    # tick bottom to the top of its chapter number
UNDERLINE_GAP = 0.08  # header stop's baseline to the brief underline under it

# loss bars: vertical air at the top of the chart (title, then category names, then zero line)
ZERO_Y = 1.45        # the zero line
NAME_LIFT = 0.1      # extra air between the category names and the zero line (charts.GAP + this)
TITLE_GAP = 0.42     # category names' top to the chart title's baseline

CAPTIONS = {
    "question": "The question behind the whole project.",
    "road": "Five stops; each tick is one chapter.",
    "fold": "Up top, bold marks where we are.",
    "tie": "Where we are now: our model only ties Kalshi's price.",  # spec §2's wording
    # two sentences, and the wrap breaks exactly between them (test_captions_fit)
    "cut": "But our rule cut a simple market maker's losses by about {share}. "
           "The final test is done.",
}


# ---- text placed by its baseline, so a row of labels lines up whatever their descenders ------

def _text(s: str, size: float = LABEL_SIZE, color: str = INK, bold: bool = False) -> Text:
    """style.label, plus .base_dy (its baseline's height above its bottom) and .cap (cap height)."""
    t = style.label(s, size, color, bold)
    ref = style.label("H" + s, size, color, bold)  # an 'H' sits on the baseline, one cap tall
    t.base_dy = ref[0].get_bottom()[1] - min(g.get_bottom()[1] for g in ref[1:])
    t.cap = ref[0].height
    return t


def _place(t: Text, x: float, base_y: float, align: int = 0) -> Text:
    """Move t so its baseline is at base_y and its left (-1), center (0) or right (1) is at x."""
    edge = t.get_left()[0] if align < 0 else t.get_right()[0] if align > 0 else t.get_center()[0]
    t.shift(np.array([x - edge, base_y - (t.get_bottom()[1] + t.base_dy), 0.0]))
    return t


# ---- title and question ----------------------------------------------------------------------

def title_block() -> VGroup:
    """VGroup(title lines, byline), centered on the stage."""
    lines = VGroup(*(style.label(s, TITLE_SIZE, INK, bold=True) for s in TITLE_LINES))
    lines.arrange(DOWN, buff=0.25)  # the title card's line spacing (scene.title_card)
    byline = style.label(BYLINE, LABEL_SIZE, INK2)
    return VGroup(lines, byline).arrange(DOWN, buff=0.6).move_to([0, STAGE_MID + 0.1, 0])


def question() -> VGroup:
    """The project's question in two lines, centered on the stage."""
    lines = VGroup(*(style.label(s, TITLE_SIZE, INK) for s in QUESTION_LINES))
    return lines.arrange(DOWN, buff=0.25).move_to([0, STAGE_MID + 0.1, 0])


# ---- road map --------------------------------------------------------------------------------

def chapters_by_stop() -> list[list[int]]:
    """The chapter numbers under each of STOPS, in order."""
    return [[c.number for c in CHAPTERS if c.stop == stop] for stop in STOPS]


class RoadMap(VGroup):
    """road_map(): .path, .dots (one ring per stop), .labels (stop names), .ticks (one VGroup
    per stop of VGroup(tick, chapter number), one per chapter)."""


def road_map(current: int = 0) -> RoadMap:
    """The five stops as rings on a horizontal path, names above, one numbered tick per chapter
    below; chapter `current`'s tick is INK, the others INK2."""
    n = len(STOPS)
    xs = [(i - (n - 1) / 2) * STOP_GAP for i in range(n)]
    path = Line([xs[0], ROAD_Y, 0], [xs[-1], ROAD_Y, 0], color=INK2, stroke_width=3)
    dots = VGroup(*(Circle(radius=DOT_R).set_stroke(INK, 3).set_fill(BG, 1).move_to([x, ROAD_Y, 0])
                    for x in xs))
    labels = VGroup(*(_place(_text(stop, CAPTION_SIZE, INK, bold=True), x, ROAD_Y + STOP_LIFT)
                      for stop, x in zip(STOPS, xs)))
    ticks = VGroup()
    top = ROAD_Y - TICK_TOP
    for x, chs in zip(xs, chapters_by_stop()):
        row = VGroup()
        for k, ch in enumerate(chs):
            tx = x + (k - (len(chs) - 1) / 2) * TICK_GAP
            color = INK if ch == current else INK2
            # plain (butt) caps: a round-capped tick would show as a dot before Create draws it
            tick = Line([tx, top, 0], [tx, top - TICK_LEN, 0], color=color, stroke_width=3)
            number = style.label(str(ch), NOTE_SIZE, color)
            number.next_to(tick, DOWN, buff=NUMBER_GAP).set_x(tx)
            row.add(VGroup(tick, number))
        ticks.add(row)
    rm = RoadMap(path, dots, labels, ticks)
    rm.path, rm.dots, rm.labels, rm.ticks = path, dots, labels, ticks
    return rm


def fold_into(road: RoadMap, stops: VGroup) -> list:
    """Animations that shrink the road map up onto the header's stop list `stops`: each stop name
    morphs into its header twin while the path, rings and ticks shrink along and fade out."""
    rest = VGroup(road.path, road.dots, road.ticks)
    xs = [d.get_x() for d in road.dots]
    s = (stops[-1].get_x() - stops[0].get_x()) / (xs[-1] - xs[0])  # map width -> header width
    anchor = np.array([(xs[0] + xs[-1]) / 2, ROAD_Y, 0.0])          # the path's middle ...
    lift = np.mean([lab.get_y() for lab in road.labels]) - ROAD_Y
    landing = np.array([(stops[0].get_x() + stops[-1].get_x()) / 2,  # ... lands under the names
                        np.mean([t.get_y() for t in stops]) - s * lift, 0.0])
    return [ReplacementTransform(road.labels, stops),
            FadeOut(rest, target_position=landing + s * (rest.get_center() - anchor), scale=s)]


def stop_underline(stops: VGroup, current: int = 0) -> Line:
    """A short INK underline just below chapter `current`'s stop (the bold one) in the header's
    stop list `stops`. It points the eye at where we are; the header itself never moves."""
    stop = next(c.stop for c in CHAPTERS if c.number == current)
    t = stops[list(STOPS).index(stop)]
    y = t[0].get_bottom()[1] - UNDERLINE_GAP  # the first glyph is a capital, on the baseline
    return Line([t.get_left()[0], y, 0], [t.get_right()[0], y, 0], color=INK, stroke_width=3)


# ---- where we are now ------------------------------------------------------------------------

class TiePlot(VGroup):
    """tie_plot(): .names, .tracks, .dots ([0] Kalshi, [1] our model), .link, .note."""


def tie_plot() -> TiePlot:
    """Kalshi's price and our model as dots on two tracks, 'better at predicting who wins' to
    the right. Both dots sit at the same spot: a tie. A sketch of the 799-game comparison
    (chapter 4), so it carries no numbers."""
    x0, x1, xd = 0.0, 6.8, 4.7   # track ends, and where both dots sit
    ys = (0.48, -0.48)
    names, tracks, dots = VGroup(), VGroup(), VGroup()
    for (name, color), y in zip((("Kalshi's price", MARKET), ("our model", MODEL)), ys):
        t = _text(name)
        names.add(_place(t, x0 - 0.35, y - t.cap / 2, align=1))
        tracks.add(Line([x0, y, 0], [x1, y, 0], color=AXIS, stroke_width=3))
        dots.add(Dot([xd, y, 0], radius=0.14, color=color).set_stroke(BG, 4))  # ringed, as ci_line
    link = DashedLine([xd, ys[0] - 0.22, 0], [xd, ys[1] + 0.22, 0], color=INK2, stroke_width=2,
                      dash_length=0.06)
    note = _text("better at predicting who wins →", LABEL_SIZE, INK2)
    _place(note, x1, ys[1] - 0.62 - note.cap, align=1)
    tp = TiePlot(tracks, names, link, dots, note)
    tp.names, tp.tracks, tp.dots, tp.link, tp.note = names, tracks, dots, link, note
    tp.slide = xd - x0  # how far each dot slides in along its track
    tp.move_to([0, STAGE_MID + 0.1, 0])
    return tp


def headline_share() -> float:
    """The share of the simple market maker's (baseline's) held-out loss that our quoting rule
    removed: (tuned − baseline) / −baseline, profit per game at the 12.9 s feed delay."""
    h = data.headline()
    return float(h.loc["tuned", "vs_baseline"] / -h.loc["baseline", "pnl"])


def loss_bars() -> charts.BarChart:
    """The held-out profit per game of the simple market maker (gray) and our quoting rule
    (blue), with 95% whiskers (style guide: uncertainty plus the number of games), plus .title
    (what, and over how many games), .was (a dashed INK2 guide at the gray bar's depth, carried
    under the blue bar: where that loss used to reach) and .share ("about 95% smaller loss", in
    the empty space the cut left under the blue bar)."""
    h = data.headline()
    rows = ["baseline", "tuned"]
    ch = charts.bars([float(h.loc[r, "pnl"]) for r in rows],
                     ["simple market maker", "our quoting rule"], [BASELINE, TUNED],
                     ci=[float(h.loc[r, "pnl_ci95"]) for r in rows], width=7, height=2.9)
    ch.shift(np.array([-ch.zero_line.get_x(), ZERO_Y - ch.zero_line.get_y(), 0.0]))
    ch.labels.shift(UP * NAME_LIFT)  # the names sat tight on the zero line
    gray, blue = ch.bars
    depth = gray.get_bottom()[1]
    ch.was = DashedLine([gray.get_right()[0] + 0.12, depth, 0], [blue.get_right()[0], depth, 0],
                        color=INK2, stroke_width=2, dash_length=0.08)
    share = _text(f"about {style.pct(headline_share())} smaller loss", LABEL_SIZE, INK)
    room = (ch.value_labels[1].get_bottom()[1] + depth) / 2  # between the blue value and the guide
    ch.share = _place(share, blue.get_x(), room - share.cap / 2)
    games = int(h.loc["tuned", "games"])
    title = _text(f"profit per game in the final test ({games} held-out games)", LABEL_SIZE, INK2)
    ch.title = _place(title, 0.0, ch.labels.get_top()[1] + TITLE_GAP)
    return ch


# ---- the scene -------------------------------------------------------------------------------

class Ch00Title(ExplainerScene):
    chapter = 0

    def construct(self):
        self.open_chapter()

        # 1. the title
        title = title_block()
        self.beat(None, LaggedStart(Write(title[0], run_time=1.4),
                                    FadeIn(title[1], shift=UP * 0.15, run_time=0.6),
                                    lag_ratio=0.8), hold=1.2)

        # 2. the question
        ask = question()
        self.beat(CAPTIONS["question"],
                  Succession(FadeOut(title, shift=UP * 0.3, run_time=0.5),
                             Write(ask, run_time=1.2)))

        # 3. the road map unfolds out of the header's stop list (a stand-in copy takes the
        #    header's place, so the stops are never on screen twice) ...
        road = road_map(self.chapter)
        header_stops = self._chrome[1]  # scene.py keeps [chapter title, stops, hairline]
        if [t.original_text for t in header_stops] != list(STOPS):
            raise RuntimeError("ch00: scene.py's header layout changed; _chrome[1] is not the stops")
        stand_in = header_stops.copy()
        self.remove(header_stops)
        ticks = [t for row in road.ticks for t in row]  # VGroup(tick, number), chapter order
        self.beat(CAPTIONS["road"],
                  Succession(AnimationGroup(FadeOut(ask, shift=UP * 0.3, run_time=0.5),
                                            ReplacementTransform(stand_in, road.labels,
                                                                 run_time=1.3)),
                             # the path draws left to right; each ring pops as the path reaches it
                             AnimationGroup(Create(road.path, rate_func=linear, run_time=0.8),
                                            LaggedStart(*(GrowFromCenter(d, run_time=0.25)
                                                          for d in road.dots), lag_ratio=0.8)),
                             LaggedStart(*(AnimationGroup(Create(t[0]), FadeIn(t[1]))
                                           for t in ticks), lag_ratio=0.35, run_time=1.0)))

        # ... and folds back into it: the header is the map, shrunk. Then a short underline
        # draws under the bold stop, so the eye goes up there (it fades in the next beat)
        landed = style.header(self.chapter)[1]
        mark = stop_underline(landed, self.chapter)
        self.beat(CAPTIONS["fold"],
                  Succession(AnimationGroup(*fold_into(road, landed), run_time=1.3),
                             Create(mark, run_time=0.4)))
        self.remove(landed)  # the real header stops take back their place (they look the same)
        self.add(header_stops)

        # 4. where we are now: the model ties Kalshi ...
        tie = tie_plot()
        self.beat(CAPTIONS["tie"],
                  Succession(AnimationGroup(FadeOut(mark),
                                            FadeIn(VGroup(tie.tracks, tie.names, tie.note)),
                                            run_time=0.4),
                             LaggedStart(*(FadeIn(d, shift=RIGHT * tie.slide) for d in tie.dots),
                                         lag_ratio=0.4, run_time=1.0),
                             Create(tie.link, run_time=0.3)))

        # ... but the quoting rule cut a simple market maker's losses by about 95%
        chart = loss_bars()
        bar, ours = chart.bars
        self.beat(CAPTIONS["cut"].format(share=style.pct(headline_share())),
                  Succession(FadeOut(tie, run_time=0.4),  # clear the stage, then build
                             AnimationGroup(Create(chart.zero_line),
                                            FadeIn(VGroup(chart.title, chart.labels)),
                                            run_time=0.5),
                             GrowFromEdge(bar, UP, run_time=0.6),
                             AnimationGroup(Create(chart.whiskers[0]),
                                            FadeIn(chart.value_labels[0]), run_time=0.4),
                             AnimationGroup(TransformFromCopy(bar, ours, introducer=True),
                                            Create(chart.was), run_time=1.0),
                             AnimationGroup(Create(chart.whiskers[1]),
                                            FadeIn(VGroup(chart.value_labels[1], chart.share)),
                                            run_time=0.4)))

        self.close_chapter()


# ---- tests -----------------------------------------------------------------------------------

def _in_stage(m) -> bool:
    return (m.get_left()[0] >= -STAGE_HALF_W and m.get_right()[0] <= STAGE_HALF_W
            and m.get_bottom()[1] >= STAGE_BOTTOM and m.get_top()[1] <= STAGE_TOP)


def _overlap(a, b, pad: float = 0.05) -> bool:
    return (a.get_left()[0] < b.get_right()[0] + pad and b.get_left()[0] < a.get_right()[0] + pad
            and a.get_bottom()[1] < b.get_top()[1] + pad and b.get_bottom()[1] < a.get_top()[1] + pad)


def test_road_map_ticks():
    rm = road_map(current=0)
    counts = [len(row) for row in rm.ticks]
    assert counts == [sum(c.stop == s for c in CHAPTERS) for s in STOPS] == [3, 4, 2, 2, 1]
    assert sum(counts) == len(CHAPTERS) == 12
    assert [t.original_text for t in rm.labels] == list(STOPS)
    pairs = [p for row in rm.ticks for p in row]
    assert [p[1].original_text for p in pairs] == [str(c.number) for c in CHAPTERS]
    assert [p[0].get_stroke_color().to_hex().lower() for p in pairs] == [INK] + [INK2] * 11
    for row, dot in zip(rm.ticks, rm.dots):  # each stop's ticks are centered under it
        marks = VGroup(*(p[0] for p in row))
        assert abs(marks.get_x() - dot.get_x()) < 1e-6 and row.get_top()[1] < dot.get_bottom()[1]
    numbers = [p[1] for p in pairs]  # chapter numbers never touch
    assert not any(_overlap(a, b, 0.05) for a, b in zip(numbers, numbers[1:]))


def test_road_map_layout():
    rm = road_map()
    assert _in_stage(rm)
    bases = [lab[0].get_bottom()[1] for lab in rm.labels]  # each name starts with a capital
    assert max(bases) - min(bases) < 0.02, bases            # one baseline, "Testing" included
    assert not any(_overlap(a, b, 0.4) for a, b in zip(rm.labels, rm.labels[1:]))
    assert all(lab.get_bottom()[1] > rm.dots[0].get_top()[1] + 0.05 for lab in rm.labels)


def test_fold_matches_header():
    """Each stop name morphs glyph by glyph into its header twin, and lands in the header."""
    rm, stops = road_map(), style.header(0)[1]
    for lab, top in zip(rm.labels, stops):
        assert lab.original_text == top.original_text and len(lab) == len(top)
    fold = fold_into(rm, stops)
    assert fold[0].target_mobject is stops and style.in_safe_area(stops)


def test_stop_underline():
    """The underline sits just under the bold stop, as wide as it, above the stage, in the safe
    area, and clear of the neighboring stops."""
    stops = style.header(0)[1]
    goal = stops[list(STOPS).index("Goal")]
    mark = stop_underline(stops, 0)
    assert abs(mark.get_left()[0] - goal.get_left()[0]) < 1e-6
    assert abs(mark.get_right()[0] - goal.get_right()[0]) < 1e-6
    assert STAGE_TOP < mark.get_y() < goal.get_bottom()[1] and style.in_safe_area(mark)
    assert not any(_overlap(mark, t, 0.05) for t in stops if t is not goal)
    assert mark.get_stroke_color().to_hex().lower() == INK


def test_stage_layout():
    ch = loss_bars()
    for m in (title_block(), question(), road_map(), tie_plot(), ch, ch.title, ch.share):
        assert _in_stage(m), type(m).__name__
    tp = tie_plot()
    assert abs(tp.dots[0].get_x() - tp.dots[1].get_x()) < 1e-9  # a tie
    assert not any(_overlap(ch.share, m) for m in (*ch.bars, *ch.whiskers, *ch.value_labels,
                                                   *ch.labels, ch.was))
    assert ch.share.get_top()[1] < ch.value_labels[1].get_bottom()[1] - 0.3
    assert not any(_overlap(ch.was, m, 0.0) for m in (*ch.value_labels, *ch.whiskers))
    assert abs(ch.was.get_y() - ch.bars[0].get_bottom()[1]) < 1e-6  # at the gray bar's depth
    # air at the top of the chart: title, then names, then the zero line
    assert ch.labels.get_bottom()[1] - ch.zero_line.get_y() > 0.2
    assert ch.title.get_bottom()[1] - ch.labels.get_top()[1] > 0.3
    for w, v in zip(ch.whiskers, ch.value_labels):  # each value prints past its whisker
        assert v.get_top()[1] < w.get_bottom()[1]
    assert ch.share.original_text.endswith("smaller loss")  # a noun, so it stands alone


def test_headline_numbers():
    """The chapter's numbers match spec section 9 (compared as numbers: R9 bans money literals)."""
    h = data.headline()
    share = headline_share()
    assert abs(share - 0.954) < 0.001 and style.pct(share) == "95%"
    assert int(h.loc["tuned", "games"]) == 580
    assert round(float(h.loc["tuned", "pnl"]), 2) == -2.22
    assert round(float(h.loc["baseline", "pnl"]), 2) == -48.66
    ch = loss_bars()  # the bars print exactly these, through style.money
    assert [v.original_text for v in ch.value_labels] == [
        style.money(h.loc["baseline", "pnl"]), style.money(h.loc["tuned", "pnl"])]
    unit = ch.bars[0].height / -h.loc["baseline", "pnl"]  # whiskers span ± the saved 95% CI
    assert len(ch.whiskers) == 2 and all(len(w) == 3 for w in ch.whiskers)
    for w, row in zip(ch.whiskers, ("baseline", "tuned")):
        assert abs(w[0].height - 2 * h.loc[row, "pnl_ci95"] * unit) < 0.01, row


def test_captions_fit():
    """Every caption fits on one line, except "cut": two sentences, one per line (a wrap
    anywhere else would strand a word or two)."""
    for key, text in CAPTIONS.items():
        text = text.format(share=style.pct(headline_share())) if "{share}" in text else text
        lines = [ln.original_text for ln in style.caption(text)]
        if key == "cut":
            assert lines == [text[:text.index(". ") + 1], "The final test is done."], lines
        else:
            assert len(lines) == 1, key


TESTS = [test_road_map_ticks, test_road_map_layout, test_fold_matches_header, test_stop_underline,
         test_stage_layout, test_headline_numbers, test_captions_fit]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (ch00_title): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
