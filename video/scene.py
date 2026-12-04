"""ExplainerScene: the base class of every chapter scene.

A chapter scene sets `chapter = n`, then runs open_chapter(), one beat() per caption, and
close_chapter():

    class Ch03Model(ExplainerScene):
        chapter = 3

        def construct(self):
            self.open_chapter()                  # title card, then the header and hairline
            self.beat("A caption the viewer reads.", Create(chart), run_time=1.5)
            self.beat(None, FadeIn(note))        # no caption: the band clears, 0.5 s hold
            self.clear_stage(chart)              # fade out the rest of the stage, keep the chart
            self.close_chapter()                 # fade out, 1 s pause, write the caption log

beat() is the only way to put up a caption. After its animations it checks that every top-level
mobject is in the safe area (a ValueError names the chapter, beat and mobject), saves a still
when stills are on, then holds the caption for style.hold_seconds(text). The caption log's
times add up the run times played, so Manim's partial-movie cache can't skew them.

Environment (render.py sets both):
  VIDEO_STILLS=1   save VIDEO_OUT/stills/ch<nn>_b<kk>.png after each beat (b00 = the title card)
  VIDEO_OUT        output root for captions/ and stills/ (default video/out)

Run the unit tests:  uv run --group video python video/scene.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import json  # noqa: E402
import os  # noqa: E402

from PIL import Image  # noqa: E402

from style import (AXIS, BG, HAIRLINE_Y, INK, INK2, MARGIN, STAGE_HALF_W,  # noqa: E402
                   TITLE_SIZE, caption, header, hold_seconds, in_safe_area, label)
from chapters import CHAPTERS, OUT, get  # noqa: E402
from manim import (DOWN, ORIGIN, RIGHT, Animation, Create, FadeIn, FadeOut, Line,  # noqa: E402
                   ManimColor, Mobject, Scene, Square, Text, Transform, ValueTracker, VGroup,
                   Write, config, smooth, squish_rate_func)

NUMBER_SIZE = 120   # the big chapter number on the title card
TITLE_MAX_W = 11.0  # title card lines wrap past this width (units)
CARD_SECONDS = 2.5  # the title card's time on screen before it shrinks into the header
CAPTION_OUT = 0.25  # a beat fades the old caption out over this many seconds,
CAPTION_IN = 0.35   # then fades the new one in
QUIET_HOLD = 0.5    # default hold for a beat without a caption
END_PAUSE = 1.0     # empty frame at the end of each chapter


def _title_line(s: str) -> Text:
    return label(s, TITLE_SIZE, INK, bold=True)


def _title_lines(title: str) -> list[str]:
    """One line if it fits TITLE_MAX_W. Else two: after a colon or before "and" when both halves
    fit, otherwise where the wider half is narrowest."""
    if _title_line(title).width <= TITLE_MAX_W:
        return [title]
    words = title.split()
    splits = [(" ".join(words[:i]), " ".join(words[i:])) for i in range(1, len(words))]
    widest = {s: max(_title_line(s[0]).width, _title_line(s[1]).width) for s in splits}
    natural = [s for s in splits if (s[0].endswith(":") or s[1].startswith("and "))
               and widest[s] <= TITLE_MAX_W]
    return list(natural[0] if natural else min(splits, key=lambda s: widest[s]))


def title_card(n: int) -> VGroup:
    """VGroup(number, title lines): the chapter number, big and gray, over its title."""
    number = label(str(n), NUMBER_SIZE, INK2, bold=True)
    title = VGroup(*(_title_line(s) for s in _title_lines(get(n).title))).arrange(DOWN, buff=0.25)
    return VGroup(number, title).arrange(DOWN, buff=0.5).move_to(ORIGIN)


def _glyphs(m: Mobject) -> list[Mobject]:
    """The glyphs of every Text inside m, in reading order."""
    return [g for t in m.get_family() if isinstance(t, Text) for g in t.submobjects]


def hairline() -> Line:
    """The rule between the stage and the caption band."""
    return Line([-STAGE_HALF_W, HAIRLINE_Y, 0], [STAGE_HALF_W, HAIRLINE_Y, 0],
                color=AXIS, stroke_width=2)


def describe(m: Mobject) -> str:
    """The class name, then the mobject's first text, or its own name if it was given one."""
    kind = type(m).__name__
    texts = (getattr(f, "original_text", None) for f in m.get_family())
    tag = next((t for t in texts if isinstance(t, str) and t.strip()), None)
    if tag is None and m.name != kind:
        tag = m.name
    if not tag:
        return kind
    tag = " ".join(tag.split())
    if len(tag) > 30:
        tag = tag[:29] + "…"
    return f"{kind} {tag!r}"


def outside_safe_area(mobjects: list[Mobject]) -> list[Mobject]:
    """The mobjects not in the safe area. ValueTrackers are skipped: their point is a number."""
    return [m for m in mobjects if not isinstance(m, ValueTracker) and not in_safe_area(m)]


def _stage_parts(mobjects: list[Mobject], spared: set[int]) -> list[Mobject]:
    """What clear_stage fades: each mobject not spared, opening up groups that hold a spared one."""
    parts: list[Mobject] = []
    for m in mobjects:
        if id(m) in spared or isinstance(m, ValueTracker):
            continue
        if any(id(f) in spared for f in m.get_family()):
            parts += _stage_parts(m.submobjects, spared)
        else:
            parts.append(m)
    return parts


class ExplainerScene(Scene):
    """Base class of the chapter scenes. Subclasses set the class attribute `chapter = n`."""

    chapter: int

    def setup(self) -> None:
        super().setup()
        if not isinstance(getattr(self, "chapter", None), int):
            raise TypeError(f"{type(self).__name__} needs a class attribute `chapter = <n>`")
        self.camera.background_color = ManimColor(BG)
        self._out = Path(os.environ.get("VIDEO_OUT") or OUT)
        self._stills = os.environ.get("VIDEO_STILLS") == "1"
        self._clock = 0.0                    # seconds into the clip, summed from run times
        self._beats: list[dict] = []         # the caption log
        self._caption: VGroup | None = None
        self._caption_text: str | None = None
        self._chrome: list[Mobject] = []     # the header and hairline
        self._log_path().unlink(missing_ok=True)  # a failed render must not leave an old log
        if self._stills:
            for old in (self._out / "stills").glob(f"ch{self.chapter:02d}_b*.png"):
                old.unlink()

    def play(self, *args, **kwargs) -> None:
        super().play(*args, **kwargs)
        self._clock += self.duration  # this play's run time, even when Manim used its cache

    def open_chapter(self) -> None:
        """The title card for ~2.5 s; then it shrinks into the header as the hairline draws in."""
        card = title_card(self.chapter)
        number, title = card
        self.play(FadeIn(number), Write(title), run_time=1.0)
        self._inspect(0)
        self.wait(CARD_SECONDS - 1.0)
        top, line = header(self.chapter), hairline()
        src, dst = _glyphs(card), _glyphs(top[0])
        k = len(str(self.chapter))  # the header adds a "·" after the number
        if len(dst) == len(src) + 1:  # each letter flies to the same letter in the header
            dot = dst[k].copy().scale(0.1).next_to(number, RIGHT, buff=0).set_opacity(0)
            moving, target = VGroup(*src[:k], dot, *src[k:]), VGroup(*dst)
        else:  # the glyphs don't line up (a ligature, say): morph the card as a whole
            moving, target = card, top[0]
        self.remove(number, title)
        self.play(Transform(moving, target), FadeIn(top[1]), Create(line), run_time=1.2)
        self.remove(moving)
        self.add(top[0])  # looks identical to where the glyphs landed
        self._chrome = [*top, line]

    def beat(self, text: str | None, *animations, run_time: float | None = None,
             hold: float | None = None) -> None:
        """Swap the caption to `text` while playing `animations` (None clears the caption; the
        current text keeps it up), check the safe area, save a still, then hold for `hold` s:
        by default hold_seconds(text), or 0.5 s without a caption. `run_time` applies to
        `animations`, not to the caption fade."""
        k = len(self._beats) + 1
        start = self._clock
        anims = self.compile_animations(*animations,
                                        **({} if run_time is None else {"run_time": run_time}))
        if text != self._caption_text:
            anims += self._swap_caption(text, k)
        if anims:
            self.play(*anims)
        anim = self._clock - start
        self._inspect(k)
        if hold is None:
            hold = QUIET_HOLD if text is None else hold_seconds(text)
        if hold > 0:
            self.wait(hold)
        self._beats.append({"t": round(start, 3), "text": text, "hold": round(hold, 3),
                            "anim": round(anim, 3)})

    def clear_stage(self, *keep: Mobject, run_time: float = 0.6) -> None:
        """Fade out everything except the header, hairline, caption and `keep`."""
        spared = {id(m) for m in (*self._chrome, self._caption, *keep) if m is not None}
        gone = _stage_parts(self.mobjects, spared)
        if gone:
            self.play(*(FadeOut(m) for m in gone), run_time=run_time)

    def close_chapter(self) -> None:
        """Fade everything out (stage, caption, header), pause 1 s, write the caption log."""
        shown = [m for m in self.mobjects if not isinstance(m, ValueTracker)]
        if shown:
            self.play(*(FadeOut(m) for m in shown), run_time=0.8)
        self._caption = self._caption_text = None
        self._chrome = []
        self.wait(END_PAUSE)
        log = {"chapter": self.chapter, "beats": self._beats, "duration": round(self._clock, 3)}
        path = self._log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def _swap_caption(self, text: str | None, k: int) -> list[Animation]:
        try:
            new = None if text is None else caption(text)
        except ValueError as e:
            raise ValueError(f"chapter {self.chapter} beat {k}: {e}") from None
        old, self._caption, self._caption_text = self._caption, new, text
        anims: list[Animation] = []
        if old is not None:
            anims.append(FadeOut(old, run_time=CAPTION_OUT))
        if new is not None and old is None:
            anims.append(FadeIn(new, run_time=CAPTION_IN))
        elif new is not None:  # wait for the old caption to clear
            total = CAPTION_OUT + CAPTION_IN
            anims.append(FadeIn(new, run_time=total,
                                rate_func=squish_rate_func(smooth, CAPTION_OUT / total, 1)))
        return anims

    def _inspect(self, k: int) -> None:
        """After beat k's animations: check the safe area, then save the still if stills are on."""
        bad = outside_safe_area(self.mobjects)
        if bad:
            lim_x, lim_y = config.frame_x_radius - MARGIN, config.frame_y_radius - MARGIN
            what = ", ".join(f"{describe(m)} [x {m.get_left()[0]:.2f}..{m.get_right()[0]:.2f}, "
                             f"y {m.get_bottom()[1]:.2f}..{m.get_top()[1]:.2f}]" for m in bad)
            raise ValueError(f"chapter {self.chapter} beat {k}: {what} outside safe area "
                             f"(|x| <= {lim_x:.2f}, |y| <= {lim_y:.2f})")
        if self._stills:
            path = self._out / "stills" / f"ch{self.chapter:02d}_b{k:02d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.renderer.static_image = None  # draw every mobject now, even after a cached play
            self.renderer.update_frame(self)
            Image.fromarray(self.renderer.get_frame()).convert("RGB").save(path)

    def _log_path(self) -> Path:
        return self._out / "captions" / f"ch{self.chapter:02d}.json"


def test_title_cards_fit():
    for ch in CHAPTERS:
        number, title = title_card(ch.number)
        assert in_safe_area(VGroup(number, title)), ch.title
        assert 1 <= len(title) <= 2, ch.title
        assert all(line.width <= TITLE_MAX_W for line in title), ch.title
        assert " ".join(line.original_text for line in title) == ch.title
        # open_chapter flies each card letter into the header: only the "·" is new
        assert len(_glyphs(header(ch.number)[0])) == len(_glyphs(VGroup(number, title))) + 1

def test_safe_area_check():
    off = Square().move_to([7.0, 0, 0])
    keep = [label("inside"), header(3), hairline(), ValueTracker(70.0)]  # a tracker is a number
    assert outside_safe_area([off, *keep]) == [off]
    assert abs(hairline().get_center()[1] - HAIRLINE_Y) < 1e-9

def test_describe():
    assert describe(Square()) == "Square"
    assert describe(label("Our bid at 60¢")) == "Text 'Our bid at 60¢'"
    assert describe(VGroup(label("Line one"), label("Line two"))) == "VGroup 'Line one'"
    assert describe(Square().set(name="ladder")) == "Square 'ladder'"
    assert describe(label("a very long label that keeps going and going")).endswith("…'")

def test_stage_parts():
    a, b, c, tracker = Square(), Square(), Square(), ValueTracker(1.0)
    group = VGroup(a, b)
    assert _stage_parts([group, c, tracker], {id(a)}) == [b, c]  # a stays, so open the group
    assert _stage_parts([group, c, tracker], {id(c)}) == [group]


TESTS = [test_title_cards_fit, test_safe_area_check, test_describe, test_stage_parts]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (scene): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
