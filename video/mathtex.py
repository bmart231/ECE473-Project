"""Equations without LaTeX: matplotlib mathtext rendered to SVG and loaded as Manim mobjects.

Run the unit tests:  uv run --group video python video/mathtex.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hashlib  # noqa: E402
import os  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # never open a window
from matplotlib import mathtext  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402

from style import INK, MODEL, QUOTES, label  # noqa: E402  (imports style before manim)
from chapters import CACHE  # noqa: E402
from manim import SVGMobject, VGroup  # noqa: E402

matplotlib.rcParams["mathtext.fontset"] = "cm"
matplotlib.rcParams["svg.fonttype"] = "path"  # glyphs as outlines, so Manim can fill them

# SVGMobject is loaded at its natural size (height=None; the default would stretch every formula
# to 2 units tall). A capital "P" is 27.325 SVG units tall at the 40 pt render size, and
# style.label("P", 40) is 0.38906 units tall, so one constant fits every formula.
_SCALE = 0.38906 / 27.325


def _svg_path(tex: str) -> Path:
    """Cached SVG for `tex`; written atomically so parallel renders never read a partial file."""
    folder = CACHE / "math"
    path = folder / f"{hashlib.sha1(tex.encode()).hexdigest()}.svg"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{path.stem}.{os.getpid()}.tmp"
        try:
            mathtext.math_to_image(f"${tex}$", str(tmp), prop=FontProperties(size=40),
                                   dpi=72, format="svg")
            try:
                os.replace(tmp, path)
            except PermissionError:
                if not path.exists():  # Windows: another render holds the file open; it won the race
                    raise
        finally:
            tmp.unlink(missing_ok=True)
    return path


def math(tex: str, size: float = 40, color: str = INK) -> VGroup:
    """Equation as a VGroup: glyphs in source order, then rules (fraction bars, radical bars).

    Submobject 0 of the SVG is matplotlib's white background rectangle; it is dropped.
    """
    svg = SVGMobject(str(_svg_path(tex)), height=None)
    eq = VGroup(*svg.submobjects[1:])
    eq.set_fill(color, opacity=1).set_stroke(width=0)
    eq.scale(size / 40 * _SCALE)
    return eq


def color_glyphs(eq: VGroup, colors: dict) -> VGroup:
    """Color glyphs by index: an int key is one glyph, a (lo, hi) tuple an inclusive range."""
    for key, color in colors.items():
        lo, hi = key if isinstance(key, tuple) else (key, key)
        if not 0 <= lo <= hi < len(eq):
            raise IndexError(f"color_glyphs key {key!r} is outside 0..{len(eq) - 1}")
        for g in eq[lo:hi + 1]:
            g.set_fill(color, opacity=1)
    return eq



STERN = r"P = \Phi\left(\frac{m + \mu\tau}{\sigma\sqrt{\tau}}\right)"

def test_stern_formula():
    eq = math(STERN)
    assert len(eq) == 14                       # 12 glyphs + fraction bar + radical bar
    assert all(g.get_fill_color().to_hex().lower() == INK for g in eq)

def test_background_dropped():
    eq = math(STERN)
    assert not any(g.width >= 0.95 * eq.width and g.height >= 0.95 * eq.height for g in eq)

def test_size_matches_text():
    assert abs(math("P", 40).height - label("P", 40).height) / label("P", 40).height < 0.15

def test_size_in_tall_formula():
    p = math(STERN, 40)[0]
    ref = label("P", 40).height
    assert abs(p.height - ref) / ref < 0.15
    assert math("x").height < 0.8 * math("P").height

def test_color_glyphs_bad_keys():
    for bad in (99, -1, (3, 99), (5, 4)):
        try:
            color_glyphs(math("x+1"), {bad: MODEL})
        except IndexError:
            continue
        raise AssertionError(f"bad key accepted: {bad!r}")

def test_color_glyphs():
    eq = color_glyphs(math(STERN), {0: MODEL, (4, 6): QUOTES})
    assert eq[0].get_fill_color().to_hex().lower() == MODEL
    assert eq[5].get_fill_color().to_hex().lower() == QUOTES

def test_cache():
    math("x+1"); math("x+1")
    assert len(list((CACHE / "math").glob("*.svg"))) >= 1


TESTS = [test_stern_formula, test_background_dropped, test_size_matches_text,
         test_size_in_tall_formula, test_color_glyphs_bad_keys, test_color_glyphs, test_cache]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (mathtex): all {len(TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
