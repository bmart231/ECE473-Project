"""Line-art icons for the explainer video: INK strokes of width 3. The only fills are the
background color (the padlock body, the vault chest), so an icon hides whatever lies behind it.

The icon tests live in charts.py's TESTS:  uv run --group video python video/charts.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import math  # noqa: E402

import numpy as np  # noqa: E402

from style import AXIS, BG, INK  # noqa: E402  (imports style before manim)
from manim import (PI, TAU, Arc, CapStyleType, Circle, Dot, Line, LineJointType,  # noqa: E402
                   RoundedRectangle, VGroup, VMobject)

STROKE = 3


def _ink(m: VMobject) -> VMobject:
    return m.set_stroke(INK, STROKE).set_fill(opacity=0)


def basketball(radius: float = 0.35) -> VGroup:
    """Ball outline, the two center seams and the two curved side seams."""
    r = radius
    c, big = 1.45 * r, 1.05 * r                    # side seams: arcs of circles centered at (+-c, 0)
    x = (r * r + c * c - big * big) / (2 * c)      # where a side seam meets the outline
    phi = math.atan2(math.sqrt(r * r - x * x), c - x)
    return VGroup(
        _ink(Circle(radius=r)),
        _ink(Line([0, r, 0], [0, -r, 0])),
        _ink(Line([-r, 0, 0], [r, 0, 0])),
        _ink(Arc(radius=big, start_angle=-phi, angle=2 * phi, arc_center=[-c, 0, 0])),
        _ink(Arc(radius=big, start_angle=PI - phi, angle=2 * phi, arc_center=[c, 0, 0])),
    )


class Padlock(VGroup):
    """A padlock; .shackle and .body for animating it open."""


def padlock(closed: bool = True, size: float = 0.6) -> VGroup:
    """`size` is the closed lock's height. Open, the shackle rises and its left leg leaves the body.

    The body is the bottom edge either way, so `opened.move_to(closed, aligned_edge=DOWN)` lines up.
    """
    s = size
    bottom, body_top = -0.5 * s, 0.06 * s
    r = 0.24 * s                                   # shackle radius = half the leg spacing
    lift = 0.0 if closed else 0.16 * s
    yc = body_top + 0.2 * s + lift                 # center of the shackle's arc
    sink = 0.06 * s                                # legs run into the body, hidden by its fill
    shackle = VMobject(joint_type=LineJointType.ROUND, cap_style=CapStyleType.ROUND)
    shackle.start_new_path(np.array([-r, body_top - sink if closed else body_top + lift, 0.0]))
    shackle.add_line_to(np.array([-r, yc, 0.0]))
    shackle.append_points(Arc(radius=r, start_angle=PI, angle=-PI, arc_center=[0, yc, 0]).points)
    shackle.add_line_to(np.array([r, body_top - sink, 0.0]))
    body = RoundedRectangle(width=0.8 * s, height=body_top - bottom, corner_radius=0.1 * s)
    body.move_to([0, (body_top + bottom) / 2, 0]).set_stroke(INK, STROKE).set_fill(BG, 1)
    hole_y = (body_top + bottom) / 2 + 0.05 * s
    keyhole = VGroup(Dot([0, hole_y, 0], radius=0.06 * s, color=INK),
                     Line([0, hole_y, 0], [0, hole_y - 0.14 * s, 0], cap_style=CapStyleType.ROUND)
                     .set_stroke(INK, STROKE))
    lock = Padlock(_ink(shackle), body, keyhole)
    lock.shackle, lock.body = shackle, body
    return lock


class Vault(VGroup):
    """A chest with a padlock; .box (the chest) and .lock (the padlock)."""


def vault(size: float = 1.6) -> VGroup:
    """`size` is the chest's width. The lock is padlock(size=0.375 * size): the default padlock at
    the default size, so padlock(closed=False) is its open twin. The chest is filled with the
    background color, so whatever is layered behind it disappears "inside"."""
    w, h = size, 0.78 * size
    seam_y = h / 2 - 0.27 * size
    box = VGroup(_ink(RoundedRectangle(width=w, height=h, corner_radius=0.06 * size)).set_fill(BG, 1),
                 _ink(Line([-w / 2, seam_y, 0], [w / 2, seam_y, 0])))
    lock = padlock(True, 0.375 * size)
    lock.move_to([0, (seam_y - h / 2) / 2 - 0.01 * size, 0])  # centered below the lid seam
    v = Vault(box, lock)
    v.box, v.lock = box, lock
    return v


class Countdown(VGroup):
    """A countdown ring: .track (faint full circle) and .ring (the INK arc that empties)."""


def countdown_ring(radius: float = 0.45) -> VGroup:
    """.ring starts full at 12 o'clock and runs clockwise; Uncreate(ring.ring) empties it."""
    track = Circle(radius=radius).set_stroke(AXIS, STROKE).set_fill(opacity=0)
    ring = _ink(Arc(radius=radius, start_angle=PI / 2, angle=-TAU))
    cd = Countdown(track, ring)
    cd.track, cd.ring = track, ring
    return cd


def checkmark(size: float = 0.3) -> VMobject:
    """A check mark `size` wide."""
    m = VMobject(joint_type=LineJointType.ROUND, cap_style=CapStyleType.ROUND)
    m.set_points_as_corners([[-0.5 * size, 0.02 * size, 0], [-0.16 * size, -0.32 * size, 0],
                             [0.5 * size, 0.36 * size, 0]])
    return _ink(m)
