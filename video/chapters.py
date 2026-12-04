"""Chapter registry for the explainer video: one row per chapter, in order.

Run the unit tests:  uv run --group video python video/style.py   (checks this table too)
"""

from dataclasses import dataclass
from pathlib import Path

VIDEO = Path(__file__).parent
ROOT = VIDEO.parent
OUT = VIDEO / "out"
CACHE = VIDEO / "cache"

STOPS = ("Goal", "Model", "Testing", "Results", "Next")


@dataclass(frozen=True)
class Chapter:
    number: int
    slug: str
    scene: str
    title: str
    target: float  # seconds
    stop: str      # which of STOPS this chapter belongs to


CHAPTERS: list[Chapter] = [
    Chapter(0, "ch00_title", "Ch00Title", "Title and road map", 30, "Goal"),
    Chapter(1, "ch01_market_making", "Ch01MarketMaking", "Kalshi and market making", 90, "Goal"),
    Chapter(2, "ch02_plan", "Ch02Plan", "The original plan and the test", 45, "Goal"),
    Chapter(3, "ch03_model", "Ch03Model", "How the model works", 120, "Model"),
    Chapter(4, "ch04_ties", "Ch04Ties", "Surprise 1: the model ties Kalshi", 75, "Model"),
    Chapter(5, "ch05_speed", "Ch05Speed", "Surprise 2: we're 13 s late", 75, "Model"),
    Chapter(6, "ch06_rule", "Ch06Rule", "The quoting rule", 135, "Model"),
    Chapter(7, "ch07_backtest", "Ch07Backtest", "The backtest", 90, "Testing"),
    Chapter(8, "ch08_tuning", "Ch08Tuning", "Training, held-out and tuning", 90, "Testing"),
    Chapter(9, "ch09_heldout", "Ch09Heldout", "The held-out test", 105, "Results"),
    Chapter(10, "ch10_lopsided", "Ch10Lopsided", "Why lopsided games lose", 60, "Results"),
    Chapter(11, "ch11_next", "Ch11Next", "Where we are and what's next", 50, "Next"),
]


def get(n: int) -> Chapter:
    return CHAPTERS[n]
