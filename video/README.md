# Project explainer video

A silent, captioned, 3Blue1Brown-style explainer of the ECE 473 project: about 15 minutes in
12 chapters, made with Manim (`manim==0.22.1`, in the `video` dependency group). Each chapter is
one scene in `video/chNN_*.py` (registry: `chapters.py`; look and captions: `style.py`,
`scene.py`). Design: `docs/superpowers/specs/2026-12-02-project-explainer-video-design.md`.

Always run with `uv run --group video` (plain `uv run` / `uv sync` would remove Manim):

```
uv run --group video python video/render.py --chapters 3 --quality draft --stills   # 854x480, 15 fps
uv run --group video python video/render.py --chapters 0 1 2 3 4 5 6 7 8 9 10 11 --quality final
uv run --group video python video/render.py --join --script   # join the final clips, write script.md
uv run --group video python video/render.py                   # unit tests (also: scene.py, style.py)
```

Outputs land in `video/out/`: clips in `draft/` and `final/` (1920x1080, 30 fps), stills in
`stills/`, caption logs in `captions/`, and the joined `ProjectExplainer.mp4`. The caption
script is `video/script.md`. `video/out/`, `video/media/` and `video/cache/` are not committed.

## Before you render

- **Game 6 data.** Chapters 3–7 replay Game 6 of the 2025 Finals from download caches that git
  ignores, and `video/data.py` never downloads:
  - `data/processed/cache/lead_lag/0042400406_plays.parquet` and `0042400406_trades.parquet`
    (chapters 3–7; a `0042400406_scores.parquet` beside them is not read)
  - `data/processed/cache/0042400406.parquet`, Kalshi's tip-off price from the 799-game
    comparison (chapters 3–5)

  A fresh clone without them fails with "not downloaded: the APIs kept failing earlier in this
  run; rerun to fetch" (or "0042400406.parquet missing: run batch_compare.py on this game
  first"). `uv run --group video python src/backtest_batch.py --download` fetches the plays and
  trades. It downloads every training and held-out game into `data/processed/cache/`, so it
  takes a while. No command fetches only the tip-off file: `src/batch_compare.py` would also
  rewrite the saved comparison in `data/processed/kalshi_vs_model.parquet`. So copy that file
  (or all three) from a machine that has them.
- **Parallel renders.** They share Manim's text cache (`video/media/texts`), and a chapter
  sometimes fails on it with an XML `ParseError` ("no element found"), `WinError 32`, or
  `WinError 2` on a `media\texts\<hash>_.svg` that another render deleted. `render.py` now
  renders such a chapter once more by itself.
- **Joining.** `--join` takes the 12 registry chapters' final clips in order. It refuses if one
  is missing or older than its chapter file or a shared module (render it again). It is
  skipped when a chapter in the same command failed.
