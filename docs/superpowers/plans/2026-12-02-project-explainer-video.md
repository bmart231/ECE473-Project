# Project Explainer Video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render a silent, captioned, 3Blue1Brown-style video of the ECE 473 project, about 15
minutes in 12 chapters, plus one clip per chapter and a caption script.

**Architecture:**
- **Shared foundation** in `video/`:
  - `chapters.py`: the chapter registry
  - `style.py`: look, captions, pacing helpers
  - `scene.py`: the `ExplainerScene` base class (beats, safe-area check, caption log, stills)
  - `mathtex.py`: equations
  - `charts.py` and `icons.py`: shared drawing
  - `data.py`: every real number, read-only from `src/` and `data/processed/`
- **Chapters:** one Manim `Scene` per chapter file.
- **`render.py`:** renders chapters at draft or final quality, checks each chapter (duration,
  caption hold times), joins the clips into one MP4, and writes `script.md`.

**Tech Stack:**
- Python 3.13 with uv.
- Dependency group `video`: `manim==0.22.1` (Cairo renderer; PyAV encoding) and
  `imageio-ffmpeg` (for joining clips).
- matplotlib mathtext for equations; no LaTeX on the machine.
- pandas / numpy, plus the project modules in `src/` (read-only).

**Spec:** `docs/superpowers/specs/2026-12-02-project-explainer-video-design.md`. Read it first:
§6 gives each chapter's beats, §7 the style rules, §9 the verified numbers.

## Global Constraints

- **Read-only:** never modify `src/`, `data/processed/`, `notebooks/` or the existing docs.
  `video/` modules import `src/` by putting `ROOT / "src"` on `sys.path`.
- **No reruns:** never run `src/heldout.py` without `--saved`, and never rerun tuning.
- **Git:** **do not commit or push.** Bryan commits. Leave all changes in the working tree.
- **Dependencies:** only via `uv add --group video ...`. Run everything with
  `uv run --group video ...`. Ignore pydub's `SyntaxWarning` lines.
- **No LaTeX:** never use `MathTex` / `Tex`. Equations only through `video/mathtex.py`.
- **Colors:**
  - Background `#191919`.
  - Use only the `style.py` constants (the spec §7 table).
  - Text uses `INK` / `INK2` only, never series colors.
  - The yellow `MODEL` line and orange `ORIGINAL` never appear on the same chart.
- **Fonts:** `"Segoe UI"`; titles use `weight=SEMIBOLD`. Sizes: title 64, caption 32, label
  24, header 22, note 20. Minimum 20.
- **Captions:**
  - Only through `ExplainerScene.beat()`.
  - At most 2 lines.
  - Each is held at least `max(2.5, 0.35 × words)` seconds after its animations finish.
- **Safe area:** nothing within 0.5 units of the frame edge (frame 14.222 × 8 units, centered
  at the origin).
- **Numbers:**
  - Every on-screen result number comes from a `video/data.py` function, formatted with
    `style.money` / `style.cents` / `style.pct`. None are typed by hand.
  - Made-up example values (spec "[A]" beats) that stand for a model or rule output are
    computed with `src/stern.py` / `src/quoting.py`.
- **Claims:** never say or imply anything on the spec §2 anti-goal list.
- **Quality:**
  - Draft = `-ql` (854×480, 15 fps).
  - Final = `--resolution 1920,1080 --frame_rate 30`. Check the exact flag spelling with
    `manim render --help` in Task 2.
- **Repo style:**
  - Each module has a docstring with its run command, `test_*` functions, `TESTS`, and
    `run_unit_tests()`.
  - `uv run --group video python video/<module>.py` runs the module's tests.

## Review Focus

These are the input classes no task's normal path exercises, but which would bite a viewer or
Bryan:

1. **A caption too long for two lines:** `style.caption()` raises `ValueError` instead of
   wrapping to three lines or overflowing (Task 1, `test_caption_rejects_three_lines`).
2. **Something drawn off-frame or inside the margin:** `beat()` raises `ValueError` naming the
   chapter and beat, so a draft render fails instead of shipping a clipped frame (Task 2,
   `test_offframe_raises`).
3. **A caption shown too briefly**, because a scene played animations between beats or passed
   `hold=0`: `check_chapter` reports it from the caption log (Task 2,
   `test_check_flags_short_caption`).
4. **Joining clips rendered at different qualities** (a draft chapter left in the final set):
   `join()` raises `ValueError` (Task 2, `test_join`).
5. **A result number typed by hand into a chapter:** a scan of `video/ch*.py` for literal dollar
   amounts fails (Task 2, `test_no_literal_money`). `data.py` tests pin every spec §9 number
   (Task 5).

---

## Dependency order and parallelism

- **Foundation:** Task 1 → Task 2. Tasks 3, 4 and 5 need only Task 1 and can run in parallel
  with each other and with Task 2.
- **Chapters:** Tasks 6–17 need Tasks 1–5. They're independent of each other: run up to 4 at
  once (16 CPUs; renders are CPU-heavy).
- **Look check:** Tasks 6 and 7 (chapters 0–1) go first.
  - **Checkpoint A:** when both pass, render them at final quality and send the two MP4s to
    Bryan (`SendUserFile`).
  - Keep building the rest. If his notes change the look, apply them in `style.py` / `scene.py`
    and re-render the finished chapters.
- **Task 18** needs every chapter.

---

### Task 1: Setup, chapter registry and style

**Files:**
- Modify: `pyproject.toml`, `uv.lock` (via `uv add --group video "manim==0.22.1" "imageio-ffmpeg>=0.5"`)
- Modify: `.gitignore`. Append:
  ```
  # explainer video: Manim working files, data caches, rendered output
  video/media/
  video/cache/
  video/out/
  ```
- Create: `video/chapters.py`, `video/style.py`

**Interfaces:**
- **Produces `chapters.py`:**
  - `@dataclass(frozen=True) class Chapter: number: int; slug: str; scene: str; title: str; target: float; stop: str`
  - `STOPS = ("Goal", "Model", "Testing", "Results", "Next")`
  - `CHAPTERS: list[Chapter]`, exactly as follows (target in seconds):

    | n | slug | scene | title | target | stop |
    |---|---|---|---|---|---|
    | 0 | ch00_title | Ch00Title | Title and road map | 30 | Goal |
    | 1 | ch01_market_making | Ch01MarketMaking | Kalshi and market making | 90 | Goal |
    | 2 | ch02_plan | Ch02Plan | The original plan and the test | 45 | Goal |
    | 3 | ch03_model | Ch03Model | How the model works | 120 | Model |
    | 4 | ch04_ties | Ch04Ties | Surprise 1: the model ties Kalshi | 75 | Model |
    | 5 | ch05_speed | Ch05Speed | Surprise 2: we're 13 s late | 75 | Model |
    | 6 | ch06_rule | Ch06Rule | The quoting rule | 135 | Model |
    | 7 | ch07_backtest | Ch07Backtest | The backtest | 90 | Testing |
    | 8 | ch08_tuning | Ch08Tuning | Training, held-out and tuning | 90 | Testing |
    | 9 | ch09_heldout | Ch09Heldout | The held-out test | 105 | Results |
    | 10 | ch10_lopsided | Ch10Lopsided | Why lopsided games lose | 60 | Results |
    | 11 | ch11_next | Ch11Next | Where we are and what's next | 50 | Next |

  - `get(n: int) -> Chapter`
  - `VIDEO = Path(__file__).parent`, `ROOT = VIDEO.parent`, `OUT = VIDEO / "out"`, `CACHE = VIDEO / "cache"`
- **Produces `style.py`:**
  - **Color constants:** `BG="#191919"`, `INK="#efefef"`, `INK2="#9c9c9c"`, `GRID="#303030"`, `AXIS="#474747"`, `MARKET=INK`, `MODEL="#d28e05"`, `QUOTES=TUNED="#338ced"`, `ORIGINAL="#e76624"`, `BASELINE="#9c9c9c"`, `TREND="#9887ef"`, `GAIN="#0aac23"`, `LOSS="#dc3c3d"`
  - **Type constants:** `FONT="Segoe UI"`, `TITLE_SIZE=64`, `CAPTION_SIZE=32`, `LABEL_SIZE=24`, `HEADER_SIZE=22`, `NOTE_SIZE=20`
  - **Layout constants:** `MARGIN=0.5`, `HEADER_Y=3.5`, `HAIRLINE_Y=-2.62`, `CAPTION_Y=-3.2`, `CAPTION_MAX_W=12.2`; `STAGE_TOP=3.05`, `STAGE_BOTTOM=-2.45`, `STAGE_HALF_W=6.6`
  - `hold_seconds(text: str) -> float`: `max(2.5, 0.35 * word count)`
  - `label(s: str, size: float = LABEL_SIZE, color: str = INK, bold: bool = False) -> Text`
  - `caption(s: str) -> VGroup`:
    - greedy word wrap at `CAPTION_SIZE` to width ≤ `CAPTION_MAX_W`
    - lines centered on x = 0, the block centered at `CAPTION_Y`
    - raises `ValueError` for more than 2 lines, or for a single word wider than the limit
  - `header(n: int) -> VGroup`:
    - left: `f"{n} · {title}"` (INK2, `HEADER_SIZE`)
    - right: the five `STOPS`, with the current chapter's stop in INK + semibold and the others INK2
  - `money(x: float, sign: bool = True) -> str`: `"+$46.44"`, `"−$2.22"` (U+2212 minus), or `"$0.40"` when `sign=False`
  - `cents(x: float, decimals: int = 0) -> str`: `"62¢"`
  - `pct(x: float, decimals: int = 0) -> str`: a fraction in, `"70%"` out
  - `in_safe_area(m: Mobject, margin: float = MARGIN) -> bool`: the bounding box lies within ±(7.111 − margin) × ±(4 − margin)

- [ ] **Step 1: Install and verify**

  Run: `uv add --group video "manim==0.22.1" "imageio-ffmpeg>=0.5"`, then `uv run --group video python -c "import manim, imageio_ffmpeg; print(manim.__version__)"`

  Expected: `0.22.1`. Plain `uv sync` must still not install Manim, so check that `[dependency-groups]` has a `video` entry and `default-groups` is not set to include it.

- [ ] **Step 2: Write the failing tests in `video/style.py`**

  ```python
  def test_hold_seconds():
      assert hold_seconds("a b c") == 2.5
      assert hold_seconds(" ".join(["w"] * 20)) == 7.0

  def test_caption_lines():
      one = caption("A market maker posts both a bid and an ask.")   # ~0.2 units/char at size 32
      assert len(one) == 1 and abs(one.get_center()[0]) < 0.05
      two = caption("The danger: a basket moves the fair price to 70¢ before we update, "
                    "and fast traders buy from our old 64¢ ask.")
      assert len(two) == 2 and all(line.width <= CAPTION_MAX_W for line in two)

  def test_caption_rejects_three_lines():
      try:
          caption(" ".join(["contract"] * 45))
      except ValueError:
          return
      raise AssertionError("3-line caption accepted")

  def test_money():
      assert money(46.444) == "+$46.44" and money(-2.2183) == "−$2.22"
      assert money(0.4, sign=False) == "$0.40" and cents(62) == "62¢" and pct(0.695) == "70%"

  def test_header():
      for ch in CHAPTERS:
          assert in_safe_area(header(ch.number))

  def test_chapters():
      assert [c.number for c in CHAPTERS] == list(range(12))
      assert 840 <= sum(c.target for c in CHAPTERS) <= 1020
      assert {c.stop for c in CHAPTERS} == set(STOPS)
  ```

- [ ] **Step 3: Run the tests to check they fail.** Run `uv run --group video python video/style.py`. Expected: a NameError / ImportError (nothing is implemented yet).
- [ ] **Step 4: Implement `chapters.py` and `style.py`** with the interfaces above.
- [ ] **Step 5: Run the tests to check they pass.** Run `uv run --group video python video/style.py`. Expected: `unit tests (style): all 6 pass`.

---

### Task 2: `ExplainerScene` and the render pipeline

**Files:**
- Create: `video/scene.py`, `video/render.py`, `video/README.md`

**Interfaces:**
- **Consumes:** `chapters.*` and `style.*` (Task 1).
- **Produces `scene.ExplainerScene(Scene)`** (subclasses set the class attribute `chapter: int`):
  - `setup()`: sets the background to `BG`, starts the caption log, and reads two env vars:
    - `VIDEO_STILLS`
    - `VIDEO_OUT`: the output root for captions and stills (default `chapters.OUT`). Tests point
      it at a temp dir so they never touch real logs.
  - `open_chapter() -> None`:
    - a title card (big chapter number + title, `TITLE_SIZE`) for ~2.5 s
    - then it transforms into `style.header(n)` plus a hairline at `HAIRLINE_Y`, which stay up until `close_chapter`
  - `beat(text: str | None, *animations, run_time: float | None = None, hold: float | None = None) -> None`:
    - swaps the caption (fade old out, new in) while playing `animations` in parallel
    - then waits `hold` (default: `hold_seconds(text)`; 0.5 s when `text is None`)
    - logs `{"t": start_time, "text": text, "hold": hold, "anim": anim_seconds}`
    - after the animations, checks every top-level mobject with `in_safe_area`; on failure it raises `ValueError(f"chapter {n} beat {k}: {name} outside safe area")`
    - if stills are on, it saves the frame to `VIDEO_OUT/"stills"/f"ch{n:02d}_b{k:02d}.png"` after the animations
  - `clear_stage(*keep: Mobject, run_time: float = 0.6) -> None`: fades out everything except the header, hairline, caption and `keep`.
  - `close_chapter() -> None`:
    - fades out the stage and caption, then a 1 s pause
    - writes `VIDEO_OUT/"captions"/f"ch{n:02d}.json"` = `{"chapter": n, "beats": [...], "duration": total_seconds}`
- **Produces `render.py`:**
  - `render_file(file: Path, scene: str, quality: str, stills: bool, out: Path, out_root: Path = OUT) -> Path`:
    - runs `sys.executable -m manim render <flags> file scene --media_dir video/media` with `cwd=VIDEO` and `VIDEO_OUT=out_root`
    - copies the MP4 to `out`
    - raises `RuntimeError` with Manim's stderr tail on failure
  - `render_chapter(n: int, quality: str = "draft", stills: bool = False) -> Path`: writes `OUT/quality/f"{n:02d}_{slug}.mp4"`
  - `duration(path: Path) -> float`: uses PyAV
  - `check_chapter(n: int, path: Path) -> list[str]`. Problems it reports:
    - the duration is outside `[0.6·target, min(1.4·target, 165)]`
    - a beat's `hold` is less than `hold_seconds(text)` for a captioned beat
    - the next beat starts before `t + anim + hold`
    - the caption log is missing
  - `join(paths: list[Path], out: Path) -> Path`:
    - uses imageio-ffmpeg's ffmpeg, concat demuxer, `-c copy`
    - first probes every input with PyAV and raises `ValueError` on any resolution / fps mismatch
  - `write_script(out: Path = VIDEO / "script.md", captions_dir: Path = OUT / "captions") -> Path`:
    - one `## n · title` section per chapter, with captions in order
    - each caption is stamped `mm:ss` (overall video time, using the chapter durations)
  - **CLI:** `python video/render.py [--chapters N ...] [--quality draft|final] [--stills] [--join] [--script]`
    - prints `chapter N ok (m:ss)`, or the chapter's problems with exit code 1
    - `--join` writes `OUT/"ProjectExplainer.mp4"` from `OUT/final/*.mp4`
    - `--script` writes `video/script.md`
    - running with no args runs the tests

- [ ] **Step 1: Write the failing tests in `render.py`**

  The smoke scenes are written by the tests into a temp dir. Each is an `ExplainerScene` subclass with `chapter = 0`.

  ```python
  def test_smoke_render():           # two beats, VIDEO_STILLS=1; outputs under tmp only
      path = render_file(tmp/"smoke.py", "Smoke", "draft", True, tmp/"smoke.mp4", out_root=tmp)
      log = json.loads((tmp/"captions"/"ch00.json").read_text())
      assert len(log["beats"]) == 2 and duration(path) > 0
      assert len(list((tmp/"stills").glob("ch00_b*.png"))) >= 2

  def test_offframe_raises():        # a Square moved to x = 7.0 inside a beat
      try:
          render_file(tmp/"off.py", "Off", "draft", False, tmp/"off.mp4", out_root=tmp)
      except RuntimeError as e:
          assert "outside safe area" in str(e); return
      raise AssertionError("off-frame mobject rendered")

  def test_check_flags_short_caption():   # synthetic log: a 10-word beat held 1.0 s
      assert any("hold" in p for p in check_chapter_log(log, target=30, duration=30))

  def test_join():                   # two 1 s clips made with PyAV
      assert abs(duration(join([a, b], tmp/"ab.mp4")) - 2.0) < 0.1
      try:
          join([a, small], tmp/"bad.mp4")   # 640x360 vs 854x480
      except ValueError:
          return
      raise AssertionError("mismatched join accepted")

  def test_write_script():           # synthetic logs for chapters 0-1 in tmp/"captions"
      text = write_script(tmp/"script.md", captions_dir=tmp/"captions").read_text(encoding="utf-8")
      assert text.index("## 0 · Title and road map") < text.index("## 1 · Kalshi and market making")
      assert "00:00" in text

  def test_no_literal_money():
      for f in VIDEO.glob("ch*.py"):
          assert not re.search(r"\$\s?-?\d+\.\d{2}", f.read_text(encoding="utf-8")), f
  ```

  `check_chapter` delegates to `check_chapter_log(log: dict, target: float, duration: float) -> list[str]`, so the rule logic is testable without a render. `write_script` takes the captions folder as `captions_dir: Path = OUT / "captions"`, so its test uses synthetic logs in `tmp`.

- [ ] **Step 2: Run the tests to check they fail.** Run `uv run --group video python video/render.py`. Expected: ImportError / NameError.
- [ ] **Step 3: Implement `scene.py` and `render.py`.**
  - Find Manim's output path from its media layout: `video/media/videos/<file stem>/<quality dir>/<Scene>.mp4`.
  - Confirm the final-quality flags with `uv run --group video manim render --help`.
- [ ] **Step 4: Run the tests to check they pass.** Run `uv run --group video python video/render.py`. Expected: `unit tests (render): all 6 pass`.
- [ ] **Step 5: Write `video/README.md`**, about 15 lines:
  - what the video is
  - the render commands (draft one chapter with stills, final all, join, script)
  - where outputs land
  - that `video/out/` is not committed

---

### Task 3: Equations without LaTeX (`video/mathtex.py`)

**Files:**
- Create: `video/mathtex.py`

**Interfaces:**
- **Consumes:** `style.INK`, `style.label`, `chapters.CACHE`.
- **Produces:**
  - `math(tex: str, size: float = 40, color: str = INK) -> VGroup`:
    - renders `f"${tex}$"` with matplotlib mathtext (`mathtext.fontset="cm"`, `svg.fonttype="path"`, `mathtext.math_to_image(..., format="svg")`)
    - caches the SVG at `CACHE/"math"/f"{sha1(tex)}.svg"` and loads it with `SVGMobject`
    - **drops submobject 0** (matplotlib's white figure-background rectangle)
    - the remaining submobjects are the glyphs in `<use>` order, then rules (fraction bars, radical overlines), all filled with `color`, stroke 0
    - scaled so a capital letter matches `style.label` at the same `size`
  - `color_glyphs(eq: VGroup, colors: dict[int | tuple[int, int], str]) -> VGroup`: an int key = one glyph; a tuple key = an inclusive index range.

- [ ] **Step 1: Write the failing tests**

  ```python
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

  def test_color_glyphs():
      eq = color_glyphs(math(STERN), {0: MODEL, (4, 6): QUOTES})
      assert eq[0].get_fill_color().to_hex().lower() == MODEL
      assert eq[5].get_fill_color().to_hex().lower() == QUOTES

  def test_cache():
      math("x+1"); math("x+1")
      assert len(list((CACHE / "math").glob("*.svg"))) >= 1
  ```

- [ ] **Step 2: Run the tests to check they fail.** Run `uv run --group video python video/mathtex.py`. Expected: NameError.
- [ ] **Step 3: Implement.** The spike on 12/2 confirmed both points: index 0 is the background, and the Stern formula gives 15 submobjects before the drop.
- [ ] **Step 4: Run the tests to check they pass.** Expected: `unit tests (mathtex): all 5 pass`.

---

### Task 4: Shared charts and icons (`video/charts.py`, `video/icons.py`)

**Files:**
- Create: `video/charts.py`, `video/icons.py`

**Interfaces:**
- **Consumes:** `style.*`.
- **Produces `charts.py`.** All text in INK / INK2, axes in `AXIS`, gridlines in `GRID`, thin marks (3 px lines).
  - `axes(x_range: tuple[float, float, float], y_range: tuple[float, float, float], width: float, height: float, x_label: str, y_label: str, x_ticks: list[float] | None = None, y_ticks: list[float] | None = None, fmt: Callable[[float], str] = lambda v: f"{v:g}") -> Axes`
  - `line(ax: Axes, xs, ys, color: str, width: float = 3, dashed: bool = False, max_points: int = 1500) -> VGroup`: splits at NaNs into sub-paths and downsamples to `max_points`.
  - `end_label(mob: Mobject, text: str, color: str) -> VGroup`: a short swatch dash in `color` plus INK text, placed at the mob's right end.
  - `legend_row(items: list[tuple[str, str]]) -> VGroup`: swatch + INK2 text, left to right.
  - `bars(values: list[float], labels: list[str], colors: list[str], ci: list[float] | None = None, fmt: Callable[[float], str] = money, width: float = 8, height: float = 4, y_range: tuple[float, float] | None = None) -> VGroup`:
    - attributes: `.bars`, `.whiskers`, `.value_labels`, `.zero_line`, `.y_to_point(v) -> float`
    - bars grow from the zero line, negative values go down
    - rounded 4 px data end, 2 px gaps
  - `ci_line(mean: float, lo: float, hi: float, x_range: tuple[float, float], label: str, color: str = TUNED, width: float = 9, fmt=money) -> VGroup`:
    - a number line with an emphasized 0 tick, a dot at the mean and a bar from lo to hi
    - attribute `.passes = lo > 0`
  - `dot_strip(values, x_range: tuple[float, float], color: str, width: float = 10, seed: int = 473) -> VGroup`: jittered dots, radius 0.03, opacity 0.6.
- **Produces `icons.py`.** Line art in INK, stroke 3.
  - `basketball(radius: float = 0.35) -> VGroup`
  - `padlock(closed: bool = True, size: float = 0.6) -> VGroup`
  - `vault(size: float = 1.6) -> VGroup`: a box with a padlock; attribute `.lock`
  - `countdown_ring(radius: float = 0.45) -> VGroup`: attribute `.ring` (an Arc to animate from full to empty)
  - `checkmark(size: float = 0.3) -> VMobject`

- [ ] **Step 1: Write the failing tests**

  ```python
  def test_bars_zero_baseline():
      ch = bars([-48.66, -12.05, -2.22], ["Baseline", "First guesses", "Tuned"], [BASELINE, ORIGINAL, TUNED])
      zero = ch.zero_line.get_center()[1]
      assert all(abs(b.get_top()[1] - zero) < 1e-3 for b in ch.bars)
      assert abs(ch.bars[0].height / ch.bars[2].height - 48.66 / 2.22) / (48.66 / 2.22) < 0.01

  def test_bars_whiskers():
      ch = bars([-2.22], ["Tuned"], [TUNED], ci=[0.97])
      w = ch.whiskers[0]
      assert abs(w.get_top()[1] - ch.y_to_point(-2.22 + 0.97)) < 1e-2
      assert abs(w.get_bottom()[1] - ch.y_to_point(-2.22 - 0.97)) < 1e-2

  def test_ci_line_passes():
      assert ci_line(46.44, 41.69, 51.20, (-10, 60), "gain").passes
      assert not ci_line(0.0003, -0.0034, 0.0040, (-0.01, 0.01), "log loss").passes

  def test_line_nan_gaps():
      ax = axes((0, 10, 1), (0, 100, 10), 8, 4, "t", "¢")
      ln = line(ax, range(10), [1, 2, 3, float("nan"), float("nan"), 6, 7, 8, 9, 10], QUOTES)
      assert len(ln) >= 2 and not np.isnan(np.concatenate([s.points for s in ln])).any()

  def test_in_safe_area():
      ax = axes((0, 10, 1), (0, 100, 10), 11, 5, "t", "¢")
      for m in [ax, bars([1, -1], ["a", "b"], [TUNED, BASELINE]), ci_line(1, 0.5, 1.5, (-1, 2), "x"),
                basketball(), vault(), countdown_ring(), checkmark()]:
          assert in_safe_area(m.move_to(ORIGIN)), type(m).__name__
  ```

- [ ] **Step 2: Run the tests to check they fail.** Run `uv run --group video python video/charts.py`. Expected: NameError.
- [ ] **Step 3: Implement both modules.** The icon tests live in `charts.py`'s test list, so one command runs them all.
- [ ] **Step 4: Run the tests to check they pass.** Expected: `unit tests (charts): all 5 pass`.

---

### Task 5: Real data, read-only (`video/data.py`)

**Files:**
- Create: `video/data.py`

**Interfaces:**
- **Consumes:** `src/` modules (`backtest`, `backtest_batch`, `lead_lag`, `batch_compare`, `compare_plots`, `stern`, `quoting`, `tune`, `heldout`, `results_plots`, `fill_anatomy`), `sigma_results.md`, and `chapters.CACHE`.
- **Caching:** results go in `CACHE` as parquet / json, keyed by function and arguments. A cache entry is rebuilt if any source file it read is newer than it.
- **Naming:** setting names are mapped `locked → "tuned"`, `default → "original"`, `baseline → "baseline"`.
- **Produces:**
  - `@dataclass(frozen=True) class GameReplay: frame: pd.DataFrame; fills: pd.DataFrame; result: dict`
    - `frame`: one row per second, columns `second, period, margin, secs_left, p_market, p_model, bid, ask, position, pnl`. `pnl` is the mark-to-market $ to date; the last row equals `result["pnl_dollars"]`.
    - `fills`: columns `second, side, price, contracts, fee`
  - `game6(rule: str = "tuned", delay: float = 12.9) -> GameReplay`
    - Uses `ll.load_game("0042400406", "KXNBAGAME-25JUN19OKCIND-IND", allowed=False, folder=bb.TRAIN_DIR)`, `bt.game_seconds`, `bt.simulate(..., "strict")`, `bt.quote_path` and `bt.run_game`.
    - Rules: `tune.load_locked()` / `quoting.Params()` / `bt.BASELINE`.
  - `game6_trades() -> pd.DataFrame`: columns `second` (float, on the frame clock), `price` (¢), `contracts`.
  - `game6_model(sigma: float = 19.64, delay: float = 0.0) -> np.ndarray`: ¢ per frame second, `stern.stern_p` starting from Kalshi's tip-off price. `delay` shifts the feed as `bt.feed_as_of` does.
  - `game6_gap(sigma: float = 19.64) -> float`: mean |market − model| in ¢.
  - `game6_basket(min_jump: float = 3.0) -> dict`: one scoring play where the market moves ≥ `min_jump`¢ within 5 s.
    - keys: `second`, `team` (`"IND"` / `"OKC"`), `before`, `after` (market ¢ 5 s before / 10 s after), `model_second` (= `second + 12.9`)
    - choose the earliest such play in Q1–Q2, when the price is between 30 and 70¢
  - `stern_prob(lead: float, minutes_left: float, sigma: float = 19.64, p_pre: float = 0.5) -> float`
  - `sensitivity(p_cents: float, minutes_left: float, sigma: float = 22.0) -> float`: ¢ per 2-point basket (`stern.basket_sensitivity` × 100)
  - `sensitivity_grid(prices: np.ndarray, minutes_left: np.ndarray, sigma: float = 22.0) -> np.ndarray`: shape `(len(minutes_left), len(prices))`
  - `worked_example(rule: str = "tuned") -> dict`: keys `center, h, skew, bid, ask`, for the spec state (Q4 5:00, 61/63, model 66, long 30)
  - `fee_cents(price: float, contracts: int) -> int`: `quoting.kalshi_fee`
  - `sigma_fit() -> dict`: keys `sigma, val_live, val_elo, within_3, buckets`. `buckets` is a DataFrame of `quarter, predicted, actual`, parsed from `sigma_results.md`'s calibration table; the other keys come from its tables.
  - `model_vs_market() -> dict`: from `bc.MINUTES_PATH` (each game counted once, as in `compare_plots.per_game`).
    - keys `n_games, diff, diff_ci95` (log loss, model − market), `elo_minus_kalshi, elo_minus_kalshi_ci95` (pregame), and `calib`
    - `calib`: a DataFrame of `source` ∈ {model, market}, `predicted`, `actual`, in 10 bins
  - `lead_lag_curve() -> pd.DataFrame`: `offset` −20…20, `share` (fraction of the +20 s move done), and `trade_rate` (× the pre-play rate). Built from `ll.load_events()` the way `lead_lag_plots.response` / `activity` do.
  - `lead_lag_counts() -> tuple[int, int]`: `(games, scoring plays)` in the event study.
  - `FEED_DELAY = bt.DELAYS[-1]` (12.9) and `DELAYS = bt.DELAYS`: chapters use these, never a typed 12.9.
  - `training_versions() -> pd.DataFrame`: `bb.summarize(backtest_train)` at 12.9 / strict, indexed by `(width, center, guard)`.
  - `training_buildup() -> dict`: keys `width, guard, model, total, baseline_pnl, original_pnl`
  - `model_value_by_delay() -> dict[float, float]`: blend minus market center, sensitivity width, guard on, strict.
  - `tuning_summary() -> pd.DataFrame`: `tune.summarize` on the strict rows (568 settings), with `fills, pnl, pnl_early, pnl_late` and the knob columns.
  - `rank_agreement() -> float`: `tune.split_agreement` on the tuning summary (strict).
  - `locked_setting() -> dict`: the contents of `tuned_params.json`.
  - `headline() -> pd.DataFrame`: index `tuned, original, baseline` (12.9 / strict). Columns `games, pnl, pnl_ci95, vs_baseline, vs_baseline_ci95, vs_default, vs_default_ci95, fills, markout_cents`.
  - `optimistic() -> pd.DataFrame`: the same at `touch`.
  - `paired_gains() -> np.ndarray`: per game, tuned − baseline (12.9 / strict).
  - `win_share() -> float`
  - `by_delay() -> pd.DataFrame`: the tuned rule's `pnl, markout_cents` at 0, 3 and 12.9 (strict).
  - `by_quarter() -> pd.DataFrame`: index `q1..q4, ot`, columns `games, tuned, baseline, gain` (12.9 / strict, from `heldout.by_segment`).
  - `by_game_type() -> pd.DataFrame`: index `close, lopsided`, columns `games, tuned, baseline` (from `heldout.by_game_type`).
  - `fill_split() -> pd.DataFrame`: held-out games only, from `fill_anatomy.FILLS_PATH`. Index `close, lopsided`; columns `spread_c, inventory_c` (¢ per contract), `against_trend` ($ per game).

- [ ] **Step 1: Write the failing tests.** They pin spec §9; round as shown.

  ```python
  def test_game6():
      r = {k: game6(k).result for k in ("tuned", "original", "baseline")}
      assert (round(r["tuned"]["pnl_dollars"], 2), r["tuned"]["fills"]) == (14.44, 6)
      assert (round(r["original"]["pnl_dollars"], 2), r["original"]["fills"]) == (9.54, 39)
      assert (round(r["baseline"]["pnl_dollars"], 2), r["baseline"]["fills"]) == (-10.01, 202)
      t = game6("tuned")
      assert abs(t.frame["pnl"].iloc[-1] - r["tuned"]["pnl_dollars"]) < 0.01
      assert t.frame.loc[t.frame["period"] == 4, "bid"].isna().all()       # no Q4 quotes
      assert (t.fills["side"] * t.fills["contracts"]).sum() == 20           # ends long 20

  def test_model_numbers():
      assert round(stern_prob(5, 12), 3) == 0.695 and round(stern_prob(5, 2), 3) == 0.894
      assert [round(stern_prob(10, 24, s), 3) for s in (12, 16, 19.64)] == [0.881, 0.812, 0.764]
      assert 3.5 <= sensitivity(50, 48) <= 4.5 and 16 <= sensitivity(50, 2) <= 18
      assert 2.0 <= game6_gap() <= 4.0
      f = sigma_fit()
      assert (f["sigma"], round(f["val_live"], 4), round(f["val_elo"], 4), f["within_3"]) == (19.64, 0.4603, 0.6145, 35)

  def test_rule_numbers():
      assert {k: worked_example("tuned")[k] for k in ("bid", "ask")} == {"bid": 54, "ask": 69}
      assert {k: worked_example("original")[k] for k in ("bid", "ask")} == {"bid": 58, "ask": 66}
      assert round(worked_example("tuned")["h"], 2) == 6.86

  def test_market_studies():
      m = model_vs_market()
      assert (round(m["diff"], 4), round(m["diff_ci95"], 4)) == (0.0003, 0.0037)
      c = lead_lag_curve()
      i = int(np.argmax(c["share"].to_numpy() >= 0.5))       # first offset at or past half
      s0, s1 = c["share"].iloc[i - 1], c["share"].iloc[i]
      half = c["offset"].iloc[i - 1] + (0.5 - s0) / (s1 - s0)  # interpolate the crossing
      assert 2.8 <= half <= 3.5 and 0.15 <= np.interp(0, c["offset"], c["share"]) <= 0.25
      assert lead_lag_counts() == (150, 8105)

  def test_training_and_tuning():
      b = training_buildup()
      assert [round(b[k], 2) for k in ("width", "guard", "model", "total")] == [39.40, 4.16, 1.75, 45.31]
      assert [round(v, 2) for v in model_value_by_delay().values()] == [8.70, 5.08, 1.75]
      t = tuning_summary()
      assert len(t) == 568 and round(rank_agreement(), 2) == 0.99

  def test_heldout_numbers():
      h = headline()
      assert [round(h.loc[k, "pnl"], 2) for k in ("tuned", "original", "baseline")] == [-2.22, -12.05, -48.66]
      assert (round(h.loc["tuned", "vs_baseline"], 2), round(h.loc["tuned", "vs_baseline_ci95"], 2)) == (46.44, 4.76)
      assert len(paired_gains()) == 580 and 0.905 <= win_share() <= 0.915
      assert [round(v, 2) for v in by_delay()["pnl"]] == [-0.02, -1.77, -2.22]
      assert round(by_quarter().loc["q4", "gain"], 2) == 25.88
      g = by_game_type()
      assert (g.loc["close", "games"], g.loc["lopsided", "games"]) == (230, 350)
      assert (round(g.loc["close", "tuned"], 2), round(g.loc["lopsided", "tuned"], 2)) == (-0.16, -3.57)
      s = fill_split()
      assert (round(s.loc["lopsided", "against_trend"], 2), round(s.loc["close", "against_trend"], 2)) == (-2.32, 1.15)
  ```

- [ ] **Step 2: Run the tests to check they fail.** Run `uv run --group video python video/data.py`. Expected: NameError.
- [ ] **Step 3: Implement.** Reuse the `src/` helpers named above rather than re-deriving formulas. If a pinned number doesn't reproduce, stop and report it; never adjust the test to the code.
- [ ] **Step 4: Run the tests to check they pass.** Expected: `unit tests (data): all 6 pass`. A second run should be fast, because it reads the cache.

---

## Chapter tasks (6–17): shared procedure

Every chapter task follows these steps. The chapter's beats are in **spec §6** (follow them in
order). The task lists only what the spec leaves open. File: `video/<slug>.py`, one class
`<scene>(ExplainerScene)` with `chapter = n`. The class body is `open_chapter()`, then one
`beat()` per spec beat (split a beat into two if its caption runs past 2 lines), then
`close_chapter()`.

- [ ] **Step 1: Confirm the render fails before the scene exists.** Run `uv run --group video python video/render.py --chapters <n> --quality draft`. Expected: a `RuntimeError` because the module or scene doesn't exist.
- [ ] **Step 2: Write the scene.**
  - Get numbers from `data.py` and format them with `style`.
  - Use `charts` / `icons` / `mathtex` for shared shapes.
  - Clear the stage between ideas.
  - Keep color meanings per spec §7.
- [ ] **Step 3: Draft render with stills.** Run `uv run --group video python video/render.py --chapters <n> --quality draft --stills`. Expected: `chapter <n> ok (m:ss)` with no problems.
- [ ] **Step 4: Look at every still** (`video/out/stills/ch<nn>_b*.png`, with the Read tool). Check:
  - one idea on screen
  - no overlapping text or marks
  - captions readable, at most 2 lines
  - colors match their entities
  - every number matches spec §9
  - nothing reads as an anti-goal claim (spec §2)

  Fix any problem and repeat Steps 3–4 until clean.
- [ ] **Step 5: Run `uv run --group video python video/render.py`** (the unit tests, including `test_no_literal_money`). Expected: all pass.
- [ ] **Step 6: Render the final quality.** Run `uv run --group video python video/render.py --chapters <n> --quality final`. Expected: `chapter <n> ok`.
  - A full-quality clip now exists as soon as the chapter is done, per spec §5 delivery.
  - The controller sends finished clips to Bryan in chapter order.

---

### Task 6: Chapter 0, title and road map (`ch00_title.py`, `Ch00Title`, ~30 s)

- **Consumes:** `data.headline()`. The "about 95%" comes from `vs_baseline / −pnl[baseline]` (0.954) through `style.pct`.
- **Road map:** the five `STOPS` on a horizontal path, with one small tick per chapter under its stop (counts from `CHAPTERS`). It shrinks into the header style at the end.

### Task 7: Chapter 1, Kalshi and market making (`ch01_market_making.py`, `Ch01MarketMaking`, ~90 s)

- **[A] values:**
  - other traders' best bid / ask: 61¢ / 63¢
  - the ladder rows: 58–66¢, with made-up resting sizes
  - our quotes: bid 60¢ / ask 64¢, 10 contracts each
  - the spread earned is `(64 − 60) × 10` ¢ → `style.money(0.40, sign=False)`
  - fees: `data.fee_cents(60, 10) + data.fee_cents(64, 10)`
- **Pick-off:** the fair price jumps to 70¢. The loss is `(70 − 64)` ¢ per contract and `money(-0.60)` for 10.
- **Contract card:** built in this file. Use `icons.basketball()` for the basket.
- **After this task passes along with Task 6, Checkpoint A** (see Dependency order).

### Task 8: Chapter 2, the plan and the test (`ch02_plan.py`, `Ch02Plan`, ~45 s)

- **[A] lines:** a made-up market line (INK) and a model line (MODEL) that leads it by a few seconds. Our band is centered on the model line (QUOTES); the baseline band is ±1¢ around the market (BASELINE).
- **The H3 test visual:** a `charts.ci_line` with an *illustrative* interval and **no numbers on it**, labeled "to pass, the whole bar must sit right of 0". The real result waits for Chapter 9.

### Task 9: Chapter 3, how the model works (`ch03_model.py`, `Ch03Model`, ~120 s)

- **Random walk:**
  - `np.random.default_rng(473)`, 50 paths, steps every 0.25 min, starting at +5 with 12 min left
  - per-step SD `19.64 × sqrt(0.25 / 48)`, μ = 0
  - bell curve: normal with mean 5 and SD `19.64 × sqrt(12 / 48)`
  - the shaded % is `data.stern_prob(5, 12)`; the 2-min version uses `stern_prob(5, 2)`
- **σ slider:** `stern_prob(10, 24, s)` for s in (12, 16, 19.64).
- **Formula:** `mathtex.math(r"P(\mathrm{home\ wins}) = \Phi\left(\frac{m + \mu\tau}{\sigma\sqrt{\tau}}\right)")`.
  - Explain one symbol at a time: color just that glyph `MODEL` (yellow means "part of our model"), with an arrow to its picture element. The other glyphs stay INK.
- **Fit:** bars of `sigma_fit()["val_elo"]` (BASELINE gray, "Elo alone") vs `val_live` (MODEL, "live model"). Calibration: the 40 `buckets` dots (MODEL) and a diagonal (INK2).
- **[G6]:** `game6_model(19.64)` drawn over game time, with a ticker of the margin and the clock ("IND +7 · Q3 5:12"). Only the margin is available, not the score.

### Task 10: Chapter 4, the model ties Kalshi (`ch04_ties.py`, `Ch04Ties`, ~75 s)

- **[G6]:** market (INK) over `game6_model(19.64)` (MODEL).
  - "More extreme" moments: highlight the 60 s window where `|model − 50| − |market − 50|` peaks.
  - The average gap is `game6_gap()`.
- **[ALL]:**
  - `model_vs_market()["diff"]` ± `diff_ci95` on a `ci_line`, x range (−0.01, 0.01).
  - The calibration panel: model dots (MODEL) vs market dots (INK) with a diagonal. Annotate "model says 25% → home wins ~31%" from `calib`.
  - Elo vs Kalshi pregame: `elo_minus_kalshi` ± its CI.

### Task 11: Chapter 5, ~13 s late (`ch05_speed.py`, `Ch05Speed`, ~75 s)

- **S-curve:** `lead_lag_curve()` drawn from −5 to +20 s, y = share of the move (0–1). Markers:
  - +1 s: the trade-rate peak
  - the interpolated half point (≈ +3.1 s)
  - +12.9 s: our feed, labeled with the curve's own value there (≈ 89%)
  - the shaded 8.0–17.8 s range
- **Delay breakdown:** three stacked segments, 0→4.8 s, 4.8→8.7 s and 8.7→12.9 s.
  - The live-feed measurements have no data file, so they are the one allowed set of typed constants:
    - `DELAY_STEPS = (4.8, 8.7, 12.9)`
    - `DELAY_RANGE = (8.0, 17.8)`
    - `NIGHT_SHARE = 0.95`
    - `LIVE_GAMES = 8`
  - Give them a source comment pointing at `ProjectSummary.md` §5.4.
  - Everywhere else, 12.9 comes from `data.FEED_DELAY`.
- **[G6]:**
  - From `game6_basket()`, draw ±30 s around the play: market (INK) and the 12.9 s-late model (MODEL, dashed, from `game6_model(19.64, delay=12.9)`, the same model as chapters 3–4).
  - Shade the stale gap with LOSS at 25% opacity.

### Task 12: Chapter 6, the quoting rule (`ch06_rule.py`, `Ch06Rule`, ~135 s)

- **Settings:** from `data.locked_setting()["params"]` (w 0.4, b 0.6, jump 2, cooldown 15, edge 3, size 10).
- **Heat map:**
  - `sensitivity_grid(prices=np.arange(5, 96, 5), minutes_left=np.arange(48, -1, -2))`
  - colors interpolated `#1757ac` → `#84b9f3` (more ¢ = lighter), with a small color scale
  - annotate the tied-at-tip-off and tied-2-min cells with `cents(sensitivity(50, 48))` / `cents(sensitivity(50, 2))`
- **[A] band widening:** a price near 50¢ while the clock runs 48 → 0 min, with half-width `max(1, a + b·sensitivity(50, t))`.
- **Guard:** use `icons.countdown_ring` for the 15 s pause (animated over ~2.5 s, labeled "15 s").
- **Worked example:** `worked_example("tuned")`, with a faint ghost of `worked_example("original")`'s quotes.
  - Draw the ghost **INK2 dashed**, labeled "first guesses", not ORIGINAL orange: the yellow model price is on the same visual.
- **[G6]:**
  - `game6("tuned")`: the market line plus the bid/ask band (QUOTES at 25% fill, NaN = gaps) and the fills as ▲ / ▼
  - call out Q4: "Indiana at 98–99¢: no quotes above 97¢"
- **Baseline reminder:** use the [A] example's 1¢ band (BASELINE).

### Task 13: Chapter 7, the backtest (`ch07_backtest.py`, `Ch07Backtest`, ~90 s)

- **[A] fill rules:** a price axis with our bid / ask and trade dots. A dot through our price flashes as a fill; a dot exactly at our price counts only under "optimistic".
- **[G6] replay** (the whole game compressed to ~12 s):
  - `game6("tuned").frame` drawn progressively
  - fills popping at their seconds
  - a `DecimalNumber` profit counter following `frame["pnl"]`, ending at `money(result)`
  - then bars of the three rules' `result["pnl_dollars"]`, with their fill counts
- **Where the $14.44 came from:** a position meter ending at +20, then "Indiana won → $1 each".
- **Paired comparison [A]:** two columns of game cards (rule vs baseline), with differences flowing into an average and a ±1.96·SD/√n bar.

### Task 14: Chapter 8, training / held-out and tuning (`ch08_tuning.py`, `Ch08Tuning`, ~90 s)

- **Calendar strip:** month ticks Apr 2025 → Jun 2026, with game counts from `headline()["games"]` (580) and the 792 training games from `training_versions()`. The held-out block slides into `icons.vault()`.
- **Bars:** `training_versions()`, baseline vs the first-guess rule at 12.9 / strict.
- **Waterfall:** from `training_buildup()`; then `model_value_by_delay()` as three bars.
  - The waterfall's step bars are INK2 gray with labels, and the total bar is ORIGINAL.
  - No MODEL yellow anywhere in this chapter's charts, since ORIGINAL is on screen.
- **Tuning:**
  - 568 tiles in a 24-column grid, colored by `pnl` (sequential `#1757ac` → `#84b9f3`)
  - the tiles **transform into** a scatter of `fills` (x) vs `pnl` (y)
  - a vertical floor line at 15
  - the pick (`locked_setting()["setting"]`) is highlighted in TUNED
- **Overfitting check:** two top-5 lists ranked by `pnl_early` and `pnl_late`, with the pick at #1 in both. Show the rank agreement from `data.rank_agreement()`.
- **Lock:** a settings card plus `icons.padlock(closed=True)`.

### Task 15: Chapter 9, the held-out test (`ch09_heldout.py`, `Ch09Heldout`, ~105 s)

- **Vault:** `icons.vault()` opens and 580 dots pour out.
- **Headline:** `charts.bars` of `headline().pnl` with `pnl_ci95` (BASELINE, ORIGINAL, TUNED).
- **Game by game:** `charts.dot_strip(paired_gains())`, then a `ci_line` at the mean `vs_baseline` ± `vs_baseline_ci95` (`.passes` → ✓ "H3 supported").
  - Stats from `win_share()` and `vs_baseline / −pnl[baseline]`.
- **Optimistic:** `optimistic()` tuned `pnl` next to the conservative one.
- **Tuning carried over:** `headline().vs_default` (held-out) next to `locked_setting()["train"]["vs_default"]` (training).
- **Breakdowns:** `by_delay()` bars, then `by_quarter()` gain bars (Q4 highlighted), then `by_game_type()` as two small panels (close / lopsided), each with tuned vs baseline.

### Task 16: Chapter 10, why lopsided games lose (`ch10_lopsided.py`, `Ch10Lopsided`, ~60 s)

- **Tag:** an "Exploratory: an explanation, not a new test" tag (INK2 outline) stays in a corner all chapter.
- **Split:** stacked bars from `fill_split()` (spread vs inventory, ¢ per contract) for close and lopsided.
- **[A] price paths:**
  - close: a seeded mean-reverting zig-zag
  - blowout: a steady slide
  - a buy marker after a 2-minute drop in each, with an arrow to where each path goes next
- **Against-trend bars:** `fill_split()["against_trend"]`, the bars in TREND violet with the rest gray, signed money labels.

### Task 17: Chapter 11, where we are and what's next (`ch11_next.py`, `Ch11Next`, ~50 s)

- **Checklist:** seven `icons.checkmark()` rows.
- **Result card:** from `headline()` (vs_baseline, tuned pnl).
- **Caveats and next steps:** text per spec §6 Ch 11. The due date "Dec 15" is typed (it's not a result).
- **Closing line:** built from `money(headline().loc["baseline", "pnl"])` and the tuned pnl, rounded to whole dollars ("a $49-a-game loss into about $2").

---

### Task 18: Final render, join, script, checks

**Files:**
- Create: `video/script.md` (generated)
- Create (not committed): `video/out/final/*.mp4`, `video/out/ProjectExplainer.mp4`

- [ ] **Step 1: Refresh the final renders.** Re-render at final quality any chapter whose final clip is older than `style.py`, `scene.py`, `charts.py`, `icons.py`, `mathtex.py`, `data.py` or its own chapter file: `uv run --group video python video/render.py --chapters <n...> --quality final --stills`. Expected: `chapter n ok` for all 12. Run up to 4 chapters at once (separate processes).
- [ ] **Step 2: Join and write the script.** Run `uv run --group video python video/render.py --join --script`. Expected:
  - `video/out/ProjectExplainer.mp4` exists
  - its duration (via `render.duration`) is between 840 and 1020 s
  - `video/script.md` lists all 12 chapters
- [ ] **Step 3: Look at the final stills.** Read every 3rd still across all chapters, plus each chapter's first and last, at 1080p. Check the same list as the chapter procedure, Step 4.
- [ ] **Step 4: Check the claims.** Read `video/script.md` against the spec §2 anti-goal list. Every line must hold.
- [ ] **Step 5: Run all unit tests.** Run each module's tests: `style`, `render`, `mathtex`, `charts`, `data`. Expected: all pass.
- [ ] **Step 6: Report to Bryan:**
  - the MP4 path and size
  - the per-chapter durations
  - whether the MP4 is under GitHub's 100 MB limit
  - a reminder that `video/out/` isn't committed, and that he shares the video himself
