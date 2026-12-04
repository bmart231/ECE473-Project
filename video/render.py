"""Render chapters, check them, join the clips, and write the caption script.

  uv run --group video python video/render.py --chapters 3 --quality draft --stills
  uv run --group video python video/render.py --chapters 0 1 2 --quality final
  uv run --group video python video/render.py --join --script

Draft is 854x480 at 15 fps (-ql); final is 1920x1080 at 30 fps. Clips go to
video/out/<quality>/<nn>_<slug>.mp4, stills to video/out/stills/, caption logs to
video/out/captions/. Each chapter prints `chapter N ok (m:ss)` or its problems (exit code 1).
A chapter that fails on the parallel renders' shared text cache (an empty SVG: ParseError, a
locked one: WinError 32, or one another render already deleted: WinError 2 under
video/media/texts) is rendered once more.
--join joins the registry's 12 final clips, in chapter order, into
video/out/ProjectExplainer.mp4. It refuses if a clip is missing or older than its chapter's
file or a shared module, and it is skipped when a chapter failed in the same command.
--script writes video/script.md.

Run the unit tests:  uv run --group video python video/render.py
"""

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=SyntaxWarning)  # pydub noise on Python 3.13
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from contextlib import contextmanager, redirect_stdout  # noqa: E402
from fractions import Fraction  # noqa: E402

import av  # noqa: E402
import numpy as np  # noqa: E402
from imageio_ffmpeg import get_ffmpeg_exe  # noqa: E402
from PIL import Image  # noqa: E402

from style import CAPTION_Y, HEADER_Y, hold_seconds  # noqa: E402  (imports style before manim)
from chapters import CHAPTERS, OUT, VIDEO, get  # noqa: E402

MEDIA = VIDEO / "media"
# quality -> (Manim flags, the folder Manim writes the clip to: f"{height}p{fps}")
QUALITY = {
    "draft": (["-ql"], "480p15"),
    "final": (["--resolution", "1920,1080", "--frame_rate", "30"], "1080p30"),
}
LONGEST = 165  # seconds: no chapter may run past 2:45, whatever its target
# what every chapter's clip is built from, besides its own file: a clip older than any of these
# is stale (render.py itself is not here: it doesn't change what a clip shows)
FOUNDATION = ("chapters.py", "style.py", "scene.py", "charts.py", "icons.py", "mathtex.py",
              "data.py")
# Manim's text cache (video/media/texts) is shared by parallel renders: a chapter can read an
# SVG another one is still writing (ParseError: no element found), find it locked (WinError 32),
# or find that another render already deleted the temporary "<hash>_.svg" both of them wrote
# (FileNotFoundError: WinError 2, in SVGMobject.generate_mobject's unlink)
TEXT_CACHE_RACE = re.compile(r"ParseError|WinError 32|WinError 2\].*media[\\/]+texts[\\/]")


def render_file(file: Path, scene: str, quality: str, stills: bool, out: Path,
                out_root: Path = OUT) -> Path:
    """Render `scene` from `file` in a Manim subprocess and copy its MP4 to `out`.

    The scene writes captions/ and stills/ under `out_root` (through VIDEO_OUT). Raises
    RuntimeError with the tail of Manim's output when the render fails; `out` is removed
    first, so a failed render never leaves an older clip there."""
    flags, folder = QUALITY[quality]
    made = MEDIA / "videos" / file.stem / folder / f"{scene}.mp4"
    made.unlink(missing_ok=True)  # so a failed render can't hand back an older clip
    out.unlink(missing_ok=True)   # nor leave one where --join would pick it up
    env = {**os.environ, "VIDEO_OUT": str(Path(out_root).resolve()),
           "VIDEO_STILLS": "1" if stills else "0",
           "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore::SyntaxWarning",
           "COLUMNS": "200"}  # wide enough that Manim's traceback keeps the error on one line
    cmd = [sys.executable, "-m", "manim", "render", *flags, "--media_dir", str(MEDIA),
           "--progress_bar", "none", "-v", "WARNING", str(file), scene]
    proc = subprocess.run(cmd, cwd=VIDEO, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not made.exists():
        lines = proc.stdout.strip().splitlines()
        error = next((s for s in reversed(lines) if re.match(r"\w+(Error|Exception)\b", s)), None)
        reason = error or (f"no clip at {made}" if proc.returncode == 0
                           else f"exit code {proc.returncode}")
        tail = _ascii_boxes("\n".join(lines[-30:]))
        raise RuntimeError(f"manim failed on {file.name} {scene}: {reason}\n{tail}")
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")  # copy, then rename: `out` is never half written
    shutil.copyfile(made, part)
    os.replace(part, out)
    return out


def _ascii_boxes(s: str) -> str:
    """Manim draws its traceback with box characters (U+2500-U+257F) a console may lack."""
    return s.translate({c: "|" if c == 0x2502 else "-" if c == 0x2500 else "+"
                        for c in range(0x2500, 0x2580)})


def render_chapter(n: int, quality: str = "draft", stills: bool = False) -> Path:
    """Render chapter n to video/out/<quality>/<nn>_<slug>.mp4."""
    ch = get(n)
    return render_file(VIDEO / f"{ch.slug}.py", ch.scene, quality, stills,
                       OUT / quality / f"{n:02d}_{ch.slug}.mp4")


def render_retrying(n: int, quality: str = "draft", stills: bool = False, render=None) -> Path:
    """render(n, quality, stills) (default render_chapter), once more if Manim failed on the
    shared text cache (TEXT_CACHE_RACE). Any other error, or a second failure, is raised."""
    render = render or render_chapter
    try:
        return render(n, quality, stills)
    except RuntimeError as e:
        if not TEXT_CACHE_RACE.search(str(e)):
            raise
        print(f"chapter {n}: text-cache race ({str(e).splitlines()[0]}); rendering it once more")
        return render(n, quality, stills)


def final_clips(folder: Path = OUT / "final", sources: Path = VIDEO) -> list[Path]:
    """The registry's final clips, in chapter order: folder/<nn>_<slug>.mp4 for every chapter.

    Raises ValueError naming each clip that is missing, or older than its chapter's file or
    a FOUNDATION module in `sources` (it was rendered from old code: render it again)."""
    newest_shared = max((sources / f).stat().st_mtime for f in FOUNDATION)
    clips, missing, stale = [], [], []
    for ch in CHAPTERS:
        clip = folder / f"{ch.number:02d}_{ch.slug}.mp4"
        clips.append(clip)
        if not clip.exists():
            missing.append(clip.name)
        elif clip.stat().st_mtime < max(newest_shared, (sources / f"{ch.slug}.py").stat().st_mtime):
            stale.append(clip.name)
    problems = ([f"missing: {', '.join(missing)}"] if missing else []) + (
        [f"older than their source (render again): {', '.join(stale)}"] if stale else [])
    if problems:
        raise ValueError(f"final clips in {folder} are not current; " + "; ".join(problems))
    return clips


def duration(path: Path) -> float:
    """A video's length in seconds."""
    with av.open(str(path)) as box:
        return box.duration / av.time_base


def _mmss(seconds: float, pad: bool = False) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}" if pad else f"{m}:{s:02d}"


def _duration_problems(seconds: float, target: float) -> list[str]:
    lo, hi = 0.6 * target, min(1.4 * target, LONGEST)
    if lo <= seconds <= hi:
        return []
    return [f"duration {seconds:.1f} s is outside {lo:.0f}-{hi:.0f} s (target {target:.0f} s)"]


def check_chapter_log(log: dict, target: float, duration: float) -> list[str]:
    """Problems in a chapter: its length, each caption's hold, and beats that overlap."""
    problems = _duration_problems(duration, target)
    beats = log["beats"]
    for k, b in enumerate(beats, 1):
        if b["text"] is not None and b["hold"] < hold_seconds(b["text"]) - 0.005:
            problems.append(f"beat {k}: hold {b['hold']:.2f} s is under the "
                            f"{hold_seconds(b['text']):.2f} s its caption needs: {b['text']!r}")
        end = b["t"] + b["anim"] + b["hold"]
        if k < len(beats) and beats[k]["t"] < end - 0.005:
            problems.append(f"beat {k + 1} starts at {beats[k]['t']:.2f} s, before beat {k} "
                            f"ends at {end:.2f} s")
    return problems


def check_chapter(n: int, path: Path, captions_dir: Path = OUT / "captions") -> list[str]:
    """check_chapter_log for chapter n's clip at `path` and its caption log."""
    target, seconds = get(n).target, duration(path)
    log_path = captions_dir / f"ch{n:02d}.json"
    if not log_path.exists():
        return _duration_problems(seconds, target) + [f"caption log missing: {log_path}"]
    return check_chapter_log(json.loads(log_path.read_text(encoding="utf-8")), target, seconds)


def _fraction(r) -> Fraction:
    return Fraction(r.numerator, r.denominator)


def _probe(path: Path) -> tuple[int, int, Fraction, Fraction, str, str]:
    """(width, height, nominal frame rate, time base, pixel format, codec) of a clip's video
    stream: what a stream copy needs to match. The nominal rate is the stream's base rate, not
    frames / duration (average_rate): a Manim clip with a few uneven frames averages, say,
    30.001 fps although every frame is on the 30 fps grid."""
    with av.open(str(path)) as box:
        v = box.streams.video[0]
        rate = v.base_rate or v.guessed_rate
        return (v.width, v.height, _fraction(rate), _fraction(v.time_base),
                v.codec_context.pix_fmt, v.codec_context.name)


def _spec(probe: tuple) -> str:
    w, h, rate, time_base, pix_fmt, codec = probe
    return f"{w}x{h}, {rate} fps, time base {time_base}, {pix_fmt}, {codec}"


def _mismatches(names: list[str], probes: list[tuple]) -> list[str]:
    """'name (spec)' for each clip whose _probe differs, in any part, from the first clip's."""
    return [f"{name} ({_spec(p)})" for name, p in zip(names, probes) if p != probes[0]]


def join(paths: list[Path], out: Path) -> Path:
    """Join clips end to end without re-encoding (ffmpeg's concat demuxer, -c copy).

    Raises ValueError if the clips differ in size, nominal frame rate, time base, pixel format
    or codec, e.g. a draft clip left among final ones: a stream copy can't mix them."""
    if not paths:
        raise ValueError("no clips to join")
    probes = [_probe(p) for p in paths]
    odd = _mismatches([p.name for p in paths], probes)
    if odd:
        raise ValueError(f"clips differ from {paths[0].name} ({_spec(probes[0])}): "
                         + ", ".join(odd))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        listing = Path(d) / "clips.txt"
        quoted = (p.resolve().as_posix().replace("'", r"'\''") for p in paths)
        listing.write_text("".join(f"file '{q}'\n" for q in quoted), encoding="utf-8")
        proc = subprocess.run([get_ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error",
                               "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                               "-movflags", "+faststart", str(out)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed (exit {proc.returncode}):\n"
                           + "\n".join(proc.stderr.strip().splitlines()[-30:]))
    return out


def write_script(out: Path = VIDEO / "script.md", captions_dir: Path = OUT / "captions") -> Path:
    """Every caption in order under `## n · title`, stamped mm:ss into the joined video."""
    body: list[str] = []
    missing: list[str] = []
    start = 0.0  # where this chapter starts in the joined video
    for ch in CHAPTERS:
        path = captions_dir / f"ch{ch.number:02d}.json"
        if not path.exists():
            missing.append(str(ch.number))
            continue
        log = json.loads(path.read_text(encoding="utf-8"))
        body += ["", f"## {ch.number} · {ch.title}", ""]
        shown = None  # a beat that keeps the caption on screen doesn't repeat it
        for b in log["beats"]:
            if b["text"] is not None and b["text"] != shown:
                body.append(f"- {_mmss(start + b['t'], pad=True)}  {b['text']}")
            shown = b["text"]
        start += log["duration"]
    head = ["# Caption script", "",
            "Every caption in the explainer video, in order, with its time (mm:ss) in the "
            "joined video.",
            "Generated from the caption logs by "
            "`uv run --group video python video/render.py --script`."]
    if missing:
        head += ["", f"No caption log yet for chapters {', '.join(missing)}: "
                     "the times leave them out."]
    out.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Render, check and join the explainer video.")
    parser.add_argument("--chapters", type=int, nargs="+", metavar="N",
                        choices=range(len(CHAPTERS)))
    parser.add_argument("--quality", choices=QUALITY, default="draft")
    parser.add_argument("--stills", action="store_true", help="save a still after every beat")
    parser.add_argument("--join", action="store_true",
                        help="join the 12 final clips (video/out/final/) in chapter order")
    parser.add_argument("--script", action="store_true", help="write video/script.md")
    args = parser.parse_args(argv)
    if not (args.chapters or args.join or args.script):
        parser.error("nothing to do: give --chapters, --join or --script")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # captions hold ¢, −, ·
    failed = False
    for n in args.chapters or []:
        try:
            path = render_retrying(n, args.quality, args.stills)
            problems = check_chapter(n, path)
        except Exception as e:  # e.g. a PermissionError (the clip open in a player): go on
            print(f"chapter {n} failed: {type(e).__name__}: {e}")
            failed = True
            continue
        for p in problems:
            print(f"chapter {n}: {p}")
        if not problems:
            print(f"chapter {n} ok ({_mmss(duration(path))})")
        failed |= bool(problems)
    if args.join and failed:
        print("join skipped: a chapter above failed or has problems, so its clip is not current")
    elif args.join:
        try:
            clips = final_clips()
            video = join(clips, OUT / "ProjectExplainer.mp4")
            print(f"joined {len(clips)} clips: {video} ({_mmss(duration(video))})")
        except (ValueError, RuntimeError) as e:
            print(f"join failed: {e}")
            failed = True
    if args.script:
        print(f"wrote {write_script()}")
    return 1 if failed else 0


# The smoke scenes import scene.py from video/: Manim only puts the scene file's own folder
# on sys.path. Each test names its file after the process id, because Manim keeps its working
# files under video/media/videos/<file stem>/ and other agents may run these tests at once.
SMOKE = '''\
import sys
sys.path.insert(0, {video!r})
from scene import ExplainerScene  # imports style, then manim
from manim import RIGHT, Circle, Create
from style import QUOTES


class Smoke(ExplainerScene):
    chapter = 0

    def construct(self):
        self.open_chapter()
        dot = Circle(radius=0.8, color=QUOTES)
        self.beat("A market maker posts both a bid and an ask.", Create(dot))
        self.beat("Then the price moves.", dot.animate.shift(2 * RIGHT))
        self.close_chapter()
'''

OFF = '''\
import sys
sys.path.insert(0, {video!r})
from scene import ExplainerScene
from manim import Square


class Off(ExplainerScene):
    chapter = 0

    def construct(self):
        box = Square(side_length=1)
        self.add(box)
        self.beat("This box slides off the edge.", box.animate.move_to([7.0, 0, 0]))
'''


@contextmanager
def _scratch(name: str):
    """(temp dir, file stem) for one test; the temp dir and Manim's files are removed after."""
    stem = f"{name}_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="render_test_", ignore_cleanup_errors=True) as d:
        try:
            yield Path(d), stem
        finally:
            shutil.rmtree(VIDEO / "media" / "videos" / stem, ignore_errors=True)


def _ink(png: Path, y_top: float, y_bottom: float) -> int:
    """Pixels clearly brighter than the background between two y values (Manim units)."""
    with Image.open(png) as im:
        px = np.asarray(im.convert("RGB"))
    per_unit = px.shape[0] / 8  # the frame is 8 units tall
    rows = px[int((4 - y_top) * per_unit):int((4 - y_bottom) * per_unit)]
    return int((rows.max(axis=2) > 120).sum())


def _clip(path: Path, size: tuple[int, int] = (854, 480), fps: int = 15, short: int = 0) -> Path:
    """A 1 s H.264 test clip, time base 1/15360 as in Manim's. With `short`, its middle frame
    lasts that many 1/15360 s ticks less, so frames / duration comes out a little over fps (as
    in Manim's own clips) while the nominal rate stays fps."""
    w, h = size
    tick, mid = 15360 // fps, fps // 2

    def at(t: int) -> int:  # a time in frames -> ticks: frames after the middle one start early
        return t * tick - (short if t > mid else 0)

    with av.open(str(path), "w") as box:
        stream = box.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        packets = []
        for i in range(fps):
            frame = av.VideoFrame.from_ndarray(np.full((h, w, 3), 8 * i % 256, np.uint8),
                                               format="rgb24")
            packets += stream.encode(frame)
        packets += stream.encode()
        for p in packets:
            t = p.pts
            p.pts, p.dts, p.duration = at(t), at(p.dts), at(t + 1) - at(t)
            p.time_base = Fraction(1, 15360)
            box.mux(p)
    return path


def test_smoke_render():
    with _scratch("smoke") as (tmp, stem):
        file = tmp / f"{stem}.py"
        file.write_text(SMOKE.format(video=str(VIDEO)), encoding="utf-8")
        # Render twice: the second run reuses Manim's cached partial movies, and its stills
        # must still show the scene (they're drawn from the scene, not from the cache).
        for _ in range(2):
            path = render_file(file, "Smoke", "draft", True, tmp / "smoke.mp4", out_root=tmp)
            log = json.loads((tmp / "captions" / "ch00.json").read_text(encoding="utf-8"))
            assert len(log["beats"]) == 2 and duration(path) > 0
            assert len(list((tmp / "stills").glob("ch00_b*.png"))) >= 2
            first = tmp / "stills" / "ch00_b01.png"
            assert _ink(first, CAPTION_Y + 0.3, CAPTION_Y - 0.3) > 200   # the caption
            assert _ink(first, HEADER_Y, HEADER_Y - 0.4) > 100           # the header
            with Image.open(first) as im:
                assert im.convert("RGB").getpixel((2, 2)) == (0x19, 0x19, 0x19)  # BG
        beats = log["beats"]
        assert beats[1]["t"] >= beats[0]["t"] + beats[0]["anim"] + beats[0]["hold"] - 1e-6


def test_offframe_raises():
    with _scratch("off") as (tmp, stem):
        file = tmp / f"{stem}.py"
        file.write_text(OFF.format(video=str(VIDEO)), encoding="utf-8")
        older = tmp / "off.mp4"
        older.write_bytes(b"a clip from an earlier render")
        try:
            render_file(file, "Off", "draft", False, older, out_root=tmp)
        except RuntimeError as e:
            assert "outside safe area" in str(e)
            assert "chapter 0 beat 1: Square" in str(e)
            assert not older.exists()  # a failed render leaves no older clip for --join
            return
    raise AssertionError("off-frame mobject rendered")


def test_check_flags_short_caption():
    ten = "one two three four five six seven eight nine ten"
    log = {"chapter": 0, "beats": [{"t": 0.0, "text": ten, "hold": 1.0, "anim": 1.0}],
           "duration": 30.0}
    assert any("hold" in p for p in check_chapter_log(log, target=30, duration=30))
    ok = {"chapter": 0, "duration": 30.0, "beats": [
        {"t": 0.0, "text": ten, "hold": 3.5, "anim": 1.0},
        {"t": 4.5, "text": None, "hold": 0.5, "anim": 1.0}]}
    assert check_chapter_log(ok, target=30, duration=30) == []
    ok["beats"][1]["t"] = 4.0  # starts before beat 1's caption has been held long enough
    assert any("starts" in p for p in check_chapter_log(ok, target=30, duration=30))
    assert any("duration" in p for p in check_chapter_log(log, target=30, duration=10))
    assert any("duration" in p for p in check_chapter_log(log, target=150, duration=170))


def test_join():
    """Clips join when their size, nominal frame rate, time base, pixel format and codec match,
    whatever frames / duration says; a smaller clip, or a 15 fps clip among 30 fps ones, is
    refused."""
    with tempfile.TemporaryDirectory(prefix="render_test_", ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        a, b = _clip(tmp / "a.mp4"), _clip(tmp / "b.mp4")
        assert abs(duration(join([a, b], tmp / "ab.mp4")) - 2.0) < 0.1
        # chapter 0's case: 1115 frames in 37.166 s average 30.001 fps, yet every frame is on
        # the 30 fps grid, and a stream copy joins it fine
        even, uneven = _clip(tmp / "even.mp4", fps=30), _clip(tmp / "uneven.mp4", fps=30, short=6)
        with av.open(str(uneven)) as box:
            assert round(float(box.streams.video[0].average_rate), 3) != 30.0
        assert _probe(uneven) == _probe(even) == (854, 480, 30, Fraction(1, 15360), "yuv420p",
                                                  "h264")
        assert abs(duration(join([even, uneven], tmp / "30fps.mp4")) - 2.0) < 0.1
        small = _clip(tmp / "small.mp4", size=(640, 360))
        for first, odd in ((a, small), (even, a)):  # 640x360 vs 854x480; 15 fps vs 30 fps
            try:
                join([first, odd], tmp / "bad.mp4")
            except ValueError as e:
                assert odd.name in str(e) and first.name in str(e)
                continue
            raise AssertionError(f"mismatched join accepted: {first.name} + {odd.name}")


def test_probe_mismatches():
    """The join's check on hand-built probes: every part must match exactly."""
    final = (1920, 1080, Fraction(30), Fraction(1, 15360), "yuv420p", "h264")
    assert _mismatches(["a", "b"], [final, final]) == []
    assert _spec(final) == "1920x1080, 30 fps, time base 1/15360, yuv420p, h264"
    for k, value in ((0, 854), (2, Fraction(15)), (2, Fraction(30000, 1001)),
                     (3, Fraction(1, 30)), (4, "yuv444p"), (5, "hevc")):
        odd = (*final[:k], value, *final[k + 1:])
        assert _mismatches(["a", "b"], [final, odd]) == [f"b ({_spec(odd)})"], (k, value)


def test_final_clips():
    """--join takes the registry's clips in chapter order, and refuses a missing chapter or a
    clip older than its chapter's file or a shared module."""
    with tempfile.TemporaryDirectory(prefix="render_test_", ignore_cleanup_errors=True) as d:
        sources, folder = Path(d) / "video", Path(d) / "final"
        sources.mkdir()
        folder.mkdir()
        for name in (*FOUNDATION, *(f"{ch.slug}.py" for ch in CHAPTERS)):
            (sources / name).write_text("", encoding="utf-8")
            os.utime(sources / name, (1000, 1000))
        clips = [folder / f"{ch.number:02d}_{ch.slug}.mp4" for ch in CHAPTERS]
        for c in clips:
            c.write_bytes(b"")
            os.utime(c, (2000, 2000))
        (folder / "99_old_cut.mp4").write_bytes(b"")  # not in the registry: never joined
        assert final_clips(folder, sources) == clips

        def refused() -> str:
            try:
                final_clips(folder, sources)
            except ValueError as e:
                return str(e)
            raise AssertionError("the join accepted clips that are not current")

        clips[7].unlink()                                            # never rendered
        os.utime(sources / f"{CHAPTERS[4].slug}.py", (3000, 3000))   # edited after its render
        e = refused()
        assert f"missing: {clips[7].name}" in e and clips[4].name in e
        assert not any(c.name in e for i, c in enumerate(clips) if i not in (4, 7))
        clips[7].write_bytes(b"")
        for c in (clips[4], clips[7]):
            os.utime(c, (4000, 4000))
        assert final_clips(folder, sources) == clips
        os.utime(sources / "style.py", (5000, 5000))  # a shared module changed: every clip
        e = refused()
        assert all(c.name in e for c in clips) and "missing" not in e


def test_render_retrying():
    """A render that hits the shared text-cache race runs once more; any other error, or a
    second race, is raised."""
    race = RuntimeError("manim failed on ch03_model.py Ch03Model: ParseError: no element found")
    lock = RuntimeError("manim failed on ch05_speed.py Ch05Speed: PermissionError: [WinError 32] "
                        "The process cannot access the file: video\\media\\texts\\a.svg")
    # the third flavor, as a final render of chapter 6 printed it (str() doubles a path's \)
    gone = RuntimeError("manim failed on ch06_rule.py Ch06Rule: FileNotFoundError: [WinError 2] "
                        "The system cannot find the file specified: 'C:\\\\Users\\\\b\\\\"
                        "ECE473-Project\\\\video\\\\media\\\\texts\\\\7cc4aad87d648ede_.svg'")
    data_gone = RuntimeError("manim failed on ch03_model.py Ch03Model: FileNotFoundError: "
                             "[WinError 2] The system cannot find the file specified: "
                             "'data\\\\processed\\\\cache\\\\0042400406.parquet'")
    other = RuntimeError("manim failed on ch06_rule.py Ch06Rule: ValueError: outside safe area")

    def run(errors: list[Exception]) -> tuple[object, list[int]]:
        calls: list[int] = []

        def render(n: int, quality: str, stills: bool) -> Path:
            calls.append(n)
            if errors:
                raise errors.pop(0)
            return Path(f"{n:02d}.mp4")
        try:
            with redirect_stdout(io.StringIO()):
                return render_retrying(3, render=render), calls
        except RuntimeError as e:
            return e, calls

    assert run([race]) == (Path("03.mp4"), [3, 3])
    assert run([lock]) == (Path("03.mp4"), [3, 3])
    assert run([gone]) == (Path("03.mp4"), [3, 3])
    assert run([race, race]) == (race, [3, 3])
    assert run([other]) == (other, [3])
    assert run([data_gone]) == (data_gone, [3])  # a missing file outside the text cache: real


def test_main_keeps_going():
    """A chapter failing with any error doesn't stop the next one, and --join is skipped after
    a failure."""
    global render_chapter
    real, tried = render_chapter, []

    def failing(n: int, quality: str, stills: bool) -> Path:
        tried.append(n)
        if n == 0:
            raise PermissionError("[WinError 32] the old clip is open in a player")
        raise RuntimeError("manim failed on ch01_market_making.py: ValueError: boom")

    out = io.StringIO()
    render_chapter = failing
    try:
        with redirect_stdout(out):
            code = main(["--chapters", "0", "1", "--join"])
    finally:
        render_chapter = real
    text = out.getvalue()
    assert code == 1 and tried == [0, 1], (code, tried)  # neither was retried: no text race
    assert "chapter 0 failed: PermissionError" in text and "chapter 1 failed: RuntimeError" in text
    assert "join skipped" in text and "joined" not in text


def test_write_script():
    with tempfile.TemporaryDirectory(prefix="render_test_", ignore_cleanup_errors=True) as d:
        tmp = Path(d)
        (tmp / "captions").mkdir()
        logs = {0: {"chapter": 0, "duration": 30.0, "beats": [
                    {"t": 0.0, "text": "First caption.", "hold": 2.5, "anim": 1.0},
                    {"t": 3.5, "text": None, "hold": 0.5, "anim": 1.0}]},
                1: {"chapter": 1, "duration": 90.0, "beats": [
                    {"t": 4.0, "text": "Second chapter's caption.", "hold": 2.5, "anim": 1.0}]}}
        for n, log in logs.items():
            (tmp / "captions" / f"ch{n:02d}.json").write_text(json.dumps(log), encoding="utf-8")
        script = write_script(tmp / "script.md", captions_dir=tmp / "captions")
        text = script.read_text(encoding="utf-8")
        assert text.index("## 0 · Title and road map") < text.index("## 1 · Kalshi and market making")
        assert "00:00" in text
        assert "00:34" in text  # chapter 1 starts after chapter 0's 30 s


def test_no_literal_money():
    for f in VIDEO.glob("ch*.py"):
        assert not re.search(r"\$\s?-?\d+\.\d{2}", f.read_text(encoding="utf-8")), f


TESTS = [test_smoke_render, test_offframe_raises, test_check_flags_short_caption, test_join,
         test_probe_mismatches, test_final_clips, test_render_retrying, test_main_keeps_going,
         test_write_script, test_no_literal_money]


def run_unit_tests():
    for t in TESTS:
        t()
    print(f"unit tests (render): all {len(TESTS)} pass")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run_unit_tests()
    else:
        sys.exit(main(sys.argv[1:]))
