"""Shared pieces of the final-report analyses (the TA's feedback on the presentation, Dec 2026).

real_makers.py, fixed_spread.py and answer_key.py each run on the training games first and then
once on the test games, like the main test: every choice is fixed before a test game is read,
the test run happens once, and its results are never overwritten. Nothing here writes to
data/processed; outputs go to final/results.

Run:  uv run --group video python final/common.py      # unit tests
"""

import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import backtest as bt          # noqa: E402  (src/ is on the path from here on)
import backtest_batch as bb    # noqa: E402
import batch_compare as bc     # noqa: E402
import lead_lag as ll          # noqa: E402
import tune                    # noqa: E402
from quoting import Params     # noqa: E402

RESULTS = HERE / "results"
SPLITS = {"train": (bc.GAMES_PATH, bb.TRAIN_DIR), "test": (bc.HELDOUT_PATH, bb.HELDOUT_DIR)}
TUNE_PATH = bc.PROCESSED / "tune_train.parquet"            # training sweep (read only)
HELDOUT_RESULTS = bc.PROCESSED / "heldout_results.parquet"  # the one test run (read only)
WORKERS = max(1, (os.cpu_count() or 2) - 2)
N_BOOT, SEED = 2000, 473
Job = Callable[[pd.DataFrame, pd.DataFrame, dict], pd.DataFrame]


def games(split: str) -> tuple[pd.DataFrame, Path]:
    """(game list, cache folder) for 'train' (803 games) or 'test' (582 games)."""
    path, folder = SPLITS[split]
    return pd.read_parquet(path), folder


def locked() -> Params:
    """The settings locked on 12/1 for the test run (tuned_params.json)."""
    return tune.load_locked()


def _work(task: tuple) -> pd.DataFrame:
    """A worker's task: one cached game (never downloads), run through job."""
    job, row, folder = task
    plays, trades = ll.load_game(row["game_id"], row["ticker"], allowed=False, folder=folder)
    return job(plays, trades, row).assign(game_id=row["game_id"], date=row["date"])


def run_games(split: str, job: Job, workers: int = WORKERS, limit: int | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """job(plays, trades, game row) for every game of split -> (rows with game_id and date,
    failed games with the reason). job must be a module-level function or a partial of one."""
    rows, folder = games(split)
    tasks = [(job, row, folder) for row in rows.head(limit).to_dict("records")]
    tables, failures = [], []

    def record(row: dict, result: Callable[[], pd.DataFrame]) -> None:
        try:
            tables.append(result())
        except Exception as error:
            failures.append({"game_id": row["game_id"], "error": f"{type(error).__name__}: {error}"})
        done = len(tables) + len(failures)
        if done % 100 == 0 or done == len(tasks):
            print(f"  {split}: {done}/{len(tasks)} games ({len(failures)} failed)", flush=True)

    if workers <= 1:
        for task in tasks:
            record(task[1], partial(_work, task))
    else:
        with ProcessPoolExecutor(workers) as pool:
            futures = {pool.submit(_work, task): task[1] for task in tasks}
            for future in as_completed(futures):
                record(futures[future], future.result)
    results = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    return results, pd.DataFrame(failures, columns=["game_id", "error"])


def mean_ci(x: np.ndarray) -> tuple[float, float]:
    """(mean, half-width of a 95% normal interval), like heldout.summarize's ± numbers."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def _resamples(n: int, n_boot: int, seed: int) -> np.ndarray:
    """n_boot rows of n game indices drawn with replacement (the same for a given seed)."""
    return np.random.default_rng(seed).integers(0, n, (n_boot, n))


def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED
             ) -> tuple[float, float, float]:
    """sum(num) / sum(den) with a 95% bootstrap interval, resampling games (rows):
    (ratio, low, high)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    pick = _resamples(len(num), n_boot, seed)
    low, high = np.percentile(num[pick].sum(1) / den[pick].sum(1), [2.5, 97.5])
    return float(num.sum() / den.sum()), float(low), float(high)


def paired_ratio_diff(num_a: np.ndarray, den_a: np.ndarray, num_b: np.ndarray, den_b: np.ndarray,
                      n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """ratio_ci(a) - ratio_ci(b) on the same games, resampled together: (diff, low, high)."""
    a, da, b, db = (np.asarray(v, dtype=float) for v in (num_a, den_a, num_b, den_b))
    pick = _resamples(len(a), n_boot, seed)
    diffs = a[pick].sum(1) / da[pick].sum(1) - b[pick].sum(1) / db[pick].sum(1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(a.sum() / da.sum() - b.sum() / db.sum()), float(low), float(high)


def code_hashes() -> dict[str, str]:
    """sha256 of everything a run depends on: final/*.py, src/*.py and the locked settings,
    keyed by path from the repo root."""
    root = HERE.parent
    files = sorted(HERE.glob("*.py")) + sorted((root / "src").glob("*.py")) + [tune.LOCKED_PATH]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _check_once(name: str, split: str, folder: Path) -> Path:
    """The output path; for the test games, refuse if this run's results or record exist."""
    path = folder / f"{split}_{name}.parquet"
    if split == "test" and (path.exists() or path.with_suffix(".json").exists()):
        raise RuntimeError(f"{path.name} already exists: the test run happens once")
    return path


def preflight(name: str, split: str, folder: Path = RESULTS) -> dict[str, str]:
    """Call before a run: refuses a second test run before computing anything, and returns
    the code's fingerprint as it is when the run starts (pass it to save)."""
    _check_once(name, split, folder)
    return code_hashes()


def save(results: pd.DataFrame, failures: pd.DataFrame, name: str, split: str,
         hashes: dict[str, str], folder: Path = RESULTS, **extra) -> Path:
    """results -> folder/{split}_{name}.parquet, with a record (.json) of when, which code
    (hashes, from preflight) and which games. A test result is written once."""
    path = _check_once(name, split, folder)
    record_path = path.with_suffix(".json")
    folder.mkdir(parents=True, exist_ok=True)
    results.to_parquet(path)
    record = {"ran_at": datetime.now().isoformat(timespec="seconds"), "split": split,
              "games": int(results["game_id"].nunique()) if len(results) else 0,
              "failed": len(failures), "failures": failures["error"].value_counts().to_dict(),
              "code_sha256": hashes, **extra}
    record_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    return path


def load(name: str, split: str, folder: Path = RESULTS) -> pd.DataFrame:
    return pd.read_parquet(folder / f"{split}_{name}.parquet")


def markdown(table: pd.DataFrame, digits: int = 2) -> str:
    """A markdown table (pandas' own needs the tabulate package). NaN prints blank."""
    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            return f"{v:.{digits}f}" if np.isfinite(v) else ""
        return str(v)
    lines = ["| " + " | ".join(map(str, table.columns)) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


# ---------------------------------------------------------------- unit tests

def _raises(error: type[Exception], func, *args, **kwargs) -> bool:
    try:
        func(*args, **kwargs)
    except error:
        return True
    return False


def test_mean_ci() -> None:
    mean, half = mean_ci(np.array([1.0, 2.0, 3.0]))
    assert mean == 2 and np.isclose(half, 1.96 / np.sqrt(3))


def test_ratio_ci() -> None:
    num, den = np.array([1.0, 2.0, 3.0, 6.0]), np.array([1.0, 1.0, 1.0, 1.0])
    ratio, low, high = ratio_ci(num, den)
    assert ratio == 3 and 1 <= low < 3 < high <= 6
    assert ratio_ci(num, den) == ratio_ci(num, den)            # seeded: same every time
    # pooled, not a mean of ratios: one big game counts by its size
    assert ratio_ci(np.array([10.0, 0.0]), np.array([10.0, 1.0]))[0] == 10 / 11


def test_paired_ratio_diff() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert paired_ratio_diff(a, np.ones(3), a, np.ones(3)) == (0, 0, 0)  # same games: exactly 0
    diff, low, high = paired_ratio_diff(a + 1, np.ones(3), a, np.ones(3))
    assert np.allclose([diff, low, high], 1)                    # a constant shift has no spread


def test_save() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = pd.DataFrame({"game_id": ["g1", "g2"], "x": [1.0, 2.0]})
        none = pd.DataFrame(columns=["game_id", "error"])
        hashes = {"final/common.py": "abc"}                      # taken before the run
        save(rows, none, "demo", "train", hashes, folder)
        save(rows, none, "demo", "train", hashes, folder)      # training: rerun freely
        assert preflight("demo", "test", folder) == code_hashes()  # nothing saved yet: go
        path = save(rows, none, "demo", "test", hashes, folder, note="once")
        assert load("demo", "test", folder).equals(rows)
        record = json.loads(path.with_suffix(".json").read_text())
        assert record["games"] == 2 and record["note"] == "once" and record["code_sha256"] == hashes
        assert _raises(RuntimeError, save, rows, none, "demo", "test", hashes, folder)  # never twice
        assert _raises(RuntimeError, preflight, "demo", "test", folder)  # refused before running
        assert preflight("demo", "train", folder)                       # training: always fine


def test_code_hashes() -> None:
    hashes = code_hashes()
    for key in ["final/common.py", "src/backtest.py", "src/quoting.py",
                "data/processed/tuned_params.json"]:
        assert len(hashes[key]) == 64, key


def test_markdown() -> None:
    table = pd.DataFrame({"who": ["a", "b"], "x": [1.234, np.nan]})
    assert markdown(table).splitlines() == ["| who | x |", "|---|---|", "| a | 1.23 |", "| b |  |"]


def test_games() -> None:
    train, test = games("train"), games("test")
    assert len(train[0]) == 803 and len(test[0]) == 582
    assert train[1] == bb.TRAIN_DIR and test[1] == bb.HELDOUT_DIR
    assert train[0]["date"].max() < test[0]["date"].min()       # training is all before test
    assert locked().w == 0.4 and locked().b == 0.6 and locked().jump == 2


TESTS = [test_mean_ci, test_ratio_ci, test_paired_ratio_diff, test_save, test_code_hashes,
         test_markdown, test_games]


def run_unit_tests(tests: list | None = None, module: str = "common") -> None:
    failed = []
    for test in tests or TESTS:
        try:
            test()
        except Exception as error:
            failed.append(f"{test.__name__}: {type(error).__name__}: {error}")
    if failed:
        raise SystemExit(f"unit tests ({module}) FAILED:\n  " + "\n  ".join(failed))
    print(f"unit tests ({module}): all {len(tests or TESTS)} pass")


if __name__ == "__main__":
    run_unit_tests()
