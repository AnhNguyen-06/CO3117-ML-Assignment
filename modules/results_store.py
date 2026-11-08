"""Result CSVs of the experiment batches: column layout, append, read back, and the rerun rule for fallbacks.

One CSV per batch under reports/results/ (E5 and E5final: one per model). Rows are never deleted; a config run
again appends a new row, and load_results keeps the last row of each config by default.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "reports" / "results"
METRICS = ("f1_macro", "accuracy", "precision_kick", "recall_kick", "f1_kick", "roc_auc", "avg_precision")
COLUMNS = (["batch", "config_hash", "config", "model", "git_commit", "run_by", "run_at", "n_rows", "n_folds",
            "fit_time_s"] + [f"{m}_{s}" for m in METRICS for s in ("mean", "std")] + ["notes"])
FALLBACK_NOTE = "fallback: "


def git_commit() -> str:
    """Short HEAD hash, with +dirty when modules/ or configs/ have uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, timeout=10)
    try:
        head = git("rev-parse", "--short", "HEAD")
        if head.returncode != 0:
            return "unknown"
        dirty = git("status", "--porcelain", "--", "modules", "configs").stdout.strip()
        return head.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def fallback_note(fallbacks: list[str]) -> str:
    return FALLBACK_NOTE + ", ".join(fallbacks) if fallbacks else ""


def fallbacks_in_note(notes) -> set[str]:
    """Slot names listed in the 'fallback: a, b' part of a notes cell."""
    for part in str(notes).split("; "):
        if part.startswith(FALLBACK_NOTE):
            return set(part[len(FALLBACK_NOTE):].split(", "))
    return set()


def recorded_fallbacks(path: Path) -> dict[str, set[str]]:
    """config_hash -> fallback slots of its last row in the CSV at path ({} when the file does not exist)."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, keep_default_na=False, na_values=[""], usecols=["config_hash", "notes"])
    return {h: fallbacks_in_note(n if isinstance(n, str) else "") for h, n in zip(df["config_hash"], df["notes"])}


def needs_run(config_hash: str, fallbacks: list[str], done: dict[str, set[str]]) -> bool:
    """Run a config not in the CSV, or one whose last row used a fallback for a slot that now has its module.

    The second case is the rerun rule: a row made while e.g. modules/cleaning.py was missing is replaced (by a newer
    row, see load_results) once cleaning is on the branch, with no force and no change to the config hash.
    """
    if config_hash not in done:
        return True
    return bool(done[config_hash] - set(fallbacks))


def append_row(path: Path, row: dict) -> None:
    pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_results(batch: str | None = None, results_dir: Path | str = RESULTS_DIR, latest: bool = True) -> pd.DataFrame:
    """Read result CSVs: one batch, every E5-*.csv for "E5" (E5final-*.csv for "E5final"), or all when None.

    With latest, a config run more than once (FULL_RUN, or the fallback rerun rule) keeps only its last row.
    """
    results_dir = Path(results_dir)
    if batch is None:
        paths = sorted(results_dir.glob("*.csv"))
    elif batch in ("E5", "E5final"):
        paths = sorted(results_dir.glob(f"{batch}-*.csv"))
    else:
        paths = [results_dir / f"{batch}.csv"]
    paths = [p for p in paths if p.exists()]
    if not paths:
        if batch is None:
            return pd.DataFrame(columns=COLUMNS)
        raise FileNotFoundError(f"No results for batch {batch} in {results_dir}")
    df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in paths], ignore_index=True)
    if latest:
        df = df.drop_duplicates(["batch", "config_hash"], keep="last").reset_index(drop=True)
    return df
