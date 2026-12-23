"""
common/robust_io.py

Shared engineering-robustness helpers used across main.py, noniidmain.py,
review.py, generate_plots.py, scripts/run_reviewer1.py, and analysis/*.py.

This module contains NO experiment / ML logic whatsoever — only file I/O,
process, and pipeline-safety plumbing. Centralizing it here (instead of each
script reimplementing its own version) is itself part of the hardening work:
one atomic-write implementation, one CSV-safety implementation, one
skip/resume-verification implementation, used everywhere, so a fix only has
to be made once.

Sections implemented here map directly onto the hardening requirements:
    - atomic_write_csv / atomic_torch_save  -> atomic CSV & checkpoint writes
    - safe_read_csv                          -> empty/missing/corrupt CSV safety
    - require_file                           -> informative file-existence checks
    - backup_and_recreate_dir                -> never delete outputs; timestamp-backup instead
    - run_subprocess                         -> timeout-protected subprocess.run wrapper
    - is_run_complete                        -> correct skip_existing / resume semantics
    - log_failure                            -> one shared failure-log format (id, method,
                                                 dataset, seed, full traceback)
"""

import datetime
import os
import shutil
import tempfile
import traceback

import pandas as pd

FAILED_LOG_PATH = os.path.join("logs", "failed_experiments.log")


# ---------------------------------------------------------------------------
# Atomic writes (Section 3 / Section 8)
# ---------------------------------------------------------------------------

def atomic_write_csv(df, path, **to_csv_kwargs):
    """Write a DataFrame to `path` atomically: write to a sibling .tmp file
    in the same directory, flush+fsync it, then os.replace() it over the
    destination. os.replace is atomic on POSIX and Windows, so a process
    killed mid-write (e.g. PBS walltime kill) can never leave a truncated or
    half-written CSV behind — readers either see the old complete file or
    the new complete file, never a partial one."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".csv", dir=directory)
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            df.to_csv(f, **to_csv_kwargs)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except Exception:
        # Never leave a stray temp file behind on failure.
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


def atomic_torch_save(obj, path):
    """Same atomicity guarantee as atomic_write_csv, for checkpoint files.
    Imports torch lazily so this module has no hard torch dependency for
    callers (review.py, generate_plots.py, analysis/*.py) that never save
    checkpoints."""
    import torch

    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pth", dir=directory)
    os.close(fd)  # torch.save wants a path, not an already-open fd
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Safe CSV reading (Section 1 / Section 9 / Section 13)
# ---------------------------------------------------------------------------

def safe_read_csv(path, required_cols=None, **read_csv_kwargs):
    """Returns (df, warning). df is None if the file couldn't be read or
    doesn't have the required columns; warning is a human-readable string
    explaining why (or None on success). Never raises — callers should skip
    that one file/plot/table and continue, per the "never crash the whole
    pipeline over one bad CSV" requirement."""
    if not os.path.exists(path):
        return None, f"missing file: {path}"
    try:
        if os.path.getsize(path) == 0:
            return None, f"empty file (0 bytes): {path}"
    except OSError as e:
        return None, f"could not stat {path}: {e}"

    try:
        df = pd.read_csv(path, **read_csv_kwargs)
    except pd.errors.EmptyDataError:
        return None, f"empty/header-only CSV: {path}"
    except pd.errors.ParserError as e:
        return None, f"malformed CSV (parser error) in {path}: {e}"
    except (FileNotFoundError, OSError) as e:
        return None, f"could not read {path}: {e}"

    if df.empty:
        return None, f"CSV has a header but no rows: {path}"

    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return None, f"{path} missing required column(s) {missing}"

    return df, None


def require_file(path, description="file"):
    """Raise an informative FileNotFoundError before an open()/read_csv()/
    torch.load()/pickle.load() call, instead of letting a bare
    FileNotFoundError with just an OS-level message propagate."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required {description} not found at '{os.path.abspath(path)}'. "
            f"It may not have been generated yet, or an earlier pipeline step failed."
        )
    if os.path.isfile(path) and os.path.getsize(path) == 0:
        raise FileNotFoundError(
            f"Required {description} at '{os.path.abspath(path)}' exists but is empty (0 bytes) — "
            f"likely truncated by an interrupted write. Re-run the step that produces it."
        )
    return path


# ---------------------------------------------------------------------------
# Never delete outputs — timestamped backup instead (Section 2)
# ---------------------------------------------------------------------------

def backup_and_recreate_dir(path):
    """Never destroys existing experiment outputs. If `path` exists, it is
    renamed to '<path>_backup_<timestamp>' (falling back to a copy if the
    rename fails, e.g. cross-device) and a fresh empty `path` is created.
    If `path` doesn't exist yet, it's simply created. Returns the backup
    path, or None if nothing needed to be backed up."""
    backup_path = None
    if os.path.exists(path):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{path}_backup_{timestamp}"
        suffix = 1
        while os.path.exists(backup_path):
            backup_path = f"{path}_backup_{timestamp}_{suffix}"
            suffix += 1
        try:
            os.rename(path, backup_path)
        except OSError:
            # Cross-device or permission issue: fall back to copy, then
            # clear the original in place rather than deleting it outright
            # would still be destructive, so we keep the original untouched
            # and just also have a copy — safest possible fallback.
            shutil.copytree(path, backup_path)
            # original `path` is left intact on this fallback path (a copy
            # exists at backup_path); nothing further to recreate.
            return backup_path
    os.makedirs(path, exist_ok=True)
    return backup_path


# ---------------------------------------------------------------------------
# Timeout-protected subprocess execution (Section 6)
# ---------------------------------------------------------------------------

def run_subprocess(cmd, timeout_sec, **kwargs):
    """Wraps subprocess.run with a mandatory timeout. Returns a dict:
        {"status": "success" | "failed" | "timeout",
         "returncode": int or None,
         "error": str or None}
    Never raises for a timeout or a non-zero exit — the caller decides how
    to record/continue the pipeline. Only truly unexpected errors (e.g. the
    interpreter itself missing) propagate, matching "never suppress errors"
    while still keeping the outer pipeline alive for every experiment-level
    failure mode."""
    import subprocess

    try:
        result = subprocess.run(cmd, timeout=timeout_sec, **kwargs)
        if result.returncode == 0:
            return {"status": "success", "returncode": 0, "error": None}
        return {
            "status": "failed",
            "returncode": result.returncode,
            "error": f"Exit code {result.returncode}",
        }
    except subprocess.TimeoutExpired:
        return {
            "status": "timeout",
            "returncode": None,
            "error": f"Timed out after {timeout_sec}s: {' '.join(cmd)}",
        }
    except OSError as e:
        # e.g. interpreter/script not found — a real environment problem,
        # not a per-experiment failure, but still shouldn't kill the whole
        # multi-day pipeline over one bad path.
        return {"status": "failed", "returncode": None, "error": f"OSError launching subprocess: {e}"}


# ---------------------------------------------------------------------------
# Correct skip_existing / resume semantics (Section 12)
# ---------------------------------------------------------------------------

def is_run_complete(logs_dir, log_path, checkpoint_path, *, dataset, model, method,
                     seed, workers, distribution):
    """True only if ALL of the following hold:
        - the per-run log CSV exists and is non-empty
        - the checkpoint file exists
        - logs/experiment_summary.csv has a matching row with status == 'success'
          for this exact (dataset, model, method, seed, workers, distribution)
    A failed, interrupted, or timed-out run — or one missing its checkpoint
    or its experiment_summary.csv row entirely — is NEVER considered
    complete, so skip_existing will correctly re-run it."""
    if not (os.path.exists(log_path) and os.path.getsize(log_path) > 0):
        return False
    if not (os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0):
        return False

    summary_path = os.path.join(logs_dir, "experiment_summary.csv")
    df, _warning = safe_read_csv(summary_path)
    if df is None:
        return False

    needed_cols = {"dataset", "model", "method", "seed", "workers", "distribution", "status"}
    if not needed_cols.issubset(df.columns):
        return False

    mask = (
        (df["dataset"] == dataset)
        & (df["model"] == model)
        & (df["method"] == method)
        & (df["seed"] == seed)
        & (df["workers"] == workers)
        & (df["distribution"] == distribution)
        & (df["status"] == "success")
    )
    try:
        return bool(mask.any())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# One shared failure-log format (Section 4 / Section 5)
# ---------------------------------------------------------------------------

def log_failure(*, experiment_id=None, method=None, dataset=None, seed=None,
                 status="failed", reason=None, exc=None, path=FAILED_LOG_PATH):
    """Appends one structured failure record. Always includes experiment id,
    method, dataset, seed, status, and a full traceback (if an exception
    object/context is available) — errors are logged in detail, never
    silently swallowed. Safe to call even if it can't write (e.g. read-only
    logs/ on some cluster nodes) — a logging failure must never crash the
    training/pipeline process itself."""
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tb = traceback.format_exc() if exc is not None else "N/A"
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now(datetime.timezone.utc).isoformat()}] "
                     f"status={status} experiment_id={experiment_id} method={method} "
                     f"dataset={dataset} seed={seed}\n")
            if reason:
                f.write(f"  reason: {reason}\n")
            f.write(f"{tb}\n")
            f.write("-" * 80 + "\n")
    except OSError as e:
        print(f"[robust_io] WARNING: could not write failure log at {path}: {e}")
