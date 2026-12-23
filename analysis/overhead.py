"""
analysis/overhead.py

Computes computational-overhead metrics for EVERY experiment log found
(all methods x datasets x models x seeds x IID/non-IID), not just a single
method pair:
    - communication rounds (from *_log.csv, comm_rounds column)
    - variance-computation events (from *_sync_history.csv, only non-empty
      for adalocalsgd)
    - comm rounds per epoch

If real-timing data exists (results/timing_summary.csv, written by
--timing runs of main.py / noniidmain.py), its sync/epoch timings are
merged in as well.

Output: results/overhead_summary.csv
"""

import os

import pandas as pd

from analysis.discovery import iter_experiment_logs
from common.robust_io import atomic_write_csv


def compute_all(logs_dir="logs", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    rows = []

    for meta in iter_experiment_logs(logs_dir):
        log_path = meta["path"]
        if os.path.getsize(log_path) == 0:
            continue
        try:
            df = pd.read_csv(log_path)
        except pd.errors.EmptyDataError:
            continue
        if df.empty or "comm_rounds" not in df.columns:
            continue

        comm_rounds = int(df["comm_rounds"].iloc[-1])
        epochs = int(df["epoch"].iloc[-1]) if "epoch" in df.columns else len(df)

        sync_path = log_path.replace("_log.csv", "_sync_history.csv")
        variance_events = 0
        if os.path.exists(sync_path) and os.path.getsize(sync_path) > 0:
            try:
                sync_df = pd.read_csv(sync_path)
            except pd.errors.EmptyDataError:
                sync_df = pd.DataFrame()
            variance_events = len(sync_df) if "variance" in sync_df.columns else 0

        row = {
            "dataset": meta["dataset"],
            "model": meta["model"],
            "method": meta["method"],
            "seed": meta["seed"],
            "scheduler": meta["scheduler"],
            "workers": meta["workers"],
            "partition": meta["partition"],
            "epochs": epochs,
            "communication_rounds": comm_rounds,
            "variance_computation_events": variance_events,
            "comm_rounds_per_epoch": comm_rounds / epochs if epochs else float("nan"),
        }
        rows.append(row)

    overhead_df = pd.DataFrame(rows)

    timing_path = os.path.join(results_dir, "timing_summary.csv")
    if os.path.exists(timing_path) and not overhead_df.empty:
        try:
            timing_df = pd.read_csv(timing_path)
        except pd.errors.EmptyDataError:
            timing_df = pd.DataFrame()
        merge_cols = ["method", "seed", "dataset", "model", "workers"]
        if not timing_df.empty and all(c in timing_df.columns for c in merge_cols):
            timing_cols = [c for c in timing_df.columns
                           if c in merge_cols or c in (
                               "training_time_sec", "validation_time_sec",
                               "communication_time_sec", "avg_epoch_time_sec",
                               "avg_sync_time_sec", "total_runtime_sec", "peak_memory_mb")]
            overhead_df = overhead_df.merge(timing_df[timing_cols], on=merge_cols, how="left")

    atomic_write_csv(overhead_df, os.path.join(results_dir, "overhead_summary.csv"), index=False)
    return overhead_df


if __name__ == "__main__":
    result = compute_all()
    print(f"Wrote results/overhead_summary.csv ({len(result)} rows across "
          f"{result['method'].nunique() if not result.empty else 0} methods).")
