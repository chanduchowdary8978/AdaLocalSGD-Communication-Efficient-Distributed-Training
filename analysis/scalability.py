"""
analysis/scalability.py

Computes strong-scaling speedup and parallel efficiency from
logs/experiment_summary.csv (written by common/engine.py via main.py /
noniidmain.py), which now includes a `workers` column and real wall-clock
timing (`total_wall_clock_sec`) whenever a run used --timing.

For each (dataset, model, method, distribution, seed) group with more than
one worker count present, the smallest worker count in that group is the
baseline:
    speedup(w)      = time(w_base) / time(w)
    ideal_speedup(w)= w / w_base
    efficiency(w)   = speedup(w) / ideal_speedup(w)   (1.0 = perfect scaling)

This is STRONG scaling (fixed total dataset size, more simulated workers) —
see scripts/run_reviewer1.py's module docstring for why weak scaling isn't
computed here.

Output: results/scalability_report.csv, results/scalability_summary.csv
"""

import os

import pandas as pd

from common.robust_io import atomic_write_csv


def compute_all(logs_dir="logs", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(logs_dir, "experiment_summary.csv")

    rows = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            df = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()

        needed = {"dataset", "model", "method", "distribution", "seed", "workers", "total_wall_clock_sec", "status"}
        if not df.empty and needed <= set(df.columns):
            df = df[df["status"] == "success"].dropna(subset=["workers", "total_wall_clock_sec"])
            group_cols = ["dataset", "model", "method", "distribution", "seed"]
            for keys, group in df.groupby(group_cols):
                group = group.sort_values("workers")
                worker_counts = group["workers"].unique()
                if len(worker_counts) < 2:
                    continue  # need at least 2 worker counts to measure scaling
                base_workers = worker_counts.min()
                base_time = group.loc[group["workers"] == base_workers, "total_wall_clock_sec"].mean()
                if not base_time or base_time != base_time or base_time <= 0:
                    continue
                for w in worker_counts:
                    t = group.loc[group["workers"] == w, "total_wall_clock_sec"].mean()
                    if not t or t != t or t <= 0:
                        continue
                    speedup = base_time / t
                    ideal = w / base_workers
                    efficiency = speedup / ideal if ideal else float("nan")
                    row = dict(zip(group_cols, keys))
                    row.update({
                        "base_workers": int(base_workers), "workers": int(w),
                        "base_wall_clock_sec": base_time, "wall_clock_sec": t,
                        "speedup": speedup, "ideal_speedup": ideal,
                        "parallel_efficiency": efficiency,
                    })
                    rows.append(row)

    report = pd.DataFrame(rows)
    atomic_write_csv(report, os.path.join(results_dir, "scalability_report.csv"), index=False)

    if not report.empty:
        summary = report.groupby(["dataset", "model", "method", "distribution", "workers"]).agg(
            mean_speedup=("speedup", "mean"), std_speedup=("speedup", "std"),
            mean_efficiency=("parallel_efficiency", "mean"), std_efficiency=("parallel_efficiency", "std"),
            n_seeds=("seed", "nunique"),
        ).reset_index()
        atomic_write_csv(summary, os.path.join(results_dir, "scalability_summary.csv"), index=False)

    return report


if __name__ == "__main__":
    result = compute_all()
    if result.empty:
        print("No scalability data yet — need >=2 worker counts of --timing runs for the same "
              "dataset/model/method/distribution/seed (see scripts/run_reviewer1.py's scalability sweep).")
    else:
        print(result.to_string(index=False))
