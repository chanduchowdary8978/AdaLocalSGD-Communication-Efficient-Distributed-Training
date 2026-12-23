"""
scripts/run_reviewer1.py

The complete, automated Reviewer-1 benchmarking pipeline. Running

    python scripts/run_reviewer1.py

is the only command a user needs — everything else (which experiments to
run, skipping ones already done, building comparison tables, statistical
tests, scalability analysis, and publication figures) happens automatically.

Every run goes through the exact same main.py / noniidmain.py entry points
as a manual invocation (via common/engine.py) — there is no separate
training code path here, so results are identical to running those scripts
by hand.

TWO SWEEPS, not one giant cross product
----------------------------------------
Crossing every dataset x model x method x seed x worker-count would be
3 x 2 x 11 x 5 x 4 x 2 = 2640 runs, which conflates two different questions
(method/dataset/model comparison vs. worker scalability) and makes neither
one affordable to actually run. Instead:

  1. MAIN SWEEP — datasets x models x methods x seeds x {IID, Non-IID} at
     the default worker count (4). This is the primary accuracy /
     communication / statistical-significance comparison.
  2. SCALABILITY SWEEP — {2, 4, 8, 16} workers x a representative subset of
     methods (local_100, fedavg, adalocalsgd — plain / weighted / adaptive
     aggregation, covering the three aggregation families) on one
     dataset/model x {IID, Non-IID}, across the main seeds. This measures
     speedup and parallel efficiency without re-running the entire method
     grid at every worker count.

Both are fully configurable via CLI flags; see --help. This design mirrors
how scalability ablations are actually reported in papers (a separate
section/table, not a further split of the main results table).

Note on "strong" vs "weak" scaling: because this is a single-process
simulated-worker framework with a fixed total dataset size, the
scalability sweep measures STRONG scaling (same total data, more
simulated workers) by construction. Weak scaling (data size growing with
worker count) is out of scope for a single-machine simulation and is not
computed.
"""

import argparse
import datetime
import os
import sys
import time
import warnings

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import statistics as stats_mod
from analysis import overhead as overhead_mod
from analysis import tables as tables_mod
from analysis import plotting_pub as plot_mod
from analysis import scalability as scalability_mod
from analysis.discovery import load_results_table
from common.methods import REVIEWER1_METHODS
from common.csv_logger import pipeline_logger, flush_all
from common.paths import build_output_paths
from common.robust_io import (
    FAILED_LOG_PATH, atomic_write_csv, is_run_complete, log_failure, run_subprocess,
)

SEEDS = [42, 123, 999, 2025, 7777]
METHODS = list(REVIEWER1_METHODS)  # 11 methods: local_5..local_100, adalocalsgd, fedavg, fedprox, scaffold, fednova, adacomm
DATASETS = ["cifar10", "cifar100", "tinyimagenet"]
MODELS = ["resnet18", "resnet50"]

WORKER_COUNTS = [2, 4, 8, 16]
SCALABILITY_METHODS = ["local_100", "fedavg", "adalocalsgd"]  # plain / weighted / adaptive aggregation
SCALABILITY_DATASET = "cifar10"
SCALABILITY_MODEL = "resnet18"
SCALABILITY_SEEDS = [42, 123, 999]

# Safely larger than the longest expected single experiment: EPOCHS=100 on
# ResNet-50/CIFAR-100/TinyImageNet with up to 16 simulated workers on a
# single GPU is the slowest case in this sweep. 48h gives generous headroom
# above that on an H100 while still catching a genuinely hung process well
# within a typical multi-day PBS walltime budget.
EXPERIMENT_TIMEOUT_SEC = 48 * 3600


def _fmt_duration(seconds):
    if seconds != seconds or seconds is None:
        return "n/a"
    td = datetime.timedelta(seconds=int(seconds))
    h, rem = divmod(td.seconds + td.days * 86400, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


class ProgressTracker:
    def __init__(self, total):
        self.total = total
        self.completed = 0
        self.successful = 0
        self.failed = 0
        self.skipped = 0
        self.run_durations = []
        self.pipeline_start = time.perf_counter()
        self.bar = tqdm(total=total, desc="Reviewer-1 pipeline", unit="run")

    def announce(self, run_no, dataset, model, method, seed, workers, distribution):
        pct = 100.0 * (run_no - 1) / self.total
        elapsed = time.perf_counter() - self.pipeline_start
        avg = (sum(self.run_durations) / len(self.run_durations)) if self.run_durations else float("nan")
        remaining = avg * (self.total - run_no + 1) if avg == avg else float("nan")
        eta = (datetime.datetime.now() + datetime.timedelta(seconds=remaining)) if remaining == remaining else None

        print("\n" + "=" * 52)
        print(f"Experiment {run_no} / {self.total}")
        print(f"Progress      : {pct:.1f}%")
        print(f"Dataset       : {dataset.upper()}")
        print(f"Model         : {model}")
        print(f"Method        : {method}")
        print(f"Workers       : {workers}")
        print(f"Seed          : {seed}")
        print(f"Distribution  : {distribution}")
        print(f"Total Runtime : {_fmt_duration(elapsed)}")
        print(f"Average Runtime: {_fmt_duration(avg)}")
        print(f"Remaining     : {_fmt_duration(remaining)}")
        print(f"ETA           : {eta.strftime('%Y-%m-%d %H:%M') if eta else 'n/a'}")
        print("=" * 52)

    def record(self, duration, outcome, cmd=None, error=None, run_ctx=None):
        self.completed += 1
        if outcome == "skipped":
            self.skipped += 1
            print("SKIPPED")
            self.bar.update(1)
            return
        self.run_durations.append(duration)
        if outcome == "success":
            self.successful += 1
            print(f"Current Runtime: {_fmt_duration(duration)}")
            print("SUCCESS")
        else:
            self.failed += 1
            print(f"Current Runtime: {_fmt_duration(duration)}")
            print(f"FAILED ({outcome})" if outcome != "failed" else "FAILED")
            ctx = run_ctx or {}
            log_failure(
                experiment_id=ctx.get("experiment_id"), method=ctx.get("method"),
                dataset=ctx.get("dataset"), seed=ctx.get("seed"),
                status=outcome, reason=f"CMD: {' '.join(cmd)}\n  error: {error}",
            )
        self.bar.update(1)

    def close(self):
        self.bar.close()


def _log_pipeline_row(run_index, status):
    """After a run completes, pull its just-written row from
    logs/experiment_summary.csv (buffer_size=1, so it's already flushed)
    and re-log a trimmed version to logs/reviewer_pipeline_summary.csv."""
    path = os.path.join("logs", "experiment_summary.csv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return
    if df.empty:
        return
    last = df.iloc[-1].to_dict()
    row = {
        "timestamp": last.get("timestamp"),
        "experiment_id": last.get("experiment_id"),
        "run_index": run_index,
        "dataset": last.get("dataset"), "model": last.get("model"), "method": last.get("method"),
        "distribution": last.get("distribution"), "seed": last.get("seed"), "workers": last.get("workers"),
        "final_accuracy": last.get("final_accuracy"), "best_accuracy": last.get("best_accuracy"),
        "comm_rounds": last.get("total_comm_rounds"), "comm_saved_pct": last.get("comm_saved_pct"),
        "wall_clock_sec": last.get("total_wall_clock_sec"),
        "avg_epoch_time_sec": last.get("avg_epoch_time_sec"), "avg_iteration_time_sec": last.get("avg_iteration_time_sec"),
        "gpu_peak_mem_mb": last.get("peak_gpu_mem_mb"), "gpu_avg_util_pct": last.get("avg_gpu_util_pct"),
        "avg_images_per_sec": last.get("avg_images_per_sec"), "avg_batches_per_sec": None,
        "status": status,
    }
    pipeline_logger().log(row)


def _expected_paths(script, method, seed, dataset, model, workers):
    """Thin wrapper over the single shared common/paths.py builder (also
    used by main.py/noniidmain.py), so skip-decisions here can never drift
    out of sync with what those scripts actually write."""
    partition = "noniid" if script == "noniidmain.py" else "iid"
    paths = build_output_paths(
        dataset=dataset, model=model, method=method, seed=seed,
        scheduler="cosine", workers=workers, partition=partition,
    )
    return paths["log"], paths["checkpoint"]


def run_cmd_tracked(cmd, tracker, run_no, dataset, model, method, seed, workers, distribution, skip_existing):
    script = os.path.basename(cmd[1])  # cmd = [sys.executable, "main.py"/"noniidmain.py", --method, ...]
    log_path, ckpt_path = _expected_paths(script, method, seed, dataset, model, workers)
    experiment_id = f"{dataset}_{model}_{method}_{distribution}_seed{seed}"
    run_ctx = {"experiment_id": experiment_id, "method": method, "dataset": dataset, "seed": seed}

    # Only skip if the run TRULY completed successfully: log + checkpoint
    # present AND a matching status='success' row in
    # logs/experiment_summary.csv. A previously failed, interrupted, or
    # timed-out run -- or one missing its checkpoint or summary row -- is
    # always re-run, never skipped (Section 12).
    if skip_existing and is_run_complete(
        "logs", log_path, ckpt_path,
        dataset=dataset, model=model, method=method, seed=seed,
        workers=workers, distribution=distribution,
    ):
        tracker.announce(run_no, dataset, model, method, seed, workers, distribution)
        tracker.record(0.0, "skipped")
        return

    tracker.announce(run_no, dataset, model, method, seed, workers, distribution)
    start = time.perf_counter()

    # No output capture: lets the child's own live dashboard (main.py /
    # noniidmain.py) stream straight to the terminal exactly as it would
    # running standalone, instead of being buffered and hidden until exit.
    # A hard timeout (Section 6) guarantees one hung/runaway experiment can
    # never stall a multi-day PBS pipeline indefinitely.
    outcome = run_subprocess(cmd, timeout_sec=EXPERIMENT_TIMEOUT_SEC)
    duration = time.perf_counter() - start

    status = outcome["status"]  # 'success' | 'failed' | 'timeout'
    tracker.record(duration, status, cmd=cmd, error=outcome["error"], run_ctx=run_ctx)
    _log_pipeline_row(run_no, status)


def _build_cmd(script, method, seed, dataset, model, workers, skip_existing, timing):
    cmd = [sys.executable, script, "--method", method, "--seed", str(seed),
           "--dataset", dataset, "--model", model, "--workers", str(workers)]
    if timing:
        cmd.append("--timing")
    if skip_existing:
        cmd.append("--skip_existing")
    return cmd


def run_main_sweep(datasets, models, methods, seeds, tracker, run_no_start, total,
                    workers=4, skip_existing=True, timing=True):
    run_no = run_no_start
    for dataset in datasets:
        for model in models:
            for method in methods:
                for seed in seeds:
                    run_no += 1
                    run_cmd_tracked(
                        _build_cmd("main.py", method, seed, dataset, model, workers, skip_existing, timing),
                        tracker, run_no, dataset, model, method, seed, workers, "IID", skip_existing,
                    )
                    run_no += 1
                    run_cmd_tracked(
                        _build_cmd("noniidmain.py", method, seed, dataset, model, workers, skip_existing, timing),
                        tracker, run_no, dataset, model, method, seed, workers, "Non-IID", skip_existing,
                    )
    return run_no


def run_scalability_sweep(worker_counts, methods, dataset, model, seeds, tracker, run_no_start,
                           skip_existing=True, timing=True):
    run_no = run_no_start
    for workers in worker_counts:
        for method in methods:
            for seed in seeds:
                run_no += 1
                run_cmd_tracked(
                    _build_cmd("main.py", method, seed, dataset, model, workers, skip_existing, timing),
                    tracker, run_no, dataset, model, method, seed, workers, "IID", skip_existing,
                )
                run_no += 1
                run_cmd_tracked(
                    _build_cmd("noniidmain.py", method, seed, dataset, model, workers, skip_existing, timing),
                    tracker, run_no, dataset, model, method, seed, workers, "Non-IID", skip_existing,
                )
    return run_no


def build_master_summary(logs_dir="logs", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    results_table = load_results_table(logs_dir)

    if results_table.empty:
        warnings.warn("No experiment logs found under logs/ — run without --dry-run first.")
        empty = pd.DataFrame(columns=[
            "dataset", "model", "method", "workers", "condition",
            "mean_final_accuracy", "std_final_accuracy",
            "mean_comm_rounds", "std_comm_rounds", "n_seeds",
        ])
        for name in ["reviewer1_master_summary", "cifar_dataset_comparison",
                     "model_comparison", "method_comparison", "communication_comparison"]:
            atomic_write_csv(empty, os.path.join(results_dir, f"{name}.csv"), index=False)
        return empty

    results_table["condition"] = results_table["partition"].map({"iid": "IID", "noniid": "Non-IID"})

    master = results_table.groupby(["dataset", "model", "method", "workers", "condition"]).agg(
        mean_final_accuracy=("final_accuracy", "mean"),
        std_final_accuracy=("final_accuracy", "std"),
        mean_comm_rounds=("comm_rounds", "mean"),
        std_comm_rounds=("comm_rounds", "std"),
        n_seeds=("seed", "nunique"),
    ).reset_index()

    atomic_write_csv(
        master.sort_values(["dataset", "model", "method", "workers", "condition"]),
        os.path.join(results_dir, "reviewer1_master_summary.csv"), index=False)
    atomic_write_csv(
        master.sort_values(["dataset", "model", "method", "workers", "condition"]),
        os.path.join(results_dir, "cifar_dataset_comparison.csv"), index=False)
    atomic_write_csv(
        master.sort_values(["model", "dataset", "method", "workers", "condition"]),
        os.path.join(results_dir, "model_comparison.csv"), index=False)
    atomic_write_csv(
        master.sort_values(["method", "dataset", "model", "workers", "condition"]),
        os.path.join(results_dir, "method_comparison.csv"), index=False)
    atomic_write_csv(
        master[["dataset", "model", "method", "workers", "condition",
                "mean_comm_rounds", "std_comm_rounds", "n_seeds"]],
        os.path.join(results_dir, "communication_comparison.csv"), index=False)

    return master


def _run_stage(name, fn):
    """Runs one post-processing stage (statistics, overhead, scalability,
    tables, figures). If it raises, the failure is logged with full
    traceback and every OTHER stage still runs -- one missing/corrupt CSV
    or one bad figure must never take down the rest of report generation
    (Section 13/14)."""
    try:
        fn()
    except Exception as e:
        print(f"[run_reviewer1] WARNING: stage '{name}' failed: {e}")
        log_failure(status="failed", reason=f"post-processing stage '{name}' failed", exc=e)


def print_final_summary(tracker, total, pipeline_elapsed):
    print("\n" + "=" * 52)
    print("Reviewer-1 Pipeline Completed")
    print("=" * 52)
    if tracker is not None:
        print(f"Total Experiments : {total}")
        print(f"Completed         : {tracker.completed}")
        print(f"Successful        : {tracker.successful}")
        print(f"Skipped           : {tracker.skipped}")
        print(f"Failed            : {tracker.failed}")
        avg = (sum(tracker.run_durations) / len(tracker.run_durations)) if tracker.run_durations else float("nan")
        print(f"Total Wall-Clock Runtime      : {_fmt_duration(pipeline_elapsed)}")
        print(f"Average Runtime Per Experiment: {_fmt_duration(avg)}")
        if tracker.failed:
            print(f"\nFailed experiments logged to: {FAILED_LOG_PATH}")
    print("\nGenerated Files:")
    print("  logs/experiment_summary.csv, logs/epoch_metrics.csv, logs/iteration_metrics.csv")
    print("  logs/reviewer_pipeline_summary.csv, logs/metadata.csv")
    print("  results/statistics_summary.csv, results/statistical_significance.csv")
    print("  results/scalability_report.csv")
    print("  results/timing_summary.csv, results/overhead_summary.csv")
    print("  results/*.md                     (publication tables)")
    print("  plots/pub_*.png, plots/pub_*.pdf  (publication figures)")
    print("=" * 52)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                         help="Skip training; only rebuild tables/stats/figures from existing logs.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--no-timing", action="store_true",
                         help="Don't pass --timing to each run (skips results/timing_summary.csv detail).")
    parser.add_argument("--no-skip-existing", action="store_true",
                         help="Re-run everything even if outputs already exist (default: skip completed runs).")
    parser.add_argument("--no-scalability", action="store_true",
                         help="Skip the dedicated worker-scalability sweep (2/4/8/16 workers).")
    parser.add_argument("--worker-counts", nargs="+", type=int, default=WORKER_COUNTS)
    parser.add_argument("--scalability-methods", nargs="+", default=SCALABILITY_METHODS, choices=METHODS)
    parser.add_argument("--scalability-seeds", nargs="+", type=int, default=SCALABILITY_SEEDS)
    args = parser.parse_args()

    skip_existing = not args.no_skip_existing
    use_timing = not args.no_timing

    main_total = len(args.datasets) * len(args.models) * len(args.methods) * len(args.seeds) * 2
    scal_total = 0 if args.no_scalability else (
        len(args.worker_counts) * len(args.scalability_methods) * len(args.scalability_seeds) * 2)
    total = main_total + scal_total

    pipeline_start = time.perf_counter()
    tracker = None

    if not args.dry_run:
        tracker = ProgressTracker(total)
        run_no = run_main_sweep(args.datasets, args.models, args.methods, args.seeds,
                                 tracker, 0, total, workers=4,
                                 skip_existing=skip_existing, timing=use_timing)
        if not args.no_scalability:
            run_scalability_sweep(args.worker_counts, args.scalability_methods,
                                   SCALABILITY_DATASET, SCALABILITY_MODEL, args.scalability_seeds,
                                   tracker, run_no, skip_existing=skip_existing, timing=use_timing)
        tracker.close()
        flush_all()

    _run_stage("build_master_summary", build_master_summary)
    _run_stage("statistics", stats_mod.compute_all)
    _run_stage("overhead", overhead_mod.compute_all)
    _run_stage("scalability", scalability_mod.compute_all)
    _run_stage("tables", tables_mod.generate_all_tables)
    _run_stage("reviewer1_figures", plot_mod.generate_reviewer1_figures)
    _run_stage("scalability_figures", plot_mod.generate_scalability_figures)

    print_final_summary(tracker, total, time.perf_counter() - pipeline_start)


if __name__ == "__main__":
    main()
