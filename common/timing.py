"""
common/timing.py

Real wall-clock timing instrumentation using time.perf_counter(). Only
active when a script passes --timing; simulated (non-timed) experiments are
completely unaffected, so existing CSV logs and plots never change shape.

Tracks four phases separately, as requested by Reviewer 1:
    - training   time (local forward/backward/optimizer steps)
    - validation time (evaluate() calls)
    - communication time (aggregate + adapt + broadcast, i.e. "sync")
    - per-epoch wall time (training + validation + communication + overhead)

Appends one row per run to results/timing_summary.csv (creates the file
with a header on first use). This file is new (introduced by --timing); its
schema is not part of the project's original backward-compatibility
contract.
"""

import os
import time
import pandas as pd
import torch

from common.robust_io import atomic_write_csv, safe_read_csv


class RunTimer:
    def __init__(self):
        self.epoch_times = []
        self.sync_times = []
        self.train_times = []
        self.val_times = []
        self._epoch_start = None
        self._sync_start = None
        self._train_start = None
        self._val_start = None
        self._run_start = None

    def _sync_cuda(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # --- run / epoch ---
    def start_run(self):
        self._sync_cuda()
        self._run_start = time.perf_counter()

    def start_epoch(self):
        self._sync_cuda()
        self._epoch_start = time.perf_counter()

    def end_epoch(self):
        self._sync_cuda()
        self.epoch_times.append(time.perf_counter() - self._epoch_start)

    # --- training phase ---
    def start_train(self):
        self._sync_cuda()
        self._train_start = time.perf_counter()

    def end_train(self):
        self._sync_cuda()
        self.train_times.append(time.perf_counter() - self._train_start)

    # --- validation phase ---
    def start_val(self):
        self._sync_cuda()
        self._val_start = time.perf_counter()

    def end_val(self):
        self._sync_cuda()
        self.val_times.append(time.perf_counter() - self._val_start)

    # --- communication (sync) phase ---
    def start_sync(self):
        self._sync_cuda()
        self._sync_start = time.perf_counter()

    def end_sync(self):
        self._sync_cuda()
        self.sync_times.append(time.perf_counter() - self._sync_start)

    def total_time(self):
        self._sync_cuda()
        return time.perf_counter() - self._run_start

    @staticmethod
    def _avg(values):
        return (sum(values) / len(values)) if values else float("nan")

    def summary_row(self, meta):
        row = dict(meta)
        row.update({
            "training_time_sec": sum(self.train_times),
            "validation_time_sec": sum(self.val_times),
            "communication_time_sec": sum(self.sync_times),
            "avg_epoch_time_sec": self._avg(self.epoch_times),
            "avg_sync_time_sec": self._avg(self.sync_times),
            "num_sync_events": len(self.sync_times),
            "total_runtime_sec": self.total_time(),
        })
        if torch.cuda.is_available():
            row["peak_memory_mb"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            row["peak_memory_mb"] = float("nan")
        return row


def append_timing_summary(row, results_dir="results", filename="timing_summary.csv"):
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, filename)
    df_row = pd.DataFrame([row])
    existing, _warning = safe_read_csv(path)
    combined = pd.concat([existing, df_row], ignore_index=True) if existing is not None else df_row
    # Atomic (tmp file + os.replace) so a PBS walltime kill mid-write can
    # never leave results/timing_summary.csv truncated or corrupted.
    atomic_write_csv(combined, path, index=False)
