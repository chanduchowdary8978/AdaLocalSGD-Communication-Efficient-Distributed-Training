"""
common/csv_logger.py

Additive experiment telemetry logging: iteration-level, epoch-level,
experiment-level, and pipeline-level CSVs, plus a run-metadata CSV. These
are entirely separate from (and never modify) the original
logs/<method>_..._log.csv / _sync_history.csv files that review.py,
generate_plots.py, and analysis/*.py already depend on.

Design:
    - Append-only, header-written-once. If a file already exists (e.g. a
      previous run, or resuming after an interruption), the header is NOT
      rewritten and new rows are appended — nothing is ever overwritten.
    - Small in-memory buffer per logger (flushed periodically and on
      shutdown) to keep per-iteration disk I/O cheap without risking data
      loss: flush() is registered with atexit and should also be called
      from any except/finally block around training.
    - One process-wide logger instance per file path (get_logger), so every
      experiment in a `run_reviewer1.py` sweep appends to the SAME five
      files rather than creating new ones per run.
    - Schemas are defined once here (*_FIELDS) so adding a new metric later
      means editing one list, not hunting through the training loop.
"""

import atexit
import csv
import os
import threading

LOGS_DIR = "logs"

ITERATION_FIELDS = [
    "timestamp", "wall_clock_time_sec", "experiment_id", "dataset", "model", "method",
    "distribution", "seed", "workers", "epoch", "batch", "global_iteration",
    "train_loss", "learning_rate", "gradient_norm", "weight_norm",
    "data_loading_time_sec", "forward_time_sec", "backward_time_sec",
    "optimizer_time_sec", "sync_time_sec", "iteration_time_sec", "avg_iteration_time_sec",
    "images_per_sec", "batches_per_sec",
    "gpu_util_pct", "gpu_mem_used_mb", "cpu_pct", "ram_used_gb",
    "comm_round", "bytes_sent", "bytes_received",
]

EPOCH_FIELDS = [
    "timestamp", "experiment_id", "dataset", "model", "method", "distribution", "seed", "workers",
    "epoch", "train_loss", "val_loss", "test_acc", "learning_rate",
    "epoch_time_sec", "avg_epoch_time_sec", "fastest_epoch_sec", "slowest_epoch_sec",
    "comm_rounds", "sync_count", "best_accuracy", "best_epoch",
    "wall_clock_time_sec", "gpu_mem_peak_mb", "gpu_util_avg_pct",
    "cpu_util_avg_pct", "ram_util_avg_gb",
]

EXPERIMENT_FIELDS = [
    "timestamp", "experiment_id", "dataset", "model", "method", "distribution", "seed", "workers",
    "final_accuracy", "best_accuracy", "best_epoch",
    "final_train_loss", "final_val_loss",
    "total_epochs", "total_iterations", "total_comm_rounds", "total_syncs", "comm_saved_pct",
    "total_wall_clock_sec", "avg_epoch_time_sec", "avg_iteration_time_sec",
    "fastest_iteration_sec", "slowest_iteration_sec", "fastest_epoch_sec", "slowest_epoch_sec",
    "total_images_processed", "avg_images_per_sec",
    "peak_gpu_mem_mb", "avg_gpu_util_pct", "avg_cpu_pct", "avg_ram_gb",
    "total_sync_time_sec", "checkpoint_path", "random_seed", "status",
]

PIPELINE_FIELDS = [
    "timestamp", "experiment_id", "run_index", "dataset", "model", "method", "distribution", "seed", "workers",
    "final_accuracy", "best_accuracy", "comm_rounds", "comm_saved_pct",
    "wall_clock_sec", "avg_epoch_time_sec", "avg_iteration_time_sec",
    "gpu_peak_mem_mb", "gpu_avg_util_pct", "avg_images_per_sec", "avg_batches_per_sec", "status",
]

METADATA_FIELDS = [
    "timestamp", "experiment_id",
    "python_version", "torch_version", "cuda_version", "cudnn_version",
    "gpu_name", "cpu_name", "ram_total_gb", "os", "hostname",
    "git_commit", "git_branch",
    "training_start", "training_finish", "command",
    "dataset", "model", "method", "distribution", "random_seed",
    "batch_size", "workers", "optimizer", "scheduler",
    "learning_rate", "weight_decay", "momentum", "mixed_precision", "dataset_path",
]


class AppendCSVLogger:
    def __init__(self, path, fieldnames, buffer_size=20):
        self.path = path
        self.fieldnames = fieldnames
        self.buffer_size = buffer_size
        self._buffer = []
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._write_header_if_needed()
        atexit.register(self.flush)

    def _write_header_if_needed(self):
        needs_header = (not os.path.exists(self.path)) or os.path.getsize(self.path) == 0
        if needs_header:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, row):
        full_row = {k: row.get(k, None) for k in self.fieldnames}
        with self._lock:
            self._buffer.append(full_row)
            should_flush = len(self._buffer) >= self.buffer_size
        if should_flush:
            self.flush()

    def flush(self):
        with self._lock:
            if not self._buffer:
                return
            rows, self._buffer = self._buffer, []
        try:
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writerows(rows)
        except Exception as e:
            # Logging must never crash training; surface the problem but keep going.
            print(f"[csv_logger] WARNING: failed to flush {self.path}: {e}")


_LOGGERS = {}
_REGISTRY_LOCK = threading.Lock()


def get_logger(name, fieldnames, buffer_size=20, logs_dir=LOGS_DIR):
    path = os.path.join(logs_dir, f"{name}.csv")
    with _REGISTRY_LOCK:
        if path not in _LOGGERS:
            _LOGGERS[path] = AppendCSVLogger(path, fieldnames, buffer_size)
        return _LOGGERS[path]


def flush_all():
    with _REGISTRY_LOCK:
        loggers = list(_LOGGERS.values())
    for logger in loggers:
        logger.flush()


def iteration_logger(logs_dir=LOGS_DIR):
    return get_logger("iteration_metrics", ITERATION_FIELDS, buffer_size=50, logs_dir=logs_dir)


def epoch_logger(logs_dir=LOGS_DIR):
    return get_logger("epoch_metrics", EPOCH_FIELDS, buffer_size=1, logs_dir=logs_dir)


def experiment_logger(logs_dir=LOGS_DIR):
    return get_logger("experiment_summary", EXPERIMENT_FIELDS, buffer_size=1, logs_dir=logs_dir)


def pipeline_logger(logs_dir=LOGS_DIR):
    return get_logger("reviewer_pipeline_summary", PIPELINE_FIELDS, buffer_size=1, logs_dir=logs_dir)


def metadata_logger(logs_dir=LOGS_DIR):
    return get_logger("metadata", METADATA_FIELDS, buffer_size=1, logs_dir=logs_dir)
