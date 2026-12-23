"""
common/metadata.py

Collects one row of environment + hyperparameter metadata per experiment
and appends it to logs/metadata.csv (via common/csv_logger). Cheap, called
once per run (not in the hot loop).
"""

import datetime
import subprocess
import sys

from common.csv_logger import metadata_logger
from common.hardware import static_system_info


def _git_info():
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    return _run(["git", "rev-parse", "HEAD"]), _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])


def write_metadata(args, experiment_id, training_start, training_finish, dataset_path=None):
    sysinfo = static_system_info()
    commit, branch = _git_info()

    row = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "python_version": sysinfo["python_version"],
        "torch_version": sysinfo["torch_version"],
        "cuda_version": sysinfo["cuda_version"],
        "cudnn_version": sysinfo["cudnn_version"],
        "gpu_name": sysinfo["gpu_name"],
        "cpu_name": sysinfo["cpu_name"],
        "ram_total_gb": sysinfo["ram_total_gb"],
        "os": sysinfo["os"],
        "hostname": sysinfo["hostname"],
        "git_commit": commit,
        "git_branch": branch,
        "training_start": training_start,
        "training_finish": training_finish,
        "command": " ".join(sys.argv),
        "dataset": args.dataset,
        "model": args.model,
        "method": args.method,
        "distribution": getattr(args, "_distribution_label", None),
        "random_seed": args.seed,
        "batch_size": 128,
        "workers": args.workers,
        "optimizer": "SGD",
        "scheduler": args.scheduler,
        "learning_rate": 0.1,
        "weight_decay": 1e-4,
        "momentum": 0.9,
        "mixed_precision": False,
        "dataset_path": dataset_path,
    }
    metadata_logger().log(row)
