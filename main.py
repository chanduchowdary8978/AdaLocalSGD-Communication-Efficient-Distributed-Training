"""
main.py -- IID training entry point.

Backward compatibility: `python main.py --method local_100 --seed 42`
(and every other pre-existing invocation) produces byte-identical output
paths and CSV schemas to the original project. All Reviewer-1 additions
(--dataset, --model, --workers, --timing, fedavg/fedprox/scaffold/fednova/
adacomm, --skip_existing) are opt-in via new flags that default to the
original behaviour -- running this script directly, with no new flags,
behaves exactly as it always has, including always (re)running rather than
skipping.

The training loop itself lives in common/engine.py, shared with
noniidmain.py, to avoid duplicating the same ~250 lines twice. Output path
construction lives in common/paths.py, shared with noniidmain.py and
scripts/run_reviewer1.py, for the same reason.
"""

import argparse
import datetime
import os
import sys
import traceback

import torch

from common.engine import run_training
from common.methods import ALL_METHOD_CHOICES, resolve_k_init, raise_if_placeholder
from common.timing import append_timing_summary
from common.csv_logger import experiment_logger, flush_all
from common.metadata import write_metadata
from common.paths import build_output_paths
from common.robust_io import atomic_write_csv, atomic_torch_save, is_run_complete, log_failure
from config.dataset_paths import DATASET_PATHS

import pandas as pd

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def output_paths(args):
    return build_output_paths(
        dataset=args.dataset, model=args.model, method=args.method, seed=args.seed,
        scheduler=args.scheduler, workers=args.workers, partition="iid",
    )


def main(args):
    raise_if_placeholder(args.method)

    os.makedirs('logs', exist_ok=True)
    os.makedirs('checkpoints', exist_ok=True)

    paths = output_paths(args)

    if args.skip_existing and is_run_complete(
        "logs", paths["log"], paths["checkpoint"],
        dataset=args.dataset, model=args.model, method=args.method,
        seed=args.seed, workers=args.workers, distribution="IID",
    ):
        print(f"SKIPPED (already completed successfully): {paths['log']}")
        return

    training_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    result = run_training(args, partition="iid", device=DEVICE)
    training_finish = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # Writing outputs is a separate failure mode from training itself (e.g.
    # a full disk, or PBS killing the process mid-write) -- if it fails, log
    # it with the same experiment id/method/dataset/seed/traceback context
    # used for training failures, rather than letting a bare traceback print
    # with no experiment context attached.
    try:
        atomic_write_csv(pd.DataFrame(result["log_data"]), paths["log"], index=False)
        atomic_write_csv(pd.DataFrame(result["sync_history"]), paths["sync_history"], index=False)
        atomic_torch_save(result["global_model"].state_dict(), paths["checkpoint"])

        if result["timer"] is not None:
            append_timing_summary(result["timer"].summary_row({
                "dataset": args.dataset, "model": args.model, "method": args.method,
                "seed": args.seed, "distribution": "IID", "scheduler": args.scheduler,
                "workers": args.workers, "comm_rounds": result["comm_rounds"],
            }))

        row = result["experiment_summary_row"]
        row["checkpoint_path"] = paths["checkpoint"]
        experiment_logger().log(row)

        write_metadata(args, result["experiment_id"], training_start, training_finish,
                        dataset_path=DATASET_PATHS.get(args.dataset))
        flush_all()
    except Exception as e:
        log_failure(
            experiment_id=result.get("experiment_id"), method=args.method, dataset=args.dataset,
            seed=args.seed, status="failed", reason=f"output-writing failure: {e}", exc=e,
        )
        flush_all()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', type=str, required=True, choices=ALL_METHOD_CHOICES)
    parser.add_argument('--K_init', type=int, default=1)
    parser.add_argument('--K_min', type=int, default=5)
    parser.add_argument('--K_max', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--scheduler', type=str, choices=['cosine', 'step'], default='cosine')

    # --- Reviewer 1 generalization flags (all default to original behaviour) ---
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar100', 'tinyimagenet'], default='cifar10')
    parser.add_argument('--model', type=str, choices=['resnet18', 'resnet50'], default='resnet18')
    parser.add_argument('--workers', type=int, default=4, help='Number of simulated distributed workers (e.g. 2/4/8/16).')
    parser.add_argument('--timing', action='store_true', help='Record real wall-clock timing to results/timing_summary.csv.')
    parser.add_argument('--fedprox_mu', type=float, default=None, help='Override FedProx proximal coefficient (default: 0.01).')
    parser.add_argument('--skip_existing', action='store_true',
                         help='Skip this run if it already completed successfully (used by scripts/run_reviewer1.py).')

    args = parser.parse_args()

    raise_if_placeholder(args.method)
    args.K_init = resolve_k_init(args.method, args.K_min)

    try:
        main(args)
    except (Exception, KeyboardInterrupt):
        # common/engine.py and main() above already logged structured
        # failure details (experiment id, method, dataset, seed, full
        # traceback) via robust_io.log_failure; still print + exit non-zero
        # here so the calling shell/PBS job and scripts/run_reviewer1.py see
        # a clear failure signal (never silently disappear).
        traceback.print_exc()
        sys.exit(1)
