# review2.py
#
# Hardened for long-running HPC (PBS/H100) execution. All ML/statistical
# logic (extract_stats, summarize_files' mean/std computation, plot
# content) is UNCHANGED from the original -- only I/O safety, fault
# tolerance, and pipeline-continuation behavior were added.

import glob
import os
import shutil
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common.robust_io import atomic_write_csv, backup_and_recreate_dir, log_failure, safe_read_csv, run_subprocess

# ============================================================
# CONFIG
# ============================================================

SEEDS = [42, 123, 999]

LOGS_DIR = "logs"
RESULTS_DIR = "results"
PLOTS_DIR = "plots"

# Never automatically delete results/ or plots/ -- back up (timestamped
# rename) whatever is already there instead, then start clean. logs/,
# checkpoints/, and analysis/ are never touched at all.
backup_and_recreate_dir(RESULTS_DIR)
backup_and_recreate_dir(PLOTS_DIR)

os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Safely larger than the longest expected single experiment (see the same
# constant/rationale in scripts/run_reviewer1.py).
EXPERIMENT_TIMEOUT_SEC = 48 * 3600

# ============================================================
# HELPERS
# ============================================================

def run_cmd(cmd, method=None, seed=None):
    """Runs one training command with a hard timeout. Returns True on
    success. On failure or timeout, logs the failure (experiment id,
    method, seed, reason) and returns False instead of raising --
    callers decide whether/how to continue the remaining experiments."""
    print("\n" + "=" * 100)
    print("RUNNING:", " ".join(cmd))
    print("=" * 100)
    outcome = run_subprocess(cmd, timeout_sec=EXPERIMENT_TIMEOUT_SEC)
    if outcome["status"] != "success":
        print(f"  -> {outcome['status'].upper()}: {outcome['error']}")
        log_failure(method=method, seed=seed, status=outcome["status"], reason=outcome["error"])
        return False
    return True


def safe_move(src, dst):

    if not os.path.exists(src):
        warnings.warn(f"Missing file: {src}")
        return

    if os.path.exists(dst):
        os.remove(dst)

    shutil.move(src, dst)


def rename_outputs(prefix, method, seed, scheduler, noniid=False):

    suffix = "_noniid" if noniid else ""

    log_src = os.path.join(LOGS_DIR, f"{method}_seed{seed}_{scheduler}{suffix}_log.csv")
    sync_src = os.path.join(LOGS_DIR, f"{method}_seed{seed}_{scheduler}{suffix}_sync_history.csv")
    log_dst = os.path.join(LOGS_DIR, f"{prefix}_{method}_seed{seed}_{scheduler}{suffix}_log.csv")
    sync_dst = os.path.join(LOGS_DIR, f"{prefix}_{method}_seed{seed}_{scheduler}{suffix}_sync_history.csv")

    safe_move(log_src, log_dst)
    safe_move(sync_src, sync_dst)


# ============================================================
# MULTI-SEED
# ============================================================

def run_multiseed():

    print("\nSTARTING MULTI-SEED EXPERIMENTS\n")

    for seed in SEEDS:

        # Each (script, method) pair below is independent: if one fails or
        # times out, run_cmd() already logged it -- move on to the rest
        # rather than aborting the whole multi-seed sweep.

        # IID Local100
        if run_cmd(["python", "main.py", "--method", "local_100", "--seed", str(seed)],
                    method="local_100", seed=seed):
            rename_outputs("multiseed", "local_100", seed, "cosine", False)

        # IID Ada
        if run_cmd(["python", "main.py", "--method", "adalocalsgd", "--seed", str(seed)],
                    method="adalocalsgd", seed=seed):
            rename_outputs("multiseed", "adalocalsgd", seed, "cosine", False)

        # NonIID Local100
        if run_cmd(["python", "noniidmain.py", "--method", "local_100", "--seed", str(seed)],
                    method="local_100", seed=seed):
            rename_outputs("multiseed", "local_100", seed, "cosine", True)

        # NonIID Ada
        if run_cmd(["python", "noniidmain.py", "--method", "adalocalsgd", "--seed", str(seed)],
                    method="adalocalsgd", seed=seed):
            rename_outputs("multiseed", "adalocalsgd", seed, "cosine", True)


# ============================================================
# LR ABLATION
# ============================================================

def run_lr_ablation():

    print("\nSTARTING LR ABLATION EXPERIMENTS\n")

    for seed in SEEDS:

        for scheduler in ["cosine", "step"]:

            # IID
            if run_cmd(["python", "main.py", "--method", "adalocalsgd", "--seed", str(seed),
                        "--scheduler", scheduler], method="adalocalsgd", seed=seed):
                rename_outputs("lrablation", "adalocalsgd", seed, scheduler, False)

            # NONIID
            if run_cmd(["python", "noniidmain.py", "--method", "adalocalsgd", "--seed", str(seed),
                        "--scheduler", scheduler], method="adalocalsgd", seed=seed):
                rename_outputs("lrablation", "adalocalsgd", seed, scheduler, True)


# ============================================================
# STATS
# ============================================================

def extract_stats(csv_file):
    df, warning = safe_read_csv(csv_file, required_cols=["test_acc", "comm_rounds"])
    if df is None:
        raise ValueError(warning)

    return {
        "final_accuracy": df["test_acc"].iloc[-1],
        "best_accuracy": df["test_acc"].max(),
        "comm_rounds": df["comm_rounds"].iloc[-1]
    }


def summarize_files(files):

    finals = []
    bests = []
    comms = []

    for f in files:

        try:

            s = extract_stats(f)

            finals.append(s["final_accuracy"])
            bests.append(s["best_accuracy"])
            comms.append(s["comm_rounds"])

        except Exception as e:

            warnings.warn(f"{f}: {e}")
            log_failure(status="failed", reason=f"summarize_files could not read {f}: {e}", exc=e)

    if len(finals) == 0:

        return None

    return {
        "mean_final_accuracy": np.mean(finals),
        "std_final_accuracy": np.std(finals),

        "mean_best_accuracy": np.mean(bests),
        "std_best_accuracy": np.std(bests),

        "mean_comm_rounds": np.mean(comms),
        "std_comm_rounds": np.std(comms)
    }


# ============================================================
# MULTISEED TABLES
# ============================================================

def create_multiseed_tables():

    iid_rows = []
    noniid_rows = []

    iid_patterns = {
        "Local100": os.path.join(LOGS_DIR, "multiseed_local_100_seed*_cosine_log.csv"),
        "AdaLocalSGD": os.path.join(LOGS_DIR, "multiseed_adalocalsgd_seed*_cosine_log.csv"),
    }

    noniid_patterns = {
        "Local100": os.path.join(LOGS_DIR, "multiseed_local_100_seed*_cosine_noniid_log.csv"),
        "AdaLocalSGD": os.path.join(LOGS_DIR, "multiseed_adalocalsgd_seed*_cosine_noniid_log.csv"),
    }

    for method, pattern in iid_patterns.items():

        files = glob.glob(pattern)

        result = summarize_files(files)

        if result:

            row = dict(result)
            row["method"] = method
            iid_rows.append(row)

    for method, pattern in noniid_patterns.items():

        files = glob.glob(pattern)

        result = summarize_files(files)

        if result:

            row = dict(result)
            row["method"] = method
            noniid_rows.append(row)

    iid_df = pd.DataFrame(iid_rows)
    noniid_df = pd.DataFrame(noniid_rows)

    # Atomic (tmp + os.replace): a kill mid-write can never leave a
    # truncated results/*.csv behind (Section 3).
    atomic_write_csv(iid_df, os.path.join(RESULTS_DIR, "multiseed_iid_summary.csv"), index=False)
    atomic_write_csv(noniid_df, os.path.join(RESULTS_DIR, "multiseed_noniid_summary.csv"), index=False)

    return iid_df, noniid_df


# ============================================================
# LR TABLES
# ============================================================

def create_lr_tables():

    iid_rows = []
    noniid_rows = []

    for scheduler in ["cosine", "step"]:

        files = glob.glob(os.path.join(LOGS_DIR, f"lrablation_adalocalsgd_seed*_{scheduler}_log.csv"))

        result = summarize_files(files)

        if result:

            row = dict(result)
            row["scheduler"] = scheduler
            iid_rows.append(row)

        files = glob.glob(os.path.join(LOGS_DIR, f"lrablation_adalocalsgd_seed*_{scheduler}_noniid_log.csv"))

        result = summarize_files(files)

        if result:

            row = dict(result)
            row["scheduler"] = scheduler
            noniid_rows.append(row)

    iid_df = pd.DataFrame(iid_rows)
    noniid_df = pd.DataFrame(noniid_rows)

    atomic_write_csv(iid_df, os.path.join(RESULTS_DIR, "lr_ablation_iid_summary.csv"), index=False)
    atomic_write_csv(noniid_df, os.path.join(RESULTS_DIR, "lr_ablation_noniid_summary.csv"), index=False)

    return iid_df, noniid_df


# ============================================================
# MASTER TABLE
# ============================================================

def create_master_table():

    frames = []

    files = [
        os.path.join(RESULTS_DIR, "multiseed_iid_summary.csv"),
        os.path.join(RESULTS_DIR, "multiseed_noniid_summary.csv"),
        os.path.join(RESULTS_DIR, "lr_ablation_iid_summary.csv"),
        os.path.join(RESULTS_DIR, "lr_ablation_noniid_summary.csv"),
    ]

    for f in files:
        df, warning = safe_read_csv(f)
        if df is not None:
            frames.append(df)
        elif warning:
            warnings.warn(f"create_master_table: skipping {f} ({warning})")

    if frames:

        master = pd.concat(
            frames,
            ignore_index=True
        )

        atomic_write_csv(master, os.path.join(RESULTS_DIR, "reviewer2_master_summary.csv"), index=False)


# ============================================================
# BAR PLOTS
# ============================================================

def bar_plot(df, xcol, ycol, errcol, title, save_path):
    """Renders one bar plot. Any failure (bad column, empty frame, etc.) is
    logged and swallowed here so it never takes down the rest of
    create_summary_plots()/create_lr_plots() -- only this one plot is
    skipped (Section 14)."""
    try:
        plt.figure(figsize=(7, 5))

        plt.bar(
            df[xcol],
            df[ycol],
            yerr=df[errcol],
            capsize=5
        )

        plt.title(title)

        plt.tight_layout()

        plt.savefig(
            save_path,
            dpi=300
        )

        plt.close()
    except Exception as e:
        plt.close()
        warnings.warn(f"bar_plot: skipping '{save_path}' ({e})")
        log_failure(status="failed", reason=f"bar_plot failed for {save_path}: {e}", exc=e)


def create_summary_plots():

    iid, w1 = safe_read_csv(os.path.join(RESULTS_DIR, "multiseed_iid_summary.csv"))
    noniid, w2 = safe_read_csv(os.path.join(RESULTS_DIR, "multiseed_noniid_summary.csv"))

    if iid is not None:
        bar_plot(iid, "method", "mean_final_accuracy", "std_final_accuracy",
                  "IID Accuracy Mean±Std", os.path.join(PLOTS_DIR, "iid_multiseed_accuracy.png"))
        bar_plot(iid, "method", "mean_comm_rounds", "std_comm_rounds",
                  "IID Communication Rounds", os.path.join(PLOTS_DIR, "iid_multiseed_commrounds.png"))
    else:
        warnings.warn(f"create_summary_plots: skipping IID plots ({w1})")

    if noniid is not None:
        bar_plot(noniid, "method", "mean_final_accuracy", "std_final_accuracy",
                  "NonIID Accuracy Mean±Std", os.path.join(PLOTS_DIR, "noniid_multiseed_accuracy.png"))
        bar_plot(noniid, "method", "mean_comm_rounds", "std_comm_rounds",
                  "NonIID Communication Rounds", os.path.join(PLOTS_DIR, "noniid_multiseed_commrounds.png"))
    else:
        warnings.warn(f"create_summary_plots: skipping Non-IID plots ({w2})")

    iid_lr, w3 = safe_read_csv(os.path.join(RESULTS_DIR, "lr_ablation_iid_summary.csv"))
    noniid_lr, w4 = safe_read_csv(os.path.join(RESULTS_DIR, "lr_ablation_noniid_summary.csv"))

    if iid_lr is not None:
        bar_plot(iid_lr, "scheduler", "mean_final_accuracy", "std_final_accuracy",
                  "IID Cosine vs StepLR", os.path.join(PLOTS_DIR, "iid_lr_ablation_accuracy.png"))
    else:
        warnings.warn(f"create_summary_plots: skipping IID LR plot ({w3})")

    if noniid_lr is not None:
        bar_plot(noniid_lr, "scheduler", "mean_final_accuracy", "std_final_accuracy",
                  "NonIID Cosine vs StepLR", os.path.join(PLOTS_DIR, "noniid_lr_ablation_accuracy.png"))
    else:
        warnings.warn(f"create_summary_plots: skipping Non-IID LR plot ({w4})")


# ============================================================
# LR VISUALIZATION
# ============================================================

def plot_sync(sync_file, out_file, ycol, title, logscale=False):

    df, warning = safe_read_csv(sync_file, required_cols=[ycol, "comm_round"])
    if df is None:
        if warning and "missing file" not in warning:
            warnings.warn(f"plot_sync: skipping '{out_file}' ({warning})")
        return

    try:
        plt.figure(figsize=(7, 4))

        plt.plot(
            df["comm_round"],
            df[ycol]
        )

        if logscale:
            plt.yscale("log")

        plt.xlabel("Communication Round")

        plt.ylabel(ycol)

        plt.title(title)

        plt.tight_layout()

        plt.savefig(
            out_file,
            dpi=300
        )

        plt.close()
    except Exception as e:
        plt.close()
        warnings.warn(f"plot_sync: skipping '{out_file}' ({e})")
        log_failure(status="failed", reason=f"plot_sync failed for {out_file}: {e}", exc=e)


def create_lr_plots():

    iid_cosine = sorted(glob.glob(os.path.join(LOGS_DIR, "lrablation_adalocalsgd_seed*_cosine_sync_history.csv")))
    noniid_cosine = sorted(glob.glob(os.path.join(LOGS_DIR, "lrablation_adalocalsgd_seed*_cosine_noniid_sync_history.csv")))

    if iid_cosine:
        plot_sync(iid_cosine[0], os.path.join(PLOTS_DIR, "iid_lr_ablation_k.png"),
                   "K", "IID K Evolution")
        plot_sync(iid_cosine[0], os.path.join(PLOTS_DIR, "iid_lr_ablation_variance.png"),
                   "variance", "IID Variance Evolution", logscale=True)

    if noniid_cosine:
        plot_sync(noniid_cosine[0], os.path.join(PLOTS_DIR, "noniid_lr_ablation_k.png"),
                   "K", "NonIID K Evolution")
        plot_sync(noniid_cosine[0], os.path.join(PLOTS_DIR, "noniid_lr_ablation_variance.png"),
                   "variance", "NonIID Variance Evolution", logscale=True)


# ============================================================
# MAIN
# ============================================================

def _run_stage(name, fn):
    """One failing stage (e.g. table/plot generation hitting an
    unanticipated error) must never prevent the remaining stages from
    running -- log it and continue (Section 13)."""
    try:
        fn()
    except Exception as e:
        print(f"[review.py] WARNING: stage '{name}' failed: {e}")
        traceback.print_exc()
        log_failure(status="failed", reason=f"review.py stage '{name}' failed", exc=e)


if __name__ == "__main__":

    _run_stage("run_multiseed", run_multiseed)
    _run_stage("run_lr_ablation", run_lr_ablation)
    _run_stage("create_multiseed_tables", create_multiseed_tables)
    _run_stage("create_lr_tables", create_lr_tables)
    _run_stage("create_master_table", create_master_table)
    _run_stage("create_summary_plots", create_summary_plots)
    _run_stage("create_lr_plots", create_lr_plots)

    print("\nDONE.")
    print("results/ generated")
    print("plots/ generated")
