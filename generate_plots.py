"""
generate_plots.py
Run from project root: python generate_plots.py
Generates publication-quality figures for AdaptiveLocalSGD paper.
"""

import re
import sys
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

from common.robust_io import safe_read_csv

matplotlib.rcParams.update({
    "font.family":      "serif",
    "font.size":        12,
    "axes.titlesize":   13,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  10,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "axes.grid":        True,
    "grid.alpha":       0.35,
    "grid.linestyle":   "--",
})

LOGS_DIR  = Path("logs")
PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)

# ── colour palette (colour-blind friendly) ──────────────────────────────────
PALETTE = [
    "#0072B2", "#E69F00", "#009E73", "#D55E00",
    "#CC79A7", "#56B4E9", "#F0E442", "#000000",
]

MARKER_CYCLE = ["o", "s", "^", "D", "v", "P", "X", "*"]


# ── helpers ─────────────────────────────────────────────────────────────────

def pretty_name(stem: str) -> str:
    """local_20_log → Local-20   |   adalocalsgd_noniid_log → AdaLocalSGD"""
    stem = stem.replace("_noniid_log", "").replace("_log", "")
    if stem == "adalocalsgd":
        return "AdaLocalSGD"
    if stem == "sgd":
        return "SGD"
    m = re.match(r"local_(\d+)$", stem)
    if m:
        return f"Local-{m.group(1)}"
    return stem.replace("_", "-").title()


def load_csv(path: Path, required_cols: list[str]) -> pd.DataFrame | None:
    df, warning = safe_read_csv(str(path), required_cols=required_cols)
    if df is None:
        print(f"  [SKIP] {path.name}: {warning}")
        return None

    print(f"  [OK]   {path.name}")
    return df


def scatter_accuracy_comm(files: list[Path], title: str, save_path: Path):
    """Figures 1 & 2 — scatter: final accuracy vs communication rounds."""
    fig, ax = plt.subplots(figsize=(7, 5))

    plotted = 0
    for i, fp in enumerate(sorted(files, key=lambda p: p.name)):
        df = load_csv(fp, ["test_acc", "comm_rounds"])
        if df is None:
            continue

        final_acc   = df["test_acc"].iloc[-1]
        best_acc    = df["test_acc"].max()
        final_comm  = df["comm_rounds"].iloc[-1]
        label       = pretty_name(fp.stem)
        color       = PALETTE[i % len(PALETTE)]
        marker      = MARKER_CYCLE[i % len(MARKER_CYCLE)]

        ax.scatter(final_comm, final_acc,
                   color=color, marker=marker, s=120, zorder=5,
                   label=f"{label}  (best {best_acc:.2f}%)")

        ax.annotate(
            label,
            xy=(final_comm, final_acc),
            xytext=(8, 4), textcoords="offset points",
            fontsize=9, color=color,
        )
        plotted += 1

    if plotted == 0:
        print(f"  [SKIP] No data for '{title}' — figure not saved.")
        plt.close(fig)
        return

    ax.set_xlabel("Communication Rounds")
    ax.set_ylabel("Final Test Accuracy (%)")
    ax.set_title(title)
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  [SAVE] {save_path}")


def plot_k_vs_round(sync_path: Path, title: str, save_path: Path):
    """Figures 3 & 5 — K vs communication round."""
    df = load_csv(sync_path, ["comm_round", "K"])
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["comm_round"], df["K"],
            color=PALETTE[0], linewidth=1.2, alpha=0.85)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Synchronization Interval K")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  [SAVE] {save_path}")


def plot_variance_vs_round(sync_path: Path, title: str, save_path: Path):
    """Figures 4 & 6 — variance vs communication round."""
    df = load_csv(sync_path, ["comm_round", "variance"])
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(df["comm_round"], df["variance"],
                color=PALETTE[3], linewidth=1.2, alpha=0.85)
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Gradient Variance (log scale)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"  [SAVE] {save_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    if not LOGS_DIR.exists():
        print(f"[ERROR] logs/ directory not found at {LOGS_DIR.resolve()}")
        sys.exit(1)

    all_csv = sorted(LOGS_DIR.glob("*.csv"))
    print(f"\nFound {len(all_csv)} CSV file(s) in {LOGS_DIR}/\n")

    # Partition files
    iid_logs, noniid_logs, skipped = [], [], []
    sync_iid    = LOGS_DIR / "adalocalsgd_sync_history.csv"
    sync_noniid = LOGS_DIR / "adalocalsgd_noniid_sync_history.csv"

    for f in all_csv:
        if "sync_history" in f.name:
            skipped.append(f)          # handled separately
            continue
        if "_noniid_log" in f.name:
            noniid_logs.append(f)
        elif f.name.endswith("_log.csv"):
            iid_logs.append(f)
        else:
            skipped.append(f)

    print("IID log files:")
    for f in iid_logs:
        print(f"  {f.name}")
    print("\nNon-IID log files:")
    for f in noniid_logs:
        print(f"  {f.name}")
    print("\nSkipped files (sync_history or unrecognised):")
    for f in skipped:
        print(f"  {f.name}")

    figures = [
        ("Figure 1: IID Accuracy vs Communication Rounds", scatter_accuracy_comm,
         (iid_logs,), dict(title="IID: Final Accuracy vs. Communication Rounds",
                            save_path=PLOTS_DIR / "iid_accuracy_vs_comm.png")),
        ("Figure 2: Non-IID Accuracy vs Communication Rounds", scatter_accuracy_comm,
         (noniid_logs,), dict(title="Non-IID (Dirichlet α=0.5): Final Accuracy vs. Communication Rounds",
                               save_path=PLOTS_DIR / "noniid_accuracy_vs_comm.png")),
        ("Figure 3: AdaLocalSGD IID — K vs Communication Round", plot_k_vs_round,
         (sync_iid,), dict(title="AdaLocalSGD (IID): Synchronisation Interval K vs. Communication Round",
                            save_path=PLOTS_DIR / "adalocalsgd_k_vs_commround.png")),
        ("Figure 4: AdaLocalSGD IID — Variance vs Communication Round", plot_variance_vs_round,
         (sync_iid,), dict(title="AdaLocalSGD (IID): Gradient Variance vs. Communication Round",
                            save_path=PLOTS_DIR / "adalocalsgd_variance_vs_commround.png")),
        ("Figure 5: AdaLocalSGD Non-IID — K vs Communication Round", plot_k_vs_round,
         (sync_noniid,), dict(title="AdaLocalSGD (Non-IID): Synchronisation Interval K vs. Communication Round",
                               save_path=PLOTS_DIR / "adalocalsgd_noniid_k_vs_commround.png")),
        ("Figure 6: AdaLocalSGD Non-IID — Variance vs Communication Round", plot_variance_vs_round,
         (sync_noniid,), dict(title="AdaLocalSGD (Non-IID): Gradient Variance vs. Communication Round",
                               save_path=PLOTS_DIR / "adalocalsgd_noniid_variance_vs_commround.png")),
    ]

    # Each figure is independent: if one raises unexpectedly (e.g. a
    # matplotlib backend issue), log it and continue with the rest rather
    # than aborting the whole script (Section 14 — never terminate the
    # plotting pipeline because one plot failed).
    for label, fn, args, kwargs in figures:
        print(f"\n── {label} ──")
        try:
            fn(*args, **kwargs)
        except Exception as e:
            print(f"  [SKIP] {label} failed: {e}")

    print(f"\nDone. Plots saved to {PLOTS_DIR.resolve()}/\n")


if __name__ == "__main__":
    main()