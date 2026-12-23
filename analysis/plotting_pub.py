"""
analysis/plotting_pub.py

Publication-quality figure generation: 300 DPI, large fonts/legends/axis
labels, PNG + vector PDF output. Writes into plots/ with a `pub_` prefix so
nothing here ever overwrites the project's existing plots (generate_plots.py,
review.py outputs).

Generalized over every method x dataset x model x IID/non-IID combination
found in logs/ (via analysis.discovery), not just Local SGD (K=100) vs
AdaLocalSGD on CIFAR-10/ResNet-18.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis.discovery import load_results_table
from common.robust_io import safe_read_csv, log_failure

RC = {
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 17,
    "xtick.labelsize": 13,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
}

METHOD_ORDER = ["sgd", "local_5", "local_10", "local_20", "local_50", "local_100",
                "adalocalsgd", "fedavg", "fedprox", "scaffold", "fednova", "adacomm"]


def _save(fig, plots_dir, name):
    os.makedirs(plots_dir, exist_ok=True)
    png_path = os.path.join(plots_dir, f"pub_{name}.png")
    pdf_path = os.path.join(plots_dir, f"pub_{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _order_methods(methods):
    known = [m for m in METHOD_ORDER if m in methods]
    unknown = sorted(set(methods) - set(known))
    return known + unknown


def _agg_by_method(df):
    agg = df.groupby("method").agg(
        mean_final_accuracy=("final_accuracy", "mean"),
        std_final_accuracy=("final_accuracy", "std"),
        mean_comm_rounds=("comm_rounds", "mean"),
        std_comm_rounds=("comm_rounds", "std"),
    ).reindex(_order_methods(df["method"].unique())).dropna(how="all")
    return agg.reset_index()


def _method_bar(agg, ycol, errcol, title, ylabel, name, plots_dir):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, 6))
        x = range(len(agg))
        ax.bar(x, agg[ycol], yerr=agg[errcol].fillna(0), capsize=5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(list(x))
        ax.set_xticklabels(agg["method"], rotation=30, ha="right")
        fig.tight_layout()
        return _save(fig, plots_dir, name)


def _grouped_bar_by_condition(df, ycol, title, ylabel, name, plots_dir):
    """One bar-group per method, bars split by IID / Non-IID."""
    pivot = df.groupby(["method", "partition"])[ycol].mean().unstack("partition")
    pivot = pivot.reindex(_order_methods(pivot.index))
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(11, 6))
        x = range(len(pivot))
        width = 0.35
        cols = [c for c in ["iid", "noniid"] if c in pivot.columns]
        labels = {"iid": "IID", "noniid": "Non-IID"}
        for i, col in enumerate(cols):
            offset = (i - (len(cols) - 1) / 2) * width
            ax.bar([p + offset for p in x], pivot[col], width=width, label=labels[col])
        ax.set_xticks(list(x))
        ax.set_xticklabels(pivot.index, rotation=30, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.legend()
        fig.tight_layout()
        return _save(fig, plots_dir, name)


def _try(generated, label, fn, *args, **kwargs):
    """Runs one figure-generating call; on failure, logs it and leaves
    `generated` untouched for this figure instead of letting the exception
    propagate and cancel every remaining figure (Section 14)."""
    try:
        generated.append(fn(*args, **kwargs))
    except Exception as e:
        print(f"[plotting_pub] WARNING: skipping figure '{label}': {e}")
        log_failure(status="failed", reason=f"plotting_pub figure '{label}' failed", exc=e)


def generate_reviewer1_figures(logs_dir="logs", plots_dir="plots"):
    """Generates one set of figures per (dataset, model) combination found in
    logs/, plus a global method-comparison and model-comparison figure.
    Silently skips a figure if there isn't enough data for it yet, and never
    lets one failing figure prevent the rest from being generated."""
    generated = []
    results_table = load_results_table(logs_dir)
    if results_table.empty:
        return generated

    # Per (dataset, model): accuracy and communication rounds across all methods, IID vs non-IID.
    for (dataset, model), group in results_table.groupby(["dataset", "model"]):
        tag = f"{dataset}_{model}"
        if group["method"].nunique() >= 1:
            _try(generated, f"accuracy_by_method_{tag}", _grouped_bar_by_condition,
                 group, "final_accuracy",
                 f"Final Accuracy by Method — {dataset.upper()} / {model}",
                 "Test Accuracy (%)", f"accuracy_by_method_{tag}", plots_dir)
            _try(generated, f"comm_rounds_by_method_{tag}", _grouped_bar_by_condition,
                 group, "comm_rounds",
                 f"Communication Rounds by Method — {dataset.upper()} / {model}",
                 "Communication Rounds", f"comm_rounds_by_method_{tag}", plots_dir)

    # CIFAR-10 vs CIFAR-100, averaged across models/methods/conditions.
    if results_table["dataset"].nunique() >= 2:
        by_dataset = results_table.groupby("dataset").agg(
            mean_final_accuracy=("final_accuracy", "mean"),
            std_final_accuracy=("final_accuracy", "std"),
        ).reset_index().rename(columns={"dataset": "method"})  # reuse bar helper's "method" x-axis
        _try(generated, "dataset_comparison", _method_bar,
             by_dataset, "mean_final_accuracy", "std_final_accuracy",
             "Final Accuracy — CIFAR-10 vs CIFAR-100 (all methods/models)",
             "Test Accuracy (%)", "dataset_comparison", plots_dir)

    # ResNet-18 vs ResNet-50, averaged across datasets/methods/conditions.
    if results_table["model"].nunique() >= 2:
        by_model = results_table.groupby("model").agg(
            mean_final_accuracy=("final_accuracy", "mean"),
            std_final_accuracy=("final_accuracy", "std"),
        ).reset_index().rename(columns={"model": "method"})
        _try(generated, "model_comparison", _method_bar,
             by_model, "mean_final_accuracy", "std_final_accuracy",
             "Final Accuracy — ResNet-18 vs ResNet-50 (all methods/datasets)",
             "Test Accuracy (%)", "model_comparison", plots_dir)

    # All six methods, aggregated across every dataset/model/condition.
    agg = _agg_by_method(results_table)
    if not agg.empty:
        _try(generated, "method_comparison_accuracy", _method_bar,
             agg, "mean_final_accuracy", "std_final_accuracy",
             "Final Accuracy by Method (all datasets/models/conditions)",
             "Test Accuracy (%)", "method_comparison_accuracy", plots_dir)
        _try(generated, "method_comparison_comm_rounds", _method_bar,
             agg, "mean_comm_rounds", "std_comm_rounds",
             "Communication Rounds by Method (all datasets/models/conditions)",
             "Communication Rounds", "method_comparison_comm_rounds", plots_dir)

    return generated


def _scalability_lines(report, ycol, ideal_col, title, ylabel, name, plots_dir):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(9, 6))
        for method, sub in report.groupby("method"):
            agg = sub.groupby("workers")[ycol].mean().sort_index()
            ax.plot(agg.index, agg.values, marker="o", label=method)
        if ideal_col:
            workers_sorted = sorted(report["workers"].unique())
            base = min(workers_sorted)
            ideal = [w / base for w in workers_sorted]
            ax.plot(workers_sorted, ideal, linestyle="--", color="gray", label="ideal")
        ax.set_xlabel("Workers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        return _save(fig, plots_dir, name)


def generate_scalability_figures(results_dir="results", plots_dir="plots"):
    """Speedup and parallel-efficiency vs. worker count, one line per method,
    from results/scalability_report.csv (see analysis/scalability.py).
    Skipped entirely if that file doesn't exist yet, is empty, or is
    malformed; never lets one failing figure block the rest."""
    generated = []
    path = os.path.join(results_dir, "scalability_report.csv")
    report, warning = safe_read_csv(path, required_cols=["method", "workers", "distribution"])
    if report is None:
        if "missing file" not in (warning or ""):
            print(f"[plotting_pub] WARNING: {warning}")
        return generated

    for condition, sub in report.groupby("distribution"):
        _try(generated, f"scalability_speedup_{condition}", _scalability_lines,
             sub, "speedup", True,
             f"Strong-Scaling Speedup — {condition}", "Speedup (x)",
             f"scalability_speedup_{condition.lower().replace('-', '')}", plots_dir)
        _try(generated, f"scalability_efficiency_{condition}", _scalability_lines,
             sub, "parallel_efficiency", False,
             f"Parallel Efficiency — {condition}", "Efficiency (1.0 = ideal)",
             f"scalability_efficiency_{condition.lower().replace('-', '')}", plots_dir)
    return generated


if __name__ == "__main__":
    paths = generate_reviewer1_figures()
    if not paths:
        print("No experiment logs found yet — run scripts/run_reviewer1.py first.")
    for pair in paths:
        print(f"Wrote {pair[0]} and {pair[1]}")
