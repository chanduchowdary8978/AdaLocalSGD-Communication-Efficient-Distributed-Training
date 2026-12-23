"""
analysis/statistics.py

Computes paired-sample statistical significance for EVERY pair of methods
that have multi-seed data available, separately for each
(dataset, model, workers, condition) group — i.e. across all 11 methods,
every dataset, every model, every worker count, and IID/non-IID.

For each pair with matching seeds, computes:
    - mean, median, standard deviation (per method)
    - paired t-test (parametric)
    - Wilcoxon signed-rank test (non-parametric — more appropriate with
      few seeds or non-normal differences; skipped, not errored, when all
      paired differences are zero or n < needed for scipy to run it)
    - 95% confidence interval on the mean difference
    - Cohen's d (paired)

Outputs:
    results/statistical_significance.csv  — full one-row-per-comparison table
    results/statistics_summary.csv        — identical content, explicit
                                             Reviewer-1-requested filename
    results/statistical_summary.txt        — paper-ready prose summary

Run directly:
    python analysis/statistics.py
or import compute_all() from scripts/run_reviewer1.py.
"""

import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

from analysis.discovery import load_results_table
from common.robust_io import atomic_write_csv

MIN_SEEDS_FOR_TEST = 2


def _paired_stats(a_vals, b_vals, method_a, method_b, dataset, model, workers, condition):
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    diff = a - b
    n = len(diff)

    t_stat, p_value = stats.ttest_rel(a, b)

    mean_diff = float(np.mean(diff))
    sem_diff = stats.sem(diff) if n > 1 else float("nan")
    if n > 1 and sem_diff > 0:
        ci_low, ci_high = stats.t.interval(0.95, n - 1, loc=mean_diff, scale=sem_diff)
    else:
        ci_low, ci_high = float("nan"), float("nan")

    std_diff = float(np.std(diff, ddof=1)) if n > 1 else float("nan")
    cohens_d = mean_diff / std_diff if std_diff and not np.isnan(std_diff) and std_diff != 0 else float("nan")

    # Wilcoxon requires at least one non-zero difference and n >= 1 pairs;
    # scipy raises when every difference is exactly zero — treat that as
    # "no evidence of a difference" (p=1.0) rather than propagating an error.
    if n >= MIN_SEEDS_FOR_TEST and np.any(diff != 0):
        try:
            w_stat, w_p = stats.wilcoxon(a, b)
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")
    else:
        w_stat, w_p = float("nan"), 1.0 if n >= MIN_SEEDS_FOR_TEST else float("nan")

    return {
        "dataset": dataset, "model": model, "workers": workers, "condition": condition,
        "method_a": method_a, "method_b": method_b, "n_seeds": n,
        "mean_a": float(np.mean(a)), "median_a": float(np.median(a)), "std_a": float(np.std(a, ddof=1)) if n > 1 else float("nan"),
        "mean_b": float(np.mean(b)), "median_b": float(np.median(b)), "std_b": float(np.std(b, ddof=1)) if n > 1 else float("nan"),
        "mean_difference": mean_diff,
        "ci_95_low": ci_low, "ci_95_high": ci_high,
        "t_statistic": float(t_stat), "p_value_ttest": float(p_value),
        "wilcoxon_statistic": float(w_stat) if w_stat == w_stat else None,
        "p_value_wilcoxon": float(w_p) if w_p == w_p else None,
        "cohens_d": cohens_d,
        "significant_at_0.05_ttest": bool(p_value < 0.05),
        "significant_at_0.05_wilcoxon": bool(w_p < 0.05) if w_p == w_p else None,
    }


def compute_all(logs_dir="logs", results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    results_table = load_results_table(logs_dir)
    rows = []

    if not results_table.empty:
        group_cols = ["dataset", "model", "workers", "partition"]
        for (dataset, model, workers, partition), group in results_table.groupby(group_cols):
            condition = "Non-IID" if partition == "noniid" else "IID"

            per_method = {}
            for method, sub in group.groupby("method"):
                sub = sub.drop_duplicates(subset="seed")
                if len(sub) >= MIN_SEEDS_FOR_TEST:
                    per_method[method] = dict(zip(sub["seed"], sub["final_accuracy"]))

            for method_a, method_b in itertools.combinations(sorted(per_method), 2):
                common_seeds = sorted(set(per_method[method_a]) & set(per_method[method_b]))
                if len(common_seeds) < MIN_SEEDS_FOR_TEST:
                    continue
                a_vals = [per_method[method_a][s] for s in common_seeds]
                b_vals = [per_method[method_b][s] for s in common_seeds]
                rows.append(_paired_stats(a_vals, b_vals, method_a, method_b, dataset, model, workers, condition))

    df = pd.DataFrame(rows)
    atomic_write_csv(df, os.path.join(results_dir, "statistical_significance.csv"), index=False)
    atomic_write_csv(df, os.path.join(results_dir, "statistics_summary.csv"), index=False)  # explicit Reviewer-1 filename
    _write_summary(df, results_dir)
    return df


def _write_summary(df, results_dir):
    lines = ["Statistical Significance Summary", "=" * 40]
    lines.append(
        "Paired t-tests, Wilcoxon signed-rank tests, 95% confidence intervals, and Cohen's d "
        "computed between every pair of methods with matching multi-seed data, for each "
        "dataset x model x worker-count x IID/non-IID combination present in logs/."
    )
    lines.append("")

    if df.empty:
        lines.append(
            "No configurations had >=2 matching seeds for two or more methods yet; "
            "run scripts/run_reviewer1.py (or review.py) first."
        )
    else:
        for (dataset, model, workers, condition), group in df.groupby(["dataset", "model", "workers", "condition"]):
            lines.append(f"[{dataset} / {model} / {int(workers)} workers / {condition}]")
            for _, row in group.iterrows():
                sig_t = "significant" if row["significant_at_0.05_ttest"] else "not significant"
                wp = row["p_value_wilcoxon"]
                wilcoxon_str = f"p={wp:.4f}" if wp == wp and wp is not None else "n/a"
                lines.append(
                    f"  {row['method_a']} ({row['mean_a']:.2f}% \u00b1 {row['std_a']:.2f}) vs "
                    f"{row['method_b']} ({row['mean_b']:.2f}% \u00b1 {row['std_b']:.2f}): "
                    f"diff={row['mean_difference']:.3f} pts, 95% CI [{row['ci_95_low']:.3f}, {row['ci_95_high']:.3f}], "
                    f"t-test p={row['p_value_ttest']:.4f} ({sig_t}), Wilcoxon {wilcoxon_str}, "
                    f"Cohen's d={row['cohens_d']:.3f}"
                )
            lines.append("")

    with open(os.path.join(results_dir, "statistical_summary.txt"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    result = compute_all()
    print(result.to_string(index=False) if not result.empty else "No data available.")
