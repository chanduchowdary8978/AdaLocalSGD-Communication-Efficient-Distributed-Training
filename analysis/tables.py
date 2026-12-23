"""
analysis/tables.py

Turns every results/*.csv file into a matching publication-ready
results/*.md Markdown table (no extra dependency on `tabulate`).

Covers, whenever the corresponding CSV exists: IID summaries, Non-IID
summaries, CIFAR-10 / CIFAR-100 comparisons, communication comparison,
multi-seed summaries, and statistical significance -- since each of those
is produced as its own CSV by review.py / analysis/statistics.py /
analysis/overhead.py / scripts/run_reviewer1.py.
"""

import glob
import os

from common.robust_io import safe_read_csv, log_failure


def _format_cell(val):
    if isinstance(val, float):
        return f"{val:.4f}".rstrip("0").rstrip(".") if val == val else "nan"  # NaN-safe
    return str(val)


def df_to_markdown(df):
    if df.empty:
        return "*(no data)*\n"
    headers = list(df.columns)
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(_format_cell(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def csv_to_markdown_file(csv_path, md_path=None, title=None):
    df, warning = safe_read_csv(csv_path)
    if df is None:
        raise ValueError(warning)

    md_path = md_path or (os.path.splitext(csv_path)[0] + ".md")
    content = ""
    if title:
        content += f"## {title}\n\n"
    content += df_to_markdown(df)

    # Atomic write (tmp file + os.replace) so a kill mid-write never leaves
    # a truncated .md file behind (Section 3's atomicity requirement
    # applied to every file writer, not just CSVs).
    import tempfile
    directory = os.path.dirname(md_path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".md", dir=directory)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, md_path)
    return md_path


def generate_all_tables(results_dir="results"):
    generated = []
    for csv_path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        title = os.path.splitext(os.path.basename(csv_path))[0].replace("_", " ").title()
        try:
            md_path = csv_to_markdown_file(csv_path, title=title)
            generated.append(md_path)
        except Exception as e:
            # One missing/empty/malformed CSV must never stop the rest of
            # the tables from being generated (Section 13).
            print(f"[tables] WARNING: skipping {csv_path}: {e}")
            log_failure(status="failed", reason=f"tables.py could not convert {csv_path}: {e}", exc=e)
    return generated


if __name__ == "__main__":
    paths = generate_all_tables()
    for p in paths:
        print(f"Wrote {p}")
