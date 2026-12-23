"""
analysis/discovery.py

Single shared parser for experiment log filenames, so statistics.py,
overhead.py, and plotting_pub.py all discover and group the *same* set of
runs (all methods x all datasets x all models x all seeds x IID/non-IID)
instead of each hardcoding its own filename assumptions.

Filename shapes produced by main.py / noniidmain.py:
    <method>_seed<seed>_<scheduler>[_<dataset>_<model>_w<workers>][_noniid]_log.csv
    (no dataset/model/workers tag for the original default combo:
     cifar10 / resnet18 / 4 workers)

Filename shape produced by review.py (original Reviewer-2 multiseed script,
always cifar10/resnet18/4 workers):
    multiseed_<method>_seed<seed>_<scheduler>[_noniid]_log.csv
"""

import glob
import os
import re

import pandas as pd

METHOD_ALTS = r"sgd|local_5|local_10|local_20|local_50|local_100|adalocalsgd|fedavg|fedprox|scaffold|fednova|adacomm"

LOG_RE = re.compile(
    rf"^(?:(?P<prefix>multiseed)_)?"
    rf"(?P<method>{METHOD_ALTS})_seed(?P<seed>\d+)_"
    rf"(?P<scheduler>cosine|step)"
    rf"(?:_(?P<dataset>[a-z0-9]+)_(?P<model>[a-z0-9]+)_w(?P<workers>\d+))?"
    rf"(?P<noniid>_noniid)?_log\.csv$"
)


def parse_log_filename(path):
    m = LOG_RE.match(os.path.basename(path))
    if not m:
        return None
    return {
        "path": path,
        "method": m.group("method"),
        "seed": int(m.group("seed")),
        "scheduler": m.group("scheduler"),
        "dataset": m.group("dataset") or "cifar10",
        "model": m.group("model") or "resnet18",
        "workers": int(m.group("workers")) if m.group("workers") else 4,
        "partition": "noniid" if m.group("noniid") else "iid",
    }


def iter_experiment_logs(logs_dir="logs"):
    """Yield parsed metadata dicts for every recognized *_log.csv in logs_dir."""
    for path in sorted(glob.glob(os.path.join(logs_dir, "*_log.csv"))):
        meta = parse_log_filename(path)
        if meta is not None:
            yield meta


def load_results_table(logs_dir="logs"):
    """Build one row per experiment log: metadata + final_accuracy + final comm_rounds.
    De-duplicates on (dataset, model, method, seed, partition, workers) — a
    'multiseed_'-prefixed file and a plain file for the same combo are the
    same experiment, so the plain (non-prefixed) one wins if both exist.
    `workers` is part of the key so scalability sweeps (2/4/8/16 workers of
    the same method/dataset/model/seed) are kept as separate rows."""
    rows_by_key = {}

    for meta in iter_experiment_logs(logs_dir):
        if os.path.getsize(meta["path"]) == 0:
            continue
        try:
            df = pd.read_csv(meta["path"])
        except pd.errors.EmptyDataError:
            continue
        if df.empty or "test_acc" not in df.columns:
            continue

        key = (meta["dataset"], meta["model"], meta["method"], meta["seed"],
               meta["partition"], meta["workers"])
        if key in rows_by_key:
            continue  # first-seen wins; glob() is sorted alphabetically so plain
            # filenames ("adalocalsgd_...") sort before "multiseed_adalocalsgd_...",
            # i.e. a non-prefixed file is preferred automatically when both exist.
        row = dict(meta)
        row["final_accuracy"] = float(df["test_acc"].iloc[-1])
        row["comm_rounds"] = float(df["comm_rounds"].iloc[-1]) if "comm_rounds" in df.columns else float("nan")
        row["epochs"] = int(df["epoch"].iloc[-1]) if "epoch" in df.columns else len(df)
        rows_by_key[key] = row

    return pd.DataFrame(rows_by_key.values())
