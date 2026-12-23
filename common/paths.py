"""
common/paths.py

Single shared implementation of the project's output filename convention,
used by main.py, noniidmain.py, and scripts/run_reviewer1.py. Previously
each of the three had its own copy of this logic (main.py's
output_paths(), noniidmain.py's output_paths(), and run_reviewer1.py's
_expected_paths()) — kept in sync by hand. Consolidating it here means a
change only needs to happen once, and skip_existing/resume checks in the
pipeline runner can never drift out of sync with what main.py/noniidmain.py
actually write.

Uses os.path.join throughout (never a hardcoded '/' or '\\') so filenames
resolve correctly on Linux, PBS clusters, and Windows without any code
changes — see config/dataset_paths.py for the equivalent treatment of
dataset root paths.

Filenames themselves are UNCHANGED from the original project — this is a
pure refactor of *where* the naming logic lives, not a new format.
"""

import os

from common.engine import output_tag


class _ArgsLike:
    """Minimal stand-in for argparse.Namespace, since output_tag() only
    reads .dataset/.model/.workers/.method."""
    __slots__ = ("dataset", "model", "workers", "method")

    def __init__(self, dataset, model, workers, method):
        self.dataset = dataset
        self.model = model
        self.workers = workers
        self.method = method


def build_output_paths(*, dataset, model, method, seed, scheduler, workers, partition):
    """partition: 'iid' or 'noniid'. Returns {'log', 'sync_history', 'checkpoint'}
    with the exact same filenames the project has always produced."""
    tag = output_tag(_ArgsLike(dataset, model, workers, method))
    suffix = "_noniid" if partition == "noniid" else ""
    stem = f"{method}_seed{seed}_{scheduler}{tag}{suffix}"
    return {
        "log": os.path.join("logs", f"{stem}_log.csv"),
        "sync_history": os.path.join("logs", f"{stem}_sync_history.csv"),
        "checkpoint": os.path.join("checkpoints", f"{stem}_final.pth"),
    }
