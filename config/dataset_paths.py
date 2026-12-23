"""
Centralized dataset path configuration.

This is the ONLY place dataset paths should be defined. Every dataset loader
in the project (common/data.py) reads from DATASET_PATHS instead of hardcoding
a path.

If a configured path does not exist on disk, loaders fall back to the
project's original default ('./data') and let torchvision download the
dataset there. This preserves the exact original CIFAR-10 behaviour for
anyone who has not set up the paths below.

Path robustness (PBS/H100 cluster support):
    The original file hardcoded a single Windows path (E:\\NeuralDatasets\\...)
    for every OS, which cannot exist on a Linux/PBS node. Paths are now built
    with pathlib.Path (never a hardcoded '/' or '\\') and resolved as follows,
    in priority order, per dataset:

      1. An explicit environment variable override, e.g. on a PBS cluster:
             export ADALOCALSGD_CIFAR10_PATH=/scratch/$USER/datasets/cifar-10-batches-py
      2. A platform default: the original E:\\NeuralDatasets\\... layout on
         Windows (unchanged from the original project, so existing Windows
         setups need no changes), or ~/NeuralDatasets/... on any other OS
         (Linux, PBS compute nodes, macOS).

    Either way, if the resolved path doesn't exist, common/data.py's existing
    fallback to './data' (auto-download) still applies -- no code changes are
    needed to run on a new machine; a PBS job just exports the relevant
    ADALOCALSGD_*_PATH variables (or relies on auto-download).

To add a new dataset, add an entry to _DATASET_SUBDIRS/_ENV_VARS here and
register it in common/data.py::DATASET_META. TinyImageNet and STL10 paths are
included as placeholders so both can be wired into DATASET_META later without
touching this file again.
"""

import os
from pathlib import Path

if os.name == "nt":
    # Unchanged from the original project's Windows layout.
    _DEFAULT_ROOT = Path("E:/NeuralDatasets")
else:
    # Linux / macOS: use a portable directory under the current user's home.
    # Cluster users can override each dataset path through the environment.
    _DEFAULT_ROOT = Path.home() / "datasets"

_DATASET_SUBDIRS = {
    "cifar10": "cifar-10-batches-py",
    "cifar100": "cifar-100-python",
    "stl10": "stl10_binary",
    "tinyimagenet": "tiny-imagenet-200",
}

_ENV_VARS = {
    "cifar10": "ADALOCALSGD_CIFAR10_PATH",
    "cifar100": "ADALOCALSGD_CIFAR100_PATH",
    "stl10": "ADALOCALSGD_STL10_PATH",
    "tinyimagenet": "ADALOCALSGD_TINYIMAGENET_PATH",
}

DATASET_PATHS = {
    name: os.environ.get(_ENV_VARS[name]) or str(_DEFAULT_ROOT / subdir)
    for name, subdir in _DATASET_SUBDIRS.items()
}
