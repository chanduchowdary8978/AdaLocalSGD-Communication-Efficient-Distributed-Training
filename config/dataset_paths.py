"""Portable dataset path configuration.

Environment variables can override each dataset location. If a configured
path is unavailable, the dataset loader falls back to ./data and can download
the dataset there.
"""

import os
from pathlib import Path

_DEFAULT_ROOT = Path("E:/NeuralDatasets") if os.name == "nt" else Path.home() / "datasets"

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
