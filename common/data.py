"""
common/data.py

Generalized dataset loading for the project. Supports CIFAR-10, CIFAR-100,
and TinyImageNet-200. STL10 remains a reserved slot (add a DATASET_META
entry the same way to enable it).

Backward compatibility note:
The original project only ever called this logic implicitly via
`get_cifar10_dataloaders()` in main.py / noniidmain.py, always with
NUM_WORKERS=4 and CIFAR-10. Calling get_dataloaders(dataset="cifar10",
workers=4, partition="iid"/"noniid") reproduces that exact logic
(same transforms, same random_split / Dirichlet partitioning code path),
so existing experiments are unaffected.
"""

import os
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision.datasets.utils import download_and_extract_archive

from config.dataset_paths import DATASET_PATHS

# basename -> expected torchvision root-folder marker. If the configured path
# points directly at the dataset's internal folder (as in the reviewer's
# example paths), we walk up one level so torchvision.datasets.<X>(root=...)
# resolves correctly. Otherwise the configured path is used as-is.
_INTERNAL_FOLDER_MARKERS = {
    "cifar10": "cifar-10-batches-py",
    "cifar100": "cifar-100-python",
    "stl10": "stl10_binary",
    "tinyimagenet": "tiny-imagenet-200",
}

TINYIMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"


class TinyImageNetDataset(Dataset):
    """Minimal TinyImageNet-200 reader for the standard on-disk layout:
        <root>/tiny-imagenet-200/train/<wnid>/images/*.JPEG
        <root>/tiny-imagenet-200/val/images/*.JPEG + val/val_annotations.txt
    Exposes a `.targets` list so it plugs into the same Dirichlet non-IID
    partitioning code path used for CIFAR-10/100.
    """

    def __init__(self, root, train=True, transform=None):
        from PIL import Image
        self._Image = Image
        self.transform = transform
        base = os.path.join(root, "tiny-imagenet-200")
        train_dir = os.path.join(base, "train")
        self.classes = sorted(os.listdir(train_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        if train:
            for c in self.classes:
                img_dir = os.path.join(train_dir, c, "images")
                if not os.path.isdir(img_dir):
                    continue
                for fname in sorted(os.listdir(img_dir)):
                    self.samples.append((os.path.join(img_dir, fname), self.class_to_idx[c]))
        else:
            val_dir = os.path.join(base, "val")
            ann_path = os.path.join(val_dir, "val_annotations.txt")
            img_dir = os.path.join(val_dir, "images")
            with open(ann_path) as f:
                for line in f:
                    parts = line.strip().split("\t")
                    fname, cls = parts[0], parts[1]
                    if cls in self.class_to_idx:
                        self.samples.append((os.path.join(img_dir, fname), self.class_to_idx[cls]))

        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = self._Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def _ensure_tinyimagenet(root):
    """Downloads + extracts tiny-imagenet-200.zip into `root` if the
    extracted folder isn't already there. Safe to call every run — it's a
    no-op once cached, so datasets are never re-downloaded."""
    target = os.path.join(root, "tiny-imagenet-200")
    if os.path.isdir(target) and os.path.isdir(os.path.join(target, "train")):
        return
    os.makedirs(root, exist_ok=True)
    download_and_extract_archive(
        TINYIMAGENET_URL, download_root=root, filename="tiny-imagenet-200.zip",
    )


DATASET_META = {
    "cifar10": {
        "kind": "torchvision", "torchvision_cls": torchvision.datasets.CIFAR10,
        "num_classes": 10, "crop_size": 32, "crop_padding": 4,
        "mean": (0.4914, 0.4822, 0.4465), "std": (0.2023, 0.1994, 0.2010),
    },
    "cifar100": {
        "kind": "torchvision", "torchvision_cls": torchvision.datasets.CIFAR100,
        "num_classes": 100, "crop_size": 32, "crop_padding": 4,
        "mean": (0.5071, 0.4865, 0.4409), "std": (0.2673, 0.2564, 0.2762),
    },
    "tinyimagenet": {
        "kind": "tinyimagenet",
        "num_classes": 200, "crop_size": 64, "crop_padding": 8,
        "mean": (0.4802, 0.4481, 0.3975), "std": (0.2770, 0.2691, 0.2821),
    },
    # "stl10": {...},  # add here + a DATASET_PATHS entry to enable
}


def resolve_dataset_root(dataset_name):
    """Resolve the dataset root directory from the centralized DATASET_PATHS
    config. Falls back to './data' (the project's original default, which
    triggers auto-download) if nothing is configured or the configured path
    doesn't exist on disk.
    """
    configured = DATASET_PATHS.get(dataset_name)
    if configured:
        marker = _INTERNAL_FOLDER_MARKERS.get(dataset_name)
        candidate = configured
        if marker and os.path.basename(os.path.normpath(configured)) == marker:
            candidate = os.path.dirname(os.path.normpath(configured))
        if os.path.isdir(candidate) or os.path.isdir(configured):
            return candidate, False  # already present locally, no download needed
    return "./data", True  # legacy default: auto-download into ./data


def _build_transforms(meta):
    mean, std = meta["mean"], meta["std"]
    size, pad = meta["crop_size"], meta["crop_padding"]

    transform_train = transforms.Compose([
        transforms.RandomCrop(size, padding=pad),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if meta["kind"] == "tinyimagenet":
        transform_test = transforms.Compose([
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transform_train, transform_test


def _load_raw_datasets(dataset):
    if dataset not in DATASET_META:
        raise ValueError(
            f"Unknown dataset '{dataset}'. Available: {list(DATASET_META)}"
        )
    meta = DATASET_META[dataset]
    root, download = resolve_dataset_root(dataset)
    transform_train, transform_test = _build_transforms(meta)

    if meta["kind"] == "torchvision":
        cls = meta["torchvision_cls"]
        trainset = cls(root=root, train=True, download=download, transform=transform_train)
        testset = cls(root=root, train=False, download=download, transform=transform_test)
    elif meta["kind"] == "tinyimagenet":
        _ensure_tinyimagenet(root)
        trainset = TinyImageNetDataset(root, train=True, transform=transform_train)
        testset = TinyImageNetDataset(root, train=False, transform=transform_test)
    else:
        raise ValueError(f"Unknown dataset kind for '{dataset}'.")

    return trainset, testset, meta["num_classes"]


def _iid_partition(trainset, workers):
    partition_size = len(trainset) // workers
    # Mirrors the original random_split behaviour exactly (uses global torch RNG).
    sizes = [partition_size] * workers
    remainder = len(trainset) - partition_size * workers
    if remainder:
        # Original code silently dropped the remainder via random_split's
        # equal-size list; keep identical semantics for workers=4 on CIFAR-10/100
        # (evenly divisible), and extend leftover samples to the last shard
        # for worker counts that don't divide evenly.
        sizes[-1] += remainder
    return random_split(trainset, sizes)


def _noniid_partition(trainset, workers, dirichlet_alpha=0.5, n_classes=10):
    labels = np.array(trainset.targets)
    client_indices = [[] for _ in range(workers)]
    for c in range(n_classes):
        class_idx = np.where(labels == c)[0]
        np.random.shuffle(class_idx)
        proportions = np.random.dirichlet([dirichlet_alpha] * workers)
        splits = (proportions * len(class_idx)).astype(int)
        splits[-1] = len(class_idx) - splits[:-1].sum()
        idx = 0
        for i, s in enumerate(splits):
            client_indices[i].extend(class_idx[idx:idx + s].tolist())
            idx += s
    partitions = [Subset(trainset, idxs) for idxs in client_indices]
    for i, idxs in enumerate(client_indices):
        print(f"Worker {i}: {len(idxs)} samples")
    return partitions


def get_dataloaders(dataset="cifar10", workers=4, partition="iid",
                     batch_size=128, dirichlet_alpha=0.5, loader_workers=4):
    """Build worker-partitioned train loaders + a shared test loader.

    dataset:   'cifar10' | 'cifar100' | 'tinyimagenet'
    workers:   number of simulated distributed workers
    partition: 'iid' | 'noniid' (Dirichlet, alpha=dirichlet_alpha)
    """
    trainset, testset, num_classes = _load_raw_datasets(dataset)

    if partition == "iid":
        partitions = _iid_partition(trainset, workers)
    elif partition == "noniid":
        partitions = _noniid_partition(trainset, workers, dirichlet_alpha, num_classes)
    else:
        raise ValueError(f"Unknown partition '{partition}'. Use 'iid' or 'noniid'.")

    worker_loaders = [
        DataLoader(
            part, batch_size=batch_size, shuffle=True,
            num_workers=loader_workers, pin_memory=True,
            persistent_workers=loader_workers > 0,
        )
        for part in partitions
    ]
    test_loader = DataLoader(
        testset, batch_size=100, shuffle=False,
        num_workers=loader_workers, pin_memory=True,
        persistent_workers=loader_workers > 0,
    )
    return worker_loaders, test_loader, num_classes
