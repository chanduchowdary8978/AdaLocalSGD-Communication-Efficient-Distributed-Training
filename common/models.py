"""
common/models.py

Clean model factory. Add a new architecture by adding one entry to
MODEL_REGISTRY.
"""

import torchvision.models as tvm

MODEL_REGISTRY = {
    "resnet18": lambda num_classes: tvm.resnet18(weights=None, num_classes=num_classes),
    "resnet50": lambda num_classes: tvm.resnet50(weights=None, num_classes=num_classes),
}


def build_model(name, num_classes):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes)
