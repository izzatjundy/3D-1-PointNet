"""Small helpers: seeding, metrics, environment info, config/JSON files."""
import json
import os
import platform
import random

import numpy as np
import torch
import yaml


def set_seed(seed):
    """Seed every random number generator we use, so a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # does nothing if there is no GPU


def overall_accuracy(preds, labels):
    """Fraction of all test shapes classified correctly (paper: 'overall accuracy')."""
    preds, labels = np.asarray(preds), np.asarray(labels)
    return float((preds == labels).mean())


def mean_class_accuracy(preds, labels, num_classes):
    """Accuracy of each class separately, then averaged (paper: 'avg. class accuracy').

    Differs from overall accuracy because classes have very different sizes
    (e.g. many chairs, few bowls): here every class counts equally.
    """
    preds, labels = np.asarray(preds), np.asarray(labels)
    per_class = []
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:  # skip classes that do not appear
            per_class.append((preds[mask] == c).mean())
    return float(np.mean(per_class))


def env_info():
    """Versions and hardware -> goes into report section 2."""
    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "gpu": None,
        "gpu_memory_GB": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_GB"] = round(props.total_memory / 1024**3, 1)
    return info


def load_config(path):
    with open(path) as file:
        return yaml.safe_load(file)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as file:
        json.dump(obj, file, indent=2)


if __name__ == "__main__":
    print(env_info())
    # 5 shapes: four of class 0 (one misclassified as 1), one of class 1 (correct)
    print("overall:", overall_accuracy([0, 0, 0, 1, 1], [0, 0, 0, 0, 1]), "(expect 0.8)")
    print("mean-class:", mean_class_accuracy([0, 0, 0, 1, 1], [0, 0, 0, 0, 1], 2), "(expect (0.75 + 1.0) / 2 = 0.875)")
