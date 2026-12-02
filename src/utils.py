"""Small helpers: seeding, metrics, logging, environment info."""


def set_seed(seed: int, deterministic: bool = False):
    """Seed python `random`, numpy, torch (CPU + CUDA).
    Also seed DataLoader workers (look up `worker_init_fn` / `generator`).
    Note: even with seeds, some CUDA ops are nondeterministic -> mention in report.
    """
    raise NotImplementedError


def overall_accuracy(preds, labels) -> float:
    raise NotImplementedError


def mean_class_accuracy(preds, labels, num_classes: int) -> float:
    """Average of per-class accuracies (paper reports BOTH metrics).
    Why does it differ from overall accuracy on ModelNet40? (class imbalance)
    """
    raise NotImplementedError


def env_info() -> dict:
    """Return python/torch/CUDA versions, GPU name, total VRAM.
    Save it to results/env.json at the start of each run.
    """
    raise NotImplementedError


def load_config(path: str) -> dict:
    raise NotImplementedError
