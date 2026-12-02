"""Point-cloud transforms. All take/return (N, 3) tensors (or arrays — pick one).

Two groups:
  - TRAIN augmentation (paper §5.1 / official provider.py)
  - TEST-time stress tests for the Phase 4 ablation
"""
import torch


# ---------- training augmentation ----------

def rotate_up_axis(points, angle=None):
    """Rotate around the up axis by `angle` (random in [0, 2π) if None).
    TODO: confirm which axis is up in this dataset by plotting (Y or Z?).
    """
    raise NotImplementedError


def jitter(points, sigma: float, clip: float):
    """Add clipped Gaussian noise to every coordinate."""
    raise NotImplementedError


class TrainAugment:
    """Compose the augmentations used in the paper. TODO."""

    def __init__(self, cfg):
        raise NotImplementedError

    def __call__(self, points):
        raise NotImplementedError


# ---------- test-time stress tests (ablation) ----------

def permute_points(points, generator=None):
    """Random reordering of the N points."""
    raise NotImplementedError


def random_so3_matrix(generator=None):
    """UNIFORM random 3x3 rotation (det = +1).
    Random Euler angles are NOT uniform. Look up: QR of a Gaussian matrix
    (fix signs!) or a random unit quaternion. Verify det == 1 and R R^T == I.
    """
    raise NotImplementedError


def rotate_so3(points, generator=None):
    raise NotImplementedError


def subsample(points, k: int, generator=None):
    """Keep a random subset of k points (1024 -> 512 -> 256 -> 128)."""
    raise NotImplementedError
