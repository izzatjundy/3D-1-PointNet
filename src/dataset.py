"""ModelNet40 point-cloud dataset (Kaggle: bastiennes/modelnet40, .ply files).

Data folder layout:
    root/
        airplane/
            train/airplane_0001.ply ...
            test/airplane_0627.ply ...
        bathtub/
        ...            (40 class folders)
Each .ply file is ONE shape, already a point cloud (no faces):
    1024 points, xyz as float64, centered, scaled to fit the unit sphere.
"""
import glob
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset


def read_ply(path):
    """Read one binary .ply point cloud -> np.ndarray (N, 3) float32."""
    with open(path, "rb") as file:
        raw = file.read()

    header_end = raw.index(b"\n", raw.index(b"end_header")) + 1  # first byte after the header
    header = raw[:header_end].decode("ascii")

    num_vertices = 0
    for line in header.splitlines():
        if line.startswith("element vertex"):
            num_vertices = int(line.split()[-1])  # "element vertex 1024" -> 1024

    dtype = "<f8" if "float64" in header or "double" in header else "<f4"  # little-endian float
    points = np.frombuffer(raw[header_end:], dtype=dtype, count=num_vertices * 3)
    return points.reshape(num_vertices, 3).astype(np.float32)


def load_shape_names(root):
    """Class names = the 40 folder names, sorted alphabetically (index i = class i)."""
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def load_ply_split(root, split):
    """Read every .ply of one split ('train' or 'test') from all class folders."""
    names = load_shape_names(root)
    all_points, all_labels = [], []
    for label, name in enumerate(names):  # enumerate gives (0, 'airplane'), (1, 'bathtub'), ...
        files = sorted(glob.glob(os.path.join(root, name, split, "*.ply")))
        for file in files:
            all_points.append(read_ply(file))
            all_labels.append(label)

    if not all_points:
        raise FileNotFoundError(f"No .ply files found in {root}/<class>/{split}/")

    points = np.stack(all_points, axis=0)  # list of (1024, 3) -> (S, 1024, 3)
    labels = np.array(all_labels, dtype=np.int64)  # (S,)
    return points, labels


class ModelNet40(Dataset):
    """One item = (points, label).

    points: float tensor of shape (num_points, 3)   <- N first, xyz last
    label:  long tensor, a single class id

    Shape convention decision: the dataset returns (N, 3).
    The MODEL will transpose to (3, N) for Conv1d. Only there, nowhere else.
    """

    def __init__(self, root, split="train", num_points=1024, transform=None, cache_dir=None):
        cache_file = os.path.join(cache_dir, f"modelnet40_{split}.npz") if cache_dir else None
        if cache_file and os.path.exists(cache_file):
            # fast path: one file instead of ~10k small .ply files
            data = np.load(cache_file)
            self.points, self.labels = data["points"], data["labels"]
        else:
            self.points, self.labels = load_ply_split(root, split)
            if cache_file:
                os.makedirs(cache_dir, exist_ok=True)
                np.savez(cache_file, points=self.points, labels=self.labels)
        self.num_points = num_points
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        pts = self.points[idx, : self.num_points]  # files have exactly 1024 points
        if self.transform is not None:
            pts = self.transform(pts)
        return torch.from_numpy(pts.copy()).float(), torch.tensor(self.labels[idx])


if __name__ == "__main__":
    # Usage: python -m src.dataset path/to/modelnet40
    root = sys.argv[1] if len(sys.argv) > 1 else "data/modelnet40"

    train = ModelNet40(root, "train")
    test = ModelNet40(root, "test")
    names = load_shape_names(root)

    pts, label = train[0]
    print("classes\t\t:", len(names))
    print("train size\t:", len(train))
    print("test size\t:", len(test))
    print("one sample\t:", pts.shape, pts.dtype, "label =", label.item(), names[label.item()])
    print("label range\t:", train.labels.min(), "to", train.labels.max())
    print("coord range\t:", train.points.min(), "to", train.points.max())
