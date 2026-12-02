"""ModelNet40 (HDF5, 2048 pts/shape) dataset.

Data layout (modelnet40_ply_hdf5_2048):
    ply_data_train0.h5 ... ply_data_train4.h5
    ply_data_test0.h5, ply_data_test1.h5
    train_files.txt, test_files.txt, shape_names.txt
Each .h5 has keys 'data' (S, 2048, 3) float32 and 'label' (S, 1) uint8.

Questions to answer before coding:
  - Are the shapes already centered / scaled to the unit sphere? (check min/max/norm)
  - Which axis is "up"? (plot a chair or airplane and look)
"""
import torch
from torch.utils.data import Dataset


def load_h5_split(root: str, split: str):
    """Load all h5 files of one split.

    Returns:
        points: np.ndarray (S, 2048, 3) float32
        labels: np.ndarray (S,) int64
    TODO:
      - read the file list (train_files.txt / test_files.txt); paths inside may be
        absolute/relative to the original repo -> use only the basename
      - concatenate across files
    """
    raise NotImplementedError


def load_shape_names(root: str) -> list[str]:
    """TODO: read shape_names.txt -> list of 40 class names."""
    raise NotImplementedError


class ModelNet40H5(Dataset):
    """Returns (points, label) with points shaped (num_points, 3).

    Decide here: does the transpose to (3, N) happen in the dataset or the model?
    Write the decision down and stick to it.
    """

    def __init__(self, root: str, split: str = "train", num_points: int = 1024,
                 transform=None):
        # TODO: load data once, store as arrays
        # TODO: store num_points and transform
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        # TODO:
        #   1. take the first `num_points` points (what does the official code do?
        #      first-N vs random-N — is the h5 already shuffled?)
        #   2. apply self.transform (augmentation) if given — train split only
        #   3. return torch.float32 points, torch.long label
        raise NotImplementedError


if __name__ == "__main__":
    # Phase 1 checkpoint: sizes, shapes, label range, and save a plot of a few shapes.
    pass
