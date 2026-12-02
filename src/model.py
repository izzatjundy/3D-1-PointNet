"""PointNet classification network (Qi et al., CVPR 2017, Fig. 2).

Shape convention used in this file: (B, C, N)  <- channels first, for Conv1d.
"""
import torch
import torch.nn as nn


class TNet(nn.Module):
    """Predicts a k x k transform from a point set.

    Structure (check against paper supplementary):
        shared MLP (64, 128, 1024) -> max-pool over points -> FC (512, 256) -> FC k*k
    Each layer except the last: + BatchNorm + ReLU.

    Think: why initialise so the output starts at the identity matrix?
    """

    def __init__(self, k: int):
        super().__init__()
        self.k = k
        # TODO: define layers (shared MLP = Conv1d with kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, k, N) -> (B, k, k)"""
        # TODO: shared MLP -> max over N -> FCs -> reshape -> + identity
        raise NotImplementedError


class PointNetCls(nn.Module):
    """Input (B, 3, N) -> logits (B, num_classes).

    Pipeline:
        [input T-Net 3x3] -> shared MLP (64, 64)
        -> [feature T-Net 64x64] -> shared MLP (64, 128, 1024)
        -> max-pool (symmetric function!) -> global feature (B, 1024)
        -> FC 512 -> FC 256 (+dropout) -> FC num_classes
    """

    def __init__(self, num_classes: int = 40, use_input_tnet: bool = True,
                 use_feature_tnet: bool = True, dropout: float = 0.3):
        super().__init__()
        # TODO: define layers; only build T-Nets if the flags are on

    def forward(self, x: torch.Tensor):
        """Returns:
            logits: (B, num_classes)
            feat_trans: (B, 64, 64) or None   (needed for the regularizer)
        Optional for Phase 4 bonus: also return argmax indices of the max-pool
        (= critical points).
        """
        # TODO: apply transform with torch.bmm — mind the (B, C, N) vs (B, N, C) order!
        raise NotImplementedError


def orthogonality_loss(trans: torch.Tensor) -> torch.Tensor:
    """|| I - A A^T ||_F^2, averaged over batch.  trans: (B, k, k)

    Check against the official code: is it squared? summed or mean? divided by 2?
    These small details change the effective reg_weight.
    """
    raise NotImplementedError


if __name__ == "__main__":
    # Phase 2 checkpoints:
    #   1. TNet(3) on torch.randn(4, 3, 1024) -> (4, 3, 3)
    #   2. PointNetCls on torch.randn(4, 3, 1024) -> (4, 40)
    #   3. model.eval(); shuffle points along N; logits must match (atol ~1e-5)
    #   4. print parameter count (official PointNet cls is ~3.5M)
    pass
