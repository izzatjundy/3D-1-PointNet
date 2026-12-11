"""PointNet classification network (Qi et al., CVPR 2017, Fig. 2 top).

Shape convention inside this file: (B, C, N)  <- channels first, for Conv1d.
    B = batch size, C = channels (features per point), N = number of points.
The dataset gives (B, N, 3); the transpose happens ONCE, at the start of PointNetCls.forward.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Part 1: T-Net (predicts a k x k alignment matrix)
# ---------------------------------------------------------------------------
class TNet(nn.Module):
    """Mini-PointNet that looks at the whole point set and outputs a k x k matrix.

    shared MLP (64, 128, 1024) -> max-pool over points -> FC (512, 256) -> FC k*k
    """

    def __init__(self, k):
        super().__init__()
        self.k = k
        # shared MLP: Conv1d with kernel_size=1 = the same small Linear layer applied to every point
        self.conv1 = nn.Conv1d(k, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=1)
        self.conv3 = nn.Conv1d(128, 1024, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        # fully connected part (works on the single global vector)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)
        # start as "do nothing": last layer outputs 0, and we add the identity in forward()
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        """x: (B, k, N) -> (B, k, k)"""
        batch_size = x.size(0)
        x = F.relu(self.bn1(self.conv1(x)))  # (B, 64, N)
        x = F.relu(self.bn2(self.conv2(x)))  # (B, 128, N)
        x = F.relu(self.bn3(self.conv3(x)))  # (B, 1024, N)
        x = torch.max(x, dim=2)[0]           # max over points -> (B, 1024)
        x = F.relu(self.bn4(self.fc1(x)))    # (B, 512)
        x = F.relu(self.bn5(self.fc2(x)))    # (B, 256)
        x = self.fc3(x)                      # (B, k*k)
        identity = torch.eye(self.k, device=x.device).flatten()  # (k*k,)
        x = x + identity                     # starts exactly at the identity matrix
        return x.view(batch_size, self.k, self.k)


# ---------------------------------------------------------------------------
# Part 2: PointNet classifier
# ---------------------------------------------------------------------------
class PointNetCls(nn.Module):
    """Input (B, N, 3) -> logits (B, num_classes), feature transform (B, 64, 64) or None."""

    def __init__(self, num_classes=40, use_input_tnet=True, use_feature_tnet=True, dropout=0.3):
        super().__init__()
        self.input_tnet = TNet(3) if use_input_tnet else None
        self.feature_tnet = TNet(64) if use_feature_tnet else None

        # shared MLP (64, 64)  -- before the feature transform
        self.conv1 = nn.Conv1d(3, 64, kernel_size=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=1)
        # shared MLP (64, 128, 1024)  -- after the feature transform
        self.conv3 = nn.Conv1d(64, 64, kernel_size=1)
        self.conv4 = nn.Conv1d(64, 128, kernel_size=1)
        self.conv5 = nn.Conv1d(128, 1024, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)

        # classifier on the global feature
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.bn6 = nn.BatchNorm1d(512)
        self.bn7 = nn.BatchNorm1d(256)
        self.dropout = nn.Dropout(p=dropout)  # p = probability to DROP (paper: keep ratio 0.7 -> p=0.3)

    def forward(self, x):
        x = x.transpose(1, 2)  # (B, N, 3) -> (B, 3, N)   <- the ONE transpose

        if self.input_tnet is not None:
            t = self.input_tnet(x)   # (B, 3, 3)
            x = torch.bmm(t, x)      # (B, 3, 3) @ (B, 3, N) -> (B, 3, N)

        x = F.relu(self.bn1(self.conv1(x)))  # (B, 64, N)
        x = F.relu(self.bn2(self.conv2(x)))  # (B, 64, N)

        feat_trans = None
        if self.feature_tnet is not None:
            feat_trans = self.feature_tnet(x)  # (B, 64, 64)
            x = torch.bmm(feat_trans, x)       # (B, 64, N)

        x = F.relu(self.bn3(self.conv3(x)))  # (B, 64, N)
        x = F.relu(self.bn4(self.conv4(x)))  # (B, 128, N)
        x = F.relu(self.bn5(self.conv5(x)))  # (B, 1024, N)

        x = torch.max(x, dim=2)[0]  # symmetric function: max over the N points -> (B, 1024)

        x = F.relu(self.bn6(self.fc1(x)))                # (B, 512)
        x = self.dropout(F.relu(self.bn7(self.fc2(x))))  # (B, 256)
        logits = self.fc3(x)                             # (B, num_classes)
        return logits, feat_trans


# ---------------------------------------------------------------------------
# Part 3: regularizer for the 64x64 feature transform
# ---------------------------------------------------------------------------
def orthogonality_loss(trans):
    """|| I - A A^T ||_F^2  (paper Eq. 2), averaged over the batch.  trans: (B, k, k)

    NOTE for the report: the official TF code uses tf.nn.l2_loss, which is
    sum(x^2) / 2 over the WHOLE batch (not the mean). Same idea, different scale.
    """
    k = trans.size(1)
    identity = torch.eye(k, device=trans.device).unsqueeze(0)  # (1, k, k)
    diff = identity - torch.bmm(trans, trans.transpose(1, 2))  # (B, k, k)
    return (diff ** 2).sum(dim=(1, 2)).mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(4, 1024, 3)  # fake batch: 4 shapes, 1024 points, xyz

    # 1. shapes
    print("TNet(3) :", TNet(3)(x.transpose(1, 2)).shape, "(expect 4, 3, 3)")
    model = PointNetCls()
    logits, ft = model(x)
    print("logits  :", logits.shape, "(expect 4, 40)")
    print("feat_tr :", ft.shape, "(expect 4, 64, 64)")
    print("reg loss:", orthogonality_loss(ft).item(), "(expect ~0 at init: T-Net starts at identity)")

    # 2. parameter count
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params  : {n_params / 1e6:.2f} M")

    # 3. permutation invariance (eval mode = no dropout, BatchNorm uses stored statistics)
    model.eval()
    with torch.no_grad():
        perm = torch.randperm(1024)
        out1, _ = model(x)
        out2, _ = model(x[:, perm, :])  # same shapes, points shuffled
    print("perm max diff:", (out1 - out2).abs().max().item(), "(expect < 1e-4)")

    # 4. variant without T-Nets (for the ablation)
    plain = PointNetCls(use_input_tnet=False, use_feature_tnet=False)
    logits, ft = plain(x)
    print("no-TNet :", logits.shape, "feat_trans =", ft)
