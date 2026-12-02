"""Phase 4 ablation: test-time robustness of trained checkpoints.

Usage (target):
    python -m src.evaluate --ckpt checkpoints/full_s0.pt checkpoints/notnet_s0.pt \
        --tests perm rot_up rot_so3 dropout
Output: results/ablation.csv + plots.
"""


def eval_with_transform(model, dataset, transform, device, repeats: int = 1):
    """Apply `transform` to every test sample, evaluate, repeat with different
    random seeds -> return mean and std of overall accuracy."""
    raise NotImplementedError


def run_permutation_test(model, dataset, device):
    raise NotImplementedError


def run_rotation_tests(model, dataset, device):
    """(a) random up-axis rotation, (b) uniform SO(3). Compare to clean accuracy."""
    raise NotImplementedError


def run_dropout_test(model, dataset, device, ks=(1024, 512, 256, 128)):
    """Accuracy vs number of kept points. Plot for both models on one figure."""
    raise NotImplementedError


def plot_critical_points(model, sample, out_path):
    """BONUS: points whose features win the max-pool. Needs the model to return
    argmax indices. Scatter all points (grey) + critical points (red)."""
    raise NotImplementedError


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
