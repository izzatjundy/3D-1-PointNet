"""Train PointNet on ModelNet40.

Usage (target):
    python -m src.train --config configs/default.yaml --seed 0 --run-name full_s0
    python -m src.train --config configs/default.yaml --seed 0 --run-name notnet_s0 \
        --no-input-tnet --no-feature-tnet
"""
import argparse


def parse_args():
    # TODO: --config, --seed, --run-name, --no-input-tnet, --no-feature-tnet,
    #       --epochs (override), --overfit-n (Phase 3 sanity check)
    raise NotImplementedError


def train_one_epoch(model, loader, optimizer, cfg, device):
    """Loss = cross_entropy(logits, y) + reg_weight * orthogonality_loss(feat_trans)
    (skip the reg term when feat_trans is None).
    Returns dict: loss, acc, epoch_time_s.
    """
    raise NotImplementedError


def evaluate(model, loader, device, num_classes):
    """model.eval() + torch.no_grad(). Returns overall acc, mean-class acc,
    and the raw predictions (useful for a confusion matrix later)."""
    raise NotImplementedError


def main():
    # TODO:
    # 1. args + config, set_seed, save env_info to results/<run>/env.json
    # 2. datasets + DataLoaders (train with TrainAugment, test without)
    # 3. model, optimizer, LR scheduler (as in Phase 0 notes)
    # 4. loop over epochs: train, evaluate, log a CSV row
    #    (epoch, lr, train_loss, train_acc, test_oa, test_macc, time, max_mem_MB)
    #    torch.cuda.reset_peak_memory_stats() / max_memory_allocated()
    # 5. save best + last checkpoint to checkpoints/ (git-ignored)
    # Decide: report best-epoch or last-epoch accuracy? Picking the best epoch
    # on the TEST set is optimistic — say which you did in the report.
    raise NotImplementedError


if __name__ == "__main__":
    main()
