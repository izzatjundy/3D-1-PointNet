"""Train PointNet on ModelNet40.

Usage:
    python -m src.train --run-name full_s0 --seed 0
    python -m src.train --run-name notnet_s0 --seed 0 --no-input-tnet --no-feature-tnet
    python -m src.train --run-name overfit --overfit-n 64 --epochs 100     # sanity check
    python -m src.train --run-name timing --epochs 2                       # measure epoch time

Outputs:
    results/<run>/log.csv        one row per epoch
    results/<run>/summary.json   final numbers for the report
    results/<run>/env.json       hardware + versions
    results/<run>/config.json    exact settings used
    checkpoints/<run>_best.pt, <run>_last.pt   (git-ignored)
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.dataset import ModelNet40
from src.model import PointNetCls, orthogonality_loss
from src.transforms import TrainAugment
from src.utils import env_info, load_config, mean_class_accuracy, overall_accuracy, save_json, set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=None, help="overrides config seed")
    p.add_argument("--epochs", type=int, default=None, help="overrides config epochs")
    p.add_argument("--root", default=None, help="overrides data.root")
    p.add_argument("--no-input-tnet", action="store_true")
    p.add_argument("--no-feature-tnet", action="store_true")
    p.add_argument("--overfit-n", type=int, default=0, help="train+test on the first N shapes only")
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, reg_weight, device):
    model.train()  # dropout ON, BatchNorm updates its statistics
    total_loss, correct, seen = 0.0, 0, 0
    for points, labels in loader:
        points, labels = points.to(device), labels.to(device)

        logits, feat_trans = model(points)
        loss = F.cross_entropy(logits, labels)
        if feat_trans is not None:
            loss = loss + reg_weight * orthogonality_loss(feat_trans)

        optimizer.zero_grad()  # clear old gradients
        loss.backward()        # compute new gradients
        optimizer.step()       # update the weights

        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += len(labels)
    return total_loss / seen, correct / seen


@torch.no_grad()  # no gradients needed for evaluation -> faster, less memory
def evaluate(model, loader, device, num_classes):
    model.eval()  # dropout OFF, BatchNorm uses stored statistics
    all_preds, all_labels = [], []
    for points, labels in loader:
        logits, _ = model(points.to(device))
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_labels.append(labels.numpy())
    preds, labels = np.concatenate(all_preds), np.concatenate(all_labels)
    return overall_accuracy(preds, labels), mean_class_accuracy(preds, labels, num_classes)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # command-line overrides
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.root is not None:
        cfg["data"]["root"] = args.root
    if args.no_input_tnet:
        cfg["model"]["use_input_tnet"] = False
    if args.no_feature_tnet:
        cfg["model"]["use_feature_tnet"] = False

    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(cfg["out_dir"], args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(cfg["ckpt_dir"], exist_ok=True)
    save_json(env_info(), os.path.join(run_dir, "env.json"))
    save_json({**cfg, "overfit_n": args.overfit_n}, os.path.join(run_dir, "config.json"))

    # ---------------- data ----------------
    d, a = cfg["data"], cfg["augment"]
    augment = TrainAugment(a["up_axis"], a["jitter_sigma"], a["jitter_clip"], seed=cfg["seed"])
    if args.overfit_n:
        # sanity check: no augmentation, test on the SAME shapes -> train acc should reach ~100%
        base = ModelNet40(d["root"], "train", d["num_points"], cache_dir=d["cache_dir"])
        # RANDOM shapes: the data is stored class by class, so the first N would all be airplanes
        idx = np.random.default_rng(cfg["seed"]).choice(len(base), size=args.overfit_n, replace=False)
        train_set = test_set = Subset(base, idx.tolist())
        print("overfit subset covers", len(np.unique(base.labels[idx])), "classes")
    else:
        train_set = ModelNet40(d["root"], "train", d["num_points"], augment, d["cache_dir"])
        test_set = ModelNet40(d["root"], "test", d["num_points"], cache_dir=d["cache_dir"])

    t = cfg["train"]
    g = torch.Generator().manual_seed(cfg["seed"])  # makes the shuffling order reproducible
    # drop_last=True: a final batch of size 1 would crash BatchNorm in training mode
    train_loader = DataLoader(train_set, batch_size=t["batch_size"], shuffle=True,
                              drop_last=len(train_set) > t["batch_size"], generator=g, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=t["batch_size"], shuffle=False, num_workers=0)
    print(f"train {len(train_set)} | test {len(test_set)} | device {device}")

    # ---------------- model + optimizer ----------------
    m = cfg["model"]
    model = PointNetCls(d["num_classes"], m["use_input_tnet"], m["use_feature_tnet"], m["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])

    def lr_at(epoch):  # step decay with a floor, like the official code
        return max(t["lr"] * t["lr_gamma"] ** (epoch // t["lr_step_epochs"]), t["lr_min"])

    # ---------------- training loop ----------------
    log_path = os.path.join(run_dir, "log.csv")
    columns = ["epoch", "lr", "train_loss", "train_acc", "test_oa", "test_macc", "epoch_time_s", "peak_mem_MB"]
    with open(log_path, "w", newline="") as file:
        csv.writer(file).writerow(columns)

    best_oa, best_epoch = -1.0, -1
    for epoch in range(t["epochs"]):
        lr = lr_at(epoch)
        for group in optimizer.param_groups:
            group["lr"] = lr
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, t["reg_weight"], device)
        epoch_time = time.time() - start
        test_oa, test_macc = evaluate(model, test_loader, device, d["num_classes"])
        peak_mb = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else 0.0

        with open(log_path, "a", newline="") as file:
            csv.writer(file).writerow([epoch + 1, lr, round(train_loss, 4), round(train_acc, 4),
                                       round(test_oa, 4), round(test_macc, 4), round(epoch_time, 1), round(peak_mb)])
        print(f"ep {epoch + 1:3d} | lr {lr:.5f} | loss {train_loss:.3f} | train {train_acc:.3f} "
              f"| test OA {test_oa:.4f} mAcc {test_macc:.4f} | {epoch_time:.1f}s | {peak_mb:.0f}MB")

        torch.save(model.state_dict(), os.path.join(cfg["ckpt_dir"], f"{args.run_name}_last.pt"))
        if test_oa > best_oa:
            best_oa, best_epoch = test_oa, epoch + 1
            torch.save(model.state_dict(), os.path.join(cfg["ckpt_dir"], f"{args.run_name}_best.pt"))

    summary = {"run": args.run_name, "seed": cfg["seed"], "epochs": t["epochs"],
               "last_oa": test_oa, "last_macc": test_macc,
               "best_oa": best_oa, "best_epoch": best_epoch,
               "note": "best_oa is chosen on the test set -> optimistic; report last_oa as main number"}
    save_json(summary, os.path.join(run_dir, "summary.json"))
    print(summary)


if __name__ == "__main__":
    main()
