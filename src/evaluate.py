"""Ablation / robustness tests on trained checkpoints (no retraining) + plots.

Usage:
    python -m src.evaluate --runs full_s0 full_s1 full_s2 notnet_s0

Tests (applied to every test shape):
    clean        no change                         -> baseline accuracy
    permute      shuffle the order of the points   -> should be IDENTICAL to clean
    rotate_up    random spin around the up axis    -> seen in training, should stay high
    rotate_so3   random rotation in ANY direction  -> never seen in training, expect a big drop
    points_512 / points_256 / points_128           -> keep only k random points

Outputs (in --out, default results/ablation/):
    ablation.csv           one row per (run, test): mean/std over repeats
    ablation_summary.csv   one row per (group, test): mean/std over seeds (full vs notnet)
    robustness_bars.png    bar chart of the tests per group
    point_dropout.png      accuracy vs number of points
    training_curves.png    test accuracy per epoch for every run + paper line
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")  # draw to files, no screen needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.dataset import ModelNet40
from src.model import PointNetCls
from src.transforms import permute_points, rotate_so3, rotate_up_axis, subsample
from src.utils import load_config, mean_class_accuracy, overall_accuracy

PAPER_OA = 0.892  # PointNet paper, Table 1, ModelNet40 overall accuracy


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run names, e.g. full_s0 notnet_s0")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--root", default=None, help="overrides data.root")
    p.add_argument("--cache-dir", default=None, help="overrides data.cache_dir (folder with modelnet40_test.npz)")
    p.add_argument("--results-dir", default="results", help="where <run>/config.json and log.csv are")
    p.add_argument("--ckpt-dir", default="checkpoints", help="where <run>_last.pt is")
    p.add_argument("--which", default="last", choices=["last", "best"])
    p.add_argument("--repeats", type=int, default=3, help="repeats for random tests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/ablation")
    return p.parse_args()


def group_of(run):
    """'full_s0' -> 'full', 'notnet_s1' -> 'notnet' (runs that differ only by seed)."""
    return run.rsplit("_s", 1)[0]


def load_model(run, results_dir, ckpt_dir, which, device):
    """Rebuild the model with the SAME settings it was trained with, then load its weights."""
    with open(os.path.join(results_dir, run, "config.json")) as file:
        cfg = json.load(file)
    m = cfg["model"]
    model = PointNetCls(cfg["data"]["num_classes"], m["use_input_tnet"], m["use_feature_tnet"], m["dropout"])
    state = torch.load(os.path.join(ckpt_dir, f"{run}_{which}.pt"), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval()  # eval(): dropout off, BatchNorm uses stored statistics


@torch.no_grad()
def predict(model, points, device, batch_size=64):
    """points: numpy (S, N, 3) -> predicted class ids (S,)"""
    preds = []
    for i in range(0, len(points), batch_size):
        batch = torch.from_numpy(points[i:i + batch_size]).float().to(device)
        logits, _ = model(batch)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def make_tests(up_axis):
    """name -> (function(points_of_one_shape, rng) -> new points, is_random)"""
    tests = {
        "clean": (lambda p, rng: p, False),
        "permute": (permute_points, True),
        "rotate_up": (lambda p, rng: rotate_up_axis(p, rng, up_axis), True),
        "rotate_so3": (rotate_so3, True),
    }
    for k in (512, 256, 128):
        # k=k freezes the current k inside the lambda (without it, all three would use k=128)
        tests[f"points_{k}"] = (lambda p, rng, k=k: subsample(p, k, rng), True)
    return tests


def write_csv(rows, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_bars(summary, groups, out_dir):
    names = ["clean", "permute", "rotate_up", "rotate_so3"]
    width = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, g in enumerate(groups):
        means = [summary[(g, n)]["oa_mean"] for n in names]
        stds = [summary[(g, n)]["oa_std"] for n in names]
        x = np.arange(len(names)) + i * width
        ax.bar(x, means, width, yerr=stds, capsize=3, label=g)
        for xi, m in zip(x, means):
            ax.text(xi, m + 0.01, f"{m:.3f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(names)) + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(names)
    ax.set_ylabel("test overall accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Robustness tests (no retraining)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "robustness_bars.png"), dpi=150)
    plt.close(fig)


def plot_point_dropout(summary, groups, out_dir):
    ks = [1024, 512, 256, 128]
    fig, ax = plt.subplots(figsize=(6, 4))
    for g in groups:
        means = [summary[(g, "clean" if k == 1024 else f"points_{k}")]["oa_mean"] for k in ks]
        ax.plot(ks, means, marker="o", label=g)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(ks)
    ax.invert_xaxis()  # read left to right: fewer and fewer points
    ax.set_xlabel("number of points kept")
    ax.set_ylabel("test overall accuracy")
    ax.set_title("Point dropout")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "point_dropout.png"), dpi=150)
    plt.close(fig)


def plot_training_curves(runs, results_dir, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run in runs:
        path = os.path.join(results_dir, run, "log.csv")
        if not os.path.exists(path):
            continue
        with open(path) as file:
            rows = list(csv.DictReader(file))
        ax.plot([int(r["epoch"]) for r in rows], [float(r["test_oa"]) for r in rows], label=run, linewidth=1)
    ax.axhline(PAPER_OA, color="black", linestyle="--", linewidth=1, label=f"paper {PAPER_OA}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("test overall accuracy")
    ax.set_ylim(0.3, 1)
    ax.set_title("Training curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    root = args.root or cfg["data"]["root"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    test_set = ModelNet40(root, "test", cache_dir=args.cache_dir or cfg["data"]["cache_dir"])
    points = test_set.points[:, : cfg["data"]["num_points"]]
    labels = test_set.labels
    num_classes = cfg["data"]["num_classes"]
    tests = make_tests(cfg["augment"]["up_axis"])
    print(f"test shapes {len(labels)} | device {device} | runs {args.runs}")

    # ---------- every run x every test ----------
    rows = []
    for run in args.runs:
        model = load_model(run, args.results_dir, args.ckpt_dir, args.which, device)
        for name, (fn, is_random) in tests.items():
            oas, maccs = [], []
            for r in range(args.repeats if is_random else 1):
                # same seed for every run -> every model sees the SAME rotations / subsets (fair comparison)
                rng = np.random.default_rng(args.seed + r)
                changed = np.stack([fn(p, rng) for p in points]).astype(np.float32)
                preds = predict(model, changed, device)
                oas.append(overall_accuracy(preds, labels))
                maccs.append(mean_class_accuracy(preds, labels, num_classes))
            row = {"run": run, "group": group_of(run), "test": name,
                   "oa_mean": round(float(np.mean(oas)), 4), "oa_std": round(float(np.std(oas)), 4),
                   "macc_mean": round(float(np.mean(maccs)), 4), "macc_std": round(float(np.std(maccs)), 4),
                   "repeats": len(oas)}
            rows.append(row)
            print(f"{run:12s} {name:11s} OA {row['oa_mean']:.4f} +- {row['oa_std']:.4f} | mAcc {row['macc_mean']:.4f}")
    write_csv(rows, os.path.join(args.out, "ablation.csv"))

    # ---------- average over seeds: one line per (group, test) ----------
    groups = list(dict.fromkeys(r["group"] for r in rows))  # unique, keeps order
    summary, summary_rows = {}, []
    for g in groups:
        for name in tests:
            sel = [r for r in rows if r["group"] == g and r["test"] == name]
            oa = [r["oa_mean"] for r in sel]
            macc = [r["macc_mean"] for r in sel]
            s = {"group": g, "test": name, "n_runs": len(sel),
                 "oa_mean": round(float(np.mean(oa)), 4), "oa_std": round(float(np.std(oa)), 4),
                 "macc_mean": round(float(np.mean(macc)), 4), "macc_std": round(float(np.std(macc)), 4)}
            summary[(g, name)] = s
            summary_rows.append(s)
    write_csv(summary_rows, os.path.join(args.out, "ablation_summary.csv"))

    print("\n=== summary (mean +- std over seeds) ===")
    for s in summary_rows:
        print(f"{s['group']:8s} {s['test']:11s} OA {s['oa_mean']:.4f} +- {s['oa_std']:.4f} "
              f"| mAcc {s['macc_mean']:.4f} +- {s['macc_std']:.4f} | runs {s['n_runs']}")

    plot_bars(summary, groups, args.out)
    plot_point_dropout(summary, groups, args.out)
    plot_training_curves(args.runs, args.results_dir, args.out)
    print(f"\nsaved CSVs and plots to {args.out}/")


if __name__ == "__main__":
    main()
