# IF5152 Reproducibility Project — Track 3D-1: PointNet

Replication of **PointNet** (Qi et al., *PointNet: Deep Learning on Point Sets for 3D Classification and
Segmentation*, CVPR 2017, [arXiv:1612.00593](https://arxiv.org/abs/1612.00593)) on ModelNet40 classification
(1 024 points), plus the mandatory robustness ablation.

- **Stream:** 3D Computer Vision
- **Track:** 3D-1 Point Clouds — PointNet
- **Targets:** paper Table 1 (ModelNet40 classification) and Table 5 (input/feature transform ablation)
- **Report:** [`report/main.pdf`](report/main.pdf) (LaTeX source in [`report/`](report/))

## Results

**Classification** (ModelNet40 test set, final epoch, mean ± std over seeds):

| Model | Overall acc. | Mean class acc. | Seeds |
|---|---|---|---|
| Paper (Table 1) | 89.2% | 86.2% | – |
| This work, full PointNet | **87.06 ± 0.60%** | **84.29 ± 1.08%** | 3 |
| This work, without T-Nets | 86.26% | 83.60% | 1 |

**Robustness ablation** (no retraining, overall accuracy):

| Test | Full (3 seeds) | No T-Nets (1 seed) |
|---|---|---|
| Clean | 87.06 ± 0.60% | 86.26% |
| Points shuffled | 87.06 ± 0.60% | 86.26% |
| Random rotation around up axis | 87.02 ± 0.35% | 85.97% |
| Random SO(3) rotation | 9.38 ± 0.64% | 10.17% |
| 512 points kept | 84.13 ± 0.62% | 83.60% |
| 256 points kept | 75.20 ± 0.56% | 75.72% |
| 128 points kept | 57.74 ± 0.53% | 58.89% |

**Short version:** the replication lands 2.1 points below the paper, more than the seed variance. The likely
causes are regularization differences (dropout placement, scale of the orthogonality loss), disagreements between
the paper and its official code, and unofficial data. Max-pooling makes the model exactly invariant to point order.
The T-Net gives no robustness to rotations that are not in the training augmentation. See the report, Chapters III–IV.

Raw numbers: `results/<run>/log.csv` (per epoch), `results/<run>/summary.json`, `results/ablation/*.csv`.
Plots: `results/ablation/*.png`.

## Environment

| | Training | Evaluation (ablation) |
|---|---|---|
| Platform | Kaggle Notebooks, GPU T4 ×2 accelerator (the script uses one GPU, `cuda:0`) | Laptop, CPU only |
| GPU | NVIDIA Tesla T4, 14.6 GB | – |
| Python | 3.13.16 | 3.12.10 |
| PyTorch | 2.11.0+cu130 (CUDA 13.0) | 2.2.2 (CPU) |
| NumPy | 2.1.3 | 1.26.4 |
| Packages | [`requirements.txt`](requirements.txt) | [`requirements-eval.txt`](requirements-eval.txt) |
| Time / memory | ~20 s/epoch (~1.5 h per 250-epoch run), peak 1 271 MB | ~15 min for all tests |

The clean test accuracies from the CPU evaluation are identical to those measured on the T4 during training.

## Dataset

The official `modelnet40_ply_hdf5_2048` download (Stanford server) was unavailable, so the Kaggle dataset
[`bastiennes/modelnet40`](https://www.kaggle.com/datasets/bastiennes/modelnet40) was used (accessed 11 December 2026).

- Layout: `ModelNet40_PLY/<class>/{train,test}/*.ply`, 40 classes, 9 843 train / 2 468 test shapes
- Each `.ply` file is already a point cloud: 1 024 points (float64 xyz), centred, scaled to the unit sphere
- Up axis is **z** (see `results/samples.png`); the official code rotates around y because its data is y-up
- Kaggle mount path: `/kaggle/input/datasets/bastiennes/modelnet40/ModelNet40_PLY`

On first load, `src/dataset.py` reads all `.ply` files once and caches them as `modelnet40_{train,test}.npz`
(`--cache-dir`). Later runs load the cache in about a second.

The dataset and checkpoints are not in this repository (see `.gitignore`).

## Reproduction

### 1. Training (Kaggle, GPU) — [`notebooks/01_training.ipynb`](notebooks/01_training.ipynb)

Notebook settings: GPU T4, Internet on, input dataset `bastiennes/modelnet40`, secret `GITHUB_TOKEN`
(read-only token, used only to clone this private repository).

```bash
ROOT=/kaggle/input/datasets/bastiennes/modelnet40/ModelNet40_PLY

# self-tests
python -m src.dataset $ROOT          # sizes, shapes, label range
python -m src.model                  # output shapes, parameter count (3.48 M), permutation invariance

# sanity check: overfit 64 random shapes (training accuracy must reach ~100%)
python -m src.train --run-name overfit --overfit-n 64 --epochs 100 --root $ROOT

# main runs (~1.5 h each on one T4)
python -m src.train --run-name full_s0 --seed 0 --epochs 250 --root $ROOT
python -m src.train --run-name full_s1 --seed 1 --epochs 250 --root $ROOT
python -m src.train --run-name full_s2 --seed 2 --epochs 250 --root $ROOT
python -m src.train --run-name notnet_s0 --seed 0 --epochs 250 --root $ROOT --no-input-tnet --no-feature-tnet
```

Each run writes `results/<run>/{log.csv,summary.json,env.json,config.json}` and
`checkpoints/<run>_{last,best}.pt`. The reported numbers use the **final** epoch (`last`).
`best` picks an epoch using test accuracy, so it is optimistic and only shown for reference.
There is no validation split; this follows the official code.

### 2. Robustness evaluation (local CPU) — [`notebooks/02_evaluate_local.ipynb`](notebooks/02_evaluate_local.ipynb)

From the training notebook's Kaggle output, download `checkpoints/*_last.pt` into `checkpoints/` and
`cache/modelnet40_test.npz` into `data/cache/`. Browsers may save these files with a `.zip` extension.
If so, rename them back to `.pt` / `.npz`; do not unzip them.

```bash
pip install -r requirements-eval.txt
python -m src.evaluate --runs full_s0 full_s1 full_s2 notnet_s0 --cache-dir data/cache
```

Output: `results/ablation/{ablation.csv,ablation_summary.csv,training_curves.png,robustness_bars.png,point_dropout.png}`.

## Configuration

All hyperparameters are in [`configs/default.yaml`](configs/default.yaml). Each value is tagged with its source
(paper / official code / own choice). The settings were checked against the paper and the official code
([charlesq34/pointnet](https://github.com/charlesq34/pointnet)). The differences are listed in the report
(Table 2.1) and in [`notes.md`](notes.md):

- the paper and its code disagree on LR decay, jitter σ and dropout placement
- this implementation differs from the code in dropout (D1), the scale of the orthogonality loss (D2) and the
  BatchNorm momentum schedule (D3)

Seeds are fixed for Python, NumPy, PyTorch, data shuffling and augmentation.

## Repository Layout

```
├── configs/default.yaml     # hyperparameters with sources
├── src/
│   ├── dataset.py           # ModelNet40 .ply loader + .npz cache
│   ├── model.py             # PointNet (T-Nets, shared MLP, max-pool), orthogonality loss
│   ├── transforms.py        # training augmentation + test-time stress tests
│   ├── train.py             # training loop, logging, checkpoints
│   ├── evaluate.py          # robustness ablation + plots
│   └── utils.py             # seeding, metrics, environment info
├── notebooks/
│   ├── 01_training.ipynb    # Kaggle training run (with outputs)
│   └── 02_evaluate_local.ipynb  # local CPU evaluation (with outputs)
├── results/                 # logs, summaries, ablation tables and plots
├── report/                  # LaTeX report (main.tex, chapters/, figures/, main.pdf)
├── docs/CODE_GUIDE.md       # explanation of every file
├── notes.md                 # paper notes, paper-vs-code comparison
└── AI_AUDIT_LOG.md          # AI-tool usage log
```

## Use of AI Tools

Claude Code was used to scaffold the project, write initial versions of the scripts, and draft the report.
Errors it introduced, and how they were found, are documented in the report (Chapter V).
