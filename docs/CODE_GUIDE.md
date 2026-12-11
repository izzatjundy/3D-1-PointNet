# Code Guide: How Every File Works

Read this alongside the code. Each section explains **what** a file does, **why** it is written that way,
and **how to check** it works. Python/PyTorch basics are explained the first time they appear.

Files covered: `dataset.py`, `model.py`, `transforms.py`, `utils.py`, `configs/default.yaml`, `train.py`, `evaluate.py`.

---

## 0. Python and PyTorch basics used everywhere

| Syntax | Meaning |
|---|---|
| `import numpy as np` | load a library and give it a short name |
| `def f(a, b=1):` | define a function; `b` has a default value |
| `class A(B):` | define a class `A` that inherits behaviour from `B` |
| `self.x = ...` | store a value inside the object so other methods can use it |
| `__init__` | runs once when the object is created |
| `x[:, 0]` | all rows, column 0 |
| `x[:1024]` | the first 1024 rows |
| `x.shape` | the size of each dimension, e.g. `(1024, 3)` |
| `A if cond else B` | one-line if/else |
| `[f(v) for v in items]` | list comprehension: build a list by looping |
| `with open(...) as file:` | open a file and close it automatically afterwards |
| `if __name__ == "__main__":` | code below runs only when you run this file directly (`python -m src.xxx`), not when another file imports it |
| `python -m src.model` | run `src/model.py` as part of the `src` package (so `from src.x import y` works) |

**Tensor shapes.** Throughout the project:
- `B` = batch size (how many shapes are processed together, e.g. 32)
- `N` = number of points per shape (1024)
- `C` = channels = numbers per point (3 for xyz, then 64, 128, 1024 features)

---

## 1. `src/dataset.py` — loading ModelNet40

### The data
Kaggle dataset `bastiennes/modelnet40`, mounted at
`/kaggle/input/datasets/bastiennes/modelnet40/...`. Layout:

```
ModelNet40_PLY/
  airplane/train/airplane_0001.ply
  airplane/test/airplane_0627.ply
  bathtub/...
  (40 class folders)
```

Each `.ply` file = one shape = **1024 points**, already centered at (0,0,0) and scaled so the farthest
point is at distance 1. No mesh faces, so no surface sampling is needed.

> Report note: this is not the official `modelnet40_ply_hdf5_2048` (Stanford server unavailable).
> Someone else produced these 1024 points; their sampling method is unknown → possible small accuracy gap.

### `read_ply(path)`
A `.ply` file = a **text header** + **raw binary numbers**.

```
ply
format binary_little_endian 1.0
element vertex 1024          <- number of points
property float64 x           <- each coordinate is an 8-byte float
property float64 y
property float64 z
end_header
<1024 * 3 * 8 bytes of numbers>
```

Steps:
1. Read the whole file as bytes.
2. Find where `end_header` ends → everything after is data.
   (The header uses Windows line endings `\r\n`, so we search for the `\n` after `end_header`.)
3. Read `element vertex 1024` → number of points.
4. `np.frombuffer(..., dtype="<f8")` turns bytes into float64 numbers (`<` = little-endian, `f8` = 8-byte float).
5. `.reshape(N, 3)` turns `[x0, y0, z0, x1, y1, z1, ...]` into rows; `.astype(np.float32)` because
   GPUs work in float32.

### `load_shape_names(root)`
Class names = the folder names, sorted alphabetically. Position in the list = class id
(`airplane` = 0, `bathtub` = 1, ...).

### `load_ply_split(root, split)`
Loops over every class folder, reads every `.ply` in `<class>/<split>/`, and builds:
- `points`: `(S, 1024, 3)` float32, S = number of shapes
- `labels`: `(S,)` int64

`np.stack` turns a list of `(1024, 3)` arrays into one `(S, 1024, 3)` array.
`enumerate(names)` gives `(0, 'airplane'), (1, 'bathtub'), ...` → the number becomes the label.

### `class ModelNet40(Dataset)`
PyTorch's `Dataset` is a template: fill in 3 methods and a `DataLoader` can serve batches.

| Method | Called when | Returns |
|---|---|---|
| `__init__` | dataset is created | (loads all files into memory once) |
| `__len__` | PyTorch asks "how many?" | number of shapes |
| `__getitem__(idx)` | PyTorch asks for item `idx` | `(points (1024, 3) float tensor, label)` |

`transform` is an optional function applied to the points (used for training augmentation only).

**Design decision:** the dataset returns `(N, 3)`. The model transposes to `(3, N)`.
The transpose happens in exactly one place → fewer bugs.

### Check
`python -m src.dataset <root>` → 40 classes, ~9843 train / 2468 test, sample `torch.Size([1024, 3])`.

---

## 2. `src/model.py` — the PointNet network

### Key building blocks

| Block | What it does |
|---|---|
| `nn.Conv1d(in, out, kernel_size=1)` | the **shared MLP**: the same small linear layer applied to every point separately. Kernel size 1 = looks at one point at a time. Expects `(B, C, N)`. |
| `nn.BatchNorm1d(C)` | rescales each channel to a stable range → smoother, faster training |
| `F.relu(x)` | sets negative values to 0 (non-linearity) |
| `nn.Linear(in, out)` | fully connected layer, used after pooling (one vector per shape) |
| `torch.max(x, dim=2)[0]` | max over the points dimension N; `[0]` = values (`[1]` would be which point won) |
| `torch.bmm(A, B)` | **b**atch **m**atrix **m**ultiply: one matrix product per shape in the batch |
| `nn.Dropout(p)` | randomly zeroes a fraction `p` of values during training (prevents overfitting); off in `eval()` mode |

Every layer follows the pattern **layer → BatchNorm → ReLU**.

### `class TNet(k)` — the alignment network
Input `(B, k, N)` → output `(B, k, k)` matrix.

```
shared MLP  k → 64 → 128 → 1024     (B, 1024, N)
max over points                      (B, 1024)
FC  1024 → 512 → 256 → k*k           (B, k*k)
+ identity, reshape                  (B, k, k)
```

**Identity trick:** the last layer is initialised to all zeros, and the identity matrix is added to its
output. So at the start of training the T-Net returns exactly the identity = "do nothing".
It only learns a transformation if that improves classification.

### `class PointNetCls` — the full classifier

| Code in `forward` | Shape after | Paper step |
|---|---|---|
| `x.transpose(1, 2)` | `(B, 3, N)` | the one transpose |
| `input_tnet` + `bmm` | `(B, 3, N)` | align input (3×3) |
| `conv1`, `conv2` | `(B, 64, N)` | shared MLP (64, 64) |
| `feature_tnet` + `bmm` | `(B, 64, N)` | align features (64×64) |
| `conv3`, `conv4`, `conv5` | `(B, 1024, N)` | shared MLP (64, 128, 1024) |
| `torch.max(x, dim=2)[0]` | `(B, 1024)` | **symmetric function** → global feature |
| `fc1`, `fc2` + dropout, `fc3` | `(B, 40)` | classifier → logits |

Returns `logits` (raw class scores; the highest = predicted class) and `feat_trans`
(the 64×64 matrix, needed for the regularization loss; `None` if the feature T-Net is off).

Flags `use_input_tnet` / `use_feature_tnet` turn the T-Nets off → the **ablation** model.

**Dropout gotcha:** the paper says "keep ratio 0.7". PyTorch's `p` is the probability to **drop**,
so `p = 1 − 0.7 = 0.3`.

### `orthogonality_loss(trans)`
Paper Eq. 2: ‖I − A·Aᵀ‖²_F.
- `A·Aᵀ = I` exactly when A is orthogonal (only rotates/reflects, loses no information).
- `diff ** 2` then `.sum(dim=(1, 2))` = squared Frobenius norm per shape; `.mean()` = average over batch.

> Report note: the official TF code uses `tf.nn.l2_loss` = sum over the whole batch / 2, not the mean.
> Same idea, different effective weight. Put it in the Gap Analysis table.

### Check (`python -m src.model`), verified output
```
TNet(3) : torch.Size([4, 3, 3])
logits  : torch.Size([4, 40])
feat_tr : torch.Size([4, 64, 64])
reg loss: 0.0          ← T-Net starts at the identity
params  : 3.48 M       ← official PointNet ≈ 3.5 M
perm max diff: 0.0     ← shuffling points changes nothing (max-pool is symmetric)
no-TNet : torch.Size([4, 40]) feat_trans = None
```

---

## 3. `src/transforms.py` — augmentation and stress tests

All functions take and return numpy arrays `(N, 3)` and receive `rng`, a numpy random generator
(`np.random.default_rng(seed)`). Passing it explicitly = reproducible randomness.

### Rotating points
A rotation is a 3×3 matrix R. For points stored as rows, `points @ R.T` rotates every point.

### Training augmentation (paper Sec. 5.1)
| Function | What | Why |
|---|---|---|
| `rotate_up_axis` | random angle in [0, 2π) around the up axis (turntable spin) | the same object can face any direction |
| `jitter` | Gaussian noise, `sigma=0.01`, clipped to ±0.05 | robustness to small sensor noise |
| `TrainAugment` | rotate then jitter; passed as `transform` to the training dataset | |

> Up axis: the chair file suggests **z** is up (tallest axis). Confirm with the Cell 6 plot.
> Paper text says jitter std 0.02; the official code uses 0.01 with clip 0.05. Note it as a gap item.

### Test-time stress tests (ablation, no retraining)
| Function | Tests |
|---|---|
| `permute_points` | shuffles point order → accuracy should not change at all |
| `rotate_so3` | rotation in any direction (tilted, upside down) → expected large drop |
| `subsample(k)` | keeps k random points (1024 → 128) → expected gradual drop |

`random_so3_matrix` builds a **uniform** random rotation via QR decomposition of a random Gaussian
matrix, with a sign fix and a determinant check (det = −1 would be a mirror, not a rotation).
Random Euler angles would not be uniform.

### Check (`python -m src.transforms`), verified output
Rotations keep every point's distance to the center; up-rotation keeps z unchanged; the SO(3) matrix is
orthogonal with det = 1; jitter changes ≤ 0.05; subsample gives `(128, 3)`.

---

## 4. `src/utils.py` — helpers

| Function | Purpose |
|---|---|
| `set_seed(seed)` | seeds Python, numpy and PyTorch (CPU + GPU) so runs can be repeated |
| `overall_accuracy` | correct / total (paper: "overall accuracy") |
| `mean_class_accuracy` | accuracy per class, then averaged; every class counts equally (paper: "avg. class accuracy") |
| `env_info` | Python/PyTorch/CUDA versions + GPU name and memory → report §2 |
| `load_config` | reads a `.yaml` config into a dictionary |
| `save_json` | writes a dictionary to a `.json` file |

**Why two accuracies?** ModelNet40 is imbalanced (many chairs, few bowls). A model that is great at
chairs but bad at bowls has high overall accuracy but lower mean-class accuracy.

Example from the self-test: labels `[0,0,0,0,1]`, predictions `[0,0,0,1,1]`
→ overall 4/5 = 0.8; class 0 = 3/4, class 1 = 1/1 → mean-class (0.75 + 1) / 2 = 0.875.

> Note: even with seeds, some GPU operations are not perfectly deterministic → mention in the report.

---

## 5. `configs/default.yaml` — all settings in one place

Every hyperparameter has a tag saying where it came from: `[paper]`, `[official]` (the authors' TF code)
or `[mine]`. Values marked **VERIFY** came from memory: check them in the paper / official code.
This file is the source for the Gap Analysis table in the report.

Command-line flags override it, e.g. `--epochs 2` or `--seed 1`.

## 6. `src/dataset.py` cache (added for training)

`ModelNet40(..., cache_dir=...)`: the first time, it reads all ~12k `.ply` files (minutes) and saves
them into one `modelnet40_<split>.npz` file. Later runs load that single file (about a second).
`np.savez` / `np.load` = save / load several numpy arrays in one file.

## 7. `src/train.py` — the training loop

### One training step (inside `train_one_epoch`)
```
logits, feat_trans = model(points)                  # forward pass
loss = cross_entropy(logits, labels)                # how wrong are the predictions?
     + reg_weight * orthogonality_loss(feat_trans)  # keep the 64x64 T-Net near orthogonal
optimizer.zero_grad()   # forget gradients from the previous step
loss.backward()         # compute how each weight should change (backpropagation)
optimizer.step()        # change the weights a little (Adam)
```
- **cross-entropy**: the standard classification loss; small when the correct class gets a high score.
- `logits.argmax(dim=1)`: index of the highest score = predicted class.

### `model.train()` vs `model.eval()`
| | `train()` | `eval()` |
|---|---|---|
| Dropout | on | off |
| BatchNorm | uses current batch statistics, updates running averages | uses the stored running averages |

Forgetting `model.eval()` during testing is a classic bug (results become noisy and too low).
`@torch.no_grad()` turns off gradient tracking during evaluation → faster, less memory.

### DataLoader
- `batch_size=32`, `shuffle=True` for training (new order every epoch), `shuffle=False` for testing.
- `generator=g` seeded → the shuffle order is reproducible.
- `drop_last=True`: skips a last incomplete batch; a batch of 1 shape would crash BatchNorm in training.
- `num_workers=0`: data is already in memory, so no extra loader processes are needed
  (also avoids a classic bug where worker processes repeat the same random augmentation).

### Learning-rate schedule (`lr_at`)
`lr = max(0.001 * 0.7 ** (epoch // 20), 1e-5)` → multiply by 0.7 every 20 epochs, never below 1e-5.
`//` = integer division (45 // 20 = 2).

### What gets saved
| File | Content |
|---|---|
| `results/<run>/log.csv` | per epoch: lr, train loss/acc, test overall acc, test mean-class acc, epoch time, peak GPU memory |
| `results/<run>/summary.json` | final numbers: `last_oa`, `last_macc`, `best_oa`, `best_epoch` |
| `results/<run>/env.json`, `config.json` | hardware/versions and the exact settings used |
| `checkpoints/<run>_last.pt`, `_best.pt` | trained weights (git-ignored, too big for GitHub) |

**Best vs last:** `best_oa` picks the best epoch *by looking at the test set*, which is slightly
optimistic (the test set is used for a choice). Report `last_oa` as the main number and mention both.

### Sanity checks
- `--overfit-n 64`: train and test on the same 64 **randomly chosen** shapes, no augmentation.
  Train acc must reach ~100%; if not, the model or loss is broken.
  (Bug found in run 1: it originally took the *first* 64 shapes, which are all airplanes because the
  data is stored class by class → the test was trivially 100%. Fixed by random selection.)
- `--epochs 2`: measures seconds per epoch → multiply to estimate a full run.

### Smoke test (verified on laptop CPU with a fake 2-class dataset)
All files above were produced; the second run loaded from the cache. Accuracy was 0 there on purpose:
both fake classes were copies of the same chair.

---

## 8. `src/evaluate.py` — robustness tests (the mandatory ablation)

No training here: it loads finished checkpoints and tests them on **changed** test data.

### The tests
| Test | What changes | What PointNet should do | Why |
|---|---|---|---|
| `clean` | nothing | baseline (~87%) | |
| `permute` | order of the points | **exactly** the same as clean | max-pool is a symmetric function |
| `rotate_up` | turntable spin | stay close to clean | training augmentation covered it |
| `rotate_so3` | any 3D rotation (tilted, upside down) | big drop, with or without T-Net | never seen in training; the T-Net only learns what the data shows |
| `points_512/256/128` | keep fewer points | slow, gradual drop | only the critical points matter for the max |

Random tests are repeated `--repeats 3` times → mean ± std.

### Fair comparison
`rng = np.random.default_rng(args.seed + r)` is created fresh for **every run** with the same seed,
so every model sees exactly the same rotations and the same point subsets.
Differences between models then come from the models, not from luck.

### Key pieces
- `load_model`: reads `results/<run>/config.json` to rebuild the model **with the same settings it was
  trained with** (T-Nets on/off), then `load_state_dict` loads the trained weights from `checkpoints/`.
- `predict`: runs the model in batches of 64 inside `torch.no_grad()`.
- `make_tests`: a dictionary `name -> (function, is_random)`.
  `lambda p, rng, k=k: ...` — the `k=k` matters: without it, Python looks up `k` only when the lambda
  runs, after the loop has finished, so **all three** dropout tests would silently use k = 128.
- `group_of("full_s1")` → `"full"`: runs that differ only by seed are averaged together.
- `matplotlib.use("Agg")`: draw straight to image files (no screen on Kaggle).

### Outputs (`results/ablation/`)
| File | Use in report |
|---|---|
| `ablation.csv` | every run × every test |
| `ablation_summary.csv` | full vs notnet, mean ± std over seeds → main ablation table |
| `robustness_bars.png` | clean / permute / rotate_up / rotate_so3 per group |
| `point_dropout.png` | accuracy vs number of points |
| `training_curves.png` | test accuracy per epoch for all runs + paper line (0.892) |

### Smoke test (verified on laptop CPU with the fake checkpoints)
All 5 files produced; accuracies 0 because the fake models learned nothing.
