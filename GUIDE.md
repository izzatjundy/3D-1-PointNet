# GUIDE — How to Build This Project Yourself

This file is your roadmap. It tells you **what** to build, **why**, and **how to check it's right**.
It does not give you the code — every `TODO` in `src/` is yours to write.

Deadline: **Sat, 5 Dec 2026, 23:59 WIB**. Suggested pace: one phase per day.

---

## Phase 0 — Read the paper (≈2 hours, do this FIRST)

Paper: *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*, Qi et al., CVPR 2017 (arXiv:1612.00593).
Official code (TensorFlow): `github.com/charlesq34/pointnet`.

Read these parts and write down the answers in `notes.md` (you'll reuse them in the report):

| Question | Where to look |
|---|---|
| What accuracy on ModelNet40? (overall + avg-class) | Table 1 |
| What does each transform (input 3×3, feature 64×64, regularizer) contribute? | Table 5 (ablation of transforms) |
| How does accuracy degrade with missing points / noise? | Figure 6 / robustness section |
| Architecture: layer widths, where max-pool happens, dropout rate | Figure 2 + Supplementary |
| Training: optimizer, LR, LR schedule, batch size, BN momentum, epochs | Supplementary (and `train.py` in official repo) |
| Augmentation: rotation axis, jitter σ, clipping | Section 5.1 + `provider.py` in official repo |
| Regularization loss formula and its weight | Eq. (2) + official `train.py` |

**Key concepts you must be able to explain in your own words:**
1. Why is a point cloud *unordered*, and why does a normal CNN/MLP over a flattened list break on that?
2. Why does a **symmetric function** (max-pool over points) make the network permutation invariant?
3. What is a **shared MLP** and why can it be implemented as `Conv1d(kernel_size=1)`?
4. What does the **T-Net** predict, and why regularize the 64×64 matrix towards orthogonal (‖I − AAᵀ‖²_F)?
5. What are the **critical points** (the points that win the max-pool)?

> ⚠️ Correction to keep in mind: PointNet's 89.2% is reported with **XYZ only, 1024 points** — normals are used in PointNet++, not here. Verify this yourself in Table 1 and state it in the report.

> ⚠️ Compare against **ModelNet40**, since that's what Table 1 reports. ModelNet10 is not in the PointNet paper, so it can only be an extra.

---

## Phase 1 — Environment + data (`src/dataset.py`)

1. Open Colab/Kaggle, select a T4 GPU. Record: GPU name, `torch.__version__`, `torch.version.cuda`, VRAM (`nvidia-smi`). → goes into report §2.
2. Get the dataset **`modelnet40_ply_hdf5_2048`** (2048 pts/shape, already normalized, 9840 train / 2468 test, 40 classes).
   The original Stanford URL is often down; find a mirror (Kaggle datasets, Hugging Face). Write down which one you used — reproducibility!
3. Implement `ModelNet40H5` in `src/dataset.py`.

**Checkpoint ✅**
- `len(train) == 9840`, `len(test) == 2468`
- one sample: points shape `(1024, 3)`, label is an int in `[0, 39]`
- Plot 3 shapes with matplotlib 3D scatter and check they look like the class name (save to `results/samples.png`).

---

## Phase 2 — Model (`src/model.py`)

Build bottom-up and **test each module on random tensors before moving on**:

| Module | Input | Output |
|---|---|---|
| `TNet(k=3)` | `(B, 3, N)` | `(B, 3, 3)` |
| `TNet(k=64)` | `(B, 64, N)` | `(B, 64, 64)` |
| `PointNetCls` | `(B, 3, N)` | logits `(B, 40)`, plus the feature-transform matrix (or `None`) |

Hints (concepts, not code):
- T-Net = shared MLP (64,128,1024) → max-pool → FC (512,256) → FC to k×k. **Add the identity matrix** to the output so it starts close to "do nothing". Think about why that helps early training.
- Watch the axis convention: PyTorch `Conv1d` wants channels in dim 1 → `(B, C, N)`. Your dataset returns `(N, 3)`. Decide **once** where the transpose happens and write it in a comment. (This is the #1 bug AI tools introduce — good audit material.)
- Make `use_input_tnet` and `use_feature_tnet` constructor flags. You need them for the ablation.

**Checkpoint ✅** — permutation test on an *untrained* model in `eval()` mode:
shuffle the N points → logits should be identical (up to ~1e-5). If not, something is mixing points (e.g., wrong BatchNorm type, or max over the wrong dim).

---

## Phase 3 — Training (`src/train.py`)

- Loss = cross-entropy + `reg_weight * orthogonality_loss(feature_transform)`
- Use the hyperparameters you wrote down in Phase 0. Put them in `configs/default.yaml` with a comment citing where each came from (paper vs. official code vs. your own choice). **Mismatches between paper and code are root-cause material.**
- Fix seeds (`utils.set_seed`). Log per-epoch: train loss, train acc, test overall acc, test mean-class acc, epoch time, `torch.cuda.max_memory_allocated()`.
- Save the log as CSV in `results/` and a checkpoint (git-ignored).

**Checkpoint ✅**
- Overfit test: train on 64 samples only → train acc should reach ~100%. If not, the model/loss is broken.
- Full run: test acc should climb past ~80% in the first ~10–20 epochs. Final target ≈ 89%.

Runs to do:
| Run | input T-Net | feature T-Net | seeds |
|---|---|---|---|
| full | ✅ | ✅ (+reg) | 3 seeds |
| no-TNet | ❌ | ❌ | 1–3 seeds |
| (optional) input only | ✅ | ❌ | 1 seed |

---

## Phase 4 — Mandatory ablation (`src/evaluate.py`, `src/transforms.py`)

All of these are **test-time** transforms on trained checkpoints — no retraining.

1. **Permutation invariance** — shuffle point order K times; report acc mean ± std (should be ~0 change).
2. **Rotation** — (a) random rotation about the up (Y) axis, (b) random full SO(3) rotation. Compare with vs. without T-Net. Think about: what did training augmentation cover, and what didn't it?
3. **Point dropout** — keep 1024, 512, 256, 128 points (random subset). Plot acc vs. #points for both models.
4. (Bonus, great visual) **Critical points** — which points win the max-pool? Plot them over the full cloud.

Make sure `uniform SO(3)` is actually uniform (look up: random rotation via QR of a Gaussian matrix, or via unit quaternions). Random Euler angles are **not** uniform — another classic AI bug.

---

## Phase 5 — Report (`report.md`) + repo cleanup

Fill `report.md` section by section. Rules:
- Every number in the report must come from a file in `results/`.
- Paper vs. yours table, with ± std over seeds.
- For each gap, give a *hypothesis + evidence* (e.g., "LR schedule differs: paper says X, code says Y, I used Z").
- AI audit: note AI-introduced bugs **while you work** (report Chapter V); it is much harder to remember afterwards.

Finally: `README.md` reproduction commands must work from a fresh Colab. Test that once.
