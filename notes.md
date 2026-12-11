# Paper Notes (Phase 0)

Answer the GUIDE.md Phase 0 table here, with page/section references.

## Claims
- ModelNet40 OA: 
- ModelNet40 mAcc: 
- Table 2 (transforms): 

## Architecture

## Training hyperparameters
Official code = github.com/charlesq34/pointnet (checked 2026-12-11 from `pointnet-master.zip`).
Paper column: fill in yourself from the paper / supplementary.

| Item | Paper | Official code (file:line) | Mine | Match? |
|---|---|---|---|---|
| Points | 1024 | 1024 (`train.py:21`), first 1024 of 2048 (`train.py:182`) | 1024 (files contain exactly 1024) | ✅ |
| Epochs | | 250 (`train.py:22`) | 250 | ✅ |
| Batch size | | 32 (`train.py:23`) | 32 | ✅ |
| Optimizer | | Adam (`train.py:26,121`) | Adam | ✅ |
| Learning rate | | 0.001 (`train.py:24`) | 0.001 | ✅ |
| LR decay | | ×0.7 every 200 000 **samples** ≈ 20.3 epochs, staircase (`train.py:27-28,74-79`) | ×0.7 every 20 epochs | ✅ (≈) |
| LR floor | | 1e-5 (`train.py:80`) | 1e-5 | ✅ |
| Weight decay | | 0.0 (`tf_util.py` default, not set in model) | 0.0 | ✅ |
| Reg. weight | | 0.001 (`pointnet_cls.py:75`) | 0.001 | ✅ value, ❌ scale (see D2) |
| Dropout | | keep 0.7 after **fc1 AND fc2** (`pointnet_cls.py:64,68`) | p=0.3 after fc2 only | ❌ D1 |
| BatchNorm momentum | | scheduled: TF decay 0.5 → 0.99 (`train.py:54-57,83-91`) | PyTorch default momentum 0.1 (= TF decay 0.9), fixed | ❌ D3 |
| T-Net init | | weights 0, bias = identity (`transform_nets.py:41-47,84-90`) | same | ✅ |
| Test-time voting | | `num_votes=1` → single pass (`evaluate.py:169`) | single pass | ✅ |

### Differences found (→ report §2 Gap Analysis)
- **D1 Dropout:** official code uses dropout after BOTH fc layers (512 and 256); my model only after the
  256 layer. Claude implemented it from its memory of the paper text, without checking the code
  (AI-audit item). Check what the paper actually says → if paper ≠ code, that is a paper/code mismatch too.
  Effect: less regularization in mine → may contribute to the train 97% vs test 87% gap.
- **D2 Regularizer scale:** official loss = `0.001 * tf.nn.l2_loss(AAᵀ − I)`; `l2_loss` = sum of squares / 2
  over the **whole batch** (`pointnet_cls.py:85-90`). Mine = 0.001 × **mean** over the batch.
  With batch 32: official = 0.001 × 32/2 × mean = **16× stronger** than mine.
- **D3 BatchNorm momentum schedule:** official starts with fast-updating BN statistics (decay 0.5) and
  slows down to 0.99 over training. Mine is fixed (PyTorch momentum 0.1 = TF decay 0.9).
  TF "decay" = 1 − PyTorch "momentum". Possibly related to the sudden test-accuracy dips (epochs 6, 31).
- Side note: `train.py:28` help text says "default: 0.8" but the actual default is 0.7 → even the
  official code's documentation is inconsistent.

### Data difference
- Official: `modelnet40_ply_hdf5_2048` (9840 train / 2468 test, 2048 pts, first 1024 used).
- Mine: Kaggle `bastiennes/modelnet40` .ply (9843 train / 2468 test, 1024 pts, sampling method unknown);
  Stanford download server unavailable.
- Official rotates around **y** (`provider.py:46-48`) because y is up in the h5 data;
  mine rotates around **z** because z is up in the .ply data (checked with `results/samples.png`).

## Evaluation protocol (no validation split)
- Official `train.py` evaluates on the TEST set after every epoch (`train.py:162`) and has no validation
  split; I follow the same protocol so the number is comparable to the paper (same train/test data).
- The test set is only monitored, never used for decisions: no hyperparameter tuning (all values fixed
  from paper/official code beforehand), and the main reported number is the **final epoch** (`last_oa`).
- `best_oa` (best test epoch) is reported only for reference: picking an epoch by test accuracy is
  optimistic. Show the gap `best_oa − last_oa` as a concrete example.
- A validation split would be required if I tuned anything (e.g. trying other LR/reg weights to close
  the gap): then split it off the training set and decide on it only.
- Related reading (verify before citing): Goyal et al., "Revisiting Point Cloud Shape Classification
  with a Simple and Effective Baseline", ICML 2021, on evaluation-protocol differences in ModelNet40.

## Augmentation
- Official (`provider.py:33-48,74-85`): random rotation around the up axis, angle uniform in [0, 2π);
  jitter Gaussian σ = 0.01, clipped to ±0.05. Mine: same values.
- Paper text: fill in (I think it says σ = 0.02 → check; if so, paper ≠ code).

## Concepts in my own words
1. Unordered sets: Point cloud doesnt have an ordering points. We dont know the actual order of points in 3D space with this representation.
2. Symmetric function: This function make sures that the permutation of points doesnt affect the output of the function, by apply some operation on each point independently, and then aggregate the results. For example, max pooling. 
3. Shared MLP:
4. T-Net + orthogonality reg:
5. Critical points:
