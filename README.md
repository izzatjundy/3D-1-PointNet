# IF5152 Reproducibility Project — Track 3D-1: PointNet

> Replicating **PointNet** (Qi et al., CVPR 2017) ModelNet40 classification (1024 points) and its robustness behaviour.

## Track
- **Stream:** 3D Computer Vision
- **Track:** 3D-1 Point Clouds — PointNet
- **Target:** Table 1 (ModelNet40 classification) and Table 2 (transform ablation) <!-- TODO: verify table numbers -->

## Environment
<!-- TODO: fill after Phase 1 -->
| Item | Value |
|---|---|
| Platform | Colab / Kaggle |
| GPU | |
| Python | |
| PyTorch | |
| CUDA | |

## Dataset
<!-- TODO: which mirror of modelnet40_ply_hdf5_2048 you used + how to download -->

## Reproduction Commands
<!-- TODO: fill with the exact commands you actually ran -->
```bash
pip install -r requirements.txt
# python -m src.train --config configs/default.yaml --seed 0
# python -m src.evaluate --ckpt ... --test all
```

## Results
<!-- TODO: summary table, link to report.md -->

## Repository Layout
```
├── GUIDE.md          # step-by-step roadmap (delete or keep as notes)
├── configs/          # hyperparameter files
├── notebooks/        # Colab/Kaggle notebook (with saved outputs)
├── src/              # dataset, model, training, evaluation
├── results/          # logs, plots, tables
├── AI_AUDIT_LOG.md   # running log of AI-tool usage & bugs
└── report.md         # 4–6 page reproducibility report
```
