# Notebooks

Create `pointnet_colab.ipynb` here. Suggested cells:
1. `!nvidia-smi`, versions → save env info
2. `!git clone <your repo>` + `pip install -r requirements.txt`
3. Download dataset into `data/`
4. `!python -m src.dataset` (Phase 1 checkpoint)
5. `!python -m src.model` (Phase 2 checkpoint)
6. Training runs (full ×3 seeds, no-TNet)
7. `!python -m src.evaluate ...`
8. Display plots from `results/`

Commit it **with outputs saved** (spec requirement).
