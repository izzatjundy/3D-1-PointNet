# Reproducibility Report — PointNet (Track 3D-1)

**Name / NIM:** TODO  
**Repository:** TODO  
**Notebook:** TODO

> Length target: 4–6 pages. Every number here must trace back to a file in `results/`.

## 1. Paper Claim Summary
<!-- Which table/figure you target (Table 1 OA/mAcc on ModelNet40; Table 2 transform ablation).
     Paper's setup: dataset, #points, input features (XYZ only?), hyperparameters, hardware if stated. -->

## 2. Environment & Implementation Gap Analysis
<!-- Your GPU, PyTorch/CUDA versions (from results/env.json).
     List every place the paper is silent or the paper and official code disagree
     (LR schedule, BN momentum, dropout keep/drop, reg loss scaling, aug params, best vs last epoch)
     and what you chose. A table works well: Item | Paper | Official code | Mine | Impact? -->

## 3. Replication Results
<!-- Table: Metric | Paper | Mine (mean ± std, n seeds)
     Training curves plot. Runtime per epoch, peak VRAM.
     Then: explain the gap. Hypothesis -> evidence. If within seed variance, say so. -->

## 4. Diagnostic & Ablation Study
<!-- 4.1 Permutation invariance (table)
     4.2 Rotation: up-axis vs SO(3), with vs without T-Net (table) — why does T-Net not
         rescue SO(3)? relate to training augmentation
     4.3 Point dropout: accuracy vs #points plot, both models
     4.4 (bonus) critical points visualisation
     Compare your T-Net ablation with paper Table 2. -->

## 5. AI Coding Tool Audit
<!-- Tools used; 2–3 tasks they sped up.
     At least one concrete bug the AI introduced: symptom -> how you detected it -> fix.
     Source: AI_AUDIT_LOG.md -->

## 6. Conclusion
<!-- 3–5 sentences: replicated or not, main cause of any gap, what matters most in PointNet. -->

## References
- C. R. Qi, H. Su, K. Mo, L. J. Guibas. PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation. CVPR 2017.
