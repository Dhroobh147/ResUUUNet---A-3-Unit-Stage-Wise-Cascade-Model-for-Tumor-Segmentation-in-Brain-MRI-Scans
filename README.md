 ## Overview

A **15-model, 3-unit conditional 3D cascade** for multi-region brain tumor segmentation on 4-channel MRI (`T1n`, `T1c`, `T2w`, `T2f`). Inference runs in **single-pass no-TTA mode**, followed by a **hybrid post-processing pipeline (`hyb_wk1_our`)** combining soft-threshold Whole Tumor filtering with staged cascade gating for Tumor Core and Enhancing Tumor.

- **Best Round 2 Holdout (`n = 115`, no TTA):** **`77.449 / 85`** (`+0.269` over raw, `+0.028` over legacy post-processing)
- **Target Hierarchy:** `ET ⊆ TC ⊆ WT`
- **Final Labels:** `0` Background · `1` NCR/NET (`TC \ ET`) · `2` ED (`WT \ TC`) · `3` ET

---

## Model Architecture

The ensemble decomposes segmentation into three sequential stages (**5-fold cross-validated `ResUNet3D` per unit = 15 checkpoints**):

| Unit | Target | Conditioning | Role |
| :--- | :--- | :--- | :--- |
| **U1** | Whole Tumor (`WT`) | 4-channel MRI (`T1n`, `T1c`, `T2w`, `T2f`) | Whole-brain tumor & edema detection (`p_wt`) |
| **U2** | Tumor Core (`TC`) | MRI + upstream `WT` | Core separation (`NCR/NET + ET`, `p_tc`) |
| **U3** | Enhancing Tumor (`ET`) | MRI + upstream `TC` / `WT` | Enhancing rim segmentation (`p_et`) |

- **No TTA (locked):** 4× flip-TTA slightly trailed single-pass inference after post-processing (`77.432` vs. `77.449 / 85`) while adding ~4× runtime cost, so production inference runs single-pass.

---

## End-to-End Pipeline

```text
4-Channel MRI (T1n, T1c, T2w, T2f)
  │
  ▼
U1: 5-Fold ResUNet3D Ensemble (WT) ──► p_wt
  │
  ▼
U2: 5-Fold ResUNet3D Ensemble (TC) ──► p_tc
  │
  ▼
U3: 5-Fold ResUNet3D Ensemble (ET) ──► p_et
  │
  ▼
Hybrid Post-Processing (hyb_wk1_our)
  ├─ WT Mask:   p_wt >= 0.40 (26-CC), keep vol >= 1 voxel;
  │             drop large blobs (vol >= 500 vox / 0.5 cm³) with mean(p_wt) < 0.65
  │             (keep_top_if_empty = True safeguard)
  └─ TC / ET:   Brain-context-aware staged gating (gate1 → gate2 → gate3 →
                assemble_final with cleanup & rescue), clipped inside cleaned WT
  │
  ▼
Final Label Volume (0/1/2/3, 240×240×155) ──► 1-indexed C-order RLE (Id,Prediction)
```

### Key Pipeline Components

- **`test_raw.py`** — Runs the 15-model `U1 → U2 → U3` cascade, aligns predictions to native volume shapes, caches probability bundles (`raw_ensemble_eval/probs/`), and scores outputs on the official 85-point rubric (`WT /20`, `TC /20`, `ET /25`, lesion sensitivity `/10`, FP control `/10`).
- **`post_process.py`** — Builds MRI-derived brain context (`build_brain_context`), executes staged `U1→U2→U3` gating (`gate1_wt_to_u2`, `gate2_tc_to_u3`, `gate3_et_to_out`), and assembles cleaned `TC`/`ET` labels with rescue logic (`assemble_final`). Retains `+0.25` pts on `ET` (`23.01` vs. `22.76`) relative to plain 3D `TC`/`ET` hysteresis.
- **`test_ft_pp_compare.py`** — Offline paired evaluator applying the `W40 wk1 lg500 mp65` WT filter alongside `post_process.py` TC/ET labels (`hyb_wk1_our`), generating per-case CSVs, summary tables, and comparison plots.

---
