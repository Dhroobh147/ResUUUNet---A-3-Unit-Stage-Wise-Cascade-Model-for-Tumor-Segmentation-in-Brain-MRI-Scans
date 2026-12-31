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

---

### Evaluation

The pipeline was tested on **115 unseen patient scans**. The rubric was as follows:-

## Evaluation Rubric (85-Point Scale)

Predictions are evaluated per case across $N$ volumes ($240 \times 240 \times 155$ voxels, enforcing strict nesting $\text{ET} \subseteq \text{TC} \subseteq \text{WT}$) using the following additive 85-point score:

$$S_{85} = \underbrace{S_{\text{WT}} + S_{\text{TC}} + S_{\text{ET}}}_{S_{65} \;\in\; [0,\,65]} + \underbrace{S_{\text{Sens}}}_{\in\; [0,\,10]} + \underbrace{S_{\text{FP}}}_{\in\; [0,\,10]}$$

| Component | Symbol | Max Points | Primary Metric(s) |
| :--- | :---: | ---: | :--- |
| Whole Tumor (`1 ∪ 2 ∪ 3`) | $S_{\text{WT}}$ | `20` | Dice ($\text{DSC}$) + $\text{HD}_{95}$ |
| Tumor Core (`1 ∪ 3`) | $S_{\text{TC}}$ | `20` | Dice ($\text{DSC}$) + $\text{HD}_{95}$ |
| Enhancing Tumor (`3`) | $S_{\text{ET}}$ | `25` | Dice ($\text{DSC}$) + $\text{HD}_{95}$ |
| **Regional Subtotal** | **$S_{65}$** | **`65`** | $S_{\text{WT}} + S_{\text{TC}} + S_{\text{ET}}$ |
| Lesion-Wise Sensitivity | $S_{\text{Sens}}$ | `10` | Detected GT lesions / total GT lesions |
| False-Positive Control | $S_{\text{FP}}$ | `10` | Capped false-positive volume penalty |
| **Total Score** | **$S_{85}$** | **`85`** | $S_{65} + S_{\text{Sens}} + S_{\text{FP}}$ |

---

### 1. Nested Region Definitions

Given predicted label map $\hat{Y}$ and ground-truth label map $Y$ with voxel labels $\{0\text{ (BG)},\, 1\text{ (NCR/NET)},\, 2\text{ (ED)},\, 3\text{ (ET)}\}$:

$$\text{WT} = \{v : \text{label}(v) \in \{1, 2, 3\}\}, \quad \text{TC} = \{v : \text{label}(v) \in \{1, 3\}\}, \quad \text{ET} = \{v : \text{label}(v) = 3\}$$

---

### 2. Regional Segmentation ($S_{65}$, 65 Points)

For each region $r \in \{\text{WT}, \text{TC}, \text{ET}\}$ with predicted binary mask $P_i^{(r)}$ and ground-truth mask $G_i^{(r)}$ on case $i$:

**Dice Similarity Coefficient (DSC):**

$$\text{DSC}(P, G) = \frac{2\,|P \cap G|}{|P| + |G|}$$

**95th-Percentile Symmetric Hausdorff Distance ($\text{HD}_{95}$):**

$$\text{HD}_{95}(P, G) = \max\!\bigl(h_{95}(\partial P, \partial G),\; h_{95}(\partial G, \partial P)\bigr)$$

where $h_{95}(A, B)$ is the 95th percentile of $\min_{b \in B} \|a - b\|_2$ over surface points $a \in A$ (in mm, scaled by voxel spacing). Normalizing with distance cap $d_{\max}$:

$$\tilde{H}(P, G) = 1 - \frac{\min\!\bigl(\text{HD}_{95}(P, G),\, d_{\max}\bigr)}{d_{\max}}$$

**Region Score & Subtotal:**

$$S_r = \frac{1}{N} \sum_{i=1}^{N} \left( w_D^{(r)}\,\text{DSC}\!\bigl(P_i^{(r)}, G_i^{(r)}\bigr) + w_H^{(r)}\,\tilde{H}\!\bigl(P_i^{(r)}, G_i^{(r)}\bigr) \right), \qquad S_{65} = S_{\text{WT}} + S_{\text{TC}} + S_{\text{ET}}$$

with region weight budgets $w_D^{(\text{WT})} + w_H^{(\text{WT})} = 20$, $w_D^{(\text{TC})} + w_H^{(\text{TC})} = 20$, and $w_D^{(\text{ET})} + w_H^{(\text{ET})} = 25$.

*(Empty-mask edge cases: if $|P| = |G| = 0$, standard convention awards $\text{DSC} = 1, \tilde{H} = 1$; if exactly one mask is empty, $\text{DSC} = 0, \tilde{H} = 0$. Replace $w_D^{(r)}, w_H^{(r)}, d_{\max}$ with the exact constants in your scorer.)*

---

### 3. Lesion-Wise Sensitivity ($S_{\text{Sens}}$, 10 Points)

Evaluated over 3D connected ground-truth lesion components ($N_{\text{GT}}$ total across the evaluation set, with $N_{\text{TP}}$ matched under the rubric's overlap/distance matching criterion $\tau$):

$$\text{Sens} = \frac{N_{\text{TP}}}{N_{\text{GT}}}, \qquad S_{\text{Sens}} = 10 \times \text{Sens} = \frac{\text{Sens\%}}{10}$$

---

### 4. False-Positive Control ($S_{\text{FP}}$, 10 Points)

Penalizes false-positive volume $\text{FP}_{v,i}$ (in $\text{cm}^3$; at $1\,\text{mm}^3$ isotropic spacing, $1\,\text{cm}^3 = 1000$ voxels) relative to a per-case volume cap $V_{\max}$:

$$S_{\text{FP}} = \frac{10}{N} \sum_{i=1}^{N} \max\!\left(0,\; 1 - \frac{\min(\text{FP}_{v,i},\, V_{\max})}{V_{\max}}\right)$$

*Empirical check:* Evaluation logs track total FP volume $\text{FP}_{\text{tot}} = \sum_{i=1}^N \text{FP}_{v,i}$ alongside component-level diagnostics:
- **`FP_c`** — total false-positive connected component count (diagnostic only; not directly penalized in $S_{\text{FP}}$).
- **`zFP`** — number of cases with zero false-positive components (diagnostic only).

---

### 5. Worked Check — Locked Pipeline (`no_tta / hyb_wk1_our`, $N = 115$)

- **Regional ($S_{65}$):** $S_{\text{WT}} = 18.66 / 20$, $S_{\text{TC}} = 18.73 / 20$, $S_{\text{ET}} = 23.01 / 25$ $\;\rightarrow\; S_{65} = \mathbf{60.396 / 65}$ *(unrounded sum)*
- **Sensitivity ($S_{\text{Sens}}$):** $\text{Sens\%} = 72.28\% \;\rightarrow\; 72.28 / 10 = \mathbf{7.228 / 10}$ *(displayed `7.23`)*
- **FP Control ($S_{\text{FP}}$):** $\text{FP}_{\text{tot}} = 24.54\,\text{cm}^3$ ($\approx 0.213\,\text{cm}^3/\text{case}$) $\;\rightarrow\; S_{\text{FP}} = \mathbf{9.825 / 10}$ *(displayed `9.83`; diagnostics: `FP_c = 93`, `zFP = 69`)*
- **Total:** $60.396 + 7.228 + 9.825 = \mathbf{77.449 / 85}$
