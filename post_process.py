import csv
import glob
import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    convolve,
    distance_transform_edt,
    gaussian_filter,
    generate_binary_structure,
    label as cc_label,
)
from scipy.spatial import cKDTree

try:
    import nibabel as nib
    HAS_NIB = True
except Exception:
    HAS_NIB = False

CFG = {
    "mode": "offline",
    "u3_in": "joint",
    "probs_dir": "raw_ensemble_eval/probs",
    "fold_probs_dir": "raw_ensemble_eval/fold_probs",
    "summary_json": "raw_ensemble_eval/summary.json",
    "raw_csv_candidates": [
        "raw_ensemble_eval/per_case_metrics.csv",
        "per_case_metrics.csv",
    ],
    "raw_leaderboard_candidates": [
        "raw_ensemble_eval/leaderboard.txt",
        "leaderboard.txt",
    ],
    "img_roots": [
        "resuuu_cache/test_fast",
        "resuuu_cache/test",
        "test_fast",
        "resuuu_cache/fast",
        "resuuu_cache",
    ],
    "gt_roots": [
        "resuuu_cache/test_fast",
        "resuuu_cache/test",
        "test_fast",
        "resuuu_cache/fast",
        "test_labels",
    ],
    "out_dir": "postprocessed_eval",
    "save_masks": True,
    "save_nii": False,
    "save_soft_maps": False,
    "save_stage": "5_final_full",
    "save_audits": True,
    "make_plots": True,
    "dpi": 150,
    "mod_idx": {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3},
    "thr_wt": None,
    "thr_tc": None,
    "thr_et": None,

    # Gate 1: U1 -> U2
    "g1_hc_thr": 0.70,
    "g1_vhc_thr": 0.85,
    "g1_agree_thr": 0.80,
    "g1_trust_min_hc_vox": 50,
    "g1_trust_small_vol": 20,
    "g1_trust_small_p90": 0.75,
    "g1_trust_flair_p90": 1.35,
    "g1_trust_enh_p90": 1.50,
    "g1_trust_t2_p90": 1.50,
    "g1_trust_agree_mean": 0.60,
    "g1_trust_high_ag_vox": 40,
    "g1_trust_nofold_hc_vox": 120,
    "g1_trust_nofold_p90": 0.82,
    "g1_doubt_damp": 0.45,
    "g1_soft_margin_mm": 3.0,
    "g1_margin_tau_mm": 1.6,
    "g1_weight_smooth_sigma": 0.8,
    "g1_flair_abn_z": 1.5,

    # Dura / skull-strip rim / choroid plexus proxies
    "rim_thin_frac": 0.50,
    "rim_wide_frac": 0.75,
    "rim_surf_med_mm": 4.5,
    "rim_max_rad_mm": 3.2,
    "rim_flair_p90_max": 1.80,
    "rim_flair_med_max": 0.85,
    "rim_protect_hc_vox": 400,
    "rim_protect_flair_p90": 2.30,
    "rim_protect_agree": 0.85,

    "csf_z_t2w": 1.30,
    "csf_z_t2f": 0.00,
    "csf_z_t1n": -0.80,
    "csf_min_vox": 150,
    "cp_max_vox": 1200,
    "cp_min_surf_mm": 9.0,
    "cp_csf_adj_frac": 0.30,
    "cp_enh_p90": 0.80,
    "cp_zt1c_med": 0.40,
    "cp_flair_med_max": 0.75,
    "cp_flair_ring_max": 0.75,
    "cp_flair_abn_frac_max": 0.25,
    "cp_protect_flair_p90": 1.80,
    "cp_protect_hc_vox": 300,
    "cp_protect_agree": 0.85,

    "g1_speck_vox": 15,
    "g1_speck_p90": 0.65,
    "g1_speck_z_p90": 1.30,
    "g1_speck_agree": 0.60,
    "g1_nof_p90_max": 0.78,
    "g1_nof_hc_max": 80,
    "g1_nof_flair_p90": 1.00,
    "g1_nof_enh_p90": 1.10,
    "g1_nof_t2_p90": 1.20,
    "g1_nof_agree_max": 0.75,
    "g1_nof_nofold_max_vox": 400,

    # Safety Valve B: under-segmentation (e.g. R2-0540)
    "uv_flair_z": 2.20,
    "uv_nearby_flair_z": 2.80,
    "uv_nearby_min_vox": 300,
    "uv_nearby_dist_mm": 35.0,
    "uv_nearby_pw_min": 0.08,
    "uv_attach_dist_mm": 12.0,
    "uv_min_ext_vox": 4000,
    "uv_min_ext_ratio": 0.25,
    "uv_min_soft_ext_vox": 5000,
    "uv_soft_ext_pw_min": 0.10,
    "uv_max_expand_ratio": 3.0,
    "uv_max_expand_vox": 160000,
    "uv_widen_dilate_mm": 2,
    "uv_widen_prob_floor": 0.35,
    "uv_widen_prob_cap": 0.72,
    "uv_tc_expand_thr": 0.65,
    "uv_tc_expand_agree": 0.60,
    "uv_tc_expand_flair_z": 1.40,
    "uv_tc_expand_enh_z": 1.50,
    "uv_tc_expand_t1c_z": 0.00,
    "uv_report_flair_z": 2.30,
    "uv_report_pw_min": 0.25,

    # Gate 2: U2 -> U3
    "g2_promo_min_vox": 15,
    "g2_promo_hc_thr": 0.65,
    "g2_promo_min_hc_vox": 8,
    "g2_promo_p90": 0.68,
    "g2_promo_agree": 0.60,
    "g2_wt_rim_dilate_vox": 1,
    "g2_weight_smooth_sigma": 0.6,
    "max_tc_hole_vox": 3000,
    "g2_hole_rim_pt_max": 0.70,
    "g2_hole_csf_frac_max": 0.75,
    "g2_hole_large_vox": 300,
    "g2_hole_large_pt_mean": 0.15,
    "g2_hole_large_t1n_max": 0.50,
    "g2_hole_soft_prob": 0.65,

    # Gate 3: U3 -> output
    "g3_min_ze_p75": 0.45,
    "g3_min_zt1c_p75": -0.20,
    "g3_enh_protect_pe_p90": 0.85,
    "g3_enh_protect_ze_p90": 1.20,
    "g3_enh_protect_zt1c_p75": 0.20,
    "g3_enh_protect_agree": 0.80,

    "g3_vessel_enable": True,
    "g3_vessel_min_vox": 8,
    "g3_vessel_max_vox": 1200,
    "g3_vessel_max_rad_mm": 2.2,
    "g3_vessel_elong": 2.8,
    "g3_vessel_elong_strong": 3.8,
    "g3_vessel_flat_max": 2.3,
    "g3_vessel_sigmas": (1.0, 1.8),
    "g3_vessel_alpha": 0.5,
    "g3_vessel_beta": 0.5,
    "g3_vessel_gamma": 2.5,
    "g3_vessel_frangi_thr": 0.35,
    "g3_vessel_frangi_med": 0.30,
    "g3_vessel_keep_pe_p90": 0.88,
    "g3_vessel_keep_agree": 0.85,
    "g3_vessel_keep_flair_med": 1.50,

    "g3_empty_et_ratio": 0.025,
    "g3_empty_et_max_vox": 500,
    "g3_spare_ze_med": 2.00,
    "g3_spare_zt1c_med": 1.20,
    "g3_spare_enh_gap": 1.20,
    "g3_spare_pe_p90": 0.82,
    "g3_spare_agree": 0.80,
    "g3_spare_nofold_ze_med": 2.60,
    "g3_spare_nofold_pe_p90": 0.88,

    "min_et_speck_vox": 10,
    "et_speck_keep_pmax": 0.80,
    "et_speck_keep_ze": 1.80,
    "et_speck_keep_agree": 0.75,

    # Final assembly
    "fa_keep_zf_p90": 1.80,
    "fa_keep_zf_med": 0.90,
    "fa_keep_pw_p90": 0.72,
    "fa_keep_agree": 0.70,
    "fa_near_dist_mm": 18.0,
    "fa_near_zf_med": 0.80,
    "fa_near_zf_p90": 1.50,
    "fa_near_pw_p90": 0.65,
    "fa_far_keep_hc_vox": 200,
    "fa_far_keep_zf_p90": 2.10,
    "fa_far_keep_pw_p90": 0.82,
    "fa_far_keep_agree": 0.75,

    "enable_wt_rescue": True,
    "rescue_low_p": 0.35,
    "rescue_peak_p": 0.48,
    "rescue_min_vox": 12,
    "rescue_max_vox": 1000,
    "rescue_max_comps": 5,
    "rescue_max_total_vox": 2500,
    "rescue_max_dist_mm": 35.0,
    "rescue_z_flair": 2.20,
    "rescue_z_enh": 2.20,
    "rescue_empty_peak_p": 0.55,
    "rescue_empty_z": 2.60,

    "close_prob_guard": 0.35,
    "max_wt_hole_vox": 5000,
    "hole_parent_pw_max": 0.75,
    "hole_prob_check_min_vox": 200,
    "hole_large_pw_mean": 0.15,
    "min_ncr_speck_vox": 25,
    "sp_keep_pet": 0.80,
}

STRUCT_6 = generate_binary_structure(3, 1)
STRUCT_26 = np.ones((3, 3, 3), dtype=np.uint8)
NEIGH_26 = np.ones((3, 3, 3), dtype=np.uint8)
NEIGH_26[1, 1, 1] = 0

STAGES = [
    ("0_raw", dict(g1=False, g2=False, g3=False, fa=False, clean=False, rescue=False)),
    ("1_g1_lenient", dict(g1=True, g2=False, g3=False, fa=False, clean=False, rescue=False)),
    ("2_g1_g2_promo_holes", dict(g1=True, g2=True, g3=False, fa=False, clean=False, rescue=False)),
    ("3_g1_g2_g3_et", dict(g1=True, g2=True, g3=True, fa=False, clean=False, rescue=False)),
    ("4_final_strict_wt", dict(g1=True, g2=True, g3=True, fa=True, clean=False, rescue=False)),
    ("5_final_full", dict(g1=True, g2=True, g3=True, fa=True, clean=True, rescue=True)),
]

CSV_COLS = [
    "case_id", "pts_65", "pts_20", "pts_85",
    "wt_dice", "wt_hd95", "wt_rubric", "wt_combo", "wt_tag", "wt_gt", "wt_pred",
    "tc_dice", "tc_cond_dice", "tc_hd95", "tc_rubric", "tc_combo", "tc_tag", "tc_gt", "tc_pred",
    "et_dice", "et_cond_dice", "et_hd95", "et_rubric", "et_combo", "et_tag", "et_gt", "et_pred",
    "ncr_dice", "ncr_hd95", "ncr_rubric", "ncr_tag", "ncr_gt", "ncr_pred",
    "gt_lesions", "det_lesions", "wt_empty_gt", "lesion_sens", "sens_pts_10",
    "pred_wt_comps", "fp_wt_comps", "fp_vox", "fp_vol_cm3", "fp_pts_10",
    "nest_et_out_tc", "nest_tc_out_wt", "raw_et_out_tc", "raw_tc_out_wt",
]

COMP_AUDIT_COLS = [
    "case_id", "comp_id", "rank", "vol", "hc_vox", "vhc_vox", "hc_frac",
    "pw_mean", "pw_p90", "pw_max", "pt_max", "pe_max",
    "has_folds", "ag_mean", "ag_p90", "std_mean",
    "zf_med", "zf_p90", "zf_ring_med", "zf_abn_frac", "zt_p90", "ze_p90", "zt1c_med",
    "rim_thin", "rim_wide", "surf_med_mm", "max_rad_mm", "csf_adj_frac",
    "is_dura_rim", "is_choroid", "bilateral_cp",
    "g1_status", "g1_reason", "promoted_by_u2", "promo_tc_vox", "promo_tc_p90",
    "final_action", "final_reason", "dist_trusted_mm", "is_fp_gt",
]

ET_AUDIT_COLS = [
    "case_id", "comp_id", "et_gt_case", "vol", "tc_v", "et_tc_ratio",
    "pe_p90", "ze_med", "ze_p75", "ze_p90", "zt1c_med", "zt1c_p75", "enh_gap",
    "has_folds", "ag_mean", "max_rad_mm", "elong", "tube_geom", "frangi_med", "frangi_p75",
    "rim_wide", "csf_adj", "action", "reason",
]

VALVE_AUDIT_COLS = [
    "case_id", "raw_wt_vox", "n_trusted", "n_doubtful", "n_suppressed",
    "n_promoted", "fallback_no_trusted", "underseg_flag", "attached_ext_vox",
    "soft_ext_vox", "nearby_ext_vox", "widen_vox", "tc_expand_vox",
    "wt_expand_vox", "rescued_c", "rescued_v", "has_wt_folds", "has_tc_folds", "has_et_folds",
]

BG_FIG = "#111318"
BG_AX = "#161922"
GRID_C = "#262c3a"
TXT_C = "#e5e7eb"
MUTED_C = "#94a3b8"
PURP = "#a78bfa"
CYAN = "#22d3ee"
GREEN = "#34d399"
AMBER = "#f59e0b"
CORAL = "#f87171"
SKY = "#38bdf8"
PINK = "#f472b6"


def erode_n(mask, st, iters=1, border_value=0):
    out = np.asarray(mask, dtype=bool)
    for _ in range(int(iters)):
        out = binary_erosion(out, structure=st, iterations=1, border_value=border_value)
    return out


def dilate_n(mask, st, iters=1):
    out = np.asarray(mask, dtype=bool)
    for _ in range(int(iters)):
        out = binary_dilation(out, structure=st, iterations=1)
    return out


def strip_case_id(path):
    name = os.path.basename(path)
    for suf in (".nii.gz", ".nii", ".npz", ".npy"):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    for suf in ("_img", "_image", "_seg", "_mask", "_label", "_labels", "_gt", "_x", "_y"):
        if name.endswith(suf):
            name = name[: -len(suf)]
            break
    return name


def load_vol(path, is_seg=False):
    if path.endswith(".npy"):
        arr = np.load(path)
    elif path.endswith(".npz"):
        with np.load(path, allow_pickle=True) as z:
            keys = list(z.keys())
            pick = None
            prefer = ("seg", "mask", "label", "labels", "gt", "y") if is_seg else ("img", "image", "x", "data")
            for p in prefer:
                for k in keys:
                    if k.lower() == p:
                        pick = k
                        break
                if pick is not None:
                    break
            if pick is None:
                want = 3 if is_seg else 4
                for k in keys:
                    if z[k].ndim == want:
                        pick = k
                        break
            if pick is None:
                pick = keys[0]
            arr = z[pick]
    elif HAS_NIB and (path.endswith(".nii") or path.endswith(".nii.gz")):
        arr = np.asarray(nib.load(path).dataobj)
    else:
        raise ValueError("Unsupported file: " + path)
    if is_seg:
        return np.asarray(arr, dtype=np.uint8)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[-1] == 4 and arr.shape[0] != 4:
        arr = np.moveaxis(arr, -1, 0)
    return arr


def index_paths(roots, is_seg=False):
    found = {}
    exts = ("*.npy", "*.npz", "*.nii.gz", "*.nii")
    for root in roots:
        if not os.path.isdir(root):
            continue
        root_low = os.path.basename(os.path.normpath(root)).lower()
        root_is_gt = ("label" in root_low) or ("mask" in root_low) or (root_low in ("gt", "seg", "segs"))
        for ext in exts:
            for p in sorted(glob.glob(os.path.join(root, "**", ext), recursive=True)):
                rel = os.path.relpath(p, root).replace("\\", "/").lower()
                if "probs" in rel.split("/"):
                    continue
                base = os.path.basename(p).lower()
                is_mask_name = any(tok in base for tok in ("_seg", "_mask", "_label", "_gt", "_y."))
                dirs = rel.split("/")[:-1]
                in_gt_dir = root_is_gt or any(d in ("seg", "segs", "label", "labels", "mask", "masks", "gt") for d in dirs)
                is_mask = is_mask_name or in_gt_dir
                if is_seg and not is_mask:
                    continue
                if (not is_seg) and is_mask:
                    continue
                cid = strip_case_id(p)
                if cid not in found:
                    found[cid] = p
    return found


def load_npz_seg(path):
    if not path.endswith(".npz"):
        return None
    with np.load(path) as z:
        for name in ("seg", "mask", "label", "labels", "gt", "y"):
            for k in z.files:
                if k.lower() == name:
                    return np.asarray(z[k], dtype=np.uint8)
    return None


def load_npz_meta(path):
    meta = {}
    if not path.endswith(".npz"):
        return meta
    with np.load(path, allow_pickle=True) as z:
        for k in z.files:
            arr = z[k]
            if arr.ndim == 0:
                meta[k] = arr.item()
            elif arr.size <= 16:
                meta[k] = arr.tolist()
    return meta


def parse_bbox(raw_box, pred_shape, full_shape):
    if raw_box is None:
        return None
    if isinstance(raw_box, bytes):
        raw_box = raw_box.decode("utf-8", errors="ignore")
    if isinstance(raw_box, str):
        txt = raw_box
        for ch in "()[]{},:":
            txt = txt.replace(ch, " ")
        nums = []
        for tok in txt.split():
            try:
                nums.append(int(tok))
            except ValueError:
                return None
        raw_box = nums
    arr = np.asarray(raw_box)
    if arr.size != 6:
        return None
    try:
        arr = arr.astype(int)
    except Exception:
        return None
    ps = tuple(int(x) for x in pred_shape)
    if arr.shape == (3, 2):
        cands = [(arr[:, 0], arr[:, 1]), (arr[:, 0], arr[:, 1] + 1)]
    elif arr.shape == (2, 3):
        cands = [(arr[0], arr[1]), (arr[0], arr[1] + 1)]
    else:
        flat = arr.ravel()
        lo1, hi1 = flat[[0, 2, 4]], flat[[1, 3, 5]]
        lo2, hi2 = flat[:3], flat[3:]
        cands = [(lo1, hi1), (lo1, hi1 + 1), (lo2, hi2), (lo2, hi2 + 1)]
    for lo, hi in cands:
        if np.any(lo < 0) or np.any(hi > np.asarray(full_shape)):
            continue
        if tuple(int(x) for x in (hi - lo)) == ps:
            return (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))
    return None


def find_bbox_in_dict(d, pred_shape, full_shape):
    if not isinstance(d, dict):
        return None
    for k in ("bbox", "crop_bbox", "crop_box", "brain_bbox", "slices", "box", "coords", "roi_bbox"):
        if k in d:
            sl = parse_bbox(d[k], pred_shape, full_shape)
            if sl is not None:
                return sl
    for axes in (("z", "y", "x"), ("d", "h", "w"), ("i", "j", "k")):
        k0 = [a + "0" for a in axes]
        k1 = [a + "1" for a in axes]
        if all(k in d for k in k0 + k1):
            try:
                sl = parse_bbox([int(d[a]) for a in k0] + [int(d[a]) for a in k1], pred_shape, full_shape)
                if sl is not None:
                    return sl
            except Exception:
                pass
    for k in ("bbox_min", "crop_min", "offset", "origin", "crop_offset"):
        if k in d:
            try:
                lo = np.asarray(d[k], dtype=int).ravel()
                if lo.shape == (3,):
                    sl = parse_bbox(np.concatenate([lo, lo + np.asarray(pred_shape, dtype=int)]), pred_shape, full_shape)
                    if sl is not None:
                        return sl
            except Exception:
                pass
    for v in d.values():
        if isinstance(v, dict):
            sl = find_bbox_in_dict(v, pred_shape, full_shape)
            if sl is not None:
                return sl
    return None


def load_manifest_meta(roots):
    out = {}
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for fname in ("manifest.json", "meta.json", "index.json", "manifest.csv", "cases.csv"):
            for p in glob.glob(os.path.join(root, "**", fname), recursive=True):
                if p in seen:
                    continue
                seen.add(p)
                try:
                    if p.endswith(".json"):
                        with open(p, "r") as f:
                            data = json.load(f)
                        if isinstance(data, list):
                            for row in data:
                                if isinstance(row, dict):
                                    cid = row.get("case_id") or row.get("id") or row.get("case")
                                    if cid and str(cid) not in out:
                                        out[str(cid)] = row
                        elif isinstance(data, dict):
                            for k, v in data.items():
                                if isinstance(v, dict) and str(k) not in out:
                                    out[str(k)] = v
                    else:
                        with open(p, "r", newline="") as f:
                            for row in csv.DictReader(f):
                                cid = row.get("case_id") or row.get("id") or row.get("case")
                                if cid and str(cid) not in out:
                                    out[str(cid)] = row
                except Exception:
                    pass
    return out


def align_pred_to_shape(pred, target_shape, cid, prob_path, img_path, meta_map):
    if pred.shape == target_shape:
        return pred, None
    sources = [load_npz_meta(prob_path), load_npz_meta(img_path)]
    if cid in meta_map:
        sources.append(meta_map[cid])
    for m in sources:
        sl = find_bbox_in_dict(m, pred.shape, target_shape)
        if sl is not None:
            full = np.zeros(target_shape, dtype=np.uint8)
            full[sl] = pred
            return full, sl
    return None, None


def resolve_thresholds(cfg):
    tw, tt, te = cfg["thr_wt"], cfg["thr_tc"], cfg["thr_et"]
    if (tw is None or tt is None or te is None) and os.path.isfile(cfg["summary_json"]):
        with open(cfg["summary_json"], "r") as f:
            s = json.load(f)
        if tw is None:
            tw = float(s.get("thr_wt", 0.50))
        if tt is None:
            tt = float(s.get("thr_tc", 0.50))
        if te is None:
            te = float(s.get("thr_et", 0.50))
    return (0.50 if tw is None else float(tw), 0.50 if tt is None else float(tt), 0.50 if te is None else float(te))


def crop_bbox(mask, pad=1):
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return None
    lo = np.maximum(idx.min(axis=0) - pad, 0)
    hi = np.minimum(idx.max(axis=0) + pad + 1, np.array(mask.shape))
    return (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))


def fold_stats_from_stack(folds, thr):
    arr = np.asarray(folds, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] < 2:
        return None, None
    agree = np.mean(arr >= thr, axis=0).astype(np.float32)
    std = np.std(arr, axis=0).astype(np.float32)
    return agree, std


def load_prob_bundle(prob_path, cid, cfg, thr_wt, thr_tc, thr_et):
    finfo = {
        "wt_agree": None, "wt_std": None,
        "tc_agree": None, "tc_std": None,
        "et_agree": None, "et_std": None,
    }
    with np.load(prob_path) as z:
        keys = set(z.files)
        pw = np.asarray(z["p_wt"], dtype=np.float32)
        pt = np.asarray(z["p_tc"], dtype=np.float32)
        pe = np.asarray(z["p_et"], dtype=np.float32)
        for reg, thr in (("wt", thr_wt), ("tc", thr_tc), ("et", thr_et)):
            for fk in (f"p_{reg}_folds", f"{reg}_folds"):
                if fk in keys:
                    ag, sd = fold_stats_from_stack(z[fk], thr)
                    if ag is not None:
                        finfo[f"{reg}_agree"] = ag
                        finfo[f"{reg}_std"] = sd
                    break
            if finfo[f"{reg}_agree"] is None:
                for ak in (f"{reg}_agree", f"{reg}_vote"):
                    if ak in keys:
                        finfo[f"{reg}_agree"] = np.asarray(z[ak], dtype=np.float32)
                        break
            if finfo[f"{reg}_std"] is None and f"{reg}_std" in keys:
                finfo[f"{reg}_std"] = np.asarray(z[f"{reg}_std"], dtype=np.float32)

    fdir = cfg.get("fold_probs_dir")
    if fdir and os.path.isdir(fdir):
        cands = sorted(glob.glob(os.path.join(fdir, f"{cid}*fold*.npz")))
        if len(cands) == 0:
            cands = sorted(glob.glob(os.path.join(fdir, "fold_*", f"{cid}.npz")))
        if len(cands) >= 2:
            for reg, thr in (("wt", thr_wt), ("tc", thr_tc), ("et", thr_et)):
                if finfo[f"{reg}_agree"] is not None:
                    continue
                stack = []
                for p in cands:
                    with np.load(p) as z:
                        if f"p_{reg}" in z.files:
                            stack.append(np.asarray(z[f"p_{reg}"], dtype=np.float32))
                if len(stack) >= 2:
                    ag, sd = fold_stats_from_stack(np.stack(stack, axis=0), thr)
                    finfo[f"{reg}_agree"] = ag
                    finfo[f"{reg}_std"] = sd
    return pw, pt, pe, finfo


def get_brain_mask(img):
    if np.mean(np.abs(img) < 1e-5) > 0.2:
        return np.any(np.abs(img) > 1e-5, axis=0)
    corner = np.median(img[:, :2, :2, :2], axis=(1, 2, 3), keepdims=True)
    return np.any(np.abs(img - corner) > 1e-4, axis=0)


def compute_robust_zmaps(img, brain, ref_exclude=None, mod_idx=None):
    if mod_idx is None:
        mod_idx = {"t1n": 0, "t1c": 1, "t2w": 2, "t2f": 3}
    i_t1n = int(mod_idx["t1n"])
    i_t1c = int(mod_idx["t1c"])
    i_t2w = int(mod_idx["t2w"])
    i_t2f = int(mod_idx["t2f"])
    clean = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    b_vox = int(np.count_nonzero(brain))
    if b_vox < 100:
        z = np.zeros_like(clean, dtype=np.float32)
        return z[i_t1n], z[i_t1c], z[i_t2w], z[i_t2f], np.zeros(clean.shape[1:], dtype=np.float32)

    nabt = brain if ref_exclude is None else (brain & (~ref_exclude))
    if int(np.count_nonzero(nabt)) < 1000:
        nabt = brain

    def fit_stats(vals):
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sc = 1.4826 * mad
        if sc < 1e-4:
            sc = max(float(np.std(vals)), 1e-4)
        return med, sc

    m_f, s_f = fit_stats(clean[i_t2f][nabt])
    m_c, s_c = fit_stats(clean[i_t1c][nabt])
    z_f0 = (clean[i_t2f] - m_f) / s_f
    z_c0 = (clean[i_t1c] - m_c) / s_c
    trimmed = nabt & (np.abs(z_f0) <= 2.5) & (z_c0 <= 3.0)
    if int(np.count_nonzero(trimmed)) >= max(1000, int(0.35 * b_vox)):
        nabt = trimmed

    z = np.zeros_like(clean, dtype=np.float32)
    for c in range(4):
        med, sc = fit_stats(clean[c][nabt])
        z[c] = (clean[c] - med) / sc
    return z[i_t1n], z[i_t1c], z[i_t2w], z[i_t2f], (z[i_t1c] - z[i_t1n]).astype(np.float32)


def build_brain_context(img, p_wt, cfg, thr_wt):
    brain = get_brain_mask(img)
    brain_e1 = erode_n(brain, STRUCT_6, 1, border_value=0)
    brain_e2 = erode_n(brain, STRUCT_6, 2, border_value=0)
    brain_e4 = erode_n(brain, STRUCT_6, 4, border_value=0)
    rim_thin = brain & (~brain_e2)
    rim_wide = brain & (~brain_e4)

    dist_surf = np.zeros(brain.shape, dtype=np.float32)
    bsl = crop_bbox(brain, pad=1)
    if bsl is not None:
        dist_surf[bsl] = distance_transform_edt(brain[bsl]).astype(np.float32)
        b_center = 0.5 * (
            np.array([bsl[0].start, bsl[1].start, bsl[2].start], dtype=np.float32)
            + np.array([bsl[0].stop, bsl[1].stop, bsl[2].stop], dtype=np.float32)
        )
        b_span = np.maximum(
            np.array([bsl[0].stop - bsl[0].start, bsl[1].stop - bsl[1].start, bsl[2].stop - bsl[2].start], dtype=np.float32),
            1.0,
        )
    else:
        b_center = np.array(brain.shape, dtype=np.float32) * 0.5
        b_span = np.maximum(np.array(brain.shape, dtype=np.float32), 1.0)

    ref_ex = p_wt >= min(0.20, max(0.05, thr_wt * 0.4))
    z_t1n, z_t1c, z_t2w, z_t2f, z_enh = compute_robust_zmaps(img, brain, ref_ex, mod_idx=cfg["mod_idx"])

    csf_raw = (
        brain
        & (z_t2w >= cfg["csf_z_t2w"])
        & (z_t2f <= cfg["csf_z_t2f"])
        & (z_t1n <= cfg["csf_z_t1n"])
        & (~((p_wt >= 0.85) & (z_t2f >= 1.0)))
    )
    csf = np.zeros(brain.shape, dtype=bool)
    if np.any(csf_raw):
        c_cc, n_c = cc_label(csf_raw, structure=STRUCT_26)
        sz = np.bincount(c_cc.ravel(), minlength=n_c + 1)
        keep_ids = np.where(sz[1:] >= cfg["csf_min_vox"])[0] + 1
        if len(keep_ids) > 0:
            lut = np.zeros(n_c + 1, dtype=bool)
            lut[keep_ids] = True
            csf = lut[c_cc]

    return {
        "brain": brain,
        "brain_e1": brain_e1,
        "brain_e2": brain_e2,
        "rim_thin": rim_thin,
        "rim_wide": rim_wide,
        "dist_surf": dist_surf,
        "b_center": b_center,
        "b_span": b_span,
        "z_t1n": z_t1n,
        "z_t1c": z_t1c,
        "z_t2w": z_t2w,
        "z_t2f": z_t2f,
        "z_enh": z_enh,
        "csf": csf,
    }


def surface_coords(mask, cap=4000):
    surf = mask & (~erode_n(mask, STRUCT_6, 1, border_value=0))
    pts = np.argwhere(surf)
    if len(pts) == 0:
        pts = np.argwhere(mask)
    if len(pts) > cap:
        step = max(1, len(pts) // cap)
        pts = pts[::step]
    return pts.astype(np.float32)


def local_max_radius(mask):
    sl = crop_bbox(mask, pad=1)
    if sl is None:
        return 0.0
    sub = mask[sl]
    if int(np.count_nonzero(sub)) <= 1:
        return 0.5
    edt = distance_transform_edt(sub)
    return float(np.max(edt[sub]))


def detect_underseg(raw_wt, p_wt, ctx, cfg):
    out = {
        "underseg_flag": 0,
        "attached_ext_vox": 0,
        "soft_ext_vox": 0,
        "nearby_ext_vox": 0,
        "widen_mask": np.zeros(raw_wt.shape, dtype=bool),
        "expand_zone": np.zeros(raw_wt.shape, dtype=bool),
    }
    wt_v = int(np.count_nonzero(raw_wt))
    if wt_v == 0:
        return out

    brain_e1 = ctx["brain_e1"]
    brain_e2 = ctx["brain_e2"]
    z_t2f = ctx["z_t2f"]
    csf = ctx["csf"]
    wt_tree = cKDTree(surface_coords(raw_wt))

    abn = brain_e2 & (z_t2f >= cfg["uv_flair_z"]) & (~csf)
    att_mask = np.zeros(raw_wt.shape, dtype=bool)
    near_mask = np.zeros(raw_wt.shape, dtype=bool)
    if np.any(abn):
        acc, n_a = cc_label(abn, structure=STRUCT_26)
        asz = np.bincount(acc.ravel(), minlength=n_a + 1)
        near_wt = dilate_n(raw_wt, STRUCT_6, 2)
        for k in range(1, n_a + 1):
            v = int(asz[k])
            if v < 100:
                continue
            cm = acc == k
            if np.any(cm & near_wt):
                att_mask |= (cm & (~raw_wt))
                continue
            if v >= cfg["uv_nearby_min_vox"]:
                z_ok = float(np.median(z_t2f[cm])) >= cfg["uv_nearby_flair_z"]
                p_ok = float(np.percentile(p_wt[cm], 90)) >= cfg["uv_nearby_pw_min"]
                if z_ok and p_ok:
                    d_mm = float(wt_tree.query(surface_coords(cm, cap=1000))[0].min())
                    if d_mm <= cfg["uv_nearby_dist_mm"]:
                        near_mask |= (cm & (~raw_wt))

    att_vox = int(np.count_nonzero(att_mask))
    near_vox = int(np.count_nonzero(near_mask))
    soft_ext = brain_e2 & (~raw_wt) & (~csf) & (z_t2f >= cfg["uv_flair_z"] + 0.2) & (p_wt >= cfg["uv_soft_ext_pw_min"])
    soft_vox = int(np.count_nonzero(soft_ext))

    trig_att = (att_vox >= cfg["uv_min_ext_vox"]) and ((att_vox / float(max(wt_v, 1))) >= cfg["uv_min_ext_ratio"])
    trig_soft = soft_vox >= cfg["uv_min_soft_ext_vox"]
    trig = bool(trig_att or trig_soft)

    out["attached_ext_vox"] = att_vox
    out["soft_ext_vox"] = soft_vox
    out["nearby_ext_vox"] = near_vox

    if trig:
        out["underseg_flag"] = 1
        widen = dilate_n(raw_wt, STRUCT_6, int(cfg["uv_widen_dilate_mm"])) | att_mask | near_mask | soft_ext
        widen = widen & brain_e1
        cap_v = min(int(cfg["uv_max_expand_vox"]), int(wt_v * cfg["uv_max_expand_ratio"]))
        if int(np.count_nonzero(widen)) > cap_v and cap_v > wt_v:
            extra = widen & (~raw_wt)
            e_pts = np.argwhere(extra)
            d_all = wt_tree.query(e_pts.astype(np.float32))[0]
            score = z_t2f[extra] + 3.0 * p_wt[extra] - 0.04 * d_all
            keep_n = max(0, cap_v - wt_v)
            if keep_n > 0 and keep_n < len(score):
                idx = np.argpartition(score, -keep_n)[-keep_n:]
                trimmed = raw_wt.copy()
                sel = e_pts[idx]
                trimmed[sel[:, 0], sel[:, 1], sel[:, 2]] = True
                widen = trimmed
        out["widen_mask"] = widen
        out["expand_zone"] = dilate_n(widen, STRUCT_6, 3) & brain_e1
    return out


def gate1_wt_to_u2(p_wt, wt_agree, wt_std, ctx, cfg, thr_wt):
    shape = p_wt.shape
    raw_wt = p_wt >= thr_wt
    has_folds = wt_agree is not None
    wt_cc, n_wt = cc_label(raw_wt, structure=STRUCT_26)
    uv = detect_underseg(raw_wt, p_wt, ctx, cfg)

    res = {
        "raw_wt": raw_wt,
        "wt_cc": wt_cc,
        "n_wt": int(n_wt),
        "recs": [],
        "trusted_mask": np.zeros(shape, dtype=bool),
        "doubtful_mask": np.zeros(shape, dtype=bool),
        "suppressed_mask": np.zeros(shape, dtype=bool),
        "p_wt_u2": p_wt.astype(np.float32).copy(),
        "fallback_no_trusted": 0,
        "underseg_flag": uv["underseg_flag"],
        "attached_ext_vox": uv["attached_ext_vox"],
        "soft_ext_vox": uv["soft_ext_vox"],
        "nearby_ext_vox": uv["nearby_ext_vox"],
        "widen_mask": uv["widen_mask"],
        "expand_zone": uv["expand_zone"],
        "has_wt_folds": int(has_folds),
    }

    if n_wt == 0:
        res["p_wt_u2"] = np.zeros(shape, dtype=np.float32)
        return res

    sz = np.bincount(wt_cc.ravel(), minlength=n_wt + 1)
    order = np.argsort(sz[1:])[::-1] + 1

    z_t2f = ctx["z_t2f"]
    z_t2w = ctx["z_t2w"]
    z_t1c = ctx["z_t1c"]
    z_enh = ctx["z_enh"]
    rim_thin = ctx["rim_thin"]
    rim_wide = ctx["rim_wide"]
    dist_surf = ctx["dist_surf"]
    csf = ctx["csf"]
    b_center = ctx["b_center"]
    b_span = ctx["b_span"]

    cp_cands = []
    recs = []
    for rank_i, cid in enumerate(order):
        cid_i = int(cid)
        cm = wt_cc == cid_i
        vol = int(sz[cid_i])
        pw = p_wt[cm]
        zf = z_t2f[cm]
        zt = z_t2w[cm]
        zc = z_t1c[cm]
        ze = z_enh[cm]

        hc_vox = int(np.count_nonzero(pw >= cfg["g1_hc_thr"]))
        vhc_vox = int(np.count_nonzero(pw >= cfg["g1_vhc_thr"]))
        hc_frac = hc_vox / float(max(vol, 1))
        pw_mean = float(np.mean(pw))
        pw_p90 = float(np.percentile(pw, 90))
        pw_max = float(np.max(pw))

        zf_med = float(np.median(zf))
        zf_p90 = float(np.percentile(zf, 90))
        zf_abn_frac = float(np.mean(zf >= cfg["g1_flair_abn_z"]))
        zt_p90 = float(np.percentile(zt, 90))
        ze_p90 = float(np.percentile(ze, 90))
        zt1c_med = float(np.median(zc))

        if has_folds:
            ag = wt_agree[cm]
            ag_mean = float(np.mean(ag))
            ag_p90 = float(np.percentile(ag, 90))
            high_ag_vox = int(np.count_nonzero(ag >= cfg["g1_agree_thr"]))
            std_mean = float(np.mean(wt_std[cm])) if wt_std is not None else float("nan")
        else:
            ag_mean = float("nan")
            ag_p90 = float("nan")
            high_ag_vox = 0
            std_mean = float("nan")

        csl = crop_bbox(cm, pad=3)
        sub_m = cm[csl]
        ring = dilate_n(sub_m, STRUCT_6, 2) & (~sub_m) & ctx["brain"][csl] & (wt_cc[csl] == 0)
        if np.any(ring):
            zf_ring_med = float(np.median(z_t2f[csl][ring]))
            csf_adj_frac = float(np.mean(csf[csl][ring]))
        else:
            zf_ring_med = zf_med
            csf_adj_frac = 0.0

        r_thin = float(np.mean(rim_thin[cm]))
        r_wide = float(np.mean(rim_wide[cm]))
        surf_med = float(np.median(dist_surf[cm]))
        max_rad = local_max_radius(cm)

        pts = np.argwhere(cm).astype(np.float32)
        cent = np.mean(pts, axis=0)
        rel_cent = (cent - b_center) / b_span

        is_dura_rim = bool(
            (r_thin >= cfg["rim_thin_frac"] or r_wide >= cfg["rim_wide_frac"] or (surf_med <= cfg["rim_surf_med_mm"] and max_rad <= cfg["rim_max_rad_mm"]))
            and (zf_p90 < cfg["rim_flair_p90_max"] or zf_med < cfg["rim_flair_med_max"])
            and not (
                hc_vox >= cfg["rim_protect_hc_vox"]
                and zf_p90 >= cfg["rim_protect_flair_p90"]
                and ((not has_folds) or ag_mean >= cfg["rim_protect_agree"])
            )
        )

        is_choroid = bool(
            vol <= cfg["cp_max_vox"]
            and surf_med >= cfg["cp_min_surf_mm"]
            and csf_adj_frac >= cfg["cp_csf_adj_frac"]
            and (ze_p90 >= cfg["cp_enh_p90"] or zt1c_med >= cfg["cp_zt1c_med"])
            and zf_med < cfg["cp_flair_med_max"]
            and zf_ring_med < cfg["cp_flair_ring_max"]
            and zf_abn_frac < cfg["cp_flair_abn_frac_max"]
            and not (
                zf_p90 >= cfg["cp_protect_flair_p90"]
                or (hc_vox >= cfg["cp_protect_hc_vox"] and ((not has_folds) or ag_mean >= cfg["cp_protect_agree"]))
            )
        )
        if is_choroid:
            cp_cands.append((len(recs), rel_cent))

        recs.append({
            "comp_id": cid_i,
            "rank": int(rank_i),
            "vol": vol,
            "hc_vox": hc_vox,
            "vhc_vox": vhc_vox,
            "hc_frac": hc_frac,
            "pw_mean": pw_mean,
            "pw_p90": pw_p90,
            "pw_max": pw_max,
            "has_folds": int(has_folds),
            "ag_mean": ag_mean,
            "ag_p90": ag_p90,
            "high_ag_vox": high_ag_vox,
            "std_mean": std_mean,
            "zf_med": zf_med,
            "zf_p90": zf_p90,
            "zf_ring_med": zf_ring_med,
            "zf_abn_frac": zf_abn_frac,
            "zt_p90": zt_p90,
            "ze_p90": ze_p90,
            "zt1c_med": zt1c_med,
            "rim_thin": r_thin,
            "rim_wide": r_wide,
            "surf_med_mm": surf_med,
            "max_rad_mm": max_rad,
            "csf_adj_frac": csf_adj_frac,
            "is_dura_rim": int(is_dura_rim),
            "is_choroid": int(is_choroid),
            "bilateral_cp": 0,
            "g1_status": "doubtful",
            "g1_reason": "borderline",
            "promoted_by_u2": 0,
            "promo_tc_vox": 0,
            "promo_tc_p90": 0.0,
            "final_action": "keep",
            "final_reason": "trusted",
            "dist_trusted_mm": 0.0,
            "pt_max": 0.0,
            "pe_max": 0.0,
        })

    for i in range(len(cp_cands)):
        ri, ci = cp_cands[i]
        for j in range(i + 1, len(cp_cands)):
            rj, cj = cp_cands[j]
            diff = np.abs(ci - cj)
            mirrored = np.sum(diff <= 0.16) >= 2 and (
                abs(ci[2] + cj[2]) <= 0.18 or abs(ci[1] + cj[1]) <= 0.18 or abs(ci[0] + cj[0]) <= 0.18
            )
            if mirrored:
                recs[ri]["bilateral_cp"] = 1
                recs[rj]["bilateral_cp"] = 1

    for r in recs:
        vol = r["vol"]
        hc = r["hc_vox"]
        p90 = r["pw_p90"]
        zf90 = r["zf_p90"]
        zt90 = r["zt_p90"]
        ze90 = r["ze_p90"]
        ag_m = r["ag_mean"]

        if r["is_dura_rim"]:
            r["g1_status"] = "suppressed"
            r["g1_reason"] = "dura_or_rim"
            continue
        if r["is_choroid"]:
            r["g1_status"] = "suppressed"
            r["g1_reason"] = "choroid_bilat" if r["bilateral_cp"] else "choroid_csf"
            continue

        if vol < cfg["g1_speck_vox"] and p90 < cfg["g1_speck_p90"] and zf90 < cfg["g1_speck_z_p90"] and ze90 < cfg["g1_speck_z_p90"]:
            if (not has_folds) or ag_m < cfg["g1_speck_agree"]:
                r["g1_status"] = "suppressed"
                r["g1_reason"] = "tiny_weak_speck"
                continue

        no_sig = zf90 < cfg["g1_nof_flair_p90"] and ze90 < cfg["g1_nof_enh_p90"] and zt90 < cfg["g1_nof_t2_p90"]
        if no_sig and p90 < cfg["g1_nof_p90_max"] and hc < cfg["g1_nof_hc_max"]:
            weak_ag = (ag_m < cfg["g1_nof_agree_max"]) if has_folds else (vol < cfg["g1_nof_nofold_max_vox"])
            if weak_ag:
                r["g1_status"] = "suppressed"
                r["g1_reason"] = "no_flair_weak"
                continue

        sig_ok = (zf90 >= cfg["g1_trust_flair_p90"]) or (ze90 >= cfg["g1_trust_enh_p90"]) or (zt90 >= cfg["g1_trust_t2_p90"])
        vol_ok = (hc >= cfg["g1_trust_min_hc_vox"]) or (vol >= cfg["g1_trust_small_vol"] and p90 >= cfg["g1_trust_small_p90"])
        if has_folds:
            ag_ok = (ag_m >= cfg["g1_trust_agree_mean"]) or (r["high_ag_vox"] >= cfg["g1_trust_high_ag_vox"])
            trust = sig_ok and vol_ok and ag_ok
        else:
            trust = sig_ok and (
                (hc >= cfg["g1_trust_nofold_hc_vox"] and p90 >= cfg["g1_trust_nofold_p90"])
                or (vol >= cfg["g1_trust_small_vol"] and p90 >= cfg["g1_trust_nofold_p90"] and (zf90 >= 1.7 or ze90 >= 1.8))
            )

        if trust:
            r["g1_status"] = "trusted"
            r["g1_reason"] = "trusted_core_flair"
        else:
            r["g1_status"] = "doubtful"
            if not sig_ok:
                r["g1_reason"] = "weak_flair_doubt"
            elif has_folds and not ((ag_m >= cfg["g1_trust_agree_mean"]) or (r["high_ag_vox"] >= cfg["g1_trust_high_ag_vox"])):
                r["g1_reason"] = "low_fold_agree"
            else:
                r["g1_reason"] = "low_hc_doubt"

    t_ids = [r["comp_id"] for r in recs if r["g1_status"] == "trusted"]
    d_ids = [r["comp_id"] for r in recs if r["g1_status"] == "doubtful"]
    s_ids = [r["comp_id"] for r in recs if r["g1_status"] == "suppressed"]

    if len(t_ids) == 0:
        res["fallback_no_trusted"] = 1
        res["trusted_mask"] = raw_wt.copy()
        res["doubtful_mask"] = np.zeros(shape, dtype=bool)
        res["suppressed_mask"] = np.zeros(shape, dtype=bool)
        for r in recs:
            r["g1_orig_status"] = r["g1_status"]
            r["g1_status"] = "trusted"
            r["g1_reason"] = r["g1_reason"] + "|valve_no_trusted"
        p_u2 = p_wt.astype(np.float32).copy()
    else:
        lut_t = np.zeros(n_wt + 1, dtype=bool)
        lut_d = np.zeros(n_wt + 1, dtype=bool)
        lut_s = np.zeros(n_wt + 1, dtype=bool)
        for i in t_ids:
            lut_t[i] = True
        for i in d_ids:
            lut_d[i] = True
        for i in s_ids:
            lut_s[i] = True
        t_mask = lut_t[wt_cc]
        d_mask = lut_d[wt_cc]
        s_mask = lut_s[wt_cc]
        res["trusted_mask"] = t_mask
        res["doubtful_mask"] = d_mask
        res["suppressed_mask"] = s_mask

        w_map = np.zeros(shape, dtype=np.float32)
        if np.any(t_mask):
            pad_m = int(np.ceil(cfg["g1_soft_margin_mm"])) + 2
            sl_t = crop_bbox(t_mask, pad=pad_m)
            if sl_t is not None:
                sub_t = t_mask[sl_t]
                dist_t = distance_transform_edt(~sub_t).astype(np.float32)
                margin_w = np.where(
                    dist_t <= cfg["g1_soft_margin_mm"],
                    np.exp(-dist_t / max(float(cfg["g1_margin_tau_mm"]), 0.1)),
                    0.0,
                ).astype(np.float32)
                margin_w[sub_t] = 1.0
                w_map[sl_t] = np.maximum(w_map[sl_t], margin_w)

        if np.any(d_mask):
            damp = float(cfg["g1_doubt_damp"])
            sl_d = crop_bbox(d_mask, pad=2)
            if sl_d is not None:
                sub_d = d_mask[sl_d]
                dist_d = distance_transform_edt(~sub_d).astype(np.float32)
                dw = np.where(dist_d <= 2.0, damp * np.exp(-dist_d / 1.5), 0.0).astype(np.float32)
                dw[sub_d] = damp
                w_map[sl_d] = np.maximum(w_map[sl_d], dw)

        sig_w = float(cfg["g1_weight_smooth_sigma"])
        if sig_w > 0.0:
            w_map = gaussian_filter(w_map, sigma=sig_w)
            w_map[t_mask] = 1.0
        if np.any(s_mask):
            w_map[s_mask & (~dilate_n(t_mask | d_mask, STRUCT_6, 1))] = 0.0
        p_u2 = np.clip(p_wt * np.clip(w_map, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    if res["underseg_flag"]:
        wm = res["widen_mask"]
        z_norm = np.clip((ctx["z_t2f"] - cfg["uv_flair_z"]) / 3.0, 0.0, 1.0)
        soft_lift = cfg["uv_widen_prob_floor"] + (cfg["uv_widen_prob_cap"] - cfg["uv_widen_prob_floor"]) * z_norm
        soft_lift = gaussian_filter(np.where(wm, soft_lift, 0.0).astype(np.float32), sigma=1.0)
        p_u2 = np.maximum(p_u2, np.where(wm, soft_lift, 0.0)).astype(np.float32)

    res["p_wt_u2"] = p_u2
    res["recs"] = recs
    return res


def find_enclosed_holes(mask, max_vox=3000):
    sl = crop_bbox(mask, pad=1)
    if sl is None:
        return []
    sub = mask[sl]
    bg_cc, n_bg = cc_label(~sub, structure=STRUCT_6)
    if n_bg <= 1:
        return []
    border = set()
    border.update(np.unique(bg_cc[0, :, :]).tolist())
    border.update(np.unique(bg_cc[-1, :, :]).tolist())
    border.update(np.unique(bg_cc[:, 0, :]).tolist())
    border.update(np.unique(bg_cc[:, -1, :]).tolist())
    border.update(np.unique(bg_cc[:, :, 0]).tolist())
    border.update(np.unique(bg_cc[:, :, -1]).tolist())
    sizes = np.bincount(bg_cc.ravel(), minlength=n_bg + 1)
    holes = []
    for k in range(1, n_bg + 1):
        if k in border:
            continue
        if sizes[k] <= max_vox:
            holes.append((sl, bg_cc == k, int(sizes[k])))
    return holes


def gate2_tc_to_u3(p_tc, tc_agree, tc_std, g1, ctx, cfg, thr_tc, thr_wt, raw_p_wt=None):
    shape = p_tc.shape
    has_folds = tc_agree is not None
    wt_cc = g1["wt_cc"]
    recs = g1["recs"]
    trusted_m = g1["trusted_mask"].copy()
    doubtful_m = g1["doubtful_mask"].copy()
    suppressed_m = g1["suppressed_mask"]
    brain = ctx["brain"]
    z_t1n = ctx["z_t1n"]
    z_t1c = ctx["z_t1c"]
    z_t2f = ctx["z_t2f"]
    z_enh = ctx["z_enh"]
    csf = ctx["csf"]

    n_promo = 0
    for r in recs:
        cm = wt_cc == r["comp_id"]
        if np.any(cm):
            r["pt_max"] = float(np.max(p_tc[cm]))
        if r["g1_status"] != "doubtful":
            continue
        tc_in = cm & (p_tc >= thr_tc)
        tc_v = int(np.count_nonzero(tc_in))
        r["promo_tc_vox"] = tc_v
        if tc_v == 0:
            continue
        pt_vals = p_tc[tc_in]
        tc_hc = int(np.count_nonzero(pt_vals >= cfg["g2_promo_hc_thr"]))
        tc_p90 = float(np.percentile(pt_vals, 90))
        r["promo_tc_p90"] = tc_p90
        ag_ok = (float(np.mean(tc_agree[tc_in])) >= cfg["g2_promo_agree"]) if has_folds else (tc_p90 >= cfg["g2_promo_p90"] + 0.05)
        cp_block = bool(r["is_choroid"] and r["zf_p90"] < 1.5)
        if tc_v >= cfg["g2_promo_min_vox"] and tc_hc >= cfg["g2_promo_min_hc_vox"] and tc_p90 >= cfg["g2_promo_p90"] and ag_ok and (not cp_block):
            r["g1_status"] = "trusted"
            r["promoted_by_u2"] = 1
            r["g1_reason"] = r["g1_reason"] + "|promo_u2"
            trusted_m |= cm
            doubtful_m &= (~cm)
            n_promo += 1

    allowed = trusted_m | doubtful_m
    if int(cfg["g2_wt_rim_dilate_vox"]) > 0 and np.any(allowed):
        allowed = dilate_n(allowed, STRUCT_6, int(cfg["g2_wt_rim_dilate_vox"])) & brain
    if np.any(suppressed_m):
        allowed = allowed & (~suppressed_m)

    tc_expand = np.zeros(shape, dtype=bool)
    if g1["underseg_flag"]:
        exp_cand = (
            g1["expand_zone"]
            & (~allowed)
            & (~suppressed_m)
            & (p_tc >= cfg["uv_tc_expand_thr"])
            & ((z_t2f >= cfg["uv_tc_expand_flair_z"]) | ((z_enh >= cfg["uv_tc_expand_enh_z"]) & (z_t1c >= cfg["uv_tc_expand_t1c_z"])))
        )
        if has_folds:
            exp_cand &= (tc_agree >= cfg["uv_tc_expand_agree"])
        tc_expand = exp_cand
        allowed = allowed | tc_expand

    tc_bin = (p_tc >= thr_tc) & allowed
    hole_mask_all = np.zeros(shape, dtype=bool)
    n_holes = 0
    v_holes = 0
    if np.any(tc_bin):
        for hsl, hmask, hvol in find_enclosed_holes(tc_bin, max_vox=cfg["max_tc_hole_vox"]):
            valid = hmask & brain[hsl]
            vv = int(np.count_nonzero(valid))
            if vv == 0:
                continue
            rim = dilate_n(valid, STRUCT_6, 1) & (~valid)
            rim_pt_max = float(np.max(p_tc[hsl][rim])) if np.any(rim) else 0.0
            if rim_pt_max < cfg["g2_hole_rim_pt_max"]:
                continue
            if vv > 200 and float(np.mean(csf[hsl][valid])) > cfg["g2_hole_csf_frac_max"]:
                continue
            if vv > cfg["g2_hole_large_vox"]:
                pt_m = float(np.mean(p_tc[hsl][valid]))
                t1n_m = float(np.median(z_t1n[hsl][valid]))
                if pt_m < cfg["g2_hole_large_pt_mean"] and t1n_m >= cfg["g2_hole_large_t1n_max"]:
                    continue
            tc_bin[hsl][valid] = True
            hole_mask_all[hsl][valid] = True
            n_holes += 1
            v_holes += vv

    w_tc = allowed.astype(np.float32)
    sig_tc = float(cfg["g2_weight_smooth_sigma"])
    if sig_tc > 0.0:
        w_tc = gaussian_filter(w_tc, sigma=sig_tc)
        w_tc[tc_bin] = 1.0
    if np.any(suppressed_m):
        w_tc[suppressed_m] = 0.0
    p_tc_u3 = np.clip(p_tc * np.clip(w_tc, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    if np.any(hole_mask_all):
        p_tc_u3[hole_mask_all] = np.maximum(p_tc_u3[hole_mask_all], float(cfg["g2_hole_soft_prob"]))

    p_wt_u3 = g1["p_wt_u2"].copy()
    if n_promo > 0:
        promo_mask = np.zeros(shape, dtype=bool)
        for r in recs:
            if r["promoted_by_u2"]:
                cm = wt_cc == r["comp_id"]
                promo_mask |= cm
                if raw_p_wt is not None:
                    p_wt_u3[cm] = np.maximum(p_wt_u3[cm], raw_p_wt[cm])
                else:
                    p_wt_u3[cm] = np.maximum(p_wt_u3[cm], thr_wt)
        if raw_p_wt is not None and np.any(promo_mask):
            pad_p = int(np.ceil(cfg["g1_soft_margin_mm"])) + 1
            sl_p = crop_bbox(promo_mask, pad=pad_p)
            if sl_p is not None:
                sub_pm = promo_mask[sl_p]
                dist_pm = distance_transform_edt(~sub_pm).astype(np.float32)
                halo = np.where(
                    dist_pm <= cfg["g1_soft_margin_mm"],
                    np.exp(-dist_pm / max(float(cfg["g1_margin_tau_mm"]), 0.1)),
                    0.0,
                ).astype(np.float32)
                halo[sub_pm] = 1.0
                if np.any(suppressed_m[sl_p]):
                    halo[suppressed_m[sl_p]] = 0.0
                p_wt_u3[sl_p] = np.maximum(p_wt_u3[sl_p], np.clip(raw_p_wt[sl_p] * halo, 0.0, 1.0))

    if np.any(tc_expand):
        p_wt_u3[tc_expand] = np.maximum(p_wt_u3[tc_expand], np.clip(p_tc[tc_expand], 0.55, 0.90))
    if np.any(hole_mask_all):
        p_wt_u3[hole_mask_all] = np.maximum(p_wt_u3[hole_mask_all], float(cfg["g2_hole_soft_prob"]))

    return {
        "trusted_mask": trusted_m,
        "doubtful_mask": doubtful_m,
        "tc_mask": tc_bin,
        "tc_expand_wt": tc_expand,
        "tc_holes": hole_mask_all,
        "tc_hole_c": n_holes,
        "tc_hole_v": v_holes,
        "n_promoted": n_promo,
        "p_tc_u3": p_tc_u3,
        "p_wt_u3": p_wt_u3,
        "has_tc_folds": int(has_folds),
    }


def compute_frangi_3d_on_mask(vol, cmask, sigmas=(1.0, 1.8), alpha=0.5, beta=0.5, gamma=2.5):
    pts = np.argwhere(cmask)
    if len(pts) == 0:
        return np.zeros(0, dtype=np.float32)
    z0, y0, x0 = pts[:, 0], pts[:, 1], pts[:, 2]
    vmax = np.zeros(len(pts), dtype=np.float32)
    a2 = 2.0 * alpha * alpha
    b2 = 2.0 * beta * beta
    c2 = 2.0 * gamma * gamma
    for s in sigmas:
        sf = float(s)
        sc = sf * sf
        hxx = gaussian_filter(vol, sigma=sf, order=(2, 0, 0))[z0, y0, x0] * sc
        hyy = gaussian_filter(vol, sigma=sf, order=(0, 2, 0))[z0, y0, x0] * sc
        hzz = gaussian_filter(vol, sigma=sf, order=(0, 0, 2))[z0, y0, x0] * sc
        hxy = gaussian_filter(vol, sigma=sf, order=(1, 1, 0))[z0, y0, x0] * sc
        hxz = gaussian_filter(vol, sigma=sf, order=(1, 0, 1))[z0, y0, x0] * sc
        hyz = gaussian_filter(vol, sigma=sf, order=(0, 1, 1))[z0, y0, x0] * sc

        hess = np.empty((len(pts), 3, 3), dtype=np.float32)
        hess[:, 0, 0] = hxx
        hess[:, 1, 1] = hyy
        hess[:, 2, 2] = hzz
        hess[:, 0, 1] = hess[:, 1, 0] = hxy
        hess[:, 0, 2] = hess[:, 2, 0] = hxz
        hess[:, 1, 2] = hess[:, 2, 1] = hyz

        evals = np.linalg.eigvalsh(hess)
        order = np.argsort(np.abs(evals), axis=1)
        e1 = np.take_along_axis(evals, order[:, 0:1], axis=1)[:, 0]
        e2 = np.take_along_axis(evals, order[:, 1:2], axis=1)[:, 0]
        e3 = np.take_along_axis(evals, order[:, 2:3], axis=1)[:, 0]

        bright_tube = (e2 < 0.0) & (e3 < 0.0)
        if not np.any(bright_tube):
            continue
        ae1 = np.abs(e1)
        ae2 = np.abs(e2)
        ae3 = np.abs(e3)
        ra = ae2 / (ae3 + 1e-6)
        rb = ae1 / (np.sqrt(ae2 * ae3) + 1e-6)
        s_norm = np.sqrt(e1 * e1 + e2 * e2 + e3 * e3)
        resp = (1.0 - np.exp(-(ra * ra) / a2)) * np.exp(-(rb * rb) / b2) * (1.0 - np.exp(-(s_norm * s_norm) / c2))
        resp = np.where(bright_tube, resp, 0.0).astype(np.float32)
        vmax = np.maximum(vmax, resp)
    return vmax


def pca_shape_stats(cmask):
    pts = np.argwhere(cmask).astype(np.float64)
    if len(pts) < 4:
        return 1.0, 1.0
    cen = pts - np.mean(pts, axis=0, keepdims=True)
    cov = np.dot(cen.T, cen) / float(max(len(pts) - 1, 1))
    ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    elong = float(np.sqrt((ev[0] + 1e-6) / (ev[1] + 1e-6)))
    flat = float(np.sqrt((ev[1] + 1e-6) / (ev[2] + 1e-6)))
    return elong, flat


def gate3_et_to_out(p_et, et_agree, et_std, tc_mask, g1, ctx, cfg, thr_et, gt_et_vox=-1):
    has_folds = et_agree is not None
    et_m = (p_et >= thr_et) & tc_mask
    z_enh = ctx["z_enh"]
    z_t1c = ctx["z_t1c"]
    z_t2f = ctx["z_t2f"]
    rim_wide = ctx["rim_wide"]
    csf = ctx["csf"]
    tc_v = int(np.count_nonzero(tc_mask))

    audits = []
    if not np.any(et_m):
        return {
            "et_mask": et_m,
            "drop_no_enh_v": 0,
            "drop_vessel_v": 0,
            "empty_et_v": 0,
            "spared_foci_c": 0,
            "speck_et_v": 0,
            "audits": audits,
            "has_et_folds": int(has_folds),
        }

    et_cc, n_et = cc_label(et_m, structure=STRUCT_26)
    sz = np.bincount(et_cc.ravel(), minlength=n_et + 1)

    non_et_tc = tc_mask & (~et_m)
    has_non_et = int(np.count_nonzero(non_et_tc)) >= 20
    non_et_med_e = float(np.median(z_enh[non_et_tc])) if has_non_et else float("nan")

    kept = np.zeros(et_m.shape, dtype=bool)
    comp_info = []
    drop_no_enh = 0
    drop_vessel = 0
    empty_et_v = 0
    spared_foci_c = 0
    speck_v = 0

    for cid in range(1, n_et + 1):
        cm = et_cc == cid
        vol = int(sz[cid])
        pe_v = p_et[cm]
        ze_v = z_enh[cm]
        zc_v = z_t1c[cm]
        zf_v = z_t2f[cm]
        pe_p90 = float(np.percentile(pe_v, 90))
        pe_max = float(np.max(pe_v))
        ze_med = float(np.median(ze_v))
        ze_p75 = float(np.percentile(ze_v, 75))
        ze_p90 = float(np.percentile(ze_v, 90))
        zc_med = float(np.median(zc_v))
        zc_p75 = float(np.percentile(zc_v, 75))
        zf_med = float(np.median(zf_v))
        enh_gap = float(ze_med - non_et_med_e) if has_non_et else float("nan")
        ag_m = float(np.mean(et_agree[cm])) if has_folds else float("nan")

        r_wide = float(np.mean(rim_wide[cm]))
        csl_ring = crop_bbox(cm, pad=2)
        sub_c = cm[csl_ring]
        ring = dilate_n(sub_c, STRUCT_6, 1) & (~sub_c)
        csf_adj = float(np.mean(csf[csl_ring][ring])) if np.any(ring) else 0.0

        max_rad = local_max_radius(cm)
        elong, tube_geom = 1.0, 1.0
        fr_med, fr_p75 = 0.0, 0.0

        no_enh = (ze_p75 < cfg["g3_min_ze_p75"]) or (zc_p75 < cfg["g3_min_zt1c_p75"])
        enh_prot = (
            pe_p90 >= cfg["g3_enh_protect_pe_p90"]
            and ze_p90 >= cfg["g3_enh_protect_ze_p90"]
            and zc_p75 >= cfg["g3_enh_protect_zt1c_p75"]
            and ((not has_folds) or ag_m >= cfg["g3_enh_protect_agree"])
        )

        action = "keep"
        reason = "valid_et"

        if no_enh and (not enh_prot):
            action = "drop"
            reason = "no_real_enh"
            drop_no_enh += vol
        elif cfg["g3_vessel_enable"] and cfg["g3_vessel_min_vox"] <= vol <= cfg["g3_vessel_max_vox"] and max_rad <= cfg["g3_vessel_max_rad_mm"]:
            elong, tube_geom = pca_shape_stats(cm)
            csl_f = crop_bbox(cm, pad=4)
            fr_vals = compute_frangi_3d_on_mask(
                z_enh[csl_f],
                cm[csl_f],
                sigmas=cfg["g3_vessel_sigmas"],
                alpha=cfg["g3_vessel_alpha"],
                beta=cfg["g3_vessel_beta"],
                gamma=cfg["g3_vessel_gamma"],
            )
            if len(fr_vals) > 0:
                fr_med = float(np.median(fr_vals))
                fr_p75 = float(np.percentile(fr_vals, 75))
            geom_tube = (elong >= cfg["g3_vessel_elong"]) and (tube_geom <= cfg["g3_vessel_flat_max"])
            hess_tube = fr_p75 >= cfg["g3_vessel_frangi_thr"]
            is_vessel = (
                (geom_tube and hess_tube)
                or (geom_tube and elong >= cfg["g3_vessel_elong_strong"] and pe_p90 < cfg["g3_vessel_keep_pe_p90"])
                or (hess_tube and fr_med >= cfg["g3_vessel_frangi_med"] and (r_wide >= 0.40 or csf_adj >= 0.25) and pe_p90 < cfg["g3_vessel_keep_pe_p90"])
            )
            prot_ves = (
                pe_p90 >= cfg["g3_vessel_keep_pe_p90"]
                and zf_med >= cfg["g3_vessel_keep_flair_med"]
                and ((not has_folds) or ag_m >= cfg["g3_vessel_keep_agree"])
            )
            if is_vessel and (not prot_ves):
                action = "drop"
                reason = "tubular_vessel"
                drop_vessel += vol

        if action == "keep":
            kept |= cm

        comp_info.append({
            "comp_id": int(cid),
            "et_gt_case": int(gt_et_vox),
            "vol": vol,
            "tc_v": tc_v,
            "et_tc_ratio": 0.0,
            "pe_p90": pe_p90,
            "pe_max": pe_max,
            "ze_med": ze_med,
            "ze_p75": ze_p75,
            "ze_p90": ze_p90,
            "zt1c_med": zc_med,
            "zt1c_p75": zc_p75,
            "enh_gap": enh_gap,
            "has_folds": int(has_folds),
            "ag_mean": ag_m,
            "max_rad_mm": max_rad,
            "elong": elong,
            "tube_geom": tube_geom,
            "frangi_med": fr_med,
            "frangi_p75": fr_p75,
            "rim_wide": r_wide,
            "csf_adj": csf_adj,
            "action": action,
            "reason": reason,
        })

    et_v = int(np.count_nonzero(kept))
    ratio = et_v / float(max(tc_v, 1))
    for rec in comp_info:
        rec["et_tc_ratio"] = ratio

    if 0 < et_v < cfg["g3_empty_et_max_vox"] and ratio < cfg["g3_empty_et_ratio"]:
        for rec in comp_info:
            if rec["action"] != "keep":
                continue
            gap_ok = (rec["enh_gap"] >= cfg["g3_spare_enh_gap"]) if has_non_et else True
            bright = (rec["ze_med"] >= cfg["g3_spare_ze_med"]) and (rec["zt1c_med"] >= cfg["g3_spare_zt1c_med"]) and gap_ok
            if has_folds:
                spare = bright and (rec["pe_p90"] >= cfg["g3_spare_pe_p90"]) and (rec["ag_mean"] >= cfg["g3_spare_agree"])
            else:
                spare = bright and (rec["ze_med"] >= cfg["g3_spare_nofold_ze_med"]) and (rec["pe_p90"] >= cfg["g3_spare_nofold_pe_p90"])
            if spare:
                rec["reason"] = "spared_bright_focus"
                spared_foci_c += 1
            else:
                kept[et_cc == rec["comp_id"]] = False
                rec["action"] = "drop"
                rec["reason"] = "empty_et_guard"
                empty_et_v += rec["vol"]

    for rec in comp_info:
        if rec["action"] != "keep":
            continue
        if rec["vol"] < cfg["min_et_speck_vox"]:
            keep_sp = (
                rec["pe_max"] >= cfg["et_speck_keep_pmax"]
                and rec["ze_med"] >= cfg["et_speck_keep_ze"]
                and ((not has_folds) or rec["ag_mean"] >= cfg["et_speck_keep_agree"])
            )
            if not keep_sp:
                kept[et_cc == rec["comp_id"]] = False
                rec["action"] = "drop"
                rec["reason"] = "tiny_et_speck"
                speck_v += rec["vol"]

    for rec in comp_info:
        row = {k: rec.get(k, "") for k in ET_AUDIT_COLS}
        audits.append(row)

    return {
        "et_mask": kept,
        "drop_no_enh_v": drop_no_enh,
        "drop_vessel_v": drop_vessel,
        "empty_et_v": empty_et_v,
        "spared_foci_c": spared_foci_c,
        "speck_et_v": speck_v,
        "audits": audits,
        "has_et_folds": int(has_folds),
    }


def rim_majority_label(seg_sub, region_mask, allowed):
    rim = dilate_n(region_mask, STRUCT_6, 1) & (~region_mask)
    vals = seg_sub[rim]
    best = allowed[0]
    best_cnt = -1
    for lbl in allowed:
        cnt = int(np.count_nonzero(vals == lbl))
        if cnt > best_cnt:
            best_cnt = cnt
            best = lbl
    return best


def remove_salt_pepper(seg, p_et=None, sp_keep_pet=0.80):
    sl = crop_bbox(seg > 0, pad=1)
    if sl is None:
        return seg
    sub = seg[sl]
    out_sub = sub.copy()
    pe_sub = p_et[sl] if p_et is not None else None
    cnts = {}
    for lbl in (1, 2, 3):
        cnts[lbl] = convolve((sub == lbl).astype(np.uint8), NEIGH_26, mode="constant", cval=0)
    fg = cnts[1] + cnts[2] + cnts[3]
    for lbl in (1, 2, 3):
        iso = (sub == lbl) & (cnts[lbl] <= 1) & (fg >= 6)
        if lbl == 3 and pe_sub is not None:
            iso = iso & (pe_sub < sp_keep_pet)
        if np.any(iso):
            others = [x for x in (1, 2, 3) if x != lbl]
            c0 = cnts[others[0]][iso]
            c1 = cnts[others[1]][iso]
            repl = np.where(c0 > c1, others[0], np.where(c1 > c0, others[1], lbl)).astype(np.uint8)
            out_sub[iso] = repl
    out = seg.copy()
    out[sl] = out_sub
    return out


def assemble_final(g1, g2, g3, p_wt, p_tc, p_et, ctx, cfg, thr_wt, thr_tc, thr_et, use_fa=True, use_clean=True, use_rescue=True):
    shape = p_wt.shape
    wt_cc = g1["wt_cc"]
    recs = g1["recs"]
    trusted_m = g2["trusted_mask"]
    suppressed_m = g1["suppressed_mask"]
    tc_expand = g2["tc_expand_wt"]
    brain = ctx["brain"]
    brain_e1 = ctx["brain_e1"]
    z_t2f = ctx["z_t2f"]
    z_enh = ctx["z_enh"]
    csf = ctx["csf"]

    wt_out = trusted_m.copy()
    dropped_doubt = np.zeros(shape, dtype=bool)
    t_tree = cKDTree(surface_coords(trusted_m)) if np.any(trusted_m) else None

    for r in recs:
        cm = wt_cc == r["comp_id"]
        if np.any(cm):
            r["pe_max"] = float(np.max(p_et[cm]))
        if r["g1_status"] == "suppressed":
            r["final_action"] = "drop"
            r["final_reason"] = "g1_" + r["g1_reason"]
            r["dist_trusted_mm"] = float(t_tree.query(surface_coords(cm, cap=1000))[0].min()) if t_tree is not None else -1.0
            continue
        if r["g1_status"] == "trusted":
            r["final_action"] = "keep"
            r["final_reason"] = "promoted_u2" if r["promoted_by_u2"] else "trusted"
            r["dist_trusted_mm"] = 0.0
            continue

        d_mm = float(t_tree.query(surface_coords(cm, cap=1000))[0].min()) if t_tree is not None else 999.0
        r["dist_trusted_mm"] = d_mm
        if not use_fa:
            wt_out |= cm
            r["final_action"] = "keep"
            r["final_reason"] = "doubtful_lenient"
            continue

        has_f = bool(r["has_folds"])
        solid_keep = (
            (not r["is_dura_rim"])
            and (not r["is_choroid"])
            and r["zf_p90"] >= cfg["fa_keep_zf_p90"]
            and r["zf_med"] >= cfg["fa_keep_zf_med"]
            and (r["pw_p90"] >= cfg["fa_keep_pw_p90"] or (has_f and r["ag_mean"] >= cfg["fa_keep_agree"]))
        )
        near_keep = (
            (not r["is_dura_rim"])
            and (not r["is_choroid"])
            and d_mm <= cfg["fa_near_dist_mm"]
            and (r["zf_med"] >= cfg["fa_near_zf_med"] or r["zf_p90"] >= cfg["fa_near_zf_p90"])
            and r["pw_p90"] >= cfg["fa_near_pw_p90"]
        )
        far_keep = (
            (not r["is_dura_rim"])
            and (not r["is_choroid"])
            and r["hc_vox"] >= cfg["fa_far_keep_hc_vox"]
            and r["zf_p90"] >= cfg["fa_far_keep_zf_p90"]
            and r["pw_p90"] >= cfg["fa_far_keep_pw_p90"]
            and ((not has_f) or r["ag_mean"] >= cfg["fa_far_keep_agree"])
        )
        if solid_keep or near_keep or far_keep:
            wt_out |= cm
            r["final_action"] = "keep"
            r["final_reason"] = "doubt_solid" if solid_keep else ("doubt_near_sat" if near_keep else "doubt_far_hc")
        else:
            dropped_doubt |= cm
            r["final_action"] = "drop"
            r["final_reason"] = "unpromoted_doubtful"

    wt_expand_v = 0
    if use_fa and g1["underseg_flag"]:
        exp_add = tc_expand & (~wt_out)
        extra_flair = (
            g1["widen_mask"]
            & (~wt_out)
            & (~suppressed_m)
            & (~dropped_doubt)
            & (z_t2f >= cfg["uv_report_flair_z"])
            & (p_wt >= cfg["uv_report_pw_min"])
            & (~csf)
        )
        wt_expand_m = exp_add | extra_flair
        wt_expand_v = int(np.count_nonzero(wt_expand_m))
        wt_out |= wt_expand_m

    rescued_c = 0
    rescued_v = 0
    if use_rescue and cfg["enable_wt_rescue"]:
        blocked = wt_out | suppressed_m | dropped_doubt | csf
        cand = (p_wt >= cfg["rescue_low_p"]) & (~blocked) & brain_e1
        c_cc, n_c = cc_label(cand, structure=STRUCT_26)
        if n_c > 0:
            c_sz = np.bincount(c_cc.ravel(), minlength=n_c + 1)
            wt_tree = cKDTree(surface_coords(wt_out)) if np.any(wt_out) else None
            c_order = np.argsort(c_sz[1:])[::-1] + 1
            for cid in c_order:
                if rescued_c >= cfg["rescue_max_comps"] or rescued_v >= cfg["rescue_max_total_vox"]:
                    break
                vol = int(c_sz[cid])
                if vol < cfg["rescue_min_vox"] or vol > cfg["rescue_max_vox"]:
                    continue
                if rescued_v + vol > cfg["rescue_max_total_vox"]:
                    continue
                cm = c_cc == cid
                pmax = float(np.max(p_wt[cm]))
                zf_m = float(np.median(z_t2f[cm]))
                ze_m = float(np.median(z_enh[cm]))
                if wt_tree is not None:
                    if pmax < cfg["rescue_peak_p"]:
                        continue
                    if not (zf_m >= cfg["rescue_z_flair"] or ze_m >= cfg["rescue_z_enh"]):
                        continue
                    d_mm = float(wt_tree.query(surface_coords(cm, cap=1000))[0].min())
                    if d_mm > cfg["rescue_max_dist_mm"]:
                        continue
                else:
                    if pmax < cfg["rescue_empty_peak_p"]:
                        continue
                    if not (zf_m >= cfg["rescue_empty_z"] or ze_m >= cfg["rescue_empty_z"]):
                        continue
                wt_out |= cm
                rescued_c += 1
                rescued_v += vol

    tc_out = g2["tc_mask"] & wt_out
    et_out = g3["et_mask"] & tc_out
    seg = np.zeros(shape, dtype=np.uint8)
    seg[wt_out] = 2
    seg[tc_out] = 1
    seg[et_out] = 3

    close_wt_v = 0
    close_tc_v = 0
    wt_hole_v = 0
    sp_v = 0
    if use_clean and np.any(wt_out):
        sl = crop_bbox(wt_out, pad=2)
        if sl is not None:
            ws = wt_out[sl]
            pw_s = p_wt[sl]
            pt_s = p_tc[sl]
            pe_s = p_et[sl]
            br_s = brain[sl]
            w_cl = binary_closing(ws, structure=STRUCT_6, iterations=1)
            w_add = w_cl & (~ws) & (pw_s >= cfg["close_prob_guard"]) & br_s
            if np.any(w_add):
                ws = ws | w_add
                wt_out[sl] = ws
                seg[sl][w_add] = np.where(
                    pt_s[w_add] >= thr_tc,
                    np.where(pe_s[w_add] >= thr_et, 3, 1),
                    2,
                ).astype(np.uint8)
                close_wt_v = int(np.count_nonzero(w_add))

            tc_s = (seg[sl] == 1) | (seg[sl] == 3)
            t_cl = binary_closing(tc_s, structure=STRUCT_6, iterations=1)
            t_add = t_cl & (~tc_s) & ws & (pt_s >= cfg["close_prob_guard"])
            if np.any(t_add):
                seg[sl][t_add] = np.where(pe_s[t_add] >= thr_et, 3, 1).astype(np.uint8)
                close_tc_v = int(np.count_nonzero(t_add))

        for hsl, hmask, hvol in find_enclosed_holes(wt_out, max_vox=cfg["max_wt_hole_vox"]):
            s_sub = seg[hsl]
            rim = dilate_n(hmask, STRUCT_6, 1) & (~hmask)
            if not np.any(rim) or float(np.max(p_wt[hsl][rim])) < cfg["hole_parent_pw_max"]:
                continue
            maj = rim_majority_label(s_sub, hmask, (2, 1, 3))
            if hvol > cfg["hole_prob_check_min_vox"] and maj == 2 and float(np.mean(p_wt[hsl][hmask])) < cfg["hole_large_pw_mean"]:
                continue
            wt_out[hsl][hmask] = True
            pe_h = p_et[hsl][hmask]
            pt_h = p_tc[hsl][hmask]
            ze_h = z_enh[hsl][hmask]
            if maj == 3:
                s_sub[hmask] = np.where((pe_h >= 0.35) | (ze_h >= 1.5), 3, 1).astype(np.uint8)
            elif maj == 1:
                s_sub[hmask] = np.where((pe_h >= thr_et) & (ze_h >= 1.2), 3, 1).astype(np.uint8)
            else:
                s_sub[hmask] = np.where(pt_h >= thr_tc, np.where(pe_h >= thr_et, 3, 1), 2).astype(np.uint8)
            wt_hole_v += hvol

        cleaned = remove_salt_pepper(seg, p_et=p_et, sp_keep_pet=cfg["sp_keep_pet"])
        sp_v = int(np.count_nonzero(cleaned != seg))
        seg = cleaned

    wt_f = seg > 0
    tc_f = ((seg == 1) | (seg == 3)) & wt_f
    et_f = (seg == 3) & tc_f
    out = np.zeros(shape, dtype=np.uint8)
    out[wt_f] = 2
    out[tc_f] = 1
    out[et_f] = 3

    stats = {
        "n_trusted": int(sum(1 for r in recs if r["g1_status"] == "trusted" and not r["promoted_by_u2"])),
        "n_doubtful": int(sum(1 for r in recs if r["g1_status"] == "doubtful")),
        "n_suppressed": int(sum(1 for r in recs if r["g1_status"] == "suppressed")),
        "n_promoted": int(g2["n_promoted"]),
        "fallback_no_trusted": int(g1["fallback_no_trusted"]),
        "underseg_flag": int(g1["underseg_flag"]),
        "wt_expand_vox": int(wt_expand_v),
        "rescued_c": int(rescued_c),
        "rescued_v": int(rescued_v),
        "tc_hole_v": int(g2["tc_hole_v"]),
        "wt_hole_v": int(wt_hole_v),
        "close_wt_v": int(close_wt_v),
        "close_tc_v": int(close_tc_v),
        "sp_v": int(sp_v),
    }
    return out, stats


def run_stage_from_probs(img, p_wt, p_tc, p_et, finfo, ctx, cfg, tw, tt, te, flags, gt_et_vox=-1):
    if not flags["g1"]:
        wt = p_wt >= tw
        tc = (p_tc >= tt) & wt
        et = (p_et >= te) & tc
        out = np.zeros(wt.shape, dtype=np.uint8)
        out[wt] = 2
        out[tc] = 1
        out[et] = 3
        return out, {"n_trusted": 0, "n_doubtful": 0, "n_suppressed": 0, "n_promoted": 0, "fallback_no_trusted": 0, "underseg_flag": 0, "wt_expand_vox": 0, "rescued_c": 0, "rescued_v": 0}, None

    g1 = gate1_wt_to_u2(p_wt, finfo["wt_agree"], finfo["wt_std"], ctx, cfg, tw)

    if not flags["g2"]:
        wt = g1["trusted_mask"] | g1["doubtful_mask"]
        tc = (p_tc >= tt) & wt
        et = (p_et >= te) & tc
        out = np.zeros(wt.shape, dtype=np.uint8)
        out[wt] = 2
        out[tc] = 1
        out[et] = 3
        return out, {"n_trusted": int(sum(r["g1_status"] == "trusted" for r in g1["recs"])), "n_doubtful": int(sum(r["g1_status"] == "doubtful" for r in g1["recs"])), "n_suppressed": int(sum(r["g1_status"] == "suppressed" for r in g1["recs"])), "n_promoted": 0, "fallback_no_trusted": g1["fallback_no_trusted"], "underseg_flag": g1["underseg_flag"], "wt_expand_vox": 0, "rescued_c": 0, "rescued_v": 0}, {"g1": g1, "g2": None, "g3": None}

    g2 = gate2_tc_to_u3(p_tc, finfo["tc_agree"], finfo["tc_std"], g1, ctx, cfg, tt, tw, raw_p_wt=p_wt)

    if not flags["g3"]:
        wt = g2["trusted_mask"] | g2["doubtful_mask"] | g2["tc_expand_wt"]
        tc = g2["tc_mask"] & wt
        et = (p_et >= te) & tc
        out = np.zeros(wt.shape, dtype=np.uint8)
        out[wt] = 2
        out[tc] = 1
        out[et] = 3
        return out, {"n_trusted": int(sum(r["g1_status"] == "trusted" for r in g1["recs"])), "n_doubtful": int(sum(r["g1_status"] == "doubtful" for r in g1["recs"])), "n_suppressed": int(sum(r["g1_status"] == "suppressed" for r in g1["recs"])), "n_promoted": g2["n_promoted"], "fallback_no_trusted": g1["fallback_no_trusted"], "underseg_flag": g1["underseg_flag"], "wt_expand_vox": 0, "rescued_c": 0, "rescued_v": 0}, {"g1": g1, "g2": g2, "g3": None}

    g3 = gate3_et_to_out(p_et, finfo["et_agree"], finfo["et_std"], g2["tc_mask"], g1, ctx, cfg, te, gt_et_vox=gt_et_vox)
    out, st = assemble_final(
        g1, g2, g3, p_wt, p_tc, p_et, ctx, cfg, tw, tt, te,
        use_fa=flags["fa"], use_clean=flags["clean"], use_rescue=flags["rescue"],
    )
    return out, st, {"g1": g1, "g2": g2, "g3": g3}


def unpack_stage_output(res, thr):
    if isinstance(res, tuple):
        mean_p = np.asarray(res[0], dtype=np.float32)
        folds = res[1]
        if folds is not None:
            ag, sd = fold_stats_from_stack(folds, thr)
            return mean_p, ag, sd
        return mean_p, None, None
    return np.asarray(res, dtype=np.float32), None, None


def run_gated_cascade_case(img, u1_fn, u2_fn, u3_fn, cfg=None, thr_wt=0.50, thr_tc=0.50, thr_et=0.50):
    c = CFG if cfg is None else cfg
    p_wt, wt_ag, wt_sd = unpack_stage_output(u1_fn(img), thr_wt)
    ctx = build_brain_context(img, p_wt, c, thr_wt)

    g1 = gate1_wt_to_u2(p_wt, wt_ag, wt_sd, ctx, c, thr_wt)
    p_tc, tc_ag, tc_sd = unpack_stage_output(u2_fn(img, g1["p_wt_u2"]), thr_tc)

    g2 = gate2_tc_to_u3(p_tc, tc_ag, tc_sd, g1, ctx, c, thr_tc, thr_wt, raw_p_wt=p_wt)
    u3_cond = {"p_wt": g2["p_wt_u3"], "p_tc": g2["p_tc_u3"], "mode": c.get("u3_in", "joint")}
    p_et, et_ag, et_sd = unpack_stage_output(u3_fn(img, u3_cond), thr_et)

    g3 = gate3_et_to_out(p_et, et_ag, et_sd, g2["tc_mask"], g1, ctx, c, thr_et)
    seg, stats = assemble_final(g1, g2, g3, p_wt, p_tc, p_et, ctx, c, thr_wt, thr_tc, thr_et, use_fa=True, use_clean=True, use_rescue=True)
    return seg, stats, {"p_wt": p_wt, "p_tc": p_tc, "p_et": p_et, "g1": g1, "g2": g2, "g3": g3}


def binary_dice(pred, gt):
    pv = int(np.count_nonzero(pred))
    gv = int(np.count_nonzero(gt))
    if pv == 0 and gv == 0:
        return 1.0
    if pv == 0 or gv == 0:
        return 0.0
    return float((2.0 * int(np.count_nonzero(pred & gt))) / (pv + gv))


def cond_dice_score(tag, pred, parent_gt, gt):
    if tag == "both_empty":
        return 1.0
    if tag in ("fp_empty", "fn_empty"):
        return 0.0
    return binary_dice(pred & parent_gt, gt)


def region_dice_hd95(pred, gt):
    pv = int(np.count_nonzero(pred))
    gv = int(np.count_nonzero(gt))
    if pv == 0 and gv == 0:
        return 1.0, 0.0, "both_empty", pv, gv
    if pv == 0:
        return 0.0, 373.13, "fn_empty", pv, gv
    if gv == 0:
        return 0.0, 373.13, "fp_empty", pv, gv
    dice = (2.0 * int(np.count_nonzero(pred & gt))) / (pv + gv)
    p_s = pred & (~erode_n(pred, STRUCT_6, 1, border_value=0))
    g_s = gt & (~erode_n(gt, STRUCT_6, 1, border_value=0))
    pp = np.argwhere(p_s).astype(np.float32)
    gp = np.argwhere(g_s).astype(np.float32)
    if len(pp) == 0 or len(gp) == 0:
        hd95 = 373.13
    else:
        hd95 = float(max(np.percentile(cKDTree(gp).query(pp)[0], 95), np.percentile(cKDTree(pp).query(gp)[0], 95)))
    return float(dice), hd95, "both_pos", pv, gv


def rubric(dice, hd95):
    return 0.70 * (dice * 100.0) + 0.30 * float(np.clip(100.0 - hd95, 0.0, 100.0))


def combo_score(dice, hd95):
    return 0.50 * (dice * 100.0 + 100.0 * (1.0 - float(np.clip(hd95, 0.0, 373.13)) / 373.13))


def eval_case(pred, gt, raw_et_out_tc=0, raw_tc_out_wt=0):
    wt_p, wt_g = pred > 0, gt > 0
    tc_p, tc_g = (pred == 1) | (pred == 3), (gt == 1) | (gt == 3)
    et_p, et_g = pred == 3, gt == 3
    nc_p, nc_g = pred == 1, gt == 1

    wt_d, wt_h, wt_tag, wt_pv, wt_gv = region_dice_hd95(wt_p, wt_g)
    tc_d, tc_h, tc_tag, tc_pv, tc_gv = region_dice_hd95(tc_p, tc_g)
    et_d, et_h, et_tag, et_pv, et_gv = region_dice_hd95(et_p, et_g)
    nc_d, nc_h, nc_tag, nc_pv, nc_gv = region_dice_hd95(nc_p, nc_g)

    wt_r = rubric(wt_d, wt_h)
    tc_r = rubric(tc_d, tc_h)
    et_r = rubric(et_d, et_h)
    nc_r = rubric(nc_d, nc_h)
    pts_65 = 0.20 * wt_r + 0.20 * tc_r + 0.25 * et_r

    g_cc, ng = cc_label(wt_g, structure=STRUCT_26)
    det = 0
    if ng > 0:
        for k in range(1, ng + 1):
            if np.any(wt_p & (g_cc == k)):
                det += 1
        sens = det / float(ng)
    else:
        sens = 1.0 if not np.any(wt_p) else 0.0

    p_cc, np_c = cc_label(wt_p, structure=STRUCT_26)
    fp_c, fp_v = 0, 0
    if np_c > 0:
        psz = np.bincount(p_cc.ravel(), minlength=np_c + 1)
        for k in range(1, np_c + 1):
            if not np.any(wt_g & (p_cc == k)):
                fp_c += 1
                fp_v += int(psz[k])

    fp_vol_cm3 = fp_v / 1000.0
    sens_pts = 10.0 * sens
    fp_pts = float(np.clip(10.0 - fp_vol_cm3, 0.0, 10.0))
    return dict(
        pts_65=pts_65, pts_20=sens_pts + fp_pts, pts_85=pts_65 + sens_pts + fp_pts,
        wt_dice=wt_d, wt_hd95=wt_h, wt_rubric=wt_r, wt_combo=combo_score(wt_d, wt_h), wt_tag=wt_tag, wt_gt=wt_gv, wt_pred=wt_pv,
        tc_dice=tc_d, tc_cond_dice=cond_dice_score(tc_tag, tc_p, wt_g, tc_g), tc_hd95=tc_h, tc_rubric=tc_r, tc_combo=combo_score(tc_d, tc_h), tc_tag=tc_tag, tc_gt=tc_gv, tc_pred=tc_pv,
        et_dice=et_d, et_cond_dice=cond_dice_score(et_tag, et_p, tc_g, et_g), et_hd95=et_h, et_rubric=et_r, et_combo=combo_score(et_d, et_h), et_tag=et_tag, et_gt=et_gv, et_pred=et_pv,
        ncr_dice=nc_d, ncr_hd95=nc_h, ncr_rubric=nc_r, ncr_tag=nc_tag, ncr_gt=nc_gv, ncr_pred=nc_pv,
        gt_lesions=int(ng), det_lesions=int(det), wt_empty_gt=int(ng == 0), lesion_sens=float(sens), sens_pts_10=float(sens_pts),
        pred_wt_comps=int(np_c), fp_wt_comps=int(fp_c), fp_vox=int(fp_v), fp_vol_cm3=float(fp_vol_cm3), fp_pts_10=float(fp_pts),
        nest_et_out_tc=int(np.count_nonzero(et_p & (~tc_p))), nest_tc_out_wt=int(np.count_nonzero(tc_p & (~wt_p))),
        raw_et_out_tc=int(raw_et_out_tc), raw_tc_out_wt=int(raw_tc_out_wt),
    )


def load_rows_csv(path):
    rows = []
    scols = {"case_id", "wt_tag", "tc_tag", "et_tag", "ncr_tag"}
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            rec = {}
            for k, v in row.items():
                if k in scols:
                    rec[k] = v
                elif v == "" or v is None:
                    rec[k] = np.nan
                else:
                    try:
                        rec[k] = float(v)
                    except ValueError:
                        rec[k] = v
            rows.append(rec)
    return rows


def save_rows_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def find_existing_file(paths):
    for p in paths:
        if p and os.path.isfile(p):
            return p
    return None


def agg_metrics(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for reg in ("wt", "tc", "et", "ncr"):
        d = np.array([float(r[f"{reg}_dice"]) for r in rows], dtype=np.float64)
        h = np.array([float(r[f"{reg}_hd95"]) for r in rows], dtype=np.float64)
        rb = np.array([float(r[f"{reg}_rubric"]) for r in rows], dtype=np.float64)
        cd = (
            np.array([float(r.get(f"{reg}_cond_dice", np.nan)) for r in rows], dtype=np.float64)
            if reg in ("tc", "et")
            else np.array([np.nan], dtype=np.float64)
        )
        cb = (
            np.array([float(r[f"{reg}_combo"]) for r in rows], dtype=np.float64)
            if reg in ("wt", "tc", "et")
            else np.array([np.nan], dtype=np.float64)
        )
        tags = {"both_pos": 0, "both_empty": 0, "fp_empty": 0, "fn_empty": 0}
        for r in rows:
            t = r.get(f"{reg}_tag", "")
            if t in tags:
                tags[t] += 1
        out[reg] = {
            "dice": float(np.mean(d)),
            "cond_dice": float(np.nanmean(cd)) if np.any(np.isfinite(cd)) else float("nan"),
            "hd95": float(np.mean(h)),
            "rubric": float(np.mean(rb)),
            "med": float(np.median(rb)),
            "p10": float(np.percentile(rb, 10)),
            "combo": float(np.nanmean(cb)) if np.any(np.isfinite(cb)) else float("nan"),
            "tags": tags,
        }
    p85 = np.array([float(r["pts_85"]) for r in rows], dtype=np.float64)
    p65 = np.array([float(r["pts_65"]) for r in rows], dtype=np.float64)
    sp = np.array([float(r["sens_pts_10"]) for r in rows], dtype=np.float64)
    fp = np.array([float(r["fp_pts_10"]) for r in rows], dtype=np.float64)
    fv = np.array([float(r["fp_vol_cm3"]) for r in rows], dtype=np.float64)
    fc = np.array([float(r["fp_wt_comps"]) for r in rows], dtype=np.float64)
    ms = np.array([float(r["lesion_sens"]) for r in rows], dtype=np.float64)

    out["wt_pts"] = 0.20 * out["wt"]["rubric"]
    out["tc_pts"] = 0.20 * out["tc"]["rubric"]
    out["et_pts"] = 0.25 * out["et"]["rubric"]
    out["pts_65"] = float(np.mean(p65))
    out["sens_pts"] = float(np.mean(sp))
    out["fp_pts"] = float(np.mean(fp))
    out["pts_20"] = out["sens_pts"] + out["fp_pts"]
    out["pts_85"] = float(np.mean(p85))
    out["med_85"] = float(np.median(p85))
    out["p10_85"] = float(np.percentile(p85, 10))
    out["p90_85"] = float(np.percentile(p85, 90))
    out["min_85"] = float(np.min(p85))
    out["max_85"] = float(np.max(p85))
    out["std_85"] = float(np.std(p85))
    out["det_lesions"] = int(sum(int(round(float(r["det_lesions"]))) for r in rows))
    out["gt_lesions"] = int(sum(int(round(float(r["gt_lesions"]))) for r in rows))
    out["lesion_sens"] = float(out["det_lesions"] / out["gt_lesions"]) if out["gt_lesions"] > 0 else 1.0
    out["macro_sens"] = float(np.mean(ms))
    out["fp_vol_cm3"] = float(np.mean(fv))
    out["fp_vol_med"] = float(np.median(fv))
    out["fp_vol_sum"] = float(np.sum(fv))
    out["fp_comps"] = float(np.mean(fc))
    out["fp_comps_sum"] = int(np.sum(fc))
    out["fp_zero_cases"] = int(np.sum(fc == 0))
    out["n_empty_gt"] = int(sum(int(round(float(r.get("wt_empty_gt", 0)))) for r in rows))
    out["nest_et_out_tc"] = int(sum(int(round(float(r.get("nest_et_out_tc", 0)))) for r in rows))
    out["nest_tc_out_wt"] = int(sum(int(round(float(r.get("nest_tc_out_wt", 0)))) for r in rows))
    out["raw_et_out_tc"] = int(sum(int(round(float(r.get("raw_et_out_tc", 0)))) for r in rows))
    out["raw_tc_out_wt"] = int(sum(int(round(float(r.get("raw_tc_out_wt", 0)))) for r in rows))
    return out


def align_float_to_slice(arr, target_shape, sl):
    if arr is None or sl is None:
        return arr
    out = np.zeros(target_shape, dtype=np.float32)
    out[sl] = np.asarray(arr, dtype=np.float32)
    return out


def load_nii_ref(path):
    if HAS_NIB and path and (path.endswith(".nii") or path.endswith(".nii.gz")):
        try:
            ref = nib.load(path)
            return ref.affine.copy(), ref.header.copy()
        except Exception:
            pass
    return np.eye(4, dtype=np.float32), None


def save_case_artifacts(cid, pred, arts, stage_dir_map, cfg, ref_path=None):
    if cfg.get("save_masks"):
        np.savez_compressed(
            os.path.join(stage_dir_map["masks"], f"{cid}.npz"),
            seg=pred.astype(np.uint8),
        )
    if cfg.get("save_nii") and HAS_NIB:
        affine, header = load_nii_ref(ref_path)
        nii_img = nib.Nifti1Image(pred.astype(np.uint8), affine, header=header)
        nib.save(nii_img, os.path.join(stage_dir_map["nii"], f"{cid}.nii.gz"))
    if cfg.get("save_soft_maps") and arts is not None:
        payload = {}
        if arts.get("g1") is not None and "p_wt_u2" in arts["g1"]:
            payload["p_wt_u2"] = np.asarray(arts["g1"]["p_wt_u2"], dtype=np.float32)
        if arts.get("g2") is not None:
            payload["p_wt_u3"] = np.asarray(arts["g2"]["p_wt_u3"], dtype=np.float32)
            payload["p_tc_u3"] = np.asarray(arts["g2"]["p_tc_u3"], dtype=np.float32)
        if payload:
            np.savez_compressed(os.path.join(stage_dir_map["soft"], f"{cid}.npz"), **payload)


def run_all_stages_cached(p_wt, p_tc, p_et, finfo, ctx, cfg, tw, tt, te, gt_et_vox=-1):
    """Run all STAGES while computing gate1, gate2, and gate3 at most once per case."""
    results = {}
    cache = {"g1": None, "g2": None, "g3": None}

    for stage_name, flags in STAGES:
        if not flags["g1"]:
            wt = p_wt >= tw
            tc = (p_tc >= tt) & wt
            et = (p_et >= te) & tc
            out = np.zeros(wt.shape, dtype=np.uint8)
            out[wt] = 2
            out[tc] = 1
            out[et] = 3
            st = {
                "n_trusted": 0, "n_doubtful": 0, "n_suppressed": 0, "n_promoted": 0,
                "fallback_no_trusted": 0, "underseg_flag": 0, "wt_expand_vox": 0,
                "rescued_c": 0, "rescued_v": 0,
            }
            results[stage_name] = (out, st, None, None)
            continue

        if cache["g1"] is None:
            cache["g1"] = gate1_wt_to_u2(p_wt, finfo["wt_agree"], finfo["wt_std"], ctx, cfg, tw)
        g1 = cache["g1"]

        if not flags["g2"]:
            wt = g1["trusted_mask"] | g1["doubtful_mask"]
            tc = (p_tc >= tt) & wt
            et = (p_et >= te) & tc
            out = np.zeros(wt.shape, dtype=np.uint8)
            out[wt] = 2
            out[tc] = 1
            out[et] = 3
            st = {
                "n_trusted": int(sum(r["g1_status"] == "trusted" for r in g1["recs"])),
                "n_doubtful": int(sum(r["g1_status"] == "doubtful" for r in g1["recs"])),
                "n_suppressed": int(sum(r["g1_status"] == "suppressed" for r in g1["recs"])),
                "n_promoted": 0,
                "fallback_no_trusted": int(g1["fallback_no_trusted"]),
                "underseg_flag": int(g1["underseg_flag"]),
                "wt_expand_vox": 0, "rescued_c": 0, "rescued_v": 0,
            }
            snap = [dict(r) for r in g1["recs"]]
            results[stage_name] = (out, st, {"g1": g1, "g2": None, "g3": None}, snap)
            continue

        if cache["g2"] is None:
            cache["g2"] = gate2_tc_to_u3(p_tc, finfo["tc_agree"], finfo["tc_std"], g1, ctx, cfg, tt, tw, raw_p_wt=p_wt)
        g2 = cache["g2"]

        if not flags["g3"]:
            wt = g2["trusted_mask"] | g2["doubtful_mask"] | g2["tc_expand_wt"]
            tc = g2["tc_mask"] & wt
            et = (p_et >= te) & tc
            out = np.zeros(wt.shape, dtype=np.uint8)
            out[wt] = 2
            out[tc] = 1
            out[et] = 3
            st = {
                "n_trusted": int(sum(r["g1_status"] == "trusted" and not r["promoted_by_u2"] for r in g1["recs"])),
                "n_doubtful": int(sum(r["g1_status"] == "doubtful" for r in g1["recs"])),
                "n_suppressed": int(sum(r["g1_status"] == "suppressed" for r in g1["recs"])),
                "n_promoted": int(g2["n_promoted"]),
                "fallback_no_trusted": int(g1["fallback_no_trusted"]),
                "underseg_flag": int(g1["underseg_flag"]),
                "wt_expand_vox": 0, "rescued_c": 0, "rescued_v": 0,
            }
            snap = [dict(r) for r in g1["recs"]]
            results[stage_name] = (out, st, {"g1": g1, "g2": g2, "g3": None}, snap)
            continue

        if cache["g3"] is None:
            cache["g3"] = gate3_et_to_out(p_et, finfo["et_agree"], finfo["et_std"], g2["tc_mask"], g1, ctx, cfg, te, gt_et_vox=gt_et_vox)
        g3 = cache["g3"]

        out, st = assemble_final(
            g1, g2, g3, p_wt, p_tc, p_et, ctx, cfg, tw, tt, te,
            use_fa=flags["fa"], use_clean=flags["clean"], use_rescue=flags["rescue"],
        )
        snap = [dict(r) for r in g1["recs"]]
        results[stage_name] = (out, st, {"g1": g1, "g2": g2, "g3": g3}, snap)

    return results


def build_case_audit_rows(cid, arts, comp_snap, st, gt_in_prob_space):
    c_rows, e_rows, v_row = [], [], None
    if arts is None or arts.get("g1") is None:
        return c_rows, e_rows, v_row
    g1 = arts["g1"]
    g2 = arts.get("g2")
    g3 = arts.get("g3")
    wt_cc = g1["wt_cc"]
    gt_wt = (gt_in_prob_space > 0) if gt_in_prob_space is not None else None

    for r in (comp_snap if comp_snap is not None else g1["recs"]):
        row = {k: r.get(k, "") for k in COMP_AUDIT_COLS}
        row["case_id"] = cid
        if gt_wt is not None:
            cm = wt_cc == r["comp_id"]
            row["is_fp_gt"] = int(not np.any(gt_wt & cm))
        else:
            row["is_fp_gt"] = ""
        c_rows.append(row)

    if g3 is not None:
        for rec in g3.get("audits", []):
            er = {k: rec.get(k, "") for k in ET_AUDIT_COLS}
            er["case_id"] = cid
            e_rows.append(er)

    v_row = {
        "case_id": cid,
        "raw_wt_vox": int(np.count_nonzero(g1["raw_wt"])),
        "n_trusted": int(st.get("n_trusted", 0)),
        "n_doubtful": int(st.get("n_doubtful", 0)),
        "n_suppressed": int(st.get("n_suppressed", 0)),
        "n_promoted": int(st.get("n_promoted", 0)),
        "fallback_no_trusted": int(st.get("fallback_no_trusted", 0)),
        "underseg_flag": int(st.get("underseg_flag", 0)),
        "attached_ext_vox": int(g1.get("attached_ext_vox", 0)),
        "soft_ext_vox": int(g1.get("soft_ext_vox", 0)),
        "nearby_ext_vox": int(g1.get("nearby_ext_vox", 0)),
        "widen_vox": int(np.count_nonzero(g1["widen_mask"])),
        "tc_expand_vox": int(np.count_nonzero(g2["tc_expand_wt"])) if g2 is not None else 0,
        "wt_expand_vox": int(st.get("wt_expand_vox", 0)),
        "rescued_c": int(st.get("rescued_c", 0)),
        "rescued_v": int(st.get("rescued_v", 0)),
        "has_wt_folds": int(g1.get("has_wt_folds", 0)),
        "has_tc_folds": int(g2.get("has_tc_folds", 0)) if g2 is not None else 0,
        "has_et_folds": int(g3.get("has_et_folds", 0)) if g3 is not None else 0,
    }
    return c_rows, e_rows, v_row


def format_leaderboard(agg, stage_name, tw, tt, te, raw_agg=None, valve_rows=None, raw_check_line=None):
    lines = []
    lines.append("=" * 88)
    lines.append(f"POST-PROCESSED CASCADE LEADERBOARD | Stage: {stage_name}")
    lines.append(f"Cases: {agg['n']} | Empty GT: {agg['n_empty_gt']} | Thresholds: WT={tw:.3f}, TC={tt:.3f}, ET={te:.3f}")
    lines.append("=" * 88)
    if raw_agg is not None and raw_agg.get("n", 0) > 0:
        d85 = agg["pts_85"] - raw_agg["pts_85"]
        d65 = agg["pts_65"] - raw_agg["pts_65"]
        d20 = agg["pts_20"] - raw_agg["pts_20"]
        lines.append(
            f"TOTAL pts_85 : {agg['pts_85']:6.2f} ({d85:+6.2f} vs raw) | "
            f"med={agg['med_85']:.2f}, p10={agg['p10_85']:.2f}, p90={agg['p90_85']:.2f}, "
            f"min={agg['min_85']:.2f}, max={agg['max_85']:.2f}, std={agg['std_85']:.2f}"
        )
        lines.append(
            f"  pts_65     : {agg['pts_65']:6.2f} ({d65:+6.2f})   |   "
            f"pts_20 : {agg['pts_20']:6.2f} ({d20:+6.2f}) = "
            f"sens {agg['sens_pts']:.2f} ({agg['sens_pts'] - raw_agg['sens_pts']:+.2f}) + "
            f"fp {agg['fp_pts']:.2f} ({agg['fp_pts'] - raw_agg['fp_pts']:+.2f})"
        )
    else:
        lines.append(
            f"TOTAL pts_85 : {agg['pts_85']:6.2f} | "
            f"med={agg['med_85']:.2f}, p10={agg['p10_85']:.2f}, p90={agg['p90_85']:.2f}, "
            f"min={agg['min_85']:.2f}, max={agg['max_85']:.2f}, std={agg['std_85']:.2f}"
        )
        lines.append(
            f"  pts_65     : {agg['pts_65']:6.2f}   |   "
            f"pts_20 : {agg['pts_20']:6.2f} = sens {agg['sens_pts']:.2f} + fp {agg['fp_pts']:.2f}"
        )

    lines.append("-" * 88)
    lines.append(f"{'Reg':<5} {'Dice':>7} {'CondD':>7} {'HD95':>7} {'Rubric':>8} {'Med':>7} {'P10':>7} {'Combo':>7} {'Pts':>7}  Tags (BP/BE/FP/FN)")
    for reg, pts_key in (("wt", "wt_pts"), ("tc", "tc_pts"), ("et", "et_pts"), ("ncr", None)):
        m = agg[reg]
        t = m["tags"]
        cd_s = f"{m['cond_dice']:.4f}" if np.isfinite(m["cond_dice"]) else "   -  "
        cb_s = f"{m['combo']:.2f}" if np.isfinite(m["combo"]) else "   -  "
        pt_s = f"{agg[pts_key]:.2f}" if pts_key else "   -  "
        lines.append(
            f"{reg.upper():<5} {m['dice']:7.4f} {cd_s:>7} {m['hd95']:7.2f} "
            f"{m['rubric']:8.2f} {m['med']:7.2f} {m['p10']:7.2f} {cb_s:>7} {pt_s:>7}  "
            f"{t['both_pos']}/{t['both_empty']}/{t['fp_empty']}/{t['fn_empty']}"
        )

    lines.append("-" * 88)
    lines.append(
        f"Lesion Sens  : micro={agg['lesion_sens']:.4f} ({agg['det_lesions']}/{agg['gt_lesions']}), "
        f"macro={agg['macro_sens']:.4f}"
    )
    lines.append(
        f"FP Burden    : mean_vol={agg['fp_vol_cm3']:.3f} cm3, med={agg['fp_vol_med']:.3f}, "
        f"total={agg['fp_vol_sum']:.3f} cm3 | comps={agg['fp_comps_sum']} "
        f"(mean {agg['fp_comps']:.2f}/case, zero-FP cases: {agg['fp_zero_cases']}/{agg['n']})"
    )
    lines.append(
        f"Nesting Viol : raw_et_out_tc={agg['raw_et_out_tc']}, raw_tc_out_wt={agg['raw_tc_out_wt']} -> "
        f"out_et_out_tc={agg['nest_et_out_tc']}, out_tc_out_wt={agg['nest_tc_out_wt']}"
    )
    if valve_rows:
        n_v = len(valve_rows)
        n_fb = sum(int(v["fallback_no_trusted"]) for v in valve_rows)
        n_uv = sum(int(v["underseg_flag"]) for v in valve_rows)
        n_pr = sum(int(v["n_promoted"]) for v in valve_rows)
        n_sp = sum(int(v["n_suppressed"]) for v in valve_rows)
        n_rc = sum(int(v["rescued_c"]) for v in valve_rows)
        n_rv = sum(int(v["rescued_v"]) for v in valve_rows)
        lines.append(
            f"Gates/Valves : cases={n_v} | suppressed={n_sp}, promoted={n_pr}, "
            f"no_trusted_fb={n_fb}, underseg_flag={n_uv}, rescued={n_rc} ({n_rv} vox)"
        )
    if raw_check_line:
        lines.append("-" * 88)
        lines.append(raw_check_line)
    lines.append("=" * 88)
    return "\n".join(lines)


def build_ablation_rows(stage_aggs):
    base = stage_aggs.get("0_raw")
    cols = [
        "stage", "n", "pts_85", "d_pts_85", "pts_65", "pts_20",
        "wt_rubric", "tc_rubric", "et_rubric", "ncr_dice",
        "wt_dice", "tc_dice", "et_dice",
        "wt_hd95", "tc_hd95", "et_hd95",
        "lesion_sens", "sens_pts", "fp_pts", "fp_vol_cm3", "fp_comps_sum",
    ]
    rows = []
    for stage_name, _ in STAGES:
        a = stage_aggs.get(stage_name)
        if not a or a.get("n", 0) == 0:
            continue
        rows.append({
            "stage": stage_name,
            "n": a["n"],
            "pts_85": round(a["pts_85"], 4),
            "d_pts_85": round(a["pts_85"] - base["pts_85"], 4) if base else 0.0,
            "pts_65": round(a["pts_65"], 4),
            "pts_20": round(a["pts_20"], 4),
            "wt_rubric": round(a["wt"]["rubric"], 4),
            "tc_rubric": round(a["tc"]["rubric"], 4),
            "et_rubric": round(a["et"]["rubric"], 4),
            "ncr_dice": round(a["ncr"]["dice"], 5),
            "wt_dice": round(a["wt"]["dice"], 5),
            "tc_dice": round(a["tc"]["dice"], 5),
            "et_dice": round(a["et"]["dice"], 5),
            "wt_hd95": round(a["wt"]["hd95"], 3),
            "tc_hd95": round(a["tc"]["hd95"], 3),
            "et_hd95": round(a["et"]["hd95"], 3),
            "lesion_sens": round(a["lesion_sens"], 5),
            "sens_pts": round(a["sens_pts"], 4),
            "fp_pts": round(a["fp_pts"], 4),
            "fp_vol_cm3": round(a["fp_vol_cm3"], 4),
            "fp_comps_sum": a["fp_comps_sum"],
        })
    return cols, rows


def format_ablation_table(ab_rows):
    hdr = (
        f"{'Stage':<21} {'pts_85':>7} {'delta':>7} {'pts_65':>7} {'pts_20':>7} "
        f"{'WT_R':>6} {'TC_R':>6} {'ET_R':>6} {'Sens':>6} {'FP_cm3':>7} {'FP_c':>5}"
    )
    lines = [hdr, "-" * len(hdr)]
    for r in ab_rows:
        lines.append(
            f"{r['stage']:<21} {r['pts_85']:7.2f} {r['d_pts_85']:+7.2f} {r['pts_65']:7.2f} {r['pts_20']:7.2f} "
            f"{r['wt_rubric']:6.2f} {r['tc_rubric']:6.2f} {r['et_rubric']:6.2f} "
            f"{r['lesion_sens']*100:5.1f}% {r['fp_vol_cm3']:7.3f} {r['fp_comps_sum']:5d}"
        )
    return "\n".join(lines)


def verify_against_raw_csv(raw_eval_rows, cfg):
    csv_path = find_existing_file(cfg.get("raw_csv_candidates", []))
    if not csv_path or not raw_eval_rows:
        lb_path = find_existing_file(cfg.get("raw_leaderboard_candidates", []))
        return f"Raw leaderboard found (no CSV): {lb_path}" if lb_path else None
    ref_rows = load_rows_csv(csv_path)
    ref_map = {str(r["case_id"]): r for r in ref_rows if "case_id" in r}
    eval_map = {str(r["case_id"]): r for r in raw_eval_rows if "case_id" in r}
    common = sorted(set(ref_map.keys()) & set(eval_map.keys()))
    if not common:
        return f"Raw CSV check ({csv_path}): 0 overlapping case_ids."
    diffs_85 = []
    for c_id in common:
        try:
            rv = float(ref_map[c_id].get("pts_85", np.nan))
            ev = float(eval_map[c_id]["pts_85"])
            if np.isfinite(rv) and np.isfinite(ev):
                diffs_85.append(ev - rv)
        except (TypeError, ValueError):
            continue
    if not diffs_85:
        return f"Raw CSV check ({csv_path}): no valid pts_85 entries."
    return (
        f"Raw CSV check ({csv_path}): matched={len(diffs_85)} cases | "
        f"mean(0_raw - ref) pts_85={np.mean(diffs_85):+.4f}, max|diff|={np.max(np.abs(diffs_85)):.4f}"
    )


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG_AX)
    ax.grid(True, color=GRID_C, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_color(GRID_C)
    ax.tick_params(colors=MUTED_C, labelsize=8.5)
    if title:
        ax.set_title(title, color=TXT_C, fontsize=10.5, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=MUTED_C, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED_C, fontsize=9)


def _boxplot_compat(ax, data, labels, **kwargs):
    import inspect
    kw = "tick_labels" if "tick_labels" in inspect.signature(ax.boxplot).parameters else "labels"
    kwargs[kw] = labels
    return ax.boxplot(data, **kwargs)


def make_diagnostic_plots(stage_rows, stage_aggs, comp_rows, et_rows, valve_rows, save_stage, plot_dir, dpi=150):
    os.makedirs(plot_dir, exist_ok=True)
    stage_names = [s for s, _ in STAGES if stage_aggs.get(s, {}).get("n", 0) > 0]
    short_names = [s.split("_", 1)[0] + ":" + s.split("_", 1)[1][:7] if "_" in s else s for s in stage_names]
    raw_rows = stage_rows.get("0_raw", [])
    fin_rows = stage_rows.get(save_stage, [])

    # Figure 1: Stage ablation overview
    if stage_names:
        fig = plt.figure(figsize=(14, 9), facecolor=BG_FIG)
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)
        x = np.arange(len(stage_names))

        ax0 = fig.add_subplot(gs[0, 0])
        p65 = np.array([stage_aggs[s]["pts_65"] for s in stage_names])
        sp = np.array([stage_aggs[s]["sens_pts"] for s in stage_names])
        fp = np.array([stage_aggs[s]["fp_pts"] for s in stage_names])
        tot = p65 + sp + fp
        ax0.bar(x, p65, color=PURP, width=0.58, label="Region (65)")
        ax0.bar(x, sp, bottom=p65, color=CYAN, width=0.58, label="Sens (10)")
        ax0.bar(x, fp, bottom=p65 + sp, color=GREEN, width=0.58, label="FP (10)")
        for xi, tv in zip(x, tot):
            ax0.text(xi, tv + 0.8, f"{tv:.2f}", ha="center", va="bottom", color=TXT_C, fontsize=8)
        ax0.set_xticks(x)
        ax0.set_xticklabels(short_names, rotation=20, ha="right")
        ax0.set_ylim(0, min(100.0, max(float(np.max(tot)) + 10.0, 88.0)))
        _style_ax(ax0, "Total Score Breakdown Across Stages", ylabel="Points (out of 85)")
        ax0.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8, loc="lower right")

        ax1 = fig.add_subplot(gs[0, 1])
        for reg, col, lbl in (("wt", SKY, "WT"), ("tc", PURP, "TC"), ("et", PINK, "ET"), ("ncr", AMBER, "NCR")):
            vals = [stage_aggs[s][reg]["rubric"] for s in stage_names]
            ax1.plot(x, vals, marker="o", color=col, linewidth=2.0, markersize=5, label=lbl)
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_names, rotation=20, ha="right")
        _style_ax(ax1, "Region Rubric Scores by Stage", ylabel="Rubric Score (0-100)")
        ax1.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8)

        ax2 = fig.add_subplot(gs[1, 0])
        sens_v = [100.0 * stage_aggs[s]["lesion_sens"] for s in stage_names]
        fp_vol = [stage_aggs[s]["fp_vol_cm3"] for s in stage_names]
        l1 = ax2.plot(x, sens_v, marker="s", color=CYAN, linewidth=2.0, label="Lesion Sens (%)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_names, rotation=20, ha="right")
        _style_ax(ax2, "Lesion Sensitivity vs Mean FP Volume", ylabel="Lesion Sens (%)")
        ax2_r = ax2.twinx()
        for sp_side in ("top", "bottom", "left", "right"):
            ax2_r.spines[sp_side].set_color(GRID_C)
        ax2_r.tick_params(colors=CORAL, labelsize=8.5)
        ax2_r.set_ylabel("Mean FP Vol (cm3)", color=CORAL, fontsize=9)
        l2 = ax2_r.plot(x, fp_vol, marker="^", linestyle="--", color=CORAL, linewidth=2.0, label="Mean FP Vol (cm3)")
        lines = l1 + l2
        ax2.legend(lines, [ln.get_label() for ln in lines], facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8)

        ax3 = fig.add_subplot(gs[1, 1])
        rmap = {r["case_id"]: float(r["pts_85"]) for r in raw_rows}
        fmap = {r["case_id"]: float(r["pts_85"]) for r in fin_rows}
        common = sorted(set(rmap.keys()) & set(fmap.keys()))
        if common:
            deltas = np.sort(np.array([fmap[c] - rmap[c] for c in common], dtype=np.float64))
            colors = [GREEN if d >= 0 else CORAL for d in deltas]
            ax3.bar(np.arange(len(deltas)), deltas, color=colors, width=0.9)
            ax3.axhline(0.0, color=MUTED_C, linewidth=0.9)
            ax3.axhline(float(np.mean(deltas)), color=AMBER, linestyle="--", linewidth=1.2, label=f"mean={np.mean(deltas):+.2f}")
            ax3.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8)
        _style_ax(ax3, f"Sorted Per-Case pts_85 Delta ({save_stage} - 0_raw)", xlabel="Case (sorted)", ylabel="Delta pts_85")

        fig.suptitle("Gated Cascade Post-Processing — Stage Ablation", color=TXT_C, fontsize=13, fontweight="bold", y=0.98)
        fig.savefig(os.path.join(plot_dir, "fig1_stage_ablation.png"), dpi=dpi, facecolor=BG_FIG, bbox_inches="tight")
        plt.close(fig)

    # Figure 2: Case distributions (0_raw vs save_stage)
    rmap_full = {r["case_id"]: r for r in raw_rows}
    fmap_full = {r["case_id"]: r for r in fin_rows}
    common = sorted(set(rmap_full.keys()) & set(fmap_full.keys()))
    if common:
        fig = plt.figure(figsize=(14, 9), facecolor=BG_FIG)
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)
        rv = np.array([float(rmap_full[c]["pts_85"]) for c in common])
        fv = np.array([float(fmap_full[c]["pts_85"]) for c in common])
        dv = fv - rv

        ax0 = fig.add_subplot(gs[0, 0])
        cols = [GREEN if d > 1e-6 else (CORAL if d < -1e-6 else MUTED_C) for d in dv]
        ax0.scatter(rv, fv, c=cols, s=28, alpha=0.85, edgecolors="none")
        lo = min(float(np.min(rv)), float(np.min(fv)), 0.0)
        hi = max(float(np.max(rv)), float(np.max(fv)), 85.0)
        ax0.plot([lo, hi], [lo, hi], color=MUTED_C, linestyle="--", linewidth=1.0)
        order = np.argsort(dv)
        annot_idx = sorted(set(order[:3].tolist() + order[-3:].tolist()))
        for idx in annot_idx:
            ax0.annotate(
                common[idx],
                (rv[idx], fv[idx]),
                textcoords="offset points",
                xytext=(4, 4),
                color=TXT_C,
                fontsize=6.5,
                alpha=0.9,
            )
        _style_ax(ax0, f"Per-Case pts_85: 0_raw vs {save_stage}", xlabel="0_raw pts_85", ylabel=f"{save_stage} pts_85")

        ax1 = fig.add_subplot(gs[0, 1])
        bins = min(30, max(8, len(dv) // 3))
        ax1.hist(dv, bins=bins, color=SKY, alpha=0.8, edgecolor=BG_FIG)
        ax1.axvline(0.0, color=MUTED_C, linewidth=1.0)
        ax1.axvline(float(np.mean(dv)), color=AMBER, linestyle="--", linewidth=1.4, label=f"mean={np.mean(dv):+.2f}")
        ax1.axvline(float(np.median(dv)), color=PINK, linestyle=":", linewidth=1.4, label=f"med={np.median(dv):+.2f}")
        _style_ax(ax1, "Distribution of pts_85 Deltas", xlabel="Delta pts_85", ylabel="Case Count")
        ax1.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8)

        ax2 = fig.add_subplot(gs[1, 0])
        bp_data, bp_labels, bp_cols = [], [], []
        for reg, col in (("wt", SKY), ("tc", PURP), ("et", PINK), ("ncr", AMBER)):
            bp_data.append([float(rmap_full[c][f"{reg}_rubric"]) for c in common])
            bp_labels.append(f"{reg.upper()}\nraw")
            bp_cols.append(MUTED_C)
            bp_data.append([float(fmap_full[c][f"{reg}_rubric"]) for c in common])
            bp_labels.append(f"{reg.upper()}\nfinal")
            bp_cols.append(col)
        bp = _boxplot_compat(
            ax2, bp_data, bp_labels, patch_artist=True,
            medianprops=dict(color=TXT_C, linewidth=1.3),
            whiskerprops=dict(color=MUTED_C),
            capprops=dict(color=MUTED_C),
            flierprops=dict(marker=".", color=MUTED_C, markersize=3, alpha=0.6),
        )
        for patch, c_fill in zip(bp["boxes"], bp_cols):
            patch.set_facecolor(c_fill)
            patch.set_alpha(0.75)
            patch.set_edgecolor(TXT_C)
        _style_ax(ax2, "Region Rubric Distributions (raw vs final)", ylabel="Rubric Score (0-100)")

        ax3 = fig.add_subplot(gs[1, 1])
        rfp = np.sort([float(rmap_full[c]["fp_vol_cm3"]) for c in common])[::-1]
        ffp = np.sort([float(fmap_full[c]["fp_vol_cm3"]) for c in common])[::-1]
        ax3.plot(np.arange(1, len(rfp) + 1), np.cumsum(rfp), color=CORAL, linewidth=2.0, label=f"0_raw ({np.sum(rfp):.2f} cm3)")
        ax3.plot(np.arange(1, len(ffp) + 1), np.cumsum(ffp), color=GREEN, linewidth=2.0, label=f"{save_stage} ({np.sum(ffp):.2f} cm3)")
        _style_ax(ax3, "Cumulative FP Volume (sorted by case)", xlabel="Case Rank", ylabel="Cumulative FP Vol (cm3)")
        ax3.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=8)

        fig.suptitle(f"Case-Level Comparison: 0_raw vs {save_stage}", color=TXT_C, fontsize=13, fontweight="bold", y=0.98)
        fig.savefig(os.path.join(plot_dir, "fig2_case_distributions.png"), dpi=dpi, facecolor=BG_FIG, bbox_inches="tight")
        plt.close(fig)

    # Figure 3: Gate & safety valve audits
    if comp_rows or et_rows or valve_rows:
        fig = plt.figure(figsize=(15, 4.8), facecolor=BG_FIG)
        gs = GridSpec(1, 3, figure=fig, wspace=0.32)

        ax0 = fig.add_subplot(gs[0, 0])
        if comp_rows:
            reasons = {}
            for r in comp_rows:
                key = str(r.get("final_reason", "unknown"))
                fp_flag = r.get("is_fp_gt", "")
                if key not in reasons:
                    reasons[key] = [0, 0]
                if fp_flag == 1 or fp_flag == "1":
                    reasons[key][1] += 1
                else:
                    reasons[key][0] += 1
            items = sorted(reasons.items(), key=lambda kv: kv[1][0] + kv[1][1], reverse=True)[:10]
            lbls = [k for k, _ in items]
            tp_c = [v[0] for _, v in items]
            fp_c = [v[1] for _, v in items]
            y = np.arange(len(lbls))
            ax0.barh(y, tp_c, color=GREEN, label="GT-overlap (TP)")
            ax0.barh(y, fp_c, left=tp_c, color=CORAL, label="No-GT (FP)")
            ax0.set_yticks(y)
            ax0.set_yticklabels(lbls, fontsize=7.5)
            ax0.invert_yaxis()
            ax0.legend(facecolor=BG_AX, edgecolor=GRID_C, labelcolor=TXT_C, fontsize=7.5)
        _style_ax(ax0, "WT Component Final Decisions", xlabel="Component Count")

        ax1 = fig.add_subplot(gs[0, 1])
        if et_rows:
            e_reasons = {}
            for r in et_rows:
                k = str(r.get("reason", "unknown"))
                e_reasons[k] = e_reasons.get(k, 0) + 1
            items = sorted(e_reasons.items(), key=lambda kv: kv[1], reverse=True)[:10]
            lbls = [k for k, _ in items]
            cnts = [v for _, v in items]
            y = np.arange(len(lbls))
            ax1.barh(y, cnts, color=PURP)
            ax1.set_yticks(y)
            ax1.set_yticklabels(lbls, fontsize=7.5)
            ax1.invert_yaxis()
        _style_ax(ax1, "Gate 3 ET Component Reasons", xlabel="Component Count")

        ax2 = fig.add_subplot(gs[0, 2])
        if valve_rows:
            metrics = [
                ("Suppressed\ncomps", sum(int(v["n_suppressed"]) for v in valve_rows), CORAL),
                ("Promoted\nU2 comps", sum(int(v["n_promoted"]) for v in valve_rows), CYAN),
                ("No-trusted\nfallback", sum(int(v["fallback_no_trusted"]) for v in valve_rows), AMBER),
                ("Underseg\nflagged", sum(int(v["underseg_flag"]) for v in valve_rows), PINK),
                ("Rescued\nWT comps", sum(int(v["rescued_c"]) for v in valve_rows), GREEN),
            ]
            max_y = max(m[1] for m in metrics)
            xv = np.arange(len(metrics))
            ax2.bar(xv, [m[1] for m in metrics], color=[m[2] for m in metrics], width=0.6)
            for xi, m in zip(xv, metrics):
                ax2.text(xi, m[1] + max(0.2, 0.02 * max_y), str(m[1]), ha="center", va="bottom", color=TXT_C, fontsize=8.5)
            ax2.set_xticks(xv)
            ax2.set_xticklabels([m[0] for m in metrics], fontsize=7.5)
        _style_ax(ax2, "Cohort Gate & Safety Valve Counts", ylabel="Count")

        fig.suptitle(f"Gate & Safety Valve Diagnostics ({save_stage})", color=TXT_C, fontsize=13, fontweight="bold", y=1.02)
        fig.savefig(os.path.join(plot_dir, "fig3_gate_audits.png"), dpi=dpi, facecolor=BG_FIG, bbox_inches="tight")
        plt.close(fig)


def run_offline_eval(cfg=None):
    c = CFG if cfg is None else cfg
    t0 = time.time()
    tw, tt, te = resolve_thresholds(c)
    out_dir = c["out_dir"]
    save_stage = c.get("save_stage", "5_final_full")
    stages_dir = os.path.join(out_dir, "stages")
    plots_dir = os.path.join(out_dir, "plots")
    stage_dir_map = {
        "masks": os.path.join(out_dir, "masks"),
        "nii": os.path.join(out_dir, "nii"),
        "soft": os.path.join(out_dir, "soft_maps"),
    }
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(stages_dir, exist_ok=True)
    if c.get("save_masks"):
        os.makedirs(stage_dir_map["masks"], exist_ok=True)
    if c.get("save_nii"):
        if HAS_NIB:
            os.makedirs(stage_dir_map["nii"], exist_ok=True)
        else:
            print("[WARN] save_nii=True requested but nibabel is not installed; skipping NIfTI export.")
    if c.get("save_soft_maps"):
        os.makedirs(stage_dir_map["soft"], exist_ok=True)

    probs_dir = c["probs_dir"]
    if not os.path.isdir(probs_dir):
        raise FileNotFoundError(f"probs_dir not found: {probs_dir}")
    prob_files = sorted(glob.glob(os.path.join(probs_dir, "*.npz")))
    if not prob_files:
        raise FileNotFoundError(f"No .npz probability files found in: {probs_dir}")

    img_map = index_paths(c["img_roots"], is_seg=False)
    gt_map = index_paths(c["gt_roots"], is_seg=True)
    meta_map = load_manifest_meta(list(c["img_roots"]) + list(c["gt_roots"]) + [probs_dir])

    print(f"[INFO] Found {len(prob_files)} prob bundles | {len(img_map)} images | {len(gt_map)} GT masks")
    print(f"[INFO] Thresholds: WT={tw:.4f}, TC={tt:.4f}, ET={te:.4f} | save_stage={save_stage}")

    stage_rows = {s: [] for s, _ in STAGES}
    comp_rows, et_rows, valve_rows = [], [], []
    skipped = []
    n_processed = 0
    n_with_gt = 0

    for idx, prob_path in enumerate(prob_files, start=1):
        cid = strip_case_id(prob_path)
        img_path = img_map.get(cid)
        if img_path is None:
            skipped.append((cid, "missing_img"))
            continue

        img = load_vol(img_path, is_seg=False)
        if img.ndim != 4 or img.shape[0] != 4:
            skipped.append((cid, f"bad_img_shape:{tuple(img.shape)}"))
            continue
        img_spatial = tuple(int(x) for x in img.shape[1:])

        pw, pt, pe, finfo = load_prob_bundle(prob_path, cid, c, tw, tt, te)
        if pw.shape != img_spatial:
            _, sl_prob = align_pred_to_shape(np.zeros(pw.shape, dtype=np.uint8), img_spatial, cid, prob_path, img_path, meta_map)
            if sl_prob is None:
                skipped.append((cid, f"prob_img_mismatch:{pw.shape}_vs_{img_spatial}"))
                continue
            pw = align_float_to_slice(pw, img_spatial, sl_prob)
            pt = align_float_to_slice(pt, img_spatial, sl_prob)
            pe = align_float_to_slice(pe, img_spatial, sl_prob)
            for fk in list(finfo.keys()):
                if finfo[fk] is not None and finfo[fk].shape != img_spatial:
                    finfo[fk] = align_float_to_slice(finfo[fk], img_spatial, sl_prob)

        gt_path = gt_map.get(cid)
        gt = load_vol(gt_path, is_seg=True) if gt_path is not None else load_npz_seg(img_path)
        gt_in_prob_space = None
        sl_seg_to_gt = None
        gt_et_vox = -1
        if gt is not None:
            if gt.shape == img_spatial:
                gt_in_prob_space = gt
            else:
                _, sl_seg_to_gt = align_pred_to_shape(np.zeros(img_spatial, dtype=np.uint8), gt.shape, cid, prob_path, img_path, meta_map)
                if sl_seg_to_gt is not None:
                    gt_in_prob_space = gt[sl_seg_to_gt]
                else:
                    skipped.append((cid, f"gt_img_mismatch:{gt.shape}_vs_{img_spatial}"))
                    gt = None
            if gt_in_prob_space is not None:
                gt_et_vox = int(np.count_nonzero(gt_in_prob_space == 3))

        raw_tc_out_wt = int(np.count_nonzero((pt >= tt) & (pw < tw)))
        raw_et_out_tc = int(np.count_nonzero((pe >= te) & (pt < tt)))

        ctx = build_brain_context(img, pw, c, tw)
        stage_outs = run_all_stages_cached(pw, pt, pe, finfo, ctx, c, tw, tt, te, gt_et_vox=gt_et_vox)

        for stage_name, _ in STAGES:
            pred, st, arts, comp_snap = stage_outs[stage_name]
            if gt is not None:
                pred_eval = pred
                if pred.shape != gt.shape and sl_seg_to_gt is not None:
                    pred_eval = np.zeros(gt.shape, dtype=np.uint8)
                    pred_eval[sl_seg_to_gt] = pred
                row = eval_case(pred_eval, gt, raw_et_out_tc=raw_et_out_tc, raw_tc_out_wt=raw_tc_out_wt)
                row["case_id"] = cid
                stage_rows[stage_name].append(row)

            if stage_name == save_stage:
                pred_save = pred
                if gt is not None and pred.shape != gt.shape and sl_seg_to_gt is not None:
                    pred_save = np.zeros(gt.shape, dtype=np.uint8)
                    pred_save[sl_seg_to_gt] = pred
                save_case_artifacts(cid, pred_save, arts, stage_dir_map, c, ref_path=gt_path or img_path)
                if c.get("save_audits"):
                    cr, er, vr = build_case_audit_rows(cid, arts, comp_snap, st, gt_in_prob_space)
                    comp_rows.extend(cr)
                    et_rows.extend(er)
                    if vr is not None:
                        valve_rows.append(vr)

        n_processed += 1
        if gt is not None:
            n_with_gt += 1
        if idx % 25 == 0 or idx == len(prob_files):
            print(f"  [{idx}/{len(prob_files)}] processed={n_processed}, with_gt={n_with_gt}, skipped={len(skipped)}")

    if c.get("save_audits"):
        save_rows_csv(os.path.join(out_dir, "audit_wt_components.csv"), comp_rows, COMP_AUDIT_COLS)
        save_rows_csv(os.path.join(out_dir, "audit_et_components.csv"), et_rows, ET_AUDIT_COLS)
        save_rows_csv(os.path.join(out_dir, "audit_valves.csv"), valve_rows, VALVE_AUDIT_COLS)

    with open(os.path.join(out_dir, "config_used.json"), "w") as f:
        json.dump(
            {"thr_wt": tw, "thr_tc": tt, "thr_et": te, "skipped": skipped, "cfg": c},
            f,
            indent=2,
            default=str,
        )

    stage_aggs = {}
    if n_with_gt > 0:
        for stage_name, _ in STAGES:
            rows = stage_rows[stage_name]
            save_rows_csv(os.path.join(stages_dir, f"{stage_name}_per_case_metrics.csv"), rows, CSV_COLS)
            stage_aggs[stage_name] = agg_metrics(rows)
            if stage_name == save_stage:
                save_rows_csv(os.path.join(out_dir, "per_case_metrics.csv"), rows, CSV_COLS)

        ab_cols, ab_rows = build_ablation_rows(stage_aggs)
        save_rows_csv(os.path.join(out_dir, "ablation_summary.csv"), ab_rows, ab_cols)
        ab_txt = format_ablation_table(ab_rows)
        with open(os.path.join(out_dir, "ablation_summary.txt"), "w") as f:
            f.write(ab_txt + "\n")

        raw_check = verify_against_raw_csv(stage_rows.get("0_raw", []), c)
        final_agg = stage_aggs.get(save_stage)
        raw_agg = stage_aggs.get("0_raw")
        lb_txt = format_leaderboard(
            final_agg, save_stage, tw, tt, te,
            raw_agg=raw_agg,
            valve_rows=valve_rows if c.get("save_audits") else None,
            raw_check_line=raw_check,
        )
        with open(os.path.join(out_dir, "leaderboard.txt"), "w") as f:
            f.write(lb_txt + "\n")

        summary_payload = {
            "thr_wt": tw,
            "thr_tc": tt,
            "thr_et": te,
            "save_stage": save_stage,
            "n_processed": n_processed,
            "n_with_gt": n_with_gt,
            "n_skipped": len(skipped),
            "elapsed_sec": round(time.time() - t0, 2),
            "raw_check": raw_check,
            "stages": stage_aggs,
        }
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary_payload, f, indent=2)

        if c.get("make_plots"):
            make_diagnostic_plots(
                stage_rows, stage_aggs, comp_rows, et_rows, valve_rows,
                save_stage, plots_dir, dpi=int(c.get("dpi", 150)),
            )

        print("\n" + ab_txt + "\n")
        print(lb_txt)
    else:
        print(f"[INFO] Processed {n_processed} cases without GT masks; predictions saved to {stage_dir_map['masks']}")

    print(f"[DONE] Elapsed: {time.time() - t0:.2f}s | Outputs written to: {out_dir}")
    if skipped:
        print(f"[WARN] Skipped {len(skipped)} cases: {skipped[:10]}")
    return {"stage_aggs": stage_aggs, "stage_rows": stage_rows, "skipped": skipped}


if __name__ == "__main__":
    mode = str(CFG.get("mode", "offline")).lower()
    if mode == "offline":
        run_offline_eval(CFG)
    else:
        raise ValueError(
            f"CFG['mode']={mode!r} is not handled directly by CLI entrypoint. "
            "Use run_gated_cascade_case(img, u1_fn, u2_fn, u3_fn, cfg=CFG, ...) for online inference."
        )