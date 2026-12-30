import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label as cc_label,
)
import torch
import torch.nn as nn
import torch.nn.functional as F

HD95_MAX = 373.128664
RUBRIC_HD95_CLIP = 100.0
DEFAULT_CHS = (24, 48, 96, 192, 256)
DEFAULT_ENC_BLOCKS = (1, 1, 2, 2, 2)
DEFAULT_DEC_BLOCKS = (1, 1, 1, 1)
ENS_METHODS = (
    "prob_mean",
    "logit_mean",
    "weighted_prob",
    "weighted_logit",
    "trimmed_mean",
    "median",
    "hard_vote",
)
EXCLUDED_TRAIN_DIRS = {
    "test",
    "test_fast",
    "test_vis_cache",
    "resuuu_eval",
    "resuuu_test_preds",
    "resuuu_oof_preds",
    "resuuu_oof",
    "resuuu_ckpts",
    "__pycache__",
    ".git",
    "venv",
    ".venv",
    "node_modules",
}
EXCLUDED_TRAIN_FILES = {
    "test_manifest.json",
    "u1_test_manifest.json",
    "u1_oof_manifest.json",
    "u2_test_manifest.json",
    "u2_oof_manifest.json",
    "u3_test_manifest.json",
    "u3_oof_manifest.json",
    "oof_summary.json",
    "summary.json",
    "metrics.json",
    "splits.json",
    "folds.json",
    "cv_splits.json",
    "kfold_splits.json",
    "u1_splits.json",
    "u2_splits.json",
    "u3_splits.json",
    "train_splits.json",
}
ID_KEYS = ("id", "case_id", "patient_id", "pid", "name")
IMG_PATH_KEYS = ("img_path", "image_path", "image", "img", "npy_img", "vol_path", "x_path")
GT_PATH_KEYS = ("gt_path", "label_path", "seg_path", "mask_path", "gt", "label", "seg", "mask", "npy_gt", "y_path")


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def safe_move_file(src, dst):
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if dst_p.exists():
        dst_p.unlink()
    shutil.move(str(src_p), str(dst_p))


def parse_labels(spec):
    vals = [int(x.strip()) for x in spec.split(",") if x.strip() != ""]
    if not vals:
        raise ValueError(f"Empty label list: {spec!r}")
    return tuple(sorted(set(vals)))


def infer_et_label(tc_labels, et_label_arg=None):
    if et_label_arg is not None and int(et_label_arg) >= 0:
        et_lbl = int(et_label_arg)
    elif 3 in tc_labels:
        et_lbl = 3
    elif 4 in tc_labels:
        et_lbl = 4
    else:
        et_lbl = max(tc_labels)
    if et_lbl not in tc_labels:
        log(f"Warning: et_label={et_lbl} is not inside tc_labels={tc_labels}.")
    return et_lbl


class ResBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, groups=8, dropout=0.0):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=False)
        self.drop = nn.Dropout3d(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g, out_ch)
        if in_ch != out_ch or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(g, out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        h = self.act(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class ResUNet3D(nn.Module):
    def __init__(
        self,
        in_ch=6,
        out_ch=1,
        chs=DEFAULT_CHS,
        enc_blocks=DEFAULT_ENC_BLOCKS,
        dec_blocks=DEFAULT_DEC_BLOCKS,
        dropout=0.0,
        deep_sup=True,
    ):
        super().__init__()
        self.chs = tuple(chs)
        self.enc_blocks = tuple(enc_blocks)
        self.dec_blocks = tuple(dec_blocks)
        self.deep_sup = deep_sup

        self.enc_stages = nn.ModuleList()
        for i in range(len(self.chs)):
            layers = []
            if i == 0:
                layers.append(ResBlock3D(in_ch, self.chs[0], stride=1, dropout=dropout))
                for _ in range(self.enc_blocks[0] - 1):
                    layers.append(ResBlock3D(self.chs[0], self.chs[0], dropout=dropout))
            else:
                layers.append(ResBlock3D(self.chs[i - 1], self.chs[i], stride=2, dropout=dropout))
                for _ in range(self.enc_blocks[i] - 1):
                    layers.append(ResBlock3D(self.chs[i], self.chs[i], dropout=dropout))
            self.enc_stages.append(nn.Sequential(*layers))

        self.ups = nn.ModuleList()
        self.dec_stages = nn.ModuleList()
        for idx, i in enumerate(range(len(self.chs) - 2, -1, -1)):
            self.ups.append(nn.ConvTranspose3d(self.chs[i + 1], self.chs[i], 2, stride=2, bias=False))
            layers = [ResBlock3D(self.chs[i] * 2, self.chs[i], dropout=dropout)]
            for _ in range(self.dec_blocks[idx] - 1):
                layers.append(ResBlock3D(self.chs[i], self.chs[i], dropout=dropout))
            self.dec_stages.append(nn.Sequential(*layers))

        self.head = nn.Conv3d(self.chs[0], out_ch, 1)
        if deep_sup:
            self.ds_heads = nn.ModuleList(
                [nn.Conv3d(self.chs[i], out_ch, 1) for i in range(len(self.chs) - 2, 0, -1)]
            )
        else:
            self.ds_heads = nn.ModuleList()

    def forward(self, x):
        encs = []
        h = x
        for stage in self.enc_stages:
            h = stage(h)
            encs.append(h)

        h = encs[-1]
        encs[-1] = None
        for idx, i in enumerate(range(len(self.chs) - 2, -1, -1)):
            u = self.ups[idx](h)
            skip = encs[i]
            encs[i] = None
            if u.shape[2:] != skip.shape[2:]:
                u = F.interpolate(u, size=skip.shape[2:], mode="trilinear", align_corners=False)
            if u.dtype != skip.dtype:
                skip = skip.to(u.dtype)
            h = torch.cat([u, skip], dim=1)
            del u, skip
            h = self.dec_stages[idx](h)

        return self.head(h)


def pad_to_min_4d(vol, p):
    _, h, w, d = vol.shape
    ph = max(0, p - h)
    pw = max(0, p - w)
    pd_ = max(0, p - d)
    if ph == 0 and pw == 0 and pd_ == 0:
        return vol, (0, h, 0, w, 0, d)
    pads = [(0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (pd_ // 2, pd_ - pd_ // 2)]
    out = np.pad(vol, pads, mode="constant", constant_values=0)
    return out, (ph // 2, ph // 2 + h, pw // 2, pw // 2 + w, pd_ // 2, pd_ // 2 + d)


def make_gaussian_window(patch, sigma_frac, device):
    coords = torch.arange(patch, device=device, dtype=torch.float32) - (patch - 1) / 2.0
    sigma = patch * sigma_frac
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g3d = g1d[:, None, None] * g1d[None, :, None] * g1d[None, None, :]
    g3d = torch.clamp(g3d / g3d.max(), min=1e-3)
    return g3d.view(1, 1, patch, patch, patch)


def get_sw_starts(dim, patch, overlap):
    if dim <= patch:
        return [0]
    stride = max(1, int(round(patch * (1.0 - overlap))))
    starts = list(range(0, dim - patch, stride))
    if not starts or starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


def get_tta_flips(n_tta):
    if n_tta == 1:
        return ((),)
    if n_tta == 2:
        return ((), (2,))
    if n_tta == 4:
        return ((), (2,), (3,), (4,))
    if n_tta == 8:
        return ((), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4))
    raise ValueError(f"Unsupported TTA count: {n_tta}")


@torch.inference_mode()
def predict_volume_sw(model, vol_6hwd, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype):
    model.eval()
    padded, sl = pad_to_min_4d(vol_6hwd.astype(np.float32, copy=False), patch)
    _, ph, pw, pd_ = padded.shape
    xs = get_sw_starts(ph, patch, overlap)
    ys = get_sw_starts(pw, patch, overlap)
    zs = get_sw_starts(pd_, patch, overlap)
    coords = [(x, y, z) for x in xs for y in ys for z in zs]

    acc = torch.zeros((1, 1, ph, pw, pd_), dtype=torch.float32, device=device)
    wt_acc = torch.zeros((1, 1, ph, pw, pd_), dtype=torch.float32, device=device)
    flips = get_tta_flips(n_tta)
    inv_tta = 1.0 / float(len(flips))

    for st in range(0, len(coords), sw_batch_size):
        batch_c = coords[st : st + sw_batch_size]
        tiles = np.stack(
            [padded[:, x : x + patch, y : y + patch, z : z + patch] for x, y, z in batch_c],
            axis=0,
        )
        xb = torch.from_numpy(np.ascontiguousarray(tiles, dtype=np.float32)).to(device, non_blocking=True)
        p_sum = torch.zeros((xb.shape[0], 1, patch, patch, patch), dtype=torch.float32, device=device)
        for fdims in flips:
            xf = torch.flip(xb, dims=fdims) if fdims else xb
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                lg = model(xf)
            pf = torch.sigmoid(lg.float())
            if fdims:
                pf = torch.flip(pf, dims=fdims)
            p_sum += pf
        p_avg = p_sum * inv_tta * gwin
        for bi, (x, y, z) in enumerate(batch_c):
            acc[0, :, x : x + patch, y : y + patch, z : z + patch] += p_avg[bi]
            wt_acc[0, :, x : x + patch, y : y + patch, z : z + patch] += gwin[0]

    prob = (acc / torch.clamp(wt_acc, min=1e-6))[0, 0].cpu().numpy()
    h0, h1, w0, w1, d0, d1 = sl
    return np.ascontiguousarray(prob[h0:h1, w0:w1, d0:d1], dtype=np.float32)


def compute_et_metrics(p_joint, p_cond, gt_et, gt_tc, thresh=0.50, spacing=None):
    p = p_joint >= thresh
    g = gt_et.astype(bool)
    gt_tc_b = gt_tc.astype(bool)
    ps = int(p.sum())
    gs = int(g.sum())

    # Conditional Dice strictly inside ground-truth TC mask (isolates U3 error from U1/U2)
    pc_tc = (p_cond >= thresh) & gt_tc_b
    pcs = int(pc_tc.sum())
    if pcs == 0 and gs == 0:
        cond_dice = 1.0
    elif pcs == 0 or gs == 0:
        cond_dice = 0.0
    else:
        cond_dice = (2.0 * int((pc_tc & g).sum())) / (pcs + gs)

    # Exact competition rubric score scaled to 0..100:
    # S_region = 0.7 * Dice + 0.3 * (1 - min(HD95, 100) / 100)
    if ps == 0 and gs == 0:
        return 1.0, 1.0, 1.0, 0.0, 100.0, 100.0, float(cond_dice), "both_empty"
    if ps == 0 or gs == 0:
        flag = "fn_miss" if gs > 0 else "fp_empty"
        return 0.0, 0.0 if gs > 0 else 1.0, 0.0 if ps > 0 else 1.0, HD95_MAX, 0.0, 0.0, float(cond_dice), flag

    inter = int((p & g).sum())
    dice = (2.0 * inter) / (ps + gs)
    rec = inter / gs
    prec = inter / ps
    u = p | g
    idx = np.argwhere(u)
    lo = np.maximum(idx.min(axis=0) - 1, 0)
    hi = np.minimum(idx.max(axis=0) + 2, np.array(p.shape))
    pc = p[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    gc = g[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    sp = pc ^ binary_erosion(pc, iterations=1)
    sg = gc ^ binary_erosion(gc, iterations=1)
    if not sp.any():
        sp = pc
    if not sg.any():
        sg = gc
    d_p2g = distance_transform_edt(~sg, sampling=spacing)[sp]
    d_g2p = distance_transform_edt(~sp, sampling=spacing)[sg]
    hd95 = float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))
    s_hd = max(0.0, 1.0 - min(hd95, RUBRIC_HD95_CLIP) / RUBRIC_HD95_CLIP)
    rubric = 100.0 * (0.7 * dice + 0.3 * s_hd)
    combo = 50.0 * dice + 50.0 * max(0.0, 1.0 - hd95 / HD95_MAX)
    return float(dice), float(rec), float(prec), float(hd95), float(rubric), float(combo), float(cond_dice), "ok"


def count_empty_flags(flags):
    ok = sum(1 for f in flags if f == "both_empty")
    fp = sum(1 for f in flags if f == "fp_empty")
    fn = sum(1 for f in flags if f == "fn_miss")
    return int(ok), int(fp), int(fn)


def compute_mask_bbox(mask_bool):
    if not np.any(mask_bool):
        return None
    idx = np.argwhere(mask_bool)
    lo = idx.min(axis=0)
    hi = idx.max(axis=0) + 1
    return [int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])]


def compute_et_label_coverage(p_et_joint_eval, gt_raw, tc_labels, et_label, p_tc_eval=None, p_wt_eval=None, thresh=0.50):
    pred_et = p_et_joint_eval >= thresh
    gt_wt = gt_raw > 0
    gt_tc = np.isin(gt_raw, tc_labels)
    gt_et = gt_raw == et_label
    n_wt = int(gt_wt.sum())
    n_tc = int(gt_tc.sum())
    n_et = int(gt_et.sum())
    n_pred_et = int(pred_et.sum())
    out = {
        "pred_et_voxels": n_pred_et,
        "gt_wt_voxels": n_wt,
        "gt_tc_voxels": n_tc,
        "gt_et_voxels": n_et,
        "has_gt_wt": bool(n_wt > 0),
        "has_gt_tc": bool(n_tc > 0),
        "has_gt_et": bool(n_et > 0),
        "has_pred_et": bool(n_pred_et > 0),
    }
    if p_tc_eval is not None:
        pred_tc = p_tc_eval >= thresh
        out["pred_tc_voxels"] = int(pred_tc.sum())
        out["gt_et_in_pred_tc_frac"] = float((pred_tc & gt_et).sum() / n_et) if n_et > 0 else None
        out["pred_et_outside_pred_tc_voxels"] = int((pred_et & ~pred_tc).sum())
    if p_wt_eval is not None:
        pred_wt = p_wt_eval >= thresh
        out["pred_wt_voxels"] = int(pred_wt.sum())
        out["gt_et_in_pred_wt_frac"] = float((pred_wt & gt_et).sum() / n_et) if n_et > 0 else None
        out["pred_et_outside_pred_wt_voxels"] = int((pred_et & ~pred_wt).sum())
    return out


def apply_component_disagreement_gate(
    prob,
    std_map,
    vote_frac=None,
    thresh=0.50,
    std_thresh=0.15,
    max_prob_thresh=0.90,
    min_vote=0.0,
    min_dist_mm=10.0,
    min_voxels=0,
    keep_largest=True,
    erode_iters=1,
    connectivity=3,
    spacing=None,
):
    mask = prob >= thresh
    struct = generate_binary_structure(3, int(connectivity))
    labeled, num_cc = cc_label(mask, structure=struct)
    if num_cc == 0:
        return prob.astype(np.float32, copy=True), {
            "n_cc_raw": 0,
            "n_cc_kept": 0,
            "n_cc_removed": 0,
            "voxels_removed": 0,
            "largest_id": None,
            "removed": [],
        }

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    largest_id = int(np.argmax(counts))
    if num_cc == 1 and keep_largest:
        return prob.astype(np.float32, copy=True), {
            "n_cc_raw": 1,
            "n_cc_kept": 1,
            "n_cc_removed": 0,
            "voxels_removed": 0,
            "largest_id": largest_id,
            "removed": [],
        }

    slices = find_objects(labeled)
    dist_map = None
    lo_u = None
    if num_cc > 1 and min_dist_mm > 0.0:
        idx = np.argwhere(mask)
        lo_u = np.maximum(idx.min(axis=0) - 1, 0)
        hi_u = np.minimum(idx.max(axis=0) + 2, np.array(mask.shape))
        largest_crop = labeled[lo_u[0] : hi_u[0], lo_u[1] : hi_u[1], lo_u[2] : hi_u[2]] == largest_id
        dist_map = distance_transform_edt(~largest_crop, sampling=spacing)

    prob_gated = prob.astype(np.float32, copy=True)
    removed_info = []
    voxels_removed = 0

    for cid in range(1, num_cc + 1):
        if keep_largest and cid == largest_id:
            continue
        sl = slices[cid - 1]
        if sl is None:
            continue
        comp_local = labeled[sl] == cid
        vox = int(comp_local.sum())
        if vox == 0:
            continue

        dist_mm = float("inf")
        if dist_map is not None and cid != largest_id:
            sl_d = (
                slice(sl[0].start - lo_u[0], sl[0].stop - lo_u[0]),
                slice(sl[1].start - lo_u[1], sl[1].stop - lo_u[1]),
                slice(sl[2].start - lo_u[2], sl[2].stop - lo_u[2]),
            )
            dist_mm = float(np.min(dist_map[sl_d][comp_local]))
        elif cid == largest_id:
            dist_mm = 0.0

        if min_dist_mm > 0.0 and cid != largest_id and dist_mm < min_dist_mm:
            continue

        if erode_iters > 0:
            core_local = binary_erosion(comp_local, iterations=erode_iters)
            if not core_local.any():
                core_local = comp_local
        else:
            core_local = comp_local

        core_std = float(np.median(std_map[sl][core_local]))
        max_prob = float(np.max(prob[sl][comp_local]))
        mean_vote = float(np.mean(vote_frac[sl][comp_local])) if vote_frac is not None else 1.0

        reason = None
        if min_voxels > 0 and vox < min_voxels:
            reason = "min_voxels"
        elif core_std >= std_thresh and max_prob < max_prob_thresh:
            reason = "disagreement"
        elif min_vote > 0.0 and vote_frac is not None and mean_vote < min_vote:
            reason = "low_vote"

        if reason is not None:
            prob_gated[sl][comp_local] = 0.0
            voxels_removed += vox
            removed_info.append({
                "cid": int(cid),
                "voxels": vox,
                "core_std": round(core_std, 4),
                "max_prob": round(max_prob, 4),
                "mean_vote": round(mean_vote, 4),
                "dist_to_largest_mm": round(dist_mm, 2) if np.isfinite(dist_mm) else None,
                "reason": reason,
            })

    n_removed = len(removed_info)
    return prob_gated, {
        "n_cc_raw": int(num_cc),
        "n_cc_kept": int(num_cc - n_removed),
        "n_cc_removed": int(n_removed),
        "voxels_removed": int(voxels_removed),
        "largest_id": largest_id,
        "removed": removed_info,
    }


def build_model_from_ckpt(raw):
    cfg = raw.get("config", {})
    in_ch = int(cfg.get("in_ch", 6))
    if in_ch != 6:
        raise ValueError(f"Expected 6-channel U3 checkpoint (4 MRI + p_WT + p_TC), got in_ch={in_ch}")
    model = ResUNet3D(
        in_ch=in_ch,
        out_ch=int(cfg.get("out_ch", 1)),
        chs=tuple(cfg.get("chs", DEFAULT_CHS)),
        enc_blocks=tuple(cfg.get("enc_blocks", DEFAULT_ENC_BLOCKS)),
        dec_blocks=tuple(cfg.get("dec_blocks", DEFAULT_DEC_BLOCKS)),
        dropout=float(cfg.get("dropout", 0.0)),
        deep_sup=bool(cfg.get("deep_sup", True)),
    )
    model.load_state_dict(raw["model"], strict=True)
    model.eval()
    return model


def find_checkpoints(u3_ckpt_dir, folds_arg):
    pat = re.compile(r"^best_u3_fold(\d+)\.pt$")
    found = {}
    for p in sorted(u3_ckpt_dir.iterdir()):
        m = pat.match(p.name)
        if m:
            found[int(m.group(1))] = p
    if folds_arg.lower() == "auto":
        target = sorted(found.keys())
    else:
        wanted = [int(x.strip()) for x in folds_arg.split(",") if x.strip() != ""]
        target = [f for f in wanted if f in found]
        missing = [f for f in wanted if f not in found]
        if missing:
            log(f"Missing requested folds: {missing}")
    return [(f, found[f]) for f in target]


def compute_fold_weights(scores, temp=2.0, equal=False):
    if not equal and all(s is not None for s in scores) and len(scores) > 1:
        arr = np.array(scores, dtype=np.float64)
        scaled = (arr - arr.max()) / max(1e-6, temp)
        w = np.exp(scaled)
        w = w / w.sum()
        return w.astype(np.float32)
    return np.full(len(scores), 1.0 / max(1, len(scores)), dtype=np.float32)


def probs_to_logits(p, eps=1e-6):
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def logits_to_probs(z):
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


def build_u3_voxel_ensembles(cond_stack_khwd, p_tc_joint_hwd, weights, thresh):
    k = cond_stack_khwd.shape[0]
    w_view = weights.reshape(k, 1, 1, 1)
    cond_out = {}

    cond_out["prob_mean"] = np.mean(cond_stack_khwd, axis=0, dtype=np.float32)
    cond_out["weighted_prob"] = np.sum(cond_stack_khwd * w_view, axis=0, dtype=np.float32)

    # Average logits in conditional P(ET|WT,TC) space to avoid collapse where p_TC == 0
    logits = probs_to_logits(cond_stack_khwd)
    cond_out["logit_mean"] = logits_to_probs(np.mean(logits, axis=0, dtype=np.float32)).astype(np.float32)
    cond_out["weighted_logit"] = logits_to_probs(np.sum(logits * w_view, axis=0, dtype=np.float32)).astype(np.float32)

    if k >= 3:
        s = np.sort(cond_stack_khwd, axis=0)
        cond_out["trimmed_mean"] = np.mean(s[1:-1], axis=0, dtype=np.float32)
        if k % 2 == 1:
            cond_out["median"] = s[k // 2].astype(np.float32, copy=False)
        else:
            cond_out["median"] = (0.5 * (s[k // 2 - 1] + s[k // 2])).astype(np.float32)
    elif k == 2:
        cond_out["trimmed_mean"] = cond_out["prob_mean"]
        cond_out["median"] = cond_out["prob_mean"]
    else:
        cond_out["trimmed_mean"] = cond_stack_khwd[0].astype(np.float32, copy=False)
        cond_out["median"] = cond_stack_khwd[0].astype(np.float32, copy=False)

    cond_out["hard_vote"] = np.mean(cond_stack_khwd >= thresh, axis=0, dtype=np.float32)

    joint_stack = cond_stack_khwd * p_tc_joint_hwd[None, ...]
    joint_out = {}
    for ename in ENS_METHODS:
        if ename == "hard_vote":
            joint_out[ename] = np.mean(joint_stack >= thresh, axis=0, dtype=np.float32)
        else:
            joint_out[ename] = (cond_out[ename] * p_tc_joint_hwd).astype(np.float32)

    joint_vote_frac = joint_out["hard_vote"]
    joint_std_map = np.std(joint_stack, axis=0, dtype=np.float32)
    cond_std_map = np.std(cond_stack_khwd, axis=0, dtype=np.float32)
    return joint_out, cond_out, joint_std_map, joint_vote_frac, cond_std_map


def rank_key(row, select_by):
    if select_by == "dice":
        return (-round(row["dice"], 9), round(row["hd95"], 9), -round(row["rubric"], 9))
    if select_by == "hd95":
        return (round(row["hd95"], 9), -round(row["dice"], 9), -round(row["rubric"], 9))
    if select_by == "combo":
        return (-round(row["combo"], 9), -round(row["dice"], 9), round(row["hd95"], 9))
    return (-round(row["rubric"], 9), -round(row["dice"], 9), round(row["hd95"], 9))


def summarize_array(vals):
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p90": float(np.percentile(arr, 90)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def parse_bbox(rec):
    for key in ("bbox", "crop_bbox", "fg_bbox"):
        val = rec.get(key)
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            if len(val) == 6 and all(isinstance(v, (int, np.integer)) for v in val):
                return tuple(int(v) for v in val)
            if len(val) == 3 and all(isinstance(v, (list, tuple)) and len(v) == 2 for v in val):
                return (
                    int(val[0][0]), int(val[0][1]),
                    int(val[1][0]), int(val[1][1]),
                    int(val[2][0]), int(val[2][1]),
                )
        if isinstance(val, dict):
            if all(k in val for k in ("h0", "h1", "w0", "w1", "d0", "d1")):
                return (int(val["h0"]), int(val["h1"]), int(val["w0"]), int(val["w1"]), int(val["d0"]), int(val["d1"]))
            if all(k in val for k in ("x0", "x1", "y0", "y1", "z0", "z1")):
                return (int(val["x0"]), int(val["x1"]), int(val["y0"]), int(val["y1"]), int(val["z0"]), int(val["z1"]))
    return None


def crop_to_img_shape(vol, img_spatial_shape, rec, strict=True):
    img_spatial_shape = tuple(int(x) for x in img_spatial_shape)
    if vol.shape == img_spatial_shape:
        return vol
    bbox = parse_bbox(rec)
    if bbox is not None:
        h0, h1, w0, w1, d0, d1 = bbox
        if (
            (h1 - h0, w1 - w0, d1 - d0) == img_spatial_shape
            and 0 <= h0 < h1 <= vol.shape[0]
            and 0 <= w0 < w1 <= vol.shape[1]
            and 0 <= d0 < d1 <= vol.shape[2]
        ):
            return vol[h0:h1, w0:w1, d0:d1]
    if strict:
        raise ValueError(
            f"Cannot crop volume for {get_record_id(rec)}: shape {vol.shape} != target {img_spatial_shape} (bbox={bbox})"
        )
    return vol


def align_volume_to_target(arr, rec, target_shape):
    target_shape = tuple(int(x) for x in target_shape)
    if arr.shape == target_shape:
        return arr
    bbox = parse_bbox(rec)
    if bbox is not None:
        h0, h1, w0, w1, d0, d1 = bbox
        if (
            (h1 - h0, w1 - w0, d1 - d0) == arr.shape
            and 0 <= h0 < h1 <= target_shape[0]
            and 0 <= w0 < w1 <= target_shape[1]
            and 0 <= d0 < d1 <= target_shape[2]
        ):
            full = np.zeros(target_shape, dtype=arr.dtype)
            full[h0:h1, w0:w1, d0:d1] = arr
            return full
    raise ValueError(
        f"Shape mismatch for case {get_record_id(rec)}: arr {arr.shape} vs target {target_shape} (bbox={bbox})"
    )


def get_record_id(rec):
    for k in ID_KEYS:
        val = rec.get(k)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return "?"


def has_record_field(rec, keys):
    return any(rec.get(k) is not None and str(rec.get(k)).strip() != "" for k in keys)


def resolve_path_opt(raw_p, search_roots=(), allow_basename=True, allow_parent_match=True):
    if raw_p is None or str(raw_p).strip() == "":
        return None
    raw_s = str(raw_p).strip()
    raw_posix = raw_s.replace("\\", "/")
    variants = [Path(raw_s)]
    if raw_posix != raw_s:
        variants.append(Path(raw_posix))
    for p in variants:
        if p.is_file():
            return p
    parts = [pt for pt in raw_posix.split("/") if pt and pt != "."]
    basename = parts[-1] if parts else ""
    parent_pair = f"{parts[-2]}/{parts[-1]}" if len(parts) >= 2 else None
    for root in search_roots:
        if root is None:
            continue
        root_p = Path(root)
        if not root_p.exists():
            continue
        for p in variants:
            if not p.is_absolute():
                cand = root_p / p
                if cand.is_file():
                    return cand
        if allow_parent_match and parent_pair:
            cand = root_p / parent_pair
            if cand.is_file():
                return cand
        if allow_basename and basename:
            cand = root_p / basename
            if cand.is_file():
                return cand
    return None


def resolve_path(raw_p, base_dir, alt_dirs):
    raw_s = str(raw_p).strip()
    raw_posix = raw_s.replace("\\", "/")
    variants = [Path(raw_s)]
    if raw_posix != raw_s:
        variants.append(Path(raw_posix))
    cands = []
    seen = set()
    for p in variants:
        for cand in [p, base_dir / p]:
            s = str(cand)
            if s not in seen:
                seen.add(s)
                cands.append(cand)
        for ad in alt_dirs:
            if ad is None:
                continue
            for cand in (Path(ad) / p, Path(ad) / p.name):
                s = str(cand)
                if s not in seen:
                    seen.add(s)
                    cands.append(cand)
    for cand in cands:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find file: {raw_p}")


def get_record_path_field(rec, keys):
    for k in keys:
        val = rec.get(k)
        if val is not None and str(val).strip() != "":
            return str(val)
    raise KeyError(f"Record {get_record_id(rec)} missing path field from {keys}")


def load_prob_map(prob_path, label, expected_shape, rec):
    if not prob_path:
        raise FileNotFoundError(f"Missing {label} probability path for {get_record_id(rec)}.")
    p_path = Path(prob_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Missing {label} probability map for {get_record_id(rec)}: {p_path}")
    arr = np.load(p_path).astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    arr = crop_to_img_shape(arr, expected_shape, rec, strict=True)
    return arr


def load_cached_case(rec, base_dir, cache_dir, tc_labels, et_label):
    img_raw_p = get_record_path_field(rec, IMG_PATH_KEYS)
    gt_raw_p = get_record_path_field(rec, GT_PATH_KEYS)
    img_alts = (
        cache_dir,
        cache_dir / "images",
        cache_dir / "imgs",
        cache_dir / "train" / "images",
        cache_dir.parent,
        cache_dir.parent / "images",
    )
    gt_alts = (
        cache_dir,
        cache_dir / "labels",
        cache_dir / "segs",
        cache_dir / "masks",
        cache_dir / "train" / "labels",
        cache_dir.parent,
        cache_dir.parent / "labels",
    )
    img_path = resolve_path(img_raw_p, base_dir, img_alts)
    gt_path = resolve_path(gt_raw_p, base_dir, gt_alts)
    if img_path.suffix.lower() != ".npy" or gt_path.suffix.lower() != ".npy":
        raise ValueError(
            f"Expected cached .npy files for case {get_record_id(rec)}, got {img_path.name} and {gt_path.name}."
        )
    img = np.load(img_path).astype(np.float32, copy=False)
    if img.ndim != 4 or img.shape[0] != 4:
        raise ValueError(
            f"Expected 4-channel MRI volume (4, H, W, D) for {get_record_id(rec)}, got shape {img.shape}"
        )
    gt_raw = np.load(gt_path)
    uniq = np.unique(gt_raw)
    allowed = {0, 1, 2} | set(tc_labels) | {et_label}
    bad = [int(v) for v in uniq if int(v) not in allowed]
    if bad:
        log(
            f"Warning: case {get_record_id(rec)} has unexpected label values {bad}; "
            f"treating >0 as WT, {set(tc_labels)} as TC, {{{et_label}}} as ET"
        )
    gt_wt = gt_raw > 0
    gt_tc = np.isin(gt_raw, tc_labels)
    gt_et = gt_raw == et_label
    spacing = tuple(float(z) for z in rec["spacing"][:3]) if rec.get("spacing") else None
    return img, gt_raw, gt_wt, gt_tc, gt_et, spacing, img_path, gt_path


def extract_manifest_records(manifest_obj):
    records = []
    seen = set()

    def add_rec(rec):
        if not isinstance(rec, dict):
            return
        cid = get_record_id(rec)
        if cid == "?" or cid in seen:
            return
        seen.add(cid)
        records.append(rec)

    if isinstance(manifest_obj, list):
        for rec in manifest_obj:
            add_rec(rec)
        return records

    if not isinstance(manifest_obj, dict):
        raise ValueError("Unsupported training manifest JSON structure.")

    stage = str(manifest_obj.get("stage", "")).lower()
    if stage in (
        "u1_test_ensemble",
        "u1_oof_for_u2",
        "u2_test_ensemble",
        "u2_oof_for_u3",
        "u3_test_ensemble",
        "u3_oof_final",
    ):
        return []

    buckets = []
    for k in ("train", "val", "train_cases", "val_cases", "cases", "items", "samples", "records", "data"):
        v = manifest_obj.get(k)
        if isinstance(v, list):
            buckets.append(v)

    if not buckets:
        for k, v in manifest_obj.items():
            kl = str(k).lower()
            if kl == "test" or kl.startswith("test_"):
                continue
            if isinstance(v, list) and v and isinstance(v[0], dict) and get_record_id(v[0]) != "?":
                buckets.append(v)
            elif isinstance(v, dict):
                if has_record_field(v, IMG_PATH_KEYS) and has_record_field(v, GT_PATH_KEYS):
                    rec = dict(v)
                    if get_record_id(rec) == "?":
                        rec["id"] = str(k).strip()
                    add_rec(rec)
                else:
                    for subk in ("train", "val", "cases", "items", "samples", "records"):
                        subv = v.get(subk)
                        if isinstance(subv, list):
                            buckets.append(subv)

    for bucket in buckets:
        for rec in bucket:
            add_rec(rec)
    return records


def is_valid_train_manifest_file(path_obj, allow_test_name=False):
    p = Path(path_obj)
    if not p.is_file() or p.suffix.lower() != ".json":
        return False, 0
    nm = p.name.lower()
    if not allow_test_name:
        if nm in EXCLUDED_TRAIN_FILES or "test" in nm:
            return False, 0
    try:
        with open(p, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return False, 0
    recs = extract_manifest_records(obj)
    if not recs:
        return False, 0
    valid = [r for r in recs if has_record_field(r, IMG_PATH_KEYS) and has_record_field(r, GT_PATH_KEYS)]
    if not valid:
        return False, 0
    return True, len(valid)


def scan_json_files(root_dir, max_depth=3, skip_excluded=True):
    root = Path(root_dir)
    if not root.is_dir():
        return []
    found = []
    root_depth = len(root.parts)
    for cur, dirs, files in os.walk(root):
        cur_p = Path(cur)
        depth = len(cur_p.parts) - root_depth
        if skip_excluded:
            dirs[:] = sorted(d for d in dirs if d.lower() not in EXCLUDED_TRAIN_DIRS)
        else:
            dirs.sort()
        if depth >= max_depth:
            dirs[:] = []
        for fn in sorted(files):
            if fn.lower().endswith(".json"):
                found.append(cur_p / fn)
    return found


def find_train_manifest(base_dir, train_cache_arg, train_manifest_arg):
    manifest_names = ("manifest.json", "train_manifest.json", "cache_manifest.json", "data_manifest.json")

    if train_manifest_arg:
        p = Path(train_manifest_arg)
        if not p.is_absolute():
            p = base_dir / p
        if p.is_file():
            return p.parent, p
        nearby = [str(x) for x in scan_json_files(base_dir, max_depth=3, skip_excluded=False)[:20]]
        raise FileNotFoundError(
            f"Missing --train-manifest: {p}. JSON files found under {base_dir}: {nearby}"
        )

    explicit_dir = None
    if train_cache_arg:
        c = Path(train_cache_arg)
        explicit_dir = c if c.is_absolute() else base_dir / c
        if explicit_dir.is_dir():
            for nm in manifest_names:
                cand = explicit_dir / nm
                ok, _ = is_valid_train_manifest_file(cand, allow_test_name=False)
                if ok:
                    return explicit_dir, cand
            for cand in sorted(explicit_dir.glob("*manifest*.json")):
                ok, _ = is_valid_train_manifest_file(cand, allow_test_name=False)
                if ok:
                    return explicit_dir, cand
            for sub in sorted(
                p for p in explicit_dir.iterdir() if p.is_dir() and p.name.lower() not in EXCLUDED_TRAIN_DIRS
            ):
                for nm in manifest_names:
                    cand = sub / nm
                    ok, _ = is_valid_train_manifest_file(cand, allow_test_name=False)
                    if ok:
                        log(f"Auto-selected training manifest inside subdirectory: {cand}")
                        return sub, cand

    fallback_dirs = []
    if explicit_dir is not None:
        fallback_dirs.append(explicit_dir.parent)
    fallback_dirs.extend([
        base_dir / "resuuu_cache",
        base_dir / "resuuu_cache" / "train_fast",
        base_dir / "resuuu_cache" / "train",
        base_dir / "resuuu_cache" / "fast",
        base_dir / "cache",
        base_dir / "train_cache",
    ])

    checked_dirs = []
    if explicit_dir is not None:
        checked_dirs.append(str(explicit_dir))

    seen_dirs = set()
    scored_candidates = {}

    def consider_file(cand_p, bonus=0):
        rp = str(cand_p.resolve()) if cand_p.exists() else str(cand_p)
        if rp in scored_candidates:
            return
        ok, n_rec = is_valid_train_manifest_file(cand_p, allow_test_name=False)
        if not ok:
            return
        nm = cand_p.name.lower()
        path_l = str(cand_p).lower()
        score = bonus
        if "train" in nm or "train" in path_l:
            score += 30
        if nm in ("manifest.json", "train_manifest.json"):
            score += 20
        elif "manifest" in nm:
            score += 10
        if "resuuu_cache" in path_l:
            score += 15
        scored_candidates[rp] = (score, n_rec, cand_p)

    for d in fallback_dirs:
        ds = str(d)
        if ds in seen_dirs:
            continue
        seen_dirs.add(ds)
        if d.is_dir():
            if ds not in checked_dirs:
                checked_dirs.append(ds)
            for nm in manifest_names:
                consider_file(d / nm, bonus=10)
            for cand in sorted(d.glob("*manifest*.json")):
                consider_file(cand, bonus=5)
            for sub in sorted(
                p for p in d.iterdir() if p.is_dir() and p.name.lower() not in EXCLUDED_TRAIN_DIRS
            ):
                for nm in manifest_names:
                    consider_file(sub / nm, bonus=5)
                for cand in sorted(sub.glob("*manifest*.json")):
                    consider_file(cand, bonus=2)

    if not scored_candidates:
        for scan_root in (base_dir / "resuuu_cache", base_dir):
            if scan_root.is_dir():
                for jf in scan_json_files(scan_root, max_depth=3, skip_excluded=True):
                    consider_file(jf, bonus=0)

    if scored_candidates:
        ranked = sorted(scored_candidates.values(), key=lambda x: (-x[0], -x[1], str(x[2])))
        _, n_rec, chosen = ranked[0]
        if explicit_dir is not None:
            log(
                f"Warning: no training manifest found in {explicit_dir}; "
                f"auto-recovered {chosen} ({n_rec} valid records)."
            )
        else:
            log(f"Auto-discovered training manifest: {chosen} ({n_rec} valid records).")
        return chosen.parent, chosen

    raise FileNotFoundError(
        f"Could not find a valid training cache manifest. Checked: {checked_dirs}. "
        "Pass --train-manifest path/to/your_train_manifest.json explicitly."
    )


def _read_folds_csv(folds_path):
    fdf = pd.read_csv(folds_path)
    id_col = "id" if "id" in fdf.columns else ("case_id" if "case_id" in fdf.columns else fdf.columns[0])
    fold_col = "fold" if "fold" in fdf.columns else fdf.columns[1]
    fold_to_ids = {}
    for _, row in fdf.iterrows():
        fold_to_ids.setdefault(int(row[fold_col]), []).append(str(row[id_col]).strip())
    return fold_to_ids


def _parse_fold_key(k):
    m = re.search(r"(\d+)", str(k))
    return int(m.group(1)) if m else None


def parse_splits_obj(obj):
    fold_to_ids = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("id_to_fold"), dict):
            for cid, f in obj["id_to_fold"].items():
                fold_to_ids.setdefault(int(f), []).append(str(cid).strip())
            return fold_to_ids

        if isinstance(obj.get("folds"), dict):
            obj = obj["folds"]
        elif isinstance(obj.get("val_ids"), dict):
            obj = obj["val_ids"]
        elif isinstance(obj.get("folds"), list):
            for idx, entry in enumerate(obj["folds"]):
                if isinstance(entry, dict):
                    fi = int(entry.get("fold", idx))
                    vals = entry.get("val_ids") or entry.get("val") or entry.get("val_cases") or []
                    fold_to_ids[fi] = [str(get_record_id(x) if isinstance(x, dict) else x).strip() for x in vals]
                elif isinstance(entry, list):
                    fold_to_ids[idx] = [str(get_record_id(x) if isinstance(x, dict) else x).strip() for x in entry]
            return fold_to_ids

        if isinstance(obj, dict):
            dict_vals = all(isinstance(v, (int, np.integer)) for v in obj.values()) if obj else False
            if dict_vals:
                for cid, f in obj.items():
                    fold_to_ids.setdefault(int(f), []).append(str(cid).strip())
                return fold_to_ids
            for k, v in obj.items():
                fi = _parse_fold_key(k)
                if fi is None:
                    continue
                if isinstance(v, list):
                    fold_to_ids[fi] = [str(get_record_id(x) if isinstance(x, dict) else x).strip() for x in v]
                elif isinstance(v, dict):
                    vals = v.get("val_ids") or v.get("val") or v.get("val_cases") or []
                    if vals:
                        fold_to_ids[fi] = [str(get_record_id(x) if isinstance(x, dict) else x).strip() for x in vals]
            if fold_to_ids:
                return fold_to_ids

    if isinstance(obj, list):
        for entry in obj:
            if isinstance(entry, dict) and get_record_id(entry) != "?":
                fv = entry.get("fold", entry.get("val_fold", entry.get("fold_id")))
                if fv is not None:
                    fold_to_ids.setdefault(int(fv), []).append(get_record_id(entry))
    return fold_to_ids


def resolve_oof_splits(
    u1_fold_map,
    u2_fold_map,
    ckpt_val_ids,
    base_dir,
    train_cache_dir,
    ckpt_dir,
    u3_ckpt_dir,
    splits_json_arg,
):
    source = None
    fold_to_ids = {}

    if splits_json_arg:
        sp = Path(splits_json_arg)
        if not sp.is_absolute():
            sp = base_dir / sp
        if not sp.is_file():
            raise FileNotFoundError(f"Missing --splits-json: {sp}")
        with open(sp, "r", encoding="utf-8") as f:
            fold_to_ids = parse_splits_obj(json.load(f))
        source = str(sp)
    elif ckpt_val_ids and any(len(v) > 0 for v in ckpt_val_ids.values()):
        fold_to_ids = {int(f): [str(x).strip() for x in v] for f, v in ckpt_val_ids.items() if v}
        source = "checkpoint.val_ids"
    elif u2_fold_map:
        for cid, fi in u2_fold_map.items():
            fold_to_ids.setdefault(int(fi), []).append(str(cid).strip())
        source = "u2_oof_manifest.fold"
    elif u1_fold_map:
        for cid, fi in u1_fold_map.items():
            fold_to_ids.setdefault(int(fi), []).append(str(cid).strip())
        source = "u1_oof_manifest.fold"
    else:
        for root in (train_cache_dir, train_cache_dir.parent if train_cache_dir else None, base_dir / "resuuu_cache"):
            if root is None:
                continue
            fcsv = Path(root) / "folds.csv"
            if fcsv.is_file():
                fold_to_ids = _read_folds_csv(fcsv)
                source = str(fcsv)
                break
        if not fold_to_ids:
            cand_names = (
                "splits.json",
                "folds.json",
                "cv_splits.json",
                "kfold_splits.json",
                "u3_splits.json",
                "u2_splits.json",
                "u1_splits.json",
                "train_splits.json",
            )
            for root in (
                train_cache_dir,
                train_cache_dir.parent if train_cache_dir else None,
                u3_ckpt_dir,
                ckpt_dir,
                base_dir,
            ):
                if root is None:
                    continue
                for nm in cand_names:
                    sp = Path(root) / nm
                    if sp.is_file():
                        with open(sp, "r", encoding="utf-8") as f:
                            parsed = parse_splits_obj(json.load(f))
                        if parsed:
                            fold_to_ids = parsed
                            source = str(sp)
                            break
                if fold_to_ids:
                    break

    if not fold_to_ids:
        raise ValueError(
            "Could not determine leak-free fold splits for U3 OOF generation. "
            "Pass --splits-json pointing to your fold val_ids JSON."
        )

    id_to_fold = {}
    for fi in sorted(fold_to_ids.keys()):
        seen_in_fold = set()
        for cid in fold_to_ids[fi]:
            if cid in seen_in_fold:
                continue
            seen_in_fold.add(cid)
            if cid in id_to_fold:
                raise ValueError(
                    f"Data leakage detected: case {cid} appears in validation splits for both "
                    f"fold {id_to_fold[cid]} and fold {fi}."
                )
            id_to_fold[cid] = fi

    # Cross-check U3 validation splits against both U2 and U1 OOF fold assignments
    for ref_name, ref_map in (("U2 OOF", u2_fold_map), ("U1 OOF", u1_fold_map)):
        if ref_map:
            mismatches = [
                f"{cid} (u3_fold={fi}, {ref_name}={ref_map[cid]})"
                for cid, fi in id_to_fold.items()
                if cid in ref_map and ref_map[cid] != fi
            ]
            if mismatches:
                raise ValueError(
                    f"Cross-fold leakage detected between U3 splits ({source}) and {ref_name} folds "
                    f"({len(mismatches)} cases, first 5: {mismatches[:5]})."
                )

    return {fi: sorted(set(v)) for fi, v in fold_to_ids.items()}, source


def _guard_not_oof_path(path_obj, label):
    if path_obj is None:
        return
    if any(part.lower() in ("resuuu_oof_preds", "resuuu_oof") for part in Path(path_obj).parts):
        raise ValueError(
            f"Refusing to run U3 test mode on {label} OOF directory ({path_obj}). "
            f"Use resuuu_test_preds/{label.lower()} from complete_{label.lower()}.py --mode test."
        )


def _guard_not_test_path(path_obj, label):
    if path_obj is None:
        return
    if any(part.lower() == "resuuu_test_preds" for part in Path(path_obj).parts):
        raise ValueError(
            f"Refusing to generate U3 OOF from {label} test predictions directory: {path_obj}. "
            f"Use resuuu_oof_preds/{label.lower()} from complete_{label.lower()}.py --mode oof."
        )


def load_u2_test_cases(args, base_dir, u2_input_source):
    test_cache_dir = Path(args.test_cache_dir) if Path(args.test_cache_dir).is_absolute() else base_dir / args.test_cache_dir
    raw_u2_test = args.u2_test_dir if args.u2_test_dir is not None else "resuuu_test_preds/u2"
    u2_test_dir = Path(raw_u2_test) if Path(raw_u2_test).is_absolute() else base_dir / raw_u2_test

    manifest_path = None
    if args.u2_test_manifest:
        mp = Path(args.u2_test_manifest)
        if not mp.is_absolute():
            mp = base_dir / mp
        if not mp.is_file():
            raise FileNotFoundError(f"Explicit --u2-test-manifest not found: {mp}")
        manifest_path = mp
        if not args.u2_test_dir_explicit:
            u2_test_dir = mp.parent
    else:
        cand_mp = u2_test_dir / "u2_test_manifest.json"
        if cand_mp.is_file():
            manifest_path = cand_mp

    _guard_not_oof_path(u2_test_dir, "U2")
    _guard_not_oof_path(manifest_path, "U2")

    if manifest_path is None:
        raise FileNotFoundError(
            f"Missing U2 test manifest in {u2_test_dir}. "
            "Run complete_u2.py --mode test (without --no-save-probs) first."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        u2_test_manifest = json.load(f)
    stage = str(u2_test_manifest.get("stage", "")).lower()
    if "oof" in stage:
        raise ValueError(
            f"Refusing to run U3 test mode on non-test U2 manifest stage={u2_test_manifest.get('stage')!r} "
            f"from {manifest_path}."
        )

    raw_cases = u2_test_manifest.get("cases", [])
    if not raw_cases:
        raise ValueError(f"No test cases found in {manifest_path}")

    extra_test = {}
    tm_path = test_cache_dir / "test_manifest.json"
    if tm_path.is_file():
        with open(tm_path, "r", encoding="utf-8") as tf:
            tm_obj = json.load(tf)
        for tr in tm_obj.get("test", []):
            extra_test[get_record_id(tr)] = tr

    m_u1_dir = None
    if u2_test_manifest.get("u1_test_dir"):
        p_u1 = Path(str(u2_test_manifest["u1_test_dir"]).replace("\\", "/"))
        if p_u1.is_dir():
            m_u1_dir = p_u1

    u1_override = None
    if args.u1_test_dir is not None:
        u1_override = Path(args.u1_test_dir)
        if not u1_override.is_absolute():
            u1_override = base_dir / u1_override
        _guard_not_oof_path(u1_override, "U1")

    u1_dir_eff = u1_override or m_u1_dir or (base_dir / "resuuu_test_preds" / "u1")
    _guard_not_oof_path(u1_dir_eff, "U1")

    u1_prob_roots = [u1_override] if u1_override is not None else [u1_dir_eff, base_dir / "resuuu_test_preds" / "u1"]
    u1_gated_roots = [Path(r) / "gated_probs" for r in u1_prob_roots if r is not None]
    u1_mask_roots = [Path(r) / "wt_mask" for r in u1_prob_roots if r is not None]

    u2_prob_roots = [u2_test_dir, manifest_path.parent]
    u2_cond_roots = [u2_test_dir / "cond_probs", manifest_path.parent / "cond_probs"]
    u2_gated_roots = [u2_test_dir / "gated_probs", manifest_path.parent / "gated_probs"]
    u2_mask_roots = [u2_test_dir / "tc_mask", manifest_path.parent / "tc_mask"]
    common_roots = [test_cache_dir, test_cache_dir.parent, base_dir]

    u1_pref = args.u1_test_prob_source
    u2_pref = args.u2_test_prob_source
    u1_used_gated, u1_used_raw = 0, 0
    u2_used_gated, u2_used_raw = 0, 0
    u2_m_pref = u2_test_manifest.get("u1_prob_source_pref")
    u2_m_thresh = float(u2_test_manifest["thresh"]) if u2_test_manifest.get("thresh") is not None else 0.50

    records = []
    for c in raw_cases:
        cid = get_record_id(c)
        rec = dict(c)
        if cid in extra_test:
            for k, v in extra_test[cid].items():
                if rec.get(k) is None and v is not None:
                    rec[k] = v

        # Resolve U1 test prob paths
        u1_raw_p = resolve_path_opt(rec.get("u1_prob_path"), u1_prob_roots, True, False)
        if u1_raw_p is None and (u1_dir_eff / f"{cid}.npy").is_file():
            u1_raw_p = u1_dir_eff / f"{cid}.npy"
        u1_gated_p = resolve_path_opt(rec.get("u1_gated_prob_path"), u1_gated_roots, True, False)
        if u1_gated_p is None and (u1_dir_eff / "gated_probs" / f"{cid}.npy").is_file():
            u1_gated_p = u1_dir_eff / "gated_probs" / f"{cid}.npy"
        u1_mask_p = resolve_path_opt(rec.get("u1_mask_path"), u1_mask_roots, True, False)
        if u1_mask_p is None and (u1_dir_eff / "wt_mask" / f"{cid}.npy").is_file():
            u1_mask_p = u1_dir_eff / "wt_mask" / f"{cid}.npy"
        u1_act_manifest = resolve_path_opt(rec.get("u1_active_prob_path"), u1_prob_roots + u1_gated_roots, True, False)

        if u1_pref == "gated":
            if u1_gated_p is None:
                raise FileNotFoundError(f"--u1-test-prob-source gated requested, missing gated U1 prob for {cid}")
            u1_active_p = u1_gated_p
            u1_used_gated += 1
        elif u1_pref == "raw":
            if u1_raw_p is None:
                raise FileNotFoundError(f"Missing raw U1 test prob for {cid}")
            u1_active_p = u1_raw_p
            u1_used_raw += 1
        else:
            if u1_act_manifest is not None:
                u1_active_p = u1_act_manifest
                if u1_gated_p is not None and u1_act_manifest.resolve() == u1_gated_p.resolve():
                    u1_used_gated += 1
                else:
                    u1_used_raw += 1
            elif u1_gated_p is not None:
                u1_active_p = u1_gated_p
                u1_used_gated += 1
            elif u1_raw_p is not None:
                u1_active_p = u1_raw_p
                u1_used_raw += 1
            else:
                raise FileNotFoundError(f"Missing U1 test probability map for {cid}")

        # Resolve U2 test prob paths
        u2_raw_p = resolve_path_opt(rec.get("u2_prob_path"), u2_prob_roots, True, False)
        if u2_raw_p is None and (u2_test_dir / f"{cid}.npy").is_file():
            u2_raw_p = u2_test_dir / f"{cid}.npy"
        u2_cond_p = resolve_path_opt(rec.get("u2_cond_prob_path"), u2_cond_roots, True, False)
        if u2_cond_p is None and (u2_test_dir / "cond_probs" / f"{cid}.npy").is_file():
            u2_cond_p = u2_test_dir / "cond_probs" / f"{cid}.npy"
        u2_gated_p = resolve_path_opt(rec.get("u2_gated_prob_path"), u2_gated_roots, True, False)
        if u2_gated_p is None and (u2_test_dir / "gated_probs" / f"{cid}.npy").is_file():
            u2_gated_p = u2_test_dir / "gated_probs" / f"{cid}.npy"
        u2_mask_p = resolve_path_opt(rec.get("u2_mask_path"), u2_mask_roots, True, False)
        if u2_mask_p is None and (u2_test_dir / "tc_mask" / f"{cid}.npy").is_file():
            u2_mask_p = u2_test_dir / "tc_mask" / f"{cid}.npy"

        if u2_input_source == "cond" and u2_cond_p is None:
            raise FileNotFoundError(
                f"U3 checkpoint expects u2_input_source='cond', but missing conditional U2 test map "
                f"for {cid} in {u2_test_dir / 'cond_probs'}. Run complete_u2.py --mode test without --no-save-cond."
            )

        if u2_pref == "gated":
            if u2_gated_p is None:
                raise FileNotFoundError(
                    f"--u2-test-prob-source gated requested, but missing gated U2 prob for {cid} in {u2_test_dir}"
                )
            u2_active_p = u2_gated_p
            u2_is_gated = True
            u2_used_gated += 1
        elif u2_pref == "raw":
            if u2_raw_p is None:
                raise FileNotFoundError(f"Missing raw U2 test prob for {cid} in {u2_test_dir}")
            u2_active_p = u2_raw_p
            u2_is_gated = False
            u2_used_raw += 1
        else:
            if u2_gated_p is not None:
                u2_active_p = u2_gated_p
                u2_is_gated = True
                u2_used_gated += 1
            elif u2_raw_p is not None:
                u2_active_p = u2_raw_p
                u2_is_gated = False
                u2_used_raw += 1
            else:
                raise FileNotFoundError(f"Missing U2 test probability map for {cid} in {u2_test_dir}")

        img_p = resolve_path_opt(rec.get("img_path"), common_roots, False, True)
        raw_gt = rec.get("gt_path") or rec.get("seg_path") or rec.get("label_path")
        gt_p = resolve_path_opt(raw_gt, common_roots, False, True)

        rec["id"] = cid
        rec["u1_prob_path"] = str(u1_raw_p) if u1_raw_p is not None else None
        rec["u1_gated_prob_path"] = str(u1_gated_p) if u1_gated_p is not None else None
        rec["u1_active_prob_path"] = str(u1_active_p)
        rec["u1_mask_path"] = str(u1_mask_p) if u1_mask_p is not None else None
        rec["u2_prob_path"] = str(u2_raw_p) if u2_raw_p is not None else None
        rec["u2_cond_prob_path"] = str(u2_cond_p) if u2_cond_p is not None else None
        rec["u2_gated_prob_path"] = str(u2_gated_p) if u2_gated_p is not None else None
        rec["u2_active_prob_path"] = str(u2_active_p)
        rec["u2_active_is_gated"] = bool(u2_is_gated)
        rec["u2_mask_path"] = str(u2_mask_p) if u2_mask_p is not None else None
        if img_p is not None:
            rec["img_path"] = str(img_p)
        if gt_p is not None:
            rec["gt_path"] = str(gt_p)
        records.append(rec)

    if u1_pref in ("raw", "gated") and u2_m_pref and u1_pref != u2_m_pref:
        log(
            f"Warning: --u1-test-prob-source={u1_pref} differs from U2's conditioning "
            f"u1_prob_source_pref={u2_m_pref}."
        )

    meta = {
        "test_cache_dir": test_cache_dir,
        "u1_test_dir": u1_dir_eff,
        "u2_test_dir": u2_test_dir,
        "u2_test_manifest": manifest_path,
        "u2_winner_method": u2_test_manifest.get("winner_method"),
        "u2_gate_enabled": bool(u2_test_manifest.get("gate_enabled", False)),
        "u2_thresh": u2_m_thresh,
        "u1_prob_source_pref": u1_pref,
        "u2_prob_source_pref": u2_pref,
        "u1_used_gated_count": u1_used_gated,
        "u1_used_raw_count": u1_used_raw,
        "u2_used_gated_count": u2_used_gated,
        "u2_used_raw_count": u2_used_raw,
    }
    return records, meta


def _enrich_from_train_manifests(records, candidate_paths, base_dir, cache_dir):
    seen = set()
    extra_by_id = {}
    chosen_manifest = None
    for cand in candidate_paths:
        if not cand:
            continue
        p = Path(cand)
        if not p.is_file():
            continue
        key = str(p.resolve())
        if key in seen:
            continue
        seen.add(key)
        try:
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            items = extract_manifest_records(obj)
        except Exception as e:
            log(f"Warning: could not read optional train manifest {p}: {e}")
            continue
        if items and chosen_manifest is None:
            chosen_manifest = p
        for it in items:
            cid = get_record_id(it)
            if cid != "?" and cid not in extra_by_id:
                extra_by_id[cid] = (it, p.parent)

    search_base = [cache_dir, base_dir]
    for r in records:
        cid = r["id"]
        if cid in extra_by_id:
            it, m_parent = extra_by_id[cid]
            roots = [m_parent] + search_base
            if not r.get("img_path") and has_record_field(it, IMG_PATH_KEYS):
                p = resolve_path_opt(get_record_path_field(it, IMG_PATH_KEYS), roots, False, True)
                if p is not None:
                    r["img_path"] = str(p)
            if not r.get("gt_path") and has_record_field(it, GT_PATH_KEYS):
                p = resolve_path_opt(get_record_path_field(it, GT_PATH_KEYS), roots, False, True)
                if p is not None:
                    r["gt_path"] = str(p)
            if r.get("bbox") is None and parse_bbox(it) is not None:
                r["bbox"] = list(parse_bbox(it))
            if not r.get("spacing") and it.get("spacing"):
                r["spacing"] = it.get("spacing")
            if r.get("orig_shape") is None and it.get("orig_shape") is not None:
                r["orig_shape"] = it.get("orig_shape")
            for coord_k in ("wt_coords_path", "tc_coords_path", "et_coords_path"):
                if not r.get(coord_k) and it.get(coord_k):
                    cp = resolve_path_opt(it.get(coord_k), roots, False, True)
                    if cp is not None:
                        r[coord_k] = str(cp)
    return chosen_manifest


def load_u2_oof_cases(args, base_dir, u2_input_source):
    cache_dir = Path(args.train_cache_dir) if args.train_cache_dir else (base_dir / "resuuu_cache")
    if not cache_dir.is_absolute():
        cache_dir = base_dir / cache_dir
    raw_u2_oof = args.u2_oof_dir if args.u2_oof_dir is not None else "resuuu_oof_preds/u2"
    u2_oof_dir = Path(raw_u2_oof) if Path(raw_u2_oof).is_absolute() else base_dir / raw_u2_oof

    u2_manifest_path = None
    if args.u2_oof_manifest:
        mp = Path(args.u2_oof_manifest)
        if not mp.is_absolute():
            mp = base_dir / mp
        if not mp.is_file():
            raise FileNotFoundError(f"Explicit --u2-oof-manifest not found: {mp}")
        u2_manifest_path = mp
        if not args.u2_oof_dir_explicit:
            u2_oof_dir = mp.parent
    else:
        if not u2_oof_dir.is_dir() and not args.u2_oof_dir_explicit:
            alt_dir = base_dir / "resuuu_oof" / "u2"
            if alt_dir.is_dir():
                log(f"Default U2 OOF cache {u2_oof_dir} not found; falling back to legacy {alt_dir}.")
                u2_oof_dir = alt_dir
        cand_mp = u2_oof_dir / "u2_oof_manifest.json"
        if cand_mp.is_file():
            u2_manifest_path = cand_mp

    _guard_not_test_path(u2_oof_dir, "U2")
    _guard_not_test_path(u2_manifest_path, "U2")

    if not u2_oof_dir.is_dir():
        raise FileNotFoundError(
            f"Missing U2 OOF cache directory: {u2_oof_dir}. Run complete_u2.py --mode oof first."
        )

    u1_dir_override = None
    if args.u1_oof_dir is not None:
        u1_dir_override = Path(args.u1_oof_dir)
        if not u1_dir_override.is_absolute():
            u1_dir_override = base_dir / u1_dir_override
        _guard_not_test_path(u1_dir_override, "U1")

    u1_mp_override = None
    if args.u1_oof_manifest:
        u1_mp_override = Path(args.u1_oof_manifest)
        if not u1_mp_override.is_absolute():
            u1_mp_override = base_dir / u1_mp_override
        if not u1_mp_override.is_file():
            raise FileNotFoundError(f"Explicit --u1-oof-manifest not found: {u1_mp_override}")
        _guard_not_test_path(u1_mp_override, "U1")
        if u1_dir_override is None:
            u1_dir_override = u1_mp_override.parent

    train_manifest_override = (
        (Path(args.train_manifest) if Path(args.train_manifest).is_absolute() else base_dir / args.train_manifest)
        if args.train_manifest
        else None
    )
    if args.train_manifest and not train_manifest_override.is_file():
        raise FileNotFoundError(f"Explicit --train-manifest not found: {train_manifest_override}")

    def _read_u1_manifest_fmap(cand_u1_dir, cand_u1_mp):
        mp = cand_u1_mp
        if mp is None and cand_u1_dir is not None and (cand_u1_dir / "u1_oof_manifest.json").is_file():
            mp = cand_u1_dir / "u1_oof_manifest.json"
        if mp is None or not mp.is_file():
            return None, {}
        _guard_not_test_path(mp, "U1")
        with open(mp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        stage = str(obj.get("stage", "")).lower()
        if "test" in stage:
            raise ValueError(f"Refusing to generate U3 OOF from non-OOF U1 manifest stage={obj.get('stage')!r}: {mp}")
        n_miss = int(obj.get("n_missing_ids", 0) or 0)
        if n_miss > 0 and not args.allow_partial_oof:
            raise ValueError(
                f"U1 OOF manifest {mp} reports n_missing_ids={n_miss}. "
                "Finish missing U1 cases or pass --allow-partial-oof."
            )
        fmap = {}
        for c in obj.get("cases", []):
            cid = get_record_id(c)
            if cid != "?" and c.get("fold") is not None:
                fmap[cid] = int(c["fold"])
        return mp, fmap

    if u2_manifest_path is not None:
        with open(u2_manifest_path, "r", encoding="utf-8") as f:
            u2_manifest = json.load(f)
        stage = str(u2_manifest.get("stage", "")).lower()
        if "test" in stage:
            raise ValueError(
                f"Refusing to generate U3 OOF from non-OOF U2 manifest stage={u2_manifest.get('stage')!r} "
                f"from {u2_manifest_path}."
            )
        n_miss_in_manifest = int(u2_manifest.get("n_missing_ids", 0) or 0)
        if n_miss_in_manifest > 0 and not args.allow_partial_oof:
            raise ValueError(
                f"U2 OOF manifest {u2_manifest_path} reports n_missing_ids={n_miss_in_manifest}. "
                "Finish missing U2 cases or pass --allow-partial-oof."
            )

        t_cache_str = u2_manifest.get("train_cache_dir")
        t_manifest_str = u2_manifest.get("train_manifest_path")
        t_cache_resolved = None
        if t_cache_str:
            p_tc = Path(str(t_cache_str).replace("\\", "/"))
            if p_tc.is_dir():
                t_cache_resolved = p_tc

        m_u1_dir = None
        if u2_manifest.get("u1_oof_dir"):
            p_u1 = Path(str(u2_manifest["u1_oof_dir"]).replace("\\", "/"))
            if p_u1.is_dir():
                m_u1_dir = p_u1
        m_u1_mp = None
        if u2_manifest.get("u1_oof_manifest"):
            p_u1m = Path(str(u2_manifest["u1_oof_manifest"]).replace("\\", "/"))
            if p_u1m.is_file():
                m_u1_mp = p_u1m

        resolved_u1_dir = u1_dir_override or m_u1_dir or (base_dir / "resuuu_oof_preds" / "u1")
        if not resolved_u1_dir.is_dir() and u1_dir_override is None and (base_dir / "resuuu_oof" / "u1").is_dir():
            resolved_u1_dir = base_dir / "resuuu_oof" / "u1"
        _guard_not_test_path(resolved_u1_dir, "U1")
        resolved_u1_mp, u1_fold_map = _read_u1_manifest_fmap(resolved_u1_dir, u1_mp_override or m_u1_mp)

        common_roots = [t_cache_resolved, cache_dir, base_dir]
        u2_prob_roots = [u2_oof_dir, u2_manifest_path.parent]
        u2_cond_roots = [u2_oof_dir / "cond_probs", u2_manifest_path.parent / "cond_probs"]
        u2_mask_roots = [u2_oof_dir / "tc_mask", u2_manifest_path.parent / "tc_mask"]
        u1_prob_roots = (
            [u1_dir_override]
            if u1_dir_override is not None
            else [resolved_u1_dir, m_u1_dir, base_dir / "resuuu_oof_preds" / "u1", base_dir / "resuuu_oof" / "u1"]
        )
        u1_mask_roots = [Path(r) / "wt_mask" for r in u1_prob_roots if r is not None]

        records = []
        u2_fold_map = {}
        seen_ids = set()
        for c in u2_manifest.get("cases", []):
            cid = get_record_id(c)
            if cid == "?" or cid in seen_ids:
                continue
            if c.get("fold") is None:
                raise ValueError(f"Case {cid} in {u2_manifest_path} is missing 'fold'.")
            fi = int(c["fold"])
            seen_ids.add(cid)
            u2_fold_map[cid] = fi

            if u1_dir_override is not None and (u1_dir_override / f"{cid}.npy").is_file():
                u1_prob_p = u1_dir_override / f"{cid}.npy"
            else:
                u1_prob_p = resolve_path_opt(c.get("u1_prob_path"), u1_prob_roots, True, False)
                if u1_prob_p is None and (resolved_u1_dir / f"{cid}.npy").is_file():
                    u1_prob_p = resolved_u1_dir / f"{cid}.npy"
            _guard_not_test_path(u1_prob_p, "U1")

            u1_mask_p = None
            if u1_dir_override is not None and (u1_dir_override / "wt_mask" / f"{cid}.npy").is_file():
                u1_mask_p = u1_dir_override / "wt_mask" / f"{cid}.npy"
            else:
                u1_mask_p = resolve_path_opt(c.get("u1_mask_path"), u1_mask_roots, True, False)
                if u1_mask_p is None and (resolved_u1_dir / "wt_mask" / f"{cid}.npy").is_file():
                    u1_mask_p = resolved_u1_dir / "wt_mask" / f"{cid}.npy"

            u2_prob_p = resolve_path_opt(c.get("u2_prob_path"), u2_prob_roots, True, False)
            if u2_prob_p is None and (u2_oof_dir / f"{cid}.npy").is_file():
                u2_prob_p = u2_oof_dir / f"{cid}.npy"
            u2_cond_p = resolve_path_opt(c.get("u2_cond_prob_path"), u2_cond_roots, True, False)
            if u2_cond_p is None and (u2_oof_dir / "cond_probs" / f"{cid}.npy").is_file():
                u2_cond_p = u2_oof_dir / "cond_probs" / f"{cid}.npy"
            u2_mask_p = resolve_path_opt(c.get("u2_mask_path"), u2_mask_roots, True, False)
            if u2_mask_p is None and (u2_oof_dir / "tc_mask" / f"{cid}.npy").is_file():
                u2_mask_p = u2_oof_dir / "tc_mask" / f"{cid}.npy"
            _guard_not_test_path(u2_prob_p, "U2")
            _guard_not_test_path(u2_cond_p, "U2")

            u2_active_p = u2_cond_p if u2_input_source == "cond" else u2_prob_p
            if u2_active_p is None:
                hint = "without --no-save-cond" if u2_input_source == "cond" else ""
                raise FileNotFoundError(
                    f"Missing U2 OOF ({u2_input_source}) file for {cid} in {u2_oof_dir}. "
                    f"Run complete_u2.py --mode oof {hint}."
                )

            img_p = resolve_path_opt(c.get("img_path"), common_roots, False, True)
            raw_gt = c.get("gt_path") or c.get("seg_path") or c.get("label_path")
            gt_p = resolve_path_opt(raw_gt, common_roots, False, True)

            records.append({
                "id": cid,
                "fold": fi,
                "img_path": str(img_p) if img_p is not None else None,
                "gt_path": str(gt_p) if gt_p is not None else None,
                "u1_prob_path": str(u1_prob_p) if u1_prob_p is not None else str(resolved_u1_dir / f"{cid}.npy"),
                "u1_mask_path": str(u1_mask_p) if u1_mask_p is not None else None,
                "u2_prob_path": str(u2_prob_p) if u2_prob_p is not None else None,
                "u2_cond_prob_path": str(u2_cond_p) if u2_cond_p is not None else None,
                "u2_active_prob_path": str(u2_active_p),
                "u2_mask_path": str(u2_mask_p) if u2_mask_p is not None else None,
                "bbox": list(parse_bbox(c)) if parse_bbox(c) is not None else None,
                "spacing": c.get("spacing"),
                "orig_shape": c.get("orig_shape"),
                "gt_mode": c.get("gt_mode"),
                "pred_wt_bbox": c.get("pred_wt_bbox"),
                "gt_wt_bbox": c.get("gt_wt_bbox"),
                "pred_tc_bbox": c.get("pred_tc_bbox"),
                "gt_tc_bbox": c.get("gt_tc_bbox"),
                "gt_et_bbox": c.get("gt_et_bbox"),
                "wt_coords_path": c.get("wt_coords_path"),
                "tc_coords_path": c.get("tc_coords_path"),
                "et_coords_path": c.get("et_coords_path"),
            })

        t_manifest_cands = [
            train_manifest_override,
            str(t_manifest_str).replace("\\", "/") if t_manifest_str else None,
            str(t_cache_resolved / "manifest.json") if t_cache_resolved else None,
            str(cache_dir / "manifest.json"),
        ]
        chosen_tm = _enrich_from_train_manifests(records, t_manifest_cands, base_dir, t_cache_resolved or cache_dir)
        meta = {
            "source_mode": "u2_oof_manifest",
            "train_cache_dir": t_cache_resolved or cache_dir,
            "train_manifest_path": chosen_tm,
            "u1_oof_dir": resolved_u1_dir,
            "u1_oof_manifest": resolved_u1_mp,
            "u2_oof_dir": u2_oof_dir,
            "u2_oof_manifest": u2_manifest_path,
            "u2_split_source": u2_manifest.get("split_source"),
            "u2_thresh": u2_manifest.get("thresh"),
            "n_missing_in_u2_manifest": n_miss_in_manifest,
        }
        return records, u1_fold_map, u2_fold_map, meta

    # Legacy fallback: no u2_oof_manifest.json
    t_cache_dir, t_manifest_path = find_train_manifest(base_dir, args.train_cache_dir, args.train_manifest)
    with open(t_manifest_path, "r", encoding="utf-8") as f:
        t_records = extract_manifest_records(json.load(f))
    if not t_records:
        raise ValueError(f"No training records found in {t_manifest_path}")

    resolved_u1_dir = u1_dir_override or (base_dir / "resuuu_oof_preds" / "u1")
    if not resolved_u1_dir.is_dir() and u1_dir_override is None and (base_dir / "resuuu_oof" / "u1").is_dir():
        resolved_u1_dir = base_dir / "resuuu_oof" / "u1"
    _guard_not_test_path(resolved_u1_dir, "U1")
    resolved_u1_mp, u1_fold_map = _read_u1_manifest_fmap(resolved_u1_dir, u1_mp_override)

    fcsv_path = t_cache_dir / "folds.csv"
    u2_fold_map = {}
    if fcsv_path.is_file():
        for fi, cids in _read_folds_csv(fcsv_path).items():
            for cid in cids:
                u2_fold_map[cid] = fi

    roots = [t_manifest_path.parent, t_cache_dir, base_dir]
    records = []
    for c in t_records:
        cid = get_record_id(c)
        if cid == "?":
            continue
        img_p = resolve_path_opt(get_record_path_field(c, IMG_PATH_KEYS), roots, False, True) if has_record_field(c, IMG_PATH_KEYS) else None
        gt_p = resolve_path_opt(get_record_path_field(c, GT_PATH_KEYS), roots, False, True) if has_record_field(c, GT_PATH_KEYS) else None
        u1_mk = resolved_u1_dir / "wt_mask" / f"{cid}.npy"
        u2_raw = u2_oof_dir / f"{cid}.npy"
        u2_cond = u2_oof_dir / "cond_probs" / f"{cid}.npy"
        u2_mk = u2_oof_dir / "tc_mask" / f"{cid}.npy"
        u2_act = u2_cond if u2_input_source == "cond" else u2_raw
        rec = {
            "id": cid,
            "fold": u2_fold_map.get(cid, u1_fold_map.get(cid, c.get("fold"))),
            "img_path": str(img_p) if img_p is not None else None,
            "gt_path": str(gt_p) if gt_p is not None else None,
            "u1_prob_path": str(resolved_u1_dir / f"{cid}.npy"),
            "u1_mask_path": str(u1_mk) if u1_mk.is_file() else None,
            "u2_prob_path": str(u2_raw) if u2_raw.is_file() else None,
            "u2_cond_prob_path": str(u2_cond) if u2_cond.is_file() else None,
            "u2_active_prob_path": str(u2_act),
            "u2_mask_path": str(u2_mk) if u2_mk.is_file() else None,
            "bbox": list(parse_bbox(c)) if parse_bbox(c) is not None else None,
            "spacing": c.get("spacing"),
            "orig_shape": c.get("orig_shape"),
            "gt_mode": c.get("gt_mode"),
            "pred_wt_bbox": None,
            "gt_wt_bbox": None,
            "pred_tc_bbox": None,
            "gt_tc_bbox": None,
            "gt_et_bbox": None,
        }
        for coord_k in ("wt_coords_path", "tc_coords_path", "et_coords_path"):
            if c.get(coord_k):
                cp = resolve_path_opt(c.get(coord_k), roots, False, True)
                rec[coord_k] = str(cp) if cp is not None else None
        records.append(rec)

    meta = {
        "source_mode": "legacy_cache_manifest",
        "train_cache_dir": t_cache_dir,
        "train_manifest_path": t_manifest_path,
        "u1_oof_dir": resolved_u1_dir,
        "u1_oof_manifest": resolved_u1_mp,
        "u2_oof_dir": u2_oof_dir,
        "u2_oof_manifest": None,
        "u2_split_source": str(fcsv_path) if fcsv_path.is_file() else None,
        "u2_thresh": None,
        "n_missing_in_u2_manifest": 0,
    }
    return records, u1_fold_map, u2_fold_map, meta


def save_score_plot(
    ens_ranked,
    fold_rows,
    gated_ranked,
    case_scores,
    winner_name,
    gated_winner_name,
    select_by,
    hd_unit,
    out_path,
):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14.5, 8.8), facecolor="#111318")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.38, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    metric_col = "combo" if select_by == "combo" else "rubric"
    metric_label = "ET Combo" if metric_col == "combo" else "ET Rubric"

    ordered = list(ens_ranked) + list(fold_rows)
    if gated_ranked:
        ordered = [gated_ranked[0]] + ordered

    labels, vals, colors = [], [], []
    for r in ordered:
        is_g = r["name"] == gated_winner_name and gated_ranked
        nm = r["name"]
        if is_g:
            labels.append(f"{nm} * [GATED]")
            colors.append("#34d399")
        elif nm == winner_name:
            labels.append(f"{nm} * [RAW]")
            colors.append("#22d3ee")
        elif nm.startswith("fold_"):
            labels.append(nm)
            colors.append("#64748b")
        else:
            labels.append(nm)
            colors.append("#a78bfa")
        vals.append(r[metric_col])

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, color=colors, edgecolor="none", height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    spread = max(0.5, max(vals) - min(vals))
    lo = max(0.0, min(vals) - max(0.3, spread * 0.25))
    hi = min(100.0, max(vals) + max(0.3, spread * 0.28))
    if hi - lo < 0.8:
        hi = min(100.0, lo + 0.8)
    ax1.set_xlim(lo, hi)
    ax1.set_xlabel(f"Mean {metric_label}", fontsize=10)
    ax1.set_title(f"Ensembles vs Single Folds (by {select_by})", fontsize=11, pad=8)
    ax1.grid(axis="x", color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax1.set_facecolor("#161922")
    for b, v in zip(bars, vals):
        ax1.text(v + (hi - lo) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8, color="#e5e7eb")

    for r, c, lbl in zip(ordered, colors, labels):
        marker = "s" if "[GATED]" in lbl else ("o" if r["name"].startswith("fold_") else "D")
        size = 105 if "*" in lbl else 56
        ax2.scatter(r["dice"], r["hd95"], s=size, color=c, marker=marker, edgecolors="#ffffff", linewidths=0.6, zorder=3)
        ax2.annotate(r["name"], (r["dice"], r["hd95"]), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#cbd5e1")
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean ET Dice (higher is better)", fontsize=10)
    ax2.set_ylabel(f"Mean ET HD95 {hd_unit} (lower is better)", fontsize=10)
    ax2.set_title("Dice vs HD95 Trade-off", fontsize=11, pad=8)
    ax2.grid(color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax2.set_facecolor("#161922")

    sorted_vals = np.sort(np.array(case_scores, dtype=np.float32))
    x_idx = np.arange(1, len(sorted_vals) + 1)
    mean_v = float(np.mean(sorted_vals))
    med_v = float(np.median(sorted_vals))
    p10_v = float(np.percentile(sorted_vals, 10))
    display_lbl = gated_winner_name if gated_ranked else winner_name
    line_col = "#34d399" if gated_ranked else "#22d3ee"
    ax3.plot(x_idx, sorted_vals, color=line_col, linewidth=1.8, marker="o", markersize=3)
    ax3.axhline(mean_v, color="#f59e0b", linestyle="--", linewidth=1.2, label=f"Mean: {mean_v:.3f}")
    ax3.axhline(med_v, color="#22d3ee", linestyle=":", linewidth=1.2, label=f"Median: {med_v:.3f}")
    ax3.axhline(p10_v, color="#f87171", linestyle="-.", linewidth=1.0, label=f"P10: {p10_v:.3f}")
    ax3.set_xlabel("Test Cases (sorted worst to best)", fontsize=10)
    ax3.set_ylabel(f"Case {metric_label}", fontsize=10)
    ax3.set_title(f"Per-Case {metric_label} Distribution ({display_lbl}, n={len(sorted_vals)})", fontsize=11, pad=8)
    ax3.grid(color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax3.set_facecolor("#161922")
    ax3.legend(frameon=False, fontsize=9, loc="lower right")

    top_row = gated_ranked[0] if gated_ranked else next(r for r in ordered if r["name"] == winner_name)
    fig.suptitle(
        f"U3 Test Leader: {top_row['name']} | Rubric={top_row['rubric']:.3f} | Combo={top_row['combo']:.3f} | "
        f"Dice={top_row['dice']:.4f} | CondDice={top_row['cond_dice']:.4f} | HD95={top_row['hd95']:.2f}{hd_unit}",
        fontsize=12.0,
        color="#f8fafc",
        y=0.98,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#111318")
    return fig


def save_overlay_plot(samples, winner_name, gated_enabled, thresh, out_path):
    if not samples:
        return None
    plt.style.use("dark_background")
    n = len(samples)
    ncols = 6 if gated_enabled else 5
    fig, axes = plt.subplots(n, ncols, figsize=(3.4 * ncols, 3.6 * n), facecolor="#111318")
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "MRI Slice (T1ce)",
        "GT ET (w/ TC & pTC contour)",
        f"Joint p_ET ({winner_name})",
        "Fold Disagreement (Std)",
        "Raw Error (TP/FP/FN)",
    ]
    if gated_enabled:
        col_titles.append("Gated Error (ET Gate)")

    for ri, s in enumerate(samples):
        mri = s["mri"]
        gt_et = s["gt_et"]
        gt_tc = s["gt_tc"]
        ptc_mask = s["ptc"] >= thresh
        prob = s["prob"]
        std = s["std"]
        pred = prob >= thresh

        lo, hi = np.percentile(mri[mri > mri.min()], [1, 99]) if (mri > mri.min()).any() else (mri.min(), mri.max())
        mri_n = np.clip((mri - lo) / max(1e-6, hi - lo), 0.0, 1.0)

        err = np.zeros((*mri.shape, 3), dtype=np.float32)
        err[pred & gt_et] = (0.15, 0.85, 0.35)
        err[pred & ~gt_et] = (0.95, 0.25, 0.25)
        err[~pred & gt_et] = (0.98, 0.82, 0.15)

        ax_row = axes[ri]
        ax_row[0].imshow(mri_n.T, cmap="gray", origin="lower")

        ax_row[1].imshow(mri_n.T, cmap="gray", origin="lower")
        if gt_tc.any():
            ax_row[1].imshow(np.ma.masked_where(~gt_tc.T, gt_tc.T), cmap="Blues", alpha=0.28, origin="lower", vmin=0, vmax=1)
        if gt_et.any():
            ax_row[1].imshow(np.ma.masked_where(~gt_et.T, gt_et.T), cmap="autumn", alpha=0.72, origin="lower", vmin=0, vmax=1)
        if ptc_mask.any() and not ptc_mask.all():
            ax_row[1].contour(ptc_mask.T.astype(np.float32), levels=[0.5], colors=["#22d3ee"], linewidths=0.8, origin="lower")

        im_p = ax_row[2].imshow(prob.T, cmap="inferno", origin="lower", vmin=0.0, vmax=1.0)
        im_s = ax_row[3].imshow(std.T, cmap="viridis", origin="lower", vmin=0.0, vmax=max(0.15, float(std.max())))

        ax_row[4].imshow(mri_n.T, cmap="gray", origin="lower")
        ax_row[4].imshow(np.transpose(err, (1, 0, 2)), alpha=0.65, origin="lower")
        if ptc_mask.any() and not ptc_mask.all():
            ax_row[4].contour(ptc_mask.T.astype(np.float32), levels=[0.5], colors=["#22d3ee"], linewidths=0.6, linestyles="--", origin="lower")

        ylabel = (
            f"{s['tag']}\n{s['id']}\nz={s['slice_idx']} [{s['flag']}]\n"
            f"RawR={s['rubric']:.2f} (D={s['dice']:.3f} CD={s['cond_dice']:.3f} H={s['hd95']:.1f})"
        )
        if gated_enabled and s.get("gated_prob") is not None:
            pred_g = s["gated_prob"] >= thresh
            err_g = np.zeros((*mri.shape, 3), dtype=np.float32)
            err_g[pred_g & gt_et] = (0.15, 0.85, 0.35)
            err_g[pred_g & ~gt_et] = (0.95, 0.25, 0.25)
            err_g[~pred_g & gt_et] = (0.98, 0.82, 0.15)
            dropped_2d = pred & ~pred_g
            err_g[dropped_2d] = (0.25, 0.72, 1.0)
            ax_row[5].imshow(mri_n.T, cmap="gray", origin="lower")
            ax_row[5].imshow(np.transpose(err_g, (1, 0, 2)), alpha=0.68, origin="lower")
            delta_r = s["gated_rubric"] - s["rubric"]
            ylabel += (
                f"\nGateR={s['gated_rubric']:.2f} ({delta_r:+.2f})\n"
                f"drop={s['n_cc_removed']}cc ({s['voxels_removed']}v)"
            )

        ax_row[0].set_ylabel(ylabel, fontsize=7.6, color="#e5e7eb")
        for ci in range(ncols):
            ax_row[ci].set_xticks([])
            ax_row[ci].set_yticks([])
            if ri == 0:
                ax_row[ci].set_title(col_titles[ci], fontsize=9.4, color="#f3f4f6", pad=8)

        fig.colorbar(im_p, ax=ax_row[2], fraction=0.046, pad=0.02)
        fig.colorbar(im_s, ax=ax_row[3], fraction=0.046, pad=0.02)

    title_extra = " | Cyan fill=Dropped by ET Gate" if gated_enabled else ""
    fig.suptitle(
        f"U3 Visual Check ({winner_name}, thresh={thresh:.2f}) | Green=TP, Red=FP, Yellow=FN, Cyan line=U2 p_TC{title_extra}",
        fontsize=11.4,
        color="#f8fafc",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#111318")
    return fig


def load_u3_models(ckpts, keep_on_gpu, device):
    models = []
    fold_ids = []
    fold_rubric_scores = []
    fold_combo_scores = []
    fold_cond_scores = []
    fold_epochs = []
    ckpt_val_ids = {}
    ckpt_tc_labels = []
    ckpt_et_labels = []
    ckpt_u2_sources = []
    ckpt_select_metrics = []
    ckpt_u1_dirs = {}
    ckpt_u2_dirs = {}

    for f, p in ckpts:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        m = build_model_from_ckpt(raw)
        if keep_on_gpu:
            m.to(device)
        models.append(m)
        fold_ids.append(f)
        fold_rubric_scores.append(float(raw["best_rubric"]) if raw.get("best_rubric") is not None else None)
        fold_combo_scores.append(float(raw["best_combo"]) if raw.get("best_combo") is not None else None)
        fold_cond_scores.append(float(raw["best_cond_dice"]) if raw.get("best_cond_dice") is not None else None)
        fold_epochs.append(raw.get("epoch", "?"))
        vids = raw.get("val_ids") or raw.get("val_cases") or raw.get("config", {}).get("val_ids")
        ckpt_val_ids[f] = [str(x).strip() for x in vids] if isinstance(vids, (list, tuple)) else []
        cfg = raw.get("config", {})
        if cfg.get("tc_labels"):
            ckpt_tc_labels.append(tuple(sorted(set(int(x) for x in cfg["tc_labels"]))))
        if cfg.get("et_label") is not None:
            ckpt_et_labels.append(int(cfg["et_label"]))
        ckpt_u2_sources.append(str(cfg.get("u2_input_source", "joint")))
        if raw.get("select_metric") or cfg.get("select_metric"):
            ckpt_select_metrics.append(str(raw.get("select_metric") or cfg.get("select_metric")))
        if raw.get("u1_oof_dir"):
            ckpt_u1_dirs[f] = str(raw["u1_oof_dir"])
        if raw.get("u2_oof_dir"):
            ckpt_u2_dirs[f] = str(raw["u2_oof_dir"])
        del raw

    return (
        models,
        fold_ids,
        fold_rubric_scores,
        fold_combo_scores,
        fold_cond_scores,
        fold_epochs,
        ckpt_val_ids,
        ckpt_tc_labels,
        ckpt_et_labels,
        ckpt_u2_sources,
        ckpt_select_metrics,
        ckpt_u1_dirs,
        ckpt_u2_dirs,
    )


def _load_u2_test_inputs(rec, img_shape, u2_input_source, u2_thresh):
    p_wt_img = load_prob_map(rec["u1_active_prob_path"], "U1", img_shape, rec)
    if u2_input_source == "cond":
        p_tc_in = load_prob_map(rec["u2_cond_prob_path"], "U2 cond", img_shape, rec)
        if rec.get("u2_active_is_gated") and rec.get("u2_gated_prob_path"):
            p_u2_g = load_prob_map(rec["u2_gated_prob_path"], "U2 gated", img_shape, rec)
            if rec.get("u2_prob_path"):
                p_u2_r = load_prob_map(rec["u2_prob_path"], "U2 raw", img_shape, rec)
                dropped = (p_u2_r >= u2_thresh) & (p_u2_g == 0.0)
            else:
                dropped = p_u2_g == 0.0
            if np.any(dropped):
                p_tc_in = p_tc_in.copy()
                p_tc_in[dropped] = 0.0
        p_tc_joint = (p_tc_in * p_wt_img).astype(np.float32)
    else:
        p_tc_act = load_prob_map(rec["u2_active_prob_path"], "U2", img_shape, rec)
        p_tc_in = np.minimum(p_tc_act, p_wt_img).astype(np.float32)
        p_tc_joint = p_tc_in
    return p_wt_img, p_tc_in, p_tc_joint


def run_test_mode(
    args,
    base_dir,
    models,
    fold_ids,
    weights,
    tc_labels,
    et_label,
    u2_input_source,
    device,
    amp_dtype,
    keep_on_gpu,
    gwin,
):
    test_records, tmeta = load_u2_test_cases(args, base_dir, u2_input_source)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else base_dir / args.out_dir
    save_probs_dir = Path(args.save_probs_dir) if Path(args.save_probs_dir).is_absolute() else base_dir / args.save_probs_dir
    hd_unit = "mm" if args.use_spacing else "vox"

    gate_enabled = (not args.no_gate) and (len(fold_ids) >= 2)
    if (not args.no_gate) and (len(fold_ids) < 2):
        log("Only 1 fold loaded; disabling cross-fold disagreement gate for test evaluation.")

    n_crop_gt = sum(1 for r in test_records if r.get("gt_mode") == "crop")
    n_full_gt = len(test_records) - n_crop_gt
    n_gt_et_pos = sum(1 for r in test_records if r.get("has_gt_et", True))
    log(
        f"Loaded {len(test_records)} test cases from {tmeta['u2_test_manifest']} "
        f"(crop_gt={n_crop_gt}, full_gt={n_full_gt}, manifest_ET+={n_gt_et_pos})"
    )
    log(
        f"U1 test source: pref={tmeta['u1_prob_source_pref']} "
        f"(used gated={tmeta['u1_used_gated_count']}, raw={tmeta['u1_used_raw_count']})"
    )
    log(
        f"U2 test source: winner={tmeta['u2_winner_method']} | gate={tmeta['u2_gate_enabled']} | "
        f"ch5={u2_input_source} | pref={tmeta['u2_prob_source_pref']} "
        f"(used gated={tmeta['u2_used_gated_count']}, raw={tmeta['u2_used_raw_count']})"
    )
    log(
        f"U3 test mode | ens_method={args.ens_method} | select_by={args.select_by} | "
        f"tc_labels={tc_labels} et_label={et_label} | et_gate={'ON' if gate_enabled else 'OFF'}"
    )
    if gate_enabled:
        log(
            f"  ET Gate params: std>={args.gate_std_thresh:.3f}, max_prob<{args.gate_max_prob:.3f}, "
            f"min_vote={args.gate_min_vote:.2f}, min_dist={args.gate_min_dist_mm:.1f}{hd_unit}, "
            f"min_vox={args.gate_min_voxels}, keep_largest={not args.gate_allow_drop_largest}, "
            f"conn={args.gate_connectivity}, erode={args.gate_erode_iters}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_fold_preds:
        for f in fold_ids:
            (out_dir / f"fold{f}_preds").mkdir(parents=True, exist_ok=True)

    stage_methods = list(ENS_METHODS) if args.ens_method == "auto" else [args.ens_method]
    save_cond = (not args.no_save_probs) and (not args.no_save_cond)
    save_extra = (not args.no_save_probs) and (not args.no_save_extra_maps)

    cond_dir = save_probs_dir / "cond_probs"
    std_dir = save_probs_dir / "std"
    vote_dir = save_probs_dir / "vote"
    gated_dir = save_probs_dir / "gated_probs"
    mask_dir = save_probs_dir / "et_mask"

    tmp_ens_dir = None
    tmp_cond_dir = None
    tmp_gated_dir = None
    if not args.no_save_probs:
        save_probs_dir.mkdir(parents=True, exist_ok=True)
        if save_cond:
            cond_dir.mkdir(parents=True, exist_ok=True)
        if save_extra:
            std_dir.mkdir(parents=True, exist_ok=True)
            vote_dir.mkdir(parents=True, exist_ok=True)
            if gate_enabled:
                gated_dir.mkdir(parents=True, exist_ok=True)
            if not args.no_save_masks:
                mask_dir.mkdir(parents=True, exist_ok=True)
        if args.ens_method == "auto":
            tmp_ens_dir = save_probs_dir / "_tmp_ens"
            if tmp_ens_dir.exists():
                shutil.rmtree(tmp_ens_dir)
            for ename in stage_methods:
                (tmp_ens_dir / ename).mkdir(parents=True, exist_ok=True)
            if save_cond:
                tmp_cond_dir = save_probs_dir / "_tmp_cond_ens"
                if tmp_cond_dir.exists():
                    shutil.rmtree(tmp_cond_dir)
                for ename in stage_methods:
                    (tmp_cond_dir / ename).mkdir(parents=True, exist_ok=True)
            if save_extra and gate_enabled:
                tmp_gated_dir = save_probs_dir / "_tmp_gated_ens"
                if tmp_gated_dir.exists():
                    shutil.rmtree(tmp_gated_dir)
                for ename in stage_methods:
                    (tmp_gated_dir / ename).mkdir(parents=True, exist_ok=True)

    gate_kwargs = dict(
        thresh=args.thresh,
        std_thresh=args.gate_std_thresh,
        max_prob_thresh=args.gate_max_prob,
        min_vote=args.gate_min_vote,
        min_dist_mm=args.gate_min_dist_mm,
        min_voxels=args.gate_min_voxels,
        keep_largest=(not args.gate_allow_drop_largest),
        erode_iters=args.gate_erode_iters,
        connectivity=args.gate_connectivity,
    )

    raw_names = [f"fold_{f}" for f in fold_ids] + list(ENS_METHODS)
    gated_names = [f"{en}_gated" for en in ENS_METHODS] if gate_enabled else []
    metric_store = {
        m: {"rubric": [], "combo": [], "dice": [], "cond_dice": [], "recall": [], "prec": [], "hd95": [], "flags": []}
        for m in raw_names + gated_names
    }
    per_case_rows = []
    case_meta = []
    t0 = time.time()

    try:
        for idx, rec in enumerate(test_records, start=1):
            cid = rec["id"]
            img, gt_raw, gt_wt, gt_tc, gt_et, zooms, img_path, gt_path = load_cached_case(
                rec, base_dir, tmeta["test_cache_dir"], tc_labels, et_label
            )
            img_shape = tuple(int(s) for s in img.shape[1:])
            p_wt_img, p_tc_in, p_tc_joint_img = _load_u2_test_inputs(rec, img_shape, u2_input_source, tmeta["u2_thresh"])
            vol6 = np.concatenate([img, p_wt_img[None, ...], p_tc_in[None, ...]], axis=0)
            p_tc_eval = align_volume_to_target(p_tc_joint_img, rec, gt_raw.shape)
            spacing = zooms if args.use_spacing else None

            fold_cond_eval = []
            fold_joint_eval = []
            for fi, m in zip(fold_ids, models):
                if device.type == "cuda" and not keep_on_gpu:
                    m.to(device)
                p_cond_img = predict_volume_sw(
                    m, vol6, args.patch, args.overlap, args.sw_batch_size, args.tta, gwin, device, amp_dtype
                )
                if device.type == "cuda" and not keep_on_gpu:
                    m.cpu()
                p_cond_e = align_volume_to_target(p_cond_img, rec, gt_raw.shape)
                p_joint_e = p_cond_e * p_tc_eval
                fold_cond_eval.append(p_cond_e)
                fold_joint_eval.append(p_joint_e)
                if args.save_fold_preds:
                    p_joint_img = p_cond_img * p_tc_joint_img
                    np.save(out_dir / f"fold{fi}_preds" / f"{cid}.npy", p_joint_img.astype(np.float16))
            if device.type == "cuda" and not keep_on_gpu:
                torch.cuda.empty_cache()

            cond_stack = np.stack(fold_cond_eval, axis=0)
            joint_ens, cond_ens, joint_std_map, joint_vote_frac, _ = build_u3_voxel_ensembles(
                cond_stack, p_tc_eval, weights, args.thresh
            )

            if save_extra:
                np.save(std_dir / f"{cid}.npy", crop_to_img_shape(joint_std_map, img_shape, rec).astype(np.float16))
                np.save(vote_dir / f"{cid}.npy", crop_to_img_shape(joint_vote_frac, img_shape, rec).astype(np.float16))

            row = {"id": cid, "gt_mode": rec.get("gt_mode", "unknown"), "has_gt_et": bool(np.any(gt_et))}
            for fi, pc_f, pj_f in zip(fold_ids, fold_cond_eval, fold_joint_eval):
                name = f"fold_{fi}"
                d, rc, pr, hd, rb, cb, cd, fl = compute_et_metrics(
                    pj_f, pc_f, gt_et, gt_tc, thresh=args.thresh, spacing=spacing
                )
                metric_store[name]["rubric"].append(rb)
                metric_store[name]["combo"].append(cb)
                metric_store[name]["dice"].append(d)
                metric_store[name]["cond_dice"].append(cd)
                metric_store[name]["recall"].append(rc)
                metric_store[name]["prec"].append(pr)
                metric_store[name]["hd95"].append(hd)
                metric_store[name]["flags"].append(fl)
                row[f"{name}_rubric"] = rb
                row[f"{name}_combo"] = cb
                row[f"{name}_dice"] = d
                row[f"{name}_cond_dice"] = cd
                row[f"{name}_hd95"] = hd
                row[f"{name}_flag"] = fl

            # Pick visualization slice on peak GT ET area, falling back to GT TC, GT WT, or predicted ET
            et_area = gt_et.sum(axis=(0, 1))
            tc_area = gt_tc.sum(axis=(0, 1))
            wt_area = gt_wt.sum(axis=(0, 1))
            if et_area.max() > 0:
                fixed_z = int(np.argmax(et_area))
            elif tc_area.max() > 0:
                fixed_z = int(np.argmax(tc_area))
            elif wt_area.max() > 0:
                fixed_z = int(np.argmax(wt_area))
            else:
                fixed_z = None

            slice_info = {}
            gate_info_map = {}

            for ename in ENS_METHODS:
                pj_e = joint_ens[ename]
                pc_e = cond_ens[ename]
                d, rc, pr, hd, rb, cb, cd, fl = compute_et_metrics(
                    pj_e, pc_e, gt_et, gt_tc, thresh=args.thresh, spacing=spacing
                )
                metric_store[ename]["rubric"].append(rb)
                metric_store[ename]["combo"].append(cb)
                metric_store[ename]["dice"].append(d)
                metric_store[ename]["cond_dice"].append(cd)
                metric_store[ename]["recall"].append(rc)
                metric_store[ename]["prec"].append(pr)
                metric_store[ename]["hd95"].append(hd)
                metric_store[ename]["flags"].append(fl)
                row[f"{ename}_rubric"] = rb
                row[f"{ename}_combo"] = cb
                row[f"{ename}_dice"] = d
                row[f"{ename}_cond_dice"] = cd
                row[f"{ename}_recall"] = rc
                row[f"{ename}_prec"] = pr
                row[f"{ename}_hd95"] = hd
                row[f"{ename}_flag"] = fl

                if not args.no_save_probs and ename in stage_methods:
                    pj_save = crop_to_img_shape(pj_e, img_shape, rec).astype(np.float16)
                    if tmp_ens_dir is not None:
                        np.save(tmp_ens_dir / ename / f"{cid}.npy", pj_save)
                    else:
                        np.save(save_probs_dir / f"{cid}.npy", pj_save)
                    if save_cond:
                        pc_save = crop_to_img_shape(pc_e, img_shape, rec).astype(np.float16)
                        if tmp_cond_dir is not None:
                            np.save(tmp_cond_dir / ename / f"{cid}.npy", pc_save)
                        else:
                            np.save(cond_dir / f"{cid}.npy", pc_save)

                if fixed_z is not None:
                    z_e = fixed_z
                else:
                    pred_area = (pj_e >= args.thresh).sum(axis=(0, 1))
                    z_e = int(np.argmax(pred_area)) if pred_area.max() > 0 else gt_raw.shape[2] // 2

                gated_sl = None
                if gate_enabled:
                    p_g, ginfo = apply_component_disagreement_gate(
                        pj_e, joint_std_map, vote_frac=joint_vote_frac, spacing=spacing, **gate_kwargs
                    )
                    # Zero dropped voxels in conditional copy so gated cond_dice reflects the exact same gate
                    dropped = (pj_e >= args.thresh) & (p_g < args.thresh)
                    pc_g = pc_e.copy()
                    if np.any(dropped):
                        pc_g[dropped] = 0.0
                    gd, grc, gpr, ghd, grb, gcb, gcd, gfl = compute_et_metrics(
                        p_g, pc_g, gt_et, gt_tc, thresh=args.thresh, spacing=spacing
                    )
                    gname = f"{ename}_gated"
                    metric_store[gname]["rubric"].append(grb)
                    metric_store[gname]["combo"].append(gcb)
                    metric_store[gname]["dice"].append(gd)
                    metric_store[gname]["cond_dice"].append(gcd)
                    metric_store[gname]["recall"].append(grc)
                    metric_store[gname]["prec"].append(gpr)
                    metric_store[gname]["hd95"].append(ghd)
                    metric_store[gname]["flags"].append(gfl)
                    row[f"{gname}_rubric"] = grb
                    row[f"{gname}_combo"] = gcb
                    row[f"{gname}_dice"] = gd
                    row[f"{gname}_cond_dice"] = gcd
                    row[f"{gname}_recall"] = grc
                    row[f"{gname}_prec"] = gpr
                    row[f"{gname}_hd95"] = ghd
                    row[f"{gname}_flag"] = gfl
                    row[f"{gname}_cc_removed"] = ginfo["n_cc_removed"]
                    row[f"{gname}_vox_removed"] = ginfo["voxels_removed"]
                    gate_info_map[ename] = ginfo

                    if save_extra and ename in stage_methods:
                        pg_save = crop_to_img_shape(p_g, img_shape, rec).astype(np.float16)
                        if tmp_gated_dir is not None:
                            np.save(tmp_gated_dir / ename / f"{cid}.npy", pg_save)
                        else:
                            np.save(gated_dir / f"{cid}.npy", pg_save)
                    if args.no_save_probs or not save_extra:
                        gated_sl = p_g[:, :, z_e].astype(np.float16)

                slice_info[ename] = (
                    z_e,
                    pj_e[:, :, z_e].astype(np.float16) if args.no_save_probs else None,
                    gated_sl,
                    joint_std_map[:, :, z_e].astype(np.float16),
                    p_tc_eval[:, :, z_e].astype(np.float16),
                )

            per_case_rows.append(row)
            case_meta.append({
                "id": cid,
                "gt_mode": row["gt_mode"],
                "img_path": str(img_path),
                "gt_path": str(gt_path),
                "u1_active_prob_path": rec["u1_active_prob_path"],
                "u1_prob_path": rec.get("u1_prob_path"),
                "u1_gated_prob_path": rec.get("u1_gated_prob_path"),
                "u1_mask_path": rec.get("u1_mask_path"),
                "u2_active_prob_path": rec["u2_active_prob_path"],
                "u2_prob_path": rec.get("u2_prob_path"),
                "u2_cond_prob_path": rec.get("u2_cond_prob_path"),
                "u2_gated_prob_path": rec.get("u2_gated_prob_path"),
                "u2_mask_path": rec.get("u2_mask_path"),
                "img_shape": list(img_shape),
                "gt_shape": [int(s) for s in gt_raw.shape],
                "rec": rec,
                "row": row,
                "slice_info": slice_info,
                "gate_info_map": gate_info_map,
                "zooms": list(zooms) if zooms is not None else None,
            })

            if idx % 5 == 0 or idx == len(test_records):
                best_so_far = min(
                    [
                        {
                            "name": en,
                            "rubric": float(np.mean(metric_store[en]["rubric"])),
                            "combo": float(np.mean(metric_store[en]["combo"])),
                            "dice": float(np.mean(metric_store[en]["dice"])),
                            "cond_dice": float(np.mean(metric_store[en]["cond_dice"])),
                            "hd95": float(np.mean(metric_store[en]["hd95"])),
                        }
                        for en in ENS_METHODS
                    ],
                    key=lambda r: rank_key(r, args.select_by),
                )
                extra_txt = ""
                if gate_enabled:
                    bg = min(
                        [
                            {
                                "name": f"{en}_gated",
                                "rubric": float(np.mean(metric_store[f"{en}_gated"]["rubric"])),
                                "combo": float(np.mean(metric_store[f"{en}_gated"]["combo"])),
                                "dice": float(np.mean(metric_store[f"{en}_gated"]["dice"])),
                                "hd95": float(np.mean(metric_store[f"{en}_gated"]["hd95"])),
                            }
                            for en in ENS_METHODS
                        ],
                        key=lambda r: rank_key(r, args.select_by),
                    )
                    extra_txt = f" | gated_leader={bg['name']} Rubric={bg['rubric']:.3f} HD95={bg['hd95']:.2f}{hd_unit}"
                log(
                    f"[{idx}/{len(test_records)}] {cid} ({row['gt_mode']}) | leader={best_so_far['name']} "
                    f"Rubric={best_so_far['rubric']:.3f} Combo={best_so_far['combo']:.3f} "
                    f"Dice={best_so_far['dice']:.4f} CondD={best_so_far['cond_dice']:.4f} "
                    f"HD95={best_so_far['hd95']:.2f}{hd_unit}{extra_txt}"
                )

        elapsed = time.time() - t0
        agg_rows = []
        for name in raw_names + gated_names:
            ms = metric_store[name]
            e_ok, e_fp, e_fn = count_empty_flags(ms["flags"])
            agg_rows.append({
                "name": name,
                "rubric": float(np.mean(ms["rubric"])),
                "combo": float(np.mean(ms["combo"])),
                "dice": float(np.mean(ms["dice"])),
                "cond_dice": float(np.mean(ms["cond_dice"])),
                "recall": float(np.mean(ms["recall"])),
                "prec": float(np.mean(ms["prec"])),
                "hd95": float(np.mean(ms["hd95"])),
                "et_empty_ok": e_ok,
                "et_empty_fp": e_fp,
                "et_miss_fn": e_fn,
            })

        fold_rows = [r for r in agg_rows if r["name"].startswith("fold_")]
        ens_ranked = sorted(
            [r for r in agg_rows if r["name"] in ENS_METHODS],
            key=lambda r: rank_key(r, args.select_by),
        )
        gated_ranked = sorted(
            [r for r in agg_rows if r["name"].endswith("_gated")],
            key=lambda r: rank_key(r, args.select_by),
        ) if gate_enabled else []

        best_fold = min(fold_rows, key=lambda r: rank_key(r, args.select_by))
        top_ens = ens_ranked[0]
        winner_row = top_ens if args.ens_method == "auto" else next(r for r in ens_ranked if r["name"] == args.ens_method)
        winner_name = winner_row["name"]
        winner_gated_row = next((r for r in gated_ranked if r["name"] == f"{winner_name}_gated"), None)
        gated_top_row = gated_ranked[0] if gated_ranked else None
        beat_best_fold = rank_key(winner_row, args.select_by) < rank_key(best_fold, args.select_by)

        saved_prob_map = {}
        saved_cond_map = {}
        saved_gated_map = {}
        saved_mask_map = {}
        all_ens_dir = None

        if not args.no_save_probs:
            if tmp_ens_dir is not None:
                for src in sorted((tmp_ens_dir / winner_name).glob("*.npy")):
                    dst = save_probs_dir / src.name
                    safe_move_file(src, dst)
                    saved_prob_map[src.stem] = str(dst)
                if save_cond and tmp_cond_dir is not None:
                    for src in sorted((tmp_cond_dir / winner_name).glob("*.npy")):
                        dst = cond_dir / src.name
                        safe_move_file(src, dst)
                        saved_cond_map[src.stem] = str(dst)
                if save_extra and gate_enabled and tmp_gated_dir is not None:
                    for src in sorted((tmp_gated_dir / winner_name).glob("*.npy")):
                        dst = gated_dir / src.name
                        safe_move_file(src, dst)
                        saved_gated_map[src.stem] = str(dst)
                if args.keep_all_ens_probs:
                    all_ens_dir = out_dir / "all_ens_probs"
                    all_ens_dir.mkdir(parents=True, exist_ok=True)
                    for ename in ENS_METHODS:
                        if ename == winner_name:
                            continue
                        dst_m = all_ens_dir / ename
                        if dst_m.exists():
                            shutil.rmtree(dst_m)
                        shutil.move(str(tmp_ens_dir / ename), str(dst_m))
                        if save_cond and tmp_cond_dir is not None:
                            dst_c = all_ens_dir / f"{ename}_cond"
                            if dst_c.exists():
                                shutil.rmtree(dst_c)
                            shutil.move(str(tmp_cond_dir / ename), str(dst_c))
            else:
                for item in case_meta:
                    cid = item["id"]
                    p = save_probs_dir / f"{cid}.npy"
                    if p.is_file():
                        saved_prob_map[cid] = str(p)
                    if save_cond and (cond_dir / f"{cid}.npy").is_file():
                        saved_cond_map[cid] = str(cond_dir / f"{cid}.npy")
                    if save_extra and gate_enabled and (gated_dir / f"{cid}.npy").is_file():
                        saved_gated_map[cid] = str(gated_dir / f"{cid}.npy")
    finally:
        for td in (tmp_ens_dir, tmp_cond_dir, tmp_gated_dir):
            if td is not None and td.exists():
                shutil.rmtree(td, ignore_errors=True)

    test_u3_cases = []
    et_in_tc_all = []
    et_out_tc_total = 0
    et_out_wt_total = 0
    for item in case_meta:
        cid = item["id"]
        rec = item["rec"]
        img_shape = tuple(item["img_shape"])
        gt_raw = np.load(item["gt_path"])
        ginfo_final = item["gate_info_map"].get(winner_name) if gate_enabled else None

        cov = None
        pred_et_bbox = None
        if cid in saved_prob_map:
            p_active_img = (
                np.load(saved_gated_map[cid]).astype(np.float32)
                if cid in saved_gated_map
                else np.load(saved_prob_map[cid]).astype(np.float32)
            )
            if save_extra and not args.no_save_masks:
                mk_path = mask_dir / f"{cid}.npy"
                np.save(mk_path, (p_active_img >= args.thresh).astype(np.uint8))
                saved_mask_map[cid] = str(mk_path)
            p_wt_img, _, p_tc_joint_img = _load_u2_test_inputs(rec, img_shape, u2_input_source, tmeta["u2_thresh"])
            p_for_cov = align_volume_to_target(p_active_img, rec, gt_raw.shape)
            p_tc_eval = align_volume_to_target(p_tc_joint_img, rec, gt_raw.shape)
            p_wt_eval = align_volume_to_target(p_wt_img, rec, gt_raw.shape)
            cov = compute_et_label_coverage(
                p_for_cov, gt_raw, tc_labels, et_label, p_tc_eval=p_tc_eval, p_wt_eval=p_wt_eval, thresh=args.thresh
            )
            if cov["gt_et_in_pred_tc_frac"] is not None:
                et_in_tc_all.append(cov["gt_et_in_pred_tc_frac"])
            et_out_tc_total += int(cov.get("pred_et_outside_pred_tc_voxels", 0))
            et_out_wt_total += int(cov.get("pred_et_outside_pred_wt_voxels", 0))
            pred_et_bbox = compute_mask_bbox(p_active_img >= args.thresh)

        gt_et_img = crop_to_img_shape(gt_raw == et_label, img_shape, rec, strict=True)
        r = item["row"]
        case_entry = {
            "id": cid,
            "img_path": item["img_path"],
            "gt_path": item["gt_path"],
            "u1_prob_path": item["u1_prob_path"],
            "u1_gated_prob_path": item["u1_gated_prob_path"],
            "u1_active_prob_path": item["u1_active_prob_path"],
            "u1_mask_path": item["u1_mask_path"],
            "u2_prob_path": item["u2_prob_path"],
            "u2_cond_prob_path": item["u2_cond_prob_path"],
            "u2_gated_prob_path": item["u2_gated_prob_path"],
            "u2_active_prob_path": item["u2_active_prob_path"],
            "u2_mask_path": item["u2_mask_path"],
            "u3_prob_path": saved_prob_map.get(cid),
            "u3_cond_prob_path": saved_cond_map.get(cid),
            "u3_gated_prob_path": saved_gated_map.get(cid),
            "u3_std_path": str(std_dir / f"{cid}.npy") if (save_extra and (std_dir / f"{cid}.npy").is_file()) else None,
            "u3_vote_path": str(vote_dir / f"{cid}.npy") if (save_extra and (vote_dir / f"{cid}.npy").is_file()) else None,
            "u3_mask_path": saved_mask_map.get(cid),
            "img_shape": item["img_shape"],
            "gt_shape": item["gt_shape"],
            "orig_shape": rec.get("orig_shape"),
            "bbox": list(parse_bbox(rec)) if parse_bbox(rec) is not None else None,
            "spacing": item["zooms"],
            "gt_mode": item["gt_mode"],
            "pred_wt_bbox": rec.get("pred_wt_bbox"),
            "gt_wt_bbox": rec.get("gt_wt_bbox"),
            "pred_tc_bbox": rec.get("pred_tc_bbox"),
            "gt_tc_bbox": rec.get("gt_tc_bbox"),
            "pred_et_bbox": pred_et_bbox,
            "gt_et_bbox": compute_mask_bbox(gt_et_img),
            "raw_metrics": {
                "rubric": r[f"{winner_name}_rubric"],
                "combo": r[f"{winner_name}_combo"],
                "dice": r[f"{winner_name}_dice"],
                "cond_dice": r[f"{winner_name}_cond_dice"],
                "recall": r[f"{winner_name}_recall"],
                "prec": r[f"{winner_name}_prec"],
                "hd95": r[f"{winner_name}_hd95"],
                "flag": r[f"{winner_name}_flag"],
            },
        }
        if gate_enabled:
            case_entry["gated_metrics"] = {
                "rubric": r[f"{winner_name}_gated_rubric"],
                "combo": r[f"{winner_name}_gated_combo"],
                "dice": r[f"{winner_name}_gated_dice"],
                "cond_dice": r[f"{winner_name}_gated_cond_dice"],
                "recall": r[f"{winner_name}_gated_recall"],
                "prec": r[f"{winner_name}_gated_prec"],
                "hd95": r[f"{winner_name}_gated_hd95"],
                "flag": r[f"{winner_name}_gated_flag"],
            }
            case_entry["gate"] = ginfo_final
        if cov is not None:
            case_entry.update(cov)
        test_u3_cases.append(case_entry)

    df = pd.DataFrame(per_case_rows)
    csv_path = out_dir / "metrics_per_case.csv"
    df.to_csv(csv_path, index=False)

    cmp_col = "combo" if args.select_by == "combo" else "rubric"
    log("")
    log(
        f"=== U3 TEST LEADERBOARD ({len(test_records)} cases, {len(fold_ids)} folds, "
        f"thresh={args.thresh:.2f}, {elapsed:.1f}s) ==="
    )
    header = (
        f"{'Rank':<5} | {'Method':<22} | {'Rubric':>7} | {'vs Fold':>7} | {'Combo':>7} | "
        f"{'Dice':>6} | {'CondD':>6} | {'Rec':>6} | {'Prec':>6} | {f'HD95({hd_unit})':>9} | {'E-ok/FP/FN':>10}"
    )
    log(header)
    log("-" * len(header))
    for r in fold_rows:
        dfold = r[cmp_col] - best_fold[cmp_col]
        ef = f"{r['et_empty_ok']}/{r['et_empty_fp']}/{r['et_miss_fn']}"
        log(
            f"{'-':<5} | {r['name']:<22} | {r['rubric']:7.3f} | {dfold:+7.3f} | {r['combo']:7.3f} | "
            f"{r['dice']:6.4f} | {r['cond_dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:9.2f} | {ef:>10}"
        )
    log("-" * len(header))
    for rk, r in enumerate(ens_ranked, start=1):
        dfold = r[cmp_col] - best_fold[cmp_col]
        ef = f"{r['et_empty_ok']}/{r['et_empty_fp']}/{r['et_miss_fn']}"
        mark = " * RAW WINNER" if r["name"] == winner_name else ""
        log(
            f"#{rk:<4} | {r['name']:<22} | {r['rubric']:7.3f} | {dfold:+7.3f} | {r['combo']:7.3f} | "
            f"{r['dice']:6.4f} | {r['cond_dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:9.2f} | {ef:>10}{mark}"
        )

    if gated_ranked:
        log("-" * len(header))
        for rk, r in enumerate(gated_ranked, start=1):
            base_nm = r["name"][: -len("_gated")]
            raw_r = next(x for x in ens_ranked if x["name"] == base_nm)
            d_raw = r[cmp_col] - raw_r[cmp_col]
            ef = f"{r['et_empty_ok']}/{r['et_empty_fp']}/{r['et_miss_fn']}"
            mark = " * GATED TOP" if rk == 1 else ""
            log(
                f"G#{rk:<3} | {r['name']:<22} | {r['rubric']:7.3f} | {d_raw:+7.3f} | {r['combo']:7.3f} | "
                f"{r['dice']:6.4f} | {r['cond_dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:9.2f} | {ef:>10}{mark}"
            )
        log(f"(Note: 'vs Fold' column in G# rows shows {cmp_col} delta vs that same method's ungated score.)")

    log("")
    mode_txt = f"auto-selected by {args.select_by}" if args.ens_method == "auto" else "manual override"
    log(f"=== RAW WINNER ({mode_txt}): {winner_name} ===")
    log(
        f"Rubric={winner_row['rubric']:.3f} | Combo={winner_row['combo']:.3f} | Dice={winner_row['dice']:.4f} | "
        f"CondDice={winner_row['cond_dice']:.4f} | Rec={winner_row['recall']:.4f} | "
        f"Prec={winner_row['prec']:.4f} | HD95={winner_row['hd95']:.2f}{hd_unit} | "
        f"E-ok/FP/FN={winner_row['et_empty_ok']}/{winner_row['et_empty_fp']}/{winner_row['et_miss_fn']}"
    )
    if beat_best_fold:
        log(
            f"Beats best single fold ({best_fold['name']}): "
            f"Rubric {winner_row['rubric'] - best_fold['rubric']:+.3f} | "
            f"Combo {winner_row['combo'] - best_fold['combo']:+.3f} | "
            f"Dice {winner_row['dice'] - best_fold['dice']:+.4f} | "
            f"HD95 {winner_row['hd95'] - best_fold['hd95']:+.2f}{hd_unit}"
        )
    else:
        log(
            f"Note: best single fold ({best_fold['name']}) beat or tied {winner_name}: "
            f"Rubric {winner_row['rubric'] - best_fold['rubric']:+.3f} | "
            f"Combo {winner_row['combo'] - best_fold['combo']:+.3f} | "
            f"Dice {winner_row['dice'] - best_fold['dice']:+.4f} | "
            f"HD95 {winner_row['hd95'] - best_fold['hd95']:+.2f}{hd_unit}"
        )

    if et_in_tc_all:
        log(
            f"Hierarchy Check — GT ET inside Pred TC: "
            f"mean={np.mean(et_in_tc_all):.4f} | p10={np.percentile(et_in_tc_all, 10):.4f} | "
            f"PredET outside PredTC={et_out_tc_total} vox | outside PredWT={et_out_wt_total} vox"
        )

    gate_audit = None
    if gate_enabled and winner_gated_row is not None:
        deltas = []
        n_mod, total_cc_rm, total_vox_rm = 0, 0, 0
        for item in case_meta:
            r = item["row"]
            dr = r[f"{winner_name}_gated_rubric"] - r[f"{winner_name}_rubric"]
            gi = item["gate_info_map"][winner_name]
            if gi["n_cc_removed"] > 0:
                n_mod += 1
                total_cc_rm += gi["n_cc_removed"]
                total_vox_rm += gi["voxels_removed"]
                deltas.append((dr, item["id"], gi["n_cc_removed"], gi["voxels_removed"]))
        n_imp = sum(1 for d in deltas if d[0] > 1e-6)
        n_hurt = sum(1 for d in deltas if d[0] < -1e-6)
        gate_audit = {
            "cases_modified": n_mod,
            "cases_improved": n_imp,
            "cases_hurt": n_hurt,
            "total_cc_removed": total_cc_rm,
            "total_voxels_removed": total_vox_rm,
            "rubric_delta": float(winner_gated_row["rubric"] - winner_row["rubric"]),
            "combo_delta": float(winner_gated_row["combo"] - winner_row["combo"]),
            "dice_delta": float(winner_gated_row["dice"] - winner_row["dice"]),
            "hd95_delta": float(winner_gated_row["hd95"] - winner_row["hd95"]),
        }
        log("")
        log(f"=== ET DISAGREEMENT GATE ON {winner_name} ===")
        log(
            f"Gated Rubric={winner_gated_row['rubric']:.3f} ({gate_audit['rubric_delta']:+.3f}) | "
            f"Combo={winner_gated_row['combo']:.3f} ({gate_audit['combo_delta']:+.3f}) | "
            f"Dice={winner_gated_row['dice']:.4f} ({gate_audit['dice_delta']:+.4f}) | "
            f"HD95={winner_gated_row['hd95']:.2f}{hd_unit} ({gate_audit['hd95_delta']:+.2f}{hd_unit}) | "
            f"E-ok/FP/FN={winner_gated_row['et_empty_ok']}/{winner_gated_row['et_empty_fp']}/{winner_gated_row['et_miss_fn']}"
        )
        log(
            f"Modified {n_mod}/{len(test_records)} cases | removed {total_cc_rm} cc ({total_vox_rm} vox) | "
            f"improved={n_imp} hurt={n_hurt}"
        )
        if deltas:
            deltas.sort(key=lambda x: x[0])
            log(f"  Biggest drop: {deltas[0][1]} ({deltas[0][0]:+.3f}, {deltas[0][2]}cc/{deltas[0][3]}v)")
            log(f"  Biggest gain: {deltas[-1][1]} ({deltas[-1][0]:+.3f}, {deltas[-1][2]}cc/{deltas[-1][3]}v)")

    display_metric_key = f"{winner_name}_gated" if gate_enabled else winner_name
    w_stats = {
        k: summarize_array(metric_store[winner_name][k])
        for k in ("rubric", "combo", "dice", "cond_dice", "recall", "prec", "hd95")
    }
    w_gated_stats = {
        k: summarize_array(metric_store[f"{winner_name}_gated"][k])
        for k in ("rubric", "combo", "dice", "cond_dice", "recall", "prec", "hd95")
    } if gate_enabled else None

    winner_cases = []
    for item in case_meta:
        r = item["row"]
        z_w, raw_sl, gated_sl, std_sl, ptc_sl = item["slice_info"][winner_name]
        gi = item["gate_info_map"].get(winner_name) if gate_enabled else None
        winner_cases.append({
            "id": item["id"],
            "img_path": item["img_path"],
            "gt_path": item["gt_path"],
            "rec": item["rec"],
            "rubric": r[f"{winner_name}_rubric"],
            "combo": r[f"{winner_name}_combo"],
            "dice": r[f"{winner_name}_dice"],
            "cond_dice": r[f"{winner_name}_cond_dice"],
            "hd95": r[f"{winner_name}_hd95"],
            "flag": r[f"{winner_name}_flag"],
            "gated_rubric": r[f"{winner_name}_gated_rubric"] if gate_enabled else None,
            "n_cc_removed": gi["n_cc_removed"] if gi else 0,
            "voxels_removed": gi["voxels_removed"] if gi else 0,
            "prob_path": saved_prob_map.get(item["id"]),
            "gated_prob_path": saved_gated_map.get(item["id"]),
            "raw_slice": raw_sl,
            "gated_slice": gated_sl,
            "std_slice": std_sl,
            "ptc_slice": ptc_sl,
            "slice_idx": z_w,
        })

    sorted_cases = sorted(winner_cases, key=lambda x: x[cmp_col])
    log("")
    log(f"Worst 5 cases (raw {winner_name}):")
    for c in sorted_cases[:5]:
        g_txt = f" -> gatedR={c['gated_rubric']:.3f} (drop {c['n_cc_removed']}cc)" if gate_enabled else ""
        log(
            f"  {c['id']} [{c['flag']}]: Rubric={c['rubric']:.3f} Combo={c['combo']:.3f} "
            f"Dice={c['dice']:.4f} CondD={c['cond_dice']:.4f} HD95={c['hd95']:.2f}{hd_unit}{g_txt}"
        )
    log(f"Best 5 cases (raw {winner_name}):")
    for c in sorted_cases[-5:][::-1]:
        g_txt = f" -> gatedR={c['gated_rubric']:.3f} (drop {c['n_cc_removed']}cc)" if gate_enabled else ""
        log(
            f"  {c['id']} [{c['flag']}]: Rubric={c['rubric']:.3f} Combo={c['combo']:.3f} "
            f"Dice={c['dice']:.4f} CondD={c['cond_dice']:.4f} HD95={c['hd95']:.2f}{hd_unit}{g_txt}"
        )

    if len(sorted_cases) == 1:
        picked = [("Single", sorted_cases[0])]
    elif len(sorted_cases) == 2:
        picked = [("Worst", sorted_cases[0]), ("Best", sorted_cases[-1])]
    else:
        picked = [("Worst", sorted_cases[0]), ("Median", sorted_cases[len(sorted_cases) // 2]), ("Best", sorted_cases[-1])]

    overlay_samples = []
    for tag, item in picked:
        img = np.load(item["img_path"])
        ch = args.vis_ch if args.vis_ch < img.shape[0] else img.shape[0] - 1
        gt_raw = np.load(item["gt_path"])
        gt_tc = np.isin(gt_raw, tc_labels)
        gt_et = gt_raw == et_label
        mri_vol = align_volume_to_target(img[ch], item["rec"], gt_raw.shape)
        z = item["slice_idx"]
        if item["prob_path"] is not None:
            prob_vol = align_volume_to_target(np.load(item["prob_path"]).astype(np.float32), item["rec"], gt_raw.shape)
            prob_2d = prob_vol[:, :, z]
        else:
            prob_2d = item["raw_slice"].astype(np.float32)

        gated_2d = None
        if gate_enabled:
            if item["gated_prob_path"] is not None:
                gp_vol = align_volume_to_target(np.load(item["gated_prob_path"]).astype(np.float32), item["rec"], gt_raw.shape)
                gated_2d = gp_vol[:, :, z]
            elif item["gated_slice"] is not None:
                gated_2d = item["gated_slice"].astype(np.float32)

        overlay_samples.append({
            "tag": tag,
            "id": item["id"],
            "slice_idx": z,
            "flag": item["flag"],
            "mri": mri_vol[:, :, z],
            "gt_et": gt_et[:, :, z],
            "gt_tc": gt_tc[:, :, z],
            "ptc": item["ptc_slice"].astype(np.float32),
            "prob": prob_2d,
            "gated_prob": gated_2d,
            "std": item["std_slice"].astype(np.float32),
            "rubric": item["rubric"],
            "combo": item["combo"],
            "dice": item["dice"],
            "cond_dice": item["cond_dice"],
            "hd95": item["hd95"],
            "gated_rubric": item["gated_rubric"],
            "n_cc_removed": item["n_cc_removed"],
            "voxels_removed": item["voxels_removed"],
        })

    score_fig_path = out_dir / "u3_test_scores.png"
    overlay_fig_path = out_dir / "u3_test_overlays.png"
    save_score_plot(
        ens_ranked,
        fold_rows,
        gated_ranked,
        metric_store[display_metric_key][cmp_col],
        winner_name,
        gated_top_row["name"] if gated_top_row else None,
        args.select_by,
        hd_unit,
        score_fig_path,
    )
    save_overlay_plot(overlay_samples, winner_name, gate_enabled, args.thresh, overlay_fig_path)

    test_manifest_path = None
    if not args.no_save_probs:
        test_manifest_path = save_probs_dir / "u3_test_manifest.json"
        with open(test_manifest_path, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "stage": "u3_test_ensemble",
                    "winner_method": winner_name,
                    "folds_used": fold_ids,
                    "fold_weights": {str(f): float(w) for f, w in zip(fold_ids, weights)},
                    "tc_labels": list(tc_labels),
                    "et_label": int(et_label),
                    "u2_input_source": u2_input_source,
                    "u1_test_dir": str(tmeta["u1_test_dir"]),
                    "u2_test_dir": str(tmeta["u2_test_dir"]),
                    "u2_test_manifest": str(tmeta["u2_test_manifest"]),
                    "u1_prob_source_pref": tmeta["u1_prob_source_pref"],
                    "u2_prob_source_pref": tmeta["u2_prob_source_pref"],
                    "thresh": float(args.thresh),
                    "gate_enabled": bool(gate_enabled),
                    "gate_config": gate_kwargs if gate_enabled else None,
                    "cases": test_u3_cases,
                },
                mf,
                indent=2,
            )

    summary = {
        "test_cache_dir": str(tmeta["test_cache_dir"]),
        "u1_test_dir": str(tmeta["u1_test_dir"]),
        "u2_test_dir": str(tmeta["u2_test_dir"]),
        "u2_test_manifest": str(tmeta["u2_test_manifest"]),
        "u2_input_source": u2_input_source,
        "folds_used": fold_ids,
        "fold_weights": {str(f): float(w) for f, w in zip(fold_ids, weights)},
        "tc_labels": list(tc_labels),
        "et_label": int(et_label),
        "n_cases": len(test_records),
        "n_crop_gt": n_crop_gt,
        "n_full_gt": n_full_gt,
        "ens_method_arg": args.ens_method,
        "select_by": args.select_by,
        "selected_method": winner_name,
        "winner": winner_row,
        "winner_gated": winner_gated_row,
        "winner_case_stats": w_stats,
        "winner_gated_case_stats": w_gated_stats,
        "gt_et_in_pred_tc_frac_mean": float(np.mean(et_in_tc_all)) if et_in_tc_all else None,
        "gt_et_in_pred_tc_frac_p10": float(np.percentile(et_in_tc_all, 10)) if et_in_tc_all else None,
        "pred_et_outside_pred_tc_voxels_total": int(et_out_tc_total),
        "pred_et_outside_pred_wt_voxels_total": int(et_out_wt_total),
        "gate_enabled": bool(gate_enabled),
        "gate_config": gate_kwargs if gate_enabled else None,
        "gate_audit": gate_audit,
        "best_single_fold": best_fold,
        "best_ensemble_method": top_ens,
        "best_gated_method": gated_top_row,
        "beat_best_fold": bool(beat_best_fold),
        "ensemble_ranking": ens_ranked,
        "gated_ranking": gated_ranked,
        "thresh": float(args.thresh),
        "overlap": float(args.overlap),
        "tta": int(args.tta),
        "patch": int(args.patch),
        "use_spacing": bool(args.use_spacing),
        "elapsed_s": float(elapsed),
        "methods": {r["name"]: r for r in agg_rows},
        "outputs": {
            "csv": str(csv_path),
            "score_plot": str(score_fig_path),
            "overlay_plot": str(overlay_fig_path),
            "ens_probs_dir": str(save_probs_dir) if not args.no_save_probs else None,
            "cond_probs_dir": str(cond_dir) if save_cond else None,
            "test_u3_manifest": str(test_manifest_path) if test_manifest_path else None,
            "gated_probs_dir": str(gated_dir) if (save_extra and gate_enabled) else None,
            "std_dir": str(std_dir) if save_extra else None,
            "vote_dir": str(vote_dir) if save_extra else None,
            "et_mask_dir": str(mask_dir) if (save_extra and not args.no_save_masks) else None,
            "all_ens_probs_dir": str(all_ens_dir) if all_ens_dir is not None else None,
        },
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as out_f:
        json.dump(summary, out_f, indent=2)

    log("")
    log(f"Saved metrics CSV   : {csv_path}")
    log(f"Saved summary JSON  : {summary_path}")
    log(f"Saved score plot    : {score_fig_path}")
    log(f"Saved overlay plot  : {overlay_fig_path}")
    if not args.no_save_probs:
        log(f"Saved joint p_ET    : {save_probs_dir} ({winner_name}, float16)")
        if save_cond:
            log(f"Saved cond p(ET|TC) : {cond_dir} (float16)")
        if test_manifest_path:
            log(f"Saved test U3 index : {test_manifest_path}")
        if save_extra:
            log(f"Saved std/vote maps : {std_dir} , {vote_dir}")
            if gate_enabled:
                log(f"Saved gated probs   : {gated_dir}")
            if not args.no_save_masks:
                log(f"Saved ET masks      : {mask_dir}")
        if all_ens_dir is not None:
            log(f"Saved other probs   : {all_ens_dir}")


def run_oof_mode(
    args,
    base_dir,
    models,
    fold_ids,
    ckpt_val_ids,
    ckpt_u1_dirs,
    ckpt_u2_dirs,
    ckpt_dir,
    u3_ckpt_dir,
    tc_labels,
    et_label,
    u2_input_source,
    device,
    amp_dtype,
    keep_on_gpu,
    gwin,
):
    u2_records, u1_fold_map, u2_fold_map, meta = load_u2_oof_cases(args, base_dir, u2_input_source)
    rec_by_id = {r["id"]: r for r in u2_records}
    fold_to_ids, split_source = resolve_oof_splits(
        u1_fold_map,
        u2_fold_map,
        ckpt_val_ids,
        base_dir,
        meta["train_cache_dir"],
        ckpt_dir,
        u3_ckpt_dir,
        args.splits_json,
    )

    for fi in fold_ids:
        ck_u1 = ckpt_u1_dirs.get(fi)
        if ck_u1 and Path(ck_u1).resolve() != meta["u1_oof_dir"].resolve():
            log(
                f"Warning: fold {fi} was trained with U1 OOF dir {ck_u1}, "
                f"but complete_u3.py is reading {meta['u1_oof_dir']}."
            )
        ck_u2 = ckpt_u2_dirs.get(fi)
        if ck_u2 and Path(ck_u2).resolve() != meta["u2_oof_dir"].resolve():
            log(
                f"Warning: fold {fi} was trained with U2 OOF dir {ck_u2}, "
                f"but complete_u3.py is reading {meta['u2_oof_dir']}."
            )

    save_oof_dir = Path(args.save_oof_dir) if Path(args.save_oof_dir).is_absolute() else base_dir / args.save_oof_dir
    oof_cond_dir = save_oof_dir / "cond_probs"
    oof_mask_dir = save_oof_dir / "et_mask"
    save_oof_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_cond:
        oof_cond_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_masks:
        oof_mask_dir.mkdir(parents=True, exist_ok=True)
    hd_unit = "mm" if args.use_spacing else "vox"

    log("")
    log("=== U3 LEAK-FREE OOF GENERATION ===")
    log(f"U1 OOF source : {meta['u1_oof_dir']}")
    log(f"U2 OOF source : {meta['u2_oof_dir']} ({meta['source_mode']}, ch5={u2_input_source}, {len(u2_records)} cases)")
    log(f"Split source  : {split_source}")
    log(f"TC / ET labels: TC={tc_labels}, ET={et_label}")
    log(
        f"Output dir    : {save_oof_dir} | save_cond={not args.no_save_cond} | "
        f"thresh={args.thresh:.2f} | resume={args.resume_oof}"
    )
    log(
        "Note: OOF probabilities are raw single-fold predictions "
        "(cross-fold disagreement gate is not applied to single-fold OOF)."
    )

    model_by_fold = {fi: m for fi, m in zip(fold_ids, models)}
    oof_cases = []
    oof_rows = []
    fold_metrics = {}
    missing_ids = []
    t0 = time.time()
    n_done = 0
    n_resumed = 0

    for fi in sorted(fold_to_ids.keys()):
        if fi not in model_by_fold:
            log(f"Skipping fold {fi}: no matching best_u3_fold{fi}.pt checkpoint loaded.")
            continue
        m = model_by_fold[fi]
        val_ids = [cid for cid in fold_to_ids[fi] if cid in rec_by_id]
        miss = [cid for cid in fold_to_ids[fi] if cid not in rec_by_id]
        missing_ids.extend([(fi, cid) for cid in miss])
        if miss:
            if args.allow_partial_oof:
                log(f"  Fold {fi}: {len(miss)} val_ids absent from U2 OOF cache (e.g. {miss[:3]})")
            else:
                raise FileNotFoundError(
                    f"Fold {fi} has {len(miss)} val_ids missing from U2 OOF cache {meta['u2_oof_dir']} "
                    f"(first 5: {miss[:5]}). Pass --allow-partial-oof to skip them."
                )
        if not val_ids:
            log(f"  Fold {fi}: 0 matched validation cases, skipping.")
            continue

        log(f"  Fold {fi}: generating OOF for {len(val_ids)} validation cases using best_u3_fold{fi}.pt")
        if device.type == "cuda" and not keep_on_gpu:
            m.to(device)

        f_rb, f_cb, f_d, f_cd, f_rc, f_pr, f_hd, f_fl, f_etcov = [], [], [], [], [], [], [], [], []
        for idx, cid in enumerate(val_ids, start=1):
            rec = rec_by_id[cid]
            img, gt_raw, gt_wt, gt_tc, gt_et, zooms, img_path, gt_path = load_cached_case(
                rec, base_dir, meta["train_cache_dir"], tc_labels, et_label
            )
            spacing = zooms if args.use_spacing else None
            img_shape = tuple(int(s) for s in img.shape[1:])
            p_wt_img = load_prob_map(rec["u1_prob_path"], "U1", img_shape, rec)
            p_tc_in = load_prob_map(rec["u2_active_prob_path"], f"U2 ({u2_input_source})", img_shape, rec)
            p_tc_joint_img = (
                (p_tc_in * p_wt_img).astype(np.float32)
                if u2_input_source == "cond"
                else np.minimum(p_tc_in, p_wt_img).astype(np.float32)
            )

            prob_path = save_oof_dir / f"{cid}.npy"
            cond_path = oof_cond_dir / f"{cid}.npy"

            p_joint_img = None
            p_cond_img = None
            if args.resume_oof and prob_path.is_file() and (args.no_save_cond or cond_path.is_file()):
                cached_j = np.load(prob_path)
                cached_c = np.load(cond_path) if not args.no_save_cond else None
                if cached_j.shape == img_shape and (args.no_save_cond or cached_c.shape == img_shape):
                    p_joint_img = cached_j.astype(np.float32)
                    if cached_c is not None:
                        p_cond_img = cached_c.astype(np.float32)
                    else:
                        p_cond_img = np.where(
                            p_tc_joint_img > 1e-6,
                            np.clip(p_joint_img / np.maximum(p_tc_joint_img, 1e-6), 0.0, 1.0),
                            0.0,
                        )
                    n_resumed += 1

            if p_joint_img is None:
                vol6 = np.concatenate([img, p_wt_img[None, ...], p_tc_in[None, ...]], axis=0)
                p_cond_img = predict_volume_sw(
                    m, vol6, args.patch, args.overlap, args.sw_batch_size, args.tta, gwin, device, amp_dtype
                )
                p_joint_img = (p_cond_img * p_tc_joint_img).astype(np.float32)
                np.save(prob_path, p_joint_img.astype(np.float16))
                if not args.no_save_cond:
                    np.save(cond_path, p_cond_img.astype(np.float16))
                n_done += 1

            mk_path = None
            if not args.no_save_masks:
                mk_path = oof_mask_dir / f"{cid}.npy"
                if not (args.resume_oof and mk_path.is_file()):
                    np.save(mk_path, (p_joint_img >= args.thresh).astype(np.uint8))

            p_joint_eval = align_volume_to_target(p_joint_img, rec, gt_raw.shape)
            p_cond_eval = align_volume_to_target(p_cond_img, rec, gt_raw.shape)
            p_tc_eval = align_volume_to_target(p_tc_joint_img, rec, gt_raw.shape)
            p_wt_eval = align_volume_to_target(p_wt_img, rec, gt_raw.shape)

            d, rc, pr, hd, rb, cb, cd, fl = compute_et_metrics(
                p_joint_eval, p_cond_eval, gt_et, gt_tc, thresh=args.thresh, spacing=spacing
            )
            cov = compute_et_label_coverage(
                p_joint_eval, gt_raw, tc_labels, et_label, p_tc_eval=p_tc_eval, p_wt_eval=p_wt_eval, thresh=args.thresh
            )

            gt_et_img = crop_to_img_shape(gt_et, img_shape, rec, strict=True)
            pred_et_bbox = compute_mask_bbox(p_joint_img >= args.thresh)

            f_rb.append(rb)
            f_cb.append(cb)
            f_d.append(d)
            f_cd.append(cd)
            f_rc.append(rc)
            f_pr.append(pr)
            f_hd.append(hd)
            f_fl.append(fl)
            if cov["gt_et_in_pred_tc_frac"] is not None:
                f_etcov.append(cov["gt_et_in_pred_tc_frac"])

            row = {
                "id": cid,
                "fold": int(fi),
                "gt_mode": rec.get("gt_mode") or ("crop" if gt_raw.shape == img_shape else "full"),
                "et_rubric": rb,
                "et_combo": cb,
                "et_dice": d,
                "et_cond_dice": cd,
                "et_recall": rc,
                "et_prec": pr,
                "et_hd95": hd,
                "et_flag": fl,
                **cov,
            }
            oof_rows.append(row)
            oof_cases.append({
                "id": cid,
                "fold": int(fi),
                "img_path": str(img_path),
                "gt_path": str(gt_path),
                "u1_prob_path": str(rec["u1_prob_path"]),
                "u1_mask_path": rec.get("u1_mask_path"),
                "u2_prob_path": rec.get("u2_prob_path"),
                "u2_cond_prob_path": rec.get("u2_cond_prob_path"),
                "u2_mask_path": rec.get("u2_mask_path"),
                "u3_prob_path": str(prob_path),
                "u3_cond_prob_path": str(cond_path) if not args.no_save_cond else None,
                "u3_mask_path": str(mk_path) if mk_path is not None else None,
                "wt_coords_path": rec.get("wt_coords_path"),
                "tc_coords_path": rec.get("tc_coords_path"),
                "et_coords_path": rec.get("et_coords_path"),
                "img_shape": list(img_shape),
                "gt_shape": [int(s) for s in gt_raw.shape],
                "orig_shape": rec.get("orig_shape"),
                "bbox": list(parse_bbox(rec)) if parse_bbox(rec) is not None else None,
                "spacing": list(zooms) if zooms is not None else None,
                "gt_mode": row["gt_mode"],
                "pred_wt_bbox": rec.get("pred_wt_bbox"),
                "gt_wt_bbox": rec.get("gt_wt_bbox"),
                "pred_tc_bbox": rec.get("pred_tc_bbox"),
                "gt_tc_bbox": rec.get("gt_tc_bbox"),
                "pred_et_bbox": pred_et_bbox,
                "gt_et_bbox": rec.get("gt_et_bbox") or compute_mask_bbox(gt_et_img),
                "et_rubric": rb,
                "et_combo": cb,
                "et_dice": d,
                "et_cond_dice": cd,
                "et_recall": rc,
                "et_prec": pr,
                "et_hd95": hd,
                "et_flag": fl,
                **cov,
            })

            if idx % 25 == 0 or idx == len(val_ids):
                log(
                    f"    Fold {fi} [{idx}/{len(val_ids)}] | "
                    f"mean Rubric={np.mean(f_rb):.3f} Combo={np.mean(f_cb):.3f} "
                    f"Dice={np.mean(f_d):.4f} CondD={np.mean(f_cd):.4f} HD95={np.mean(f_hd):.2f}{hd_unit}"
                )

        if device.type == "cuda" and not keep_on_gpu:
            m.cpu()
            torch.cuda.empty_cache()

        e_ok, e_fp, e_fn = count_empty_flags(f_fl)
        fold_metrics[str(fi)] = {
            "n_cases": len(val_ids),
            "rubric": float(np.mean(f_rb)),
            "combo": float(np.mean(f_cb)),
            "dice": float(np.mean(f_d)),
            "cond_dice": float(np.mean(f_cd)),
            "recall": float(np.mean(f_rc)),
            "prec": float(np.mean(f_pr)),
            "hd95": float(np.mean(f_hd)),
            "et_empty_ok": e_ok,
            "et_empty_fp": e_fp,
            "et_miss_fn": e_fn,
            "gt_et_in_pred_tc_frac_mean": float(np.mean(f_etcov)) if f_etcov else None,
        }

    if not oof_cases:
        raise RuntimeError("No U3 OOF cases were generated. Check that fold IDs match your U2 OOF manifest.")

    elapsed = time.time() - t0
    oof_df = pd.DataFrame(oof_rows)
    oof_csv_path = save_oof_dir / "oof_metrics_per_case.csv"
    oof_df.to_csv(oof_csv_path, index=False)

    all_rb = [r["et_rubric"] for r in oof_rows]
    all_cb = [r["et_combo"] for r in oof_rows]
    all_d = [r["et_dice"] for r in oof_rows]
    all_cd = [r["et_cond_dice"] for r in oof_rows]
    all_rc = [r["et_recall"] for r in oof_rows]
    all_pr = [r["et_prec"] for r in oof_rows]
    all_hd = [r["et_hd95"] for r in oof_rows]
    all_fl = [r["et_flag"] for r in oof_rows]
    all_et_cov = [r["gt_et_in_pred_tc_frac"] for r in oof_rows if r["gt_et_in_pred_tc_frac"] is not None]
    e_ok_all, e_fp_all, e_fn_all = count_empty_flags(all_fl)
    et_out_tc_all = sum(int(r.get("pred_et_outside_pred_tc_voxels", 0)) for r in oof_rows)
    et_out_wt_all = sum(int(r.get("pred_et_outside_pred_wt_voxels", 0)) for r in oof_rows)

    oof_manifest_path = save_oof_dir / "u3_oof_manifest.json"
    oof_summary_path = save_oof_dir / "oof_summary.json"
    folds_out = {}
    for c in oof_cases:
        folds_out.setdefault(str(c["fold"]), []).append(c["id"])

    with open(oof_manifest_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "stage": "u3_oof_final",
                "train_cache_dir": str(meta["train_cache_dir"]),
                "train_manifest_path": str(meta["train_manifest_path"]) if meta["train_manifest_path"] else None,
                "u1_oof_dir": str(meta["u1_oof_dir"]),
                "u1_oof_manifest": str(meta["u1_oof_manifest"]) if meta["u1_oof_manifest"] else None,
                "u2_oof_dir": str(meta["u2_oof_dir"]),
                "u2_oof_manifest": str(meta["u2_oof_manifest"]) if meta["u2_oof_manifest"] else None,
                "u2_input_source": u2_input_source,
                "split_source": split_source,
                "tc_labels": list(tc_labels),
                "et_label": int(et_label),
                "thresh": float(args.thresh),
                "patch": int(args.patch),
                "overlap": float(args.overlap),
                "tta": int(args.tta),
                "use_spacing": bool(args.use_spacing),
                "folds_used": sorted(int(k) for k in folds_out.keys()),
                "n_cases": len(oof_cases),
                "n_missing_ids": len(missing_ids),
                "folds": {k: sorted(v) for k, v in sorted(folds_out.items())},
                "cases": oof_cases,
            },
            mf,
            indent=2,
        )

    oof_summary = {
        "folds_used": sorted(int(k) for k in folds_out.keys()),
        "n_cases": len(oof_cases),
        "n_inferred": n_done,
        "n_resumed": n_resumed,
        "n_missing_ids": len(missing_ids),
        "elapsed_s": float(elapsed),
        "tc_labels": list(tc_labels),
        "et_label": int(et_label),
        "u2_input_source": u2_input_source,
        "overall": {
            "rubric": float(np.mean(all_rb)),
            "combo": float(np.mean(all_cb)),
            "dice": float(np.mean(all_d)),
            "cond_dice": float(np.mean(all_cd)),
            "recall": float(np.mean(all_rc)),
            "prec": float(np.mean(all_pr)),
            "hd95": float(np.mean(all_hd)),
            "et_empty_ok": e_ok_all,
            "et_empty_fp": e_fp_all,
            "et_miss_fn": e_fn_all,
            "gt_et_in_pred_tc_frac_mean": float(np.mean(all_et_cov)) if all_et_cov else None,
            "gt_et_in_pred_tc_frac_p10": float(np.percentile(all_et_cov, 10)) if all_et_cov else None,
            "pred_et_outside_pred_tc_voxels_total": int(et_out_tc_all),
            "pred_et_outside_pred_wt_voxels_total": int(et_out_wt_all),
        },
        "per_fold": fold_metrics,
        "outputs": {
            "oof_probs_dir": str(save_oof_dir),
            "oof_cond_probs_dir": str(oof_cond_dir) if not args.no_save_cond else None,
            "oof_masks_dir": str(oof_mask_dir) if not args.no_save_masks else None,
            "oof_manifest": str(oof_manifest_path),
            "oof_csv": str(oof_csv_path),
        },
    }
    with open(oof_summary_path, "w", encoding="utf-8") as sf:
        json.dump(oof_summary, sf, indent=2)

    log("")
    log(f"=== U3 OOF SUMMARY ({len(oof_cases)} cases, inferred={n_done}, resumed={n_resumed}, {elapsed:.1f}s) ===")
    log(
        f"Overall: Rubric={oof_summary['overall']['rubric']:.3f} | Combo={oof_summary['overall']['combo']:.3f} | "
        f"Dice={oof_summary['overall']['dice']:.4f} | CondDice={oof_summary['overall']['cond_dice']:.4f} | "
        f"Rec={oof_summary['overall']['recall']:.4f} | Prec={oof_summary['overall']['prec']:.4f} | "
        f"HD95={oof_summary['overall']['hd95']:.2f}{hd_unit} | E-ok/FP/FN={e_ok_all}/{e_fp_all}/{e_fn_all}"
    )
    if all_et_cov:
        log(
            f"Hierarchy Check — GT ET inside Pred TC: "
            f"mean={oof_summary['overall']['gt_et_in_pred_tc_frac_mean']:.4f} | "
            f"p10={oof_summary['overall']['gt_et_in_pred_tc_frac_p10']:.4f} | "
            f"PredET outside PredTC={et_out_tc_all} vox | outside PredWT={et_out_wt_all} vox"
        )
    log(f"Saved OOF joint p_ET : {save_oof_dir} (float16)")
    if not args.no_save_cond:
        log(f"Saved OOF p(ET|TC)   : {oof_cond_dir} (float16)")
    if not args.no_save_masks:
        log(f"Saved OOF ET masks   : {oof_mask_dir} (uint8)")
    log(f"Saved U3 manifest    : {oof_manifest_path}")
    log(f"Saved OOF CSV        : {oof_csv_path}")
    log(f"Saved OOF summary    : {oof_summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="test", choices=("test", "oof", "both"))
    parser.add_argument("--test-cache-dir", type=str, default="resuuu_cache/test_fast")
    parser.add_argument("--u1-test-dir", type=str, default=None, help="Optional override (otherwise read from u2_test_manifest.json)")
    parser.add_argument(
        "--u1-test-prob-source",
        type=str,
        default="auto",
        choices=("auto", "gated", "raw"),
        help="Use u1_active_prob_path from u2_test_manifest (auto), force gated, or force raw",
    )
    parser.add_argument("--u2-test-dir", type=str, default=None, help="Defaults to resuuu_test_preds/u2")
    parser.add_argument("--u2-test-manifest", type=str, default="")
    parser.add_argument(
        "--u2-test-prob-source",
        type=str,
        default="auto",
        choices=("auto", "gated", "raw"),
        help="Use gated U2 test probability map when available (auto), force gated, or force raw",
    )
    parser.add_argument("--train-cache-dir", type=str, default="")
    parser.add_argument("--train-manifest", type=str, default="")
    parser.add_argument("--u1-oof-dir", type=str, default=None, help="Optional override (otherwise read from u2_oof_manifest.json)")
    parser.add_argument("--u1-oof-manifest", type=str, default="")
    parser.add_argument("--u2-oof-dir", type=str, default=None, help="Defaults to resuuu_oof_preds/u2")
    parser.add_argument("--u2-oof-manifest", type=str, default="")
    parser.add_argument("--splits-json", type=str, default="")
    parser.add_argument("--allow-partial-oof", action="store_true")
    parser.add_argument("--tc-labels", type=str, default=None, help="Defaults to checkpoint config tc_labels (or 1,3)")
    parser.add_argument("--et-label", type=int, default=-1, help="Defaults to checkpoint config et_label (or inferred from tc_labels)")
    parser.add_argument("--ckpt-dir", type=str, default="resuuu_ckpts")
    parser.add_argument("--out-dir", type=str, default="resuuu_eval/u3_test")
    parser.add_argument("--save-probs-dir", type=str, default="resuuu_test_preds/u3")
    parser.add_argument("--save-oof-dir", type=str, default="resuuu_oof_preds/u3")
    parser.add_argument("--folds", type=str, default="auto")
    parser.add_argument("--ens-method", type=str, default="auto", choices=("auto",) + ENS_METHODS)
    parser.add_argument("--select-by", type=str, default="rubric", choices=("rubric", "combo", "dice", "hd95"))
    parser.add_argument(
        "--weight-metric",
        type=str,
        default="auto",
        choices=("auto", "rubric", "combo", "equal"),
        help="Metric used to compute fold weights for weighted_prob/weighted_logit",
    )
    parser.add_argument("--weight-temp", type=float, default=2.0)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=0.50)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--tta", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--thresh", type=float, default=0.50)
    parser.add_argument("--vis-ch", type=int, default=1, help="Channel index for MRI overlay (1=T1ce)")
    parser.add_argument("--mem-frac", type=float, default=0.85)
    parser.add_argument("--use-spacing", action="store_true")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--save-fold-preds", action="store_true")
    parser.add_argument("--keep-all-ens-probs", action="store_true")
    parser.add_argument("--no-save-probs", action="store_true")
    parser.add_argument("--no-save-cond", action="store_true")
    parser.add_argument("--no-save-extra-maps", action="store_true")
    parser.add_argument("--no-save-masks", action="store_true")
    parser.add_argument("--resume-oof", action="store_true")
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--gate-std-thresh", type=float, default=0.15)
    parser.add_argument("--gate-max-prob", type=float, default=0.90)
    parser.add_argument("--gate-min-vote", type=float, default=0.0)
    parser.add_argument("--gate-min-dist-mm", type=float, default=10.0)
    parser.add_argument("--gate-min-voxels", type=int, default=0)
    parser.add_argument("--gate-connectivity", type=int, default=3, choices=(1, 2, 3))
    parser.add_argument("--gate-erode-iters", type=int, default=1)
    parser.add_argument("--gate-allow-drop-largest", action="store_true")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    args.u2_test_dir_explicit = args.u2_test_dir is not None
    args.u2_oof_dir_explicit = args.u2_oof_dir is not None
    args.u1_oof_dir_explicit = args.u1_oof_dir is not None

    base_dir = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else base_dir / args.ckpt_dir
    u3_ckpt_dir = ckpt_dir / "u3"
    if not u3_ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing U3 checkpoint dir: {u3_ckpt_dir}")

    ckpts = find_checkpoints(u3_ckpt_dir, args.folds)
    if not ckpts:
        raise FileNotFoundError(f"No best_u3_fold*.pt checkpoints found in {u3_ckpt_dir}")

    log(f"Found {len(ckpts)} U3 checkpoints: {[f for f, _ in ckpts]} | mode={args.mode}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    keep_on_gpu = (device.type == "cuda") and (not args.low_vram)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        log(
            f"GPU={torch.cuda.get_device_name(0)} | AMP={amp_dtype} | keep_on_gpu={keep_on_gpu} | "
            f"patch={args.patch} ov={args.overlap:.2f} tta={args.tta}"
        )
    else:
        amp_dtype = torch.float32
        log(f"Running on CPU | patch={args.patch} ov={args.overlap:.2f} tta={args.tta}")

    (
        models,
        fold_ids,
        fold_rubric_scores,
        fold_combo_scores,
        fold_cond_scores,
        fold_epochs,
        ckpt_val_ids,
        ckpt_tc_labels,
        ckpt_et_labels,
        ckpt_u2_sources,
        ckpt_select_metrics,
        ckpt_u1_dirs,
        ckpt_u2_dirs,
    ) = load_u3_models(ckpts, keep_on_gpu, device)

    uniq_ckpt_tc = sorted(set(ckpt_tc_labels))
    if len(uniq_ckpt_tc) > 1:
        raise ValueError(f"Loaded U3 checkpoints disagree on tc_labels: {uniq_ckpt_tc}")
    if args.tc_labels is not None:
        tc_labels = parse_labels(args.tc_labels)
        if uniq_ckpt_tc and uniq_ckpt_tc[0] != tc_labels:
            log(f"Warning: --tc-labels {tc_labels} differs from checkpoint config {uniq_ckpt_tc[0]}.")
    elif uniq_ckpt_tc:
        tc_labels = uniq_ckpt_tc[0]
    else:
        tc_labels = (1, 3)

    uniq_ckpt_et = sorted(set(ckpt_et_labels))
    if len(uniq_ckpt_et) > 1:
        raise ValueError(f"Loaded U3 checkpoints disagree on et_label: {uniq_ckpt_et}")
    if args.et_label >= 0:
        et_label = infer_et_label(tc_labels, args.et_label)
        if uniq_ckpt_et and uniq_ckpt_et[0] != et_label:
            log(f"Warning: --et-label {et_label} differs from checkpoint config {uniq_ckpt_et[0]}.")
    elif uniq_ckpt_et:
        et_label = infer_et_label(tc_labels, uniq_ckpt_et[0])
    else:
        et_label = infer_et_label(tc_labels, None)

    uniq_u2_src = sorted(set(ckpt_u2_sources))
    if len(uniq_u2_src) > 1:
        raise ValueError(f"Loaded U3 checkpoints disagree on u2_input_source: {uniq_u2_src}")
    u2_input_source = uniq_u2_src[0] if uniq_u2_src else "joint"

    # Determine fold weighting metric
    wm = args.weight_metric
    if wm == "auto":
        uniq_sm = sorted(set(ckpt_select_metrics))
        if len(uniq_sm) == 1 and uniq_sm[0] in ("rubric", "combo"):
            wm = uniq_sm[0]
        elif all(s is not None for s in fold_rubric_scores):
            wm = "rubric"
        elif all(s is not None for s in fold_combo_scores):
            wm = "combo"
        else:
            wm = "equal"

    w_scores = fold_rubric_scores if wm == "rubric" else fold_combo_scores
    weights = compute_fold_weights(w_scores, temp=args.weight_temp, equal=(wm == "equal"))
    log(f"Config resolved: TC={tc_labels}, ET={et_label}, u2_input_source={u2_input_source}, weight_metric={wm} (temp={args.weight_temp})")
    for f, ep, sr, sc, cds, w in zip(fold_ids, fold_epochs, fold_rubric_scores, fold_combo_scores, fold_cond_scores, weights):
        sr_txt = f"{sr:.3f}" if sr is not None else "n/a"
        sc_txt = f"{sc:.3f}" if sc is not None else "n/a"
        cd_txt = f"{cds:.4f}" if cds is not None else "n/a"
        log(f"  Fold {f}: ep={ep} | saved_val_rubric={sr_txt} | saved_val_combo={sc_txt} | saved_cond_dice={cd_txt} | weight={w:.4f}")

    gwin = make_gaussian_window(args.patch, 0.25, device)

    if args.mode in ("test", "both"):
        run_test_mode(
            args,
            base_dir,
            models,
            fold_ids,
            weights,
            tc_labels,
            et_label,
            u2_input_source,
            device,
            amp_dtype,
            keep_on_gpu,
            gwin,
        )

    if args.mode in ("oof", "both"):
        run_oof_mode(
            args,
            base_dir,
            models,
            fold_ids,
            ckpt_val_ids,
            ckpt_u1_dirs,
            ckpt_u2_dirs,
            ckpt_dir,
            u3_ckpt_dir,
            tc_labels,
            et_label,
            u2_input_source,
            device,
            amp_dtype,
            keep_on_gpu,
            gwin,
        )

    if args.mode in ("test", "both") and (not args.no_show) and matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()