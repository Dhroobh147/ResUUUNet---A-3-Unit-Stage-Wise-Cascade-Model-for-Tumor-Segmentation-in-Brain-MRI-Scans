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
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects, generate_binary_structure, label as cc_label
import torch
import torch.nn as nn
import torch.nn.functional as F

HD95_MAX = 373.128664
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
    "oof_summary.json",
    "summary.json",
    "metrics.json",
    "splits.json",
    "folds.json",
    "cv_splits.json",
    "kfold_splits.json",
    "u1_splits.json",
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
        in_ch=4,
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
def predict_volume_sw(model, vol_4hwd, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype):
    model.eval()
    padded, sl = pad_to_min_4d(vol_4hwd.astype(np.float32, copy=False), patch)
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


def compute_wt_metrics(prob, gt_wt, thresh=0.50, spacing=None):
    p = prob >= thresh
    g = gt_wt.astype(bool)
    ps = int(p.sum())
    gs = int(g.sum())
    if ps == 0 and gs == 0:
        return 1.0, 1.0, 1.0, 0.0, 100.0
    if ps == 0 or gs == 0:
        return 0.0, 0.0 if gs > 0 else 1.0, 0.0 if ps > 0 else 1.0, HD95_MAX, 0.0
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
    combo = 50.0 * dice + 50.0 * max(0.0, 1.0 - hd95 / HD95_MAX)
    return float(dice), float(rec), float(prec), float(hd95), float(combo)


def compute_mask_bbox(mask_bool):
    if not np.any(mask_bool):
        return None
    idx = np.argwhere(mask_bool)
    lo = idx.min(axis=0)
    hi = idx.max(axis=0) + 1
    return [int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2])]


def compute_label_coverage(prob_eval, gt_raw, thresh=0.50):
    pred_wt = prob_eval >= thresh
    gt_wt = gt_raw > 0
    gt_tc = (gt_raw == 1) | (gt_raw == 3)
    gt_et = gt_raw == 3
    n_wt = int(gt_wt.sum())
    n_tc = int(gt_tc.sum())
    n_et = int(gt_et.sum())
    n_pred = int(pred_wt.sum())
    wt_cov = float((pred_wt & gt_wt).sum() / n_wt) if n_wt > 0 else None
    tc_cov = float((pred_wt & gt_tc).sum() / n_tc) if n_tc > 0 else None
    et_cov = float((pred_wt & gt_et).sum() / n_et) if n_et > 0 else None
    return {
        "pred_wt_voxels": n_pred,
        "gt_wt_voxels": n_wt,
        "gt_tc_voxels": n_tc,
        "gt_et_voxels": n_et,
        "has_gt_wt": bool(n_wt > 0),
        "has_gt_tc": bool(n_tc > 0),
        "has_gt_et": bool(n_et > 0),
        "gt_wt_in_pred_wt_frac": wt_cov,
        "gt_tc_in_pred_wt_frac": tc_cov,
        "gt_et_in_pred_wt_frac": et_cov,
    }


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
    model = ResUNet3D(
        in_ch=int(cfg.get("in_ch", 4)),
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


def find_checkpoints(u1_ckpt_dir, folds_arg):
    pat = re.compile(r"^best_u1_fold(\d+)\.pt$")
    found = {}
    for p in sorted(u1_ckpt_dir.iterdir()):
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


def compute_fold_weights(scores, temp=0.5):
    if all(s is not None for s in scores) and len(scores) > 1:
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


def build_voxel_ensembles(stack_khwd, weights, thresh):
    k = stack_khwd.shape[0]
    w_view = weights.reshape(k, 1, 1, 1)
    out = {}

    out["prob_mean"] = np.mean(stack_khwd, axis=0, dtype=np.float32)
    out["weighted_prob"] = np.sum(stack_khwd * w_view, axis=0, dtype=np.float32)

    logits = probs_to_logits(stack_khwd)
    out["logit_mean"] = logits_to_probs(np.mean(logits, axis=0, dtype=np.float32)).astype(np.float32)
    out["weighted_logit"] = logits_to_probs(np.sum(logits * w_view, axis=0, dtype=np.float32)).astype(np.float32)

    if k >= 3:
        s = np.sort(stack_khwd, axis=0)
        out["trimmed_mean"] = np.mean(s[1:-1], axis=0, dtype=np.float32)
        if k % 2 == 1:
            out["median"] = s[k // 2].astype(np.float32, copy=False)
        else:
            out["median"] = (0.5 * (s[k // 2 - 1] + s[k // 2])).astype(np.float32)
    elif k == 2:
        out["trimmed_mean"] = out["prob_mean"]
        out["median"] = out["prob_mean"]
    else:
        out["trimmed_mean"] = stack_khwd[0].astype(np.float32, copy=False)
        out["median"] = stack_khwd[0].astype(np.float32, copy=False)

    vote_frac = np.mean(stack_khwd >= thresh, axis=0, dtype=np.float32)
    out["hard_vote"] = vote_frac
    std_map = np.std(stack_khwd, axis=0, dtype=np.float32)
    return out, std_map, vote_frac


def rank_key(row, select_by):
    if select_by == "dice":
        return (-round(row["dice"], 9), round(row["hd95"], 9), -round(row["combo"], 9))
    if select_by == "hd95":
        return (round(row["hd95"], 9), -round(row["dice"], 9), -round(row["combo"], 9))
    return (-round(row["combo"], 9), -round(row["dice"], 9), round(row["hd95"], 9))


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


def crop_to_img_shape(vol, img_spatial_shape, rec):
    if vol.shape == img_spatial_shape:
        return vol
    bbox = parse_bbox(rec)
    if bbox is not None:
        h0, h1, w0, w1, d0, d1 = bbox
        if (h1 - h0, w1 - w0, d1 - d0) == img_spatial_shape and h1 <= vol.shape[0] and w1 <= vol.shape[1] and d1 <= vol.shape[2]:
            return vol[h0:h1, w0:w1, d0:d1]
    return vol


def align_volume_to_target(arr, rec, target_shape):
    if arr.shape == target_shape:
        return arr
    bbox = parse_bbox(rec)
    if bbox is not None:
        h0, h1, w0, w1, d0, d1 = bbox
        if (h1 - h0, w1 - w0, d1 - d0) == arr.shape and h1 <= target_shape[0] and w1 <= target_shape[1] and d1 <= target_shape[2]:
            full = np.zeros(target_shape, dtype=arr.dtype)
            full[h0:h1, w0:w1, d0:d1] = arr
            return full
    raise ValueError(
        f"Shape mismatch for case {get_record_id(rec)}: arr {arr.shape} vs target {target_shape}"
    )


def get_record_id(rec):
    for k in ID_KEYS:
        val = rec.get(k)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return "?"


def has_record_field(rec, keys):
    return any(rec.get(k) is not None and str(rec.get(k)).strip() != "" for k in keys)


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
            for cand in (ad / p, ad / p.name):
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


def load_cached_case(rec, base_dir, cache_dir):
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
    img = np.load(img_path)
    gt_raw = np.load(gt_path)
    uniq = np.unique(gt_raw)
    bad = [int(v) for v in uniq if int(v) not in (0, 1, 2, 3)]
    if bad:
        log(f"Warning: case {get_record_id(rec)} has unexpected label values {bad}; treating >0 as WT, {{1,3}} as TC, {{3}} as ET")
    gt_wt = gt_raw > 0
    spacing = tuple(float(z) for z in rec["spacing"][:3]) if rec.get("spacing") else None
    return img, gt_raw, gt_wt, spacing, img_path, gt_path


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
    if stage in ("u1_test_ensemble", "u1_oof_for_u2"):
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
            for sub in sorted(p for p in explicit_dir.iterdir() if p.is_dir() and p.name.lower() not in EXCLUDED_TRAIN_DIRS):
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
            for sub in sorted(p for p in d.iterdir() if p.is_dir() and p.name.lower() not in EXCLUDED_TRAIN_DIRS):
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
            log(f"Warning: no training manifest found in {explicit_dir}; auto-recovered {chosen} ({n_rec} valid records).")
        else:
            log(f"Auto-discovered training manifest: {chosen} ({n_rec} valid records).")
        if len(ranked) > 1:
            others = [str(x[2]) for x in ranked[1:5]]
            log(f"  Other valid training manifest candidates ignored: {others}")
        return chosen.parent, chosen

    cache_root = base_dir / "resuuu_cache"
    cache_subdirs = sorted(p.name for p in cache_root.iterdir() if p.is_dir()) if cache_root.is_dir() else []
    all_jsons = [str(p.relative_to(base_dir)) for p in scan_json_files(base_dir, max_depth=3, skip_excluded=False)[:25]]
    raise FileNotFoundError(
        f"Could not find a valid training cache manifest. Checked: {checked_dirs}. "
        f"Subdirs in resuuu_cache: {cache_subdirs}. "
        f"JSON files under {base_dir}: {all_jsons}. "
        "Pass --train-manifest path/to/your_train_manifest.json explicitly."
    )


def _parse_fold_key(k):
    m = re.search(r"(\d+)", str(k))
    return int(m.group(1)) if m else None


def parse_splits_obj(obj):
    fold_to_ids = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("id_to_fold"), dict):
            for cid, f in obj["id_to_fold"].items():
                fi = int(f)
                fold_to_ids.setdefault(fi, []).append(str(cid).strip())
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


def resolve_oof_splits(train_records, ckpt_val_ids, base_dir, train_cache_dir, ckpt_dir, u1_ckpt_dir, splits_json_arg):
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
    else:
        has_rec_fold = any(
            r.get("fold", r.get("val_fold", r.get("fold_id"))) is not None
            for r in train_records
        )
        if has_rec_fold:
            for r in train_records:
                fv = r.get("fold", r.get("val_fold", r.get("fold_id")))
                if fv is not None:
                    fold_to_ids.setdefault(int(fv), []).append(get_record_id(r))
            source = "train_manifest.fold"
        elif ckpt_val_ids and all(len(v) > 0 for v in ckpt_val_ids.values()):
            fold_to_ids = {int(f): [str(x).strip() for x in v] for f, v in ckpt_val_ids.items()}
            source = "checkpoint.val_ids"
        else:
            cand_names = ("splits.json", "folds.json", "cv_splits.json", "kfold_splits.json", "u1_splits.json", "train_splits.json")
            for root in (train_cache_dir, train_cache_dir.parent, u1_ckpt_dir, ckpt_dir, base_dir):
                for nm in cand_names:
                    sp = root / nm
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
            "Could not determine leak-free fold splits for OOF generation. "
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
                    f"Data leakage detected: case {cid} appears in validation splits for both fold {id_to_fold[cid]} and fold {fi}."
                )
            id_to_fold[cid] = fi
    return {fi: sorted(set(v)) for fi, v in fold_to_ids.items()}, source


def save_score_plot(ens_ranked, fold_rows, gated_ranked, case_combos, winner_name, gated_winner_name, select_by, out_path):
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14.5, 8.8), facecolor="#111318")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1.0], hspace=0.38, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    ordered = list(ens_ranked) + list(fold_rows)
    if gated_ranked:
        g_top = gated_ranked[0]
        ordered = [g_top] + ordered

    labels = []
    combos = []
    colors = []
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
        combos.append(r["combo"])

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, combos, color=colors, edgecolor="none", height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    spread = max(0.5, max(combos) - min(combos))
    lo = max(0.0, min(combos) - max(0.3, spread * 0.25))
    hi = min(100.0, max(combos) + max(0.3, spread * 0.28))
    if hi - lo < 0.8:
        hi = min(100.0, lo + 0.8)
    ax1.set_xlim(lo, hi)
    ax1.set_xlabel("Mean WT Combo", fontsize=10)
    ax1.set_title(f"Ensembles vs Single Folds (by {select_by})", fontsize=11, pad=8)
    ax1.grid(axis="x", color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax1.set_facecolor("#161922")
    for b, v in zip(bars, combos):
        ax1.text(v + (hi - lo) * 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8, color="#e5e7eb")

    for r, c, lbl in zip(ordered, colors, labels):
        marker = "s" if "[GATED]" in lbl else ("o" if r["name"].startswith("fold_") else "D")
        size = 105 if "*" in lbl else 56
        ax2.scatter(r["dice"], r["hd95"], s=size, color=c, marker=marker, edgecolors="#ffffff", linewidths=0.6, zorder=3)
        ax2.annotate(r["name"], (r["dice"], r["hd95"]), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#cbd5e1")
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean WT Dice (higher is better)", fontsize=10)
    ax2.set_ylabel("Mean WT HD95 mm (lower is better)", fontsize=10)
    ax2.set_title("Dice vs HD95 Trade-off", fontsize=11, pad=8)
    ax2.grid(color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax2.set_facecolor("#161922")

    sorted_vals = np.sort(np.array(case_combos, dtype=np.float32))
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
    ax3.set_ylabel("Case WT Combo", fontsize=10)
    ax3.set_title(f"Per-Case WT Combo Distribution ({display_lbl}, n={len(sorted_vals)})", fontsize=11, pad=8)
    ax3.grid(color="#2a2f3a", linestyle="--", linewidth=0.7)
    ax3.set_facecolor("#161922")
    ax3.legend(frameon=False, fontsize=9, loc="lower right")

    top_row = gated_ranked[0] if gated_ranked else next(r for r in ordered if r["name"] == winner_name)
    fig.suptitle(
        f"U1 Test Leader: {top_row['name']} | Combo={top_row['combo']:.3f} | Dice={top_row['dice']:.4f} | HD95={top_row['hd95']:.2f}mm",
        fontsize=12.5,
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
        "MRI Slice",
        "Ground Truth WT",
        f"Prob ({winner_name})",
        "Fold Disagreement (Std)",
        "Raw Error (TP/FP/FN)",
    ]
    if gated_enabled:
        col_titles.append("Gated Error (WT Gate)")

    for ri, s in enumerate(samples):
        mri = s["mri"]
        gt = s["gt"]
        prob = s["prob"]
        std = s["std"]
        pred = prob >= thresh

        lo, hi = np.percentile(mri[mri > mri.min()], [1, 99]) if (mri > mri.min()).any() else (mri.min(), mri.max())
        mri_n = np.clip((mri - lo) / max(1e-6, hi - lo), 0.0, 1.0)

        err = np.zeros((*mri.shape, 3), dtype=np.float32)
        err[pred & gt] = (0.15, 0.85, 0.35)
        err[pred & ~gt] = (0.95, 0.25, 0.25)
        err[~pred & gt] = (0.98, 0.82, 0.15)

        ax_row = axes[ri]
        ax_row[0].imshow(mri_n.T, cmap="gray", origin="lower")
        ax_row[1].imshow(mri_n.T, cmap="gray", origin="lower")
        ax_row[1].imshow(np.ma.masked_where(~gt.T, gt.T), cmap="cool", alpha=0.55, origin="lower", vmin=0, vmax=1)
        im_p = ax_row[2].imshow(prob.T, cmap="inferno", origin="lower", vmin=0.0, vmax=1.0)
        im_s = ax_row[3].imshow(std.T, cmap="viridis", origin="lower", vmin=0.0, vmax=max(0.15, float(std.max())))
        ax_row[4].imshow(mri_n.T, cmap="gray", origin="lower")
        ax_row[4].imshow(np.transpose(err, (1, 0, 2)), alpha=0.65, origin="lower")

        ylabel = (
            f"{s['tag']}\n{s['id']}\nz={s['slice_idx']}\n"
            f"Raw={s['combo']:.2f} (D={s['dice']:.3f} H={s['hd95']:.1f})"
        )
        if gated_enabled and s.get("gated_prob") is not None:
            pred_g = s["gated_prob"] >= thresh
            err_g = np.zeros((*mri.shape, 3), dtype=np.float32)
            err_g[pred_g & gt] = (0.15, 0.85, 0.35)
            err_g[pred_g & ~gt] = (0.95, 0.25, 0.25)
            err_g[~pred_g & gt] = (0.98, 0.82, 0.15)
            dropped_2d = pred & ~pred_g
            err_g[dropped_2d] = (0.25, 0.72, 1.0)
            ax_row[5].imshow(mri_n.T, cmap="gray", origin="lower")
            ax_row[5].imshow(np.transpose(err_g, (1, 0, 2)), alpha=0.68, origin="lower")
            delta_c = s["gated_combo"] - s["combo"]
            ylabel += (
                f"\nGate={s['gated_combo']:.2f} ({delta_c:+.2f})\n"
                f"drop={s['n_cc_removed']}cc ({s['voxels_removed']}v)"
            )

        ax_row[0].set_ylabel(ylabel, fontsize=8.0, color="#e5e7eb")
        for ci in range(ncols):
            ax_row[ci].set_xticks([])
            ax_row[ci].set_yticks([])
            if ri == 0:
                ax_row[ci].set_title(col_titles[ci], fontsize=9.8, color="#f3f4f6", pad=8)

        fig.colorbar(im_p, ax=ax_row[2], fraction=0.046, pad=0.02)
        fig.colorbar(im_s, ax=ax_row[3], fraction=0.046, pad=0.02)

    title_extra = " | Cyan=Dropped by WT Gate" if gated_enabled else ""
    fig.suptitle(
        f"U1 Visual Check ({winner_name}, thresh={thresh:.2f}) | Green=TP, Red=FP, Yellow=FN{title_extra}",
        fontsize=12,
        color="#f8fafc",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="#111318")
    return fig


def load_u1_models(ckpts, keep_on_gpu, device):
    models = []
    fold_ids = []
    fold_val_scores = []
    fold_epochs = []
    ckpt_val_ids = {}
    for f, p in ckpts:
        raw = torch.load(p, map_location="cpu", weights_only=False)
        m = build_model_from_ckpt(raw)
        if keep_on_gpu:
            m.to(device)
        models.append(m)
        fold_ids.append(f)
        fold_val_scores.append(float(raw["best_combo"]) if raw.get("best_combo") is not None else None)
        fold_epochs.append(raw.get("epoch", "?"))
        vids = raw.get("val_ids") or raw.get("val_cases") or raw.get("config", {}).get("val_ids")
        ckpt_val_ids[f] = [str(x).strip() for x in vids] if isinstance(vids, (list, tuple)) else []
        del raw
    return models, fold_ids, fold_val_scores, fold_epochs, ckpt_val_ids


def run_test_mode(args, base_dir, models, fold_ids, weights, ckpts_meta, device, amp_dtype, keep_on_gpu, gwin):
    test_cache_dir = Path(args.test_cache_dir) if Path(args.test_cache_dir).is_absolute() else base_dir / args.test_cache_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else base_dir / args.out_dir
    save_probs_dir = Path(args.save_probs_dir) if Path(args.save_probs_dir).is_absolute() else base_dir / args.save_probs_dir

    manifest_path = test_cache_dir / "test_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cached test manifest: {manifest_path}. Run cache_test.py first.")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    test_records = manifest.get("test", [])
    if not test_records:
        raise ValueError(f"No cached test cases found in {manifest_path}")

    gate_enabled = (not args.no_gate) and (len(fold_ids) >= 2)
    if (not args.no_gate) and (len(fold_ids) < 2):
        log("Only 1 fold loaded; disabling cross-fold disagreement gate for test evaluation.")

    n_crop_gt = sum(1 for r in test_records if r.get("gt_mode") == "crop")
    n_full_gt = len(test_records) - n_crop_gt
    log(f"Loaded {len(test_records)} cached test cases from {manifest_path} (crop_gt={n_crop_gt}, full_gt={n_full_gt})")
    log(f"Test mode | ens_method={args.ens_method} | select_by={args.select_by} | wt_gate={'ON' if gate_enabled else 'OFF'}")
    if gate_enabled:
        log(
            f"  WT Gate params: std>={args.gate_std_thresh:.3f}, max_prob<{args.gate_max_prob:.3f}, "
            f"min_vote={args.gate_min_vote:.2f}, min_dist={args.gate_min_dist_mm:.1f}mm, "
            f"min_vox={args.gate_min_voxels}, keep_largest={not args.gate_allow_drop_largest}, "
            f"conn={args.gate_connectivity}, erode={args.gate_erode_iters}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_fold_preds:
        for f in fold_ids:
            (out_dir / f"fold{f}_preds").mkdir(parents=True, exist_ok=True)

    stage_methods = list(ENS_METHODS) if args.ens_method == "auto" else [args.ens_method]
    save_extra = (not args.no_save_probs) and (not args.no_save_extra_maps)
    std_dir = save_probs_dir / "std"
    vote_dir = save_probs_dir / "vote"
    gated_dir = save_probs_dir / "gated_probs"
    mask_dir = save_probs_dir / "wt_mask"

    tmp_ens_dir = None
    if not args.no_save_probs:
        save_probs_dir.mkdir(parents=True, exist_ok=True)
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
    metric_store = {m: {"dice": [], "recall": [], "prec": [], "hd95": [], "combo": []} for m in raw_names + gated_names}
    per_case_rows = []
    case_meta = []
    t0 = time.time()

    try:
        for idx, rec in enumerate(test_records, start=1):
            cid = get_record_id(rec)
            img, gt_raw, gt_wt, zooms, img_path, gt_path = load_cached_case(rec, base_dir, test_cache_dir)
            spacing = zooms if args.use_spacing else None

            fold_probs = []
            for fi, m in zip(fold_ids, models):
                if device.type == "cuda" and not keep_on_gpu:
                    m.to(device)
                p_raw = predict_volume_sw(m, img, args.patch, args.overlap, args.sw_batch_size, args.tta, gwin, device, amp_dtype)
                if device.type == "cuda" and not keep_on_gpu:
                    m.cpu()
                p_eval = align_volume_to_target(p_raw, rec, gt_wt.shape)
                fold_probs.append(p_eval)
                if args.save_fold_preds:
                    np.save(out_dir / f"fold{fi}_preds" / f"{cid}.npy", p_raw.astype(np.float16))
            if device.type == "cuda" and not keep_on_gpu:
                torch.cuda.empty_cache()

            stack = np.stack(fold_probs, axis=0)
            ensembles, std_map, vote_frac = build_voxel_ensembles(stack, weights, args.thresh)

            if save_extra:
                np.save(std_dir / f"{cid}.npy", crop_to_img_shape(std_map, img.shape[1:], rec).astype(np.float16))
                np.save(vote_dir / f"{cid}.npy", crop_to_img_shape(vote_frac, img.shape[1:], rec).astype(np.float16))

            row = {"id": cid, "gt_mode": rec.get("gt_mode", "unknown")}
            for fi, p_f in zip(fold_ids, fold_probs):
                name = f"fold_{fi}"
                d, rc, pr, hd, cb = compute_wt_metrics(p_f, gt_wt, thresh=args.thresh, spacing=spacing)
                metric_store[name]["dice"].append(d)
                metric_store[name]["recall"].append(rc)
                metric_store[name]["prec"].append(pr)
                metric_store[name]["hd95"].append(hd)
                metric_store[name]["combo"].append(cb)
                row[f"{name}_combo"] = cb
                row[f"{name}_dice"] = d
                row[f"{name}_hd95"] = hd

            gt_area = gt_wt.sum(axis=(0, 1))
            has_gt = gt_area.max() > 0
            fixed_z = int(np.argmax(gt_area)) if has_gt else None
            slice_info = {}
            gate_info_map = {}

            for ename in ENS_METHODS:
                p_e = ensembles[ename]
                d, rc, pr, hd, cb = compute_wt_metrics(p_e, gt_wt, thresh=args.thresh, spacing=spacing)
                metric_store[ename]["dice"].append(d)
                metric_store[ename]["recall"].append(rc)
                metric_store[ename]["prec"].append(pr)
                metric_store[ename]["hd95"].append(hd)
                metric_store[ename]["combo"].append(cb)
                row[f"{ename}_combo"] = cb
                row[f"{ename}_dice"] = d
                row[f"{ename}_recall"] = rc
                row[f"{ename}_prec"] = pr
                row[f"{ename}_hd95"] = hd

                if not args.no_save_probs and ename in stage_methods:
                    to_save = crop_to_img_shape(p_e, img.shape[1:], rec).astype(np.float16)
                    if tmp_ens_dir is not None:
                        np.save(tmp_ens_dir / ename / f"{cid}.npy", to_save)
                    else:
                        np.save(save_probs_dir / f"{cid}.npy", to_save)

                if has_gt:
                    z_e = fixed_z
                else:
                    pred_area = (p_e >= args.thresh).sum(axis=(0, 1))
                    z_e = int(np.argmax(pred_area)) if pred_area.max() > 0 else gt_wt.shape[2] // 2

                gated_sl = None
                if gate_enabled:
                    p_g, ginfo = apply_component_disagreement_gate(p_e, std_map, vote_frac=vote_frac, spacing=spacing, **gate_kwargs)
                    gd, grc, gpr, ghd, gcb = compute_wt_metrics(p_g, gt_wt, thresh=args.thresh, spacing=spacing)
                    gname = f"{ename}_gated"
                    metric_store[gname]["dice"].append(gd)
                    metric_store[gname]["recall"].append(grc)
                    metric_store[gname]["prec"].append(gpr)
                    metric_store[gname]["hd95"].append(ghd)
                    metric_store[gname]["combo"].append(gcb)
                    row[f"{gname}_combo"] = gcb
                    row[f"{gname}_dice"] = gd
                    row[f"{gname}_recall"] = grc
                    row[f"{gname}_prec"] = gpr
                    row[f"{gname}_hd95"] = ghd
                    row[f"{gname}_cc_removed"] = ginfo["n_cc_removed"]
                    row[f"{gname}_vox_removed"] = ginfo["voxels_removed"]
                    gate_info_map[ename] = ginfo
                    if args.no_save_probs or not save_extra:
                        gated_sl = p_g[:, :, z_e].astype(np.float16)

                slice_info[ename] = (
                    z_e,
                    p_e[:, :, z_e].astype(np.float16) if args.no_save_probs else None,
                    gated_sl,
                    std_map[:, :, z_e].astype(np.float16),
                )

            per_case_rows.append(row)
            case_meta.append({
                "id": cid,
                "gt_mode": row["gt_mode"],
                "img_path": str(img_path),
                "gt_path": str(gt_path),
                "img_shape": [int(s) for s in img.shape[1:]],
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
                            "combo": float(np.mean(metric_store[en]["combo"])),
                            "dice": float(np.mean(metric_store[en]["dice"])),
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
                                "combo": float(np.mean(metric_store[f"{en}_gated"]["combo"])),
                                "dice": float(np.mean(metric_store[f"{en}_gated"]["dice"])),
                                "hd95": float(np.mean(metric_store[f"{en}_gated"]["hd95"])),
                            }
                            for en in ENS_METHODS
                        ],
                        key=lambda r: rank_key(r, args.select_by),
                    )
                    extra_txt = f" | gated_leader={bg['name']} Combo={bg['combo']:.3f} HD95={bg['hd95']:.2f}mm"
                log(
                    f"[{idx}/{len(test_records)}] {cid} ({row['gt_mode']}) | leader={best_so_far['name']} "
                    f"Combo={best_so_far['combo']:.3f} Dice={best_so_far['dice']:.4f} HD95={best_so_far['hd95']:.2f}mm{extra_txt}"
                )

        elapsed = time.time() - t0
        agg_rows = []
        for name in raw_names + gated_names:
            ms = metric_store[name]
            agg_rows.append({
                "name": name,
                "combo": float(np.mean(ms["combo"])),
                "dice": float(np.mean(ms["dice"])),
                "recall": float(np.mean(ms["recall"])),
                "prec": float(np.mean(ms["prec"])),
                "hd95": float(np.mean(ms["hd95"])),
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
        saved_gated_map = {}
        saved_mask_map = {}
        all_ens_dir = None
        if not args.no_save_probs:
            if tmp_ens_dir is not None:
                win_tmp = tmp_ens_dir / winner_name
                for src in sorted(win_tmp.glob("*.npy")):
                    dst = save_probs_dir / src.name
                    safe_move_file(src, dst)
                    saved_prob_map[src.stem] = str(dst)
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
            else:
                for item in case_meta:
                    p = save_probs_dir / f"{item['id']}.npy"
                    if p.is_file():
                        saved_prob_map[item["id"]] = str(p)
    finally:
        if tmp_ens_dir is not None and tmp_ens_dir.exists():
            shutil.rmtree(tmp_ens_dir, ignore_errors=True)

    test_u2_cases = []
    for item in case_meta:
        cid = item["id"]
        rec = item["rec"]
        img_shape = tuple(item["img_shape"])
        gt_raw = np.load(item["gt_path"])
        spacing = tuple(float(z) for z in item["zooms"][:3]) if (args.use_spacing and item["zooms"]) else None
        p_raw_img = None
        p_gated_img = None
        ginfo_final = item["gate_info_map"].get(winner_name) if gate_enabled else None

        if cid in saved_prob_map:
            p_raw_img = np.load(saved_prob_map[cid]).astype(np.float32)
            if save_extra and gate_enabled:
                std_img = np.load(std_dir / f"{cid}.npy").astype(np.float32)
                vote_img = np.load(vote_dir / f"{cid}.npy").astype(np.float32)
                p_gated_img, _ = apply_component_disagreement_gate(p_raw_img, std_img, vote_frac=vote_img, spacing=spacing, **gate_kwargs)
                gp_path = gated_dir / f"{cid}.npy"
                np.save(gp_path, p_gated_img.astype(np.float16))
                saved_gated_map[cid] = str(gp_path)
            if save_extra and not args.no_save_masks:
                src_for_mask = p_gated_img if p_gated_img is not None else p_raw_img
                mk_path = mask_dir / f"{cid}.npy"
                np.save(mk_path, (src_for_mask >= args.thresh).astype(np.uint8))
                saved_mask_map[cid] = str(mk_path)

            p_for_cov = align_volume_to_target(p_gated_img if p_gated_img is not None else p_raw_img, rec, gt_raw.shape)
            cov = compute_label_coverage(p_for_cov, gt_raw, thresh=args.thresh)
            pred_bbox = compute_mask_bbox((p_gated_img if p_gated_img is not None else p_raw_img) >= args.thresh)
        else:
            cov = None
            pred_bbox = None

        gt_wt_img = crop_to_img_shape(gt_raw > 0, img_shape, rec)
        gt_bbox = compute_mask_bbox(gt_wt_img)
        r = item["row"]
        case_entry = {
            "id": cid,
            "img_path": item["img_path"],
            "gt_path": item["gt_path"],
            "u1_prob_path": saved_prob_map.get(cid),
            "u1_gated_prob_path": saved_gated_map.get(cid),
            "u1_std_path": str(std_dir / f"{cid}.npy") if (save_extra and (std_dir / f"{cid}.npy").is_file()) else None,
            "u1_vote_path": str(vote_dir / f"{cid}.npy") if (save_extra and (vote_dir / f"{cid}.npy").is_file()) else None,
            "u1_mask_path": saved_mask_map.get(cid),
            "img_shape": item["img_shape"],
            "gt_shape": item["gt_shape"],
            "orig_shape": rec.get("orig_shape"),
            "bbox": parse_bbox(rec),
            "spacing": item["zooms"],
            "gt_mode": item["gt_mode"],
            "pred_wt_bbox": pred_bbox,
            "gt_wt_bbox": gt_bbox,
            "raw_metrics": {
                "combo": r[f"{winner_name}_combo"],
                "dice": r[f"{winner_name}_dice"],
                "recall": r[f"{winner_name}_recall"],
                "prec": r[f"{winner_name}_prec"],
                "hd95": r[f"{winner_name}_hd95"],
            },
        }
        if gate_enabled:
            case_entry["gated_metrics"] = {
                "combo": r[f"{winner_name}_gated_combo"],
                "dice": r[f"{winner_name}_gated_dice"],
                "recall": r[f"{winner_name}_gated_recall"],
                "prec": r[f"{winner_name}_gated_prec"],
                "hd95": r[f"{winner_name}_gated_hd95"],
            }
            case_entry["gate"] = ginfo_final
        if cov is not None:
            case_entry.update(cov)
        test_u2_cases.append(case_entry)

    df = pd.DataFrame(per_case_rows)
    csv_path = out_dir / "metrics_per_case.csv"
    df.to_csv(csv_path, index=False)

    log("")
    log(f"=== U1 TEST LEADERBOARD ({len(test_records)} cached cases, {len(fold_ids)} folds, thresh={args.thresh:.2f}, {elapsed:.1f}s) ===")
    header = f"{'Rank':<5} | {'Method':<22} | {'Combo':>7} | {'vs Fold':>7} | {'Dice':>6} | {'Rec':>6} | {'Prec':>6} | {'HD95(mm)':>8}"
    log(header)
    log("-" * len(header))
    for r in fold_rows:
        dfold = r["combo"] - best_fold["combo"]
        log(
            f"{'-':<5} | {r['name']:<22} | {r['combo']:7.3f} | {dfold:+7.3f} | "
            f"{r['dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:8.2f}"
        )
    log("-" * len(header))
    for rk, r in enumerate(ens_ranked, start=1):
        dfold = r["combo"] - best_fold["combo"]
        mark = " * RAW WINNER" if r["name"] == winner_name else ""
        log(
            f"#{rk:<4} | {r['name']:<22} | {r['combo']:7.3f} | {dfold:+7.3f} | "
            f"{r['dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:8.2f}{mark}"
        )

    if gated_ranked:
        log("-" * len(header))
        for rk, r in enumerate(gated_ranked, start=1):
            base_nm = r["name"][: -len("_gated")]
            raw_r = next(x for x in ens_ranked if x["name"] == base_nm)
            d_raw = r["combo"] - raw_r["combo"]
            mark = " * GATED TOP" if rk == 1 else ""
            log(
                f"G#{rk:<3} | {r['name']:<22} | {r['combo']:7.3f} | {d_raw:+7.3f} | "
                f"{r['dice']:6.4f} | {r['recall']:6.4f} | {r['prec']:6.4f} | {r['hd95']:8.2f}{mark}"
            )
        log("(Note: 'vs Fold' column in G# rows shows Combo delta vs that same method's ungated score.)")

    log("")
    mode_txt = f"auto-selected by {args.select_by}" if args.ens_method == "auto" else "manual override"
    log(f"=== RAW WINNER ({mode_txt}): {winner_name} ===")
    log(
        f"Combo={winner_row['combo']:.3f} | Dice={winner_row['dice']:.4f} | "
        f"Rec={winner_row['recall']:.4f} | Prec={winner_row['prec']:.4f} | HD95={winner_row['hd95']:.2f}mm"
    )
    if beat_best_fold:
        log(
            f"Beats best single fold ({best_fold['name']}): "
            f"Combo {winner_row['combo'] - best_fold['combo']:+.3f} | "
            f"Dice {winner_row['dice'] - best_fold['dice']:+.4f} | "
            f"HD95 {winner_row['hd95'] - best_fold['hd95']:+.2f}mm"
        )
    else:
        log(
            f"Note: best single fold ({best_fold['name']}) beat or tied {winner_name}: "
            f"Combo {winner_row['combo'] - best_fold['combo']:+.3f} | "
            f"Dice {winner_row['dice'] - best_fold['dice']:+.4f} | "
            f"HD95 {winner_row['hd95'] - best_fold['hd95']:+.2f}mm"
        )

    gate_audit = None
    if gate_enabled and winner_gated_row is not None:
        deltas = []
        n_mod = 0
        total_cc_rm = 0
        total_vox_rm = 0
        for item in case_meta:
            r = item["row"]
            dc = r[f"{winner_name}_gated_combo"] - r[f"{winner_name}_combo"]
            gi = item["gate_info_map"][winner_name]
            if gi["n_cc_removed"] > 0:
                n_mod += 1
                total_cc_rm += gi["n_cc_removed"]
                total_vox_rm += gi["voxels_removed"]
                deltas.append((dc, item["id"], gi["n_cc_removed"], gi["voxels_removed"]))
        n_imp = sum(1 for d in deltas if d[0] > 1e-6)
        n_hurt = sum(1 for d in deltas if d[0] < -1e-6)
        gate_audit = {
            "cases_modified": n_mod,
            "cases_improved": n_imp,
            "cases_hurt": n_hurt,
            "total_cc_removed": total_cc_rm,
            "total_voxels_removed": total_vox_rm,
            "combo_delta": float(winner_gated_row["combo"] - winner_row["combo"]),
            "dice_delta": float(winner_gated_row["dice"] - winner_row["dice"]),
            "hd95_delta": float(winner_gated_row["hd95"] - winner_row["hd95"]),
        }
        log("")
        log(f"=== WT DISAGREEMENT GATE ON {winner_name} ===")
        log(
            f"Gated Combo={winner_gated_row['combo']:.3f} ({gate_audit['combo_delta']:+.3f}) | "
            f"Dice={winner_gated_row['dice']:.4f} ({gate_audit['dice_delta']:+.4f}) | "
            f"HD95={winner_gated_row['hd95']:.2f}mm ({gate_audit['hd95_delta']:+.2f}mm)"
        )
        log(
            f"Modified {n_mod}/{len(test_records)} cases | removed {total_cc_rm} cc ({total_vox_rm} vox) | "
            f"improved={n_imp} hurt={n_hurt}"
        )
        if deltas:
            deltas.sort(key=lambda x: x[0])
            log(f"  Biggest drop: {deltas[0][1]} ({deltas[0][0]:+.3f}, {deltas[0][2]}cc/{deltas[0][3]}v)")
            log(f"  Biggest gain: {deltas[-1][1]} ({deltas[-1][0]:+.3f}, {deltas[-1][2]}cc/{deltas[-1][3]}v)")
        if gated_top_row is not None and gated_top_row["name"] != winner_gated_row["name"]:
            log(
                f"  Note: top overall gated method was {gated_top_row['name']} "
                f"(Combo={gated_top_row['combo']:.3f}, Dice={gated_top_row['dice']:.4f}, HD95={gated_top_row['hd95']:.2f}mm)"
            )

    display_metric_key = f"{winner_name}_gated" if gate_enabled else winner_name
    w_stats = {
        "combo": summarize_array(metric_store[winner_name]["combo"]),
        "dice": summarize_array(metric_store[winner_name]["dice"]),
        "recall": summarize_array(metric_store[winner_name]["recall"]),
        "prec": summarize_array(metric_store[winner_name]["prec"]),
        "hd95": summarize_array(metric_store[winner_name]["hd95"]),
    }
    w_gated_stats = {
        "combo": summarize_array(metric_store[f"{winner_name}_gated"]["combo"]),
        "dice": summarize_array(metric_store[f"{winner_name}_gated"]["dice"]),
        "recall": summarize_array(metric_store[f"{winner_name}_gated"]["recall"]),
        "prec": summarize_array(metric_store[f"{winner_name}_gated"]["prec"]),
        "hd95": summarize_array(metric_store[f"{winner_name}_gated"]["hd95"]),
    } if gate_enabled else None

    winner_cases = []
    for item in case_meta:
        r = item["row"]
        z_w, raw_sl, gated_sl, std_sl = item["slice_info"][winner_name]
        gi = item["gate_info_map"].get(winner_name) if gate_enabled else None
        winner_cases.append({
            "id": item["id"],
            "img_path": item["img_path"],
            "gt_path": item["gt_path"],
            "rec": item["rec"],
            "combo": r[f"{winner_name}_combo"],
            "dice": r[f"{winner_name}_dice"],
            "hd95": r[f"{winner_name}_hd95"],
            "gated_combo": r[f"{winner_name}_gated_combo"] if gate_enabled else None,
            "n_cc_removed": gi["n_cc_removed"] if gi else 0,
            "voxels_removed": gi["voxels_removed"] if gi else 0,
            "prob_path": saved_prob_map.get(item["id"]),
            "gated_prob_path": saved_gated_map.get(item["id"]),
            "raw_slice": raw_sl,
            "gated_slice": gated_sl,
            "std_slice": std_sl,
            "slice_idx": z_w,
        })

    sorted_cases = sorted(winner_cases, key=lambda x: x["combo"])
    log("")
    log(f"Worst 5 cases (raw {winner_name}):")
    for c in sorted_cases[:5]:
        g_txt = f" -> gated={c['gated_combo']:.3f} (drop {c['n_cc_removed']}cc)" if gate_enabled else ""
        log(f"  {c['id']}: Combo={c['combo']:.3f} Dice={c['dice']:.4f} HD95={c['hd95']:.2f}mm{g_txt}")
    log(f"Best 5 cases (raw {winner_name}):")
    for c in sorted_cases[-5:][::-1]:
        g_txt = f" -> gated={c['gated_combo']:.3f} (drop {c['n_cc_removed']}cc)" if gate_enabled else ""
        log(f"  {c['id']}: Combo={c['combo']:.3f} Dice={c['dice']:.4f} HD95={c['hd95']:.2f}mm{g_txt}")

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
        gt_wt = np.load(item["gt_path"]) > 0
        mri_vol = align_volume_to_target(img[ch], item["rec"], gt_wt.shape)
        z = item["slice_idx"]
        if item["prob_path"] is not None:
            prob_vol = align_volume_to_target(np.load(item["prob_path"]).astype(np.float32), item["rec"], gt_wt.shape)
            prob_2d = prob_vol[:, :, z]
        else:
            prob_2d = item["raw_slice"].astype(np.float32)

        gated_2d = None
        if gate_enabled:
            if item["gated_prob_path"] is not None:
                gp_vol = align_volume_to_target(np.load(item["gated_prob_path"]).astype(np.float32), item["rec"], gt_wt.shape)
                gated_2d = gp_vol[:, :, z]
            elif item["gated_slice"] is not None:
                gated_2d = item["gated_slice"].astype(np.float32)

        overlay_samples.append({
            "tag": tag,
            "id": item["id"],
            "slice_idx": z,
            "mri": mri_vol[:, :, z],
            "gt": gt_wt[:, :, z],
            "prob": prob_2d,
            "gated_prob": gated_2d,
            "std": item["std_slice"].astype(np.float32),
            "combo": item["combo"],
            "dice": item["dice"],
            "hd95": item["hd95"],
            "gated_combo": item["gated_combo"],
            "n_cc_removed": item["n_cc_removed"],
            "voxels_removed": item["voxels_removed"],
        })

    score_fig_path = out_dir / "u1_test_scores.png"
    overlay_fig_path = out_dir / "u1_test_overlays.png"
    save_score_plot(
        ens_ranked,
        fold_rows,
        gated_ranked,
        metric_store[display_metric_key]["combo"],
        winner_name,
        gated_top_row["name"] if gated_top_row else None,
        args.select_by,
        score_fig_path,
    )
    save_overlay_plot(overlay_samples, winner_name, gate_enabled, args.thresh, overlay_fig_path)

    test_manifest_path = None
    if not args.no_save_probs:
        test_manifest_path = save_probs_dir / "u1_test_manifest.json"
        with open(test_manifest_path, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "stage": "u1_test_ensemble",
                    "winner_method": winner_name,
                    "folds_used": fold_ids,
                    "fold_weights": {str(f): float(w) for f, w in zip(fold_ids, weights)},
                    "thresh": float(args.thresh),
                    "gate_enabled": bool(gate_enabled),
                    "gate_config": gate_kwargs if gate_enabled else None,
                    "cases": test_u2_cases,
                },
                mf,
                indent=2,
            )

    summary = {
        "test_cache_dir": str(test_cache_dir),
        "folds_used": fold_ids,
        "fold_weights": {str(f): float(w) for f, w in zip(fold_ids, weights)},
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
            "test_u2_manifest": str(test_manifest_path) if test_manifest_path else None,
            "gated_probs_dir": str(gated_dir) if (save_extra and gate_enabled) else None,
            "std_dir": str(std_dir) if save_extra else None,
            "vote_dir": str(vote_dir) if save_extra else None,
            "wt_mask_dir": str(mask_dir) if (save_extra and not args.no_save_masks) else None,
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
        log(f"Saved raw U1 probs  : {save_probs_dir} ({winner_name}, float16)")
        if test_manifest_path:
            log(f"Saved test U2 index : {test_manifest_path}")
        if save_extra:
            log(f"Saved std/vote maps : {std_dir} , {vote_dir}")
            if gate_enabled:
                log(f"Saved gated probs   : {gated_dir}")
            if not args.no_save_masks:
                log(f"Saved WT masks      : {mask_dir}")
        if all_ens_dir is not None:
            log(f"Saved other probs   : {all_ens_dir}")


def run_oof_mode(args, base_dir, models, fold_ids, ckpt_val_ids, ckpt_dir, u1_ckpt_dir, device, amp_dtype, keep_on_gpu, gwin):
    train_cache_dir, train_manifest_path = find_train_manifest(base_dir, args.train_cache_dir, args.train_manifest)
    with open(train_manifest_path, "r", encoding="utf-8") as f:
        train_manifest_obj = json.load(f)
    train_records = extract_manifest_records(train_manifest_obj)
    if not train_records:
        raise ValueError(f"No training records found in {train_manifest_path}")

    rec_by_id = {get_record_id(r): r for r in train_records if get_record_id(r) != "?"}
    fold_to_ids, split_source = resolve_oof_splits(
        train_records, ckpt_val_ids, base_dir, train_cache_dir, ckpt_dir, u1_ckpt_dir, args.splits_json
    )

    save_oof_dir = Path(args.save_oof_dir) if Path(args.save_oof_dir).is_absolute() else base_dir / args.save_oof_dir
    oof_mask_dir = save_oof_dir / "wt_mask"
    save_oof_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_masks:
        oof_mask_dir.mkdir(parents=True, exist_ok=True)

    log("")
    log("=== U1 LEAK-FREE OOF GENERATION FOR U2 TRAINING ===")
    log(f"Train manifest: {train_manifest_path} ({len(train_records)} records)")
    log(f"Split source  : {split_source}")
    log(f"Output dir    : {save_oof_dir} | thresh={args.thresh:.2f} | resume={args.resume_oof}")
    log("Note: OOF probabilities are raw single-fold predictions (cross-fold disagreement gate is not applied to single-fold OOF).")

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
            log(f"Skipping fold {fi}: no matching best_u1_fold{fi}.pt checkpoint loaded.")
            continue
        m = model_by_fold[fi]
        val_ids = [cid for cid in fold_to_ids[fi] if cid in rec_by_id]
        miss = [cid for cid in fold_to_ids[fi] if cid not in rec_by_id]
        missing_ids.extend([(fi, cid) for cid in miss])
        if miss:
            log(f"  Fold {fi}: {len(miss)} val_ids not found in train cache manifest (e.g. {miss[:3]})")
        if not val_ids:
            log(f"  Fold {fi}: 0 matched validation cases, skipping.")
            continue

        log(f"  Fold {fi}: generating OOF for {len(val_ids)} validation cases using best_u1_fold{fi}.pt")
        if device.type == "cuda" and not keep_on_gpu:
            m.to(device)

        f_d, f_rc, f_pr, f_hd, f_cb, f_tccov = [], [], [], [], [], []
        for idx, cid in enumerate(val_ids, start=1):
            rec = rec_by_id[cid]
            img, gt_raw, gt_wt, zooms, img_path, gt_path = load_cached_case(rec, base_dir, train_cache_dir)
            spacing = zooms if args.use_spacing else None
            img_shape = tuple(int(s) for s in img.shape[1:])
            prob_path = save_oof_dir / f"{cid}.npy"

            p_img = None
            if args.resume_oof and prob_path.is_file():
                cached_p = np.load(prob_path)
                if cached_p.shape == img_shape:
                    p_img = cached_p.astype(np.float32)
                    n_resumed += 1
            if p_img is None:
                p_img = predict_volume_sw(m, img, args.patch, args.overlap, args.sw_batch_size, args.tta, gwin, device, amp_dtype)
                np.save(prob_path, p_img.astype(np.float16))
                n_done += 1

            mk_path = None
            if not args.no_save_masks:
                mk_path = oof_mask_dir / f"{cid}.npy"
                if not (args.resume_oof and mk_path.is_file()):
                    np.save(mk_path, (p_img >= args.thresh).astype(np.uint8))

            p_eval = align_volume_to_target(p_img, rec, gt_wt.shape)
            d, rc, pr, hd, cb = compute_wt_metrics(p_eval, gt_wt, thresh=args.thresh, spacing=spacing)
            cov = compute_label_coverage(p_eval, gt_raw, thresh=args.thresh)
            pred_bbox = compute_mask_bbox(p_img >= args.thresh)
            gt_bbox = compute_mask_bbox(crop_to_img_shape(gt_wt, img_shape, rec))

            f_d.append(d)
            f_rc.append(rc)
            f_pr.append(pr)
            f_hd.append(hd)
            f_cb.append(cb)
            if cov["gt_tc_in_pred_wt_frac"] is not None:
                f_tccov.append(cov["gt_tc_in_pred_wt_frac"])

            row = {
                "id": cid,
                "fold": int(fi),
                "gt_mode": rec.get("gt_mode", "crop" if gt_raw.shape == img_shape else "full"),
                "wt_combo": cb,
                "wt_dice": d,
                "wt_recall": rc,
                "wt_prec": pr,
                "wt_hd95": hd,
                **cov,
            }
            oof_rows.append(row)
            oof_cases.append({
                "id": cid,
                "fold": int(fi),
                "img_path": str(img_path),
                "gt_path": str(gt_path),
                "u1_prob_path": str(prob_path),
                "u1_mask_path": str(mk_path) if mk_path is not None else None,
                "img_shape": list(img_shape),
                "gt_shape": [int(s) for s in gt_raw.shape],
                "orig_shape": rec.get("orig_shape"),
                "bbox": parse_bbox(rec),
                "spacing": list(zooms) if zooms is not None else None,
                "gt_mode": row["gt_mode"],
                "pred_wt_bbox": pred_bbox,
                "gt_wt_bbox": gt_bbox,
                "wt_combo": cb,
                "wt_dice": d,
                "wt_recall": rc,
                "wt_prec": pr,
                "wt_hd95": hd,
                **cov,
            })

            if idx % 25 == 0 or idx == len(val_ids):
                log(
                    f"    Fold {fi} [{idx}/{len(val_ids)}] | "
                    f"mean Combo={np.mean(f_cb):.3f} Dice={np.mean(f_d):.4f} HD95={np.mean(f_hd):.2f}mm"
                )

        if device.type == "cuda" and not keep_on_gpu:
            m.cpu()
            torch.cuda.empty_cache()

        fold_metrics[str(fi)] = {
            "n_cases": len(val_ids),
            "combo": float(np.mean(f_cb)),
            "dice": float(np.mean(f_d)),
            "recall": float(np.mean(f_rc)),
            "prec": float(np.mean(f_pr)),
            "hd95": float(np.mean(f_hd)),
            "gt_tc_in_pred_wt_frac_mean": float(np.mean(f_tccov)) if f_tccov else None,
        }

    if not oof_cases:
        raise RuntimeError("No OOF cases were generated. Check that fold IDs in splits match your train manifest IDs.")

    elapsed = time.time() - t0
    oof_df = pd.DataFrame(oof_rows)
    oof_csv_path = save_oof_dir / "oof_metrics_per_case.csv"
    oof_df.to_csv(oof_csv_path, index=False)

    all_cb = [r["wt_combo"] for r in oof_rows]
    all_d = [r["wt_dice"] for r in oof_rows]
    all_rc = [r["wt_recall"] for r in oof_rows]
    all_pr = [r["wt_prec"] for r in oof_rows]
    all_hd = [r["wt_hd95"] for r in oof_rows]
    all_tc_cov = [r["gt_tc_in_pred_wt_frac"] for r in oof_rows if r["gt_tc_in_pred_wt_frac"] is not None]

    oof_manifest_path = save_oof_dir / "u1_oof_manifest.json"
    oof_summary_path = save_oof_dir / "oof_summary.json"
    folds_out = {}
    for c in oof_cases:
        folds_out.setdefault(str(c["fold"]), []).append(c["id"])

    with open(oof_manifest_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "stage": "u1_oof_for_u2",
                "train_cache_dir": str(train_cache_dir),
                "train_manifest_path": str(train_manifest_path),
                "split_source": split_source,
                "thresh": float(args.thresh),
                "patch": int(args.patch),
                "overlap": float(args.overlap),
                "tta": int(args.tta),
                "use_spacing": bool(args.use_spacing),
                "n_cases": len(oof_cases),
                "n_missing_ids": len(missing_ids),
                "folds": {k: sorted(v) for k, v in sorted(folds_out.items())},
                "cases": oof_cases,
            },
            mf,
            indent=2,
        )

    oof_summary = {
        "n_cases": len(oof_cases),
        "n_inferred": n_done,
        "n_resumed": n_resumed,
        "n_missing_ids": len(missing_ids),
        "elapsed_s": float(elapsed),
        "overall": {
            "combo": float(np.mean(all_cb)),
            "dice": float(np.mean(all_d)),
            "recall": float(np.mean(all_rc)),
            "prec": float(np.mean(all_pr)),
            "hd95": float(np.mean(all_hd)),
            "gt_tc_in_pred_wt_frac_mean": float(np.mean(all_tc_cov)) if all_tc_cov else None,
            "gt_tc_in_pred_wt_frac_p10": float(np.percentile(all_tc_cov, 10)) if all_tc_cov else None,
        },
        "per_fold": fold_metrics,
        "outputs": {
            "oof_probs_dir": str(save_oof_dir),
            "oof_masks_dir": str(oof_mask_dir) if not args.no_save_masks else None,
            "oof_manifest": str(oof_manifest_path),
            "oof_csv": str(oof_csv_path),
        },
    }
    with open(oof_summary_path, "w", encoding="utf-8") as sf:
        json.dump(oof_summary, sf, indent=2)

    log("")
    log(f"=== U1 OOF SUMMARY ({len(oof_cases)} cases, inferred={n_done}, resumed={n_resumed}, {elapsed:.1f}s) ===")
    log(
        f"Overall: Combo={oof_summary['overall']['combo']:.3f} | Dice={oof_summary['overall']['dice']:.4f} | "
        f"Rec={oof_summary['overall']['recall']:.4f} | Prec={oof_summary['overall']['prec']:.4f} | "
        f"HD95={oof_summary['overall']['hd95']:.2f}mm"
    )
    if all_tc_cov:
        log(
            f"U2 Safety Check — GT TC inside Pred WT: "
            f"mean={oof_summary['overall']['gt_tc_in_pred_wt_frac_mean']:.4f} | "
            f"p10={oof_summary['overall']['gt_tc_in_pred_wt_frac_p10']:.4f}"
        )
    log(f"Saved OOF probs    : {save_oof_dir} (float16)")
    if not args.no_save_masks:
        log(f"Saved OOF WT masks : {oof_mask_dir} (uint8)")
    log(f"Saved U2 manifest  : {oof_manifest_path}")
    log(f"Saved OOF CSV      : {oof_csv_path}")
    log(f"Saved OOF summary  : {oof_summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="test", choices=("test", "oof", "both"))
    parser.add_argument("--test-cache-dir", type=str, default="resuuu_cache/test_fast")
    parser.add_argument("--train-cache-dir", type=str, default="")
    parser.add_argument("--train-manifest", type=str, default="")
    parser.add_argument("--splits-json", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, default="resuuu_ckpts")
    parser.add_argument("--out-dir", type=str, default="resuuu_eval/u1_test")
    parser.add_argument("--save-probs-dir", type=str, default="resuuu_test_preds/u1")
    parser.add_argument("--save-oof-dir", type=str, default="resuuu_oof_preds/u1")
    parser.add_argument("--folds", type=str, default="auto")
    parser.add_argument("--ens-method", type=str, default="auto", choices=("auto",) + ENS_METHODS)
    parser.add_argument("--select-by", type=str, default="combo", choices=("combo", "dice", "hd95"))
    parser.add_argument("--weight-temp", type=float, default=0.5)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--overlap", type=float, default=0.50)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--tta", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--thresh", type=float, default=0.50)
    parser.add_argument("--vis-ch", type=int, default=3)
    parser.add_argument("--mem-frac", type=float, default=0.85)
    parser.add_argument("--use-spacing", action="store_true")
    parser.add_argument("--low-vram", action="store_true")
    parser.add_argument("--save-fold-preds", action="store_true")
    parser.add_argument("--keep-all-ens-probs", action="store_true")
    parser.add_argument("--no-save-probs", action="store_true")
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

    base_dir = Path(__file__).resolve().parent
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else base_dir / args.ckpt_dir
    u1_ckpt_dir = ckpt_dir / "u1"
    if not u1_ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing U1 checkpoint dir: {u1_ckpt_dir}")

    ckpts = find_checkpoints(u1_ckpt_dir, args.folds)
    if not ckpts:
        raise FileNotFoundError(f"No best_u1_fold*.pt checkpoints found in {u1_ckpt_dir}")

    log(f"Found {len(ckpts)} U1 checkpoints: {[f for f, _ in ckpts]} | mode={args.mode}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    keep_on_gpu = (device.type == "cuda") and (not args.low_vram)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        log(f"GPU={torch.cuda.get_device_name(0)} | AMP={amp_dtype} | keep_on_gpu={keep_on_gpu} | patch={args.patch} ov={args.overlap:.2f} tta={args.tta}")
    else:
        amp_dtype = torch.float32
        log(f"Running on CPU | patch={args.patch} ov={args.overlap:.2f} tta={args.tta}")

    models, fold_ids, fold_val_scores, fold_epochs, ckpt_val_ids = load_u1_models(ckpts, keep_on_gpu, device)
    weights = compute_fold_weights(fold_val_scores, temp=args.weight_temp)
    for f, ep, sc, w in zip(fold_ids, fold_epochs, fold_val_scores, weights):
        sc_txt = f"{sc:.3f}" if sc is not None else "n/a"
        log(f"  Fold {f}: ep={ep} | saved_val_combo={sc_txt} | weight={w:.4f}")

    gwin = make_gaussian_window(args.patch, 0.25, device)

    if args.mode in ("test", "both"):
        run_test_mode(args, base_dir, models, fold_ids, weights, ckpts, device, amp_dtype, keep_on_gpu, gwin)

    if args.mode in ("oof", "both"):
        run_oof_mode(args, base_dir, models, fold_ids, ckpt_val_ids, ckpt_dir, u1_ckpt_dir, device, amp_dtype, keep_on_gpu, gwin)

    if args.mode in ("test", "both") and (not args.no_show) and matplotlib.get_backend().lower() != "agg":
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()