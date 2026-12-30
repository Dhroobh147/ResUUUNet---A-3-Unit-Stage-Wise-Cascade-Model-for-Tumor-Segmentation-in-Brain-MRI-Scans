import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset

HD95_MAX = 373.128664
DEFAULT_CHS = (24, 48, 96, 192, 256)
DEFAULT_ENC_BLOCKS = (1, 1, 2, 2, 2)
DEFAULT_DEC_BLOCKS = (1, 1, 1, 1)


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_labels(spec):
    vals = [int(x.strip()) for x in spec.split(",") if x.strip() != ""]
    if not vals:
        raise ValueError(f"Empty label list: {spec!r}")
    return tuple(sorted(set(vals)))


def _valid_bbox(bbox):
    if bbox is None or len(bbox) != 6:
        return False
    h0, h1, w0, w1, d0, d1 = [int(v) for v in bbox]
    return h1 > h0 and w1 > w0 and d1 > d0


def resolve_path(raw_path, search_roots=(), allow_basename=True, allow_parent_match=True):
    if raw_path is None or str(raw_path).strip() == "":
        return None
    raw_str = str(raw_path).strip()
    norm_str = raw_str.replace("\\", "/")
    candidates = [Path(raw_str)]
    if norm_str != raw_str:
        candidates.append(Path(norm_str))
    for p in candidates:
        if p.is_file():
            return str(p)
    parts = [pt for pt in norm_str.split("/") if pt and pt != "."]
    basename = parts[-1] if parts else ""
    parent_pair = f"{parts[-2]}/{parts[-1]}" if len(parts) >= 2 else None
    for root in search_roots:
        if root is None:
            continue
        root_p = Path(root)
        if not root_p.exists():
            continue
        for p in candidates:
            if not p.is_absolute():
                cand = root_p / p
                if cand.is_file():
                    return str(cand)
        if allow_parent_match and parent_pair:
            cand = root_p / parent_pair
            if cand.is_file():
                return str(cand)
        if allow_basename and basename:
            cand = root_p / basename
            if cand.is_file():
                return str(cand)
    return str(candidates[0])


def crop_to_img_shape(arr, target_shape, rec=None):
    target_shape = tuple(int(x) for x in target_shape)
    if arr.shape == target_shape:
        return arr
    bbox = rec.get("bbox") if rec is not None else None
    if _valid_bbox(bbox):
        h0, h1, w0, w1, d0, d1 = [int(v) for v in bbox]
        if (
            0 <= h0 < h1 <= arr.shape[0]
            and 0 <= w0 < w1 <= arr.shape[1]
            and 0 <= d0 < d1 <= arr.shape[2]
        ):
            cropped = arr[h0:h1, w0:w1, d0:d1]
            if cropped.shape == target_shape:
                return cropped
    cid = rec.get("id", "unknown") if rec is not None else "unknown"
    raise ValueError(
        f"Cannot align volume for {cid}: shape {arr.shape} != target {target_shape} (bbox={bbox})"
    )


def align_volume_to_target(arr, rec, target_shape):
    target_shape = tuple(int(x) for x in target_shape)
    if arr.shape == target_shape:
        return arr
    bbox = rec.get("bbox") if rec is not None else None
    if _valid_bbox(bbox):
        h0, h1, w0, w1, d0, d1 = [int(v) for v in bbox]
        out = np.zeros(target_shape, dtype=arr.dtype)
        dh = min(h1 - h0, arr.shape[0], target_shape[0] - max(0, h0))
        dw = min(w1 - w0, arr.shape[1], target_shape[1] - max(0, w0))
        dd = min(d1 - d0, arr.shape[2], target_shape[2] - max(0, d0))
        if dh > 0 and dw > 0 and dd > 0 and h0 >= 0 and w0 >= 0 and d0 >= 0:
            out[h0 : h0 + dh, w0 : w0 + dw, d0 : d0 + dd] = arr[:dh, :dw, :dd]
            return out
    cid = rec.get("id", "unknown") if rec is not None else "unknown"
    raise ValueError(
        f"Cannot embed volume for {cid}: shape {arr.shape} -> target {target_shape} (bbox={bbox})"
    )


def load_p_wt(rec, expected_shape=None):
    p_path = Path(rec["u1_prob_path"])
    if not p_path.is_file():
        raise FileNotFoundError(
            f"Missing U1 OOF probability map for {rec['id']}: {p_path}. "
            f"Run complete_u1.py --mode oof first."
        )
    p_wt = np.load(p_path).astype(np.float32, copy=False)
    p_wt = np.nan_to_num(p_wt, nan=0.0, posinf=1.0, neginf=0.0)
    p_wt = np.clip(p_wt, 0.0, 1.0)
    if expected_shape is not None and p_wt.shape != tuple(expected_shape):
        p_wt = crop_to_img_shape(p_wt, expected_shape, rec)
    return p_wt


def load_wt_mask(rec, expected_shape=None):
    m_path_str = rec.get("u1_mask_path")
    if not m_path_str:
        raise FileNotFoundError(f"Missing cached U1 wt_mask path for {rec['id']}.")
    m_path = Path(m_path_str)
    if not m_path.is_file():
        raise FileNotFoundError(
            f"Missing cached U1 wt_mask file for {rec['id']}: {m_path}."
        )
    m = (np.load(m_path) > 0).astype(np.uint8, copy=False)
    if expected_shape is not None and m.shape != tuple(expected_shape):
        m = crop_to_img_shape(m, expected_shape, rec)
    return m


def _read_folds_csv(folds_path):
    fdf = pd.read_csv(folds_path)
    id_col = "id" if "id" in fdf.columns else ("case_id" if "case_id" in fdf.columns else fdf.columns[0])
    fold_col = "fold" if "fold" in fdf.columns else fdf.columns[1]
    return {str(r[id_col]).strip(): int(r[fold_col]) for _, r in fdf.iterrows()}


def _extract_manifest_items(obj):
    if isinstance(obj, dict):
        if isinstance(obj.get("cases"), list):
            return obj["cases"]
        if isinstance(obj.get("train"), list):
            return obj["train"]
    if isinstance(obj, list):
        return obj
    raise ValueError("Unrecognized manifest format; expected dict with 'cases' or 'train' list.")


def _enrich_from_train_manifests(records, candidate_paths, base_dir, cache_dir):
    seen = set()
    extra_by_id = {}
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
            with open(p, "r") as f:
                obj = json.load(f)
            items = _extract_manifest_items(obj)
        except Exception as e:
            log(f"WARN: Could not read optional train manifest {p}: {e}")
            continue
        for it in items:
            cid = str(it.get("id") or it.get("case_id") or "").strip()
            if cid and cid not in extra_by_id:
                extra_by_id[cid] = (it, p.parent)

    search_base = [cache_dir, base_dir]
    n_wt_c, n_tc_c = 0, 0
    for r in records:
        cid = r["id"]
        if cid in extra_by_id:
            it, m_parent = extra_by_id[cid]
            roots = [m_parent] + search_base
            if not r.get("img_path") and it.get("img_path"):
                r["img_path"] = resolve_path(it.get("img_path"), roots, allow_basename=False, allow_parent_match=True)
            if not r.get("seg_path"):
                raw_seg = it.get("seg_path") or it.get("gt_path") or it.get("label_path")
                if raw_seg:
                    r["seg_path"] = resolve_path(raw_seg, roots, allow_basename=False, allow_parent_match=True)
            if not r.get("bbox") and it.get("bbox") is not None:
                r["bbox"] = it.get("bbox")
            if not r.get("wt_coords_path") and it.get("wt_coords_path"):
                wp = resolve_path(it.get("wt_coords_path"), roots, allow_basename=False, allow_parent_match=True)
                if wp and Path(wp).is_file():
                    r["wt_coords_path"] = wp
            if not r.get("tc_coords_path") and it.get("tc_coords_path"):
                tp = resolve_path(it.get("tc_coords_path"), roots, allow_basename=False, allow_parent_match=True)
                if tp and Path(tp).is_file():
                    r["tc_coords_path"] = tp
        if r.get("wt_coords_path") and Path(r["wt_coords_path"]).is_file():
            n_wt_c += 1
        if r.get("tc_coords_path") and Path(r["tc_coords_path"]).is_file():
            n_tc_c += 1
    return extra_by_id, n_wt_c, n_tc_c


def load_u2_records(args, base_dir, cache_dir, u1_oof_dir):
    # Hard guard against accidentally training U2 on test predictions
    if any(part.lower() == "resuuu_test_preds" for part in u1_oof_dir.parts):
        raise ValueError(
            f"Refusing to train U2 on test predictions directory: {u1_oof_dir}. "
            f"Use the leak-free OOF cache (resuuu_oof_preds/u1)."
        )

    manifest_path = None
    if args.u1_oof_manifest:
        mp = Path(args.u1_oof_manifest)
        if not mp.is_absolute():
            mp = base_dir / mp
        if not mp.is_file():
            raise FileNotFoundError(f"Explicit --u1-oof-manifest not found: {mp}")
        manifest_path = mp
        if not args.u1_oof_dir_explicit:
            u1_oof_dir = mp.parent
    else:
        if not u1_oof_dir.is_dir() and not args.u1_oof_dir_explicit:
            alt_dir = base_dir / "resuuu_oof" / "u1"
            if alt_dir.is_dir():
                log(f"Default U1 cache {u1_oof_dir} not found; falling back to legacy {alt_dir}.")
                u1_oof_dir = alt_dir
        cand_mp = u1_oof_dir / "u1_oof_manifest.json"
        if cand_mp.is_file():
            manifest_path = cand_mp

    if not u1_oof_dir.is_dir():
        raise FileNotFoundError(
            f"Missing U1 OOF cache directory: {u1_oof_dir}. "
            f"Run complete_u1.py --mode oof first."
        )

    folds_csv_path = cache_dir / "folds.csv"
    train_manifest_override = (
        (Path(args.train_manifest) if Path(args.train_manifest).is_absolute() else base_dir / args.train_manifest)
        if args.train_manifest
        else None
    )
    if args.train_manifest and not train_manifest_override.is_file():
        raise FileNotFoundError(f"Explicit --train-manifest not found: {train_manifest_override}")

    meta = {
        "u1_oof_dir": u1_oof_dir,
        "u1_manifest_path": manifest_path,
        "manifest_thresh": None,
        "split_source": None,
        "n_missing_in_manifest": 0,
        "source_mode": None,
    }

    if manifest_path is not None:
        with open(manifest_path, "r") as f:
            u1_manifest = json.load(f)
        stage = str(u1_manifest.get("stage", "")).lower()
        if "test" in stage:
            raise ValueError(
                f"Refusing to train U2 on non-OOF U1 manifest stage={u1_manifest.get('stage')!r} "
                f"from {manifest_path}."
            )
        meta["source_mode"] = "u1_oof_manifest"
        meta["manifest_thresh"] = (
            float(u1_manifest["thresh"]) if u1_manifest.get("thresh") is not None else None
        )
        meta["split_source"] = u1_manifest.get("split_source")
        meta["n_missing_in_manifest"] = int(u1_manifest.get("n_missing_ids", 0) or 0)

        t_cache_dir = u1_manifest.get("train_cache_dir")
        t_manifest_path = u1_manifest.get("train_manifest_path")
        t_cache_resolved = None
        if t_cache_dir:
            p_tc = Path(str(t_cache_dir).replace("\\", "/"))
            if p_tc.is_dir():
                t_cache_resolved = p_tc
        common_roots = [t_cache_resolved, cache_dir, base_dir]
        prob_roots = [u1_oof_dir, manifest_path.parent]
        mask_roots = [u1_oof_dir / "wt_mask", manifest_path.parent / "wt_mask"]

        raw_cases = _extract_manifest_items(u1_manifest)
        records = []
        fmap = {}
        seen_ids = set()
        for c in raw_cases:
            cid = str(c.get("id") or c.get("case_id") or "").strip()
            if not cid or cid in seen_ids:
                continue
            if c.get("fold") is None:
                raise ValueError(f"Case {cid} in {manifest_path} is missing 'fold'.")
            fi = int(c["fold"])
            seen_ids.add(cid)

            raw_prob = c.get("u1_prob_path")
            prob_path = (
                resolve_path(raw_prob, prob_roots, allow_basename=True, allow_parent_match=False)
                if raw_prob
                else str(u1_oof_dir / f"{cid}.npy")
            )
            if not Path(prob_path).is_file():
                fallback_p = u1_oof_dir / f"{cid}.npy"
                if fallback_p.is_file():
                    prob_path = str(fallback_p)

            raw_mask = c.get("u1_mask_path")
            mask_path = None
            if raw_mask:
                cand_m = resolve_path(raw_mask, mask_roots, allow_basename=True, allow_parent_match=False)
                if cand_m and Path(cand_m).is_file():
                    mask_path = cand_m
            if mask_path is None:
                fallback_m = u1_oof_dir / "wt_mask" / f"{cid}.npy"
                if fallback_m.is_file():
                    mask_path = str(fallback_m)

            img_path = resolve_path(c.get("img_path"), common_roots, allow_basename=False, allow_parent_match=True)
            raw_gt = c.get("gt_path") or c.get("seg_path") or c.get("label_path")
            seg_path = (
                resolve_path(raw_gt, common_roots, allow_basename=False, allow_parent_match=True)
                if raw_gt
                else None
            )

            rec = {
                "id": cid,
                "fold": fi,
                "img_path": img_path,
                "seg_path": seg_path,
                "u1_prob_path": prob_path,
                "u1_mask_path": mask_path,
                "bbox": c.get("bbox"),
                "gt_mode": c.get("gt_mode"),
                "img_shape": c.get("img_shape"),
                "gt_shape": c.get("gt_shape"),
                "pred_wt_bbox": c.get("pred_wt_bbox"),
                "gt_wt_bbox": c.get("gt_wt_bbox"),
                "has_gt_wt": bool(c.get("has_gt_wt", True)),
                "has_gt_tc": bool(c.get("has_gt_tc", True)),
                "wt_coords_path": (
                    resolve_path(c.get("wt_coords_path"), common_roots, allow_basename=False, allow_parent_match=True)
                    if c.get("wt_coords_path")
                    else None
                ),
                "tc_coords_path": (
                    resolve_path(c.get("tc_coords_path"), common_roots, allow_basename=False, allow_parent_match=True)
                    if c.get("tc_coords_path")
                    else None
                ),
            }
            records.append(rec)
            fmap[cid] = fi

        # Optionally enrich with precomputed wt_coords_path / tc_coords_path from train cache manifest
        t_manifest_candidates = [
            train_manifest_override,
            str(t_manifest_path).replace("\\", "/") if t_manifest_path else None,
            str(t_cache_resolved / "manifest.json") if t_cache_resolved else None,
            str(cache_dir / "manifest.json"),
        ]
        _, n_wt_c, n_tc_c = _enrich_from_train_manifests(
            records, t_manifest_candidates, base_dir, cache_dir
        )

        # Cross-check fold consistency against folds.csv if present (leak prevention)
        if folds_csv_path.is_file():
            csv_fmap = _read_folds_csv(folds_csv_path)
            mismatches = [
                f"{cid} (oof={fi}, csv={csv_fmap[cid]})"
                for cid, fi in fmap.items()
                if cid in csv_fmap and csv_fmap[cid] != fi
            ]
            if mismatches:
                raise ValueError(
                    f"Fold assignment mismatch between {manifest_path} and {folds_csv_path} "
                    f"({len(mismatches)} cases, first 5: {mismatches[:5]}). "
                    f"Aborting to prevent cross-fold leakage."
                )
            extra_missing = sorted(set(csv_fmap.keys()) - set(fmap.keys()))
            if extra_missing and not args.allow_partial_oof:
                raise ValueError(
                    f"U1 OOF manifest {manifest_path} is missing {len(extra_missing)} IDs listed in "
                    f"{folds_csv_path} (first 5: {extra_missing[:5]}). "
                    f"Finish all U1 folds or pass --allow-partial-oof."
                )
            if extra_missing:
                log(
                    f"WARN: --allow-partial-oof active; {len(extra_missing)} IDs from {folds_csv_path} "
                    f"are absent from U1 OOF manifest."
                )

        if meta["n_missing_in_manifest"] > 0 and not args.allow_partial_oof:
            raise ValueError(
                f"U1 OOF manifest {manifest_path} reports n_missing_ids={meta['n_missing_in_manifest']}. "
                f"Finish missing U1 cases or pass --allow-partial-oof."
            )
        if meta["n_missing_in_manifest"] > 0:
            log(f"WARN: --allow-partial-oof active; manifest reports n_missing_ids={meta['n_missing_in_manifest']}.")

        meta["n_wt_coords"] = n_wt_c
        meta["n_tc_coords"] = n_tc_c
        meta["n_gt_bbox"] = sum(1 for r in records if _valid_bbox(r.get("gt_wt_bbox")))
        meta["n_wt_mask"] = sum(1 for r in records if r.get("u1_mask_path") and Path(r["u1_mask_path"]).is_file())
        return records, fmap, meta

    # Legacy fallback: no u1_oof_manifest.json (uses cache_dir/manifest.json + cache_dir/folds.csv)
    t_manifest_path = train_manifest_override or (cache_dir / "manifest.json")
    if not t_manifest_path.is_file() or not folds_csv_path.is_file():
        raise FileNotFoundError(
            f"Could not find {u1_oof_dir / 'u1_oof_manifest.json'} OR legacy cache files "
            f"({t_manifest_path}, {folds_csv_path}). Run complete_u1.py --mode oof first."
        )
    meta["source_mode"] = "legacy_cache_manifest"
    meta["split_source"] = str(folds_csv_path)

    with open(t_manifest_path, "r") as f:
        t_manifest = json.load(f)
    fmap = _read_folds_csv(folds_csv_path)
    roots = [t_manifest_path.parent, cache_dir, base_dir]
    records = []
    for c in _extract_manifest_items(t_manifest):
        cid = str(c.get("id") or c.get("case_id") or "").strip()
        if cid not in fmap:
            continue
        raw_gt = c.get("seg_path") or c.get("gt_path") or c.get("label_path")
        wp = resolve_path(c.get("wt_coords_path"), roots, allow_basename=False, allow_parent_match=True) if c.get("wt_coords_path") else None
        tp = resolve_path(c.get("tc_coords_path"), roots, allow_basename=False, allow_parent_match=True) if c.get("tc_coords_path") else None
        mp_file = u1_oof_dir / "wt_mask" / f"{cid}.npy"
        records.append({
            "id": cid,
            "fold": fmap[cid],
            "img_path": resolve_path(c.get("img_path"), roots, allow_basename=False, allow_parent_match=True),
            "seg_path": resolve_path(raw_gt, roots, allow_basename=False, allow_parent_match=True) if raw_gt else None,
            "u1_prob_path": str(u1_oof_dir / f"{cid}.npy"),
            "u1_mask_path": str(mp_file) if mp_file.is_file() else None,
            "bbox": c.get("bbox"),
            "gt_mode": c.get("gt_mode"),
            "img_shape": c.get("img_shape"),
            "gt_shape": c.get("gt_shape"),
            "pred_wt_bbox": None,
            "gt_wt_bbox": None,
            "has_gt_wt": True,
            "has_gt_tc": True,
            "wt_coords_path": wp if (wp and Path(wp).is_file()) else None,
            "tc_coords_path": tp if (tp and Path(tp).is_file()) else None,
        })
    meta["n_wt_coords"] = sum(1 for r in records if r.get("wt_coords_path"))
    meta["n_tc_coords"] = sum(1 for r in records if r.get("tc_coords_path"))
    meta["n_gt_bbox"] = 0
    meta["n_wt_mask"] = sum(1 for r in records if r.get("u1_mask_path"))
    return records, fmap, meta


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
        in_ch=5,
        out_ch=1,
        chs=DEFAULT_CHS,
        enc_blocks=DEFAULT_ENC_BLOCKS,
        dec_blocks=DEFAULT_DEC_BLOCKS,
        dropout=0.0,
        deep_sup=True,
        grad_ckpt=True,
    ):
        super().__init__()
        self.chs = tuple(chs)
        self.enc_blocks = tuple(enc_blocks)
        self.dec_blocks = tuple(dec_blocks)
        self.deep_sup = deep_sup
        self.grad_ckpt = grad_ckpt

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

    def _run(self, module, x):
        if self.grad_ckpt and self.training:
            h = x
            for blk in module:
                h = checkpoint(blk, h, use_reentrant=False)
            return h
        return module(x)

    def forward(self, x, enc_add=None, dec_add=None, return_feats=False):
        encs = []
        h = x
        for i, stage in enumerate(self.enc_stages):
            h = self._run(stage, h)
            if enc_add is not None and enc_add[i] is not None:
                h = h + enc_add[i]
            encs.append(h)

        decs = []
        ds_outs = []
        h = encs[-1]
        if not return_feats:
            encs[-1] = None
        for idx, i in enumerate(range(len(self.chs) - 2, -1, -1)):
            u = self.ups[idx](h)
            skip = encs[i]
            if not return_feats:
                encs[i] = None
            if u.shape[2:] != skip.shape[2:]:
                u = F.interpolate(u, size=skip.shape[2:], mode="trilinear", align_corners=False)
            if u.dtype != skip.dtype:
                skip = skip.to(u.dtype)
            h = torch.cat([u, skip], dim=1)
            del u, skip
            h = self._run(self.dec_stages[idx], h)
            if dec_add is not None and dec_add[idx] is not None:
                h = h + dec_add[idx]
            if return_feats:
                decs.append(h)
            if self.deep_sup and self.training and idx < len(self.ds_heads):
                ds_outs.append(self.ds_heads[idx](h))

        out = self.head(h)
        if return_feats:
            return out, ds_outs, encs, decs
        if self.deep_sup and self.training:
            return out, ds_outs
        return out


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


def pad_pair_to_min(img, seg, p, wt_mask=None):
    _, h, w, d = img.shape
    ph = max(0, p - h)
    pw = max(0, p - w)
    pd_ = max(0, p - d)
    if ph == 0 and pw == 0 and pd_ == 0:
        return img, seg, wt_mask, (0, 0, 0)
    pt, pb = ph // 2, ph - ph // 2
    pl, pr = pw // 2, pw - pw // 2
    pf, pk = pd_ // 2, pd_ - pd_ // 2
    img = np.pad(img, [(0, 0), (pt, pb), (pl, pr), (pf, pk)], mode="constant", constant_values=0)
    seg = np.pad(seg, [(pt, pb), (pl, pr), (pf, pk)], mode="constant", constant_values=0)
    if wt_mask is not None:
        wt_mask = np.pad(wt_mask, [(pt, pb), (pl, pr), (pf, pk)], mode="constant", constant_values=0)
    return img, seg, wt_mask, (pt, pl, pf)


def build_loss_weight(gt_wt_f, p_wt_raw, loss_mode="union", wt_mask_thr=0.10, cached_wt_mask=None):
    if loss_mode == "full":
        return np.ones_like(gt_wt_f, dtype=np.float32)
    if loss_mode == "wt_gt":
        return gt_wt_f
    if loss_mode == "pwt_mask":
        if cached_wt_mask is not None:
            return (cached_wt_mask > 0).astype(np.float32)
        return (p_wt_raw >= wt_mask_thr).astype(np.float32)
    if loss_mode == "pwt_soft":
        return np.maximum(gt_wt_f, p_wt_raw).astype(np.float32)
    if loss_mode == "union":
        m = (
            (cached_wt_mask > 0).astype(np.float32)
            if cached_wt_mask is not None
            else (p_wt_raw >= wt_mask_thr).astype(np.float32)
        )
        return np.maximum(gt_wt_f, m).astype(np.float32)
    raise ValueError(f"Unsupported loss_mode: {loss_mode}")


def _shift_bbox(bbox, offset):
    if not _valid_bbox(bbox):
        return None
    ox, oy, oz = offset
    h0, h1, w0, w1, d0, d1 = [int(v) for v in bbox]
    return [h0 + ox, h1 + ox, w0 + oy, w1 + oy, d0 + oz, d1 + oz]


class TCTrainDataset(Dataset):
    def __init__(
        self,
        records,
        tc_labels=(1, 3),
        patch_size=128,
        samples_per_case=2,
        fg_prob=0.70,
        tc_fg_prob=0.70,
        loss_mode="union",
        wt_mask_thr=0.10,
        use_cached_wt_mask=False,
        pwt_aug_prob=0.30,
        ram_cache=False,
    ):
        self.records = records
        self.tc_labels = tuple(tc_labels)
        self.patch = patch_size
        self.samples_per_case = samples_per_case
        self.fg_prob = fg_prob
        self.tc_fg_prob = tc_fg_prob
        self.loss_mode = loss_mode
        self.wt_mask_thr = wt_mask_thr
        self.use_cached_wt_mask = bool(use_cached_wt_mask and loss_mode in ("pwt_mask", "union"))
        self.pwt_aug_prob = pwt_aug_prob
        self.ram_cache = ram_cache
        self.mem = {}
        self._rng = None

        if ram_cache:
            log(
                f"Preloading {len(records)} train volumes + U1 OOF maps "
                f"(cached_wt_mask={self.use_cached_wt_mask}) into system RAM..."
            )
            for r in records:
                img = np.load(r["img_path"])
                seg_raw = np.load(r["seg_path"])
                seg = crop_to_img_shape(seg_raw, img.shape[1:], r)
                p_wt = load_p_wt(r, expected_shape=img.shape[1:]).astype(np.float16)
                wt_mask = load_wt_mask(r, expected_shape=img.shape[1:]) if self.use_cached_wt_mask else None

                wp = r.get("wt_coords_path")
                if wp and Path(wp).is_file():
                    wt_pts = np.load(wp)
                else:
                    wt_pts = np.argwhere(seg > 0).astype(np.int16)

                tp = r.get("tc_coords_path")
                if tp and Path(tp).is_file():
                    tc_pts = np.load(tp)
                else:
                    tc_pts = np.argwhere(np.isin(seg, self.tc_labels)).astype(np.int16)

                self.mem[r["id"]] = (img, seg, p_wt, wt_mask, wt_pts, tc_pts)
            log("RAM preload done.")

    def __len__(self):
        return len(self.records) * self.samples_per_case

    def _get_rng(self):
        if self._rng is None:
            self._rng = np.random.default_rng(random.getrandbits(64))
        return self._rng

    def _load(self, r):
        if self.ram_cache:
            return self.mem[r["id"]]
        img = np.load(r["img_path"], mmap_mode="r")
        img_shape = img.shape[1:]
        seg_raw = np.load(r["seg_path"], mmap_mode="r")
        seg = crop_to_img_shape(seg_raw, img_shape, r)

        p_wt_raw = np.load(r["u1_prob_path"], mmap_mode="r")
        p_wt = crop_to_img_shape(p_wt_raw, img_shape, r)

        wt_mask = None
        if self.use_cached_wt_mask:
            m_raw = np.load(r["u1_mask_path"], mmap_mode="r")
            wt_mask = crop_to_img_shape(m_raw, img_shape, r)

        wp = r.get("wt_coords_path")
        wt_pts = np.load(wp, mmap_mode="r") if (wp and Path(wp).is_file()) else None
        tp = r.get("tc_coords_path")
        tc_pts = np.load(tp, mmap_mode="r") if (tp and Path(tp).is_file()) else None
        return img, seg, p_wt, wt_mask, wt_pts, tc_pts

    def _origin_from_center(self, c, shape):
        p = self.patch
        h, w, d = shape
        jx = random.randint(-p // 4, p // 4)
        jy = random.randint(-p // 4, p // 4)
        jz = random.randint(-p // 4, p // 4)
        x0 = max(0, min(int(c[0]) + jx - p // 2, h - p))
        y0 = max(0, min(int(c[1]) + jy - p // 2, w - p))
        z0 = max(0, min(int(c[2]) + jz - p // 2, d - p))
        return x0, y0, z0

    def _sample_tc_from_bbox(self, seg, bbox, shape):
        if not _valid_bbox(bbox):
            return None
        h, w, d = shape
        h0 = max(0, min(int(bbox[0]), h))
        h1 = max(h0, min(int(bbox[1]), h))
        w0 = max(0, min(int(bbox[2]), w))
        w1 = max(w0, min(int(bbox[3]), w))
        d0 = max(0, min(int(bbox[4]), d))
        d1 = max(d0, min(int(bbox[5]), d))
        if h1 <= h0 or w1 <= w0 or d1 <= d0:
            return None
        sub = np.asarray(seg[h0:h1:2, w0:w1:2, d0:d1:2])
        pts = np.argwhere(np.isin(sub, self.tc_labels))
        if pts.shape[0] > 0:
            pt = pts[random.randint(0, pts.shape[0] - 1)]
            return (h0 + int(pt[0]) * 2, w0 + int(pt[1]) * 2, d0 + int(pt[2]) * 2)
        if (h1 - h0) * (w1 - w0) * (d1 - d0) <= 2_000_000:
            sub1 = np.asarray(seg[h0:h1, w0:w1, d0:d1])
            pts1 = np.argwhere(np.isin(sub1, self.tc_labels))
            if pts1.shape[0] > 0:
                pt = pts1[random.randint(0, pts1.shape[0] - 1)]
                return (h0 + int(pt[0]), w0 + int(pt[1]), d0 + int(pt[2]))
        return None

    def _sample_from_bbox(self, bbox, shape):
        if not _valid_bbox(bbox):
            return None
        h, w, d = shape
        h0 = max(0, min(int(bbox[0]), h - 1))
        h1 = max(h0 + 1, min(int(bbox[1]), h))
        w0 = max(0, min(int(bbox[2]), w - 1))
        w1 = max(w0 + 1, min(int(bbox[3]), w))
        d0 = max(0, min(int(bbox[4]), d - 1))
        d1 = max(d0 + 1, min(int(bbox[5]), d))
        return (
            random.randint(h0, h1 - 1),
            random.randint(w0, w1 - 1),
            random.randint(d0, d1 - 1),
        )

    def _sample_origin(self, shape, seg, wt_pts, tc_pts, gt_bbox, pred_bbox, has_gt_tc=True):
        p = self.patch
        h, w, d = shape
        if random.random() < self.fg_prob:
            c = None
            want_tc = random.random() < self.tc_fg_prob
            if want_tc and has_gt_tc:
                if tc_pts is not None and tc_pts.shape[0] > 0:
                    c = tc_pts[random.randint(0, tc_pts.shape[0] - 1)]
                elif gt_bbox is not None:
                    c = self._sample_tc_from_bbox(seg, gt_bbox, shape)
            if c is None:
                if wt_pts is not None and wt_pts.shape[0] > 0:
                    c = wt_pts[random.randint(0, wt_pts.shape[0] - 1)]
                elif gt_bbox is not None:
                    c = self._sample_from_bbox(gt_bbox, shape)
                elif pred_bbox is not None:
                    c = self._sample_from_bbox(pred_bbox, shape)
                elif tc_pts is not None and tc_pts.shape[0] > 0:
                    c = tc_pts[random.randint(0, tc_pts.shape[0] - 1)]
                else:
                    sub = np.asarray(seg[::4, ::4, ::4])
                    pts = np.argwhere(sub > 0)
                    if pts.shape[0] > 0:
                        pt = pts[random.randint(0, pts.shape[0] - 1)]
                        c = (int(pt[0]) * 4, int(pt[1]) * 4, int(pt[2]) * 4)
            if c is not None:
                return self._origin_from_center(c, shape)
        return (
            random.randint(0, max(0, h - p)),
            random.randint(0, max(0, w - p)),
            random.randint(0, max(0, d - p)),
        )

    def __getitem__(self, idx):
        r = self.records[idx % len(self.records)]
        img, seg, p_wt, wt_mask, wt_pts, tc_pts = self._load(r)
        p = self.patch
        _, h, w, d = img.shape
        if p_wt.shape != seg.shape:
            raise ValueError(f"Shape mismatch for {r['id']}: p_wt {p_wt.shape} != seg {seg.shape}")
        if wt_mask is not None and wt_mask.shape != seg.shape:
            raise ValueError(f"Shape mismatch for {r['id']}: wt_mask {wt_mask.shape} != seg {seg.shape}")

        gt_bbox = r.get("gt_wt_bbox")
        pred_bbox = r.get("pred_wt_bbox")
        has_gt_tc = bool(r.get("has_gt_tc", True))

        if h < p or w < p or d < p:
            p_wt_f = np.clip(
                np.nan_to_num(np.asarray(p_wt, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            img5_full = np.concatenate([np.asarray(img, dtype=np.float32), p_wt_f[None, ...]], axis=0)
            m_full = (np.asarray(wt_mask) > 0).astype(np.uint8) if wt_mask is not None else None
            img5_f, seg_u, m_u, offset = pad_pair_to_min(img5_full, np.asarray(seg), p, wt_mask=m_full)
            off_arr = np.array(offset, dtype=np.int16)
            wt_p = (np.asarray(wt_pts) + off_arr) if (wt_pts is not None and wt_pts.shape[0] > 0) else None
            tc_p = (np.asarray(tc_pts) + off_arr) if (tc_pts is not None and tc_pts.shape[0] > 0) else None
            gt_b_p = _shift_bbox(gt_bbox, offset)
            pred_b_p = _shift_bbox(pred_bbox, offset)
            x0, y0, z0 = self._sample_origin(seg_u.shape, seg_u, wt_p, tc_p, gt_b_p, pred_b_p, has_gt_tc)
            x_patch = img5_f[:, x0 : x0 + p, y0 : y0 + p, z0 : z0 + p]
            seg_patch = seg_u[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p]
            m_patch = m_u[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p] if m_u is not None else None
        else:
            x0, y0, z0 = self._sample_origin(seg.shape, seg, wt_pts, tc_pts, gt_bbox, pred_bbox, has_gt_tc)
            x4 = np.array(img[:, x0 : x0 + p, y0 : y0 + p, z0 : z0 + p], dtype=np.float32, copy=True)
            pw_patch = np.array(p_wt[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p], dtype=np.float32, copy=True)
            pw_patch = np.clip(np.nan_to_num(pw_patch, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            x_patch = np.concatenate([x4, pw_patch[None, ...]], axis=0)
            seg_patch = np.asarray(seg[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p])
            m_patch = (
                (np.asarray(wt_mask[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p]) > 0).astype(np.uint8)
                if wt_mask is not None
                else None
            )

        y_tc = np.isin(seg_patch, self.tc_labels)
        y_wt = seg_patch > 0

        for ax in (1, 2, 3):
            if random.random() < 0.5:
                x_patch = np.flip(x_patch, axis=ax)
                y_tc = np.flip(y_tc, axis=ax - 1)
                y_wt = np.flip(y_wt, axis=ax - 1)
                if m_patch is not None:
                    m_patch = np.flip(m_patch, axis=ax - 1)

        if random.random() < 0.5:
            k = random.randint(1, 3)
            x_patch = np.rot90(x_patch, k=k, axes=(1, 2))
            y_tc = np.rot90(y_tc, k=k, axes=(0, 1))
            y_wt = np.rot90(y_wt, k=k, axes=(0, 1))
            if m_patch is not None:
                m_patch = np.rot90(m_patch, k=k, axes=(0, 1))

        x_patch = np.ascontiguousarray(x_patch, dtype=np.float32)
        y_tc = np.ascontiguousarray(y_tc, dtype=np.float32)
        y_wt = np.ascontiguousarray(y_wt, dtype=np.float32)
        if m_patch is not None:
            m_patch = np.ascontiguousarray(m_patch, dtype=np.uint8)

        # Compute conditional loss weights from un-jittered p_WT (or cached wt_mask) before channel-4 jitter
        w_patch = build_loss_weight(
            y_wt,
            x_patch[4],
            self.loss_mode,
            self.wt_mask_thr,
            cached_wt_mask=m_patch,
        )

        # MRI intensity augmentations strictly on channels 0..3 (never on p_WT channel 4)
        if random.random() < 0.7:
            for c in range(4):
                nz = x_patch[c] != 0.0
                if np.any(nz):
                    sc = np.float32(random.uniform(0.90, 1.10))
                    sh = np.float32(random.uniform(-0.10, 0.10))
                    x_patch[c, nz] = x_patch[c, nz] * sc + sh

        if random.random() < 0.2:
            sigma = np.float32(random.uniform(0.01, 0.05))
            nz = np.any(x_patch[:4] != 0.0, axis=0)
            if np.any(nz):
                noise = self._get_rng().standard_normal((4, p, p, p), dtype=np.float32) * sigma
                x_patch[:4, nz] += noise[:, nz]

        # Mild probability jitter on p_WT channel 4 (preserves 0->0 and [0, 1] bounds)
        if self.pwt_aug_prob > 0.0 and random.random() < self.pwt_aug_prob:
            pw_c = x_patch[4]
            nz_p = pw_c > 0.0
            if np.any(nz_p):
                gamma = np.float32(random.uniform(0.85, 1.15))
                sc = np.float32(random.uniform(0.90, 1.05))
                pw_c[nz_p] = np.clip((pw_c[nz_p] ** gamma) * sc, 0.0, 1.0)
                if random.random() < 0.5:
                    n_sig = np.float32(random.uniform(0.0, 0.02))
                    if n_sig > 0.0:
                        pw_noise = self._get_rng().standard_normal(int(nz_p.sum()), dtype=np.float32) * n_sig
                        pw_c[nz_p] = np.clip(pw_c[nz_p] + pw_noise, 0.0, 1.0)

        return (
            torch.from_numpy(x_patch),
            torch.from_numpy(y_tc[None, ...]),
            torch.from_numpy(w_patch[None, ...]),
        )


def masked_dice_bce_loss(logits, target, weight=None):
    lg = logits.float()
    tgt = target.float()
    bce_map = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none")
    if weight is None:
        w = torch.ones_like(tgt)
        bce = bce_map.mean()
        has_w = None
    else:
        w = weight.float().clamp(0.0, 1.0)
        w_sum = w.sum()
        has_w = w_sum > 0
        bce = (bce_map * w).sum() / w_sum.clamp_min(1.0)

    probs = torch.sigmoid(lg)
    inter = (w * probs * tgt).sum(dim=(0, 2, 3, 4))
    denom = (w * probs).sum(dim=(0, 2, 3, 4)) + (w * tgt).sum(dim=(0, 2, 3, 4))
    has_fg = (w * tgt).sum(dim=(0, 2, 3, 4)) > 0
    dice_per_c = (2.0 * inter + 1.0) / (denom + 1.0)
    fg_count = has_fg.sum()
    dice_mean = (dice_per_c * has_fg.to(lg.dtype)).sum() / fg_count.clamp_min(1).to(lg.dtype)
    dice_loss = 1.0 - dice_mean
    loss = torch.where(fg_count > 0, 0.5 * dice_loss + 0.5 * bce, bce)
    if has_w is not None:
        loss = torch.where(has_w, loss, lg.sum() * 0.0)
    return loss


def compute_total_loss(outputs, target, weight=None, ds_weights=(0.5, 0.25, 0.125)):
    if not isinstance(outputs, tuple):
        return masked_dice_bce_loss(outputs, target, weight)
    main_out, ds_outs = outputs
    total = masked_dice_bce_loss(main_out, target, weight)
    w_sum = 1.0
    for i, d_out in enumerate(ds_outs):
        if i >= len(ds_weights):
            break
        dw = ds_weights[i]
        sz = d_out.shape[2:]
        if weight is None:
            t_ds = F.interpolate(target.float(), size=sz, mode="area")
            w_ds = None
        else:
            w_f = weight.float()
            w_ds = F.interpolate(w_f, size=sz, mode="area")
            tw_ds = F.interpolate(target.float() * w_f, size=sz, mode="area")
            t_ds = (tw_ds / w_ds.clamp_min(1e-6)).clamp(0.0, 1.0)
        total = total + dw * masked_dice_bce_loss(d_out, t_ds, w_ds)
        w_sum += dw
    return total / w_sum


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
def predict_volume_sw(model, vol_5hwd, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype):
    model.eval()
    padded, sl = pad_to_min_4d(vol_5hwd.astype(np.float32, copy=False), patch)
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


def compute_tc_metrics(p_cond, p_wt, gt_tc, gt_wt, thresh=0.50):
    p_joint = p_cond * p_wt
    p = p_joint >= thresh
    g = gt_tc.astype(bool)
    ps = int(p.sum())
    gs = int(g.sum())

    # Conditional Dice strictly inside ground-truth WT mask
    gw = gt_wt.astype(bool)
    pc_wt = (p_cond >= thresh) & gw
    pcs = int(pc_wt.sum())
    if pcs == 0 and gs == 0:
        cond_dice = 1.0
    elif pcs == 0 or gs == 0:
        cond_dice = 0.0
    else:
        cond_dice = (2.0 * int((pc_wt & g).sum())) / (pcs + gs)

    if ps == 0 and gs == 0:
        return 1.0, 1.0, 1.0, 0.0, 100.0, cond_dice
    if ps == 0 or gs == 0:
        return 0.0, 0.0 if gs > 0 else 1.0, 0.0 if ps > 0 else 1.0, HD95_MAX, 0.0, cond_dice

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
    d_p2g = distance_transform_edt(~sg)[sp]
    d_g2p = distance_transform_edt(~sp)[sg]
    hd95 = float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))
    combo = 50.0 * dice + 50.0 * max(0.0, 1.0 - hd95 / HD95_MAX)
    return dice, rec, prec, hd95, combo, cond_dice


def evaluate_fold(
    model,
    val_records,
    tc_labels,
    patch,
    overlap,
    sw_batch_size,
    n_tta,
    gwin,
    device,
    amp_dtype,
    thresh=0.50,
    save_oof_dir=None,
    save_cond_oof_dir=None,
):
    dices, recs, precs, hd95s, combos, cdices = [], [], [], [], [], []
    if save_oof_dir is not None:
        save_oof_dir.mkdir(parents=True, exist_ok=True)
    if save_cond_oof_dir is not None:
        save_cond_oof_dir.mkdir(parents=True, exist_ok=True)

    for r in val_records:
        img = np.load(r["img_path"]).astype(np.float32, copy=False)
        img_shape = img.shape[1:]
        seg_raw = np.load(r["seg_path"])
        p_wt = load_p_wt(r, expected_shape=img_shape)
        vol5 = np.concatenate([img, p_wt[None, ...]], axis=0)

        p_cond = predict_volume_sw(model, vol5, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype)
        p_joint = p_cond * p_wt

        # Embed back to seg_raw.shape if gt_mode == "full" (no-op when cropped)
        p_cond_eval = align_volume_to_target(p_cond, r, seg_raw.shape)
        p_wt_eval = align_volume_to_target(p_wt, r, seg_raw.shape)
        gt_wt = seg_raw > 0
        gt_tc = np.isin(seg_raw, tc_labels)

        d, rc, pr, hd, cb, cd = compute_tc_metrics(p_cond_eval, p_wt_eval, gt_tc, gt_wt, thresh=thresh)
        dices.append(d)
        recs.append(rc)
        precs.append(pr)
        hd95s.append(hd)
        combos.append(cb)
        cdices.append(cd)
        if save_oof_dir is not None:
            np.save(save_oof_dir / f"{r['id']}.npy", p_joint.astype(np.float16))
        if save_cond_oof_dir is not None:
            np.save(save_cond_oof_dir / f"{r['id']}.npy", p_cond.astype(np.float16))

    return {
        "dice": float(np.mean(dices)),
        "cond_dice": float(np.mean(cdices)),
        "recall": float(np.mean(recs)),
        "prec": float(np.mean(precs)),
        "hd95": float(np.mean(hd95s)),
        "combo": float(np.mean(combos)),
    }


def build_lr_lambda(warmup_epochs, total_epochs, min_ratio=0.003):
    def fn(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(max(1, warmup_epochs))
        prog = float(ep - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        prog = min(1.0, max(0.0, prog))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return fn


def train_one_fold(
    fold,
    train_records,
    val_records,
    args,
    tc_labels,
    ckpt_dir,
    meta,
    use_cached_wt_mask,
    oof_dir,
    cond_oof_dir,
    device,
    amp_dtype,
):
    seed_everything(args.seed + fold)
    tr_ids = {r["id"] for r in train_records}
    va_ids = [r["id"] for r in val_records]
    if tr_ids.intersection(va_ids):
        raise ValueError(f"Fold {fold} train/val overlap detected: {sorted(tr_ids.intersection(va_ids))[:5]}")

    fold_ckpt_dir = ckpt_dir / "u2"
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = fold_ckpt_dir / f"last_u2_fold{fold}.pt"
    best_path = fold_ckpt_dir / f"best_u2_fold{fold}.pt"
    hist_path = fold_ckpt_dir / f"history_u2_fold{fold}.json"

    model_cfg = {
        "stage": "u2_tc_given_wt",
        "in_ch": 5,
        "out_ch": 1,
        "chs": list(DEFAULT_CHS),
        "enc_blocks": list(DEFAULT_ENC_BLOCKS),
        "dec_blocks": list(DEFAULT_DEC_BLOCKS),
        "dropout": args.dropout,
        "deep_sup": True,
        "tc_labels": list(tc_labels),
        "loss_mode": args.loss_mode,
        "wt_mask_thr": args.wt_mask_thr,
        "use_cached_wt_mask": bool(use_cached_wt_mask),
    }
    model = ResUNet3D(
        in_ch=5,
        out_ch=1,
        chs=DEFAULT_CHS,
        enc_blocks=DEFAULT_ENC_BLOCKS,
        dec_blocks=DEFAULT_DEC_BLOCKS,
        dropout=args.dropout,
        deep_sup=True,
        grad_ckpt=not args.no_grad_ckpt,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    gwin = make_gaussian_window(args.patch, 0.25, device)

    if args.oof_only:
        if not best_path.is_file():
            raise FileNotFoundError(f"Missing best checkpoint: {best_path}")
        raw = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(raw["model"], strict=True)
        m = evaluate_fold(
            model,
            val_records,
            tc_labels,
            args.patch,
            0.50,
            args.sw_batch_size,
            args.oof_tta,
            gwin,
            device,
            amp_dtype,
            thresh=args.val_thresh,
            save_oof_dir=oof_dir,
            save_cond_oof_dir=cond_oof_dir,
        )
        log(
            f"[OOF Fold {fold}] Combo={m['combo']:.3f} | Dice={m['dice']:.4f} | "
            f"CondDice={m['cond_dice']:.4f} | Rec={m['recall']:.4f} | "
            f"Prec={m['prec']:.4f} | HD95={m['hd95']:.2f}mm"
        )
        del model, gwin
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return m

    ds_tr = TCTrainDataset(
        train_records,
        tc_labels=tc_labels,
        patch_size=args.patch,
        samples_per_case=args.samples_per_case,
        fg_prob=args.fg_prob,
        tc_fg_prob=args.tc_fg_prob,
        loss_mode=args.loss_mode,
        wt_mask_thr=args.wt_mask_thr,
        use_cached_wt_mask=use_cached_wt_mask,
        pwt_aug_prob=args.pwt_aug_prob,
        ram_cache=args.ram_cache,
    )
    use_workers = 0 if args.ram_cache else args.workers
    dl_tr = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=use_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(use_workers > 0),
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=build_lr_lambda(args.warmup_epochs, args.epochs, min_ratio=0.003),
    )
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_ep = 1
    best_combo = -1.0
    best_dice = -1.0
    best_cond_dice = -1.0
    best_hd95 = HD95_MAX
    history = []

    if last_path.is_file() and not args.fresh:
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if use_scaler and ck.get("scaler") is not None:
            scaler.load_state_dict(ck["scaler"])
        start_ep = int(ck["epoch"]) + 1
        best_combo = float(ck["best_combo"])
        best_dice = float(ck.get("best_dice", -1.0))
        best_cond_dice = float(ck.get("best_cond_dice", -1.0))
        best_hd95 = float(ck.get("best_hd95", HD95_MAX))
        history = ck.get("history", [])
        if ck.get("u1_oof_dir") and str(ck["u1_oof_dir"]) != str(meta["u1_oof_dir"]):
            log(f"WARN: Resumed fold {fold} used U1 cache {ck['u1_oof_dir']} vs current {meta['u1_oof_dir']}.")
        log(
            f"[Fold {fold}] Resumed from epoch {start_ep - 1} | "
            f"BestCombo={best_combo:.3f} (Dice={best_dice:.4f}, CondDice={best_cond_dice:.4f})"
        )
    else:
        mask_src = (
            "cached_wt_mask"
            if (use_cached_wt_mask and args.loss_mode in ("pwt_mask", "union"))
            else f"p_wt>={args.wt_mask_thr:.2f}"
        )
        log(
            f"[Fold {fold}] Start fresh | Params={n_params / 1e6:.2f}M | Train={len(train_records)} | "
            f"Val={len(val_records)} | Patch={args.patch}^3 | BS={args.batch_size}x{args.grad_accum} | "
            f"LossMode={args.loss_mode} ({mask_src}) | GradCkpt={not args.no_grad_ckpt} | AMP={amp_dtype}"
        )

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        n_steps = 0

        for step, (xb, yb, wb) in enumerate(dl_tr, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                outs = model(xb)
                loss = compute_total_loss(outs, yb, wb) / float(args.grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc = loss_acc + loss.detach().float() * float(args.grad_accum)
            n_steps += 1
            del xb, yb, wb, outs, loss

            if step % args.grad_accum == 0 or step == len(dl_tr):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_s = time.time() - t_ep
        train_loss = float(loss_acc.item()) / max(1, n_steps)
        lr_now = optimizer.param_groups[0]["lr"]
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

        do_val = (
            ep % args.val_every == 0
            or ep > args.epochs - args.val_tail
            or ep == args.epochs
        )
        val_metrics = None
        val_s = 0.0
        if do_val:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            t_val = time.time()
            val_metrics = evaluate_fold(
                model,
                val_records,
                tc_labels,
                args.patch,
                args.val_overlap,
                args.sw_batch_size,
                1,
                gwin,
                device,
                amp_dtype,
                thresh=args.val_thresh,
                save_oof_dir=None,
                save_cond_oof_dir=None,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_s = time.time() - t_val
            if val_metrics["combo"] > best_combo:
                best_combo = val_metrics["combo"]
                best_dice = val_metrics["dice"]
                best_cond_dice = val_metrics["cond_dice"]
                best_hd95 = val_metrics["hd95"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": model_cfg,
                        "fold": fold,
                        "val_ids": va_ids,
                        "u1_oof_dir": str(meta["u1_oof_dir"]),
                        "u1_oof_manifest": str(meta["u1_manifest_path"]) if meta["u1_manifest_path"] else None,
                        "epoch": ep,
                        "best_combo": best_combo,
                        "best_dice": best_dice,
                        "best_cond_dice": best_cond_dice,
                        "best_hd95": best_hd95,
                        "val_metrics": val_metrics,
                    },
                    best_path,
                )
                tag = " *BEST*"
            else:
                tag = ""
            log(
                f"[F{fold} E{ep:03d}/{args.epochs}] loss={train_loss:.4f} lr={lr_now:.2e} "
                f"Combo={val_metrics['combo']:.3f} Dice={val_metrics['dice']:.4f} "
                f"CondDice={val_metrics['cond_dice']:.4f} Rec={val_metrics['recall']:.4f} "
                f"Prec={val_metrics['prec']:.4f} HD95={val_metrics['hd95']:.2f}mm "
                f"VRAM={peak_gb:.2f}GB train_s={train_s:.1f}s val_s={val_s:.1f}s{tag}"
            )
        else:
            log(
                f"[F{fold} E{ep:03d}/{args.epochs}] loss={train_loss:.4f} lr={lr_now:.2e} "
                f"VRAM={peak_gb:.2f}GB train_s={train_s:.1f}s val_s=0.0s"
            )

        rec_ep = {
            "epoch": ep,
            "train_loss": train_loss,
            "lr": lr_now,
            "peak_vram_gb": peak_gb,
            "train_s": train_s,
            "val_s": val_s,
            "elapsed_s": train_s + val_s,
        }
        if val_metrics is not None:
            rec_ep.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(rec_ep)

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if use_scaler else None,
                "config": model_cfg,
                "fold": fold,
                "val_ids": va_ids,
                "u1_oof_dir": str(meta["u1_oof_dir"]),
                "u1_oof_manifest": str(meta["u1_manifest_path"]) if meta["u1_manifest_path"] else None,
                "epoch": ep,
                "best_combo": best_combo,
                "best_dice": best_dice,
                "best_cond_dice": best_cond_dice,
                "best_hd95": best_hd95,
                "history": history,
            },
            last_path,
        )
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

    oof_m = None
    if best_path.is_file():
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        oof_m = evaluate_fold(
            model,
            val_records,
            tc_labels,
            args.patch,
            0.50,
            args.sw_batch_size,
            args.oof_tta,
            gwin,
            device,
            amp_dtype,
            thresh=args.val_thresh,
            save_oof_dir=oof_dir,
            save_cond_oof_dir=cond_oof_dir,
        )
        with open(fold_ckpt_dir / f"oof_summary_fold{fold}.json", "w") as f:
            json.dump(oof_m, f, indent=2)
        log(
            f"[F{fold} DONE] Exported OOF (ov=0.50, tta={args.oof_tta}) -> {oof_dir} | "
            f"Combo={oof_m['combo']:.3f} Dice={oof_m['dice']:.4f} "
            f"CondDice={oof_m['cond_dice']:.4f} Rec={oof_m['recall']:.4f} "
            f"Prec={oof_m['prec']:.4f} HD95={oof_m['hd95']:.2f}mm"
        )

    del model, optimizer, scheduler, scaler, ds_tr, dl_tr, gwin
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return oof_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default="resuuu_cache")
    parser.add_argument("--ckpt-dir", type=str, default="resuuu_ckpts")
    parser.add_argument(
        "--u1-oof-dir",
        type=str,
        default=None,
        help="Defaults to resuuu_oof_preds/u1 (complete_u1.py OOF output)",
    )
    parser.add_argument(
        "--u1-oof-manifest",
        type=str,
        default="",
        help="Optional explicit path to u1_oof_manifest.json",
    )
    parser.add_argument(
        "--train-manifest",
        type=str,
        default="",
        help="Optional explicit path to train cache manifest.json (for wt/tc coords or legacy fallback)",
    )
    parser.add_argument("--oof-dir", type=str, default="resuuu_oof/u2")
    parser.add_argument("--cond-oof-dir", type=str, default="resuuu_oof/u2_cond")
    parser.add_argument("--save-cond-oof", action="store_true")
    parser.add_argument("--tc-labels", type=str, default="1,3")
    parser.add_argument("--loss-mode", type=str, default="union", choices=("union", "wt_gt", "pwt_mask", "pwt_soft", "full"))
    parser.add_argument("--wt-mask-thr", type=float, default=0.10)
    parser.add_argument(
        "--use-cached-wt-mask",
        action="store_true",
        help="Use saved wt_mask/<id>.npy for pwt_mask/union loss weighting (channel 4 stays continuous p_wt)",
    )
    parser.add_argument("--pwt-aug-prob", type=float, default=0.30)
    parser.add_argument("--allow-partial-oof", action="store_true")
    parser.add_argument("--fold", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--samples-per-case", type=int, default=2)
    parser.add_argument("--fg-prob", type=float, default=0.70)
    parser.add_argument("--tc-fg-prob", type=float, default=0.70)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--val-tail", type=int, default=15)
    parser.add_argument("--val-overlap", type=float, default=0.25)
    parser.add_argument("--val-thresh", type=float, default=0.50)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--oof-tta", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--mem-frac", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--ram-cache", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--oof-only", action="store_true")
    args = parser.parse_args()

    args.u1_oof_dir_explicit = args.u1_oof_dir is not None
    raw_u1_dir = args.u1_oof_dir if args.u1_oof_dir is not None else "resuuu_oof_preds/u1"

    tc_labels = parse_labels(args.tc_labels)
    base_dir = Path(__file__).resolve().parent
    cache_dir = Path(args.cache_dir) if Path(args.cache_dir).is_absolute() else base_dir / args.cache_dir
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else base_dir / args.ckpt_dir
    u1_oof_dir = Path(raw_u1_dir) if Path(raw_u1_dir).is_absolute() else base_dir / raw_u1_dir
    oof_dir = Path(args.oof_dir) if Path(args.oof_dir).is_absolute() else base_dir / args.oof_dir
    cond_oof_dir = (
        (Path(args.cond_oof_dir) if Path(args.cond_oof_dir).is_absolute() else base_dir / args.cond_oof_dir)
        if args.save_cond_oof
        else None
    )

    all_train, fmap, meta = load_u2_records(args, base_dir, cache_dir, u1_oof_dir)
    u1_oof_dir = meta["u1_oof_dir"]
    all_folds = sorted({fmap[r["id"]] for r in all_train})

    if not all_train:
        raise ValueError(f"No training records found in U1 OOF cache: {u1_oof_dir}")

    if args.fold.lower() == "all":
        run_folds = all_folds
    else:
        run_folds = [int(x.strip()) for x in args.fold.split(",") if x.strip() != ""]
        bad_folds = [f for f in run_folds if f not in all_folds]
        if bad_folds:
            raise ValueError(f"Requested fold(s) {bad_folds} not found in available folds {all_folds}.")

    check_records = [r for r in all_train if fmap[r["id"]] in run_folds] if args.oof_only else all_train
    missing_prob = [r["id"] for r in check_records if not r.get("u1_prob_path") or not Path(r["u1_prob_path"]).is_file()]
    if missing_prob:
        raise FileNotFoundError(
            f"Missing {len(missing_prob)} U1 OOF probability files in {u1_oof_dir} "
            f"(first 5: {missing_prob[:5]}). Finish all U1 folds before training U2."
        )
    missing_img = [r["id"] for r in check_records if not r.get("img_path") or not Path(r["img_path"]).is_file()]
    if missing_img:
        raise FileNotFoundError(f"Missing {len(missing_img)} MRI image files (first 5: {missing_img[:5]}).")
    missing_seg = [r["id"] for r in check_records if not r.get("seg_path") or not Path(r["seg_path"]).is_file()]
    if missing_seg:
        raise FileNotFoundError(f"Missing {len(missing_seg)} segmentation GT files (first 5: {missing_seg[:5]}).")

    # Decide whether to use cached binary wt_mask/<id>.npy for pwt_mask/union loss masking
    use_cached_wt_mask = False
    if args.loss_mode in ("pwt_mask", "union"):
        m_thr = meta["manifest_thresh"]
        all_have_mask = all(r.get("u1_mask_path") and Path(r["u1_mask_path"]).is_file() for r in check_records)
        if args.use_cached_wt_mask:
            if not all_have_mask:
                miss_m = [
                    r["id"] for r in check_records if not r.get("u1_mask_path") or not Path(r["u1_mask_path"]).is_file()
                ]
                raise FileNotFoundError(
                    f"--use-cached-wt-mask set, but {len(miss_m)} wt_mask files are missing "
                    f"(first 5: {miss_m[:5]})."
                )
            use_cached_wt_mask = True
            if m_thr is not None and abs(args.wt_mask_thr - m_thr) > 1e-6:
                log(
                    f"NOTE: Using cached wt_mask/ (saved at thresh={m_thr:.2f}) instead of "
                    f"--wt-mask-thr={args.wt_mask_thr:.2f} for loss masking. Channel-4 input stays continuous p_wt."
                )
        elif m_thr is not None and abs(args.wt_mask_thr - m_thr) < 1e-6 and all_have_mask:
            use_cached_wt_mask = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, device=0)
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        log(f"GPU={torch.cuda.get_device_name(0)} | MemCap={args.mem_frac:.2f} | AMP={amp_dtype}")
    else:
        amp_dtype = torch.float32
        log("Running on CPU.")

    log(
        f"Source={meta['source_mode']} | Cases={len(all_train)} | Folds={all_folds} | "
        f"SplitSource={meta['split_source']} | U1OOF={u1_oof_dir} | "
        f"ManifestThresh={meta['manifest_thresh']}"
    )
    log(
        f"Sampling assets: wt_coords={meta['n_wt_coords']}/{len(all_train)}, "
        f"tc_coords={meta['n_tc_coords']}/{len(all_train)}, "
        f"gt_wt_bbox={meta['n_gt_bbox']}/{len(all_train)}, "
        f"wt_mask={meta['n_wt_mask']}/{len(all_train)} | "
        f"UseCachedWtMask={use_cached_wt_mask}"
    )
    log(f"TC labels={tc_labels} | Out OOF={oof_dir} | SaveCond={cond_oof_dir is not None}")

    results = {}
    for f in run_folds:
        tr = [r for r in all_train if fmap[r["id"]] != f]
        va = [r for r in all_train if fmap[r["id"]] == f]
        if not tr or not va:
            raise ValueError(f"Fold {f} has empty split (train={len(tr)}, val={len(va)}).")
        res = train_one_fold(
            f, tr, va, args, tc_labels, ckpt_dir, meta, use_cached_wt_mask, oof_dir, cond_oof_dir, device, amp_dtype
        )
        if res is not None:
            results[f] = res

    if len(results) > 1:
        log("=== SUMMARY ===")
        for k in sorted(results.keys()):
            m = results[k]
            log(
                f"Fold {k}: Combo={m['combo']:.3f} Dice={m['dice']:.4f} "
                f"CondDice={m['cond_dice']:.4f} Rec={m['recall']:.4f} "
                f"Prec={m['prec']:.4f} HD95={m['hd95']:.2f}mm"
            )
        mean_cb = np.mean([m["combo"] for m in results.values()])
        mean_dc = np.mean([m["dice"] for m in results.values()])
        mean_cd = np.mean([m["cond_dice"] for m in results.values()])
        mean_hd = np.mean([m["hd95"] for m in results.values()])
        log(f"MEAN  : Combo={mean_cb:.3f} Dice={mean_dc:.4f} CondDice={mean_cd:.4f} HD95={mean_hd:.2f}mm")


if __name__ == "__main__":
    main()