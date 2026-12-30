import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import re
import time

import nibabel as nib
import numpy as np
import pandas as pd

GENERIC_DIRS = {
    "pixels_round2_clean",
    "train",
    "train_inputs",
    "train_labels",
    "test",
    "test_inputs",
    "images",
    "labels",
    "data",
    "raw",
    "nifti",
}

CACHE_VERSION = 2


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def detect_modality(stem):
    s = stem.lower()
    if re.search(r"(?:^|[_\-\.])(seg|mask|label|gt)(?:$|[_\-\.])", s):
        return "seg"
    if re.search(r"(?:^|[_\-\.])(t1ce|t1c|t1gd)(?:$|[_\-\.])", s):
        return "t1ce"
    if re.search(r"(?:^|[_\-\.])(t2f|t2flair|flair)(?:$|[_\-\.])", s):
        return "flair"
    if re.search(r"(?:^|[_\-\.])(t1n|t1)(?:$|[_\-\.])", s):
        return "t1"
    if re.search(r"(?:^|[_\-\.])(t2w|t2)(?:$|[_\-\.])", s):
        return "t2"
    return None


def strip_mod_suffix(stem):
    return re.sub(
        r"[_\-\.](t1ce|t1c|t1gd|t2f|t2flair|flair|t1n|t1|t2w|t2|seg|mask|label|gt)$",
        "",
        stem,
        flags=re.IGNORECASE,
    )


def scan_cases(data_root, include_test=True):
    train_map = {}
    test_map = {}

    for root, _, files in os.walk(data_root):
        rel = os.path.relpath(root, data_root).replace("\\", "/").lower()
        parts = [p for p in rel.split("/") if p and p != "."]
        is_test_dir = any(p in ("test", "test_inputs") or p.startswith("test_") for p in parts)
        is_train_dir = any(p in ("train", "train_inputs", "train_labels") or p.startswith("train_") for p in parts)
        parent = os.path.basename(root)
        parent_is_generic = parent.lower() in GENERIC_DIRS

        for fn in sorted(files):
            low = fn.lower()
            if not (low.endswith(".nii.gz") or low.endswith(".nii")):
                continue
            stem = fn[:-7] if low.endswith(".nii.gz") else fn[:-4]
            mod = detect_modality(stem)
            if mod is None:
                continue

            stem_id = strip_mod_suffix(stem)
            if parent_is_generic:
                cid = stem_id
            else:
                cid = parent or stem_id

            if not cid:
                continue

            if is_test_dir:
                if not include_test or mod == "seg":
                    continue
                target = test_map
            else:
                target = train_map if (is_train_dir or mod == "seg") else test_map
                if target is test_map and not include_test:
                    continue

            if cid not in target:
                target[cid] = {"t1": "", "t1ce": "", "t2": "", "flair": "", "seg": ""}
            if not target[cid][mod]:
                target[cid][mod] = os.path.join(root, fn)

    moved = []
    for cid, paths in list(test_map.items()):
        if paths["seg"]:
            train_map[cid] = paths
            moved.append(cid)
    for cid in moved:
        del test_map[cid]

    return train_map, test_map


def zscore_nonzero(vol):
    out = np.zeros_like(vol, dtype=np.float32)
    nz = vol > 0
    if not np.any(nz):
        return out
    vals = vol[nz].astype(np.float32)
    mu = float(vals.mean())
    sd = float(vals.std())
    normed = (vals - mu) / max(sd, 1e-8)
    out[nz] = np.clip(normed, -15.0, 15.0)
    return out


def compute_bbox(mask_3d, pad=4):
    h, w, d = mask_3d.shape
    coords = np.argwhere(mask_3d)
    if coords.size == 0:
        return (0, h, 0, w, 0, d)
    lo = np.maximum(coords.min(axis=0) - pad, 0)
    hi = np.minimum(coords.max(axis=0) + pad + 1, np.array([h, w, d]))
    return (int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1]), int(lo[2]), int(hi[2]))


def sample_coords(mask_3d, max_pts, rng):
    idx = np.argwhere(mask_3d)
    if idx.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.int16)
    if idx.shape[0] > max_pts:
        sel = rng.choice(idx.shape[0], size=max_pts, replace=False)
        idx = idx[sel]
    return idx.astype(np.int16)


def process_one_case(item, out_root, data_root, pad, overwrite, seed_base, is_train):
    cid, paths = item
    mods = ("t1", "t1ce", "t2", "flair")
    for m in mods:
        if not paths[m]:
            return None, f"missing {m} for {cid}"
    if is_train and not paths["seg"]:
        return None, f"missing seg for {cid}"

    sub = "train" if is_train else "test"
    case_dir = out_root / sub / cid
    img_path = case_dir / "img.npy"
    seg_path = case_dir / "seg.npy"
    meta_path = case_dir / "meta.json"

    cache_is_valid = (
        img_path.is_file()
        and meta_path.is_file()
        and ((not is_train) or seg_path.is_file())
    )
    if cache_is_valid:
        try:
            with open(meta_path, "r") as f:
                rec = json.load(f)
            cache_is_valid = (
                rec.get("cache_version") == CACHE_VERSION
                and rec.get("pad") == pad
                and rec.get("data_root") == str(data_root)
                and rec.get("split") == sub
                and rec.get("id") == cid
                and rec.get("img_path") == str(img_path)
                and rec.get("seg_path", "") == (str(seg_path) if is_train else "")
                and all(Path(p).is_file() for p in rec.get("source_paths", []))
            )
        except (OSError, json.JSONDecodeError):
            cache_is_valid = False
        if cache_is_valid:
            return rec, None

    case_dir.mkdir(parents=True, exist_ok=True)
    ref_nii = nib.load(paths["t1"])
    affine = ref_nii.affine.astype(np.float32).tolist()
    spacing = [float(x) for x in ref_nii.header.get_zooms()[:3]]

    raw_list = []
    orig_shape = None
    for m in mods:
        arr = nib.load(paths[m]).get_fdata(dtype=np.float32)
        if orig_shape is None:
            orig_shape = arr.shape
        elif arr.shape != orig_shape:
            return None, f"shape mismatch in {cid} ({m}: {arr.shape} vs {orig_shape})"
        raw_list.append(arr)

    brain = np.zeros(orig_shape, dtype=bool)
    norm_list = []
    neg_count = 0
    for arr in raw_list:
        if np.any(arr < 0):
            neg_count += 1
        brain |= arr != 0.0
        norm_list.append(zscore_nonzero(arr))
    del raw_list

    raw_labels = []
    seg_arr = None
    if is_train:
        seg_raw = np.rint(nib.load(paths["seg"]).get_fdata(dtype=np.float32)).astype(np.int16)
        if seg_raw.shape != orig_shape:
            return None, f"seg shape mismatch in {cid}: {seg_raw.shape} vs {orig_shape}"
        uvals = sorted(int(x) for x in np.unique(seg_raw).tolist())
        raw_labels = uvals
        seg_arr = seg_raw.copy()
        if 4 in uvals and 3 not in uvals:
            seg_arr[seg_arr == 4] = 3
        seg_arr = np.clip(seg_arr, 0, 3).astype(np.uint8)
        bbox_mask = brain | (seg_arr > 0)
    else:
        bbox_mask = brain

    h0, h1, w0, w1, d0, d1 = compute_bbox(bbox_mask, pad=pad)
    vol_4hwd = np.stack(norm_list, axis=0)
    del norm_list
    crop_img = np.ascontiguousarray(vol_4hwd[:, h0:h1, w0:w1, d0:d1], dtype=np.float16)
    del vol_4hwd
    np.save(img_path, crop_img)

    rec = {
        "id": cid,
        "split": sub,
        "img_path": str(img_path),
        "cache_version": CACHE_VERSION,
        "data_root": str(data_root),
        "pad": pad,
        "source_paths": [str(paths[m]) for m in mods] + ([str(paths["seg"])] if is_train else []),
        "orig_shape": [int(x) for x in orig_shape],
        "crop_shape": [int(x) for x in crop_img.shape[1:]],
        "bbox": [h0, h1, w0, w1, d0, d1],
        "spacing": spacing,
        "affine": affine,
        "neg_mods": int(neg_count),
    }

    if is_train:
        crop_seg = np.ascontiguousarray(seg_arr[h0:h1, w0:w1, d0:d1], dtype=np.uint8)
        del seg_arr
        np.save(seg_path, crop_seg)

        wt_m = crop_seg > 0
        tc_m = (crop_seg == 1) | (crop_seg == 3)
        et_m = crop_seg == 3

        rng = np.random.default_rng(seed_base + (abs(hash(cid)) % 1000000))
        wt_pts_path = case_dir / "wt_coords.npy"
        tc_pts_path = case_dir / "tc_coords.npy"
        et_pts_path = case_dir / "et_coords.npy"
        np.save(wt_pts_path, sample_coords(wt_m, 50000, rng))
        np.save(tc_pts_path, sample_coords(tc_m, 25000, rng))
        np.save(et_pts_path, sample_coords(et_m, 15000, rng))

        rec["seg_path"] = str(seg_path)
        rec["wt_coords_path"] = str(wt_pts_path)
        rec["tc_coords_path"] = str(tc_pts_path)
        rec["et_coords_path"] = str(et_pts_path)
        rec["wt_vox"] = int(wt_m.sum())
        rec["tc_vox"] = int(tc_m.sum())
        rec["et_vox"] = int(et_m.sum())
        rec["raw_labels"] = raw_labels

    with open(meta_path, "w") as f:
        json.dump(rec, f)

    return rec, None


def try_load_existing_folds(csv_path, train_ids, n_folds):
    if not csv_path or not Path(csv_path).is_file():
        return None
    try:
        df = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    if df.shape[1] < 2:
        return None
    cols_low = {c: c.lower() for c in df.columns}
    id_col = None
    fold_col = None
    for c, low in cols_low.items():
        if id_col is None and ("id" in low or "case" in low or "patient" in low):
            id_col = c
        if fold_col is None and "fold" in low:
            fold_col = c
    if id_col is None:
        id_col = df.columns[0]
    if fold_col is None:
        fold_col = df.columns[1]

    fmap = {}
    for _, row in df.iterrows():
        cid = str(row[id_col]).strip()
        try:
            fold = int(row[fold_col])
        except (TypeError, ValueError, OverflowError):
            return None
        if fold < 0 or fold >= n_folds:
            return None
        fmap[cid] = fold
    if all(cid in fmap for cid in train_ids):
        return {cid: fmap[cid] for cid in train_ids}
    return None


def make_stratified_folds(records, n_folds=5, seed=42):
    rng = np.random.default_rng(seed)
    ordered = sorted(records, key=lambda r: (r["et_vox"] > 0, r["wt_vox"], r["id"]))
    fmap = {}
    for start in range(0, len(ordered), n_folds):
        chunk = ordered[start : start + n_folds]
        perm = rng.permutation(n_folds)[: len(chunk)]
        for r, f in zip(chunk, perm):
            fmap[r["id"]] = int(f)
    return fmap


def dir_size_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return total / (1024 ** 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="pixels_round2_clean")
    parser.add_argument("--out-dir", type=str, default="cache")
    parser.add_argument("--folds-csv", type=str, default="checkpoints/stratified_folds.csv")
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--rebuild-folds", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = Path(__file__).resolve().parent
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = base_dir / data_root
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_root.is_dir():
        raise FileNotFoundError(f"Data root not found: {data_root}")
    if args.pad < 0:
        raise ValueError("--pad must be non-negative")
    if args.n_folds < 2:
        raise ValueError("--n-folds must be at least 2")
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")

    train_map, test_map = scan_cases(data_root, include_test=not args.train_only)
    log(f"Found {len(train_map)} train candidates, {len(test_map)} test candidates under {data_root}")

    train_records = []
    skipped = []
    items_tr = sorted(train_map.items(), key=lambda kv: kv[0])
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(process_one_case, it, out_dir, data_root, args.pad, args.overwrite, args.seed, True)
            for it in items_tr
        ]
        for i, fut in enumerate(futs, start=1):
            rec, err = fut.result()
            if rec is not None:
                train_records.append(rec)
            elif err:
                skipped.append(err)
            if i % 25 == 0 or i == len(futs):
                log(f"Train cache progress: {i}/{len(futs)} ({time.time() - t0:.1f}s)")

    test_records = []
    if not args.train_only and test_map:
        items_te = sorted(test_map.items(), key=lambda kv: kv[0])
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [
                ex.submit(process_one_case, it, out_dir, data_root, args.pad, args.overwrite, args.seed, False)
                for it in items_te
            ]
            for i, fut in enumerate(futs, start=1):
                rec, err = fut.result()
                if rec is not None:
                    test_records.append(rec)
                elif err:
                    skipped.append(err)
                if i % 25 == 0 or i == len(futs):
                    log(f"Test cache progress: {i}/{len(futs)} ({time.time() - t0:.1f}s)")

    train_records.sort(key=lambda r: r["id"])
    test_records.sort(key=lambda r: r["id"])
    train_ids = [r["id"] for r in train_records]

    out_folds_path = out_dir / "folds.csv"
    fmap = None
    fold_src = ""
    if not args.rebuild_folds and out_folds_path.is_file():
        fmap = try_load_existing_folds(out_folds_path, train_ids, args.n_folds)
        if fmap is not None:
            fold_src = str(out_folds_path)
    if fmap is None and not args.rebuild_folds and args.folds_csv:
        cand = Path(args.folds_csv)
        if not cand.is_absolute():
            cand = base_dir / cand
        fmap = try_load_existing_folds(cand, train_ids, args.n_folds)
        if fmap is not None:
            fold_src = str(cand)
    if fmap is None:
        fmap = make_stratified_folds(train_records, n_folds=args.n_folds, seed=args.seed)
        fold_src = "generated_stratified"

    rows = []
    for r in train_records:
        r["fold"] = int(fmap[r["id"]])
        rows.append(
            {
                "id": r["id"],
                "fold": r["fold"],
                "wt_vox": r["wt_vox"],
                "tc_vox": r["tc_vox"],
                "et_vox": r["et_vox"],
            }
        )
    pd.DataFrame(rows).to_csv(out_folds_path, index=False)

    all_raw_labels = sorted({x for r in train_records for x in r.get("raw_labels", [])})
    manifest = {
        "data_root": str(data_root),
        "pad": args.pad,
        "fold_source": fold_src,
        "n_folds": args.n_folds,
        "raw_labels_seen": all_raw_labels,
        "train": train_records,
        "test": test_records,
    }
    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    empty_wt = sum(1 for r in train_records if r["wt_vox"] == 0)
    empty_tc = sum(1 for r in train_records if r["tc_vox"] == 0)
    empty_et = sum(1 for r in train_records if r["et_vox"] == 0)
    fold_counts = {k: sum(1 for r in train_records if r["fold"] == k) for k in sorted(set(fmap.values()))}
    neg_scans = sum(1 for r in train_records + test_records if r.get("neg_mods", 0) > 0)

    log(f"DONE in {time.time() - t0:.1f}s | Cache size: {dir_size_gb(out_dir):.2f} GB")
    log(f"Cached train={len(train_records)}, test={len(test_records)}, skipped={len(skipped)}")
    log(f"Raw labels seen: {all_raw_labels} (stored canonically as 0,1,2,3) | Scans w/ negative voxels: {neg_scans}")
    log(f"Empty counts -> WT={empty_wt}, TC={empty_tc}, ET={empty_et}")
    log(f"Folds ({fold_src}): {fold_counts}")
    if skipped:
        log("First 10 skipped:")
        for s in skipped[:10]:
            log(f"  - {s}")


if __name__ == "__main__":
    main()