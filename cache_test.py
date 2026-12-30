import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np

MODALITIES = ("t1n", "t1c", "t2w", "t2f")
MOD_ALIASES = {
    "t1n": ("t1n", "t1"),
    "t1c": ("t1c", "t1ce", "t1gd"),
    "t2w": ("t2w", "t2"),
    "t2f": ("t2f", "flair"),
}


def now_str():
    return datetime.now().strftime("%H:%M:%S")


def log(msg):
    print(f"[{now_str()}] {msg}", flush=True)


def strip_nii_ext(name):
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def is_nii(p):
    return p.is_file() and (p.name.endswith(".nii.gz") or p.name.endswith(".nii"))


def index_test_labels(labels_dir):
    found = {}
    for p in sorted(labels_dir.iterdir()):
        if not is_nii(p):
            continue
        stem = strip_nii_ext(p.name)
        if stem.endswith("_seg"):
            cid = stem[:-4]
            if cid not in found or p.name.endswith(".nii.gz"):
                found[cid] = p
    return found


def index_test_inputs(inputs_dir):
    cases = {}

    def register_file(p, forced_cid=None):
        stem = strip_nii_ext(p.name)
        if stem.endswith("_seg") or stem.endswith("_mask"):
            return
        for mod in MODALITIES:
            for alias in MOD_ALIASES[mod]:
                suffix = f"_{alias}"
                if stem.lower().endswith(suffix):
                    cid = forced_cid if forced_cid is not None else stem[: -len(suffix)]
                    bucket = cases.setdefault(cid, {})
                    if mod not in bucket or (alias == mod and not bucket[mod].name.lower().endswith(f"_{mod}.nii.gz")):
                        bucket[mod] = p
                    return
                if forced_cid is not None and stem.lower() == alias:
                    bucket = cases.setdefault(cid, {})
                    if mod not in bucket:
                        bucket[mod] = p
                    return

    for entry in sorted(inputs_dir.iterdir()):
        if entry.is_dir():
            cid = entry.name
            for sub in sorted(entry.iterdir()):
                if is_nii(sub):
                    register_file(sub, forced_cid=cid)
        elif is_nii(entry):
            register_file(entry, forced_cid=None)

    complete = {}
    incomplete = {}
    for cid, mods in sorted(cases.items()):
        if all(m in mods for m in MODALITIES):
            complete[cid] = mods
        else:
            incomplete[cid] = [m for m in MODALITIES if m not in mods]
    return complete, incomplete


def compute_fg_bbox(vol_4hwd, margin, min_size):
    fg = np.any(vol_4hwd != 0, axis=0)
    if not fg.any():
        _, h, w, d = vol_4hwd.shape
        return (0, h, 0, w, 0, d)
    coords = np.where(fg)
    bounds = []
    for axis, dim in enumerate(vol_4hwd.shape[1:]):
        lo = max(0, int(coords[axis].min()) - margin)
        hi = min(dim, int(coords[axis].max()) + 1 + margin)
        if min_size > 0 and (hi - lo) < min_size and dim >= min_size:
            extra = min_size - (hi - lo)
            left = extra // 2
            right = extra - left
            lo = max(0, lo - left)
            hi = min(dim, hi + right)
            if (hi - lo) < min_size:
                if lo == 0:
                    hi = min(dim, min_size)
                else:
                    lo = max(0, dim - min_size)
        bounds.append(lo)
        bounds.append(hi)
    return tuple(bounds)


def zscore_nonzero(vol, clip_val=None):
    out = np.zeros_like(vol, dtype=np.float32)
    mask = vol != 0
    if not mask.any():
        return out, 0.0, 1.0
    vals = vol[mask]
    mu = float(vals.mean())
    sd = float(vals.std())
    if sd < 1e-8:
        sd = 1.0
    normed = (vals - mu) / sd
    if clip_val is not None and clip_val > 0:
        normed = np.clip(normed, -clip_val, clip_val)
    out[mask] = normed
    return out, mu, sd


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


def resolve_existing_path(raw_p, base_dir, manifest_dir):
    p = Path(raw_p)
    for cand in (p, base_dir / p, manifest_dir / p, manifest_dir / p.name):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate cached image: {raw_p}")


def cache_gt_entry(gt_path, bbox, orig_shape, out_label_path, force):
    nii = nib.load(str(gt_path))
    raw = np.asanyarray(nii.dataobj)
    seg = np.rint(raw).astype(np.uint8)
    zooms = [float(z) for z in nii.header.get_zooms()[:3]]
    if tuple(seg.shape) != tuple(orig_shape):
        raise ValueError(f"GT shape {seg.shape} != image shape {orig_shape} for {gt_path.name}")

    wt_total = int((seg > 0).sum())
    tc_total = int(((seg == 1) | (seg == 3)).sum())
    et_total = int((seg == 3).sum())
    et4_total = int((seg == 4).sum())
    unique_vals = [int(v) for v in np.unique(seg)]

    outside_wt = 0
    gt_mode = "full"
    if bbox is not None:
        h0, h1, w0, w1, d0, d1 = bbox
        crop = seg[h0:h1, w0:w1, d0:d1]
        inside_wt = int((crop > 0).sum())
        outside_wt = wt_total - inside_wt
        if outside_wt == 0:
            to_save = np.ascontiguousarray(crop, dtype=np.uint8)
            gt_mode = "crop"
        else:
            to_save = np.ascontiguousarray(seg, dtype=np.uint8)
            gt_mode = "full"
    else:
        to_save = np.ascontiguousarray(seg, dtype=np.uint8)
        gt_mode = "full"

    if force or not out_label_path.is_file():
        np.save(out_label_path, to_save)

    return {
        "gt_path": str(out_label_path),
        "gt_mode": gt_mode,
        "gt_shape": [int(s) for s in to_save.shape],
        "spacing": zooms,
        "gt_outside_wt": outside_wt,
        "gt_wt_voxels": wt_total,
        "gt_tc_voxels": tc_total,
        "gt_et_voxels": et_total,
        "gt_label4_voxels": et4_total,
        "unique_labels": unique_vals,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-inputs-dir", type=str, default="test_inputs")
    parser.add_argument("--test-labels-dir", type=str, default="test_labels")
    parser.add_argument("--out-dir", type=str, default="resuuu_cache/test_fast")
    parser.add_argument("--reuse-manifest", type=str, default="")
    parser.add_argument("--img-dtype", type=str, default="float16", choices=("float16", "float32"))
    parser.add_argument("--margin", type=int, default=0)
    parser.add_argument("--min-size", type=int, default=0)
    parser.add_argument("--clip", type=float, default=0.0)
    parser.add_argument("--copy-reused-images", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    inputs_dir = Path(args.test_inputs_dir) if Path(args.test_inputs_dir).is_absolute() else base_dir / args.test_inputs_dir
    labels_dir = Path(args.test_labels_dir) if Path(args.test_labels_dir).is_absolute() else base_dir / args.test_labels_dir
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else base_dir / args.out_dir
    img_out_dir = out_dir / "images"
    lbl_out_dir = out_dir / "labels"

    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing test labels dir: {labels_dir}")

    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)
    label_map = index_test_labels(labels_dir)
    label_map_lower = {k.lower(): v for k, v in label_map.items()}
    log(f"Indexed {len(label_map)} GT masks in {labels_dir}")

    np_img_dtype = np.float16 if args.img_dtype == "float16" else np.float32
    clip_val = args.clip if args.clip > 0.0 else None
    t0 = time.time()
    records = []
    skipped_no_gt = []
    all_labels = set()
    n_outside = 0

    if args.reuse_manifest:
        mpath = Path(args.reuse_manifest) if Path(args.reuse_manifest).is_absolute() else base_dir / args.reuse_manifest
        if not mpath.is_file():
            raise FileNotFoundError(f"Missing manifest to reuse: {mpath}")
        with open(mpath, "r") as f:
            old_m = json.load(f)
        old_tests = old_m.get("test", [])
        if not old_tests:
            raise ValueError(f"No 'test' entries in {mpath}")
        log(f"Reusing {len(old_tests)} image entries from {mpath}")
        for idx, rec in enumerate(old_tests, start=1):
            cid = str(rec["id"]).strip()
            gt_path = label_map.get(cid) or label_map_lower.get(cid.lower())
            if gt_path is None:
                skipped_no_gt.append(cid)
                continue
            src_img = resolve_existing_path(rec.get("img_path") or rec.get("path"), base_dir, mpath.parent)
            arr = np.load(src_img)
            if args.copy_reused_images:
                dst_img = img_out_dir / f"{cid}.npy"
                if args.force or not dst_img.is_file():
                    np.save(dst_img, arr.astype(np_img_dtype, copy=False))
                img_path_out = str(dst_img)
            else:
                img_path_out = str(src_img)

            bbox = parse_bbox(rec)
            nii_tmp = nib.load(str(gt_path))
            orig_shape = tuple(int(s) for s in nii_tmp.shape[:3])
            out_lbl = lbl_out_dir / f"{cid}.npy"
            gt_info = cache_gt_entry(gt_path, bbox, orig_shape, out_lbl, args.force)
            all_labels.update(gt_info["unique_labels"])
            if gt_info["gt_outside_wt"] > 0:
                n_outside += 1

            entry = {
                "id": cid,
                "img_path": img_path_out,
                "img_shape": [int(s) for s in arr.shape],
                "img_dtype": str(np_img_dtype.__name__ if args.copy_reused_images else arr.dtype),
                "orig_shape": list(orig_shape),
                "bbox": list(bbox) if bbox is not None else None,
            }
            entry.update(gt_info)
            records.append(entry)
            if idx % 10 == 0 or idx == len(old_tests):
                log(f"[{idx}/{len(old_tests)}] cached GT for {cid} ({gt_info['gt_mode']})")
    else:
        if not inputs_dir.is_dir():
            raise FileNotFoundError(f"Missing test inputs dir: {inputs_dir}")
        complete, incomplete = index_test_inputs(inputs_dir)
        log(f"Found {len(complete)} complete 4-modality test cases in {inputs_dir}")
        if incomplete:
            log(f"Incomplete cases skipped ({len(incomplete)}): {list(incomplete.items())[:5]}")

        cids = sorted(complete.keys())
        for idx, cid in enumerate(cids, start=1):
            gt_path = label_map.get(cid) or label_map_lower.get(cid.lower())
            if gt_path is None:
                skipped_no_gt.append(cid)
                continue

            mods = complete[cid]
            vols = []
            orig_shape = None
            spacing = None
            for mod in MODALITIES:
                nii = nib.load(str(mods[mod]))
                arr = np.asarray(nii.dataobj, dtype=np.float32)
                if orig_shape is None:
                    orig_shape = tuple(int(s) for s in arr.shape)
                    spacing = [float(z) for z in nii.header.get_zooms()[:3]]
                elif tuple(arr.shape) != orig_shape:
                    raise ValueError(f"Shape mismatch for {cid} {mod}: {arr.shape} vs {orig_shape}")
                vols.append(arr)

            stack = np.stack(vols, axis=0)
            bbox = compute_fg_bbox(stack, args.margin, args.min_size)
            h0, h1, w0, w1, d0, d1 = bbox
            cropped = stack[:, h0:h1, w0:w1, d0:d1]

            norm_ch = []
            norm_stats = {}
            for mi, mod in enumerate(MODALITIES):
                nc, mu, sd = zscore_nonzero(cropped[mi], clip_val=clip_val)
                norm_ch.append(nc)
                norm_stats[mod] = [round(mu, 4), round(sd, 4)]

            img_out = np.ascontiguousarray(np.stack(norm_ch, axis=0), dtype=np_img_dtype)
            img_path_out = img_out_dir / f"{cid}.npy"
            if args.force or not img_path_out.is_file():
                np.save(img_path_out, img_out)

            out_lbl = lbl_out_dir / f"{cid}.npy"
            gt_info = cache_gt_entry(gt_path, bbox, orig_shape, out_lbl, args.force)
            if spacing is not None:
                gt_info["spacing"] = spacing
            all_labels.update(gt_info["unique_labels"])
            if gt_info["gt_outside_wt"] > 0:
                n_outside += 1

            entry = {
                "id": cid,
                "img_path": str(img_path_out),
                "img_shape": [int(s) for s in img_out.shape],
                "img_dtype": args.img_dtype,
                "orig_shape": list(orig_shape),
                "bbox": list(bbox),
                "norm_stats": norm_stats,
            }
            entry.update(gt_info)
            records.append(entry)

            if idx % 10 == 0 or idx == len(cids):
                log(f"[{idx}/{len(cids)}] cached {cid} | img={tuple(img_out.shape)} gt={gt_info['gt_mode']} outside_wt={gt_info['gt_outside_wt']}")

    if not records:
        raise RuntimeError("No matched test cases were cached. Check --test-inputs-dir and --test-labels-dir.")

    img_bytes = sum(Path(r["img_path"]).stat().st_size for r in records)
    gt_bytes = sum(Path(r["gt_path"]).stat().st_size for r in records)
    elapsed = time.time() - t0

    manifest = {
        "modalities": list(MODALITIES),
        "normalization": "per_case_nonzero_zscore",
        "img_dtype": args.img_dtype,
        "margin": int(args.margin),
        "min_size": int(args.min_size),
        "clip": clip_val,
        "reused_manifest": args.reuse_manifest if args.reuse_manifest else None,
        "n_cases": len(records),
        "n_gt_outside_bbox": n_outside,
        "unique_labels": sorted(all_labels),
        "test": records,
    }
    manifest_path = out_dir / "test_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    log("")
    log(f"Done in {elapsed:.1f}s | cached={len(records)} | skipped_no_gt={len(skipped_no_gt)} | gt_outside_bbox={n_outside}")
    log(f"Unique GT labels seen: {sorted(all_labels)}")
    if skipped_no_gt:
        log(f"Cases without GT mask: {skipped_no_gt[:10]}")
    log(f"Image cache size: {img_bytes / 1e9:.2f} GB | GT cache size: {gt_bytes / 1e9:.2f} GB")
    log(f"Saved manifest  : {manifest_path}")


if __name__ == "__main__":
    main()