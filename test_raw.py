import argparse
import ast
import csv
import gc
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import matplotlib
from matplotlib import gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, generate_binary_structure, label as cc_label
from scipy.spatial import cKDTree
import torch

FOLDS = (0, 1, 2, 3, 4)
RUBRIC_VER = "p2p_r2_official_85_v2"
HD95_MAX = 373.13
HD95_CLIP = 100.0
W_WT, W_TC, W_ET = 20.0, 20.0, 25.0
W_SENS, W_FP = 10.0, 10.0
FP_CAP_CM3 = 10.0
VOX_PER_CM3 = 1000.0
STRUCT_6 = generate_binary_structure(3, 1)
STRUCT_26 = np.ones((3, 3, 3), dtype=np.uint8)
MOD_NAMES = ("T1n", "T1c", "T2w", "T2f")
ERR_NAMES = ("ET", "TC", "WT")
SORT_MODES = ("ID", "Worst85", "Worst65", "WorstFP", "WorstSens", "WorstET", "WorstTC", "WorstWT")
VOL_EXTS = (".nii.gz", ".nii", ".npy", ".npz")
REQUIRED_METRIC_COLS = {
    "case_id",
    "pts_65",
    "pts_20",
    "pts_85",
    "wt_rubric",
    "tc_rubric",
    "et_rubric",
    "gt_lesions",
    "det_lesions",
    "wt_empty_gt",
    "lesion_sens",
    "sens_pts_10",
    "pred_wt_comps",
    "fp_wt_comps",
    "fp_vox",
    "fp_vol_cm3",
    "fp_pts_10",
}

MASK_COLORS = {
    1: np.array([239, 68, 68], dtype=np.float32) / 255.0,
    2: np.array([34, 197, 94], dtype=np.float32) / 255.0,
    3: np.array([250, 204, 21], dtype=np.float32) / 255.0,
}
COL_TP = np.array([34, 197, 94], dtype=np.float32) / 255.0
COL_FP = np.array([244, 63, 94], dtype=np.float32) / 255.0
COL_FN = np.array([56, 189, 248], dtype=np.float32) / 255.0


def is_gui_backend():
    bl = matplotlib.get_backend().lower()
    non_gui = ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template")
    return (bl not in non_gui) and ("inline" not in bl) and ("nbagg" not in bl)


def open_file(path):
    target = str(Path(path).resolve())
    try:
        if sys.platform.startswith("win"):
            os.startfile(target)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", target])
        elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            subprocess.Popen(["xdg-open", target])
    except Exception as err:
        print(f"Could not auto-open {target} ({err}).")


def strip_vol_ext(name):
    low = str(name).lower()
    for ext in VOL_EXTS:
        if low.endswith(ext):
            return str(name)[: -len(ext)]
    return Path(name).stem


def clean_cid(s):
    x = str(s).strip().lower()
    for suf in (
        "_labels", "-labels", "_label", "-label",
        "_masks", "-masks", "_mask", "-mask",
        "_segs", "-segs", "_seg", "-seg",
        "_gt", "-gt", "_final", "-final",
        "_images", "-images", "_image", "-image",
        "_img", "-img",
    ):
        if x.endswith(suf):
            x = x[: -len(suf)]
            break
    return x


def squash_id(s):
    return re.sub(r"[^a-z0-9]", "", clean_cid(s))


def load_class_from_file(path, class_name="ResUNet3D"):
    src = path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(src, filename=str(path))
    has_cls = any(isinstance(n, ast.ClassDef) and n.name == class_name for n in tree.body)
    if not has_cls:
        return None
    kept = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)):
            kept.append(node)
        elif isinstance(node, ast.Assign):
            if all(isinstance(t, ast.Name) and t.id.isupper() for t in node.targets):
                if isinstance(node.value, (ast.Constant, ast.Tuple, ast.List, ast.Dict, ast.UnaryOp)):
                    kept.append(node)
    mod_ast = ast.Module(body=kept, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns = {"__name__": f"_resuuu_ext_{path.stem}", "__file__": str(path)}
    try:
        exec(compile(mod_ast, str(path), "exec"), ns)
    except Exception:
        return None
    return ns.get(class_name)


def collect_model_candidates(base, stage, override_file=""):
    cands = []
    if override_file:
        p = Path(override_file)
        if not p.is_absolute():
            p = base / p
        if p.is_file():
            cls = load_class_from_file(p)
            if cls is not None:
                cands.append((p.name, cls))
        return cands

    names = [
        f"train_{stage}.py",
        f"complete_{stage}.py",
        f"eval_{stage}_test_ensemble.py",
        "model.py",
        "resunet3d.py",
        "complete_u3.py",
        "complete_u2.py",
        "complete_u1.py",
        "train_u3.py",
        "train_u2.py",
        "train_u1.py",
        "eval_u1_test_ensemble.py",
        "ablate_u3_fold0_96.py",
    ]
    seen = set()
    ordered = []
    for nm in names:
        p = base / nm
        if p.is_file() and p.resolve() not in seen:
            seen.add(p.resolve())
            ordered.append(p)
    for p in sorted(base.glob("*.py")):
        if p.name == Path(__file__).name or p.resolve() in seen:
            continue
        seen.add(p.resolve())
        ordered.append(p)

    for p in ordered:
        cls = load_class_from_file(p)
        if cls is not None:
            cands.append((p.name, cls))
    return cands


def extract_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for k in ("model", "model_state_dict", "state_dict", "net", "weights"):
            v = ckpt.get(k)
            if isinstance(v, dict) and any(torch.is_tensor(t) for t in v.values()):
                sd = v
                break
        else:
            sd = ckpt if any(torch.is_tensor(t) for t in ckpt.values()) else {}
    else:
        return {}
    clean = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        nk = k
        for pref in ("module.", "_orig_mod."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        clean[nk] = v
    return clean


def extract_cfg(ckpt):
    if not isinstance(ckpt, dict):
        return {}
    cfg = {}
    for k in ("config", "cfg", "args", "hyperparams"):
        v = ckpt.get(k)
        if isinstance(v, dict):
            cfg.update(v)
        elif hasattr(v, "__dict__"):
            cfg.update(vars(v))
    for k in (
        "patch", "patch_size", "target_mode", "u2_mode",
        "u1_input_source", "u2_input_source", "in_ch", "out_ch",
        "chs", "deep_sup", "tc_labels", "et_label",
    ):
        if k in ckpt and k not in cfg:
            cfg[k] = ckpt[k]
    return cfg


def infer_arch(sd, cfg):
    convs = [(k, v) for k, v in sd.items() if k.endswith(".weight") and v.ndim == 5]
    in_ch = int(cfg.get("in_ch", cfg.get("in_channels", 0)) or 0)
    if in_ch == 0 and convs:
        in_ch = int(convs[0][1].shape[1])

    out_ch = int(cfg.get("out_ch", cfg.get("out_channels", cfg.get("num_classes", 0))) or 0)
    if out_ch == 0:
        for hk in ("out_conv.weight", "head.weight", "final.weight", "final_conv.weight", "seg_head.weight"):
            if hk in sd and sd[hk].ndim == 5:
                out_ch = int(sd[hk].shape[0])
                break
    if out_ch == 0:
        non_ds = [
            (k, v) for k, v in convs
            if v.shape[2:] == (1, 1, 1)
            and "ds" not in k.lower()
            and "skip" not in k.lower()
            and "proj" not in k.lower()
        ]
        if non_ds:
            out_ch = int(non_ds[-1][1].shape[0])
    if out_ch == 0:
        out_ch = 1

    chs = cfg.get("chs", cfg.get("channels", None))
    if isinstance(chs, list):
        chs = tuple(int(x) for x in chs)
    elif chs is None:
        chs = (24, 48, 96, 192, 256)

    enc_blocks = cfg.get("enc_blocks", (1, 1, 2, 2, 2))
    dec_blocks = cfg.get("dec_blocks", (1, 1, 1, 1))
    if isinstance(enc_blocks, list):
        enc_blocks = tuple(int(x) for x in enc_blocks)
    if isinstance(dec_blocks, list):
        dec_blocks = tuple(int(x) for x in dec_blocks)

    has_ds_key = any(("ds_head" in k.lower() or k.lower().startswith("ds.")) for k in sd.keys())
    deep_sup = True if has_ds_key else bool(cfg.get("deep_sup", False))

    patch = cfg.get("patch", cfg.get("patch_size", 128))
    patch = int(patch[0]) if isinstance(patch, (list, tuple)) else int(patch)
    gn_groups = int(cfg.get("gn_groups", cfg.get("norm_groups", cfg.get("groups", 8))))

    return {
        "in_ch": in_ch,
        "out_ch": out_ch,
        "chs": chs,
        "enc_blocks": enc_blocks,
        "dec_blocks": dec_blocks,
        "deep_sup": deep_sup,
        "gn_groups": gn_groups,
        "patch": patch,
    }


def build_model_from_ckpt(ckpt_path, candidates, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = extract_state_dict(ckpt)
    cfg = extract_cfg(ckpt)
    arch = infer_arch(sd, cfg)
    if not sd:
        raise RuntimeError(f"No tensor state_dict found in {ckpt_path}")

    param_map = {
        "in_ch": arch["in_ch"],
        "in_channels": arch["in_ch"],
        "out_ch": arch["out_ch"],
        "out_channels": arch["out_ch"],
        "num_classes": arch["out_ch"],
        "chs": arch["chs"],
        "channels": arch["chs"],
        "enc_blocks": arch["enc_blocks"],
        "dec_blocks": arch["dec_blocks"],
        "deep_sup": arch["deep_sup"],
        "gn_groups": arch["gn_groups"],
        "norm_groups": arch["gn_groups"],
        "groups": arch["gn_groups"],
        "dropout": 0.0,
    }

    last_err = None
    for src_name, cls in candidates:
        sig = inspect.signature(cls.__init__)
        kw = {}
        for p_name in sig.parameters:
            if p_name != "self" and p_name in param_map:
                kw[p_name] = param_map[p_name]
        try:
            model = cls(**kw)
            model.load_state_dict(sd, strict=True)
            model.to(device).eval()
            return model, arch, cfg, src_name
        except Exception as err:
            last_err = err
            try:
                kw_alt = {k: v for k, v in kw.items() if k != "deep_sup"}
                if "deep_sup" in kw:
                    kw_alt["deep_sup"] = not kw["deep_sup"]
                model = cls(**kw_alt)
                model.load_state_dict(sd, strict=True)
                model.to(device).eval()
                arch["deep_sup"] = kw_alt.get("deep_sup", arch["deep_sup"])
                return model, arch, cfg, src_name
            except Exception as err2:
                last_err = err2

    raise RuntimeError(f"Could not instantiate ResUNet3D for {ckpt_path.name}: {last_err}")


def find_stage_ckpts(base, ckpt_root, stage, explicit_dir=""):
    if explicit_dir:
        d = Path(explicit_dir)
        if not d.is_absolute():
            d = base / d
        search_dirs = [d]
    else:
        search_dirs = [
            ckpt_root / stage,
            ckpt_root / stage.upper(),
            ckpt_root,
            base / f"resuuu_{stage}_ckpts",
        ]

    picked = {}
    for f in FOLDS:
        hits = []
        for sdir in search_dirs:
            if not sdir.is_dir():
                continue
            exact = sdir / f"best_{stage}_fold{f}.pt"
            if exact.is_file():
                hits.append((0, -exact.stat().st_mtime, exact))
                continue
            for p in sdir.glob("*.pt"):
                nm = p.name.lower()
                if "last" in nm or "optim" in nm or "tmp" in nm:
                    continue
                if re.search(rf"fold[_\- ]*{f}(?:[^0-9]|$)", nm):
                    if stage in nm or sdir.name.lower() == stage:
                        pr = 1 if "best" in nm else 2
                        hits.append((pr, -p.stat().st_mtime, p))
            if not hits:
                for p in sdir.glob("*.pt"):
                    nm = p.name.lower()
                    if re.search(rf"fold[_\- ]*{f}(?:[^0-9]|$)", nm) and (stage in nm or sdir.name.lower() == stage):
                        hits.append((3, -p.stat().st_mtime, p))
        if hits:
            hits.sort()
            picked[f] = hits[0][2]

    missing = [f for f in FOLDS if f not in picked]
    if missing:
        raise FileNotFoundError(f"Missing {stage} checkpoints for folds {missing}. Searched: {[str(x) for x in search_dirs]}")
    return [picked[f] for f in FOLDS]


def resolve_path(val, roots):
    if not val:
        return None
    p = Path(str(val))
    if p.is_file():
        return p
    for r in roots:
        c1 = r / p
        if c1.is_file():
            return c1
        c2 = r / p.name
        if c2.is_file():
            return c2
    return None


def candidate_gt_dirs(base, td, gt_dir_arg=""):
    dirs = []
    if gt_dir_arg:
        gd = Path(gt_dir_arg)
        if not gd.is_absolute():
            gd = base / gd
        dirs.append(gd)
    raw = [
        base / "test_labels",
        td / "test_labels",
        td.parent / "test_labels",
        base / "labels",
        td / "labels",
        td.parent / "labels",
        td / "segs",
        td / "masks",
        td.parent / "segs",
        td.parent / "masks",
    ]
    seen = set()
    for d in dirs + raw:
        if d.is_dir():
            rd = d.resolve()
            if rd not in seen:
                seen.add(rd)
                if d not in dirs:
                    dirs.append(d)
    return dirs


def build_gt_index(seg_dirs):
    exact = {}
    cleaned = {}
    squashed = {}
    all_files = []

    for d_idx, sdir in enumerate(seg_dirs):
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            low = p.name.lower()
            if not any(low.endswith(e) for e in VOL_EXTS):
                continue
            ext_rank = 0 if (low.endswith(".nii.gz") or low.endswith(".nii")) else 1
            stem = strip_vol_ext(p.name)
            st_low = stem.lower()
            cl = clean_cid(stem)
            sq = squash_id(stem)
            try:
                rel_low = str(p.relative_to(sdir)).lower().replace("\\", "/")
            except Exception:
                rel_low = low
            info = (d_idx, ext_rank, len(p.name), p, rel_low, st_low)
            all_files.append(info)
            exact.setdefault(st_low, []).append(info)
            cleaned.setdefault(cl, []).append(info)
            squashed.setdefault(sq, []).append(info)

    for mp in (exact, cleaned, squashed):
        for k in mp:
            mp[k].sort(key=lambda x: (x[0], x[1], x[2], str(x[3])))

    return {"exact": exact, "cleaned": cleaned, "squashed": squashed, "all": all_files}


def match_gt_file(idx, cid):
    c_raw = strip_vol_ext(cid).lower()
    c_cl = clean_cid(c_raw)
    c_sq = squash_id(c_raw)

    for table, key in (
        (idx["exact"], c_raw),
        (idx["exact"], c_cl),
        (idx["cleaned"], c_cl),
        (idx["squashed"], c_sq),
    ):
        hits = table.get(key)
        if hits:
            return hits[0][3]

    pat = re.compile(rf"(?:^|[^a-z0-9]){re.escape(c_cl)}(?:$|[^a-z0-9])")
    fb = []
    for info in idx["all"]:
        if pat.search(info[5]) or pat.search(info[4]):
            fb.append(info)
    if fb:
        fb.sort(key=lambda x: (x[0], x[1], x[2], str(x[3])))
        return fb[0][3]
    return None


def grab_bbox_shape(rec):
    bbox = None
    for k in ("bbox", "crop_bbox", "crop_box", "box", "slices", "crop_slices", "roi_bbox"):
        if rec.get(k) not in (None, "", "None"):
            bbox = rec.get(k)
            break
    orig = None
    for k in ("orig_shape", "raw_shape", "full_shape", "shape_orig", "orig_size"):
        if rec.get(k) not in (None, "", "None"):
            orig = rec.get(k)
            break
    return bbox, orig


def record_meta_entry(meta_idx, cid, bbox, orig):
    if not cid or (bbox is None and orig is None):
        return
    for key in (strip_vol_ext(cid).lower(), clean_cid(cid), squash_id(cid)):
        cur = meta_idx.get(key, {"bbox": None, "orig_shape": None})
        if cur["bbox"] is None and bbox is not None:
            cur["bbox"] = bbox
        if cur["orig_shape"] is None and orig is not None:
            cur["orig_shape"] = orig
        meta_idx[key] = cur


def read_manifest_items(mp):
    if mp.suffix.lower() == ".json":
        with open(mp, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict):
            for k in ("cases", "items", "records", "samples", "data", "entries", "test"):
                if isinstance(raw.get(k), list):
                    return raw[k]
            out = []
            for k, v in raw.items():
                if isinstance(v, dict):
                    rec = dict(v)
                    rec.setdefault("case_id", k)
                    out.append(rec)
            return out
        return []

    out = []
    with open(mp, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for rec in rdr:
            out.append(dict(rec))
    return out


def collect_meta_index(meta_dirs):
    meta_idx = {}
    seen = set()
    for d in meta_dirs:
        if not d.is_dir():
            continue
        rd = d.resolve()
        if rd in seen:
            continue
        seen.add(rd)
        for nm in ("manifest.json", "test_manifest.json", "manifest.csv", "test_manifest.csv", "meta.json", "bboxes.json", "index.json"):
            mp = d / nm
            if not mp.is_file():
                continue
            try:
                items = read_manifest_items(mp)
            except Exception:
                continue
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                cid = None
                for k in ("case_id", "id", "pid", "patient_id", "name", "case"):
                    if rec.get(k) is not None:
                        cid = str(rec[k])
                        break
                if cid is None:
                    for k in ("img", "image", "img_path", "image_path", "path", "npz"):
                        if rec.get(k):
                            cid = strip_vol_ext(Path(str(rec[k])).name)
                            break
                bbox, orig = grab_bbox_shape(rec)
                record_meta_entry(meta_idx, cid, bbox, orig)

        mdir = d / "meta"
        if mdir.is_dir():
            for jp in sorted(mdir.glob("*.json")):
                try:
                    with open(jp, "r", encoding="utf-8") as f:
                        rec = json.load(f)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    cid = rec.get("case_id") or rec.get("id") or clean_cid(jp.stem)
                    bbox, orig = grab_bbox_shape(rec)
                    record_meta_entry(meta_idx, cid, bbox, orig)
    return meta_idx


def attach_meta(rec, meta_idx):
    if rec.get("bbox") is None or rec.get("orig_shape") is None:
        cid = rec["case_id"]
        for key in (strip_vol_ext(cid).lower(), clean_cid(cid), squash_id(cid)):
            info = meta_idx.get(key)
            if info:
                if rec.get("bbox") is None and info["bbox"] is not None:
                    rec["bbox"] = info["bbox"]
                if rec.get("orig_shape") is None and info["orig_shape"] is not None:
                    rec["orig_shape"] = info["orig_shape"]
                break

    if (rec.get("bbox") is None or rec.get("orig_shape") is None) and rec["img_path"].suffix.lower() == ".npz":
        try:
            with np.load(rec["img_path"]) as z:
                if rec.get("bbox") is None:
                    for k in ("bbox", "crop_bbox", "crop_box", "box"):
                        if k in z:
                            rec["bbox"] = z[k].tolist()
                            break
                if rec.get("orig_shape") is None:
                    for k in ("orig_shape", "raw_shape", "full_shape"):
                        if k in z:
                            rec["orig_shape"] = z[k].tolist()
                            break
        except Exception:
            pass
    return rec


def find_test_cases(base, test_dir_arg="", gt_dir_arg=""):
    if test_dir_arg:
        td = Path(test_dir_arg)
        if not td.is_absolute():
            td = base / td
        cands = [td]
    else:
        cands = [
            base / "resuuu_cache" / "test_fast",
            base / "resuuu_cache" / "test",
            base / "resuuu_cache" / "fast",
            base / "test_fast",
            base / "resuuu_cache",
        ]

    for td in cands:
        if not td.is_dir():
            continue
        seg_dirs = candidate_gt_dirs(base, td, gt_dir_arg)
        gt_idx = build_gt_index(seg_dirs)
        meta_dirs = [td, base / "resuuu_cache" / "test_fast", base / "resuuu_cache" / "test", td.parent]
        meta_idx = collect_meta_index(meta_dirs)
        roots = [td, td.parent, base] + seg_dirs

        for mname in ("manifest.json", "test_manifest.json", "manifest.csv", "test_manifest.csv"):
            mp = td / mname
            if not mp.is_file():
                continue
            try:
                items = read_manifest_items(mp)
            except Exception:
                continue
            cases = []
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                cid = None
                for k in ("case_id", "id", "pid", "patient_id", "name", "case"):
                    if rec.get(k) not in (None, ""):
                        cid = str(rec[k])
                        break
                ip = None
                for k in ("img", "image", "img_path", "image_path", "x", "mri", "vol", "npz", "path"):
                    if rec.get(k):
                        ip = resolve_path(rec[k], roots)
                        if ip is not None:
                            break
                if ip is None:
                    continue
                if cid is None:
                    cid = strip_vol_ext(ip.name)
                sp = None
                for k in ("seg", "mask", "seg_path", "mask_path", "label", "label_path", "gt", "gt_path", "y"):
                    if rec.get(k):
                        sp = resolve_path(rec[k], roots)
                        if sp is not None:
                            break
                if sp is None:
                    sp = match_gt_file(gt_idx, cid)
                bbox, orig = grab_bbox_shape(rec)
                row = {"case_id": cid, "img_path": ip, "seg_path": sp, "bbox": bbox, "orig_shape": orig}
                cases.append(attach_meta(row, meta_idx))
            if cases:
                cases.sort(key=lambda x: x["case_id"])
                return cases, td, seg_dirs

        img_dir = td / "images"
        if img_dir.is_dir():
            cases = []
            for ip in sorted(img_dir.iterdir()):
                if not ip.is_file() or ip.name.startswith("."):
                    continue
                low = ip.name.lower()
                if not any(low.endswith(e) for e in VOL_EXTS):
                    continue
                cid = strip_vol_ext(ip.name)
                sp = match_gt_file(gt_idx, cid)
                row = {"case_id": cid, "img_path": ip, "seg_path": sp, "bbox": None, "orig_shape": None}
                cases.append(attach_meta(row, meta_idx))
            if cases:
                cases.sort(key=lambda x: x["case_id"])
                return cases, td, seg_dirs

        direct = []
        for ip in sorted(td.iterdir()):
            if not ip.is_file() or ip.name.startswith("."):
                continue
            low = ip.name.lower()
            if not (low.endswith(".npy") or low.endswith(".npz")):
                continue
            if any(b in low for b in ("seg", "mask", "label", "prob", "pred")):
                continue
            cid = strip_vol_ext(ip.name)
            sp = match_gt_file(gt_idx, cid)
            row = {"case_id": cid, "img_path": ip, "seg_path": sp, "bbox": None, "orig_shape": None}
            direct.append(attach_meta(row, meta_idx))
        if direct:
            direct.sort(key=lambda x: x["case_id"])
            return direct, td, seg_dirs

    raise FileNotFoundError(f"Could not find cached test manifest or images in: {[str(x) for x in cands]}")


def load_vol(path, is_seg=False):
    if path is None:
        return None
    low = path.name.lower()
    if low.endswith(".nii.gz") or low.endswith(".nii"):
        try:
            import nibabel as nib
        except ImportError as err:
            raise ImportError("nibabel is required to read .nii/.nii.gz GT masks. Run: pip install nibabel") from err
        arr = np.asarray(nib.load(str(path)).get_fdata(dtype=np.float32))
    elif low.endswith(".npz"):
        with np.load(path) as z:
            keys = ("seg", "mask", "y", "label") if is_seg else ("img", "image", "x", "data")
            for k in keys:
                if k in z:
                    arr = np.asarray(z[k])
                    break
            else:
                arr = np.asarray(z[z.files[0]])
    else:
        arr = np.load(path)

    if is_seg:
        if arr.ndim == 4 and arr.shape[0] == 1:
            arr = arr[0]
        arr = np.rint(arr).astype(np.uint8)
        if np.any(arr == 4):
            arr = arr.copy()
            arr[arr == 4] = 3
        return arr

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[-1] == 4 and arr.shape[0] != 4:
        arr = np.moveaxis(arr, -1, 0)
    return arr


def check_nifti_isotropic(cases):
    for rec in cases:
        sp = rec.get("seg_path")
        if sp is None:
            continue
        low = sp.name.lower()
        if not (low.endswith(".nii.gz") or low.endswith(".nii")):
            continue
        try:
            import nibabel as nib
            zooms = tuple(float(v) for v in nib.load(str(sp)).header.get_zooms()[:3])
            if any(abs(v - 1.0) > 0.05 for v in zooms):
                print(f"Warning: {sp.name} header zooms are {zooms} mm (rubric assumes 1 mm isotropic).")
        except Exception:
            pass
        break


def parse_bbox(raw, pred_shape, target_shape):
    if raw is None or pred_shape is None or target_shape is None:
        return None
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        try:
            raw = json.loads(s)
        except Exception:
            try:
                raw = ast.literal_eval(s)
            except Exception:
                return None

    cands = []
    if isinstance(raw, dict):
        if all(k in raw for k in ("x0", "x1", "y0", "y1", "z0", "z1")):
            cands.append((raw["x0"], raw["x1"], raw["y0"], raw["y1"], raw["z0"], raw["z1"]))
        if all(k in raw for k in ("d0", "d1", "h0", "h1", "w0", "w1")):
            cands.append((raw["d0"], raw["d1"], raw["h0"], raw["h1"], raw["w0"], raw["w1"]))
        if all(k in raw for k in ("start", "end")) and len(raw["start"]) == 3 and len(raw["end"]) == 3:
            s, e = raw["start"], raw["end"]
            cands.append((s[0], e[0], s[1], e[1], s[2], e[2]))
        if all(k in raw for k in ("min", "max")) and len(raw["min"]) == 3 and len(raw["max"]) == 3:
            s, e = raw["min"], raw["max"]
            cands.append((s[0], e[0], s[1], e[1], s[2], e[2]))
    elif isinstance(raw, (list, tuple, np.ndarray)):
        arr = list(raw)
        if len(arr) == 3 and all(isinstance(x, (list, tuple, np.ndarray)) and len(x) == 2 for x in arr):
            cands.append((arr[0][0], arr[0][1], arr[1][0], arr[1][1], arr[2][0], arr[2][1]))
        elif len(arr) == 6:
            cands.append((arr[0], arr[1], arr[2], arr[3], arr[4], arr[5]))
            cands.append((arr[0], arr[3], arr[1], arr[4], arr[2], arr[5]))

    for pad_inc in (0, 1):
        for b in cands:
            try:
                x0, x1, y0, y1, z0, z1 = [int(v) for v in b]
            except Exception:
                continue
            x1 += pad_inc
            y1 += pad_inc
            z1 += pad_inc
            if x0 < 0 or y0 < 0 or z0 < 0:
                continue
            if x1 > target_shape[0] or y1 > target_shape[1] or z1 > target_shape[2]:
                continue
            if (x1 - x0, y1 - y0, z1 - z0) == tuple(pred_shape):
                return (x0, x1, y0, y1, z0, z1)
    return None


def align_for_eval(pred_seg, gt_seg, rec):
    if pred_seg.shape == gt_seg.shape:
        return pred_seg, gt_seg, True
    box = parse_bbox(rec.get("bbox"), pred_seg.shape, gt_seg.shape)
    if box is not None:
        x0, x1, y0, y1, z0, z1 = box
        full = np.zeros(gt_seg.shape, dtype=np.uint8)
        full[x0:x1, y0:y1, z0:z1] = pred_seg
        return full, gt_seg, True
    return pred_seg, gt_seg, False


def crop_gt_to_pred(gt_seg, pred_shape, rec):
    if gt_seg is None:
        return None, False
    if gt_seg.shape == pred_shape:
        return gt_seg, True
    box = parse_bbox(rec.get("bbox"), pred_shape, gt_seg.shape)
    if box is not None:
        x0, x1, y0, y1, z0, z1 = box
        return gt_seg[x0:x1, y0:y1, z0:z1], True
    return None, False


def gaussian_window(patch, device):
    ax = np.linspace(-1.0, 1.0, patch, dtype=np.float32)
    xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
    d2 = xx * xx + yy * yy + zz * zz
    sigma = 0.25
    w = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
    w = np.maximum(w, 1e-3)
    return torch.from_numpy(w).to(device=device, dtype=torch.float32)


def starts_1d(length, patch, overlap):
    if length <= patch:
        return [0]
    step = max(1, int(round(patch * (1.0 - overlap))))
    pts = list(range(0, length - patch + 1, step))
    if pts[-1] != length - patch:
        pts.append(length - patch)
    return pts


def forward_main(model, x):
    out = model(x)
    if isinstance(out, dict):
        for k in ("out", "logits", "pred", "main"):
            if k in out:
                return out[k]
        return next(iter(out.values()))
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def predict_fold_sw(model, x_np, patch, out_ch, overlap, use_tta, device, gw_cache, amp_dtype):
    _, d, h, w = x_np.shape
    pd_ = max(0, patch - d)
    ph_ = max(0, patch - h)
    pw_ = max(0, patch - w)
    if pd_ or ph_ or pw_:
        x_pad = np.pad(x_np, ((0, 0), (0, pd_), (0, ph_), (0, pw_)), mode="constant", constant_values=0.0)
    else:
        x_pad = x_np

    _, dp, hp, wp = x_pad.shape
    if patch not in gw_cache:
        gw_cache[patch] = gaussian_window(patch, device)
    gw = gw_cache[patch]

    xs = starts_1d(dp, patch, overlap)
    ys = starts_1d(hp, patch, overlap)
    zs = starts_1d(wp, patch, overlap)

    acc = torch.zeros((out_ch, dp, hp, wp), device=device, dtype=torch.float32)
    wsum = torch.zeros((dp, hp, wp), device=device, dtype=torch.float32)
    flips = ((), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)) if use_tta else ((),)
    x_t = torch.from_numpy(np.ascontiguousarray(x_pad)).unsqueeze(0).to(device=device, dtype=torch.float32)

    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for i in xs:
            for j in ys:
                for k in zs:
                    patch_t = x_t[:, :, i:i + patch, j:j + patch, k:k + patch]
                    p_logit = torch.zeros((out_ch, patch, patch, patch), device=device, dtype=torch.float32)
                    for ax in flips:
                        inp = torch.flip(patch_t, dims=ax) if ax else patch_t
                        if use_amp:
                            with torch.amp.autocast("cuda", dtype=amp_dtype):
                                lg = forward_main(model, inp)
                        else:
                            lg = forward_main(model, inp)
                        lg = lg[0].float()
                        if ax:
                            lg = torch.flip(lg, dims=tuple(a - 2 for a in ax))
                        p_logit += lg
                    p_logit /= float(len(flips))
                    acc[:, i:i + patch, j:j + patch, k:k + patch] += p_logit * gw
                    wsum[i:i + patch, j:j + patch, k:k + patch] += gw

    logits = (acc / wsum.clamp_min(1e-6))[:, :d, :h, :w]
    return logits.detach().cpu().numpy().astype(np.float32)


def aggregate_folds(fold_logits, agg):
    arr = np.stack(fold_logits, axis=0)
    out_ch = arr.shape[1]
    if out_ch == 1:
        arr = arr[:, 0]
        if agg == "prob_mean":
            probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))
            return probs.mean(axis=0).astype(np.float32)
        mean_lg = arr.mean(axis=0)
        return (1.0 / (1.0 + np.exp(-np.clip(mean_lg, -30.0, 30.0)))).astype(np.float32)

    if agg == "prob_mean":
        m = arr.max(axis=1, keepdims=True)
        e = np.exp(np.clip(arr - m, -30.0, 30.0))
        probs = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-8)
        return probs.mean(axis=0).astype(np.float32)
    mean_lg = arr.mean(axis=0)
    m = mean_lg.max(axis=0, keepdims=True)
    e = np.exp(np.clip(mean_lg - m, -30.0, 30.0))
    return (e / np.maximum(e.sum(axis=0, keepdims=True), 1e-8)).astype(np.float32)


def resolve_u2_mode(cfg, out_ch, override):
    if override != "auto":
        return override
    tm = str(cfg.get("target_mode", cfg.get("mode", cfg.get("u2_mode", "")))).lower()
    if out_ch == 3:
        if "cond" in tm and "ed_tc" not in tm and "tc_ed" not in tm:
            return "cond"
        return "joint"
    if "joint" in tm and "cond" not in tm:
        return "joint"
    return "cond"


def resolve_u3_input_source(cfg, override):
    if override != "auto":
        return override
    src = str(cfg.get("u2_input_source", cfg.get("tc_input_source", ""))).lower()
    return "cond" if "cond" in src else "joint"


def resolve_u3_mode(cfg, override):
    if override != "auto":
        return override
    tm = str(cfg.get("target_mode", cfg.get("mode", cfg.get("u3_mode", "")))).lower()
    return "joint" if ("joint" in tm and "cond" not in tm) else "cond"


def infer_tc_channel(cfg):
    tm = str(cfg.get("target_mode", cfg.get("mode", ""))).lower()
    return 1 if "tc_ed" in tm else 2


def compute_hd95(pred, gt):
    un = pred | gt
    coords = np.argwhere(un)
    x0, y0, z0 = np.maximum(coords.min(axis=0) - 1, 0)
    x1, y1, z1 = np.minimum(coords.max(axis=0) + 2, pred.shape)
    p = pred[x0:x1, y0:y1, z0:z1]
    g = gt[x0:x1, y0:y1, z0:z1]
    ps = p & ~binary_erosion(p, structure=STRUCT_6, border_value=0)
    gs = g & ~binary_erosion(g, structure=STRUCT_6, border_value=0)
    pc = np.argwhere(ps).astype(np.float32)
    gc_ = np.argwhere(gs).astype(np.float32)
    if len(pc) == 0 or len(gc_) == 0:
        return HD95_MAX
    d_pg = cKDTree(gc_).query(pc, workers=-1)[0]
    d_gp = cKDTree(pc).query(gc_, workers=-1)[0]
    return float(max(np.percentile(d_pg, 95), np.percentile(d_gp, 95)))


def region_metrics(pred, gt):
    ps = int(pred.sum())
    gs = int(gt.sum())
    if gs == 0 and ps == 0:
        dice, hd95, s_hd, tag = 1.0, 0.0, 1.0, "both_empty"
    elif gs == 0 and ps > 0:
        dice, hd95, s_hd, tag = 0.0, HD95_MAX, 0.0, "fp_empty"
    elif gs > 0 and ps == 0:
        dice, hd95, s_hd, tag = 0.0, HD95_MAX, 0.0, "fn_miss"
    else:
        inter = int((pred & gt).sum())
        dice = (2.0 * inter) / (ps + gs)
        hd95 = compute_hd95(pred, gt)
        s_hd = max(0.0, 1.0 - min(hd95, HD95_CLIP) / HD95_CLIP)
        tag = "both_pos"
    s = 0.7 * dice + 0.3 * s_hd
    rubric = 100.0 * s
    combo = 100.0 * (0.5 * dice + 0.5 * max(0.0, 1.0 - min(hd95, HD95_MAX) / HD95_MAX))
    return {"dice": float(dice), "hd95": float(hd95), "s_hd": float(s_hd), "rubric": float(rubric), "combo": float(combo), "tag": tag, "gt_vox": gs, "pred_vox": ps}


def lesion_metrics(pred_wt, gt_wt):
    gt_cc, n_gt = cc_label(gt_wt, structure=STRUCT_26)
    pr_cc, n_pr = cc_label(pred_wt, structure=STRUCT_26)

    if n_gt == 0:
        n_det = 0
        wt_empty_gt = 1
        lesion_sens = 1.0 if n_pr == 0 else 0.0
        n_fp_comps = int(n_pr)
        fp_vox = int(pred_wt.sum())
    else:
        wt_empty_gt = 0
        hit_gt = np.unique(gt_cc[pred_wt])
        n_det = int(np.count_nonzero(hit_gt))
        lesion_sens = n_det / float(n_gt)
        if n_pr == 0:
            n_fp_comps = 0
            fp_vox = 0
        else:
            comp_sizes = np.bincount(pr_cc.ravel(), minlength=n_pr + 1)
            hit_pr = np.unique(pr_cc[gt_wt])
            hit_mask = np.zeros(n_pr + 1, dtype=bool)
            hit_mask[0] = True
            if hit_pr.size > 0:
                hit_mask[hit_pr] = True
            fp_mask = ~hit_mask
            n_fp_comps = int(fp_mask.sum())
            fp_vox = int(comp_sizes[fp_mask].sum())

    fp_vol_cm3 = fp_vox / VOX_PER_CM3
    sens_pts = W_SENS * lesion_sens
    fp_pts = W_FP * max(0.0, 1.0 - fp_vol_cm3 / FP_CAP_CM3)

    return {
        "gt_lesions": int(n_gt),
        "det_lesions": int(n_det),
        "wt_empty_gt": wt_empty_gt,
        "lesion_sens": float(lesion_sens),
        "sens_pts_10": float(sens_pts),
        "pred_wt_comps": int(n_pr),
        "fp_wt_comps": int(n_fp_comps),
        "fp_vox": int(fp_vox),
        "fp_vol_cm3": float(fp_vol_cm3),
        "fp_pts_10": float(fp_pts),
    }


def cond_dice_score(pred, gt, parent_gt):
    p_in = pred & parent_gt
    g_in = gt & parent_gt
    ps = int(p_in.sum())
    gs = int(g_in.sum())
    if gs == 0 and ps == 0:
        return 1.0
    if gs == 0 or ps == 0:
        return 0.0
    return float((2.0 * int((p_in & g_in).sum())) / (ps + gs))


def evaluate_case(cid, pred_seg, gt_seg, raw_tc_out_wt, raw_et_out_tc):
    pr_wt = np.isin(pred_seg, (1, 2, 3))
    pr_tc = (pred_seg == 1) | (pred_seg == 3)
    pr_et = pred_seg == 3
    pr_ncr = pred_seg == 1

    gt_wt = np.isin(gt_seg, (1, 2, 3))
    gt_tc = (gt_seg == 1) | (gt_seg == 3)
    gt_et = gt_seg == 3
    gt_ncr = gt_seg == 1

    m_wt = region_metrics(pr_wt, gt_wt)
    m_tc = region_metrics(pr_tc, gt_tc)
    m_et = region_metrics(pr_et, gt_et)
    m_ncr = region_metrics(pr_ncr, gt_ncr)
    lm = lesion_metrics(pr_wt, gt_wt)

    cd_tc = cond_dice_score(pr_tc, gt_tc, gt_wt)
    cd_et = cond_dice_score(pr_et, gt_et, gt_tc)

    pts_wt = W_WT * (m_wt["rubric"] / 100.0)
    pts_tc = W_TC * (m_tc["rubric"] / 100.0)
    pts_et = W_ET * (m_et["rubric"] / 100.0)
    pts_65 = pts_wt + pts_tc + pts_et
    pts_20 = lm["sens_pts_10"] + lm["fp_pts_10"]

    return {
        "case_id": cid,
        "pts_65": pts_65,
        "pts_20": pts_20,
        "pts_85": pts_65 + pts_20,
        "wt_dice": m_wt["dice"], "wt_hd95": m_wt["hd95"], "wt_rubric": m_wt["rubric"], "wt_combo": m_wt["combo"], "wt_tag": m_wt["tag"], "wt_gt": m_wt["gt_vox"], "wt_pred": m_wt["pred_vox"],
        "tc_dice": m_tc["dice"], "tc_cond_dice": cd_tc, "tc_hd95": m_tc["hd95"], "tc_rubric": m_tc["rubric"], "tc_combo": m_tc["combo"], "tc_tag": m_tc["tag"], "tc_gt": m_tc["gt_vox"], "tc_pred": m_tc["pred_vox"],
        "et_dice": m_et["dice"], "et_cond_dice": cd_et, "et_hd95": m_et["hd95"], "et_rubric": m_et["rubric"], "et_combo": m_et["combo"], "et_tag": m_et["tag"], "et_gt": m_et["gt_vox"], "et_pred": m_et["pred_vox"],
        "ncr_dice": m_ncr["dice"], "ncr_hd95": m_ncr["hd95"], "ncr_rubric": m_ncr["rubric"], "ncr_tag": m_ncr["tag"], "ncr_gt": m_ncr["gt_vox"], "ncr_pred": m_ncr["pred_vox"],
        "gt_lesions": lm["gt_lesions"],
        "det_lesions": lm["det_lesions"],
        "wt_empty_gt": lm["wt_empty_gt"],
        "lesion_sens": lm["lesion_sens"],
        "sens_pts_10": lm["sens_pts_10"],
        "pred_wt_comps": lm["pred_wt_comps"],
        "fp_wt_comps": lm["fp_wt_comps"],
        "fp_vox": lm["fp_vox"],
        "fp_vol_cm3": lm["fp_vol_cm3"],
        "fp_pts_10": lm["fp_pts_10"],
        "nest_et_out_tc": int((pr_et & ~pr_tc).sum()),
        "nest_tc_out_wt": int((pr_tc & ~pr_wt).sum()),
        "raw_et_out_tc": int(raw_et_out_tc),
        "raw_tc_out_wt": int(raw_tc_out_wt),
    }


def compute_leaderboard(df):
    if len(df) == 0 or not REQUIRED_METRIC_COLS.issubset(df.columns):
        return None
    n = len(df)
    wt_r = float(df["wt_rubric"].mean())
    tc_r = float(df["tc_rubric"].mean())
    et_r = float(df["et_rubric"].mean())
    pts_wt = W_WT * (wt_r / 100.0)
    pts_tc = W_TC * (tc_r / 100.0)
    pts_et = W_ET * (et_r / 100.0)
    regional_65 = pts_wt + pts_tc + pts_et

    lesion_sens_mean = float(df["lesion_sens"].mean())
    pts_sens = float(df["sens_pts_10"].mean())
    pts_fp = float(df["fp_pts_10"].mean())
    bucket_20 = pts_sens + pts_fp
    total_85 = regional_65 + bucket_20

    wt_d = float(df["wt_dice"].mean())
    tc_d = float(df["tc_dice"].mean())
    et_d = float(df["et_dice"].mean())
    wt_h = float(df["wt_hd95"].mean())
    tc_h = float(df["tc_hd95"].mean())
    et_h = float(df["et_hd95"].mean())

    p85 = df["pts_85"].to_numpy(dtype=np.float64)
    p65 = df["pts_65"].to_numpy(dtype=np.float64)

    gt_les_tot = int(df["gt_lesions"].sum())
    det_les_tot = int(df["det_lesions"].sum())
    fp_comps_tot = int(df["fp_wt_comps"].sum())
    fp_cases = int((df["fp_wt_comps"] > 0).sum())
    fp_capped_cases = int((df["fp_vol_cm3"] >= FP_CAP_CM3).sum())
    fp_vol_mean = float(df["fp_vol_cm3"].mean())
    fp_vol_med = float(df["fp_vol_cm3"].median())
    fp_vol_max = float(df["fp_vol_cm3"].max())
    n_empty_wt = int(df["wt_empty_gt"].sum())
    miss_les_cases = int((df["det_lesions"] < df["gt_lesions"]).sum())

    nest_ok = int(((df["nest_et_out_tc"] == 0) & (df["nest_tc_out_wt"] == 0)).sum())
    spec = {}
    for rg in ("wt", "tc", "et", "ncr"):
        sub = df[df[f"{rg}_gt"] == 0]
        ne = len(sub)
        tn = int((sub[f"{rg}_pred"] == 0).sum()) if ne > 0 else 0
        spec[rg] = {"tn": tn, "n_empty": ne, "fp": ne - tn}

    fail_mask = df[["wt_tag", "tc_tag", "et_tag"]].isin(["fp_empty", "fn_miss"]).any(axis=1)

    return {
        "n": n,
        "pts_wt": pts_wt,
        "pts_tc": pts_tc,
        "pts_et": pts_et,
        "regional_65": regional_65,
        "lesion_sens_mean": lesion_sens_mean,
        "pts_sens": pts_sens,
        "pts_fp": pts_fp,
        "bucket_20": bucket_20,
        "total_85": total_85,
        "wt_rubric": wt_r,
        "tc_rubric": tc_r,
        "et_rubric": et_r,
        "eq_dice": (wt_d + tc_d + et_d) / 3.0,
        "eq_hd95": (wt_h + tc_h + et_h) / 3.0,
        "eq_rubric": (wt_r + tc_r + et_r) / 3.0,
        "p85_med": float(np.median(p85)),
        "p85_p10": float(np.percentile(p85, 10)),
        "p85_p90": float(np.percentile(p85, 90)),
        "p85_min": float(np.min(p85)),
        "p85_max": float(np.max(p85)),
        "p85_std": float(np.std(p85)),
        "p65_med": float(np.median(p65)),
        "p65_p10": float(np.percentile(p65, 10)),
        "gt_les_tot": gt_les_tot,
        "det_les_tot": det_les_tot,
        "miss_les_cases": miss_les_cases,
        "fp_comps_tot": fp_comps_tot,
        "fp_cases": fp_cases,
        "fp_capped_cases": fp_capped_cases,
        "fp_vol_mean": fp_vol_mean,
        "fp_vol_med": fp_vol_med,
        "fp_vol_max": fp_vol_max,
        "n_empty_wt": n_empty_wt,
        "nest_ok": nest_ok,
        "nest_et_cases": int((df["nest_et_out_tc"] > 0).sum()),
        "nest_tc_cases": int((df["nest_tc_out_wt"] > 0).sum()),
        "raw_et_cases": int((df["raw_et_out_tc"] > 0).sum()),
        "raw_tc_cases": int((df["raw_tc_out_wt"] > 0).sum()),
        "spec": spec,
        "n_fail_cases": int(fail_mask.sum()),
    }


def save_nifti_pred(pred_seg, rec, out_dir):
    import nibabel as nib
    vol = pred_seg.astype(np.uint8)
    affine = np.eye(4)
    header = None
    sp = rec.get("seg_path")
    target_shape = None
    if sp is not None and (sp.name.lower().endswith(".nii.gz") or sp.name.lower().endswith(".nii")):
        try:
            ref = nib.load(str(sp))
            target_shape = tuple(int(x) for x in ref.shape[:3])
            affine = ref.affine
            header = ref.header.copy()
        except Exception:
            pass
    if target_shape is None and rec.get("orig_shape") is not None and len(rec["orig_shape"]) == 3:
        target_shape = tuple(int(x) for x in rec["orig_shape"])
    if target_shape is not None and vol.shape != target_shape:
        box = parse_bbox(rec.get("bbox"), vol.shape, target_shape)
        if box is not None:
            x0, x1, y0, y1, z0, z1 = box
            full = np.zeros(target_shape, dtype=np.uint8)
            full[x0:x1, y0:y1, z0:z1] = vol
            vol = full
    img = nib.Nifti1Image(vol, affine, header=header)
    out_dir.mkdir(parents=True, exist_ok=True)
    nib.save(img, str(out_dir / f"{rec['case_id']}.nii.gz"))


def run_stage_u1(cases, ckpts, cands, args, device, amp_dtype):
    models = []
    patches = []
    print("\nLoading U1 (WT) checkpoints:")
    for f, p in zip(FOLDS, ckpts):
        m, arch, _, src = build_model_from_ckpt(p, cands, device)
        ps = args.patch if args.patch > 0 else arch["patch"]
        print(f"  U1 fold {f}: {p.name} | in={arch['in_ch']} out={arch['out_ch']} patch={ps} chs={arch['chs']} ds={arch['deep_sup']} ({src})")
        models.append((m, arch["out_ch"]))
        patches.append(ps)

    gw_cache = {}
    p_wt_map = {}
    t0 = time.time()
    for idx, rec in enumerate(cases, 1):
        img = load_vol(rec["img_path"], is_seg=False)
        if idx == 1 and np.max(np.abs(img)) > 50.0:
            print("  Warning: cached MRI intensities look unnormalized (|x| > 50).")
        fold_lg = [predict_fold_sw(m, img, ps, och, args.overlap, args.tta, device, gw_cache, amp_dtype) for (m, och), ps in zip(models, patches)]
        prob = aggregate_folds(fold_lg, args.agg)
        p_wt = prob[1:].sum(axis=0) if prob.ndim == 4 else prob
        p_wt_map[rec["case_id"]] = p_wt.astype(np.float16)
        if idx == 1 or idx % 10 == 0 or idx == len(cases):
            print(f"  [U1] {idx:3d}/{len(cases)} {rec['case_id']} ({time.time() - t0:.1f}s)")

    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_wt_map


def run_stage_u2(cases, ckpts, cands, p_wt_map, args, device, amp_dtype):
    models = []
    patches = []
    out_chs = []
    cfgs = []
    print("\nLoading U2 (TC) checkpoints:")
    for f, p in zip(FOLDS, ckpts):
        m, arch, cfg, src = build_model_from_ckpt(p, cands, device)
        ps = args.patch if args.patch > 0 else arch["patch"]
        print(f"  U2 fold {f}: {p.name} | in={arch['in_ch']} out={arch['out_ch']} patch={ps} chs={arch['chs']} ds={arch['deep_sup']} ({src})")
        models.append(m)
        patches.append(ps)
        out_chs.append(arch["out_ch"])
        cfgs.append(cfg)

    out_ch = out_chs[0]
    u2_mode = resolve_u2_mode(cfgs[0], out_ch, args.u2_mode)
    tc_idx = infer_tc_channel(cfgs[0])
    print(f"  U2 resolved: out_ch={out_ch}, mode={u2_mode}" + (f", tc_ch={tc_idx}" if out_ch == 3 else ""))

    gw_cache = {}
    p_tc_joint_map = {}
    p_tc_cond_map = {}
    t0 = time.time()
    for idx, rec in enumerate(cases, 1):
        img = load_vol(rec["img_path"], is_seg=False)
        p_wt = p_wt_map[rec["case_id"]].astype(np.float32)
        x = np.concatenate([img, p_wt[None]], axis=0)
        fold_lg = [predict_fold_sw(m, x, ps, oc, args.overlap, args.tta, device, gw_cache, amp_dtype) for m, ps, oc in zip(models, patches, out_chs)]
        prob = aggregate_folds(fold_lg, args.agg)

        if out_ch == 3:
            p_raw = prob[tc_idx]
        elif out_ch == 2:
            p_raw = prob[1]
        else:
            p_raw = prob

        if u2_mode == "cond":
            p_tc_cond = p_raw
            p_tc_joint = p_tc_cond * p_wt
        else:
            p_tc_joint = p_raw
            p_tc_cond = np.clip(p_tc_joint / np.maximum(p_wt, 1e-6), 0.0, 1.0)

        p_tc_joint_map[rec["case_id"]] = p_tc_joint.astype(np.float16)
        p_tc_cond_map[rec["case_id"]] = p_tc_cond.astype(np.float16)
        if idx == 1 or idx % 10 == 0 or idx == len(cases):
            print(f"  [U2] {idx:3d}/{len(cases)} {rec['case_id']} ({time.time() - t0:.1f}s)")

    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_tc_joint_map, p_tc_cond_map, u2_mode


def run_stage_u3(cases, ckpts, cands, p_wt_map, p_tc_joint_map, p_tc_cond_map, args, device, amp_dtype):
    models = []
    patches = []
    out_chs = []
    cfgs = []
    print("\nLoading U3 (ET) checkpoints:")
    for f, p in zip(FOLDS, ckpts):
        m, arch, cfg, src = build_model_from_ckpt(p, cands, device)
        ps = args.patch if args.patch > 0 else arch["patch"]
        print(f"  U3 fold {f}: {p.name} | in={arch['in_ch']} out={arch['out_ch']} patch={ps} chs={arch['chs']} ds={arch['deep_sup']} ({src})")
        models.append(m)
        patches.append(ps)
        out_chs.append(arch["out_ch"])
        cfgs.append(cfg)

    u3_src = resolve_u3_input_source(cfgs[0], args.u3_input_source)
    u3_mode = resolve_u3_mode(cfgs[0], args.u3_mode)
    print(f"  U3 resolved: input_tc={u3_src}, mode={u3_mode}")

    gw_cache = {}
    p_et_joint_map = {}
    t0 = time.time()
    for idx, rec in enumerate(cases, 1):
        cid = rec["case_id"]
        img = load_vol(rec["img_path"], is_seg=False)
        p_wt = p_wt_map[cid].astype(np.float32)
        p_tc_j = p_tc_joint_map[cid].astype(np.float32)
        p_tc_in = p_tc_cond_map[cid].astype(np.float32) if u3_src == "cond" else p_tc_j
        x = np.concatenate([img, p_wt[None], p_tc_in[None]], axis=0)
        fold_lg = [predict_fold_sw(m, x, ps, oc, args.overlap, args.tta, device, gw_cache, amp_dtype) for m, ps, oc in zip(models, patches, out_chs)]
        prob = aggregate_folds(fold_lg, args.agg)
        p_raw = prob[-1] if prob.ndim == 4 else prob
        p_et_j = p_raw * p_tc_j if u3_mode == "cond" else p_raw
        p_et_joint_map[cid] = p_et_j.astype(np.float16)
        if idx == 1 or idx % 10 == 0 or idx == len(cases):
            print(f"  [U3] {idx:3d}/{len(cases)} {cid} ({time.time() - t0:.1f}s)")

    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_et_joint_map, u3_src, u3_mode


def score_from_probs(cases, prob_dir, meta):
    check_nifti_isotropic(cases)
    rows = []
    skipped = []
    thr_wt = float(meta["thr_wt"])
    thr_tc = float(meta["thr_tc"])
    thr_et = float(meta["thr_et"])

    for idx, rec in enumerate(cases, 1):
        gt_seg = load_vol(rec["seg_path"], is_seg=True)
        if gt_seg is None:
            continue
        with np.load(prob_dir / f"{rec['case_id']}.npz") as zp:
            p_wt = zp["p_wt"].astype(np.float32)
            p_tc = zp["p_tc"].astype(np.float32)
            p_et = zp["p_et"].astype(np.float32)
            pred_seg = zp["pred_seg"].astype(np.uint8)
        pr_ev, gt_ev, ok = align_for_eval(pred_seg, gt_seg, rec)
        if not ok:
            skipped.append((rec["case_id"], pred_seg.shape, gt_seg.shape, rec.get("bbox")))
            continue
        wt_raw = p_wt >= thr_wt
        tc_raw = p_tc >= thr_tc
        et_raw = p_et >= thr_et
        raw_tc_out_wt = int((tc_raw & ~wt_raw).sum())
        raw_et_out_tc = int((et_raw & ~tc_raw).sum())
        rows.append(evaluate_case(rec["case_id"], pr_ev, gt_ev, raw_tc_out_wt, raw_et_out_tc))
        if idx == 1 or idx % 15 == 0 or idx == len(cases):
            print(f"  [Eval] {idx:3d}/{len(cases)} {rec['case_id']}")

    if skipped:
        c0, ps0, gs0, bx0 = skipped[0]
        print(f"\nWarning: skipped {len(skipped)} case(s) due to shape mismatch without usable bbox.")
        print(f"  First mismatch: {c0} | pred={ps0} | gt={gs0} | bbox={bx0}")
        print("  If predictions are cropped and test_labels are full size, check --test-dir resuuu_cache/test or bbox metadata.")
    return pd.DataFrame(rows)


def print_competition_report(df, meta, lb, txt_path=None):
    lines = []
    n = len(df)
    lines.append("=" * 90)
    lines.append(f"RAW 5-FOLD ENSEMBLE (NO GATES / NO POST-PROCESSING)  |  n={n} cases  |  rubric={RUBRIC_VER}")
    lines.append(
        f"agg={meta['agg']} | tta={meta['tta']} | "
        f"thr=({meta['thr_wt']:.2f}, {meta['thr_tc']:.2f}, {meta['thr_et']:.2f}) | "
        f"u2={meta['u2_mode']} | u3_in={meta['u3_src']} | u3={meta['u3_mode']}"
    )
    lines.append("=" * 90)

    if n == 0 or lb is None:
        lines.append("No ground-truth masks scored; check GT folder matching and shape alignment warnings above.")
        txt = "\n".join(lines)
        print("\n" + txt)
        return

    lines.append("")
    lines.append(f"{'Region':<7} {'Dice':>7} {'CondD':>7} {'HD95':>8} {'Rubric':>8} {'Med':>7} {'P10':>7} {'Combo':>7} {'Pts':>9}  Tags (pos/be/fp/fn)")
    lines.append("-" * 104)
    pts_map = {"wt": W_WT, "tc": W_TC, "et": W_ET, "ncr": 0.0}
    for rg, lbl in (("wt", "WT"), ("tc", "TC"), ("et", "ET"), ("ncr", "NCR*")):
        d = float(df[f"{rg}_dice"].mean())
        h = float(df[f"{rg}_hd95"].mean())
        r = float(df[f"{rg}_rubric"].mean())
        med = float(df[f"{rg}_rubric"].median())
        p10 = float(np.percentile(df[f"{rg}_rubric"], 10))
        cmb = float(df[f"{rg}_combo"].mean()) if f"{rg}_combo" in df.columns else float("nan")
        cd = float(df[f"{rg}_cond_dice"].mean()) if f"{rg}_cond_dice" in df.columns else float("nan")
        tags = df[f"{rg}_tag"].value_counts()
        bp = int(tags.get("both_pos", 0))
        be = int(tags.get("both_empty", 0))
        fp = int(tags.get("fp_empty", 0))
        fn = int(tags.get("fn_miss", 0))
        pts = pts_map[rg] * (r / 100.0)
        cd_s = f"{cd:7.4f}" if np.isfinite(cd) else "      -"
        cmb_s = f"{cmb:7.3f}" if np.isfinite(cmb) else "      -"
        pts_s = f"{pts:5.2f}/{int(pts_map[rg]):2d} " if rg != "ncr" else "    diag "
        lines.append(f"{lbl:<7} {d:7.4f} {cd_s} {h:8.2f} {r:8.3f} {med:7.3f} {p10:7.3f} {cmb_s} {pts_s} {bp:3d}/{be:2d}/{fp:2d}/{fn:2d}")

    lines.append("-" * 104)
    lines.append("OFFICIAL LEADERBOARD SCOREBOARD (85 points total)")
    lines.append(f"  TOTAL SCORE (85 pts)                      : {lb['total_85']:6.3f} / 85.000")
    lines.append(f"    WT segmentation (labels 1+2+3, 20 pts)  : {lb['pts_wt']:6.3f} / 20.000  (S_WT={lb['wt_rubric']:.3f}%)")
    lines.append(f"    TC segmentation (labels 1+3,   20 pts)  : {lb['pts_tc']:6.3f} / 20.000  (S_TC={lb['tc_rubric']:.3f}%)")
    lines.append(f"    ET segmentation (label 3,      25 pts)  : {lb['pts_et']:6.3f} / 25.000  (S_ET={lb['et_rubric']:.3f}%)")
    lines.append(f"    Regional subtotal (65 pts)              : {lb['regional_65']:6.3f} / 65.000")
    lines.append(
        f"    Lesion-wise sensitivity (26-CC, 10 pts) : {lb['pts_sens']:6.3f} / 10.000  "
        f"(mean={100.0 * lb['lesion_sens_mean']:.2f}%, {lb['det_les_tot']}/{lb['gt_les_tot']} GT lesions hit)"
    )
    lines.append(
        f"    False-positive control (26-CC, 10 pts)  : {lb['pts_fp']:6.3f} / 10.000  "
        f"({lb['fp_comps_tot']} FP comps across {lb['fp_cases']}/{n} cases, {lb['fp_capped_cases']} >= 10 cm3)"
    )
    lines.append(f"    Anat. & FP subtotal (20 pts)            : {lb['bucket_20']:6.3f} / 20.000")
    lines.append("")
    lines.append(
        f"  Case pts/85 dist: Med={lb['p85_med']:.3f} | P10={lb['p85_p10']:.3f} | P90={lb['p85_p90']:.3f} | "
        f"Min={lb['p85_min']:.3f} | Max={lb['p85_max']:.3f} | Std={lb['p85_std']:.3f}"
    )
    lines.append(
        f"  FP WT volume (cm3): Mean={lb['fp_vol_mean']:.3f} | Med={lb['fp_vol_med']:.3f} | Max={lb['fp_vol_max']:.3f} "
        f"(1 mm isotropic: 10 cm3 = 10,000 vox)"
    )
    lines.append(
        f"  Equal-weight Mean (WT/TC/ET): Dice={lb['eq_dice']:.4f} | HD95={lb['eq_hd95']:.2f} mm | S_region={lb['eq_rubric']:.3f}%"
    )
    if lb["n_empty_wt"] > 0:
        lines.append(f"  Note: {lb['n_empty_wt']} empty-GT WT case(s) scored lesion_sens=1.0 if pred empty else 0.0.")

    lines.append("")
    lines.append("Extra Diagnostics (not part of the 20-pt formula above):")
    lines.append(f"  Final mask nesting violations : ET\\TC = {lb['nest_et_cases']} cases ({int(df['nest_et_out_tc'].sum())} vox) | TC\\WT = {lb['nest_tc_cases']} cases ({int(df['nest_tc_out_wt'].sum())} vox)")
    lines.append(f"  Pre-clamp raw violations      : ET\\TC = {lb['raw_et_cases']} cases ({int(df['raw_et_out_tc'].sum())} vox) | TC\\WT = {lb['raw_tc_cases']} cases ({int(df['raw_tc_out_wt'].sum())} vox)")
    for rg, lbl in (("wt", "WT"), ("tc", "TC"), ("et", "ET"), ("ncr", "NCR")):
        sp = lb["spec"][rg]
        if sp["n_empty"] > 0:
            lines.append(f"  Empty-GT {lbl:<3} specificity      : {sp['tn']}/{sp['n_empty']} ({100.0 * sp['tn'] / sp['n_empty']:.1f}%) | FP={sp['fp']}")
        else:
            lines.append(f"  Empty-GT {lbl:<3} specificity      : 0 empty-GT cases")
    lines.append("  *NCR ({1}) is shown as a diagnostic only.")

    lines.append("")
    lines.append("10 Worst Cases (by official 85-pt score):")
    worst = df.sort_values("pts_85").head(10)
    for _, row in worst.iterrows():
        lines.append(
            f"  {row['case_id']:<10} pts={row['pts_85']:5.2f}/85 "
            f"(reg={row['pts_65']:5.2f} + sens={row['sens_pts_10']:4.1f} [{int(row['det_lesions'])}/{int(row['gt_lesions'])}] "
            f"+ fp={row['fp_pts_10']:4.1f} [{row['fp_vol_cm3']:.2f}cm3/{int(row['fp_wt_comps'])}c]) | "
            f"WT={row['wt_rubric']:5.1f} TC={row['tc_rubric']:5.1f} ET={row['et_rubric']:5.1f}"
        )

    txt = "\n".join(lines)
    print("\n" + txt)
    if txt_path is not None:
        txt_path.parent.mkdir(parents=True, exist_ok=True)
        txt_path.write_text(txt + "\n", encoding="utf-8")
        print(f"\nSaved leaderboard report: {txt_path}")


def plot_all_patients_eval(df, lb, meta, save_png, defer_show=False, no_show=False):
    if len(df) == 0 or lb is None:
        print("Skipping patient evaluation graph (no scored GT cases).")
        return None

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18.2, 10.2), facecolor="#111318")
    gs = gridspec.GridSpec(
        3, 12, figure=fig,
        left=0.042, right=0.988, top=0.90, bottom=0.095,
        wspace=0.68, hspace=0.45, height_ratios=[1.0, 1.0, 1.32],
    )

    n = len(df)
    ds = df.sort_values("pts_85", ascending=True).reset_index(drop=True)
    x = np.arange(n)
    p85 = ds["pts_85"].to_numpy(dtype=np.float64)
    is_fail = (
        ds[["wt_tag", "tc_tag", "et_tag"]].isin(["fp_empty", "fn_miss"]).any(axis=1)
        | (ds["det_lesions"] < ds["gt_lesions"])
        | (ds["fp_vol_cm3"] >= FP_CAP_CM3)
    ).to_numpy()

    ax_s85 = fig.add_subplot(gs[0, :6])
    ax_s85.set_facecolor("#161922")
    ax_s85.grid(color="#2a2f3a", linestyle="--", linewidth=0.65)
    ax_s85.plot(x, p85, color="#34d399", linewidth=1.7, zorder=2)
    ax_s85.scatter(x[~is_fail], p85[~is_fail], color="#34d399", s=14, zorder=3, label="Clean / all lesions hit")
    if np.any(is_fail):
        ax_s85.scatter(x[is_fail], p85[is_fail], color="#fb7185", s=34, zorder=4, label=f"Miss / empty fail / FP>=10cm3 ({int(is_fail.sum())})")
    ax_s85.axhline(lb["total_85"], color="#f59e0b", linestyle="--", linewidth=1.1, label=f"Mean {lb['total_85']:.2f}")
    ax_s85.axhline(lb["p85_med"], color="#38bdf8", linestyle=":", linewidth=1.1, label=f"Med {lb['p85_med']:.2f}")
    ax_s85.axhline(lb["p85_p10"], color="#fb7185", linestyle="-.", linewidth=1.0, alpha=0.85, label=f"P10 {lb['p85_p10']:.2f}")
    for k in range(min(3, n)):
        dy = 7 + k * 9
        ax_s85.annotate(
            f"{ds.loc[k, 'case_id']} ({p85[k]:.1f})",
            xy=(k, p85[k]),
            xytext=(min(k + 3, max(n - 1, 3)), min(83.0, p85[k] + dy * 0.55)),
            fontsize=6.8,
            color="#f8fafc",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6},
        )
    ax_s85.set_ylim(max(0.0, float(np.min(p85)) - 5.0), 88.0)
    ax_s85.set_xlim(-1.5, n + 0.5)
    ax_s85.set_xlabel("Patients (sorted worst to best)")
    ax_s85.set_ylabel("Official Score (/85)")
    ax_s85.set_title("Per-Patient Official Score (/85)", fontsize=10.5)
    ax_s85.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)

    ax_reg = fig.add_subplot(gs[0, 6:])
    ax_reg.set_facecolor("#161922")
    ax_reg.grid(color="#2a2f3a", linestyle="--", linewidth=0.65)
    for rg, lbl, col in (("wt", "WT", "#38bdf8"), ("tc", "TC", "#a78bfa"), ("et", "ET", "#f59e0b")):
        vals = np.sort(df[f"{rg}_rubric"].to_numpy(dtype=np.float64))
        tags = df[f"{rg}_tag"].value_counts()
        nf = int(tags.get("fp_empty", 0) + tags.get("fn_miss", 0))
        ax_reg.plot(
            x, vals, color=col, linewidth=1.8, marker="o", markersize=2.0,
            label=f"{lbl}: mean {vals.mean():.2f} | med {np.median(vals):.2f} | P10 {np.percentile(vals, 10):.1f} | fail {nf}",
        )
    ax_reg.set_ylim(-3.0, 104.0)
    ax_reg.set_xlim(-1.5, n + 0.5)
    ax_reg.set_xlabel("Patients (each region sorted worst to best)")
    ax_reg.set_ylabel("Region Score (0-100)")
    ax_reg.set_title("WT / TC / ET Per-Patient Rubric Curves", fontsize=10.5)
    ax_reg.legend(frameon=False, fontsize=7.5, loc="lower right")

    ax_sc = fig.add_subplot(gs[1, :3])
    ax_sc.set_facecolor("#161922")
    ax_sc.grid(color="#2a2f3a", linestyle="--", linewidth=0.65)
    for rg, lbl, col in (("wt", "WT", "#38bdf8"), ("tc", "TC", "#a78bfa"), ("et", "ET", "#f59e0b")):
        dv = df[f"{rg}_dice"].to_numpy(dtype=np.float64)
        hv = df[f"{rg}_hd95"].to_numpy(dtype=np.float64)
        cap = hv > HD95_CLIP
        y_p = np.minimum(hv, HD95_CLIP)
        ax_sc.scatter(dv[~cap], y_p[~cap], color=col, s=14, alpha=0.68, label=lbl)
        if np.any(cap):
            ax_sc.scatter(dv[cap], y_p[cap], color=col, marker="x", s=40, linewidths=1.4)
    ax_sc.axhline(HD95_CLIP, color="#fb7185", linestyle="--", linewidth=0.9, alpha=0.75)
    ax_sc.text(0.02, 95.5, "Cap 100 mm (x=empty err)", fontsize=6.5, color="#fb7185", va="top")
    ax_sc.set_xlim(-0.04, 1.04)
    ax_sc.set_ylim(-3.0, 108.0)
    ax_sc.set_xlabel("Dice")
    ax_sc.set_ylabel("min(HD95, 100) mm")
    ax_sc.set_title("Dice vs Capped HD95", fontsize=10.0)
    ax_sc.legend(frameon=False, fontsize=7.5, loc="center left")

    ax_fp = fig.add_subplot(gs[1, 3:6])
    ax_fp.set_facecolor("#161922")
    ax_fp.grid(color="#2a2f3a", linestyle="--", linewidth=0.65)
    fp_v = df["fp_vol_cm3"].to_numpy(dtype=np.float64)
    sens_v = df["lesion_sens"].to_numpy(dtype=np.float64) * 100.0
    over = fp_v > 12.0
    xp = np.minimum(fp_v, 12.0)
    has_fp = fp_v > 0.0
    ax_fp.scatter(xp[~has_fp], sens_v[~has_fp], color="#34d399", s=18, alpha=0.78, label=f"0 FP ({int((~has_fp).sum())})")
    if np.any(has_fp & ~over):
        ax_fp.scatter(xp[has_fp & ~over], sens_v[has_fp & ~over], color="#f472b6", s=24, alpha=0.85, label=f"FP > 0 ({int((has_fp & ~over).sum())})")
    if np.any(over):
        ax_fp.scatter(xp[over], sens_v[over], color="#fb7185", marker="x", s=46, linewidths=1.5, label=f">12 cm3 ({int(over.sum())})")
    ax_fp.axvline(FP_CAP_CM3, color="#fb7185", linestyle="--", linewidth=1.0, alpha=0.8)
    ax_fp.text(9.85, 8.0, "10 cm3\n(0/10)", fontsize=6.5, color="#fb7185", ha="right")
    ax_fp.set_xlim(-0.4, 12.6)
    ax_fp.set_ylim(-5.0, 108.0)
    ax_fp.set_xlabel("FP WT Vol (cm3, clipped at 12)")
    ax_fp.set_ylabel("Lesion Sens (%)")
    ax_fp.set_title("26-CC FP Vol vs Lesion Sens", fontsize=10.0)
    ax_fp.legend(frameon=False, fontsize=7.2, loc="lower left")

    ax_bar = fig.add_subplot(gs[1, 6:9])
    ax_bar.set_facecolor("#161922")
    ax_bar.grid(color="#2a2f3a", linestyle="--", linewidth=0.65, axis="x")
    bar_specs = [
        ("TOTAL /85", lb["total_85"], 85.0, "#e2e8f0"),
        ("FP Ctrl /10", lb["pts_fp"], 10.0, "#f472b6"),
        ("Lesion S /10", lb["pts_sens"], 10.0, "#34d399"),
        ("ET /25", lb["pts_et"], 25.0, "#f59e0b"),
        ("TC /20", lb["pts_tc"], 20.0, "#a78bfa"),
        ("WT /20", lb["pts_wt"], 20.0, "#38bdf8"),
    ]
    yb = np.arange(len(bar_specs))
    for i, (nm, val, mx, col) in enumerate(bar_specs):
        ax_bar.barh(i, mx, height=0.60, color="#1f2430", edgecolor="#334155", linewidth=0.6, zorder=1)
        ax_bar.barh(i, val, height=0.60, color=col, alpha=0.92, zorder=2)
        ax_bar.text(mx + 1.5, i, f"{val:.2f}/{mx:.0f}", va="center", ha="left", fontsize=7.1, color="#f8fafc")
    ax_bar.set_yticks(yb)
    ax_bar.set_yticklabels([b[0] for b in bar_specs], fontsize=7.5)
    ax_bar.set_xlim(0.0, 114.0)
    ax_bar.set_xlabel("Points")
    ax_bar.set_title("Official Points Breakdown", fontsize=10.0)

    ax_txt = fig.add_subplot(gs[1, 9:])
    ax_txt.set_facecolor("#161922")
    ax_txt.set_xticks([])
    ax_txt.set_yticks([])
    for sp in ax_txt.spines.values():
        sp.set_edgecolor("#2a2f3a")
    ax_txt.set_title("Official Leaderboard Card", fontsize=10.0)
    card = [
        f"OFFICIAL TOTAL : {lb['total_85']:6.3f} / 85.000",
        f"Regional (/65) : {lb['regional_65']:6.3f} / 65.000",
        f"  WT={lb['pts_wt']:5.2f} TC={lb['pts_tc']:5.2f} ET={lb['pts_et']:5.2f}",
        f"Anat+FP  (/20) : {lb['bucket_20']:6.3f} / 20.000",
        f"  Sens={lb['pts_sens']:5.2f}/10  FP={lb['pts_fp']:5.2f}/10",
        "---------------------------------",
        f"Equal Mean D/H : {lb['eq_dice']:.4f} / {lb['eq_hd95']:.1f}m",
        f"Pts/85 Med/P10 : {lb['p85_med']:.2f} / {lb['p85_p10']:.2f}",
        f"Pts/85 Min/Max : {lb['p85_min']:.2f} / {lb['p85_max']:.2f}",
        "---------------------------------",
        f"GT lesions hit : {lb['det_les_tot']}/{lb['gt_les_tot']} ({100.0 * lb['lesion_sens_mean']:.1f}%)",
        f"Miss-les cases : {lb['miss_les_cases']} / {n}",
        f"FP comps/cases : {lb['fp_comps_tot']} / {lb['fp_cases']}c",
        f"FP vol mean/mx : {lb['fp_vol_mean']:.2f} / {lb['fp_vol_max']:.2f}cm3",
        f"FP >= 10 cm3   : {lb['fp_capped_cases']} cases",
        f"Nesting clean  : {lb['nest_ok']}/{n} [diag]",
    ]
    ax_txt.text(0.04, 0.94, "\n".join(card), transform=ax_txt.transAxes, va="top", ha="left", family="monospace", fontsize=7.25, color="#e2e8f0", linespacing=1.34)

    ax_all = fig.add_subplot(gs[2, :])
    ax_all.set_facecolor("#161922")
    ax_all.grid(color="#2a2f3a", linestyle="--", linewidth=0.55, axis="y")
    p_wt = W_WT * ds["wt_rubric"].to_numpy(dtype=np.float64) / 100.0
    p_tc = W_TC * ds["tc_rubric"].to_numpy(dtype=np.float64) / 100.0
    p_et = W_ET * ds["et_rubric"].to_numpy(dtype=np.float64) / 100.0
    p_sn = ds["sens_pts_10"].to_numpy(dtype=np.float64)
    p_fp = ds["fp_pts_10"].to_numpy(dtype=np.float64)

    b1 = p_wt
    b2 = b1 + p_tc
    b3 = b2 + p_et
    b4 = b3 + p_sn

    ax_all.bar(x, p_wt, width=0.80, color="#38bdf8", label="WT (/20)")
    ax_all.bar(x, p_tc, width=0.80, bottom=b1, color="#a78bfa", label="TC (/20)")
    ax_all.bar(x, p_et, width=0.80, bottom=b2, color="#f59e0b", label="ET (/25)")
    ax_all.bar(x, p_sn, width=0.80, bottom=b3, color="#34d399", label="Lesion Sens (/10)")
    ax_all.bar(x, p_fp, width=0.80, bottom=b4, color="#f472b6", label="FP Control (/10)")
    if np.any(is_fail):
        ax_all.scatter(x[is_fail], np.minimum(p85[is_fail] + 2.4, 88.0), color="#fb7185", s=22, zorder=4, label="Miss / empty / FP>=10")
    ax_all.axhline(lb["total_85"], color="#f8fafc", linestyle="--", linewidth=1.0, alpha=0.85, label=f"Mean {lb['total_85']:.2f}/85")
    ax_all.set_xlim(-0.8, n - 0.2)
    ax_all.set_ylim(0.0, 91.0)
    tick_fs = 5.0 if n > 90 else (6.5 if n > 45 else 8.0)
    ax_all.set_xticks(x)
    ax_all.set_xticklabels(ds["case_id"].astype(str).tolist(), rotation=90, fontsize=tick_fs, color="#cbd5e1")
    ax_all.set_ylabel("Stacked Points (/85)")
    ax_all.set_title(f"All {n} Patients — Stacked Official Competition Points (WT/20 + TC/20 + ET/25 + Sens/10 + FP/10, sorted worst to best)", fontsize=10.5)
    ax_all.legend(frameon=False, fontsize=7.8, loc="lower right", ncol=7, bbox_to_anchor=(1.0, 1.005))

    fig.suptitle(
        f"Raw 5-Fold Ensemble Evaluation (n={n})  |  OFFICIAL TOTAL: {lb['total_85']:.3f}/85  |  "
        f"Regional: {lb['regional_65']:.3f}/65  |  Sens: {lb['pts_sens']:.2f}/10  |  FP: {lb['pts_fp']:.2f}/10  |  "
        f"agg={meta['agg']} tta={meta['tta']}",
        fontsize=11.6,
        color="#f8fafc",
        y=0.962,
    )

    save_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_png, dpi=160, bbox_inches="tight", facecolor="#111318")
    print(f"Saved all-patients evaluation plot: {save_png}")

    if defer_show or no_show:
        if no_show:
            plt.close(fig)
        return fig

    backend = matplotlib.get_backend()
    print(f"Active Matplotlib backend: {backend}")
    if is_gui_backend():
        try:
            plt.show()
            plt.close(fig)
            return None
        except Exception as err:
            print(f"GUI window failed ({err}); opening PNG instead.")
            plt.close(fig)
    else:
        print(f"Backend '{backend}' cannot open an interactive window; opening PNG instead.")
        plt.close(fig)
    open_file(save_png)
    return None


def norm_mri_slice_params(vol):
    nz = vol[np.abs(vol) > 1e-6]
    if nz.size < 16:
        lo, hi = float(vol.min()), float(vol.max())
    else:
        lo, hi = float(np.percentile(nz, 1.0)), float(np.percentile(nz, 99.5))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def gray_rgb(sl, lo, hi):
    g = np.clip((sl - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return np.stack([g, g, g], axis=-1)


def overlay_labels(rgb, seg, alpha=0.55):
    out = rgb.copy()
    for lbl, col in MASK_COLORS.items():
        m = seg == lbl
        if np.any(m):
            out[m] = (1.0 - alpha) * out[m] + alpha * col
    return out


def overlay_error(rgb, pr, gt, alpha=0.60):
    out = rgb.copy()
    tp = pr & gt
    fp = pr & ~gt
    fn = ~pr & gt
    if np.any(tp):
        out[tp] = (1.0 - alpha) * out[tp] + alpha * COL_TP
    if np.any(fp):
        out[fp] = (1.0 - alpha) * out[fp] + alpha * COL_FP
    if np.any(fn):
        out[fn] = (1.0 - alpha) * out[fn] + alpha * COL_FN
    return out


def clear_contours(cs_list):
    for cs in cs_list:
        try:
            cs.remove()
        except Exception:
            for coll in getattr(cs, "collections", []):
                try:
                    coll.remove()
                except Exception:
                    pass
    cs_list.clear()


def draw_contour(ax, mask2d, color, ls="-", lw=1.0):
    if mask2d is None or not np.any(mask2d) or np.all(mask2d):
        return None
    return ax.contour(mask2d.astype(np.float32), levels=[0.5], colors=[color], linestyles=ls, linewidths=lw)


def pick_default_slice(gt, pr):
    if gt is not None and np.any(gt > 0):
        return int(np.argmax((gt > 0).sum(axis=(0, 1))))
    if np.any(pr > 0):
        return int(np.argmax((pr > 0).sum(axis=(0, 1))))
    return int(pr.shape[2] // 2)


def launch_viewer(cases, prob_dir, metrics_df, meta, save_png=None, defer_show=False, no_show=False):
    m_lookup = {}
    if len(metrics_df) > 0 and REQUIRED_METRIC_COLS.issubset(metrics_df.columns):
        for _, row in metrics_df.iterrows():
            m_lookup[str(row["case_id"])] = row

    state = {
        "order": list(range(len(cases))),
        "pos": 0,
        "mod": 1,
        "err": 0,
        "sort": 0,
        "z": 0,
        "loaded_cid": None,
        "img": None,
        "gt": None,
        "gt_status": "none",
        "pr": None,
        "p_wt": None,
        "p_tc": None,
        "p_et": None,
        "norms": None,
        "contours": [],
        "busy": False,
    }

    def sort_order():
        mode = SORT_MODES[state["sort"]]
        idxs = list(range(len(cases)))
        if mode == "ID" or len(m_lookup) == 0:
            return idxs
        key_col = {
            "Worst85": "pts_85",
            "Worst65": "pts_65",
            "WorstFP": "fp_pts_10",
            "WorstSens": "sens_pts_10",
            "WorstET": "et_rubric",
            "WorstTC": "tc_rubric",
            "WorstWT": "wt_rubric",
        }[mode]
        return sorted(idxs, key=lambda i: float(m_lookup[cases[i]["case_id"]][key_col]) if cases[i]["case_id"] in m_lookup else 999.0)

    def load_current_case(reset_z=True):
        ci = state["order"][state["pos"]]
        rec = cases[ci]
        cid = rec["case_id"]
        if state["loaded_cid"] != cid:
            img = load_vol(rec["img_path"], is_seg=False)
            gt_raw = load_vol(rec["seg_path"], is_seg=True)
            with np.load(prob_dir / f"{cid}.npz") as zp:
                p_wt = zp["p_wt"].astype(np.float32)
                p_tc = zp["p_tc"].astype(np.float32)
                p_et = zp["p_et"].astype(np.float32)
                pr = zp["pred_seg"].astype(np.uint8)
            gt, aligned = crop_gt_to_pred(gt_raw, pr.shape, rec)
            if gt_raw is None:
                state["gt_status"] = "missing"
            elif aligned:
                state["gt_status"] = "ok"
            else:
                state["gt_status"] = f"shape {gt_raw.shape} vs {pr.shape}"
            state["img"] = img
            state["gt"] = gt
            state["p_wt"] = p_wt
            state["p_tc"] = p_tc
            state["p_et"] = p_et
            state["pr"] = pr
            state["norms"] = [norm_mri_slice_params(img[c]) for c in range(img.shape[0])]
            state["loaded_cid"] = cid
        if reset_z:
            state["z"] = pick_default_slice(state["gt"], state["pr"])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 9.2), facecolor="#111318")
    fig.subplots_adjust(left=0.025, right=0.98, top=0.88, bottom=0.135, wspace=0.08, hspace=0.18)

    ax_raw, ax_gt, ax_pr, ax_er = axes[0]
    ax_u1, ax_u2, ax_u3, ax_info = axes[1]
    img_axes = (ax_raw, ax_gt, ax_pr, ax_er, ax_u1, ax_u2, ax_u3)
    for ax in img_axes:
        ax.set_facecolor("#161922")
        ax.set_xticks([])
        ax.set_yticks([])

    ax_info.set_facecolor("#161922")
    ax_info.set_xticks([])
    ax_info.set_yticks([])
    for sp in ax_info.spines.values():
        sp.set_edgecolor("#2a2f3a")

    load_current_case(reset_z=True)
    z0 = state["z"]
    h, w = state["img"].shape[1], state["img"].shape[2]
    dummy_rgb = np.zeros((w, h, 3), dtype=np.float32)
    dummy_p = np.zeros((w, h), dtype=np.float32)

    im_raw = ax_raw.imshow(dummy_rgb, origin="lower")
    im_gt = ax_gt.imshow(dummy_rgb, origin="lower")
    im_pr = ax_pr.imshow(dummy_rgb, origin="lower")
    im_er = ax_er.imshow(dummy_rgb, origin="lower")
    im_u1 = ax_u1.imshow(dummy_p, origin="lower", cmap="magma", vmin=0.0, vmax=1.0)
    im_u2 = ax_u2.imshow(dummy_p, origin="lower", cmap="magma", vmin=0.0, vmax=1.0)
    im_u3 = ax_u3.imshow(dummy_p, origin="lower", cmap="magma", vmin=0.0, vmax=1.0)

    ax_gt.set_title("GT Final Mask (0/1/2/3)", fontsize=10.5, pad=6)
    ax_pr.set_title("Pred Final Mask (Raw 5-Fold)", fontsize=10.5, pad=6)
    ax_u1.set_title("U1 Raw p_WT (cyan=GT, white=0.5)", fontsize=9.8, pad=6)
    ax_u2.set_title("U2 Raw p_TC (cyan=GT, white=0.5)", fontsize=9.8, pad=6)
    ax_u3.set_title("U3 Raw p_ET (cyan=GT, white=0.5)", fontsize=9.8, pad=6)
    ax_info.set_title("Case Scorecard & Legend", fontsize=10.5, pad=6)

    cbar = fig.colorbar(im_u3, ax=ax_u3, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=7.5)

    handles = [
        mpatches.Patch(color=MASK_COLORS[1], label="1: NCR / Core"),
        mpatches.Patch(color=MASK_COLORS[2], label="2: ED / Edema"),
        mpatches.Patch(color=MASK_COLORS[3], label="3: ET / Enhancing"),
        mpatches.Patch(color=COL_TP, label="Error: TP"),
        mpatches.Patch(color=COL_FP, label="Error: FP"),
        mpatches.Patch(color=COL_FN, label="Error: FN"),
    ]
    ax_info.legend(handles=handles, loc="lower center", frameon=False, ncol=2, fontsize=8.0, bbox_to_anchor=(0.5, 0.02))
    info_txt = ax_info.text(0.05, 0.96, "", transform=ax_info.transAxes, va="top", ha="left", family="monospace", fontsize=8.3, color="#e2e8f0")

    ax_slider = fig.add_axes([0.10, 0.068, 0.80, 0.030], facecolor="#1e222d")
    max_z = max(1, state["img"].shape[3] - 1)
    slider = Slider(ax_slider, "Slice z", 0, max_z, valinit=z0, valstep=1, color="#22d3ee")

    ax_prev = fig.add_axes([0.10, 0.015, 0.11, 0.038])
    ax_next = fig.add_axes([0.22, 0.015, 0.11, 0.038])
    ax_mod = fig.add_axes([0.36, 0.015, 0.14, 0.038])
    ax_err = fig.add_axes([0.52, 0.015, 0.14, 0.038])
    ax_sort = fig.add_axes([0.68, 0.015, 0.22, 0.038])

    btn_prev = Button(ax_prev, "< Prev Patient", color="#232836", hovercolor="#334155")
    btn_next = Button(ax_next, "Next Patient >", color="#232836", hovercolor="#334155")
    btn_mod = Button(ax_mod, f"Mod: {MOD_NAMES[state['mod']]}", color="#232836", hovercolor="#334155")
    btn_err = Button(ax_err, f"Err: {ERR_NAMES[state['err']]}", color="#232836", hovercolor="#334155")
    btn_sort = Button(ax_sort, f"Order: {SORT_MODES[state['sort']]}", color="#232836", hovercolor="#334155")
    widgets = (slider, btn_prev, btn_next, btn_mod, btn_err, btn_sort)

    def region_mask(seg, rg):
        if seg is None:
            return None
        if rg == "WT":
            return np.isin(seg, (1, 2, 3))
        if rg == "TC":
            return (seg == 1) | (seg == 3)
        return seg == 3

    def render(sync_slider=False):
        if state["busy"]:
            return
        state["busy"] = True
        try:
            img = state["img"]
            gt = state["gt"]
            pr = state["pr"]
            z = int(np.clip(state["z"], 0, img.shape[3] - 1))
            state["z"] = z
            m_idx = state["mod"]
            e_rg = ERR_NAMES[state["err"]]

            if sync_slider:
                slider.eventson = False
                slider.valmax = img.shape[3] - 1
                ax_slider.set_xlim(0, max(1, slider.valmax))
                slider.set_val(z)
                slider.eventson = True

            lo, hi = state["norms"][m_idx]
            sl = img[m_idx, :, :, z].T
            rgb = gray_rgb(sl, lo, hi)
            pr_s = pr[:, :, z].T
            gt_s = gt[:, :, z].T if gt is not None else np.zeros_like(pr_s)

            im_raw.set_data(rgb)
            ax_raw.set_title(f"Raw MRI ({MOD_NAMES[m_idx]}) | z={z}", fontsize=10.5, pad=6)

            if gt is not None:
                im_gt.set_data(overlay_labels(rgb, gt_s))
                ax_gt.set_title("GT Final Mask (0/1/2/3)", fontsize=10.5, pad=6)
                im_er.set_data(overlay_error(rgb, region_mask(pr_s, e_rg), region_mask(gt_s, e_rg)))
                ax_er.set_title(f"{e_rg} Error (TP/FP/FN)", fontsize=10.5, pad=6)
            else:
                im_gt.set_data(rgb)
                ax_gt.set_title(f"GT unavailable ({state['gt_status']})", fontsize=9.4, pad=6)
                im_er.set_data(rgb)
                ax_er.set_title(f"{e_rg} Error (no GT)", fontsize=10.5, pad=6)

            im_pr.set_data(overlay_labels(rgb, pr_s))

            pw_s = state["p_wt"][:, :, z].T
            pt_s = state["p_tc"][:, :, z].T
            pe_s = state["p_et"][:, :, z].T
            im_u1.set_data(pw_s)
            im_u2.set_data(pt_s)
            im_u3.set_data(pe_s)

            clear_contours(state["contours"])
            for ax_t, pr_m, gt_m in (
                (ax_u1, pw_s >= meta["thr_wt"], region_mask(gt_s, "WT") if gt is not None else None),
                (ax_u2, pt_s >= meta["thr_tc"], region_mask(gt_s, "TC") if gt is not None else None),
                (ax_u3, pe_s >= meta["thr_et"], region_mask(gt_s, "ET") if gt is not None else None),
            ):
                if gt_m is not None:
                    c1 = draw_contour(ax_t, gt_m, "#22d3ee", ls="-", lw=1.0)
                    if c1 is not None:
                        state["contours"].append(c1)
                c2 = draw_contour(ax_t, pr_m, "#f8fafc", ls="--", lw=0.85)
                if c2 is not None:
                    state["contours"].append(c2)

            cid = state["loaded_cid"]
            lines = [f"Case : {cid}  ({state['pos'] + 1}/{len(cases)})", f"Slice: z = {z} / {img.shape[3] - 1}", ""]
            if cid in m_lookup:
                row = m_lookup[cid]
                lines.append(f"Official: {row['pts_85']:5.2f}/85 (R65={row['pts_65']:5.2f})")
                lines.append(f"Sens/10 : {row['sens_pts_10']:5.2f} ({int(row['det_lesions'])}/{int(row['gt_lesions'])} lesions)")
                lines.append(f"FP/10   : {row['fp_pts_10']:5.2f} ({row['fp_vol_cm3']:.2f}cm3, {int(row['fp_wt_comps'])}c)")
                lines.append("")
                lines.append("Reg   Dice   HD95    Score")
                lines.append(f"WT   {row['wt_dice']:.3f}  {row['wt_hd95']:6.1f}   {row['wt_rubric']:6.2f}")
                lines.append(f"TC   {row['tc_dice']:.3f}  {row['tc_hd95']:6.1f}   {row['tc_rubric']:6.2f}")
                lines.append(f"ET   {row['et_dice']:.3f}  {row['et_hd95']:6.1f}   {row['et_rubric']:6.2f}")
                lines.append("")
                gt_ed = int((gt == 2).sum()) if gt is not None else 0
                lines.append(f"NCR : P={int(row['ncr_pred']):6d} G={int(row['ncr_gt']):6d}")
                lines.append(f"ED  : P={int((pr==2).sum()):6d} G={gt_ed:6d}")
                lines.append(f"ET  : P={int(row['et_pred']):6d} G={int(row['et_gt']):6d}")
                gt_z = int((gt_s > 0).sum()) if gt is not None else 0
                lines.append(f"z-sl: P={int((pr_s>0).sum()):5d}  G={gt_z:5d} vox")
                fig.suptitle(
                    f"{cid} [{state['pos'] + 1}/{len(cases)}]  |  85pt={row['pts_85']:.2f}/85  |  "
                    f"WT={row['wt_rubric']:.1f}  TC={row['tc_rubric']:.1f}  ET={row['et_rubric']:.1f}  |  "
                    f"Sens={row['sens_pts_10']:.1f}/10 ({int(row['det_lesions'])}/{int(row['gt_lesions'])})  |  "
                    f"FP={row['fp_pts_10']:.1f}/10 ({row['fp_vol_cm3']:.2f}cm3)",
                    fontsize=10.5,
                    color="#f8fafc",
                    y=0.955,
                )
            else:
                lines.append(f"GT  : {state['gt_status']}")
                lines.append(f"NCR : P={int((pr==1).sum()):6d}")
                lines.append(f"ED  : P={int((pr==2).sum()):6d}")
                lines.append(f"ET  : P={int((pr==3).sum()):6d}")
                fig.suptitle(f"{cid} [{state['pos'] + 1}/{len(cases)}]  |  Raw 5-Fold Ensemble ({state['gt_status']})", fontsize=11.0, color="#f8fafc", y=0.955)

            info_txt.set_text("\n".join(lines))
            fig.canvas.draw_idle()
        finally:
            state["busy"] = False

    def on_slide(val):
        state["z"] = int(round(val))
        render(sync_slider=False)

    def step_patient(delta):
        state["pos"] = (state["pos"] + delta) % len(cases)
        load_current_case(reset_z=True)
        render(sync_slider=True)

    def on_mod(_):
        state["mod"] = (state["mod"] + 1) % len(MOD_NAMES)
        btn_mod.label.set_text(f"Mod: {MOD_NAMES[state['mod']]}")
        render(sync_slider=False)

    def on_err(_):
        state["err"] = (state["err"] + 1) % len(ERR_NAMES)
        btn_err.label.set_text(f"Err: {ERR_NAMES[state['err']]}")
        render(sync_slider=False)

    def on_sort(_):
        state["sort"] = (state["sort"] + 1) % len(SORT_MODES)
        btn_sort.label.set_text(f"Order: {SORT_MODES[state['sort']]}")
        state["order"] = sort_order()
        state["pos"] = 0
        load_current_case(reset_z=True)
        render(sync_slider=True)

    def on_scroll(ev):
        if ev.inaxes in img_axes:
            dz = 1 if ev.button == "up" else -1
            state["z"] = int(np.clip(state["z"] + dz, 0, state["img"].shape[3] - 1))
            render(sync_slider=True)

    def on_key(ev):
        if ev.key == "right":
            step_patient(1)
        elif ev.key == "left":
            step_patient(-1)
        elif ev.key == "up":
            state["z"] = int(np.clip(state["z"] + 1, 0, state["img"].shape[3] - 1))
            render(sync_slider=True)
        elif ev.key == "down":
            state["z"] = int(np.clip(state["z"] - 1, 0, state["img"].shape[3] - 1))
            render(sync_slider=True)
        elif ev.key == "m":
            on_mod(None)
        elif ev.key == "e":
            on_err(None)

    slider.on_changed(on_slide)
    btn_prev.on_clicked(lambda _: step_patient(-1))
    btn_next.on_clicked(lambda _: step_patient(1))
    btn_mod.on_clicked(on_mod)
    btn_err.on_clicked(on_err)
    btn_sort.on_clicked(on_sort)
    fig.canvas.mpl_connect("scroll_event", on_scroll)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._keep_widgets = widgets

    if len(m_lookup) > 0:
        state["sort"] = 1
        btn_sort.label.set_text(f"Order: {SORT_MODES[state['sort']]}")
        state["order"] = sort_order()
        state["pos"] = 0
        load_current_case(reset_z=True)

    render(sync_slider=True)

    if save_png is not None:
        save_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_png, dpi=140, facecolor="#111318")
        print(f"Saved preview snapshot: {save_png}")

    if defer_show or no_show:
        if no_show:
            plt.close(fig)
        return fig

    backend = matplotlib.get_backend()
    print(f"Active Matplotlib backend: {backend}")
    if is_gui_backend():
        try:
            plt.show()
            plt.close(fig)
            return None
        except Exception as err:
            print(f"GUI window failed ({err}).")
            plt.close(fig)
    else:
        print(f"Backend '{backend}' cannot open an interactive window.")
        plt.close(fig)

    if save_png is not None and save_png.is_file():
        open_file(save_png)
    return None


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default="resuuu_ckpts")
    ap.add_argument("--u1-dir", default="")
    ap.add_argument("--u2-dir", default="")
    ap.add_argument("--u3-dir", default="")
    ap.add_argument("--model-file", default="")
    ap.add_argument("--test-dir", default="")
    ap.add_argument("--gt-dir", default="")
    ap.add_argument("--out-dir", default="raw_ensemble_eval")
    ap.add_argument("--agg", choices=("logit_mean", "prob_mean"), default="logit_mean")
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--patch", type=int, default=0)
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--u2-mode", choices=("auto", "cond", "joint"), default="auto")
    ap.add_argument("--u3-input-source", choices=("auto", "cond", "joint"), default="auto")
    ap.add_argument("--u3-mode", choices=("auto", "cond", "joint"), default="auto")
    ap.add_argument("--thr-wt", type=float, default=0.5)
    ap.add_argument("--thr-tc", type=float, default=0.5)
    ap.add_argument("--thr-et", type=float, default=0.5)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--save-nifti", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-eval-plot", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    base = Path(__file__).resolve().parent
    ckpt_root = Path(args.ckpt_root)
    if not ckpt_root.is_absolute():
        ckpt_root = base / ckpt_root
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base / out_dir
    prob_dir = out_dir / "probs"
    metrics_csv = out_dir / "per_case_metrics.csv"
    summary_json = out_dir / "summary.json"
    lb_txt = out_dir / "leaderboard.txt"
    eval_png = out_dir / "all_patients_eval.png"
    viewer_png = out_dir / "viewer_preview.png"

    cases, test_dir, seg_dirs = find_test_cases(base, args.test_dir, args.gt_dir)
    n_gt = sum(r["seg_path"] is not None for r in cases)
    n_box = sum(r["bbox"] is not None for r in cases)
    print(f"Found {len(cases)} test cases in {test_dir}")
    print(f"Matched {n_gt}/{len(cases)} GT masks (bbox metadata available for {n_box}/{len(cases)})")
    print(f"GT folders checked: {[str(d) for d in seg_dirs]}")

    all_cached = (not args.recompute) and all((prob_dir / f"{r['case_id']}.npz").is_file() for r in cases) and summary_json.is_file()
    if all_cached:
        print(f"Loading cached raw 5-fold predictions from {prob_dir} (pass --recompute to rerun inference).")
        with open(summary_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        df = pd.read_csv(metrics_csv) if metrics_csv.is_file() else pd.DataFrame()
        rubric_ok = meta.get("rubric_ver") == RUBRIC_VER
        cols_ok = REQUIRED_METRIC_COLS.issubset(df.columns) if len(df) > 0 else False
        cached_ids = set(df["case_id"].astype(str)) if (len(df) > 0 and "case_id" in df.columns) else set()
        need_score = (n_gt > 0) and (
            (not rubric_ok)
            or (not cols_ok)
            or any(r["seg_path"] is not None and r["case_id"] not in cached_ids for r in cases)
        )
        if need_score:
            print(f"Re-scoring cached predictions with official rubric ({RUBRIC_VER})...")
            df = score_from_probs(cases, prob_dir, meta)
            if len(df) > 0:
                df.to_csv(metrics_csv, index=False)
                print(f"Saved metrics: {metrics_csv}")
        if args.save_nifti:
            for r in cases:
                with np.load(prob_dir / f"{r['case_id']}.npz") as zp:
                    pr = zp["pred_seg"].astype(np.uint8)
                save_nifti_pred(pr, r, out_dir / "nifti_preds")
            print(f"Saved NIfTI predictions to {out_dir / 'nifti_preds'}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        print(f"Running on device={device} (amp={amp_dtype if device.type == 'cuda' else 'off'}) | agg={args.agg} | overlap={args.overlap} | tta={args.tta}")

        u1_ckpts = find_stage_ckpts(base, ckpt_root, "u1", args.u1_dir)
        u2_ckpts = find_stage_ckpts(base, ckpt_root, "u2", args.u2_dir)
        u3_ckpts = find_stage_ckpts(base, ckpt_root, "u3", args.u3_dir)

        c1 = collect_model_candidates(base, "u1", args.model_file)
        c2 = collect_model_candidates(base, "u2", args.model_file)
        c3 = collect_model_candidates(base, "u3", args.model_file)
        if not (c1 and c2 and c3):
            raise FileNotFoundError("Could not find a Python file defining class ResUNet3D. Pass --model-file path/to/file.py")

        p_wt_map = run_stage_u1(cases, u1_ckpts, c1, args, device, amp_dtype)
        p_tc_j_map, p_tc_c_map, u2_mode = run_stage_u2(cases, u2_ckpts, c2, p_wt_map, args, device, amp_dtype)
        p_et_j_map, u3_src, u3_mode = run_stage_u3(cases, u3_ckpts, c3, p_wt_map, p_tc_j_map, p_tc_c_map, args, device, amp_dtype)

        prob_dir.mkdir(parents=True, exist_ok=True)
        print("\nSaving raw cascaded predictions (no gates, no post-processing)...")
        for rec in cases:
            cid = rec["case_id"]
            p_wt = p_wt_map[cid].astype(np.float32)
            p_tc = p_tc_j_map[cid].astype(np.float32)
            p_et = p_et_j_map[cid].astype(np.float32)

            wt_mask = p_wt >= args.thr_wt
            tc_mask = (p_tc >= args.thr_tc) & wt_mask
            et_mask = (p_et >= args.thr_et) & tc_mask

            pred_seg = np.zeros(wt_mask.shape, dtype=np.uint8)
            pred_seg[wt_mask] = 2
            pred_seg[tc_mask] = 1
            pred_seg[et_mask] = 3

            np.savez_compressed(
                prob_dir / f"{cid}.npz",
                p_wt=p_wt.astype(np.float16),
                p_tc=p_tc.astype(np.float16),
                p_et=p_et.astype(np.float16),
                pred_seg=pred_seg,
            )
            if args.save_nifti:
                save_nifti_pred(pred_seg, rec, out_dir / "nifti_preds")

        meta = {
            "rubric_ver": RUBRIC_VER,
            "n_cases": len(cases),
            "n_scored": 0,
            "agg": args.agg,
            "overlap": args.overlap,
            "tta": bool(args.tta),
            "thr_wt": args.thr_wt,
            "thr_tc": args.thr_tc,
            "thr_et": args.thr_et,
            "u2_mode": u2_mode,
            "u3_src": u3_src,
            "u3_mode": u3_mode,
        }
        print(f"Evaluating raw cascaded ensemble against GT masks ({RUBRIC_VER})...")
        df = score_from_probs(cases, prob_dir, meta)
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(df) > 0:
            df.to_csv(metrics_csv, index=False)
            print(f"Saved metrics: {metrics_csv}")
        print(f"Saved cached probs: {prob_dir}")

    lb = compute_leaderboard(df)
    if lb is not None:
        meta["rubric_ver"] = RUBRIC_VER
        meta["n_scored"] = lb["n"]
        meta["pts_wt"] = lb["pts_wt"]
        meta["pts_tc"] = lb["pts_tc"]
        meta["pts_et"] = lb["pts_et"]
        meta["regional_65"] = lb["regional_65"]
        meta["pts_sens_10"] = lb["pts_sens"]
        meta["pts_fp_10"] = lb["pts_fp"]
        meta["bucket_20"] = lb["bucket_20"]
        meta["total_85"] = lb["total_85"]
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print_competition_report(df, meta, lb, txt_path=lb_txt)

    figs = []
    pngs = []
    if not args.no_eval_plot:
        fe = plot_all_patients_eval(df, lb, meta, save_png=eval_png, defer_show=True, no_show=args.no_show)
        if fe is not None:
            figs.append(fe)
            pngs.append(eval_png)

    if not args.eval_only:
        fv = launch_viewer(cases, prob_dir, df, meta, save_png=viewer_png, defer_show=True, no_show=args.no_show)
        if fv is not None:
            figs.append(fv)
            pngs.append(viewer_png)

    if args.no_show or not figs:
        return

    backend = matplotlib.get_backend()
    print(f"\nActive Matplotlib backend: {backend}")
    if is_gui_backend():
        try:
            plt.show()
            for fg in figs:
                plt.close(fg)
            return
        except Exception as err:
            print(f"GUI window failed ({err}); opening saved PNG(s) instead.")
            for fg in figs:
                plt.close(fg)
    else:
        print(f"Backend '{backend}' cannot open interactive windows; opening saved PNG(s) instead.")
        for fg in figs:
            plt.close(fg)

    for p in pngs:
        if p.is_file():
            open_file(p)


if __name__ == "__main__":
    main()