import csv
import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.widgets import Button, Slider, RadioButtons, TextBox

try:
    import nibabel as nib
    has_nib = True
except Exception:
    has_nib = False

post_dir = "postprocessed_eval"
prob_dir = "raw_ensemble_eval/probs"
sum_json = "raw_ensemble_eval/summary.json"
img_roots = [
    "resuuu_cache/test_fast",
    "resuuu_cache/test",
    "test_fast",
    "resuuu_cache/fast",
    "resuuu_cache",
]
gt_roots = [
    "resuuu_cache/test_fast",
    "resuuu_cache/test",
    "test_fast",
    "resuuu_cache/fast",
    "test_labels",
]

seg_cols = {
    1: (0.22, 0.74, 0.97),
    2: (0.13, 0.77, 0.37),
    3: (0.96, 0.25, 0.37),
}
dif_cols = {
    1: (0.15, 0.95, 0.35),
    2: (1.00, 0.22, 0.22),
    3: (1.00, 0.82, 0.15),
}
lbl_names = {0: "BG", 1: "NCR", 2: "ED", 3: "ET"}
mod_names = ["T1n", "T1c", "T2w", "T2f"]
mod_map = {"T2f": 3, "T1c": 1, "T2w": 2, "T1n": 0, "None": -1}
axis_map = {"Axial": 0, "Coronal": 1, "Sagittal": 2}

def strip_id(p):
    nm = os.path.basename(p)
    for s in (".nii.gz", ".nii", ".npz", ".npy"):
        if nm.endswith(s):
            nm = nm[: -len(s)]
            break
    for s in ("_img", "_image", "_seg", "_mask", "_label", "_labels", "_gt", "_x", "_y"):
        if nm.endswith(s):
            nm = nm[: -len(s)]
            break
    return nm

def load_arr(p, is_seg=False):
    if p.endswith(".npy"):
        arr = np.load(p)
    elif p.endswith(".npz"):
        with np.load(p, allow_pickle=True) as z:
            keys = list(z.keys())
            pick = None
            pref = ("seg", "mask", "label", "labels", "gt", "y") if is_seg else ("img", "image", "x", "data")
            for a in pref:
                for k in keys:
                    if k.lower() == a:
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
    elif has_nib and (p.endswith(".nii") or p.endswith(".nii.gz")):
        arr = np.asarray(nib.load(p).dataobj)
    else:
        raise ValueError("Unsupported file: " + p)
    if is_seg:
        return np.asarray(arr, dtype=np.uint8)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[-1] == 4 and arr.shape[0] != 4:
        arr = np.moveaxis(arr, -1, 0)
    return arr

def load_npz_gt(p):
    if not p.endswith(".npz"):
        return None
    with np.load(p) as z:
        for nm in ("seg", "mask", "label", "labels", "gt", "y"):
            for k in z.files:
                if k.lower() == nm:
                    return np.asarray(z[k], dtype=np.uint8)
    return None

def get_npz_meta(p):
    m = {}
    if not p.endswith(".npz"):
        return m
    with np.load(p, allow_pickle=True) as z:
        for k in z.files:
            a = z[k]
            if a.ndim == 0:
                m[k] = a.item()
            elif a.size <= 16:
                m[k] = a.tolist()
    return m

def parse_box(val, ps, fs):
    if val is None:
        return None
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    if isinstance(val, str):
        for ch in "()[]{},:":
            val = val.replace(ch, " ")
        nums = []
        for t in val.split():
            try:
                nums.append(int(t))
            except ValueError:
                return None
        val = nums
    a = np.asarray(val)
    if a.size != 6:
        return None
    try:
        a = a.astype(int)
    except Exception:
        return None
    pst = tuple(int(x) for x in ps)
    if a.shape == (3, 2):
        cands = [(a[:, 0], a[:, 1]), (a[:, 0], a[:, 1] + 1)]
    elif a.shape == (2, 3):
        cands = [(a[0], a[1]), (a[0], a[1] + 1)]
    else:
        f = a.ravel()
        l1, h1 = f[[0, 2, 4]], f[[1, 3, 5]]
        l2, h2 = f[:3], f[3:]
        cands = [(l1, h1), (l1, h1 + 1), (l2, h2), (l2, h2 + 1)]
    for lo, hi in cands:
        if np.any(lo < 0) or np.any(hi > np.asarray(fs)):
            continue
        if tuple(int(x) for x in (hi - lo)) == pst:
            return (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))
    return None

def find_box(d, ps, fs):
    if not isinstance(d, dict):
        return None
    for k in ("bbox", "crop_bbox", "crop_box", "brain_bbox", "slices", "box", "coords", "roi_bbox"):
        if k in d:
            sl = parse_box(d[k], ps, fs)
            if sl is not None:
                return sl
    for ax in (("z", "y", "x"), ("d", "h", "w"), ("i", "j", "k")):
        k0 = [a + "0" for a in ax]
        k1 = [a + "1" for a in ax]
        if all(k in d for k in k0 + k1):
            try:
                sl = parse_box([int(d[a]) for a in k0] + [int(d[a]) for a in k1], ps, fs)
                if sl is not None:
                    return sl
            except Exception:
                pass
    for k in ("bbox_min", "crop_min", "offset", "origin", "crop_offset"):
        if k in d:
            try:
                lo = np.asarray(d[k], dtype=int).ravel()
                if lo.shape == (3,):
                    sl = parse_box(np.concatenate([lo, lo + np.asarray(ps, dtype=int)]), ps, fs)
                    if sl is not None:
                        return sl
            except Exception:
                pass
    for v in d.values():
        if isinstance(v, dict):
            sl = find_box(v, ps, fs)
            if sl is not None:
                return sl
    return None

def load_metas(roots):
    out = {}
    seen = set()
    for r in roots:
        if not os.path.isdir(r):
            continue
        for fn in ("manifest.json", "meta.json", "index.json", "manifest.csv", "cases.csv"):
            for p in glob.glob(os.path.join(r, "**", fn), recursive=True):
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

def find_files(roots, is_seg=False):
    found = {}
    for r in roots:
        if not os.path.isdir(r):
            continue
        rl = os.path.basename(os.path.normpath(r)).lower()
        r_gt = ("label" in rl) or ("mask" in rl) or (rl in ("gt", "seg", "segs"))
        for ext in ("*.npy", "*.npz", "*.nii.gz", "*.nii"):
            for p in sorted(glob.glob(os.path.join(r, "**", ext), recursive=True)):
                rel = os.path.relpath(p, r).replace("\\", "/").lower()
                if "probs" in rel.split("/"):
                    continue
                base = os.path.basename(p).lower()
                m_name = any(t in base for t in ("_seg", "_mask", "_label", "_gt", "_y."))
                dirs = rel.split("/")[:-1]
                in_gt = r_gt or any(d in ("seg", "segs", "label", "labels", "mask", "masks", "gt") for d in dirs)
                is_m = m_name or in_gt
                if is_seg and not is_m:
                    continue
                if (not is_seg) and is_m:
                    continue
                cid = strip_id(p)
                if cid not in found:
                    found[cid] = p
    return found

def load_csv_map(p):
    out = {}
    if not os.path.isfile(p):
        return out
    with open(p, "r", newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("case_id")
            if cid is not None:
                out[str(cid)] = row
    return out

def get_thrs():
    for p in (os.path.join(post_dir, "config_used.json"), sum_json):
        if os.path.isfile(p):
            with open(p, "r") as f:
                s = json.load(f)
            return (
                float(s.get("thr_wt", 0.5)),
                float(s.get("thr_tc", 0.5)),
                float(s.get("thr_et", 0.5)),
            )
    return 0.5, 0.5, 0.5

def norm_img(img):
    res = np.zeros_like(img, dtype=np.float32)
    bm = np.any(np.abs(img) > 1e-5, axis=0)
    if not np.any(bm):
        bm = np.ones(img.shape[1:], dtype=bool)
    for i in range(4):
        v = img[i][bm]
        lo, hi = np.percentile(v, [1.0, 99.5])
        if hi <= lo:
            hi = lo + 1.0
        res[i] = np.clip((img[i] - lo) / (hi - lo), 0.0, 1.0)
    return res

def mix_rgb(bg, lab, cols, alpha=0.55):
    if bg is None:
        rgb = np.zeros((*lab.shape, 3), dtype=np.float32)
        for k, c in cols.items():
            rgb[lab == k] = c
        return rgb
    rgb = np.stack([bg, bg, bg], axis=-1).astype(np.float32)
    for k, c in cols.items():
        m = lab == k
        if np.any(m):
            rgb[m] = (1.0 - alpha) * rgb[m] + alpha * np.array(c, dtype=np.float32)
    return np.clip(rgb, 0.0, 1.0)

def get_trans_text(raw, post):
    items = []
    for a in (0, 1, 2, 3):
        for b in (0, 1, 2, 3):
            if a != b:
                n = int(np.count_nonzero((raw == a) & (post == b)))
                if n > 0:
                    items.append(f"{lbl_names[a]}->{lbl_names[b]}:{n}")
    return ", ".join(items) if items else "none"

def fmt_num(row, k, nd=2):
    if not row or k not in row or row[k] == "":
        return "-"
    try:
        return f"{float(row[k]):.{nd}f}"
    except Exception:
        return str(row[k])

def main():
    tw, tt, te = get_thrs()
    img_map = find_files(img_roots, False)
    gt_map = find_files(gt_roots, True)
    prob_map = {strip_id(p): p for p in sorted(glob.glob(os.path.join(prob_dir, "*.npz")))}
    post_map = {strip_id(p): p for p in sorted(glob.glob(os.path.join(post_dir, "masks", "*.npz")))}
    metas = load_metas(img_roots + gt_roots + [prob_dir])

    raw_csv = load_csv_map(os.path.join(post_dir, "stages", "0_raw_per_case_metrics.csv"))
    post_csv = load_csv_map(os.path.join(post_dir, "per_case_metrics.csv"))
    valve_csv = load_csv_map(os.path.join(post_dir, "audit_valves.csv"))

    ids = sorted(set(post_map) & set(prob_map) & set(img_map))
    if not ids:
        raise FileNotFoundError("No matching cases across postprocessed_eval/masks, probs, and images")

    cache = {}

    def get_case(cid):
        if cid in cache:
            return cache[cid]
        ip = img_map[cid]
        pp = prob_map[cid]
        mp = post_map[cid]
        gp = gt_map.get(cid)

        img = load_arr(ip, False)
        isp = tuple(int(x) for x in img.shape[1:])
        with np.load(pp) as z:
            pw = np.asarray(z["p_wt"], dtype=np.float32)
            pt = np.asarray(z["p_tc"], dtype=np.float32)
            pe = np.asarray(z["p_et"], dtype=np.float32)

        srcs = [get_npz_meta(pp), get_npz_meta(ip)]
        if cid in metas:
            srcs.append(metas[cid])

        if pw.shape != isp:
            sl = None
            for m in srcs:
                sl = find_box(m, pw.shape, isp)
                if sl is not None:
                    break
            if sl is not None:
                w2 = np.zeros(isp, dtype=np.float32)
                t2 = np.zeros(isp, dtype=np.float32)
                e2 = np.zeros(isp, dtype=np.float32)
                w2[sl] = pw
                t2[sl] = pt
                e2[sl] = pe
                pw, pt, pe = w2, t2, e2

        wt = pw >= tw
        tc = (pt >= tt) & wt
        et = (pe >= te) & tc
        raw = np.zeros(pw.shape, dtype=np.uint8)
        raw[wt] = 2
        raw[tc] = 1
        raw[et] = 3

        post = load_arr(mp, True)
        gt = load_arr(gp, True) if gp is not None else load_npz_gt(ip)

        if post.shape != isp:
            sl = None
            for m in srcs:
                sl = find_box(m, isp, post.shape)
                if sl is not None:
                    break
            if sl is not None:
                img2 = np.zeros((4,) + post.shape, dtype=np.float32)
                raw2 = np.zeros(post.shape, dtype=np.uint8)
                img2[:, sl[0], sl[1], sl[2]] = img
                raw2[sl] = raw
                img = img2
                raw = raw2
        if gt is not None and gt.shape != post.shape:
            sl = None
            for m in srcs:
                sl = find_box(m, post.shape, gt.shape)
                if sl is not None:
                    break
            if sl is not None:
                gt = gt[sl]
            else:
                gt = None

        dif = np.zeros(post.shape, dtype=np.uint8)
        if raw.shape == post.shape:
            dif[(raw == 0) & (post > 0)] = 1
            dif[(raw > 0) & (post == 0)] = 2
            dif[(raw > 0) & (post > 0) & (raw != post)] = 3
            n_add = int(np.count_nonzero(dif == 1))
            n_rem = int(np.count_nonzero(dif == 2))
            n_rel = int(np.count_nonzero(dif == 3))
            t_txt = get_trans_text(raw, post)
        else:
            n_add = n_rem = n_rel = 0
            t_txt = f"shape mismatch: raw {raw.shape} vs post {post.shape}"

        d = {
            "img": norm_img(img),
            "gt": gt,
            "raw": raw,
            "post": post,
            "dif": dif,
            "n_add": n_add,
            "n_rem": n_rem,
            "n_rel": n_rel,
            "chg": n_add + n_rem + n_rel,
            "trans": t_txt,
        }
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
        cache[cid] = d
        return d

    def best_slice(d, ax_i):
        other = tuple(i for i in (0, 1, 2) if i != ax_i)
        if d["chg"] > 0:
            cnt = np.sum(d["dif"] > 0, axis=other)
            if np.max(cnt) > 0:
                return int(np.argmax(cnt))
        if d["gt"] is not None:
            cnt = np.sum(d["gt"] > 0, axis=other)
            if np.max(cnt) > 0:
                return int(np.argmax(cnt))
        cnt = np.sum(d["raw"] > 0, axis=other)
        if np.max(cnt) > 0:
            return int(np.argmax(cnt))
        return d["post"].shape[ax_i] // 2

    st = {"i": 0, "ax": "Axial", "bg": "T2f", "busy": False}

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 8.8), facecolor="#111318")
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("Post-Processing Viewer")
    plt.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.145, wspace=0.05, hspace=0.16)

    ims = []
    blank2d = np.zeros((16, 16), dtype=np.float32)
    blank3d = np.zeros((16, 16, 3), dtype=np.float32)
    for r in range(2):
        for c in range(4):
            ax = axes[r, c]
            ax.set_facecolor("#111318")
            if r == 0:
                im = ax.imshow(blank2d, cmap="gray", vmin=0.0, vmax=1.0)
                ax.set_title(mod_names[c], color="#e5e7eb", fontsize=10, fontweight="bold")
            else:
                im = ax.imshow(blank3d)
                ax.set_title("", color="#e5e7eb", fontsize=10, fontweight="bold")
            ax.axis("off")
            ims.append(im)

    no_gt_txt = axes[1, 0].text(
        0.5, 0.5, "No GT", color="#94a3b8", ha="center", va="center",
        transform=axes[1, 0].transAxes, fontsize=12, visible=False,
    )

    hdr = fig.text(
        0.02, 0.865, "", color="#e5e7eb", family="monospace",
        fontsize=8.6, va="center", ha="left", linespacing=1.4,
    )

    handles = [
        Patch(color=seg_cols[1], label="NCR (1)"),
        Patch(color=seg_cols[2], label="ED (2)"),
        Patch(color=seg_cols[3], label="ET (3)"),
        Patch(color=dif_cols[1], label="Added"),
        Patch(color=dif_cols[2], label="Removed"),
        Patch(color=dif_cols[3], label="Relabeled"),
    ]
    fig.legend(
        handles=handles, loc="lower left", ncol=6, frameon=False,
        labelcolor="#e5e7eb", fontsize=8.5, bbox_to_anchor=(0.02, 0.008),
    )

    ax_prev = fig.add_axes([0.02, 0.935, 0.06, 0.036])
    ax_next = fig.add_axes([0.088, 0.935, 0.06, 0.036])
    ax_pchg = fig.add_axes([0.156, 0.935, 0.075, 0.036])
    ax_nchg = fig.add_axes([0.239, 0.935, 0.075, 0.036])
    ax_maxd = fig.add_axes([0.322, 0.935, 0.075, 0.036])
    ax_mid = fig.add_axes([0.405, 0.935, 0.055, 0.036])
    ax_tb = fig.add_axes([0.525, 0.935, 0.16, 0.036])
    ax_msg = fig.text(0.70, 0.953, "Keys: Left/Right=slice  Up/Down=case", color="#94a3b8", fontsize=8.5, va="center")

    b_prev = Button(ax_prev, "Prev", color="#1f2937", hovercolor="#374151")
    b_next = Button(ax_next, "Next", color="#1f2937", hovercolor="#374151")
    b_pchg = Button(ax_pchg, "Prev Chg", color="#1f2937", hovercolor="#374151")
    b_nchg = Button(ax_nchg, "Next Chg", color="#1f2937", hovercolor="#374151")
    b_maxd = Button(ax_maxd, "Max Chg", color="#1f2937", hovercolor="#374151")
    b_mid = Button(ax_mid, "Mid", color="#1f2937", hovercolor="#374151")
    for b in (b_prev, b_next, b_pchg, b_nchg, b_maxd, b_mid):
        b.label.set_color("#e5e7eb")
        b.label.set_fontsize(8.5)

    tb_go = TextBox(ax_tb, "Jump: ", initial="", color="#1f2937", hovercolor="#374151")
    tb_go.label.set_color("#e5e7eb")
    tb_go.label.set_fontsize(8.5)
    tb_go.text_disp.set_color("#e5e7eb")
    tb_go.text_disp.set_fontsize(8.5)

    ax_sl = fig.add_axes([0.075, 0.075, 0.57, 0.028], facecolor="#1f2937")
    sl_z = Slider(ax_sl, "Slice", 0, 1, valinit=0, valstep=1, color="#38bdf8")
    sl_z.label.set_color("#e5e7eb")
    sl_z.label.set_fontsize(9)
    sl_z.valtext.set_color("#e5e7eb")
    sl_z.valtext.set_fontsize(9)

    ax_view = fig.add_axes([0.695, 0.015, 0.11, 0.105], facecolor="#111318")
    ax_view.set_title("View", color="#94a3b8", fontsize=8, pad=2)
    rb_ax = RadioButtons(ax_view, ("Axial", "Coronal", "Sagittal"), active=0)
    for t in rb_ax.labels:
        t.set_color("#e5e7eb")
        t.set_fontsize(8)

    ax_bg = fig.add_axes([0.825, 0.015, 0.15, 0.105], facecolor="#111318")
    ax_bg.set_title("Background", color="#94a3b8", fontsize=8, pad=2)
    rb_bg = RadioButtons(ax_bg, ("T2f", "T1c", "T2w", "T1n", "None"), active=0)
    for t in rb_bg.labels:
        t.set_color("#e5e7eb")
        t.set_fontsize(8)

    def put_img(idx, ax, arr):
        im = ims[idx]
        im.set_data(arr)
        h, w = arr.shape[:2]
        im.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(h - 0.5, -0.5)

    def draw():
        cid = ids[st["i"]]
        d = get_case(cid)
        ax_i = axis_map[st["ax"]]
        s = int(np.clip(int(round(sl_z.val)), 0, d["post"].shape[ax_i] - 1))
        bg_i = mod_map[st["bg"]]

        img_s = [np.take(d["img"][k], s, axis=ax_i) for k in range(4)]
        gt_s = np.take(d["gt"], s, axis=ax_i) if d["gt"] is not None else None
        raw_s = np.take(d["raw"], s, axis=ax_i)
        post_s = np.take(d["post"], s, axis=ax_i)
        dif_s = np.take(d["dif"], s, axis=ax_i)
        bg_s = img_s[bg_i] if bg_i >= 0 else None

        s_add = int(np.count_nonzero(dif_s == 1))
        s_rem = int(np.count_nonzero(dif_s == 2))
        s_rel = int(np.count_nonzero(dif_s == 3))

        for k in range(4):
            put_img(k, axes[0, k], img_s[k])

        if gt_s is not None:
            put_img(4, axes[1, 0], mix_rgb(bg_s, gt_s, seg_cols, 0.55))
            no_gt_txt.set_visible(False)
            axes[1, 0].set_title(f"GT Mask (vox={int(np.count_nonzero(gt_s>0))})", color="#e5e7eb", fontsize=10, fontweight="bold")
        else:
            put_img(4, axes[1, 0], np.zeros((*raw_s.shape, 3), dtype=np.float32))
            no_gt_txt.set_visible(True)
            axes[1, 0].set_title("GT Mask", color="#e5e7eb", fontsize=10, fontweight="bold")

        put_img(5, axes[1, 1], mix_rgb(bg_s, raw_s, seg_cols, 0.55))
        axes[1, 1].set_title(f"Raw Output (vox={int(np.count_nonzero(raw_s>0))})", color="#e5e7eb", fontsize=10, fontweight="bold")

        put_img(6, axes[1, 2], mix_rgb(bg_s, post_s, seg_cols, 0.55))
        axes[1, 2].set_title(f"Post-Processed (vox={int(np.count_nonzero(post_s>0))})", color="#e5e7eb", fontsize=10, fontweight="bold")

        put_img(7, axes[1, 3], mix_rgb(bg_s, dif_s, dif_cols, 0.85))
        axes[1, 3].set_title(f"PP Changes (+{s_add} -{s_rem} ~{s_rel})", color="#e5e7eb", fontsize=10, fontweight="bold")

        rr = raw_csv.get(cid, {})
        pr = post_csv.get(cid, {})
        vr = valve_csv.get(cid, {})
        d85 = "-"
        try:
            if rr and pr:
                d85 = f"{float(pr['pts_85']) - float(rr['pts_85']):+.2f}"
        except Exception:
            pass

        vtxt = ""
        if vr:
            vtxt = (
                f" | supp={vr.get('n_suppressed',0)} promo={vr.get('n_promoted',0)}"
                f" fb={vr.get('fallback_no_trusted',0)} underseg={vr.get('underseg_flag',0)}"
                f" resc={vr.get('rescued_c',0)}({vr.get('rescued_v',0)}v)"
            )

        line1 = f"[{st['i']+1}/{len(ids)}] {cid} | {st['ax']} slice {s}/{d['post'].shape[ax_i]-1} | thr=({tw:.2f},{tt:.2f},{te:.2f})"
        line2 = (
            f"pts_85: {fmt_num(rr,'pts_85')} -> {fmt_num(pr,'pts_85')} ({d85})"
            f" | WT {fmt_num(rr,'wt_dice',3)}->{fmt_num(pr,'wt_dice',3)}"
            f" | TC {fmt_num(rr,'tc_dice',3)}->{fmt_num(pr,'tc_dice',3)}"
            f" | ET {fmt_num(rr,'et_dice',3)}->{fmt_num(pr,'et_dice',3)}"
            f" | FP_c {fmt_num(rr,'fp_wt_comps',0)}->{fmt_num(pr,'fp_wt_comps',0)}"
            f" ({fmt_num(rr,'fp_vol_cm3',3)}->{fmt_num(pr,'fp_vol_cm3',3)} cm3){vtxt}"
        )
        line3 = (
            f"3D chg: +{d['n_add']} added, -{d['n_rem']} removed, ~{d['n_rel']} relabeled"
            f" | slice chg: +{s_add}, -{s_rem}, ~{s_rel}"
            f" | transitions: {d['trans']}"
        )
        hdr.set_text(line1 + "\n" + line2 + "\n" + line3)
        fig.canvas.draw_idle()

    def load_idx(ni, pick_best=True):
        st["i"] = ni % len(ids)
        d = get_case(ids[st["i"]])
        ax_i = axis_map[st["ax"]]
        mx = max(1, d["post"].shape[ax_i] - 1)
        sv = best_slice(d, ax_i) if pick_best else int(np.clip(int(round(sl_z.val)), 0, mx))
        st["busy"] = True
        sl_z.valmax = mx
        sl_z.ax.set_xlim(0, mx)
        sl_z.set_val(sv)
        st["busy"] = False
        draw()

    def go_chg(step):
        n = len(ids)
        for k in range(1, n):
            j = (st["i"] + k * step) % n
            if get_case(ids[j])["chg"] > 0:
                load_idx(j, True)
                return
        draw()

    def go_maxd(event):
        d = get_case(ids[st["i"]])
        ax_i = axis_map[st["ax"]]
        st["busy"] = True
        sl_z.set_val(best_slice(d, ax_i))
        st["busy"] = False
        draw()

    def go_mid(event):
        d = get_case(ids[st["i"]])
        ax_i = axis_map[st["ax"]]
        st["busy"] = True
        sl_z.set_val(d["post"].shape[ax_i] // 2)
        st["busy"] = False
        draw()

    def on_jump(txt):
        q = txt.strip()
        if not q:
            return
        if q.isdigit():
            idx = max(1, min(len(ids), int(q))) - 1
            ax_msg.set_text("Keys: Left/Right=slice  Up/Down=case")
            load_idx(idx, True)
            return
        ql = q.lower()
        for k, cid in enumerate(ids):
            if ql in cid.lower():
                ax_msg.set_text("Keys: Left/Right=slice  Up/Down=case")
                load_idx(k, True)
                return
        ax_msg.set_text(f"No match: {q}")
        fig.canvas.draw_idle()

    def on_sl(val):
        if st["busy"]:
            return
        draw()

    def on_view(val):
        st["ax"] = val
        load_idx(st["i"], True)

    def on_bg(val):
        st["bg"] = val
        draw()

    def on_key(event):
        if getattr(tb_go, "capturekeystrokes", False):
            return
        if event.key == "right":
            sl_z.set_val(min(sl_z.valmax, int(round(sl_z.val)) + 1))
        elif event.key == "left":
            sl_z.set_val(max(0, int(round(sl_z.val)) - 1))
        elif event.key in ("up", "["):
            load_idx(st["i"] - 1, True)
        elif event.key in ("down", "]"):
            load_idx(st["i"] + 1, True)

    b_prev.on_clicked(lambda e: load_idx(st["i"] - 1, True))
    b_next.on_clicked(lambda e: load_idx(st["i"] + 1, True))
    b_pchg.on_clicked(lambda e: go_chg(-1))
    b_nchg.on_clicked(lambda e: go_chg(1))
    b_maxd.on_clicked(go_maxd)
    b_mid.on_clicked(go_mid)
    tb_go.on_submit(on_jump)
    sl_z.on_changed(on_sl)
    rb_ax.on_clicked(on_view)
    rb_bg.on_clicked(on_bg)
    fig.canvas.mpl_connect("key_press_event", on_key)

    load_idx(0, True)
    plt.show()

if __name__ == "__main__":
    main()