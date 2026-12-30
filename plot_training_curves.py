import json
import math
import os
import re
import sys
import matplotlib

root = "."
if len(sys.argv) > 1:
    root = sys.argv[1]

out_png = "training_curves.png"
if len(sys.argv) > 2:
    out_png = sys.argv[2]

show_plot = False
if not show_plot:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

skip_dirs = {
    ".git", ".venv", "venv", "env", "__pycache__", "node_modules",
    ".vscode", ".idea", ".ipynb_checkpoints", "wandb",
}
skip_files = {
    "config.json", "config_used.json", "summary.json", "manifest.json",
    "meta.json", "index.json", "settings.json", "launch.json", "tasks.json",
    "package.json", "tsconfig.json", "dataset.json", "splits.json",
    "splits_final.json", "plans.json", "eval.json", "leaderboard.json",
}
generic_dirs = {
    ".", "", "logs", "log", "history", "histories", "train", "training",
    "runs", "run", "outputs", "output", "checkpoints", "checkpoint", "ckpt",
    "ckpts", "metrics", "results", "result", "eval", "json", "data",
    "models", "model", "exp", "experiments", "artifacts", "saved",
}
bad_name_parts = {"config", "manifest", "settings", "launch", "tasks"}

tr_keys = [
    "train_loss", "tr_loss", "trn_loss", "loss_train", "train_total_loss",
    "total_train_loss", "avg_train_loss", "train_loss_mean", "epoch_loss",
    "train_obj", "loss", "total_loss",
]
val_prio = [
    "val_combo", "combo_score", "val_combo_score", "combo",
    "val_pts_85", "pts_85", "val_pts", "pts", "val_score", "score",
    "val_mean_dice", "mean_dice", "val_dice_mean", "dice_mean",
    "val_dice", "val_dsc", "dice", "dsc",
    "val_tc_dice", "tc_dice", "val_dice_tc", "dice_tc",
    "val_wt_dice", "wt_dice", "val_dice_wt", "dice_wt",
    "val_et_dice", "et_dice", "val_dice_et", "dice_et",
    "val_acc", "val_accuracy", "val_f1", "val_iou",
    "val_loss", "valid_loss", "validation_loss", "loss_val",
    "val_mean_hd95", "mean_hd95", "val_hd95", "hd95",
]
ep_keys = ["epoch", "epochs", "ep", "epoch_idx"]
val_ep_keys = ["val_epoch", "val_epochs", "eval_epoch", "eval_epochs"]

sub_groups = [
    ("WT", ["val_wt_dice", "wt_dice", "val_dice_wt", "dice_wt", "wt"]),
    ("TC", ["val_tc_dice", "tc_dice", "val_dice_tc", "dice_tc", "tc"]),
    ("ET", ["val_et_dice", "et_dice", "val_dice_et", "dice_et", "et"]),
]
hd_keys = ["val_mean_hd95", "mean_hd95", "val_hd95", "hd95"]
vloss_keys = ["val_loss", "valid_loss", "validation_loss", "loss_val"]

colors = [
    "#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed",
    "#0891b2", "#db2777", "#65a30d", "#ea580c", "#4f46e5",
    "#0d9488", "#be123c",
]

def to_num(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        if math.isfinite(f):
            return f
        return None
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return None
        try:
            f = float(s)
            if math.isfinite(f):
                return f
        except ValueError:
            return None
    return None

def is_low_better(k):
    kl = k.lower()
    if "loss" in kl or "hd" in kl or "err" in kl or "mae" in kl or "mse" in kl or "fp" in kl:
        return True
    return False

def clean_key(k):
    return str(k).strip().lower().replace("-", "_").replace(" ", "_")

def flat_one(d):
    out = {}
    for k, v in d.items():
        ck = clean_key(k)
        if isinstance(v, dict):
            has_num = False
            for sv in v.values():
                if to_num(sv) is not None or isinstance(sv, list):
                    has_num = True
                    break
            if has_num:
                for sk, sv in v.items():
                    out[ck + "_" + clean_key(sk)] = sv
                continue
        out[ck] = v
    return out

def from_list_of_dicts(items):
    rows = []
    for x in items:
        if isinstance(x, dict):
            rows.append(flat_one(x))
    if len(rows) < 2:
        return {}
    cols = {}
    keys = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    for k in keys:
        vals = []
        good = 0
        for r in rows:
            n = to_num(r.get(k))
            vals.append(n)
            if n is not None:
                good += 1
        if good >= 2:
            cols[k] = vals
    return cols

def from_dict_of_lists(d):
    cols = {}
    fd = flat_one(d)
    for k, v in fd.items():
        if isinstance(v, list) and len(v) >= 2:
            vals = []
            good = 0
            for x in v:
                n = to_num(x)
                vals.append(n)
                if n is not None:
                    good += 1
            if good >= 2:
                cols[k] = vals
    return cols

def from_epoch_dict(d):
    nums = []
    for k, v in d.items():
        if isinstance(v, dict) and str(k).strip().isdigit():
            nums.append((int(str(k).strip()), v))
    if len(nums) < 2:
        return {}
    nums.sort(key=lambda pair: pair[0])
    items = []
    for ep, rec in nums:
        row = {"epoch": ep}
        for rk, rv in rec.items():
            row[rk] = rv
        items.append(row)
    return from_list_of_dicts(items)

def get_meta(obj):
    meta = {}
    if not isinstance(obj, dict):
        return meta
    for k in ("model", "arch", "architecture", "stage", "name", "exp_name", "experiment", "fold", "fold_id"):
        if k in obj and not isinstance(obj[k], (list, dict)):
            meta[k] = obj[k]
    if isinstance(obj.get("config"), dict):
        for k in ("model", "arch", "stage", "fold"):
            if k in obj["config"] and k not in meta and not isinstance(obj["config"][k], (list, dict)):
                meta[k] = obj["config"][k]
    return meta

def extract_cols(obj):
    if isinstance(obj, list):
        return from_list_of_dicts(obj), {}
    if not isinstance(obj, dict):
        return {}, {}
    meta = get_meta(obj)
    for k in ("history", "logs", "log", "records", "epochs", "metrics", "train_history", "curve", "curves"):
        if k in obj:
            sub = obj[k]
            if isinstance(sub, list):
                c = from_list_of_dicts(sub)
                if c:
                    return c, meta
            elif isinstance(sub, dict):
                c = from_dict_of_lists(sub)
                if c:
                    return c, meta
                c = from_epoch_dict(sub)
                if c:
                    return c, meta
    c = from_dict_of_lists(obj)
    if c:
        return c, meta
    c = from_epoch_dict(obj)
    if c:
        return c, meta
    for k, sub in obj.items():
        if isinstance(sub, list):
            c = from_list_of_dicts(sub)
            if c:
                return c, meta
        elif isinstance(sub, dict):
            c = from_dict_of_lists(sub)
            if c:
                return c, meta
            c = from_epoch_dict(sub)
            if c:
                return c, meta
    return {}, meta

def pick_key(cols, prefs):
    for p in prefs:
        if p in cols:
            return p
    return None

def pick_tr_key(cols):
    k = pick_key(cols, tr_keys)
    if k is not None:
        return k
    for ck in cols.keys():
        if "loss" in ck and ("train" in ck or "tr_" in ck or ck.startswith("trn")):
            return ck
    return None

def pick_val_key(cols):
    k = pick_key(cols, val_prio)
    if k is not None:
        return k
    best = None
    for ck in cols.keys():
        if ck in ep_keys or ck in val_ep_keys or "lr" == ck or ck.endswith("_lr"):
            continue
        if ("val" in ck or "valid" in ck) and not is_low_better(ck):
            return ck
        if ("val" in ck or "valid" in ck) and best is None:
            best = ck
    return best

def pair_xy(cols, key, ep_hint=None):
    if key is None or key not in cols:
        return [], []
    ys = cols[key]
    xs = None
    if ep_hint is not None and ep_hint in cols and len(cols[ep_hint]) == len(ys):
        xs = cols[ep_hint]
    if xs is None:
        ek = pick_key(cols, ep_keys)
        if ek is not None and len(cols[ek]) == len(ys):
            xs = cols[ek]
    px = []
    py = []
    for i in range(len(ys)):
        y = ys[i]
        if y is None:
            continue
        if xs is not None and xs[i] is not None:
            x = xs[i]
        else:
            x = float(i + 1)
        px.append(x)
        py.append(y)
    if len(px) < 2:
        return [], []
    pairs = sorted(zip(px, py), key=lambda p: p[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]

def find_fold(rel_path, meta):
    low = rel_path.replace("\\", "/").lower()
    m = re.search(r"(?<![a-z0-9])(?:fold|fld)[_\-\s]?(\d+)(?![0-9])", low)
    if m:
        return int(m.group(1)), f"fold{int(m.group(1))}"
    m = re.search(r"(?<![a-z0-9])f[_\-]?(\d)(?![0-9a-z])", low)
    if m:
        return int(m.group(1)), f"fold{int(m.group(1))}"
    if "fold" in meta:
        n = to_num(meta["fold"])
        if n is not None:
            return int(n), f"fold{int(n)}"
    if "fold_id" in meta:
        n = to_num(meta["fold_id"])
        if n is not None:
            return int(n), f"fold{int(n)}"
    return 999, "fold?"

def strip_noise(txt):
    t = txt.lower()
    t = re.sub(r"\.json$", "", t)
    t = re.sub(r"(?<![a-z0-9])(?:fold|fld)[_\-\s]?\d+(?![0-9])", "_", t)
    t = re.sub(r"(?<![a-z0-9])f[_\-]?\d(?![0-9a-z])", "_", t)
    for w in (
        "train_history", "training_history", "train_log", "training_log",
        "history", "hist", "metrics", "metric", "logs", "log",
        "training", "train", "summary", "stats", "curve", "curves",
        "results", "result", "progress", "record", "records",
    ):
        t = re.sub(r"(?<![a-z0-9])" + w + r"(?![a-z0-9])", "_", t)
    t = re.sub(r"[_\-\s]+", "_", t).strip("_")
    return t

def find_model(rel_path, meta):
    parts = rel_path.replace("\\", "/").split("/")
    dirs = parts[:-1]
    base = parts[-1]
    kept = []
    for d in dirs:
        dl = d.lower()
        if dl in generic_dirs:
            continue
        if re.fullmatch(r"(?:fold|fld|f)[_\-]?\d+", dl):
            continue
        cd = strip_noise(d)
        if cd:
            kept.append(cd)
    cb = strip_noise(base)
    if cb and (not kept or cb not in kept[-1]):
        kept.append(cb)
    if kept:
        if len(kept) > 2:
            kept = kept[-2:]
        return " / ".join(kept)
    for k in ("exp_name", "name", "stage", "model", "arch", "architecture"):
        if k in meta and str(meta[k]).strip():
            return str(meta[k]).strip()
    return "model"

def scan_files(base_dir):
    found = []
    base_abs = os.path.abspath(base_dir)
    for cur, dirs, files in os.walk(base_abs):
        dirs[:] = sorted([d for d in dirs if d not in skip_dirs and not d.startswith(".")])
        for fn in sorted(files):
            fl = fn.lower()
            if not fl.endswith(".json"):
                continue
            if fl in skip_files:
                continue
            if any(b in fl for b in bad_name_parts):
                continue
            fp = os.path.join(cur, fn)
            try:
                if os.path.getsize(fp) > 50 * 1024 * 1024:
                    continue
                with open(fp, "r", encoding="utf-8") as f:
                    obj = json.load(f)
            except Exception:
                continue
            cols, meta = extract_cols(obj)
            if not cols:
                continue
            tk = pick_tr_key(cols)
            vk = pick_val_key(cols)
            if tk is None and vk is None:
                continue
            tx, ty = pair_xy(cols, tk)
            ve_hint = pick_key(cols, val_ep_keys)
            vx, vy = pair_xy(cols, vk, ve_hint)
            if not ty and not vy:
                continue
            rel = os.path.relpath(fp, base_abs)
            fnum, fname = find_fold(rel, meta)
            mname = find_model(rel, meta)
            subs = {}
            for sname, skeys in sub_groups:
                sk = pick_key(cols, skeys)
                if sk is not None:
                    sx, sy = pair_xy(cols, sk, ve_hint)
                    if sy:
                        subs[sname] = (sx, sy)
            hd_k = pick_key(cols, hd_keys)
            hd_xy = pair_xy(cols, hd_k, ve_hint) if hd_k is not None else ([], [])
            vl_k = pick_key(cols, vloss_keys)
            vl_xy = pair_xy(cols, vl_k, ve_hint) if vl_k is not None else ([], [])
            found.append({
                "path": fp,
                "rel": rel,
                "model": mname,
                "fold_num": fnum,
                "fold": fname,
                "cols": cols,
                "tr_key": tk,
                "tr_xy": (tx, ty),
                "val_key": vk,
                "val_xy": (vx, vy),
                "ve_hint": ve_hint,
                "subs": subs,
                "hd_key": hd_k,
                "hd_xy": hd_xy,
                "vl_key": vl_k,
                "vl_xy": vl_xy,
            })
    return found

def avg_curves(series_list):
    buckets = {}
    for xs, ys in series_list:
        for x, y in zip(xs, ys):
            rx = round(float(x), 4)
            if rx not in buckets:
                buckets[rx] = []
            buckets[rx].append(float(y))
    mx = []
    my = []
    ms = []
    for k in sorted(buckets.keys()):
        vs = buckets[k]
        if len(vs) >= 2:
            m = sum(vs) / len(vs)
            var = sum((v - m) ** 2 for v in vs) / len(vs)
            mx.append(k)
            my.append(m)
            ms.append(math.sqrt(var))
    return mx, my, ms

def pick_group_val_key(items):
    counts = {}
    for it in items:
        for p in val_prio:
            if p in it["cols"]:
                counts[p] = counts.get(p, 0) + 1
    if not counts:
        for it in items:
            if it["val_key"]:
                counts[it["val_key"]] = counts.get(it["val_key"], 0) + 1
    if not counts:
        return None
    best_cnt = max(counts.values())
    for p in val_prio:
        if counts.get(p, 0) == best_cnt:
            return p
    return max(counts.keys(), key=lambda k: counts[k])

def make_plot(items, save_path):
    groups = {}
    for it in items:
        m = it["model"]
        if m not in groups:
            groups[m] = []
        groups[m].append(it)

    mnames = sorted(groups.keys())
    has_sub_any = False
    for m in mnames:
        for it in groups[m]:
            if len(it["subs"]) >= 2 or it["hd_xy"][1] or (it["vl_xy"][1] and it["val_key"] != it["vl_key"]):
                has_sub_any = True
                break

    ncols = 3 if has_sub_any else 2
    add_ov = len(mnames) > 1
    nrows = len(mnames) + (1 if add_ov else 0)

    fig_w = 5.6 * ncols + 2.2
    fig_h = 3.55 * nrows + 0.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False, facecolor="#ffffff")

    ov_tr = {}
    ov_val = {}

    for r, m in enumerate(mnames):
        g = sorted(groups[m], key=lambda x: (x["fold_num"], x["rel"]))
        g_vk = pick_group_val_key(g)
        low_b = is_low_better(g_vk) if g_vk else False

        ax_tr = axes[r, 0]
        ax_vl = axes[r, 1]
        for ax in axes[r]:
            ax.set_facecolor("#fafafa")
            ax.grid(True, linestyle="--", linewidth=0.6, color="#d1d5db", alpha=0.8)
            ax.tick_params(labelsize=8.5, colors="#374151")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        tr_list = []
        vl_list = []
        leg_handles = []
        leg_labels = []
        tr_label_name = "train_loss"
        seen_fold = {}

        for idx, it in enumerate(g):
            col = colors[idx % len(colors)]
            fl = it["fold"]
            if fl in seen_fold:
                seen_fold[fl] += 1
                fl = f"{fl}_{seen_fold[fl]}"
            else:
                seen_fold[fl] = 1

            tx, ty = it["tr_xy"]
            line_h = None
            if ty:
                if it["tr_key"]:
                    tr_label_name = it["tr_key"]
                ln, = ax_tr.plot(tx, ty, color=col, linewidth=1.35, alpha=0.72)
                line_h = ln
                tr_list.append((tx, ty))

            vx, vy = pair_xy(it["cols"], g_vk, it["ve_hint"]) if g_vk else ([], [])
            if not vy and g_vk is None:
                vx, vy = it["val_xy"]
            best_txt = ""
            if vy:
                ln2, = ax_vl.plot(vx, vy, color=col, linewidth=1.45, alpha=0.78)
                if line_h is None:
                    line_h = ln2
                bi = min(range(len(vy)), key=lambda i: vy[i]) if low_b else max(range(len(vy)), key=lambda i: vy[i])
                ax_vl.scatter([vx[bi]], [vy[bi]], color=col, s=26, zorder=4, edgecolors="#ffffff", linewidths=0.6)
                best_txt = f" ({vy[bi]:.4f} @ e{int(round(vx[bi]))})"
                vl_list.append((vx, vy))

            if line_h is not None:
                leg_handles.append(line_h)
                leg_labels.append(fl + best_txt)

        if len(tr_list) >= 2:
            mx, my, ms = avg_curves(tr_list)
            if mx:
                ax_tr.plot(mx, my, color="#111827", linewidth=2.2, label="mean")
                ov_tr[m] = (mx, my, ms)
        elif len(tr_list) == 1:
            ov_tr[m] = (tr_list[0][0], tr_list[0][1], [0.0] * len(tr_list[0][0]))

        if len(vl_list) >= 2:
            mx, my, ms = avg_curves(vl_list)
            if mx:
                ax_vl.plot(mx, my, color="#111827", linewidth=2.2, label="mean")
                ov_val[m] = (g_vk or "val", mx, my, ms)
        elif len(vl_list) == 1:
            ov_val[m] = (g_vk or "val", vl_list[0][0], vl_list[0][1], [0.0] * len(vl_list[0][0]))

        ax_tr.set_title(f"{m} - Train Loss ({len(tr_list)} folds)", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
        ax_tr.set_xlabel("Epoch", fontsize=9, color="#374151")
        ax_tr.set_ylabel(tr_label_name, fontsize=9, color="#374151")

        vl_title = g_vk if g_vk else "val metric"
        ax_vl.set_title(f"{m} - Val {vl_title} ({len(vl_list)} folds)", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
        ax_vl.set_xlabel("Epoch", fontsize=9, color="#374151")
        ax_vl.set_ylabel(vl_title, fontsize=9, color="#374151")

        if ncols == 3:
            ax_ex = axes[r, 2]
            has_multi_sub = any(len(it["subs"]) >= 2 for it in g)
            sub_col_map = {"WT": "#16a34a", "TC": "#2563eb", "ET": "#dc2626"}
            plotted_sub = 0
            if has_multi_sub:
                for sname, _ in sub_groups:
                    slist = [it["subs"][sname] for it in g if sname in it["subs"]]
                    if not slist:
                        continue
                    if len(slist) >= 2:
                        sx, sy, ss = avg_curves(slist)
                    else:
                        sx, sy = slist[0]
                        ss = [0.0] * len(sx)
                    if sx:
                        ax_ex.plot(sx, sy, color=sub_col_map[sname], linewidth=1.9, label=f"{sname} ({sy[-1]:.3f})")
                        if len(slist) >= 2:
                            lo = [a - b for a, b in zip(sy, ss)]
                            hi = [a + b for a, b in zip(sy, ss)]
                            ax_ex.fill_between(sx, lo, hi, color=sub_col_map[sname], alpha=0.12)
                        plotted_sub += 1
            if plotted_sub > 0:
                ax_ex.set_title(f"{m} - Mean Val WT / TC / ET", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
                ax_ex.set_xlabel("Epoch", fontsize=9, color="#374151")
                ax_ex.set_ylabel("Dice", fontsize=9, color="#374151")
                ax_ex.legend(loc="best", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb")
            else:
                vl_extra = [it["vl_xy"] for it in g if it["vl_xy"][1] and g_vk != it["vl_key"]]
                hd_extra = [it["hd_xy"] for it in g if it["hd_xy"][1]]
                if vl_extra:
                    for idx, (vx2, vy2) in enumerate(vl_extra):
                        ax_ex.plot(vx2, vy2, color=colors[idx % len(colors)], linewidth=1.35, alpha=0.72)
                    if len(vl_extra) >= 2:
                        mx, my, _ = avg_curves(vl_extra)
                        if mx:
                            ax_ex.plot(mx, my, color="#111827", linewidth=2.1)
                    ax_ex.set_title(f"{m} - Val Loss ({len(vl_extra)} folds)", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
                    ax_ex.set_xlabel("Epoch", fontsize=9, color="#374151")
                    ax_ex.set_ylabel("val_loss", fontsize=9, color="#374151")
                elif hd_extra:
                    for idx, (hx, hy) in enumerate(hd_extra):
                        ax_ex.plot(hx, hy, color=colors[idx % len(colors)], linewidth=1.35, alpha=0.72)
                    if len(hd_extra) >= 2:
                        mx, my, _ = avg_curves(hd_extra)
                        if mx:
                            ax_ex.plot(mx, my, color="#111827", linewidth=2.1)
                    ax_ex.set_title(f"{m} - Val HD95 ({len(hd_extra)} folds)", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
                    ax_ex.set_xlabel("Epoch", fontsize=9, color="#374151")
                    ax_ex.set_ylabel("HD95", fontsize=9, color="#374151")
                else:
                    ax_ex.text(0.5, 0.5, "No extra metric", ha="center", va="center", color="#9ca3af", fontsize=9.5, transform=ax_ex.transAxes)
                    ax_ex.set_xticks([])
                    ax_ex.set_yticks([])

        if leg_handles:
            leg_ax = axes[r, ncols - 1]
            leg_ax.legend(
                leg_handles, leg_labels, loc="upper left", bbox_to_anchor=(1.03, 1.0),
                fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db",
                title="Folds (best)", title_fontsize=8.3,
            )

    if add_ov:
        rr = nrows - 1
        ax_ot = axes[rr, 0]
        ax_ov = axes[rr, 1]
        for ax in axes[rr]:
            ax.set_facecolor("#fafafa")
            ax.grid(True, linestyle="--", linewidth=0.6, color="#d1d5db", alpha=0.8)
            ax.tick_params(labelsize=8.5, colors="#374151")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)

        for idx, m in enumerate(mnames):
            col = colors[idx % len(colors)]
            if m in ov_tr:
                mx, my, ms = ov_tr[m]
                ax_ot.plot(mx, my, color=col, linewidth=2.0, label=m)
        ax_ot.set_title("All Models - Mean Train Loss", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
        ax_ot.set_xlabel("Epoch", fontsize=9, color="#374151")
        ax_ot.set_ylabel("Loss", fontsize=9, color="#374151")
        if ov_tr:
            ax_ot.legend(loc="best", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")

        mk_cnt = {}
        for m, tup in ov_val.items():
            mk_cnt[tup[0]] = mk_cnt.get(tup[0], 0) + 1
        main_mk = max(mk_cnt.keys(), key=lambda k: mk_cnt[k]) if mk_cnt else None
        low_ov = is_low_better(main_mk) if main_mk else False

        for idx, m in enumerate(mnames):
            col = colors[idx % len(colors)]
            if m in ov_val and ov_val[m][0] == main_mk:
                _, mx, my, ms = ov_val[m]
                bv = min(my) if low_ov else max(my)
                ax_ov.plot(mx, my, color=col, linewidth=2.0, label=f"{m} ({bv:.4f})")
        ax_ov.set_title(f"Model Comparison - Mean Val {main_mk or ''}", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
        ax_ov.set_xlabel("Epoch", fontsize=9, color="#374151")
        ax_ov.set_ylabel(main_mk or "val", fontsize=9, color="#374151")
        ax_ov.legend(loc="best", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")

        if ncols == 3:
            ax_ob = axes[rr, 2]
            other_mks = [k for k in sorted(mk_cnt.keys()) if k != main_mk]
            if other_mks:
                omk = other_mks[0]
                low_o = is_low_better(omk)
                for idx, m in enumerate(mnames):
                    if m in ov_val and ov_val[m][0] == omk:
                        _, mx, my, ms = ov_val[m]
                        bv = min(my) if low_o else max(my)
                        ax_ob.plot(mx, my, color=colors[idx % len(colors)], linewidth=2.0, label=f"{m} ({bv:.4f})")
                ax_ob.set_title(f"Other Val Metric - Mean {omk}", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
                ax_ob.set_xlabel("Epoch", fontsize=9, color="#374151")
                ax_ob.set_ylabel(omk, fontsize=9, color="#374151")
                ax_ob.legend(loc="best", fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#d1d5db")
            else:
                labels = []
                vals = []
                bcols = []
                for idx, m in enumerate(mnames):
                    if m in ov_val and ov_val[m][0] == main_mk:
                        my = ov_val[m][2]
                        bv = min(my) if low_ov else max(my)
                        labels.append(m)
                        vals.append(bv)
                        bcols.append(colors[idx % len(colors)])
                if labels:
                    y_pos = list(range(len(labels)))
                    ax_ob.barh(y_pos, vals, color=bcols, alpha=0.85, height=0.58)
                    ax_ob.set_yticks(y_pos)
                    ax_ob.set_yticklabels(labels, fontsize=8.3)
                    ax_ob.invert_yaxis()
                    span = max(vals) - min(vals) if len(vals) > 1 else max(abs(vals[0]), 0.1)
                    pad = max(span * 0.22, 0.01)
                    if not low_ov:
                        ax_ob.set_xlim(max(0.0, min(vals) - pad * 1.4), max(vals) + pad)
                    else:
                        ax_ob.set_xlim(0.0, max(vals) + pad)
                    for yp, v in zip(y_pos, vals):
                        ax_ob.text(v, yp, f" {v:.4f}", va="center", ha="left", fontsize=8, color="#111827")
                    ax_ob.set_title(f"Best Mean Val {main_mk}", fontsize=10.5, fontweight="bold", color="#111827", pad=7)
                    ax_ob.set_xlabel(main_mk, fontsize=9, color="#374151")
                else:
                    ax_ob.axis("off")

    fig.suptitle(
        f"Training Loss & Validation Performance ({len(mnames)} model(s), {len(items)} fold log(s))",
        fontsize=13.5, fontweight="bold", color="#111827", y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 0.99, 0.98])
    out_dir = os.path.dirname(os.path.abspath(save_path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight", facecolor="#ffffff")
    if show_plot:
        plt.show()
    plt.close(fig)

def main():
    items = scan_files(root)
    if not items:
        print("No training history JSON files found under:", os.path.abspath(root))
        return
    print(f"Found {len(items)} training JSON file(s) under {os.path.abspath(root)}:")
    items_sorted = sorted(items, key=lambda x: (x["model"], x["fold_num"], x["rel"]))
    for it in items_sorted:
        ep_n = max(len(it["tr_xy"][1]), len(it["val_xy"][1]))
        btxt = "-"
        if it["val_xy"][1] and it["val_key"]:
            vy = it["val_xy"][1]
            vx = it["val_xy"][0]
            bi = min(range(len(vy)), key=lambda i: vy[i]) if is_low_better(it["val_key"]) else max(range(len(vy)), key=lambda i: vy[i])
            btxt = f"{it['val_key']}={vy[bi]:.4f}@e{int(round(vx[bi]))}"
        print(f"  [{it['model']} | {it['fold']}] pts={ep_n:3d} tr={it['tr_key'] or '-'} best={btxt}  <- {it['rel']}")
    make_plot(items_sorted, out_png)
    print("Saved plot to:", os.path.abspath(out_png))

if __name__ == "__main__":
    main()
