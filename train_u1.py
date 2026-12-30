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


def pad_pair_to_min(img, seg, p):
    _, h, w, d = img.shape
    ph = max(0, p - h)
    pw = max(0, p - w)
    pd_ = max(0, p - d)
    if ph == 0 and pw == 0 and pd_ == 0:
        return img, seg
    pt, pb = ph // 2, ph - ph // 2
    pl, pr = pw // 2, pw - pw // 2
    pf, pk = pd_ // 2, pd_ - pd_ // 2
    img = np.pad(img, [(0, 0), (pt, pb), (pl, pr), (pf, pk)], mode="constant", constant_values=0)
    seg = np.pad(seg, [(pt, pb), (pl, pr), (pf, pk)], mode="constant", constant_values=0)
    return img, seg


class WTTrainDataset(Dataset):
    def __init__(self, records, patch_size=128, samples_per_case=2, fg_prob=0.70, ram_cache=False):
        self.records = records
        self.patch = patch_size
        self.samples_per_case = samples_per_case
        self.fg_prob = fg_prob
        self.ram_cache = ram_cache
        self.mem = {}
        self._rng = None
        if ram_cache:
            log(f"Preloading {len(records)} train volumes into system RAM...")
            for r in records:
                img = np.load(r["img_path"])
                seg = np.load(r["seg_path"])
                pts = np.load(r["wt_coords_path"])
                self.mem[r["id"]] = (img, seg, pts)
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
        seg = np.load(r["seg_path"], mmap_mode="r")
        pts = np.load(r["wt_coords_path"], mmap_mode="r")
        return img, seg, pts

    def _sample_origin(self, shape, pts):
        p = self.patch
        h, w, d = shape
        if pts.shape[0] > 0 and random.random() < self.fg_prob:
            c = pts[random.randint(0, pts.shape[0] - 1)]
            jx = random.randint(-p // 4, p // 4)
            jy = random.randint(-p // 4, p // 4)
            jz = random.randint(-p // 4, p // 4)
            x0 = int(c[0]) + jx - p // 2
            y0 = int(c[1]) + jy - p // 2
            z0 = int(c[2]) + jz - p // 2
            x0 = max(0, min(x0, h - p))
            y0 = max(0, min(y0, w - p))
            z0 = max(0, min(z0, d - p))
            return x0, y0, z0
        x0 = random.randint(0, max(0, h - p))
        y0 = random.randint(0, max(0, w - p))
        z0 = random.randint(0, max(0, d - p))
        return x0, y0, z0

    def __getitem__(self, idx):
        r = self.records[idx % len(self.records)]
        img, seg, pts = self._load(r)
        p = self.patch
        _, h, w, d = img.shape

        if h < p or w < p or d < p:
            ph = max(0, p - h)
            pw = max(0, p - w)
            pd_ = max(0, p - d)
            ox, oy, oz = ph // 2, pw // 2, pd_ // 2
            img_f, seg_u = pad_pair_to_min(np.asarray(img, dtype=np.float32), np.asarray(seg), p)
            if pts.shape[0] > 0:
                pts = np.asarray(pts) + np.array([ox, oy, oz], dtype=np.int16)
            x0, y0, z0 = self._sample_origin(seg_u.shape, pts)
            x_patch = img_f[:, x0 : x0 + p, y0 : y0 + p, z0 : z0 + p]
            y_patch = seg_u[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p] > 0
        else:
            x0, y0, z0 = self._sample_origin(seg.shape, pts)
            x_patch = np.array(img[:, x0 : x0 + p, y0 : y0 + p, z0 : z0 + p], dtype=np.float32, copy=True)
            y_patch = np.asarray(seg[x0 : x0 + p, y0 : y0 + p, z0 : z0 + p]) > 0

        for ax in (1, 2, 3):
            if random.random() < 0.5:
                x_patch = np.flip(x_patch, axis=ax)
                y_patch = np.flip(y_patch, axis=ax - 1)

        if random.random() < 0.5:
            k = random.randint(1, 3)
            x_patch = np.rot90(x_patch, k=k, axes=(1, 2))
            y_patch = np.rot90(y_patch, k=k, axes=(0, 1))

        x_patch = np.ascontiguousarray(x_patch, dtype=np.float32)
        y_patch = np.ascontiguousarray(y_patch, dtype=np.float32)

        if random.random() < 0.7:
            for c in range(4):
                nz = x_patch[c] != 0.0
                if np.any(nz):
                    sc = np.float32(random.uniform(0.90, 1.10))
                    sh = np.float32(random.uniform(-0.10, 0.10))
                    x_patch[c, nz] = x_patch[c, nz] * sc + sh

        if random.random() < 0.2:
            sigma = np.float32(random.uniform(0.01, 0.05))
            nz = np.any(x_patch != 0.0, axis=0)
            if np.any(nz):
                noise = self._get_rng().standard_normal(x_patch.shape, dtype=np.float32) * sigma
                x_patch[:, nz] += noise[:, nz]

        return torch.from_numpy(x_patch), torch.from_numpy(y_patch[None, ...])


def dice_bce_loss(logits, target):
    lg = logits.float()
    tgt = target.float()
    bce = F.binary_cross_entropy_with_logits(lg, tgt)
    probs = torch.sigmoid(lg)
    inter = (probs * tgt).sum(dim=(0, 2, 3, 4))
    denom = probs.sum(dim=(0, 2, 3, 4)) + tgt.sum(dim=(0, 2, 3, 4))
    has_fg = tgt.sum(dim=(0, 2, 3, 4)) > 0
    dice_per_c = (2.0 * inter + 1.0) / (denom + 1.0)
    fg_count = has_fg.sum()
    dice_mean = (dice_per_c * has_fg.to(lg.dtype)).sum() / fg_count.clamp_min(1).to(lg.dtype)
    dice_loss = 1.0 - dice_mean
    return torch.where(fg_count > 0, 0.5 * dice_loss + 0.5 * bce, bce)


def compute_total_loss(outputs, target, ds_weights=(0.5, 0.25, 0.125)):
    if not isinstance(outputs, tuple):
        return dice_bce_loss(outputs, target)
    main_out, ds_outs = outputs
    total = dice_bce_loss(main_out, target)
    w_sum = 1.0
    for i, d_out in enumerate(ds_outs):
        if i >= len(ds_weights):
            break
        w = ds_weights[i]
        t_ds = F.interpolate(target.float(), size=d_out.shape[2:], mode="area")
        total = total + w * dice_bce_loss(d_out, t_ds)
        w_sum += w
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


def compute_wt_metrics(prob, gt_wt, thresh=0.50):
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
    d_p2g = distance_transform_edt(~sg)[sp]
    d_g2p = distance_transform_edt(~sp)[sg]
    hd95 = float(max(np.percentile(d_p2g, 95), np.percentile(d_g2p, 95)))
    combo = 50.0 * dice + 50.0 * max(0.0, 1.0 - hd95 / HD95_MAX)
    return dice, rec, prec, hd95, combo


def evaluate_fold(model, val_records, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype, save_oof_dir=None):
    dices, recs, precs, hd95s, combos = [], [], [], [], []
    if save_oof_dir is not None:
        save_oof_dir.mkdir(parents=True, exist_ok=True)
    for r in val_records:
        img = np.load(r["img_path"])
        seg = np.load(r["seg_path"])
        gt_wt = seg > 0
        prob = predict_volume_sw(model, img, patch, overlap, sw_batch_size, n_tta, gwin, device, amp_dtype)
        d, rc, pr, hd, cb = compute_wt_metrics(prob, gt_wt, thresh=0.50)
        dices.append(d)
        recs.append(rc)
        precs.append(pr)
        hd95s.append(hd)
        combos.append(cb)
        if save_oof_dir is not None:
            np.save(save_oof_dir / f"{r['id']}.npy", prob.astype(np.float16))
    return {
        "dice": float(np.mean(dices)),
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


def train_one_fold(fold, train_records, val_records, args, ckpt_dir, oof_dir, device, amp_dtype):
    seed_everything(args.seed + fold)
    fold_ckpt_dir = ckpt_dir / "u1"
    fold_ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = fold_ckpt_dir / f"last_u1_fold{fold}.pt"
    best_path = fold_ckpt_dir / f"best_u1_fold{fold}.pt"
    hist_path = fold_ckpt_dir / f"history_u1_fold{fold}.json"

    model_cfg = {
        "in_ch": 4,
        "out_ch": 1,
        "chs": list(DEFAULT_CHS),
        "enc_blocks": list(DEFAULT_ENC_BLOCKS),
        "dec_blocks": list(DEFAULT_DEC_BLOCKS),
        "dropout": args.dropout,
        "deep_sup": True,
    }
    model = ResUNet3D(
        in_ch=4,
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
            model, val_records, args.patch, 0.50, args.sw_batch_size, args.oof_tta, gwin, device, amp_dtype, save_oof_dir=oof_dir
        )
        log(
            f"[OOF Fold {fold}] Combo={m['combo']:.3f} | Dice={m['dice']:.4f} | "
            f"Rec={m['recall']:.4f} | Prec={m['prec']:.4f} | HD95={m['hd95']:.2f}mm"
        )
        del model, gwin
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return m

    ds_tr = WTTrainDataset(
        train_records,
        patch_size=args.patch,
        samples_per_case=args.samples_per_case,
        fg_prob=args.fg_prob,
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
        best_hd95 = float(ck.get("best_hd95", HD95_MAX))
        history = ck.get("history", [])
        log(f"[Fold {fold}] Resumed from epoch {start_ep - 1} | BestCombo={best_combo:.3f} (Dice={best_dice:.4f})")
    else:
        log(
            f"[Fold {fold}] Start fresh | Params={n_params / 1e6:.2f}M | Train={len(train_records)} | "
            f"Val={len(val_records)} | Patch={args.patch}^3 | BS={args.batch_size}x{args.grad_accum} | "
            f"GradCkpt={not args.no_grad_ckpt} | AMP={amp_dtype}"
        )

    for ep in range(start_ep, args.epochs + 1):
        t_ep = time.time()
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        n_steps = 0

        for step, (xb, yb) in enumerate(dl_tr, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                outs = model(xb)
                loss = compute_total_loss(outs, yb) / float(args.grad_accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_acc = loss_acc + loss.detach().float() * float(args.grad_accum)
            n_steps += 1
            del xb, yb, outs, loss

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
                args.patch,
                args.val_overlap,
                args.sw_batch_size,
                1,
                gwin,
                device,
                amp_dtype,
                save_oof_dir=None,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            val_s = time.time() - t_val
            if val_metrics["combo"] > best_combo:
                best_combo = val_metrics["combo"]
                best_dice = val_metrics["dice"]
                best_hd95 = val_metrics["hd95"]
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": model_cfg,
                        "fold": fold,
                        "epoch": ep,
                        "best_combo": best_combo,
                        "best_dice": best_dice,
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
                f"Rec={val_metrics['recall']:.4f} Prec={val_metrics['prec']:.4f} "
                f"HD95={val_metrics['hd95']:.2f}mm VRAM={peak_gb:.2f}GB "
                f"train_s={train_s:.1f}s val_s={val_s:.1f}s{tag}"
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
                "epoch": ep,
                "best_combo": best_combo,
                "best_dice": best_dice,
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
            args.patch,
            0.50,
            args.sw_batch_size,
            args.oof_tta,
            gwin,
            device,
            amp_dtype,
            save_oof_dir=oof_dir,
        )
        with open(fold_ckpt_dir / f"oof_summary_fold{fold}.json", "w") as f:
            json.dump(oof_m, f, indent=2)
        log(
            f"[F{fold} DONE] Exported OOF (ov=0.50, tta={args.oof_tta}) -> {oof_dir} | "
            f"Combo={oof_m['combo']:.3f} Dice={oof_m['dice']:.4f} "
            f"Rec={oof_m['recall']:.4f} Prec={oof_m['prec']:.4f} HD95={oof_m['hd95']:.2f}mm"
        )

    del model, optimizer, scheduler, scaler, ds_tr, dl_tr, gwin
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return oof_m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default="resuuu_cache")
    parser.add_argument("--ckpt-dir", type=str, default="resuuu_ckpts")
    parser.add_argument("--oof-dir", type=str, default="resuuu_oof/u1")
    parser.add_argument("--fold", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--patch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--samples-per-case", type=int, default=2)
    parser.add_argument("--fg-prob", type=float, default=0.70)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-every", type=int, default=10)
    parser.add_argument("--val-tail", type=int, default=3)
    parser.add_argument("--val-overlap", type=float, default=0.25)
    parser.add_argument("--sw-batch-size", type=int, default=2)
    parser.add_argument("--oof-tta", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--mem-frac", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--ram-cache", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--oof-only", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cache_dir = Path(args.cache_dir) if Path(args.cache_dir).is_absolute() else base_dir / args.cache_dir
    ckpt_dir = Path(args.ckpt_dir) if Path(args.ckpt_dir).is_absolute() else base_dir / args.ckpt_dir
    oof_dir = Path(args.oof_dir) if Path(args.oof_dir).is_absolute() else base_dir / args.oof_dir

    manifest_path = cache_dir / "manifest.json"
    folds_path = cache_dir / "folds.csv"
    if not manifest_path.is_file() or not folds_path.is_file():
        raise FileNotFoundError(f"Missing cache manifest or folds in {cache_dir}. Run cache_resuuu.py first.")

    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    fdf = pd.read_csv(folds_path)
    fmap = {str(r["id"]).strip(): int(r["fold"]) for _, r in fdf.iterrows()}
    all_train = [r for r in manifest["train"] if r["id"] in fmap]
    all_folds = sorted({fmap[r["id"]] for r in all_train})

    if args.fold.lower() == "all":
        run_folds = all_folds
    else:
        run_folds = [int(x.strip()) for x in args.fold.split(",") if x.strip() != ""]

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

    results = {}
    for f in run_folds:
        tr = [r for r in all_train if fmap[r["id"]] != f]
        va = [r for r in all_train if fmap[r["id"]] == f]
        res = train_one_fold(f, tr, va, args, ckpt_dir, oof_dir, device, amp_dtype)
        if res is not None:
            results[f] = res

    if len(results) > 1:
        log("=== SUMMARY ===")
        for k in sorted(results.keys()):
            m = results[k]
            log(f"Fold {k}: Combo={m['combo']:.3f} Dice={m['dice']:.4f} Rec={m['recall']:.4f} Prec={m['prec']:.4f} HD95={m['hd95']:.2f}mm")
        mean_cb = np.mean([m["combo"] for m in results.values()])
        mean_dc = np.mean([m["dice"] for m in results.values()])
        mean_hd = np.mean([m["hd95"] for m in results.values()])
        log(f"MEAN  : Combo={mean_cb:.3f} Dice={mean_dc:.4f} HD95={mean_hd:.2f}mm")


if __name__ == "__main__":
    main()