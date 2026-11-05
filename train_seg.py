"""UMUD segmentation trainer: 5-fold U-Nets for the aponeurosis and fascicle masks (recipe informed by DL_Track_US).

Trains K-fold U-Nets for one mask kind (apo = aponeuroses, fasc = fascicles) on the de-duplicated competition masks,
writes per-fold weights, out-of-fold probability maps for every training image (for the geometry gate later) and,
after all folds, test-set probability maps on the detected B-mode crop with flip + multi-scale TTA, averaged over the
fold models. Memory-frugal: bf16 autocast, batch 8 at 512x768 (~10 GB). Process name is set by the launcher.

    python train_seg.py --kind apo  --encoder resnet34        --epochs 40 --out runs/apo_r34
    python train_seg.py --kind fasc --encoder resnext50_32x4d --epochs 30 --out runs/fasc_rx50
    python train_seg.py --kind fasc --encoder resnet34 --dry-run      # CPU: dedup, cache 8 pairs, one batch, exit
Outputs: <out>/fold{k}.pt, <out>/oof/<image_basename>.png (uint8 prob at cache size 640x960),
         <out>/test/<image_id>.png (uint8 prob on the B-mode crop), <out>/crops.csv, <out>/log.txt
"""
import argparse
import csv

try:  # process name rule: every job on this box shows as tissues-ml-run-graph
    import setproctitle
    setproctitle.setproctitle("tissues-ml-run-graph")
except ImportError:
    pass
import glob
import hashlib
import json
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
SPLIT_SEED = 42
CACHE_H, CACHE_W = 640, 960

# ----------------------------------------------------------------------------- device scale / B-mode crop
_RIGHT_TICK_FOV = {7: (142, 91, 1058), 8: (163, 91, 1037), 9: (211, 91, 989), 10: (249, 91, 951), 11: (282, 91, 918),
                   12: (308, 91, 892), 13: (331, 91, 869), 14: (349, 91, 851), 15: (142, 91, 1058)}


@dataclass
class Scale:
    px_per_mm: float
    l: int
    t: int
    r: int
    b: int
    family: str


def _col(a, x):
    c = a[:, x]
    return c.mean(axis=-1) if c.ndim == 2 else c.astype(float)


def detect_scale(a, suffix):
    """Per-device tick-mark rules (after AmbrosM's public 'UMUD Quick and Dirty' parser); falls back to the full frame."""
    h, w = a.shape[:2]
    suffix = suffix.lower().lstrip(".")
    rgb = a if a.ndim == 3 else np.repeat(a[..., None], 3, axis=2)
    try:
        if suffix == "png":  # Philips Lumify
            c6, c9 = _col(rgb, 6), _col(rgb, 9)
            first = int(np.argmax(c6 > 50))
            sec_minor = 150 + int(np.argmax(c6[150:] > 50))
            sec_major = 150 + int(np.argmax(c9[150:] > 50))
            last = h - 1 - int(np.argmax(c6[::-1] > 50))
            px_cm = float(sec_major - first) if (sec_major - first) < 3 * (sec_minor - first) else float(sec_minor - first)
            hw = w // 2
            w2 = int(np.argmin(rgb[:, hw:].sum(axis=(0, 2))))
            return Scale(px_cm / 10, hw - w2, first, hw + w2, last, "lumify_png")
        if (h, w) == (800, 1200):
            if (rgb[87, 1147:1157] == 175).all() or rgb[87, 1147:1157].mean() > 150:
                col = _col(rgb, 1150)
                first = int(np.argmax(col > 50))
                sec = first + 20 + int(np.argmax(col[first + 20:] > 50))
                last = h - 1 - int(np.argmax(col[::-1] > 50))
                n = int(round((last - first) / max(sec - first, 1)))
                px_cm = (last - first) / n * 2 if n <= 14 else (last - first) / 3
                l, t, r = _RIGHT_TICK_FOV.get(n, (142, 91, 1058))
                return Scale(px_cm / 10, l, t, r, last, f"juniper_right_{n}")
            if (rgb[42, 67:74, 0] > 115).all():
                return Scale((783 - 42) / 50, 171, 42, 1029, 798, "left_ticks_800")
        if (h, w) == (644, 1088):
            return Scale(630.5 / 50, 140, 0, 947, 643, "telemed_644")
        if h in (512, 513):
            return Scale((442 - 53) / 50, 0, 0, w, h - 10, "h512")
        if h == 853:
            g = a if a.ndim == 2 else a.mean(axis=-1)
            if g[-5, 44] == 170 and g[-5, 879] == 170:
                return Scale((879 - 44) / 50, 0, 0, w, h, "gray853_b")
            return Scale((934 - 100) / 50, 0, 0, w, h, "gray853_a")
    except Exception:
        pass
    return Scale(14.82, 0, 0, w, h, "unknown")


# ----------------------------------------------------------------------------- data
def read_gray(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    return a


def list_pairs(kind, dedupe=True):
    imgs = sorted(glob.glob(str(DATA / f"{kind}_imgs_v1" / "*" / "*.tif")))
    out, seen = [], set()
    for p in imgs:
        m = p.replace(f"{kind}_imgs_v1", f"{kind}_masks_v1").replace(f"{kind}_images", f"{kind}_masks")
        if not os.path.exists(m):
            continue
        if dedupe:
            key = hashlib.md5(open(p, "rb").read()).hexdigest() + hashlib.md5(open(m, "rb").read()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
        out.append((p, m))
    return out


def load_cache(pairs):
    X, Y = [], []
    for ip, mp in pairs:
        g, m = read_gray(ip), read_gray(mp)
        m = cv2.resize(m, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
        if (m > 127).mean() > 0.5:  # aponeurosis masks are stored inverted
            m = 255 - m
        X.append(cv2.resize(g, (CACHE_W, CACHE_H), interpolation=cv2.INTER_AREA))
        Y.append((cv2.resize(m, (CACHE_W, CACHE_H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8))
    return X, Y


def letterbox(img, h, w, interp=cv2.INTER_AREA):
    ih, iw = img.shape[:2]
    s = min(h / ih, w / iw)
    nh, nw = max(1, int(round(ih * s))), max(1, int(round(iw * s)))
    r = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((h, w), dtype=img.dtype)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out, (y0, x0, nh, nw)


def unletterbox(p, meta, ih, iw):
    y0, x0, nh, nw = meta
    return cv2.resize(p[y0:y0 + nh, x0:x0 + nw], (iw, ih), interpolation=cv2.INTER_LINEAR)


class SegDS(torch.utils.data.Dataset):
    def __init__(self, X, Y, idx, train, h, w):
        self.X, self.Y, self.idx, self.train, self.h, self.w = X, Y, idx, train, h, w

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x, y = self.X[self.idx[i]], self.Y[self.idx[i]]
        if self.train:
            H, W = x.shape
            if random.random() < 0.7:  # random crop: covers the test-time B-mode crops
                sc = random.uniform(0.55, 1.0)
                ch, cw = int(H * random.uniform(sc, 1.0)), int(W * sc)
                y0, x0 = random.randint(0, H - ch), random.randint(0, W - cw)
                x, y = x[y0:y0 + ch, x0:x0 + cw], y[y0:y0 + ch, x0:x0 + cw]
            if random.random() < 0.5:
                x, y = x[:, ::-1], y[:, ::-1]
            if random.random() < 0.3:
                ang = random.uniform(-8, 8)
                M = cv2.getRotationMatrix2D((x.shape[1] / 2, x.shape[0] / 2), ang, 1.0)
                x = cv2.warpAffine(np.ascontiguousarray(x), M, (x.shape[1], x.shape[0]), flags=cv2.INTER_LINEAR)
                y = cv2.warpAffine(np.ascontiguousarray(y), M, (y.shape[1], y.shape[0]), flags=cv2.INTER_NEAREST)
            x = x.astype(np.float32)
            x = 255 * (x / 255) ** random.uniform(0.7, 1.4)
            x = x * random.uniform(0.75, 1.25) + random.uniform(-20, 20)
            if random.random() < 0.3:
                x = x + np.random.randn(*x.shape) * random.uniform(2, 10)
            if random.random() < 0.2:
                x = cv2.GaussianBlur(x, (0, 0), random.uniform(0.5, 1.5))
            x = np.clip(x, 0, 255).astype(np.uint8)
        x, _ = letterbox(np.ascontiguousarray(x), self.h, self.w)
        y, _ = letterbox(np.ascontiguousarray(y), self.h, self.w, interp=cv2.INTER_NEAREST)
        xt = torch.from_numpy(x).float().div(255).sub(0.45).div(0.225)[None].repeat(3, 1, 1)
        return xt, torch.from_numpy(y).float()[None]


# ----------------------------------------------------------------------------- model / loss
def make_model(encoder, weights="imagenet"):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder, encoder_weights=weights, in_channels=3, classes=1)


def dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((2, 3)) + eps
    den = p.sum((2, 3)) + y.sum((2, 3)) + eps
    return 1 - (num / den).mean()


@torch.no_grad()
def predict(model, g, dev, h, w):
    """hflip TTA at network size h x w; returns a probability map at the input's resolution."""
    x, meta = letterbox(g, h, w)
    xt = torch.from_numpy(x).float().div(255).sub(0.45).div(0.225)[None, None].repeat(1, 3, 1, 1).to(dev)
    xt = torch.cat([xt, xt.flip(-1)])
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        p = torch.sigmoid(model(xt)).float()
    p = ((p[0] + p[1].flip(-1)) / 2)[0].cpu().numpy()
    return unletterbox(p, meta, *g.shape[:2])


@torch.no_grad()
def predict_ms(model, g, dev, h, w, scales=(0.875, 1.0, 1.125)):
    out = None
    for sc in scales:
        hh, ww = int(round(h * sc / 32)) * 32, int(round(w * sc / 32)) * 32
        p = predict(model, g, dev, hh, ww)
        out = p if out is None else out + p
    return out / len(scales)


# ----------------------------------------------------------------------------- training
def train_fold(args, X, Y, tr, va, k, dev, log):
    random.seed(args.seed + k); np.random.seed(args.seed + k); torch.manual_seed(args.seed + k)
    h, w = args.h, args.w
    dl = torch.utils.data.DataLoader(SegDS(X, Y, tr, True, h, w), batch_size=args.bs, shuffle=True,
                                     num_workers=args.workers, drop_last=True, pin_memory=True,
                                     persistent_workers=args.workers > 0)
    dv = torch.utils.data.DataLoader(SegDS(X, Y, va, False, h, w), batch_size=args.bs, num_workers=min(2, args.workers))
    model = make_model(args.encoder).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl), pct_start=0.1)
    pos_w = torch.tensor([3.0 if args.kind == "fasc" else 2.0], device=dev)
    best, t0, start_ep = -1.0, time.time(), 0
    ckpt = args.out / f"fold{k}.ckpt"
    if ckpt.exists():  # resume after a hard reset: model + optimiser + schedule + epoch
        st = torch.load(ckpt, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, start_ep = st["best"], st["epoch"] + 1
        log(f"[{args.kind}/{args.encoder}] fold {k} resumed from epoch {start_ep} (best {best:.4f})")
    for ep in range(start_ep, args.epochs):
        model.train()
        tl = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                lo = model(xb)
            lo = lo.float()
            loss = F.binary_cross_entropy_with_logits(lo, yb, pos_weight=pos_w) + dice_loss(lo, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tl += loss.item()
        model.eval()
        inter = union = 0.0
        with torch.no_grad():
            for xb, yb in dv:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    p = (torch.sigmoid(model(xb.to(dev))) > 0.5).float().cpu()
                inter += (p * yb).sum().item(); union += (p.sum() + yb.sum()).item()
        vd = 2 * inter / max(union, 1)
        log(f"[{args.kind}/{args.encoder}] fold {k} ep {ep + 1}/{args.epochs} loss {tl / len(dl):.4f} val_dice {vd:.4f} {time.time() - t0:.0f}s")
        if vd > best:
            best = vd
            torch.save(model.state_dict(), args.out / f"fold{k}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "best": best,
                    "epoch": ep}, ckpt)
    log(f"[{args.kind}/{args.encoder}] fold {k} best val_dice {best:.4f}")
    ckpt.unlink(missing_ok=True)
    model.load_state_dict(torch.load(args.out / f"fold{k}.pt", map_location=dev))
    model.eval()
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["apo", "fasc"])
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", default="", help="comma list; default all")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", default="512x768")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.h, args.w = (int(v) for v in args.size.split("x"))
    args.out = Path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "oof").mkdir(exist_ok=True)
    logf = open(args.out / "log.txt", "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    dev = "cuda" if torch.cuda.is_available() and not args.dry_run else "cpu"
    pairs = list_pairs(args.kind)
    log(f"[{args.kind}] {len(pairs)} de-duplicated pairs; encoder {args.encoder}; size {args.h}x{args.w}; dev {dev}")
    if args.dry_run:
        pairs = pairs[:8]
    t0 = time.time()
    X, Y = load_cache(pairs)
    log(f"[{args.kind}] cached {len(X)} in {time.time() - t0:.0f}s; mask positive mean {np.mean([y.mean() for y in Y]):.4f}")
    idx = np.random.RandomState(SPLIT_SEED).permutation(len(X))
    json.dump({"pairs": [os.path.basename(p) for p, _ in pairs], "perm": idx.tolist(), "folds": args.folds},
              open(args.out / "split.json", "w"))
    if args.dry_run:
        ds = SegDS(X, Y, list(range(len(X))), True, args.h, args.w)
        xb, yb = next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))
        model = make_model(args.encoder, None)
        with torch.no_grad():
            lo = model(xb)
        log(f"DRY RUN ok: batch {tuple(xb.shape)} labels {tuple(yb.shape)} pos {yb.mean():.4f} logits {tuple(lo.shape)}")
        return
    only = {int(v) for v in args.only_folds.split(",") if v}
    scores = {}
    for k in range(args.folds):
        if only and k not in only:
            continue
        if (args.out / f"fold{k}.pt").exists() and (args.out / f"fold{k}.done").exists():
            log(f"fold {k} already done, skipping")
            continue
        va = idx[k::args.folds]
        tr = np.array([i for i in idx if i not in set(va.tolist())])
        model, best = train_fold(args, X, Y, tr, va, k, dev, log)
        scores[k] = best
        for i in va:  # out-of-fold probability maps at cache size (for the geometry gate)
            p = predict(model, X[i], dev, args.h, args.w)
            cv2.imwrite(str(args.out / "oof" / (os.path.basename(pairs[i][0]).rsplit(".", 1)[0] + ".png")),
                        np.clip(p * 255, 0, 255).astype(np.uint8))
        (args.out / f"fold{k}.done").write_text(f"{best:.4f}\n")
        del model
        torch.cuda.empty_cache()
    if scores:
        log(f"[{args.kind}/{args.encoder}] fold val_dice: " + " ".join(f"{k}:{v:.4f}" for k, v in scores.items())
            + f" mean {np.mean(list(scores.values())):.4f}")
    if args.no_test:
        return
    # test maps: mean over available fold models, hflip + multi-scale TTA, on the B-mode crop
    models = []
    for k in range(args.folds):
        if (args.out / f"fold{k}.pt").exists():
            m = make_model(args.encoder, None)
            m.load_state_dict(torch.load(args.out / f"fold{k}.pt", map_location="cpu"))
            models.append(m.to(dev).eval())
    tdir = args.out / "test"
    tdir.mkdir(exist_ok=True)
    rows = []
    for f in sorted(glob.glob(str(DATA / "test_images_v2" / "*" / "IMG_*"))):
        name = os.path.basename(f)
        with Image.open(f) as im:
            a = np.asarray(im)
        sc = detect_scale(a, name.rsplit(".", 1)[-1])
        g = read_gray(f)[sc.t:sc.b, sc.l:sc.r]
        p = np.mean([predict_ms(m, g, dev, args.h, args.w) for m in models], axis=0)
        cv2.imwrite(str(tdir / f"{name}.png"), np.clip(p * 255, 0, 255).astype(np.uint8))
        rows.append((name, sc.px_per_mm, sc.l, sc.t, sc.r, sc.b, sc.family))
    with open(args.out / "crops.csv", "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["image_id", "px_per_mm", "l", "t", "r", "b", "family"]); wr.writerows(rows)
    log(f"[{args.kind}/{args.encoder}] test maps for {len(rows)} images from {len(models)} fold models -> {tdir}")


if __name__ == "__main__":
    main()
