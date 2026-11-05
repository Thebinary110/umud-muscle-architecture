"""Bridge train_seg.py run dirs to the repo's map layout (probs/<id>_<kind>.png + crops.csv [+ gt/<id>.png]).

  test: .venv/bin/python maps_bridge.py test --apo runs/apo_r34 --fasc runs/fasc_rx50 [runs/fasc_r34 ...] \
            --out work/maps/test/m1
        apo map copied from the apo run, fascicle map = mean of the fascicle runs' test maps, crops.csv from the apo run
        (asserted identical across runs). Ready for `python -m umud.predict features --probs <out>`.

  val:  .venv/bin/python maps_bridge.py val --kind fasc --apo runs/apo_r34 --fasc runs/fasc_rx50 [runs/fasc_r34 ...] \
            --out work/maps/val_fasc [--size 512x768]
        The repo's held-out split (seg.train_kind: RandomState(42) permutation, first max(20, len // 12) of the
        deduplicated pairs; my train_seg.py uses the same list_pairs + permutation). Writes
          <out>/<apo run name>/probs/<iid>_apo.png   apo maps = mean of the apo run's fold models, hflip+ms TTA, on
                                                     the detect_scale crop (full frame if no scale bar), like the test
                                                     (--kind apo: the run's out-of-fold map instead, no leakage)
          <out>/<apo run name>/gt/<iid>.png          the GT mask of --kind on the same crop (0/255)
          <out>/<apo run name>/crops.csv
          <out>/<fasc run name>/probs/<iid>_fasc.png the run's out-of-fold map (640x960 full frame) resized to the crop
        iid = f"{kind}_{stem}". Then (repo code, needs permission):
          python scripts/harness.py --set val_fasc --apo maps/val_fasc/apo_r34 --cand rx50=maps/val_fasc/fasc_rx50 ...
"""
import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_seg as ts  # noqa: E402  (my own trainer: list_pairs, detect_scale, read_gray, make_model, predict_ms)


def read_crops(d):
    with open(Path(d) / "crops.csv") as fh:
        return list(csv.reader(fh))


def write_crops(out, rows):
    with open(Path(out) / "crops.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "px_per_mm", "l", "t", "r", "b", "family"])
        w.writerows(rows)


def do_test(a):
    apo, fascs, out = Path(a.apo), [Path(f) for f in a.fasc], Path(a.out)
    crops = read_crops(apo)
    for f in fascs:
        if read_crops(f) != crops:
            sys.exit(f"crops.csv of {f} differs from {apo}")
    (out / "probs").mkdir(parents=True, exist_ok=True)
    n = 0
    for row in crops[1:]:
        iid = row[0]
        shutil.copyfile(apo / "test" / f"{iid}.png", out / "probs" / f"{iid}_apo.png")
        acc = None
        for f in fascs:
            x = cv2.imread(str(f / "test" / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
            if x is None:
                sys.exit(f"missing {f}/test/{iid}.png")
            x = x.astype(np.float32)
            acc = x if acc is None else acc + x
        cv2.imwrite(str(out / "probs" / f"{iid}_fasc.png"), np.clip(acc / len(fascs), 0, 255).astype(np.uint8))
        n += 1
    shutil.copyfile(apo / "crops.csv", out / "crops.csv")
    print(f"test: {n} ids, apo from {apo.name}, fasc = mean of {[f.name for f in fascs]} -> {out}")


def val_items(kind):
    pairs = ts.list_pairs(kind)
    idx = np.random.RandomState(ts.SPLIT_SEED).permutation(len(pairs))
    nval = max(20, len(pairs) // 12)
    return [pairs[i] for i in idx[:nval]]


def do_val(a):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    h, w = (int(v) for v in a.size.split("x"))
    apo, fascs, out = Path(a.apo), [Path(f) for f in a.fasc], Path(a.out)
    items = val_items(a.kind)
    print(f"val_{a.kind}: {len(items)} held-out pairs", flush=True)
    models = []
    for k in range(5):
        if (apo / f"fold{k}.pt").exists() and (apo / f"fold{k}.done").exists():
            m = ts.make_model(a.encoder, None)
            m.load_state_dict(torch.load(apo / f"fold{k}.pt", map_location="cpu"))
            models.append(m.to(dev).eval())
    if not models and a.kind != "apo":
        sys.exit("no finished apo fold models")
    adir = out / apo.name
    (adir / "probs").mkdir(parents=True, exist_ok=True)
    (adir / "gt").mkdir(exist_ok=True)
    for f in fascs:
        (out / f.name / "probs").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (ip, mp) in enumerate(items):
        stem = Path(ip).stem
        iid = f"{a.kind}_{stem}"
        full = ts.read_gray(ip)
        H, W = full.shape[:2]
        sc = ts.detect_scale(full, "tif")
        if sc.family == "unknown":
            l, t, r, b, fam = 0, 0, W, H, f"train_{W}x{H}"
        else:
            l, t, r, b, fam = sc.l, sc.t, sc.r, sc.b, sc.family
        rows.append((iid, sc.px_per_mm, l, t, r, b, fam))
        if a.kind == "apo":  # these images are in the apo training set: use the run's out-of-fold map
            o = cv2.imread(str(apo / "oof" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if o is None:
                sys.exit(f"missing OOF map {apo}/oof/{stem}.png")
            p = cv2.resize(o, (W, H), interpolation=cv2.INTER_LINEAR)[t:b, l:r].astype(np.float32) / 255
        else:
            g = full[t:b, l:r]
            p = np.mean([ts.predict_ms(m, g, dev, h, w) for m in models], axis=0)
        cv2.imwrite(str(adir / "probs" / f"{iid}_apo.png"), np.clip(p * 255, 0, 255).astype(np.uint8))
        if a.kind == "apo" and not fascs:  # harness val_apo reads the root dir's fascicle map: an empty one (MT only)
            cv2.imwrite(str(adir / "probs" / f"{iid}_fasc.png"), np.zeros((b - t, r - l), np.uint8))
        m = ts.read_gray(mp)
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        if (m > 127).mean() > 0.5:
            m = 255 - m
        cv2.imwrite(str(adir / "gt" / f"{iid}.png"), ((m[t:b, l:r] > 127) * 255).astype(np.uint8))
        for f in fascs:
            o = cv2.imread(str(f / "oof" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if o is None:
                sys.exit(f"missing OOF map {f}/oof/{stem}.png")
            o = cv2.resize(o, (W, H), interpolation=cv2.INTER_LINEAR)[t:b, l:r]
            cv2.imwrite(str(out / f.name / "probs" / f"{iid}_fasc.png"), o)
        if i % 25 == 0:
            print(f"{i}/{len(items)} {iid} {fam}", flush=True)
    write_crops(adir, rows)
    for f in fascs:
        write_crops(out / f.name, rows)
    print(f"val_{a.kind}: {len(rows)} ids; apo from {len(models)} fold models of {apo.name}; fasc OOF from "
          f"{[f.name for f in fascs]} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("test")
    a1.add_argument("--apo", required=True)
    a1.add_argument("--fasc", nargs="+", required=True)
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("val")
    a2.add_argument("--kind", default="fasc", choices=["apo", "fasc"])
    a2.add_argument("--apo", required=True)
    a2.add_argument("--encoder", default="resnet34")
    a2.add_argument("--fasc", nargs="*", default=[])
    a2.add_argument("--size", default="512x768")
    a2.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    (do_test if a.cmd == "test" else do_val)(a)


if __name__ == "__main__":
    try:
        import setproctitle
        setproctitle.setproctitle("tissues-ml-run-graph")
    except Exception:
        pass
    main()
