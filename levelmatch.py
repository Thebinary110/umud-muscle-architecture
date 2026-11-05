"""Level-matched pipeline swap for the current best blend (my own driver around the repo's blend_v2.py; it never runs
the repo code itself - it prints the exact blend command for each pass and measures the per-family level shifts).

  cmd     : .venv/bin/python levelmatch.py cmd --pipeline maps/test/m1/pipeline.csv --features maps/test/m1/features.csv \
                --out daily/out/m1_pass1.csv [--adjust maps/test/m1/adjust.json]
            -> prints `../.venv/bin/python scripts/blend_v2.py ...` (run it from umud/work): daily/state.json best_args
               with --pipeline/--features swapped and the per-family corrections of --adjust merged in
               (--fam-pa-final added, --fam-fl-scale multiplied, --fam-mt-offset added).
  measure : .venv/bin/python levelmatch.py measure --built daily/out/m1_pass1.csv --features maps/test/m1/features.csv \
                --adjust maps/test/m1/adjust.json [--best submissions/d31_combo.csv]
            -> per device family: median shift of the built CSV vs the best submission (PA deg, FL ratio, MT mm) and the
               within-family row spread; ACCUMULATES the corrections into --adjust (so pass 2 = cmd + measure again
               until the residual shifts are ~0).
  compare : .venv/bin/python levelmatch.py compare --pipeline maps/test/m1/pipeline.csv --features maps/test/m1/features.csv
            -> my pipeline vs the repo's pipeline_three.csv and vs the Vera reference: per-family medians and
               within-family correlations (the repo's member gate wants r(ours-vera, new-vera) >= 0.7).
All paths are relative to umud/work.
"""
import argparse
import json
import shlex
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent / "work"
FAMS = ["lumify_png", "juniper_right", "telemed_644", "left_ticks_800", "gray853", "h512"]
T = ("pa_deg", "fl_mm", "mt_mm")


def fam_of(features):
    f = pd.read_csv(WORK / features).set_index("image_id")["family"].astype(str)
    out = pd.Series("other", index=f.index)
    for p in FAMS:
        out[f.str.startswith(p)] = p
    return out


def best_args():
    return json.load(open(WORK / "daily/state.json"))["best_args"]


def do_cmd(a):
    toks = best_args()
    adj = json.load(open(WORK / a.adjust)) if a.adjust and (WORK / a.adjust).exists() else {}
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in ("--pipeline", "--features"):
            out += [t, a.pipeline if t == "--pipeline" else a.features]; i += 2; continue
        if t in ("--fam-pa-final", "--fam-fl-scale", "--fam-mt-offset"):
            fam, v = toks[i + 1], float(toks[i + 2])
            key = {"--fam-pa-final": "pa", "--fam-fl-scale": "fl", "--fam-mt-offset": "mt"}[t]
            c = adj.get(fam, {}).get(key)
            if c is not None:
                v = v * c if key == "fl" else v + c
                adj[fam]["_used_" + key] = True
            out += [t, fam, f"{v:.5f}"]; i += 3; continue
        out.append(t); i += 1
    for fam, d in adj.items():  # families that had no such flag yet
        for key, flag in (("pa", "--fam-pa-final"), ("fl", "--fam-fl-scale"), ("mt", "--fam-mt-offset")):
            if key in d and not d.get("_used_" + key):
                out += [flag, fam, f"{d[key]:.5f}"]
    if "--groups" not in out:  # daily/run.py adds the frozen inputs that state.json does not list
        out += ["--groups", "daily/inputs/test_groups.npy"]
    if "--ref" not in out:
        out += ["--ref", "daily/inputs/ref_vera_public.csv"]
    out += ["--out", a.out]
    print("../.venv/bin/python scripts/blend_v2.py " + " ".join(shlex.quote(x) for x in out))


def do_measure(a):
    built = pd.read_csv(WORK / a.built).set_index("image_id")
    best = pd.read_csv(WORK / a.best).set_index("image_id").loc[built.index]
    fam = fam_of(a.features).loc[built.index]
    adj = json.load(open(WORK / a.adjust)) if (WORK / a.adjust).exists() else {}
    rows = []
    for f in FAMS + ["ALL"]:
        m = (fam == f) if f != "ALL" else pd.Series(True, index=fam.index)
        if m.sum() == 0:
            continue
        dpa = (best.pa_deg - built.pa_deg)[m]
        kfl = (best.fl_mm / built.fl_mm)[m]
        dmt = (best.mt_mm - built.mt_mm)[m]
        rows.append(dict(family=f, n=int(m.sum()), pa_shift=dpa.median(), pa_rowmad=(dpa - dpa.median()).abs().mean(),
                         fl_ratio=kfl.median(), fl_rowmad=((best.fl_mm - built.fl_mm)[m] - (best.fl_mm - built.fl_mm)[m].median()).abs().mean(),
                         mt_shift=dmt.median(), mt_rowmad=(dmt - dmt.median()).abs().mean()))
        if f != "ALL":
            d = adj.setdefault(f, {})
            d["pa"] = d.get("pa", 0.0) + float(dpa.median())
            d["fl"] = d.get("fl", 1.0) * float(kfl.median())
            d["mt"] = d.get("mt", 0.0) + float(dmt.median())
            for k in list(d):
                if k.startswith("_used_"):
                    del d[k]
    tab = pd.DataFrame(rows).set_index("family")
    print("per-family level shift of the built CSV vs", a.best, "(median best - built; FL as ratio) and the mean")
    print("absolute row-level difference after removing that shift (the within-device information that changed):")
    print(tab.round(3).to_string())
    (WORK / a.adjust).write_text(json.dumps(adj, indent=1))
    print(f"accumulated corrections -> {a.adjust}")


def do_compare(a):
    mine = pd.read_csv(WORK / a.pipeline).set_index("image_id")
    theirs = pd.read_csv(WORK / "daily/inputs/pipeline_three.csv").set_index("image_id").loc[mine.index]
    vera = pd.read_csv(WORK / "daily/inputs/ref_vera_public.csv").set_index("image_id").loc[mine.index]
    fam = fam_of(a.features).loc[mine.index]
    feat = pd.read_csv(WORK / a.features).set_index("image_id").loc[mine.index]
    ok = feat["ok"] == 1
    print(f"my pipeline: {len(mine)} rows, {int((~ok).sum())} geometry failures (ok=0)")
    for t in T:
        print(f"\n=== {t}: per-family median (mine / repo pipeline / Vera) and within-family r(mine-vera, repo-vera)")
        for f in FAMS:
            m = (fam == f) & ok
            if m.sum() < 3:
                continue
            x, y = (mine[t] - vera[t])[m], (theirs[t] - vera[t])[m]
            r = np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else float("nan")
            print(f"  {f:15s} n={int(m.sum()):3d}  {mine[t][m].median():8.2f} {theirs[t][m].median():8.2f} {vera[t][m].median():8.2f}"
                  f"   r={r:+.2f}   mean|mine-repo|={float((mine[t] - theirs[t])[m].abs().mean()):.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cmd"); c.add_argument("--pipeline", required=True); c.add_argument("--features", required=True)
    c.add_argument("--out", required=True); c.add_argument("--adjust", default=None)
    m = sub.add_parser("measure"); m.add_argument("--built", required=True); m.add_argument("--features", required=True)
    m.add_argument("--adjust", required=True); m.add_argument("--best", default="submissions/d31_combo.csv")
    k = sub.add_parser("compare"); k.add_argument("--pipeline", required=True); k.add_argument("--features", required=True)
    a = ap.parse_args()
    {"cmd": do_cmd, "measure": do_measure, "compare": do_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
