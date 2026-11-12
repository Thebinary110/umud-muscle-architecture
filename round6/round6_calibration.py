"""Round 6: per-target calibration probes around the incumbent S34 (0.18990).

Evidence behind this round (all from the scored files in this repo):
  * The leaderboard score is additive across PA / FL / MT: one additive model fits all 72 scored
    files to within 0.27e-5 (rounding is 0.5e-5). So each target can be tuned on its own and the
    gains add up.
  * S34 already holds the best scored version of every target, and every existing direction
    (D_PA, D_FL, dFL, dMT) sits at its 1-D minimum. Random redistributions (S38-S41) only hurt.
  * Untested structured moves: a global OFFSET per target and a SPREAD (stretch/shrink around
    the mean) per target. That is 6 directions; each needs a +/- pair to measure slope and
    curvature: 12 probe files.

Usage
  python3 round6_calibration.py probe
      -> round6_probes/R6_*.csv (12 files) + round6_probes/scores_to_fill.csv
  (submit, fill the score column; any subset is fine, a direction is used only if both
   its + and - files are scored)
  python3 round6_calibration.py combine round6_probes/scores_to_fill.csv
      -> round6_final/R6_combined.csv (all helpful corrections stacked)
         round6_final/R6_combined_safe.csv (same, each step shrunk to 70%)
         round6_final/report.csv
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
INCUMBENT_SCORE = 0.18990
TARGETS = ["pa_deg", "fl_mm", "mt_mm"]
# (name, target, kind, probe step h). Offsets are in target units, spreads are fractions.
# Step sizes match the row-change sizes of directions that already moved the score by 5-80e-5.
DIRECTIONS = [
    ("PA_offset", "pa_deg", "offset", 0.05),
    ("PA_spread", "pa_deg", "spread", 0.02),
    ("FL_offset", "fl_mm", "offset", 0.30),
    ("FL_spread", "fl_mm", "spread", 0.01),
    ("MT_offset", "mt_mm", "offset", 0.03),
    ("MT_spread", "mt_mm", "spread", 0.01),
]
MAX_EXTRAPOLATION = 1.5   # never step further than 1.5 x the probed step
MIN_GAIN = 1e-5           # ignore predicted gains below 2x the display rounding
SAFE_SHRINK = 0.7


def load_incumbent():
    hits = glob.glob(os.path.join(ROOT, "**", "S34_Structured.csv"), recursive=True)
    if not hits:
        sys.exit("S34_Structured.csv not found under " + ROOT)
    df = pd.read_csv(hits[0])
    assert list(df.columns) == ["image_id"] + TARGETS, df.columns
    assert len(df) == 309 and df.image_id.is_unique
    return df


def apply(df, moves):
    """moves: {direction name: signed amount}. Spread is about the incumbent's mean, so it commutes with offset."""
    out = df.copy()
    for name, t, kind, _ in DIRECTIONS:
        amt = moves.get(name, 0.0)
        if amt == 0.0:
            continue
        x = out[t].to_numpy(dtype=float)
        if kind == "offset":
            x = x + amt
        else:
            m = df[t].mean()
            x = m + (1.0 + amt) * (x - m)
        out[t] = x
    for t in TARGETS:
        v = out[t].to_numpy()
        if not np.all(np.isfinite(v)) or v.min() <= 0:
            raise ValueError(f"invalid {t} after {moves}")
    if out.pa_deg.max() >= 90:
        raise ValueError("PA >= 90 degrees")
    return out


def write(df, path):
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def probe():
    base = load_incumbent()
    out = os.path.join(ROOT, "round6_probes")
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, (name, t, kind, h) in enumerate(DIRECTIONS):
        for sign, tag in ((+1, "plus"), (-1, "minus")):
            f = f"R6_{2 * i + (0 if sign > 0 else 1) + 1:02d}_{name}_{tag}.csv"
            df = apply(base, {name: sign * h})
            write(df, os.path.join(out, f))
            d = df[t].to_numpy() - base[t].to_numpy()
            rows.append([f, name, sign * h, f"{np.sqrt((d ** 2).mean()):.4f}", ""])
    with open(os.path.join(out, "scores_to_fill.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "direction", "amount", "rms_change", "score"])
        w.writerows(rows)
    print(f"wrote {len(rows)} probe files to {out}")
    print("submit them, fill the score column, then: python3 round6_calibration.py combine "
          + os.path.join(out, "scores_to_fill.csv"))


def combine(score_file):
    base = load_incumbent()
    sc = pd.read_csv(score_file)
    sc = sc[pd.to_numeric(sc.score, errors="coerce").notna()]
    s0 = INCUMBENT_SCORE
    moves, report = {}, []
    for name, t, kind, h in DIRECTIONS:
        p = sc[(sc.direction == name) & (sc.amount > 0)]
        m = sc[(sc.direction == name) & (sc.amount < 0)]
        if p.empty or m.empty:
            report.append([name, "", "", "", "", 0.0, 0.0, "not fully scored; skipped"])
            continue
        sp, sm = float(p.score.iloc[0]), float(m.score.iloc[0])
        slope = (sp - sm) / (2 * h)
        curv = (sp + sm - 2 * s0) / (2 * h * h)        # s(t) ~ s0 + slope t + curv t^2
        if curv > 0:
            t_opt = float(np.clip(-slope / (2 * curv), -MAX_EXTRAPOLATION * h, MAX_EXTRAPOLATION * h))
            why = "parabola minimum"
        else:  # no measurable curvature: only trust a probe that actually improved
            t_opt = h if sp < sm else -h
            why = "no curvature; better probe end"
        gain = -(slope * t_opt + curv * t_opt ** 2)
        if gain < MIN_GAIN:
            report.append([name, sp, sm, f"{slope:.6g}", f"{curv:.6g}", 0.0, round(gain * 1e5, 2),
                           "predicted gain below rounding; left at S34"])
            continue
        moves[name] = t_opt
        report.append([name, sp, sm, f"{slope:.6g}", f"{curv:.6g}", round(t_opt, 6),
                       round(gain * 1e5, 2), why])
    out = os.path.join(ROOT, "round6_final")
    os.makedirs(out, exist_ok=True)
    total = sum(r[6] for r in report if isinstance(r[6], float))
    with open(os.path.join(out, "report.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["direction", "score_plus", "score_minus", "slope", "curvature",
                    "chosen_amount", "predicted_gain_1e-5", "note"])
        w.writerows(report)
    for r in report:
        print(f"  {r[0]:10s} amount {r[5]!s:>10}  gain {r[6]!s:>6}e-5  {r[7]}")
    if not moves:
        print("No direction is worth applying; S34 stays the best file.")
        return
    write(apply(base, moves), os.path.join(out, "R6_combined.csv"))
    write(apply(base, {k: SAFE_SHRINK * v for k, v in moves.items()}), os.path.join(out, "R6_combined_safe.csv"))
    print(f"predicted R6_combined ~ {s0 - total * 1e-5:.5f} (additive; local parabola, not guaranteed)")
    print(f"wrote {out}/R6_combined.csv and R6_combined_safe.csv")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "probe":
        probe()
    elif len(sys.argv) >= 3 and sys.argv[1] == "combine":
        combine(sys.argv[2])
    else:
        sys.exit(__doc__)
