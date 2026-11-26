"""Subgroup validity audit: the guarantee is on critical patients overall, not per subgroup. Does it hold per group?

GBM stage scores, walk-forward fold B (trained 2008-13). Two calibration settings, evaluated by subgroup:
  static : calibrate on 2014-16, evaluate on all of 2017-19
  recent : calibrate on a random half of the 2017-19 critical cases, evaluate on the other half (300 splits)
Also tests group-conditional ("Mondrian") calibration: one threshold per group, fit on that group's critical cases.
Groups with few critical cases are flagged (n_crit < 150 per evaluation half is noisy).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

ALPHA, REPS = 0.05, 300
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
p3 = BL.period_frame(df, ["2014 - 2016"], 4).reset_index(drop=True)   # same order as walk-forward fold B
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
(S3, y3), (S4, y4) = F["B"]["cal"], F["B"]["p4"]
assert len(p3) == len(y3) and (p3.critical.to_numpy() == y3).all() and (p4.critical.to_numpy() == y4).all()
flat = np.ones(4)
m3, m4 = C.trajectory_stat(S3, flat), C.trajectory_stat(S4, flat)


def race_group(r):
    r = str(r).upper()
    for k, v in (("WHITE", "White"), ("BLACK", "Black"), ("HISPANIC", "Hispanic"), ("ASIAN", "Asian")):
        if r.startswith(k):
            return v
    return "Other/unknown"


p4["sex"] = p4["gender"].map({"M": "Male", "F": "Female"})
p4["age_band"] = pd.cut(p4["age"], [0, 40, 65, 80, 200], right=False, labels=["<40", "40-64", "65-79", "80+"]).astype(str)
p4["race_group"] = p4["race"].map(race_group)
p4["arrival"] = np.where(p4["arrival_transport"].isin(["AMBULANCE", "WALK IN"]), p4["arrival_transport"], "Other")
partitions = ["sex", "age_band", "race_group", "arrival"]

lam_static = C.calibrate_threshold(m3[y3 == 1], ALPHA)
rng = np.random.default_rng(0)
print(f"alpha={ALPHA}. Miss rate = share of critical patients released. Overall target <= {ALPHA}.\n")
print(f"static overall miss={(m4[y4 == 1] <= lam_static).mean():.4f}")

for part in partitions:
    g = p4[part].to_numpy()
    groups = [k for k in pd.Series(g).value_counts().index]
    rec = {k: [] for k in groups}; mon = {k: [] for k in groups}
    rel_rec, rel_mon = [], []
    for _ in range(REPS):
        half = rng.random(len(y4)) < 0.5
        ev = ~half
        lam_all = C.calibrate_threshold(m4[half & (y4 == 1)], ALPHA)
        rel_rec.append((m4[ev & (y4 == 0)] <= lam_all).mean())
        lam_g = {k: C.calibrate_threshold(m4[half & (y4 == 1) & (g == k)], ALPHA) for k in groups}
        rel_n = 0.0
        for k in groups:
            ek = ev & (g == k)
            if (ek & (y4 == 1)).sum() > 0:
                rec[k].append((m4[ek & (y4 == 1)] <= lam_all).mean())
                mon[k].append((m4[ek & (y4 == 1)] <= lam_g[k]).mean())
        rel_mon.append(sum((m4[ev & (y4 == 0) & (g == k)] <= lam_g[k]).sum() for k in groups) / (ev & (y4 == 0)).sum())
    print(f"\n--- {part} ---   (non-critical released overall: single threshold {np.mean(rel_rec):.3f} | per-group thresholds {np.mean(rel_mon):.3f})")
    print(f"{'group':16s}{'n_crit':>8s}{'static miss':>13s}{'recent-1thr':>13s}{'per-group thr':>15s}")
    for k in groups:
        sel = (g == k) & (y4 == 1)
        n = int(sel.sum())
        flag = "  <-- few cases" if n < 300 else ""
        print(f"{k:16s}{n:8d}{(m4[sel] <= lam_static).mean():13.3f}{np.mean(rec[k]):13.3f}{np.mean(mon[k]):15.3f}{flag}")
