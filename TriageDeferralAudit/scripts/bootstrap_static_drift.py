"""Do text-based scorers drift less? Bootstrap the static-calibration miss rate (calibrate 2014-16, deploy 2017-19).
Usage: python scripts/bootstrap_static_drift.py biobert clinicalbert   (GBM included). B bootstrap replicates over critical cases.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402

ALPHA, B, flat = 0.05, 3000, np.ones(4)
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
sc = {"GBM": (*F["B"]["cal"], *F["B"]["p4"])}
for n in sys.argv[1:]:
    z = np.load(ROOT / f"outputs/scores_{n}.npz")
    sc[n] = (z["S_cal"], z["y_cal"], z["S_p4"], z["y_p4"])
rng = np.random.default_rng(0)
print(f"alpha={ALPHA}; calibrate on 2014-16 critical cases, test on 2017-19 critical cases; {B} bootstrap replicates\n")
print(f"{'scorer':14s}{'mean miss':>10s}{'90% interval':>20s}{'P(miss>alpha)':>15s}{'released (non-crit)':>21s}")
res = {}
for name, (Sc, yc, S4, y4) in sc.items():
    mc, m4 = C.trajectory_stat(Sc, flat), C.trajectory_stat(S4, flat)
    pc, pt, nt = np.where(yc == 1)[0], np.where(y4 == 1)[0], np.where(y4 == 0)[0]
    miss, rel = [], []
    for _ in range(B):
        lam = C.calibrate_threshold(m4_c := mc[rng.choice(pc, len(pc))], ALPHA)
        miss.append((m4[rng.choice(pt, len(pt))] <= lam).mean())
        rel.append((m4[rng.choice(nt, 4000)] <= lam).mean())
    miss = np.array(miss); res[name] = miss
    print(f"{name:14s}{miss.mean():10.4f}   [{np.quantile(miss, .05):.4f}, {np.quantile(miss, .95):.4f}]{np.mean(miss > ALPHA):15.2f}{np.mean(rel):21.3f}")
names = list(res)
print("\nPaired bootstrap is not possible across scorers (different calibration draws); compare the intervals above.")
print("Drift effect (mean miss - alpha):", {n: round(float(res[n].mean() - ALPHA), 4) for n in names})
