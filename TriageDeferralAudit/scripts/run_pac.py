"""High-probability (PAC) calibration + recent-label recalibration on real ED data (deployment = 2017-19).

Each replicate draws m recent critical cases from the deployment period as calibration data and evaluates the
resulting rule on the REMAINING deployment cases. Reports mean miss, 95th-percentile miss, P(miss > alpha),
and the efficiency cost (share of non-critical patients released).
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402

F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
flat = np.ones(4)
(S_cal, y_cal), (S_p4, y_p4) = F["B"]["cal"], F["B"]["p4"]
m_cal = C.trajectory_stat(S_cal[y_cal == 1], flat)
m_p4 = C.trajectory_stat(S_p4, flat)
pos = np.where(y_p4 == 1)[0]
neg = m_p4[y_p4 == 0]
REPS, SIZES, DELTA = 1000, [100, 250, 500, 1000], 0.10
rng = np.random.default_rng(0)

for alpha in (0.05, 0.10):
    print(f"\n=== alpha={alpha}   delta={DELTA}  (PAC: P(miss<=alpha) >= {1-DELTA:.2f}) ===")
    print(f"{'method':38s}{'mean miss':>10s}{'p95 miss':>10s}{'P(>alpha)':>11s}{'released':>10s}")
    # static calibration on the previous period, evaluated on all deployment cases
    for name, lam in [("static 2014-16, standard conformal", C.calibrate_threshold(m_cal, alpha)),
                      ("static 2014-16, PAC", C.calibrate_threshold_pac(m_cal, alpha, DELTA))]:
        miss = (m_p4[pos] <= lam).mean()
        print(f"{name:38s}{miss:10.4f}{'':10s}{'(1 run)':>11s}{(neg <= lam).mean():10.3f}")
    for m in SIZES:
        res = {"standard": ([], []), "pac": ([], [])}
        for _ in range(REPS):
            pick = rng.choice(pos, m, replace=False)
            rest = np.setdiff1d(pos, pick)
            for kind, lam in (("standard", C.calibrate_threshold(m_p4[pick], alpha)),
                              ("pac", C.calibrate_threshold_pac(m_p4[pick], alpha, DELTA))):
                res[kind][0].append((m_p4[rest] <= lam).mean())
                res[kind][1].append((neg <= lam).mean())
        for kind in ("standard", "pac"):
            mm, rr = np.array(res[kind][0]), np.array(res[kind][1])
            print(f"{('recent m=%d, %s' % (m, kind)):38s}{mm.mean():10.4f}{np.quantile(mm, .95):10.4f}"
                  f"{np.mean(mm > alpha):11.2f}{rr.mean():10.3f}")
