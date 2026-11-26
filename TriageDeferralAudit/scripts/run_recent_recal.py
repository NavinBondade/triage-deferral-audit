"""Recent-label recalibration, done properly (repeated random pool/eval splits of the deployment period).

Deployment period P4 is split by patient into a 'recent labelled pool' and an evaluation half, 1000 times.
Compare, on the same evaluation half: plain (calibrated on P3) vs recalibrating on the latest m critical cases.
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
REPS, SIZES = 1000, [25, 50, 100, 250, 500, 1000, 2000]
rng = np.random.default_rng(0)

for alpha in (0.05, 0.10):
    lam_plain = C.calibrate_threshold(m_cal, alpha)
    rows = {m: ([], []) for m in SIZES}
    plain_miss, plain_rel = [], []
    for _ in range(REPS):
        half = rng.random(len(y_p4)) < 0.5
        pool_pos = np.where(half & (y_p4 == 1))[0]
        ev_pos, ev_neg = (~half) & (y_p4 == 1), (~half) & (y_p4 == 0)
        plain_miss.append((m_p4[ev_pos] <= lam_plain).mean()); plain_rel.append((m_p4[ev_neg] <= lam_plain).mean())
        for m in SIZES:
            lam = C.calibrate_threshold(m_p4[rng.choice(pool_pos, m, replace=False)], alpha)
            rows[m][0].append((m_p4[ev_pos] <= lam).mean()); rows[m][1].append((m_p4[ev_neg] <= lam).mean())
    print(f"\n=== alpha={alpha} (mean over {REPS} random pool/eval splits of 2017-19) ===")
    pm = np.array(plain_miss)
    print(f"plain (calibrated 2014-16)          miss={pm.mean():.4f}  sd={pm.std():.4f}  P(>alpha)={np.mean(pm > alpha):.2f}  released={np.mean(plain_rel):.3f}")
    for m in SIZES:
        mm = np.array(rows[m][0])
        print(f"recent m={m:5d} critical cases       miss={mm.mean():.4f}  sd={mm.std():.4f}  P(>alpha)={np.mean(mm > alpha):.2f}  released={np.mean(rows[m][1]):.3f}")
