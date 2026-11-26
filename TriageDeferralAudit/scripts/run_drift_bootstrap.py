"""Is the later-period miss rate really above alpha, or is it sampling noise?

Uses the cached stage scores. For each alpha, over B bootstrap replicates of patients:
  control : calibrate on one random half of the CALIBRATION period, test on the other half
            (exchangeable by construction; should average <= alpha)
  plain   : calibrate on the calibration period, test on the LATER period
  weighted: same, with covariate-shift weights
The gap (plain - control) is the effect of drift, with an uncertainty interval.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402
from seqtriage import drift  # noqa: E402

S, Y, X1, SUBJ = pickle.load(open(ROOT / "data/processed/scores.pkl", "rb"))
flat = np.ones(S["cal"].shape[1])
m_cal_all = C.trajectory_stat(S["cal"], flat)
m_test_all = C.trajectory_stat(S["test"], flat)
pos_c, pos_t = np.where(Y["cal"] == 1)[0], np.where(Y["test"] == 1)[0]
w_all, _ = drift.density_ratio(X1["cal"], X1["test"])
B = 2000
rng = np.random.default_rng(0)


def ci(x):
    return np.mean(x), np.quantile(x, 0.05), np.quantile(x, 0.95)


print(f"critical cases: cal={len(pos_c)}  later={len(pos_t)}   (B={B} bootstrap replicates)\n")
for alpha in (0.05, 0.10):
    control, plain, weighted = [], [], []
    for _ in range(B):
        perm = rng.permutation(pos_c)
        a, b = perm[: len(perm) // 2], perm[len(perm) // 2:]
        control.append((m_cal_all[b] <= C.calibrate_threshold(m_cal_all[a], alpha)).mean())
        bc = rng.choice(pos_c, len(pos_c), replace=True)           # resample calibration cases
        bt = rng.choice(pos_t, len(pos_t), replace=True)           # resample later-period cases
        plain.append((m_test_all[bt] <= C.calibrate_threshold(m_cal_all[bc], alpha)).mean())
        weighted.append((m_test_all[bt] <= C.weighted_threshold(m_cal_all[bc], w_all[bc], alpha)).mean())
    control, plain, weighted = map(np.array, (control, plain, weighted))
    print(f"alpha={alpha}")
    print("  control (same period, half/half)  miss mean %.4f  90%% [%.4f, %.4f]" % ci(control))
    print("  plain   (cal 2014-16 -> 2017-19)   miss mean %.4f  90%% [%.4f, %.4f]" % ci(plain))
    print("  weighted                           miss mean %.4f  90%% [%.4f, %.4f]" % ci(weighted))
    print("  P(plain miss > alpha) = %.2f   P(weighted miss > alpha) = %.2f   P(control miss > alpha) = %.2f\n"
          % ((plain > alpha).mean(), (weighted > alpha).mean(), (control > alpha).mean()))
