"""Compare scorers inside the sequential conformal framework (system Python).

Usage: python scripts/compare_scorers.py bert [qwen ...]     (reads outputs/scores_<name>.npz)
GBM comes from the walk-forward fold B scores. Reports per-stage AUROC (2017-19), efficiency at alpha with recent-label
calibration (300 random half/half splits), static 2014-16 calibration, subgroup miss rates (arrival mode, age band) under
ONE global threshold, and a GBM+text stack (stacker trained on a separate third of the data).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

ALPHA, REPS, flat = 0.05, 300, np.ones(4)
names = sys.argv[1:] or ["bert"]
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
(G_cal, y_cal), (G_p4, y_p4) = F["B"]["cal"], F["B"]["p4"]
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
p4["age_band"] = pd.cut(p4["age"], [0, 40, 65, 80, 200], right=False, labels=["<40", "40-64", "65-79", "80+"]).astype(str)
p4["arrival"] = np.where(p4["arrival_transport"].isin(["AMBULANCE", "WALK IN"]), p4["arrival_transport"], "Other")
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

sc = {"GBM (structured)": (G_cal, G_p4)}
for n in names:
    z = np.load(ROOT / f"outputs/scores_{n}.npz")
    assert (z["y_p4"] == y_p4).all() and (z["y_cal"] == y_cal).all(), "row order mismatch"
    sc[f"{n} (fine-tuned text)"] = (z["S_cal"], z["S_p4"])

print("AUROC by stage (2017-19)         S0     S1     S2     S3")
for k, (_, S) in sc.items():
    print(f"{k:30s}" + "".join(f"{roc_auc_score(y_p4, S[:, t]):7.3f}" for t in range(4)))

rng = np.random.default_rng(0)
halves = [rng.random(len(y_p4)) < 0.5 for _ in range(REPS)]
print(f"\nalpha={ALPHA}: recent-label calibration (half/half, {REPS} splits) and static 2014-16 calibration")
print(f"{'scorer':30s}{'recent miss':>12s}{'released':>10s}{'static miss':>13s}{'released':>10s}")
for k, (Sc, S) in sc.items():
    m4 = C.trajectory_stat(S, flat)
    miss, rel = [], []
    for h in halves:
        lam = C.calibrate_threshold(m4[h & (y_p4 == 1)], ALPHA)
        miss.append((m4[~h & (y_p4 == 1)] <= lam).mean()); rel.append((m4[~h & (y_p4 == 0)] <= lam).mean())
    lam_s = C.calibrate_threshold(C.trajectory_stat(Sc, flat)[y_cal == 1], ALPHA)
    print(f"{k:30s}{np.mean(miss):12.4f}{np.mean(rel):10.3f}{(m4[y_p4 == 1] <= lam_s).mean():13.4f}{(m4[y_p4 == 0] <= lam_s).mean():10.3f}")

print(f"\nSubgroup miss rate with ONE global threshold (recent-label calibration); gap = max - min across groups")
for part in ("arrival", "age_band"):
    g = p4[part].to_numpy()
    groups = [k for k in pd.Series(g).value_counts().index if ((g == k) & (y_p4 == 1)).sum() >= 300]
    print(f"--- {part}: " + "  ".join(f"{k}" for k in groups))
    for k, (_, S) in sc.items():
        m4 = C.trajectory_stat(S, flat)
        res = {q: [] for q in groups}
        for h in halves[:150]:
            lam = C.calibrate_threshold(m4[h & (y_p4 == 1)], ALPHA)
            for q in groups:
                res[q].append((m4[~h & (g == q) & (y_p4 == 1)] <= lam).mean())
        v = [np.mean(res[q]) for q in groups]
        print(f"  {k:28s}" + "".join(f"{x:8.3f}" for x in v) + f"   gap={max(v)-min(v):.3f}")

print("\nStack: GBM + each text model (logistic stacker on a separate third; calibrate on 2nd third; evaluate on 3rd)")
for k, (_, S) in list(sc.items())[1:]:
    miss, rel = [], []
    r2 = np.random.default_rng(1)
    for _ in range(100):
        part = r2.integers(0, 3, len(y_p4)); tr, ca, ev = part == 0, part == 1, part == 2
        Z = np.zeros_like(G_p4)
        for t in range(4):
            X = np.column_stack([logit(G_p4[:, t]), logit(S[:, t])])
            Z[:, t] = LogisticRegression(max_iter=500).fit(X[tr], y_p4[tr]).predict_proba(X)[:, 1]
        m = C.trajectory_stat(Z, flat)
        lam = C.calibrate_threshold(m[ca & (y_p4 == 1)], ALPHA)
        miss.append((m[ev & (y_p4 == 1)] <= lam).mean()); rel.append((m[ev & (y_p4 == 0)] <= lam).mean())
    mg = C.trajectory_stat(G_p4, flat)
    rg = []
    r2 = np.random.default_rng(1)
    for _ in range(100):
        part = r2.integers(0, 3, len(y_p4)); ca, ev = part == 1, part == 2
        lam = C.calibrate_threshold(mg[ca & (y_p4 == 1)], ALPHA)
        rg.append((mg[ev & (y_p4 == 0)] <= lam).mean())
    print(f"  GBM alone released {np.mean(rg):.3f}  |  GBM + {k}: miss {np.mean(miss):.4f}, released {np.mean(rel):.3f}")
