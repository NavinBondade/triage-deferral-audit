"""Seed-variance analysis: is the 'text models drift less' result robust across training seeds?
Families: gbm, biobert, clinicalbert. Seed 0 = original runs; seeds 1, 2 = repeats (whichever exist).
Per seed: AUROC by stage (2017-19); static-calibration miss (cal 2014-16 -> test 2017-19, bootstrap mean, 1000 reps);
recent-label miss/released (alpha=.05, 200 half/half splits). Then mean +/- sd across seeds."""
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402

ALPHA, B, flat = 0.05, 1000, np.ones(4)
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))


def load(family, seed):
    if family == "gbm" and seed == 0:
        (Sc, yc), (S4, y4) = F["B"]["cal"], F["B"]["p4"]
        return Sc, yc, S4, y4
    stem = {"gbm": "gbm_s%d", "biobert": "biobert" if seed == 0 else "biobert_s%d", "clinicalbert": "clinicalbert" if seed == 0 else "clinicalbert_s%d"}[family]
    f = ROOT / "outputs" / ((stem % seed if "%d" in stem else stem).join(["scores_", ".npz"]))
    if not f.exists():
        return None
    z = np.load(f)
    return z["S_cal"], z["y_cal"], z["S_p4"], z["y_p4"]


rng = np.random.default_rng(0)
summary = {}
print(f"alpha={ALPHA}. static = calibrate 2014-16, deploy 2017-19 (bootstrap {B}); recent = half/half within 2017-19 (200 splits)\n")
print(f"{'family':13s}{'seed':>5s}{'AUROC S0':>9s}{'S3':>7s}{'static miss':>12s}{'P(>alpha)':>10s}{'released':>9s}{'recent miss':>12s}{'released':>9s}")
for fam in ("gbm", "biobert", "clinicalbert"):
    rows = []
    for seed in (0, 1, 2):
        d = load(fam, seed)
        if d is None:
            continue
        Sc, yc, S4, y4 = d
        mc, m4 = C.trajectory_stat(Sc, flat), C.trajectory_stat(S4, flat)
        pc, pt, nt = np.where(yc == 1)[0], np.where(y4 == 1)[0], np.where(y4 == 0)[0]
        miss, rel = [], []
        for _ in range(B):
            lam = C.calibrate_threshold(mc[rng.choice(pc, len(pc))], ALPHA)
            miss.append((m4[rng.choice(pt, len(pt))] <= lam).mean()); rel.append((m4[rng.choice(nt, 4000)] <= lam).mean())
        rm, rr = [], []
        for _ in range(200):
            h = rng.random(len(y4)) < 0.5
            lam = C.calibrate_threshold(m4[h & (y4 == 1)], ALPHA)
            rm.append((m4[~h & (y4 == 1)] <= lam).mean()); rr.append((m4[~h & (y4 == 0)] <= lam).mean())
        r = dict(a0=roc_auc_score(y4, S4[:, 0]), a3=roc_auc_score(y4, S4[:, 3]), sm=np.mean(miss), po=np.mean(np.array(miss) > ALPHA),
                 sr=np.mean(rel), rm=np.mean(rm), rr=np.mean(rr))
        rows.append(r)
        print(f"{fam:13s}{seed:5d}{r['a0']:9.3f}{r['a3']:7.3f}{r['sm']:12.4f}{r['po']:10.2f}{r['sr']:9.3f}{r['rm']:12.4f}{r['rr']:9.3f}", flush=True)
    summary[fam] = rows
print("\nMean +/- sd across available seeds (n = number of seeds)")
print(f"{'family':13s}{'n':>3s}{'AUROC S3':>16s}{'static miss':>18s}{'drift effect':>15s}{'recent released':>20s}")
for fam, rows in summary.items():
    if not rows:
        continue
    g = lambda k: np.array([r[k] for r in rows])
    sd = lambda x: x.std(ddof=1) if len(x) > 1 else float("nan")
    print(f"{fam:13s}{len(rows):3d}{g('a3').mean():10.4f}+-{sd(g('a3')):.4f}{g('sm').mean():12.4f}+-{sd(g('sm')):.4f}"
          f"{g('sm').mean() - ALPHA:+14.4f}{g('rr').mean():14.3f}+-{sd(g('rr')):.3f}")
