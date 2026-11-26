"""Language probes of the scorers (system Python). Usage: python scripts/analyze_probes.py [biobert modernbert ...]

1. Counterfactual evidence flips: does the score move the right way when the NEWEST stage's vitals are changed?
2. Linguistic robustness: what do meaning-preserving complaint edits do to scores, and to the safety guarantee
   (threshold calibrated on clean 2014-16 critical cases, alpha=0.05)?
3. Vagueness as a subgroup: complaints that NAME a diagnosis/emergency vs symptom-only complaints; miss rates under one
   global threshold versus per-group thresholds.
GBM (structured model) is always included as the reference.
"""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402
from seqtriage import probes  # noqa: E402

names = sys.argv[1:]
D, O, ALPHA, flat = ROOT / "data/processed", ROOT / "outputs", 0.05, np.ones(4)
meta = pd.read_csv(D / "meta_probe.csv.gz")
y, N = meta["y"].to_numpy(), len(meta)
F = pickle.load(open(D / "walkforward_scores.pkl", "rb"))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

M = {"GBM": dict(kind="gbm", probe=np.load(O / "probe_scores_gbm.npz"), cal=F["B"]["cal"], full=F["B"]["p4"])}
for n in names:
    z, pr = np.load(O / f"scores_{n}.npz"), np.load(O / f"probe_scores_{n}.npz")
    M[n] = dict(kind="lm", probe=pr, cal=(z["S_cal"], z["y_cal"]), full=(z["S_p4"], z["y_p4"]))


def complaint_scores(m, kind):
    if m["kind"] == "gbm":
        return m["probe"][kind]
    pr, S = m["probe"], np.zeros((N, 4))
    S[pr[f"probe_{kind}__row"], pr[f"probe_{kind}__stage"]] = pr[f"probe_{kind}__p"]
    return S


def cf_scores(m, s, kind):
    return m["probe"][f"cf_s{s}_{kind}"][:, s] if m["kind"] == "gbm" else m["probe"][f"probe_cf_s{s}_{kind}__p"]


print("=" * 100 + "\n1. COUNTERFACTUAL EVIDENCE FLIPS: newest stage's vitals set to clearly abnormal (bad) or normal (good)")
print("   good model: bad>good ~ 1.0, dlogit(bad) > 0, dlogit(good) < 0, 'both right' ~ 1.0\n" + "=" * 100)
for name, m in M.items():
    for s in (1, 2, 3):
        o, b, g = (cf_scores(m, s, k) for k in ("orig", "bad", "good"))
        print(f"{name:10s} stage {s} n={len(o):5d}  bad>good {np.mean(b > g):.3f}   dlogit(bad) {np.mean(logit(b) - logit(o)):+.2f}"
              f"   dlogit(good) {np.mean(logit(g) - logit(o)):+.2f}   both-directions-right {np.mean((b > o) & (g < o)):.3f}")
    print()

print("=" * 100 + "\n2. LINGUISTIC ROBUSTNESS (meaning-preserving complaint edits); lambda calibrated on CLEAN 2014-16 critical cases, alpha=0.05")
print("   miss = critical probe patients released (target ~0.05 on clean); released = non-critical released\n" + "=" * 100)
for name, m in M.items():
    Sc, yc = m["cal"]
    lam = C.calibrate_threshold(C.trajectory_stat(Sc, flat)[yc == 1], ALPHA)
    clean = complaint_scores(m, "clean")
    print(f"{name}:  {'variant':14s}{'AUROC(traj stat)':>18s}{'miss':>8s}{'released':>10s}{'mean|dlogit| vs clean':>24s}")
    for kind in probes.COMPLAINT_VARIANTS:
        S = complaint_scores(m, kind)
        st = C.trajectory_stat(S, flat)
        print(f"{'':{len(name) + 3}s}{kind:14s}{roc_auc_score(y, st):18.3f}{(st[y == 1] <= lam).mean():8.3f}{(st[y == 0] <= lam).mean():10.3f}"
              f"{np.mean(np.abs(logit(S) - logit(clean))):24.3f}")
    print()

print("=" * 100 + "\n3. VAGUENESS AS A SUBGROUP (full 2017-19 set): named-emergency complaints vs symptom-only complaints")
print("   recent-label calibration, alpha=0.05, 100 random half/half splits; per-group = one threshold per group\n" + "=" * 100)
df = pd.read_pickle(D / "cohort.pkl")
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
NAMED = re.compile(r"\b(cva|sah|ich|sdh|arrest|stemi|nstemi|dka|sepsis|stroke|hemorrhage|bleed|gib|overdose|gunshot|stab|seizure|"
                   r"unresponsive|transfer|intubat\w*|hypox\w*|bradycardia|tachycardia|respiratory|code)\b", re.I)
named = p4["chiefcomplaint"].fillna("").str.contains(NAMED).to_numpy()
print(f"named-emergency complaints: {named.mean():.1%} of visits; critical rate named {p4.critical[named].mean():.3f} vs symptom-only {p4.critical[~named].mean():.3f}\n")
rng = np.random.default_rng(0)
for name, m in M.items():
    S, yy = m["full"]
    st = C.trajectory_stat(S, flat)
    one = {"named": [], "symptom-only": []}
    per = {"named": [], "symptom-only": []}
    rel1, relg = [], []
    for _ in range(100):
        h = rng.random(len(yy)) < 0.5
        lam = C.calibrate_threshold(st[h & (yy == 1)], ALPHA)
        lg = {k: C.calibrate_threshold(st[h & (yy == 1) & msk], ALPHA) for k, msk in (("named", named), ("symptom-only", ~named))}
        rel1.append((st[~h & (yy == 0)] <= lam).mean())
        tot = 0
        for k, msk in (("named", named), ("symptom-only", ~named)):
            e = ~h & msk
            one[k].append((st[e & (yy == 1)] <= lam).mean()); per[k].append((st[e & (yy == 1)] <= lg[k]).mean())
            tot += (st[e & (yy == 0)] <= lg[k]).sum()
        relg.append(tot / (~h & (yy == 0)).sum())
    print(f"{name:10s} miss, one global threshold: named {np.mean(one['named']):.3f} | symptom-only {np.mean(one['symptom-only']):.3f}"
          f"   ||  per-group thresholds: named {np.mean(per['named']):.3f} | symptom-only {np.mean(per['symptom-only']):.3f}"
          f"   ||  non-critical released: {np.mean(rel1):.3f} -> {np.mean(relg):.3f}")
