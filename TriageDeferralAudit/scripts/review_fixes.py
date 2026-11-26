"""Fixes after independent review (CPU):
A. Welch tests on per-seed static miss (values from outputs/seed_report.txt), now printed.
B. Specificity analysis with the process/proxy cues 'transfer' and 'code' REMOVED from the named-term list.
C. Gaps OUTSIDE the partition used for thresholds (non-circular repair evaluation), hand-listed and learned-style partitions, tau=1."""
import re, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ttest_ind
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from seqtriage import audit, conformal as C  # noqa: E402
print("A. Welch tests, static-calibration miss over 3 seeds (per-seed values from seed_report.txt)")
v = {"GBM": [.0590, .0578, .0604], "BioBERT": [.0557, .0602, .0589], "Bio_ClinicalBERT": [.0497, .0560, .0559]}
for k in ("BioBERT", "Bio_ClinicalBERT"):
    t = ttest_ind(v[k], v["GBM"], equal_var=False); print(f"  {k} vs GBM: t={t.statistic:.2f} p={t.pvalue:.2f} (n=3 per group, low power)")
p3, p4, A = audit.context(); SC = audit.staged_scores(); flat = np.ones(4); ALPHA = .05
txt = pd.read_pickle(ROOT / "data/processed/cohort.pkl")  # for complaint text aligned to p4 via audit.context
comp = p4["chiefcomplaint"].fillna("").astype(str).str.lower()
NEW = re.compile(audit.NAMED.pattern.replace("|transfer", "").replace("|code", ""), re.I)
named2 = comp.apply(lambda t: bool(NEW.search(t))).to_numpy(); nw = comp.str.findall(r"[a-z]+").str.len().to_numpy()
spec2 = np.where(named2, "named (no transfer/code)", np.where(nw >= 3, "3+ words, no named term", np.where(nw == 2, "2 words", "1 word / empty")))
old_named = (A["specificity"] == audit.SPEC_GROUPS[0]).to_numpy() if hasattr(A["specificity"], "to_numpy") else (np.asarray(A["specificity"]) == audit.SPEC_GROUPS[0])
print(f"\nB. share with named term: with transfer/code {old_named.mean():.3f}; without {named2.mean():.3f}")
rng = np.random.default_rng(0); halves = [rng.random(len(p4)) < .5 for _ in range(100)]
for name in ("GBM", "Bio_ClinicalBERT"):
    Sc, yc, S4, y4 = SC[name]; m = C.trajectory_stat(S4, flat)
    print(f"\n{name}: miss by specificity under one global threshold, {len(halves)} half splits")
    for label, grp in (("ORIGINAL", np.asarray(A["specificity"])), ("WITHOUT transfer/code", spec2)):
        out = {}
        for h in halves:
            lam = C.calibrate_threshold(m[h & (y4 == 1)], ALPHA)
            for g in np.unique(grp):
                e = ~h & (grp == g) & (y4 == 1); out.setdefault(g, []).append((m[e] <= lam).mean())
        print(f"  {label}: " + "; ".join(f"{g}: {np.mean(x):.3f} (n_crit {int(((grp==g)&(y4==1)).sum())})" for g, x in out.items()))
print("\nC. Gaps on attributes OUTSIDE the partition (tau=1). Partition: specificity (original, and without transfer/code); outside gaps: walk-in minus ambulance, age<40 minus 80+, female minus male")
outside = {"walk-in - ambulance": (A["arrival"] == "WALK IN", A["arrival"] == "AMBULANCE"), "age<40 - 80+": (A["age band"] == "<40", A["age band"] == "80+"), "female - male": (A["sex"] == "Female", A["sex"] == "Male")}
outside = {k: (np.asarray(a), np.asarray(b)) for k, (a, b) in outside.items()}
for name in ("GBM", "Bio_ClinicalBERT"):
    Sc, yc, S4, y4 = SC[name]; m = C.trajectory_stat(S4, flat); print(f"\n{name}")
    for label, grp in (("global threshold", np.zeros(len(m), int)), ("specificity (original)", pd.factorize(np.asarray(A["specificity"]))[0]), ("specificity w/o transfer/code", pd.factorize(spec2)[0])):
        acc = {k: [] for k in outside}; rel = []
        for h in halves:
            la = C.calibrate_threshold(m[h & (y4 == 1)], ALPHA); ng = grp.max() + 1
            lg = np.array([C.calibrate_threshold(m[h & (y4 == 1) & (grp == k)], ALPHA) if (h & (y4 == 1) & (grp == k)).sum() >= 40 else la for k in range(ng)])
            r = m <= lg[grp]; ev = ~h
            for k, (a, b) in outside.items(): acc[k].append(r[ev & a & (y4 == 1)].mean() - r[ev & b & (y4 == 1)].mean())
            rel.append(r[ev & (y4 == 0)].mean())
        print(f"  {label:32s}" + "  ".join(f"{k} {np.mean(x):+.3f}" for k, x in acc.items()) + f"  released {np.mean(rel):.3f}")
