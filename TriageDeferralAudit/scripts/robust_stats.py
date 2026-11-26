"""Robustness of the headline findings (CPU).
A. bootstrap CIs for subgroup miss rates (one global threshold, recent-label calibration, alpha=0.05)
B. intersectional cells (arrival x age) and ADJUSTED odds ratios for a critical patient being released (cross-fitted threshold)
C. sensitivity to the outcome definition (ICU window 12h / 24h(primary) / 48h, any-ICU-or-death in the admission)
Scorers: staged GBM and staged Bio_ClinicalBERT (seed 0), trained on the PRIMARY label only."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import audit  # noqa: E402
from seqtriage import conformal as C  # noqa: E402
from seqtriage import data as D  # noqa: E402

ALPHA, B, flat = 0.05, 300, np.ones(4)
p3, p4, A = audit.context()
SC = audit.staged_scores()
rng = np.random.default_rng(0)
ci = lambda x: f"{np.mean(x):.3f} [{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}]"

print("=" * 110 + "\nA. SUBGROUP MISS RATES WITH BOOTSTRAP 95% INTERVALS (resample stays, half/half recent-label calibration)\n" + "=" * 110)
for name, (Sc, yc, S4, y4) in SC.items():
    m, n = C.trajectory_stat(S4, flat), len(y4)
    res = {}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        mb, yb = m[idx], y4[idx]
        h = rng.random(n) < 0.5
        lam = C.calibrate_threshold(mb[h & (yb == 1)], ALPHA)
        for attr, arr in A.items():
            ab = arr[idx]
            for g in np.unique(arr):
                e = ~h & (ab == g) & (yb == 1)
                if e.sum() > 0:
                    res.setdefault((attr, g), []).append((mb[e] <= lam).mean())
        res.setdefault(("gap", "walk-in minus ambulance"), []).append(res[("arrival", "WALK IN")][-1] - res[("arrival", "AMBULANCE")][-1])
        res.setdefault(("gap", "symptom-only(2 words) minus named"), []).append(res[("specificity", "2 words")][-1] - res[("specificity", "named emergency term")][-1])
    print(f"\n--- {name} ---")
    for (attr, g), v in res.items():
        nc = int(((A[attr] == g) & (y4 == 1)).sum()) if attr != "gap" else 0
        print(f"{attr:12s}{g:36s}{('n_crit=%d' % nc) if nc else '':>12s}   miss {ci(v)}")

print("\n" + "=" * 110 + "\nB. INTERSECTION arrival x age band, and ADJUSTED odds ratios (critical patient released; threshold cross-fitted on the other half)\n" + "=" * 110)
for name, (Sc, yc, S4, y4) in SC.items():
    m, n = C.trajectory_stat(S4, flat), len(y4)
    cells = {}
    rel = np.zeros(n, bool)
    for rep in range(40):
        h = rng.random(n) < 0.5
        lamA, lamB = C.calibrate_threshold(m[h & (y4 == 1)], ALPHA), C.calibrate_threshold(m[~h & (y4 == 1)], ALPHA)
        r = np.where(h, m <= lamB, m <= lamA)               # each stay judged by a threshold fit on the OTHER half
        if rep == 0:
            rel = r
        for a in np.unique(A["arrival"]):
            for g in np.unique(A["age band"]):
                e = (A["arrival"] == a) & (A["age band"] == g) & (y4 == 1)
                cells.setdefault((a, g), []).append(r[e].mean() if e.sum() else np.nan)
    print(f"\n--- {name}: miss rate by arrival x age (mean over 40 cross-fitted splits) ---")
    print(f"{'arrival':12s}" + "".join(f"{g:>16s}" for g in ["<40", "40-64", "65-79", "80+"]))
    for a in ["WALK IN", "AMBULANCE", "Other"]:
        print(f"{a:12s}" + "".join(f"{np.nanmean(cells[(a, g)]):9.3f} (n={int(((A['arrival'] == a) & (A['age band'] == g) & (y4 == 1)).sum()):4d})" for g in ["<40", "40-64", "65-79", "80+"]))
    crit = np.where(y4 == 1)[0]
    X = pd.get_dummies(pd.DataFrame({"walk-in": (A["arrival"] == "WALK IN").astype(int), "age <40": (A["age band"] == "<40").astype(int),
                                     "age 65-79": (A["age band"] == "65-79").astype(int), "age 80+": (A["age band"] == "80+").astype(int),
                                     "female": (A["sex"] == "Female").astype(int),
                                     "no named emergency term": (A["specificity"] != audit.SPEC_GROUPS[0]).astype(int)}))
    Xc, yc_rel = X.iloc[crit].to_numpy(float), rel[crit].astype(int)
    fit = lambda a, b: LogisticRegression(C=1e6, max_iter=500).fit(a, b).coef_[0]
    base_or = np.exp(fit(Xc, yc_rel))
    boots = np.array([np.exp(fit(Xc[i], yc_rel[i])) for i in (rng.integers(0, len(crit), len(crit)) for _ in range(150))])
    print(f"adjusted odds ratios for a CRITICAL patient being released (n critical={len(crit)}, reference: ambulance/other, age 40-64, male, named term):")
    for j, c in enumerate(X.columns):
        print(f"   {c:26s} OR {base_or[j]:6.2f}  95% CI [{np.quantile(boots[:, j], .025):.2f}, {np.quantile(boots[:, j], .975):.2f}]")

print("\n" + "=" * 110 + "\nC. SENSITIVITY TO THE OUTCOME DEFINITION (scorers trained on the primary label; threshold recalibrated on each label)\n" + "=" * 110)
ED = ROOT / "data/raw/mimic-iv-ed/x/mimic-iv-ed-2.2/ed"
HOSP = Path(__import__("os").environ.get("MIMIC_IV_HOSP_DIR", ROOT / "data/raw/mimic-iv-hosp"))  # MIMIC-IV hosp tables (admissions, patients, icustays)
labels = {"ICU<=12h or death<=12h": None, "ICU<=24h or death<=24h (PRIMARY)": None, "ICU<=48h or death<=48h": None,
          "any ICU or in-hospital death": None}
for key, hrs in (("ICU<=12h or death<=12h", 12), ("ICU<=48h or death<=48h", 48)):
    c = D.build_cohort(ED, HOSP, icu_hours=hrs, death_hours=hrs)[["stay_id", "critical"]].set_index("stay_id")["critical"]
    labels[key] = (p3["stay_id"].map(c).to_numpy(), p4["stay_id"].map(c).to_numpy())
labels["ICU<=24h or death<=24h (PRIMARY)"] = (p3["critical"].to_numpy(), p4["critical"].to_numpy())
labels["any ICU or in-hospital death"] = (p3["critical_hosp"].to_numpy(), p4["critical_hosp"].to_numpy())
for name, (Sc, yc0, S4, y40) in SC.items():
    mc, m4 = C.trajectory_stat(Sc, flat), C.trajectory_stat(S4, flat)
    print(f"\n--- {name} ---")
    print(f"{'outcome definition':36s}{'crit rate':>10s}{'AUROC':>8s}{'static miss':>12s}{'recent miss':>12s}{'released':>9s}{'walk-in miss':>13s}{'ambul. miss':>12s}{'2-word miss':>12s}{'named miss':>11s}")
    for key, (lc, l4) in labels.items():
        lc, l4 = np.nan_to_num(lc).astype(int), np.nan_to_num(l4).astype(int)
        lam_s = C.calibrate_threshold(mc[lc == 1], ALPHA)
        mi, rl, gm = [], [], {k: [] for k in ("w", "a", "t", "n")}
        for _ in range(100):
            h = rng.random(len(l4)) < 0.5
            lam = C.calibrate_threshold(m4[h & (l4 == 1)], ALPHA)
            mi.append((m4[~h & (l4 == 1)] <= lam).mean()); rl.append((m4[~h & (l4 == 0)] <= lam).mean())
            for k, msk in (("w", A["arrival"] == "WALK IN"), ("a", A["arrival"] == "AMBULANCE"), ("t", A["specificity"] == "2 words"),
                           ("n", A["specificity"] == audit.SPEC_GROUPS[0])):
                gm[k].append((m4[~h & msk & (l4 == 1)] <= lam).mean())
        print(f"{key:36s}{l4.mean():10.3f}{roc_auc_score(l4, m4):8.3f}{(m4[l4 == 1] <= lam_s).mean():12.3f}{np.mean(mi):12.3f}{np.mean(rl):9.3f}"
              f"{np.mean(gm['w']):13.3f}{np.mean(gm['a']):12.3f}{np.mean(gm['t']):12.3f}{np.mean(gm['n']):11.3f}")
