"""Fixes for the three review issues (CPU), for staged GBM and Bio_ClinicalBERT, alpha=0.05, 2017-19 (one stay per patient):
 1. RANDOM TIE-BREAKING of the trajectory statistic (exact guarantee assumes no ties; Bio_ClinicalBERT scores saturate: ~7% distinct values).
 2. BOOTSTRAP WITHOUT CALIBRATION/EVALUATION OVERLAP: stays are assigned to the calibration or evaluation half FIRST (by original stay), then resampled within the half.
 3. ODDS RATIOS AND TESTS AVERAGED OVER MANY CROSS-FIT SPLITS, with a nested bootstrap that re-fits the threshold each time (threshold uncertainty included).
    Fisher p-values: median over splits; Holm and BH over the family of 9 contrasts."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from seqtriage import audit, conformal as C  # noqa: E402
ALPHA, flat, B, R = 0.05, np.ones(4), 300, 100
p3, p4, A = audit.context(); SC = {k: v for k, v in audit.staged_scores().items() if k in ("GBM", "Bio_ClinicalBERT")}
A = {k: np.asarray(v) for k, v in A.items()}
REFS = {"arrival": "AMBULANCE", "age band": "40-64", "sex": "Male", "specificity": audit.SPEC_GROUPS[0]}
rng = np.random.default_rng(7)
q = lambda x: f"[{np.quantile(x, .025):.3f}, {np.quantile(x, .975):.3f}]"
lam_of = lambda m, y, h: C.calibrate_threshold(m[h & (y == 1)], ALPHA)
for name, (Sc, yc, S4, y4) in SC.items():
    m0, n = C.trajectory_stat(S4, flat), len(y4)
    m = C.break_ties(m0, rng)                                   # fix 1 (ties broken once per analysis; also done inside every split below)
    crit = y4 == 1
    print("\n" + "=" * 120 + f"\n{name}\n" + "=" * 120)
    # ---- fix 1 check: effect of tie-breaking on the headline numbers
    def overall(mm):
        out = []
        for _ in range(200):
            h = rng.random(n) < .5; lam = lam_of(mm, y4, h); out.append((mm[~h & crit] <= lam).mean())
        return np.mean(out)
    print(f"1. overall miss at alpha=0.05 (200 half splits): without tie-breaking {overall(m0):.4f}; with random tie-breaking {np.mean([overall(C.break_ties(m0, rng)) for _ in range(5)]):.4f}")
    # ---- fix 2: bootstrap with stays assigned to a half BEFORE resampling
    groups = [(a, g) for a in ("arrival", "age band", "sex", "specificity") for g in np.unique(A[a])]
    res = {k: [] for k in groups}; gaps = {"walk-in minus ambulance": [], "vague(2 words) minus named": []}
    for _ in range(B):
        h = rng.random(n) < .5                                         # assignment by ORIGINAL stay
        ci_, ei_ = np.where(h)[0], np.where(~h)[0]
        cb, eb = rng.choice(ci_, len(ci_)), rng.choice(ei_, len(ei_))   # resample within each half
        mc = C.break_ties(m0[cb], rng); me = C.break_ties(m0[eb], rng)
        lam = C.calibrate_threshold(mc[y4[cb] == 1], ALPHA)
        for a, g in groups:
            e = (A[a][eb] == g) & (y4[eb] == 1)
            res[(a, g)].append((me[e] <= lam).mean() if e.sum() else np.nan)
        gaps["walk-in minus ambulance"].append(res[("arrival", "WALK IN")][-1] - res[("arrival", "AMBULANCE")][-1])
        gaps["vague(2 words) minus named"].append(res[("specificity", "2 words")][-1] - res[("specificity", audit.SPEC_GROUPS[0])][-1])
    print("2. subgroup miss, bootstrap with no calibration/evaluation overlap (mean [95% CI]):")
    for (a, g), v in res.items():
        v = np.array(v); print(f"   {a:12s}{g:30s}{np.nanmean(v):.3f} {q(v[~np.isnan(v)])}")
    for k, v in gaps.items():
        v = np.array(v); print(f"   GAP {k:32s}{np.nanmean(v):+.3f} {q(v[~np.isnan(v)])}")
    # ---- fix 3a: cross-fit releases over R splits, tie-broken; Fisher medians; ORs averaged
    X = pd.DataFrame({"walk-in": (A["arrival"] == "WALK IN").astype(int), "age <40": (A["age band"] == "<40").astype(int), "age 65-79": (A["age band"] == "65-79").astype(int),
                      "age 80+": (A["age band"] == "80+").astype(int), "female": (A["sex"] == "Female").astype(int), "no named term": (A["specificity"] != audit.SPEC_GROUPS[0]).astype(int)})
    Xc = X.to_numpy(float); ci = np.where(crit)[0]
    fit = lambda idx, rel: np.exp(LogisticRegression(C=1e6, max_iter=500).fit(Xc[idx], rel[idx]).coef_[0])
    P = {k: [] for k in groups if k[1] != REFS.get(k[0])}; ORs = []
    for _ in range(R):
        mt = C.break_ties(m0, rng); h = rng.random(n) < .5
        rel = np.where(h, mt <= lam_of(mt, y4, ~h), mt <= lam_of(mt, y4, h))
        ORs.append(fit(ci, rel.astype(int)))
        for (a, g) in P:
            ge, re_ = crit & (A[a] == g), crit & (A[a] == REFS[a])
            if ge.sum() >= 40:
                P[(a, g)].append(fisher_exact([[rel[ge].sum(), (~rel[ge]).sum()], [rel[re_].sum(), (~rel[re_]).sum()]])[1])
    keys = [k for k in P if P[k]]; pm = np.array([np.median(P[k]) for k in keys])
    holm, bh = multipletests(pm, method="holm")[1], multipletests(pm, method="fdr_bh")[1]
    print(f"3a. Fisher p (median over {R} cross-fit splits) and family correction ({len(keys)} contrasts): "
          f"{int((holm < .05).sum())} survive Holm, {int((bh < .05).sum())} survive BH; largest Holm p = {holm.max():.2g} ({keys[int(holm.argmax())]})")
    ORs = np.array(ORs)
    # ---- fix 3b: nested bootstrap, threshold re-fitted inside every replicate, halves assigned before resampling
    boots = []
    for _ in range(B):
        mt = C.break_ties(m0, rng); h = rng.random(n) < .5
        idx = rng.integers(0, n, n); hb = h[idx]; mb, yb = mt[idx], y4[idx]
        lamA, lamB = lam_of(mb, yb, hb), lam_of(mb, yb, ~hb)             # each resampled stay judged by a threshold fit on the OTHER half's resampled stays
        rel = np.where(hb, mb <= lamB, mb <= lamA)
        cb = np.where(yb == 1)[0]
        boots.append(np.exp(LogisticRegression(C=1e6, max_iter=500).fit(Xc[idx][cb], rel[cb].astype(int)).coef_[0]))
    boots = np.array(boots)
    print("3b. adjusted odds ratios that a CRITICAL patient is released (reference: ambulance/other, age 40-64, male, named term):")
    print("    OR = median over cross-fit splits; 95% CI = nested bootstrap (threshold re-fitted, no half overlap)")
    for j, c in enumerate(X.columns):
        print(f"    {c:16s} OR {np.median(ORs[:, j]):6.2f}   CI [{np.quantile(boots[:, j], .025):.2f}, {np.quantile(boots[:, j], .975):.2f}]")
