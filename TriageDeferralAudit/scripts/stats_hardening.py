"""Statistical hardening (CPU): every subgroup contrast tested against its reference with Fisher's exact test on cross-fitted releases of CRITICAL
patients, Holm-Bonferroni and Benjamini-Hochberg corrected across the whole family, with effect sizes (risk difference, Cohen's h, odds ratio).
Cross-fitting: each stay is judged with a threshold fitted on the other random half; results use 20 random splits (p-values from split 0,
risk differences averaged over splits). Also: stability of the headline gaps over splits."""
import sys, warnings
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seqtriage import audit, conformal as C  # noqa: E402

ALPHA, flat, REPS = 0.05, np.ones(4), 20
p3, p4, A = audit.context()
SC = audit.staged_scores()
rng = np.random.default_rng(1)
REFS = {"arrival": "AMBULANCE", "age band": "40-64", "sex": "Male", "specificity": audit.SPEC_GROUPS[0]}
for name, (Sc, yc, S4, y4) in SC.items():
    m, n = C.trajectory_stat(S4, flat), len(y4)
    rels = []
    for _ in range(REPS):
        h = rng.random(n) < 0.5
        la, lb = (C.calibrate_threshold(m[h & (y4 == 1)], ALPHA), C.calibrate_threshold(m[~h & (y4 == 1)], ALPHA))
        rels.append(np.where(h, m <= lb, m <= la))
    crit = y4 == 1
    rows = []
    for attr, ref in REFS.items():
        for g in np.unique(A[attr]):
            if g == ref: continue
            ge, re_ = crit & (A[attr] == g), crit & (A[attr] == ref)
            if ge.sum() < 40: continue
            a, b = rels[0][ge].sum(), (~rels[0][ge]).sum(); c, d = rels[0][re_].sum(), (~rels[0][re_]).sum()
            _, p = fisher_exact([[a, b], [c, d]])
            diffs = [r[ge].mean() - r[re_].mean() for r in rels]
            p1, p2 = np.mean([r[ge].mean() for r in rels]), np.mean([r[re_].mean() for r in rels])
            h_ = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
            orr = ((a + .5) * (d + .5)) / ((b + .5) * (c + .5))
            rows.append((attr, g, ref, int(ge.sum()), p1, p2, np.mean(diffs), np.std(diffs), h_, orr, p))
    pv = np.array([r[-1] for r in rows])
    holm, bh = multipletests(pv, method="holm")[1], multipletests(pv, method="fdr_bh")[1]
    print("\n" + "=" * 140 + f"\n{name}: miss rate of group vs reference among critical patients (cross-fitted, alpha=0.05); family size {len(rows)}\n" + "=" * 140)
    print(f"{'attribute':12s}{'group':26s}{'ref':14s}{'n_crit':>7s}{'miss':>8s}{'ref miss':>9s}{'diff':>8s}{'+-sd':>7s}{'Cohen h':>9s}{'OR':>7s}{'p':>10s}{'Holm p':>10s}{'BH q':>10s}  sig")
    for r, ph, pb in zip(rows, holm, bh):
        print(f"{r[0]:12s}{str(r[1]):26s}{str(r[2]):14s}{r[3]:7d}{r[4]:8.3f}{r[5]:9.3f}{r[6]:+8.3f}{r[7]:7.3f}{r[8]:+9.2f}{r[9]:7.2f}{r[10]:10.2g}{ph:10.2g}{pb:10.2g}  {'*' if ph < 0.05 else ''}")
    print(f"{int((holm < .05).sum())} of {len(rows)} contrasts survive Holm correction at 0.05; {int((bh < .05).sum())} survive BH FDR 0.05")
