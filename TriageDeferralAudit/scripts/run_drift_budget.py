"""Drift-budget conformal calibration, tested walk-forward on real ED data.

Periods (patient anchor-year groups, approximate calendar order): P1 2008-10, P2 2011-13, P3 2014-16, P4 2017-19.

  Fold A (history): train P1 -> calibrate P2 -> deploy P3      measures inflation rho_A = miss/alpha
  Fold B (target) : train P1+P2 -> calibrate P3 -> deploy P4   where the budget is applied
  Fold A2         : train P1 -> calibrate P2 -> deploy P4      two-period lag, shows how drift grows with lag

Drift-budget rule: calibrate at alpha' = alpha / max(1, rho_A) instead of alpha.
Everything (history estimate, calibration, deployment) is bootstrapped over patients together.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

P1, P2, P3, P4 = ["2008 - 2010"], ["2011 - 2013"], ["2014 - 2016"], ["2017 - 2019"]
CACHE = ROOT / "data/processed/walkforward_scores.pkl"
B, ALPHAS = 2000, [0.05, 0.10]

if CACHE.exists():
    F = pickle.load(open(CACHE, "rb"))
else:
    df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
    fa = BL.fit_stage_scores(BL.period_frame(df, P1, dedup=False),
                             {"cal": BL.period_frame(df, P2, 1), "p3": BL.period_frame(df, P3, 2),
                              "p4": BL.period_frame(df, P4, 3)})
    fb = BL.fit_stage_scores(BL.period_frame(df, P1 + P2, dedup=False),
                             {"cal": BL.period_frame(df, P3, 4), "p4": BL.period_frame(df, P4, 5)})
    F = {"A": fa, "B": fb}
    pickle.dump(F, open(CACHE, "wb"))

flat = np.ones(4)
stat = lambda S: C.trajectory_stat(S, flat)
A_cal, A_p3, A_p4 = (F["A"][k] for k in ("cal", "p3", "p4"))
B_cal, B_p4 = F["B"]["cal"], F["B"]["p4"]
m = {k: (stat(S), y) for k, (S, y) in {"A_cal": A_cal, "A_p3": A_p3, "A_p4": A_p4, "B_cal": B_cal, "B_p4": B_p4}.items()}
print({k: f"n={len(y):,} critical={int(y.sum()):,}" for k, (_, y) in m.items()})


def boot_miss(cal_key, test_key, alpha, rng, a_prime=None):
    """One bootstrap replicate: calibrate at a_prime (default alpha), return miss and release rate."""
    sc, yc = m[cal_key]
    st, yt = m[test_key]
    pc, pt, nt = np.where(yc == 1)[0], np.where(yt == 1)[0], np.where(yt == 0)[0]
    bc = rng.choice(pc, len(pc), replace=True)
    lam = C.calibrate_threshold(sc[bc], alpha if a_prime is None else a_prime)
    bt = rng.choice(pt, len(pt), replace=True)
    bn = rng.choice(nt, len(nt), replace=True)
    return (st[bt] <= lam).mean(), (st[bn] <= lam).mean()


rng = np.random.default_rng(0)
res = {}
for alpha in ALPHAS:
    rho = {"A_lag1(P2->P3)": [], "A_lag2(P2->P4)": [], "B_lag1(P3->P4)": []}
    plain_B, plain_rel, budget_B, budget_rel, aprime = [], [], [], [], []
    for _ in range(B):
        mA, _ = boot_miss("A_cal", "A_p3", alpha, rng)
        mA2, _ = boot_miss("A_cal", "A_p4", alpha, rng)
        mB, relB = boot_miss("B_cal", "B_p4", alpha, rng)
        rho["A_lag1(P2->P3)"].append(mA / alpha); rho["A_lag2(P2->P4)"].append(mA2 / alpha); rho["B_lag1(P3->P4)"].append(mB / alpha)
        plain_B.append(mB); plain_rel.append(relB)
        ap = alpha / max(1.0, mA / alpha)          # drift budget from the PAST transition only
        aprime.append(ap)
        mb, relb = boot_miss("B_cal", "B_p4", alpha, rng, a_prime=ap)
        budget_B.append(mb); budget_rel.append(relb)
    plain_B, budget_B = np.array(plain_B), np.array(budget_B)
    r = {
        "rho_means": {k: float(np.mean(v)) for k, v in rho.items()},
        "alpha_prime_mean": float(np.mean(aprime)),
        "plain": {"miss": float(plain_B.mean()), "p_over": float((plain_B > alpha).mean()), "release_noncrit": float(np.mean(plain_rel))},
        "drift_budget": {"miss": float(budget_B.mean()), "p_over": float((budget_B > alpha).mean()), "release_noncrit": float(np.mean(budget_rel))},
    }
    res[str(alpha)] = r
    print(f"\n=== alpha={alpha} ===")
    print("inflation rho = miss/alpha:", {k: round(v, 3) for k, v in r["rho_means"].items()})
    print(f"drift-budget alpha' (from past transition only): {r['alpha_prime_mean']:.4f}")
    for k in ("plain", "drift_budget"):
        v = r[k]
        print(f"  {k:13s} miss={v['miss']:.4f}  P(miss>alpha)={v['p_over']:.2f}  non-critical released={v['release_noncrit']:.3f}")

(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs/drift_budget_results.json").write_text(json.dumps(res, indent=2))
print("\nsaved outputs/drift_budget_results.json")
