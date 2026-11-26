"""Drift experiment on real ED data: calibrate on 2014-16, deploy on 2017-19.

Compares, on the SAME held-out half of the deployment period:
  plain       calibration-period conformal rule (what run_baseline.py did)
  weighted    covariate-shift weights from unlabelled deployment covariates
  recent(m)   calibrate ONLY on m recent labelled critical cases from the deployment period
              (outcomes arrive within hours/days, so this is operationally realistic)
Also diagnoses where the shift is (covariates vs. outcome model).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402
from seqtriage import data as D  # noqa: E402
from seqtriage import drift  # noqa: E402

CACHE = ROOT / "data/processed/scores.pkl"
ALPHAS = [0.05, 0.10]
REPS = 300
RECENT_SIZES = [30, 60, 120, 250, 500, 1000]

if CACHE.exists():
    S, Y, X1, SUBJ = pickle.load(open(CACHE, "rb"))
else:
    df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
    sp = D.split_by_period(df)
    cv = CountVectorizer(binary=True, max_features=150, token_pattern=r"[a-z]{3,}")
    cv.fit(sp["train"]["chiefcomplaint"].fillna("").str.lower())
    tok = [f"tok_{t}" for t in cv.get_feature_names_out()]

    def with_tokens(d):
        X = cv.transform(d["chiefcomplaint"].fillna("").str.lower()).toarray().astype(np.float32)
        return pd.concat([d.reset_index(drop=True), pd.DataFrame(X, columns=tok)], axis=1)

    sp = {k: with_tokens(v) for k, v in sp.items()}
    stages = D.stage_columns(tok)
    S, Y, X1, SUBJ = {}, {}, {}, {}
    cols = list(stages.values())
    for k in ("tune", "cal", "test"):
        S[k] = np.zeros((len(sp[k]), len(cols)))
    for i, c in enumerate(cols):
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                             early_stopping=True, validation_fraction=0.1, random_state=0)
        clf.fit(sp["train"][c], sp["train"]["critical"])
        for k in S:
            S[k][:, i] = clf.predict_proba(sp[k][c])[:, 1]
    for k in S:
        Y[k] = sp[k]["critical"].to_numpy()
        X1[k] = sp[k][stages["S1_triage"]].to_numpy(dtype=float)
        SUBJ[k] = sp[k]["subject_id"].to_numpy()
    pickle.dump((S, Y, X1, SUBJ), open(CACHE, "wb"))

flat = np.ones(S["cal"].shape[1])

# ---------- where is the shift? ----------
m_cal = C.trajectory_stat(S["cal"][Y["cal"] == 1], flat)
m_test = C.trajectory_stat(S["test"][Y["test"] == 1], flat)
w_all, auc_all = drift.density_ratio(X1["cal"], X1["test"])
pos_c, pos_t = Y["cal"] == 1, Y["test"] == 1
_, auc_pos = drift.density_ratio(X1["cal"][pos_c], X1["test"][pos_t])
diag = {
    "domain_auc_all_patients": auc_all,
    "domain_auc_critical_only": auc_pos,
    "critical_rate_cal": float(Y["cal"].mean()), "critical_rate_test": float(Y["test"].mean()),
    "stat_quantiles_cal_critical(5/10/25%)": [float(np.quantile(m_cal, q)) for q in (.05, .10, .25)],
    "stat_quantiles_test_critical(5/10/25%)": [float(np.quantile(m_test, q)) for q in (.05, .10, .25)],
    "weights_ess_critical": C.effective_sample_size(w_all[pos_c]),
    "n_critical_cal": int(pos_c.sum()),
}
print("DIAGNOSTICS\n" + json.dumps(diag, indent=2))

# ---------- split deployment period into a labelled-recent pool and an evaluation half ----------
rng = np.random.default_rng(0)
subj = np.unique(SUBJ["test"])
rng.shuffle(subj)
pool_subj = set(subj[: len(subj) // 2])
in_pool = np.array([s in pool_subj for s in SUBJ["test"]])
S_pool, Y_pool = S["test"][in_pool], Y["test"][in_pool]
S_eval, Y_eval = S["test"][~in_pool], Y["test"][~in_pool]
pool_pos_idx = np.where(Y_pool == 1)[0]
print(f"\neval set: n={len(Y_eval):,}  critical={int(Y_eval.sum()):,};  recent pool critical={len(pool_pos_idx):,}")

results = {"diagnostics": diag}
for alpha in ALPHAS:
    r = {}
    plain = C.evaluate(C.calibrate(S["cal"], Y["cal"], alpha, flat), S_eval, Y_eval)
    wrule = C.calibrate_weighted(S["cal"], Y["cal"], alpha, flat, w_all)
    weighted = C.evaluate(wrule, S_eval, Y_eval)
    r["plain"], r["weighted"] = plain, weighted
    r["recent"] = {}
    for m in RECENT_SIZES:
        if m > len(pool_pos_idx):
            continue
        miss, rel = [], []
        for _ in range(REPS):
            pick = rng.choice(pool_pos_idx, size=m, replace=False)
            rule = C.SeqReleaseRule(lam=C.calibrate_threshold(C.trajectory_stat(S_pool[pick], flat), alpha),
                                    g=flat, alpha=alpha)
            ev = C.evaluate(rule, S_eval, Y_eval)
            miss.append(ev["miss_rate"]); rel.append(ev["release_rate_noncritical"])
        r["recent"][m] = {"miss_mean": float(np.mean(miss)), "miss_p90": float(np.quantile(miss, .9)),
                          "frac_runs_over_alpha": float(np.mean(np.array(miss) > alpha)),
                          "release_noncrit_mean": float(np.mean(rel))}
    results[str(alpha)] = r

    print(f"\n=== alpha={alpha}  (evaluated on the same held-out deployment half) ===")
    print(f"plain (calibrated 2014-16)      miss={plain['miss_rate']:.3f}  release_noncrit={plain['release_rate_noncritical']:.3f}")
    print(f"weighted (cov-shift weights)    miss={weighted['miss_rate']:.3f}  release_noncrit={weighted['release_rate_noncritical']:.3f}")
    print("recent-label window (mean over %d draws):" % REPS)
    for m, v in r["recent"].items():
        print(f"   m={m:5d} critical cases  miss mean={v['miss_mean']:.3f}  p90={v['miss_p90']:.3f}  "
              f"runs>alpha={v['frac_runs_over_alpha']:.2f}  release_noncrit={v['release_noncrit_mean']:.3f}")

(ROOT / "outputs").mkdir(exist_ok=True)
(ROOT / "outputs/drift_results.json").write_text(json.dumps(results, indent=2))
print("\nsaved outputs/drift_results.json")
