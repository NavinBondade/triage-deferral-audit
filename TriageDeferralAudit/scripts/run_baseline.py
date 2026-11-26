"""Baseline: structured per-stage risk models + sequential conformal release rule on real ED data.

Reports, for each alpha: miss rate on the (later-period) test set, deferral rate, and how early
non-critical patients are released. Compares: ESI-only rule, flat profile, tuned profile, and the
(invalid) stage-wise calibration baseline. Also checks a same-period holdout (exchangeable) vs the
later-period test (drifted) to measure the effect of drift.
"""
import json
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

ALPHAS = [0.05, 0.10]
df = pd.read_pickle(ROOT / "data/processed/cohort.pkl")
sp = D.split_by_period(df)

# complaint tokens: vocabulary learned on TRAIN only
cv = CountVectorizer(binary=True, max_features=150, token_pattern=r"[a-z]{3,}", lowercase=True)
cv.fit(sp["train"]["chiefcomplaint"].fillna("").str.lower())
tok_cols = [f"tok_{t}" for t in cv.get_feature_names_out()]


def with_tokens(d):
    X = cv.transform(d["chiefcomplaint"].fillna("").str.lower()).toarray().astype(np.float32)
    return pd.concat([d.reset_index(drop=True), pd.DataFrame(X, columns=tok_cols)], axis=1)


sp = {k: with_tokens(v) for k, v in sp.items()}
stages = D.stage_columns(tok_cols)

models, scores = {}, {k: [] for k in ("tune", "cal", "test")}
for name, cols in stages.items():
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                         early_stopping=True, validation_fraction=0.1, random_state=0)
    clf.fit(sp["train"][cols], sp["train"]["critical"])
    models[name] = clf
    for k in scores:
        scores[k].append(clf.predict_proba(sp[k][cols])[:, 1])
S = {k: np.column_stack(v) for k, v in scores.items()}
Y = {k: sp[k]["critical"].to_numpy() for k in S}

print("AUROC by stage (test, later period):",
      {n: round(roc_auc_score(Y["test"], S["test"][:, i]), 4) for i, n in enumerate(stages)})
esi = lambda d: np.where(d["acuity"].isna(), 0.5, (5 - d["acuity"]) / 4.0)  # high = sicker
print("AUROC ESI (test):", round(roc_auc_score(Y["test"], esi(sp["test"])), 4))

# same-period exchangeable holdout: split the CAL period in two halves by patient (already patient-level)
rng = np.random.default_rng(1)
idx = rng.permutation(len(Y["cal"]))
a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]

results = {}
for alpha in ALPHAS:
    r = {}
    g_tuned = C.fit_profile(S["tune"], Y["tune"], alpha)
    for label, g in [("flat", np.ones(4)), ("tuned", g_tuned)]:
        # exchangeable check: calibrate on one half of cal, test on the other half
        rule_x = C.calibrate(S["cal"][a], Y["cal"][a], alpha, g)
        r[f"{label}_same_period"] = C.evaluate(rule_x, S["cal"][b], Y["cal"][b])
        # real use: calibrate on cal period, test on later period (drift)
        rule = C.calibrate(S["cal"], Y["cal"], alpha, g)
        r[f"{label}_later_period"] = C.evaluate(rule, S["test"], Y["test"])
    # invalid baseline: stage-wise calibration
    lams = C.naive_per_step_thresholds(S["cal"], Y["cal"], alpha)
    naive_rel = (S["test"] <= lams[None, :]).any(axis=1)
    r["naive_stagewise_later_period"] = {
        "miss_rate": float(naive_rel[Y["test"] == 1].mean()),
        "release_rate_noncritical": float(naive_rel[Y["test"] == 0].mean())}
    # ESI-only rule (single step, jitter to break ties so the conformal bound is valid)
    j = lambda d: esi(d) + np.random.default_rng(2).uniform(0, 1e-3, len(d))
    rule_e = C.calibrate(j(sp["cal"])[:, None], Y["cal"], alpha)
    r["esi_only_later_period"] = C.evaluate(rule_e, j(sp["test"])[:, None], Y["test"])
    r["tuned_profile_g"] = [float(x) for x in g_tuned]
    results[str(alpha)] = r

    print(f"\n=== alpha = {alpha} (target: miss rate <= {alpha}) ===")
    for k in ["esi_only_later_period", "flat_same_period", "flat_later_period",
              "tuned_same_period", "tuned_later_period", "naive_stagewise_later_period"]:
        v = r[k]
        print(f"{k:32s} miss={v['miss_rate']:.3f}  release_noncrit={v['release_rate_noncritical']:.3f}"
              + (f"  defer_overall={v['defer_rate_overall']:.3f}" if "defer_rate_overall" in v else ""))

out = ROOT / "outputs"
out.mkdir(exist_ok=True)
(out / "baseline_results.json").write_text(json.dumps(results, indent=2))
print("\nsaved outputs/baseline_results.json")
