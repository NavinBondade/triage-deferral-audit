"""Language probes across 3 training seeds of staged Bio_ClinicalBERT (seed 0 = clinicalbert, seeds 1, 2 = clinicalbert_p1, _p2), with GBM as reference."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402

D, O, ALPHA, flat = ROOT / "data/processed", ROOT / "outputs", 0.05, np.ones(4)
meta = pd.read_csv(D / "meta_probe.csv.gz")
y, N = meta["y"].to_numpy(), len(meta)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
KINDS = ["clean", "upper", "abbr_expand", "abbr_contract", "typo", "reorder"]


def run(name):
    z, pr = np.load(O / f"scores_{name}.npz"), np.load(O / f"probe_scores_{name}.npz")
    lam = C.calibrate_threshold(C.trajectory_stat(z["S_cal"], flat)[z["y_cal"] == 1], ALPHA)

    def comp(kind):
        S = np.zeros((N, 4)); S[pr[f"probe_{kind}__row"], pr[f"probe_{kind}__stage"]] = pr[f"probe_{kind}__p"]
        return S
    out = {}
    clean = comp("clean")
    for kind in KINDS:
        S = comp(kind); st = C.trajectory_stat(S, flat)
        out[f"{kind}|auc"] = roc_auc_score(y, st); out[f"{kind}|miss"] = (st[y == 1] <= lam).mean()
        out[f"{kind}|rel"] = (st[y == 0] <= lam).mean(); out[f"{kind}|dl"] = np.mean(np.abs(logit(S) - logit(clean)))
    for s in (1, 2, 3):
        o, b, g = (pr[f"probe_cf_s{s}_{k}__p"] for k in ("orig", "bad", "good"))
        out[f"cf{s}|bg"] = np.mean(b > g); out[f"cf{s}|dbad"] = np.mean(logit(b) - logit(o)); out[f"cf{s}|dgood"] = np.mean(logit(g) - logit(o))
    return out


runs = {n: run(n) for n in ("clinicalbert", "clinicalbert_p1", "clinicalbert_p2") if (O / f"probe_scores_{n}.npz").exists()}
print(f"seeds available: {list(runs)}")
agg = lambda key: (np.mean([r[key] for r in runs.values()]), np.std([r[key] for r in runs.values()], ddof=1) if len(runs) > 1 else float("nan"))
print("\nCounterfactual evidence flips (newest-stage vitals abnormal vs normal), mean +- sd over seeds")
for s in (1, 2, 3):
    print(f"  stage {s}: bad>good {agg(f'cf{s}|bg')[0]:.3f}+-{agg(f'cf{s}|bg')[1]:.3f}   dlogit(bad) {agg(f'cf{s}|dbad')[0]:+.2f}+-{agg(f'cf{s}|dbad')[1]:.2f}"
          f"   dlogit(good) {agg(f'cf{s}|dgood')[0]:+.2f}+-{agg(f'cf{s}|dgood')[1]:.2f}")
print("\nWording robustness (threshold from clean 2014-16, alpha .05), mean +- sd over seeds")
print(f"  {'variant':14s}{'AUROC':>16s}{'miss':>16s}{'released':>16s}{'mean|dlogit|':>16s}")
for kind in KINDS:
    f = lambda k: "%.3f+-%.3f" % agg(f"{kind}|{k}")
    print(f"  {kind:14s}{f('auc'):>16s}{f('miss'):>16s}{f('rel'):>16s}{f('dl'):>16s}")
