"""Score the probe sets with the structured gradient-boosting model (CPU). Same training as walk-forward fold B (2008-13).

Complaint variants use the perturbed complaint strings saved by make_probe_sets.py (so GBM sees the identical text edits,
through its bag-of-words features). Counterfactual flips edit the same numeric fields as the text edits.
Output: outputs/probe_scores_gbm.npz  (keys: <variant> -> 7000x4 ; cf_s<s>_<orig|bad|good> -> n x 4)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import probes  # noqa: E402

D = ROOT / "data/processed"
df = pd.read_pickle(D / "cohort.pkl")
train = BL.period_frame(df, ["2008 - 2010", "2011 - 2013"], dedup=False)
p4 = BL.period_frame(df, ["2017 - 2019"], 5).reset_index(drop=True)
meta = pd.read_csv(D / "meta_probe.csv.gz")
cfi = np.load(D / "probe_cf_idx.npz")
base = p4.iloc[meta["p4_row"].to_numpy()].reset_index(drop=True)

evals = {}
for kind in probes.COMPLAINT_VARIANTS:
    f = base.copy()
    f["chiefcomplaint"] = meta[f"cc_{kind}"].to_numpy()
    evals[kind] = f
for s in (1, 2, 3):
    sub = base.iloc[cfi[f"s{s}"]]
    for kind in ("orig", "bad", "good"):
        f = sub.copy()
        if kind != "orig":
            for col, val in probes.VALUES[s][kind].items():
                f[col] = val
        evals[f"cf_s{s}_{kind}"] = f

res = BL.fit_stage_scores(train, evals)
np.savez(ROOT / "outputs/probe_scores_gbm.npz", **{k: S for k, (S, y) in res.items()})

F = pickle.load(open(D / "walkforward_scores.pkl", "rb"))
ref = F["B"]["p4"][0][meta["p4_row"].to_numpy()]
print("sanity: clean-variant scores reproduce the walk-forward GBM scores; max abs diff =", float(np.abs(res["clean"][0] - ref).max()))
for s in (1, 2, 3):
    o, b, g = (res[f"cf_s{s}_{k}"][0][:, s] for k in ("orig", "bad", "good"))
    print(f"GBM counterfactual stage {s}: n={len(o)}  bad>good {np.mean(b > g):.3f}   mean score orig {o.mean():.3f} bad {b.mean():.3f} good {g.mean():.3f}")
