"""Does the LLM add anything on top of the structured model? (CPU only)

Usage: python scripts/analyze_combo.py [llm_scores.jsonl ...]   (default: base LLM scores)
Random 3-way split per repetition: stacker-train / calibration / evaluation (stacker never sees cal or eval).
Per stage, stacker = logistic regression on [logit GBM, logit LLM]; compared with GBM alone and LLM alone,
all through the same conformal release rule. Release rate is among non-critical stays (class-conditional).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import conformal as C  # noqa: E402

files = sys.argv[1:] or [str(ROOT / "outputs/llm_scores.jsonl")]
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

for fn in files:
    rows = pd.DataFrame([json.loads(l) for l in open(fn)])
    piv = rows.pivot_table(index="row", columns="stage", values="p")
    y = rows.drop_duplicates("row").set_index("row")["y"].loc[piv.index].to_numpy()
    L = piv.fillna(0.5).to_numpy()
    G = F["B"]["p4"][0][piv.index.to_numpy()]
    print(f"\n##### LLM scores: {Path(fn).name}  (stays={len(y)}, critical={int(y.sum())})")
    print("single-stage AUROC (all stays)   S0     S1     S2     S3")
    print(f"{'LLM':32s}" + "".join(f"{roc_auc_score(y, L[:, t]):7.3f}" for t in range(4)))
    print(f"{'GBM':32s}" + "".join(f"{roc_auc_score(y, G[:, t]):7.3f}" for t in range(4)))

    REPS, flat = 200, np.ones(4)
    rng = np.random.default_rng(0)
    auc = {k: [[] for _ in range(4)] for k in ("combo", "gbm", "llm")}
    res = {a: {k: ([], []) for k in ("combo", "gbm", "llm")} for a in (0.05, 0.10)}
    for _ in range(REPS):
        part = rng.integers(0, 3, len(y))             # 0 = stacker train, 1 = calibration, 2 = evaluation
        tr, ca, ev = part == 0, part == 1, part == 2
        Z = np.zeros_like(G)
        for t in range(4):
            X = np.column_stack([logit(G[:, t]), logit(L[:, t])])
            Z[:, t] = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr]).predict_proba(X)[:, 1]
        sets = {"combo": Z, "gbm": G, "llm": L}
        for k, S in sets.items():
            for t in range(4):
                auc[k][t].append(roc_auc_score(y[ev], S[ev, t]))
            m = C.trajectory_stat(S, flat)
            for a in res:
                lam = C.calibrate_threshold(m[ca & (y == 1)], a)
                res[a][k][0].append((m[ev & (y == 1)] <= lam).mean())
                res[a][k][1].append((m[ev & (y == 0)] <= lam).mean())
    print("\nAUROC on held-out third (mean of %d splits)   S0     S1     S2     S3" % REPS)
    for k in ("llm", "gbm", "combo"):
        print(f"{k:32s}" + "".join(f"{np.mean(auc[k][t]):7.3f}" for t in range(4)))
    for a in res:
        print(f"\nalpha={a}: scorer      mean miss   non-critical released")
        for k in ("llm", "gbm", "combo"):
            print(f"          {k:8s}    {np.mean(res[a][k][0]):.4f}       {np.mean(res[a][k][1]):.3f}")
