"""LLM (llama3.2:3b, zero-shot) vs gradient-boosting scorer inside the sequential conformal framework.

Same stays, same random calibration/evaluation splits. Calibrate on half (critical cases only), evaluate on the other half.
Reports per-stage AUROC, how much the score changes when evidence is added (anchoring), and the safety/efficiency
trade-off at alpha with standard and PAC calibration. Release rate is among non-critical stays (class-conditional).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from seqtriage import baseline as BL  # noqa: E402
from seqtriage import conformal as C  # noqa: E402

rows = pd.DataFrame([json.loads(l) for l in open(ROOT / "outputs/llm_scores.jsonl")])
piv = rows.pivot_table(index="row", columns="stage", values="p")
y = rows.drop_duplicates("row").set_index("row")["y"].loc[piv.index].to_numpy()
nan_frac = float(rows["p"].isna().mean())
L = piv.fillna(0.5).to_numpy()

# GBM scores for the SAME stays (walk-forward fold B, trained on 2008-13)
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
G = F["B"]["p4"][0][piv.index.to_numpy()]
assert (F["B"]["p4"][1][piv.index.to_numpy()] == y).all()

print(f"stays={len(y):,} (critical={int(y.sum()):,})  LLM missing-token rate={nan_frac:.4f}\n")
print("AUROC by stage            S0     S1     S2     S3")
for name, S in (("LLM llama3.2:3b", L), ("GBM (structured)", G)):
    print(f"{name:22s}" + "".join(f"{roc_auc_score(y, S[:, t]):7.3f}" for t in range(4)))

# anchoring: does the LLM actually use later evidence?
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

print("\nAnchoring check: corr of logit-score at stage t with stage 0 (high = score barely moves)")
for name, S in (("LLM", L), ("GBM", G)):
    print(f"{name:5s}" + "".join(f" S{t}:{np.corrcoef(logit(S[:, 0]), logit(S[:, t]))[0, 1]:.2f}" for t in range(1, 4)))
print("Best single stage for LLM:", int(np.argmax([roc_auc_score(y, L[:, t]) for t in range(4)])),
      "| AUROC of trajectory-minimum statistic (what the release rule uses): LLM %.3f  GBM %.3f" % (
          roc_auc_score(y, C.trajectory_stat(L, np.ones(4))), roc_auc_score(y, C.trajectory_stat(G, np.ones(4)))))

# conformal comparison over random half/half splits
flat, REPS, DELTA = np.ones(4), 500, 0.10
rng = np.random.default_rng(0)
for alpha in (0.05, 0.10):
    print(f"\n=== alpha={alpha} (calibrate on half the critical cases; PAC delta={DELTA}) ===")
    print(f"{'scorer / calibration':26s}{'mean miss':>10s}{'P(>alpha)':>11s}{'released':>10s}{'mean step':>10s}")
    out = {}
    for name, S in (("LLM", L), ("GBM", G)):
        mstat = C.trajectory_stat(S, flat)
        for kind in ("standard", "pac"):
            miss, rel, step = [], [], []
            for _ in range(REPS):
                cal = rng.random(len(y)) < 0.5
                pc = mstat[cal & (y == 1)]
                lam = C.calibrate_threshold(pc, alpha) if kind == "standard" else C.calibrate_threshold_pac(pc, alpha, DELTA)
                ev = ~cal
                miss.append((mstat[ev & (y == 1)] <= lam).mean())
                rel.append((mstat[ev & (y == 0)] <= lam).mean())
                rule = C.SeqReleaseRule(lam=lam, g=flat, alpha=alpha)
                st = rule.release_step(S[ev & (y == 0)])
                step.append(st[st >= 0].mean() if (st >= 0).any() else np.nan)
            miss = np.array(miss)
            print(f"{name + ' ' + kind:26s}{miss.mean():10.4f}{np.mean(miss > alpha):11.2f}{np.mean(rel):10.3f}{np.nanmean(step):10.2f}")
