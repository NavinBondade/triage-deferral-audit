"""Probability calibration of the scorers on 2017-19 (CPU). Complaint-only models and the staged GBM are trained at the natural
prevalence; the staged fine-tuned language models were trained on a negative-subsampled set (22% critical), so their raw probabilities are
inflated by design and are reported only for transparency (conformal calibration does not depend on this)."""
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"


def ece(p, y, bins=15):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    ix = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return sum((ix == b).mean() * abs(p[ix == b].mean() - y[ix == b].mean()) for b in range(bins) if (ix == b).any())


rows = []
for f in sorted(O.glob("complaint_scores_*.npz")):
    z = np.load(f)
    rows.append((f"complaint-only: {f.stem.replace('complaint_scores_', '')}", z["S_p4"], z["y_p4"]))
F = pickle.load(open(ROOT / "data/processed/walkforward_scores.pkl", "rb"))
S4, y4 = F["B"]["p4"]
for s in (0, 3):
    rows.append((f"staged GBM S{s}", S4[:, s], y4))
for n in ("biobert", "clinicalbert"):
    z = np.load(O / f"scores_{n}.npz")
    for s in (0, 3):
        rows.append((f"staged {n} S{s} (trained at 22% prevalence)", z["S_p4"][:, s], z["y_p4"]))
print(f"{'scorer':58s}{'ECE':>8s}{'Brier':>8s}{'mean p':>9s}{'prevalence':>12s}")
for name, p, y in rows:
    print(f"{name:58s}{ece(p, y):8.4f}{brier_score_loss(y, p):8.4f}{p.mean():9.4f}{y.mean():12.4f}")
