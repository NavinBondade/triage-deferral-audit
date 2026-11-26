"""Is the 'normal vitals barely lower risk' asymmetry a floor effect? Split counterfactual responses by the ORIGINAL risk level.
Usage: python scripts/analyze_cf_floor.py [biobert ...]   (GBM always included)
For patients who start at HIGH risk, reassuring newest vitals should lower the score a lot if the model integrates reassurance.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O, D = ROOT / "outputs", ROOT / "data/processed"
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
bins = [(0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]
models = {"GBM": (np.load(O / "probe_scores_gbm.npz"), "gbm")}
for n in sys.argv[1:]:
    models[n] = (np.load(O / f"probe_scores_{n}.npz"), "lm")


def cf(pr, kind, s, k):
    return pr[f"cf_s{s}_{k}"][:, s] if kind == "gbm" else pr[f"probe_cf_s{s}_{k}__p"]


print("Counterfactual response by ORIGINAL risk level: share of patients whose score moves the right way, and mean score change")
print(f"{'model':9s}{'stage':>6s}{'orig risk':>12s}{'n':>6s}  {'good: lower':>12s} {'mean dp(good)':>14s}  {'bad: higher':>12s} {'mean dp(bad)':>13s}")
for name, (pr, kind) in models.items():
    for s in (1, 2, 3):
        o, b, g = (cf(pr, kind, s, k) for k in ("orig", "bad", "good"))
        for lo, hi in bins:
            m = (o >= lo) & (o < hi)
            if m.sum() < 30:
                continue
            print(f"{name:9s}{s:6d}{f'{lo:.2f}-{min(hi,1):.2f}':>12s}{m.sum():6d}  {np.mean(g[m] < o[m]):12.3f} {np.mean(g[m] - o[m]):14.3f}  {np.mean(b[m] > o[m]):12.3f} {np.mean(b[m] - o[m]):13.3f}")
    print()
