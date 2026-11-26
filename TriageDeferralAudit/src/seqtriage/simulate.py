"""Synthetic sequential triage scores, for testing the conformal guarantee.

Each patient has a hidden label y (critical or not). Over T stages a model's
risk score gets more informative (informativeness grows). Two switches mimic
failure modes studied in the project:
  * anchoring: later stages stop adding information (scores stay near stage 0)
  * shift:     the test population is harder than calibration (weaker signal)
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(
    n: int,
    T: int = 4,
    prevalence: float = 0.07,
    informativeness=(0.6, 1.0, 1.4, 1.8),
    anchoring: float = 0.0,
    persistent_sd: float = 0.8,
    noise_sd: float = 0.8,
    shift: float = 0.0,
    rng: np.random.Generator | None = None,
    x_mean: float | None = None,
    x_effect: float = 0.6,
):
    """If x_mean is given, a covariate x ~ N(x_mean, 1) weakens the signal for large x
    (informativeness * exp(-x_effect * x)), and (scores, y, x) is returned. Calibration with
    x_mean=0 and deployment with x_mean=1 is a pure covariate shift with known density ratio
    w(x) = exp(x - 0.5)."""
    rng = np.random.default_rng() if rng is None else rng
    d = np.asarray(informativeness, dtype=float)[:T]
    d_eff = ((1 - anchoring) * d + anchoring * d[0]) * (1 - shift)
    y = (rng.random(n) < prevalence).astype(int)
    sign = 2 * y - 1
    base = np.log(prevalence / (1 - prevalence))
    u = rng.normal(0, persistent_sd, (n, 1))   # patient-level noise shared by stages
    e = rng.normal(0, noise_sd, (n, T))        # stage-level noise
    if x_mean is None:
        return _sigmoid(base + d_eff[None, :] * sign[:, None] + u + e), y
    x = rng.normal(x_mean, 1.0, n)
    signal = d_eff[None, :] * np.exp(-x_effect * x)[:, None] * sign[:, None]
    return _sigmoid(base + signal + u + e), y, x
