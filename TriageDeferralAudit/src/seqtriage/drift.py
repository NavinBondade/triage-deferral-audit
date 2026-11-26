"""Density-ratio estimation for covariate-shift weights (calibration -> deployment)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def density_ratio(X_cal, X_deploy, clip_quantile: float = 0.99, seed: int = 0):
    """w(x) = p_deploy(x) / p_cal(x) for each calibration row, via a domain classifier.

    Cross-fitted so a row is never scored by a model that saw it. Weights are clipped at the
    given quantile (variance control) and returned with the domain-classifier AUROC; an AUROC
    near 0.5 means little covariate shift.
    """
    X = np.vstack([np.asarray(X_cal, dtype=float), np.asarray(X_deploy, dtype=float)])
    d = np.r_[np.zeros(len(X_cal)), np.ones(len(X_deploy))]
    clf = HistGradientBoostingClassifier(max_iter=120, max_depth=4, learning_rate=0.08, random_state=seed)
    p = cross_val_predict(clf, X, d, cv=3, method="predict_proba")[:, 1]
    auc = roc_auc_score(d, p)
    p_cal = np.clip(p[: len(X_cal)], 1e-4, 1 - 1e-4)
    w = p_cal / (1 - p_cal) * (len(X_cal) / len(X_deploy))
    w = np.minimum(w, np.quantile(w, clip_quantile))
    return w, float(auc)
