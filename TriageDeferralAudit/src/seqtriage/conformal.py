"""Sequential, asymmetric conformal risk control for triage release decisions.

Setting
-------
A patient's information arrives in T stages. At every stage a model gives a risk
score s_t in [0, 1] (high = probably critical). The system may *release* a
patient (auto-treat as non-critical) or keep *deferring* (hand to a human).
Everyone not released by the last stage is deferred to a human.

Safety target (one-sided, class-conditional, over the WHOLE trajectory):

    P( patient is ever released | patient is critical ) <= alpha

Method
------
Release at the first stage t where  s_t <= lam * g_t,  with a fixed positive
stage profile g (so thresholds can be stricter early, looser late).
"Ever released"  <=>  min_t s_t / g_t <= lam.  That is a single trajectory-level
statistic m_i, so ordinary split conformal on the critical calibration cases
gives an exact finite-sample guarantee that already covers all T stages:
taking lam = the k-th smallest m_i among n critical calibration cases, with
k = floor(alpha * (n + 1)), gives P(m_new <= lam | critical) <= k/(n+1) <= alpha.

Why not calibrate each stage separately? Then the miss rates add up across
stages (up to ~T * alpha). `naive_per_step_*` below implements that baseline so
the difference can be shown.

Assumptions (the honest limits)
-------------------------------
* Calibration critical cases and test critical cases are exchangeable
  (same period, one stay per patient). Temporal drift breaks the guarantee;
  use `evaluate` on a later period to measure how much.
* The guarantee is about missed critical patients only. A rule that defers
  everyone satisfies it trivially, so always report the deferral rate too.
* `g` must be fixed before looking at the calibration data (choose it on a
  separate tuning split with `fit_profile`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def conformal_k(n: int, alpha: float) -> int:
    return int(np.floor(alpha * (n + 1)))


def calibrate_threshold(stat_critical, alpha: float) -> float:
    """k-th smallest statistic among critical calibration cases.

    Returns -inf (never release) when n is too small for the requested alpha,
    i.e. when floor(alpha * (n + 1)) < 1.
    """
    s = np.sort(np.asarray(stat_critical, dtype=float))
    k = conformal_k(len(s), alpha)
    if k < 1:
        return -np.inf
    return float(s[k - 1])


def break_ties(stat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random tie-breaking (needed for the exact guarantee P(m_new <= lam) <= k/(n+1), which assumes a continuous statistic).
    Adds noise far below the smallest gap between distinct values, so only exact ties are reordered (uniformly at random)."""
    stat = np.asarray(stat, dtype=float)
    u = np.unique(stat[np.isfinite(stat)])
    gap = np.min(np.diff(u)) if len(u) > 1 else 1.0
    return stat + rng.random(len(stat)) * gap * 1e-3


def trajectory_stat(scores: np.ndarray, g: np.ndarray) -> np.ndarray:
    """m_i = min_t s_{i,t} / g_t   (scores: N x T)."""
    return np.min(scores / np.asarray(g, dtype=float)[None, :], axis=1)


@dataclass
class SeqReleaseRule:
    lam: float
    g: np.ndarray
    alpha: float

    def release_step(self, scores: np.ndarray) -> np.ndarray:
        """First stage index at which each patient is released, or -1 if never."""
        ok = scores <= self.lam * np.asarray(self.g, dtype=float)[None, :]
        return np.where(ok.any(axis=1), ok.argmax(axis=1), -1)


def calibrate(scores_cal: np.ndarray, y_cal: np.ndarray, alpha: float, g=None) -> SeqReleaseRule:
    T = scores_cal.shape[1]
    g = np.ones(T) if g is None else np.asarray(g, dtype=float)
    m = trajectory_stat(scores_cal[y_cal == 1], g)
    return SeqReleaseRule(lam=calibrate_threshold(m, alpha), g=g, alpha=alpha)


def profile_family(T: int, betas=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0)):
    """g_t = exp(beta * t / (T-1)): beta=0 is a flat profile, larger = looser late."""
    t = np.arange(T) / max(T - 1, 1)
    return {b: np.exp(b * t) for b in betas}


def fit_profile(scores_tune, y_tune, alpha: float, betas=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0)):
    """Pick the profile with the highest release rate among non-critical tuning
    patients (at the lambda calibrated on the tuning set itself).

    Use a split that is disjoint from the calibration split used afterwards,
    otherwise the choice of g leaks into the guarantee.
    """
    T = scores_tune.shape[1]
    best_g, best_rate = None, -1.0
    for _, g in profile_family(T, betas).items():
        rule = calibrate(scores_tune, y_tune, alpha, g)
        rate = (rule.release_step(scores_tune[y_tune == 0]) >= 0).mean()
        if rate > best_rate:
            best_g, best_rate = g, rate
    return best_g


def evaluate(rule: SeqReleaseRule, scores: np.ndarray, y: np.ndarray) -> dict:
    """Safety and workload numbers for a release rule on a labelled set."""
    step = rule.release_step(scores)
    released = step >= 0
    crit = y == 1
    T = scores.shape[1]
    out = {
        "miss_rate": float(released[crit].mean()) if crit.any() else float("nan"),
        "n_critical": int(crit.sum()),
        "release_rate_noncritical": float(released[~crit].mean()),
        "defer_rate_overall": float(1 - released.mean()),
        "mean_release_step_noncritical": float(step[~crit & released].mean()) if (~crit & released).any() else float("nan"),
    }
    out["cum_release_by_step_noncritical"] = [
        float(((step[~crit] >= 0) & (step[~crit] <= t)).mean()) for t in range(T)
    ]
    return out


# ---- high-probability (PAC / calibration-conditional) version ----
#
# Standard conformal bounds the miss rate only ON AVERAGE over calibration sets: a single
# calibration set misses the target about half the time. For a safety claim we want
#     P_calibration( miss rate of THIS rule <= alpha ) >= 1 - delta.
# With lambda = k-th smallest statistic among n critical calibration cases, the true miss rate
# F(lambda) is distributed Beta(k, n-k+1), so  P(F(lambda) <= alpha) = P(Bin(n, alpha) >= k).
# We take the LARGEST k (= least conservative rule) with  P(Bin(n, alpha) <= k-1) <= delta.
# Exact in finite samples, same exchangeability assumption as above (and the same
# no-guarantee-under-drift caveat: pair it with recalibration on recent labels).

def pac_k(n: int, alpha: float, delta: float) -> int:
    from scipy.stats import binom
    ks = [k for k in range(1, n + 1) if binom.cdf(k - 1, n, alpha) <= delta]
    return max(ks) if ks else 0


def calibrate_threshold_pac(stat_critical, alpha: float, delta: float) -> float:
    s = np.sort(np.asarray(stat_critical, dtype=float))
    k = pac_k(len(s), alpha, delta)
    return -np.inf if k < 1 else float(s[k - 1])


def calibrate_pac(scores_cal, y_cal, alpha: float, delta: float, g=None) -> SeqReleaseRule:
    T = scores_cal.shape[1]
    g = np.ones(T) if g is None else np.asarray(g, dtype=float)
    m = trajectory_stat(scores_cal[y_cal == 1], g)
    return SeqReleaseRule(lam=calibrate_threshold_pac(m, alpha, delta), g=g, alpha=alpha)


# ---- covariate-shift correction: weighted conformal on the critical cases ----
#
# If only the distribution of covariates x moves between calibration and deployment
# (P(critical | x) fixed), the weights for the CRITICAL cases are proportional to
# r(x) = p_deploy(x) / p_cal(x): the prevalence factor is a constant and cancels after
# normalisation. r(x) can be estimated from UNLABELLED deployment covariates.
# The guarantee then holds under covariate shift (Tibshirani et al. 2019), not under
# shifts in P(critical | x) (e.g. changed documentation or care practice).

def weighted_threshold(stat_critical, weights, alpha: float) -> float:
    """Largest lambda with sum_{m_i <= lambda} w_i / (sum w + mean w) <= alpha."""
    m = np.asarray(stat_critical, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(m, kind="stable")
    m, w = m[order], w[order]
    cum = np.cumsum(w) / (w.sum() + w.mean())
    last = np.searchsorted(m, m, side="right") - 1      # ties: use the mass of the whole tie group
    ok = np.where(cum[last] <= alpha)[0]
    return -np.inf if len(ok) == 0 else float(m[ok[-1]])


def calibrate_weighted(scores_cal, y_cal, alpha: float, g=None, w_cal=None) -> SeqReleaseRule:
    T = scores_cal.shape[1]
    g = np.ones(T) if g is None else np.asarray(g, dtype=float)
    pos = y_cal == 1
    m = trajectory_stat(scores_cal[pos], g)
    w = np.ones(pos.sum()) if w_cal is None else np.asarray(w_cal, dtype=float)[pos]
    return SeqReleaseRule(lam=weighted_threshold(m, w, alpha), g=g, alpha=alpha)


def effective_sample_size(w) -> float:
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum())


# ---- baseline for comparison: calibrate every stage separately at level alpha ----

def naive_per_step_thresholds(scores_cal, y_cal, alpha: float) -> np.ndarray:
    return np.array([
        calibrate_threshold(scores_cal[y_cal == 1, t], alpha) for t in range(scores_cal.shape[1])
    ])


def naive_per_step_miss_rate(lams: np.ndarray, scores, y) -> float:
    released = (scores <= lams[None, :]).any(axis=1)
    return float(released[y == 1].mean())
