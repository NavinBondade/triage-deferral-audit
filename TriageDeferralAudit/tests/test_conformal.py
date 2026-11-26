import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seqtriage import conformal as C  # noqa: E402
from seqtriage.simulate import simulate  # noqa: E402


def _one_trial(rng, alpha, n_cal=4000, n_test=4000, shift=0.0, anchoring=0.0, g=None):
    s_cal, y_cal = simulate(n_cal, rng=rng, anchoring=anchoring)
    s_te, y_te = simulate(n_test, rng=rng, anchoring=anchoring, shift=shift)
    rule = C.calibrate(s_cal, y_cal, alpha, g)
    return C.evaluate(rule, s_te, y_te)["miss_rate"]


def test_k_and_tiny_n():
    assert C.conformal_k(99, 0.05) == 5
    # too few critical cases for alpha: must never release
    assert C.calibrate_threshold(np.array([0.1, 0.2, 0.3]), 0.05) == -np.inf


def test_never_release_when_lambda_is_minus_inf():
    rule = C.SeqReleaseRule(lam=-np.inf, g=np.ones(3), alpha=0.05)
    assert (rule.release_step(np.zeros((5, 3))) == -1).all()


def test_guarantee_holds_exchangeable():
    rng = np.random.default_rng(0)
    for alpha in (0.05, 0.10):
        miss = np.mean([_one_trial(rng, alpha) for _ in range(150)])
        # exact guarantee is miss <= alpha on average; allow Monte-Carlo noise
        assert miss <= alpha + 0.01, (alpha, miss)


def test_guarantee_holds_with_profile_and_anchoring():
    rng = np.random.default_rng(1)
    g = C.profile_family(4)[1.0]
    miss = np.mean([_one_trial(rng, 0.05, g=g, anchoring=0.8) for _ in range(150)])
    assert miss <= 0.05 + 0.01, miss


def test_naive_per_step_violates_but_trajectory_stat_does_not():
    rng = np.random.default_rng(2)
    alpha, naive, ours = 0.05, [], []
    for _ in range(150):
        s_cal, y_cal = simulate(4000, rng=rng)
        s_te, y_te = simulate(4000, rng=rng)
        naive.append(C.naive_per_step_miss_rate(C.naive_per_step_thresholds(s_cal, y_cal, alpha), s_te, y_te))
        ours.append(C.evaluate(C.calibrate(s_cal, y_cal, alpha), s_te, y_te)["miss_rate"])
    assert np.mean(naive) > alpha + 0.02        # stage-wise calibration overshoots
    assert np.mean(ours) <= alpha + 0.01


def test_shift_breaks_the_guarantee():
    rng = np.random.default_rng(3)
    miss = np.mean([_one_trial(rng, 0.05, shift=0.5) for _ in range(100)])
    assert miss > 0.05 + 0.02  # documents the limit: drift voids the guarantee


def test_pac_k_properties():
    assert C.pac_k(10, 0.05, 0.1) == 0                       # too few cases: never release
    for n in (100, 500, 2000):
        assert C.pac_k(n, 0.05, 0.05) <= C.pac_k(n, 0.05, 0.1) <= C.conformal_k(n, 0.05)
    # the relative safety margin shrinks like 1/sqrt(n): PAC approaches plain conformal as n grows
    gap = lambda n: 1 - C.pac_k(n, 0.05, 0.1) / C.conformal_k(n, 0.05)
    assert gap(200) > gap(2000) > gap(20000) > 0
    assert gap(20000) < 0.05


def test_pac_guarantee_holds_with_high_probability():
    rng = np.random.default_rng(6)
    alpha, delta = 0.05, 0.10
    s_t, y_t = simulate(300000, rng=rng)                     # one big test set = the "true" miss rate
    over_plain, over_pac = [], []
    for _ in range(250):
        s_c, y_c = simulate(6000, rng=rng)                   # ~420 critical calibration cases
        over_plain.append(C.evaluate(C.calibrate(s_c, y_c, alpha), s_t, y_t)["miss_rate"] > alpha)
        over_pac.append(C.evaluate(C.calibrate_pac(s_c, y_c, alpha, delta), s_t, y_t)["miss_rate"] > alpha)
    assert np.mean(over_plain) > 0.3                         # plain conformal: wrong about half the time
    assert np.mean(over_pac) <= delta + 0.05                 # PAC rule: wrong at most ~delta of the time


def test_weighted_equals_unweighted_when_weights_are_one():
    rng = np.random.default_rng(4)
    s, y = simulate(5000, rng=rng)
    for alpha in (0.05, 0.1):
        a = C.calibrate(s, y, alpha)
        b = C.calibrate_weighted(s, y, alpha, w_cal=np.ones(len(y)))
        assert a.lam == b.lam


def test_weighted_conformal_repairs_covariate_shift():
    rng = np.random.default_rng(5)
    alpha, plain, weighted = 0.05, [], []
    for _ in range(60):
        s_c, y_c, x_c = simulate(20000, rng=rng, x_mean=0.0)
        s_t, y_t, _ = simulate(20000, rng=rng, x_mean=1.0)
        w = np.exp(x_c - 0.5)                      # exact density ratio N(1,1)/N(0,1)
        plain.append(C.evaluate(C.calibrate(s_c, y_c, alpha), s_t, y_t)["miss_rate"])
        weighted.append(C.evaluate(C.calibrate_weighted(s_c, y_c, alpha, w_cal=w), s_t, y_t)["miss_rate"])
    assert np.mean(plain) > alpha + 0.02           # covariate shift breaks the plain rule
    assert np.mean(weighted) <= alpha + 0.012      # weighting restores the bound


def test_break_ties_orders_only_exact_ties():
    rng = np.random.default_rng(0)
    m = np.array([0.1, 0.1, 0.1, 0.2, 0.2, 0.5])
    out = C.break_ties(m, rng)
    assert np.all(np.argsort(out, kind="stable")[[0, 1, 2]] < 3) and np.all(out[:3] < 0.2) and np.all(out[3:5] < 0.5) and len(set(out)) == 6


def test_tied_scores_guarantee_with_tie_breaking():
    rng = np.random.default_rng(1)
    miss = []
    for _ in range(300):
        m = np.round(rng.random(400), 1)                      # heavy ties
        cal, new = C.break_ties(m[:200], rng), C.break_ties(m[200:], rng)
        miss.append((new <= C.calibrate_threshold(cal, 0.1)).mean())
    assert np.mean(miss) <= 0.1 + 0.01
