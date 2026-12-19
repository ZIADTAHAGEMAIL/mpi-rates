import math

import numpy as np
import pytest

from black_scholes import black_scholes_call
from config import OptionParams
from mc_core import Z95, simulate_payoff_stats, summarize
from random_utils import rank_generator

P = OptionParams()


def test_standard_error_and_ci_formula():
    rng = np.random.default_rng(0)
    pay = rng.exponential(10, 1000)
    res = summarize(len(pay), pay.sum(), (pay ** 2).sum(), P)
    disc = math.exp(-P.r * P.t)
    assert res.payoff_std == pytest.approx(pay.std(ddof=1), rel=1e-9)
    assert res.std_error == pytest.approx(disc * pay.std(ddof=1) / math.sqrt(1000), rel=1e-9)
    assert res.ci_high - res.price == pytest.approx(Z95 * res.std_error)
    assert res.price - res.ci_low == pytest.approx(Z95 * res.std_error)


def test_constant_payoffs_give_zero_width_interval():
    res = summarize(100, 500.0, 2500.0, P)  # all payoffs = 5
    assert res.std_error == pytest.approx(0.0, abs=1e-9)


def test_needs_two_samples():
    with pytest.raises(ValueError):
        summarize(1, 1.0, 1.0, P)


def test_merging_partial_statistics_equals_global_statistics():
    """This is exactly what MPI_Reduce(SUM) relies on."""
    rng = np.random.default_rng(1)
    pay = rng.exponential(5, 9_000)
    parts = np.array_split(pay, 4)
    loc = np.array([[len(x), x.sum(), (x ** 2).sum()] for x in parts]).sum(axis=0)
    merged = summarize(int(loc[0]), loc[1], loc[2], P)
    whole = summarize(len(pay), pay.sum(), (pay ** 2).sum(), P)
    assert merged.price == pytest.approx(whole.price, rel=1e-12)
    assert merged.std_error == pytest.approx(whole.std_error, rel=1e-9)


def test_se_shrinks_like_one_over_sqrt_n():
    a = simulate_payoff_stats(rank_generator(1, 0), 100_000, P)
    b = simulate_payoff_stats(rank_generator(2, 0), 1_600_000, P)
    se_a, se_b = summarize(*a, P).std_error, summarize(*b, P).std_error
    assert se_a / se_b == pytest.approx(4.0, rel=0.05)


def test_empirical_coverage_is_about_95_percent():
    """300 independent replications; the CI must contain Black-Scholes ~95 % of the time."""
    bs, hits, reps = black_scholes_call(P), 0, 300
    for seed in range(reps):
        res = summarize(*simulate_payoff_stats(rank_generator(seed, 0), 20_000, P), P)
        hits += res.contains(bs)
    assert 0.90 <= hits / reps <= 0.99
