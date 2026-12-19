import math

import numpy as np
import pytest

from black_scholes import black_scholes_call
from config import OptionParams
from mc_core import call_payoff, simulate_payoff_stats, summarize, terminal_prices
from random_utils import rank_generator

P = OptionParams()


def test_terminal_price_formula_z_zero():
    st = terminal_prices(np.array([0.0]), P)
    assert st[0] == pytest.approx(100 * math.exp((0.05 - 0.02) * 1.0))


def test_terminal_price_formula_z_one():
    st = terminal_prices(np.array([1.0]), P)
    assert st[0] == pytest.approx(100 * math.exp(0.03 + 0.2))


def test_payoff_values():
    pay = call_payoff(np.array([80.0, 100.0, 125.5]), 100.0)
    assert list(pay) == [0.0, 0.0, 25.5]


def test_payoff_never_negative():
    z = rank_generator(1, 0).standard_normal(10_000)
    assert (call_payoff(terminal_prices(z, P), P.k) >= 0).all()


def test_stats_match_direct_numpy_computation():
    n = 50_000
    cnt, s, ss = simulate_payoff_stats(rank_generator(7, 0), n, P, chunk=8_192)
    pay = call_payoff(terminal_prices(rank_generator(7, 0).standard_normal(n), P), P.k)
    assert cnt == n
    assert s == pytest.approx(pay.sum(), rel=1e-12)
    assert ss == pytest.approx((pay ** 2).sum(), rel=1e-12)


def test_chunk_size_does_not_change_the_result():
    a = simulate_payoff_stats(rank_generator(3, 0), 100_000, P, chunk=100_000)
    b = simulate_payoff_stats(rank_generator(3, 0), 100_000, P, chunk=7_777)
    assert a[0] == b[0] and a[1] == pytest.approx(b[1], rel=1e-12)


def test_discounting_and_known_payoffs():
    # payoffs 0,10,20,30 -> mean 15 -> price = exp(-rT)*15
    pay = np.array([0.0, 10.0, 20.0, 30.0])
    res = summarize(4, pay.sum(), (pay ** 2).sum(), P)
    assert res.price == pytest.approx(math.exp(-0.05) * 15)


def test_mc_price_close_to_black_scholes():
    cnt, s, ss = simulate_payoff_stats(rank_generator(99, 0), 2_000_000, P)
    res = summarize(cnt, s, ss, P)
    assert abs(res.price - black_scholes_call(P)) < 4 * res.std_error


def test_other_parameters_also_match_black_scholes():
    q = OptionParams(s0=90, k=110, r=0.03, sigma=0.35, t=0.5)
    cnt, s, ss = simulate_payoff_stats(rank_generator(5, 0), 2_000_000, q)
    res = summarize(cnt, s, ss, q)
    assert abs(res.price - black_scholes_call(q)) < 4 * res.std_error
