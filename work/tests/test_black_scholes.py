import math

from black_scholes import black_scholes_call, norm_cdf
from config import OptionParams


def test_norm_cdf_known_values():
    assert norm_cdf(0) == 0.5
    assert abs(norm_cdf(1.96) - 0.9750021) < 1e-6
    assert abs(norm_cdf(-1.0) - 0.1586553) < 1e-6


def test_reference_price():
    # textbook value for S=K=100, r=5%, sigma=20%, T=1
    assert abs(black_scholes_call(OptionParams()) - 10.450583572) < 1e-6


def test_deep_in_the_money_is_intrinsic_value():
    p = OptionParams(s0=300, k=100)
    assert abs(black_scholes_call(p) - (300 - 100 * math.exp(-0.05))) < 1e-6


def test_price_increases_with_volatility_and_spot():
    base = black_scholes_call(OptionParams())
    assert black_scholes_call(OptionParams(sigma=0.4)) > base
    assert black_scholes_call(OptionParams(s0=110)) > base
