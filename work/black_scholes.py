"""Exact Black-Scholes price of a European call (used as the accuracy reference)."""
from __future__ import annotations

import math

from config import OptionParams


def norm_cdf(x: float) -> float:
    """Standard normal CDF N(x) via the error function (no SciPy needed)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def d1_d2(p: OptionParams) -> tuple[float, float]:
    vol_sqrt_t = p.sigma * math.sqrt(p.t)
    d1 = (math.log(p.s0 / p.k) + (p.r + 0.5 * p.sigma ** 2) * p.t) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def black_scholes_call(p: OptionParams) -> float:
    """C = S0 N(d1) - K exp(-rT) N(d2)."""
    d1, d2 = d1_d2(p)
    return p.s0 * norm_cdf(d1) - p.k * math.exp(-p.r * p.t) * norm_cdf(d2)
