"""Monte Carlo kernel shared by the serial and the MPI implementations.

Only three sufficient statistics are needed to price the option AND build the
confidence interval:  n, sum(payoff), sum(payoff^2).  They are additive, so
partial results of different ranks can be combined with a plain MPI_SUM reduce.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from config import DEFAULT_CHUNK, OptionParams

Z95 = 1.959963984540054  # two-sided 95 % normal quantile


def terminal_prices(z: np.ndarray, p: OptionParams) -> np.ndarray:
    """ST = S0 exp((r - sigma^2/2) T + sigma sqrt(T) Z)."""
    drift = (p.r - 0.5 * p.sigma ** 2) * p.t
    vol = p.sigma * math.sqrt(p.t)
    return p.s0 * np.exp(drift + vol * z)


def call_payoff(st: np.ndarray, k: float) -> np.ndarray:
    """max(ST - K, 0)."""
    return np.maximum(st - k, 0.0)


def simulate_payoff_stats(rng: np.random.Generator, n: int, p: OptionParams,
                          chunk: int = DEFAULT_CHUNK) -> tuple[int, float, float]:
    """Simulate `n` paths; return (count, sum of payoffs, sum of squared payoffs)."""
    count, total, total_sq = 0, 0.0, 0.0
    remaining = n
    while remaining > 0:
        m = min(chunk, remaining)
        pay = call_payoff(terminal_prices(rng.standard_normal(m), p), p.k)
        total += float(pay.sum())
        total_sq += float(np.dot(pay, pay))
        count += m
        remaining -= m
    return count, total, total_sq


@dataclass(frozen=True)
class PricingResult:
    n: int
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    payoff_mean: float
    payoff_std: float

    def contains(self, value: float) -> bool:
        return self.ci_low <= value <= self.ci_high


def summarize(n: int, total: float, total_sq: float, p: OptionParams,
              z: float = Z95) -> PricingResult:
    """Turn (n, sum, sum of squares) into price, standard error and 95 % CI.

    mean = sum/n,  s^2 = (sumsq - n mean^2)/(n-1)   (unbiased sample variance)
    price = e^{-rT} mean,   SE = e^{-rT} s / sqrt(n),   CI = price +- z SE
    """
    if n < 2:
        raise ValueError("need at least 2 samples for a variance estimate")
    mean = total / n
    var = max((total_sq - n * mean * mean) / (n - 1), 0.0)
    disc = math.exp(-p.r * p.t)
    price = disc * mean
    se = disc * math.sqrt(var / n)
    return PricingResult(n, price, se, price - z * se, price + z * se, mean, math.sqrt(var))


def format_report(title: str, res: PricingResult, bs_price: float) -> str:
    err = abs(res.price - bs_price)
    inside = "YES" if res.contains(bs_price) else "NO"
    return "\n".join([
        f"=== {title} ===",
        f"Paths simulated        : {res.n:,}",
        f"Monte Carlo price      : {res.price:.6f}",
        f"Black-Scholes price    : {bs_price:.6f}",
        f"Absolute error         : {err:.6f}",
        f"Standard error         : {res.std_error:.6f}",
        f"95% confidence interval: [{res.ci_low:.6f}, {res.ci_high:.6f}]",
        f"Black-Scholes inside CI: {inside}",
    ])
