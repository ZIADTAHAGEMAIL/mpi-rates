"""Shared model parameters, defaults and command-line helpers."""
from __future__ import annotations

import argparse
from dataclasses import dataclass

DEFAULT_SIMS = 10_000_000
DEFAULT_SEED = 12345
DEFAULT_CHUNK = 1_000_000  # paths simulated per NumPy batch (bounds memory use)


@dataclass(frozen=True)
class OptionParams:
    """European call option + Geometric Brownian Motion parameters."""

    s0: float = 100.0     # initial stock price
    k: float = 100.0      # strike price
    r: float = 0.05       # risk-free rate
    sigma: float = 0.20   # volatility
    t: float = 1.0        # time to maturity (years)

    def __post_init__(self):
        if self.s0 <= 0 or self.k <= 0:
            raise ValueError("s0 and k must be positive")
        if self.sigma <= 0 or self.t <= 0:
            raise ValueError("sigma and t must be positive")


def add_model_args(parser: argparse.ArgumentParser) -> None:
    d = OptionParams()
    parser.add_argument("--s0", type=float, default=d.s0, help="initial stock price")
    parser.add_argument("--k", type=float, default=d.k, help="strike price")
    parser.add_argument("--r", type=float, default=d.r, help="risk-free rate")
    parser.add_argument("--sigma", type=float, default=d.sigma, help="volatility")
    parser.add_argument("--t", type=float, default=d.t, help="maturity in years")
    parser.add_argument("--sims", type=int, default=DEFAULT_SIMS,
                        help="TOTAL number of Monte Carlo paths")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="root seed")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                        help="paths per NumPy batch")


def params_from_args(args: argparse.Namespace) -> OptionParams:
    return OptionParams(s0=args.s0, k=args.k, r=args.r, sigma=args.sigma, t=args.t)
