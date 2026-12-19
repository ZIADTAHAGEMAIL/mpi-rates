"""Serial (single-process, no MPI) Monte Carlo pricing of a European call."""
from __future__ import annotations

import argparse
import json
import time

from black_scholes import black_scholes_call
from config import DEFAULT_CHUNK, OptionParams, add_model_args, params_from_args
from mc_core import PricingResult, format_report, simulate_payoff_stats, summarize
from random_utils import rank_generator


def price_serial(p: OptionParams, n: int, seed: int, chunk: int = DEFAULT_CHUNK):
    """Same computation as the MPI version with size=1 (stream of rank 0).
    Returns (PricingResult, elapsed_seconds)."""
    t0 = time.perf_counter()
    rng = rank_generator(seed, 0)
    cnt, s, ss = simulate_payoff_stats(rng, n, p, chunk)
    res = summarize(cnt, s, ss, p)
    return res, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_args(ap)
    ap.add_argument("--json", help="write result as JSON to this path")
    args = ap.parse_args()
    p = params_from_args(args)
    res, elapsed = price_serial(p, args.sims, args.seed, args.chunk)
    bs = black_scholes_call(p)
    print(format_report("SERIAL Monte Carlo European call", res, bs))
    print(f"Execution time         : {elapsed:.4f} s")
    print(f"Paths per second       : {args.sims / elapsed:,.0f}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"time_s": elapsed, "bs_price": bs, **res.__dict__}, f)


if __name__ == "__main__":
    main()
