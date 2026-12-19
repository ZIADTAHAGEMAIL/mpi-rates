"""Distributed (MPI) Monte Carlo pricing of a European call.

Run:  mpirun -n 4 python3 distributed.py --sims 10000000

Communication pattern
  rank 0 --MPI_Bcast--> all : configuration (parameters, N, seed, chunk)
  all    --MPI_Barrier-->   : common start line before MPI_Wtime
  every rank simulates its own share with its own independent stream
  all    --MPI_Reduce(SUM)--> rank 0 : [count, sum payoff, sum payoff^2]
  rank 0 computes price, standard error, 95 % CI and compares with Black-Scholes
"""
from __future__ import annotations

import argparse
import json
import socket

import numpy as np
from mpi4py import MPI

from black_scholes import black_scholes_call
from config import OptionParams, add_model_args, params_from_args
from mc_core import format_report, simulate_payoff_stats, summarize
from random_utils import local_count, rank_generator, stream_fingerprint


def run_distributed(comm, p: OptionParams, n_total: int, seed: int, chunk: int):
    """Price the option on `comm`.  Returns a dict on rank 0, None elsewhere."""
    rank, size = comm.Get_rank(), comm.Get_size()

    # 1. configuration is known only to the root; broadcast it (MPI_Bcast)
    config = None
    if rank == 0:
        config = {"params": p.__dict__, "n_total": n_total, "seed": seed, "chunk": chunk}
    config = comm.bcast(config, root=0)
    p = OptionParams(**config["params"])
    n_total, seed, chunk = config["n_total"], config["seed"], config["chunk"]

    # 2. workload + independent stream (no communication needed)
    n_local = local_count(n_total, rank, size)
    fingerprint = stream_fingerprint(seed, rank)
    rng = rank_generator(seed, rank)

    # 3. synchronise, then time (MPI_Barrier / MPI_Wtime)
    comm.Barrier()
    t_start = MPI.Wtime()

    c0 = MPI.Wtime()
    cnt, s, ss = simulate_payoff_stats(rng, n_local, p, chunk)
    t_compute = MPI.Wtime() - c0

    # 4. combine partial statistics on the root (MPI_Reduce with MPI_SUM)
    local = np.array([cnt, s, ss], dtype=np.float64)
    total = np.zeros(3, dtype=np.float64) if rank == 0 else None
    comm.Reduce(local, total, op=MPI.SUM, root=0)

    comm.Barrier()
    elapsed = MPI.Wtime() - t_start

    # 5. diagnostics (outside the timed region)
    counts = comm.gather(cnt, root=0)
    ctimes = comm.gather(t_compute, root=0)
    prints = comm.gather(fingerprint, root=0)
    hosts = comm.gather(socket.gethostname(), root=0)
    if rank != 0:
        return None

    res = summarize(int(round(total[0])), total[1], total[2], p)
    return {
        "ranks": size, "n_total": n_total, "seed": seed,
        "time_s": elapsed, "bs_price": black_scholes_call(p), **res.__dict__,
        "rank_counts": counts, "rank_compute_times": ctimes,
        "rank_fingerprints": prints, "rank_hosts": hosts,
        "paths_per_s": n_total / elapsed, "valuations_per_s": 1.0 / elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--json", help="rank 0 writes the result as JSON to this path")
    ap.add_argument("--quiet", action="store_true", help="no console report")
    args = ap.parse_args()

    comm = MPI.COMM_WORLD
    out = run_distributed(comm, params_from_args(args), args.sims, args.seed, args.chunk)
    if comm.Get_rank() != 0:
        return
    if not args.quiet:
        from mc_core import PricingResult
        res = PricingResult(out["n"], out["price"], out["std_error"], out["ci_low"],
                            out["ci_high"], out["payoff_mean"], out["payoff_std"])
        print(format_report(f"MPI Monte Carlo European call ({out['ranks']} ranks)",
                            res, out["bs_price"]))
        print(f"Execution time         : {out['time_s']:.4f} s")
        print(f"Paths per second       : {out['paths_per_s']:,.0f}")
        print(f"Option valuations / s  : {out['valuations_per_s']:.4f}")
        for r, (c, t, h) in enumerate(zip(out["rank_counts"], out["rank_compute_times"],
                                          out["rank_hosts"])):
            print(f"  rank {r}: {c:>12,} paths  compute {t:.4f} s  on {h}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
