"""Fault-injection experiment: why every rank must NOT use the same seed.

      mpirun -n 4 python3 debug_seed_demo.py --mode naive
      mpirun -n 4 python3 debug_seed_demo.py --mode spawn

  naive : every rank calls default_rng(rep)            (WRONG - identical streams)
  spawn : rank r uses SeedSequence(rep).spawn_key=(r,) (what the project uses)

For `--reps` independent replications it prices the option with MPI_Reduce and
checks whether the reported 95 % CI contains the Black-Scholes price.
A correct implementation covers ~95 % of the time.
"""
from __future__ import annotations

import argparse

import numpy as np
from mpi4py import MPI

from black_scholes import black_scholes_call
from config import OptionParams
from mc_core import simulate_payoff_stats, summarize
from random_utils import local_count, rank_generator


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["naive", "spawn"], required=True)
    ap.add_argument("--sims", type=int, default=40_000)
    ap.add_argument("--reps", type=int, default=400)
    a = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    p = OptionParams()
    bs = black_scholes_call(p)
    covered, errs, ses = 0, [], []
    identical_partials = 0
    for rep in range(a.reps):
        rng = (np.random.default_rng(rep) if a.mode == "naive"
               else rank_generator(rep, rank))
        cnt, s, ss = simulate_payoff_stats(rng, local_count(a.sims, rank, size), p)
        loc = np.array([cnt, s, ss], dtype=np.float64)
        tot = np.zeros(3) if rank == 0 else None
        comm.Reduce(loc, tot, op=MPI.SUM, root=0)
        sums = comm.gather(s, root=0)
        if rank == 0:
            res = summarize(int(round(tot[0])), tot[1], tot[2], p)
            covered += res.contains(bs)
            errs.append(abs(res.price - bs)); ses.append(res.std_error)
            identical_partials += len(set(np.round(sums, 9))) == 1 and size > 1
    if rank == 0:
        print(f"mode={a.mode} ranks={size} sims/run={a.sims:,} replications={a.reps}")
        print(f"replications where all ranks returned identical partial sums: "
              f"{identical_partials}/{a.reps}")
        print(f"mean reported standard error : {np.mean(ses):.5f}")
        print(f"RMS actual error vs BS       : {np.sqrt(np.mean(np.square(errs))):.5f}")
        print(f"95% CI coverage of BS price  : {covered}/{a.reps} = {covered / a.reps:.1%}")


if __name__ == "__main__":
    main()
