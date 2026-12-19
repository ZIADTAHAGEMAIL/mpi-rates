"""Benchmark: serial baseline vs MPI with 1..6 ranks + accuracy/convergence study.

Outputs (CSV/JSON) go to --outdir (created at run time, default ./results):
  meta.json, serial_trials.csv, mpi_trials.csv, summary.csv, convergence.csv
Plots are produced afterwards by visualization.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import statistics as st
import subprocess
import sys
import tempfile
import time

from black_scholes import black_scholes_call
from config import DEFAULT_SEED, add_model_args, params_from_args
from mpi_launch import build_command, detect_flavor
from serial import price_serial

HERE = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.join(HERE, "distributed.py")


def run_mpi(n_ranks, args, p, sims, seed, hostfile, oversubscribe):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "r.json")
        prog = [DIST, "--sims", str(sims), "--seed", str(seed), "--chunk", str(args.chunk),
                "--s0", str(p.s0), "--k", str(p.k), "--r", str(p.r),
                "--sigma", str(p.sigma), "--t", str(p.t), "--json", out, "--quiet"]
        cmd = build_command(n_ranks, prog, hostfile=hostfile, oversubscribe=oversubscribe)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"mpirun failed ({' '.join(cmd)}):\n{proc.stderr}")
        with open(out) as f:
            return json.load(f)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_args(ap)
    ap.set_defaults(sims=50_000_000, seed=DEFAULT_SEED)
    ap.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--hostfile", help="MPI hostfile (e.g. hostfile for node0..node2)")
    ap.add_argument("--oversubscribe", action="store_true", default=None,
                    help="force --oversubscribe (default: automatic)")
    ap.add_argument("--skip-convergence", action="store_true")
    ap.add_argument("--conv-sims", type=int, nargs="+",
                    default=[10**3, 10**4, 10**5, 10**6, 10**7])
    ap.add_argument("--conv-reps", type=int, default=10)
    ap.add_argument("--conv-ranks", type=int, default=3)
    args = ap.parse_args()

    p = params_from_args(args)
    bs = black_scholes_call(p)
    os.makedirs(args.outdir, exist_ok=True)
    N = args.sims
    print(f"Workload: {N:,} paths per pricing, {args.trials} trials, ranks={args.ranks}")
    print(f"Black-Scholes reference price: {bs:.6f}   MPI flavor: {detect_flavor()}")

    # ---- serial baseline (plus one discarded warm-up) -------------------
    price_serial(p, min(N, 1_000_000), args.seed, args.chunk)
    serial_rows = []
    for tr in range(args.trials):
        res, t = price_serial(p, N, args.seed + tr, args.chunk)
        serial_rows.append({"trial": tr, "time_s": t, "price": res.price,
                            "std_error": res.std_error, "ci_low": res.ci_low,
                            "ci_high": res.ci_high, "bs_price": bs})
    t_serial = st.mean(r["time_s"] for r in serial_rows)
    print(f"serial: mean {t_serial:.4f} s")
    write_csv(os.path.join(args.outdir, "serial_trials.csv"), serial_rows)

    # ---- MPI runs ------------------------------------------------------
    mpi_rows, summary = [], []
    for k in args.ranks:
        run_mpi(k, args, p, min(N, 1_000_000), args.seed, args.hostfile, args.oversubscribe)  # warm-up
        times = []
        for tr in range(args.trials):
            o = run_mpi(k, args, p, N, args.seed + tr, args.hostfile, args.oversubscribe)
            times.append(o["time_s"])
            mpi_rows.append({
                "ranks": k, "trial": tr, "time_s": o["time_s"], "price": o["price"],
                "std_error": o["std_error"], "ci_low": o["ci_low"], "ci_high": o["ci_high"],
                "bs_price": bs, "paths_per_s": o["paths_per_s"],
                "valuations_per_s": o["valuations_per_s"],
                "max_rank_compute_s": max(o["rank_compute_times"]),
                "min_rank_compute_s": min(o["rank_compute_times"]),
                "hosts": "|".join(sorted(set(o["rank_hosts"])))})
        mt = st.mean(times)
        sd = st.stdev(times) if len(times) > 1 else 0.0
        speedup = t_serial / mt
        summary.append({"ranks": k, "mean_time_s": mt, "std_time_s": sd,
                        "serial_time_s": t_serial, "speedup": speedup,
                        "efficiency": speedup / k, "paths_per_s": N / mt,
                        "valuations_per_s": 1.0 / mt})
        print(f"ranks={k}: {mt:.4f} s  speedup={speedup:.2f}  eff={speedup / k:.2f}  "
              f"{N / mt:,.0f} paths/s")
    write_csv(os.path.join(args.outdir, "mpi_trials.csv"), mpi_rows)
    write_csv(os.path.join(args.outdir, "summary.csv"), summary)

    # ---- convergence: error vs number of simulations (MPI runs) ---------
    if not args.skip_convergence:
        conv = []
        for n in args.conv_sims:
            for rep in range(args.conv_reps):
                o = run_mpi(args.conv_ranks, args, p, n, 10_000 + 97 * rep + n % 89,
                            args.hostfile, args.oversubscribe)
                conv.append({"sims": n, "rep": rep, "price": o["price"],
                             "abs_error": abs(o["price"] - bs), "std_error": o["std_error"],
                             "ci_low": o["ci_low"], "ci_high": o["ci_high"],
                             "covered": int(o["ci_low"] <= bs <= o["ci_high"])})
            sub = [c for c in conv if c["sims"] == n]
            print(f"N={n:>10,}: mean|err|={st.mean(c['abs_error'] for c in sub):.5f} "
                  f"mean SE={st.mean(c['std_error'] for c in sub):.5f} "
                  f"coverage={sum(c['covered'] for c in sub)}/{len(sub)}")
        write_csv(os.path.join(args.outdir, "convergence.csv"), conv)

    with open(os.path.join(args.outdir, "meta.json"), "w") as f:
        json.dump({"params": p.__dict__, "sims": N, "trials": args.trials, "bs_price": bs,
                   "cpu_count": os.cpu_count(), "platform": platform.platform(),
                   "python": sys.version.split()[0], "mpi_flavor": detect_flavor(),
                   "hostfile": args.hostfile, "conv_ranks": args.conv_ranks,
                   "date": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    print(f"Data written to {args.outdir}/ ; now run: python3 visualization.py --outdir {args.outdir}")


if __name__ == "__main__":
    main()
