"""Create the six result plots from the CSV files written by benchmark.py."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _num(v):
    try:
        return float(v)
    except ValueError:
        return v


def read_csv(path):
    with open(path) as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    a = ap.parse_args()
    d = a.outdir
    meta = json.load(open(os.path.join(d, "meta.json")))
    bs = meta["bs_price"]
    summ = read_csv(os.path.join(d, "summary.csv"))
    trials = read_csv(os.path.join(d, "mpi_trials.csv"))
    serial = read_csv(os.path.join(d, "serial_trials.csv"))
    ranks = [int(r["ranks"]) for r in summ]
    note = f"{meta['sims']:,} paths, {meta['cpu_count']} CPU core(s)"

    # 1. MC price vs Black-Scholes (first trial of each configuration, with 95% CI)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels, prices, errs = ["serial"], [serial[0]["price"]], [serial[0]["std_error"] * 1.959964]
    for k in ranks:
        t = next(x for x in trials if int(x["ranks"]) == k)
        labels.append(f"{k} rank{'s' if k > 1 else ''}"); prices.append(t["price"])
        errs.append(t["std_error"] * 1.959964)
    ax.errorbar(range(len(labels)), prices, yerr=errs, fmt="o", capsize=5,
                label="Monte Carlo price ± 95% CI")
    ax.axhline(bs, color="crimson", ls="--", label=f"Black-Scholes = {bs:.4f}")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_ylabel("European call price"); ax.set_title("Monte Carlo price vs Black-Scholes")
    ax.legend(); ax.grid(alpha=.3)
    save(fig, d, "1_price_vs_black_scholes.png")

    # 2. error vs number of simulations
    p2 = os.path.join(d, "convergence.csv")
    if os.path.exists(p2):
        conv = read_csv(p2)
        ns = sorted({int(c["sims"]) for c in conv})
        me = [st.mean(c["abs_error"] for c in conv if int(c["sims"]) == n) for n in ns]
        ms = [st.mean(c["std_error"] for c in conv if int(c["sims"]) == n) for n in ns]
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.loglog(ns, me, "o-", label="mean |MC − BS| (replications)")
        ax.loglog(ns, ms, "s--", label="mean standard error")
        c = math.exp(st.mean(math.log(e * math.sqrt(n)) for e, n in zip(me, ns)))  # least-squares fit
        ref = [c / math.sqrt(n) for n in ns]
        ax.loglog(ns, ref, ":", color="gray", label="O(1/√N) reference")
        ax.set_xlabel("number of simulated paths N"); ax.set_ylabel("price error")
        ax.set_title(f"Monte Carlo error vs N ({meta['conv_ranks']} MPI ranks)")
        ax.legend(); ax.grid(alpha=.3, which="both")
        save(fig, d, "2_error_vs_simulations.png")

    # 3-6 performance
    def line(y, ylabel, title, fname, ideal=None, ylim=None, err=None):
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.errorbar(ranks, y, yerr=err, fmt="o-", capsize=4, label="measured")
        if ideal is not None:
            ax.plot(ranks, ideal, "--", color="gray", label="ideal")
        ax.set_xlabel("number of MPI ranks"); ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\n({note})", fontsize=10)
        ax.set_xticks(ranks); ax.grid(alpha=.3); ax.legend()
        if ylim: ax.set_ylim(*ylim)
        save(fig, d, fname)

    line([r["mean_time_s"] for r in summ], "mean execution time (s)",
         "Execution time vs MPI ranks", "3_time_vs_ranks.png",
         ideal=[summ[0]["mean_time_s"] / k for k in ranks],
         err=[r["std_time_s"] for r in summ])
    line([r["speedup"] for r in summ], "speedup = T_serial / T_parallel",
         "Speedup vs MPI ranks", "4_speedup_vs_ranks.png", ideal=ranks)
    line([r["efficiency"] for r in summ], "efficiency = speedup / ranks",
         "Parallel efficiency vs MPI ranks", "5_efficiency_vs_ranks.png",
         ideal=[1] * len(ranks), ylim=(0, 1.15))
    line([r["valuations_per_s"] for r in summ], "option valuations per second",
         "Option-pricing throughput vs MPI ranks", "6_throughput_vs_ranks.png",
         ideal=[summ[0]["valuations_per_s"] * k for k in ranks])
    # also paths/s as a text-friendly second throughput figure
    line([r["paths_per_s"] / 1e6 for r in summ], "million paths per second",
         "Path throughput vs MPI ranks", "6b_paths_per_second_vs_ranks.png",
         ideal=[summ[0]["paths_per_s"] / 1e6 * k for k in ranks])


if __name__ == "__main__":
    main()
