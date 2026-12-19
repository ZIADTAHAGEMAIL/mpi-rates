# Distributed Monte Carlo European Call Option Pricing with MPI

Prices a European call with Monte Carlo (Geometric Brownian Motion), serially and with MPI,
and checks the result against the exact Black-Scholes price. Only European call pricing is implemented.

## Layout (same as the course lab: config / source_code / work)
```
config/compose.yaml          3-node cluster (node0, node1, node2), same structure as the course compose
source_code/Dockerfile       node image (Open MPI, SSH, Python venv tools, user "student")
source_code/entrypoint.sh    starts sshd
work/                        the project; bind-mounted at /home/student/work on every node
  config.py  black_scholes.py  mc_core.py  serial.py  random_utils.py  distributed.py
  mpi_launch.py  benchmark.py  visualization.py  debug_seed_demo.py
  run_cluster.sh  hostfile  requirements.txt  pytest.ini
  tests/       91 correctness tests (including real mpirun jobs)
  results/     data, plots and logs from a real run
```
| Module | Purpose |
|---|---|
| `config.py` | Parameters (`OptionParams`), defaults, shared CLI arguments |
| `black_scholes.py` | Exact Black-Scholes call price |
| `mc_core.py` | GBM simulation, payoff, price, standard error, 95% CI |
| `serial.py` | Serial baseline |
| `random_utils.py` | Independent `SeedSequence` streams, workload split |
| `distributed.py` | MPI implementation (Bcast, Barrier, Wtime, Reduce) |
| `mpi_launch.py` | Builds `mpirun` commands for Open MPI / MPICH |
| `benchmark.py` | 1-6 rank benchmark + convergence study |
| `visualization.py` | Creates the plots |
| `debug_seed_demo.py` | Duplicate-seed fault-injection experiment |
| `run_cluster.sh`, `hostfile` | Run jobs across node0/node1/node2 |

## Run everything inside Docker (3 nodes: node0, node1, node2)
`config/compose.yaml` keeps the course structure: project `scx61-week1`, network `clusternet`, fixed container names,
the `ssh-keyscan` healthcheck on every node, node1/node2 start after node0 is healthy, node0 publishes `2222:22`.
The `work/` folder is bind-mounted at `/home/student/work` on every node, so all nodes see the same code and the same `.venv`.

```bash
# on your computer, from the project folder
cd config
docker compose up -d --build
docker compose ps                             # wait until node0, node1, node2 are "healthy"
docker compose exec -u student node0 bash     # shell on node0, starts in /home/student/work

# now inside node0:
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 serial.py --sims 10000000
mpirun -n 4 python3 distributed.py --sims 10000000     # add --oversubscribe if ranks > cores
python3 -m pytest -v
python3 benchmark.py --outdir results && python3 visualization.py --outdir results

# spread the ranks over all three nodes (uses ./hostfile, 2 slots per node)
./run_cluster.sh check                        # prints node0 / node1 / node2
./run_cluster.sh price                        # 6 ranks across the 3 nodes
python3 benchmark.py --hostfile hostfile --outdir results && python3 visualization.py --outdir results

# back on your computer (in config/)
docker compose down
```
Notes: without `--hostfile`, jobs use only node0. `./run_cluster.sh setup` = the venv + pip steps. The compose file keeps
the course's fixed container names and project name, so stop any other stack that uses them first. If your course already has
its own `source_code/Dockerfile`, keep it (see the comment at the top of ours for what it must provide).
Not tested here (no Docker in the development sandbox): `docker compose up --build` and real multi-node launching.
Tested: the exact venv/pip/serial/mpirun/pytest/benchmark/plot commands as a non-root user, the course's `ssh-keyscan`
healthcheck command against a real SSH server, and that `compose.yaml` parses identically to the course compose.

## Install and run without Docker (optional)
```bash
sudo apt update && sudo apt install -y openmpi-bin libopenmpi-dev python3 python3-pip python3-venv python3-dev build-essential
cd work && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
then the same commands as above.

## Method
- ST = S0·exp((r−σ²/2)T + σ√T·Z), payoff = max(ST−K, 0), price = e^(−rT)·mean(payoff).
- Each rank gets N/size paths (remainder spread over the lowest ranks), uses its own
  `SeedSequence(seed, spawn_key=(rank,))` stream and computes (count, Σpayoff, Σpayoff²).
- `MPI_Reduce(SUM)` combines these three numbers on rank 0, which computes price, standard error
  (e^(−rT)·s/√N) and the 95% CI (price ± 1.96·SE).
- Serial and MPI results are compared statistically, not for exact equality, because they use different random samples.

## Results (real run, sandbox with 1 CPU core)
- 91 tests passed (`results/test_results.txt`).
- 50M paths, 5 trials: serial 1.168 s; 1 rank 1.154 s; 6 ranks 1.351 s. Speedup was 0.86–1.04 because all ranks
  shared one core, so these numbers do NOT show real scaling. Re-run `benchmark.py` on a multi-core machine or the cluster.
- Accuracy: 10M-path MPI price 10.4512 vs Black-Scholes 10.4506, SE 0.0047, exact price inside the 95% CI.
  Convergence study: error falls roughly as 1/√N and the CI covered Black-Scholes in 47 of 50 runs.
- Docker, the 3-node cluster and `run_cluster.sh` were not tested in the development sandbox.

## Technical challenges (evidence in `work/results/`)
1. Launch failures (real): `mpirun -n 6` on one slot exited with code 1 ("not enough slots"), and mpirun refuses to
   run as root. `mpi_launch.py` adds `--oversubscribe` / `--allow-run-as-root` automatically. After the fix the 6-rank run exits 0
   (`work/results/debug_launch_failure_output.txt`).
2. Duplicate seeds (controlled fault-injection experiment, not a bug in the shipped code): with the same seed on every rank all
   400 runs had identical partial sums and the CI covered Black-Scholes 67.5% of the time; with `SeedSequence` streams
   coverage was 94.5% (`debug_seed_demo_output.txt`).

## Discussion answers (short)
- Simulated random quantity: standard normal Z, driving the terminal price ST.
- Price = discounted average payoff because the price is the risk-neutral expected discounted payoff.
- Monte Carlo is used because it scales to payoffs without closed forms; Black-Scholes is used here only to validate it.
- `MPI_Reduce` sums each rank's partial statistics onto the root.
- Speedup is below the rank count because of process start/sync cost, Reduce/Barrier, unequal load, shared CPU or memory bandwidth, and (in this sandbox) only one core.
