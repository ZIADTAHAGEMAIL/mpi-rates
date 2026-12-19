"""Real mpirun tests (skipped automatically if MPI is not installed)."""
import json
import math
import os
import subprocess
import tempfile

import pytest

from mpi_launch import build_command, detect_flavor
from serial import price_serial
from config import OptionParams

pytestmark = pytest.mark.mpi
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 2_000_000

if detect_flavor() == "none":
    pytest.skip("mpirun not available", allow_module_level=True)


def run(n_ranks, sims=N, seed=2024, extra=()):
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "o.json")
        cmd = build_command(n_ranks, [os.path.join(HERE, "distributed.py"), "--sims", str(sims),
                                      "--seed", str(seed), "--json", out, "--quiet", *extra])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert proc.returncode == 0, proc.stderr
        return json.load(open(out))


@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 5, 6])
def test_runs_with_1_to_6_ranks(ranks):
    o = run(ranks)
    assert o["ranks"] == ranks
    assert len(o["rank_counts"]) == ranks


@pytest.mark.parametrize("ranks", [1, 2, 3, 4, 5, 6])
def test_workload_distribution(ranks):
    o = run(ranks, sims=1_000_003)  # not divisible by most rank counts
    assert sum(o["rank_counts"]) == 1_000_003 == o["n"]
    assert max(o["rank_counts"]) - min(o["rank_counts"]) <= 1


@pytest.mark.parametrize("ranks", [2, 4, 6])
def test_each_rank_has_its_own_random_stream(ranks):
    fps = [tuple(f) for f in run(ranks, sims=10_000)["rank_fingerprints"]]
    assert len(set(fps)) == ranks


@pytest.mark.parametrize("ranks", [1, 3, 6])
def test_mpi_price_matches_black_scholes(ranks):
    o = run(ranks)
    assert abs(o["price"] - o["bs_price"]) < 4 * o["std_error"]
    assert o["ci_low"] < o["price"] < o["ci_high"]


@pytest.mark.parametrize("ranks", [2, 5])
def test_serial_and_distributed_agree_statistically(ranks):
    o = run(ranks, seed=11)
    ser, _ = price_serial(OptionParams(), N, 77)
    tol = 4 * math.sqrt(o["std_error"] ** 2 + ser.std_error ** 2)
    assert abs(o["price"] - ser.price) < tol


def test_result_is_reproducible_for_fixed_seed_and_ranks():
    a, b = run(4, seed=5), run(4, seed=5)
    assert a["price"] == b["price"]


def test_ranks_with_zero_work_do_not_break_reduce():
    o = run(6, sims=4)  # ranks 4 and 5 get no paths
    assert o["rank_counts"] == [1, 1, 1, 1, 0, 0] and o["n"] == 4
