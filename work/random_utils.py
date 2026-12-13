"""Independent random streams and workload splitting for MPI ranks.

Why not ``default_rng(seed)`` on every rank?  All ranks would then draw the
SAME numbers, so the "parallel" run would repeat one simulation `size` times.
Instead every rank derives its generator from a child of one root
``SeedSequence``; children are guaranteed (by NumPy's design) to be
statistically independent, and the result is reproducible for a given
(seed, number of ranks).
"""
from __future__ import annotations

import numpy as np


def rank_seed_sequence(seed: int, rank: int) -> np.random.SeedSequence:
    """Child `rank` of SeedSequence(seed).

    ``SeedSequence(seed).spawn(n)[rank]`` is the same object as building the
    child directly with spawn_key=(rank,), which lets each rank create its own
    stream without knowing the other ranks' streams (no communication).
    """
    if rank < 0:
        raise ValueError("rank must be >= 0")
    return np.random.SeedSequence(entropy=seed, spawn_key=(rank,))


def rank_generator(seed: int, rank: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(rank_seed_sequence(seed, rank)))


def stream_fingerprint(seed: int, rank: int, n: int = 3) -> list[float]:
    """First `n` uniforms of a FRESH copy of the rank stream (for diagnostics)."""
    return [float(x) for x in rank_generator(seed, rank).random(n)]


def local_count(total: int, rank: int, size: int) -> int:
    """Paths assigned to `rank`: total//size each, remainder spread one-by-one
    over the lowest ranks, so counts differ by at most 1 and sum to `total`."""
    if size < 1 or not (0 <= rank < size) or total < 0:
        raise ValueError("invalid workload arguments")
    base, extra = divmod(total, size)
    return base + (1 if rank < extra else 0)


def split_workload(total: int, size: int) -> list[int]:
    return [local_count(total, r, size) for r in range(size)]
