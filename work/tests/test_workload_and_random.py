import numpy as np
import pytest

from random_utils import (local_count, rank_generator, rank_seed_sequence,
                          split_workload, stream_fingerprint)


@pytest.mark.parametrize("total", [0, 1, 5, 6, 7, 1000, 10_000_001])
@pytest.mark.parametrize("size", [1, 2, 3, 4, 5, 6])
def test_workload_sums_to_total_and_is_balanced(total, size):
    parts = split_workload(total, size)
    assert len(parts) == size
    assert sum(parts) == total
    assert max(parts) - min(parts) <= 1


def test_remainder_goes_to_lowest_ranks():
    assert split_workload(10, 4) == [3, 3, 2, 2]


def test_invalid_arguments():
    with pytest.raises(ValueError):
        local_count(10, 4, 4)
    with pytest.raises(ValueError):
        local_count(10, 0, 0)


def test_spawn_key_matches_official_spawn():
    kids = np.random.SeedSequence(42).spawn(6)
    for r in range(6):
        a = np.random.default_rng(kids[r]).random(5)
        b = rank_generator(42, r).random(5)
        assert np.array_equal(a, b)


def test_streams_are_reproducible():
    assert np.array_equal(rank_generator(1, 2).random(100), rank_generator(1, 2).random(100))


def test_streams_differ_between_ranks():
    draws = [rank_generator(42, r).random(1000) for r in range(6)]
    for i in range(6):
        for j in range(i + 1, 6):
            assert not np.array_equal(draws[i], draws[j])
            assert len(np.intersect1d(draws[i], draws[j])) == 0  # no shared values


def test_streams_are_uncorrelated():
    x = np.array([rank_generator(42, r).standard_normal(200_000) for r in range(6)])
    corr = np.corrcoef(x)
    off = corr[~np.eye(6, dtype=bool)]
    assert np.abs(off).max() < 0.01  # ~4.5 sigma for n=200k


def test_different_root_seeds_give_different_streams():
    assert stream_fingerprint(1, 0) != stream_fingerprint(2, 0)


def test_naive_same_seed_on_every_rank_is_detectably_wrong():
    """Documents the pitfall: default_rng(seed) on all ranks => identical numbers."""
    a = np.random.default_rng(42).random(5)
    b = np.random.default_rng(42).random(5)
    assert np.array_equal(a, b)
    assert not np.array_equal(rank_generator(42, 0).random(5), rank_generator(42, 1).random(5))
