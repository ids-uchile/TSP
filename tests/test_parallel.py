import os
import threading

import numpy as np
import pytest

from TSP import TSP, core, estimate_mi
from TSP.tsp_node import TSPNode


@pytest.fixture
def grow_threads(monkeypatch):
    """Simulates 8 CPUs with a break-even of 10000 samples and records the threads that grow nodes"""
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8)
    monkeypatch.setattr(core, "parallel_break_even", lambda: 10000)
    threads, grow = set(), TSPNode.grow

    def recorded_grow(*args, **kwargs):
        threads.add(threading.current_thread())
        return grow(*args, **kwargs)
    monkeypatch.setattr(TSPNode, "grow", recorded_grow)
    return threads


@pytest.mark.parametrize("dim_x", [1, 3])
def test_parallel_growth_gives_the_same_tree(grow_threads, dim_x):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50000, dim_x))
    y = x[:, :1] + rng.normal(size=(50000, 1))
    serial, parallel = TSP(), TSP(parallel=True)
    serial.grow(x, y)
    assert len(grow_threads) == 1
    parallel.grow(x, y)
    assert len(grow_threads) == 8
    assert parallel.emi() == serial.emi()
    for a, b in zip(parallel.partitions(), serial.partitions(), strict=True):
        assert a[0] == b[0] and (a[1] == b[1]).all() and (a[2] == b[2]).all()
    assert estimate_mi(x, y, parallel=True) == estimate_mi(x, y)


@pytest.mark.parametrize("cpus, break_even, n, depth", [
    (8, 10000, 2000, 0), (8, 10000, 9999, 0), (8, 10000, 10000, 1), (8, 10000, 20000, 2), (8, 10000, 10**6, 3),
    (8, 40000, 20000, 0), (8, 40000, 40000, 1), (8, float("inf"), 10**6, 0), (1, 5000, 10**6, 0), (2, 5000, 10**6, 1),
])
def test_threads_depend_on_the_machine(monkeypatch, cpus, break_even, n, depth):
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus)
    monkeypatch.setattr(core, "parallel_break_even", lambda: break_even)
    assert TSP(parallel=True)._parallel_depth(n) == depth
    assert TSP()._parallel_depth(n) == 0


@pytest.mark.parametrize("double_times, expected", [
    ([0.5], 5000), ([1.2, 0.95, 0.8], 20000), ([1.0] * 5, float("inf"))
])
def test_break_even_is_the_first_size_with_a_gain(monkeypatch, double_times, expected):
    times = iter([t for double in double_times for t in (1.0, double)])
    monkeypatch.setattr(core.timeit, "repeat", lambda *args, **kwargs: [next(times)])
    assert core.parallel_break_even.__wrapped__() == expected


def test_small_samples_do_not_trigger_the_measurement(monkeypatch):
    monkeypatch.setattr(os, "process_cpu_count", lambda: 8)
    monkeypatch.setattr(core, "parallel_break_even", lambda: pytest.fail("measured"))
    assert TSP(parallel=True)._parallel_depth(4999) == 0


def test_errors_in_other_threads_are_raised(grow_threads):
    x = np.random.default_rng(0).normal(size=(50000, 2))
    x[x[:, 0] < 0, 1] = 0  # Ties only in the left subtree, which grows in another thread
    with pytest.raises(ValueError, match="repeated values"):
        TSP(parallel=True).grow(x[:, :1], x[:, 1:])
