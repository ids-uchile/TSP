import numpy as np
import pytest
from helpers import gaussian

from TSP import TSP


def pruned_trees(node):
    """Enumerates the (size, EMI) of every pruned version of a tree"""
    yield 1, 0.0
    if node.left is not None:
        for left_size, left_emi in pruned_trees(node.left):
            for right_size, right_emi in pruned_trees(node.right):
                yield left_size + right_size, node.absoluteCMIgain + left_emi + right_emi


@pytest.mark.parametrize("seed", range(5))
def test_best_emis_match_exhaustive_search(seed):
    tsp = TSP(w_bn=0.3)
    tsp.grow(*gaussian(0.5, 500, seed))
    assert tsp.size() == 8
    expected = np.full(tsp.size(), -np.inf)
    for size, emi in pruned_trees(tsp.root):
        expected[size - 1] = max(expected[size - 1], emi)
    assert tsp.root.getBestEMIs() == pytest.approx(expected)
    assert expected[-1] == pytest.approx(tsp.emi())


def test_without_penalty_the_full_emi_is_kept():
    tsp = TSP(lambda_factor=0)
    tsp.grow(*gaussian(0.5, 2000))
    tsp.regularize()
    assert tsp.reg_emi() == tsp.plain_reg_emi() == pytest.approx(tsp.emi())


def test_independent_variables_give_zero():
    for seed in range(20):
        tsp = TSP()
        tsp.grow(*gaussian(0.0, 5000, seed))
        tsp.regularize()
        assert (tsp.reg_emi(), tsp.plain_reg_emi(), tsp.reg_size()) == (0, 0, 1)


def test_penalty_does_not_overflow_with_many_samples():
    tsp = TSP()
    tsp.grow(*gaussian(0.9, 2000))
    tsp.n_samples = 10**9
    tsp.regularize()
    assert tsp.reg_emi() > 0
