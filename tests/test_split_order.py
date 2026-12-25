import numpy as np
import pytest
from helpers import gaussian, plug_in_emi

from TSP import TSP, estimate_mi


def samples(dim_x, dim_y=1, n=2000):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, dim_x))
    y = rng.normal(size=(n, dim_y))
    y[:, 0] = x[:, 0] + 0.5*y[:, 0]
    return x, y


@pytest.mark.parametrize("dim_x, dim_y, expected", [
    (1, 1, [0, 1]), (3, 1, [0, 3, 1, 2]), (1, 3, [0, 1, 2, 3]), (2, 2, [0, 2, 1, 3])
])
def test_alternate_order(dim_x, dim_y, expected):
    assert TSP()._split_dims(dim_x, dim_y) == expected


@pytest.mark.parametrize("order", ["alternate", "sequential", "random", (3, 0, 1, 2), np.array([0, 3, 1, 3, 2, 3])])
def test_every_order_matches_paper_plug_in_estimate(order):
    x, y = samples(3)
    tsp = TSP(split_order=order, seed=0)
    tsp.grow(x, y)
    assert tsp.root.partitions[0][0] == tsp._split_dims(3, 1)[0]
    assert tsp.emi() == pytest.approx(plug_in_emi(tsp, x, y), abs=1e-12)


def test_default_order_detects_dependence_with_many_dimensions():
    x, y = samples(8)
    assert estimate_mi(x, y)[0] > 0.1
    assert estimate_mi(x, y, split_order="sequential")[0] == 0


def test_two_dimensional_estimates_do_not_depend_on_the_new_default():
    x, y = gaussian(0.5, 2000)
    assert estimate_mi(x, y) == estimate_mi(x, y, split_order="sequential")


def test_random_order_is_repeatable_with_a_seed():
    orders = [TSP(split_order="random", seed=s)._split_dims(5, 5) for s in (0, 0, 1)]
    assert orders[0] == orders[1] != orders[2]
    assert sorted(orders[0]) == list(range(10))


@pytest.mark.parametrize("order", ["other", (0,), (0, 1, 2), (0, -1)])
def test_invalid_orders_are_rejected(order):
    with pytest.raises(ValueError, match="split_order"):
        TSP(split_order=order).grow(*gaussian(0.5, 100))
