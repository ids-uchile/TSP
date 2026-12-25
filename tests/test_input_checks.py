import numpy as np
import pytest
from helpers import gaussian

from TSP import TSP, estimate_mi


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_samples_are_rejected(bad):
    x, y = gaussian(0.5, 200)
    y[5] = bad
    with pytest.raises(ValueError, match="NaN or infinite"):
        estimate_mi(x, y)


@pytest.mark.parametrize("kwargs", [{"l_bn": 0.4}, {"w_bn": 0}, {"w_bn": -1}, {"w_bn": np.nan}, {"lambda_factor": -1e-3}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        TSP(**kwargs)


def test_ties_on_a_split_are_rejected():
    x = np.random.default_rng(0).integers(0, 2, 1000)
    with pytest.raises(ValueError, match="repeated values"):
        estimate_mi(x, x)


def test_ties_away_from_the_splits_are_accepted():
    x, y = gaussian(0.5, 1000)
    expected = estimate_mi(x, y)
    lowest = np.argsort(x[:, 0])[:2]
    x[lowest] = x[lowest[0]]
    assert estimate_mi(x, y) == pytest.approx(expected)


def test_growing_again_discards_the_regularization():
    tsp = TSP()
    tsp.grow(*gaussian(0.9, 1000))
    tsp.regularize()
    tsp.grow(*gaussian(0.0, 1000))
    with pytest.raises(RuntimeError):
        tsp.reg_emi()
    with pytest.raises(RuntimeError):
        tsp.reg_size()


def test_failed_growth_keeps_the_previous_state():
    tsp = TSP()
    tsp.grow(*gaussian(0.5, 1000))
    tsp.regularize()
    before = tsp.emi(), tsp.reg_emi(), tsp.n_samples
    with pytest.raises(ValueError):
        tsp.grow(np.zeros((50, 1)), np.zeros((50, 1)))
    assert (tsp.emi(), tsp.reg_emi(), tsp.n_samples) == before
