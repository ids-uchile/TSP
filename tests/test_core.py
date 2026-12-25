import numpy as np
import pytest
from helpers import gaussian, plug_in_emi

from TSP import TSP, compute_emi_evolution, estimate_mi


@pytest.mark.parametrize("dim_x, dim_y", [(1, 1), (1, 2), (3, 1)])
@pytest.mark.parametrize("n", [50, 333, 5000])
def test_full_tree_matches_paper_plug_in_estimate(dim_x, dim_y, n):
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(n, dim_x)), rng.normal(size=(n, dim_y))
    y[:, 0] += x[:, 0]
    tsp = TSP()
    tsp.grow(x, y)
    assert tsp.emi() == pytest.approx(plug_in_emi(tsp, x, y), abs=1e-12)


# Values given by the code previous to the packaging
@pytest.mark.parametrize("rho, n, expected", [
    (0.0, 2000, (0.0, 1, 0.014508239643443836, 64)),
    (0.3, 2000, (0.028838975376340142, 29, 0.06305421884602233, 64)),
    (0.5, 5000, (0.14183652195170598, 36, 0.17078587105948945, 64)),
    (0.9, 2000, (0.8243974364826268, 59, 0.8644876518046902, 64)),
])
def test_estimate_mi_regression(rho, n, expected):
    assert estimate_mi(*gaussian(rho, n)) == pytest.approx(expected, abs=1e-9)


def test_results_require_previous_steps():
    tsp = TSP()
    with pytest.raises(RuntimeError):
        tsp.emi()
    tsp.grow(*gaussian(0.5, 100))
    with pytest.raises(RuntimeError):
        tsp.reg_emi()


def test_column_slices_are_accepted():
    data = np.hstack(gaussian(0.5, 500))
    TSP().grow(data[:, 0].reshape(-1, 1), data[:, 1].reshape(-1, 1))


def test_evolution_ends_in_the_full_sample_estimate():
    x, y = gaussian(0.5, 1000)
    evolution = compute_emi_evolution(x, y, stride=np.int64(500))
    assert evolution[0].tolist() == [500, 1000]
    assert evolution[1:, -1] == pytest.approx(estimate_mi(x, y))
