import numpy as np
import pytest

from TSP.distributions import ContinuousGaussian, ContinuousUniform, Discrete, Mixed


def test_discrete_ami_matches_its_pmf():
    m, k = 4, 0.7
    pmf = np.full((m, m), (1-k)/m**2)
    np.fill_diagonal(pmf, (1 + k*(m-1))/m**2)
    assert Discrete(seed=0).get_ami(k, m) == pytest.approx((pmf*np.log2(pmf*m**2)).sum())


@pytest.mark.parametrize("distribution, n_symbols", [
    (ContinuousGaussian, None), (ContinuousUniform, None), (Discrete, 4), (Mixed, 4)
])
def test_get_parameter_inverts_get_ami(distribution, n_symbols):
    d = distribution(seed=0)
    assert d.get_parameter(d.get_ami(0.5, n_symbols), n_symbols) == pytest.approx(0.5)
