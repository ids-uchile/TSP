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


@pytest.mark.parametrize("n_symbols", [2, 4, 10, 64])
@pytest.mark.parametrize("parameter", [0.0, 0.01, 0.9, 0.999, 1.0])
def test_discrete_get_parameter_in_the_whole_range(n_symbols, parameter):
    d = Discrete(seed=0)
    assert d.get_parameter(d.get_ami(parameter, n_symbols), n_symbols) == pytest.approx(parameter, abs=1e-6)


@pytest.mark.parametrize("distribution", [Discrete, Mixed])
def test_single_symbol_has_zero_parameter(distribution):
    assert distribution(seed=0).get_parameter(0.0, 1) == 0.0


def test_discrete_noise_does_not_mix_symbols():
    d = Discrete(seed=0)
    d.set_parameter(1.0, 4, continuous_noise=1.0, discrete_shuffling="none")
    x, y = np.floor(d.gen_data(10000)).T
    assert (x == y).all()
    assert set(x) == {1, 2, 3, 4}


@pytest.mark.parametrize("distribution", [Discrete, Mixed])
def test_shuffling_can_be_changed_to_fixed(distribution):
    d = distribution(seed=0)
    d.set_parameter(0.5, 4, 0.1, "none")
    d.set_parameter(0.5, 4, 0.1, "fixed")
    order = d.fixed_shuffling_array
    d.set_parameter(0.9, 4, 0.1, "fixed")
    assert d.fixed_shuffling_array is order
    d.set_parameter(0.5, 5, 0.1, "none")
    d.set_parameter(0.5, 5, 0.1, "fixed")
    assert d.gen_data(100).shape == (100, 2)


@pytest.mark.parametrize("distribution", [ContinuousGaussian, ContinuousUniform, Discrete, Mixed])
def test_data_generation_requires_parameters(distribution):
    with pytest.raises(RuntimeError):
        distribution(seed=0).gen_data(10)
