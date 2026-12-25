import numpy as np
import pytest

from TSP import TSP, discrete_mi, estimate_mi
from TSP.distributions import Discrete


def coins(n=2000, error=0.1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    return x, np.where(rng.random(n) < error, 1 - x, x)


def test_known_counts():
    assert discrete_mi([0, 1] * 500, [0, 1] * 500) == pytest.approx(1 + 1/(2000*np.log(2)))  # The bias is negative here
    assert discrete_mi([0, 0, 1, 1], [0, 1, 0, 1]) == 0
    assert discrete_mi(["a"] * 10, range(10)) == 0


@pytest.mark.parametrize("parameter", [0.0, 0.3, 0.8])
def test_matches_the_analytical_mi(parameter):
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 100000)
    y = np.where(rng.random(100000) < parameter, x, rng.integers(0, 4, 100000))
    assert discrete_mi(x, y) == pytest.approx(Discrete(seed=0).get_ami(parameter, 4), abs=0.02)  # 4 standard deviations
    assert discrete_mi(x, y) == pytest.approx(discrete_mi(y, x))


def test_labels_and_rows_are_symbols():
    x, y = coins()
    labels = np.array(["no", "yes"])
    assert discrete_mi(labels[x], labels[y]) == discrete_mi(x, y)
    assert discrete_mi(np.column_stack((x, x)), y.reshape(-1, 1)) == discrete_mi(x, y)


@pytest.mark.parametrize("x, y", [([], []), ([0, 1], [0])])
def test_invalid_samples_are_rejected(x, y):
    with pytest.raises(ValueError, match="same number"):
        discrete_mi(x, y)


def test_two_discrete_variables_are_sent_to_discrete_mi():
    x, y = coins()
    with pytest.raises(ValueError, match="with 2 and 2 different values.*discrete_mi"):
        estimate_mi(x, y)
    with pytest.raises(ValueError, match="discrete_mi"):
        TSP(split_order="sequential").grow(np.column_stack((x, x)), y.reshape(-1, 1))


def test_other_repeated_values_are_sent_to_noise():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(2, 2000))
    for a, b in ((coins()[0], y), (x, coins()[0]), (x.round(1), y.round(1))):
        with pytest.raises(ValueError, match="adding a small noise"):
            estimate_mi(a, b)


def test_discrete_variables_with_noise_are_accepted():
    x, y = coins()
    noise = np.random.default_rng(1).random((2, 2000))
    assert estimate_mi(x + noise[0], y + noise[1])[4] > 0.3
