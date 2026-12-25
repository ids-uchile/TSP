import warnings

import numpy as np
import pytest

from TSP.utils import animate_emi_evolution_matrix, gen_drift_delta_evolution, plot_delta_matrix


def test_drift_reaches_the_final_delta_for_every_length():
    for length in range(1, 60):
        delta = gen_drift_delta_evolution((0.1, -0.3), n_samples=200, failure_start=50, failure_stop=50 + length)
        assert (delta[:50] == 0).all()
        assert delta[50 + length:] == pytest.approx(np.tile((0.1, -0.3), (150 - length, 1)))
        assert np.diff(delta[49:51 + length], axis=0) == pytest.approx(np.tile(delta[50], (length + 1, 1)))


def test_plot_delta_matrix_uses_the_color_limits():
    fig = plot_delta_matrix(np.eye(3), 0, 1, 0, 1, "title", "label", v_min=0, v_max=100)
    assert fig.axes[0].images[0].get_clim() == (0, 100)


def test_animation_renders_without_deprecated_calls(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        animation, writer = animate_emi_evolution_matrix(np.ones((2, 1, 3, 3)), [1, 2], "title", [0, 1, 0, 1], 1.0)
    animation.save(tmp_path / "animation.gif", writer=writer)
    assert (tmp_path / "animation.gif").stat().st_size > 0
