import numpy as np
import pytest

import gam_sae


def ring(rng, rows, noise):
    angle = rng.uniform(0, 2 * np.pi, rows)
    return np.c_[np.cos(angle), np.sin(angle)] + noise * rng.normal(size=(rows, 2))


def test_a_ring_is_named():
    shape = gam_sae.shape_of(ring(np.random.default_rng(0), 300, 0.2))
    assert (shape.name, shape.count) == ("ring", 1)
    assert shape.share > 0.9
    assert shape.size == pytest.approx(1, abs=0.1)
    assert shape.noise == pytest.approx(0.2, abs=0.04)
    assert shape.gain > 0
    assert shape.p_value == pytest.approx(0.01)
    assert repr(shape).startswith('Shape(name="ring", count=1, share=')


def test_noise_has_no_shape():
    rng = np.random.default_rng(1)
    names = [
        gam_sae.shape_of(rng.normal(size=(200, 2)) * [1, scale], seed=seed).name
        for scale in (1.0, 0.5)
        for seed in range(50)
    ]
    # At a rate of 1 %, five or more of 100 come up in one run of 290.
    assert len(names) - names.count("none") < 5


def test_bad_points_are_refused():
    with pytest.raises(ValueError, match="2 columns"):
        gam_sae.shape_of(np.zeros((50, 1)))
    with pytest.raises(ValueError, match="false positive rate"):
        gam_sae.shape_of(ring(np.random.default_rng(0), 50, 0.1), false_positive_rate=2)
