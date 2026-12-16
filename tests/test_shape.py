from dataclasses import replace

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


def test_only_a_planted_block_of_a_dictionary_has_a_shape():
    rng = np.random.default_rng(2)
    planes = np.linalg.qr(rng.normal(size=(6, 10, 2)))[0]
    decoder = planes.transpose(0, 2, 1).reshape(12, 10).astype(np.float32)
    activations = rng.normal(size=(5000, 10))
    activations[:600] += 7 * ring(rng, 600, 0) @ decoder[:2]
    # A dictionary of known planes instead of fitted ones.
    fitted = gam_sae.fit_dictionary(activations[:600], 2, active=2)
    sae = replace(fitted, decoder=decoder, mean=np.zeros(10, np.float32))
    codes = sae.encode(activations)
    raw = [gam_sae.shape_of(codes.values[codes.blocks == block]).name for block in range(6)]
    assert "none" not in raw
    shapes = sae.shapes(activations)
    assert {block: shape.name for block, shape in shapes.items()} == {
        0: "ring", 1: "none", 2: "none", 3: "none", 4: "none", 5: "none"
    }  # fmt: skip


def test_bad_points_are_refused():
    with pytest.raises(ValueError, match="2 columns"):
        gam_sae.shape_of(np.zeros((50, 1)))
    with pytest.raises(ValueError, match="false positive rate"):
        gam_sae.shape_of(ring(np.random.default_rng(0), 50, 0.1), false_positive_rate=2)
