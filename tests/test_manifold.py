"""What the manifold model promises about its own codes, on a small fit."""

import json
from pathlib import Path

import numpy as np
import pytest

import gam_sae


@pytest.fixture(scope="module")
def X() -> np.ndarray:
    """A curve that winds around two circles at different speeds."""
    phase = 0.19 * np.arange(96)
    return np.stack([f(w * phase) for w in (1.0, 1.7) for f in (np.cos, np.sin)], axis=1)


@pytest.fixture(scope="module")
def model(X: np.ndarray) -> gam_sae.ManifoldSAE:
    return gam_sae.fit_manifold(X, 5, active=1, shape="circle", seed=0xC0FF_EE00_D15E_A5E5)


def rebuild(model: gam_sae.ManifoldSAE, atoms: np.ndarray, coords: np.ndarray) -> np.ndarray:
    points = [
        model.atom_points(int(a), c[None])[0]
        for a, c in zip(atoms[:, 0], coords[:, 0], strict=True)
    ]
    return model.mean + np.array(points)


def test_the_training_codes_give_the_explained_variance(
    X: np.ndarray, model: gam_sae.ManifoldSAE
) -> None:
    assert set(model.shapes) == {"circle"} and len(model.smoothing) == model.n_atoms
    assert json.loads(model.certificate)["outer_iterations"] >= 1
    assert set(model.codes[0].ravel()) == set(range(model.n_atoms))
    residual = X - rebuild(model, *model.codes)
    explained = 1 - np.square(residual).sum() / np.square(X - X.mean(0)).sum()
    assert explained == pytest.approx(model.explained_variance, abs=1e-9)


def test_reconstruct_is_the_points_that_encode_names(
    X: np.ndarray, model: gam_sae.ManifoldSAE
) -> None:
    atoms, coords = model.encode(X[:10])
    assert atoms.shape == (10, 1) and coords.shape == (10, 1, 1)
    np.testing.assert_allclose(model.reconstruct(X[:10]), rebuild(model, atoms, coords), atol=1e-9)


def test_steering_is_the_difference_of_two_points_and_a_full_turn_is_nothing(
    model: gam_sae.ManifoldSAE,
) -> None:
    start = np.array([[0.1], [0.4]])
    difference = model.atom_points(0, start + 0.3) - model.atom_points(0, start)
    np.testing.assert_allclose(model.steer(0, start, start + 0.3), difference, atol=1e-12)
    np.testing.assert_allclose(model.steer(0, start, start + 1.0), 0.0, atol=1e-9)


def test_save_and_load(X: np.ndarray, model: gam_sae.ManifoldSAE, tmp_path: Path) -> None:
    model.save(tmp_path / "model.json")
    loaded = gam_sae.ManifoldSAE.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.reconstruct(X), model.reconstruct(X))
    np.testing.assert_array_equal(loaded.codes[1], model.codes[1])
    np.testing.assert_array_equal(loaded.coordinate_errors, model.coordinate_errors)
    assert (model.coordinate_errors[np.isfinite(model.codes[1])] > 0).all()


@pytest.mark.parametrize(
    "arguments",
    [
        {"n_atoms": 5, "active": 6},
        {"n_atoms": 5, "active": 0},
        {"n_atoms": 5, "active": 1, "shape": "blob"},
        {"n_atoms": 5, "active": 1, "shape": ["circle"]},
    ],
)
def test_impossible_requests_are_value_errors(X: np.ndarray, arguments: dict) -> None:
    with pytest.raises(ValueError):
        gam_sae.fit_manifold(X, **arguments)
