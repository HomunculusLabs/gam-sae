"""The manifold fit on planted circles, more circles than the space has dimensions."""

import json
from pathlib import Path

import numpy as np
import pytest

import gam_sae


@pytest.fixture(scope="module")
def planted() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows on one of five unit circles in four dimensions: ``X``, circle, turn."""
    rng = np.random.default_rng(1)
    planes = [np.linalg.qr(rng.standard_normal((4, 2)))[0].T for _ in range(5)]
    circle = rng.integers(5, size=400)
    turn = rng.uniform(size=400)
    angle = 2 * np.pi * turn
    X = np.stack([np.cos(angle), np.sin(angle)], 1)[:, None] @ np.stack(planes)[circle]
    return X[:, 0] + 0.02 * rng.standard_normal((400, 4)), circle, turn


@pytest.fixture(scope="module")
def model(planted: tuple[np.ndarray, np.ndarray, np.ndarray]) -> gam_sae.ManifoldSAE:
    return gam_sae.fit_manifold(planted[0], 5, active=1, shape="circle")


def test_recovers_the_planted_circles(
    planted: tuple[np.ndarray, np.ndarray, np.ndarray], model: gam_sae.ManifoldSAE
) -> None:
    X, circle, turn = planted
    assert model.shapes == ["circle"] * 5
    assert model.explained_variance > 0.95
    assert json.loads(model.certificate)["outer_iterations"] >= 1
    atoms, coords = model.encode(X)
    for index in range(5):
        rows = circle == index
        atom = np.bincount(atoms[rows, 0]).argmax()
        rows &= atoms[:, 0] == atom
        assert rows.sum() > 0.9 * (circle == index).sum()
        # The fitted turn is the planted one up to direction and starting point.
        fitted = np.exp(2j * np.pi * coords[rows, 0, 0])
        true = np.exp(2j * np.pi * turn[rows])
        assert max(abs((fitted * true).mean()), abs((fitted * true.conj()).mean())) > 0.98


def test_steering_moves_a_row_along_its_circle(
    planted: tuple[np.ndarray, np.ndarray, np.ndarray], model: gam_sae.ManifoldSAE
) -> None:
    X, _, _ = planted
    atoms, coords = model.encode(X[:1])
    atom, start = int(atoms[0, 0]), coords[0]
    half_turn = model.steer(atom, start, start + 0.5)
    assert np.linalg.norm(half_turn) == pytest.approx(2.0, abs=0.2)
    np.testing.assert_allclose(model.steer(atom, start, start + 1.0), 0.0, atol=1e-9)
    moved, _ = model.encode(X[:1] + half_turn)
    assert moved[0, 0] == atom


def test_save_and_load(
    planted: tuple[np.ndarray, np.ndarray, np.ndarray], model: gam_sae.ManifoldSAE, tmp_path: Path
) -> None:
    X, _, _ = planted
    model.save(tmp_path / "model.json")
    loaded = gam_sae.ManifoldSAE.load(tmp_path / "model.json")
    np.testing.assert_array_equal(loaded.reconstruct(X), model.reconstruct(X))
    np.testing.assert_array_equal(loaded.codes[1], model.codes[1])


@pytest.mark.parametrize(
    "arguments",
    [
        {"n_atoms": 4, "active": 1},
        {"n_atoms": 5, "active": 0},
        {"n_atoms": 5, "active": 1, "shape": "blob"},
        {"n_atoms": 5, "active": 1, "shape": ["circle"]},
    ],
)
def test_impossible_requests_are_value_errors(
    planted: tuple[np.ndarray, np.ndarray, np.ndarray], arguments: dict
) -> None:
    with pytest.raises(ValueError):
        gam_sae.fit_manifold(planted[0], **arguments)
