"""The Python surface of the sparse dictionary."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import gam_sae

BLOCKS, WIDTH = 16, 24


def _rows(count: int, seed: int) -> np.ndarray:
    """Each row is one planted direction plus a fifth of the next one."""
    atoms = np.linalg.qr(np.random.default_rng(0).standard_normal((WIDTH, WIDTH)))[0][:BLOCKS]
    rng = np.random.default_rng(seed)
    first = rng.integers(BLOCKS, size=count)
    scale = rng.uniform(0.7, 1.1, size=(count, 1))
    return (scale * (atoms[first] + 0.2 * atoms[(first + 1) % BLOCKS])).astype(np.float32)


@pytest.fixture(scope="module")
def dictionary() -> gam_sae.Dictionary:
    return gam_sae.fit_dictionary(_rows(640, 1), BLOCKS, active=2)


def test_held_out_rows_are_explained_as_well_as_by_pca(dictionary: gam_sae.Dictionary) -> None:
    train, test = _rows(640, 1), _rows(200, 2)
    mean = train.mean(axis=0)
    basis = np.linalg.svd(train - mean, full_matrices=False)[2][:BLOCKS]
    centred = test - test.mean(axis=0)
    left = (test - mean) - (test - mean) @ basis.T @ basis
    pca = 1.0 - (left**2).sum() / (centred**2).sum()
    explained = dictionary.explained_variance(test)
    assert explained > 0.99
    assert explained >= pca - 1.0e-4


def test_codes_rebuild_the_rows_and_give_the_reported_error(dictionary: gam_sae.Dictionary) -> None:
    test = _rows(200, 2)
    support, values = dictionary.encode(test)
    assert support.shape == (200, 2)
    assert values.shape == (200, 2, 1)
    left = test - dictionary.reconstruct(support, values)
    explained = 1.0 - (left**2).sum() / ((test - test.mean(axis=0)) ** 2).sum()
    assert explained == pytest.approx(dictionary.explained_variance(test), abs=1.0e-5)


def test_a_dictionary_survives_pickle(dictionary: gam_sae.Dictionary) -> None:
    again = pickle.loads(pickle.dumps(dictionary))
    assert (again.active, again.block_size) == (2, 1)
    np.testing.assert_array_equal(again.atoms, dictionary.atoms)
    np.testing.assert_array_equal(again.mean, dictionary.mean)


def test_blocks_are_orthonormal_and_other_atoms_are_refused() -> None:
    fitted = gam_sae.fit_dictionary(_rows(640, 1), BLOCKS // 2, active=1, block_size=2)
    blocks = fitted.atoms.reshape(-1, 2, WIDTH)
    products = blocks @ blocks.transpose(0, 2, 1)
    np.testing.assert_allclose(products, np.broadcast_to(np.eye(2), products.shape), atol=1.0e-5)
    with pytest.raises(ValueError, match="not orthonormal"):
        gam_sae.Dictionary(fitted.mean, 2.0 * fitted.atoms, active=1, block_size=2)


def test_codes_that_name_no_block_are_refused(dictionary: gam_sae.Dictionary) -> None:
    with pytest.raises(ValueError, match="there is no block 16"):
        dictionary.reconstruct(np.array([[16]], dtype=np.uint32), np.ones((1, 1, 1)))
