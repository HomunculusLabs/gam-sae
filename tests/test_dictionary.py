"""The block dictionary on data that a block dictionary made."""

from pathlib import Path

import numpy as np
import pytest

import gam_sae


@pytest.fixture(scope="module")
def planted() -> tuple[np.ndarray, np.ndarray]:
    """Four orthogonal planes in eight dimensions; each row lies in one, off a mean."""
    rng = np.random.default_rng(0)
    frame, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    plane = rng.integers(4, size=600)
    angle = rng.uniform(0, 2 * np.pi, 600)
    X = np.zeros((600, 8))
    X[np.arange(600), 2 * plane] = np.cos(angle)
    X[np.arange(600), 2 * plane + 1] = np.sin(angle)
    return (X @ frame + 3.0).astype(np.float32), frame


@pytest.fixture(scope="module")
def model(planted: tuple[np.ndarray, np.ndarray]) -> gam_sae.Dictionary:
    return gam_sae.fit_dictionary(planted[0], 8, active=2)


def test_recovers_the_planted_planes(
    planted: tuple[np.ndarray, np.ndarray], model: gam_sae.Dictionary
) -> None:
    _, frame = planted
    assert model.explained_variance > 0.98
    true = [frame[2 * i : 2 * i + 2] for i in range(4)]
    fitted = [model.decoder[2 * i : 2 * i + 2] for i in range(4)]
    overlap = np.array([[np.square(t @ f.T).sum() / 2 for f in fitted] for t in true])
    assert sorted(overlap.argmax(1)) == [0, 1, 2, 3]
    assert overlap.max(1).min() > 0.98


def test_codes_rebuild_the_rows(
    planted: tuple[np.ndarray, np.ndarray], model: gam_sae.Dictionary
) -> None:
    X, _ = planted
    codes = model.encode(X)
    assert codes.blocks.shape == (600, 1) and codes.values.shape == (600, 1, 2)
    by_hand = model.mean + np.einsum(
        "nkb,nkbp->np", codes.values, model.decoder.reshape(4, 2, 8)[codes.blocks]
    )
    np.testing.assert_allclose(model.decode(codes), by_hand, atol=1e-5)
    np.testing.assert_allclose(model.reconstruct(X), X, atol=0.3)


def test_save_and_load(
    planted: tuple[np.ndarray, np.ndarray], model: gam_sae.Dictionary, tmp_path: Path
) -> None:
    model.save(tmp_path / "model")
    loaded = gam_sae.Dictionary.load(tmp_path / "model")
    np.testing.assert_array_equal(loaded.reconstruct(planted[0]), model.reconstruct(planted[0]))
    assert loaded.active == 2


def test_codes_that_name_no_block_are_refused(model: gam_sae.Dictionary) -> None:
    blocks, values = np.array([[4]], dtype=np.uint32), np.ones((1, 1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="no block 4"):
        model.decode(gam_sae.Codes(blocks, values))


def test_a_budget_that_splits_a_block_is_refused(planted: tuple[np.ndarray, np.ndarray]) -> None:
    with pytest.raises(ValueError, match="block"):
        gam_sae.fit_dictionary(planted[0], 8, active=3)


def test_the_block_report_judges_every_used_block(
    planted: tuple[np.ndarray, np.ndarray], model: gam_sae.Dictionary
) -> None:
    """The verdict beside the radial law, with the cut and threshold the fit sets itself."""
    X, _ = planted
    report = model.block_report(X)
    assert 1 <= len(report) <= 4
    for block, entry in report.items():
        assert isinstance(entry, gam_sae.BlockReport)
        assert entry.shape.name in {"ray", "line", "ring", "sphere", "clusters", "none"}
        assert 2 <= entry.radial.held <= entry.radial.picks
        assert np.isfinite(entry.radial.cv2) and np.isfinite(entry.radial.z)
    # The radial law is the same instrument with the selection left in: judging it
    # directly on the codes agrees with the report, block by block.
    codes = model.encode(X)
    direct = gam_sae._rust.block_radial(model.decoder, *codes)
    for block, entry in report.items():
        law = direct[block]
        assert law is not None
        assert law.cv2 == entry.radial.cv2
