from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

class ConvergenceError(RuntimeError):
    """The fit did not reach its stopping rule, so there is no model to return."""

class ManifoldSAE:
    """A fitted set of manifold atoms: ``x ~ mean + sum of points on a few atoms``."""

    @property
    def n_atoms(self) -> int:
        """Atoms kept. One that no row uses is dropped."""
    @property
    def active(self) -> int: ...
    @property
    def shapes(self) -> list[str]: ...
    @property
    def mean(self) -> NDArray[np.float64]: ...
    @property
    def codes(self) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
        """The training rows as :meth:`encode` returns them."""
    @property
    def coordinate_errors(self) -> NDArray[np.float64]:
        """The standard errors of the coordinates in :attr:`codes`, in the same places.

        They are relative to the mean over the rows of the same atom: where zero lies on a circle
        is arbitrary, and what is not known about it is left out. The atoms that the rows use,
        the noise and the smoothing are taken as known. NaN for a sphere, for an atom with a
        single row, and if the atoms have more than 2048 coefficients together.
        """
    @property
    def explained_variance(self) -> float:
        """On the training rows."""
    @property
    def criterion(self) -> float:
        """The marginal-likelihood score that chose the smoothing; lower is better."""
    @property
    def noise_level(self) -> float:
        """The standard deviation of what no atom explains, in each column."""
    @property
    def smoothing(self) -> list[float]:
        """The selected smoothing strength of each atom."""
    @property
    def certificate(self) -> str:
        """How well the fit met its stopping rules, as JSON."""
    def encode(self, X: ArrayLike) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
        """Atom indices ``(rows, active)`` and coordinates ``(rows, active, width)``.

        A circle has one coordinate, a fraction of a turn. A sphere has three, a unit
        vector. Atoms with fewer coordinates than ``width`` are padded with NaN. A row uses
        fewer than ``active`` atoms where more would not help; an unused slot holds the index
        4294967295 and NaN.
        """
    def reconstruct(self, X: ArrayLike) -> NDArray[np.float64]: ...
    def atom_points(self, atom: int, coords: ArrayLike) -> NDArray[np.float64]:
        """The points of one atom at ``coords`` ``(m, d)``, without the mean."""
    def steer(self, atom: int, start: ArrayLike, end: ArrayLike) -> NDArray[np.float64]:
        """The change ``(m, columns)`` that moves an activation along one atom."""
    def save(self, path: str | Path) -> None: ...
    @staticmethod
    def load(path: str | Path) -> ManifoldSAE: ...

def fit_manifold(
    X: ArrayLike,
    n_atoms: int,
    *,
    active: int,
    shape: str | Sequence[str] = "auto",
    dim: int = 1,
    seed: int = 0,
) -> ManifoldSAE:
    """Fit ``n_atoms`` curves and surfaces, of which up to ``active`` explain each row.

    ``shape`` is one name for all atoms or one per atom: ``circle``, ``sphere``, ``torus``,
    ``projective_plane``, ``klein_bottle``, ``mobius``, ``linear``, ``euclidean``,
    ``poincare``, or ``auto``, which starts equal parts linear, euclidean and circle. ``dim``
    is the dimension of the flat shapes and the number of harmonics of a circle. The smoothing
    of each atom is chosen by marginal likelihood.
    """

def fit_dictionary(
    x: ArrayLike, n_atoms: int, *, active: int, block_size: int, tolerance: float, seed: int
) -> dict[str, Any]: ...
def encode_dictionary(
    x: ArrayLike,
    decoder: NDArray[np.float32],
    mean: NDArray[np.float32],
    block_size: int,
    active: int,
) -> tuple[NDArray[np.uint32], NDArray[np.float32]]: ...
def decode_dictionary(
    blocks: NDArray[np.uint32],
    codes: NDArray[np.float32],
    decoder: NDArray[np.float32],
    mean: NDArray[np.float32],
) -> NDArray[np.float32]: ...
def psd_top_eigenpairs(
    product: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    dim: int,
    rank: int,
    oversample: int,
    power_steps: int,
    seed: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def psd_deflated_trace(
    forms: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    basis: NDArray[np.float64],
    probes: int,
    seed: int,
) -> float: ...
def kl_rounding_band(
    logit_format: str, vocab_size: int, max_abs: float, max_change: float
) -> float: ...
