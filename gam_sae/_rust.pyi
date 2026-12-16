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
        """Atoms kept. Atoms that no row chose at the start are dropped."""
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
    def explained_variance(self) -> float:
        """On the training rows."""
    @property
    def criterion(self) -> float:
        """The marginal-likelihood score that chose the smoothing; lower is better."""
    @property
    def smoothing(self) -> list[float]:
        """The selected smoothing strength of each atom."""
    @property
    def certificate(self) -> str:
        """How well the fit met its stopping rules, as JSON."""
    def encode(self, X: ArrayLike) -> tuple[NDArray[np.uint32], NDArray[np.float64]]:
        """Atom indices ``(rows, active)`` and coordinates ``(rows, active, width)``.

        A circle has one coordinate, a fraction of a turn. A sphere has three, a unit
        vector. Atoms with fewer coordinates than ``width`` are padded with NaN.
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
    """Fit ``n_atoms`` curves and surfaces, of which ``active`` explain each row.

    ``n_atoms`` must exceed the columns of ``X``. ``shape`` is one name for all atoms or
    one per atom: ``circle``, ``sphere``, ``torus``, ``projective_plane``,
    ``klein_bottle``, ``mobius``, ``linear``, ``euclidean``, ``duchon``, ``poincare``, or
    ``auto``, which starts equal parts linear, euclidean and circle. ``dim`` is the
    dimension of the flat shapes and the number of harmonics of a circle. The smoothing
    of each atom is chosen by marginal likelihood.
    """

class Shape:
    """What the codes of a two-dimensional block trace."""

    @property
    def name(self) -> str:
        """The best predictor of held-out codes."""
    @property
    def weights(self) -> dict[str, float]:
        """How much each candidate adds to the best mixture of all of them."""
    @property
    def is_ring(self) -> bool:
        """A ring predicts the codes best, and does not for Gaussian data of equal covariance."""
    @property
    def ring_weight(self) -> float: ...
    @property
    def control_ring_weight(self) -> float: ...

def shape_of(codes: ArrayLike, *, seed: int = 0) -> Shape:
    """Compare a ring, a Gaussian, clusters, and clusters on a ring on ``(m, 2)`` codes.

    For block ``g`` of a dictionary the codes are ``values[blocks == g]``.
    """

def fit_dictionary(
    x: ArrayLike, n_atoms: int, *, active: int, block_size: int, max_epochs: int
) -> dict[str, Any]: ...
def encode_dictionary(
    x: ArrayLike,
    decoder: NDArray[np.float32],
    mean: NDArray[np.float32],
    gamma: float,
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
