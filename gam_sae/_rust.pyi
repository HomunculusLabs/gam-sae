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
        single row, and if the atoms have more than 8192 coefficients together.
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

class Shape:
    """What a cloud of points traces."""

    @property
    def name(self) -> str:
        """``ray``, ``line``, ``ring``, ``sphere``, ``clusters`` or ``none``."""
    @property
    def count(self) -> int:
        """How many clusters; 1 for every other shape."""
    @property
    def share(self) -> float:
        """The share of the points on the shape. The others form a cloud beside it."""
    @property
    def size(self) -> float:
        """Root mean square distance of the shape's own points from its centre."""
    @property
    def noise(self) -> float:
        """Standard deviation of the noise around the shape, per column."""
    @property
    def gain(self) -> float:
        """How much better the best shape describes a point than the best shapeless cloud, in nats."""
    @property
    def p_value(self) -> float:
        """How often Gaussian clouds of the same covariance look at least as shaped."""

def shape_of(
    points: ArrayLike, *, false_positive_rate: float = 0.01, seed: int = 0
) -> Shape:
    """Name the shape that ``points`` ``(n, b)`` trace, or ``none``.

    A ray has one end and thins out, a line has two ends, a ring is an ellipse and a
    sphere an ellipsoid; each is blurred by round noise. Some of the points may lie in a
    Gaussian cloud beside the shape instead. A shape is named only when it
    describes the points better than clouds without a shape do: Gaussian, heavy-tailed,
    filled or irregular. It must also stand out more than in ``1 / false_positive_rate``
    Gaussian clouds, so noise is given a shape no more often than that. The name is the best
    of these descriptions: a skewed cloud, for one, is called a ray.

    For the codes of a dictionary, use :meth:`Dictionary.shapes`. A block is only used where
    its codes are large, so they leave the centre empty and look like a ring even on noise.
    """

def block_shapes(
    x: ArrayLike,
    mean: NDArray[np.float32],
    decoder: NDArray[np.float32],
    blocks: NDArray[np.uint32],
    codes: NDArray[np.float32],
    false_positive_rate: float,
    seed: int,
) -> list[Shape | None]: ...

class Radial:
    """The radial law of one block's raw codes, beside the fit's other blocks."""

    @property
    def picks(self) -> int:
        """How many picks the block holds."""
    @property
    def held(self) -> int:
        """How many picks lie above `cut`: the picks the law is taken over."""
    @property
    def cut(self) -> float:
        """Where the block's lengths part company with their near-zero picks: the crossing
        of two lognormal parts fitted to them. 0 when they have one part."""
    @property
    def mean(self) -> float:
        """The mean length of the held picks."""
    @property
    def cv(self) -> float:
        """The spread of the held lengths, over their mean."""
    @property
    def cv2(self) -> float:
        """The spread of the held squared lengths, over their mean. Near 0 for the picks of
        one circle at its radius, about 1/sqrt(k) for a superposition of k, 1 for noise."""
    @property
    def excess(self) -> float:
        """How many more picks the block holds than the median block."""
    @property
    def z(self) -> float:
        """`cv2`'s distance from the blocks' median, in units of 1.4826 times their median
        absolute deviation. 0 when they agree to the last digit."""

def block_radial(
    decoder: NDArray[np.float32],
    blocks: NDArray[np.uint32],
    codes: NDArray[np.float32],
) -> list[Radial | None]: ...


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
