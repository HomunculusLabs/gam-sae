"""The block-sparse dictionary model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _rust


class Codes(NamedTuple):
    """Which blocks explain each row, and how."""

    blocks: NDArray[np.uint32]
    """``(rows, blocks per row)`` block indices. An unused slot holds 4294967295."""
    values: NDArray[np.float32]
    """``(rows, blocks per row, block_size)`` coordinates; all zero in an unused slot."""


@dataclass(frozen=True)
class Dictionary:
    """A fitted dictionary: ``x ~ mean + sum of (block coordinates) @ (block atoms)``."""

    decoder: NDArray[np.float32]
    """``(n_atoms, columns)``. Block ``g`` is rows ``g * block_size`` onwards, orthonormal."""
    mean: NDArray[np.float32]
    block_size: int
    active: int
    """The most atoms that may explain one row."""
    explained_variance: float
    """On the training rows."""

    def encode(self, X: ArrayLike) -> Codes:
        """The blocks and coordinates of each row of ``X``."""
        return Codes(
            *_rust.encode_dictionary(
                X, self.decoder, self.mean, self.block_size, self.active
            )
        )

    def decode(self, codes: Codes) -> NDArray[np.float32]:
        """The activations that ``codes`` stand for."""
        return _rust.decode_dictionary(*codes, self.decoder, self.mean)

    def reconstruct(self, X: ArrayLike) -> NDArray[np.float32]:
        """``decode(encode(X))``."""
        return self.decode(self.encode(X))

    def shapes(
        self, X: ArrayLike, *, false_positive_rate: float = 0.01, seed: int = 0
    ) -> dict[int, _rust.Shape]:
        """What the codes of each block of two atoms trace: a ring, a line, or nothing.

        See :func:`shape_of`. A block is only used on rows where its codes are large, which
        alone would look like a ring. That effect is taken out first. On structureless
        activations, about a share ``false_positive_rate`` of the blocks is given a shape.
        Blocks that fewer than 12 rows use are left out.
        """
        shapes = _rust.block_shapes(
            X, self.mean, self.decoder, *self.encode(X), false_positive_rate, seed
        )
        return {block: shape for block, shape in enumerate(shapes) if shape is not None}

    def save(self, path: str | Path) -> None:
        """Write the model as a NumPy ``.npz`` archive."""
        with open(path, "wb") as file:
            np.savez(file, **asdict(self))

    @classmethod
    def load(cls, path: str | Path) -> Dictionary:
        """Read a model that :meth:`save` wrote."""
        with np.load(path) as saved:
            return cls(
                **{name: saved[name] if saved[name].ndim else saved[name].item() for name in saved}
            )


def fit_dictionary(
    X: ArrayLike,
    n_atoms: int,
    *,
    active: int,
    block_size: int = 2,
    tolerance: float = 1e-4,
    seed: int = 0,
) -> Dictionary:
    """Fit ``n_atoms`` atoms, in blocks, of which at most ``active`` explain one row.

    A block of two atoms can hold a feature that turns, such as a time of day, which
    single atoms would split. ``block_size=1`` is the usual TopK dictionary. ``n_atoms``
    and ``active`` count single atoms and must be multiples of ``block_size``. The fit
    ends when one pass over the rows lowers the squared error by no more than the share
    ``tolerance``. ``seed`` chooses the rows that blocks start from. Rows in single
    precision are read in place, so ``np.load(path, mmap_mode="r")`` can hold more of
    them than memory does.
    """
    return Dictionary(
        **_rust.fit_dictionary(
            X, n_atoms, active=active, block_size=block_size, tolerance=tolerance, seed=seed
        )
    )
