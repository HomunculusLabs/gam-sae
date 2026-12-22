"""Sparse dictionaries and manifold atoms for the activations of a neural network.

:func:`fit_dictionary` explains each activation by a few blocks of atoms.
:func:`fit_manifold` explains it by points on a few learned curves and surfaces,
such as circles for days of the week, and can move a point along its curve.
:func:`shape_of` tells what a cloud of points traces, or that it traces nothing.
:mod:`gam_sae.torch` reads activations out of a PyTorch model, writes changed ones
back, and measures what the change does to the output.

A fit is returned only when it met its stopping rule. Otherwise it raises
:class:`ConvergenceError`. The logger ``gam_sae`` reports progress.
"""

from ._dictionary import BlockReport, Codes, Dictionary, fit_dictionary
from ._rust import ConvergenceError, ManifoldSAE, Shape, fit_manifold, shape_of

__all__ = [
    "BlockReport",
    "Codes",
    "ConvergenceError",
    "Dictionary",
    "ManifoldSAE",
    "Shape",
    "fit_dictionary",
    "fit_manifold",
    "shape_of",
]
