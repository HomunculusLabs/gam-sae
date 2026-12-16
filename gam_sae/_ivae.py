"""iVAE conditional-prior and mechanism-sparsity terms of the identifiable-factor fit."""

from __future__ import annotations

from typing import Any

from gamfit._exceptions import map_exception

from ._binding import rust_module


def mechanism_sparsity_jacobian(weight: float, epsilon: float, w: Any) -> tuple[float, Any]:
    """Evaluate the Rust mechanism-sparsity Jacobian penalty and gradient."""

    try:
        return rust_module().mechanism_sparsity_jacobian(float(weight), float(epsilon), w)
    except Exception as exc:
        raise map_exception(exc) from exc


def conditional_prior_ivae(
    weight: float,
    t: Any,
    mean: Any,
    scale: Any,
) -> tuple[float, Any]:
    """Evaluate the Rust iVAE conditional-prior penalty and gradient."""

    try:
        return rust_module().conditional_prior_ivae(float(weight), t, mean, scale)
    except Exception as exc:
        raise map_exception(exc) from exc


def derive_ivae_aux_scale(aux: Any) -> Any:
    """Derive the Rust iVAE conditional-prior scale from the auxiliary table."""

    try:
        return rust_module().derive_ivae_aux_scale(aux)
    except Exception as exc:
        raise map_exception(exc) from exc
