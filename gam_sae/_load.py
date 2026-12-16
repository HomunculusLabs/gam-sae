"""Reading saved manifold-SAE models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._binding import rust_module
from ._sae_manifold import ManifoldSAE

if TYPE_CHECKING:
    from ._rust import ManifoldSAESupport

SUPPORT_SAE_SCHEMA = "gamfit.ManifoldSAE/support-v2"


def model_from_dict(payload: Any) -> ManifoldSAE | ManifoldSAESupport:
    """Rebuild a manifold-SAE from an already-decoded ``to_dict()`` payload.

    :func:`load` owns the on-disk case, where the schema tag is read out of the
    file's bytes. Callers that hold the payload itself -- because they carried
    it in a pickle, a npz, or over a wire -- need the same tag dispatch without
    the sniff, and this is it. Reaching past this into a concrete class is what
    #2567 filed: an overcomplete (``K > P``) fit serializes under the support
    tag, so ``ManifoldSAE.from_dict``, which is pinned to ``/v9``, rejects it.

    Parameters
    ----------
    payload : mapping
        A dict as produced by ``ManifoldSAE.to_dict()`` or
        ``ManifoldSAESupport.to_dict()``.

    Returns
    -------
    ManifoldSAE or ManifoldSAESupport
        Whichever class the payload's ``schema`` names.
    """
    schema = payload.get("schema") if isinstance(payload, dict) else None
    if schema == SUPPORT_SAE_SCHEMA:
        return rust_module().ManifoldSAESupport.from_dict(payload)
    return ManifoldSAE.from_dict(payload)


def load(path: str | Path) -> ManifoldSAE | ManifoldSAESupport:
    """Load a fitted manifold SAE previously written with its ``save(path)`` method."""
    return loads(Path(path).read_bytes())


def loads(model_bytes: bytes) -> ManifoldSAE | ManifoldSAESupport:
    """Load a fitted manifold SAE from the bytes of a saved model."""
    return model_from_dict(json.loads(model_bytes.decode("utf-8")))
