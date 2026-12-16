"""Access to the compiled ``gam_sae._rust`` extension."""

from __future__ import annotations

import importlib
import logging
from functools import lru_cache
from typing import TYPE_CHECKING, cast

from gamfit._binding import RustExtensionUnavailableError
from gamfit._binding import rust_module as gamfit_rust_module

if TYPE_CHECKING:
    from ._rust_module import RustModule

# Engine records arrive on this logger at debug level and below, so they are
# silent until a caller opts in with a level and a handler.
_LOGGER = logging.getLogger("gam_sae")
_LOGGER.addHandler(logging.NullHandler())


def rust_module() -> RustModule:
    """The compiled extension, with its log filter matched to the ``gam_sae`` logger."""
    module = _load_rust_module()
    module.sync_log_level_from_python(_LOGGER.getEffectiveLevel())
    return module


@lru_cache(maxsize=1)
def _load_rust_module() -> RustModule:
    # gamfit prepares the CUDA libraries and owns the exception classes this
    # extension raises, so it loads first.
    gamfit_rust_module()
    try:
        module = importlib.import_module("gam_sae._rust")
    except ImportError as exc:
        raise RustExtensionUnavailableError(
            "gam_sae._rust is not available. Build or install the package with maturin first."
        ) from exc
    return cast("RustModule", module)
