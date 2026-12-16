"""``gam_sae.torch.fit`` sizes its penalty like its auto-knot basis."""

from __future__ import annotations

import gamfit
import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("knots", [None, 8])
def test_torch_fit_design_penalty_consistent_for_auto_knots(knots: object) -> None:
    torch = pytest.importorskip("torch")
    from gam_sae.torch.fit import _build_design_penalty

    pts = torch.linspace(0.0, 1.0, 60, dtype=torch.float64).reshape(-1, 1)
    design, penalty = _build_design_penalty(gamfit.smooth.BSpline(knots=knots, degree=3), pts)
    # The penalty must live in the design's coefficient space (same width).
    assert design.shape[1] == penalty.shape[0] == penalty.shape[1]
    assert torch.allclose(design.sum(dim=1), torch.ones(60, dtype=torch.float64))

