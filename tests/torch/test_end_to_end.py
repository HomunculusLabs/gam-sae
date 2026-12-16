"""End-to-end smoke test composing a fitted gamfit model inside a torch graph."""

from __future__ import annotations

from importlib import import_module
from typing import Any, cast

import numpy as np

pytest = cast(Any, import_module("pytest"))

# Only the external torch dependency is optional. gamfit and gam_sae.torch are
# imported unconditionally, so an ImportError inside our own modules fails the
# file instead of reading as a missing dependency.
torch = pytest.importorskip("torch")

import gamfit
import gam_sae.torch as gt


def _require_ffi(*names: str) -> None:
    from gamfit._binding import rust_module

    m = rust_module()
    missing = [n for n in names if not hasattr(m, n)]
    assert not missing, f"engine missing FFI export(s) {missing}"


def test_from_fitted_inside_torch_module() -> None:
    _require_ffi("fit_array", "predict_array")
    rng = np.random.default_rng(42)
    n, f = 80, 3
    X = rng.standard_normal((n, f))
    y_true = np.sin(X[:, 0]) + 0.5 * X[:, 1] - 0.3 * X[:, 2]
    Y = y_true + 0.05 * rng.standard_normal(n)

    model = gamfit.fit_array(X, Y, "y ~ s(x0) + x1 + x2")
    wrapped = gt.from_fitted(model)

    # Composing into a tiny torch network: a learned linear head on top of the
    # frozen GAM's prediction. With no interval the module returns the (N,)
    # response-scale posterior mean, the vector `Model.predict_array` returns.
    head = torch.nn.Linear(1, 1, dtype=torch.float64)

    X_t = torch.as_tensor(X, dtype=torch.float64)
    preds = wrapped(X_t)
    assert preds.shape == (n,)

    mean_col = preds.unsqueeze(1)
    out = head(mean_col).squeeze(1)
    target = torch.as_tensor(Y, dtype=torch.float64)
    initial_loss = torch.nn.functional.mse_loss(out, target).item()

    optim = torch.optim.Adam(head.parameters(), lr=0.05)
    for _ in range(60):
        optim.zero_grad()
        preds = wrapped(X_t).detach()  # frozen
        mean_col = preds.unsqueeze(1)
        out = head(mean_col).squeeze(1)
        loss = torch.nn.functional.mse_loss(out, target)
        torch.autograd.backward(loss)
        optim.step()
    final_loss = loss.item()
    assert final_loss < initial_loss * 0.5, (initial_loss, final_loss)


def test_reml_gradients_flow_through_torch_loop() -> None:
    """Compose bspline_basis + gaussian_reml_fit and check autograd flows back to ``t``."""
    _require_ffi("bspline_basis", "gaussian_reml_fit")
    rng = np.random.default_rng(7)
    n = 40
    t_np = np.sort(rng.uniform(0.05, 0.95, size=n))
    y_np = np.sin(2 * np.pi * t_np).reshape(-1, 1) + 0.05 * rng.standard_normal((n, 1))
    knots = np.linspace(0.0, 1.0, 8)
    M = knots.size - 3 - 1
    penalty = np.eye(M)

    t_param = torch.tensor(t_np, dtype=torch.float64, requires_grad=True)
    y_t = torch.as_tensor(y_np, dtype=torch.float64)
    k_t = torch.as_tensor(knots, dtype=torch.float64)
    p_t = torch.as_tensor(penalty, dtype=torch.float64)

    design = gt.bspline_basis(t_param, k_t, degree=3, periodic=False)
    out = gt.gaussian_reml_fit(design, y_t, p_t)
    loss = (out.fitted - y_t).pow(2).mean() + 0.01 * out.reml_score
    torch.autograd.backward(loss)
    assert t_param.grad is not None
    assert torch.isfinite(t_param.grad).all()
