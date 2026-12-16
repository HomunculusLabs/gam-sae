"""End-to-end fits through ``gam_sae.torch`` and the iVAE auxiliary scale."""

from __future__ import annotations

import math

import gamfit
import gam_sae
import numpy as np
import pytest


def test_derive_ivae_aux_scale_matches_old_numpy_formula() -> None:
    aux = np.array(
        [
            [1.0, 2.0, 5.0],
            [2.5, -1.0, 5.0],
            [-0.5, 4.0, 5.0],
            [3.0, 0.5, 5.0],
        ],
        dtype=float,
    )
    amplitude = 0.4
    aux2d = np.ascontiguousarray(aux)
    col_mean = aux2d.mean(axis=0, keepdims=True)
    col_std = aux2d.std(axis=0, keepdims=True)
    safe_std = np.where(col_std > 0.0, col_std, 1.0)
    z = (aux2d - col_mean) / safe_std
    freq = np.arange(1, aux2d.shape[1] + 1, dtype=float).reshape(1, -1)
    expected = np.ascontiguousarray(np.exp(amplitude * np.tanh(freq * z)))

    actual = np.asarray(gam_sae.identifiability.derive_ivae_aux_scale(aux2d))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-12)


def test_periodic_spline_curve_torch_fit_closes_a_circle_in_r2() -> None:
    """End-to-end PeriodicSplineCurve fit through gam_sae.torch.fit on a circle."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import PeriodicSplineCurve
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(0)
    n = 129
    t_np = np.linspace(0.0, 1.0, n)
    y_np = np.stack(
        [
            np.cos(2.0 * np.pi * t_np) + 0.02 * rng.standard_normal(n),
            np.sin(2.0 * np.pi * t_np) + 0.02 * rng.standard_normal(n),
        ],
        axis=1,
    )

    t = torch.as_tensor(t_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    spec = PeriodicSplineCurve(n_knots=10, degree=3, output_dim=2)

    result = torch_fit(t, y, spec)
    fitted = result.fitted.detach().cpu().numpy()
    assert fitted.shape == (n, 2)
    resid = fitted - y_np
    assert np.sqrt((resid ** 2).mean()) < 0.1
    np.testing.assert_allclose(fitted[0], fitted[-1], atol=1e-10)


def test_sphere_torch_fit_smoke_all_kernels() -> None:
    """End-to-end Sphere fit through gam_sae.torch.fit on a spherical cap."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import Sphere
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(7)
    n = 200
    # Sample (lat, lon) uniformly on a band so we have decent coverage.
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n)))
    lon = rng.uniform(-180.0, 180.0, size=n)
    points_np = np.stack([lat, lon], axis=1)

    # Spherical-cap-style synthetic response: cosine of great-circle
    # distance to (0, 0), plus a small bit of noise. Multi-output (D=2)
    # to also cover the matrix-response path.
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    cap = np.cos(lat_r) * np.cos(lon_r)
    y_np = np.stack(
        [cap + 0.05 * rng.standard_normal(n), 0.5 * cap + 0.05 * rng.standard_normal(n)],
        axis=1,
    )

    points = torch.as_tensor(points_np, dtype=torch.float64)
    response = torch.as_tensor(y_np, dtype=torch.float64)

    for kernel in ("sobolev", "harmonic"):
        n_centers = 20 if kernel != "harmonic" else 5  # harmonic: L → 5*(5+2)=35 cols
        spec = Sphere(n_centers=n_centers, penalty_order=2, kernel=kernel, radians=False)
        result = torch_fit(points, response, spec)
        coef_t = result.coefficients
        if isinstance(coef_t, list):
            coef_t = torch.stack(coef_t, dim=0)
        coef = coef_t.detach().cpu().numpy()
        fitted = result.fitted.detach().cpu().numpy()
        assert coef.ndim == 2 and coef.shape[1] == 2, (
            f"kernel={kernel}: coef shape {coef.shape}"
        )
        if kernel == "harmonic":
            assert coef.shape[0] == n_centers * (n_centers + 2), (
                f"harmonic basis dim mismatch: got {coef.shape[0]}, "
                f"expected L*(L+2)={n_centers * (n_centers + 2)}"
            )
        assert np.all(np.isfinite(coef)), f"kernel={kernel}: NaN/Inf in coefficients"
        assert fitted.shape == (n, 2)
        assert np.all(np.isfinite(fitted)), f"kernel={kernel}: NaN/Inf in fitted"


def test_torch_monotone_increasing_smooth() -> None:
    """Constrained BSpline fit through gam_sae.torch.fit enforces monotone
    non-decreasing fitted values on x ∈ [0, 1]."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(0)
    n = 200
    x_np = np.sort(rng.uniform(0.0, 1.0, size=n))
    y_np = x_np ** 2 + 0.02 * rng.standard_normal(n)

    x = torch.as_tensor(x_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    spec = BSpline(degree=3, shape_constraint="monotone_increasing")
    result = torch_fit(x, y, spec)
    fitted_at_data = result.fitted.detach().cpu().numpy().squeeze()
    # x_np is sorted, so fitted_at_data should be (numerically) non-decreasing.
    diffs = np.diff(fitted_at_data)
    assert (diffs >= -1e-6).all(), (
        "monotone_increasing fit violates non-decreasing constraint; "
        f"min diff={diffs.min()}"
    )


def test_torch_convex_smooth() -> None:
    """Constrained BSpline fit through gam_sae.torch.fit enforces convexity
    (second differences ≥ 0) on x ∈ [0, 1]."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(1)
    n = 240
    x_np = np.linspace(0.0, 1.0, n)
    y_np = (x_np - 0.5) ** 2 + 0.02 * rng.standard_normal(n)

    x = torch.as_tensor(x_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    spec = BSpline(degree=3, shape_constraint="convex")
    result = torch_fit(x, y, spec)
    fitted_at_grid = result.fitted.detach().cpu().numpy().squeeze()
    second_diffs = np.diff(fitted_at_grid, n=2)
    assert (second_diffs >= -1e-5).all(), (
        f"convex fit violates ≥0 second-diff constraint; min={second_diffs.min()}"
    )


def test_torch_monotone_smooth_backward_finite_gradient() -> None:
    """Constrained Gaussian REML torch fit on monotone data lands at an
    interior cert (empty active set), and the envelope-theorem backward
    must succeed with finite gradients."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2)
    n = 80
    x_np = np.sort(rng.uniform(0.0, 1.0, size=n))
    # y is monotone non-decreasing in x by construction (x², small noise on
    # a sorted x): the monotone_increasing constraint should not bind.
    y_np = x_np ** 2 + 0.02 * rng.standard_normal(n)

    x = torch.as_tensor(x_np, dtype=torch.float64, requires_grad=True)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    spec = BSpline(degree=3, shape_constraint="monotone_increasing")
    result = torch_fit(x, y, spec)
    fitted = result.fitted
    assert torch.isfinite(fitted).all(), "fitted contains NaN/Inf"
    fitted.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all(), "x.grad has non-finite entries"


def test_torch_additive_recovers_per_smooth_lambda() -> None:
    """The torch additive path now routes to the multi-block Rust REML
    driver, so a fit with one wiggly response component and one smooth
    one must recover noticeably different per-block λs (ratio > 5)."""
    torch = pytest.importorskip("torch")
    from gam_sae.torch import Duchon, fit

    rng = np.random.default_rng(11)
    n = 1000
    # Independent uniform covariates so the two smooths are not collinear.
    x1 = rng.uniform(0.0, 1.0, n)
    x2 = rng.uniform(0.0, 1.0, n)
    # Wiggly true function on x1 (sin at 3 cycles), very smooth (near-linear)
    # true function on x2. The REML criterion should drive λ_1 well below
    # λ_2 because x2's effect is fully captured by the Duchon m=2 null space
    # (constant + linear) and demands maximal shrinkage of the wiggly basis.
    f_wiggly = np.sin(6.0 * np.pi * x1)
    f_smooth = 0.7 * x2 - 0.3
    y_np = f_wiggly + f_smooth + 0.1 * rng.standard_normal(n)

    pts1 = torch.as_tensor(x1, dtype=torch.float64).reshape(-1, 1)
    pts2 = torch.as_tensor(x2, dtype=torch.float64).reshape(-1, 1)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    centers = torch.linspace(0.0, 1.0, 20, dtype=torch.float64).reshape(-1, 1)

    result = fit(
        points=[pts1, pts2],
        response=y,
        smooths=[Duchon(centers=centers, m=2), Duchon(centers=centers, m=2)],
    )

    lambdas = result.lambdas
    assert lambdas.ndim == 1 and lambdas.shape[0] == 2, (
        f"expected per-smooth λ of shape (2,); got {tuple(lambdas.shape)}"
    )
    lam_vals = lambdas.detach().cpu().numpy().astype(float)
    assert np.all(np.isfinite(lam_vals)), f"λ has non-finite entries: {lam_vals}"
    assert np.all(lam_vals > 0.0), f"λ has non-positive entries: {lam_vals}"
    ratio = float(max(lam_vals) / max(min(lam_vals), 1e-300))
    assert ratio > 5.0, (
        f"per-smooth λ should diverge (wiggly vs smooth); got λ = {lam_vals}, "
        f"ratio max/min = {ratio:.3g}"
    )


def test_gaussian_reml_fit_blocks_torch_backward_finite_gradients() -> None:
    """Multi-block per-smooth-λ REML torch surface produces finite gradients.

    Builds two random design blocks plus row weights with ``requires_grad=True``
    and a random response, runs the autograd forward through
    :class:`gam_sae.torch._reml._GaussianRemlFitBlocksFn`, computes a squared
    error on ``fitted``, calls ``.backward()``, and verifies the gradients
    propagated to the design blocks, ``y``, and weights are finite and not all
    zero.
    """
    torch = pytest.importorskip("torch")
    from gam_sae.torch import _reml as torch_reml

    rng = np.random.default_rng(20260522)
    n = 20
    p_per = 4
    x1 = torch.tensor(rng.standard_normal((n, p_per)), dtype=torch.float64, requires_grad=True)
    x2 = torch.tensor(rng.standard_normal((n, p_per)), dtype=torch.float64, requires_grad=True)
    s1 = torch.tensor(np.eye(p_per), dtype=torch.float64)
    s2 = torch.tensor(np.eye(p_per), dtype=torch.float64)
    y = torch.tensor(rng.standard_normal((n, 1)), dtype=torch.float64, requires_grad=True)
    weights = torch.tensor(rng.uniform(0.5, 1.5, n), dtype=torch.float64, requires_grad=True)

    out = torch_reml.gaussian_reml_fit_blocks([x1, x2], [s1, s2], y, weights=weights)
    assert out.lambdas.shape == (2,)
    assert out.log_lambdas.shape == (2,)
    assert out.fitted.shape == (n, 1)
    assert len(out.coefficients) == 2
    assert out.coefficients[0].shape == (p_per, 1)
    assert out.edf.shape == (2,)

    loss = (out.fitted - y).square().sum()
    loss.backward()

    assert x1.grad is not None and torch.isfinite(x1.grad).all()
    assert x2.grad is not None and torch.isfinite(x2.grad).all()
    assert y.grad is not None and torch.isfinite(y.grad).all()
    assert weights.grad is not None and torch.isfinite(weights.grad).all()
    # Some entries must be nonzero — perturbing a random design or response
    # always shifts the fit.
    assert float(x1.grad.abs().sum()) > 0.0
    assert float(x2.grad.abs().sum()) > 0.0
    assert float(y.grad.abs().sum()) > 0.0
    assert float(weights.grad.abs().sum()) > 0.0


def test_gaussian_reml_fit_blocks_torch_roundtrip_lambdas_converge() -> None:
    """Round-trip fit → predict → fit-again converges to the same λ.

    A second fit warm-started from the converged log-λ\\* should produce
    essentially the same per-smooth λ vector.
    """
    torch = pytest.importorskip("torch")
    from gam_sae.torch import _reml as torch_reml

    rng = np.random.default_rng(202605221)
    n = 40
    p_per = 4
    x1 = torch.tensor(rng.standard_normal((n, p_per)), dtype=torch.float64)
    x2 = torch.tensor(rng.standard_normal((n, p_per)), dtype=torch.float64)
    s1 = torch.tensor(np.eye(p_per), dtype=torch.float64)
    s2 = torch.tensor(np.eye(p_per), dtype=torch.float64)
    y = torch.tensor(rng.standard_normal((n, 1)), dtype=torch.float64)

    first = torch_reml.gaussian_reml_fit_blocks([x1, x2], [s1, s2], y)
    log_lam_star = first.log_lambdas.detach().clone()
    second = torch_reml.gaussian_reml_fit_blocks(
        [x1, x2], [s1, s2], y, init_log_lambdas=log_lam_star
    )
    np.testing.assert_allclose(
        second.lambdas.detach().numpy(),
        first.lambdas.detach().numpy(),
        rtol=1.0e-4,
        atol=1.0e-6,
    )


def test_torch_fit_single_bspline_recovers_quadratic() -> None:
    """`fit(x, y, BSpline(...))` returns finite fitted values + coefficients."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2026052204)
    n = 150
    x_np = np.sort(rng.uniform(0.0, 1.0, size=n))
    y_np = x_np ** 2 + 0.05 * rng.standard_normal(n)

    x = torch.as_tensor(x_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    knots = np.linspace(0.0, 1.0, 12)
    spec = BSpline(knots=knots, degree=3)
    result = torch_fit(x, y, spec)
    fitted = result.fitted.detach().cpu().numpy().reshape(-1)
    assert fitted.shape == (n,)
    assert np.all(np.isfinite(fitted))
    rmse = float(np.sqrt(np.mean((fitted - y_np) ** 2)))
    assert rmse < 0.2, f"BSpline fit too poor; rmse={rmse:.3g}"


def test_torch_fit_additive_duchon_plus_bspline() -> None:
    """Additive fit through `gam_sae.torch.fit` with a Duchon + a BSpline."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline, Duchon
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2026052205)
    n = 200
    x1 = rng.uniform(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 1.0, size=n)
    y_np = np.sin(2.0 * np.pi * x1) + 0.5 * x2 + 0.05 * rng.standard_normal(n)

    pts1 = torch.as_tensor(x1, dtype=torch.float64).reshape(-1, 1)
    pts2 = torch.as_tensor(x2, dtype=torch.float64).reshape(-1, 1)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    centers_d = torch.linspace(0.0, 1.0, 15, dtype=torch.float64).reshape(-1, 1)
    knots = np.linspace(0.0, 1.0, 10)

    result = torch_fit(
        points=[pts1, pts2],
        response=y,
        smooths=[Duchon(centers=centers_d, m=2), BSpline(knots=knots, degree=3)],
    )
    fitted = result.fitted.detach().cpu().numpy().reshape(-1)
    assert fitted.shape == (n,)
    assert np.all(np.isfinite(fitted))
    # λ vector must be length F=2.
    lambdas = result.lambdas.detach().cpu().numpy().reshape(-1)
    assert lambdas.shape == (2,)
    assert np.all(np.isfinite(lambdas))


def test_torch_fit_periodic_spline_curve_multi_output_coefficients_shape() -> None:
    """PeriodicSplineCurve fit through `torch.fit` returns (K, D) coefficients."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import PeriodicSplineCurve
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2026052206)
    n = 128
    t_np = np.linspace(0.0, 1.0, n, endpoint=False)
    y_np = np.stack(
        [
            np.cos(2.0 * np.pi * t_np) + 0.02 * rng.standard_normal(n),
            np.sin(2.0 * np.pi * t_np) + 0.02 * rng.standard_normal(n),
            np.cos(4.0 * np.pi * t_np) + 0.02 * rng.standard_normal(n),
        ],
        axis=1,
    )
    t = torch.as_tensor(t_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    spec = PeriodicSplineCurve(n_knots=12, degree=3, output_dim=3)
    result = torch_fit(t, y, spec)
    coef_t = result.coefficients
    if isinstance(coef_t, list):
        coef_t = torch.stack(coef_t, dim=0)
    coef = coef_t.detach().cpu().numpy()
    assert coef.ndim == 2 and coef.shape[1] == 3
    fitted = result.fitted.detach().cpu().numpy()
    assert fitted.shape == (n, 3)
    assert np.all(np.isfinite(fitted))


def test_torch_fit_sphere_each_kernel_basic_fit() -> None:
    """`fit(latlon, y, Sphere(...))` runs end-to-end for every kernel.

    Complements the existing multi-output smoke test by checking the
    single-output (D=1) code path for every kernel.
    """
    torch = pytest.importorskip("torch")
    from gamfit.smooth import Sphere
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2026052207)
    n = 120
    lat = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=n)))
    lon = rng.uniform(-180.0, 180.0, size=n)
    points_np = np.stack([lat, lon], axis=1)
    cap = np.cos(np.radians(lat)) * np.cos(np.radians(lon))
    y_np = cap + 0.05 * rng.standard_normal(n)

    points = torch.as_tensor(points_np, dtype=torch.float64)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    for kernel in ("sobolev", "harmonic"):
        n_centers = 15 if kernel != "harmonic" else 4
        spec = Sphere(
            n_centers=n_centers, penalty_order=2, kernel=kernel, radians=False,
        )
        result = torch_fit(points, y, spec)
        fitted = result.fitted.detach().cpu().numpy().reshape(-1)
        assert fitted.shape == (n,), f"kernel={kernel}: fitted shape {fitted.shape}"
        assert np.all(np.isfinite(fitted)), f"kernel={kernel}: NaN/Inf in fitted"


def test_torch_fit_rejects_shape_constraint_with_multi_smooth_list() -> None:
    """`shape_constraint` on the torch fit path is single-smooth only;
    a list of smooths with any non-None constraint must raise."""
    torch = pytest.importorskip("torch")
    from gamfit.smooth import BSpline
    from gam_sae.torch import fit as torch_fit

    rng = np.random.default_rng(2026052208)
    n = 60
    x_np = np.sort(rng.uniform(0.0, 1.0, size=n))
    y_np = x_np ** 2 + 0.05 * rng.standard_normal(n)
    x = torch.as_tensor(x_np, dtype=torch.float64).reshape(-1, 1)
    y = torch.as_tensor(y_np, dtype=torch.float64)
    # Two smooths, one of them carries a shape_constraint.
    knots = np.linspace(0.0, 1.0, 10)
    smooths = [
        BSpline(knots=knots, degree=3, shape_constraint="monotone_increasing"),
        BSpline(knots=knots, degree=3),
    ]
    with pytest.raises(NotImplementedError):
        torch_fit(points=[x, x], response=y, smooths=smooths)

