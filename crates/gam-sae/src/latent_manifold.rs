//! The manifolds an atom's coordinates live on, and the coordinates themselves.
//!
//! A circle, a sphere or an interval is updated on the manifold: a step wraps, is normalized, or
//! stops at the end, instead of leaving the chart. The retractions and the conversion of a Euclidean
//! Hessian follow Absil, Mahony and Sepulchre (2008).

use gam_linalg::matrix::symmetrize_in_place;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};

/// Natural manifold for per-row latent-coordinate updates.
///
/// `Euclidean` preserves the original additive update. `Circle` is a scalar
/// angular coordinate wrapped modulo `2π`. `Sphere { dim }` is the embedded
/// unit sphere in `R^dim`, with retraction `(t + ξ) / ||t + ξ||`. `Product`
/// composes these blockwise; inside a product, `Euclidean` denotes one
/// unconstrained scalar axis.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum LatentManifold {
    /// Unconstrained `R^d` — the current default.
    #[default]
    Euclidean,
    /// Scalar periodic coordinate on `S^1` with caller-supplied period.
    ///
    /// Wraps modulo `period`; pass `period = 2π` for radian conventions and
    /// `period = 1.0` for basis evaluators that interpret the latent as a
    /// fraction of one period.
    Circle { period: f64 },
    /// Embedded unit sphere `S^(dim-1)`.
    Sphere { dim: usize },
    /// Closed interval in `R`; the retraction clamps to the boundary.
    Interval { lo: f64, hi: f64 },
    /// Product manifold, split block-by-block in row-major ambient storage.
    Product(Vec<LatentManifold>),
}

/// The integration support of one factor of a coordinate prior.
///
/// A prior's partition function is an integral over the coordinate's actual
/// support, so one quadratic energy normalizes differently on each support:
/// `√(2π/α)` on the line, a von Mises Bessel expression on a circle, a truncated
/// normal mass on an interval, and a Bingham surface integral on an embedded
/// sphere. Periodicity ([`LatentManifold::axis_periods`]) cannot select among
/// these, because an interval axis and a sphere axis are both non-periodic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CoordinatePriorSupport {
    /// One unconstrained real axis (Lebesgue measure on `R`).
    Line,
    /// One periodic axis (arc length on `[0, period)`).
    Circle { period: f64 },
    /// One bounded axis (Lebesgue measure on `[lo, hi]`).
    Interval { lo: f64, hi: f64 },
    /// `dim` ambient axes holding a unit vector (surface measure on `S^(dim-1)`).
    Sphere { dim: usize },
}

impl CoordinatePriorSupport {
    /// Number of ambient coordinate axes this factor spans.
    pub fn ambient_axes(&self) -> usize {
        match self {
            Self::Sphere { dim } => *dim,
            Self::Line | Self::Circle { .. } | Self::Interval { .. } => 1,
        }
    }
}

impl LatentManifold {
    pub fn is_euclidean(&self) -> bool {
        matches!(self, Self::Euclidean)
    }

    /// Whether the Euclidean→Riemannian geometry transform applied by
    /// `SaeManifoldTerm::apply_sae_riemannian_geometry` is the **identity** on the per-row
    /// gradient, `H_tt`, and `H_tβ` blocks for *every* coordinate `t` on this chart.
    ///
    /// This is the exact condition under which a coupled Gauss-Newton block
    /// `μ AᵀA = [[htt, cross],[crossᵀ, hbb]]` assembled from one residual
    /// Jacobian survives the geometry pass with its PSD coherence intact: if
    /// the transform leaves `htt` and the `htbeta` cross-block untouched, the
    /// whole block is still `μ AᵀA` (PSD) and its Schur complement is PSD, so
    /// the isometry cross-coupling can be kept (faster, exact Newton).
    ///
    /// A chart that rewrites `htt` with a curvature/connection term or
    /// column-projects the cross-block (`Sphere`, an active `Interval`
    /// boundary, any curved `Product` factor) breaks that pairing — the
    /// cross-block is then no longer matched to diagonals from the same
    /// Jacobian and the Schur complement can go indefinite (the #681
    /// circle/sphere failure mode). Such charts must drop the cross-block.
    ///
    /// Flat charts (`Euclidean`, `Circle`, and `Product`s built only from
    /// these) transform as the identity unconditionally — their tangent
    /// projection is the identity, they carry no connection term, and they add
    /// no normal pinning — so coherence is preserved and the cross-block is
    /// kept. `Interval` is excluded: its tangent projection masks coordinates
    /// at an active boundary (a `t`-dependent projection), which breaks the
    /// pairing exactly like a curved chart.
    pub fn preserves_isometry_cross_block_coherence(&self) -> bool {
        match self {
            Self::Euclidean | Self::Circle { .. } => true,
            Self::Sphere { .. } | Self::Interval { .. } => false,
            Self::Product(parts) => parts
                .iter()
                .all(|part| part.preserves_isometry_cross_block_coherence()),
        }
    }

    /// Whether [`Self::retract`] moves a point by the step itself, up to wrapping a period or
    /// stopping at the end of an interval, so that a Newton step in the coordinates is the motion
    /// taken. A sphere normalizes the moved point instead.
    pub fn adds_the_step(&self) -> bool {
        match self {
            Self::Euclidean | Self::Circle { .. } | Self::Interval { .. } => true,
            Self::Sphere { .. } => false,
            Self::Product(parts) => parts.iter().all(Self::adds_the_step),
        }
    }

    pub fn ambient_dim(&self, fallback_dim: usize) -> usize {
        match self {
            Self::Euclidean => fallback_dim,
            Self::Circle { .. } | Self::Interval { .. } => 1,
            Self::Sphere { dim } => *dim,
            Self::Product(parts) => parts.iter().map(|part| part.ambient_dim(1)).sum(),
        }
    }

    /// Tangent dimension of the manifold, the degrees of freedom a point on it
    /// has. It is [`Self::ambient_dim`] except on an embedded sphere, whose unit
    /// vector in `R^dim` stores `dim` numbers for the `dim − 1` dimensions of
    /// `S^(dim−1)`.
    pub fn intrinsic_dim(&self, fallback_dim: usize) -> usize {
        match self {
            Self::Euclidean => fallback_dim,
            Self::Circle { .. } | Self::Interval { .. } => 1,
            Self::Sphere { dim } => dim.saturating_sub(1),
            Self::Product(parts) => parts.iter().map(|part| part.intrinsic_dim(1)).sum(),
        }
    }

    /// Per-ambient-axis periodicity: `Some(period)` for an axis that wraps
    /// modulo a finite period (a `Circle` factor, including the longitude of
    /// the lat/lon sphere chart), `None` for a non-periodic axis (Euclidean,
    /// Interval, or an embedded `Sphere` axis whose retraction is smooth and
    /// has no cut).
    ///
    /// Used by the SAE-manifold ARD prior to switch from the cut-discontinuous
    /// Euclidean `½α t²` to a smooth von-Mises energy on periodic axes. The
    /// embedded `Sphere` is deliberately reported as non-periodic: its
    /// retraction `(t+ξ)/‖t+ξ‖` is globally smooth, so the ambient `½α‖t‖²`
    /// prior has no discontinuity there. Periodicity selects only the energy;
    /// the prior's normalizer depends on the support, which
    /// [`Self::prior_supports`] reports.
    pub fn axis_periods(&self, latent_dim: usize) -> Vec<Option<f64>> {
        match self {
            Self::Euclidean => vec![None; latent_dim],
            Self::Circle { period } => {
                assert!(
                    period.is_finite() && *period > 0.0,
                    "LatentManifold::Circle requires a finite positive period; got {period}"
                );
                vec![Some(*period)]
            }
            Self::Sphere { dim } => vec![None; *dim],
            Self::Interval { .. } => vec![None],
            Self::Product(parts) => {
                let mut out = Vec::with_capacity(self.ambient_dim(1));
                for part in parts {
                    out.extend(part.axis_periods(1));
                }
                out
            }
        }
    }

    /// Integration supports of the coordinate-prior factors, in ambient axis
    /// order. Their [`CoordinatePriorSupport::ambient_axes`] tile the ambient
    /// width. A top-level `Euclidean` is `R^latent_dim`, i.e. `latent_dim` lines;
    /// inside a product it is one line.
    pub fn prior_supports(&self, latent_dim: usize) -> Vec<CoordinatePriorSupport> {
        let mut out = Vec::with_capacity(self.ambient_dim(latent_dim));
        self.push_prior_supports(latent_dim, &mut out);
        out
    }

    fn push_prior_supports(&self, fallback_dim: usize, out: &mut Vec<CoordinatePriorSupport>) {
        match self {
            Self::Euclidean => {
                out.extend(std::iter::repeat_n(CoordinatePriorSupport::Line, fallback_dim));
            }
            Self::Circle { period } => out.push(CoordinatePriorSupport::Circle { period: *period }),
            Self::Interval { lo, hi } => out.push(CoordinatePriorSupport::Interval { lo: *lo, hi: *hi }),
            Self::Sphere { dim } => out.push(CoordinatePriorSupport::Sphere { dim: *dim }),
            Self::Product(parts) => {
                for part in parts {
                    part.push_prior_supports(1, out);
                }
            }
        }
    }

    /// Project an arbitrary ambient point back to the manifold.
    pub fn project_point(&self, t: ArrayView1<'_, f64>) -> Array1<f64> {
        match self {
            Self::Euclidean => t.to_owned(),
            Self::Circle { period } => {
                let mut out = Array1::<f64>::zeros(1);
                out[0] = wrap_to_period(t[0], *period);
                out
            }
            Self::Sphere { dim } => {
                assert_eq!(t.len(), *dim);
                normalize_or_axis(t, *dim)
            }
            Self::Interval { lo, hi } => {
                // Order the bounds defensively: `f64::clamp` panics if min > max,
                // so a reversed `Interval { lo, hi }` would otherwise crash deep
                // in projection rather than clamp into the intended range.
                let (lo, hi) = if lo <= hi { (*lo, *hi) } else { (*hi, *lo) };
                let mut out = Array1::<f64>::zeros(1);
                out[0] = t[0].clamp(lo, hi);
                out
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(t.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let projected = part.project_point(t.slice(s![offset..offset + dim]));
                    for a in 0..dim {
                        out[offset + a] = projected[a];
                    }
                    offset += dim;
                }
                assert_eq!(offset, t.len());
                out
            }
        }
    }

    /// Retraction `R_t(ξ)`, using closed-form analytic maps for every variant.
    pub fn retract(&self, t: ArrayView1<'_, f64>, xi: ArrayView1<'_, f64>) -> Array1<f64> {
        assert_eq!(t.len(), xi.len());
        match self {
            Self::Euclidean => {
                let mut out = t.to_owned();
                for a in 0..out.len() {
                    out[a] += xi[a];
                }
                out
            }
            Self::Circle { period } => {
                let mut out = Array1::<f64>::zeros(1);
                out[0] = wrap_to_period(t[0] + xi[0], *period);
                out
            }
            Self::Sphere { dim } => {
                assert_eq!(t.len(), *dim);
                let mut y = Array1::<f64>::zeros(*dim);
                for a in 0..*dim {
                    y[a] = t[a] + xi[a];
                }
                normalize_or_axis(y.view(), *dim)
            }
            Self::Interval { lo, hi } => {
                // Order the bounds defensively: `f64::clamp` panics if min > max,
                // so a reversed `Interval { lo, hi }` would otherwise crash the
                // retraction instead of clamping into the intended range.
                let (lo, hi) = if lo <= hi { (*lo, *hi) } else { (*hi, *lo) };
                let mut out = Array1::<f64>::zeros(1);
                out[0] = (t[0] + xi[0]).clamp(lo, hi);
                out
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(t.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let next = part.retract(
                        t.slice(s![offset..offset + dim]),
                        xi.slice(s![offset..offset + dim]),
                    );
                    for a in 0..dim {
                        out[offset + a] = next[a];
                    }
                    offset += dim;
                }
                assert_eq!(offset, t.len());
                out
            }
        }
    }

    /// Orthogonal projection of an ambient vector onto `T_t M`.
    pub fn project_to_tangent(
        &self,
        t: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(t.len(), v.len());
        match self {
            Self::Euclidean | Self::Circle { .. } => v.to_owned(),
            Self::Sphere { dim } => {
                assert_eq!(t.len(), *dim);
                let tv = t.dot(&v);
                let mut out = v.to_owned();
                for a in 0..*dim {
                    out[a] -= tv * t[a];
                }
                out
            }
            Self::Interval { lo, hi } => {
                let mut out = Array1::<f64>::zeros(1);
                let at_lo = t[0] <= *lo && v[0] < 0.0;
                let at_hi = t[0] >= *hi && v[0] > 0.0;
                out[0] = if at_lo || at_hi { 0.0 } else { v[0] };
                out
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(v.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let projected = part.project_to_tangent(
                        t.slice(s![offset..offset + dim]),
                        v.slice(s![offset..offset + dim]),
                    );
                    for a in 0..dim {
                        out[offset + a] = projected[a];
                    }
                    offset += dim;
                }
                assert_eq!(offset, v.len());
                out
            }
        }
    }

    /// The ambient axes [`Self::project_gradient_to_tangent`] holds fixed: interval
    /// coordinates at an endpoint whose descent direction `−g` leaves the interval.
    /// Every other factor's projection is a smooth tangent projector and pins no
    /// single axis. Indices are in this manifold's ambient layout, ascending.
    pub fn gradient_pinned_axes(
        &self,
        t: ArrayView1<'_, f64>,
        g: ArrayView1<'_, f64>,
    ) -> Vec<usize> {
        assert_eq!(t.len(), g.len());
        let mut pinned = Vec::new();
        self.push_gradient_pinned_axes(t, g, 0, &mut pinned);
        pinned
    }

    fn push_gradient_pinned_axes(
        &self,
        t: ArrayView1<'_, f64>,
        g: ArrayView1<'_, f64>,
        offset: usize,
        pinned: &mut Vec<usize>,
    ) {
        match self {
            Self::Euclidean | Self::Circle { .. } | Self::Sphere { .. } => {}
            Self::Interval { lo, hi } => {
                if interval_descent_exits(*lo, *hi, t[0], g[0]) {
                    pinned.push(offset);
                }
            }
            Self::Product(parts) => {
                let mut local = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    part.push_gradient_pinned_axes(
                        t.slice(s![local..local + dim]),
                        g.slice(s![local..local + dim]),
                        offset + local,
                        pinned,
                    );
                    local += dim;
                }
                assert_eq!(local, g.len());
            }
        }
    }

    /// Project an objective gradient onto the linearized feasible update space.
    ///
    /// For smooth manifolds this is the usual tangent projection. For interval
    /// endpoints the sign test is applied to the descent direction `-g`: at the
    /// upper endpoint, a negative gradient would step outward, so the coordinate
    /// is held fixed; at the lower endpoint, a positive gradient would step
    /// outward. This is distinct from [`Self::project_to_tangent`], whose
    /// interval branch projects update velocities.
    pub fn project_gradient_to_tangent(
        &self,
        t: ArrayView1<'_, f64>,
        g: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(t.len(), g.len());
        match self {
            Self::Euclidean | Self::Circle { .. } | Self::Sphere { .. } => {
                self.project_to_tangent(t, g)
            }
            Self::Interval { lo, hi } => {
                let mut out = Array1::<f64>::zeros(1);
                out[0] = if interval_descent_exits(*lo, *hi, t[0], g[0]) {
                    0.0
                } else {
                    g[0]
                };
                out
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(g.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let projected = part.project_gradient_to_tangent(
                        t.slice(s![offset..offset + dim]),
                        g.slice(s![offset..offset + dim]),
                    );
                    for a in 0..dim {
                        out[offset + a] = projected[a];
                    }
                    offset += dim;
                }
                // The per-part ambient widths (`part.ambient_dim(1)`) must tile
                // `g` exactly. This holds because every `Product` is built in
                // expanded scalar-factor form — a multi-dimensional Euclidean
                // atom is stored as `d` single-axis `Euclidean` children, never
                // one `d`-wide `Euclidean` (which `ambient_dim(1)` would
                // under-count as one axis, mis-tiling a mixed-dimension composite
                // and firing here — the #2295 zoo-fit panic). See
                // `SaeManifoldTerm::append_coordinate_manifold_parts`.
                assert_eq!(
                    offset,
                    g.len(),
                    "Product factor ambient widths ({offset}) must tile the gradient ({}); a \
                     Product must be in expanded scalar-factor form (see #2295)",
                    g.len()
                );
                out
            }
        }
    }

    /// Project a coordinate-space Jacobian/cross-block column with the same
    /// active interval coordinates selected by
    /// [`Self::project_gradient_to_tangent`].
    pub fn project_vector_to_gradient_tangent(
        &self,
        t: ArrayView1<'_, f64>,
        g: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(t.len(), g.len());
        assert_eq!(t.len(), v.len());
        match self {
            Self::Euclidean | Self::Circle { .. } | Self::Sphere { .. } => {
                self.project_to_tangent(t, v)
            }
            Self::Interval { lo, hi } => {
                let mut out = Array1::<f64>::zeros(1);
                out[0] = if interval_descent_exits(*lo, *hi, t[0], g[0]) {
                    0.0
                } else {
                    v[0]
                };
                out
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(v.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let projected = part.project_vector_to_gradient_tangent(
                        t.slice(s![offset..offset + dim]),
                        g.slice(s![offset..offset + dim]),
                        v.slice(s![offset..offset + dim]),
                    );
                    for a in 0..dim {
                        out[offset + a] = projected[a];
                    }
                    offset += dim;
                }
                assert_eq!(offset, v.len());
                out
            }
        }
    }

    /// Project every column of `matrix` with
    /// [`Self::project_vector_to_gradient_tangent`].
    pub fn project_matrix_columns_to_gradient_tangent(
        &self,
        t: ArrayView1<'_, f64>,
        g: ArrayView1<'_, f64>,
        matrix: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros(matrix.dim());
        assert_eq!(matrix.nrows(), t.len());
        for col_idx in 0..matrix.ncols() {
            let col = self.project_vector_to_gradient_tangent(t, g, matrix.column(col_idx));
            for row_idx in 0..matrix.nrows() {
                out[[row_idx, col_idx]] = col[row_idx];
            }
        }
        out
    }

    /// Convert Euclidean Hessian action `eh · xi` to Riemannian Hessian action.
    ///
    /// For the sphere this is the Absil/Mahony/Sepulchre embedded-sphere
    /// conversion: differentiate the projected gradient and project back to
    /// the tangent space. The ambient derivative includes the normal
    /// curvature term `-<grad_R, ξ> t`; the tangent action is equivalent to
    /// `P_t(eh ξ) - <eg, t> ξ`.
    pub(crate) fn euclidean_to_riemannian_hessian(
        &self,
        t: ArrayView1<'_, f64>,
        eg: ArrayView1<'_, f64>,
        eh: ArrayView2<'_, f64>,
        xi: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(t.len(), eg.len());
        assert_eq!(t.len(), xi.len());
        assert_eq!(eh.nrows(), t.len());
        assert_eq!(eh.ncols(), t.len());
        let eh_xi = eh.dot(&xi);
        self.euclidean_hessian_action_to_riemannian(t, eg, xi, eh_xi.view())
    }

    fn euclidean_hessian_action_to_riemannian(
        &self,
        t: ArrayView1<'_, f64>,
        eg: ArrayView1<'_, f64>,
        xi: ArrayView1<'_, f64>,
        eh_xi: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(t.len(), eg.len());
        assert_eq!(t.len(), xi.len());
        assert_eq!(t.len(), eh_xi.len());
        match self {
            Self::Euclidean | Self::Circle { .. } => self.project_to_tangent(t, eh_xi),
            Self::Interval { .. } => self.project_vector_to_gradient_tangent(t, eg, eh_xi),
            Self::Sphere { dim } => {
                assert_eq!(t.len(), *dim);
                let grad_r = self.project_to_tangent(t, eg);
                let mut ambient = self.project_to_tangent(t, eh_xi);
                let eg_normal = eg.dot(&t);
                let normal_curve = grad_r.dot(&xi);
                for a in 0..*dim {
                    ambient[a] -= eg_normal * xi[a];
                    ambient[a] -= normal_curve * t[a];
                }
                self.project_to_tangent(t, ambient.view())
            }
            Self::Product(parts) => {
                let mut out = Array1::<f64>::zeros(t.len());
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let converted = part.euclidean_hessian_action_to_riemannian(
                        t.slice(s![offset..offset + dim]),
                        eg.slice(s![offset..offset + dim]),
                        xi.slice(s![offset..offset + dim]),
                        eh_xi.slice(s![offset..offset + dim]),
                    );
                    for a in 0..dim {
                        out[offset + a] = converted[a];
                    }
                    offset += dim;
                }
                assert_eq!(offset, t.len());
                out
            }
        }
    }

    /// Dense ambient matrix representation of the tangent Hessian action.
    ///
    /// On an embedded sphere factor the tangent action is `P·H·P` with
    /// `P = I − t tᵀ`, singular along the normal `t`. The ambient matrix adds the
    /// complementary projector `I − P = t tᵀ`, so it is `P·H·P ⊕ 1` on
    /// `T_t ⊕ span(t)` and the Cholesky code can factor it. RHS and cross blocks
    /// stay tangent-projected, so the normal line decouples exactly:
    /// * a Newton step has no normal component;
    /// * `log|A|` equals the intrinsic tangent log-determinant (the normal
    ///   eigenvalue is exactly one, `log 1 = 0`);
    /// * `tr(A⁻¹ ∂A)` gains nothing, since `∂(t tᵀ) = ṫ tᵀ + t ṫᵀ` with
    ///   `ṫ ∈ T_t` and `A⁻¹ t = t` give `2 tᵀṫ = 0`.
    ///
    /// The normal line is not an integrated dimension. The Laplace `−½·log 2π`
    /// the criterion pairs into the sphere's prior partition counts only the
    /// `d − 1` tangent dimensions (#2933 F26). Any other normal eigenvalue `c`
    /// would add an unpriced `½·log c` per sphere row, so the block is the
    /// projector itself, not a tunable pin.
    ///
    /// An interval coordinate at an endpoint whose descent direction `−g` leaves the
    /// interval ([`Self::gradient_pinned_axes`]) is the same geometry on one axis:
    /// the gradient-tangent projector zeroes it, the complementary projector is
    /// `e_u e_uᵀ`, and the block is `P·H·P ⊕ 1` there (#4077). Without it a row whose
    /// every coordinate is pinned is an exactly zero block no step solve can factor.
    /// Its mass is not `log 1`: the criterion prices the half-line Laplace mass of the
    /// truncated posterior beside the log-determinant.
    pub fn riemannian_hessian_matrix(
        &self,
        t: ArrayView1<'_, f64>,
        eg: ArrayView1<'_, f64>,
        eh: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let d = t.len();
        let mut out = Array2::<f64>::zeros((d, d));
        let mut xi = Array1::<f64>::zeros(d);
        for a in 0..d {
            xi.fill(0.0);
            xi[a] = 1.0;
            let tangent_xi = self.project_vector_to_gradient_tangent(t, eg, xi.view());
            let col = self.euclidean_to_riemannian_hessian(t, eg, eh, tangent_xi.view());
            for b in 0..d {
                out[[b, a]] = col[b];
            }
        }
        self.add_normal_pinning(t, eg, &mut out);
        symmetrize_in_place(&mut out);
        out
    }

    fn add_normal_pinning(
        &self,
        t: ArrayView1<'_, f64>,
        eg: ArrayView1<'_, f64>,
        matrix: &mut Array2<f64>,
    ) {
        match self {
            Self::Sphere { dim } => {
                assert_eq!(t.len(), *dim);
                // The normal projector `I − P = t tᵀ` (see `riemannian_hessian_matrix`).
                for a in 0..*dim {
                    for b in 0..*dim {
                        matrix[[a, b]] += t[a] * t[b];
                    }
                }
            }
            Self::Product(parts) => {
                let mut offset = 0_usize;
                for part in parts {
                    let dim = part.ambient_dim(1);
                    let mut block =
                        matrix.slice_mut(s![offset..offset + dim, offset..offset + dim]);
                    let mut owned = block.to_owned();
                    part.add_normal_pinning(
                        t.slice(s![offset..offset + dim]),
                        eg.slice(s![offset..offset + dim]),
                        &mut owned,
                    );
                    block.assign(&owned);
                    offset += dim;
                }
            }
            Self::Interval { lo, hi } => {
                // The pinned axis's complementary projector `e_u e_uᵀ`.
                if interval_descent_exits(*lo, *hi, t[0], eg[0]) {
                    matrix[[0, 0]] += 1.0;
                }
            }
            Self::Euclidean | Self::Circle { .. } => {}
        }
    }
}

/// The coordinates of one atom, a point on its manifold for each row.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentCoordValues {
    /// Row by row, so `values[n * latent_dim + k]` is axis `k` of row `n`.
    values: Array1<f64>,
    n_obs: usize,
    latent_dim: usize,
    manifold: LatentManifold,
}

impl LatentCoordValues {
    /// One row of `matrix` for each point, each projected onto the manifold.
    pub fn from_matrix_with_manifold(
        matrix: ArrayView2<'_, f64>,
        manifold: LatentManifold,
    ) -> Self {
        let mut out = Self {
            values: matrix.iter().copied().collect(),
            n_obs: matrix.nrows(),
            latent_dim: matrix.ncols(),
            manifold,
        };
        out.project_all_rows_to_manifold();
        out
    }

    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// How many numbers all points have together.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn manifold(&self) -> &LatentManifold {
        &self.manifold
    }

    /// The period of each axis that has one.
    pub fn effective_axis_periods(&self) -> Vec<Option<f64>> {
        self.manifold.axis_periods(self.latent_dim)
    }

    /// See [`LatentManifold::prior_supports`]. The factors tile the axes.
    pub fn effective_prior_supports(&self) -> Vec<CoordinatePriorSupport> {
        self.manifold.prior_supports(self.latent_dim)
    }

    /// The coordinates row by row.
    pub fn as_flat(&self) -> &Array1<f64> {
        &self.values
    }

    pub fn row(&self, n: usize) -> &[f64] {
        let start = n * self.latent_dim;
        &self.values.as_slice().expect("contiguous")[start..start + self.latent_dim]
    }

    /// One row for each point.
    pub fn as_matrix(&self) -> Array2<f64> {
        let shape = (self.n_obs, self.latent_dim);
        Array2::from_shape_fn(shape, |(n, k)| self.values[n * self.latent_dim + k])
    }

    /// Replace all coordinates, each point projected onto the manifold.
    pub fn set_flat(&mut self, flat: ArrayView1<'_, f64>) {
        assert_eq!(flat.len(), self.values.len());
        self.values.assign(&flat);
        self.project_all_rows_to_manifold();
    }

    /// Move every point by its step along the manifold.
    pub fn retract_flat_delta(&mut self, delta: ArrayView1<'_, f64>) {
        assert_eq!(delta.len(), self.values.len());
        if self.manifold.is_euclidean() {
            self.values += &delta;
            return;
        }
        self.replace_rows(|manifold, start, end, values| {
            manifold.retract(values.slice(s![start..end]), delta.slice(s![start..end]))
        });
    }

    fn project_all_rows_to_manifold(&mut self) {
        if !self.manifold.is_euclidean() {
            self.replace_rows(|manifold, start, end, values| {
                manifold.project_point(values.slice(s![start..end]))
            });
        }
    }

    /// Replace the numbers `start..end` of each row by what `moved` makes of them.
    fn replace_rows(
        &mut self,
        moved: impl Fn(&LatentManifold, usize, usize, &Array1<f64>) -> Array1<f64>,
    ) {
        let width = self.manifold.ambient_dim(self.latent_dim);
        assert_eq!(
            width, self.latent_dim,
            "the manifold holds {width} numbers per point, the coordinates {}",
            self.latent_dim
        );
        for n in 0..self.n_obs {
            let (start, end) = (n * self.latent_dim, (n + 1) * self.latent_dim);
            let next = moved(&self.manifold, start, end, &self.values);
            self.values.slice_mut(s![start..end]).assign(&next);
        }
    }
}

/// Whether the descent direction `−g` leaves `[lo, hi]` from the point `t`: at the
/// lower endpoint a positive gradient steps outward, at the upper one a negative
/// gradient does. The one predicate every gradient-tangent projection of an
/// interval coordinate and [`LatentManifold::gradient_pinned_axes`] read.
fn interval_descent_exits(lo: f64, hi: f64, t: f64, g: f64) -> bool {
    (t <= lo && g > 0.0) || (t >= hi && g < 0.0)
}

fn wrap_to_period(x: f64, period: f64) -> f64 {
    assert!(
        period.is_finite() && period > 0.0,
        "wrap_to_period requires a finite positive period; got {period}"
    );
    let y = x.rem_euclid(period);
    if y == period { 0.0 } else { y }
}

/// Normalize `v[0..dim]` to a unit vector (for `LatentManifold::Sphere`
/// projection and retraction).
///
/// "Or axis": if the input is zero or non-finite (degenerate or numerical
/// mishap in caller), gracefully fall back to the canonical first axis
/// unit vector `[1, 0, …, 0]`. This removes a hard panic while preserving
/// the sphere contract that every returned point has unit Euclidean norm.
/// Callers (project_point / retract on Sphere) already ensure dim matches
/// the view length for the manifold component.
fn normalize_or_axis(v: ArrayView1<'_, f64>, dim: usize) -> Array1<f64> {
    let mut norm_sq = 0.0_f64;
    for a in 0..dim {
        norm_sq += v[a] * v[a];
    }
    // Any positive finite `‖v‖²` normalizes without overflow: `1/√x` for the
    // smallest positive double is ~1e162, well inside range. Only an exactly
    // zero (or non-finite) norm has no direction and falls back to the axis.
    if norm_sq > 0.0 && norm_sq.is_finite() {
        let inv = 1.0 / norm_sq.sqrt();
        let mut out = Array1::<f64>::zeros(dim);
        for a in 0..dim {
            out[a] = v[a] * inv;
        }
        out
    } else {
        // "or axis" fallback — beautiful, non-panicking resolution for
        // degenerate ambient vector on the sphere.
        let mut out = Array1::<f64>::zeros(dim);
        if dim > 0 {
            out[0] = 1.0;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::array;

    /// #2933 F24: the prior normalizer needs the support, which periodicity alone
    /// cannot supply — an interval axis and a sphere axis are both non-periodic.
    #[test]
    fn prior_supports_separate_line_interval_circle_and_sphere() {
        assert_eq!(
            LatentManifold::Euclidean.prior_supports(3),
            vec![CoordinatePriorSupport::Line; 3]
        );
        let sphere = LatentManifold::Sphere { dim: 3 };
        assert_eq!(sphere.axis_periods(3), vec![None; 3]);
        assert_eq!(
            sphere.prior_supports(3),
            vec![CoordinatePriorSupport::Sphere { dim: 3 }]
        );
        let mobius = LatentManifold::Product(vec![
            LatentManifold::Circle { period: 2.0 },
            LatentManifold::Interval { lo: -1.0, hi: 1.0 },
        ]);
        assert_eq!(mobius.axis_periods(2), vec![Some(2.0), None]);
        assert_eq!(
            mobius.prior_supports(2),
            vec![
                CoordinatePriorSupport::Circle { period: 2.0 },
                CoordinatePriorSupport::Interval { lo: -1.0, hi: 1.0 },
            ]
        );
        let patch = LatentManifold::Product(vec![LatentManifold::Euclidean; 2]);
        assert_eq!(patch.prior_supports(2), vec![CoordinatePriorSupport::Line; 2]);
        let coords = LatentCoordValues::from_matrix_with_manifold(
            array![[0.0_f64, 0.6, 0.8]].view(),
            sphere,
        );
        assert_eq!(
            coords.effective_prior_supports(),
            vec![CoordinatePriorSupport::Sphere { dim: 3 }]
        );
    }

    #[test]
    fn from_matrix_with_manifold_roundtrip() {
        let m = array![[1.0_f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let lc = LatentCoordValues::from_matrix_with_manifold(m.view(), LatentManifold::Euclidean);
        assert_eq!(lc.n_obs(), 3);
        assert_eq!(lc.latent_dim(), 2);
        let back = lc.as_matrix();
        assert_eq!(back, m);
    }

    #[test]
    fn row_access() {
        let m = array![[1.0_f64, 2.0], [3.0, 4.0]];
        let lc = LatentCoordValues::from_matrix_with_manifold(m.view(), LatentManifold::Euclidean);
        assert_eq!(lc.row(0), &[1.0, 2.0]);
        assert_eq!(lc.row(1), &[3.0, 4.0]);
    }

    /// `preserves_isometry_cross_block_coherence` must report exactly the
    /// charts whose Euclidean→Riemannian geometry transform is the identity on
    /// the per-row gradient / `H_tt` blocks. Keying the SAE isometry
    /// cross-block coupling decision on `is_euclidean()` instead of this
    /// predicate dropped the cross-block on the flat `Circle` chart, leaving a
    /// block-diagonal Hessian whose joint Newton step never reached KKT
    /// stationarity — the arrow-Schur proximal ridge then saturated at 1e15
    /// (issue #795, regression of #681). We pin the predicate AND its grounding
    /// invariant: on `Circle` the geometry transform really is the identity, so
    /// coherence is preserved; on `Sphere` / `Interval` it is not.
    #[test]
    fn isometry_cross_block_coherence_tracks_identity_geometry_transform() {
        assert!(LatentManifold::Euclidean.preserves_isometry_cross_block_coherence());
        assert!(
            LatentManifold::Circle {
                period: std::f64::consts::TAU
            }
            .preserves_isometry_cross_block_coherence()
        );
        assert!(!LatentManifold::Sphere { dim: 3 }.preserves_isometry_cross_block_coherence());
        assert!(
            !LatentManifold::Interval { lo: -1.0, hi: 1.0 }
                .preserves_isometry_cross_block_coherence()
        );
        // A Product is coherent iff every factor is.
        assert!(
            LatentManifold::Product(vec![
                LatentManifold::Euclidean,
                LatentManifold::Circle {
                    period: std::f64::consts::TAU
                },
            ])
            .preserves_isometry_cross_block_coherence()
        );
        assert!(
            !LatentManifold::Product(vec![
                LatentManifold::Circle {
                    period: std::f64::consts::TAU
                },
                LatentManifold::Sphere { dim: 3 },
            ])
            .preserves_isometry_cross_block_coherence()
        );

        // Grounding invariant: on the Circle chart the geometry transform that
        // `apply_sae_riemannian_geometry` applies — gradient projection and
        // the Euclidean→Riemannian Hessian conversion — is the EXACT identity,
        // so the coupled `μ AᵀA` block survives intact and the cross-block must
        // be kept.
        let circle = LatentManifold::Circle {
            period: std::f64::consts::TAU,
        };
        let t = array![0.73_f64];
        let eg = array![2.4_f64];
        let eh = array![[1.7_f64]];
        let projected_g = circle.project_gradient_to_tangent(t.view(), eg.view());
        assert_eq!(
            projected_g, eg,
            "Circle gradient projection must be identity"
        );
        let rhess = circle.riemannian_hessian_matrix(t.view(), eg.view(), eh.view());
        assert_eq!(
            rhess, eh,
            "Circle Riemannian Hessian must equal the Euclidean Hessian"
        );
    }

    /// #4077: an interval axis pinned at an active bound carries the complementary
    /// projector, exactly as a sphere's normal does. Its row and column are the unit
    /// direction, the free axis keeps its Euclidean curvature, and an endpoint whose
    /// descent stays inside the interval is not pinned.
    #[test]
    fn pinned_interval_axis_block_is_the_projector_4077() {
        let manifold = LatentManifold::Product(vec![
            LatentManifold::Interval { lo: -1.0, hi: 1.0 },
            LatentManifold::Interval { lo: -1.0, hi: 1.0 },
        ]);
        let eh = array![[2.5_f64, 0.7], [0.7, 1.9]];
        // Axis 0 sits on `hi` with `g < 0` (descent leaves); axis 1 is interior.
        let t = array![1.0_f64, 0.3];
        let eg = array![-0.8_f64, 0.4];
        assert_eq!(manifold.gradient_pinned_axes(t.view(), eg.view()), vec![0]);
        let block = manifold.riemannian_hessian_matrix(t.view(), eg.view(), eh.view());
        assert_eq!(block, array![[1.0, 0.0], [0.0, 1.9]]);
        // On `hi` with `g > 0` the descent direction points inward: nothing is pinned.
        let inward = array![0.8_f64, 0.4];
        assert!(manifold.gradient_pinned_axes(t.view(), inward.view()).is_empty());
        assert_eq!(
            manifold.riemannian_hessian_matrix(t.view(), inward.view(), eh.view()),
            eh
        );
    }

    /// #2933 F26: the ambient block of an embedded sphere factor is the tangent
    /// Hessian plus the normal projector, so its normal eigenvalue is exactly one
    /// and its log-determinant is the intrinsic tangent-chart log-determinant. A
    /// `Product(Euclidean, S²)` row checks the recursion as well.
    #[test]
    fn sphere_normal_block_is_the_projector_and_prices_log_one_2933_f26() {
        let manifold = LatentManifold::Product(vec![
            LatentManifold::Euclidean,
            LatentManifold::Sphere { dim: 3 },
        ]);
        let raw = [0.3_f64, -0.5, 0.81];
        let norm = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
        let x = raw.map(|v| v / norm);
        let t = array![0.7, x[0], x[1], x[2]];
        // `xᵀg < 0` keeps the connection term `−(xᵀg)·P` positive, so the fixture is SPD.
        let eg = array![0.4, 1.1, -0.6, -2.3];
        let root = array![
            [1.2, 0.1, -0.3, 0.2],
            [0.0, 0.9, 0.4, -0.1],
            [0.0, 0.0, 1.5, 0.3],
            [0.0, 0.0, 0.0, 0.8]
        ];
        let eh = root.t().dot(&root);
        let ambient = manifold.riemannian_hessian_matrix(t.view(), eg.view(), eh.view());

        let normal = array![0.0, x[0], x[1], x[2]];
        let image = ambient.dot(&normal);
        for a in 0..4 {
            assert!(
                (image[a] - normal[a]).abs() <= 1.0e-14,
                "the sphere normal must be an exact unit eigenvector: A n = {image:?}"
            );
        }

        // Orthonormal chart basis of the 3-D tangent space: the line axis, then
        // `u1 ∝ e_x − x_0·x` and `u2 = x × u1` on the sphere.
        let u1_raw = [1.0 - x[0] * x[0], -x[0] * x[1], -x[0] * x[2]];
        let u1_norm = u1_raw.iter().map(|v| v * v).sum::<f64>().sqrt();
        let u1 = u1_raw.map(|v| v / u1_norm);
        let u2 = [
            x[1] * u1[2] - x[2] * u1[1],
            x[2] * u1[0] - x[0] * u1[2],
            x[0] * u1[1] - x[1] * u1[0],
        ];
        let chart = Array2::from_shape_fn((4, 3), |(i, j)| match (i, j) {
            (0, 0) => 1.0,
            (0, _) | (_, 0) => 0.0,
            (_, 1) => u1[i - 1],
            _ => u2[i - 1],
        });
        let chart_hessian = chart.t().dot(&ambient).dot(&chart);
        let log_det = |m: &Array2<f64>| -> f64 {
            let (evals, _) = m.eigh(Side::Lower).expect("symmetric eigensolve");
            assert!(evals.iter().all(|&v| v > 0.0), "SPD fixture: {evals:?}");
            evals.iter().map(|v| v.ln()).sum()
        };
        let ambient_log_det = log_det(&ambient);
        let chart_log_det = log_det(&chart_hessian);
        assert!(
            (ambient_log_det - chart_log_det).abs() <= 1.0e-13,
            "ambient log|A| {ambient_log_det} must equal the tangent-chart log|H_T| \
             {chart_log_det}: the normal line prices log 1 = 0"
        );
    }

    /// Regression for #2295: a composite `Product` mixing a d=1 factor with a
    /// d=2 factor must split the flat gradient at the correct per-part offsets
    /// (each factor is projected at ITS OWN ambient width), round-trip with
    /// `offset == g.len()`, and reproduce every factor's standalone projection.
    /// The joint mixed-dimension superposition path (zoo dims=[1,1,2,2,2,2,2,1])
    /// drives exactly this split; a per-part width that ignored a factor's true
    /// dimension miscounted the offsets and tripped `assert_eq!(offset, g.len())`
    /// after the first sub-dimensional factor.
    #[test]
    fn product_gradient_projection_splits_mixed_dimensional_factors() {
        let circle = LatentManifold::Circle {
            period: std::f64::consts::TAU,
        };
        // `Sphere { dim: 2 }` is S¹ embedded in R², i.e. a genuinely 2-wide
        // ambient block whose tangent projection removes the radial component —
        // a non-trivial d=2 factor next to the flat d=1 circle.
        let sphere = LatentManifold::Sphere { dim: 2 };
        let product = LatentManifold::Product(vec![circle.clone(), sphere.clone()]);

        // Ambient width = 1 (circle) + 2 (sphere) = 3, split at offsets 0 and 1.
        assert_eq!(product.ambient_dim(3), 3);

        // Base point: the circle coordinate, then a unit 2-vector for the sphere.
        let t = array![0.5_f64, 0.6, 0.8];
        let g = array![1.3_f64, 2.0, -0.7];

        let projected = product.project_gradient_to_tangent(t.view(), g.view());
        assert_eq!(
            projected.len(),
            3,
            "composite output tiles the full ambient"
        );

        // Each factor projected standalone at its own offset/width must match the
        // composite's corresponding block.
        let circle_block = circle
            .project_gradient_to_tangent(t.slice(s![0..1]), g.slice(s![0..1]));
        let sphere_block = sphere
            .project_gradient_to_tangent(t.slice(s![1..3]), g.slice(s![1..3]));
        assert_eq!(projected[0], circle_block[0], "d=1 circle factor block");
        for a in 0..2 {
            assert_eq!(projected[1 + a], sphere_block[a], "d=2 sphere factor block");
        }

        // Non-triviality guard: the sphere block genuinely removed the radial
        // component, so this is not a vacuous identity round-trip.
        let radial = g[1] * t[1] + g[2] * t[2];
        assert!(
            radial.abs() > 1e-6,
            "fixture must exercise a non-tangent gradient on the sphere factor"
        );
        assert!(
            (sphere_block[0] - (g[1] - radial * t[1])).abs() < 1e-12
                && (sphere_block[1] - (g[2] - radial * t[2])).abs() < 1e-12,
            "sphere tangent projection must remove the radial component"
        );
    }

    /// A step on a circle wraps into `[0, 2π)`, however long it is.
    #[test]
    fn circle_manifold_update_wraps_into_canonical_interval() {
        let two_pi = std::f64::consts::TAU;
        let near_top = 6.2_f64;
        let m = array![[near_top]];
        let mut lc = LatentCoordValues::from_matrix_with_manifold(
            m.view(),
            LatentManifold::Circle { period: two_pi },
        );
        let delta = Array1::from(vec![1.5_f64]);
        lc.retract_flat_delta(delta.view());
        let updated = lc.row(0)[0];
        let expected = (near_top + 1.5).rem_euclid(two_pi);
        assert!(
            (0.0..two_pi).contains(&updated),
            "Circle retraction did not wrap into [0, 2π): got {updated}",
        );
        assert!(
            (updated - expected).abs() < 1e-12,
            "Circle retraction value mismatch: got {updated}, expected {expected}",
        );

        let large_delta = Array1::from(vec![10.0 * two_pi + 0.25_f64]);
        lc.retract_flat_delta(large_delta.view());
        let after_big = lc.row(0)[0];
        assert!(
            (0.0..two_pi).contains(&after_big),
            "Circle retraction did not wrap a large delta: got {after_big}",
        );
    }

    /// A step on a sphere keeps the unit norm.
    #[test]
    fn sphere_manifold_update_preserves_unit_norm() {
        let m = array![[1.0_f64, 0.0, 0.0]];
        let mut lc = LatentCoordValues::from_matrix_with_manifold(
            m.view(),
            LatentManifold::Sphere { dim: 3 },
        );
        let delta = Array1::from(vec![0.3_f64, 0.7, -0.2]);
        lc.retract_flat_delta(delta.view());
        let row = lc.row(0);
        let norm_sq: f64 = row.iter().map(|x| x * x).sum();
        assert!(
            (norm_sq.sqrt() - 1.0).abs() < 1e-12,
            "Sphere retraction did not preserve unit norm: ||t|| = {}",
            norm_sq.sqrt(),
        );

        let big_delta = Array1::from(vec![50.0_f64, -25.0, 13.0]);
        lc.retract_flat_delta(big_delta.view());
        let row2 = lc.row(0);
        let norm_sq2: f64 = row2.iter().map(|x| x * x).sum();
        assert!(
            (norm_sq2.sqrt() - 1.0).abs() < 1e-12,
            "Sphere retraction failed to renormalize after large delta: ||t|| = {}",
            norm_sq2.sqrt(),
        );
    }
}
