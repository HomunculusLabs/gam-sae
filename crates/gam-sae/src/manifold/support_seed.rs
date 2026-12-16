//! Direct support-sparse cold starts for hard-TopK SAE fits.
//!
//! The dense seed's `K×N×D` PCA tensor and `N×K` routing matrix are not valid
//! representations when only `s = top_k` atoms exist in each row's local
//! problem. This module consumes the typed front-door admission, routes the rows by
//! a sparse dictionary fit ([`crate::dictionary`]) and constructs
//! [`SaeAssignmentState`] directly with heterogeneous, unpadded coordinate blocks.

use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
use crate::dictionary::{DictionaryConfig, EMPTY};
use crate::front_door::{SaeFitAdmission, SaeFitLane};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ata, fast_atb};
use gam_linalg::utils::splitmix64_hash;
use gam_terms::latent::LatentManifold;
use ndarray::{Array1, Array2, Array3, ArrayView2, Axis, s};
use rayon::prelude::*;
use std::f64::consts::TAU;

use super::{
    SaeAtomBasisKind, SaeManifoldAtom, SaeReferenceRoughness, sae_atom_basis_kind_from_str,
    sae_build_atom_plans, sae_build_padded_basis_stacks, sae_pick_duchon_center_indices,
};

pub struct SaeSupportSeedRequest<'a> {
    pub target: ArrayView2<'a, f64>,
    pub atom_basis: &'a [String],
    pub atom_dim: &'a [usize],
    pub support_k: usize,
    pub random_state: u64,
    /// The exact public-front-door decision. Consuming it here prevents a seed
    /// builder from silently re-deciding or discarding the admitted lane.
    pub admission: SaeFitAdmission,
}

pub struct SaeSupportSeedReport {
    pub assignment: SaeAssignmentState,
    pub atom_kinds: Vec<SaeAtomBasisKind>,
    pub effective_atom_dim: Vec<usize>,
    /// Original requested atom index for each retained, occupied atom. Atoms
    /// with zero support mass are structurally dead and never enter the fit.
    pub retained_atom_indices: Vec<usize>,
}

pub struct SaeSupportTermSeedRequest {
    pub assignment: SaeAssignmentState,
    pub atom_basis: Vec<String>,
    /// Public dimensions (periodic entries are harmonic resolution, matching
    /// the dense planner); the assignment carries effective chart dimensions.
    pub atom_dim: Vec<usize>,
    pub output_dim: usize,
    pub random_state: u64,
}

pub struct SaeSupportTermSeedReport {
    pub term: super::SaeSupportSparseTerm,
    pub atom_plans: Vec<super::SaeAtomBuildPlan>,
}

/// Chart-sample count the atom planner is seeded with: the flat-basis kinds
/// size their basis from the seed's span so they need a spread of samples;
/// analytic kinds derive their basis from the geometry alone.
fn planner_design_rows(kind: &SaeAtomBasisKind) -> usize {
    if matches!(
        kind,
        SaeAtomBasisKind::Linear
            | SaeAtomBasisKind::EuclideanPatch
            | SaeAtomBasisKind::Poincare
    ) {
        32
    } else {
        1
    }
}

fn effective_atom(
    public_dim: usize,
    kind: &SaeAtomBasisKind,
    atom: usize,
) -> Result<(usize, SaeAssignmentAtomSpec), String> {
    if public_dim == 0 {
        return Err(format!(
            "build_sae_support_seed: atom_dim[{atom}] must be positive"
        ));
    }
    let latent_dim = match kind {
        // Public periodic dimension is harmonic resolution; its chart is 1-D.
        SaeAtomBasisKind::Periodic => 1,
        // `S²` and its antipodal quotient are 2-dimensional but carry THREE
        // coordinates: they admit no global 2-D chart, so the ambient unit
        // vector is the only pole-free parameterisation. The public dimension
        // stays 2 (it names the manifold's intrinsic dimension, which is what a
        // caller means by `atom_dim`) while the live chart is 3-wide -- the same
        // public-vs-effective split `Periodic` already uses in the arm above.
        SaeAtomBasisKind::Sphere | SaeAtomBasisKind::ProjectivePlane => {
            if public_dim != 2 {
                return Err(format!(
                    "build_sae_support_seed: atom {atom} basis requires atom_dim == 2; got {public_dim}"
                ));
            }
            3
        }
        SaeAtomBasisKind::Torus
        | SaeAtomBasisKind::KleinBottle
        | SaeAtomBasisKind::Mobius => {
            if public_dim != 2 {
                return Err(format!(
                    "build_sae_support_seed: atom {atom} basis requires atom_dim == 2; got {public_dim}"
                ));
            }
            2
        }
        // No penalty reaches the constant and linear rows of its decoder, so its coordinate can
        // shrink for ever while they grow: the fit stays, the prior falls, and no state is a
        // minimum.
        SaeAtomBasisKind::Duchon => {
            return Err(format!(
                "build_sae_support_seed: atom {atom}: a Duchon atom has no scale of its own; use \
                 'euclidean'"
            ));
        }
        SaeAtomBasisKind::Cylinder | SaeAtomBasisKind::FiniteSet => {
            return Err(format!(
                "build_sae_support_seed: atom {atom} uses a discovery-only basis that cannot seed a continuous TopK chart"
            ));
        }
        SaeAtomBasisKind::Precomputed(label) => {
            return Err(format!(
                "build_sae_support_seed: atom {atom} basis {label:?} has no analytic sparse-seed chart"
            ));
        }
        _ => public_dim,
    };
    Ok((
        latent_dim,
        SaeAssignmentAtomSpec {
            latent_dim,
            manifold: kind.latent_manifold(latent_dim),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        },
    ))
}

/// Scalable `"auto"` policy for the overcomplete support lane. At K > P the
/// per-atom fit-entry evidence race (#2238) is statistically vacuous — a
/// hard-TopK dictionary sees ~N·s/K rows per atom — so `"auto"` seeds a
/// UNIFORM, cyclic-bias-free topology portfolio (linear / euclidean curve /
/// periodic, round-robin by atom index) and lets the support competition, the
/// LAML-selected final-function seminorm, and the coordinate ARD prior
/// adjudicate which kinds survive where. Deterministic and target-free, so
/// admission and seeding resolve identically.
pub fn resolve_support_auto_atoms(atom_basis: &mut [String]) {
    for (atom, basis) in atom_basis.iter_mut().enumerate() {
        if basis == "auto" {
            *basis = match atom % 3 {
                0 => "linear",
                1 => "euclidean",
                _ => "periodic",
            }
            .to_string();
        }
    }
}

fn resolve_support_atoms(
    atom_basis: &[String],
    atom_dim: &[usize],
) -> Result<
    (
        Vec<SaeAtomBasisKind>,
        Vec<usize>,
        Vec<SaeAssignmentAtomSpec>,
    ),
    String,
> {
    if atom_basis.len() != atom_dim.len() {
        return Err(format!(
            "support-sparse atom metadata lengths differ: basis={}, dims={}",
            atom_basis.len(),
            atom_dim.len()
        ));
    }
    let mut atom_kinds = Vec::with_capacity(atom_basis.len());
    let mut effective_atom_dim = Vec::with_capacity(atom_basis.len());
    let mut atom_specs = Vec::with_capacity(atom_basis.len());
    for atom in 0..atom_basis.len() {
        let kind = sae_atom_basis_kind_from_str(&atom_basis[atom])
            .map_err(|error| format!("support-sparse atom {atom}: {error}"))?;
        let (latent_dim, spec) = effective_atom(atom_dim[atom], &kind, atom)?;
        atom_kinds.push(kind);
        effective_atom_dim.push(latent_dim);
        atom_specs.push(spec);
    }
    Ok((atom_kinds, effective_atom_dim, atom_specs))
}

/// Resolve public atom dimensions to the actual heterogeneous chart widths
/// charged by support-sparse admission. In particular, a periodic atom's
/// public dimension selects harmonic resolution while its live chart is 1-D.
pub fn sae_support_effective_atom_dims(
    atom_basis: &[String],
    atom_dim: &[usize],
) -> Result<Vec<usize>, String> {
    resolve_support_atoms(atom_basis, atom_dim).map(|(_, dimensions, _)| dimensions)
}

/// The minimum-norm solution of `gram · x = rhs` over the modes of `gram` above its rounding.
fn solve_resolved(gram: &Array2<f64>, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
    let (values, vectors) = gram
        .eigh(Side::Lower)
        .map_err(|error| format!("support seed eigensystem: {error}"))?;
    let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(*value));
    let floor = largest * f64::EPSILON * gram.nrows() as f64;
    let mut modes = vectors.t().dot(rhs);
    for (mut mode, &value) in modes.rows_mut().into_iter().zip(&values) {
        let inverse = if value > floor { value.recip() } else { 0.0 };
        mode.mapv_inplace(|entry| entry * inverse);
    }
    Ok(vectors.dot(&modes))
}

/// The columns of an atom's embedded coordinates: cosine and sine of a periodic axis, the
/// coordinate itself of any other.
fn embedded_width(spec: &SaeAssignmentAtomSpec) -> usize {
    let periods = spec.manifold.axis_periods();
    (0..spec.latent_dim)
        .map(|axis| 1 + usize::from(periods.get(axis).copied().flatten().is_some()))
        .sum()
}

/// The parts of centred rows along their `most` strongest principal axes, each scaled to unit
/// variance.
fn whiten(own: &Array2<f64>, most: usize) -> Result<Array2<f64>, String> {
    let (n, p) = own.dim();
    let wide = p > n;
    let gram = if wide { own.dot(&own.t()) } else { fast_ata(own) };
    let (values, vectors) = gram
        .eigh(Side::Lower)
        .map_err(|error| format!("support seed axes: {error}"))?;
    let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(*value));
    let floor = largest * f64::EPSILON * (n + p) as f64;
    let mut parts = Vec::new();
    for index in (0..values.len()).rev().take(most) {
        let (value, axis) = (values[index], vectors.column(index));
        if value > floor {
            parts.push(if wide {
                &axis * (n as f64).sqrt()
            } else {
                own.dot(&axis) * (n as f64 / value).sqrt()
            });
        }
    }
    if parts.is_empty() {
        return Ok(own.clone());
    }
    let views = parts.iter().map(|part| part.view()).collect::<Vec<_>>();
    ndarray::stack(Axis(1), &views).map_err(|error| format!("support seed axes: {error}"))
}

/// `width` columns of codes for each guess at where one of the closed shapes lies that whitened
/// rows share.
///
/// The points of a circle or an ellipsoid have a quadratic function in common. So the quadratic
/// functions of a row that vary least are sums of those of the shapes that all rows share, and
/// each shape spans eigenvectors of such a sum. The first `functions` of them are read. There
/// must be fewer quadratic functions than rows, or some are constant by chance.
fn closed_starts(
    white: &Array2<f64>,
    width: usize,
    functions: usize,
) -> Result<Vec<Array2<f64>>, String> {
    let eigen = |matrix: &Array2<f64>| {
        matrix
            .eigh(Side::Lower)
            .map_err(|error| format!("support seed shapes: {error}"))
    };
    let (n, mut axes) = white.dim();
    while axes * (axes + 1) / 2 >= n {
        axes -= 1;
    }
    let pairs = (0..axes)
        .flat_map(|a| (a..axes).map(move |b| (a, b)))
        .collect::<Vec<_>>();
    let weight = |(a, b): (usize, usize)| if a == b { 1.0 } else { 2.0_f64.sqrt() };
    let mut products = Array2::<f64>::zeros((n, pairs.len()));
    for (mut column, &(a, b)) in products.columns_mut().into_iter().zip(&pairs) {
        column.assign(&(&white.column(a) * &white.column(b) * weight((a, b))));
        let mean = column.sum() / n as f64;
        column -= mean;
    }
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let (_, vectors) = eigen(&fast_ata(&products))?;
    let mut starts = Vec::new();
    for vector in vectors.columns().into_iter().take(functions) {
        let mut function = Array2::<f64>::zeros((axes, axes));
        for (&(a, b), &value) in pairs.iter().zip(vector) {
            function[[a, b]] = value / weight((a, b));
            function[[b, a]] = function[[a, b]];
        }
        let (values, directions) = eigen(&function)?;
        let codes = white.slice(s![.., ..axes]).dot(&directions)
            * &values.mapv(|value| value.abs().sqrt());
        for from_top in [true, false] {
            starts.push(Array2::from_shape_fn((n, width), |(row, column)| {
                let place = column % axes;
                codes[[row, if from_top { axes - 1 - place } else { place }]]
            }));
        }
    }
    Ok(starts)
}

/// One atom's start coordinates on the rows that selected it, one row each, taken on what the
/// atoms before it leave of those rows; what this atom explains is then removed from them.
///
/// From a set of codes, one row each, it alternates between the least-squares linear image of the
/// embedded coordinates ([`embedded_width`]) and the coordinates the rows' codes in that image
/// give, while the image explains more.
///
/// Where shapes share all their rows, the directions that vary most mix them: two elongated
/// circles vary most along the long axis of each. So a closed shape is looked for in whitened
/// rows. There every direction counts the same, and coordinates explain most when they are those
/// of one shape. Besides `codes` it is started from [`closed_starts`], and the best end counts.
fn start_coordinates(
    residual: &mut Array2<f64>,
    rows: &[usize],
    codes: ArrayView2<'_, f64>,
    kind: &SaeAtomBasisKind,
    spec: &SaeAssignmentAtomSpec,
    support_k: usize,
) -> Result<Array2<f64>, String> {
    if rows.is_empty() {
        return Ok(Array2::zeros((0, spec.latent_dim)));
    }
    let axis_periods = spec.manifold.axis_periods();
    let periods = (0..spec.latent_dim)
        .map(|axis| axis_periods.get(axis).copied().flatten())
        .collect::<Vec<_>>();
    let width = embedded_width(spec);
    let sphere = matches!(spec.manifold, LatentManifold::Sphere { .. });
    let read = |codes: &Array2<f64>| {
        let mut coords = Array2::<f64>::zeros((rows.len(), spec.latent_dim));
        let mut column = 0;
        for (axis, period) in periods.iter().enumerate() {
            let code = codes.column(column);
            let start = if let Some(period) = period {
                let sine = codes.column(column + 1);
                column += 2;
                Array1::from_shape_fn(rows.len(), |row| {
                    (sine[row].atan2(code[row]) / TAU).rem_euclid(1.0) * period
                })
            } else {
                column += 1;
                let rms = (code.dot(&code) / rows.len() as f64).sqrt();
                // The length of a sphere's point is set below, from all axes together.
                let along = if rms > 0.0 && !sphere { &code / rms } else { code.to_owned() };
                if matches!(kind, SaeAtomBasisKind::Mobius) {
                    along.mapv(f64::tanh)
                } else {
                    along
                }
            };
            coords.column_mut(axis).assign(&start);
        }
        // A start must lie on its manifold, and only the manifold can express a constraint
        // that couples axes, such as a sphere coordinate's unit norm.
        for mut point in coords.rows_mut() {
            let projected = spec.manifold.project_point(point.view());
            point.assign(&projected);
        }
        coords
    };
    let embed = |coords: &Array2<f64>| {
        let mut embedded = Array2::<f64>::zeros((rows.len(), width));
        let mut column = 0;
        for (axis, period) in periods.iter().enumerate() {
            let values = coords.column(axis);
            if let Some(period) = period {
                let angle = values.mapv(|value| TAU * value / period);
                embedded.column_mut(column).assign(&angle.mapv(f64::cos));
                embedded.column_mut(column + 1).assign(&angle.mapv(f64::sin));
                column += 2;
            } else {
                embedded.column_mut(column).assign(&values);
                column += 1;
            }
        }
        embedded
    };
    let mut own = residual.select(Axis(0), rows);
    let mean = own.sum_axis(Axis(0)) / rows.len() as f64;
    own -= &mean;
    // The codes along their principal axes, strongest first; an atom that needs more columns
    // than the block had starts from the same ones again.
    let (_, axes) = codes
        .t()
        .dot(&codes)
        .eigh(Side::Lower)
        .map_err(|error| format!("support seed codes: {error}"))?;
    let along = codes.dot(&axes);
    let mut starts = vec![Array2::from_shape_fn((rows.len(), width), |(row, column)| {
        along[[row, along.ncols() - 1 - column % along.ncols()]]
    })];
    let circles = periods.iter().flatten().count();
    let closed = circles > 0 || sphere;
    let seen = if closed {
        let white = whiten(&own, support_k * width)?;
        starts.extend(closed_starts(&white, width, support_k * circles.max(1))?);
        white
    } else {
        own.clone()
    };
    let image_of = |coords: &Array2<f64>, seen: &Array2<f64>| -> Result<_, String> {
        let mut embedded = embed(coords);
        let center = embedded.sum_axis(Axis(0)) / rows.len() as f64;
        embedded -= &center;
        let cross = fast_atb(&embedded, seen);
        let image = solve_resolved(&fast_ata(&embedded), &cross)?;
        let explained = (&image * &cross).sum();
        Ok((embedded, center, image, explained))
    };
    let mut best = None::<(f64, Array2<f64>)>;
    for start in starts {
        let mut coords = read(&start);
        let mut reached = 0.0_f64;
        loop {
            let (_, center, image, explained) = image_of(&coords, &seen)?;
            if !explained.is_finite() {
                break;
            }
            if best.as_ref().is_none_or(|(most, _)| explained > *most) {
                best = Some((explained, coords));
            }
            if explained <= reached * (1.0 + f64::EPSILON.sqrt()) {
                break;
            }
            reached = explained;
            let codes = solve_resolved(&image.dot(&image.t()), &image.dot(&seen.t()))?;
            coords = read(&(&codes.t() + &center));
        }
    }
    let (_, coords) = best.ok_or("support seed: no start is finite")?;
    let (embedded, _, image, _) = image_of(&coords, &own)?;
    let fitted = embedded.dot(&image);
    for (index, &row) in rows.iter().enumerate() {
        let mut left = residual.row_mut(row);
        left -= &mean;
        left -= &fitted.row(index);
    }
    Ok(coords)
}

/// Which atoms each row starts with, and its codes on them.
struct Routes {
    /// `N × support_k`, distinct in each row.
    support: Array2<u32>,
    /// `N × (support_k · block_size)`.
    values: Array2<f64>,
    block_size: usize,
}

/// Start each atom from one block of a sparse dictionary of subspaces, wide enough for the
/// atoms' embedded coordinates: a curved atom lies in the span of its linear image, and the
/// dictionary fit finds which rows share one. The rows are scaled to unit variance, so the
/// units of the target do not change what it finds.
///
/// A row that fewer atoms explain exactly takes the least used ones for the rest.
fn route(
    request: &SaeSupportSeedRequest<'_>,
    atom_specs: &[SaeAssignmentAtomSpec],
) -> Result<Routes, String> {
    let (n_obs, output_dim) = request.target.dim();
    let k_atoms = atom_specs.len();
    let mean = request.target.sum_axis(Axis(0)) / n_obs as f64;
    let centred = &request.target - &mean;
    let energy = centred.iter().map(|value| value * value).sum::<f64>();
    let scale = (energy / centred.len() as f64).sqrt();
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!(
            "build_sae_support_seed: the target must be finite and vary between rows; its \
             standard deviation is {scale}"
        ));
    }
    let rows = centred.mapv(|value| (value / scale) as f32);
    let blocks = k_atoms.min(n_obs);
    let widest = atom_specs.iter().map(embedded_width).max().unwrap_or(1);
    let block_size = widest.min(output_dim).min(n_obs / blocks);
    let fit = crate::dictionary::fit(
        &rows.view(),
        &DictionaryConfig {
            seed: request.random_state,
            ..DictionaryConfig::new(blocks, block_size, request.support_k.min(blocks))
        },
    )?;
    let mut uses = vec![0usize; k_atoms];
    for &block in fit.codes.support.iter().filter(|&&block| block != EMPTY) {
        uses[block as usize] += 1;
    }
    let mut support = Array2::from_elem((n_obs, request.support_k), EMPTY);
    let mut values = Array2::zeros((n_obs, request.support_k * block_size));
    support.slice_mut(s![.., ..fit.codes.support.ncols()]).assign(&fit.codes.support);
    values
        .slice_mut(s![.., ..fit.codes.values.ncols()])
        .assign(&fit.codes.values.mapv(f64::from));
    for mut support in support.outer_iter_mut() {
        for slot in 0..support.len() {
            if support[slot] == EMPTY {
                let atom = (0..k_atoms)
                    .filter(|&atom| !support.iter().any(|&taken| taken == atom as u32))
                    .min_by_key(|&atom| uses[atom])
                    .ok_or("build_sae_support_seed: support_k exceeds the number of atoms")?;
                support[slot] = atom as u32;
                uses[atom] += 1;
            }
        }
    }
    Ok(Routes {
        support,
        values,
        block_size,
    })
}

/// Construct the canonical TopK cold start without allocating a
/// `K×N`, `N×K`, or padded `K×N×D` array.
pub fn build_sae_support_seed(
    request: SaeSupportSeedRequest<'_>,
) -> Result<SaeSupportSeedReport, String> {
    let (n_obs, output_dim) = request.target.dim();
    let k_atoms = request.atom_basis.len();
    if n_obs == 0 || output_dim == 0 || k_atoms == 0 {
        return Err(format!(
            "build_sae_support_seed requires positive N, P, and K; got N={n_obs}, P={output_dim}, K={k_atoms}"
        ));
    }
    if request.atom_dim.len() != k_atoms {
        return Err(format!(
            "build_sae_support_seed: atom_dim length {} must equal K={k_atoms}",
            request.atom_dim.len()
        ));
    }
    if k_atoms > u32::MAX as usize {
        return Err(format!(
            "build_sae_support_seed: K={k_atoms} exceeds the canonical u32 support-index range"
        ));
    }
    let admission = request.admission;
    if admission.lane != SaeFitLane::CurvedStreaming
        || admission.n_obs != n_obs
        || admission.output_dim != output_dim
        || admission.n_atoms != k_atoms
    {
        return Err(format!(
            "build_sae_support_seed: admission does not describe this overcomplete curved shape (lane={:?}, admitted N/P/K={}/{}/{}, requested N/P/K={n_obs}/{output_dim}/{k_atoms})",
            admission.lane, admission.n_obs, admission.output_dim, admission.n_atoms
        ));
    }
    let budget = admission.topk_budget.ok_or_else(|| {
        "build_sae_support_seed: curved admission is missing its TopK memory ledger".to_string()
    })?;
    if budget.support_k != request.support_k || !budget.streaming_admitted {
        return Err(format!(
            "build_sae_support_seed: admission ledger mismatch (ledger s={}, requested s={}, streaming_admitted={})",
            budget.support_k, request.support_k, budget.streaming_admitted
        ));
    }

    let (atom_kinds, effective_atom_dim, atom_specs) =
        resolve_support_atoms(request.atom_basis, request.atom_dim)?;
    let d_max = effective_atom_dim.iter().copied().max().unwrap_or(1);
    if d_max != budget.d_max {
        return Err(format!(
            "build_sae_support_seed: admission ledger d_max={} != effective chart d_max={d_max}",
            budget.d_max
        ));
    }

    let supports = route(&request, &atom_specs)?;
    let mut atom_rows = vec![Vec::<usize>::new(); k_atoms];
    let mut atom_codes = vec![Vec::<f64>::new(); k_atoms];
    for (row, support) in supports.support.outer_iter().enumerate() {
        let codes = supports.values.row(row);
        for (&atom, codes) in support.iter().zip(codes.exact_chunks(supports.block_size)) {
            atom_rows[atom as usize].push(row);
            atom_codes[atom as usize].extend(codes);
        }
    }
    let mut indices = supports
        .support
        .outer_iter()
        .map(|support| support.to_vec())
        .collect::<Vec<_>>();
    let mut residual = request.target.to_owned();
    let starts = (0..k_atoms)
        .map(|atom| {
            let shape = (atom_rows[atom].len(), supports.block_size);
            start_coordinates(
                &mut residual,
                &atom_rows[atom],
                ArrayView2::from_shape(shape, &atom_codes[atom])
                    .map_err(|error| error.to_string())?,
                &atom_kinds[atom],
                &atom_specs[atom],
                request.support_k,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    drop(residual);
    let mut placed = vec![0usize; k_atoms];
    let coords = indices
        .iter()
        .map(|support| {
            let mut block = Vec::new();
            for &atom in support {
                let atom = atom as usize;
                block.extend(starts[atom].row(placed[atom]));
                placed[atom] += 1;
            }
            block
        })
        .collect::<Vec<Vec<f64>>>();
    // A hard-support dictionary has no likelihood term for an atom that occurs
    // in zero rows. Keeping such an atom would add an unidentifiable decoder
    // block and a singular evidence direction. Remove it at the seed boundary
    // and remap supports once, in ascending original-atom order.
    let retained_atom_indices = (0..k_atoms)
        .filter(|&atom| !atom_rows[atom].is_empty())
        .collect::<Vec<_>>();
    let mut remap = vec![usize::MAX; k_atoms];
    for (new, &old) in retained_atom_indices.iter().enumerate() {
        remap[old] = new;
    }
    for row in &mut indices {
        for atom in row {
            *atom = remap[*atom as usize] as u32;
        }
    }
    let atom_specs = retained_atom_indices
        .iter()
        .map(|&atom| atom_specs[atom].clone())
        .collect::<Vec<_>>();
    let atom_kinds = retained_atom_indices
        .iter()
        .map(|&atom| atom_kinds[atom].clone())
        .collect::<Vec<_>>();
    let effective_atom_dim = retained_atom_indices
        .iter()
        .map(|&atom| effective_atom_dim[atom])
        .collect::<Vec<_>>();
    let assignment = SaeAssignmentState::from_topk_support_heterogeneous(
        n_obs,
        retained_atom_indices.len(),
        request.support_k,
        atom_specs,
        indices,
        coords,
    )?;
    Ok(SaeSupportSeedReport {
        assignment,
        atom_kinds,
        effective_atom_dim,
        retained_atom_indices,
    })
}

fn bounded_atom_chart_samples(
    assignment: &SaeAssignmentState,
    atom: usize,
    seed_width: usize,
    wanted: usize,
    random_state: u64,
) -> Array2<f64> {
    let effective_dim = assignment.atom_coord_dim(atom);
    let mut observed = Vec::<Vec<f64>>::new();
    for row in 0..assignment.n_obs() {
        if let Ok(slot) = assignment
            .support_indices(row)
            .binary_search(&(atom as u32))
        {
            observed.push(assignment.coords_for_slot(row, slot).to_vec());
        }
    }
    let mut means = vec![0.0; effective_dim];
    for sample in &observed {
        for axis in 0..effective_dim {
            means[axis] += sample[axis];
        }
    }
    if !observed.is_empty() {
        for mean in &mut means {
            *mean /= observed.len() as f64;
        }
    }
    let mut scales = vec![1.0; effective_dim];
    if observed.len() > 1 {
        for axis in 0..effective_dim {
            let variance = observed
                .iter()
                .map(|sample| (sample[axis] - means[axis]).powi(2))
                .sum::<f64>()
                / observed.len() as f64;
            if variance.is_finite() && variance > f64::EPSILON {
                scales[axis] = variance.sqrt();
            }
        }
    }
    let rows = wanted.max(1);
    let mut out = Array2::<f64>::zeros((rows, seed_width));
    let retained = observed.len().min(rows);
    let retained_indices = sae_pick_duchon_center_indices(
        observed.len(),
        retained,
        random_state.wrapping_add(atom as u64),
    );
    for (row, source) in retained_indices.into_iter().enumerate() {
        for axis in 0..effective_dim {
            out[[row, axis]] = observed[source][axis];
        }
    }
    for row in retained..rows {
        for axis in 0..seed_width {
            let hash = splitmix64_hash(
                random_state
                    ^ (atom as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
                    ^ (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    ^ (axis as u64).wrapping_mul(0xa5a3_564e_27f8_864d),
            );
            let unit = ((hash >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
            if axis < effective_dim {
                out[[row, axis]] = means[axis] + scales[axis] * (2.0 * unit - 1.0);
            } else {
                out[[row, axis]] = 2.0 * unit - 1.0;
            }
        }
    }
    out
}

/// Build analytic atom templates from a support seed one atom at a time. The
/// largest observation-indexed allocation is one `(1, M_k, d_k)` basis jet;
/// no K-wide observation tensor is constructed.
pub fn build_sae_support_term_seed(
    request: SaeSupportTermSeedRequest,
) -> Result<SaeSupportTermSeedReport, String> {
    let k_atoms = request.assignment.k_atoms();
    if request.atom_basis.len() != k_atoms || request.atom_dim.len() != k_atoms {
        return Err(format!(
            "build_sae_support_term_seed: metadata lengths basis={}, dims={} must equal K={k_atoms}",
            request.atom_basis.len(),
            request.atom_dim.len()
        ));
    }
    if request.output_dim == 0 {
        return Err("build_sae_support_term_seed: output_dim must be positive".into());
    }
    // Each atom's seed depends only on its own index: the planner is handed
    // `random_state.wrapping_add(atom)`, every input is read through a shared
    // reference, and nothing here observes an earlier iteration. So this is
    // order-independent and parallelises BIT-IDENTICALLY -- `into_par_iter`
    // over a range collects in index order, and the per-atom seed makes the
    // draw independent of which worker ran it.
    //
    // It was worth doing because the phase is not small: seeding K=12148 took
    // 725 s of wall clock (59.7 ms/atom) before the first fixed-point cycle,
    // with no output at all while it ran.
    let seeded = (0..k_atoms)
        .into_par_iter()
        .map(|atom| -> Result<(SaeManifoldAtom, super::SaeAtomBuildPlan), String> {
        let effective_dim = request.assignment.atom_coord_dim(atom);
        let public_dim = request.atom_dim[atom];
        let kind = sae_atom_basis_kind_from_str(&request.atom_basis[atom])
            .map_err(|error| format!("build_sae_support_seed: atom {atom}: {error}"))?;
        let design_rows = planner_design_rows(&kind);
        // `sae_build_atom_plans` interprets periodic public_dim as harmonic
        // order before reducing to a 1-D chart, so its temporary seed width
        // must cover both the public and effective dimensions.
        let seed_width = public_dim.max(effective_dim);
        let chart_samples = bounded_atom_chart_samples(
            &request.assignment,
            atom,
            seed_width,
            design_rows,
            request.random_state,
        );
        let mut plan_seed = Array3::<f64>::zeros((1, design_rows, seed_width));
        plan_seed.slice_mut(s![0, .., ..]).assign(&chart_samples);
        let dummy_target = Array2::<f64>::zeros((design_rows, 1));
        let mut plans = sae_build_atom_plans(
            dummy_target.view(),
            std::slice::from_ref(&request.atom_basis[atom]),
            std::slice::from_ref(&public_dim),
            plan_seed.view(),
            request.random_state.wrapping_add(atom as u64),
            &[None],
        )?;
        let plan = plans.pop().ok_or_else(|| {
            "build_sae_support_term_seed: atom planner returned no plan".to_string()
        })?;
        if plan.latent_dim() != effective_dim {
            return Err(format!(
                "build_sae_support_term_seed: atom {atom} plan latent dim {} != sparse state dim {effective_dim}",
                plan.latent_dim()
            ));
        }
        let mut probe_seed = Array3::<f64>::zeros((1, 1, effective_dim));
        for axis in 0..effective_dim {
            probe_seed[[0, 0, axis]] = chart_samples[[0, axis]];
        }
        let (phi_stack, jet_stack, penalty_stack, basis_sizes, _) =
            sae_build_padded_basis_stacks(std::slice::from_ref(&plan), probe_seed.view(), 1)?;
        let evaluator = plan.geometry.build_evaluator()?;
        let m = basis_sizes[0];
        let phi = phi_stack.slice(s![0, 0..1, 0..m]).to_owned();
        let jet = jet_stack
            .slice(s![0, 0..1, 0..m, 0..effective_dim])
            .to_owned();
        let reference = SaeReferenceRoughness::ProvidedFunctionGram(
            penalty_stack.slice(s![0, 0..m, 0..m]).to_owned(),
        );
        let atom_template = SaeManifoldAtom::new(
            format!("atom_{atom}"),
            kind,
            effective_dim,
            phi,
            jet,
            Array2::<f64>::zeros((m, request.output_dim)),
            reference,
        )?
        .with_basis_second_jet(evaluator)
        .with_geometry_plan(plan.geometry.clone())?;
            Ok((atom_template, plan))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let (atoms, atom_plans): (Vec<_>, Vec<_>) = seeded.into_iter().unzip();
    let term = super::SaeSupportSparseTerm::new(atoms, request.assignment)?;
    Ok(SaeSupportTermSeedReport { term, atom_plans })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::front_door::admit_topk_manifold_with_budget;
    use ndarray::array;

    fn admitted(n: usize, p: usize, k: usize, d: usize, s: usize) -> SaeFitAdmission {
        admit_topk_manifold_with_budget(n, p, k, d, s, usize::MAX).expect("admitted")
    }

    /// Two circles of independent phase in every row, drawn out in eight columns to half axes of
    /// 1.9 by 0.4 and 1.7 by 0.2. The plane of the two long axes varies more than either circle's
    /// own, and one angle explains more of it than of a circle. Each atom must still start on one
    /// circle, whatever codes it is given.
    #[test]
    fn elongated_circles_that_share_all_rows_start_apart() {
        let (n, half_axes) = (240usize, [[1.9, 0.4], [1.7, 0.2]]);
        let turns = [0.618_033_988_749_895, 0.754_877_666_246_693]
            .map(|ratio| Array1::from_shape_fn(n, |row| TAU * (row as f64 * ratio).fract()));
        // Orthogonal directions of eight columns.
        let direction = |index: usize, column: usize| {
            0.5 * (TAU * (column as f64 + 0.5) * (index + 1) as f64 / 16.0).cos()
        };
        let mut left = Array2::from_shape_fn((n, 8), |(row, column)| {
            let noise = splitmix64_hash((8 * row + column) as u64) as f64 / u64::MAX as f64;
            let signal = (0..2)
                .map(|circle| {
                    let (sine, cosine) = turns[circle][row].sin_cos();
                    half_axes[circle][0] * cosine * direction(circle, column)
                        + half_axes[circle][1] * sine * direction(circle + 2, column)
                })
                .sum::<f64>();
            signal + 0.05 * (noise - 0.5)
        });
        let kind = SaeAtomBasisKind::Periodic;
        let (_, spec) = effective_atom(1, &kind, 0).expect("circle");
        let rows = (0..n).collect::<Vec<_>>();
        let mut taken = Vec::new();
        for atom in 0..2 {
            let codes = Array2::from_shape_fn((n, 2), |(row, column)| left[[row, column]]);
            let coords = start_coordinates(&mut left, &rows, codes.view(), &kind, &spec, 2)
                .expect("start");
            let agreement = turns.each_ref().map(|turns| {
                [1.0, -1.0]
                    .map(|sign| {
                        let (mut along, mut across) = (0.0_f64, 0.0_f64);
                        for (turn, coordinate) in turns.iter().zip(coords.column(0)) {
                            let (sine, cosine) = (turn - sign * TAU * coordinate).sin_cos();
                            along += cosine;
                            across += sine;
                        }
                        along.hypot(across) / n as f64
                    })
                    .into_iter()
                    .fold(0.0_f64, f64::max)
            });
            let circle = usize::from(agreement[1] > agreement[0]);
            assert!(agreement[circle] > 0.98, "atom {atom}: {agreement:?}");
            taken.push(circle);
        }
        assert_ne!(taken[0], taken[1]);
        let rest = left.iter().map(|value| value * value).sum::<f64>() / left.len() as f64;
        assert!(rest < 0.01, "{rest:.3e} of the rows' variance is left");
    }

    /// The #2502 mixed portfolio, end to end through BOTH seed stages, in
    /// milliseconds. This is the micro-repro for the #2602 sphere seam: the
    /// sparse seed builds a 3-wide ambient state for a public-dim-2 sphere,
    /// and the term-seed planner must ask for the geometry by that width --
    /// requesting the public width selected the chart form and refused its
    /// own seed. A 250k-row fit was the only thing that exercised this path.
    #[test]
    fn mixed_portfolio_with_spheres_seeds_end_to_end() {
        let n = 24usize;
        let p = 6usize;
        let target = Array2::from_shape_fn((n, p), |(row, col)| {
            ((row * 7 + col * 3) as f64 * 0.37).sin()
        });
        let k = 10usize;
        let basis: Vec<String> = (0..k)
            .map(|atom| {
                match atom % 6 {
                    0 => "linear",
                    1 => "euclidean",
                    2 => "periodic",
                    3 => "torus",
                    _ => "sphere",
                }
                .to_string()
            })
            .collect();
        let dims: Vec<usize> = basis
            .iter()
            .map(|b| if b == "sphere" || b == "torus" { 2 } else { 1 })
            .collect();
        let seed = build_sae_support_seed(SaeSupportSeedRequest {
            target: target.view(),
            atom_basis: &basis,
            atom_dim: &dims,
            support_k: 3,
            random_state: 11,
            // admission is charged at the EFFECTIVE chart width (the ambient
            // sphere is 3-wide), exactly as the front door computes it via
            // sae_support_effective_atom_dims.
            admission: admitted(n, p, k, 3, 3),
        })
        .expect("sparse seed accepts the mixed portfolio");
        // Retention drops unrouted atoms; the term seed takes the RETAINED
        // metadata, exactly as the fitting harness maps it.
        let retained_basis: Vec<String> = seed
            .retained_atom_indices
            .iter()
            .map(|&atom| basis[atom].clone())
            .collect();
        let retained_dims: Vec<usize> = seed
            .retained_atom_indices
            .iter()
            .map(|&atom| dims[atom])
            .collect();
        let report = build_sae_support_term_seed(SaeSupportTermSeedRequest {
            assignment: seed.assignment,
            atom_basis: retained_basis.clone(),
            atom_dim: retained_dims,
            output_dim: p,
            random_state: 11,
        })
        .expect("term seed accepts the sparse state the seed built");
        assert!(
            retained_basis.iter().any(|b| b == "sphere"),
            "the retention must keep at least one sphere for this test to bite"
        );
        for (atom, plan) in report.atom_plans.iter().enumerate() {
            if retained_basis[atom] == "sphere" {
                assert_eq!(
                    plan.latent_dim(),
                    3,
                    "sphere atom {atom} must carry the ambient (pole-free) chart"
                );
            }
        }
    }

    #[test]
    fn heterogeneous_seed_is_unpadded_and_deterministic() {
        let target = array![[1.0, -2.0, 0.5], [0.5, 3.0, -0.25]];
        let basis = vec![
            "periodic".into(),
            "sphere".into(),
            "euclidean".into(),
            "mobius".into(),
        ];
        let dims = vec![3, 2, 3, 2];
        let build = || {
            build_sae_support_seed(SaeSupportSeedRequest {
                target: target.view(),
                atom_basis: &basis,
                atom_dim: &dims,
                support_k: 3,
                random_state: 19,
                admission: admitted(2, 3, 4, 3, 3),
            })
            .expect("seed")
        };
        let (first, second) = (build(), build());
        for row in 0..2 {
            assert_eq!(
                first.assignment.support_indices(row),
                second.assignment.support_indices(row)
            );
            assert_eq!(
                first.assignment.coords_row(row),
                second.assignment.coords_row(row)
            );
            let expected: usize = first
                .assignment
                .support_indices(row)
                .iter()
                .map(|&atom| first.effective_atom_dim[atom as usize])
                .sum();
            assert_eq!(first.assignment.coords_row(row).len(), expected);
        }
    }

    #[test]
    fn seed_refuses_discarded_admission() {
        let target = array![[1.0, 2.0]];
        let err = build_sae_support_seed(SaeSupportSeedRequest {
            target: target.view(),
            atom_basis: &["periodic".into()],
            atom_dim: &[1],
            support_k: 1,
            random_state: 0,
            admission: crate::front_door::admit_sae_fit(1, 2, 1).expect("dense"),
        })
        .err()
        .expect("refused");
        assert!(err.contains("admission does not describe"));
    }
}

/// Parts of a fitted support-sparse term, as recovered from a serialized model.
pub struct SaeSupportRehydrateRequest {
    pub atom_basis: Vec<String>,
    pub atom_dim: Vec<usize>,
    pub output_dim: usize,
    pub support_k: usize,
    pub random_state: u64,
    pub support_indices: Vec<Vec<u32>>,
    pub coords: Vec<Vec<f64>>,
    pub decoder_blocks: Vec<Array2<f64>>,
}

/// Rebuild a fitted support-sparse term from its serialized parts (#2567).
///
/// The overcomplete lane could serialize a fit and never reopen it, so every
/// downstream analysis had to run inside the fitting process and a lost process
/// meant a lost fit. SPEC-20 requires work to survive walls via
/// checkpoint/resume; this is the inverse that makes that possible.
///
/// Atom construction is deliberately routed back through
/// [`build_sae_support_term_seed`] rather than reimplemented here: the basis
/// evaluators, chart plans and effective dimensions are exactly the parts that
/// must agree with the fitting path, so they are produced by the same code that
/// produces them during a fit. Only the fitted decoder coefficients are then
/// substituted, and the term is rebuilt through `SaeSupportSparseTerm::new`
/// so the support inversion is recomputed rather than carried across.
pub fn rehydrate_sae_support_term(
    request: SaeSupportRehydrateRequest,
) -> Result<super::SaeSupportSparseTerm, String> {
    let k_atoms = request.atom_basis.len();
    if k_atoms == 0 {
        return Err("rehydrate_sae_support_term: K must be positive".into());
    }
    if request.decoder_blocks.len() != k_atoms {
        return Err(format!(
            "rehydrate_sae_support_term: decoder_blocks length {} must equal K={k_atoms}",
            request.decoder_blocks.len()
        ));
    }
    let n_obs = request.support_indices.len();
    if n_obs == 0 {
        return Err("rehydrate_sae_support_term: N must be positive".into());
    }
    let (_atom_kinds, _effective_atom_dim, atom_specs) =
        resolve_support_atoms(&request.atom_basis, &request.atom_dim)?;
    let assignment = SaeAssignmentState::from_topk_support_heterogeneous(
        n_obs,
        k_atoms,
        request.support_k,
        atom_specs,
        request.support_indices,
        request.coords,
    )?;
    let seeded = build_sae_support_term_seed(SaeSupportTermSeedRequest {
        assignment,
        atom_basis: request.atom_basis,
        atom_dim: request.atom_dim,
        output_dim: request.output_dim,
        random_state: request.random_state,
    })?;
    let mut atoms = seeded.term.atoms.clone();
    let assignment = seeded.term.assignment.clone();
    for (atom, decoder) in request.decoder_blocks.into_iter().enumerate() {
        let planned = atoms[atom].decoder_coefficients().dim();
        if decoder.dim() != planned {
            return Err(format!(
                "rehydrate_sae_support_term: atom {atom} decoder shape {:?} != planned {:?}",
                decoder.dim(),
                planned
            ));
        }
        atoms[atom].set_decoder_coefficients(decoder)?;
    }
    super::SaeSupportSparseTerm::new(atoms, assignment)
}
