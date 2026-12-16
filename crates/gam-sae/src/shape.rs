//! What a cloud of points traces: a ray, a line, a ring, a sphere, clusters, or no shape.
//!
//! # One model, several hidden laws
//!
//! Every candidate is `z = c + A u + σ ε` with round Gaussian noise `ε`. They differ only in the law of the hidden point
//! `u` in `q` dimensions:
//!
//! | name | law of `u` | is it a shape? |
//! | --- | --- | --- |
//! | (Gaussian cloud) | normal, any `q` | no |
//! | (filled cloud) | uniform in the unit disc or ball | no |
//! | ray | exponential, `q = 1` | yes |
//! | line | uniform on `[−1, 1]`, `q = 1` | yes |
//! | ring | uniform on the unit circle, `q = 2` | yes |
//! | sphere | uniform on the unit sphere, `q = 3` | yes |
//!
//! So a shape and the cloud of the same `q` have the same number of free parameters, and all are fitted by maximum
//! likelihood to the same rows. That matters at zero size, where every one of them is round noise. A ring model with
//! fewer parameters than the Gaussian it competes with wins on round noise by its small size alone.
//!
//! Two more clouds without a shape take part: a multivariate Student t for heavy tails, and mixtures of Gaussians of one
//! covariance, which can follow any density. The last shape is `clusters`: the same mixture, when it is sure which
//! component each point belongs to.
//!
//! # The verdict
//!
//! Candidates are compared by `log likelihood − ½ d log n` with `d` free parameters. For clusters the entropy of the
//! assignments is taken off as well (Biernacki, Celeux and Govaert 2000), so overlapping components do not count as
//! clusters. The margin is the best shape's score less the best shapeless score. A shape is named only when its margin is
//! positive and exceeds that of each of `⌈1/α⌉ − 1` Gaussian clouds with the covariance and number of the points. For a
//! Gaussian cloud all these margins are exchangeable, up to the estimate of the covariance, so it is given a shape with
//! probability at most `α`.
//!
//! # Codes of a dictionary
//!
//! A dictionary shows a block only on the rows where its code beats the other blocks. That empties the centre of the
//! code cloud, and on pure noise leaves a ring. [`unselected_codes`] takes this selection out.

use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use gam_math::probability::standard_normal_from_uniform_bits;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, Axis, concatenate, s};
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;
use std::f64::consts::{PI, TAU};

/// An EM fit ends when a pass adds less than this to the log likelihood. Verdicts turn on whole nats.
const TOLERANCE: f64 = 1e-3;

/// Rows per parallel task. Sums are taken in task order, so results do not depend on the number of threads.
const CHUNK: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    None,
    Ray,
    Line,
    Ring,
    Sphere,
    Clusters,
}

impl ShapeKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ray => "ray",
            Self::Line => "line",
            Self::Ring => "ring",
            Self::Sphere => "sphere",
            Self::Clusters => "clusters",
        }
    }
}

/// The verdict on a cloud of points.
#[derive(Debug, Clone)]
pub struct Shape {
    pub kind: ShapeKind,
    /// How many `Clusters`, otherwise 1.
    pub count: usize,
    /// The root mean square distance of the shape's own points from its centre, without the noise. 0 for `None`.
    pub size: f64,
    /// The standard deviation of the noise around the shape, per dimension. For `None`, that of the cloud.
    pub noise: f64,
    /// How much better the best shape describes a point than the best shapeless cloud does, in nats per point.
    pub gain: f64,
    /// The share of Gaussian clouds of the same covariance, the points included, that look at least as shaped.
    pub p_value: f64,
}

/// Name the shape of `points` (`n × b`, `b ≥ 2`), or none. `false_positive_rate` is the chance that a Gaussian cloud is
/// given a shape.
pub fn shape_of(points: ArrayView2<'_, f64>, false_positive_rate: f64, seed: u64) -> Result<Shape, String> {
    let (n, b) = points.dim();
    if b < 2 || n < 4 * (b + 1) {
        return Err(format!("a shape needs at least 2 columns and 4 rows for each column and one more; got {n} x {b}"));
    }
    if !points.iter().all(|value| value.is_finite()) {
        return Err("the points must be finite".to_string());
    }
    if !(false_positive_rate > 0.0 && false_positive_rate < 1.0) {
        return Err(format!("the false positive rate must lie in (0, 1); got {false_positive_rate}"));
    }
    let cloud = Moments::of(points)?;
    let (best, margin) = compare(points)?;
    let draws = (1.0 / false_positive_rate).ceil() as usize - 1;
    let mut as_shaped = draws;
    if margin > 0.0 {
        let factor = cloud
            .covariance
            .cholesky(Side::Lower)
            .map_err(|error| format!("covariance of the points: {error}"))?
            .lower_triangular();
        let margins = (0..draws)
            .into_par_iter()
            .map(|draw| {
                // Hashed twice: states a fixed step apart would give every cloud the same numbers, shifted.
                let mut state = splitmix64_hash(seed ^ splitmix64_hash(draw as u64));
                let normal = gaussian(n, b, &mut state)?;
                Ok(compare(normal.dot(&factor.t()).view())?.1)
            })
            .collect::<Result<Vec<f64>, String>>()?;
        as_shaped = margins.iter().filter(|&&other| other >= margin).count();
    }
    let named = as_shaped == 0;
    Ok(Shape {
        kind: if named { best.kind } else { ShapeKind::None },
        count: if named { best.count } else { 1 },
        size: if named { best.size } else { 0.0 },
        noise: if named { best.noise } else { (cloud.covariance.diag().sum() / b as f64).sqrt() },
        gain: margin / n as f64,
        p_value: (as_shaped + 1) as f64 / (draws + 1) as f64,
    })
}

fn gaussian(rows: usize, columns: usize, state: &mut u64) -> Result<Array2<f64>, String> {
    let mut out = Array2::zeros((rows, columns));
    for value in &mut out {
        *value = standard_normal_from_uniform_bits(splitmix64(state)).map_err(|error| error.to_string())?;
    }
    Ok(out)
}

struct Moments {
    mean: Array1<f64>,
    covariance: Array2<f64>,
    /// Decreasing, with matching columns of `axes`.
    variances: Vec<f64>,
    axes: Array2<f64>,
}

impl Moments {
    fn of(points: ArrayView2<'_, f64>) -> Result<Self, String> {
        let mean = points.sum_axis(Axis(0)) / points.nrows() as f64;
        let centred = &points - &mean;
        let covariance = centred.t().dot(&centred) / points.nrows() as f64;
        let (values, vectors) = covariance.eigh(Side::Lower).map_err(|error| format!("covariance of the points: {error}"))?;
        let order: Vec<usize> = (0..values.len()).rev().collect();
        let variances: Vec<f64> = order.iter().map(|&index| values[index]).collect();
        if !(variances[variances.len() - 1] > f64::EPSILON * variances[0]) {
            return Err("the points lie in a space of fewer dimensions than they have columns".to_string());
        }
        Ok(Self { mean, covariance, variances, axes: vectors.select(Axis(1), &order) })
    }
}

/// One fitted candidate, scored as `log likelihood − ½ d log n`.
struct Candidate {
    kind: ShapeKind,
    count: usize,
    score: f64,
    size: f64,
    noise: f64,
}

/// The best shape and its margin over the best shapeless cloud.
fn compare(points: ArrayView2<'_, f64>) -> Result<(Candidate, f64), String> {
    let b = points.ncols();
    let moments = Moments::of(points)?;
    let mut candidates = vec![gaussian_cloud(&moments, points.nrows()), student_cloud(points, &moments)?];
    candidates.push(hidden_law(points, &moments, Law::Exponential, 1)?);
    for q in 1..=b.min(3) {
        candidates.push(hidden_law(points, &moments, Law::Ball, q)?);
        if q > 1 {
            candidates.push(hidden_law(points, &moments, Law::Sphere, q)?);
        }
    }
    let (mixture, clusters) = mixtures(points, &moments)?;
    candidates.push(clusters);
    let (shapes, clouds): (Vec<_>, Vec<_>) = candidates.into_iter().partition(|one| one.kind != ShapeKind::None);
    let mut cloud = clouds.iter().map(|one| one.score).fold(f64::NEG_INFINITY, f64::max);
    let best = shapes
        .into_iter()
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .ok_or("no shape was fitted")?;
    // Clusters are the mixture itself, so only the other shapes have to describe the points better than it does.
    if best.kind != ShapeKind::Clusters {
        cloud = cloud.max(mixture);
    }
    let margin = best.score - cloud;
    Ok((best, margin))
}

/// `½ d log n` for a mean, a covariance of rank `q` on top of round noise, and `extra` more parameters.
fn price(n: usize, b: usize, q: usize, extra: usize) -> f64 {
    0.5 * (b + q * b - q * q.saturating_sub(1) / 2 + 1 + extra) as f64 * (n as f64).ln()
}

fn shapeless(score: f64) -> Candidate {
    Candidate { kind: ShapeKind::None, count: 1, score, size: 0.0, noise: 0.0 }
}

/// The normal law of `u`, in closed form: the best over `q`.
fn gaussian_cloud(moments: &Moments, n: usize) -> Candidate {
    let b = moments.variances.len();
    let score = (0..b)
        .map(|q| {
            let (along, across) = moments.variances.split_at(q);
            let round = across.iter().sum::<f64>() / (b - q) as f64;
            let log_det = along.iter().map(|v| v.ln()).sum::<f64>() + (b - q) as f64 * round.ln();
            -0.5 * n as f64 * (b as f64 * (TAU.ln() + 1.0) + log_det) - price(n, b, q, 0)
        })
        .fold(f64::NEG_INFINITY, f64::max);
    shapeless(score)
}

/// A Student t with free location, scatter and degrees of freedom `1/k`, `k` in `(0, 2]`.
fn student_cloud(points: ArrayView2<'_, f64>, moments: &Moments) -> Result<Candidate, String> {
    let (n, b) = points.dim();
    let (rows, dims) = (n as f64, b as f64);
    let mut location = moments.mean.clone();
    let mut scatter = moments.covariance.clone();
    let mut last = f64::NEG_INFINITY;
    loop {
        let factor = scatter.cholesky(Side::Lower).map_err(|error| format!("Student scatter: {error}"))?;
        let centred = &points - &location;
        let solved = factor.solve_mat(&centred.t().to_owned());
        let distance: Vec<f64> = (0..n).map(|row| centred.row(row).dot(&solved.column(row))).collect();
        let log_det = 2.0 * factor.lower_triangular().diag().iter().map(|v| v.ln()).sum::<f64>();
        let likelihood = |log_k: f64| {
            let freedom = (-log_k).exp();
            rows * (ln_gamma(0.5 * (freedom + dims)) - ln_gamma(0.5 * freedom) - 0.5 * dims * (freedom * PI).ln() - 0.5 * log_det)
                - 0.5 * (freedom + dims) * distance.iter().map(|d| (d / freedom).ln_1p()).sum::<f64>()
        };
        let (log_k, value) = golden_maximum(likelihood, -7.0, 0.7);
        if value - last < TOLERANCE {
            return Ok(shapeless(value - price(n, b, b - 1, 1)));
        }
        last = value;
        let freedom = (-log_k).exp();
        let weights: Array1<f64> = distance.iter().map(|d| (freedom + dims) / (freedom + d)).collect();
        location = points.t().dot(&weights) / weights.sum();
        let centred = &points - &location;
        scatter = centred.t().dot(&(&centred * &weights.view().insert_axis(Axis(1)))) / rows;
    }
}

/// The maximum of a function with one peak on `[low, high]`, to 1e-3 of an argument.
fn golden_maximum(function: impl Fn(f64) -> f64, mut low: f64, mut high: f64) -> (f64, f64) {
    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut left, mut right) = (high - ratio * (high - low), low + ratio * (high - low));
    let (mut at_left, mut at_right) = (function(left), function(right));
    while high - low > 1e-3 {
        if at_left > at_right {
            (high, right, at_right) = (right, left, at_left);
            left = high - ratio * (high - low);
            at_left = function(left);
        } else {
            (low, left, at_left) = (left, right, at_right);
            right = low + ratio * (high - low);
            at_right = function(right);
        }
    }
    if at_left > at_right { (left, at_left) } else { (right, at_right) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Law {
    Exponential,
    Ball,
    Sphere,
}

impl Law {
    /// `E |u|²` about the law's own mean, summed over the `q` dimensions.
    fn variance(self, q: usize) -> f64 {
        match self {
            Self::Exponential | Self::Sphere => 1.0,
            Self::Ball => q as f64 / (q + 2) as f64,
        }
    }

    fn kind(self, q: usize) -> ShapeKind {
        match (self, q) {
            (Self::Exponential, _) => ShapeKind::Ray,
            (Self::Ball, 1) => ShapeKind::Line,
            (Self::Sphere, 2) => ShapeKind::Ring,
            (Self::Sphere, _) => ShapeKind::Sphere,
            (Self::Ball, _) => ShapeKind::None,
        }
    }

    /// Nodes `(1, u)` and log weights that stand for the law, `spacing[axis]` apart. Blurred by noise of one spacing, a
    /// regular lattice is uniform to 1e-8. There are never more nodes than `limit`, since a law cannot be resolved finer
    /// than its sample; the last value tells whether that made them coarser.
    fn nodes(self, spacing: &[f64], limit: usize) -> (Array2<f64>, Vec<f64>, bool) {
        let q = spacing.len();
        let mut widen = 1.0;
        loop {
            let step: Vec<f64> = spacing.iter().map(|h| h * widen).collect();
            // Each node with its share of the law, up to a common factor.
            let nodes: Vec<(Vec<f64>, f64)> = match (self, q) {
                (Self::Exponential, _) => {
                    let reach = (limit as f64).ln() + 5.0;
                    let count = (reach / step[0]).ceil() as usize;
                    (0..=count).map(|i| reach * i as f64 / count as f64).map(|u| (vec![u], (-u).exp())).collect()
                }
                (Self::Ball, _) => {
                    // Cut the ball into chords, one axis after the other. A chord weighs as much as it is long, so the
                    // shadow of the ball on its first axes is right even where the last ones are too short to see.
                    let mut nodes = vec![(Vec::new(), 1.0)];
                    for h in &step {
                        nodes = nodes
                            .into_iter()
                            .flat_map(|(u, share): (Vec<f64>, f64)| {
                                let half = (1.0 - u.iter().map(|v| v * v).sum::<f64>()).sqrt();
                                let count = (2.0 * half / h).ceil().max(2.0) as usize;
                                (0..count).map(move |i| {
                                    let place = half * ((2 * i + 1) as f64 / count as f64 - 1.0);
                                    ([u.as_slice(), &[place]].concat(), share * half / count as f64)
                                })
                            })
                            .collect();
                    }
                    nodes
                }
                (Self::Sphere, 2) => {
                    let count = (TAU / step[0]).ceil().max(5.0) as usize;
                    (0..count)
                        .map(|i| (TAU * i as f64 / count as f64).sin_cos())
                        .map(|(y, x)| (vec![x, y], 1.0))
                        .collect()
                }
                (Self::Sphere, _) => {
                    // The Fibonacci lattice: equal areas along a spiral that turns by the golden angle.
                    let count = (2.0 * TAU / (step[0] * step[0])).ceil().max(12.0) as usize;
                    let turn = PI * (1.0 + 5.0_f64.sqrt());
                    (0..count)
                        .map(|i| {
                            let height = 1.0 - (2 * i + 1) as f64 / count as f64;
                            let (y, x) = (turn * (i as f64 + 0.5)).sin_cos();
                            let radius = (1.0 - height * height).sqrt();
                            (vec![radius * x, radius * y, height], 1.0)
                        })
                        .collect()
                }
            };
            if nodes.len() > limit.max(64) {
                widen *= 1.25;
                continue;
            }
            let total: f64 = nodes.iter().map(|(_, share)| share).sum();
            let places = nodes.iter().flat_map(|(u, _)| std::iter::once(1.0).chain(u.iter().copied()));
            return (
                Array1::from_iter(places).into_shape_with_order((nodes.len(), q + 1)).expect("q + 1 numbers a node"),
                nodes.iter().map(|(_, share)| (share / total).ln()).collect(),
                widen > 1.0,
            );
        }
    }
}

/// Fit `z = c + A u + σ ε` by EM over the nodes of the law, from the principal axes of the points.
fn hidden_law(points: ArrayView2<'_, f64>, moments: &Moments, law: Law, q: usize) -> Result<Candidate, String> {
    let (n, b) = points.dim();
    let (along, across) = moments.variances.split_at(q);
    // Start with a tenth of the shape's own variance as noise, or with what its axes leave over.
    let inside = 0.1 * along.iter().sum::<f64>() / q as f64;
    let mut noise = inside.max(across.iter().sum::<f64>() / across.len().max(1) as f64);
    // Row 0 is c, the others are the columns of A.
    let mut map = Array2::<f64>::zeros((q + 1, b));
    map.row_mut(0).assign(&moments.mean);
    for axis in 0..q {
        let variance = (along[axis] - noise).max(0.01 * along[axis]);
        let length = (variance * q as f64 / law.variance(q)).sqrt();
        map.row_mut(axis + 1).assign(&(&moments.axes.column(axis) * length));
    }
    if law == Law::Exponential {
        // The ray starts one standard deviation before the mean and runs towards the longer tail.
        let along = (&points - &moments.mean).dot(&moments.axes.column(0));
        let tail = along.iter().map(|t| t * t * t).sum::<f64>().signum();
        let step = &map.row(1) * tail;
        map.row_mut(0).scaled_add(-1.0, &step);
        map.row_mut(1).assign(&step);
    }
    let square_sum: f64 = points.iter().map(|v| v * v).sum();
    let floor = f64::EPSILON * moments.variances[0];
    loop {
        if q > 1 {
            // A rotation of `u` leaves these laws as they are, so let its axes be those of the shape, longest first.
            let columns = map.slice(s![1.., ..]).to_owned();
            let (_, turn) = columns
                .dot(&columns.t())
                .eigh(Side::Lower)
                .map_err(|error| format!("axes of a shape: {error}"))?;
            map.slice_mut(s![1.., ..]).assign(&turn.slice(s![.., ..;-1]).t().dot(&columns));
        }
        let spacing: Vec<f64> = map
            .rows()
            .into_iter()
            .skip(1)
            .map(|axis| (noise / axis.dot(&axis)).sqrt().min(1.0))
            .collect();
        let (nodes, log_weights, coarse) = law.nodes(&spacing, n);
        let mut last = f64::NEG_INFINITY;
        loop {
            let pass = e_step(points, nodes.dot(&map).view(), &log_weights, noise, points);
            if pass.log_likelihood - last < TOLERANCE {
                last = pass.log_likelihood;
                break;
            }
            last = pass.log_likelihood;
            let cross = nodes.t().dot(&pass.sums);
            map = nodes
                .t()
                .dot(&(&nodes * &pass.counts.view().insert_axis(Axis(1))))
                .cholesky(Side::Lower)
                .map_err(|error| format!("hidden points of a shape: {error}"))?
                .solve_mat(&cross);
            noise = ((square_sum - (&map * &cross).sum()) / (n * b) as f64).max(floor);
        }
        // Done when the nodes are as close as the final noise asks for, or as close as the sample allows.
        let longest = map.rows().into_iter().skip(1).map(|axis| axis.dot(&axis)).fold(0.0, f64::max);
        if (noise / longest).sqrt() > 0.7 * spacing[0] || coarse {
            let columns = map.slice(s![1.., ..]);
            return Ok(Candidate {
                kind: law.kind(q),
                count: 1,
                score: last - price(n, b, q, 0),
                size: (columns.iter().map(|v| v * v).sum::<f64>() * law.variance(q) / q as f64).sqrt(),
                noise: noise.sqrt(),
            });
        }
    }
}

/// How the centres of a mixture share the points.
struct Pass {
    log_likelihood: f64,
    /// The sum over points and centres of `p log p`, with `p` the share of the centre in the point. Never positive.
    certainty: f64,
    /// The shares of each centre, summed over the points.
    counts: Array1<f64>,
    /// `Σ p · carried` for each centre.
    sums: Array2<f64>,
}

fn e_step(
    points: ArrayView2<'_, f64>,
    centres: ArrayView2<'_, f64>,
    log_weights: &[f64],
    noise: f64,
    carried: ArrayView2<'_, f64>,
) -> Pass {
    let (n, b) = points.dim();
    let (m, width) = (centres.nrows(), carried.ncols());
    let centres: Vec<f64> = centres.iter().copied().collect();
    let empty = || Pass {
        log_likelihood: 0.0,
        certainty: 0.0,
        counts: Array1::zeros(m),
        sums: Array2::zeros((m, width)),
    };
    let parts: Vec<Pass> = points
        .axis_chunks_iter(Axis(0), CHUNK)
        .into_par_iter()
        .zip(carried.axis_chunks_iter(Axis(0), CHUNK))
        .map(|(points, carried)| {
            let mut part = empty();
            let mut shares = vec![0.0; m];
            for (point, carry) in points.rows().into_iter().zip(carried.rows()) {
                let point: Vec<f64> = point.iter().copied().collect();
                let mut top = f64::NEG_INFINITY;
                for ((share, centre), log_weight) in shares.iter_mut().zip(centres.chunks_exact(b)).zip(log_weights) {
                    let square: f64 = point.iter().zip(centre).map(|(x, c)| (x - c) * (x - c)).sum();
                    *share = log_weight - 0.5 * square / noise;
                    top = top.max(*share);
                }
                let (mut total, mut weighted) = (0.0, 0.0);
                for share in &mut shares {
                    let log = *share - top;
                    *share = log.exp();
                    total += *share;
                    weighted += log * *share;
                }
                part.log_likelihood += top + total.ln();
                part.certainty += weighted / total - total.ln();
                for ((share, count), mut sum) in shares.iter().zip(&mut part.counts).zip(part.sums.rows_mut()) {
                    let share = share / total;
                    *count += share;
                    sum.scaled_add(share, &carry);
                }
            }
            part
        })
        .collect();
    let mut all = empty();
    for part in parts {
        all.log_likelihood += part.log_likelihood;
        all.certainty += part.certainty;
        all.counts += &part.counts;
        all.sums += &part.sums;
    }
    all.log_likelihood -= 0.5 * (n * b) as f64 * (TAU * noise).ln();
    all
}

/// A mixture of Gaussians of one covariance, in coordinates in which that covariance is the identity.
struct Mixture {
    points: Array2<f64>,
    /// Of the covariance, in the coordinates the points came in.
    log_det: f64,
    centres: Array2<f64>,
    weights: Vec<f64>,
}

impl Mixture {
    fn log_weights(&self) -> Vec<f64> {
        self.weights.iter().map(|w| w.max(f64::MIN_POSITIVE).ln()).collect()
    }

    /// EM to a maximum of the likelihood, which is returned. `None` when the components have shrunk to points.
    fn fit(&mut self) -> Result<Option<f64>, String> {
        let n = self.points.nrows() as f64;
        let mut last = f64::NEG_INFINITY;
        loop {
            let points = self.points.view();
            let pass = e_step(points, self.centres.view(), &self.log_weights(), 1.0, points);
            let value = pass.log_likelihood - 0.5 * n * self.log_det;
            if value - last < TOLERANCE {
                return Ok(Some(value));
            }
            last = value;
            let counts = pass.counts.mapv(|count| count.max(f64::MIN_POSITIVE));
            self.weights = (&counts / n).to_vec();
            self.centres = &pass.sums / &counts.view().insert_axis(Axis(1));
            let within = (points.t().dot(&points) - self.centres.t().dot(&pass.sums)) / n;
            let (values, axes) = within.eigh(Side::Lower).map_err(|error| format!("covariance of clusters: {error}"))?;
            if !values.iter().all(|&value| value > f64::EPSILON.sqrt()) {
                return Ok(None);
            }
            let unit = &axes / &values.mapv(f64::sqrt);
            self.points = self.points.dot(&unit);
            self.centres = self.centres.dot(&unit);
            self.log_det += values.iter().map(|v| v.ln()).sum::<f64>();
        }
    }
}

/// The best score of a mixture of two or more components as a density, and the best one as clusters.
///
/// Each number of components starts from the fit with one fewer, with one component split along its longest axis; every
/// component is tried. The search ends when two more components in a row have not improved the density.
fn mixtures(points: ArrayView2<'_, f64>, moments: &Moments) -> Result<(f64, Candidate), String> {
    let (n, b) = points.dim();
    let centred = &points - &moments.mean;
    let scale = Array1::from_iter(moments.variances.iter().map(|v| v.sqrt()));
    let mut current = Mixture {
        points: centred.dot(&(&moments.axes / &scale)),
        log_det: moments.variances.iter().map(|v| v.ln()).sum(),
        centres: Array2::zeros((1, b)),
        weights: vec![1.0],
    };
    let mut density = f64::NEG_INFINITY;
    let mut clusters = Candidate { kind: ShapeKind::Clusters, count: 1, score: f64::NEG_INFINITY, size: 0.0, noise: 0.0 };
    let mut failures = 0;
    while failures < 2 && 2 * (current.weights.len() + 2) * (b + 1) < n {
        let k = current.weights.len() + 1;
        let products = Array2::from_shape_fn((n, b * b), |(row, at)| {
            current.points[[row, at / b]] * current.points[[row, at % b]]
        });
        let pass = e_step(current.points.view(), current.centres.view(), &current.log_weights(), 1.0, products.view());
        let mut best: Option<(f64, Mixture)> = None;
        for split in 0..k - 1 {
            let centre = current.centres.row(split).to_owned();
            let scatter = Array2::from_shape_fn((b, b), |(i, j)| {
                pass.sums[[split, i * b + j]] / pass.counts[split] - centre[i] * centre[j]
            });
            let (values, axes) = scatter.eigh(Side::Lower).map_err(|error| format!("axes of a cluster: {error}"))?;
            let step = &axes.column(b - 1) * values[b - 1].max(0.0).sqrt();
            let mut centres = concatenate![Axis(0), current.centres, (&centre + &step).insert_axis(Axis(0))];
            centres.row_mut(split).assign(&(&centre - &step));
            let mut weights = current.weights.clone();
            weights[split] *= 0.5;
            weights.push(weights[split]);
            let mut trial = Mixture { points: current.points.clone(), log_det: current.log_det, centres, weights };
            if let Some(value) = trial.fit()?
                && best.as_ref().is_none_or(|(other, _)| value > *other)
            {
                best = Some((value, trial));
            }
        }
        let Some((value, fitted)) = best else { break };
        current = fitted;
        let score = value - price(n, b, b - 1, (k - 1) * (b + 1));
        failures = if score > density { 0 } else { failures + 1 };
        density = density.max(score);
        let pass = e_step(current.points.view(), current.centres.view(), &current.log_weights(), 1.0, centred.view());
        if score + pass.certainty > clusters.score {
            let between: f64 = pass
                .sums
                .rows()
                .into_iter()
                .zip(&pass.counts)
                .map(|(sum, count)| sum.dot(&sum) / count.max(f64::MIN_POSITIVE))
                .sum::<f64>()
                / n as f64;
            let total: f64 = moments.variances.iter().sum();
            clusters.count = k;
            clusters.score = score + pass.certainty;
            clusters.size = between.sqrt();
            clusters.noise = ((total - between).max(0.0) / b as f64).sqrt();
        }
    }
    Ok((density, clusters))
}

/// The codes of one block of two atoms, with the effect of its selection taken out.
///
/// A dictionary shows a block on the rows where its code `z` is longer than what any unused block would get. Call `t`
/// the shortest code in the direction of `z` that would still have won. For every centred Gaussian code, and given that
/// direction, `|z|²` has the exponential law, which forgets where it started: beyond `t²` it exceeds `t²` just as
/// `|z|²` exceeds zero without a selection. So `z √(1 − t²/|z|²)` is what the code would have been had the block been
/// shown on every row. Noise becomes a Gaussian cloud again, whatever its covariance, and codes that win easily hardly
/// move.
///
/// `atoms` hold two orthonormal rows for each block, and `blocks` and `values` are the codes of `rows` less `mean`. Rows on
/// which another block would have done as well are left out.
pub fn unselected_codes(
    rows: ArrayView2<'_, f32>,
    mean: ArrayView1<'_, f32>,
    atoms: ArrayView2<'_, f32>,
    blocks: ArrayView2<'_, u32>,
    values: ArrayView3<'_, f32>,
    block: usize,
) -> Result<Array2<f64>, String> {
    let (n, slots, size) = values.dim();
    if size != 2 {
        return Err(format!("the selection can be taken out of blocks of two atoms; these have {size}"));
    }
    if blocks.dim() != (n, slots) || rows.dim() != (n, atoms.ncols()) || mean.len() != atoms.ncols() || atoms.nrows() % 2 != 0 {
        return Err("rows, atoms and codes do not belong together".to_string());
    }
    let total = atoms.nrows() / 2;
    if block >= total {
        return Err(format!("block {block} does not exist; there are {total}"));
    }
    let own = atoms.slice(s![2 * block..2 * block + 2, ..]);
    let overlap = atoms.dot(&own.t());
    let codes: Vec<[f64; 2]> = (0..n)
        .into_par_iter()
        .filter_map(|row| {
            let used = |other: usize| blocks.row(row).iter().zip(values.slice(s![row, .., ..]).rows()).any(|(&b, code)| {
                b as usize == other && code.iter().any(|&v| v != 0.0)
            });
            if !used(block) {
                return None;
            }
            let mut rest = &rows.row(row) - &mean;
            for (slot, &other) in blocks.row(row).iter().enumerate() {
                let other = other as usize;
                if other != block && other < total {
                    for atom in 0..2 {
                        rest.scaled_add(-values[[row, slot, atom]], &atoms.row(2 * other + atom));
                    }
                }
            }
            let reach = atoms.dot(&rest);
            let code = [f64::from(reach[2 * block]), f64::from(reach[2 * block + 1])];
            let square = code[0] * code[0] + code[1] * code[1];
            let length = square.sqrt();
            let mut threshold = 0.0_f64;
            for other in (0..total).filter(|&other| !used(other)) {
                // Along `s · direction` the other block gets `s · slope + fixed`. It loses once `s² > |s slope + fixed|²`.
                let (mut slope_square, mut product, mut fixed_square) = (0.0, 0.0, 0.0);
                for atom in 2 * other..2 * other + 2 {
                    let slope = (f64::from(overlap[[atom, 0]]) * code[0] + f64::from(overlap[[atom, 1]]) * code[1]) / length;
                    let fixed = f64::from(reach[atom]) - length * slope;
                    slope_square += slope * slope;
                    product += slope * fixed;
                    fixed_square += fixed * fixed;
                }
                let lead = 1.0 - slope_square;
                let start = (product + (product * product + lead * fixed_square).max(0.0).sqrt()) / lead;
                // Two blocks on one plane never beat each other.
                threshold = threshold.max(if lead > 0.0 { start } else { f64::INFINITY });
            }
            let kept = 1.0 - threshold * threshold / square;
            (kept > 0.0).then(|| [code[0] * kept.sqrt(), code[1] * kept.sqrt()])
        })
        .collect();
    Ok(Array2::from(codes))
}

#[cfg(test)]
mod tests;
