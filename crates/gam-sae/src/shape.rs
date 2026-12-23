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
//! A shape may share the points with a Gaussian cloud beside it, since a feature is seldom present in every row. The
//! filled cloud may do so too, and the Gaussian cloud's counterpart is a pair of Gaussian clouds.
//!
//! Two more clouds without a shape take part: a multivariate Student t for heavy tails, and mixtures of Gaussians of one
//! covariance, which can follow any density. The last shape is `clusters`: the same mixture, when it is sure which
//! component each point belongs to.
//!
//! # The verdict
//!
//! Candidates are compared by `log likelihood − ½ d log n` with `d` free parameters. For clusters the entropy of the
//! assignments is taken off as well (Biernacki, Celeux and Govaert 2000), so overlapping components do not count as
//! clusters. A mixture can also cut a bent cloud into pieces. So clusters have to describe the points better than the same
//! centres do when straight lines join them up. The margin is the best shape's score less the best shapeless score. A shape is named only when its margin is
//! positive and exceeds that of each of `⌈1/α⌉ − 1` Gaussian clouds with the covariance and number of the points. For a
//! Gaussian cloud all these margins are exchangeable, up to the estimate of the covariance, so it is given a shape with
//! probability at most `α`.

use faer::Side;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use gam_math::probability::standard_normal_quantile;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;
use std::f64::consts::{PI, TAU};

mod codes;
pub use codes::{block_radial, block_shapes};

/// An EM fit ends when a pass adds less than this to the log likelihood. Verdicts turn on whole nats.
const TOLERANCE: f64 = 1e-3;

/// A margin beyond chance, in nats. The scores approximate logarithms of marginal likelihoods, and the ratio of two of
/// those exceeds `eᵐ` under the lower model with probability at most `e⁻ᵐ`. No comparison clouds are drawn beyond this.
const BEYOND_CHANCE: f64 = 20.0;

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
    /// The share of the points that belong to the shape. The others form a cloud beside it. 0 for `None`.
    pub share: f64,
    /// The root mean square distance of the shape's own points from its centre, without the noise. 0 for `None`.
    pub size: f64,
    /// The standard deviation of the noise around the shape, per dimension. For `None`, that of the cloud.
    pub noise: f64,
    /// How much better the best shape describes a point than the best shapeless cloud does, in nats per point. 0 when it
    /// does not.
    pub gain: f64,
    /// How often the comparison clouds look at least as shaped: one in as many as were drawn until the
    /// first did, or until the false positive rate was reached (Besag and Clifford 1991).
    pub p_value: f64,
}

/// The radial law of one block's raw codes, beside the fit's other blocks.
#[derive(Debug, Clone)]
pub struct Radial {
    /// How many picks the block holds.
    pub picks: usize,
    /// How many of them lie above [`Self::cut`]: the picks the law is taken over.
    pub held: usize,
    /// Where the block's own lengths part company with the near-zero picks the pursuit hands
    /// it: where two lognormal parts fitted to its lengths cross. 0 when it has one part.
    pub cut: f64,
    /// The mean length of the held picks.
    pub mean: f64,
    /// The spread of the held lengths, over their mean.
    pub cv: f64,
    /// The spread of the held squared lengths, over their mean. Near 0 for the picks of one
    /// circle at its radius; about `1/sqrt(k)` for a superposition of `k` at random phases;
    /// 0.46–0.75 for the noise picks a pursuit hands a block, the largest of its rivals'
    /// noise energies (1 if the noise were unselected); far above 1 for the picks a solve
    /// on near-dependent atoms blows up.
    pub cv2: f64,
    /// How many more picks the block holds than the median block. A block that holds another
    /// block's rows holds their picks as well.
    pub excess: f64,
    /// [`Self::cv2`]'s distance from the blocks' median, in units of 1.4826 times their
    /// median absolute deviation. 0 when the blocks agree to the last digit.
    pub z: f64,
}

/// Name the shape of `points` (`n × b`, `b ≥ 2`), or none. `false_positive_rate` is the chance that a Gaussian cloud is
/// given a shape.
pub fn shape_of(
    points: ArrayView2<'_, f64>,
    false_positive_rate: f64,
    seed: u64,
) -> Result<Shape, String> {
    check(points)?;
    let draws = comparisons(false_positive_rate)?;
    let (n, b) = points.dim();
    let factor = Moments::of(points)?
        .covariance
        .cholesky(Side::Lower)
        .map_err(|error| format!("covariance of the points: {error}"))?
        .lower_triangular();
    judge(
        points,
        draws,
        BEYOND_CHANCE + (draws as f64).ln_1p(),
        seed,
        |state| Ok(gaussian(n, b, state)?.dot(&factor.t())),
    )
}

/// Refuse what no shape can be fitted to.
fn check(points: ArrayView2<'_, f64>) -> Result<(), String> {
    let (n, b) = points.dim();
    if b < 2 || n < 4 * (b + 1) {
        return Err(format!(
            "a shape needs at least 2 columns and 4 rows for each column and one more; got {n} x {b}"
        ));
    }
    if !points.iter().all(|value| value.is_finite()) {
        return Err("the points must be finite".to_string());
    }
    Ok(())
}

/// How many comparison clouds a false positive rate asks for.
fn comparisons(false_positive_rate: f64) -> Result<usize, String> {
    if !(false_positive_rate > 0.0 && false_positive_rate < 1.0) {
        return Err(format!(
            "the false positive rate must lie in (0, 1); got {false_positive_rate}"
        ));
    }
    Ok((1.0 / false_positive_rate).ceil() as usize - 1)
}

/// The verdict on `points` against `draws` comparison clouds made by `redrawn`. A margin of `certain` needs none.
fn judge(
    points: ArrayView2<'_, f64>,
    draws: usize,
    certain: f64,
    seed: u64,
    redrawn: impl Fn(&mut u64) -> Result<Array2<f64>, String> + Sync,
) -> Result<Shape, String> {
    let (n, b) = points.dim();
    let (best, margin) = compare(points, 0.0)?;
    // The number of the first comparison cloud that looks at least as shaped. The others cannot change the verdict.
    let mut rival = (margin <= 0.0).then_some(1);
    if margin > 0.0 && margin < certain {
        rival = (0..draws)
            .into_par_iter()
            .find_map_first(|draw| {
                // Hashed twice: states a fixed step apart would give every cloud the same numbers, shifted.
                let mut state = splitmix64_hash(seed ^ splitmix64_hash(draw as u64));
                match redrawn(&mut state).and_then(|cloud| compare(cloud.view(), margin)) {
                    Ok((_, other)) => (other >= margin).then_some(Ok(draw + 1)),
                    Err(error) => Some(Err(error)),
                }
            })
            .transpose()?;
    }
    let named = rival.is_none();
    Ok(Shape {
        kind: if named { best.kind } else { ShapeKind::None },
        count: if named { best.count } else { 1 },
        share: if named { best.share } else { 0.0 },
        size: if named { best.size } else { 0.0 },
        noise: if named {
            best.noise
        } else {
            (Moments::of(points)?.variances.iter().sum::<f64>() / b as f64).sqrt()
        },
        gain: margin.max(0.0) / n as f64,
        p_value: 1.0 / rival.unwrap_or(draws + 1) as f64,
    })
}

fn gaussian(rows: usize, columns: usize, state: &mut u64) -> Result<Array2<f64>, String> {
    let mut out = Array2::zeros((rows, columns));
    for value in &mut out {
        let uniform = ((splitmix64(state) >> 12) as f64 + 0.5) * f64::EPSILON;
        *value = standard_normal_quantile(uniform)
            .map_err(|error| error.to_string())?;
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
        let (values, vectors) = covariance
            .eigh(Side::Lower)
            .map_err(|error| format!("covariance of the points: {error}"))?;
        let order: Vec<usize> = (0..values.len()).rev().collect();
        let variances: Vec<f64> = order.iter().map(|&index| values[index]).collect();
        if !(variances[variances.len() - 1] > f64::EPSILON * variances[0]) {
            return Err(
                "the points lie in a space of fewer dimensions than they have columns".to_string(),
            );
        }
        Ok(Self {
            mean,
            covariance,
            variances,
            axes: vectors.select(Axis(1), &order),
        })
    }
}

/// One fitted candidate, scored as `log likelihood − ½ d log n`.
struct Candidate {
    kind: ShapeKind,
    count: usize,
    share: f64,
    score: f64,
    size: f64,
    noise: f64,
}

/// The best shape and its margin over the best shapeless cloud. A margin of no more than `enough` is an upper bound: the
/// clouds that are costly to fit are left out once they cannot matter.
fn compare(points: ArrayView2<'_, f64>, enough: f64) -> Result<(Candidate, f64), String> {
    let (n, b) = points.dim();
    let moments = Moments::of(points)?;
    let mut laws = vec![(Law::Exponential, 1), (Law::Ball, 1), (Law::Sphere, 2)];
    laws.extend((b > 2).then_some((Law::Sphere, 3)));
    let traced = laws
        .into_par_iter()
        .map(|(law, q)| hidden_law(points, &moments, law, q))
        .collect::<Result<Vec<Candidate>, String>>()?
        .into_iter()
        .max_by(|left, right| left.score.total_cmp(&right.score))
        .ok_or("no shape was fitted")?;
    let (mixture, clusters, joined) = mixtures(points, &moments)?;
    // Clusters are the mixture itself, so only the other shapes have to describe the points better than it does. Clusters
    // have to be apart from each other instead.
    let (best, mut margin) = if traced.score > mixture {
        let margin = traced.score - mixture;
        (traced, margin)
    } else {
        let margin = clusters.score - joined;
        (clusters, margin)
    };
    // Two separate clouds are clusters, so only single clouds speak against those.
    let single = best.kind == ShapeKind::Clusters;
    let filled = |q: usize| {
        if q > b {
            Ok(f64::NEG_INFINITY)
        } else if single {
            Ok(alone(points, &moments, Law::Ball, q)?.0.score)
        } else {
            Ok(hidden_law(points, &moments, Law::Ball, q)?.score)
        }
    };
    let clouds: [&dyn Fn() -> Result<f64, String>; 5] = [
        &|| Ok(gaussian_cloud(&moments, n)),
        &|| student_cloud(points, &moments),
        &|| {
            if single {
                Ok(f64::NEG_INFINITY)
            } else {
                two_clouds(points, &moments)
            }
        },
        &|| filled(2),
        &|| filled(3),
    ];
    for cloud in clouds {
        margin = margin.min(best.score - cloud()?);
        if margin <= enough {
            break;
        }
    }
    Ok((best, margin))
}

/// `½ d log n` for a mean, a covariance of rank `q` on top of round noise, and `extra` more parameters.
fn price(n: usize, b: usize, q: usize, extra: usize) -> f64 {
    0.5 * (b + q * b - q * q.saturating_sub(1) / 2 + 1 + extra) as f64 * (n as f64).ln()
}

/// The free parameters of a second Gaussian cloud: its share, mean and covariance.
fn beside(b: usize) -> usize {
    1 + b + b * (b + 1) / 2
}

/// The normal law of `u`, in closed form: the best over `q`.
fn gaussian_cloud(moments: &Moments, n: usize) -> f64 {
    let b = moments.variances.len();
    (0..b)
        .map(|q| {
            let (along, across) = moments.variances.split_at(q);
            let round = across.iter().sum::<f64>() / (b - q) as f64;
            let log_det = along.iter().map(|v| v.ln()).sum::<f64>() + (b - q) as f64 * round.ln();
            -0.5 * n as f64 * (b as f64 * (TAU.ln() + 1.0) + log_det) - price(n, b, q, 0)
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

/// A Gaussian cloud that holds a share of the points.
#[derive(Clone)]
struct Cloud {
    share: f64,
    mean: Array1<f64>,
    covariance: Array2<f64>,
}

impl Cloud {
    /// Fitted to points of the given weights. No axis is thinner than `floor`, a variance.
    fn of(points: ArrayView2<'_, f64>, weights: &Array1<f64>, floor: f64) -> Result<Self, String> {
        let total = weights.sum();
        let mean = points.t().dot(weights) / total;
        let centred = &points - &mean;
        let covariance = centred
            .t()
            .dot(&(&centred * &weights.view().insert_axis(Axis(1))))
            / total;
        let (values, axes) = covariance
            .eigh(Side::Lower)
            .map_err(|error| format!("covariance of a cloud: {error}"))?;
        let covariance = (&axes * &values.mapv(|value| value.max(floor))).dot(&axes.t());
        Ok(Self {
            share: total / points.nrows() as f64,
            mean,
            covariance,
        })
    }

    /// The logarithm of share times density at each point.
    fn log_density(&self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>, String> {
        let (distance, log_det) = distances(points, &self.mean, &self.covariance)?;
        let front = self.share.ln() - 0.5 * (points.ncols() as f64 * TAU.ln() + log_det);
        Ok(distance.mapv(|d| front - 0.5 * d))
    }
}

/// The squared distance of each point from `mean` in units of `covariance`, and the logarithm of its determinant.
fn distances(
    points: ArrayView2<'_, f64>,
    mean: &Array1<f64>,
    covariance: &Array2<f64>,
) -> Result<(Array1<f64>, f64), String> {
    let factor = covariance
        .cholesky(Side::Lower)
        .map_err(|error| format!("covariance of a cloud: {error}"))?;
    let centred = &points - mean;
    let solved = factor.solve_mat(&centred.t().to_owned());
    let distance = (&centred * &solved.t()).sum_axis(Axis(1));
    Ok((
        distance,
        2.0 * factor.diag().iter().map(|v| v.ln()).sum::<f64>(),
    ))
}

/// The fewest points that a shape or a cloud of its own may rest on. Without a limit it could shrink to a few points and
/// its likelihood would grow without end.
fn fewest(b: usize) -> f64 {
    (4 * (b + 1)) as f64
}

/// Two Gaussian clouds, each with a mean and a covariance of its own. They start as an inner and an outer half.
fn two_clouds(points: ArrayView2<'_, f64>, moments: &Moments) -> Result<f64, String> {
    let (n, b) = points.dim();
    let half = |scale: f64| Cloud {
        share: 0.5,
        mean: moments.mean.clone(),
        covariance: &moments.covariance * scale,
    };
    let (mut inner, mut outer) = (half(0.5), half(1.5));
    let floor = f64::EPSILON * moments.variances[0];
    let mut last = f64::NEG_INFINITY;
    loop {
        let (one, two) = (inner.log_density(points)?, outer.log_density(points)?);
        let value: f64 = one.iter().zip(&two).map(|(&x, &y)| log_sum(x, y)).sum();
        if value - last < TOLERANCE {
            return Ok(value - price(n, b, b - 1, beside(b)));
        }
        last = value;
        let shares = Array1::from_iter(
            one.iter()
                .zip(&two)
                .map(|(&x, &y)| 1.0 / (1.0 + (y - x).exp())),
        );
        let total = shares.sum();
        if total < fewest(b) || n as f64 - total < fewest(b) {
            return Ok(f64::NEG_INFINITY);
        }
        inner = Cloud::of(points, &shares, floor)?;
        outer = Cloud::of(points, &shares.mapv(|share| 1.0 - share), floor)?;
    }
}

/// `ln(eˣ + eʸ)`.
fn log_sum(x: f64, y: f64) -> f64 {
    x.max(y) + (-(x - y).abs()).exp().ln_1p()
}

/// A Student t with free location, scatter and degrees of freedom `1/k`, `k` in `(0, 2]`.
fn student_cloud(points: ArrayView2<'_, f64>, moments: &Moments) -> Result<f64, String> {
    let (n, b) = points.dim();
    let (rows, dims) = (n as f64, b as f64);
    let mut location = moments.mean.clone();
    let mut scatter = moments.covariance.clone();
    let mut last = f64::NEG_INFINITY;
    loop {
        let (distance, log_det) = distances(points, &location, &scatter)?;
        let likelihood = |log_k: f64| {
            let freedom = (-log_k).exp();
            rows * (ln_gamma(0.5 * (freedom + dims))
                - ln_gamma(0.5 * freedom)
                - 0.5 * dims * (freedom * PI).ln()
                - 0.5 * log_det)
                - 0.5
                    * (freedom + dims)
                    * distance.iter().map(|d| (d / freedom).ln_1p()).sum::<f64>()
        };
        let (log_k, value) = golden_maximum(likelihood, -7.0, 0.7);
        if value - last < TOLERANCE {
            return Ok(value - price(n, b, b - 1, 1));
        }
        last = value;
        let freedom = (-log_k).exp();
        let weights = distance.mapv(|d| (freedom + dims) / (freedom + d));
        location = points.t().dot(&weights) / weights.sum();
        let centred = &points - &location;
        scatter = centred
            .t()
            .dot(&(&centred * &weights.view().insert_axis(Axis(1))))
            / rows;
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
    if at_left > at_right {
        (left, at_left)
    } else {
        (right, at_right)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Law {
    Exponential,
    Ball,
    Sphere,
}

impl Law {
    /// `c` and `A` (row 0 and the other rows) and the noise variance that these points suggest.
    fn start(self, points: ArrayView2<'_, f64>, moments: &Moments, q: usize) -> (Array2<f64>, f64) {
        let (along, across) = moments.variances.split_at(q);
        // A tenth of the shape's own variance as noise, or what its axes leave over.
        let inside = 0.1 * along.iter().sum::<f64>() / q as f64;
        let noise = inside.max(across.iter().sum::<f64>() / across.len().max(1) as f64);
        let mut map = Array2::<f64>::zeros((q + 1, points.ncols()));
        map.row_mut(0).assign(&moments.mean);
        for axis in 0..q {
            let variance = (along[axis] - noise).max(0.01 * along[axis]);
            let length = (variance * q as f64 / self.variance(q)).sqrt();
            map.row_mut(axis + 1)
                .assign(&(&moments.axes.column(axis) * length));
        }
        if self == Self::Exponential {
            // The ray starts one standard deviation before the mean and runs towards the longer tail.
            let along = (&points - &moments.mean).dot(&moments.axes.column(0));
            let tail = along.iter().map(|t| t * t * t).sum::<f64>().signum();
            let step = &map.row(1) * tail;
            map.row_mut(0).scaled_add(-1.0, &step);
            map.row_mut(1).assign(&step);
        }
        (map, noise)
    }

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
                    (0..=count)
                        .map(|i| reach * i as f64 / count as f64)
                        .map(|u| (vec![u], (-u).exp()))
                        .collect()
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
                                    (
                                        [u.as_slice(), &[place]].concat(),
                                        share * half / count as f64,
                                    )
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
            let places = nodes
                .iter()
                .flat_map(|(u, _)| std::iter::once(1.0).chain(u.iter().copied()));
            return (
                Array1::from_iter(places)
                    .into_shape_with_order((nodes.len(), q + 1))
                    .expect("q + 1 numbers a node"),
                nodes
                    .iter()
                    .map(|(_, share)| (share / total).ln())
                    .collect(),
                widen > 1.0,
            );
        }
    }
}

/// `z = c + A u + σ ε` for all the points, fitted from their principal axes, with its `c`, `A` and noise variance.
fn alone(
    points: ArrayView2<'_, f64>,
    moments: &Moments,
    law: Law,
    q: usize,
) -> Result<(Candidate, Array2<f64>, f64), String> {
    let (map, noise) = law.start(points, moments, q);
    trace(points, moments, law, map, noise, None)?
        .ok_or_else(|| "a shape lost its points".to_string())
}

/// The better of [`alone`] and the same with a Gaussian cloud beside it. The likelihood has a maximum with the cloud around
/// the shape and one with the cloud inside it, so there is a start for each.
fn hidden_law(
    points: ArrayView2<'_, f64>,
    moments: &Moments,
    law: Law,
    q: usize,
) -> Result<Candidate, String> {
    let (mut best, map, noise) = alone(points, moments, law, q)?;
    let around = Cloud {
        share: 0.5,
        mean: moments.mean.clone(),
        covariance: moments.covariance.clone(),
    };
    let mut starts = vec![(map, noise, around)];
    let (distance, _) = distances(points, &moments.mean, &moments.covariance)?;
    let mut order: Vec<usize> = (0..distance.len()).collect();
    order.sort_by(|&left, &right| distance[left].total_cmp(&distance[right]));
    let outer = points.select(Axis(0), &order[order.len() / 2..]);
    if let Ok(far) = Moments::of(outer.view()) {
        let mut near = Array1::zeros(distance.len());
        for &row in &order[..order.len() / 2] {
            near[row] = 1.0;
        }
        let (map, noise) = law.start(outer.view(), &far, q);
        starts.push((map, noise, Cloud::of(points, &near, noise)?));
    }
    for (map, noise, cloud) in starts {
        if let Some((fitted, ..)) = trace(points, moments, law, map, noise, Some(cloud))?
            && fitted.score > best.score
        {
            best = fitted;
        }
    }
    Ok(best)
}

/// EM over the nodes of a law, from the given `c` and `A` (the rows of `map`) and noise variance. `None` when too few
/// points are left on the shape or in the cloud beside it.
///
/// EM creeps where a shape shrinks onto noise. So after every two passes it leaps along the path of `c`, `A` and the noise
/// (SQUAREM, Varadhan and Roland 2008), and goes back if that has lowered the likelihood.
fn trace(
    points: ArrayView2<'_, f64>,
    moments: &Moments,
    law: Law,
    mut map: Array2<f64>,
    mut noise: f64,
    mut cloud: Option<Cloud>,
) -> Result<Option<(Candidate, Array2<f64>, f64)>, String> {
    let (n, b) = points.dim();
    let q = map.nrows() - 1;
    let floor = f64::EPSILON * moments.variances[0];
    let mut turned = false;
    loop {
        if q > 1 {
            // A rotation of `u` leaves these laws as they are, so let its axes be those of the shape, longest first.
            let columns = map.slice(s![1.., ..]).to_owned();
            let (_, turn) = columns
                .dot(&columns.t())
                .eigh(Side::Lower)
                .map_err(|error| format!("axes of a shape: {error}"))?;
            map.slice_mut(s![1.., ..])
                .assign(&turn.slice(s![.., ..;-1]).t().dot(&columns));
        }
        let mut spacing: Vec<f64> = map
            .rows()
            .into_iter()
            .skip(1)
            .map(|axis| (noise / axis.dot(&axis)).sqrt().min(1.0))
            .collect();
        if turned || law == Law::Sphere {
            let along_longest = spacing[0];
            spacing.fill(along_longest);
        }
        let (nodes, log_weights, coarse) = law.nodes(&spacing, n);
        let mut last = f64::NEG_INFINITY;
        let mut share;
        let mut path: Vec<(Array2<f64>, f64)> = Vec::new();
        let mut before_leap = None;
        loop {
            let elsewhere = cloud
                .as_ref()
                .map(|cloud| cloud.log_density(points))
                .transpose()?;
            share = 1.0 - cloud.as_ref().map_or(0.0, |cloud| cloud.share);
            let log_weights: Vec<f64> = log_weights.iter().map(|w| w + share.ln()).collect();
            let pass = e_step(
                points,
                nodes.dot(&map).view(),
                &log_weights,
                noise,
                points,
                elsewhere.as_ref(),
            );
            if let Some(back) = before_leap.take()
                && pass.log_likelihood < last
            {
                (map, noise, cloud) = back;
                continue;
            }
            if pass.log_likelihood - last < TOLERANCE {
                last = pass.log_likelihood;
                break;
            }
            last = pass.log_likelihood;
            let on_shape = pass.members.sum();
            if on_shape < fewest(b) || (cloud.is_some() && n as f64 - on_shape < fewest(b)) {
                return Ok(None);
            }
            let cross = nodes.t().dot(&pass.sums);
            map = nodes
                .t()
                .dot(&(&nodes * &pass.counts.view().insert_axis(Axis(1))))
                .cholesky(Side::Lower)
                .map_err(|error| format!("hidden points of a shape: {error}"))?
                .solve_mat(&cross);
            let squares = points
                .rows()
                .into_iter()
                .zip(&pass.members)
                .map(|(z, member)| member * z.dot(&z))
                .sum::<f64>();
            noise = ((squares - (&map * &cross).sum()) / (on_shape * b as f64)).max(floor);
            if cloud.is_some() {
                cloud = Some(Cloud::of(
                    points,
                    &pass.members.mapv(|member| 1.0 - member),
                    noise,
                )?);
            }
            path.push((map.clone(), noise.ln()));
            if let [(map_0, noise_0), (map_1, noise_1), (map_2, noise_2)] = path.as_slice() {
                let (step, noise_step) = (map_1 - map_0, noise_1 - noise_0);
                let (bend, noise_bend) = (map_2 - map_1 - &step, noise_2 - noise_1 - noise_step);
                let length = |map: &Array2<f64>, noise: f64| {
                    (map.iter().map(|v| v * v).sum::<f64>() / moments.variances[0] + noise * noise).sqrt()
                };
                let stretch = length(&step, noise_step) / length(&bend, noise_bend);
                if stretch > 1.0 && stretch.is_finite() {
                    before_leap = Some((map.clone(), noise, cloud.clone()));
                    let square = stretch * stretch;
                    map = map_0 + &(step * (2.0 * stretch)) + &(bend * square);
                    noise = (noise_0 + 2.0 * stretch * noise_step + square * noise_bend).exp().max(floor);
                }
                path.clear();
            }
        }
        // Done when the nodes are as close along every axis as the final noise asks for, or as close as the sample allows.
        let loose = map
            .rows()
            .into_iter()
            .skip(1)
            .zip(&spacing)
            .position(|(axis, step)| (noise / axis.dot(&axis)).sqrt() <= 0.7 * step);
        // The few nodes across a flat disc look like clusters. If the fit has turned it so that they lie along its length,
        // the nodes have to be close in every direction.
        let turns = !turned && loose.is_some_and(|axis| axis > 0);
        turned |= turns;
        if loose.is_none() || (coarse && !turns) {
            let squares: f64 = map.slice(s![1.., ..]).iter().map(|v| v * v).sum();
            let candidate = Candidate {
                kind: law.kind(q),
                count: 1,
                share,
                score: last - price(n, b, q, if cloud.is_some() { beside(b) } else { 0 }),
                size: (squares * law.variance(q) / q as f64).sqrt(),
                noise: noise.sqrt(),
            };
            return Ok(Some((candidate, map, noise)));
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
    /// The part of each point that the centres hold and the cloud beside them does not.
    members: Array1<f64>,
}

/// `elsewhere` is the log density of a cloud beside the centres at each point.
fn e_step(
    points: ArrayView2<'_, f64>,
    centres: ArrayView2<'_, f64>,
    log_weights: &[f64],
    noise: f64,
    carried: ArrayView2<'_, f64>,
    elsewhere: Option<&Array1<f64>>,
) -> Pass {
    let (m, width) = (centres.nrows(), carried.ncols());
    // One axis after the other, so that the loops over the centres run on plain slices.
    let centres: Vec<f64> = centres.t().iter().copied().collect();
    let front = 0.5 * points.ncols() as f64 * (TAU * noise).ln();
    let scale = 0.5 / noise;
    // A share below this part of the largest one is lost in the sum.
    let negligible = f64::EPSILON.ln();
    let parts: Vec<_> = points
        .axis_chunks_iter(Axis(0), CHUNK)
        .into_par_iter()
        .zip(carried.axis_chunks_iter(Axis(0), CHUNK))
        .enumerate()
        .map(|(chunk, (points, carried))| {
            let (mut log_likelihood, mut certainty) = (0.0, 0.0);
            let (mut counts, mut sums) = (vec![0.0; m], vec![0.0; m * width]);
            let mut members = vec![1.0; points.nrows()];
            let mut shares = vec![0.0; m];
            for (row, (point, carry)) in points.rows().into_iter().zip(carried.rows()).enumerate() {
                shares.copy_from_slice(log_weights);
                for (x, centres) in point.iter().zip(centres.chunks_exact(m)) {
                    for (share, centre) in shares.iter_mut().zip(centres) {
                        *share -= scale * (x - centre) * (x - centre);
                    }
                }
                let top = shares.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let (mut total, mut weighted) = (0.0, 0.0);
                for share in &mut shares {
                    let log = *share - top;
                    *share = if log > negligible { log.exp() } else { 0.0 };
                    total += *share;
                    weighted += log * *share;
                }
                let mut density = top + total.ln() - front;
                certainty += weighted / total - total.ln();
                if let Some(elsewhere) = elsewhere {
                    let other = elsewhere[chunk * CHUNK + row];
                    members[row] = 1.0 / (1.0 + (other - density).exp());
                    density = log_sum(density, other);
                }
                log_likelihood += density;
                let part = members[row] / total;
                for (count, share) in counts.iter_mut().zip(&shares) {
                    *count += part * share;
                }
                for (sums, x) in sums.chunks_exact_mut(m).zip(carry) {
                    for (sum, share) in sums.iter_mut().zip(&shares) {
                        *sum += part * x * share;
                    }
                }
            }
            (
                log_likelihood,
                certainty,
                Array1::from(counts),
                Array1::from(sums),
                members,
            )
        })
        .collect();
    let mut all = Pass {
        log_likelihood: 0.0,
        certainty: 0.0,
        counts: Array1::zeros(m),
        sums: Array2::zeros((0, width)),
        members: parts
            .iter()
            .flat_map(|part| part.4.iter().copied())
            .collect(),
    };
    let mut sums = Array1::<f64>::zeros(m * width);
    for (log_likelihood, certainty, counts, part, _) in &parts {
        all.log_likelihood += log_likelihood;
        all.certainty += certainty;
        all.counts += counts;
        sums += part;
    }
    all.sums = Array2::from_shape_fn((m, width), |(centre, axis)| sums[axis * m + centre]);
    all
}

/// A mixture of Gaussians of one covariance, in coordinates in which that covariance is the identity.
#[derive(Clone)]
struct Mixture {
    points: Array2<f64>,
    /// Of the covariance, in the coordinates the points came in.
    log_det: f64,
    centres: Array2<f64>,
    weights: Vec<f64>,
}

impl Mixture {
    fn log_weights(&self) -> Vec<f64> {
        self.weights
            .iter()
            .map(|w| w.max(f64::MIN_POSITIVE).ln())
            .collect()
    }

    /// EM to a maximum of the likelihood, which is returned. `None` when the components have shrunk to points.
    fn fit(&mut self) -> Result<Option<f64>, String> {
        let n = self.points.nrows() as f64;
        let mut last = f64::NEG_INFINITY;
        loop {
            let points = self.points.view();
            let pass = e_step(
                points,
                self.centres.view(),
                &self.log_weights(),
                1.0,
                points,
                None,
            );
            let value = pass.log_likelihood - 0.5 * n * self.log_det;
            if value - last < TOLERANCE {
                return Ok(Some(value));
            }
            last = value;
            let counts = pass.counts.mapv(|count| count.max(f64::MIN_POSITIVE));
            self.weights = (&counts / n).to_vec();
            self.centres = &pass.sums / &counts.view().insert_axis(Axis(1));
            let within = (points.t().dot(&points) - self.centres.t().dot(&pass.sums)) / n;
            let (values, axes) = within
                .eigh(Side::Lower)
                .map_err(|error| format!("covariance of clusters: {error}"))?;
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

/// The score of the density that is left when the gaps between the centres of a mixture are filled: uniform along each edge
/// of the shortest tree that joins them, with free weights of the edges and the noise of the mixture.
fn joined(mixture: &Mixture) -> f64 {
    let (n, b) = mixture.points.dim();
    let k = mixture.centres.nrows();
    let length = |i: usize, j: usize| {
        let step = &mixture.centres.row(i) - &mixture.centres.row(j);
        step.dot(&step).sqrt()
    };
    // The nearest centre in the tree of each centre outside (Prim). Lengths are in units of the noise, and nodes one unit
    // apart stand for a uniform law.
    let mut nearest: Vec<(usize, f64)> = (0..k).map(|j| (0, length(0, j))).collect();
    let mut outside: Vec<usize> = (1..k).collect();
    let (mut nodes, mut edges) = (Vec::new(), Vec::new());
    while let Some(at) = (0..outside.len())
        .min_by(|&x, &y| nearest[outside[x]].1.total_cmp(&nearest[outside[y]].1))
    {
        let next = outside.swap_remove(at);
        let (from, far) = nearest[next];
        let steps = far.ceil().max(1.0) as usize;
        for step in 0..=steps {
            let part = step as f64 / steps as f64;
            nodes.extend((0..b).map(|axis| {
                (1.0 - part) * mixture.centres[[from, axis]] + part * mixture.centres[[next, axis]]
            }));
        }
        edges.push(steps + 1);
        for &j in &outside {
            let far = length(next, j);
            if far < nearest[j].1 {
                nearest[j] = (next, far);
            }
        }
    }
    let nodes = Array2::from_shape_fn((nodes.len() / b, b), |(node, axis)| nodes[node * b + axis]);
    let mut shares = vec![1.0 / edges.len() as f64; edges.len()];
    let mut last = f64::NEG_INFINITY;
    loop {
        let log_weights: Vec<f64> = edges
            .iter()
            .zip(&shares)
            .flat_map(|(&count, share)| {
                let log_weight = (share / count as f64).max(f64::MIN_POSITIVE).ln();
                std::iter::repeat_n(log_weight, count)
            })
            .collect();
        let points = mixture.points.view();
        let pass = e_step(points, nodes.view(), &log_weights, 1.0, points, None);
        if pass.log_likelihood - last < TOLERANCE {
            let value = pass.log_likelihood - 0.5 * n as f64 * mixture.log_det;
            return value - price(n, b, b - 1, (k - 1) * (b + 1) - 1);
        }
        last = pass.log_likelihood;
        let mut first = 0;
        for (share, &count) in shares.iter_mut().zip(&edges) {
            *share = pass.counts.slice(s![first..first + count]).sum() / n as f64;
            first += count;
        }
    }
}

/// The best score of a mixture of two or more components as a density, the best one as clusters, and the score of the
/// centres of that one [`joined`] up.
///
/// Each number of components starts from the fit with one fewer. The component is split whose points lose the most
/// likelihood along its longest axis by sharing a covariance with the others. If that split does not improve the density, its
/// other axes are tried: components of one form are their own shared covariance and equally long in every direction. For
/// the same reason a single component is always split along each principal axis of the points. The search ends when two
/// more components in a row have not improved the density.
fn mixtures(
    points: ArrayView2<'_, f64>,
    moments: &Moments,
) -> Result<(f64, Candidate, f64), String> {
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
    let mut clusters = Candidate {
        kind: ShapeKind::Clusters,
        count: 1,
        share: 1.0,
        score: f64::NEG_INFINITY,
        size: 0.0,
        noise: 0.0,
    };
    let mut chosen: Option<Mixture> = None;
    let mut failures = 0;
    while failures < 2 && 2 * (current.weights.len() + 2) * (b + 1) < n {
        let k = current.weights.len() + 1;
        let products = Array2::from_shape_fn((n, b * b), |(row, at)| {
            current.points[[row, at / b]] * current.points[[row, at % b]]
        });
        let pass = e_step(
            current.points.view(),
            current.centres.view(),
            &current.log_weights(),
            1.0,
            products.view(),
            None,
        );
        let cost = price(n, b, b - 1, (k - 1) * (b + 1));
        let mut best: Option<(f64, Mixture)> = None;
        let mut splits: Vec<(usize, Array1<f64>)> = Vec::new();
        let mut most = f64::NEG_INFINITY;
        for split in 0..k - 1 {
            let centre = current.centres.row(split);
            let scatter = Array2::from_shape_fn((b, b), |(i, j)| {
                pass.sums[[split, i * b + j]] / pass.counts[split] - centre[i] * centre[j]
            });
            let (values, axes) = scatter
                .eigh(Side::Lower)
                .map_err(|error| format!("axes of a cluster: {error}"))?;
            // Twice the likelihood that these points gain with a variance of their own on this axis instead of 1.
            let longest = values[b - 1].max(f64::MIN_POSITIVE);
            let loss = pass.counts[split] * (longest - 1.0 - longest.ln()) * (longest - 1.0).signum();
            if loss > most {
                most = loss;
                splits = (0..b)
                    .rev()
                    .map(|axis| {
                        let step = &axes.column(axis) * values[axis].max(0.0).sqrt();
                        (split, step)
                    })
                    .collect();
            }
        }
        if k == 2 {
            splits = Array2::<f64>::eye(b)
                .rows()
                .into_iter()
                .map(|axis| (0, axis.to_owned()))
                .collect();
        }
        for (split, step) in splits {
            let centre = current.centres.row(split).to_owned();
            let mut centres = concatenate![
                Axis(0),
                current.centres,
                (&centre + &step).insert_axis(Axis(0))
            ];
            centres.row_mut(split).assign(&(&centre - &step));
            let mut weights = current.weights.clone();
            weights[split] *= 0.5;
            weights.push(weights[split]);
            let mut trial = Mixture {
                points: current.points.clone(),
                log_det: current.log_det,
                centres,
                weights,
            };
            if let Some(value) = trial.fit()?
                && best.as_ref().is_none_or(|(other, _)| value > *other)
            {
                best = Some((value, trial));
                if k > 2 && value - cost > density {
                    break;
                }
            }
        }
        let Some((value, fitted)) = best else { break };
        current = fitted;
        let score = value - cost;
        failures = if score > density { 0 } else { failures + 1 };
        density = density.max(score);
        let pass = e_step(
            current.points.view(),
            current.centres.view(),
            &current.log_weights(),
            1.0,
            centred.view(),
            None,
        );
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
            chosen = Some(current.clone());
        }
    }
    let joined = chosen.as_ref().map_or(f64::INFINITY, joined);
    Ok((density, clusters, joined))
}

#[cfg(test)]
mod tests;
