use super::*;

const RATE: f64 = 0.05;

fn uniform(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1_u64 << 53) as f64
}

/// `n` points of a shape of radius or half-length 1 in `b` columns, with noise `noise`.
fn planted(kind: ShapeKind, n: usize, b: usize, noise: f64, seed: u64) -> Array2<f64> {
    let mut state = seed;
    let mut points = gaussian(n, b, &mut state).unwrap() * noise;
    for mut point in points.rows_mut() {
        let u = uniform(&mut state);
        match kind {
            ShapeKind::None => {}
            ShapeKind::Ray => point[0] -= (1.0 - u).ln(),
            ShapeKind::Line => point[0] += 2.0 * u - 1.0,
            ShapeKind::Ring => {
                point[0] += (TAU * u).cos();
                point[1] += (TAU * u).sin();
            }
            ShapeKind::Sphere => {
                let height = 2.0 * uniform(&mut state) - 1.0;
                let radius = (1.0 - height * height).sqrt();
                point[0] += radius * (TAU * u).cos();
                point[1] += radius * (TAU * u).sin();
                point[2] += height;
            }
            ShapeKind::Clusters => point[0] += if u < 0.5 { -1.0 } else { 1.0 },
        }
    }
    points
}

#[test]
fn each_shape_is_named_with_its_size_and_noise() {
    for (kind, b, count, size) in [
        (ShapeKind::Ray, 2, 1, 1.0),
        (ShapeKind::Line, 2, 1, (1.0_f64 / 3.0).sqrt()),
        (ShapeKind::Ring, 2, 1, 1.0),
        (ShapeKind::Sphere, 3, 1, 1.0),
        (ShapeKind::Clusters, 2, 2, 1.0),
    ] {
        let shape = shape_of(planted(kind, 400, b, 0.15, 5).view(), RATE, 0).unwrap();
        assert_eq!((shape.kind, shape.count), (kind, count), "{shape:?}");
        assert!(shape.share > 0.9, "{shape:?}");
        assert!((shape.size - size).abs() < 0.12 * size, "{shape:?}");
        assert!((shape.noise - 0.15).abs() < 0.03, "{shape:?}");
        assert!(shape.gain > 0.0 && shape.p_value == RATE, "{shape:?}");
    }
}

#[test]
fn a_shape_is_the_same_after_a_turn_a_shift_and_a_change_of_scale() {
    let points = planted(ShapeKind::Ring, 300, 2, 0.2, 9);
    let (sin, cos) = 0.7_f64.sin_cos();
    let moved = points.dot(&ndarray::array![
        [30.0 * cos, 30.0 * sin],
        [-30.0 * sin, 30.0 * cos]
    ]) + 500.0;
    let (one, other) = (
        shape_of(points.view(), RATE, 0).unwrap(),
        shape_of(moved.view(), RATE, 0).unwrap(),
    );
    assert_eq!(one.kind, other.kind);
    assert!((one.gain - other.gain).abs() < 1e-3, "{one:?} {other:?}");
    assert!(
        (30.0 * one.size - other.size).abs() < 0.03 * other.size,
        "{one:?} {other:?}"
    );
}

#[test]
fn a_shape_is_found_beside_a_cloud() {
    // 250 points on the shape, 250 in a wide cloud around its centre.
    for kind in [ShapeKind::Ring, ShapeKind::Ray] {
        let on = planted(kind, 250, 2, 0.1, 31);
        let off = planted(ShapeKind::None, 250, 2, 0.5, 32);
        let shape = shape_of(concatenate![Axis(0), on, off].view(), RATE, 0).unwrap();
        assert_eq!(shape.kind, kind, "{shape:?}");
        assert!((shape.share - 0.5).abs() < 0.1, "{shape:?}");
        assert!((shape.size - 1.0).abs() < 0.15, "{shape:?}");
    }
}

#[test]
fn two_separate_clusters_are_found_on_every_draw() {
    for noise in [0.1, 0.3] {
        for n in [100, 500] {
            for seed in 0..10 {
                let points = planted(ShapeKind::Clusters, n, 2, noise, 1000 + seed);
                let shape = shape_of(points.view(), RATE, seed).unwrap();
                let found = (shape.kind, shape.count);
                assert_eq!(found, (ShapeKind::Clusters, 2), "noise {noise}, {n} points, seed {seed}: {shape:?}");
            }
        }
    }
}

#[test]
fn clusters_are_counted() {
    // Corners of a square, where every pair looks like one long cluster, and clusters of very different sizes in a row.
    let square = |i: usize| [(i % 2) as f64, (i / 2 % 2) as f64];
    let row = |i: usize| [[0.0, 1.0, 2.0, 4.0, 8.0][[0, 0, 0, 0, 1, 1, 2, 2, 3, 4][i % 10]], 0.0];
    let places: [(usize, &dyn Fn(usize) -> [f64; 2]); 2] = [(4, &square), (5, &row)];
    for (count, place) in places {
        for seed in 0..5 {
            let mut points = planted(ShapeKind::None, 600, 2, 0.12, 2000 + seed);
            for (i, mut point) in points.rows_mut().into_iter().enumerate() {
                let [x, y] = place(i);
                point[0] += x;
                point[1] += y;
            }
            let shape = shape_of(points.view(), RATE, seed).unwrap();
            let found = (shape.kind, shape.count);
            assert_eq!(found, (ShapeKind::Clusters, count), "seed {seed}: {shape:?}");
        }
    }
}

#[test]
fn a_bent_cloud_is_not_cut_into_clusters() {
    // An arc of a circle, thinning out to both ends.
    for n in [100, 500] {
        for seed in 0..10 {
            let mut points = planted(ShapeKind::None, n, 2, 0.15, 3000 + seed);
            let angles = gaussian(n, 1, &mut (4000 + seed)).unwrap() * 0.8;
            for (mut point, angle) in points.rows_mut().into_iter().zip(&angles) {
                point[0] += angle.cos();
                point[1] += angle.sin();
            }
            let shape = shape_of(points.view(), RATE, seed).unwrap();
            assert_ne!(shape.kind, ShapeKind::Clusters, "{n} points, seed {seed}: {shape:?}");
        }
    }
}

#[test]
fn a_ring_is_found_around_a_tight_cloud() {
    // More than half of the points lie in a blob at the centre, as narrow as the noise of the ring.
    let on = planted(ShapeKind::Ring, 600, 2, 0.15, 33);
    let off = planted(ShapeKind::None, 700, 2, 0.15, 34);
    let shape = shape_of(concatenate![Axis(0), on, off].view(), RATE, 0).unwrap();
    assert_eq!(shape.kind, ShapeKind::Ring, "{shape:?}");
    assert!((shape.share - 600.0 / 1300.0).abs() < 0.03, "{shape:?}");
    assert!((shape.size - 1.0).abs() < 0.05, "{shape:?}");
}

#[test]
fn a_gaussian_cloud_is_given_a_shape_no_more_often_than_asked() {
    // Beyond 13 of 120 a true rate of 5 % would go in one run of 200.
    for ratio in [1.0, 0.5] {
        let named: Vec<Shape> = (0..120)
            .map(|draw| {
                let mut points = planted(ShapeKind::None, 200, 2, 1.0, 1000 + draw);
                points.column_mut(1).mapv_inplace(|value| value * ratio);
                shape_of(points.view(), RATE, draw).unwrap()
            })
            .filter(|shape| shape.kind != ShapeKind::None)
            .collect();
        assert!(named.len() <= 13, "axis ratio {ratio}: {named:?}");
    }
}

#[test]
fn a_filled_disc_and_heavy_tails_are_no_shape() {
    let mut state = 3;
    let mut disc = planted(ShapeKind::Ring, 500, 2, 0.0, 11);
    let mut tails = gaussian(500, 2, &mut state).unwrap();
    for (mut point, mut tail) in disc.rows_mut().into_iter().zip(tails.rows_mut()) {
        point *= uniform(&mut state).sqrt();
        // Student t with 2 degrees of freedom.
        tail /= (-(1.0 - uniform(&mut state)).ln()).sqrt();
    }
    let noise = gaussian(500, 2, &mut state).unwrap() * 0.1;
    for points in [disc + noise, tails] {
        let shape = shape_of(points.view(), RATE, 0).unwrap();
        assert_eq!(shape.kind, ShapeKind::None, "{shape:?}");
        assert_eq!((shape.count, shape.share, shape.size), (1, 0.0, 0.0));
    }
}

#[test]
fn the_nodes_have_the_moments_of_their_law() {
    let moment = |law: Law, spacing: &[f64], axis: usize, power: i32| {
        let (nodes, log_weights, coarse) = law.nodes(spacing, 1 << 20);
        assert!(!coarse && (log_weights.iter().map(|w| w.exp()).sum::<f64>() - 1.0).abs() < 1e-9);
        (0..nodes.nrows())
            .map(|i| log_weights[i].exp() * nodes[[i, axis]].powi(power))
            .sum::<f64>()
    };
    // The first axis of a disc or a ball, also when the others are too short to be resolved.
    for spacing in [[0.02, 0.02, 0.1], [0.02, 1.0, 1.0]] {
        for (law, q, square, fourth) in [
            (Law::Ball, 1, 1.0 / 3.0, 1.0 / 5.0),
            (Law::Ball, 2, 1.0 / 4.0, 1.0 / 8.0),
            (Law::Ball, 3, 1.0 / 5.0, 3.0 / 35.0),
            (Law::Sphere, 2, 1.0 / 2.0, 3.0 / 8.0),
            (Law::Sphere, 3, 1.0 / 3.0, 1.0 / 5.0),
        ] {
            assert!(
                (moment(law, &spacing[..q], 1, 2) - square).abs() < 1e-3,
                "{law:?} {q} {spacing:?}"
            );
            assert!(
                (moment(law, &spacing[..q], 1, 4) - fourth).abs() < 1e-3,
                "{law:?} {q} {spacing:?}"
            );
        }
    }
    assert!((moment(Law::Exponential, &[0.02], 1, 1) - 1.0).abs() < 0.02);
}

#[test]
fn a_line_stands_out_from_a_flat_disc() {
    // The shadow of a disc on a line is a half circle. Uniform points are 0.03 nats each away from that.
    let shape = shape_of(planted(ShapeKind::Line, 1000, 2, 0.1, 7).view(), RATE, 0).unwrap();
    assert_eq!(shape.kind, ShapeKind::Line);
    assert!(shape.gain > 0.015, "{shape:?}");
}

#[test]
fn what_cannot_be_judged_is_refused() {
    let points = planted(ShapeKind::Ring, 50, 2, 0.1, 1);
    let refused = |points: ArrayView2<'_, f64>, rate: f64| shape_of(points, rate, 0).unwrap_err();
    assert!(refused(points.slice(s![..11, ..]), RATE).contains("4 rows"));
    assert!(refused(points.slice(s![.., ..1]), RATE).contains("2 columns"));
    assert!(refused(points.view(), 0.0).contains("false positive rate"));
    let mut broken = points.clone();
    broken[[3, 1]] = f64::NAN;
    assert!(refused(broken.view(), RATE).contains("finite"));
    broken.column_mut(1).fill(2.0);
    assert!(refused(broken.view(), RATE).contains("fewer dimensions"));
}
