use super::super::{ShapeKind, gaussian};
use super::*;
use ndarray::Axis;
use std::f64::consts::TAU;

fn uniform(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Random planes, two orthonormal rows each.
fn planes(total: usize, width: usize, state: &mut u64) -> Array2<f32> {
    let mut atoms = gaussian(2 * total, width, state).unwrap();
    for g in 0..total {
        let first = atoms.row(2 * g).to_owned() / atoms.row(2 * g).dot(&atoms.row(2 * g)).sqrt();
        let second = &atoms.row(2 * g + 1) - &(&first * first.dot(&atoms.row(2 * g + 1)));
        atoms.row_mut(2 * g).assign(&first);
        atoms
            .row_mut(2 * g + 1)
            .assign(&(&second / second.dot(&second).sqrt()));
    }
    atoms.mapv(|v| v as f32)
}

/// Orthogonal matching pursuit: each row's blocks, with codes of one, since only the choice matters.
fn pursue(
    rows: &Array2<f32>,
    atoms: &Array2<f32>,
    active: usize,
) -> (Array2<u32>, ndarray::Array3<f32>) {
    let mut blocks = Array2::zeros((rows.nrows(), active));
    for (row, mut picked) in rows.rows().into_iter().zip(blocks.rows_mut()) {
        let mut chosen: Vec<usize> = Vec::new();
        let mut rest = row.to_owned();
        for slot in 0..active {
            let reach = atoms.dot(&rest);
            let energy = |g: usize| reach[2 * g].powi(2) + reach[2 * g + 1].powi(2);
            let free = (0..atoms.nrows() / 2).filter(|g| !chosen.contains(&(2 * g)));
            let best = free
                .max_by(|&g, &h| energy(g).total_cmp(&energy(h)))
                .unwrap();
            picked[slot] = best as u32;
            chosen.extend([2 * best, 2 * best + 1]);
            let used = atoms.select(Axis(0), &chosen).mapv(f64::from);
            let target = used.dot(&row.mapv(f64::from)).insert_axis(Axis(1));
            let solution = used
                .dot(&used.t())
                .cholesky(Side::Lower)
                .unwrap()
                .solve_mat(&target);
            rest = &row
                - &used
                    .t()
                    .dot(&solution)
                    .remove_axis(Axis(1))
                    .mapv(|v| v as f32);
        }
    }
    let values = ndarray::Array3::ones((rows.nrows(), active, 2));
    (blocks, values)
}

#[test]
fn codes_of_noise_get_back_the_law_they_have_without_selection() {
    let (n, width, total) = (8000, 16, 24);
    let mut state = 21;
    let atoms = planes(total, width, &mut state);
    let mut rows = gaussian(n, width, &mut state).unwrap();
    for (at, mut column) in rows.columns_mut().into_iter().enumerate() {
        column /= (1.0 + at as f64).sqrt();
    }
    let (rows, mean) = (
        rows.mapv(|v| v as f32 + 2.0),
        Array1::from_elem(width, 2.0_f32),
    );
    for active in [1, 2, 4] {
        let (blocks, values) = pursue(&(&rows - &mean), &atoms, active);
        let codes = without_selection(
            rows.view(),
            mean.view(),
            atoms.view(),
            blocks.view(),
            values.view(),
        )
        .unwrap();
        let mut deciles = [0; 10];
        for code in codes.iter().flatten() {
            deciles[((-code.excess).exp() * 10.0).min(9.0) as usize] += 1;
        }
        let count: i32 = deciles.iter().sum();
        assert!(
            count as usize > n * active * 99 / 100,
            "{count} codes with {active} active"
        );
        for share in deciles.map(|decile| f64::from(decile) / f64::from(count)) {
            assert!((share - 0.1).abs() < 0.015, "{active} active: {deciles:?}");
        }
    }
}

#[test]
fn only_a_planted_block_has_a_shape() {
    let (n, width, total) = (6000, 16, 12);
    let mut state = 22;
    let atoms = planes(total, width, &mut state);
    let mean = Array1::from_elem(width, 2.0_f32);
    let mut rows = gaussian(n, width, &mut state).unwrap().mapv(|v| v as f32);
    for mut row in rows.rows_mut().into_iter().step_by(10) {
        let (sin, cos) = (TAU * uniform(&mut state)).sin_cos();
        row.scaled_add(8.0 * cos as f32, &atoms.row(0));
        row.scaled_add(8.0 * sin as f32, &atoms.row(1));
    }
    let (blocks, values) = pursue(&rows, &atoms, 1);
    let rows = rows + &mean;
    let shapes = block_shapes(
        rows.view(),
        mean.view(),
        atoms.view(),
        blocks.view(),
        values.view(),
        0.01,
        0,
    )
    .unwrap();
    let kinds: Vec<ShapeKind> = shapes
        .iter()
        .map(|shape| shape.as_ref().unwrap().kind)
        .collect();
    assert_eq!(kinds[0], ShapeKind::Ring, "{:?}", shapes[0]);
    // Of eleven planes of noise, two or more get a shape in one run of 190.
    assert!(
        kinds[1..]
            .iter()
            .filter(|&&kind| kind != ShapeKind::None)
            .count()
            < 2,
        "{shapes:?}"
    );
}
