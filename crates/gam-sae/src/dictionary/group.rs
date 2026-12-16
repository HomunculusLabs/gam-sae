//! Blocks from single atoms.
//!
//! The atoms of one block hold one feature together, so a row that has the feature uses
//! all of them. Fitting blocks from the start gets stuck instead: a block that begins
//! with directions of two features keeps them, since either is better than none.

use super::decoder::Uses;
use super::{Codes, EMPTY};
use rayon::prelude::*;

/// An order of the atoms in which every `b` in a row make one block.
///
/// Two atoms are as alike as the sizes of their codes: the cosine between these, over
/// all rows. The atom that is most like its `b - 1` closest free partners makes a block
/// with them, then the next one, until none is free.
pub(super) fn group(codes: &Codes, atoms: usize, b: usize) -> Vec<usize> {
    let active = codes.support.ncols();
    let uses = Uses::of(codes.support.view(), atoms);
    let size = |slot: usize| f64::from(codes.values[[slot / active, slot % active]].abs());
    let lengths: Vec<f64> = (0..atoms)
        .into_par_iter()
        .map(|atom| {
            let slots = uses.block(atom).iter();
            slots.map(|&slot| size(slot).powi(2)).sum::<f64>().sqrt()
        })
        .collect();
    let mut free = vec![true; atoms];
    let mut order = Vec::with_capacity(atoms);
    loop {
        let mut blocks: Vec<(f64, Vec<usize>)> = (0..atoms)
            .into_par_iter()
            .filter(|&atom| free[atom])
            .map_init(
                || vec![0.0f64; atoms],
                |together, atom| {
                    let mut met = Vec::new();
                    for &slot in uses.block(atom) {
                        let first = slot / active * active;
                        let row = codes.support.row(slot / active);
                        for (own, &other) in row.iter().enumerate() {
                            if other == EMPTY {
                                break;
                            }
                            let other = other as usize;
                            let product = size(slot) * size(first + own);
                            if other != atom && free[other] && product > 0.0 {
                                if together[other] == 0.0 {
                                    met.push(other);
                                }
                                together[other] += product;
                            }
                        }
                    }
                    let mut partners: Vec<(f64, usize)> = met
                        .iter()
                        .map(|&other| (together[other] / (lengths[atom] * lengths[other]), other))
                        .collect();
                    met.iter().for_each(|&other| together[other] = 0.0);
                    partners.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
                    partners.truncate(b - 1);
                    let alike: f64 = partners.iter().map(|partner| partner.0).sum();
                    let partners = partners.into_iter().map(|partner| partner.1);
                    let block: Vec<usize> = [atom].into_iter().chain(partners).collect();
                    (alike, block)
                },
            )
            .collect();
        blocks.par_sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        let before = order.len();
        for (_, block) in blocks {
            if block.len() == b && block.iter().all(|&atom| free[atom]) {
                block.iter().for_each(|&atom| free[atom] = false);
                order.extend(block);
            }
        }
        if order.len() == before {
            // The atoms that are left have too few partners among each other.
            order.extend((0..atoms).filter(|&atom| free[atom]));
            return order;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::utils::splitmix64;
    use ndarray::Array2;

    /// Rows use whole triples, and one more atom at random. The last three atoms are
    /// never used.
    #[test]
    fn atoms_that_rows_use_together_make_a_block() {
        let (rows, triples) = (600, 7);
        let block = |atom: usize| atom * 5 % (3 * triples) / 3;
        let mut state = 9;
        let mut support = Array2::from_elem((rows, 5), EMPTY);
        let mut values = Array2::zeros((rows, 5));
        for row in 0..rows {
            let mut atoms: Vec<usize> = (0..3 * triples)
                .filter(|&atom| block(atom) == row % triples)
                .collect();
            let other = splitmix64(&mut state) as usize % (3 * triples);
            if !atoms.contains(&other) {
                atoms.push(other);
            }
            for (slot, atom) in atoms.into_iter().enumerate() {
                support[[row, slot]] = atom as u32;
                values[[row, slot]] = (splitmix64(&mut state) % 8) as f32 - 3.5;
            }
        }
        let order = group(&Codes { support, values }, 3 * triples + 3, 3);
        let mut all = order.clone();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..3 * triples + 3));
        for made in order[..3 * triples].chunks(3) {
            assert!(
                made.iter().all(|&atom| block(atom) == block(made[0])),
                "{made:?}"
            );
        }
    }
}
