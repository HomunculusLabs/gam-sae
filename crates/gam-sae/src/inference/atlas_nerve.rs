use crate::manifold::{AtlasOrientability, BettiSignature, GraphCompressionKind};

use std::collections::{BTreeSet, HashMap};

/// Which side of the chart-count sampling diagnostic the diagram sits on.
///
/// This says only whether the observed support count is at least the number of
/// charts.  It is useful for spotting an obviously under-sampled atlas, but is
/// neither a contractibility test nor a Nerve-theorem premise, and nothing here
/// establishes the good-cover precondition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtlasCoveringSide {
    BelowCoveringNumber,
    AtOrAboveCoveringNumber,
}

impl AtlasCoveringSide {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BelowCoveringNumber => "below_covering_number",
            Self::AtOrAboveCoveringNumber => "at_or_above_covering_number",
        }
    }
}

/// The closed-form classification of compact surfaces, read off the exact
/// `GF(2)` homology of the full nerve plus the orientation class.
///
/// `(χ, orientability, boundary)` is a COMPLETE invariant of a compact surface,
/// so this is a table lookup on measured invariants — not a search over a
/// candidate menu. It is the single surface table in the crate, and the observed
/// local-chart stack reaches it through `manifold::atlas_topology`.
///
/// It deliberately does NOT cover the one-manifolds. A circle and a cylinder are
/// homotopy equivalent, hence share `(b₀, b₁, b₂, χ) = (1, 1, 0, 0)` with a
/// trivial orientation class: the nerve alone cannot separate them, and only the
/// LOCAL CHART RANK `d` can. Callers that know `d` dispatch on it before
/// consulting this table.
pub(crate) fn surface_from_invariants(
    betti: BettiSignature,
    euler_characteristic: i128,
    orientability: AtlasOrientability,
) -> Option<(GraphCompressionKind, &'static str)> {
    match (
        betti.b0,
        betti.b1,
        betti.b2,
        euler_characteristic,
        orientability,
    ) {
        (1, 2, Some(1), 0, AtlasOrientability::Orientable) => {
            Some((GraphCompressionKind::Torus, "torus"))
        }
        (1, 1, Some(0), 0, AtlasOrientability::Orientable) => {
            Some((GraphCompressionKind::Cylinder, "cylinder"))
        }
        (1, 0, Some(1), 2, AtlasOrientability::Orientable) => {
            Some((GraphCompressionKind::Sphere, "sphere"))
        }
        // A contractible bounded surface: orientable, no handle (b₁ = 0), no
        // closed 2-cycle (b₂ = 0), χ = 1. This is the sheet a swiss roll glues to
        // — distinguished from the sphere purely by χ (1 vs 2) and the absent
        // b₂, exactly the robust simply-connected discriminant the geometry
        // review endorsed (#2280).
        (1, 0, Some(0), 1, AtlasOrientability::Orientable) => {
            Some((GraphCompressionKind::Disk, "disk"))
        }
        // The Möbius strip: the non-orientable counterpart of the cylinder (same
        // F₂ homology b₁ = 1, b₂ = 0, χ = 0), separated ONLY by the certified
        // orientation cocycle — the half-twist read as a discrete sign, the
        // orientability review's reliable core (#2280).
        (1, 1, Some(0), 0, AtlasOrientability::NonOrientable) => {
            Some((GraphCompressionKind::MobiusStrip, "mobius_strip"))
        }
        (1, 1, Some(1), 1, AtlasOrientability::NonOrientable) => {
            Some((GraphCompressionKind::ProjectivePlane, "projective_plane"))
        }
        (1, 2, Some(1), 0, AtlasOrientability::NonOrientable) => {
            Some((GraphCompressionKind::KleinBottle, "klein_bottle"))
        }
        _ => None,
    }
}

fn xor_sorted(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut i = 0usize;
    let mut j = 0usize;
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i] < b[j]) {
            out.push(a[i]);
            i += 1;
        } else if i == a.len() || b[j] < a[i] {
            out.push(b[j]);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    out
}

fn gf2_rank(columns: Vec<Vec<usize>>) -> usize {
    let mut pivots: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut rank = 0usize;
    for mut col in columns {
        col.sort_unstable();
        while let Some(&pivot) = col.last() {
            if let Some(existing) = pivots.get(&pivot) {
                col = xor_sorted(&col, existing);
            } else {
                pivots.insert(pivot, col);
                rank += 1;
                break;
            }
        }
    }
    rank
}

fn boundary_rank(lower: &[Vec<usize>], upper: &[Vec<usize>]) -> usize {
    if lower.is_empty() || upper.is_empty() {
        return 0;
    }
    let mut lower_index = HashMap::with_capacity(lower.len());
    for (idx, simplex) in lower.iter().enumerate() {
        lower_index.insert(simplex.clone(), idx);
    }
    let mut columns = Vec::with_capacity(upper.len());
    for simplex in upper {
        let mut column = Vec::with_capacity(simplex.len());
        for drop in 0..simplex.len() {
            let mut face = Vec::with_capacity(simplex.len() - 1);
            for (pos, &vertex) in simplex.iter().enumerate() {
                if pos != drop {
                    face.push(vertex);
                }
            }
            if let Some(&row) = lower_index.get(&face) {
                column.push(row);
            }
        }
        columns.push(column);
    }
    gf2_rank(columns)
}

/// Exact `GF(2)` Betti numbers `b0, b1, b2` of the retained low-dimensional
/// skeleton, from the ranks of the three boundary matrices.
pub(crate) fn compute_betti(
    vertices: &[Vec<usize>],
    edges: &[Vec<usize>],
    triangles: &[Vec<usize>],
    tetrahedra: &[Vec<usize>],
) -> BettiSignature {
    let rank_d1 = boundary_rank(vertices, edges);
    let rank_d2 = boundary_rank(edges, triangles);
    let rank_d3 = boundary_rank(triangles, tetrahedra);
    let b0 = vertices.len().saturating_sub(rank_d1);
    let b1 = edges.len().saturating_sub(rank_d1 + rank_d2);
    let b2 = triangles.len().saturating_sub(rank_d2 + rank_d3);
    BettiSignature {
        b0,
        b1,
        b2: Some(b2),
    }
}

/// Streamed inventory of an enumerated nerve: exact counts and alternating sum
/// at every cardinality, with the boundary-matrix inputs retained only through
/// dimension three (the homology this stack reads).
#[derive(Debug)]
pub(crate) struct SimplexInventory {
    pub(crate) counts: Vec<usize>,
    pub(crate) vertices: Vec<Vec<usize>>,
    pub(crate) edges: Vec<Vec<usize>>,
    pub(crate) triangles: Vec<Vec<usize>>,
    pub(crate) tetrahedra: Vec<Vec<usize>>,
    pub(crate) euler_characteristic: i128,
}

fn record_simplex(simplex: &[usize], inventory: &mut SimplexInventory) -> Result<(), String> {
    let cardinality = simplex.len();
    inventory.counts[cardinality - 1] = inventory.counts[cardinality - 1]
        .checked_add(1)
        .ok_or_else(|| "atlas nerve simplex count overflowed usize".to_string())?;
    let count = i128::try_from(inventory.counts[cardinality - 1])
        .map_err(|_| "atlas nerve simplex count overflowed i128".to_string())?;
    let previous = count - 1;
    inventory.euler_characteristic = if cardinality % 2 == 1 {
        inventory.euler_characteristic.checked_add(count - previous)
    } else {
        inventory.euler_characteristic.checked_sub(count - previous)
    }
    .ok_or_else(|| "atlas nerve Euler characteristic overflowed i128".to_string())?;

    let roster = match cardinality {
        1 => Some(&mut inventory.vertices),
        2 => Some(&mut inventory.edges),
        3 => Some(&mut inventory.triangles),
        4 => Some(&mut inventory.tetrahedra),
        // Simplices of dimension 4 and above are counted and folded into the
        // Euler characteristic above, but the inventory keeps explicit rosters
        // only through tetrahedra.
        _ => None,
    };
    if let Some(roster) = roster {
        roster.push(simplex.to_vec());
    }
    Ok(())
}

fn enumerate_simplices_from(
    nonempty_intersection: &dyn Fn(&[usize]) -> bool,
    adjacency: &[BTreeSet<usize>],
    prefix: &mut Vec<usize>,
    candidates: &[usize],
    inventory: &mut SimplexInventory,
) -> Result<(), String> {
    for (position, &vertex) in candidates.iter().enumerate() {
        prefix.push(vertex);
        let nonempty = prefix.len() == 1 || nonempty_intersection(prefix);
        if nonempty {
            record_simplex(prefix, inventory)?;
            let next: Vec<usize> = candidates[(position + 1)..]
                .iter()
                .copied()
                .filter(|candidate| adjacency[vertex].contains(candidate))
                .collect();
            enumerate_simplices_from(nonempty_intersection, adjacency, prefix, &next, inventory)?;
        }
        prefix.pop();
    }
    Ok(())
}

/// Enumerate the FULL nerve of a cover: every set of charts whose common
/// intersection is non-empty, at every cardinality, not a truncation at triples.
///
/// The cover enters only through `nonempty_intersection`, the predicate deciding
/// whether a candidate chart set co-fires, and through `adjacency`, the admitted
/// pairwise 1-skeleton the cliques are grown inside. Keeping the geometry behind
/// that predicate is what lets the weighted dictionary cover
/// ([`build_atlas_nerve`], where co-firing is a positive mutual row MASS) and the
/// local-chart cover (`manifold::atlas_topology`, where it is a non-empty
/// intersection of patch memberships) share one exact enumerator instead of two
/// drifting copies of the same recursion.
///
/// Truncating at triples is wrong for any data cover — 4-, 5-, and 6-way overlaps
/// are routinely non-empty and each carries its own sign in
/// `χ = Σ_k (−1)^k N_{k+1}` — so the alternating sum is streamed over ALL
/// cardinalities while only the dimension ≤ 3 boundary inputs are retained.
pub(crate) fn enumerate_full_nerve(
    chart_count: usize,
    nonempty_intersection: &dyn Fn(&[usize]) -> bool,
    adjacency: &[BTreeSet<usize>],
) -> Result<SimplexInventory, String> {
    let mut inventory = SimplexInventory {
        counts: vec![0; chart_count],
        vertices: Vec::with_capacity(chart_count),
        edges: Vec::new(),
        triangles: Vec::new(),
        tetrahedra: Vec::new(),
        euler_characteristic: 0,
    };
    let candidates: Vec<usize> = (0..chart_count).collect();
    enumerate_simplices_from(
        nonempty_intersection,
        adjacency,
        &mut Vec::new(),
        &candidates,
        &mut inventory,
    )?;
    Ok(inventory)
}

#[cfg(test)]
mod tests {

    use crate::manifold::{AtlasOrientability, GraphCompressionKind};

    #[test]
    fn closed_nonorientable_surface_names_require_the_exact_orientation_row() {
        let rp2_betti = crate::manifold::BettiSignature {
            b0: 1,
            b1: 1,
            b2: Some(1),
        };
        let klein_betti = crate::manifold::BettiSignature {
            b0: 1,
            b1: 2,
            b2: Some(1),
        };
        assert_eq!(
            super::surface_from_invariants(rp2_betti, 1, AtlasOrientability::NonOrientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::ProjectivePlane)
        );
        assert_eq!(
            super::surface_from_invariants(klein_betti, 0, AtlasOrientability::NonOrientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::KleinBottle)
        );
        assert_eq!(
            super::surface_from_invariants(klein_betti, 0, AtlasOrientability::Orientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::Torus),
            "the same F2 homology becomes a different surface only through certified orientation"
        );
        assert!(
            super::surface_from_invariants(rp2_betti, 1, AtlasOrientability::Orientable).is_none(),
            "an impossible orientable RP2 signature must not earn any name"
        );
    }

    /// #2280 acceptance shapes the table previously omitted: the contractible
    /// bounded surface a swiss roll glues to (sheet/disk, χ = 1) and the Möbius
    /// strip (χ = 0, non-orientable — the cylinder's F₂ homology separated only by
    /// the orientation cocycle).
    #[test]
    fn sheet_and_mobius_strip_earn_their_certified_names() {
        let disk_betti = crate::manifold::BettiSignature {
            b0: 1,
            b1: 0,
            b2: Some(0),
        };
        let strip_betti = crate::manifold::BettiSignature {
            b0: 1,
            b1: 1,
            b2: Some(0),
        };
        // Sheet: orientable, no handle, no closed 2-cycle, χ = 1.
        assert_eq!(
            super::surface_from_invariants(disk_betti, 1, AtlasOrientability::Orientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::Disk)
        );
        // The sphere signature (b₂ = 1, χ = 2) must NOT collapse to a disk — χ and
        // b₂ are the robust simply-connected discriminant.
        let sphere_betti = crate::manifold::BettiSignature {
            b0: 1,
            b1: 0,
            b2: Some(1),
        };
        assert_eq!(
            super::surface_from_invariants(sphere_betti, 2, AtlasOrientability::Orientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::Sphere)
        );
        // Möbius strip vs cylinder: identical F₂ homology (b₁ = 1, b₂ = 0, χ = 0),
        // separated ONLY by the certified orientation.
        assert_eq!(
            super::surface_from_invariants(strip_betti, 0, AtlasOrientability::NonOrientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::MobiusStrip)
        );
        assert_eq!(
            super::surface_from_invariants(strip_betti, 0, AtlasOrientability::Orientable)
                .map(|row| row.0),
            Some(GraphCompressionKind::Cylinder),
            "the same F₂ homology becomes cylinder vs Möbius only through certified orientation"
        );
        // An orientable disk with a spurious non-orientable label is impossible.
        assert!(
            super::surface_from_invariants(disk_betti, 1, AtlasOrientability::NonOrientable)
                .is_none(),
            "a non-orientable contractible surface is not a named type in this table"
        );
    }

}
