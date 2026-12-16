//! Which atoms each row uses, and where on them it lies.
//!
//! A row stores its active atoms and the coordinates on those atoms only, one block after the
//! other in the order of the atoms. The memory ledger in `manifold/streaming_plan.rs` charges
//! `N · support_k · (2 + d_max)` words for it.

use gam_problem::LatentRetractionRegistry;
use gam_terms::latent::LatentManifold;
use ndarray::{Array1, ArrayView1};

/// Per-atom coordinate metadata.
#[derive(Debug, Clone)]
struct AtomCoordMeta {
    latent_dim: usize,
    manifold: LatentManifold,
    retraction: LatentRetractionRegistry,
}

/// Coordinate geometry for one atom in a support-sparse assignment.
///
/// Unlike the former `d_max` constructor, this is indexed by atom and therefore
/// preserves mixed intrinsic dimensions and topologies without padding inactive
/// coordinates. The retraction travels with the coordinate block.
#[derive(Debug, Clone)]
pub struct SaeAssignmentAtomSpec {
    pub latent_dim: usize,
    pub manifold: LatentManifold,
    pub retraction: LatentRetractionRegistry,
}

impl SaeAssignmentAtomSpec {
    /// Euclidean atom metadata for uniform-dimension callers.
    #[must_use]
    pub fn euclidean(latent_dim: usize) -> Self {
        Self {
            latent_dim,
            manifold: LatentManifold::Euclidean,
            retraction: LatentRetractionRegistry::all_euclidean(),
        }
    }

}

/// The support and coordinates of every row (see the module docs).
#[derive(Debug, Clone)]
pub struct SaeAssignmentState {
    n_obs: usize,
    k_atoms: usize,
    /// The most atoms a row may use.
    support_k: usize,
    /// Active atoms per row, ascending.
    indices: Vec<Vec<u32>>,
    /// Active-atom coordinates per row, flattened in support order: for row `i`
    /// the concatenation over `j` of the `d_{indices[i][j]}` coordinate scalars.
    coords: Vec<Vec<f64>>,
    /// Per-atom coordinate metadata (length `K`).
    atom_coord_meta: Vec<AtomCoordMeta>,
}

impl SaeAssignmentState {
    /// Every row names one to `support_k` distinct atoms. Its coordinate row is the
    /// concatenation of those atoms' unpadded coordinate blocks in the same order. The supports
    /// are sorted, and the coordinate blocks with them, so equal states are stored equally.
    #[must_use = "state build error must be handled"]
    pub fn from_topk_support_heterogeneous(
        n_obs: usize,
        k_atoms: usize,
        support_k: usize,
        atom_specs: Vec<SaeAssignmentAtomSpec>,
        mut indices: Vec<Vec<u32>>,
        mut coords: Vec<Vec<f64>>,
    ) -> Result<Self, String> {
        if support_k == 0 || support_k > k_atoms {
            return Err(format!(
                "SaeAssignmentState::from_topk_support_heterogeneous: support_k must satisfy 1 <= s <= K={k_atoms}; got {support_k}"
            ));
        }
        if atom_specs.len() != k_atoms {
            return Err(format!(
                "SaeAssignmentState::from_topk_support_heterogeneous: atom_specs length {} must equal K={k_atoms}",
                atom_specs.len()
            ));
        }
        for (atom, spec) in atom_specs.iter().enumerate() {
            if spec.latent_dim == 0 {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: atom {atom} latent_dim must be positive"
                ));
            }
            let manifold_dim = spec.manifold.ambient_dim(spec.latent_dim);
            if manifold_dim != spec.latent_dim {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: atom {atom} manifold ambient dimension {manifold_dim} != latent_dim {}",
                    spec.latent_dim
                ));
            }
            spec.retraction.validate_dim(
                spec.latent_dim,
                "SaeAssignmentState::from_topk_support_heterogeneous",
            )?;
        }
        if indices.len() != n_obs || coords.len() != n_obs {
            return Err(format!(
                "SaeAssignmentState::from_topk_support_heterogeneous: the state has N={n_obs} \
                 rows; got {} supports and {} coordinate rows",
                indices.len(),
                coords.len()
            ));
        }
        for i in 0..n_obs {
            if indices[i].is_empty() || indices[i].len() > support_k {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: row {i} must use 1 to \
                     {support_k} atoms; got {}",
                    indices[i].len()
                ));
            }
            if coords[i].iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: row {i} contains a non-finite coordinate"
                ));
            }

            let mut coord_cursor = 0usize;
            let mut slots = Vec::with_capacity(indices[i].len());
            for slot in 0..indices[i].len() {
                let atom = indices[i][slot] as usize;
                if atom >= k_atoms {
                    return Err(format!(
                        "SaeAssignmentState::from_topk_support_heterogeneous: row {i} atom index {atom} out of range K={k_atoms}"
                    ));
                }
                let d = atom_specs[atom].latent_dim;
                let end = coord_cursor.saturating_add(d);
                if end > coords[i].len() {
                    return Err(format!(
                        "SaeAssignmentState::from_topk_support_heterogeneous: row {i} coordinate width {} is too short for its declared support",
                        coords[i].len()
                    ));
                }
                slots.push((
                    atom as u32,
                    coords[i][coord_cursor..end].to_vec(),
                ));
                coord_cursor = end;
            }
            if coord_cursor != coords[i].len() {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: row {i} coordinate width {} != support-implied width {coord_cursor}",
                    coords[i].len()
                ));
            }
            slots.sort_by_key(|slot| slot.0);
            if slots.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                return Err(format!(
                    "SaeAssignmentState::from_topk_support_heterogeneous: row {i} support contains a duplicate atom"
                ));
            }
            indices[i] = slots.iter().map(|slot| slot.0).collect();
            coords[i] = slots.into_iter().flat_map(|slot| slot.1).collect();
        }
        let atom_coord_meta = atom_specs
            .into_iter()
            .map(|spec| AtomCoordMeta {
                latent_dim: spec.latent_dim,
                manifold: spec.manifold,
                retraction: spec.retraction,
            })
            .collect();
        Ok(Self {
            n_obs,
            k_atoms,
            support_k,
            indices,
            coords,
            atom_coord_meta,
        })
    }

    pub fn n_obs(&self) -> usize {
        self.n_obs
    }

    pub fn k_atoms(&self) -> usize {
        self.k_atoms
    }

    /// The most atoms a row may use.
    pub fn support_k(&self) -> usize {
        self.support_k
    }

    /// Active atom indices `S_i` for `row`.
    pub fn support_indices(&self, row: usize) -> &[u32] {
        &self.indices[row]
    }

    /// The whole flattened active-atom coordinate block for `row`
    /// (`Σ_{k∈S_i} d_k` scalars, support order).
    pub fn coords_row(&self, row: usize) -> &[f64] {
        &self.coords[row]
    }

    /// Per-atom intrinsic dimension, with no `d_max` padding.
    pub fn atom_coord_dim(&self, atom: usize) -> usize {
        self.atom_coord_meta[atom].latent_dim
    }

    /// The axes of one atom that cannot follow `pull` from `point`: it points out of the
    /// interval at whose end they are.
    pub(crate) fn stopped_axes(
        &self,
        atom: usize,
        point: &[f64],
        pull: ArrayView1<'_, f64>,
    ) -> Vec<usize> {
        if !self.atom_retraction_adds_the_step(atom) {
            return Vec::new();
        }
        let followed = self.atom_coord_meta[atom]
            .manifold
            .project_to_tangent(ArrayView1::from(point), pull);
        (0..point.len())
            .filter(|&axis| followed[axis] != pull[axis])
            .collect()
    }

    /// Whether [`Self::retract_row_coords`] moves this atom's coordinates by the step
    /// itself, up to wrapping a period or clamping an interval, so that a Newton step in
    /// coordinates is the motion the retraction takes. A sphere normalizes the moved
    /// point instead.
    pub(crate) fn atom_retraction_adds_the_step(&self, atom: usize) -> bool {
        let meta = &self.atom_coord_meta[atom];
        if meta.retraction.is_all_euclidean() {
            Self::manifold_retraction_adds_the_step(&meta.manifold)
        } else {
            meta.retraction.adds_the_step()
        }
    }

    fn manifold_retraction_adds_the_step(manifold: &LatentManifold) -> bool {
        match manifold {
            LatentManifold::Euclidean
            | LatentManifold::Circle { .. }
            | LatentManifold::Interval { .. } => true,
            LatentManifold::Sphere { .. } => false,
            LatentManifold::Product(parts)
            | LatentManifold::ProductWithMetric {
                manifolds: parts, ..
            } => parts.iter().all(Self::manifold_retraction_adds_the_step),
        }
    }

    /// Effective per-axis periodicity for one atom, including a retraction
    /// override attached to an otherwise Euclidean coordinate block.
    ///
    /// `LatentManifold::Euclidean` is dimension-generic and therefore reports a
    /// single topology axis. The assignment state owns the concrete atom
    /// dimension, so every sparse-coordinate consumer must obtain its topology
    /// here rather than index the raw manifold descriptor directly.
    pub fn atom_axis_periods(&self, atom: usize) -> Vec<Option<f64>> {
        let meta = &self.atom_coord_meta[atom];
        let periods = if meta.manifold.is_euclidean() {
            meta.retraction.axis_periods(meta.latent_dim)
        } else {
            meta.manifold.axis_periods()
        };
        assert_eq!(
            periods.len(),
            meta.latent_dim,
            "SaeAssignmentState atom {atom} axis-period count {} != latent dimension {}",
            periods.len(),
            meta.latent_dim,
        );
        periods
    }

    /// Coordinate-prior supports for one atom, resolved on the same declared
    /// manifold and retraction override as [`Self::atom_axis_periods`].
    pub fn atom_prior_supports(
        &self,
        atom: usize,
    ) -> Vec<gam_terms::latent::CoordinatePriorSupport> {
        let meta = &self.atom_coord_meta[atom];
        gam_terms::latent::coordinate_prior_supports(
            &meta.manifold,
            &meta.retraction,
            meta.latent_dim,
        )
    }

    /// Coordinate block for one active support slot.
    pub fn coords_for_slot(&self, row: usize, slot: usize) -> &[f64] {
        let start: usize = self.indices[row][..slot]
            .iter()
            .map(|&atom| self.atom_coord_meta[atom as usize].latent_dim)
            .sum();
        let atom = self.indices[row][slot] as usize;
        &self.coords[row][start..start + self.atom_coord_meta[atom].latent_dim]
    }

    /// Move one row's coordinates by `delta` along their atoms' manifolds.
    pub fn retract_row_coords(
        &self,
        row: usize,
        coords: &mut [f64],
        delta: &[f64],
    ) -> Result<(), String> {
        if delta.len() != coords.len() {
            return Err(format!(
                "SaeAssignmentState::retract_row_coords: row {row} delta width {} != compact coordinate width {}",
                delta.len(),
                coords.len()
            ));
        }
        let mut cursor = 0usize;
        for slot in 0..self.indices[row].len() {
            let atom = self.indices[row][slot] as usize;
            let meta = &self.atom_coord_meta[atom];
            let end = cursor + meta.latent_dim;
            let mut current = Array1::from_vec(coords[cursor..end].to_vec());
            let step = Array1::from_vec(delta[cursor..end].to_vec());
            if meta.retraction.is_all_euclidean() {
                current = meta.manifold.retract(current.view(), step.view());
            } else {
                meta.retraction
                    .retract(&mut current.view_mut(), step.view());
            }
            coords[cursor..end]
                .copy_from_slice(current.as_slice().expect("retraction is contiguous"));
            cursor = end;
        }
        Ok(())
    }

    /// Overwrite ONE support slot's coordinate block, projecting through the
    /// atom's manifold exactly as [`Self::set_row_coords`] does for a row.
    pub fn set_slot_coords(
        &mut self,
        row: usize,
        slot: usize,
        values: &[f64],
    ) -> Result<(), String> {
        if row >= self.n_obs || slot >= self.indices[row].len() {
            return Err(format!(
                "SaeAssignmentState::set_slot_coords: row {row} slot {slot} out of range"
            ));
        }
        let atom = self.indices[row][slot] as usize;
        let width = self.atom_coord_meta[atom].latent_dim;
        if values.len() != width {
            return Err(format!(
                "SaeAssignmentState::set_slot_coords: value width {} != atom width {width}",
                values.len()
            ));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "SaeAssignmentState::set_slot_coords: row {row} slot {slot} non-finite coordinate"
            ));
        }
        let start: usize = self.indices[row][..slot]
            .iter()
            .map(|&prior| self.atom_coord_meta[prior as usize].latent_dim)
            .sum();
        let candidate = Array1::from_vec(values.to_vec());
        let projected = self.atom_coord_meta[atom]
            .manifold
            .project_point(candidate.view());
        self.coords[row][start..start + width]
            .copy_from_slice(projected.as_slice().expect("projection is contiguous"));
        Ok(())
    }

    /// Replace one row's coordinates, each atom's projected onto its manifold.
    pub fn set_row_coords(&mut self, row: usize, values: &[f64]) -> Result<(), String> {
        if row >= self.n_obs {
            return Err(format!(
                "SaeAssignmentState::set_row_coords: row {row} out of range N={}",
                self.n_obs
            ));
        }
        if values.len() != self.coords[row].len() {
            return Err(format!(
                "SaeAssignmentState::set_row_coords: row {row} value width {} != compact coordinate width {}",
                values.len(),
                self.coords[row].len()
            ));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "SaeAssignmentState::set_row_coords: row {row} contains a non-finite coordinate"
            ));
        }
        let mut cursor = 0usize;
        for &atom in &self.indices[row] {
            let meta = &self.atom_coord_meta[atom as usize];
            let end = cursor + meta.latent_dim;
            let candidate = Array1::from_vec(values[cursor..end].to_vec());
            let projected = meta.manifold.project_point(candidate.view());
            self.coords[row][cursor..end]
                .copy_from_slice(projected.as_slice().expect("projection is contiguous"));
            cursor = end;
        }
        Ok(())
    }
}

