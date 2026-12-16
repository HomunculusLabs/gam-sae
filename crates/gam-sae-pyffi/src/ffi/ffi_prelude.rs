//! Shared pyo3 / numpy / ndarray / `gam`-engine imports for the FFI boundary.
//!
//! Every FFI submodule pulls this in via `use crate::ffi_prelude::*;` so the
//! large, hand-curated set of engine re-exports lives in exactly one place
//! instead of being duplicated across each concern module. Re-exports are
//! `pub(crate)` so the glob is visible to sibling FFI modules but never
//! escapes the crate.


pub(crate) use gam::solver::estimate::EstimationError;

pub(crate) use gam::geometry::manifold::GeometryError as EngineGeometryError;

pub(crate) use gam::geometry::poincare::{
    conformal_factor as poincare_conformal_factor_impl, exp_map as poincare_exp_map_impl,
    exp_origin as poincare_exp_origin_impl, from_lorentz as poincare_from_lorentz_impl,
    log_map as poincare_log_map_impl, log_origin as poincare_log_origin_impl,
    lorentz_decode_backward as poincare_lorentz_decode_backward_impl,
    lorentz_decode_forward as poincare_lorentz_decode_forward_impl,
    lorentz_exp_origin as poincare_lorentz_exp_origin_impl,
    lorentz_log_origin as poincare_lorentz_log_origin_impl,
    mobius_add as poincare_mobius_add_impl, poincare_distance as poincare_distance_impl,
    project_into_ball as poincare_project_into_ball_impl,
    tangent_decode_backward as poincare_tangent_decode_backward_impl,
    tangent_decode_forward as poincare_tangent_decode_forward_impl,
    to_lorentz as poincare_to_lorentz_impl,
};

pub(crate) use gam_predict::FittedModelPredictExt;

pub(crate) use gam::families::fit_orchestration::descriptors::build_analytic_penalty_registry_from_descriptors as build_analytic_penalty_registry_from_json;

pub(crate) use gam::terms::basis::{
    BasisOptions, CenterStrategy, Dense, DuchonBasisSpec, OneDimensionalBoundary,
    SpatialIdentifiability, bspline_derivative_penalty_matrix, build_duchon_basis, create_basis,
    cyclic_bspline_derivative_penalty_matrix, duchon_nullspace_order_from_m,
    duchon_sae_atom_basis_with_jet, periodic_bspline_derivative_nd,
    periodic_bspline_first_derivative_nd,
};

pub(crate) use gam::terms::decoders::interchange_decoder::{
    InterchangeDecodeForward as CoreInterchangeDecodeForward,
    InterchangeSwapForward as CoreInterchangeSwapForward,
    interchange_decode_backward as core_interchange_decode_backward,
    interchange_decode_forward as core_interchange_decode_forward,
    interchange_swap_backward as core_interchange_swap_backward,
    interchange_swap_forward as core_interchange_swap_forward,
};
pub(crate) use gam::terms::basis::latent_design::periodic_bspline_basis_dense_via_spec;

pub(crate) use gam::terms::dictionary::{
    LinearDictionaryAssignment, LinearDictionaryConfig, LinearDictionaryError,
    fit_linear_dictionary, linear_dictionary_transform,
};

pub(crate) use gam_sae::sparse_dict::{
    BlockChartComposeConfig, BlockChartRecord, BlockSeedManifest, BlockSeedManifestConfig,
    BlockSeedRecord, BlockSparseConfig, BlockSparseStreamState, MdlFeaturizerRow, SparseDictConfig,
    SparseDictStreamState, block_sparse_dictionary_block_coords, block_sparse_dictionary_firings,
    block_sparse_dictionary_lift_block, block_sparse_dictionary_project_residual,
    block_sparse_dictionary_seed_manifest, block_sparse_dictionary_transform,
    compose_block_coordinate_charts, fit_block_sparse_dictionary, fit_sparse_dictionary,
    reconstruct_block_sparse_rows, reconstruct_sparse_rows, sparse_dictionary_transform_with_mode,
};

pub(crate) use gam_sae::manifold::{
    AmbientSphereHarmonicEvaluator, GumbelTemperatureSchedule, SaeAtomGeometryPlan,
    SaeFisherRowMetricRequest, SaeFitAssignmentKind, SaeFitSeedReport, SaeFitSeedRequest,
    SaeMinimalSeedReport, SaeMinimalSeedRequest, build_sae_fisher_row_metric,
    SaeBasisEvaluator, build_sae_fit_seed, build_sae_minimal_seed, sae_atom_basis_kind_name,
    sae_fitted_atom_plans,
};
pub(crate) use gam::terms::decoders::gated_decoder::GatedSAEDecoder;
pub(crate) use gam::terms::AnalyticPenalty as AnalyticPenaltyTrait;

pub(crate) use gam::families::fit_orchestration::FitConfig;

pub(crate) use ndarray::{
    Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, ArrayView4, Axis, s,
};

pub(crate) use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyReadonlyArrayDyn,
};

pub(crate) use pyo3::IntoPyObjectExt;

pub(crate) type PyObject = pyo3::Py<pyo3::PyAny>;

pub(crate) use pyo3::exceptions::{PyTypeError, PyValueError};

pub(crate) use pyo3::prelude::*;

pub(crate) use pyo3::types::{PyAny, PyBool, PyDict, PyList, PyTuple};

pub(crate) use serde::{Deserialize, Serialize};

pub(crate) use std::collections::BTreeSet;

pub(crate) use std::panic::{AssertUnwindSafe, catch_unwind};

pub(crate) use std::sync::Arc;
