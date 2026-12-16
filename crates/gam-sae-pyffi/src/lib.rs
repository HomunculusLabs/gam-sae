//! PyO3 boundary for the `gam-sae` crates: the `gam_sae._rust` extension.
//!
//! The entry-point files are `include!`d at the crate root and share one
//! namespace; `manifold/geometry_ffi.rs` holds the `#[pymodule]`. Errors are
//! raised as gamfit's own exception classes, so `gamfit` is a runtime
//! dependency of this extension.

mod dense_linalg_ffi;
mod dictionary_ffi;
mod ffi;
mod inference;
mod manifold;
#[path = "latent/topology_persistence_ffi.rs"]
mod topology_persistence_ffi;

/// The interpreter every `cargo test` of this crate attaches to. pyo3's
/// `auto-initialize` feature refuses an interpreter that embeds statically, so
/// the tests initialize explicitly.
#[cfg(test)]
mod test_support {
    use pyo3::Python;

    pub(crate) fn attach<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
        Python::initialize();
        Python::attach(f)
    }
}

pub(crate) use ffi::ffi_errors::*;
pub(crate) use ffi::ffi_prelude;
pub(crate) use ffi::ffi_prelude::*;
pub(crate) use inference::inference_instruments;

include!("model/model_ffi.rs");
include!("latent/latent_basis_and_sae_ffi.rs");
include!("latent/latent_basis_and_sae_ffi_tail.rs");
include!("latent/reml_latent_fit_ffi.rs");
include!("latent/sae_spectral_ffi.rs");
include!("manifold/crosscoder_ffi.rs");
include!("manifold/geometry_ffi.rs");
include!("manifold/manifold_and_posterior_ffi.rs");

#[cfg(test)]
#[path = "../tests/src_modules/lib_tests.rs"]
mod lib_tests;
