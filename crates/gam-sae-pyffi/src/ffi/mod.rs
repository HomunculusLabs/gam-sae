//! The shared import prelude, the engine-error to Python-exception boundary, and
//! the bridge from `log` to Python `logging`.

pub(crate) mod ffi_errors;
pub(crate) mod ffi_prelude;
pub(crate) mod python_log;
