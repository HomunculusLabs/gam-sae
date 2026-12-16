//! Typed engine-error → Python-exception boundary.
//!
//! This module owns the gamfit exception classes and every adaptor that turns a
//! typed engine error into one of them. The class is chosen from the error's
//! type, never from its message (issue #343). `gamfit/_exceptions.py`
//! re-exports the classes under their public `gamfit.errors.*` names, so the class a
//! user catches is the type object this module constructs.
//!
//! The hierarchy has one base and one class per [`ErrorCategory`], the
//! category every front end classifies an engine error by; the CLI turns the
//! same category into its exit code:
//!
//! ```text
//! GamfitError(Exception)
//! ├── FormulaError(GamfitError, ValueError)            ErrorCategory::Formula
//! ├── DataError(GamfitError, ValueError)               ErrorCategory::Data
//! ├── ConvergenceError(GamfitError, RuntimeError)      ErrorCategory::Convergence
//! ├── NotFittedError(GamfitError, ValueError, AttributeError)
//! │                                                    ErrorCategory::NotFitted
//! └── InternalError(GamfitError, RuntimeError)         ErrorCategory::Internal
//! ```
//!
//! Every other class subclasses exactly one category class and names a
//! specific engine variant under it. A bad request or bad data is a
//! `ValueError`; a solve that did not finish and an engine defect are
//! `RuntimeError`s, since the arguments were valid. `NotFittedError` carries
//! the bases of scikit-learn's `NotFittedError`, so scikit-learn's unfitted
//! checks accept it without `import gamfit` importing scikit-learn.
//!
//! Adding an engine error variant: give it an [`ErrorCategory`] in Rust, then
//! extend the dispatcher for its enum with a class under that category's class.

use crate::ffi_prelude::*;

use gam::ErrorCategory;

// The classes are gamfit's own type objects, so an error raised here is caught by
// `except gamfit.errors.X`.
pyo3::import_exception!(gamfit._rust, BasisError);
pyo3::import_exception!(gamfit._rust, CalibratorError);
pyo3::import_exception!(gamfit._rust, ConvergenceError);
pyo3::import_exception!(gamfit._rust, DataError);
pyo3::import_exception!(gamfit._rust, DictionaryConvergenceError);
pyo3::import_exception!(gamfit._rust, EigendecompositionError);
pyo3::import_exception!(gamfit._rust, FitConvergenceError);
pyo3::import_exception!(gamfit._rust, FitInputError);
pyo3::import_exception!(gamfit._rust, FitInvariantError);
pyo3::import_exception!(gamfit._rust, FitNumericalError);
pyo3::import_exception!(gamfit._rust, FitSeedError);
pyo3::import_exception!(gamfit._rust, FormulaError);
pyo3::import_exception!(gamfit._rust, GeometryError);
pyo3::import_exception!(gamfit._rust, GradientUnavailableError);
pyo3::import_exception!(gamfit._rust, HessianNotPositiveDefiniteError);
pyo3::import_exception!(gamfit._rust, IllConditionedError);
pyo3::import_exception!(gamfit._rust, InnerModeConvergenceError);
pyo3::import_exception!(gamfit._rust, IntegrationError);
pyo3::import_exception!(gamfit._rust, InternalError);
pyo3::import_exception!(gamfit._rust, InvalidInputError);
pyo3::import_exception!(gamfit._rust, InvalidSpecificationError);
pyo3::import_exception!(gamfit._rust, LayoutError);
pyo3::import_exception!(gamfit._rust, LinearSystemSolveError);
pyo3::import_exception!(gamfit._rust, ModelOverparameterizedError);
pyo3::import_exception!(gamfit._rust, MonotoneRootError);
pyo3::import_exception!(gamfit._rust, NotFittedError);
pyo3::import_exception!(gamfit._rust, ParameterConstraintError);
pyo3::import_exception!(gamfit._rust, PenaltySpectrumError);
pyo3::import_exception!(gamfit._rust, PerfectSeparationError);
pyo3::import_exception!(gamfit._rust, PirlsConvergenceError);
pyo3::import_exception!(gamfit._rust, PredictionError);
pyo3::import_exception!(gamfit._rust, RemlConvergenceError);

/// The class of an [`ErrorCategory`]: the one place a category becomes a
/// Python class. A dispatcher raises it when no more specific class under it
/// names the variant.
pub(crate) fn category_error(category: ErrorCategory, message: String) -> PyErr {
    match category {
        ErrorCategory::Formula => FormulaError::new_err(message),
        ErrorCategory::Data => DataError::new_err(message),
        ErrorCategory::Convergence => ConvergenceError::new_err(message),
        ErrorCategory::NotFitted => NotFittedError::new_err(message),
        ErrorCategory::Internal => InternalError::new_err(message),
    }
}

/// Variant-dispatch: convert a typed engine error into the matching
/// Python exception subclass. This is the single chokepoint where
/// `EstimationError`'s typing is preserved across the FFI boundary —
/// no `err.to_string()` flattening, no Python-side regex reclassification.
pub(crate) fn estimation_error_to_pyerr(err: EstimationError) -> PyErr {
    estimation_error_to_pyerr_with_message(&err, message_with_advice(&err, err.advice()))
}

/// The exception message: the rendered error plus, when the typed error
/// declares one, the same `help:` remediation the CLI prints. Both front ends
/// read it from the error's own `advice()`, so they cannot disagree (#2470).
fn message_with_advice(err: &dyn std::fmt::Display, advice: Option<String>) -> String {
    match advice {
        Some(advice) => format!("{err}\nhelp: {advice}"),
        None => err.to_string(),
    }
}

/// Select the Python exception from the innermost typed cause while retaining
/// the complete outer message. `OuterObjectiveEvaluationFailed` records which
/// orchestration boundary observed a fatal evaluator failure; it does not
/// replace the source error's public class identity.
fn estimation_error_to_pyerr_with_message(err: &EstimationError, message: String) -> PyErr {
    match err {
        EstimationError::BasisError(_) => BasisError::new_err(message),
        EstimationError::LinearSystemSolveFailed(_) => LinearSystemSolveError::new_err(message),
        EstimationError::EigendecompositionFailed(_) => EigendecompositionError::new_err(message),
        EstimationError::PenaltySpectrumNonFinite { .. } => PenaltySpectrumError::new_err(message),
        EstimationError::PenaltySpectrumIndefinite { .. } => PenaltySpectrumError::new_err(message),
        EstimationError::ParameterConstraintViolation(_) => {
            ParameterConstraintError::new_err(message)
        }
        EstimationError::PirlsDidNotConverge { .. } => PirlsConvergenceError::new_err(message),
        // The fixed-lambda Newton lanes (multinomial softmax, vector GLM,
        // Firth refit) are the inner conditional solve, exactly the PIRLS
        // role, so their typed exhaustion shares the PIRLS exception class.
        EstimationError::FixedLambdaNewtonDidNotConverge { .. } => {
            PirlsConvergenceError::new_err(message)
        }
        // Outer smoothing-parameter searches that ended without a stationarity
        // certificate all carry REML-convergence identity: the caller's remedy
        // (resume from the carried checkpoint / loosen the outer tolerance) is
        // the same across these lanes.
        EstimationError::RemlDidNotConverge { .. } => RemlConvergenceError::new_err(message),
        EstimationError::DominatedCertifiedPlateau { .. } => RemlConvergenceError::new_err(message),
        EstimationError::BlockRemlDidNotConverge { .. } => {
            RemlConvergenceError::new_err(message)
        }
        EstimationError::NegativeBinomialAlternationDidNotConverge { .. } => {
            RemlConvergenceError::new_err(message)
        }
        // The post-REML (beta, phi) alternation is an inner mean re-solve at a
        // refreshed precision; its failure is a P-IRLS certification failure.
        EstimationError::BetaPrecisionRefinementDidNotConverge { .. } => {
            PirlsConvergenceError::new_err(message)
        }
        EstimationError::FitDidNotConverge { .. } => RemlConvergenceError::new_err(message),
        EstimationError::PerfectSeparationDetected { .. } => {
            PerfectSeparationError::new_err(message)
        }
        EstimationError::PrefitPerfectSeparationDetected { .. } => {
            PerfectSeparationError::new_err(message)
        }
        EstimationError::PrefitLinearSeparationDetected { .. } => {
            PerfectSeparationError::new_err(message)
        }
        EstimationError::PrefitLatentScoreSeparationDetected { .. } => {
            PerfectSeparationError::new_err(message)
        }
        EstimationError::MultinomialSeparationDetected { .. } => {
            PerfectSeparationError::new_err(message)
        }
        EstimationError::HessianNotPositiveDefinite { .. } => {
            HessianNotPositiveDefiniteError::new_err(message)
        }
        EstimationError::LaplacePrecisionIndefinite { .. } => {
            HessianNotPositiveDefiniteError::new_err(message)
        }
        EstimationError::RemlOptimizationFailed(_) => RemlConvergenceError::new_err(message),
        EstimationError::StartupSeedsRefused(_) => FitSeedError::new_err(message),
        // The outer certificate at the fitted point describes a criterion whose
        // identified rank can change inside its own Newton step, so what the
        // caller holds is an uncertified outer optimum.
        EstimationError::IdentifiedRankNotLocallyConstant { .. } => {
            RemlConvergenceError::new_err(message)
        }
        // A penalty trace outside its rank beyond its solve's band says the
        // Hessian and the penalty were not one operator: an engine consistency
        // failure, neither a convergence budget nor an integration.
        EstimationError::EdfTraceOutsideRank { .. } => FitInvariantError::new_err(message),
        // A trial-point refusal only reaches Python when the outer smoothing
        // search never found a rho it could evaluate — so what the caller is
        // holding is an outer non-convergence, and the remedy (reseed, widen
        // the window, loosen the outer tolerance) is the REML one.
        EstimationError::TrialPointRefused { .. } => RemlConvergenceError::new_err(message),
        // A rho-local stage of the #784 block quadrature correction reaches Python only when the
        // outer search found no rho it could evaluate, which is an outer non-convergence like
        // `TrialPointRefused`. A corrector that breaks its moment contract is an engine invariant.
        EstimationError::BlockQuadratureCorrectionRefused { stage } => {
            if stage.is_trial_point_local() {
                RemlConvergenceError::new_err(message)
            } else {
                FitInvariantError::new_err(message)
            }
        }
        EstimationError::OuterObjectiveEvaluationFailed { source, .. } => {
            if let Some(source) = source.estimation_error() {
                estimation_error_to_pyerr_with_message(source, message)
            } else {
                // An opt client may attach a typed error that is not an engine
                // `EstimationError`; it names no variant class, so the class of
                // its category carries the complete boundary message.
                category_error(err.error_category(), message)
            }
        }
        EstimationError::GradientUnavailable { .. } => GradientUnavailableError::new_err(message),
        EstimationError::LayoutError(_) => LayoutError::new_err(message),
        EstimationError::PrefitRankDeficientDesignDetected { .. }
        | EstimationError::PrefitUnpenalizedSpaceExceedsObservations { .. } => {
            ModelOverparameterizedError::new_err(message)
        }
        // The published `IllConditionedError` keeps both classes the retired
        // `ModelIsIllConditioned` raised it for (#4468): a model its design and
        // penalty do not identify, and a penalized inner solve that reached
        // Python only because the outer search found no rho it could evaluate.
        EstimationError::ModelIsUnidentified { .. }
        | EstimationError::InnerSolveUnresolvedAtRho { .. } => {
            IllConditionedError::new_err(message)
        }
        EstimationError::InvalidInput(_) | EstimationError::ProfiledResidualUnresolved { .. } => {
            InvalidInputError::new_err(message)
        }
        EstimationError::FitResultInvariantViolated(_) => FitInvariantError::new_err(message),
        // Row quantities float64 cannot represent at the current coefficients:
        // numerical failures of the solve, not properties of the input.
        EstimationError::InverseLinkDomainViolation { .. }
        | EstimationError::PirlsRowGeometryUnrepresentable { .. }
        // A factor that lost rank at a named coordinate, and a symbolic stage
        // that failed on the sparsity pattern: both are numerical failures of
        // the solve rather than statements about the data (#4468).
        | EstimationError::SingularFactorPivot { .. }
        | EstimationError::SymbolicFactorizationFailed { .. }
        | EstimationError::LogStrengthDomainViolation { .. } => FitNumericalError::new_err(message),
        // The data put the likelihood maximum on the edge of the link's
        // feasible set (an all-zero group under identity-Poisson, say), like a
        // separation: a property of the input, raised as its category's class.
        EstimationError::LinkFeasibilityBoundaryOptimum { .. } => {
            category_error(err.error_category(), message)
        }
        EstimationError::MonotoneRoot(_) => MonotoneRootError::new_err(message),
        EstimationError::CalibratorTrainingFailed(_) => CalibratorError::new_err(message),
        EstimationError::InvalidSpecification(_) => InvalidSpecificationError::new_err(message),
        EstimationError::PredictionError => PredictionError::new_err(message),
        // The fitted posterior's second-order model cannot publish a spread; the
        // prediction request is what declines, not the fit (#1082).
        EstimationError::PredictiveIntervalsDeclined { .. } => PredictionError::new_err(message),
        // A fit that ended holding an uncertified inner solve (gam#2943). Only
        // that variant carries terminal inner-mode evidence.
        EstimationError::CustomFamily(family_error)
            if family_error.terminal_inner_mode_evidence().is_some() =>
        {
            InnerModeConvergenceError::new_err(message)
        }
        EstimationError::CustomFamily(family_error) => failure_class(
            family_error.failure_category(),
            family_error.error_category(),
            message,
        ),
        // Invalid stabilization metadata is a model/solver specification
        // defect, not a data problem.
        EstimationError::InvalidStabilization(_) => InvalidSpecificationError::new_err(message),
        // The exact Tweedie series refusing its term budget is a typed
        // convergence-class refusal of the fit's likelihood evaluation; users
        // catch the same class as other did-not-converge outcomes.
        EstimationError::ExactTweedieSeriesWorkLimit { .. } => {
            RemlConvergenceError::new_err(message)
        }
        // A dense copy the process cannot hold is a statement about the size of
        // the data the caller supplied, so it carries invalid-input identity.
        EstimationError::DenseMaterializationRefused { .. } => InvalidInputError::new_err(message),
    }
}

/// The class for a boundary that rejects its caller's arguments with a
/// `String` rather than a typed error: a request the engine refuses is a
/// `FormulaError` (a `ValueError`), the category of user input.
pub(crate) fn py_value_error(message: String) -> PyErr {
    FormulaError::new_err(message)
}

/// A saved document that could not be written or read through
/// `gam_model_api::saved_model`. A filesystem refusal raises the `OSError`
/// subclass its kind names (`FileNotFoundError`, `PermissionError`, ...), with
/// the path in its message; a document the engine refuses raises the class of
/// [`SavedModelError::error_category`](gam_model_api::saved_model::SavedModelError::error_category),
/// the category the CLI's exit code also names (gam#3008, gam#3054).
pub(crate) fn saved_document_error_to_pyerr(
    error: gam_model_api::saved_model::SavedModelError,
) -> PyErr {
    match error {
        gam_model_api::saved_model::SavedModelError::Io { path, source } => {
            PyErr::from(std::io::Error::new(source.kind(), format!("{path}: {source}")))
        }
        refused => category_error(refused.error_category(), refused.to_string()),
    }
}

/// A Rust panic caught at the boundary is an engine defect whatever the input,
/// so it reaches Python as `InternalError`, never as an abort.
fn py_panic_error(context: &'static str, payload: Box<dyn std::any::Any + Send>) -> PyErr {
    InternalError::new_err(format!(
        "{context} panicked inside Rust boundary: {}",
        gam_runtime::panic_payload_message(payload)
    ))
}

/// Release the GIL and run a computation on gam's process worker pool.
///
/// Every GIL-detached engine call goes through here, so the computation and
/// every parallel operation inside it run on the pool that belongs to this
/// process — the pool a `fork()`ed child builds afresh for itself.
pub(crate) trait DetachOnPool {
    fn detach_on_pool<R, F>(self, f: F) -> R
    where
        R: Send,
        F: FnOnce() -> R + Send;
}

impl DetachOnPool for Python<'_> {
    fn detach_on_pool<R, F>(self, f: F) -> R
    where
        R: Send,
        F: FnOnce() -> R + Send,
    {
        self.detach(move || gam_runtime::parallel::install(f))
    }
}

/// [`DetachOnPool::detach_on_pool`], catching a panic.
fn detach_catching<R, F>(py: Python<'_>, f: F) -> std::thread::Result<R>
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    py.detach_on_pool(move || catch_unwind(AssertUnwindSafe(f)))
}

pub(crate) fn detach_py_result<T, F>(py: Python<'_>, context: &'static str, f: F) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    match detach_catching(py, f) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(message)) => Err(py_value_error(message)),
        Err(payload) => Err(py_panic_error(context, payload)),
    }
}

/// Panic-safe GIL-detached execution for an engine result whose error enum has a
/// typed Python dispatcher. Unlike [`detach_py_result`], this preserves the enum
/// until the closure rejoins the GIL, so variant identity and structured evidence
/// are not flattened through `String`.
pub(crate) fn detach_typed_py_result<T, E, F, M>(
    py: Python<'_>,
    context: &'static str,
    f: F,
    map_error: M,
) -> PyResult<T>
where
    T: Send + 'static,
    E: Send + 'static,
    F: FnOnce() -> Result<T, E> + Send + 'static,
    M: FnOnce(Python<'_>, E) -> PyErr,
{
    match detach_catching(py, f) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(error)) => Err(map_error(py, error)),
        Err(payload) => Err(py_panic_error(context, payload)),
    }
}

/// The exception class of a fit failure's category. `Unclassified` raises the
/// `ConvergenceError` base: that failure reached the boundary as prose, so no
/// subclass can be claimed for it, only that the fit did not finish.
fn fit_category_error(category: gam::FailureCategory, message: String) -> PyErr {
    use gam::FailureCategory as Category;
    match category {
        Category::Convergence => FitConvergenceError::new_err(message),
        Category::StartupSeeds => FitSeedError::new_err(message),
        Category::Invariant => FitInvariantError::new_err(message),
        Category::Input => FitInputError::new_err(message),
        Category::Numerical => FitNumericalError::new_err(message),
        Category::Integration => IntegrationError::new_err(message),
        Category::Unclassified => ConvergenceError::new_err(message),
    }
}

/// The class of a failure that names no variant class: its fit-category class
/// when that class lies under the failure's [`ErrorCategory`], otherwise the
/// category class itself. The two disagree only where a finer rule overrides
/// the fit category (a configuration the family does not implement is a
/// `Formula` failure although its fit category is `Input`).
fn failure_class(failure: gam::FailureCategory, category: ErrorCategory, message: String) -> PyErr {
    if failure.error_category() == category {
        fit_category_error(failure, message)
    } else {
        category_error(category, message)
    }
}

/// Variant-dispatch the engine's `GeometryError` into the typed Python
/// `gamfit.errors.GeometryError`. All three variants — `DimensionMismatch`,
/// `InvalidPoint`, `Singular` — share the same Python class because the
/// distinction matters only in the message text; the typed class makes
/// `except gamfit.errors.GeometryError` actionable without parsing the prose.
pub(crate) fn geometry_error_to_pyerr(err: EngineGeometryError) -> PyErr {
    GeometryError::new_err(err.to_string())
}

/// Detach the GIL, run a closure returning a typed `GeometryError`, and
/// preserve the variant across the Python boundary via
/// `geometry_error_to_pyerr` — the principled engine→Python adaptor for
/// every Poincaré / Lorentz / manifold primitive. Replaces the
/// `.map_err(|e| e.to_string())` flattening that used to surface as a
/// bare `PyValueError` (issue #343).
pub(crate) fn detach_geometry_result<T, F>(
    py: Python<'_>,
    context: &'static str,
    f: F,
) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EngineGeometryError> + Send + 'static,
{
    match detach_catching(py, f) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(err)) => Err(geometry_error_to_pyerr(err)),
        Err(payload) => Err(py_panic_error(context, payload)),
    }
}

// Declarative converter generator: one orphan-rule-safe line per typed
// engine error → Python exception boundary actually needed at a call site.
// The body is invariably `<Pyo3Exc>::new_err(err.to_string())`; only the fn
// name, the source engine error type, and the PyO3 exception class vary. A
// blanket `impl From<E> for PyErr` is blocked by the orphan rule, so this
// macro is the canonical single source of truth for the trivial converters.
// Add a new typed converter by adding one `error_to_pyerr!(...)` invocation
// at the point a `.map_err(...)` site needs it.
macro_rules! error_to_pyerr {
    ($fn_name:ident, $src:ty, $exc:ident) => {
        pub(crate) fn $fn_name(err: $src) -> PyErr {
            $exc::new_err(err.to_string())
        }
    };
}

error_to_pyerr!(
    basis_error_to_pyerr,
    gam::terms::basis::BasisError,
    BasisError
);
// Arrays whose shapes do not fit together: the caller's arrays, or ones sized
// from the caller's `n_obs` / `latent_dim`.
error_to_pyerr!(shape_error_to_pyerr, ndarray::ShapeError, DataError);
// A JSON payload the caller handed in (a saved model, a spec) that does not parse.
error_to_pyerr!(serde_json_error_to_pyerr, serde_json::Error, FormulaError);
