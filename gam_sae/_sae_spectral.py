"""Contract composition, holonomy, coupling, retention, readout and dose diagnostics.

Every number is computed in Rust; this module packs the results into dataclasses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from ._binding import rust_module


# --------------------------------------------------------------------------- #
# SAEBench manifold-native metrics (chart-interp, dose-response, posterior)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChartInterpStatisticValue:
    circular_correlation: float
    signed_circular_correlation: float
    effective_weight: float


class ChartInterpNullProtocol(str, Enum):
    """Closed Rust-owned chart-null surrogate protocols."""

    MATCHED_SPECTRUM_GAUSSIAN_V1 = "matched_spectrum_gaussian_v1"


class ChartInterpReadout(str, Enum):
    """Coordinate readout repeated identically on observed and null data."""

    TOKEN_MEAN_PCA_PLANE_V1 = "token_mean_pca_plane_v1"
    FITTED_CHART_COORDINATE_V1 = "fitted_chart_coordinate_v1"


@dataclass(frozen=True)
class ChartInterpNullCalibration:
    """Complete null input; scalar null statistics are intentionally invalid."""

    protocol: ChartInterpNullProtocol
    readout: ChartInterpReadout
    seed: int
    expected_draws: int
    observation_draws: Sequence[Sequence[tuple[float, float, float]]]


@dataclass(frozen=True)
class ChartInterpNullCalibrationReport:
    statistic: str
    protocol: str
    readout: str
    null_kind: str
    draw_policy: str
    seed: int
    tail: str
    draws: int
    observed_statistic: float
    mean: float
    sd: float
    minimum: float
    q25: float
    median: float
    q75: float
    maximum: float
    z: float
    p_value: float
    monte_carlo_standard_error: float
    extreme_draws: int
    null_statistics: tuple[float, ...]


@dataclass(frozen=True)
class ChartInterpReport:
    """Provenance-complete calibration of one exact chart statistic (#2250)."""

    statistic: str
    observed: ChartInterpStatisticValue
    calibration: ChartInterpNullCalibrationReport
    significance_level: float
    verdict: str


def chart_interp_score(
    observations: list[tuple[float, float, float]],
    null_calibration: ChartInterpNullCalibration,
    significance_level: float,
) -> ChartInterpReport:
    """Calibrate chart interpretability against complete null readout ledgers.

    ``observations`` are ``(recovered_turns, label_turns, weight)`` triples: the
    recovered chart coordinate and its ground-truth cyclic label, both in turns
    (wrapped modulo one), and a non-negative posterior/evidence weight.
    ``null_calibration`` separately names the closed surrogate protocol and the
    coordinate readout repeated on observed and null data, then carries every
    complete draw ledger. Rust recomputes the same named statistic on each
    ledger; a p-value for an EV gap or adjacency score cannot enter this API.
    There is deliberately no scalar-only fallback."""
    payload = rust_module().chart_interp_score(
        [(float(t), float(y), float(w)) for t, y, w in observations],
        [
            [(float(t), float(y), float(w)) for t, y, w in draw]
            for draw in null_calibration.observation_draws
        ],
        null_calibration.protocol.value,
        null_calibration.readout.value,
        int(null_calibration.seed),
        int(null_calibration.expected_draws),
        float(significance_level),
    )
    observed = payload["observed"]
    calibration = payload["calibration"]
    return ChartInterpReport(
        statistic=str(payload["statistic"]),
        observed=ChartInterpStatisticValue(
            circular_correlation=float(observed["circular_correlation"]),
            signed_circular_correlation=float(
                observed["signed_circular_correlation"]
            ),
            effective_weight=float(observed["effective_weight"]),
        ),
        calibration=ChartInterpNullCalibrationReport(
            statistic=str(calibration["statistic"]),
            protocol=str(calibration["protocol"]),
            readout=str(calibration["readout"]),
            null_kind=str(calibration["null_kind"]),
            draw_policy=str(calibration["draw_policy"]),
            seed=int(calibration["seed"]),
            tail=str(calibration["tail"]),
            draws=int(calibration["draws"]),
            observed_statistic=float(calibration["observed_statistic"]),
            mean=float(calibration["mean"]),
            sd=float(calibration["sd"]),
            minimum=float(calibration["min"]),
            q25=float(calibration["q25"]),
            median=float(calibration["median"]),
            q75=float(calibration["q75"]),
            maximum=float(calibration["max"]),
            z=float(calibration["z"]),
            p_value=float(calibration["p_value"]),
            monte_carlo_standard_error=float(
                calibration["monte_carlo_standard_error"]
            ),
            extreme_draws=int(calibration["extreme_draws"]),
            null_statistics=tuple(
                float(value) for value in calibration["null_statistics"]
            ),
        ),
        significance_level=float(payload["significance_level"]),
        verdict=str(payload["verdict"]),
    )


@dataclass(frozen=True)
class DoseResponseCalibrationReport:
    """Output-Fisher dose-response calibration ledger (#1942 dose-response
    metric).

    ``slope_through_origin`` is the no-intercept weighted least-squares slope of
    measured nats on predicted output-Fisher nats and ``r2_through_origin`` its
    weighted R²; ``mean_measured_nats_per_arc_squared`` /
    ``cv_measured_nats_per_arc_squared`` are the weighted mean and coefficient
    of variation of measured nats per squared arc length, the local Fisher law.
    """

    slope_through_origin: float
    r2_through_origin: float
    mean_measured_nats_per_arc_squared: float
    cv_measured_nats_per_arc_squared: float
    effective_weight: float


def dose_response_calibration(
    observations: list[tuple[float, float, float, float]],
) -> DoseResponseCalibrationReport:
    """Fit the dose-response calibration ledger along a steered arc.

    ``observations`` are ``(arc_length, predicted_nats, measured_nats, weight)``
    rows: the unit-speed path coordinate, the local output-Fisher prediction in
    nats, the measured KL/behaviour change in nats, and a non-negative weight.
    All scoring is the audited Rust ``dose_response_calibration`` definition."""
    payload = rust_module().dose_response_calibration(
        [
            (float(s), float(p), float(m), float(w))
            for s, p, m, w in observations
        ]
    )
    return DoseResponseCalibrationReport(
        slope_through_origin=float(payload["slope_through_origin"]),
        r2_through_origin=float(payload["r2_through_origin"]),
        mean_measured_nats_per_arc_squared=float(
            payload["mean_measured_nats_per_arc_squared"]
        ),
        cv_measured_nats_per_arc_squared=float(
            payload["cv_measured_nats_per_arc_squared"]
        ),
        effective_weight=float(payload["effective_weight"]),
    )


@dataclass(frozen=True)
class CoordinatePosterior:
    """Per-coordinate Gaussian posterior inverted from a row-Hessian precision
    block the arrow solve already factors (#1942 posterior enabler).

    ``covariance_diag`` is the diagonal of the inverse-precision covariance,
    ``covariance_trace`` its trace, and ``precision_weight`` the evidence mass
    ``1 / trace`` that weights both manifold-native metrics.
    """

    mean: list[float]
    covariance_diag: list[float]
    covariance_trace: float
    precision_weight: float


def coordinate_posterior_from_precision(
    mean: Any,
    precision_row_major: Any,
) -> CoordinatePosterior:
    """Invert a row-Hessian precision block into a per-coordinate posterior.

    ``mean`` is the posterior mean coordinate and ``precision_row_major`` the
    row-major ``d x d`` precision (inverse-covariance) block. The inversion and
    trace are computed by the audited Rust
    ``coordinate_posterior_from_precision``."""
    mean_vec = [float(v) for v in np.asarray(mean, dtype=np.float64).ravel()]
    precision_vec = [
        float(v) for v in np.asarray(precision_row_major, dtype=np.float64).ravel()
    ]
    payload = rust_module().coordinate_posterior_from_precision(mean_vec, precision_vec)
    return CoordinatePosterior(
        mean=[float(v) for v in payload["mean"]],
        covariance_diag=[float(v) for v in payload["covariance_diag"]],
        covariance_trace=float(payload["covariance_trace"]),
        precision_weight=float(payload["precision_weight"]),
    )


# --------------------------------------------------------------------------- #
# Contract composition / loop holonomy
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ComposedContract:
    """End-to-end shadowing bound from composing a contract chain."""

    total_defect: float
    per_stage_contribution: list[float]
    domain_ok: bool


@dataclass(frozen=True)
class StageContainment:
    """One stage's entry requirement in a whole-set containment claim.

    Every true and realized trajectory from the initial ball enters the stage
    within ``required_radius = nominal_offset + nominal_spread + drift`` of the
    certificate's center; ``contained`` is whether that radius plus its
    ``rounding_band`` fits the stage's domain radius.
    """

    nominal_spread: float
    drift: float
    nominal_offset: float
    required_radius: float
    rounding_band: float
    contained: bool


@dataclass(frozen=True)
class WholeSetContainment:
    """A contract chain's shadowing bound checked over a declared ball of inputs."""

    composed: ComposedContract
    initial_radius: float
    stages: list[StageContainment]
    contained: bool


@dataclass(frozen=True)
class HolonomyReport:
    """Net ``O(2)`` element of a closed loop of circle isometries."""

    loop_len: int
    net_sign: int
    net_angle: float
    is_trivial: bool
    angle_tolerance: float


def _contract_tuples(chain: list[tuple[str, float, float, float]]) -> list[tuple[str, float, float, float]]:
    return [(str(n), float(dr), float(de), float(li)) for n, dr, de, li in chain]


def _composed_contract(payload: dict[str, Any]) -> ComposedContract:
    return ComposedContract(
        total_defect=float(payload["total_defect"]),
        per_stage_contribution=[float(v) for v in payload["per_stage_contribution"]],
        domain_ok=bool(payload["domain_ok"]),
    )


def compose_contracts(chain: list[tuple[str, float, float, float]]) -> ComposedContract:
    """Compose a chain of ``(name, domain_radius, defect, lipschitz)`` contracts
    into one end-to-end shadowing bound."""
    return _composed_contract(rust_module().compose_contracts(_contract_tuples(chain)))


def whole_set_containment(
    chain: list[tuple[str, float, float, float]],
    initial_radius: float,
    nominal_offsets: list[float],
) -> WholeSetContainment:
    """Check that a ``(name, domain_radius, defect, lipschitz)`` contract chain's
    shadowing bound holds for every input within ``initial_radius`` of the
    nominal input, not only at the nominal input.

    ``nominal_offsets[k]`` is stage ``k + 1``'s declared distance from the
    nominal trajectory to the center of its certified ball (0 when the
    certificate was built about the nominal trajectory). Every validation
    happens in Rust.
    """
    payload = rust_module().whole_set_containment(
        _contract_tuples(chain),
        float(initial_radius),
        [float(v) for v in nominal_offsets],
    )
    return WholeSetContainment(
        composed=_composed_contract(payload["composed"]),
        initial_radius=float(payload["initial_radius"]),
        stages=[
            StageContainment(
                nominal_spread=float(stage["nominal_spread"]),
                drift=float(stage["drift"]),
                nominal_offset=float(stage["nominal_offset"]),
                required_radius=float(stage["required_radius"]),
                rounding_band=float(stage["rounding_band"]),
                contained=bool(stage["contained"]),
            )
            for stage in payload["stages"]
        ],
        contained=bool(payload["contained"]),
    )


def loop_holonomy(
    edges: list[tuple[int, float]],
    defects: list[float],
) -> HolonomyReport:
    """Compose a closed loop of ``(sign, angle)`` circle isometries and report
    the net ``O(2)`` element with its measure-don't-latch triviality verdict."""
    edge_pairs = [(int(s), float(a)) for s, a in edges]
    payload = rust_module().loop_holonomy(edge_pairs, [float(d) for d in defects])
    return HolonomyReport(
        loop_len=int(payload["loop_len"]),
        net_sign=int(payload["net_sign"]),
        net_angle=float(payload["net_angle"]),
        is_trivial=bool(payload["is_trivial"]),
        angle_tolerance=float(payload["angle_tolerance"]),
    )


# --------------------------------------------------------------------------- #
# Coactivation conditionality (influence function + robustness certificate)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConditionalCoactivationInfluence:
    """Per-row influence contributions for the conditional coactivation
    probability ``P(gate_j active | gate_i active)`` over the selected sample."""

    conditional_probability: float
    active_mass_i: float
    psi: list[float]
    normalized_weights: list[float]


def conditional_coactivation_influence(
    active_i: Any,
    active_j: Any,
    rows: Any,
    likelihood_weights: Any,
) -> ConditionalCoactivationInfluence:
    """Weighted conditional coactivation probability and its per-row influence
    values over the selected ``rows`` with honesty ``likelihood_weights``."""
    payload = rust_module().conditional_coactivation_influence(
        [bool(v) for v in active_i],
        [bool(v) for v in active_j],
        [int(v) for v in rows],
        [float(v) for v in likelihood_weights],
    )
    return ConditionalCoactivationInfluence(
        conditional_probability=float(payload["conditional_probability"]),
        active_mass_i=float(payload["active_mass_i"]),
        psi=[float(v) for v in payload["psi"]],
        normalized_weights=[float(v) for v in payload["normalized_weights"]],
    )


@dataclass(frozen=True)
class CouplingRobustnessCertificate:
    """Weighted-Pearson coupling influence and its KL-robustness certificate.

    ``robustness_radius_epsilon`` is the certified radius ``epsilon*`` and
    ``worst_case_coupling`` the first-order lower bound after a KL-``epsilon``
    distribution shift.
    """

    rho: float
    psi: list[float]
    normalized_weights: list[float]
    influence_variance: float
    influence_mean_abs: float
    robustness_radius_epsilon: float
    epsilon: float
    worst_case_coupling: float


def coupling_robustness_certificate(
    gate_i: Any,
    gate_j: Any,
    rows: Any,
    likelihood_weights: Any,
    epsilon: float = 0.0,
) -> CouplingRobustnessCertificate:
    """Weighted-Pearson coupling ``rho``, its influence function, and the
    KL-robustness certificate (radius ``epsilon*`` + worst-case coupling)."""
    payload = rust_module().coupling_robustness_certificate(
        [float(v) for v in gate_i],
        [float(v) for v in gate_j],
        [int(v) for v in rows],
        [float(v) for v in likelihood_weights],
        float(epsilon),
    )
    return CouplingRobustnessCertificate(
        rho=float(payload["rho"]),
        psi=[float(v) for v in payload["psi"]],
        normalized_weights=[float(v) for v in payload["normalized_weights"]],
        influence_variance=float(payload["influence_variance"]),
        influence_mean_abs=float(payload["influence_mean_abs"]),
        robustness_radius_epsilon=float(payload["robustness_radius_epsilon"]),
        epsilon=float(payload["epsilon"]),
        worst_case_coupling=float(payload["worst_case_coupling"]),
    )


# --------------------------------------------------------------------------- #
# Effect-weighted retention ledger (variance charge OR Fisher local-KL effect)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VarianceChargeEvidence:
    """Reconstruction charge ledger for one atom (all quantities in nats)."""

    delta_deviance: float
    charge: float
    margin: float


@dataclass(frozen=True)
class FisherEffectEvidence:
    """Streaming Fisher local-KL effect ledger for one atom (nats)."""

    atom: int
    mean_fisher_quadratic_kl_nats: float
    total_fisher_quadratic_kl_nats: float
    max_fisher_quadratic_kl_nats: float
    n_firings: int
    threshold_nats: float
    margin: float


@dataclass(frozen=True)
class AtomRetentionEvidence:
    """Per-atom retention verdict: an OR of the variance and Fisher ledgers."""

    atom: int
    variance: VarianceChargeEvidence | None
    effect: FisherEffectEvidence | None
    retained_by_variance: bool
    retained_by_effect: bool
    retained: bool


def effect_weighted_retention(
    variance: list[tuple[float, float] | None],
    firings: list[tuple[int, float]],
) -> list[AtomRetentionEvidence]:
    """Per-atom effect-weighted retention. ``variance[a]`` is the optional
    ``(delta_deviance_nats, charge_nats)`` charge evidence for atom ``a`` (list
    length = atom count); ``firings`` are streamed ``(atom, fisher_local_kl_nats)``
    contributions that build the Fisher effect ledger. Retention is the OR of the
    variance margin and the Fisher-effect margin, ``total_fisher_quadratic_kl_nats
    - threshold_nats`` (the summed local-KL over the per-atom one-degree BIC
    price)."""
    variance_payload = [
        None if entry is None else (float(entry[0]), float(entry[1]))
        for entry in variance
    ]
    firings_payload = [(int(atom), float(kl)) for atom, kl in firings]
    payload = rust_module().effect_weighted_retention(variance_payload, firings_payload)
    out: list[AtomRetentionEvidence] = []
    for row in payload["atoms"]:
        variance_row = row["variance"]
        effect_row = row["effect"]
        out.append(
            AtomRetentionEvidence(
                atom=int(row["atom"]),
                variance=None
                if variance_row is None
                else VarianceChargeEvidence(
                    delta_deviance=float(variance_row["delta_deviance"]),
                    charge=float(variance_row["charge"]),
                    margin=float(variance_row["margin"]),
                ),
                effect=None
                if effect_row is None
                else FisherEffectEvidence(
                    atom=int(effect_row["atom"]),
                    mean_fisher_quadratic_kl_nats=float(
                        effect_row["mean_fisher_quadratic_kl_nats"]
                    ),
                    total_fisher_quadratic_kl_nats=float(
                        effect_row["total_fisher_quadratic_kl_nats"]
                    ),
                    max_fisher_quadratic_kl_nats=float(
                        effect_row["max_fisher_quadratic_kl_nats"]
                    ),
                    n_firings=int(effect_row["n_firings"]),
                    threshold_nats=float(effect_row["threshold_nats"]),
                    margin=float(effect_row["margin"]),
                ),
                retained_by_variance=bool(row["retained_by_variance"]),
                retained_by_effect=bool(row["retained_by_effect"]),
                retained=bool(row["retained"]),
            )
        )
    return out
