"""Sparse-autoencoder manifold fits, dictionary learning, and their audits.

Built on :mod:`gamfit`: :func:`sae_manifold_fit` and :class:`ManifoldSAE`,
sparse / linear dictionary fits, spectral and trust diagnostics, shape
censuses, structure discovery, layer transport, and crosscoder / behavior /
checkpoint-dynamics fits. ``gam_sae.torch`` (needs torch) holds the autograd
bridge, harvesting and interventions; ``gam_sae.identifiability`` the
identifiable-factor recipe; ``gam_sae.plot`` the matplotlib helpers.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from types import ModuleType as _ModuleType

from ._load import (
    load,
    loads,
    model_from_dict,
)
from ._rust import (
    Dictionary,
    adjudicate_atom_shape,
    fit_dictionary,
    shape_matched_control,
    shape_matched_control_f32,
)
from ._shape_census import (
    LabelShuffleMarginNull,
    ShapeControlledCensus,
    run_label_shuffle_margin_null,
    run_shape_controlled_census,
)
from ._linear_dictionary import (
    LinearDictionaryFit,
    linear_dictionary_fit,
)
from ._sae_spectral import (
    AtomRetentionEvidence,
    ChartInterpNullCalibration,
    ChartInterpNullCalibrationReport,
    ChartInterpNullProtocol,
    ChartInterpReadout,
    ChartInterpReport,
    ChartInterpStatisticValue,
    ComposedContract,
    ConditionalCoactivationInfluence,
    CoordinatePosterior,
    CouplingRobustnessCertificate,
    DoseResponseCalibrationReport,
    FisherEffectEvidence,
    HolonomyReport,
    StageContainment,
    VarianceChargeEvidence,
    WholeSetContainment,
    chart_interp_score,
    compose_contracts,
    conditional_coactivation_influence,
    coordinate_posterior_from_precision,
    coupling_robustness_certificate,
    dose_response_calibration,
    effect_weighted_retention,
    loop_holonomy,
    whole_set_containment,
)
from ._equivariant import (
    GaugeCompanion,
    gauge_companion,
    rho_so2,
    rho_so2_jvp,
    rho_so3,
    rho_so3_jvp,
)
from ._sae_manifold import (
    GumbelTemperatureSchedule,
    ManifoldSAE,
    flat_block_assignment,
    gumbel_geometric_schedule,
    gumbel_linear_schedule,
    gumbel_reciprocal_iter_schedule,
    sae_manifold_certify_external,
    sae_manifold_fit,
)
from ._sae_trust import (
    atom_trust_scores,
    sae_trust_diagnostics,
)
from ._structure_discovery import (
    atom_birth_gate,
    e_bh_dictionary_certificate,
    expected_resolution_budget,
    log_e_from_p_value,
    plan_probe_for_contested_claim,
    select_probe_by_expected_evidence,
    split_likelihood_log_e,
)
from ._layer_transport import (
    certify_chart_transfer,
    chart_transfer_operator,
    fit_transport,
    layer_transport_fit,
    layer_transport_ladder,
)
from ._manifold_crosscoder import (
    sae_crosscoder_fit,
)
from ._manifold_behavior import (
    sae_behavior_fit,
)
from ._checkpoint_dynamics import (
    sae_checkpoint_dynamics,
)
from ._intervention_calibration import (
    ChartCalibration,
    fit_chart_calibration,
)

__all__ = [
    "adjudicate_atom_shape",
    "atom_birth_gate",
    "atom_trust_scores",
    "AtomRetentionEvidence",
    "certify_chart_transfer",
    "chart_interp_score",
    "chart_transfer_operator",
    "ChartCalibration",
    "ChartInterpNullCalibration",
    "ChartInterpNullCalibrationReport",
    "ChartInterpNullProtocol",
    "ChartInterpReadout",
    "ChartInterpReport",
    "ChartInterpStatisticValue",
    "compose_contracts",
    "ComposedContract",
    "conditional_coactivation_influence",
    "ConditionalCoactivationInfluence",
    "coordinate_posterior_from_precision",
    "CoordinatePosterior",
    "coupling_robustness_certificate",
    "CouplingRobustnessCertificate",
    "Dictionary",
    "dose_response_calibration",
    "DoseResponseCalibrationReport",
    "e_bh_dictionary_certificate",
    "effect_weighted_retention",
    "expected_resolution_budget",
    "FisherEffectEvidence",
    "fit_chart_calibration",
    "fit_dictionary",
    "fit_transport",
    "flat_block_assignment",
    "gauge_companion",
    "GaugeCompanion",
    "gumbel_geometric_schedule",
    "gumbel_linear_schedule",
    "gumbel_reciprocal_iter_schedule",
    "GumbelTemperatureSchedule",
    "HolonomyReport",
    "LabelShuffleMarginNull",
    "layer_transport_fit",
    "layer_transport_ladder",
    "linear_dictionary_fit",
    "LinearDictionaryFit",
    "load",
    "loads",
    "log_e_from_p_value",
    "loop_holonomy",
    "ManifoldSAE",
    "model_from_dict",
    "plan_probe_for_contested_claim",
    "rho_so2",
    "rho_so2_jvp",
    "rho_so3",
    "rho_so3_jvp",
    "run_label_shuffle_margin_null",
    "run_shape_controlled_census",
    "sae_behavior_fit",
    "sae_checkpoint_dynamics",
    "sae_crosscoder_fit",
    "sae_manifold_certify_external",
    "sae_manifold_fit",
    "sae_trust_diagnostics",
    "select_probe_by_expected_evidence",
    "shape_matched_control",
    "shape_matched_control_f32",
    "ShapeControlledCensus",
    "split_likelihood_log_e",
    "StageContainment",
    "VarianceChargeEvidence",
    "whole_set_containment",
    "WholeSetContainment",
]

# Imported on first attribute access, so ``import gam_sae`` needs neither torch
# nor matplotlib.
_SUBMODULES = frozenset({"identifiability", "plot", "torch"})


def __getattr__(name: str) -> _ModuleType:
    if name in _SUBMODULES:
        return _import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
