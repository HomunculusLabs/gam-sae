"""The spectral facade passes shapes and dicts through correctly on tiny data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gam_sae import (
    compose_contracts,
    conditional_coactivation_influence,
    coupling_robustness_certificate,
    effect_weighted_retention,
    loop_holonomy,
    whole_set_containment,
)


def test_compose_contracts_smoke():
    chain = [
        ("encode", 1.0, 0.01, 1.2),
        ("transport", 1.0, 0.02, 0.9),
        ("decode", 1.0, 0.005, 1.0),
    ]
    composed = compose_contracts(chain)
    assert len(composed.per_stage_contribution) == 3
    assert composed.total_defect == pytest.approx(sum(composed.per_stage_contribution))
    assert isinstance(composed.domain_ok, bool)


def test_whole_set_containment_smoke():
    chain = [
        ("encode", 1.0, 0.01, 1.2),
        ("transport", 1.0, 0.02, 0.9),
        ("decode", 1.0, 0.005, 1.0),
    ]
    held = whole_set_containment(chain, 0.1, [0.0, 0.0, 0.0])
    assert held.composed == compose_contracts(chain)
    assert len(held.stages) == 3
    # Stage 1 is entered at the initial radius; stage 2 at 0.1 * 1.2 + 0.01.
    assert held.stages[0].required_radius == pytest.approx(0.1)
    assert held.stages[1].required_radius == pytest.approx(0.13)
    assert all(stage.rounding_band >= 0.0 for stage in held.stages)
    assert held.contained
    # Positive control: an offset that carries stage 2's entry past its domain radius.
    far = whole_set_containment(chain, 0.1, [0.0, 0.95, 0.0])
    assert far.stages[0].contained and not far.stages[1].contained
    assert not far.contained
    # An offset count that differs from the chain length is refused in Rust.
    with pytest.raises(ValueError):
        whole_set_containment(chain, 0.1, [0.0, 0.0])
    # A NaN domain radius fails closed: refused in Rust, never reported as contained.
    with pytest.raises(ValueError):
        whole_set_containment([("encode", float("nan"), 0.01, 1.2)], 0.1, [0.0])


def test_loop_holonomy_smoke():
    # A trivial rotation loop that returns to identity.
    edges = [(1, 0.5), (1, -0.5)]
    defects = [0.01, 0.01]
    report = loop_holonomy(edges, defects)
    assert report.loop_len == 2
    assert report.net_sign == 1
    assert report.net_angle == pytest.approx(0.0, abs=1e-9)
    assert report.is_trivial
    # A single reflection is never trivial.
    reflect = loop_holonomy([(-1, 0.0)], [0.0])
    assert reflect.net_sign == -1
    assert not reflect.is_trivial


def test_conditional_coactivation_influence_smoke():
    # gate_j fires on exactly the rows where gate_i fires -> P(j|i) == 1.
    active_i = [True, True, False, True, False]
    active_j = [True, True, False, True, False]
    rows = [0, 1, 2, 3, 4]
    weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    report = conditional_coactivation_influence(active_i, active_j, rows, weights)
    assert report.conditional_probability == pytest.approx(1.0)
    assert report.active_mass_i > 0.0
    assert len(report.psi) == len(rows)
    assert len(report.normalized_weights) == len(rows)
    assert all(math.isfinite(v) for v in report.psi)


def test_coupling_robustness_certificate_smoke():
    rng = np.random.default_rng(4)
    gate_i = rng.standard_normal(48)
    gate_j = gate_i + 0.1 * rng.standard_normal(48)  # strongly coupled
    rows = list(range(48))
    weights = [1.0] * 48
    cert = coupling_robustness_certificate(gate_i, gate_j, rows, weights, epsilon=0.05)
    assert -1.0 <= cert.rho <= 1.0
    assert cert.rho > 0.0
    assert cert.robustness_radius_epsilon >= 0.0
    assert cert.epsilon == pytest.approx(0.05)
    assert math.isfinite(cert.worst_case_coupling)
    assert len(cert.psi) == len(rows)


def test_effect_weighted_retention_smoke():
    # atom 0: variance charge clears its budget -> retained_by_variance.
    # atom 1: only Fisher-effect firings -> retained_by_effect (or not), never crashes.
    variance = [(5.0, 1.0), None]
    firings = [(0, 0.0), (1, 8.0), (1, 8.0)]
    atoms = effect_weighted_retention(variance, firings)
    assert len(atoms) == 2
    assert atoms[0].atom == 0
    assert atoms[0].retained_by_variance
    assert atoms[0].retained
    assert isinstance(atoms[1].retained, bool)
