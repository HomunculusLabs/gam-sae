//! Parity tests: the Rust description-length surface must reproduce the
//! hand-verified `Manifold-SAE experiments/mdl_ladder/mdl.py` reference numbers
//! exactly.

use super::{
    BirthMdlPrescreen, BirthPriorityInconclusive, BirthProposalPriority, birth_proposal_priority,
    scalar_rate_bits,
};
use gam_math::special::log2_binomial_coefficient;

/// The finite priority of a firing candidate with a positive noise floor.
fn priority_bits(p: &BirthMdlPrescreen) -> f64 {
    birth_proposal_priority(p)
        .bits()
        .expect("a firing candidate with a positive noise floor has a finite priority")
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn primitives_match_mdl_reference() {
    assert!(close(scalar_rate_bits(1.0, 0.25), 1.0, 1e-12));
    assert!(close(scalar_rate_bits(1.0, 1.0), 0.0, 1e-12));
    assert!(scalar_rate_bits(1.0, 0.0).is_infinite());
    assert!(close(scalar_rate_bits(0.0, 0.5), 0.0, 1e-12));
    // selection bits = log2 C(G, k)
    assert!(close(log2_binomial_coefficient(4096, 1), 12.0, 1e-9));
    assert!(close(log2_binomial_coefficient(32, 4), 15.13410540, 1e-6));
    assert!(close(log2_binomial_coefficient(10, 0), 0.0, 1e-12));
    assert!(close(log2_binomial_coefficient(0, 3), 0.0, 1e-12));
    // k capped at G
    assert!(close(log2_binomial_coefficient(4, 9), log2_binomial_coefficient(4, 4), 1e-12));
}

/// #2233 closed-form birth pre-screen: hand-computed crossover on a planted
/// spectrum. A circle (span 2, no code savings, support-only win) pays; a torus
/// (span 4, rich basis) at a tiny activation rate does NOT.
#[test]
fn birth_prescreen_matches_hand_computed_crossover() {
    // Shared config: N=1000 tokens, P=8 channels, G=1024 atoms, L0=32 active.
    // log₂(N) = ln(1000)/ln(2) and log₂(G/L0) = log₂(32) = 5 exactly.
    let log2_n = 1000.0_f64.log2();
    let log2_g_over_l0 = (1024.0_f64 / 32.0).log2();
    assert!((log2_g_over_l0 - 5.0).abs() < 1e-12);

    // --- Circle: span ŝ=2, d=1, m=3. Code term (ŝ−d−1)=0 ⇒ support-only win. ---
    // λ̂=3, δ=1 (scalar rate ½log₂(3), unused here since the code coefficient is 0).
    let circle = BirthMdlPrescreen {
        rho: 0.1,
        span: 2.0,
        intrinsic_dim: 1,
        basis_size: 3,
        signal_var: 3.0,
        noise_floor: 1.0,
        n_tokens: 1000.0,
        p_out: 8,
        g_dict: 1024,
        l0: 32.0,
    };
    // saving = ρN·[0 + (s−1)·log₂(G/L0)] = 0.1·1000·(1·5) = 500.
    // surcharge = (m−s)·P·½·log₂(N) = (3−2)·8·0.5·log₂(1000).
    let expected_circle = 0.1 * 1000.0 * 5.0 - (3.0 - 2.0) * 8.0 * 0.5 * log2_n;
    let got_circle = priority_bits(&circle);
    assert!(
        (got_circle - expected_circle).abs() < 1e-9,
        "circle pre-screen bits {got_circle} != hand value {expected_circle}"
    );
    assert!(got_circle > 0.0, "a firing circle must pay: {got_circle}");

    // --- Torus at tiny ρ: span ŝ=4, d=2, m=25. Rich basis, negligible firing. ---
    let torus = BirthMdlPrescreen {
        rho: 0.001,
        span: 4.0,
        intrinsic_dim: 2,
        basis_size: 25,
        signal_var: 3.0,
        noise_floor: 1.0,
        n_tokens: 1000.0,
        p_out: 8,
        g_dict: 1024,
        l0: 32.0,
    };
    // code coeff (s−d−1)=1, scalar rate = ½log₂(3); support=(4−1)·5=15.
    let scalar_rate = 0.5 * 3.0_f64.log2();
    let expected_torus = 0.001 * 1000.0 * (scalar_rate + 15.0) - (25.0 - 4.0) * 8.0 * 0.5 * log2_n;
    let got_torus = priority_bits(&torus);
    assert!(
        (got_torus - expected_torus).abs() < 1e-9,
        "torus pre-screen bits {got_torus} != hand value {expected_torus}"
    );
    assert!(
        got_torus < 0.0,
        "a tiny-ρ rich torus must not pay (deferred): {got_torus}"
    );

    assert!((scalar_rate_bits(3.0, 1.0) - scalar_rate).abs() < 1e-12);
}

/// #2233 signed-dictionary regression: a HIGH-CODIMENSION birth whose curved basis
/// is NARROWER than the flat span it replaces (`m < ŝ`) must be CREDITED the exact
/// dictionary saving `+(ŝ−m)·P·½log₂N`, not clamped to zero. This is the theorem's
/// principal win for a manifold spanning many ambient directions on a compact basis
/// (a shell/high-genus kind), which an earlier `(m−ŝ).max(0)` clamp defers
/// indefinitely. The priority only orders proposals and certifies nothing
/// (#2933 F22); the e-process gate stays sole arbiter.
#[test]
fn birth_prescreen_credits_dictionary_saving_when_basis_narrower_than_span() {
    // ŝ=8 ambient span, compact basis m=5 (< ŝ), d=2. N=1000, P=8, G=1024, L0=32.
    let p = BirthMdlPrescreen {
        rho: 0.05,
        span: 8.0,
        intrinsic_dim: 2,
        basis_size: 5,
        signal_var: 3.0,
        noise_floor: 1.0,
        n_tokens: 1000.0,
        p_out: 8,
        g_dict: 1024,
        l0: 32.0,
    };
    let log2_n = 1000.0_f64.log2();
    // saving = ρN·[(ŝ−d−1)·½log₂3 + (ŝ−1)·log₂(G/L0)]
    let code = (8.0 - 2.0 - 1.0) * scalar_rate_bits(3.0, 1.0);
    let support = (8.0 - 1.0) * (1024.0_f64 / 32.0).log2();
    let saving = 0.05 * 1000.0 * (code + support);
    // signed dictionary delta = (m−ŝ)·P·½log₂N = (5−8)·8·½·log₂N  (NEGATIVE ⇒ saving)
    let dict_delta = (5.0 - 8.0) * 8.0 * 0.5 * log2_n;
    let expected = saving - dict_delta; // saving − (negative) = saving + |dict_delta|
    let got = priority_bits(&p);
    assert!(
        (got - expected).abs() < 1e-9,
        "signed-dictionary bits {got} != hand value {expected}"
    );
    // The dictionary term is a genuine SAVING: the prediction strictly exceeds the
    // code+support saving alone (the old clamp would have returned exactly `saving`).
    assert!(
        got > saving + 1.0,
        "a narrower-than-span basis (m<ŝ) must be CREDITED the dictionary saving: \
         got {got}, saving-alone {saving} (a zero-clamp regression)"
    );
    // Monotonicity: an even narrower basis earns a strictly larger saving.
    let narrower = priority_bits(&BirthMdlPrescreen { basis_size: 3, ..p });
    assert!(
        narrower > got,
        "a narrower basis must earn a larger dictionary saving: m=3 {narrower} <= m=5 {got}"
    );
}

/// #2233 Task 2 — the per-kind crossover table over the six zoo geometry
/// classes. The theorem's split: a kind with ambient span exactly `d+1`
/// (circle, sphere, Möbius, swiss sheet) wins Eq-4 bits through SUPPORT (+
/// residual) ONLY — its code coefficient `s−d−1` is zero — while a kind with
/// `s > d+1` (torus `s=4,d=2`, helix `s=3,d=1`) carries a strictly positive
/// CODE saving on top.
///
/// The code term is the only λ̂-dependent piece of the closed form, so the
/// class split has a sharp empirical discriminator that needs no term
/// plumbing: the predicted bits of a support-only kind are INVARIANT to the
/// birth direction's signal variance, while torus/helix strictly increase in
/// it by exactly `(s−d−1)·ρN·Δ(½log₂(λ̂/δ))`.
#[test]
fn per_kind_crossover_table_splits_code_vs_support_classes_2233() {
    // Shared budget: N=2000 tokens, P=8 channels, G=1024 atoms, L0=32 active,
    // firing rate ρ=0.05, noise floor δ=1.
    let (n_tokens, p_out, g_dict, l0, rho, noise) =
        (2000.0_f64, 8usize, 1024usize, 32.0_f64, 0.05_f64, 1.0_f64);
    let log2_n = n_tokens.log2();
    let log2_g_over_l0 = (g_dict as f64 / l0).log2();

    // (label, span s, intrinsic d, basis m): circle/sphere/torus READ the
    // production span→topology map rather than transcribing it. #2749 — the
    // transcription that used to live here outlived the `(lat, lon)` chart it
    // copied, and went on asserting the class structure at a sphere width (7) no
    // constructor could build. Möbius and the swiss sheet share the sphere
    // band's budget at their common (s=3, d=2); the helix is a d=1 closed curve
    // winding through 3 ambient directions on the circle basis.
    let priced = |span: f64| -> (usize, usize) {
        let plan = crate::manifold::SaeAtomGeometryPlan::curved_prescreen_atom_for_span(span)
            .expect("the production pre-screen map must build its atom");
        (
            plan.intrinsic_dim(),
            plan.basis_size().expect("a built plan has a width"),
        )
    };
    let (circle_d, circle_m) = priced(2.0);
    let (sphere_d, sphere_m) = priced(3.0);
    let (torus_d, torus_m) = priced(4.0);
    let kinds: [(&str, f64, usize, usize); 6] = [
        ("circle", 2.0, circle_d, circle_m),
        ("sphere", 3.0, sphere_d, sphere_m),
        ("mobius", 3.0, sphere_d, sphere_m),
        ("swiss_sheet", 3.0, sphere_d, sphere_m),
        ("torus", 4.0, torus_d, torus_m),
        ("helix", 3.0, 1, circle_m),
    ];

    let prescreen = |span: f64, d: usize, m: usize, signal_var: f64| BirthMdlPrescreen {
        rho,
        span,
        intrinsic_dim: d,
        basis_size: m,
        signal_var,
        noise_floor: noise,
        n_tokens,
        p_out,
        g_dict,
        l0,
    };

    for &(label, span, d, m) in &kinds {
        let code_coefficient = span - d as f64 - 1.0;
        let low = priority_bits(&prescreen(span, d, m, 3.0));
        let high = priority_bits(&prescreen(span, d, m, 300.0));
        let support_only_value = rho * n_tokens * (span - 1.0) * log2_g_over_l0
            - (m as f64 - span) * p_out as f64 * 0.5 * log2_n;
        match label {
            // s = d+1: SUPPORT-only class. No code saving at any signal level,
            // and the closed form reduces exactly to support − dictionary.
            "circle" | "sphere" | "mobius" | "swiss_sheet" => {
                assert!(
                    code_coefficient.abs() < 1e-12,
                    "{label}: span {span} with d={d} must sit exactly at s=d+1"
                );
                assert!(
                    (high - low).abs() < 1e-9,
                    "{label} is support-only; predicted bits must be invariant \
                     to signal variance (low={low}, high={high})"
                );
                assert!(
                    (low - support_only_value).abs() < 1e-9,
                    "{label}: support-only closed form mismatch: got {low}, \
                     expected {support_only_value}"
                );
            }
            // s > d+1: torus and helix carry a strictly positive CODE term.
            "torus" | "helix" => {
                assert!(
                    code_coefficient >= 1.0 - 1e-12,
                    "{label}: span {span} with d={d} must have s−d−1 ≥ 1"
                );
                let rate_low = scalar_rate_bits(3.0, noise);
                let rate_high = scalar_rate_bits(300.0, noise);
                let expected_gain = code_coefficient * rho * n_tokens * (rate_high - rate_low);
                assert!(
                    high - low > 0.0,
                    "{label} must strictly gain code bits with signal variance \
                     (low={low}, high={high})"
                );
                assert!(
                    ((high - low) - expected_gain).abs() < 1e-9,
                    "{label}: code gain {} != (s−d−1)·ρN·Δrate {}",
                    high - low,
                    expected_gain
                );
                assert!(
                    low - support_only_value > 0.0,
                    "{label} must beat its own support-only baseline even at \
                     modest signal (code term strictly positive)"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// #2933 F22: where the old closed form returned NaN the priority returns a typed
/// `Inconclusive`, and zero occupancy is simplified before any rate is evaluated.
#[test]
fn birth_priority_is_inconclusive_instead_of_nan_2933() {
    let audit_case = BirthMdlPrescreen {
        rho: 0.1,
        span: 2.0,
        intrinsic_dim: 1,
        basis_size: 3,
        signal_var: 3.0,
        noise_floor: 0.0,
        n_tokens: 1000.0,
        p_out: 8,
        g_dict: 1024,
        l0: 32.0,
    };
    let unbounded = BirthProposalPriority::Inconclusive(BirthPriorityInconclusive::UnboundedCodeRate);
    // ŝ−d−1 = 0 against an unbounded rate was 0·∞ = NaN. Both arms send the same
    // number of scalars at an unbounded rate, so no finite difference exists.
    assert_eq!(birth_proposal_priority(&audit_case), unbounded);
    // A non-integer span on the same zero floor is inconclusive for the same reason.
    assert_eq!(
        birth_proposal_priority(&BirthMdlPrescreen {
            span: 1.5,
            ..audit_case
        }),
        unbounded
    );
    // Zero occupancy transmits nothing: the divergent rate is never reached and the
    // priority is exactly the signed dictionary term.
    let silent = BirthMdlPrescreen {
        rho: 0.0,
        ..audit_case
    };
    let dictionary_only = 0.0 - (3.0 - 2.0) * 8.0 * 0.5 * 1000.0_f64.log2();
    assert_eq!(
        birth_proposal_priority(&silent),
        BirthProposalPriority::Bits(dictionary_only)
    );
    // No signal on a zero floor has a zero rate, not an unbounded one.
    let no_signal = birth_proposal_priority(&BirthMdlPrescreen {
        signal_var: 0.0,
        ..audit_case
    });
    assert!(no_signal.bits().is_some_and(f64::is_finite), "{no_signal:?}");
    // Out-of-domain fields are refused, never clamped into a number.
    let invalid = BirthProposalPriority::Inconclusive(BirthPriorityInconclusive::InvalidInput);
    for bad in [
        BirthMdlPrescreen {
            rho: f64::NAN,
            ..audit_case
        },
        BirthMdlPrescreen {
            rho: 1.5,
            ..audit_case
        },
        BirthMdlPrescreen {
            span: f64::INFINITY,
            ..audit_case
        },
        BirthMdlPrescreen {
            noise_floor: -1.0,
            ..audit_case
        },
        BirthMdlPrescreen {
            signal_var: f64::NAN,
            ..audit_case
        },
    ] {
        assert_eq!(birth_proposal_priority(&bad), invalid, "{bad:?}");
    }
}

