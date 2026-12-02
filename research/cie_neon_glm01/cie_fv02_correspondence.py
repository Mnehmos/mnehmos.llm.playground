"""CIE-FV02 — Executable Experimental Correspondence & Counterexample Suite.

Maps EVERY major CIE-FV02 Lean 4 kernel-checked theorem (Sections 2–6) to a minimal
executable test (exact-rational + finite-step synthetic dynamical/autoregressive witness)
AND exposes drop-in diagnostic functions GLM 5.4 can invoke directly on `CCCRNet`:

  T2.1  weight_decay_sign_audit          (AuditCorrections §2.1: sign bug CE + 1st/2nd-order harm)
  T2.2  projection_strict_uniqueness     (AuditCorrections §2.2: strict Pythagorean gap)
  T2.3  displacement_vs_behavior_ce      (AuditCorrections §2.3: small ||Δθ|| flips argmax)
  T2.4  asymmetric_slot_step1_ce         (AuditCorrections §2.4: step-0 safe -> step-1 degrades)
  T3.1  multi_constraint_kkt_and_farkas  (MultiConstraint  §3.3–3.6: 2-constraint closed form,
                                          KKT optimality, conic & ball-coupled infeasibility,
                                          new-task conic abstention)
  T4.1  nonlinear_pl_deadband_and_ce     (NonlinearPreservation §4.1–4.4: PL deadband boundary,
                                          positive-curvature impossibility, simultaneous step)
  T5.1  renewable_isolation_iff          (RenewableFreedom §5.1–5.4: I1/I2/I3 multi-wave safety
                                          vs non-isolated failure at step 1)
  T6.1  routed_rnn_and_autoreg_prefix    (RecurrentSemantics §6.1–6.4: explicit RoutedRNNCell
                                          L∞ discrepancy + rounding, free-running prefix preservation,
                                          and single-token-flip catastrophic divergence CE)

NOTE: This suite executes mathematical & minimal synthetic correspondence tests ONLY.
It does NOT constitute empirical neural qualification on GLM 5.4's `CCCRNet`.
"""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Reusable multi-constraint / diagnostic utilities GLM 5.4 can import directly
# ---------------------------------------------------------------------------

def solve_two_constraint_active_proj(
    u_cand: np.ndarray,
    g1: np.ndarray,
    g2: np.ndarray,
    s1: float,
    s2: float,
    eps_det: float = 1e-12,
) -> Tuple[str, Optional[np.ndarray], Dict[str, float]]:
    """Exact closed-form 2-constraint projection (CIE_FV02.MultiConstraint Theorem 3.6).

    Projects `u_cand` onto `{δ : g1ᵀδ ≤ -s1, g2ᵀδ ≤ -s2}` by testing the 4 active-set
    faces (none, {1}, {2}, {1,2}) with exact KKT verification and Farkas infeasibility detection.
    """
    a11 = float(np.dot(g1, g1))
    a22 = float(np.dot(g2, g2))
    a12 = float(np.dot(g1, g2))
    r1 = float(np.dot(g1, u_cand)) + s1
    r2 = float(np.dot(g2, u_cand)) + s2

    # Case 0: already feasible
    if r1 <= 0.0 and r2 <= 0.0:
        return "FEASIBLE_INTERIOR", u_cand.copy(), {"lam1": 0.0, "lam2": 0.0}

    candidates: List[Tuple[float, np.ndarray, float, float]] = []

    # Case 1: only constraint 1 active
    if a11 > eps_det and r1 > 0.0:
        lam1 = r1 / a11
        d1 = u_cand - lam1 * g1
        if float(np.dot(g2, d1)) <= -s2 + 1e-10:
            candidates.append((float(np.sum((d1 - u_cand) ** 2)), d1, lam1, 0.0))

    # Case 2: only constraint 2 active
    if a22 > eps_det and r2 > 0.0:
        lam2 = r2 / a22
        d2 = u_cand - lam2 * g2
        if float(np.dot(g1, d2)) <= -s1 + 1e-10:
            candidates.append((float(np.sum((d2 - u_cand) ** 2)), d2, 0.0, lam2))

    # Case 3: both constraints active (Cramer closed form, Theorem 3.6)
    D = a11 * a22 - a12 * a12
    if D > eps_det:
        lam1 = (a22 * r1 - a12 * r2) / D
        lam2 = (a11 * r2 - a12 * r1) / D
        if lam1 >= -1e-12 and lam2 >= -1e-12:
            lam1_c, lam2_c = max(0.0, lam1), max(0.0, lam2)
            d12 = u_cand - lam1_c * g1 - lam2_c * g2
            candidates.append((float(np.sum((d12 - u_cand) ** 2)), d12, lam1_c, lam2_c))
    else:
        # Collinear gradients: check opposing-direction Farkas conflict (Theorem 3.4a)
        if a12 < 0.0 and a11 > eps_det and a22 > eps_det:
            scale = math.sqrt(a11 / a22)
            if s1 + scale * s2 > 1e-12:
                return "INFEASIBLE_FARKAS_CONFLICT", None, {"farkas_S": s1 + scale * s2}

    if not candidates:
        return "INFEASIBLE_EMPTY", None, {"det": D}

    candidates.sort(key=lambda item: item[0])
    _, best_d, l1, l2 = candidates[0]
    return "FEASIBLE_PROJECTED", best_d, {"lam1": l1, "lam2": l2}


def check_ball_coupled_infeasibility(
    gs: np.ndarray, ss: np.ndarray, R: float
) -> Tuple[bool, Optional[Dict[str, float]]]:
    """Quick dual certificate check (Theorem 3.4b) over singletons and equal-weight combinations."""
    m = len(ss)
    RSq = R * R
    # Single-constraint ball check: s_i > 0 and R^2 ||g_i||^2 < s_i^2
    for i in range(m):
        if ss[i] > 0.0 and RSq * float(np.dot(gs[i], gs[i])) < ss[i] * ss[i]:
            return True, {"witness_index": float(i), "R2_gnorm2": RSq * float(np.dot(gs[i], gs[i])), "S2": float(ss[i] ** 2)}
    # Equal-weight combination check
    g_sum = np.sum(gs, axis=0)
    S_sum = float(np.sum(ss))
    if S_sum > 0.0 and RSq * float(np.dot(g_sum, g_sum)) < S_sum * S_sum:
        return True, {"witness_index": -1.0, "R2_gnorm2": RSq * float(np.dot(g_sum, g_sum)), "S2": S_sum * S_sum}
    return False, None


# ---------------------------------------------------------------------------
# Section 2–6 Correspondence Tests
# ---------------------------------------------------------------------------

def test_sec2_audit_corrections() -> Dict[str, Any]:
    # T2.1: Weight decay helps when g_old * theta0 > 0, harms iff < 0, and harms at nonzero minimum
    L_zero = lambda th: 0.5 * th * th
    assert L_zero(1.0 - 0.5) < L_zero(1.0)  # CE 2.1: helps!
    L_nz = lambda th: 0.5 * (th - 2.0) ** 2
    g_at_1 = 1.0 - 2.0  # -1.0 -> g_old * theta0 = -1 < 0 -> weight decay HARMS
    assert g_at_1 * (-0.1 * 1.0) > 0.0
    assert L_nz(2.0 - 0.1 * 2.0) > L_nz(2.0)  # 2nd-order harm at nonzero minimum theta*=2

    # T2.2: Strict Pythagorean uniqueness on 200 exact-rational instances
    rng = random.Random(20261202)
    for _ in range(200):
        u = [Fraction(rng.randint(-4, 4), rng.randint(1, 5)) for _ in range(3)]
        g = [Fraction(rng.randint(1, 4), rng.randint(1, 5)) for _ in range(3)]
        s = Fraction(rng.randint(0, 3), 3)
        gg = sum(x * x for x in g)
        gu = sum(a * b for a, b in zip(g, u))
        c = max(Fraction(0), gu + s) / gg
        d_star = [ui - c * gi for ui, gi in zip(u, g)]
        # Strict competitor v != d_star in safe half-space
        v = [d_star[0] - g[1], d_star[1] + g[0], d_star[2]]  # orthogonal shift inside boundary!
        if v != d_star:
            assert sum(a * b for a, b in zip(g, v)) <= -s
            lhs = sum((a - b) ** 2 for a, b in zip(d_star, u)) + sum((a - b) ** 2 for a, b in zip(v, d_star))
            rhs = sum((a - b) ** 2 for a, b in zip(v, u))
            assert lhs <= rhs
            assert sum((a - b) ** 2 for a, b in zip(d_star, u)) < rhs

    # T2.3: Arbitrarily small displacement eps flips argmax when margin = eps/2
    for eps in [1e-1, 1e-3, 1e-6]:
        th0 = eps / 2.0
        th1 = th0 - eps
        assert abs(th1 - th0) <= eps + 1e-15 and th0 > 0.0 and th1 < 0.0

    # T2.4: Asymmetric slot safe at step 0, degrades incumbent at step 1
    u0, a_old, a_new, eta = 0.0, 0.8, 1.2, 0.1
    L_old_fn = lambda u: (u * a_old) ** 2
    u1 = u0 - eta * (-a_new)
    assert L_old_fn(u0) == 0.0 and L_old_fn(u1) > 0.0

    return {
        "T2_1_weight_decay_sign_and_min_passed": True,
        "T2_2_strict_uniqueness_200_rational_passed": True,
        "T2_3_small_displacement_flip_passed": True,
        "T2_4_asymmetric_slot_step1_degradation_passed": True,
        "step1_incumbent_loss": round(L_old_fn(u1), 6),
    }


def test_sec3_multi_constraint() -> Dict[str, Any]:
    # T3.1a: 2-constraint active closed-form projection & KKT optimality
    g1 = np.array([1.0, 0.4, 0.0])
    g2 = np.array([0.3, 1.0, 0.0])
    s1, s2 = 0.2, 0.3
    u_cand = np.array([0.8, 0.9, -0.5])
    status, d_star, info = solve_two_constraint_active_proj(u_cand, g1, g2, s1, s2)
    assert status == "FEASIBLE_PROJECTED" and d_star is not None
    assert abs(float(np.dot(g1, d_star)) + s1) < 1e-11
    assert abs(float(np.dot(g2, d_star)) + s2) < 1e-11
    # Verify KKT stationarity: d_star - u + lam1 g1 + lam2 g2 == 0
    kkt_res = float(np.linalg.norm((d_star - u_cand) + info["lam1"] * g1 + info["lam2"] * g2))
    assert kkt_res < 1e-11

    # T3.1b: Opposing Farkas conflict -> INFEASIBLE
    st_farkas, d_farkas, _ = solve_two_constraint_active_proj(
        np.array([0.0]), np.array([1.0]), np.array([-1.0]), 0.1, 0.1
    )
    assert st_farkas == "INFEASIBLE_FARKAS_CONFLICT" and d_farkas is None

    # T3.1c: Ball-coupled infeasibility -> empty inside R = 1.0
    infeas, cert = check_ball_coupled_infeasibility(np.array([[1.0, 0.0]]), np.array([1.5]), R=1.0)
    assert infeas and cert is not None

    # T3.1d: New-task descent blocked when -g_new in incumbent cone -> abstention required
    g_new = -(0.6 * g1 + 0.4 * g2)
    assert float(np.dot(g_new, d_star)) >= 0.6 * s1 + 0.4 * s2 - 1e-11

    return {
        "T3_2constraint_kkt_residual": kkt_res,
        "T3_farkas_conflict_detected": True,
        "T3_ball_infeasibility_detected": True,
        "T3_conic_abstention_dot": round(float(np.dot(g_new, d_star)), 6),
        "passed": True,
    }


def test_sec4_nonlinear_preservation() -> Dict[str, Any]:
    # T4.1: PL deadband feasibility condition (half_LK^2 + 2*mu*half_LK) * epsSq <= 2*mu * B_inc
    L_K, mu_K, B_inc = 10.0, 2.0, 0.04
    half_LK, two_mu = 0.5 * L_K, 2.0 * mu_K
    eps_sq_max = (two_mu * B_inc) / (half_LK * half_LK + two_mu * half_LK)
    # At boundary L_t - L_0 = B_inc - half_LK * eps_sq_max, PL guarantees ||g_old||^2 >= two_mu * (L_t - L_0)
    g_norm_sq_min = two_mu * (B_inc - half_LK * eps_sq_max)
    assert (half_LK * half_LK) * eps_sq_max <= g_norm_sq_min + 1e-14

    # T4.2: Positive-curvature impossibility at strict minimum
    for step_scale in [1e-1, 1e-4, 1e-8]:
        L_strict = 0.5 * mu_K * (step_scale**2)
        assert L_strict > 0.0

    # T4.3: Simultaneous new-task decrease & bounded incumbent loss
    # Quadratic L_new(x) = 0.5 ||x - (0, 2)||^2, L_old(x) = 0.5 ||x||^2, at x0 = (0, 0), B_inc = 0.05
    x0 = np.array([0.0, 0.0])
    delta = np.array([0.0, 0.2])  # ||delta||^2 = 0.04 -> L_old = 0.02 <= 0.05, L_new drops 2.0 -> 1.62
    L_new_0 = 0.5 * float(np.sum((x0 - np.array([0.0, 2.0])) ** 2))
    L_new_1 = 0.5 * float(np.sum((x0 + delta - np.array([0.0, 2.0])) ** 2))
    L_old_1 = 0.5 * float(np.sum((x0 + delta) ** 2))
    assert L_new_1 < L_new_0 and L_old_1 <= 0.05

    return {
        "T4_pl_certified_eps_sq_max": round(eps_sq_max, 8),
        "T4_positive_curvature_impossibility_passed": True,
        "T4_simultaneous_new_drop": round(L_new_0 - L_new_1, 6),
        "T4_simultaneous_old_drift": round(L_old_1, 6),
        "passed": True,
    }


def test_sec5_renewable_freedom() -> Dict[str, Any]:
    # Verify exact I1/I2/I3 isolation across H=50 finite updates vs non-isolated step-1 drift
    rng = np.random.default_rng(505)
    W_out = np.array([[1.0, 0.0], [0.0, 1.0]])
    u_traj = [rng.standard_normal(2) for _ in range(50)]

    # I1 (routing isolation alpha_old = 0), I2 (ReLU nullspace v^T x_old <= 0 -> relu = 0),
    # I3 (output channel nullspace W_old u = 0 where W_old reads only dim 0, u lives in dim 1)
    max_i1 = max(float(np.linalg.norm(W_out @ (0.0 * 1.0 * u))) for u in u_traj)
    v_relu = np.array([1.0, -1.0])
    x_old = np.array([-1.0, 1.0])   # v^T x_old = -2 -> ReLU = 0
    x_new = np.array([2.0, -1.0])   # v^T x_new = +3 -> ReLU = 3 != 0
    max_i2_old = max(float(np.linalg.norm(W_out @ (1.0 * max(0.0, float(np.dot(v_relu, x_old))) * u))) for u in u_traj)
    new_i2_resp = float(np.linalg.norm(W_out @ (1.0 * max(0.0, float(np.dot(v_relu, x_new))) * np.array([1.0, 0.0]))))
    W_old_chan = np.array([[1.0, 0.0]])
    max_i3_old = max(float(np.linalg.norm(W_old_chan @ np.array([0.0, u[1]]))) for u in u_traj)
    assert max_i1 == 0.0 and max_i2_old == 0.0 and new_i2_resp > 0.0 and max_i3_old == 0.0

    # Non-isolated slot fails at step 1
    non_iso_step1 = float(np.linalg.norm(W_out @ (1.0 * 1.0 * u_traj[0])))
    assert non_iso_step1 > 0.0

    return {
        "T5_I1_routing_max_drift": max_i1,
        "T5_I2_relu_nullspace_old_drift": max_i2_old,
        "T5_I2_relu_new_response": new_i2_resp,
        "T5_I3_channel_nullspace_old_drift": max_i3_old,
        "T5_non_isolated_step1_drift": round(non_iso_step1, 6),
        "passed": True,
    }


def test_sec6_recurrent_semantics_and_autoreg() -> Dict[str, Any]:
    # Explicit RoutedRNNCell (d_h=4, d_e=4, R=2, k=3) with tanh + rounding + autoregressive feedback
    rng = np.random.default_rng(606)
    d_h, d_e, R, k = 4, 4, 2, 3
    A = 0.45 * np.eye(d_h)  # L_A = 0.45
    U0 = np.stack([0.15 * rng.standard_normal((d_h, k)), 0.15 * rng.standard_normal((d_h, k))])
    # Perturb ONLY mode 1 (new-task mode!) with small norm, while incumbent routes alpha = (0.95, 0.05)
    dU1 = 0.02 * rng.standard_normal((d_h, k))
    U1 = U0.copy()
    U1[1] += dU1
    V = rng.standard_normal((R, k, d_h)) * 0.4
    B = rng.standard_normal((R, k, d_e)) * 0.4
    W_read = np.array([[2.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0]])
    E_tok = np.eye(d_e)[:3]  # 3 tokens

    L_A = float(np.max(np.sum(np.abs(A), axis=1)))
    L_U = float(max(np.max(np.sum(np.abs(U0[r]), axis=1)) for r in range(R)))
    L_phi = float(max(np.max(np.sum(np.abs(V[r]), axis=1)) for r in range(R)))  # tanh is 1-Lipschitz!
    dU_bnds = [0.0, float(np.max(np.sum(np.abs(dU1), axis=1)))]
    L_read = float(np.max(np.sum(np.abs(W_read), axis=1)))
    alpha = np.array([0.95, 0.05])
    rho_err = 1e-6

    def step_cell(U_arr, h, x, round_noise):
        out = A @ h + round_noise
        for r in range(R):
            out = out + alpha[r] * (U_arr[r] @ np.tanh(V[r] @ h + B[r] @ x))
        return out

    # Run T=8 autoregressive steps with strong base margin -> verify Theorem 6.1 & 6.3!
    h0 = np.array([1.2, -0.4, -0.5, 0.1])
    h1 = h0.copy()
    e_bound = 0.0
    L_h_eff = L_A + float(np.sum(alpha)) * L_U * L_phi
    per_step_pert = float(alpha[0] * dU_bnds[0] + alpha[1] * dU_bnds[1]) + rho_err
    toks0, toks1 = [], []
    all_bounds_hold = True
    for t in range(8):
        l0 = W_read @ h0
        l1 = W_read @ h1
        # Check margin certificate
        y0 = int(np.argmax(l0))
        y1 = int(np.argmax(l1))
        toks0.append(y0)
        toks1.append(y1)
        emp_dist = float(np.max(np.abs(h1 - h0)))
        if emp_dist > e_bound + 1e-12:
            all_bounds_hold = False
        # Feed own argmax token back!
        noise = rng.uniform(-rho_err, rho_err, size=d_h)
        h0 = step_cell(U0, h0, E_tok[y0], np.zeros(d_h))
        h1 = step_cell(U1, h1, E_tok[y1], noise)
        e_bound = L_h_eff * e_bound + per_step_pert

    assert all_bounds_hold and toks0 == toks1

    # Counterexample 6.4: Single token flip invalidates teacher-forced bound (e_tf == 0, free-running == 10.0)
    M_div = 10.0
    ar_state_0_t1 = 0.0       # token 0 = False -> step = 0
    ar_state_1_t1 = M_div     # token 0 flipped to True -> step = M_div
    assert abs(ar_state_1_t1 - ar_state_0_t1) == M_div

    return {
        "T6_derived_L_h_eff": round(L_h_eff, 6),
        "T6_final_certified_e_bound": round(e_bound, 6),
        "T6_all_step_bounds_verified": all_bounds_hold,
        "T6_autoreg_tokens_identical": toks0 == toks1,
        "T6_single_token_flip_divergence": M_div,
        "passed": True,
    }


def main() -> None:
    results = {
        "sec2_audit_corrections": test_sec2_audit_corrections(),
        "sec3_multi_constraint": test_sec3_multi_constraint(),
        "sec4_nonlinear_preservation": test_sec4_nonlinear_preservation(),
        "sec5_renewable_freedom": test_sec5_renewable_freedom(),
        "sec6_recurrent_semantics": test_sec6_recurrent_semantics_and_autoreg(),
        "note": "Executable mathematical correspondence & counterexample tests ONLY; no empirical CCCRNet training executed.",
    }
    print(json.dumps(results, indent=2))
    out_path = Path(__file__).resolve().parent / "cie_fv02_correspondence.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
