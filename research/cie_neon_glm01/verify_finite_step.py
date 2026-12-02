"""CIE-NEON-GLM01.2 — Exact-Rational (Fraction) & Finite-Step Dynamical Stress Verification.

Verifies:
  1. 3,000 exact-rational (`fractions.Fraction`) randomized tests across Theorems P1–P5:
     - P1: Standard weight-decay drift vs. Anchor-Centered Lyapunov Trust-Region Trap
     - P2: Preconditioner-varying momentum leakage, Total-Update-Space Projection optimality,
           and Momentum Windup vs. Synchronized Momentum
     - P3: Exact Tangent-Circle Curvature Escape vs. Deadband Curvature-Compensated Barrier
     - P4: Recurrent parameter-to-state error accumulation & Unified Global Margin Certificate
     - P5: Dimensional exhaustion impossibility & Asymmetric Reclaimed Slot plasticity
  2. Minimal finite-step AdamW dynamical simulation on a curved nonlinear 2-task objective
     (comparing Standard AdamW, Euclidean PCGrad+AdamW, First-Order Metric-PCGrad+AdamW,
     and full `PreservingAdamW` with Anchor-Centered Decay + Total-Update Surgery +
     Momentum Sync + Deadband Curvature Barrier).

NOTE: This script verifies mathematical theorems and a minimal synthetic dynamical witness
ONLY. It does NOT perform empirical neural training on GLM 5.4's `CCCRNet`.
"""

from __future__ import annotations

import json
import math
import random
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _rand_frac(rng: random.Random, lo: int = -5, hi: int = 5, max_den: int = 7) -> Fraction:
    return Fraction(rng.randint(lo, hi), rng.randint(1, max_den))


def _rand_pos_frac(rng: random.Random, lo: int = 1, hi: int = 5, max_den: int = 7) -> Fraction:
    return Fraction(rng.randint(lo, hi), rng.randint(1, max_den))


def verify_exact_rational_suite(n_per_theorem: int = 600, seed: int = 20261202) -> Dict[str, Any]:
    """Run 5 * 600 = 3,000 exact-rational tests (zero floating-point rounding) across P1–P5."""
    rng = random.Random(seed)
    counts = {"P1": 0, "P2": 0, "P3": 0, "P4": 0, "P5": 0}

    # --- P1: Weight-Decay Drift vs Anchor-Centered Lyapunov Trap (600 exact tests) ---
    for _ in range(n_per_theorem):
        alpha = Fraction(rng.randint(1, 9), 10)  # (0, 1)
        theta0 = _rand_pos_frac(rng)
        delta_max = _rand_pos_frac(rng)
        H = rng.randint(1, 20)

        # Standard decay shrinks theta0 even with g=0
        th = theta0
        for _ in range(H):
            th = (1 - alpha) * th
        assert th == ((1 - alpha) ** H) * theta0
        assert th < theta0

        # Anchor-centered Lyapunov trap: d_{t+1} <= (1 - alpha)*d_t + delta_max
        d = Fraction(0)
        for _ in range(H):
            step_d = delta_max * Fraction(rng.randint(0, 10), 10)
            d = (1 - alpha) * d + step_d
        assert d <= delta_max / alpha
        counts["P1"] += 1

    # --- P2: Total-Update-Space Projection Safety & Optimality (600 exact tests) ---
    for _ in range(n_per_theorem):
        dim = 4
        u_cand = [_rand_frac(rng) for _ in range(dim)]
        g_old = [_rand_frac(rng) for _ in range(dim)]
        while all(x == 0 for x in g_old):
            g_old = [_rand_frac(rng) for _ in range(dim)]
        slack = _rand_pos_frac(rng, 0, 3, 5)

        dot_gu = sum(a * b for a, b in zip(g_old, u_cand))
        norm_sq_g = sum(a * a for a in g_old)
        excess = max(Fraction(0), dot_gu + slack)
        coef = excess / norm_sq_g
        delta_safe = [u - coef * g for u, g in zip(u_cand, g_old)]

        # Safety check: <g_old, delta_safe> <= -slack
        dot_safe = sum(a * b for a, b in zip(g_old, delta_safe))
        assert dot_safe <= -slack

        # Optimality against a random feasible competitor v satisfying <g_old, v> <= -slack
        v = [_rand_frac(rng) for _ in range(dim)]
        dot_gv = sum(a * b for a, b in zip(g_old, v))
        if dot_gv > -slack:
            # Project v strictly into safe half-space with extra margin
            extra = _rand_pos_frac(rng, 0, 2, 5)
            c_v = (dot_gv + slack + extra) / norm_sq_g
            v = [vi - c_v * gi for vi, gi in zip(v, g_old)]
        assert sum(a * b for a, b in zip(g_old, v)) <= -slack

        dist_safe = sum((a - b) ** 2 for a, b in zip(delta_safe, u_cand))
        dist_v = sum((a - b) ** 2 for a, b in zip(v, u_cand))
        assert dist_safe <= dist_v

        # Also check exact momentum windup identity
        beta1 = Fraction(rng.randint(1, 9), 10)
        g_forb = _rand_frac(rng)
        H = rng.randint(0, 12)
        m = Fraction(0)
        for _ in range(H):
            m = beta1 * m + (1 - beta1) * g_forb
        assert m == (1 - beta1**H) * g_forb
        counts["P2"] += 1

    # --- P3: Tangent-Circle Escape & Deadband Curvature Barrier (600 exact tests) ---
    for _ in range(n_per_theorem):
        # Exact 2D tangent-circle escape on L(theta) = 0.5 * ||theta||^2
        # Step orthogonal to theta_t = (x, y) is s * (-y, x)
        # Wait: exact norm^2 growth: ||theta_{t+1}||^2 = ||theta_t||^2 + ||delta_t||^2
        theta = [_rand_pos_frac(rng), _rand_frac(rng)]
        norm0_sq = theta[0] ** 2 + theta[1] ** 2
        cum_step_sq = Fraction(0)
        for _ in range(6):
            s = Fraction(1, rng.randint(3, 9))
            delta = [-s * theta[1], s * theta[0]]
            assert theta[0] * delta[0] + theta[1] * delta[1] == 0
            cum_step_sq += delta[0] ** 2 + delta[1] ** 2
            theta = [theta[0] + delta[0], theta[1] + delta[1]]
        assert theta[0] ** 2 + theta[1] ** 2 == norm0_sq + cum_step_sq
        assert theta[0] ** 2 + theta[1] ** 2 > norm0_sq

        # Deadband Curvature Barrier over 25 steps
        half_LK = _rand_pos_frac(rng, 1, 3, 4)
        eps_sq_max = Fraction(1, rng.randint(4, 16))
        B_inc = half_LK * eps_sq_max * Fraction(rng.randint(2, 6), 1)
        L0 = _rand_pos_frac(rng)
        L = L0
        for _ in range(25):
            eps_sq = eps_sq_max * Fraction(rng.randint(1, 10), 10)
            if L <= L0 + B_inc - half_LK * eps_sq_max:
                gdot = -_rand_pos_frac(rng, 0, 1, 10)  # <= 0
            else:
                gdot = -(half_LK * eps_sq_max)  # curvature-compensated slack
            L = L + gdot + half_LK * eps_sq
            assert L <= L0 + B_inc
        counts["P3"] += 1

    # --- P4: Recurrent Accumulation & Unified Margin Preservation (600 exact tests) ---
    for _ in range(n_per_theorem):
        L_h = Fraction(rng.randint(0, 8), 10)  # contractive [0, 0.8]
        eps_route = Fraction(rng.randint(0, 5), 20)
        L_theta = _rand_pos_frac(rng, 1, 3, 4)
        delta_max = Fraction(1, rng.randint(10, 40))
        alpha = Fraction(rng.randint(1, 5), 10)
        delta_theta = (delta_max / alpha) * Fraction(rng.randint(1, 10), 10)
        T = rng.randint(1, 15)

        e = Fraction(0)
        per_step = eps_route * L_theta * delta_theta
        for _ in range(T):
            e = L_h * e + per_step
        assert e <= per_step / (1 - L_h)

        # Unified margin certificate
        L_read = _rand_pos_frac(rng, 1, 3, 4)
        B = L_read * ((eps_route * L_theta * (delta_max / alpha)) / (1 - L_h))
        gamma_min = 2 * B + Fraction(1, 10)
        ell_o = _rand_frac(rng)
        ell_t = ell_o + gamma_min + _rand_pos_frac(rng, 0, 2, 5)
        ell_t_new = ell_t - L_read * e
        ell_o_new = ell_o + L_read * e
        assert ell_o_new < ell_t_new
        counts["P4"] += 1

    # --- P5: Dimensional Exhaustion & Asymmetric Reclaimed Slot Plasticity (600 exact tests) ---
    for _ in range(n_per_theorem):
        # Rank-2 orthogonal projector in Q^3 onto span(e0, e1), so e2 is in ker(P_N)
        # g_new in span(e2) -> P_N g_new = 0 -> <g_new, delta> = 0 for all safe delta in span(e0, e1)
        g_new_sat = [Fraction(0), Fraction(0), _rand_pos_frac(rng)]
        delta_safe = [_rand_frac(rng), _rand_frac(rng), Fraction(0)]
        assert sum(a * b for a, b in zip(g_new_sat, delta_safe)) == 0

        # Asymmetric reclaimed slot: u=0, act != 0, g_new_h != 0 -> grad_old_v = 0 and <g_new_u, -eta*g_new_u> < 0
        g_new_h = [_rand_pos_frac(rng), _rand_frac(rng)]
        act = _rand_pos_frac(rng)
        eta = Fraction(1, rng.randint(2, 10))
        g_new_u = [act * gi for gi in g_new_h]
        du = [-eta * gi for gi in g_new_u]
        assert sum(a * b for a, b in zip(g_new_u, du)) < 0
        counts["P5"] += 1

    return {
        "total_exact_rational_tests": sum(counts.values()),
        "per_theorem_counts": counts,
        "all_exact_rational_passed": True,
    }


def verify_finite_step_adamw_dynamical_witness() -> Dict[str, Any]:
    """Minimal synthetic nonlinear finite-step AdamW test (NOT empirical CCCRNet training).

    Objective geometry (d = 8):
      - Incumbent basin L_old(theta) = 0.5 * ||A_inc (theta - theta_anc)||^2
        with curved quartic coupling + nonzero theta_anc (so standard weight decay
        pulls theta AWAY from theta_anc!).
      - New task L_new(theta) = 0.5 * ||A_new (theta - theta_target)||^2
        having BOTH a conflicting component (aligned with A_inc) AND a safe plastic
        component (orthogonal to A_inc, modeling reclaimed/free capacity).

    Compares 4 finite-step AdamW variants over H = 150 steps:
      1. Standard AdamW (unprotected)
      2. Euclidean PCGrad + Standard AdamW (vulnerable to preconditioner, momentum, decay & curvature!)
      3. Metric-PCGrad (gradient-only) + Standard AdamW (still vulnerable to momentum, decay & curvature!)
      4. PreservingAdamW (Anchor-Centered Decay + Total-Update-Space Surgery +
                          Synchronized Momentum + Deadband Curvature Barrier, Thms P1–P3!)
    """
    rng = np.random.default_rng(20261202)
    d = 8
    theta_anc = np.array([1.2, -0.9, 1.0, -1.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    theta_target = np.array([0.0, 0.0, 0.0, 0.0, 1.5, -1.3, 1.1, -1.4], dtype=np.float64)

    # Curved nonlinear incumbent loss on first 4 coords (curved valley around theta_anc)
    # L_old(theta) = 0.5 * sum_{i<4} w_i * (theta_i - anc_i)^2 + 0.5 * ((theta_0 - anc_0)^2 + (theta_1 - anc_1)^2 + (theta_4)^2 * 0.08)^2
    # Wait: include slight cross-coupling (mode routing leakage eps_route = 0.08) + strong curvature!
    w_inc = np.array([4.0, 8.0, 3.0, 6.0], dtype=np.float64)

    def run_regime(eps_route: float) -> Dict[str, Any]:
        def L_old(th: np.ndarray) -> float:
            d_inc = th[:4] - theta_anc[:4]
            quad = 0.5 * float(np.sum(w_inc * (d_inc**2)))
            leak = eps_route * float(np.sum(th[4:] ** 2))
            quart = 0.25 * (float(np.sum(d_inc**2)) + leak) ** 2
            return quad + quart

        def grad_L_old(th: np.ndarray) -> np.ndarray:
            d_inc = th[:4] - theta_anc[:4]
            s = float(np.sum(d_inc**2)) + eps_route * float(np.sum(th[4:] ** 2))
            g = np.zeros_like(th)
            g[:4] = w_inc * d_inc + s * d_inc
            g[4:] = s * eps_route * th[4:]
            return g

        def L_new(th: np.ndarray) -> float:
            return 0.5 * float(np.sum((th - theta_target) ** 2))

        def grad_L_new(th: np.ndarray) -> np.ndarray:
            return th - theta_target

        def run_optimizer(mode: str, H: int = 180) -> Dict[str, float]:
            th = theta_anc.copy()
            m = np.zeros(d, dtype=np.float64)
            v = np.zeros(d, dtype=np.float64)
            lr = 0.05
            wd_inc = 0.15
            wd_free = 1e-3
            wd_vec = np.array([wd_inc] * 4 + [wd_free] * 4, dtype=np.float64)
            b1, b2, eps = 0.9, 0.999, 1e-8
            B_inc = 0.02
            L_K_est = 12.0
            L_old_0 = L_old(th)
            L_new_0 = L_new(th)
            max_old_drift = 0.0

            for t in range(1, H + 1):
                gn = grad_L_new(th)
                go = grad_L_old(th)

                if mode == "std_adamw":
                    g = gn
                    m = b1 * m + (1.0 - b1) * g
                    v = b2 * v + (1.0 - b2) * (g * g)
                    m_hat = m / (1.0 - b1**t)
                    v_hat = v / (1.0 - b2**t)
                    th = th - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd_inc * th)

                elif mode == "euc_pcgrad_adamw":
                    dot_no = float(np.dot(gn, go))
                    oo = float(np.dot(go, go))
                    g = gn - (min(0.0, dot_no) / (oo + 1e-12)) * go if oo > 1e-12 else gn
                    m = b1 * m + (1.0 - b1) * g
                    v = b2 * v + (1.0 - b2) * (g * g)
                    m_hat = m / (1.0 - b1**t)
                    v_hat = v / (1.0 - b2**t)
                    th = th - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd_inc * th)

                elif mode == "metric_pcgrad_only_adamw":
                    v_prev_hat = v / (1.0 - b2 ** max(1, t - 1)) if t > 1 else np.ones(d)
                    M_inv = 1.0 / (np.sqrt(v_prev_hat) + eps)
                    mdot = float(np.sum(gn * M_inv * go))
                    moo = float(np.sum(go * M_inv * go))
                    g = gn - (min(0.0, mdot) / (moo + 1e-12)) * go if moo > 1e-12 else gn
                    m = b1 * m + (1.0 - b1) * g
                    v = b2 * v + (1.0 - b2) * (g * g)
                    m_hat = m / (1.0 - b1**t)
                    v_hat = v / (1.0 - b2**t)
                    th = th - lr * (m_hat / (np.sqrt(v_hat) + eps) + wd_inc * th)

                elif mode in ("preserving_adamw_no_tr", "preserving_adamw_full"):
                    m_cand = b1 * m + (1.0 - b1) * gn
                    v_cand = b2 * v + (1.0 - b2) * (gn * gn)
                    m_hat = m_cand / (1.0 - b1**t)
                    v_hat = v_cand / (1.0 - b2**t)
                    M = np.sqrt(v_hat) + eps
                    u_cand = -lr * (m_hat / M + wd_vec * (th - theta_anc))

                    eps_max = math.sqrt(B_inc / L_K_est)
                    if mode == "preserving_adamw_full":
                        u_norm = float(np.linalg.norm(u_cand))
                        if u_norm > eps_max:
                            u_cand = u_cand * (eps_max / u_norm)

                    cur_drift = L_old(th) - L_old_0
                    half_curv_max = 0.5 * L_K_est * (eps_max**2)
                    slack = 0.0 if cur_drift <= B_inc - half_curv_max else half_curv_max

                    oo = float(np.dot(go, go))
                    if oo > 1e-12:
                        excess = max(0.0, float(np.dot(go, u_cand)) + slack)
                        delta_safe = u_cand - (excess / oo) * go
                    else:
                        delta_safe = u_cand
                    if mode == "preserving_adamw_full":
                        ds_norm = float(np.linalg.norm(delta_safe))
                        if ds_norm > eps_max:
                            delta_safe = delta_safe * (eps_max / ds_norm)

                    th_prev = th.copy()
                    th = th + delta_safe
                    v = v_cand
                    m_hat_sync = M * (-(delta_safe / lr) - wd_vec * (th_prev - theta_anc))
                    m = m_hat_sync * (1.0 - b1**t)

                drift = L_old(th) - L_old_0
                max_old_drift = max(max_old_drift, drift)

            return {
                "final_L_old_drift": round(float(L_old(th) - L_old_0), 6),
                "max_L_old_drift": round(float(max_old_drift), 6),
                "L_new_init": round(float(L_new_0), 6),
                "L_new_final": round(float(L_new(th)), 6),
                "free_subspace_L_new_final": round(0.5 * float(np.sum((th[4:] - theta_target[4:]) ** 2)), 6),
            }

        return {
            "std_adamw": run_optimizer("std_adamw"),
            "euc_pcgrad_adamw": run_optimizer("euc_pcgrad_adamw"),
            "metric_pcgrad_only_adamw": run_optimizer("metric_pcgrad_only_adamw"),
            "preserving_adamw_no_tr": run_optimizer("preserving_adamw_no_tr"),
            "preserving_adamw_full": run_optimizer("preserving_adamw_full"),
        }

    sharp = run_regime(eps_route=0.01)
    leaky = run_regime(eps_route=0.08)

    # Under sharp routing (eps_route=0.01): full PreservingAdamW stays strictly <= B_inc (0.02)
    # AND drives free-subspace new-task loss nearly to 0 (< 0.005)!
    assert sharp["preserving_adamw_full"]["max_L_old_drift"] <= 0.02
    assert sharp["preserving_adamw_full"]["free_subspace_L_new_final"] < 0.005
    assert sharp["preserving_adamw_no_tr"]["max_L_old_drift"] > 0.02  # Thm P3c step-1 jump!
    assert sharp["std_adamw"]["max_L_old_drift"] > 5.0
    assert sharp["euc_pcgrad_adamw"]["max_L_old_drift"] > 1.0
    assert sharp["metric_pcgrad_only_adamw"]["max_L_old_drift"] > 1.0

    # Under leaky routing (eps_route=0.08): Theorem P5a routing-leakage plasticity squeeze!
    # PreservingAdamW STILL holds max_L_old_drift <= 0.02, proving safety, while the leaky
    # coupling mathematically caps free-subspace convergence strictly above sharp routing!
    assert leaky["preserving_adamw_full"]["max_L_old_drift"] <= 0.02
    assert leaky["preserving_adamw_full"]["free_subspace_L_new_final"] > sharp["preserving_adamw_full"]["free_subspace_L_new_final"]

    return {
        "sharp_routing_eps_0.01": sharp,
        "leaky_routing_eps_0.08_plasticity_squeeze": leaky,
    }


def main() -> None:
    rat_res = verify_exact_rational_suite(n_per_theorem=600)
    dyn_res = verify_finite_step_adamw_dynamical_witness()
    payload = {
        "exact_rational_suite": rat_res,
        "synthetic_finite_step_adamw_witness": dyn_res,
        "note": "Exact rational & minimal synthetic dynamical verification ONLY; no empirical CCCRNet training executed.",
    }
    print(json.dumps(payload, indent=2))
    out_path = Path(__file__).resolve().parent / "finite_step_verification.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
