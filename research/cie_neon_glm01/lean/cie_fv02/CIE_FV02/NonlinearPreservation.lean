/-
  CIE_FV02.NonlinearPreservation — Section 4: Finite-Step Nonlinear Preservation

  Develops formal results connecting first-order constraints, second-order curvature,
  and exact finite-step loss changes:
    4.1 Exact necessary & sufficient feasibility of the deadband curvature policy
    4.2 Closed-form sufficient step-cap under a μ_K-PL incumbent basin
    4.3 Positive-curvature impossibility counterexample (strict local minimum)
    4.4 Corrected sufficient conditions for simultaneous finite-step new-task
        improvement AND bounded incumbent degradation (≤ B_inc)
-/

import CIE_FV02.Foundations

namespace CIE_FV02.NonlinearPreservation
open CIE_FV02

variable {K : Type u} [OrderedField K]

/-- Theorem 4.1 (Exact Necessary & Sufficient Feasibility of the Deadband Curvature Boundary Policy):
    Given incumbent gradient `g_old` (`‖g_old‖² > 0`), curvature constant `half_LK ≥ 0`,
    and step squared-norm cap `εSq_max > 0`:
    there exists a step `δ` with `‖δ‖² ≤ εSq_max` satisfying the deadband boundary slack
    `⟨g_old, δ⟩ ≤ -(half_LK * εSq_max)` IF AND ONLY IF
      `(half_LK * half_LK) * εSq_max ≤ ‖g_old‖²`! -/
theorem deadband_boundary_feasible_iff {P : Nat}
    (g_old : Fin P → K) (half_LK εSq_max : K)
    (hLK : 0 ≤ half_LK) (hε : 0 < εSq_max) (hg : 0 < normSq g_old) :
    (∃ δ : Fin P → K, normSq δ ≤ εSq_max ∧ dot g_old δ ≤ -(half_LK * εSq_max))
    ↔ (half_LK * half_LK) * εSq_max ≤ normSq g_old := by
  have hg_ne := ne_of_gt hg
  have hε_ne := ne_of_gt hε
  constructor
  · rintro ⟨δ, hδ_ball, hδ_dot⟩
    -- 0 ≤ half_LK * εSq_max ≤ -⟨g_old, δ⟩ -> (half_LK * εSq_max)² ≤ ⟨g_old, δ⟩² ≤ ‖g_old‖² ‖δ‖² ≤ ‖g_old‖² εSq_max
    have hs_nn : 0 ≤ half_LK * εSq_max := OrderedField.mul_nonneg hLK (le_of_lt hε)
    have hpos_neg : half_LK * εSq_max ≤ -dot g_old δ := by
      have h := neg_le_neg hδ_dot; rw [neg_neg] at h; exact h
    have hsq : (half_LK * εSq_max) * (half_LK * εSq_max) ≤ dot g_old δ * dot g_old δ := by
      have h1 := mul_le_mul_of_nonneg_left hs_nn hpos_neg
      have h2 := mul_le_mul_of_nonneg_right (OrderedField.le_trans hs_nn hpos_neg) hpos_neg
      have h3 := OrderedField.le_trans h1 h2
      rw [neg_mul_neg] at h3; exact h3
    have hcs := dot_sq_le_normSq_mul_normSq g_old δ
    have hball := mul_le_mul_of_nonneg_left (normSq_nonneg g_old) hδ_ball
    have hall := OrderedField.le_trans hsq (OrderedField.le_trans hcs hball)
    -- Divide both sides by εSq_max > 0
    have hlhs_eq : (half_LK * εSq_max) * (half_LK * εSq_max) = ((half_LK * half_LK) * εSq_max) * εSq_max := by
      calc (half_LK * εSq_max) * (half_LK * εSq_max)
          = half_LK * (εSq_max * (half_LK * εSq_max)) := OrderedField.mul_assoc _ _ _
        _ = half_LK * ((half_LK * εSq_max) * εSq_max) := by rw [OrderedField.mul_comm εSq_max (half_LK * εSq_max)]
        _ = (half_LK * (half_LK * εSq_max)) * εSq_max := (OrderedField.mul_assoc _ _ _).symm
        _ = ((half_LK * half_LK) * εSq_max) * εSq_max := by rw [OrderedField.mul_assoc half_LK half_LK εSq_max]
    rw [hlhs_eq] at hall
    have hdiv := div_nonneg (sub_nonneg.mpr hall) hε
    rw [← sub_mul, mul_div_assoc _ _ _ hε_ne, div_self _ hε_ne, mul_one] at hdiv
    exact sub_nonneg.mp hdiv
  · intro hcond
    -- Construct witness δ := -((half_LK * εSq_max) / ‖g_old‖²) · g_old
    let s := half_LK * εSq_max
    let δ := vSmul (-(s / normSq g_old)) g_old
    refine ⟨δ, ?_, ?_⟩
    · -- ‖δ‖² = s² / ‖g_old‖² ≤ εSq_max
      have hns : normSq δ = (s * s) / normSq g_old := by
        unfold δ; rw [normSq_smul, neg_mul_neg]
        apply mul_right_cancel hg_ne
        rw [OrderedField.div_mul_cancel _ _ hg_ne, OrderedField.mul_assoc]
        let q := s / normSq g_old; let g := normSq g_old
        calc (q * q) * (g * g)
            = q * (q * (g * g)) := OrderedField.mul_assoc q q (g * g)
          _ = q * ((q * g) * g) := by rw [← OrderedField.mul_assoc q g g]
          _ = q * (s * g) := by rw [OrderedField.div_mul_cancel s g hg_ne]
          _ = (q * g) * s := by rw [OrderedField.mul_comm s g, ← OrderedField.mul_assoc]
          _ = s * s := by rw [OrderedField.div_mul_cancel s g hg_ne]
      rw [hns, div_le_iff hg]
      have hmul := mul_le_mul_of_nonneg_right (le_of_lt hε) hcond
      have hlhs : ((half_LK * half_LK) * εSq_max) * εSq_max = s * s := by
        unfold s
        calc ((half_LK * half_LK) * εSq_max) * εSq_max
            = (half_LK * (half_LK * εSq_max)) * εSq_max := by rw [OrderedField.mul_assoc half_LK half_LK εSq_max]
          _ = half_LK * ((half_LK * εSq_max) * εSq_max) := OrderedField.mul_assoc _ _ _
          _ = half_LK * (εSq_max * (half_LK * εSq_max)) := by rw [OrderedField.mul_comm (half_LK * εSq_max) εSq_max]
          _ = (half_LK * εSq_max) * (half_LK * εSq_max) := (OrderedField.mul_assoc _ _ _).symm
      rw [hlhs, OrderedField.mul_comm (normSq g_old) εSq_max] at hmul
      exact hmul
    · unfold δ
      rw [dot_smul_right, neg_mul]
      show -((s / normSq g_old) * normSq g_old) ≤ -s
      rw [OrderedField.div_mul_cancel s (normSq g_old) hg_ne]
      exact OrderedField.le_refl (-s)

/-- Theorem 4.2 (Closed-Form Sufficient Step Cap Under a `μ_K`-PL Incumbent Basin):
    If the incumbent basin satisfies the Polyak-Łojasiewicz condition
      `two_μ * (L_t - L_0) ≤ ‖g_old‖²` (`two_μ > 0`),
    and at the deadband boundary `L_t - L_0 ≥ B_inc - half_LK * εSq_max`,
    then choosing `εSq_max > 0` satisfying
      `(half_LK * half_LK + two_μ * half_LK) * εSq_max ≤ two_μ * B_inc`
    AUTOMATICALLY guarantees `(half_LK * half_LK) * εSq_max ≤ ‖g_old‖²` (deadband feasibility!). -/
theorem pl_basin_deadband_feasibility
    (L_t L_0 g_normSq two_μ half_LK εSq_max B_inc : K)
    (hμ : 0 < two_μ)
    (hPL : two_μ * (L_t - L_0) ≤ g_normSq)
    (hbnd : B_inc - half_LK * εSq_max ≤ L_t - L_0)
    (hcap : (half_LK * half_LK + two_μ * half_LK) * εSq_max ≤ two_μ * B_inc) :
    (half_LK * half_LK) * εSq_max ≤ g_normSq := by
  have h1 := mul_le_mul_of_nonneg_left (le_of_lt hμ) hbnd
  have h2 := OrderedField.le_trans h1 hPL
  -- h2 : two_μ * (B_inc - half_LK * εSq_max) ≤ g_normSq
  rw [mul_sub, ← OrderedField.mul_assoc two_μ half_LK εSq_max] at h2
  rw [right_distrib] at hcap
  have h3 := add_le_add_right (-(two_μ * half_LK * εSq_max)) hcap
  rw [OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero,
      ← OrderedField.sub_eq_add_neg] at h3
  exact OrderedField.le_trans h3 h2

/-- Counterexample 4.3 (Positive-Curvature Impossibility of Exact Zero-Degradation Acquisition):
    At a strict local minimum `θ*` of a `μ`-strongly convex incumbent loss (`μ > 0`, e.g.,
    `L_old(θ) = (μ/2) ‖θ - θ*‖²`), EVERY nonzero new-task acquisition step `δ ≠ 0`
    STRICTLY degrades `L_old` (`L_old(θ* + δ) > L_old(θ*)`).
    Hence exact zero-degradation (`B_inc = 0`) is mathematically IMPOSSIBLE whenever
    `H_old(θ*) ≻ 0` — any nonzero learning requires a strictly positive budget `B_inc > 0`
    or a zero-curvature (flat/isolated) direction! -/
theorem ce43_positive_curvature_impossibility {P : Nat}
    (θ_star δ : Fin P → K) (μ : K) (hμ : 0 < μ) (hδ : δ ≠ vZero) :
    let L_old := fun θ : Fin P → K => (μ / (1 + 1)) * normSq (vSub θ θ_star)
    L_old θ_star < L_old (vAdd θ_star δ) := by
  intro L_old
  have h0 : L_old θ_star = 0 := by
    unfold L_old
    have hs : vSub θ_star θ_star = vZero := by funext i; dsimp only [vSub, vZero]; exact sub_self _
    rw [hs, (normSq_eq_zero_iff vZero).mpr rfl, mul_zero]
  have hsub : vSub (vAdd θ_star δ) θ_star = δ := by
    funext i; dsimp only [vSub, vAdd]
    rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm (θ_star i) (δ i),
        OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
  have hns : 0 < normSq δ := by
    have h := normSq_pos_of_ne hδ
    have hz : vSub δ vZero = δ := by funext i; dsimp only [vSub, vZero]; exact sub_zero _
    rw [hz] at h; exact h
  rw [h0]
  unfold L_old
  rw [hsub]
  exact OrderedField.mul_pos (div_pos hμ zero_lt_two) hns

/-- Theorem 4.4 (Corrected Sufficient Conditions for Simultaneous Finite-Step New-Task
    Improvement AND Bounded Incumbent Degradation):
    Given `L_D`-smooth `L_new` and `L_K`-smooth `L_old`, a finite step `δ` simultaneously achieves:
      (1) STRICT new-task loss reduction `L_new(θ + δ) < L_new(θ)`, AND
      (2) Bounded incumbent loss `L_old(θ + δ) ≤ L_old(θ₀) + B_inc`
    whenever:
      - `⟨g_new, δ⟩ + (L_D / 2) ‖δ‖² < 0`, AND
      - `⟨g_old, δ⟩ + (L_K / 2) ‖δ‖² ≤ (L_old(θ₀) + B_inc) - L_old(θ)`. -/
theorem simultaneous_nonlinear_improvement_and_preservation {P : Nat}
    (L_new L_old : (Fin P → K) → K) (θ0 θ δ g_new g_old : Fin P → K)
    (half_LD half_LK B_inc : K)
    (hsmooth_new : L_new (vAdd θ δ) ≤ L_new θ + dot g_new δ + half_LD * normSq δ)
    (hsmooth_old : L_old (vAdd θ δ) ≤ L_old θ + dot g_old δ + half_LK * normSq δ)
    (hdesc_new : dot g_new δ + half_LD * normSq δ < 0)
    (hsafe_old : dot g_old δ + half_LK * normSq δ ≤ (L_old θ0 + B_inc) - L_old θ) :
    L_new (vAdd θ δ) < L_new θ ∧ L_old (vAdd θ δ) ≤ L_old θ0 + B_inc := by
  constructor
  · have h1 := add_lt_add_left (L_new θ) hdesc_new
    rw [add_zero, ← OrderedField.add_assoc] at h1
    exact lt_of_le_of_lt hsmooth_new h1
  · have h1 := OrderedField.add_le_add_left (L_old θ) hsafe_old
    rw [← OrderedField.add_assoc, OrderedField.sub_eq_add_neg,
        OrderedField.add_comm (L_old θ0 + B_inc) (-L_old θ),
        ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at h1
    exact OrderedField.le_trans hsmooth_old h1

end CIE_FV02.NonlinearPreservation
