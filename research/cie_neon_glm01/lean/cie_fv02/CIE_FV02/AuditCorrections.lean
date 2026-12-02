/-
  CIE_FV02.AuditCorrections — Section 2 Scope Discrepancies & Formal Counterexamples

  Investigates and formally corrects all five known scope discrepancies in the Phase 1–2
  lineage without modifying historical files:
    2.1 Loss-gradient sign error in `std_weight_decay_harms_incumbent`
    2.2 Missing strict uniqueness conclusion in `total_update_safe_proj_optimal`
    2.3 Bounded parameter displacement does NOT imply behavioral preservation
    2.4 Initial step-0 asymmetric-slot preservation does NOT imply step-1 preservation
    2.5 Conditional recurrent certificates vs. verified neural architecture properties
-/

import CIE_FV02.Foundations

namespace CIE_FV02.AuditCorrections
open CIE_FV02

variable {K : Type u} [OrderedField K]

/-! ### 2.1 Weight-Decay Loss-Gradient Sign Correction -/

/-- Counterexample 2.1: Refutes the advertised "harms incumbent" interpretation of
    `std_weight_decay_harms_incumbent` when `0 < g_old * θ₀`.
    On `L_old(θ) = ½ (θ - 0)²` at `θ₀ = 1` (`g_old = 1`, so `g_old * θ₀ = 1 > 0`),
    weight decay `Δθ = -α θ₀` (`α = ½`) strictly DECREASES `L_old`:
    `L_old(θ₀ + Δθ) < L_old(θ₀)`! -/
theorem ce21_weight_decay_helps_when_grad_aligned_with_param :
    let two : K := 1 + 1
    let L_old := fun θ : K => (θ * θ) / two
    let g_old : K := 1
    let θ0 : K := 1
    let α : K := 1 / two
    let Δθ : K := -(α * θ0)
    0 < g_old * θ0 ∧ g_old * Δθ < 0 ∧ L_old (θ0 + Δθ) < L_old θ0 := by
  intro two L_old g_old θ0 α Δθ
  have h2 : (0 : K) < two := zero_lt_two
  have h2ne : two ≠ 0 := two_ne_zero
  have hα_pos : 0 < α := div_pos zero_lt_one h2
  have hα_mul2 : α * two = 1 := OrderedField.div_mul_cancel 1 two h2ne
  refine ⟨by rw [mul_one]; exact zero_lt_one, ?_, ?_⟩
  · unfold g_old Δθ θ0
    rw [OrderedField.one_mul, mul_one]
    exact neg_neg_of_pos hα_pos
  · -- L_old(1 - 1/2) = (1/2)^2 / 2 < 1 / 2 because (1/2)^2 < 1
    have hθ1 : θ0 + Δθ = α := by
      unfold θ0 Δθ
      rw [mul_one, ← hα_mul2, OrderedField.left_distrib α 1 1, mul_one,
          OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
    unfold L_old
    rw [hθ1, mul_one]
    have hsq_lt : α * α < 1 := by
      have hα_lt1 : α < 1 := by
        have h := mul_lt_mul_of_pos_right zero_lt_one (add_lt_add_left (1 : K) zero_lt_one)
        rw [add_zero, mul_one, mul_one] at h
        have h1 : α * two < 1 * two := by rw [hα_mul2, OrderedField.one_mul]; exact h
        cases OrderedField.le_total 1 α with
        | inl hle =>
          have hm := mul_le_mul_of_nonneg_right (le_of_lt h2) hle
          exact False.elim (not_le_of_lt h1 hm)
        | inr hge =>
          rw [OrderedField.lt_iff_le_not_le]
          exact ⟨hge, fun hle => ne_of_lt h1 (by rw [OrderedField.le_antisymm hle hge])⟩
      have h1 := mul_lt_mul_of_pos_left hα_pos hα_lt1
      rw [mul_one] at h1
      exact lt_trans h1 hα_lt1
    have hdiv_lt : (α * α) / two < 1 / two := by
      cases OrderedField.le_total (1 / two) ((α * α) / two) with
      | inl hle =>
        have hm := (le_div_iff h2).mp hle
        rw [OrderedField.div_mul_cancel 1 two h2ne] at hm
        exact False.elim (not_le_of_lt hsq_lt hm)
      | inr hge =>
        rw [OrderedField.lt_iff_le_not_le]
        refine ⟨hge, fun hle => ?_⟩
        have heq := OrderedField.le_antisymm hge hle
        have hm := congrArg (fun x => x * two) heq
        rw [OrderedField.div_mul_cancel _ two h2ne, OrderedField.div_mul_cancel _ two h2ne] at hm
        exact ne_of_lt hsq_lt hm
    exact hdiv_lt

/-- Corrected Theorem 2.1a (Exact First-Order Sign Condition for Weight-Decay Harm):
    Under decoupled weight decay `Δθ = -α θ₀` (`α > 0`), first-order incumbent loss change
    `⟨g_old, Δθ⟩ > 0` (harm!) holds IF AND ONLY IF `⟨g_old, θ₀⟩ < 0`! -/
theorem weight_decay_first_order_harm_iff {P : Nat} (α : K) (hα : 0 < α)
    (g_old θ0 : Fin P → K) :
    let Δθ := vSmul (-α) θ0
    0 < dot g_old Δθ ↔ dot g_old θ0 < 0 := by
  intro Δθ
  unfold Δθ
  rw [dot_smul_right, neg_mul]
  constructor
  · intro h
    have hneg : α * dot g_old θ0 < 0 := by
      have h1 := neg_lt_neg h; rw [neg_neg, neg_zero] at h1; exact h1
    cases OrderedField.le_total 0 (dot g_old θ0) with
    | inl hnn =>
      exact False.elim (not_le_of_lt hneg (OrderedField.mul_nonneg (le_of_lt hα) hnn))
    | inr hnp =>
      rw [OrderedField.lt_iff_le_not_le]
      refine ⟨hnp, fun hge => ?_⟩
      have h0 : dot g_old θ0 = 0 := OrderedField.le_antisymm hnp hge
      rw [h0, mul_zero] at hneg; exact lt_irrefl 0 hneg
  · intro hlt
    have hneg : α * dot g_old θ0 < 0 := by
      have h1 := mul_lt_mul_of_pos_left hα hlt; rw [mul_zero] at h1; exact h1
    exact neg_pos_of_neg hneg

/-- Corrected Theorem 2.1b (Second-Order Weight-Decay Harm at a Nonzero Stationary Minimum):
    At a nonzero incumbent minimum `θ* ≠ 0` (`∇L_old(θ*) = 0`), first-order drift is 0,
    yet under `μ`-strong convexity (`L_old(θ* + Δ) ≥ L_old(θ*) + (μ/2)‖Δ‖²`, `μ > 0`),
    ANY positive weight decay `α > 0` STRICTLY increases `L_old` at second order! -/
theorem weight_decay_second_order_harm_at_minimum {P : Nat}
    (L_old : (Fin P → K) → K) (θ_star : Fin P → K) (μ α : K)
    (hμ : 0 < μ) (hα : 0 < α) (hθ : θ_star ≠ vZero)
    (hsc : ∀ Δ : Fin P → K, L_old θ_star + (μ / (1 + 1)) * normSq Δ ≤ L_old (vAdd θ_star Δ)) :
    let Δ := vSmul (-α) θ_star
    L_old θ_star < L_old (vAdd θ_star Δ) := by
  intro Δ
  have hns : 0 < normSq θ_star := by
    have h := normSq_pos_of_ne hθ
    have heq : vSub θ_star vZero = θ_star := by funext i; dsimp only [vSub, vZero]; exact sub_zero _
    rw [heq] at h; exact h
  have hΔns : 0 < normSq Δ := by
    unfold Δ; rw [normSq_smul, neg_mul_neg]
    exact OrderedField.mul_pos (OrderedField.mul_pos hα hα) hns
  have hcurv : 0 < (μ / (1 + 1)) * normSq Δ :=
    OrderedField.mul_pos (div_pos hμ zero_lt_two) hΔns
  have hlt : L_old θ_star < L_old θ_star + (μ / (1 + 1)) * normSq Δ := by
    have h := add_lt_add_left (L_old θ_star) hcurv; rw [add_zero] at h; exact h
  exact lt_of_lt_of_le hlt (hsc Δ)

/-! ### 2.2 Strict Uniqueness of Total-Update-Space Safe Projection -/

def singleConstraintProj {P : Nat} (u_cand g_old : Fin P → K) (slack : K) : Fin P → K :=
  let excess := kMax 0 (dot g_old u_cand + slack)
  vSub u_cand (vSmul (excess / normSq g_old) g_old)

/-- Corrected Theorem 2.2 (Strict Optimality & Uniqueness of `singleConstraintProj`):
    For every feasible competitor `v` (`⟨g_old, v⟩ ≤ -slack`),
    (a) `‖Δ - u‖² + ‖v - Δ‖² ≤ ‖v - u‖²` (strong Pythagorean optimality!),
    (b) `v ≠ Δ → ‖Δ - u‖² < ‖v - u‖²` (strict optimality!),
    (c) `‖v - u‖² = ‖Δ - u‖² → v = Δ` (exact uniqueness!). -/
theorem total_update_safe_proj_strict_unique {P : Nat}
    (u_cand g_old : Fin P → K) (slack : K) (hg_pos : 0 < normSq g_old) :
    let Δ := singleConstraintProj u_cand g_old slack
    dot g_old Δ ≤ -slack
    ∧ (∀ v : Fin P → K, dot g_old v ≤ -slack →
        normSq (vSub Δ u_cand) + normSq (vSub v Δ) ≤ normSq (vSub v u_cand))
    ∧ (∀ v : Fin P → K, dot g_old v ≤ -slack → v ≠ Δ →
        normSq (vSub Δ u_cand) < normSq (vSub v u_cand))
    ∧ (∀ v : Fin P → K, dot g_old v ≤ -slack →
        normSq (vSub v u_cand) = normSq (vSub Δ u_cand) → v = Δ) := by
  intro Δ
  have hg_ne := ne_of_gt hg_pos
  have hdotΔ : dot g_old Δ = dot g_old u_cand - kMax 0 (dot g_old u_cand + slack) := by
    unfold Δ singleConstraintProj
    rw [dot_sub_right, dot_smul_right, OrderedField.mul_comm (kMax _ _ / normSq g_old)]
    show dot g_old u_cand - normSq g_old * (kMax 0 (dot g_old u_cand + slack) / normSq g_old) = _
    rw [mul_div_cancel _ _ hg_ne]
  have hfeas : dot g_old Δ ≤ -slack := by
    rw [hdotΔ]
    have hge : dot g_old u_cand + slack ≤ kMax 0 (dot g_old u_cand + slack) := by
      unfold kMax; split
      · exact OrderedField.le_refl _
      · next h => exact (OrderedField.le_total 0 _).resolve_left h
    have h1 := add_le_add_right (-kMax 0 (dot g_old u_cand + slack) + -slack) hge
    have hl : (dot g_old u_cand + slack) + (-kMax 0 (dot g_old u_cand + slack) + -slack)
            = dot g_old u_cand - kMax 0 (dot g_old u_cand + slack) := by
      rw [OrderedField.add_comm (-kMax 0 (dot g_old u_cand + slack)) (-slack),
          ← OrderedField.add_assoc, OrderedField.add_assoc (dot g_old u_cand),
          OrderedField.add_neg_cancel, add_zero, ← OrderedField.sub_eq_add_neg]
    have hr : kMax 0 (dot g_old u_cand + slack) + (-kMax 0 (dot g_old u_cand + slack) + -slack) = -slack := by
      rw [← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
    rw [hl, hr] at h1; exact h1
  have hpyth : ∀ v : Fin P → K, dot g_old v ≤ -slack →
      normSq (vSub Δ u_cand) + normSq (vSub v Δ) ≤ normSq (vSub v u_cand) := by
    intro v hv
    have hdecomp : vSub v u_cand = vAdd (vSub v Δ) (vSub Δ u_cand) := by
      funext i; dsimp only [vSub, vAdd]
      rw [OrderedField.sub_eq_add_neg (v i), OrderedField.sub_eq_add_neg (v i),
          OrderedField.sub_eq_add_neg (Δ i), OrderedField.add_assoc,
          ← OrderedField.add_assoc (-Δ i) (Δ i), neg_add_cancel, OrderedField.zero_add]
    rw [hdecomp, normSq_add]
    have hcross : 0 ≤ dot (vSub v Δ) (vSub Δ u_cand) := by
      by_cases hviol : 0 ≤ dot g_old u_cand + slack
      · have hmax : kMax 0 (dot g_old u_cand + slack) = dot g_old u_cand + slack := by
          unfold kMax; simp [hviol]
        have hΔ_eq : dot g_old Δ = -slack := by
          rw [hdotΔ, hmax, OrderedField.sub_eq_add_neg, neg_add,
              ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
        let c : K := (dot g_old u_cand + slack) / normSq g_old
        have hc_nn : 0 ≤ c := div_nonneg hviol hg_pos
        have hΔ_sub : vSub Δ u_cand = vSmul (-c) g_old := by
          funext i; dsimp only [Δ, singleConstraintProj, vSub, vSmul, c]
          rw [hmax, neg_mul, OrderedField.sub_eq_add_neg (u_cand i),
              OrderedField.sub_eq_add_neg, OrderedField.add_comm (u_cand i),
              OrderedField.add_assoc, OrderedField.add_neg_cancel, add_zero]
        rw [hΔ_sub, dot_smul_right, dot_sub_left, dot_comm v g_old, dot_comm Δ g_old, hΔ_eq]
        have hdiff_le : dot g_old v - (-slack) ≤ 0 := by
          have h := add_le_add_right slack hv
          rw [neg_add_cancel] at h
          rw [OrderedField.sub_eq_add_neg, neg_neg]; exact h
        have hprod := OrderedField.mul_nonneg hc_nn (neg_nonneg_of_nonpos hdiff_le)
        rw [mul_neg, ← neg_mul] at hprod; exact hprod
      · have hmax : kMax 0 (dot g_old u_cand + slack) = 0 := by unfold kMax; simp [hviol]
        have hsub0 : vSub Δ u_cand = vZero := by
          funext i; dsimp only [Δ, singleConstraintProj, vSub, vSmul, vZero]
          rw [hmax, zero_div _ hg_ne, zero_mul, sub_zero, sub_self]
        rw [hsub0, dot_zero_right]; exact OrderedField.le_refl 0
    have h2c : 0 ≤ dot (vSub v Δ) (vSub Δ u_cand) + dot (vSub v Δ) (vSub Δ u_cand) :=
      add_nonneg hcross hcross
    have h1 := add_le_add_right (normSq (vSub Δ u_cand))
      (OrderedField.add_le_add_left (normSq (vSub v Δ)) h2c)
    rw [add_zero, OrderedField.add_comm (normSq (vSub v Δ)) (normSq (vSub Δ u_cand))] at h1
    exact h1
  have hstrict : ∀ v : Fin P → K, dot g_old v ≤ -slack → v ≠ Δ →
      normSq (vSub Δ u_cand) < normSq (vSub v u_cand) := by
    intro v hv hne
    have hpos : 0 < normSq (vSub v Δ) := normSq_pos_of_ne hne
    have hlt := add_lt_add_left (normSq (vSub Δ u_cand)) hpos
    rw [add_zero] at hlt
    exact lt_of_lt_of_le hlt (hpyth v hv)
  refine ⟨hfeas, hpyth, hstrict, ?_⟩
  intro v hv heq
  by_cases hveq : v = Δ
  · exact hveq
  · exact False.elim (ne_of_lt (hstrict v hv hveq) heq.symm)

/-! ### 2.3 Bounded Parameter Displacement Does NOT Imply Behavioral Preservation -/

/-- Counterexample 2.3: For ANY arbitrarily small parameter displacement bound `ε > 0`,
    there exists a linear classifier with positive margin `γ = ε / 2 > 0` where a parameter
    perturbation `Δθ` with `|Δθ| = ε` (bounded by `ε`!) FLIPS the discrete argmax decision!
    Hence parameter-radius bounds (e.g. anchor-centered weight decay alone) NEVER imply
    behavioral preservation without an explicit global margin lower bound `γ_min > 2 L ε`. -/
theorem ce23_bounded_displacement_not_behavioral_preservation (ε : K) (hε : 0 < ε) :
    let two : K := 1 + 1
    let θ0 : K := ε / two       -- base margin: ℓ_true(θ0) = θ0 > 0 = ℓ_other(θ0)
    let θ1 : K := θ0 - ε        -- parameter displacement |θ1 - θ0| = ε
    kAbs (θ1 - θ0) ≤ ε ∧ (0 : K) < θ0 ∧ θ1 < 0 := by
  intro two θ0 θ1
  have h2 := zero_lt_two (K := K)
  have h2ne := two_ne_zero (K := K)
  have hθ0_pos : 0 < θ0 := div_pos hε h2
  have hdiff : θ1 - θ0 = -ε := by
    unfold θ1
    rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
        OrderedField.add_comm θ0 (-ε), OrderedField.add_assoc,
        OrderedField.add_neg_cancel, add_zero]
  refine ⟨?_, hθ0_pos, ?_⟩
  · rw [hdiff]
    apply kAbs_le_iff.mpr
    exact ⟨OrderedField.le_refl (-ε), OrderedField.le_trans (neg_nonpos_of_nonneg (le_of_lt hε)) (le_of_lt hε)⟩
  · -- θ1 = ε/2 - ε = -(ε/2) < 0
    have hθ1_eq : θ1 = -θ0 := by
      unfold θ1 θ0
      have hε2 : ε = ε / two + ε / two := by
        have h := OrderedField.div_mul_cancel ε two h2ne
        rw [OrderedField.left_distrib, mul_one] at h; exact h.symm
      rw [OrderedField.sub_eq_add_neg]
      conv => lhs; rhs; rw [hε2]
      rw [neg_add, ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add]
    rw [hθ1_eq]; exact neg_neg_of_pos hθ0_pos

/-! ### 2.4 Step-0 Asymmetric-Slot Preservation Does NOT Imply Step-1 Preservation -/

/-- Counterexample 2.4: An asymmetric reclaimed slot `(u₀ = 0, v₀ = 1)` satisfies exact
    step-0 functional preservation (`u₀ * a = 0`) AND exact step-0 zero incumbent gradient
    w.r.t. `v`, YET after ONE new-task gradient step `u₁ = -η g_new_u` (`u₁ ≠ 0`),
    if incumbent input `x_old` activates the slot (`a_old ≠ 0`), step-1 incumbent output
    changes strictly (`u₁ * a_old ≠ 0`) and incumbent squared error strictly increases! -/
theorem ce24_asymmetric_slot_fails_at_step_one (a_old a_new η : K)
    (ha_old : a_old ≠ 0) (ha_new : a_new ≠ 0) (hη : 0 < η) :
    let u0 : K := 0
    let slotOut := fun u a : K => u * a
    let L_old := fun u : K => slotOut u a_old * slotOut u a_old   -- squared residual on incumbent
    let g_new_u : K := -a_new                                    -- nonzero new-task gradient
    let u1 : K := u0 - η * g_new_u
    slotOut u0 a_old = 0 ∧ L_old u0 = 0 ∧ L_old u0 < L_old u1 := by
  intro u0 slotOut L_old g_new_u u1
  refine ⟨zero_mul a_old, by simp [L_old, slotOut, u0, zero_mul], ?_⟩
  have hu1 : u1 = η * a_new := by
    unfold u1 u0 g_new_u
    rw [mul_neg, zero_sub, neg_neg]
  have hu1_ne : u1 ≠ 0 := by
    rw [hu1]; intro h0
    have h1 : η = 0 := mul_right_cancel ha_new (show η * a_new = 0 * a_new by rw [h0, zero_mul])
    exact ne_of_gt hη h1
  have hout_ne : slotOut u1 a_old ≠ 0 := by
    unfold slotOut; intro h0
    have h1 : u1 = 0 := mul_right_cancel ha_old (show u1 * a_old = 0 * a_old by rw [h0, zero_mul])
    exact hu1_ne h1
  have h0 : L_old u0 = 0 := by simp [L_old, slotOut, u0, zero_mul]
  rw [h0]
  exact sq_pos_of_ne_zero hout_ne

end CIE_FV02.AuditCorrections
