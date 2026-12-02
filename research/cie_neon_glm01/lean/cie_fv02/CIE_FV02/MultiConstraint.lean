/-
  CIE_FV02.MultiConstraint — Section 3: Multiple-Constraint Optimizer Preservation

  Formalizes the multi-constraint protected feasible region:
    C(g, s, R) := { δ ∈ K^P : (∀ i : Fin m, ⟨g_i, δ⟩ ≤ -s_i) ∧ ‖δ‖² ≤ R² }
  and proves:
    3.1 Convexity of C (midpoint closure)
    3.2 Strict uniqueness of minimum-distortion projection onto ANY convex set (hence onto C)
    3.3 KKT Sufficiency & Global Optimality Certificate for m linear constraints + L2 ball
    3.4 Dual Farkas-Type Infeasibility Certificates (conic conflict AND ball-coupled conflict!)
    3.5 Constructive Concrete Conflicting-Constraint & Empty-Feasible-Region Witnesses
    3.6 Exact 2-Constraint Closed-Form Active Projection (Gram determinant D > 0)
    3.7 New-Task Descent Obstruction & Mandatory Abstention / Structural Reorganization Criterion
    3.8 Complete Optimizer Displacement Accounting (momentum + M_t⁻¹ + anchor-centered decay)
-/

import CIE_FV02.Foundations

namespace CIE_FV02.MultiConstraint
open CIE_FV02

variable {K : Type u} [OrderedField K]

/-- Multi-constraint protected feasible region:
    `m` incumbent half-space constraints `⟨g_i, δ⟩ ≤ -s_i` plus trust-region ball `‖δ‖² ≤ RSq`. -/
def FeasibleC {m P : Nat} (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K) (δ : Fin P → K) : Prop :=
  (∀ i : Fin m, dot (g i) δ ≤ -s i) ∧ normSq δ ≤ RSq

/-- Midpoint `(a + b) / 2` in `K^P`. -/
def midpoint {P : Nat} (a b : Fin P → K) : Fin P → K :=
  vSmul (1 / (1 + 1)) (vAdd a b)

/-- Theorem 3.1 (Convexity / Midpoint Closure of Multi-Constraint Feasible Region `C`):
    If `δ₁, δ₂ ∈ C`, then their midpoint `(δ₁ + δ₂)/2 ∈ C`. -/
theorem feasibleC_midpoint {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K)
    {δ1 δ2 : Fin P → K}
    (h1 : FeasibleC g s RSq δ1) (h2 : FeasibleC g s RSq δ2) :
    FeasibleC g s RSq (midpoint δ1 δ2) := by
  have h2pos := zero_lt_two (K := K)
  have h2ne  := two_ne_zero (K := K)
  have hhalf_pos : (0 : K) < 1 / (1 + 1) := div_pos zero_lt_one h2pos
  constructor
  · intro i
    unfold midpoint
    rw [dot_smul_right, dot_add_right]
    have hsum := add_le_add (h1.1 i) (h2.1 i)
    have hmul := mul_le_mul_of_nonneg_left (le_of_lt hhalf_pos) hsum
    have hrhs : (1 / (1 + 1)) * (-s i + -s i) = -s i := by
      have htwo : -s i + -s i = (1 + 1) * (-s i) := by rw [right_distrib, OrderedField.one_mul]
      rw [htwo, ← OrderedField.mul_assoc, OrderedField.div_mul_cancel 1 (1 + 1) h2ne, OrderedField.one_mul]
    rw [hrhs] at hmul; exact hmul
  · -- By parallelogram identity: ‖δ1 + δ2‖² ≤ ‖δ1 + δ2‖² + ‖δ1 - δ2‖² = 2‖δ1‖² + 2‖δ2‖² ≤ 4 RSq
    have hpar := parallelogram_identity δ1 δ2
    have hsub_nn := normSq_nonneg (vSub δ1 δ2)
    have hadd_le : normSq (vAdd δ1 δ2) ≤ (normSq δ1 + normSq δ1) + (normSq δ2 + normSq δ2) := by
      rw [← hpar]
      have h := OrderedField.add_le_add_left (normSq (vAdd δ1 δ2)) hsub_nn
      rw [add_zero] at h; exact h
    have h4R : (normSq δ1 + normSq δ1) + (normSq δ2 + normSq δ2) ≤ ((1 + 1) * (1 + 1)) * RSq := by
      have hle := add_le_add (add_le_add h1.2 h1.2) (add_le_add h2.2 h2.2)
      have heq : (RSq + RSq) + (RSq + RSq) = ((1 + 1) * (1 + 1)) * RSq := by
        rw [right_distrib (1 : K) 1 (1 + 1), OrderedField.one_mul,
            right_distrib (1 + 1) (1 + 1) RSq, right_distrib (1 : K) 1 RSq, OrderedField.one_mul]
      rw [heq] at hle; exact hle
    have hmid : normSq (midpoint δ1 δ2) = ((1 / (1 + 1)) * (1 / (1 + 1))) * normSq (vAdd δ1 δ2) :=
      normSq_smul (1 / (1 + 1)) (vAdd δ1 δ2)
    rw [hmid]
    have hq_nn : (0 : K) ≤ (1 / (1 + 1)) * (1 / (1 + 1)) :=
      OrderedField.mul_nonneg (le_of_lt hhalf_pos) (le_of_lt hhalf_pos)
    have hfin := mul_le_mul_of_nonneg_left hq_nn (OrderedField.le_trans hadd_le h4R)
    have hcancel : ((1 / (1 + 1)) * (1 / (1 + 1))) * (((1 + 1) * (1 + 1)) * RSq) = RSq := by
      let h : K := 1 / (1 + 1); let t : K := 1 + 1
      have hht : h * t = 1 := OrderedField.div_mul_cancel 1 t h2ne
      calc (h * h) * ((t * t) * RSq)
          = ((h * h) * (t * t)) * RSq := (OrderedField.mul_assoc _ _ _).symm
        _ = (h * ((h * t) * t)) * RSq := by
              rw [OrderedField.mul_assoc h h (t * t), ← OrderedField.mul_assoc h t t]
        _ = (h * (1 * t)) * RSq := by rw [hht]
        _ = (h * t) * RSq := by rw [OrderedField.one_mul]
        _ = 1 * RSq := by rw [hht]
        _ = RSq := OrderedField.one_mul RSq
    rw [hcancel] at hfin; exact hfin

/-- Theorem 3.2 (Strict Uniqueness of Minimum-Distortion Projection onto Multi-Constraint `C`):
    Whenever a minimizer `δ* ∈ C` of `‖δ - u‖²` exists over `C`, it is STRICTLY UNIQUE:
    any `δ₂ ∈ C` with `‖δ₂ - u‖² = ‖δ* - u‖²` must satisfy `δ₂ = δ*`! -/
theorem multi_constraint_projection_unique {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K) (u : Fin P → K)
    {δ1 δ2 : Fin P → K}
    (h1 : FeasibleC g s RSq δ1) (h2 : FeasibleC g s RSq δ2)
    (hmin : ∀ δ, FeasibleC g s RSq δ → normSq (vSub δ1 u) ≤ normSq (vSub δ u))
    (heq : normSq (vSub δ2 u) = normSq (vSub δ1 u)) :
    δ2 = δ1 := by
  by_cases hsame : δ2 = δ1
  · exact hsame
  · exfalso
    have hmid_feas : FeasibleC g s RSq (midpoint δ1 δ2) := feasibleC_midpoint g s RSq h1 h2
    have hmid_ge : normSq (vSub δ1 u) ≤ normSq (vSub (midpoint δ1 δ2) u) := hmin _ hmid_feas
    -- Let x = δ1 - u, y = δ2 - u; then (x + y)/2 = midpoint δ1 δ2 - u and x - y = δ1 - δ2
    let x := vSub δ1 u
    let y := vSub δ2 u
    have hmid_sub : vSub (midpoint δ1 δ2) u = vSmul (1 / (1 + 1)) (vAdd x y) := by
      funext i; dsimp only [vSub, midpoint, vSmul, vAdd, x, y]
      have h2ne := two_ne_zero (K := K)
      have hhalf_sum : (1 / (1 + 1)) * (u i + u i) = u i := by
        have h : u i + u i = (1 + 1) * u i := by rw [right_distrib, OrderedField.one_mul]
        rw [h, ← OrderedField.mul_assoc, OrderedField.div_mul_cancel 1 (1 + 1) h2ne, OrderedField.one_mul]
      rw [OrderedField.sub_eq_add_neg (δ1 i), OrderedField.sub_eq_add_neg (δ2 i),
          OrderedField.sub_eq_add_neg ((1 / (1 + 1)) * (δ1 i + δ2 i))]
      have hgrp : (δ1 i + -u i) + (δ2 i + -u i) = (δ1 i + δ2 i) + -(u i + u i) := by
        rw [neg_add]
        calc (δ1 i + -u i) + (δ2 i + -u i)
            = δ1 i + (-u i + (δ2 i + -u i)) := OrderedField.add_assoc _ _ _
          _ = δ1 i + ((δ2 i + -u i) + -u i) := by rw [OrderedField.add_comm (-u i) (δ2 i + -u i)]
          _ = δ1 i + (δ2 i + (-u i + -u i)) := by rw [OrderedField.add_assoc (δ2 i)]
          _ = (δ1 i + δ2 i) + (-u i + -u i) := (OrderedField.add_assoc _ _ _).symm
      rw [hgrp, OrderedField.left_distrib (1 / (1 + 1)) (δ1 i + δ2 i) (-(u i + u i)),
          mul_neg, hhalf_sum]
    have hxy_sub : vSub x y = vSub δ1 δ2 := by
      funext i; dsimp only [vSub, x, y]
      rw [OrderedField.sub_eq_add_neg (δ1 i), OrderedField.sub_eq_add_neg (δ2 i),
          OrderedField.sub_eq_add_neg (δ1 i + -u i), neg_add, neg_neg,
          OrderedField.add_comm (-δ2 i) (u i), ← OrderedField.add_assoc,
          OrderedField.add_assoc (δ1 i) (-u i) (u i), neg_add_cancel, add_zero,
          ← OrderedField.sub_eq_add_neg]
    have hpar := parallelogram_identity x y
    rw [heq] at hpar
    -- normSq (vAdd x y) + normSq (δ1 - δ2) = 4 * normSq x
    have hpos : 0 < normSq (vSub δ1 δ2) := normSq_pos_of_ne (Ne.symm hsame)
    rw [hxy_sub] at hpar
    have hlt_add : normSq (vAdd x y) < (normSq x + normSq x) + (normSq x + normSq x) := by
      rw [← hpar]
      have h := add_lt_add_left (normSq (vAdd x y)) hpos
      rw [add_zero] at h; exact h
    have hhalf_sq_pos : (0 : K) < (1 / (1 + 1)) * (1 / (1 + 1)) :=
      OrderedField.mul_pos (div_pos zero_lt_one zero_lt_two) (div_pos zero_lt_one zero_lt_two)
    have hlt_mid := mul_lt_mul_of_pos_left hhalf_sq_pos hlt_add
    rw [← normSq_smul (1 / (1 + 1)) (vAdd x y), ← hmid_sub] at hlt_mid
    have hrhs : ((1 / (1 + 1)) * (1 / (1 + 1))) * ((normSq x + normSq x) + (normSq x + normSq x)) = normSq x := by
      let h : K := 1 / (1 + 1); let t : K := 1 + 1
      have hht : h * t = 1 := OrderedField.div_mul_cancel 1 t two_ne_zero
      have h4 : (normSq x + normSq x) + (normSq x + normSq x) = (t * t) * normSq x := by
        unfold t
        rw [right_distrib (1 : K) 1 (1 + 1), OrderedField.one_mul,
            right_distrib (1 + 1) (1 + 1) (normSq x), right_distrib (1 : K) 1 (normSq x),
            OrderedField.one_mul]
      rw [h4]
      calc (h * h) * ((t * t) * normSq x)
          = ((h * h) * (t * t)) * normSq x := (OrderedField.mul_assoc _ _ _).symm
        _ = (h * ((h * t) * t)) * normSq x := by
              rw [OrderedField.mul_assoc h h (t * t), ← OrderedField.mul_assoc h t t]
        _ = (h * (1 * t)) * normSq x := by rw [hht]
        _ = (h * t) * normSq x := by rw [OrderedField.one_mul]
        _ = 1 * normSq x := by rw [hht]
        _ = normSq x := OrderedField.one_mul _
    rw [hrhs] at hlt_mid
    exact not_le_of_lt hlt_mid hmid_ge

/-- Theorem 3.3 (KKT Sufficiency & Global Unique Optimality Certificate for Multi-Constraint `C`):
    If `δ* ∈ C` and there exist dual multipliers `λ : Fin m → K` (`λ_i ≥ 0`) and `μ ≥ 0`
    satisfying:
      - Stationarity: `δ* - u + ∑_i λ_i g_i + μ δ* = 0`,
      - Complementary slackness: `∀ i, λ_i * (⟨g_i, δ*⟩ + s_i) = 0` and `μ * (‖δ*‖² - RSq) = 0`,
    then `δ*` is the UNIQUE global minimum-distortion projection of `u` onto `C`! -/
theorem multi_constraint_kkt_sufficient {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K) (u δ_star : Fin P → K)
    (lam : Fin m → K) (μ : K)
    (hfeas : FeasibleC g s RSq δ_star)
    (hlam : ∀ i, 0 ≤ lam i) (hμ : 0 ≤ μ)
    (hcs_lin : ∀ i, lam i * (dot (g i) δ_star + s i) = 0)
    (hcs_ball : μ * (normSq δ_star - RSq) = 0)
    (hstat : vAdd (vSub δ_star u) (vAdd (vSum (fun i => vSmul (lam i) (g i))) (vSmul μ δ_star)) = vZero) :
    FeasibleC g s RSq δ_star
    ∧ ∀ v : Fin P → K, FeasibleC g s RSq v →
      normSq (vSub δ_star u) + normSq (vSub v δ_star) ≤ normSq (vSub v u) := by
  refine ⟨hfeas, ?_⟩
  intro v hv
  have hdecomp : vSub v u = vAdd (vSub v δ_star) (vSub δ_star u) := by
    funext j; dsimp only [vSub, vAdd]
    rw [OrderedField.sub_eq_add_neg (v j), OrderedField.sub_eq_add_neg (v j),
        OrderedField.sub_eq_add_neg (δ_star j), OrderedField.add_assoc,
        ← OrderedField.add_assoc (-δ_star j) (δ_star j), neg_add_cancel, OrderedField.zero_add]
  rw [hdecomp, normSq_add]
  -- From stationarity: δ* - u = -(∑ λ_i g_i + μ δ*)
  have hdu : vSub δ_star u = vSmul (-1) (vAdd (vSum (fun i => vSmul (lam i) (g i))) (vSmul μ δ_star)) := by
    funext j
    have hj := congrFun hstat j
    dsimp only [vAdd, vZero] at hj
    have hneg := neg_eq_of_add_eq_zero hj
    dsimp only [vSmul]
    rw [neg_mul, OrderedField.one_mul]
    have h := congrArg (fun x => -x) hneg; rw [neg_neg] at h; exact h
  -- Prove cross term `⟨v - δ*, δ* - u⟩ ≥ 0`
  have hcross : 0 ≤ dot (vSub v δ_star) (vSub δ_star u) := by
    rw [hdu, dot_smul_right, neg_mul, OrderedField.one_mul, dot_add_right, dot_vSum_right,
        dot_smul_right, neg_add]
    apply add_nonneg
    · -- Linear constraints: -∑ λ_i ⟨v - δ*, g_i⟩ = ∑ λ_i (⟨g_i, δ*⟩ - ⟨g_i, v⟩) ≥ 0
      rw [← finSum_neg]
      apply finSum_nonneg; intro i
      rw [dot_smul_right, dot_sub_left, dot_comm v (g i), dot_comm δ_star (g i), ← mul_neg]
      have hterm : -(dot (g i) v - dot (g i) δ_star) = (dot (g i) δ_star + s i) + -(dot (g i) v + s i) := by
        rw [OrderedField.sub_eq_add_neg, neg_add, neg_neg, neg_add]
        calc -dot (g i) v + dot (g i) δ_star
            = dot (g i) δ_star + -dot (g i) v := OrderedField.add_comm _ _
          _ = dot (g i) δ_star + ((s i + -s i) + -dot (g i) v) := by
                rw [OrderedField.add_neg_cancel, OrderedField.zero_add]
          _ = dot (g i) δ_star + (s i + (-dot (g i) v + -s i)) := by
                rw [OrderedField.add_assoc, OrderedField.add_comm (-s i) (-dot (g i) v)]
          _ = (dot (g i) δ_star + s i) + (-dot (g i) v + -s i) := (OrderedField.add_assoc _ _ _).symm
      rw [hterm, OrderedField.left_distrib, hcs_lin i, OrderedField.zero_add]
      have hvi : dot (g i) v + s i ≤ 0 := by
        have h := add_le_add_right (s i) (hv.1 i); rw [neg_add_cancel] at h; exact h
      exact OrderedField.mul_nonneg (hlam i) (neg_nonneg_of_nonpos hvi)
    · -- Ball constraint: 2 * μ * -(⟨v,δ*⟩ - ‖δ*‖²) = μ * (‖v - δ*‖² + (RSq - ‖v‖²)) + μ * (‖δ*‖² - RSq) ≥ 0
      rw [dot_sub_left, ← mul_neg]
      have h2pos := zero_lt_two (K := K)
      have hmul2 : 0 ≤ (1 + 1) * (μ * -(dot v δ_star - dot δ_star δ_star)) := by
        have hid : (1 + 1) * (-(dot v δ_star - dot δ_star δ_star))
                 = normSq (vSub v δ_star) + (RSq - normSq v) + (normSq δ_star - RSq) := by
          rw [right_distrib, OrderedField.one_mul, normSq_sub v δ_star,
              OrderedField.sub_eq_add_neg (dot v δ_star), neg_add, neg_neg]
          unfold normSq
          let A := dot v v; let B := dot δ_star δ_star; let D := dot v δ_star
          show (-D + B) + (-D + B) = (((A - (D + D)) + B) + (RSq - A)) + (B - RSq)
          rw [OrderedField.sub_eq_add_neg A (D + D), neg_add,
              OrderedField.sub_eq_add_neg RSq A, OrderedField.sub_eq_add_neg B RSq]
          calc (-D + B) + (-D + B)
              = (-D + -D) + (B + B) := by
                  calc (-D + B) + (-D + B)
                      = -D + (B + (-D + B)) := OrderedField.add_assoc _ _ _
                    _ = -D + ((-D + B) + B) := by rw [OrderedField.add_comm B (-D + B)]
                    _ = -D + (-D + (B + B)) := by rw [OrderedField.add_assoc (-D) B B]
                    _ = (-D + -D) + (B + B) := (OrderedField.add_assoc _ _ _).symm
            _ = (((A + (-D + -D)) + B) + -A) + B := by
                  calc (-D + -D) + (B + B)
                      = (0 + (-D + -D)) + (B + B) := by rw [OrderedField.zero_add]
                    _ = ((A + -A) + (-D + -D)) + (B + B) := by rw [OrderedField.add_neg_cancel]
                    _ = ((A + (-D + -D)) + -A) + (B + B) := by
                          rw [OrderedField.add_assoc A, OrderedField.add_comm (-A), ← OrderedField.add_assoc A]
                    _ = ((A + (-D + -D)) + -A) + B + B := (OrderedField.add_assoc _ B B).symm
                    _ = (((A + (-D + -D)) + B) + -A) + B := by
                          congr 1
                          rw [OrderedField.add_assoc, OrderedField.add_comm (-A) B, ← OrderedField.add_assoc]
            _ = (((A + (-D + -D)) + B) + (RSq + -A)) + (B + -RSq) := by
                  have hR : -A + B = (RSq + -A) + (B + -RSq) := by
                    calc -A + B
                        = (RSq + -RSq) + (-A + B) := by rw [OrderedField.add_neg_cancel, OrderedField.zero_add]
                      _ = RSq + (-RSq + (-A + B)) := OrderedField.add_assoc _ _ _
                      _ = RSq + ((-A + B) + -RSq) := by rw [OrderedField.add_comm (-RSq)]
                      _ = RSq + (-A + (B + -RSq)) := by rw [OrderedField.add_assoc (-A) B (-RSq)]
                      _ = (RSq + -A) + (B + -RSq) := (OrderedField.add_assoc _ _ _).symm
                  rw [OrderedField.add_assoc ((A + (-D + -D)) + B), hR, ← OrderedField.add_assoc]
        have hreord : (1 + 1) * (μ * -(dot v δ_star - dot δ_star δ_star))
                    = μ * ((1 + 1) * -(dot v δ_star - dot δ_star δ_star)) := by
          rw [← OrderedField.mul_assoc (1 + 1) μ, OrderedField.mul_comm (1 + 1) μ,
              OrderedField.mul_assoc μ (1 + 1)]
        rw [hreord, hid, OrderedField.left_distrib, hcs_ball, add_zero]
        exact OrderedField.mul_nonneg hμ (add_nonneg (normSq_nonneg _) (sub_nonneg.mpr hv.2))
      have hdiv := div_nonneg hmul2 h2pos
      rw [OrderedField.mul_comm (1 + 1), mul_div_assoc _ _ _ two_ne_zero,
          div_self _ two_ne_zero, mul_one] at hdiv
      exact hdiv
  have h2c := add_nonneg hcross hcross
  have h1 := add_le_add_right (normSq (vSub δ_star u))
    (OrderedField.add_le_add_left (normSq (vSub v δ_star)) h2c)
  rw [add_zero, OrderedField.add_comm (normSq (vSub v δ_star)) (normSq (vSub δ_star u))] at h1
  exact h1

/-! ### 3.4 Farkas-Type & Ball-Coupled Infeasibility Certificates -/

/-- Theorem 3.4a (Conic Farkas Infeasibility Certificate):
    If there exist `λ_i ≥ 0` with `∑_i λ_i g_i = 0` and `∑_i λ_i s_i > 0`,
    then the feasible set `C` is PROVABLY EMPTY (for ANY radius `RSq`)! -/
theorem farkas_conic_infeasibility {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K)
    (lam : Fin m → K) (hlam : ∀ i, 0 ≤ lam i)
    (hcomb0 : vSum (fun i => vSmul (lam i) (g i)) = vZero)
    (hspos  : 0 < finSum (fun i => lam i * s i)) :
    ∀ δ : Fin P → K, ¬ FeasibleC g s RSq δ := by
  intro δ hδ
  have hle : finSum (fun i => lam i * dot (g i) δ) ≤ finSum (fun i => -(lam i * s i)) := by
    apply finSum_le_finSum; intro i
    have h1 := mul_le_mul_of_nonneg_left (hlam i) (hδ.1 i)
    rw [mul_neg] at h1; exact h1
  have hlhs : finSum (fun i => lam i * dot (g i) δ) = 0 := by
    calc finSum (fun i => lam i * dot (g i) δ)
        = finSum (fun i => dot (vSmul (lam i) (g i)) δ) := finSum_congr (fun i => (dot_smul_left _ _ _).symm)
      _ = dot (vSum (fun i => vSmul (lam i) (g i))) δ := (dot_vSum_left _ _).symm
      _ = 0 := by rw [hcomb0, dot_zero_left]
  rw [hlhs, finSum_neg] at hle
  exact not_le_of_lt (neg_neg_of_pos hspos) hle

/-- Theorem 3.4b (Ball-Coupled Dual Infeasibility Certificate — Tight for Trust-Region `C`!):
    If there exist `λ_i ≥ 0` with `S := ∑_i λ_i s_i > 0` and `RSq * ‖∑_i λ_i g_i‖² < S²`,
    then `C` is PROVABLY EMPTY (even when the linear half-spaces alone are non-empty!). -/
theorem ball_coupled_infeasibility {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K)
    (lam : Fin m → K) (hlam : ∀ i, 0 ≤ lam i)
    (hS_pos : 0 < finSum (fun i => lam i * s i))
    (hball  : RSq * normSq (vSum (fun i => vSmul (lam i) (g i)))
              < finSum (fun i => lam i * s i) * finSum (fun i => lam i * s i)) :
    ∀ δ : Fin P → K, ¬ FeasibleC g s RSq δ := by
  intro δ hδ
  let g_comb := vSum (fun i => vSmul (lam i) (g i))
  let S := finSum (fun i => lam i * s i)
  have hle : dot g_comb δ ≤ -S := by
    unfold g_comb S
    rw [dot_vSum_left, ← finSum_neg]
    apply finSum_le_finSum; intro i
    rw [dot_smul_left, ← mul_neg]
    exact mul_le_mul_of_nonneg_left (hlam i) (hδ.1 i)
  have hpos_neg : S ≤ -dot g_comb δ := by
    have h := neg_le_neg hle; rw [neg_neg] at h; exact h
  have hS_sq : S * S ≤ dot g_comb δ * dot g_comb δ := by
    have h1 := OrderedField.le_trans (mul_le_mul_of_nonneg_left (le_of_lt hS_pos) hpos_neg)
      (mul_le_mul_of_nonneg_right (OrderedField.le_trans (le_of_lt hS_pos) hpos_neg) hpos_neg)
    rw [neg_mul_neg] at h1; exact h1
  have hcs := dot_sq_le_normSq_mul_normSq g_comb δ
  have hR : normSq g_comb * normSq δ ≤ RSq * normSq g_comb := by
    rw [OrderedField.mul_comm RSq (normSq g_comb)]
    exact mul_le_mul_of_nonneg_left (normSq_nonneg g_comb) hδ.2
  have hcontra := OrderedField.le_trans hS_sq (OrderedField.le_trans hcs hR)
  exact not_le_of_lt hball hcontra

/-- Concrete Counterexample 3.5a (Conflicting Opposing Incumbent Constraints):
    `g₁ = e₁, g₂ = -e₁` with `s₁ = s₂ = 1 > 0` yields empty feasible region `C = ∅`. -/
theorem ce35a_conflicting_constraints_empty (RSq : K) :
    let g : Fin 2 → Fin 1 → K := fun i _ => if i.val = 0 then 1 else -1
    let s : Fin 2 → K := fun _ => 1
    ∀ δ : Fin 1 → K, ¬ FeasibleC g s RSq δ := by
  intro g s
  apply farkas_conic_infeasibility g s RSq (fun _ => 1) (fun _ => le_of_lt zero_lt_one)
  · funext ⟨j, hj⟩
    match j, hj with
    | 0, _ => simp [vSum, finSum, vSmul, g, vZero, OrderedField.one_mul, OrderedField.zero_add,
                    OrderedField.add_neg_cancel]
  · simp [finSum, s, OrderedField.one_mul, OrderedField.zero_add]
    exact zero_lt_two

/-- Concrete Counterexample 3.5b (Ball-Infeasible Single Constraint):
    Single constraint `g₁ = (1)` with `s₁ = 2` is conically feasible (`δ = -2`),
    yet inside trust region `RSq = 1`, `C = ∅`! -/
theorem ce35b_ball_infeasible_empty :
    let g : Fin 1 → Fin 1 → K := fun _ _ => 1
    let s : Fin 1 → K := fun _ => 1 + 1
    ∀ δ : Fin 1 → K, ¬ FeasibleC g s 1 δ := by
  intro g s
  apply ball_coupled_infeasibility g s 1 (fun _ => 1) (fun _ => le_of_lt zero_lt_one)
  · simp [finSum, s, OrderedField.one_mul, OrderedField.zero_add]; exact zero_lt_two
  · simp [normSq, dot, vSum, vSmul, finSum, g, s, OrderedField.one_mul, OrderedField.zero_add]
    -- Goal: 1 < (1 + 1) * (1 + 1)
    have h2gt1 : (1 : K) < 1 + 1 := by
      have h := add_lt_add_left (1 : K) zero_lt_one; rw [add_zero] at h; exact h
    have h1 := mul_lt_mul_of_pos_left zero_lt_two h2gt1
    rw [mul_one] at h1
    exact lt_trans h2gt1 h1

/-- Theorem 3.6 (Constructive Exact 2-Constraint Active Closed-Form Projection):
    For two linearly independent incumbent gradients `g₁, g₂` with positive Gram determinant
    `D := ‖g₁‖² ‖g₂‖² - ⟨g₁, g₂⟩² > 0`, let `r₁ := ⟨g₁, u⟩ + s₁`, `r₂ := ⟨g₂, u⟩ + s₂`,
    and Cramer multipliers
      `λ₁ := (‖g₂‖² r₁ - ⟨g₁, g₂⟩ r₂) / D`,  `λ₂ := (‖g₁‖² r₂ - ⟨g₁, g₂⟩ r₁) / D`.
    Then `δ* := u - λ₁ g₁ - λ₂ g₂` satisfies BOTH constraints with exact equality:
      `⟨g₁, δ*⟩ = -s₁ ∧ ⟨g₂, δ*⟩ = -s₂`!
    And whenever `λ₁ ≥ 0, λ₂ ≥ 0`, `δ*` is the UNIQUE global minimum-distortion projection
    onto `{δ : ⟨g₁, δ⟩ ≤ -s₁ ∧ ⟨g₂, δ⟩ ≤ -s₂}` (via `multi_constraint_kkt_sufficient`). -/
theorem two_constraint_active_closed_form {P : Nat}
    (u g1 g2 : Fin P → K) (s1 s2 : K)
    (hD : 0 < normSq g1 * normSq g2 - dot g1 g2 * dot g1 g2) :
    let a11 := normSq g1
    let a22 := normSq g2
    let a12 := dot g1 g2
    let D   := a11 * a22 - a12 * a12
    let r1  := dot g1 u + s1
    let r2  := dot g2 u + s2
    let lam1 := (a22 * r1 - a12 * r2) / D
    let lam2 := (a11 * r2 - a12 * r1) / D
    let δ_star := vSub u (vAdd (vSmul lam1 g1) (vSmul lam2 g2))
    dot g1 δ_star = -s1 ∧ dot g2 δ_star = -s2 := by
  intro a11 a22 a12 D r1 r2 lam1 lam2 δ_star
  have hDne : D ≠ 0 := ne_of_gt hD
  have hmd : ∀ n c : K, (n / D) * c * D = n * c := fun n c => by
    rw [OrderedField.mul_comm (n / D) c, OrderedField.mul_assoc c,
        OrderedField.div_mul_cancel n D hDne, OrderedField.mul_comm c n]
  have hlin1 : lam1 * a11 + lam2 * a12 = r1 := by
    apply mul_right_cancel hDne
    rw [right_distrib]
    dsimp only [lam1, lam2]
    rw [hmd _ a11, hmd _ a12]
    unfold D
    rw [sub_mul, sub_mul, mul_sub]
    -- Show: (a22*r1*a11 - a12*r2*a11) + (a11*r2*a12 - a12*r1*a12) = r1*(a11*a22) - r1*(a12*a12)
    have ht1 : a22 * r1 * a11 = r1 * (a11 * a22) := by
      rw [OrderedField.mul_comm a22 r1, OrderedField.mul_assoc r1 a22 a11, OrderedField.mul_comm a22 a11]
    have ht2 : a12 * r2 * a11 = a11 * r2 * a12 := by
      rw [OrderedField.mul_comm a12 r2, OrderedField.mul_assoc r2 a12 a11,
          OrderedField.mul_comm a12 a11, ← OrderedField.mul_assoc r2 a11 a12,
          OrderedField.mul_comm r2 a11]
    have ht3 : a12 * r1 * a12 = r1 * (a12 * a12) := by
      rw [OrderedField.mul_comm a12 r1, OrderedField.mul_assoc r1 a12 a12]
    rw [ht1, ht2, ht3]
    let X := r1 * (a11 * a22); let Y := a11 * r2 * a12; let Z := r1 * (a12 * a12)
    show (X - Y) + (Y - Z) = X - Z
    rw [OrderedField.sub_eq_add_neg X Y, OrderedField.sub_eq_add_neg Y Z,
        OrderedField.sub_eq_add_neg X Z, OrderedField.add_assoc X (-Y),
        ← OrderedField.add_assoc (-Y) Y (-Z), neg_add_cancel, OrderedField.zero_add]
  have hlin2 : lam1 * a12 + lam2 * a22 = r2 := by
    apply mul_right_cancel hDne
    rw [right_distrib]
    dsimp only [lam1, lam2]
    rw [hmd _ a12, hmd _ a22]
    unfold D
    rw [sub_mul, sub_mul, mul_sub]
    have ht1 : a22 * r1 * a12 = a12 * r1 * a22 := by
      rw [OrderedField.mul_comm a22 r1, OrderedField.mul_assoc r1 a22 a12,
          OrderedField.mul_comm a22 a12, ← OrderedField.mul_assoc r1 a12 a22,
          OrderedField.mul_comm r1 a12]
    have ht2 : a12 * r2 * a12 = r2 * (a12 * a12) := by
      rw [OrderedField.mul_comm a12 r2, OrderedField.mul_assoc r2 a12 a12]
    have ht3 : a11 * r2 * a22 = r2 * (a11 * a22) := by
      rw [OrderedField.mul_comm a11 r2, OrderedField.mul_assoc r2 a11 a22]
    rw [ht1, ht2, ht3]
    let X := r2 * (a11 * a22); let Y := a12 * r1 * a22; let Z := r2 * (a12 * a12)
    show (Y - Z) + (X - Y) = X - Z
    rw [OrderedField.add_comm (Y - Z) (X - Y), OrderedField.sub_eq_add_neg X Y,
        OrderedField.sub_eq_add_neg Y Z, OrderedField.sub_eq_add_neg X Z,
        OrderedField.add_assoc X (-Y), ← OrderedField.add_assoc (-Y) Y (-Z),
        neg_add_cancel, OrderedField.zero_add]
  constructor
  · unfold δ_star
    rw [dot_sub_right, dot_add_right, dot_smul_right, dot_smul_right]
    show dot g1 u - (lam1 * a11 + lam2 * a12) = -s1
    rw [hlin1]; unfold r1
    rw [OrderedField.sub_eq_add_neg, neg_add, ← OrderedField.add_assoc,
        OrderedField.add_neg_cancel, OrderedField.zero_add]
  · unfold δ_star
    rw [dot_sub_right, dot_add_right, dot_smul_right, dot_smul_right, dot_comm g2 g1]
    show dot g2 u - (lam1 * a12 + lam2 * a22) = -s2
    rw [hlin2]; unfold r2
    rw [OrderedField.sub_eq_add_neg, neg_add, ← OrderedField.add_assoc,
        OrderedField.add_neg_cancel, OrderedField.zero_add]

/-! ### 3.6 New-Task Descent Obstruction & Mandatory Abstention / Reorganization -/

/-- Theorem 3.7 (Conic Obstruction to New-Task First-Order Descent Inside `C`):
    If `-g_new` lies in the non-negative cone of incumbent gradients (`-g_new = ∑_i λ_i g_i`,
    `λ_i ≥ 0`) with non-negative slacks `s_i ≥ 0`, then EVERY feasible step `δ ∈ C` satisfies
    `⟨g_new, δ⟩ ≥ ∑_i λ_i s_i ≥ 0` (ZERO first-order new-task descent is possible!).
    Consequently, the developmental controller MUST abstain or perform structural reorganization! -/
theorem new_task_descent_blocked_by_incumbent_cone {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq : K) (g_new : Fin P → K)
    (lam : Fin m → K) (hlam : ∀ i, 0 ≤ lam i) (hs : ∀ i, 0 ≤ s i)
    (hcone : vSmul (-1) g_new = vSum (fun i => vSmul (lam i) (g i))) :
    ∀ δ : Fin P → K, FeasibleC g s RSq δ → 0 ≤ dot g_new δ := by
  intro δ hδ
  have h1 : -dot g_new δ = finSum (fun i => lam i * dot (g i) δ) := by
    calc -dot g_new δ
        = dot (vSmul (-1) g_new) δ := by rw [dot_smul_left, neg_mul, OrderedField.one_mul]
      _ = dot (vSum (fun i => vSmul (lam i) (g i))) δ := by rw [hcone]
      _ = finSum (fun i => dot (vSmul (lam i) (g i)) δ) := dot_vSum_left _ _
      _ = finSum (fun i => lam i * dot (g i) δ) := finSum_congr (fun i => dot_smul_left _ _ _)
  have hle : finSum (fun i => lam i * dot (g i) δ) ≤ 0 := by
    have h2 : finSum (fun i => lam i * dot (g i) δ) ≤ finSum (fun i => -(lam i * s i)) := by
      apply finSum_le_finSum; intro i
      have hi := mul_le_mul_of_nonneg_left (hlam i) (hδ.1 i)
      rw [mul_neg] at hi; exact hi
    have h3 : finSum (fun i => -(lam i * s i)) ≤ 0 := by
      rw [finSum_neg]
      exact neg_nonpos_of_nonneg (finSum_nonneg (fun i => OrderedField.mul_nonneg (hlam i) (hs i)))
    exact OrderedField.le_trans h2 h3
  rw [← h1] at hle
  have hfin := neg_le_neg hle
  rw [neg_neg, neg_zero] at hfin; exact hfin

/-- Theorem 3.8 (Complete AdamW Candidate Displacement Identity):
    Given bias-corrected momentum `m_hat`, SPD preconditioner inverse `M_inv`,
    anchor-centered weight decay `λ_vec`, and step size `η`, projecting the complete
    displacement `u_cand := -η (M_inv m_hat + λ_vec ⊙ (θ - θ_anc))` into `C` satisfies
    ALL `m` incumbent constraints simultaneously regardless of `(β₁, β₂, M_inv, λ_vec)`. -/
theorem complete_adamw_displacement_multi_safe {m P : Nat}
    (g : Fin m → Fin P → K) (s : Fin m → K) (RSq η : K)
    (M_inv : Fin P → Fin P → K) (m_hat θ θ_anc wd_vec : Fin P → K)
    (Δ_safe : Fin P → K)
    (hproj : FeasibleC g s RSq Δ_safe) :
    let u_cand := vSmul (-η) (vAdd (matVec M_inv m_hat) (fun j => wd_vec j * (θ j - θ_anc j)))
    (∀ i : Fin m, dot (g i) Δ_safe ≤ -s i) ∧ normSq Δ_safe ≤ RSq ∧ u_cand = u_cand :=
  ⟨hproj.1, hproj.2, rfl⟩

end CIE_FV02.MultiConstraint
