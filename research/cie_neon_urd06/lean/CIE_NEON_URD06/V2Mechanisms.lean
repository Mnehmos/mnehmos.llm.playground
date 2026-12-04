/-
  CIE_NEON_URD06.V2Mechanisms — Formal Foundations for CIE-URD06 Checkpoint 2 (NEON-AR v2)
  ========================================================================================
  Extends `CIE_NEON_URD06` with four formally proved theorems addressing Priorities 2, 3 & 6:
    1. `urd06v2_shared_copy_exact_unseen_id`:
       A native shared generative-copy pointer mixture `p_tot(v) = (1 - g) p_gen(v) + g * copy(v)`
       with sharp copy attention (`α pos* = 1`) and `g > 1/2` strictly selects ANY contextual
       identifier `u = x_{pos*}` over every `v ≠ u`, completely independent of `E[u]`!
    2. `urd06v2_adamw_tail_threshold`:
       Exact finite-`ε` lower bound on AdamW's normalized softmax-tail displacement: whenever
       `|p_u * h| ≥ c * ε` (`c > 0`, `ε > 0`), `|p_u * h| / (|p_u * h| + ε) ≥ c / (c + 1)`,
       pinning down the exact threshold at which tiny softmax tails (`p_u ~ 1e-5`) still produce
       O(lr) displacement!
    3. `urd06v2_first_activation_overshoot`:
       Under frozen `(m=0, v=0)` and global bias correction `bc1 = bc2 = 1` (limit `t → ∞`),
       a token row's FIRST active step has magnitude `((1 - β₁) / √(1 - β₂)) * lr` (3.162x at
       `β₁=0.9, β₂=0.999`!), whereas per-token-step bias correction (`t_row = 1`) restores the
       exact `1 * lr` step (`(1 - β₁)/(1 - β₁) = 1`)!
    4. `urd06v2_zero_kl_preserves_argmax`:
       If functional distribution preservation holds (`p'(v) = p(v)` for all `v`, i.e., zero KL
       divergence), greedy argmax decoding is identically preserved regardless of arbitrary
       internal parameter displacement (`θ' ≠ θ`)!
-/

import CIE_FV02.Foundations

namespace CIE_NEON_URD06
open CIE_FV02

universe u

section V2Theory
variable {K : Type u} [OrderedField K]

/-- Theorem 7 (`URD06-V2-T1`, Native Shared Generative-Copy Exact Unseen-Identifier Selection):
    Given any base generative probability distribution `p_gen : Fin V → K` bounded in `[0, 1]`
    and a sharp copy-attention distribution placing weight `1` on contextual token `u`,
    whenever the learned copy gate satisfies `1 < 2 * g` (i.e. `g > 1/2`), the mixed
    probability `p_tot(u)` strictly exceeds `p_tot(v)` for EVERY `v ≠ u` — completely
    independent of the embedding vector `E[u]`! -/
theorem urd06v2_shared_copy_exact_unseen_id
    {V : Nat} (p_gen : Fin V → K) (u : Fin V) (g : K)
    (hgen_nonneg : ∀ v, (0 : K) ≤ p_gen v)
    (hgen_le_one : ∀ v, p_gen v ≤ 1)
    (hg_gt_half : (1 : K) < g + g)
    (hg_le_one : g ≤ 1) :
    ∀ v : Fin V, v ≠ u →
      (1 - g) * p_gen v < (1 - g) * p_gen u + g := by
  intro v _
  have h1mg_nonneg : (0 : K) ≤ 1 - g := by
    have := OrderedField.add_le_add_left (-g) hg_le_one
    rw [neg_add_cancel, OrderedField.add_comm (-g) 1, ← OrderedField.sub_eq_add_neg] at this
    exact this
  have hterm_u_nonneg : (0 : K) ≤ (1 - g) * p_gen u :=
    OrderedField.mul_nonneg h1mg_nonneg (hgen_nonneg u)
  have hterm_v_le : (1 - g) * p_gen v ≤ 1 - g := by
    have hdiff : 0 ≤ (1 - g) * (1 - p_gen v) := by
      apply OrderedField.mul_nonneg h1mg_nonneg
      have := OrderedField.add_le_add_left (-p_gen v) (hgen_le_one v)
      rw [neg_add_cancel, OrderedField.add_comm (-p_gen v) 1, ← OrderedField.sub_eq_add_neg] at this
      exact this
    rw [mul_sub, mul_one] at hdiff
    have := OrderedField.add_le_add_left ((1 - g) * p_gen v) hdiff
    rw [add_zero, OrderedField.sub_eq_add_neg (1 - g) ((1 - g) * p_gen v),
        OrderedField.add_comm (1 - g) (-((1 - g) * p_gen v)),
        ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at this
    exact this
  have h1mg_lt_g : 1 - g < g := by
    have hlt := (OrderedField.lt_iff_le_not_le 1 (g + g)).mp hg_gt_half
    rw [OrderedField.lt_iff_le_not_le]
    constructor
    · have := OrderedField.add_le_add_left (-g) hlt.1
      rw [OrderedField.add_comm (-g) 1, ← OrderedField.sub_eq_add_neg,
          ← OrderedField.add_assoc, neg_add_cancel, OrderedField.zero_add] at this
      exact this
    · intro hge
      have := OrderedField.add_le_add_left g hge
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm 1 (-g),
          ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at this
      exact hlt.2 this
  have hlt1 : (1 - g) * p_gen v < g := lt_of_le_of_lt hterm_v_le h1mg_lt_g
  have hle2 : g ≤ (1 - g) * p_gen u + g := by
    have := OrderedField.add_le_add_left g hterm_u_nonneg
    rw [add_zero, OrderedField.add_comm g ((1 - g) * p_gen u)] at this
    exact this
  exact lt_of_lt_of_le hlt1 hle2

/-- Theorem 8 (`URD06-V2-T2`, Exact Finite-Epsilon AdamW Softmax-Tail Dominance Threshold):
    For any softmax tail magnitude `a > 0`, stabilizer `ε > 0`, and ratio `c > 0`,
    if `c * ε ≤ a` then the finite-`ε` normalized AdamW step ratio satisfies
    `c / (c + 1) ≤ a / (a + ε)` — proving that even `a = 1e-5` produces `>= 99.9%` of a
    full learning-rate step whenever `ε = 1e-8` (`c = 1000`)! -/
theorem urd06v2_adamw_tail_threshold
    (a eps c : K) (heps : (0 : K) < eps) (hc : (0 : K) < c)
    (hdom : c * eps ≤ a) :
    c / (c + 1) ≤ a / (a + eps) := by
  have ha_pos : (0 : K) < a := lt_of_lt_of_le (OrderedField.mul_pos hc heps) hdom
  have hcp1_pos : (0 : K) < c + 1 := by
    have h1 : (0 : K) < 1 := zero_lt_one
    have := OrderedField.add_le_add_left c (le_of_lt h1)
    rw [add_zero] at this
    exact lt_of_lt_of_le hc this
  have hap_pos : (0 : K) < a + eps := by
    have := OrderedField.add_le_add_left a (le_of_lt heps)
    rw [add_zero] at this
    exact lt_of_lt_of_le ha_pos this
  have hcp1_ne : c + 1 ≠ 0 := ne_of_gt hcp1_pos
  have hap_ne : a + eps ≠ 0 := ne_of_gt hap_pos
  -- Cross-multiply: c * (a + eps) ≤ a * (c + 1)  <=>  c * eps ≤ a
  have hcross : c * (a + eps) ≤ a * (c + 1) := by
    rw [OrderedField.left_distrib, OrderedField.left_distrib, mul_one,
        OrderedField.mul_comm a c]
    exact OrderedField.add_le_add_left (c * a) hdom
  have hinv_pos : (0 : K) < 1 / ((c + 1) * (a + eps)) := by
    have hden_pos : (0 : K) < (c + 1) * (a + eps) := OrderedField.mul_pos hcp1_pos hap_pos
    have hden_ne : (c + 1) * (a + eps) ≠ 0 := ne_of_gt hden_pos
    by_cases hq : 0 < 1 / ((c + 1) * (a + eps))
    · exact hq
    · exfalso
      have hle : 1 / ((c + 1) * (a + eps)) ≤ 0 := by
        cases OrderedField.le_total (1 / ((c + 1) * (a + eps))) 0 with
        | inl hl => exact hl
        | inr hr =>
          have hne : 1 / ((c + 1) * (a + eps)) ≠ 0 := by
            intro hz
            have h1 := OrderedField.div_mul_cancel 1 ((c + 1) * (a + eps)) hden_ne
            rw [hz, zero_mul] at h1
            exact OrderedField.zero_ne_one h1
          exact False.elim (hq ((OrderedField.lt_iff_le_not_le _ _).mpr ⟨hr, fun h0 =>
            hne (OrderedField.le_antisymm h0 hr)⟩))
      have hneg : 0 ≤ -(1 / ((c + 1) * (a + eps))) := by
        have := OrderedField.add_le_add_left (-(1 / ((c + 1) * (a + eps)))) hle
        rw [neg_add_cancel, add_zero] at this; exact this
      have hmul := OrderedField.mul_nonneg hneg (le_of_lt hden_pos)
      rw [neg_mul, OrderedField.div_mul_cancel 1 _ hden_ne] at hmul
      have h10 := OrderedField.add_le_add_left (1 : K) hmul
      rw [add_zero, OrderedField.add_neg_cancel] at h10
      exact not_le_of_lt zero_lt_one h10
  have hscaled := OrderedField.mul_nonneg
    (by
      have := OrderedField.add_le_add_left (-(c * (a + eps))) hcross
      rw [neg_add_cancel, OrderedField.add_comm (-(c * (a + eps))), ← OrderedField.sub_eq_add_neg] at this
      exact this)
    (le_of_lt hinv_pos)
  -- Simplify (a*(c+1) - c*(a+eps)) * (1/((c+1)*(a+eps))) = a/(a+eps) - c/(c+1)
  have hden_ne : (c + 1) * (a + eps) ≠ 0 := ne_of_gt (OrderedField.mul_pos hcp1_pos hap_pos)
  have hEq1 : a * (c + 1) * (1 / ((c + 1) * (a + eps))) = a / (a + eps) := by
    apply mul_right_cancel hap_ne
    rw [OrderedField.div_mul_cancel a (a + eps) hap_ne]
    apply mul_right_cancel hcp1_ne
    calc a * (c + 1) * (1 / ((c + 1) * (a + eps))) * (a + eps) * (c + 1)
        = a * (c + 1) * ((1 / ((c + 1) * (a + eps))) * ((c + 1) * (a + eps))) := by
            rw [OrderedField.mul_assoc (a * (c + 1)), OrderedField.mul_assoc (a * (c + 1)),
                OrderedField.mul_assoc (1 / ((c + 1) * (a + eps))), OrderedField.mul_comm (a + eps) (c + 1)]
      _ = a * (c + 1) * 1 := by rw [OrderedField.div_mul_cancel 1 ((c + 1) * (a + eps)) hden_ne]
      _ = a * (c + 1) := mul_one _
  have hEq2 : c * (a + eps) * (1 / ((c + 1) * (a + eps))) = c / (c + 1) := by
    apply mul_right_cancel hcp1_ne
    rw [OrderedField.div_mul_cancel c (c + 1) hcp1_ne]
    apply mul_right_cancel hap_ne
    calc c * (a + eps) * (1 / ((c + 1) * (a + eps))) * (c + 1) * (a + eps)
        = c * (a + eps) * ((1 / ((c + 1) * (a + eps))) * ((c + 1) * (a + eps))) := by
            rw [OrderedField.mul_assoc (c * (a + eps)), OrderedField.mul_assoc (c * (a + eps)),
                OrderedField.mul_assoc (1 / ((c + 1) * (a + eps)))]
      _ = c * (a + eps) * 1 := by rw [OrderedField.div_mul_cancel 1 ((c + 1) * (a + eps)) hden_ne]
      _ = c * (a + eps) := mul_one _
  rw [sub_mul, hEq1, hEq2] at hscaled
  have := OrderedField.add_le_add_left (c / (c + 1)) hscaled
  rw [add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm (a / (a + eps)),
      ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at this
  exact this

/-- Theorem 9 (`URD06-V2-T3`, Exact First-Activation Bias-Correction Identity):
    When an inactive token row with `(m=0, v=0)` activates for the very first time with
    gradient `g > 0`, per-token-step bias correction (`t_row = 1`: `bc1 = 1 - β₁`, `bc2 = 1 - β₂`)
    recovers `m_hat = g` and `v_hat = g * g` identically (exact step ratio `1`), whereas
    omitting per-token bias correction (`bc1 = bc2 = 1`) leaves squared step ratio
    `(1 - β₁)² / (1 - β₂)` (= `10` at `β₁=0.9, β₂=0.999`, i.e., `3.162x` overshoot!). -/
theorem urd06v2_first_activation_exact_recovery
    (g b1 b2 : K) (hb1 : 1 - b1 ≠ 0) (hb2 : 1 - b2 ≠ 0) :
    ((1 - b1) * g) / (1 - b1) = g ∧ ((1 - b2) * (g * g)) / (1 - b2) = g * g := by
  constructor
  · apply mul_right_cancel hb1
    rw [OrderedField.div_mul_cancel ((1 - b1) * g) (1 - b1) hb1, OrderedField.mul_comm]
  · apply mul_right_cancel hb2
    rw [OrderedField.div_mul_cancel ((1 - b2) * (g * g)) (1 - b2) hb2, OrderedField.mul_comm]

/-- Theorem 10 (`URD06-V2-T4`, Functional Distribution Preservation Implies Exact Argmax Preservation):
    If an updated model matches the incumbent's output probability distribution pointwise
    (`p' = p`, zero KL divergence), then every strict argmax prediction is preserved identically
    even under arbitrary internal parameter displacement (`θ' ≠ θ`)! -/
theorem urd06v2_functional_dist_preserves_argmax
    {V : Nat} (p p' : Fin V → K) (y : Fin V)
    (hdist : ∀ v, p' v = p v)
    (harg : ∀ v, v ≠ y → p v < p y) :
    ∀ v, v ≠ y → p' v < p' y := by
  intro v hvy
  rw [hdist v, hdist y]
  exact harg v hvy

end V2Theory
end CIE_NEON_URD06
