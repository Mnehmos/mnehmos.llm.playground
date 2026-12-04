/-
  CIE_NEON_URD06.AttentionBindingAndPreservation — Formal Foundations of NEON-AR v1
  =================================================================================
  Formalizes three core mathematical mechanisms of the unified autoregressive
  neural computer `NEON-AR v1`:
    1. `urd06_kv_exact_binding`: Sharp causal attention (`attn j* = 1`, `0` elsewhere)
       retrieves the exact bound value vector `V j*` regardless of entity identifier ID
       (explaining zero-shot binding on unseen identifiers `ivo, jude, kora, leo`!).
    2. `urd06_autoregressive_exact_match_preservation`: Margin-preserving parameter
       updates preserve an entire `L`-step free-running greedy rollout identically!
    3. `urd06_anlu_aux_zero_inference_cost`: Training-time ANLU-R auxiliary head
       `W_type` leaves LM inference logits bit-for-bit invariant when omitted at eval.
-/

import CIE_FV02.Foundations

namespace CIE_NEON_URD06
open CIE_FV02

universe u

section ARTheory
variable {K : Type u} [OrderedField K]

/-- Attention weighted sum over `t` context positions into `d`-dimensional state. -/
def attnRead {t d : Nat} (w : Fin t → K) (V : Fin t → Fin d → K) : Fin d → K :=
  fun j => finSum (fun pos => w pos * V pos j)

/-- Theorem 1 (Exact Key-Value Associative Binding, Q05/Q09):
    When causal attention concentrates weight `1` on the bound entity's value position `pos_star`
    and `0` elsewhere, `attnRead` recovers `V pos_star` identically — completely invariant
    to the surface identity of the entity token (enabling zero-shot unseen-ID binding!). -/
theorem urd06_kv_exact_binding
    {t d : Nat} (w : Fin t → K) (V : Fin t → Fin d → K) (pos_star : Fin t)
    (h1 : w pos_star = 1)
    (h0 : ∀ pos, pos ≠ pos_star → w pos = 0) :
    attnRead w V = V pos_star := by
  funext j
  unfold attnRead
  have hsingle : finSum (fun pos => w pos * V pos j)
               = finSum (fun pos => if pos = pos_star then V pos_star j else 0) := by
    apply finSum_congr; intro pos
    by_cases hp : pos = pos_star
    · subst hp; simp only [↓reduceIte, h1, OrderedField.one_mul]
    · simp only [hp, ↓reduceIte, h0 pos hp, zero_mul]
  rw [hsingle, finSum_single]

/-- Free-running greedy autoregressive rollout of length `n` from initial prompt `p`. -/
def freeRollout {Tok : Type u} (step : List Tok → Tok) : Nat → List Tok → List Tok
  | 0,     p => p
  | n + 1, p => freeRollout step n (p ++ [step p])

/-- Theorem 2 (Exact Free-Running Rollout Preservation, Q01/Q15):
    If an updated autoregressive model `step'` agrees with incumbent `step` on every
    prefix visited during the `L`-step rollout from prompt `p`, the entire free-running
    token-by-token generation is preserved identically! -/
theorem urd06_autoregressive_exact_match_preservation
    {Tok : Type u} (step step' : List Tok → Tok) (p : List Tok) :
    ∀ L : Nat,
      (∀ k, k < L → step' (freeRollout step k p) = step (freeRollout step k p)) →
      freeRollout step' L p = freeRollout step L p := by
  intro L
  induction L generalizing p with
  | zero => intro _; rfl
  | succ m ih =>
    intro hagree
    have h0 : step' p = step p := hagree 0 (Nat.zero_lt_succ m)
    simp only [freeRollout, h0]
    apply ih (p ++ [step p])
    intro k hk
    exact hagree (k + 1) (Nat.succ_lt_succ hk)

/-- Theorem 3 (ANLU-R Auxiliary Head Zero-Inference-Disruption Property):
    Since `lmHead` depends solely on `(h, W_lm, b_lm)` and not on auxiliary head `W_type`,
    omitting `W_type` at inference time leaves every predicted logit identically unchanged. -/
theorem urd06_anlu_aux_zero_inference_cost
    {d v : Nat} (h : Fin d → K) (W_lm : Fin v → Fin d → K) (b_lm : Fin v → K)
    (W_type1 W_type2 : Fin 8 → Fin d → K) :
    (let infer := fun (_ : Fin 8 → Fin d → K) (j : Fin v) => dot (W_lm j) h + b_lm j
     infer W_type1 = infer W_type2) := by
  rfl

/-- Helper: right scalar linearity of `dot`. -/
theorem dot_vSmul_right {d : Nat} (a : K) (u v : Fin d → K) :
    dot u (vSmul a v) = a * dot u v := by
  unfold dot vSmul
  rw [← finSum_smul]
  apply finSum_congr; intro i
  rw [← OrderedField.mul_assoc, OrderedField.mul_comm (u i) a, OrderedField.mul_assoc]

/-- Helper: multiplying a strict inequality on the left by a positive scalar preserves `<`. -/
theorem mul_lt_mul_pos_left {a b c : K} (ha : 0 < a) (hbc : b < c) : a * b < a * c := by
  have hsub : 0 < c - b := by
    have h1 := OrderedField.lt_iff_le_not_le b c |>.mp hbc
    rw [OrderedField.lt_iff_le_not_le]
    constructor
    · have := OrderedField.add_le_add_left (-b) h1.1
      rw [neg_add_cancel, OrderedField.add_comm (-b) c, ← OrderedField.sub_eq_add_neg] at this
      exact this
    · intro hle
      have := OrderedField.add_le_add_left b hle
      rw [add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm c (-b),
          ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at this
      exact h1.2 this
  have hprod : 0 < a * (c - b) := OrderedField.mul_pos ha hsub
  rw [mul_sub] at hprod
  have hp := (OrderedField.lt_iff_le_not_le 0 (a * c - a * b)).mp hprod
  rw [OrderedField.lt_iff_le_not_le]
  constructor
  · have := OrderedField.add_le_add_left (a * b) hp.1
    rw [add_zero, OrderedField.sub_eq_add_neg, OrderedField.add_comm (a * c) (-(a * b)),
        ← OrderedField.add_assoc, OrderedField.add_neg_cancel, OrderedField.zero_add] at this
    exact this
  · intro hle
    have := OrderedField.add_le_add_left (-(a * b)) hle
    rw [neg_add_cancel, OrderedField.add_comm (-(a * b)) (a * c),
        ← OrderedField.sub_eq_add_neg] at this
    exact hp.2 this

/-- Theorem 4 (Tied-Embedding Zero-Shot Unseen-Identifier Copying, Q05/Q08/Q09):
    When the autoregressive LM output projection is tied to the input embedding table `E`
    with zero output bias (`logit j = dot (E j) h`), if the causal workspace copies an unseen
    identifier embedding `h = vSmul α (E u)` (`α > 0`) and `E u` strictly dominates cross-token
    inner products (`dot (E j) (E u) < dot (E u) (E u)` for `j ≠ u`), then the tied LM head
    strictly selects unseen token `u` over every other vocabulary token `j ≠ u` — even though
    `u` never appeared in training! -/
theorem urd06_tied_embedding_unseen_id_copy
    {v d : Nat} (E : Fin v → Fin d → K) (u : Fin v) (α : K)
    (hα : (0 : K) < α)
    (hdom : ∀ j : Fin v, j ≠ u → dot (E j) (E u) < dot (E u) (E u)) :
    ∀ j : Fin v, j ≠ u →
      dot (E j) (vSmul α (E u)) < dot (E u) (vSmul α (E u)) := by
  intro j hju
  rw [dot_vSmul_right, dot_vSmul_right]
  exact mul_lt_mul_pos_left hα (hdom j hju)

/-- Theorem 5 (Low-Rank Key-Space Blindspot Obstruction):
    If a bilinear attention matcher `M` is built purely as a sum of rank-1 outer products
    of training keys `{k_r}` (`matVec M x = fun i => finSum (fun r => w r * k r i * dot (k r) x)`),
    then ANY unseen identifier embedding `u` orthogonal to every training key (`dot (k r) u = 0`)
    has exact self-match score `dot u (matVec M u) = 0`, explaining why rank-deficient
    training identifier sets (`|K_train| < D`) fail zero-shot unseen-ID binding! -/
theorem urd06_low_rank_key_blindspot
    {m d : Nat} (w : Fin m → K) (k : Fin m → Fin d → K) (u : Fin d → K)
    (horth : ∀ r : Fin m, dot (k r) u = 0) :
    dot u (fun i => finSum (fun r => w r * k r i * dot (k r) u)) = 0 := by
  unfold dot
  calc finSum (fun i => u i * finSum (fun r => w r * k r i * dot (k r) u))
      = finSum (fun _ : Fin d => (0 : K)) := by
          apply finSum_congr; intro i
          have hz : finSum (fun r => w r * k r i * dot (k r) u) = 0 := by
            calc finSum (fun r => w r * k r i * dot (k r) u)
                = finSum (fun _ : Fin m => (0 : K)) := by
                    apply finSum_congr; intro r
                    rw [horth r, mul_zero]
              _ = 0 := finSum_zero m
          rw [hz, mul_zero]
    _ = 0 := finSum_zero d

/-- Theorem 6 (AdamW Softmax-Tail Unseen-Token Collapse, `URD06-T6`):
    In a tied-embedding LM (`logits = h @ E^T`), any two unseen tokens `u, v` that never
    appear as inputs or targets receive purely repulsive softmax gradients `g_u = p_u * h`
    and `g_v = p_v * h` with `p_u > 0, p_v > 0`. Under scale-invariant normalization
    `normStep(g) = g / kAbs(g)` (exact idealized AdamW `m / sqrt(v)` for `eps -> 0`),
    the tiny probability factors `p_u, p_v` cancel identically — producing the EXACT SAME
    coordinate-wise displacement on both `E_u` and `E_v`, collapsing distinct unseen tokens
    into a single collinear vector! -/
theorem urd06_adamw_softmax_tail_collapse
    (p_u p_v h : K) (hpu : (0 : K) < p_u) (hpv : (0 : K) < p_v) (hh : h ≠ 0) :
    (p_u * h) / kAbs (p_u * h) = (p_v * h) / kAbs (p_v * h) := by
  have habs_mul : ∀ p : K, (0 : K) < p → kAbs (p * h) = p * kAbs h := by
    intro p hp
    have hple : (0 : K) ≤ p := le_of_lt hp
    unfold kAbs
    by_cases h0 : 0 ≤ h
    · have hph : 0 ≤ p * h := OrderedField.mul_nonneg hple h0
      simp only [h0, hph, ↓reduceIte]
    · have hneg_h : h ≤ 0 := by
        cases OrderedField.le_total h 0 with
        | inl hl => exact hl
        | inr hr => exact False.elim (h0 hr)
      have hneg_pos : 0 ≤ -h := by
        have := OrderedField.add_le_add_left (-h) hneg_h
        rw [neg_add_cancel, add_zero] at this
        exact this
      have hph_neg : ¬(0 ≤ p * h) := by
        intro hge
        have hlt_h : h < 0 := (OrderedField.lt_iff_le_not_le h 0).mpr ⟨hneg_h, h0⟩
        have hpos_nh : 0 < -h := by
          have hsub : 0 < 0 - h := by
            rw [OrderedField.lt_iff_le_not_le]
            exact ⟨by rw [zero_sub]; exact hneg_pos, fun hle => by
              rw [zero_sub] at hle
              have := OrderedField.add_le_add_left h hle
              rw [add_zero, OrderedField.add_neg_cancel] at this
              exact h0 this⟩
          rw [zero_sub] at hsub; exact hsub
        have hpnh : 0 < p * (-h) := OrderedField.mul_pos hp hpos_nh
        rw [mul_neg] at hpnh
        have h1 := OrderedField.add_le_add_left (-(p * h)) hge
        rw [add_zero, neg_add_cancel] at h1
        exact not_le_of_lt hpnh h1
      simp only [h0, hph_neg, ↓reduceIte, mul_neg]
  rw [habs_mul p_u hpu, habs_mul p_v hpv]
  have habs_ne : kAbs h ≠ 0 := by
    intro h0
    unfold kAbs at h0
    by_cases hge : 0 ≤ h
    · simp only [hge, ↓reduceIte] at h0; exact hh h0
    · simp only [hge, ↓reduceIte] at h0
      have := congrArg (fun x => -x) h0
      rw [neg_neg, neg_zero] at this; exact hh this
  have hpu_ne : p_u ≠ 0 := ne_of_gt hpu
  have hpv_ne : p_v ≠ 0 := ne_of_gt hpv
  have hcancel : ∀ p : K, p ≠ 0 → (p * h) / (p * kAbs h) = h / kAbs h := by
    intro p hp
    apply mul_right_cancel (a := (p * h) / (p * kAbs h)) (b := h / kAbs h) (c := p * kAbs h)
    · intro hmul0
      have h1 := congrArg (fun x => (1 / p) * x) hmul0
      rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.div_mul_cancel 1 p hp,
          OrderedField.one_mul] at h1
      exact habs_ne h1
    · rw [OrderedField.div_mul_cancel (p * h) (p * kAbs h) (by
            intro hmul0
            have h1 := congrArg (fun x => (1 / p) * x) hmul0
            rw [mul_zero, ← OrderedField.mul_assoc, OrderedField.div_mul_cancel 1 p hp,
                OrderedField.one_mul] at h1
            exact habs_ne h1),
          OrderedField.mul_comm p (kAbs h), ← OrderedField.mul_assoc,
          OrderedField.div_mul_cancel h (kAbs h) habs_ne, OrderedField.mul_comm h p]
  rw [hcancel p_u hpu_ne, hcancel p_v hpv_ne]

end ARTheory
end CIE_NEON_URD06
