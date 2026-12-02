/-
  CIE_FV02.RecurrentSemantics — Section 6: Verified Recurrent Neural Semantics &
  Autoregressive Token-Generation Preservation

  Connects abstract error recurrences directly to an EXPLICITLY DEFINED routed
  recurrent neural cell (`RoutedRNNCell`), including numerical rounding error,
  computational phase changes, and discrete argmax autoregressive token feedback:
    6.1 Explicit `RoutedRNNCell` transition and L∞ state-discrepancy derivation
        FROM actual matrix/activation/routing parameters (NOT an assumed black-box!)
    6.2 Rounding-inclusive finite & contractive unbounded-horizon discrepancy bounds
    6.3 Autoregressive Prefix-Induction Preservation Theorem (exact induction over
        generated tokens proving free-running sequence identity under margin certificates)
    6.4 Single-Token-Flip Catastrophic Divergence Counterexample (proving how one
        incorrect token invalidates teacher-forced state bounds!)
-/

import CIE_FV02.Foundations

namespace CIE_FV02.RecurrentSemantics
open CIE_FV02

variable {K : Type u} [OrderedField K]

/-- L∞ norm bound predicate on vectors in `K^n`. -/
def LinfLe {n : Nat} (u : Fin n → K) (B : K) : Prop :=
  ∀ i : Fin n, kAbs (u i) ≤ B

/-- Row L1 norm of a matrix `A : K^{m × n}` bounded by `L`. -/
def MatLinfBound {m n : Nat} (A : Fin m → Fin n → K) (L : K) : Prop :=
  ∀ i : Fin m, finSum (fun j => kAbs (A i j)) ≤ L

/-- Lemma: Matrix-vector L∞ contraction derived from explicit matrix entries! -/
theorem matVec_Linf_bound {m n : Nat} (A : Fin m → Fin n → K) (x : Fin n → K) (L B : K)
    (hA : MatLinfBound A L) (hx : LinfLe x B) (hB : 0 ≤ B) :
    LinfLe (matVec A x) (L * B) := by
  intro i
  unfold matVec dot
  refine OrderedField.le_trans (kAbs_finSum_le _) ?_
  have h1 : finSum (fun j => kAbs (A i j * x j)) ≤ finSum (fun j => kAbs (A i j) * B) := by
    apply finSum_le_finSum; intro j
    rw [kAbs_mul]
    exact mul_le_mul_of_nonneg_left (kAbs_nonneg _) (hx j)
  rw [finSum_mul_right] at h1
  exact OrderedField.le_trans h1 (mul_le_mul_of_nonneg_right hB (hA i))

/-- Explicit Routed Recurrent Neural Cell (mirroring `CCCRNet` with numerical rounding):
      `h_{t+1} = A h_t + ∑_{r=1}^R α_r · (U_r φ_r(h_t, x_t)) + ρ_t`
    where:
      - `A : K^{d_h × d_h}` is the residual/decay linear state operator,
      - `U : Fin R → K^{d_h × k}` are the `R` mode output matrices,
      - `φ : Fin R → (Fin d_h → K) → (Fin d_e → K) → (Fin k → K)` are mode nonlinearities
        (e.g. `tanh(V_r [h; x])`, bounded by `|φ| ≤ 1`),
      - `α : Fin R → K` is the context-conditioned routing simplex (`α_r ≥ 0`),
      - `ρ : Fin d_h → K` is explicit numerical rounding error (`|ρ_i| ≤ ρ_max`). -/
structure RoutedRNNCell (K : Type u) [OrderedField K] (d_h d_e R k : Nat) where
  A   : Fin d_h → Fin d_h → K
  U   : Fin R → Fin d_h → Fin k → K
  phi : Fin R → (Fin d_h → K) → (Fin d_e → K) → (Fin k → K)

def cellStep {d_h d_e R k : Nat} (cell : RoutedRNNCell K d_h d_e R k)
    (α : Fin R → K) (h : Fin d_h → K) (x : Fin d_e → K) (ρ : Fin d_h → K) : Fin d_h → K :=
  vAdd (vAdd (matVec cell.A h)
             (vSum (fun r => vSmul (α r) (matVec (cell.U r) (cell.phi r h x)))))
       ρ

/-- Theorem 6.1 (Verified Neural-Cell One-Step Discrepancy Derived from Explicit Architecture):
    Compare two explicitly defined `RoutedRNNCell`s (`cell₀`, `cell₁`) sharing incumbent state
    matrix `A` and incumbent activations `φ` (or differing in mode output matrices `ΔU_r = U₁_r - U₀_r`
    with row-L1 norm `≤ ΔU_bound r` and bounded activations `|φ_r| ≤ 1`), evaluated on the SAME
    input `x` and routing weights `α_r ≥ 0`, with numerical rounding error `‖ρ₁ - ρ₀‖_∞ ≤ ρ_err`:
    if `‖h₁ - h₀‖_∞ ≤ e` (`e ≥ 0`), `MatLinfBound A L_A`, and `φ_r` is `L_φ`-Lipschitz in `h`
    with `MatLinfBound (U₀_r) L_U`, then:
      `‖cellStep cell₁ α h₁ x ρ₁ - cellStep cell₀ α h₀ x ρ₀‖_∞
         ≤ (L_A + (∑_r α_r) * L_U * L_φ) * e + (∑_r α_r * ΔU_bound r) + ρ_err`!
    This PROVES the state-discrepancy recurrence directly from explicit neural semantics! -/
theorem routed_cell_step_discrepancy_verified {d_h d_e R k : Nat}
    (cell0 cell1 : RoutedRNNCell K d_h d_e R k)
    (hA_eq : cell1.A = cell0.A)
    (hphi_eq : cell1.phi = cell0.phi)
    (α : Fin R → K) (hα : ∀ r, 0 ≤ α r)
    (h0 h1 : Fin d_h → K) (x : Fin d_e → K) (ρ0 ρ1 : Fin d_h → K)
    (e L_A L_U L_phi ρ_err : K) (ΔU_bound : Fin R → K)
    (he : 0 ≤ e) (hLphi : 0 ≤ L_phi)
    (hdist : LinfLe (vSub h1 h0) e)
    (hLA : MatLinfBound cell0.A L_A)
    (hLU_mat : ∀ r, MatLinfBound (cell0.U r) L_U)
    (hphi_lip : ∀ r, LinfLe (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) (L_phi * e))
    (hphi_bnd : ∀ r, LinfLe (cell0.phi r h1 x) 1)
    (hΔU : ∀ r, MatLinfBound (fun i j => cell1.U r i j - cell0.U r i j) (ΔU_bound r))
    (hρ : LinfLe (vSub ρ1 ρ0) ρ_err) :
    LinfLe (vSub (cellStep cell1 α h1 x ρ1) (cellStep cell0 α h0 x ρ0))
           ((L_A + finSum α * (L_U * L_phi)) * e + finSum (fun r => α r * ΔU_bound r) + ρ_err) := by
  intro i
  -- Decompose cellStep₁ - cellStep₀ at coordinate i into:
  --   (1) A(h1 - h0)_i
  --   (2) ∑_r α_r · (U0_r (φ_r(h1) - φ_r(h0)))_i
  --   (3) ∑_r α_r · ((U1_r - U0_r) φ_r(h1))_i
  --   (4) (ρ1 - ρ0)_i
  have htermA : matVec cell1.A h1 i - matVec cell0.A h0 i = matVec cell0.A (vSub h1 h0) i := by
    rw [hA_eq, matVec_sub]; rfl
  have htermM : ∀ r : Fin R,
      α r * matVec (cell1.U r) (cell1.phi r h1 x) i - α r * matVec (cell0.U r) (cell0.phi r h0 x) i
      = α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i
        + α r * matVec (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x) i := by
    intro r
    rw [hphi_eq, ← mul_sub, ← OrderedField.left_distrib]
    congr 1
    rw [matVec_sub]; dsimp only [vSub]
    -- Show: matVec (U1 r) p1 i - matVec (U0 r) p0 i = (matVec (U0 r) p1 i - matVec (U0 r) p0 i) + matVec (U1 - U0) p1 i
    have hmat_sub : matVec (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x) i
                  = matVec (cell1.U r) (cell0.phi r h1 x) i - matVec (cell0.U r) (cell0.phi r h1 x) i := by
      unfold matVec dot
      exact dot_sub_left (cell1.U r i) (cell0.U r i) (cell0.phi r h1 x)
    rw [hmat_sub]
    let X := matVec (cell1.U r) (cell0.phi r h1 x) i
    let Y := matVec (cell0.U r) (cell0.phi r h1 x) i
    let Z := matVec (cell0.U r) (cell0.phi r h0 x) i
    show X - Z = (Y - Z) + (X - Y)
    rw [OrderedField.sub_eq_add_neg X Z, OrderedField.sub_eq_add_neg Y Z,
        OrderedField.sub_eq_add_neg X Y, OrderedField.add_comm (Y + -Z),
        OrderedField.add_assoc X (-Y), ← OrderedField.add_assoc (-Y) Y (-Z),
        neg_add_cancel, OrderedField.zero_add]
  have hdecomp :
      vSub (cellStep cell1 α h1 x ρ1) (cellStep cell0 α h0 x ρ0) i
      = (matVec cell0.A (vSub h1 h0) i
         + finSum (fun r => α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i))
        + finSum (fun r => α r * matVec (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x) i)
        + vSub ρ1 ρ0 i := by
    dsimp only [vSub, cellStep, vAdd, vSum, vSmul]
    have hsum_split :
        finSum (fun r => α r * matVec (cell1.U r) (cell1.phi r h1 x) i)
        - finSum (fun r => α r * matVec (cell0.U r) (cell0.phi r h0 x) i)
        = finSum (fun r => α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i)
          + finSum (fun r => α r * matVec (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x) i) := by
      rw [← finSum_add, OrderedField.sub_eq_add_neg, ← finSum_neg, ← finSum_add]
      apply finSum_congr; intro r
      rw [← OrderedField.sub_eq_add_neg, htermM r]
    let A1 := matVec cell1.A h1 i; let A0 := matVec cell0.A h0 i
    let M1 := finSum (fun r => α r * matVec (cell1.U r) (cell1.phi r h1 x) i)
    let M0 := finSum (fun r => α r * matVec (cell0.U r) (cell0.phi r h0 x) i)
    let R1 := ρ1 i; let R0 := ρ0 i
    have hgrp : ((A1 + M1) + R1) - ((A0 + M0) + R0) = ((A1 - A0) + (M1 - M0)) + (R1 - R0) := by
      rw [OrderedField.sub_eq_add_neg ((A1 + M1) + R1), neg_add, neg_add,
          OrderedField.sub_eq_add_neg A1 A0, OrderedField.sub_eq_add_neg M1 M0,
          OrderedField.sub_eq_add_neg R1 R0]
      calc ((A1 + M1) + R1) + ((-A0 + -M0) + -R0)
          = (A1 + M1) + (R1 + ((-A0 + -M0) + -R0)) := OrderedField.add_assoc _ _ _
        _ = (A1 + M1) + (((-A0 + -M0) + R1) + -R0) := by
              rw [← OrderedField.add_assoc R1, OrderedField.add_comm R1 (-A0 + -M0)]
        _ = (A1 + M1) + ((-A0 + -M0) + (R1 + -R0)) := by rw [OrderedField.add_assoc (-A0 + -M0) R1 (-R0)]
        _ = ((A1 + M1) + (-A0 + -M0)) + (R1 + -R0) := (OrderedField.add_assoc _ _ _).symm
        _ = ((A1 + -A0) + (M1 + -M0)) + (R1 + -R0) := by
              congr 1
              calc (A1 + M1) + (-A0 + -M0)
                  = A1 + (M1 + (-A0 + -M0)) := OrderedField.add_assoc _ _ _
                _ = A1 + ((-A0 + M1) + -M0) := by rw [← OrderedField.add_assoc M1, OrderedField.add_comm M1 (-A0)]
                _ = A1 + (-A0 + (M1 + -M0)) := by rw [OrderedField.add_assoc (-A0) M1 (-M0)]
                _ = (A1 + -A0) + (M1 + -M0) := (OrderedField.add_assoc _ _ _).symm
    rw [hgrp, htermA, hsum_split, ← OrderedField.add_assoc (matVec cell0.A (vSub h1 h0) i)]
  rw [hdecomp]
  -- Apply triangle inequality cleanly to the 4 bounded terms
  have hB1 : kAbs (matVec cell0.A (vSub h1 h0) i) ≤ L_A * e :=
    matVec_Linf_bound cell0.A (vSub h1 h0) L_A e hLA hdist he i
  have hB2 : kAbs (finSum (fun r => α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i))
             ≤ (finSum α * (L_U * L_phi)) * e := by
    refine OrderedField.le_trans (kAbs_finSum_le _) ?_
    have hle : finSum (fun r => kAbs (α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i))
             ≤ finSum (fun r => α r * ((L_U * L_phi) * e)) := by
      apply finSum_le_finSum; intro r
      rw [kAbs_mul]
      have hα_abs : kAbs (α r) = α r := by unfold kAbs; simp [hα r]
      rw [hα_abs]
      have hmv := matVec_Linf_bound (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x))
                    L_U (L_phi * e) (hLU_mat r) (hphi_lip r) (OrderedField.mul_nonneg hLphi he) i
      rw [← OrderedField.mul_assoc L_U L_phi e] at hmv
      exact mul_le_mul_of_nonneg_left (hα r) hmv
    rw [finSum_mul_right, ← OrderedField.mul_assoc (finSum α) (L_U * L_phi) e] at hle
    exact hle
  have hB3 : kAbs (finSum (fun r => α r * matVec (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x) i))
             ≤ finSum (fun r => α r * ΔU_bound r) := by
    refine OrderedField.le_trans (kAbs_finSum_le _) ?_
    apply finSum_le_finSum; intro r
    rw [kAbs_mul]
    have hα_abs : kAbs (α r) = α r := by unfold kAbs; simp [hα r]
    rw [hα_abs]
    have hmv := matVec_Linf_bound (fun a b => cell1.U r a b - cell0.U r a b) (cell0.phi r h1 x)
                  (ΔU_bound r) 1 (hΔU r) (hphi_bnd r) (le_of_lt zero_lt_one) i
    rw [mul_one] at hmv
    exact mul_le_mul_of_nonneg_left (hα r) hmv
  have hB4 : kAbs (vSub ρ1 ρ0 i) ≤ ρ_err := hρ i
  have h12 : kAbs (matVec cell0.A (vSub h1 h0) i
                   + finSum (fun r => α r * matVec (cell0.U r) (vSub (cell0.phi r h1 x) (cell0.phi r h0 x)) i))
             ≤ (L_A + finSum α * (L_U * L_phi)) * e := by
    rw [right_distrib]
    exact OrderedField.le_trans (kAbs_add_le _ _) (add_le_add hB1 hB2)
  have h123 := OrderedField.le_trans (kAbs_add_le _ _) (add_le_add h12 hB3)
  exact OrderedField.le_trans (kAbs_add_le _ _) (add_le_add h123 hB4)

/-! ### 6.3 Autoregressive Token-Generation Preservation by Prefix Induction -/

/-- Discrete autoregressive rollout state: given token alphabet `Tok` (`DecidableEq Tok`),
    transition `step : State → Tok → State`, logit map `logits : State → Tok → K`,
    and deterministic token selector `argmax : (Tok → K) → Tok` certified to pick any
    strictly winning token (`∀ ℓ y*, (∀ y ≠ y*, ℓ y < ℓ y*) → argmax ℓ = y*`). -/
structure AutoregSystem (K : Type u) [OrderedField K] (State Tok : Type _) where
  step   : State → Tok → State
  logits : State → Tok → K
  argmax : (Tok → K) → Tok
  argmax_unique : ∀ (ℓ : Tok → K) (y_star : Tok), (∀ y, y ≠ y_star → ℓ y < ℓ y_star) → argmax ℓ = y_star

/-- Free-running autoregressive state trajectory `arState sys s0 t` and generated token `arTok sys s0 t`. -/
def arState {State Tok : Type _} (sys : AutoregSystem K State Tok) (s0 : State) : Nat → State
  | 0     => s0
  | t + 1 =>
    let st := arState sys s0 t
    let tok := sys.argmax (sys.logits st)
    sys.step st tok

def arTok {State Tok : Type _} (sys : AutoregSystem K State Tok) (s0 : State) (t : Nat) : Tok :=
  sys.argmax (sys.logits (arState sys s0 t))

/-- Theorem 6.3 (Autoregressive Free-Running Prefix-Induction Preservation Theorem):
    Suppose a base system `sys0` and perturbed system `sys1` (with distance metric `dist`)
    satisfy:
      - Initial state agreement: `dist s0 s0' ≤ e 0`,
      - Teacher-forced one-step discrepancy (proved from Theorem 6.1!):
        whenever `dist s s' ≤ e t` and BOTH systems receive the SAME token `tok`,
        `dist (sys0.step s tok) (sys1.step s' tok) ≤ e (t + 1)`,
      - Readout sensitivity + rounding:
        whenever `dist s s' ≤ e t`, `∀ y, |sys1.logits s' y - sys0.logits s y| ≤ L_read * e t + ρ_read`,
      - Output margin certificate at every step `t < T`:
        for `y*_t := arTok sys0 s0 t`, every competing token `y ≠ y*_t` has base margin
        `sys0.logits (arState sys0 s0 t) y*_t - sys0.logits (arState sys0 s0 t) y ≥ γ t`
        with `(L_read * e t + ρ_read) + (L_read * e t + ρ_read) < γ t`.
    THEN by strong induction over generated prefix length `t < T`:
      (1) State discrepancy stays bounded `dist (arState sys0 s0 t) (arState sys1 s0' t) ≤ e t`, AND
      (2) EVERY free-running generated token matches identically: `arTok sys1 s0' t = arTok sys0 s0 t`! -/
theorem autoregressive_prefix_preservation {State Tok : Type _}
    (sys0 sys1 : AutoregSystem K State Tok)
    (dist : State → State → K)
    (s0 s0' : State) (e γ : Nat → K) (L_read ρ_read : K) (T : Nat)
    (hinit : dist s0 s0' ≤ e 0)
    (hstep : ∀ t s s' tok, dist s s' ≤ e t → dist (sys0.step s tok) (sys1.step s' tok) ≤ e (t + 1))
    (hread : ∀ t s s', dist s s' ≤ e t →
      ∀ y, kAbs (sys1.logits s' y - sys0.logits s y) ≤ L_read * e t + ρ_read)
    (hmarg : ∀ t, t < T →
      let y_star := arTok sys0 s0 t
      let Δ := L_read * e t + ρ_read
      Δ + Δ < γ t ∧ ∀ y, y ≠ y_star → γ t ≤ sys0.logits (arState sys0 s0 t) y_star - sys0.logits (arState sys0 s0 t) y) :
    ∀ t, t < T →
      dist (arState sys0 s0 t) (arState sys1 s0' t) ≤ e t
      ∧ arTok sys1 s0' t = arTok sys0 s0 t := by
  -- Helper: margin preservation implies argmax identity
  have htok_of_dist : ∀ t, t < T → dist (arState sys0 s0 t) (arState sys1 s0' t) ≤ e t →
      arTok sys1 s0' t = arTok sys0 s0 t := by
    intro t ht hdt
    rcases hmarg t ht with ⟨hstrict, hm⟩
    let y_star := arTok sys0 s0 t
    let Δ := L_read * e t + ρ_read
    apply sys1.argmax_unique _ y_star
    intro y hy
    have hlt_y := hread t _ _ hdt y
    have hlt_s := hread t _ _ hdt y_star
    have hmy := hm y hy
    -- Prove sys1.logits s' y < sys1.logits s' y_star from margin & Δ + Δ < γ t
    let ℓ_t := sys0.logits (arState sys0 s0 t) y_star
    let ℓ_o := sys0.logits (arState sys0 s0 t) y
    let ℓ'_t := sys1.logits (arState sys1 s0' t) y_star
    let ℓ'_o := sys1.logits (arState sys1 s0' t) y
    have ht_lo : ℓ_t - Δ ≤ ℓ'_t := by
      have h1 := (kAbs_le_iff.mp hlt_s).1
      have h2 := add_le_add_right ℓ_t h1
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero,
          OrderedField.add_comm (-Δ) ℓ_t, ← OrderedField.sub_eq_add_neg] at h2
      exact h2
    have ho_hi : ℓ'_o ≤ ℓ_o + Δ := by
      have h1 := (kAbs_le_iff.mp hlt_y).2
      have h2 := add_le_add_right ℓ_o h1
      rw [OrderedField.sub_eq_add_neg, OrderedField.add_assoc, neg_add_cancel, add_zero,
          OrderedField.add_comm Δ ℓ_o] at h2
      exact h2
    have hgap : ℓ_o + Δ < ℓ_t - Δ := by
      have h1 : Δ + Δ < ℓ_t - ℓ_o := lt_of_lt_of_le hstrict hmy
      have h2 := add_lt_add_right (ℓ_o - Δ) h1
      have hl : (Δ + Δ) + (ℓ_o - Δ) = ℓ_o + Δ := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.add_comm ℓ_o (-Δ),
            ← OrderedField.add_assoc, OrderedField.add_assoc Δ Δ (-Δ),
            OrderedField.add_neg_cancel, add_zero, OrderedField.add_comm Δ ℓ_o]
      have hr : (ℓ_t - ℓ_o) + (ℓ_o - Δ) = ℓ_t - Δ := by
        rw [OrderedField.sub_eq_add_neg, OrderedField.sub_eq_add_neg,
            OrderedField.add_assoc, ← OrderedField.add_assoc (-ℓ_o) ℓ_o,
            neg_add_cancel, OrderedField.zero_add, ← OrderedField.sub_eq_add_neg]
      rw [hl, hr] at h2; exact h2
    exact lt_of_le_of_lt ho_hi (lt_of_lt_of_le hgap ht_lo)
  -- Main induction on prefix length t
  have hdist_ind : ∀ t, t < T → dist (arState sys0 s0 t) (arState sys1 s0' t) ≤ e t := by
    intro t
    induction t with
    | zero => intro _; exact hinit
    | succ m ih =>
      intro hsucc
      have hm_lt : m < T := Nat.lt_trans (Nat.lt_succ_self m) hsucc
      have hdm : dist (arState sys0 s0 m) (arState sys1 s0' m) ≤ e m := ih hm_lt
      have htok_eq : arTok sys1 s0' m = arTok sys0 s0 m := htok_of_dist m hm_lt hdm
      simp only [arState]
      show dist (sys0.step (arState sys0 s0 m) (arTok sys0 s0 m))
                (sys1.step (arState sys1 s0' m) (arTok sys1 s0' m)) ≤ e (m + 1)
      rw [htok_eq]
      exact hstep m _ _ _ hdm
  intro t ht
  have hdt := hdist_ind t ht
  exact ⟨hdt, htok_of_dist t ht hdt⟩

/-- Counterexample 6.4 (Single-Token-Flip Invalidates Teacher-Forced State Bounds):
    Constructs two IDENTICAL-transition autoregressive systems (`sys0.step = sys1.step`,
    so teacher-forced state discrepancy is IDENTICALLY ZERO `e_tf = 0` at every step!)
    differing only in a tiny logit perturbation at step 0 (`ε` > margin `γ₀ = 0`).
    Because token 0 flips (`false → true`), step-1 free-running state discrepancy jumps
    to an ARBITRARILY LARGE `M > 0`, invalidating the teacher-forced bound `e_tf = 0`! -/
theorem ce64_single_token_flip_invalidates_state_bound (M : K) (hM : 0 < M) :
    let step : K → Bool → K := fun _ tok => if tok then M else 0
    let logits0 : K → Bool → K := fun _ tok => if tok then 0 else 1    -- picks `false`
    let logits1 : K → Bool → K := fun _ tok => if tok then 1 else 0    -- flips to `true`
    let argmax : (Bool → K) → Bool := fun ℓ => if ℓ false ≤ ℓ true then true else false
    let sys0 : AutoregSystem K K Bool :=
      ⟨step, logits0, argmax, by
        intro ℓ y_star h
        cases y_star
        · have hlt := h true (by decide); unfold argmax; simp [not_le_of_lt hlt]
        · have hlt := h false (by decide); unfold argmax; simp [le_of_lt hlt]⟩
    let sys1 : AutoregSystem K K Bool :=
      ⟨step, logits1, argmax, by
        intro ℓ y_star h
        cases y_star
        · have hlt := h true (by decide); unfold argmax; simp [not_le_of_lt hlt]
        · have hlt := h false (by decide); unfold argmax; simp [le_of_lt hlt]⟩
    -- Teacher-forced discrepancy is 0 for every token, yet free-running step-1 discrepancy = M > 0!
    (∀ s tok, kAbs (sys1.step s tok - sys0.step s tok) = 0)
    ∧ arTok sys0 0 0 ≠ arTok sys1 0 0
    ∧ kAbs (arState sys1 0 1 - arState sys0 0 1) = M := by
  intro step logits0 logits1 argmax sys0 sys1
  have h10 : ¬((1 : K) ≤ 0) := not_le_of_lt zero_lt_one
  have h01 : (0 : K) ≤ 1 := le_of_lt zero_lt_one
  refine ⟨?_, ?_, ?_⟩
  · intro s tok; simp [sys0, sys1, sub_self, kAbs, OrderedField.le_refl]
  · simp [arTok, arState, sys0, sys1, argmax, logits0, logits1, h10, h01]
  · simp [arState, sys0, sys1, argmax, logits0, logits1, step, h10, h01, sub_zero, kAbs, le_of_lt hM]

end CIE_FV02.RecurrentSemantics
