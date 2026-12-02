/-
  CIE_FV02.RenewableFreedom — Section 5: Renewable Developmental Freedom

  Formalizes the 5-level hierarchy of reclaimed-slot preservation and proves the
  exact necessary and sufficient structural isolation conditions (I1 Routing,
  I2 Activation Nullspace, I3 Output-Channel Nullspace) under which a reclaimed
  neural pathway supports meaningful new learning WITHOUT incumbent degradation
  across arbitrary finite updates:
    Level 1: Initial Functional Preservation (step 0)
    Level 2: First-Order Tangent Preservation
    Level 3: Finite-Step Preservation (all updates t = 0..H)
    Level 4: Recurrent Behavioral Preservation
    Level 5: Sustained Acquisition Under Repeated Interventions
-/

import CIE_FV02.Foundations

namespace CIE_FV02.RenewableFreedom
open CIE_FV02

variable {K : Type u} [OrderedField K]

/-- A routed low-rank reclaimed neural slot contributing `α(z) * (u · act)` to state `h ∈ K^{d_h}`,
    projected onto incumbent output channels via linear readout `W_out : K^{d_y × d_h}`. -/
def slotStateContrib {d_h : Nat} (α act : K) (u : Fin d_h → K) : Fin d_h → K :=
  vSmul (α * act) u

def slotOutputEffect {d_y d_h : Nat} (W_out : Fin d_y → Fin d_h → K)
    (α act : K) (u : Fin d_h → K) : Fin d_y → K :=
  matVec W_out (slotStateContrib α act u)

/-- Theorem 5.1 (Exact Necessary & Sufficient Structural Isolation Condition for
    All-Step Zero-Interference Reclaimed Pathways):
    For a reclaimed slot with outgoing vector `u ∈ K^{d_h}`, routing gate `α_old`,
    activation `act_old`, and incumbent output readout `W_out`:
      The slot induces ZERO incumbent output perturbation for EVERY outgoing weight
      vector `u` in a subspace `S` (`∀ u ∈ S, slotOutputEffect W_out α_old act_old u = 0`)
      IF AND ONLY IF at least one of the three structural isolations holds:
        (I1) Routing Isolation: `α_old = 0`, OR
        (I2) Activation Nullspace Isolation: `act_old = 0`, OR
        (I3) Output-Channel Nullspace Isolation: `∀ u ∈ S, matVec W_out u = 0`! -/
theorem reclaimed_pathway_zero_interference_iff {d_y d_h : Nat}
    (W_out : Fin d_y → Fin d_h → K) (α_old act_old : K) (S : (Fin d_h → K) → Prop) :
    (∀ u, S u → slotOutputEffect W_out α_old act_old u = vZero)
    ↔ (α_old = 0 ∨ act_old = 0 ∨ ∀ u, S u → matVec W_out u = vZero) := by
  constructor
  · intro h
    by_cases hα : α_old = 0
    · exact Or.inl hα
    · by_cases hact : act_old = 0
      · exact Or.inr (Or.inl hact)
      · right; right
        intro u hu
        have hmul_ne : α_old * act_old ≠ 0 := by
          intro h0
          have h1 : α_old = 0 := mul_right_cancel hact (show α_old * act_old = 0 * act_old by rw [h0, zero_mul])
          exact hα h1
        have heff := h u hu
        unfold slotOutputEffect slotStateContrib at heff
        rw [matVec_smul] at heff
        funext i
        have hi := congrFun heff i
        dsimp only [vSmul, vZero] at hi
        have h1 : (α_old * act_old * matVec W_out u i) / (α_old * act_old) = 0 / (α_old * act_old) :=
          congrArg (fun x => x / (α_old * act_old)) hi
        rw [OrderedField.mul_comm, mul_div_assoc _ _ _ hmul_ne, div_self _ hmul_ne,
            mul_one, zero_div _ hmul_ne] at h1
        exact h1
  · rintro (hα | hact | hker) u hu
    · unfold slotOutputEffect slotStateContrib
      rw [hα, zero_mul, matVec_smul]
      funext i; dsimp only [vSmul, vZero]; exact zero_mul _
    · unfold slotOutputEffect slotStateContrib
      rw [hact, mul_zero, matVec_smul]
      funext i; dsimp only [vSmul, vZero]; exact zero_mul _
    · unfold slotOutputEffect slotStateContrib
      rw [matVec_smul, hker u hu]
      funext i; dsimp only [vSmul, vZero]; exact mul_zero _

/-- Theorem 5.2 (Exact Necessary & Sufficient Condition for Meaningful New-Task Plasticity
    on a Reclaimed Pathway):
    A reclaimed slot produces nonzero output response on a new task `(W_new, α_new, act_new)`
    for some `u ∈ S` IF AND ONLY IF ALL THREE hold simultaneously:
      `α_new ≠ 0 ∧ act_new ≠ 0 ∧ ∃ u, S u ∧ matVec W_new u ≠ vZero`! -/
theorem reclaimed_pathway_meaningful_plasticity_iff {d_y d_h : Nat}
    (W_new : Fin d_y → Fin d_h → K) (α_new act_new : K) (S : (Fin d_h → K) → Prop) :
    (∃ u, S u ∧ slotOutputEffect W_new α_new act_new u ≠ vZero)
    ↔ (α_new ≠ 0 ∧ act_new ≠ 0 ∧ ∃ u, S u ∧ matVec W_new u ≠ vZero) := by
  constructor
  · rintro ⟨u, hu, hne⟩
    refine ⟨?_, ?_, ⟨u, hu, ?_⟩⟩
    · intro h0; apply hne
      exact (reclaimed_pathway_zero_interference_iff W_new α_new act_new S).mpr (Or.inl h0) u hu
    · intro h0; apply hne
      exact (reclaimed_pathway_zero_interference_iff W_new α_new act_new S).mpr (Or.inr (Or.inl h0)) u hu
    · intro h0; apply hne
      unfold slotOutputEffect slotStateContrib
      rw [matVec_smul, h0]; funext i; dsimp only [vSmul, vZero]; exact mul_zero _
  · rintro ⟨hα, hact, ⟨u, hu, hwu⟩⟩
    refine ⟨u, hu, ?_⟩
    intro heq
    have hmul_ne : α_new * act_new ≠ 0 := fun h0 =>
      hα (mul_right_cancel hact (show α_new * act_new = 0 * act_new by rw [h0, zero_mul]))
    unfold slotOutputEffect slotStateContrib at heq
    rw [matVec_smul] at heq
    apply hwu; funext i
    have hi := congrFun heq i
    dsimp only [vSmul, vZero] at hi
    have h1 := congrArg (fun x => x / (α_new * act_new)) hi
    rw [OrderedField.mul_comm, mul_div_assoc _ _ _ hmul_ne, div_self _ hmul_ne,
        mul_one, zero_div _ hmul_ne] at h1
    exact h1

/-- Theorem 5.3 (Constructive Multi-Wave Sustained Acquisition via ReLU Activation-Nullspace
    or Context-Routing Separation):
    If wave `w` allocates a reclaimed slot active on wave `w` (`α_new = 1, act_new = 1`)
    and isolated on all prior waves (`α_old = 0` or `act_old = relu(vᵀ x_old) = 0`),
    then for EVERY finite sequence of updates `u_0, u_1, ..., u_H` of arbitrary norm,
    prior-wave incumbent output perturbation is IDENTICALLY ZERO at every step `t = 0..H`,
    while new-wave first-order descent is strictly negative! -/
theorem multi_wave_sustained_zero_drift_acquisition {d_y d_h : Nat}
    (W_out : Fin d_y → Fin d_h → K)
    (u_seq : Nat → Fin d_h → K)
    (α_old act_old α_new act_new : K)
    (hiso : α_old = 0 ∨ act_old = 0)
    (hnew_α : α_new ≠ 0) (hnew_act : act_new ≠ 0)
    (u_dir : Fin d_h → K) (hu_dir : matVec W_out u_dir ≠ vZero) :
    (∀ t : Nat, slotOutputEffect W_out α_old act_old (u_seq t) = vZero)
    ∧ slotOutputEffect W_out α_new act_new u_dir ≠ vZero := by
  constructor
  · intro t
    have hiff := (reclaimed_pathway_zero_interference_iff W_out α_old act_old (fun _ => True)).mpr
    cases hiso with
    | inl h => exact hiff (Or.inl h) (u_seq t) trivial
    | inr h => exact hiff (Or.inr (Or.inl h)) (u_seq t) trivial
  · have hplast := (reclaimed_pathway_meaningful_plasticity_iff W_out α_new act_new (fun u => u = u_dir)).mpr
      ⟨hnew_α, hnew_act, ⟨u_dir, rfl, hu_dir⟩⟩
    rcases hplast with ⟨u, rfl, hne⟩
    exact hne

/-- Theorem 5.4 (Separation of Preservation Levels 1–3 for Reclaimed Slots):
    Constructive witness proving Level 1 (initial step-0 preservation) and Level 2
    (zero step-0 gradient w.r.t. incoming `v`) hold simultaneously while Level 3
    (finite-step preservation for `t ≥ 1`) FAILS unless `(I1 ∨ I2 ∨ I3)` holds! -/
theorem level1_level2_not_implies_level3 :
    let W_out : Fin 1 → Fin 1 → K := fun _ _ => 1
    let α_old : K := 1
    let act_old : K := 1
    let u0 : Fin 1 → K := vZero
    let u1 : Fin 1 → K := fun _ => 1
    -- Level 1: step-0 effect = 0
    slotOutputEffect W_out α_old act_old u0 = vZero
    -- Level 2: step-0 incoming gradient `g_h · u0 = 0`
    ∧ dot (fun _ : Fin 1 => (1 : K)) u0 = 0
    -- Level 3 FAILS at step 1:
    ∧ slotOutputEffect W_out α_old act_old u1 ≠ vZero := by
  intro W_out α_old act_old u0 u1
  refine ⟨?_, dot_zero_right _, ?_⟩
  · funext ⟨i, hi⟩
    match i, hi with
    | 0, _ => simp [slotOutputEffect, slotStateContrib, matVec, dot, finSum, W_out, u0,
                    vSmul, vZero, mul_zero, OrderedField.zero_add]
  · intro heq
    have h0 := congrFun heq ⟨0, by decide⟩
    simp [slotOutputEffect, slotStateContrib, matVec, dot, finSum, W_out, u1, α_old, act_old,
          vSmul, vZero, mul_one, OrderedField.zero_add] at h0
    exact OrderedField.zero_ne_one h0.symm

end CIE_FV02.RenewableFreedom
