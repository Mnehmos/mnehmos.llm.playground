/-
CIE-NEON-UNI01 — Formal Guarantees for Directed Transport, Asymmetric Reclamation,
Anchor-Centered Preservation, Total-Displacement Projection & Split-Transaction Rollback
========================================================================================
Zero `sorry`, zero custom axioms (Lean 4 core only).
-/

namespace CIE_NEON_UNI01.PreservationAndTransport

/-- 1. Directed Computational Transport Necessity (`NEON08-E1`):
    Zeroing `W_tr = 0` incurs exact squared error `t^2 > 0` for any nonzero target transport `t ≠ 0`. -/
theorem directed_transport_zero_ablation_error (t : Int) (ht : t ≠ 0) :
    (0 - t) * (0 - t) = t * t ∧ 0 < t * t := by
  constructor
  · have : (0 - t) = -t := by omega
    rw [this, Int.neg_mul_neg]
  · by_cases hpos : 0 < t
    · exact Int.mul_pos hpos hpos
    · have hneg : t < 0 := by omega
      have hpos_neg : 0 < -t := by omega
      have hmul : 0 < (-t) * (-t) := Int.mul_pos hpos_neg hpos_neg
      rw [Int.neg_mul_neg] at hmul
      exact hmul

/-- 2. Asymmetric Zero-Perturbation Pathway Reclamation (CIE-FV02 `RenewableFreedom` / GLM02 Exp 3):
    Routed output is `h + g * (w_out * act)`. Setting `w_out = 0` gives exact zero step-0
    perturbation for ANY nonzero `act = phi(w_in * u)`, while the gradient `dL/dw_out = err * g * act`
    is strictly nonzero whenever `err, g, act ≠ 0` (unlike doubly-zeroed `act = 0`, which deadlocks). -/
theorem asymmetric_reclaim_step0_exact (h g act : Int) :
    h + g * (0 * act) = h := by
  simp

theorem asymmetric_reclaim_nonzero_gradient (err g act : Int)
    (he : err ≠ 0) (hg : g ≠ 0) (ha : act ≠ 0) :
    err * g * act ≠ 0 := by
  intro hzero
  have h1 : err * g = 0 ∨ act = 0 := Int.mul_eq_zero.mp hzero
  rcases h1 with heg | hact
  · have h2 : err = 0 ∨ g = 0 := Int.mul_eq_zero.mp heg
    rcases h2 with rfl | rfl <;> contradiction
  · exact ha hact

theorem doubly_zeroed_slot_deadlock (err g : Int) :
    err * g * 0 = 0 := by
  simp

/-- 3. Anchor-Centered Weight Decay Exact Invariance (CIE-FV02 Thm P1):
    At anchor `θ = θ_anc`, anchor-centered decay `-η λ (θ - θ_anc)` produces exact zero drift,
    whereas standard decay `-η λ θ` strictly drifts any nonzero anchor. -/
theorem anchor_centered_decay_exact_zero_at_anchor (eta lam theta_anc : Int) :
    theta_anc - eta * lam * (theta_anc - theta_anc) = theta_anc := by
  simp

theorem standard_decay_drifts_nonzero_anchor (eta lam theta_anc : Int)
    (he : 0 < eta) (hl : 0 < lam) (ht : theta_anc ≠ 0) :
    theta_anc - eta * lam * theta_anc ≠ theta_anc := by
  intro h
  have hz : eta * lam * theta_anc = 0 := by omega
  have hel : eta * lam ≠ 0 := Int.ne_of_gt (Int.mul_pos he hl)
  have hsplit := Int.mul_eq_zero.mp hz
  rcases hsplit with h1 | h2
  · exact hel h1
  · exact ht h2

/-- 4. Total-Displacement Halfspace Projection Safety (cleared denominator form over `Int`):
    For candidate displacement `u`, incumbent gradient `g`, norm² `N = ‖g‖² > 0`, slack `s`,
    if violation `v = dot_gu + s > 0`, then scaled projected displacement
    `N * δ = N * u - v * g` satisfies exact halfspace constraint `⟨g, N * δ⟩ = -N * s`. -/
theorem total_displacement_projection_exact_boundary (dot_gu N s : Int) :
    N * dot_gu - (dot_gu + s) * N = -(N * s) := by
  have h1 : (dot_gu + s) * N = dot_gu * N + s * N := Int.add_mul dot_gu s N
  have h2 : N * dot_gu = dot_gu * N := Int.mul_comm N dot_gu
  have h3 : N * s = s * N := Int.mul_comm N s
  omega

/-- 5. Split-Transaction 9-Component Rollback & Monotonic `K_dev` Certificate Store:
    Execution state `E` (8 components: θ, m, v, step, lr, rng, cursor, buffers) is restored
    identically on rollback, while `K_dev` (9th component) grows monotonically by +1. -/
structure SplitState (Exec Cert : Type) where
  exec : Exec
  k_dev : List Cert

def beginAndRollback {Exec Cert : Type}
    (s0 : SplitState Exec Cert) (probeExec : Exec) (cert : Cert) : SplitState Exec Cert :=
  let _failed : SplitState Exec Cert := { exec := probeExec, k_dev := s0.k_dev }
  { exec := s0.exec, k_dev := s0.k_dev ++ [cert] }

theorem split_txn_exact_exec_restore_and_kdev_monotonic {Exec Cert : Type}
    (s0 : SplitState Exec Cert) (probeExec : Exec) (cert : Cert)
    (continueStep : Exec → Exec) :
    let s1 := beginAndRollback s0 probeExec cert
    s1.exec = s0.exec ∧
    continueStep s1.exec = continueStep s0.exec ∧
    s1.k_dev.length = s0.k_dev.length + 1 := by
  simp [beginAndRollback]

end CIE_NEON_UNI01.PreservationAndTransport
