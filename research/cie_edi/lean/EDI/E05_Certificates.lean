/-
  Kernel-checked certificates about the persisted EDI05 machine state
  (`edi05/results/edi05_state.npz`, generated into `E05CertData.lean`).

  Built by the separate target `lake build EDI05Cert` (the 256 × 256 store check
  takes several minutes of kernel evaluation).
-/
import EDI.E05CertData
import EDI.E05_LiveEdit
import EDI.Certificates

namespace EDI

/-- **C5.a** The persisted EDI05 n = 3 store (all 256 three-input functions) is
closed, witness-sound and bounded, hence (O6 `bellman_exact`) *exactly* the
minimum NAND-tree cost of every three-input function. -/
theorem edi05_store_checked : tableCheck 256 e05V e05C e05A e05B e05Leaf = true := by
  decide +kernel

theorem edi05_store_optimal (s : Nat) (hv : tv e05V s = true) :
    (∃ t : Tree Nat, t.sem id (opN 256) = s ∧ t.cost (leafCost 256 (tl e05Leaf)) 1 = tc e05C s) ∧
    ∀ t : Tree Nat, t.sem id (opN 256) = s → tc e05C s ≤ t.cost (leafCost 256 (tl e05Leaf)) 1 := by
  obtain ⟨hC, hW, hB⟩ := tableCheck_sound edi05_store_checked
  exact (bellman_exact (Nat.le_refl 1) hC hW hB s).2 hv

theorem edi05_store_complete : (List.range 256).all (tv e05V) = true := by decide +kernel

/-- A recorded module is consistent with the verified EDI05 transaction policy. -/
def moduleOK (m : List (Nat × Nat) × Nat × Nat × Bool × Bool × Bool) : Bool :=
  let (p, o, f, fault, com, done) := m
  if fault then !decide (ValidModule p o) && f == o && !com
  else decide (ValidModule p o) && done &&
    (if com then editL p ⟨o, false, false⟩ == ⟨f, false, true⟩ && editL p ⟨f, false, true⟩ == ⟨f, true, true⟩
     else f == o && editL p ⟨o, false, false⟩ == ⟨o, true, false⟩)

theorem edi05_modules_checked : e05Modules.all moduleOK = true := by decide +kernel

/-- **C5.b** Every module held in the persisted EDI05 program memory either was
refused at load (invalid, untouched) or reached exactly the state prescribed by
the verified live-cost transaction policy `editL` (E5.a/E5.b): its output
computes the original function with a live cone no larger than the original. -/
theorem edi05_modules_correct : ∀ m ∈ e05Modules, moduleOK m = true :=
  fun m hm => List.all_eq_true.1 edi05_modules_checked m hm

end EDI
