/-
  Kernel-checked certificates about persisted EDI06 states
  (`edi06/results/edi06_n4_store.npz`, `edi06_n5_store.npz`, `edi06_state.npz`,
  generated into `E06CertData.lean`).  Built by the separate target
  `lake build EDI06Cert`.
-/
import EDI.E06CertData
import EDI.E06_SparseCert
import EDI.E06_Reorg

namespace EDI

/-- **C6.a (n = 4)** The persisted sparse store (256 of the 65 536 four-input
functions) passes the sparse certificate check. -/
theorem edi06_n4_checked : sparseCheck e06n4M e06n4T e06n4 = true := by decide +kernel

/-- Its leaves are exactly `x₀ … x₃`, `0` and `1` (MSB-first truth tables). -/
theorem edi06_n4_leaves : e06n4Leaves = [0, 255, 3855, 13107, 21845, 65535] := by decide

/-- Every entry of the n = 4 sparse store has exactly its minimum NAND-tree cost,
and every four-input function with a tree cheaper than the completed level is
stored. -/
theorem edi06_n4_optimal (s : Nat) (hv : sv e06n4 s = true) :
    (∃ t : Tree Nat, t.sem id (opN e06n4M) = s ∧ t.cost (leafCost 256 (sl e06n4)) 1 ≤ sc e06n4 s) ∧
    ∀ t : Tree Nat, t.sem id (opN e06n4M) = s → sc e06n4 s ≤ t.cost (leafCost 256 (sl e06n4)) 1 :=
  sparseCheck_optimal edi06_n4_checked s hv

theorem edi06_n4_complete (t : Tree Nat) (ht : t.cost (leafCost 256 (sl e06n4)) 1 < e06n4T) :
    sv e06n4 (t.sem id (opN e06n4M)) = true :=
  sparseCheck_complete edi06_n4_checked t ht

/-- **C6.a (n = 5)** The same for the persisted n = 5 store (256 of 2³² functions). -/
theorem edi06_n5_checked : sparseCheck e06n5M e06n5T e06n5 = true := by decide +kernel

theorem edi06_n5_leaves :
    e06n5Leaves = [0, 65535, 16711935, 252645135, 858993459, 1431655765, 4294967295] := by decide

theorem edi06_n5_optimal (s : Nat) (hv : sv e06n5 s = true) :
    (∃ t : Tree Nat, t.sem id (opN e06n5M) = s ∧ t.cost (leafCost 256 (sl e06n5)) 1 ≤ sc e06n5 s) ∧
    ∀ t : Tree Nat, t.sem id (opN e06n5M) = s → sc e06n5 s ≤ t.cost (leafCost 256 (sl e06n5)) 1 :=
  sparseCheck_optimal edi06_n5_checked s hv

/-- A persisted module is consistent with the protected interface: faulted
modules are untouched; every other module is valid, computes the original
4-lane table, and has a live cone no larger than the original's. -/
def moduleOK6 (m : List (Nat × Nat) × Nat × List (Nat × Nat) × Nat × Bool) : Bool :=
  let (p0, o0, p, o, fault) := m
  if fault then p == p0 && o == o0
  else decide (ValidModule p o) && wtab p o == wtab p0 o0 && decide (liveSize p o ≤ liveSize p0 o0)

theorem edi06_modules_checked : e06Modules.all moduleOK6 = true := by decide +kernel

/-- **C6.b** Every module held in the persisted EDI06 program memory, after
editing and reorganization, still computes the 4-lane table of its original
program (interface preservation, E6.b/E6.e) with no larger live cost. -/
theorem edi06_modules_correct : ∀ m ∈ e06Modules, moduleOK6 m = true :=
  fun m hm => List.all_eq_true.1 edi06_modules_checked m hm

end EDI
