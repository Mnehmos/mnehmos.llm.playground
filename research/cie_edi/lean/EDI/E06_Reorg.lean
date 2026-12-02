/-
  EDI06 reorganization by reuse (obligation O14, interface preservation).

  A finished module `(p, o)` may be replaced by a *candidate* program `(q, w)`,
  compiled from the stored witness circuit of its function.  The compiler is not
  trusted: the transaction commits only if the candidate is well formed, has the
  same 4-lane table as the current output, and has a strictly smaller live cone.
  Otherwise it rolls back.  The protected interface is the 4-lane table of the
  module's original program `(p₀, o₀)`.
-/
import EDI.E05_LiveEdit

namespace EDI

/-- Persistent module record for reorganization. -/
structure Mod where
  prog : Prog
  out : Nat
  deriving DecidableEq, Repr

/-- Commit condition computed by the EDI06 reorganization circuit. -/
def reorgOK (m c : Mod) : Prop :=
  ValidModule c.prog c.out ∧ wtab c.prog c.out = wtab m.prog m.out ∧ liveSize c.prog c.out < liveSize m.prog m.out

instance (m c : Mod) : Decidable (reorgOK m c) := by unfold reorgOK; infer_instance

/-- One reorganization transaction. -/
def reorg (m c : Mod) : Mod := if reorgOK m c then c else m

/-- **E6.a Transaction semantics.**  Either the certified, valid, strictly cheaper
candidate is committed, or the module is unchanged. -/
theorem reorg_cases (m c : Mod) :
    (reorg m c = c ∧ reorgOK m c) ∨ (reorg m c = m ∧ ¬ reorgOK m c) := by
  unfold reorg; by_cases h : reorgOK m c <;> simp [h]

/-- **E6.b Interface preservation.**  The 4-lane table never changes, whatever
the (untrusted) candidate. -/
theorem reorg_preserves (m c : Mod) : wtab (reorg m c).prog (reorg m c).out = wtab m.prog m.out := by
  rcases reorg_cases m c with ⟨h, hok⟩ | ⟨h, _⟩ <;> rw [h]
  exact hok.2.1

/-- **E6.c Monotone live cost.** -/
theorem reorg_cost (m c : Mod) : liveSize (reorg m c).prog (reorg m c).out ≤ liveSize m.prog m.out := by
  rcases reorg_cases m c with ⟨h, hok⟩ | ⟨h, _⟩ <;> rw [h]
  · exact Nat.le_of_lt hok.2.2
  · exact Nat.le_refl _

/-- **E6.d Validity is preserved.** -/
theorem reorg_valid (m c : Mod) (hv : ValidModule m.prog m.out) : ValidModule (reorg m c).prog (reorg m c).out := by
  rcases reorg_cases m c with ⟨h, hok⟩ | ⟨h, _⟩ <;> rw [h]
  · exact hok.1
  · exact hv

/-- **E6.e Sequences of edits and reorganizations preserve the original
interface.**  Any sequence of `editL` outputs and `reorg` transactions starting
from the original program keeps the original 4-lane table. -/
inductive ModStep : Mod → Mod → Prop
  | edit (m : Mod) : ModStep m ⟨m.prog, (editL m.prog ⟨m.out, false, false⟩).out⟩
  | reorg (m c : Mod) : ModStep m (reorg m c)

theorem step_preserves {m m' : Mod} (h : ModStep m m') : wtab m'.prog m'.out = wtab m.prog m.out := by
  cases h with
  | reorg c => exact reorg_preserves _ c
  | edit =>
    rcases editL_transaction m.prog ⟨m.out, false, false⟩ with ⟨w, hw, hf, _, _⟩ | ⟨hr, _⟩
    · simp only [hw]
      simp [wtab, lanes, hf]
    · simp only [hr]

/-- Finite sequences of module steps. -/
inductive ModSteps : Mod → Mod → Prop
  | refl (m : Mod) : ModSteps m m
  | tail {m m' m'' : Mod} : ModSteps m m' → ModStep m' m'' → ModSteps m m''

theorem steps_preserve {m m' : Mod} (h : ModSteps m m') :
    wtab m'.prog m'.out = wtab m.prog m.out := by
  induction h with
  | refl => rfl
  | tail _ hs ih => rw [step_preserves hs, ih]

end EDI
