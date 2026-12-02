import Std

namespace NGD

def writeRow {V : Type} (state : Fin 2 → V) (target : Fin 2) (value : V) : Fin 2 → V :=
  fun row => if row = target then value else state row

def command {V : Type} (state : Fin 2 → V) (event : Fin 2 × Option V) : Fin 2 → V :=
  match event.2 with
  | none => state
  | some value => writeRow state event.1 value

theorem overwrite_latest {V : Type} (state : Fin 2 → V) (r : Fin 2) (old new : V) :
    writeRow (writeRow state r old) r new = writeRow state r new := by
  funext q
  by_cases h : q = r <;> simp [writeRow, h]

theorem disjoint_overwrites_commute {V : Type} (state : Fin 2 → V) (a b : Fin 2)
    (distinct : a ≠ b) (x y : V) :
    writeRow (writeRow state a x) b y = writeRow (writeRow state b y) a x := by
  funext q
  by_cases left : q = a
  · have right : q ≠ b := fun h => distinct (left.symm.trans h)
    simp only [writeRow, if_pos left, if_neg right]
  · by_cases right : q = b
    · subst q
      simp [writeRow, left]
    · simp [writeRow, left, right]

theorem no_op_between_writes {V : Type} (state : Fin 2 → V) (r other : Fin 2) (old new : V) :
    command (command (command state (r, some old)) (other, none)) (r, some new) =
      writeRow state r new := by
  simpa [command] using overwrite_latest state r old new

theorem unrelated_trace_preserves {V : Type} (state : Fin 2 → V)
    (events : List (Fin 2 × Option V)) (q : Fin 2)
    (unrelated : ∀ e ∈ events, e.1 ≠ q) :
    (events.foldl command state) q = state q := by
  induction events generalizing state with
  | nil => rfl
  | cons e tail ih =>
    change (tail.foldl command (command state e)) q = state q
    have other := unrelated e (by simp)
    rw [ih _ (fun x hx => unrelated x (by simp [hx]))]
    cases e with
    | mk row action =>
      cases action <;> simp [command, writeRow, Ne.symm other]

#print axioms overwrite_latest
#print axioms disjoint_overwrites_commute
#print axioms no_op_between_writes
#print axioms unrelated_trace_preserves

end NGD
