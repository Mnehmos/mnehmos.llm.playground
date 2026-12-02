import PredictiveGeometry

namespace NGD

def resolvePair {Symbol Value : Type} [DecidableEq Symbol]
    (query : Symbol) (left right : Symbol × Value) : Option Value :=
  if query = left.1 then some left.2
  else if query = right.1 then some right.2
  else none

/-- Distinct keys make lookup independent of memory row order. -/
theorem resolve_row_permutation {S V : Type} [DecidableEq S]
    (q : S) (a b : S × V) (distinct : a.1 ≠ b.1) :
    resolvePair q a b = resolvePair q b a := by
  by_cases left : q = a.1
  · subst q
    simp [resolvePair, distinct]
  · by_cases right : q = b.1
    · subst q
      simp [resolvePair, Ne.symm distinct]
    · simp [resolvePair, left, right]

/-- A simultaneous injective renaming preserves the referent. -/
theorem resolve_consistent_rename {S T V : Type} [DecidableEq S] [DecidableEq T]
    (rename : S → T) (injective : ∀ {x y}, rename x = rename y → x = y)
    (q : S) (a b : S × V) :
    resolvePair (rename q) (rename a.1, a.2) (rename b.1, b.2) =
      resolvePair q a b := by
  have preserving (s t : S) : rename s = rename t ↔ s = t :=
    ⟨injective, congrArg rename⟩
  simp [resolvePair, preserving]

/-- Exchanging the keys without exchanging their contents is a rebinding. -/
theorem resolve_rebinding {S V : Type} [DecidableEq S]
    (a b : S × V) (distinct : a.1 ≠ b.1) :
    resolvePair a.1 a b = some a.2 ∧
    resolvePair a.1 (b.1, a.2) (a.1, b.2) = some b.2 := by
  simp [resolvePair, distinct]

/-- In exact arithmetic, a shared key/query map has a strict margin whenever
the competing transformed key has positive distance. Independence of the
two maps after stochastic training must instead be checked empirically. -/
theorem shared_transform_margin {S P : Type} (map : S → P) (dist : P → P → Int)
    (zero : ∀ x, dist x x = 0) (selected competing : S)
    (separate : 0 < dist (map competing) (map selected)) :
    -dist (map competing) (map selected) < -dist (map selected) (map selected) := by
  rw [zero]
  omega

#print axioms resolve_row_permutation
#print axioms resolve_consistent_rename
#print axioms resolve_rebinding
#print axioms shared_transform_margin

end NGD
