import PredictiveGeometry

namespace NGD

def recoveredCount (s : LineState) : Nat :=
  s.secondBreak - (2*s.remaining + 2)

theorem count_recovered_from_forecasts (s : LineState) : recoveredCount s = s.count := by
  unfold recoveredCount
  rw [second_from_incumbent_and_count]
  omega

inductive PhaseQuery where
  | current
  | remaining

def phaseCoordinate (q : PhaseQuery) (s : LineState) : Nat :=
  match q with
  | .current => s.count
  | .remaining => s.remaining

def phase (q : PhaseQuery) (s : LineState) : Nat := phaseCoordinate q s % 3

theorem phase_period (n : Nat) : (n+3) % 3 = n % 3 := by
  omega

theorem phase_transport (n delta : Nat) :
    (n+delta) % 3 = ((n%3) + (delta%3)) % 3 := by
  exact Nat.add_mod n delta 3

/-- First-forecast equivalence preserves the remaining phase while losing
the current-count phase on a concrete admissible same-remaining pair. -/
theorem contextual_phase_separates_first_forecasts :
    exampleA.nextBreak = exampleB.nextBreak ∧
      phase .remaining exampleA = phase .remaining exampleB ∧
      phase .current exampleA ≠ phase .current exampleB := by
  decide

#print axioms count_recovered_from_forecasts
#print axioms phase_period
#print axioms phase_transport
#print axioms contextual_phase_separates_first_forecasts

end NGD
