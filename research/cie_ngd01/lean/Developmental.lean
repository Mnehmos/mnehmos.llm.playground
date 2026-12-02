import Std.Tactic

namespace NGD

/-- An execution snapshot includes each causally relevant field in the state type.
Research observations are intentionally kept outside the execution projection. -/
def transact {Execution Observation : Type} (root trial : Execution)
    (record : Observation) (accept : Bool) : Execution × Observation :=
  (if accept then trial else root, record)

theorem rejected_continuation {E O Y : Type} (root trial : E) (note : O)
    (advance : E → Y) :
    advance (transact root trial note false).1 = advance root := rfl

theorem observation_does_not_affect_rollback {E O : Type}
    (root trial : E) (one two : O) (choice : Bool) :
    (transact root trial one choice).1 = (transact root trial two choice).1 := rfl

/-- Local acquisition may change the active head and its optimizer state.
A held head has the frozen input and its own parameters as its only dependencies. -/
theorem dependency_local_update {Shared Held Active Moments Output : Type}
    (read : Shared → Held → Output) (step : Active × Moments → Active × Moments)
    (shared : Shared) (held : Held) (active : Active) (moments : Moments) :
    (fun (s : Shared × Held × (Active × Moments)) => read s.1 s.2.1)
          (shared, held, step (active, moments)) =
      (fun (s : Shared × Held × (Active × Moments)) => read s.1 s.2.1)
          (shared, held, (active, moments)) := rfl

/-- The common-mode and contrast errors of a same-target pair contribute
separately to squared prediction error, without any scale division. -/
theorem paired_error_decomposition (x y : Int) :
    2 * (x*x + y*y) = (x+y)*(x+y) + (x-y)*(x-y) := by
  grind

#print axioms rejected_continuation
#print axioms observation_does_not_affect_rollback
#print axioms dependency_local_update
#print axioms paired_error_decomposition

end NGD
