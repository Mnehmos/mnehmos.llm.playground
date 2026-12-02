import Periodic

namespace NGD

/-- Exact coordinates for the three points on the period-three circle.
The first axis is scaled by two, the second by 2/sqrt(3). -/
def phaseCode (r : Fin 3) : Int × Int :=
  if r.val = 0 then (2, 0) else if r.val = 1 then (-1, 1) else (-1, -1)

def phaseDot (a b : Int × Int) : Int := a.1*b.1 + 3*a.2*b.2

theorem prototype_margin :
    ∀ r k : Fin 3, r ≠ k →
      phaseDot (phaseCode r) (phaseCode r) = phaseDot (phaseCode r) (phaseCode k) + 6 := by
  decide

def doubledRotation (v : Int × Int) : Int × Int :=
  (-v.1 - 3*v.2, v.1 - v.2)

theorem prototype_rotation :
    ∀ r : Fin 3, doubledRotation (phaseCode r) =
      (2*(phaseCode (r+1)).1, 2*(phaseCode (r+1)).2) := by
  decide

theorem reconstruction_error (r s rHat sHat : Int) :
    absErr (s-2*r-2) (sHat-2*rHat-2) ≤
      absErr s sHat + 2*absErr r rHat := by
  unfold absErr
  omega

#print axioms prototype_margin
#print axioms prototype_rotation
#print axioms reconstruction_error

end NGD
