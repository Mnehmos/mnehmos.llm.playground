import PredictiveGeometry

namespace NGD

/-- Summing per-frame affine evidence is equivalent to applying an affine
reader to the accumulated trace, with the offset charged once per frame. -/
theorem affine_trace_sum (a b : Int) (trace : List Int) :
    (trace.map fun x => a*x+b).sum = a*trace.sum + (trace.length : Int)*b := by
  induction trace with
  | nil => simp
  | cons x xs ih =>
    simp [List.sum_cons, List.length_cons, ih, Int.mul_add, Int.add_mul]
    omega

/-- Width-count composition cannot amplify the sum of the two absolute
coordinate errors. Scale all coordinates into the same integer units. -/
theorem subtract_coordinate_error (w c wh ch : Int) :
    absErr (w-c) (wh-ch) ≤ absErr w wh + absErr c ch := by
  unfold absErr
  omega

/-- If the combined coordinate error is below half the spacing between
valid states, every different valid remaining coordinate is farther away. -/
theorem remaining_nearest (w c wh ch other spacing : Int)
    (separation : spacing ≤ absErr (w-c) other)
    (small : 2*(absErr w wh + absErr c ch) < spacing) :
    absErr (w-c) (wh-ch) < absErr other (wh-ch) := by
  have combined := subtract_coordinate_error w c wh ch
  unfold absErr at *
  omega

#print axioms affine_trace_sum
#print axioms subtract_coordinate_error
#print axioms remaining_nearest

end NGD
