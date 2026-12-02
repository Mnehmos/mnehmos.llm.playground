import Std.Tactic
import Init.Omega

namespace NGD

structure LineState where
  width : Nat
  count : Nat
  valid : count ≤ width

def LineState.remaining (s : LineState) : Nat := s.width - s.count

def LineState.nextBreak (s : LineState) : Nat := s.remaining + 1

def LineState.afterBreak (s : LineState) : LineState := ⟨s.width, 0, Nat.zero_le _⟩

def LineState.secondBreak (s : LineState) : Nat :=
  s.nextBreak + s.afterBreak.nextBreak

theorem second_from_coordinates (s : LineState) :
    s.secondBreak = 2 * s.width - s.count + 2 := by
  have := s.valid
  simp [LineState.secondBreak, LineState.afterBreak, LineState.nextBreak, LineState.remaining]
  omega

theorem second_from_incumbent_and_count (s : LineState) :
    s.secondBreak = 2 * s.remaining + s.count + 2 := by
  have := s.valid
  simp [LineState.secondBreak, LineState.afterBreak, LineState.nextBreak, LineState.remaining]
  omega

theorem two_breaks_separate (s t : LineState) :
    (s.nextBreak = t.nextBreak ∧ s.secondBreak = t.secondBreak) ↔ s = t := by
  constructor
  · rintro ⟨first, second⟩
    have hs := s.valid
    have ht := t.valid
    have hw : s.width = t.width := by
      simp [LineState.secondBreak, LineState.afterBreak, LineState.nextBreak,
        LineState.remaining] at first second
      omega
    have hc : s.count = t.count := by
      simp [LineState.nextBreak, LineState.remaining] at first
      omega
    cases s
    cases t
    cases hw
    cases hc
    rfl
  · rintro rfl
    exact ⟨rfl, rfl⟩

def sqGap (a b : Nat) : Nat := (a-b) * (a-b) + (b-a) * (b-a)

theorem sqGap_zero (a b : Nat) : sqGap a b = 0 ↔ a = b := by
  simp [sqGap, Nat.mul_eq_zero]
  omega

def forecastDistSq (weight1 weight2 : Nat) (s t : LineState) : Nat :=
  weight1 * sqGap s.nextBreak t.nextBreak + weight2 * sqGap s.secondBreak t.secondBreak

theorem short_forecast_kernel (s t : LineState) :
    forecastDistSq 1 0 s t = 0 ↔ s.remaining = t.remaining := by
  simp [forecastDistSq, sqGap_zero, LineState.nextBreak]

theorem two_forecast_kernel (s t : LineState) {a b : Nat} (ha : a ≠ 0) (hb : b ≠ 0) :
    forecastDistSq a b s t = 0 ↔ s = t := by
  simpa [forecastDistSq, Nat.add_eq_zero_iff, Nat.mul_eq_zero, ha, hb, sqGap_zero] using
    two_breaks_separate s t

def Sufficient {S R Y : Type} (encode : S → R) (task : S → Y) : Prop :=
  ∀ s t, encode s = encode t → task s = task t

theorem next_sufficient_iff_width_for_second {R : Type} (encode : LineState → R)
    (short : Sufficient encode LineState.nextBreak) :
    Sufficient encode LineState.secondBreak ↔ Sufficient encode LineState.width := by
  constructor <;> intro h s t he <;>
    have h₁ := short s t he <;> have h₂ := h s t he <;>
    simp [LineState.secondBreak, LineState.afterBreak, LineState.nextBreak,
      LineState.remaining] at * <;> omega

theorem necessary_transport {S R Z : Type} {encode : S → R} {advance : S → S}
    {observe : S → Z} (transport : R → Z)
    (correct : ∀ s, transport (encode s) = observe (advance s)) :
    Sufficient encode (observe ∘ advance) := by
  intro s t he
  exact (correct s).symm.trans ((congrArg transport he).trans (correct t))

def exampleA : LineState := ⟨5, 3, by decide⟩
def exampleB : LineState := ⟨9, 7, by decide⟩

theorem no_remaining_transport :
    ¬ ∃ f : Nat → Nat, ∀ s : LineState, f s.remaining = s.afterBreak.nextBreak := by
  rintro ⟨f, h⟩
  have contradiction := necessary_transport f h exampleA exampleB (by decide)
  exact (show ¬ exampleA.afterBreak.nextBreak = exampleB.afterBreak.nextBreak from by decide)
    contradiction

def absErr (a b : Int) : Int := max (a-b) (b-a)

theorem split_error_bound (left right common : Int) :
    absErr left right ≤ absErr left common + absErr right common := by
  unfold absErr
  omega

theorem collided_width_error (s t : LineState) (h : s.remaining = t.remaining)
    (decode : Nat → Int) :
    absErr s.width t.width ≤
      absErr s.secondBreak (decode s.remaining) + absErr t.secondBreak (decode t.remaining) := by
  have hgap : absErr s.width t.width = absErr s.secondBreak t.secondBreak := by
    have resetRemaining (a : LineState) : a.afterBreak.remaining = a.width := by
      simp [LineState.afterBreak, LineState.remaining]
    simp only [absErr, LineState.secondBreak, LineState.nextBreak, resetRemaining, h]
    omega
  rw [hgap, h]
  exact split_error_bound _ _ _

theorem coordinate_forecast_error (width count estimatedWidth estimatedCount : Int) :
    absErr (2*width-count+2) (2*estimatedWidth-estimatedCount+2) ≤
      2*absErr width estimatedWidth + absErr count estimatedCount := by
  unfold absErr
  omega

theorem exact_affine_transport (width count : Int) :
    (width-count, 2*width-count+2) = (width-count, (width-count)+width+2) := by
  congr 1
  omega

def PairedReadout (H A B : Type) := H → A × B

def install {H A B : Type} (old : PairedReadout H A B) (new : H → B) :
    PairedReadout H A B := fun h => ((old h).1, new h)

theorem paired_install_preserves {H A B : Type} (old : PairedReadout H A B)
    (new : H → B) :
    ∀ h, (install old new h).1 = (old h).1 := by
  intro h
  rfl

#print axioms second_from_coordinates
#print axioms second_from_incumbent_and_count
#print axioms two_breaks_separate
#print axioms short_forecast_kernel
#print axioms two_forecast_kernel
#print axioms next_sufficient_iff_width_for_second
#print axioms no_remaining_transport
#print axioms collided_width_error
#print axioms coordinate_forecast_error
#print axioms exact_affine_transport
#print axioms paired_install_preserves

end NGD
