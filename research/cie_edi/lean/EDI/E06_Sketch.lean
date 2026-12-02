/-
  EDI06 compressed associative matching: sketch, certify, expand.

  A semantic value is its lane vector `a : Nat → Bool` on lanes `0 … W-1`.
  EDI06 compares candidates against stored keys on a *sketch*: the lanes selected
  by a persistent mask `m`.  A sketch is a compressed representation, so these
  theorems fix what it may and may not authorize:

  * sketch disagreement soundly authorizes "different" (`sketch_distinct_sound`);
  * sketch agreement does **not** authorize "equal" (`sketch_collision`); the
    machine requires a full-lane certificate, and the certified decision equals
    full equality (`certified_match_exact`);
  * a collision always exposes an unmasked separating lane, and adding it
    separates the colliding pair permanently (`expand_separates`, `expand_keeps`);
  * no mask short of all lanes is sufficient for the whole function space
    (`full_space_needs_all_lanes`), so universal exact compression is impossible.
-/
namespace EDI

/-- `a` and `b` agree on every lane selected by the mask `m`. -/
def agreeOn (W : Nat) (m a b : Nat → Bool) : Prop := ∀ i, i < W → m i = true → a i = b i

/-- Full-lane equality. -/
def fullEq (W : Nat) (a b : Nat → Bool) : Prop := ∀ i, i < W → a i = b i

/-- Equal values always sketch-match: the sketch filter never loses a true match. -/
theorem sketch_complete (W : Nat) (m a b : Nat → Bool) (h : fullEq W a b) : agreeOn W m a b :=
  fun i hi _ => h i hi

/-- A sketch mismatch soundly certifies that the values differ. -/
theorem sketch_distinct_sound (W : Nat) (m a b : Nat → Bool) (h : ¬ agreeOn W m a b) :
    ¬ fullEq W a b :=
  fun he => h (sketch_complete W m a b he)

/-- A sketch match does not authorize equality (collision). -/
theorem sketch_collision :
    ∃ (m a b : Nat → Bool), agreeOn 2 m a b ∧ ¬ fullEq 2 a b := by
  refine ⟨fun i => i == 0, fun _ => false, fun i => i == 1, ?_, ?_⟩
  · intro i _ hm
    have : i = 0 := by simpa using hm
    subst this; rfl
  · intro h; exact absurd (h 1 (by decide)) (by decide)

/-- The certified decision (sketch match, then full-lane certificate) is exactly
full equality. -/
theorem certified_match_exact (W : Nat) (m a b : Nat → Bool) :
    (agreeOn W m a b ∧ fullEq W a b) ↔ fullEq W a b :=
  ⟨fun h => h.2, fun h => ⟨sketch_complete W m a b h, h⟩⟩

/-- Add lane `j` to the mask. -/
def expand (m : Nat → Bool) (j : Nat) : Nat → Bool := fun i => m i || i == j

/-- A collision exposes a separating lane that is not yet in the mask. -/
theorem collision_lane (W : Nat) (m a b : Nat → Bool) (hs : agreeOn W m a b) (hne : ¬ fullEq W a b) :
    ∃ j, j < W ∧ m j = false ∧ a j ≠ b j := by
  apply Classical.byContradiction
  intro hno
  apply hne
  intro i hi
  cases hm : m i with
  | true => exact hs i hi hm
  | false =>
    apply Classical.byContradiction
    intro hab
    exact hno ⟨i, hi, hm, hab⟩

/-- Adding a separating lane separates the colliding pair. -/
theorem expand_separates (W : Nat) (m a b : Nat → Bool) (j : Nat) (hj : j < W) (hab : a j ≠ b j) :
    ¬ agreeOn W (expand m j) a b :=
  fun h => hab (h j hj (by simp [expand]))

/-- Expansion is monotone: pairs separated before stay separated. -/
theorem expand_keeps (W : Nat) (m a b : Nat → Bool) (j : Nat) (h : ¬ agreeOn W m a b) :
    ¬ agreeOn W (expand m j) a b :=
  fun h' => h (fun i hi hm => h' i hi (by simp [expand, hm]))

/-- **Semantic sufficiency for the whole space needs every lane.**  If the mask
separates every pair of distinct lane vectors, then it selects every lane. -/
theorem full_space_needs_all_lanes (W : Nat) (m : Nat → Bool)
    (hsuff : ∀ a b : Nat → Bool, agreeOn W m a b → fullEq W a b) :
    ∀ i, i < W → m i = true := by
  intro i hi
  cases hm : m i with
  | true => rfl
  | false =>
    exfalso
    have hag : agreeOn W m (fun _ => false) (fun j => j == i) := by
      intro j _ hmj
      have : j ≠ i := fun e => by rw [e, hm] at hmj; exact Bool.noConfusion hmj
      simp [this]
    have := hsuff _ _ hag i hi
    simp at this

end EDI
