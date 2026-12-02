/-
  EDI-M01 obligation 2 — complete finite semantics and partial-observation
  identifiability.

  Python correspondence: EDI01 represents a formula by its *truth-table lane
  vector* (`NeuralComputer.inputs` enumerates all `2^n` assignments, `execute`
  evaluates all lanes in parallel) and indexes formulas by `bytes(vector)`.
  `tt n e` below is that vector (lane order differs from `itertools.product`,
  which is irrelevant to every statement here: only completeness of the lane
  enumeration matters).
-/
import EDI.Basic

namespace EDI

/-- All assignments of length `n` (each list position is one variable). -/
def allAsg : Nat → List (List Bool)
  | 0 => [[]]
  | n+1 => (allAsg n).flatMap (fun l => [false :: l, true :: l])

/-- Read a list assignment as a total assignment (missing variables are false). -/
def asg (l : List Bool) : Nat → Bool := fun i => l.getD i false

theorem mem_allAsg : ∀ (n : Nat) (l : List Bool), l ∈ allAsg n ↔ l.length = n
  | 0, l => by cases l <;> simp [allAsg]
  | n+1, l => by
    simp only [allAsg, List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false]
    constructor
    · rintro ⟨l', hl', h | h⟩ <;> subst h <;> simp [(mem_allAsg n l').1 hl']
    · intro hl
      cases l with
      | nil => simp at hl
      | cons b t =>
        refine ⟨t, (mem_allAsg n t).2 (by simpa using hl), ?_⟩
        cases b <;> simp

theorem length_allAsg : ∀ n, (allAsg n).length = 2 ^ n
  | 0 => rfl
  | n+1 => by
    simp only [allAsg, List.length_flatMap, List.length_cons, List.length_nil]
    have : ∀ l : List (List Bool), (l.map fun _ => 0 + 1 + 1).sum = 2 * l.length := by
      intro l; induction l with
      | nil => rfl
      | cons _ t ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih]; omega
    rw [this, length_allAsg n, Nat.pow_succ, Nat.mul_comm]

/-- Truth-table (lane-vector) semantics over `n` variables. -/
def tt (n : Nat) (e : Expr) : List Bool := (allAsg n).map (fun l => e.eval (asg l))

/-- The list assignment that agrees with `ρ` on the first `n` variables. -/
def restrict (n : Nat) (ρ : Nat → Bool) : List Bool := (List.range n).map ρ

theorem restrict_mem (n : Nat) (ρ : Nat → Bool) : restrict n ρ ∈ allAsg n :=
  (mem_allAsg n _).2 (by simp [restrict])

theorem asg_restrict (n : Nat) (ρ : Nat → Bool) (i : Nat) (hi : i < n) :
    asg (restrict n ρ) i = ρ i := by
  simp [asg, restrict, List.getD_eq_getElem?_getD, hi]

/-- **O2.a Complete finite semantics iff pointwise equivalence.**  For formulas
scoped to `n` variables, equality of the complete truth tables is equivalent to
equality of denotations under *every* assignment. -/
theorem tt_eq_iff_equiv {n : Nat} {e₁ e₂ : Expr} (h₁ : e₁.VarsLt n) (h₂ : e₂.VarsLt n) :
    tt n e₁ = tt n e₂ ↔ Equiv e₁ e₂ := by
  constructor
  · intro h ρ
    have hmem := restrict_mem n ρ
    have hpt : ∀ l ∈ allAsg n, e₁.eval (asg l) = e₂.eval (asg l) :=
      List.map_inj_left.1 h
    have := hpt _ hmem
    rwa [Expr.eval_congr h₁ (asg_restrict n ρ), Expr.eval_congr h₂ (asg_restrict n ρ)] at this
  · intro h
    exact List.map_inj_left.2 (fun l _ => h (asg l))

/-! ### Partial observation and identifiability relative to a hypothesis class -/

section Ident
variable {X Y : Type}

/-- `h` agrees with `g` on every observed point. -/
def AgreeOn (O : List X) (h g : X → Y) : Prop := ∀ x ∈ O, h x = g x

/-- Observations `O` identify the target `g` within the class `H` if every
hypothesis in `H` consistent with `g` on `O` is extensionally equal to `g`. -/
def Identifies (H : List (X → Y)) (O : List X) (g : X → Y) : Prop :=
  ∀ h ∈ H, AgreeOn O h g → ∀ x, h x = g x

/-- **O2.b Identifiability criterion.**  `O` identifies `g` in `H` iff every
hypothesis of `H` that differs from `g` somewhere is separated from `g` by an
observed point. -/
theorem identifies_iff_separates (H : List (X → Y)) (O : List X) (g : X → Y) :
    Identifies H O g ↔ ∀ h ∈ H, (∃ x, h x ≠ g x) → ∃ x ∈ O, h x ≠ g x := by
  constructor
  · intro hid h hH ⟨x, hx⟩
    apply Classical.byContradiction
    intro hno
    apply hx
    apply hid h hH
    intro y hy
    apply Classical.byContradiction
    intro hne
    exact hno ⟨y, hy, hne⟩
  · intro hsep h hH hag x
    apply Classical.byContradiction
    intro hne
    obtain ⟨y, hy, hne'⟩ := hsep h hH ⟨x, hne⟩
    exact hne' (hag y hy)

/-- Complete observation identifies relative to every class. -/
theorem complete_observation_identifies (H : List (X → Y)) (O : List X) (g : X → Y)
    (hO : ∀ x, x ∈ O) : Identifies H O g :=
  fun _ _ hag x => hag x (hO x)

/-- Flip a Boolean hypothesis at one point. -/
def flipAt [DecidableEq X] (g : X → Bool) (x₀ : X) : X → Bool :=
  fun x => if x = x₀ then !(g x) else g x

/-- **O2.c (necessity, counterexample form).**  If the class is rich enough to
contain the target flipped at an unobserved point, the observations do not
identify the target.  In particular, relative to the class of *all* Boolean
functions, only complete observation identifies. -/
theorem unobserved_point_breaks_identification [DecidableEq X]
    (H : List (X → Bool)) (O : List X) (g : X → Bool) (x₀ : X)
    (hx₀ : x₀ ∉ O) (hflip : flipAt g x₀ ∈ H) : ¬ Identifies H O g := by
  intro hid
  have hag : AgreeOn O (flipAt g x₀) g := by
    intro x hx
    have : x ≠ x₀ := fun h => hx₀ (h ▸ hx)
    simp [flipAt, this]
  have := hid _ hflip hag x₀
  simp [flipAt] at this

/-- Identifiability is relative to the class: within the two constant
hypotheses, a single observation identifies the target. -/
theorem constants_identified_by_one_point (x₀ : X) (c : Bool) :
    Identifies [fun _ => false, fun _ => true] [x₀] (fun _ : X => c) := by
  intro h hH hag x
  have := hag x₀ (by simp)
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hH
  rcases hH with rfl | rfl <;> simpa using this

end Ident

end EDI
