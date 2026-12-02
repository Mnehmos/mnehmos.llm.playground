/-
  EDI-M01 obligation 9 — adaptive judgment: uniform ε-accurate value estimates
  give at most 2ε regret for the greedy choice over a finite action set that
  includes abstention.

  Scope: this is a statement about *any* estimator meeting a uniform error
  bound.  Whether a learned value estimator meets such a bound is an empirical
  question and remains open (no EDI checkpoint contains a learned estimator).
-/
namespace EDI

/-- Greedy choice: keep the incumbent unless a later action is strictly better
(ties keep the earlier action — abstention first means abstain on ties). -/
def argmaxL {α : Type} (f : α → Int) : α → List α → α
  | best, [] => best
  | best, a :: as => argmaxL f (if f best < f a then a else best) as

theorem argmax_mem {α : Type} (f : α → Int) : ∀ (b : α) (l : List α), argmaxL f b l ∈ b :: l
  | b, [] => by simp [argmaxL]
  | b, a :: as => by
    simp only [argmaxL]
    have := argmax_mem f (if f b < f a then a else b) as
    by_cases h : f b < f a
    · rw [if_pos h] at this ⊢
      rcases List.mem_cons.1 this with h1 | h1
      · rw [h1]; simp
      · simp [h1]
    · rw [if_neg h] at this ⊢
      rcases List.mem_cons.1 this with h1 | h1
      · rw [h1]; simp
      · simp [h1]

theorem argmax_ge {α : Type} (f : α → Int) : ∀ (b : α) (l : List α),
    ∀ a ∈ b :: l, f a ≤ f (argmaxL f b l)
  | b, [], a, ha => by simp at ha; subst ha; simp [argmaxL]
  | b, x :: xs, a, ha => by
    simp only [argmaxL]
    have ih := argmax_ge f (if f b < f x then x else b) xs
    have hb : f b ≤ f (if f b < f x then x else b) := by split <;> omega
    have hx : f x ≤ f (if f b < f x then x else b) := by split <;> omega
    rcases List.mem_cons.1 ha with rfl | ha
    · exact Int.le_trans hb (ih _ (by simp))
    · rcases List.mem_cons.1 ha with rfl | ha
      · exact Int.le_trans hx (ih _ (by simp))
      · exact ih a (by simp [ha])

/-- **O9.a 2ε regret.**  If every action's estimate is within `ε` of its true
value, the greedy action's true value is within `2ε` of every action's,
including abstention. -/
theorem regret_two_eps {α : Type} (V Vhat : α → Int) (ε : Int) (abstain : α) (acts : List α)
    (herr : ∀ a ∈ abstain :: acts, Vhat a - ε ≤ V a ∧ V a ≤ Vhat a + ε) :
    ∀ a ∈ abstain :: acts, V a - V (argmaxL Vhat abstain acts) ≤ 2 * ε := by
  intro a ha
  have hc := argmax_mem Vhat abstain acts
  have h1 := herr a ha
  have h2 := herr _ hc
  have h3 := argmax_ge Vhat abstain acts a ha
  omega

/-- Abstention safety: the greedy choice is never more than `2ε` worse than
abstaining; and a non-abstaining choice whose estimated margin over abstention
exceeds `2ε` is truly better than abstaining. -/
theorem abstention_safety {α : Type} (V Vhat : α → Int) (ε : Int) (abstain : α) (acts : List α)
    (herr : ∀ a ∈ abstain :: acts, Vhat a - ε ≤ V a ∧ V a ≤ Vhat a + ε) :
    V abstain - 2 * ε ≤ V (argmaxL Vhat abstain acts) ∧
    ∀ a ∈ abstain :: acts, Vhat a - Vhat abstain > 2 * ε → V a > V abstain := by
  refine ⟨by have := regret_two_eps V Vhat ε abstain acts herr abstain (by simp); omega, ?_⟩
  intro a ha hm
  have h1 := herr a ha
  have h2 := herr abstain (by simp)
  omega

/-- **O9.b (counterexample)** Without a *uniform* bound the guarantee fails:
abstention is estimated exactly, one action is overestimated by 101, and the
greedy choice incurs regret 100 although the error on abstention is 0. -/
theorem nonuniform_error_unbounded_regret :
    let V : Bool → Int := fun a => if a then -100 else 0
    let Vhat : Bool → Int := fun a => if a then 1 else 0
    argmaxL Vhat false [true] = true ∧ V false - V (argmaxL Vhat false [true]) = 100 := by
  decide

end EDI
