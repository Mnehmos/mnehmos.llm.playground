/-
  EDI-M01 obligation 15 — abstraction: universal identities survive well-typed
  substitution.

  Python correspondence: EDI01 `transfer.py` takes collision witnesses found in
  the 2-variable run (`run(2,4,True)`), keeps the strictly size-reducing ones as
  rules over formal variables `0, 1` and constants `2, 3`, and applies them to
  random formulas over `n = 3..6` inputs by pattern matching and substitution
  (constants remapped to `n`, `n+1`).

  Division of labour (the obligation's "discovered vs supplied" distinction):
  * *supplied* (researcher-written, not discovered): the extraction algorithm
    (collision ⇒ candidate rule, keep if strictly smaller), the matcher, the
    rewriter and the 2-variable instantiation;
  * *discovered* (data produced by execution): the concrete identities.  Their
    validity is re-checked here independently (`Certificates.lean`) and their
    universality follows from O2 + the substitution theorem below, not from the
    random transfer tests.
-/
import EDI.O03_Quotient

namespace EDI
open Expr

def Expr.subst (σ : Nat → Expr) : Expr → Expr
  | var i => σ i
  | const b => const b
  | nand a b => nand (a.subst σ) (b.subst σ)

theorem eval_subst (σ : Nat → Expr) (ρ : Nat → Bool) :
    ∀ e : Expr, (e.subst σ).eval ρ = e.eval (fun i => (σ i).eval ρ)
  | var _ => rfl
  | const _ => rfl
  | nand a b => by simp [Expr.subst, eval_subst σ ρ a, eval_subst σ ρ b]

/-- **O15.a** A universal identity survives every substitution. -/
theorem identity_subst {l r : Expr} (h : Equiv l r) (σ : Nat → Expr) :
    Equiv (l.subst σ) (r.subst σ) := by
  intro ρ; rw [eval_subst, eval_subst]; exact h _

/-- Substitution respects typing (scoping): instantiating `k` formal variables
with formulas over `n` inputs yields a formula over `n` inputs. -/
theorem subst_varsLt {k n : Nat} {σ : Nat → Expr} (hσ : ∀ i, i < k → (σ i).VarsLt n) :
    ∀ {e : Expr}, e.VarsLt k → (e.subst σ).VarsLt n
  | var i, h => hσ i h
  | const _, _ => trivial
  | nand _ _, ⟨ha, hb⟩ => ⟨subst_varsLt hσ ha, subst_varsLt hσ hb⟩

/-- Substitution is compositional (substituting equivalent arguments). -/
theorem subst_congr_args {σ τ : Nat → Expr} (h : ∀ i, Equiv (σ i) (τ i)) (e : Expr) :
    Equiv (e.subst σ) (e.subst τ) := by
  intro ρ
  rw [eval_subst, eval_subst]
  congr 1; funext i; exact h i ρ

/-- **O15.b** An identity verified on the complete truth table of its `k`
formal variables is universal, hence survives every well-typed substitution
into formulas over any number of inputs. -/
theorem table_identity_subst {k : Nat} {l r : Expr} (hl : l.VarsLt k) (hr : r.VarsLt k)
    (htab : tt k l = tt k r) (σ : Nat → Expr) : Equiv (l.subst σ) (r.subst σ) :=
  identity_subst ((tt_eq_iff_equiv hl hr).1 htab) σ

/-- **O15.c (counterexample)** An identity checked only on *some* lanes is not
substitution-stable: `x₀ = 1` holds on the lane `x₀ = 1` but fails after
substituting the constant `0`. -/
theorem partial_identity_not_stable :
    (var 0).eval (asg [true]) = (const true).eval (asg [true]) ∧
    ¬ Equiv ((var 0).subst (fun _ => const false)) ((const true).subst (fun _ => const false)) := by
  refine ⟨rfl, fun h => ?_⟩
  have := h (fun _ => false)
  simp [Expr.subst] at this

end EDI
