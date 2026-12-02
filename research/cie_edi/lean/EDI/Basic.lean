/-
  CIE-EDI Lean 4 formalization — shared definitions.

  `Expr` is the EDI01/EDI02 formula language: variables, the two constants and
  the single shared NAND cell.  In the Python source (EDI01 `run.py`) leaves are
  integers `0..n-1` (inputs) and `n`, `n+1` (constants 0 and 1); internal nodes
  are pairs `(a, b)` meaning `NAND(a, b)`.  `size` is the EDI01 `size` function
  (number of NAND cells in the tree, leaves cost 0).
-/
namespace EDI

/-- Boolean NAND, the semantic content of the shared threshold cell. -/
@[inline] def bnand (x y : Bool) : Bool := !(x && y)

inductive Expr where
  | var (i : Nat)
  | const (b : Bool)
  | nand (a b : Expr)
  deriving DecidableEq, Repr, Inhabited

namespace Expr

/-- Denotational semantics under an assignment `ρ`. -/
def eval : Expr → (Nat → Bool) → Bool
  | var i, ρ => ρ i
  | const b, _ => b
  | nand a b, ρ => bnand (a.eval ρ) (b.eval ρ)

/-- Tree cost: number of NAND cells (EDI01 `size`). -/
def size : Expr → Nat
  | var _ => 0
  | const _ => 0
  | nand a b => a.size + b.size + 1

/-- All variables are `< n` (well-scopedness / typing for the one-sorted language). -/
def VarsLt (n : Nat) : Expr → Prop
  | var i => i < n
  | const _ => True
  | nand a b => a.VarsLt n ∧ b.VarsLt n

instance decVarsLt (n : Nat) : (e : Expr) → Decidable (e.VarsLt n)
  | var i => inferInstanceAs (Decidable (i < n))
  | const _ => inferInstanceAs (Decidable True)
  | nand a b =>
    have := decVarsLt n a
    have := decVarsLt n b
    inferInstanceAs (Decidable (_ ∧ _))

theorem VarsLt.mono {n m : Nat} (h : n ≤ m) : ∀ {e : Expr}, e.VarsLt n → e.VarsLt m
  | var _, hv => Nat.lt_of_lt_of_le hv h
  | const _, _ => trivial
  | nand _ _, ⟨ha, hb⟩ => ⟨VarsLt.mono h ha, VarsLt.mono h hb⟩

/-- Evaluation only reads variables below the scope bound. -/
theorem eval_congr {n : Nat} : ∀ {e : Expr}, e.VarsLt n →
    ∀ {ρ σ : Nat → Bool}, (∀ i, i < n → ρ i = σ i) → e.eval ρ = e.eval σ
  | var i, hv, _, _, h => h i hv
  | const _, _, _, _, _ => rfl
  | nand _ _, ⟨ha, hb⟩, _, _, h => by
      simp only [eval, eval_congr ha h, eval_congr hb h]

/-- Derived gates, exactly as composed from NAND in EDI01/EDI02. -/
def not (a : Expr) : Expr := nand a a
def and (a b : Expr) : Expr := not (nand a b)
def or (a b : Expr) : Expr := nand (not a) (not b)

@[simp] theorem eval_var (i : Nat) (ρ : Nat → Bool) : (var i).eval ρ = ρ i := rfl
@[simp] theorem eval_const (b : Bool) (ρ : Nat → Bool) : (const b).eval ρ = b := rfl
@[simp] theorem eval_nand (a b : Expr) (ρ : Nat → Bool) :
    (nand a b).eval ρ = bnand (a.eval ρ) (b.eval ρ) := rfl
@[simp] theorem eval_not (a : Expr) (ρ) : (not a).eval ρ = !(a.eval ρ) := by
  simp [not, bnand]
@[simp] theorem eval_and (a b : Expr) (ρ) : (and a b).eval ρ = (a.eval ρ && b.eval ρ) := by
  simp [and, bnand]
@[simp] theorem eval_or (a b : Expr) (ρ) : (or a b).eval ρ = (a.eval ρ || b.eval ρ) := by
  simp [or, bnand]

end Expr

/-- Semantic equivalence: equal denotation under every assignment. -/
def Equiv (e₁ e₂ : Expr) : Prop := ∀ ρ, e₁.eval ρ = e₂.eval ρ

theorem Equiv.refl (e : Expr) : Equiv e e := fun _ => rfl
theorem Equiv.symm {a b : Expr} (h : Equiv a b) : Equiv b a := fun ρ => (h ρ).symm
theorem Equiv.trans {a b c : Expr} (h₁ : Equiv a b) (h₂ : Equiv b c) : Equiv a c :=
  fun ρ => (h₁ ρ).trans (h₂ ρ)

/-- Point update of an assignment. -/
def upd (ρ : Nat → Bool) (k : Nat) (v : Bool) : Nat → Bool :=
  fun i => if i = k then v else ρ i

/-- `f` depends only on the variables `< n`. -/
def DependsOnlyOn (n : Nat) (f : (Nat → Bool) → Bool) : Prop :=
  ∀ ρ σ : Nat → Bool, (∀ i, i < n → ρ i = σ i) → f ρ = f σ

end EDI
