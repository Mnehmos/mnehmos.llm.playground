/-
  EDI-M01 obligation 11 — an equational proof calculus over pure typed
  contexts, its soundness, the EDI01 rewrite engine, and EDI04 local
  certificates with their scope.
-/
import EDI.O15_Abstraction

namespace EDI
open Expr

/-- Equational derivations from a list of axioms (rule pairs). -/
inductive Deriv (Ax : List (Expr × Expr)) : Expr → Expr → Prop
  | refl (e : Expr) : Deriv Ax e e
  | symm {a b : Expr} : Deriv Ax a b → Deriv Ax b a
  | trans {a b c : Expr} : Deriv Ax a b → Deriv Ax b c → Deriv Ax a c
  | congr {a a' b b' : Expr} : Deriv Ax a a' → Deriv Ax b b' → Deriv Ax (nand a b) (nand a' b')
  | ax {l r : Expr} (σ : Nat → Expr) : (l, r) ∈ Ax → Deriv Ax (l.subst σ) (r.subst σ)
  | subst {a b : Expr} (σ : Nat → Expr) : Deriv Ax a b → Deriv Ax (a.subst σ) (b.subst σ)

/-- **O11.a Soundness.**  If every axiom is a valid identity, every derivable
equation is a valid identity (refl, symm, trans, congruence, axiom instances
and substitution are all sound). -/
theorem deriv_sound {Ax : List (Expr × Expr)} (hAx : ∀ p ∈ Ax, Equiv p.1 p.2) :
    ∀ {a b : Expr}, Deriv Ax a b → Equiv a b := by
  intro a b d
  induction d with
  | refl e => exact Equiv.refl e
  | symm _ ih => exact ih.symm
  | trans _ _ ih₁ ih₂ => exact ih₁.trans ih₂
  | congr _ _ ih₁ ih₂ => exact equiv_nand ih₁ ih₂
  | ax σ h => exact identity_subst (hAx _ h) σ
  | subst σ _ ih => exact identity_subst ih σ

/-- Derived rule: replacement in any pure one-hole context. -/
theorem deriv_ctx {Ax : List (Expr × Expr)} (C : Ctx) {a b : Expr} (h : Deriv Ax a b) :
    Deriv Ax (C.fill a) (C.fill b) := by
  induction C with
  | hole => exact h
  | left c r ih => exact Deriv.congr ih (Deriv.refl r)
  | right l c ih => exact Deriv.congr (Deriv.refl l) ih

/-! ### The EDI01 rewrite engine -/

/-- Partial substitution being built by matching. -/
abbrev PSub := Nat → Option Expr

def PSub.set (m : PSub) (i : Nat) (e : Expr) : PSub := fun j => if j = i then some e else m j

/-- EDI01 `match`: formal variables bind (non-linear occurrences must be
syntactically equal); constants must match exactly. -/
def matchP : Expr → Expr → PSub → Option PSub
  | var i, e, m =>
    match m i with
    | none => some (m.set i e)
    | some e' => if e' = e then some m else none
  | const b, e, m => if e = const b then some m else none
  | nand p q, nand e f, m =>
    match matchP p e m with
    | some m' => matchP q f m'
    | none => none
  | nand _ _, _, _ => none

def PSub.Extends (m m' : PSub) : Prop := ∀ i x, m i = some x → m' i = some x

theorem matchP_sound : ∀ (p e : Expr) (m m' : PSub), matchP p e m = some m' →
    m.Extends m' ∧ ∀ σ : Nat → Expr, (∀ i x, m' i = some x → σ i = x) → p.subst σ = e
  | var i, e, m, m', h => by
    simp only [matchP] at h
    split at h
    · next hm =>
      cases h
      refine ⟨fun j x hj => ?_, fun σ hσ => hσ i e (by simp [PSub.set])⟩
      simp only [PSub.set]; split
      · next hji => subst hji; rw [hm] at hj; contradiction
      · exact hj
    · next e' hm =>
      split at h
      · next heq => cases h; exact ⟨fun _ _ h => h, fun σ hσ => by rw [← heq]; exact hσ i e' hm⟩
      · contradiction
  | const b, e, m, m', h => by
    simp only [matchP] at h
    split at h
    · next heq => cases h; exact ⟨fun _ _ h => h, fun _ _ => heq.symm⟩
    · contradiction
  | nand p q, nand e f, m, m', h => by
    simp only [matchP] at h
    split at h
    · next m₁ h₁ =>
      obtain ⟨ext₁, sub₁⟩ := matchP_sound p e m m₁ h₁
      obtain ⟨ext₂, sub₂⟩ := matchP_sound q f m₁ m' h
      refine ⟨fun i x hx => ext₂ i x (ext₁ i x hx), fun σ hσ => ?_⟩
      simp only [Expr.subst]
      rw [sub₁ σ (fun i x hx => hσ i x (ext₂ i x hx)), sub₂ σ hσ]
    · contradiction
  | nand _ _, var _, _, _, h => by simp [matchP] at h
  | nand _ _, const _, _, _, h => by simp [matchP] at h

/-- Total substitution read off a match (unbound formal variables map to
themselves; EDI01 additionally refuses rules whose right side has unbound
variables, which only matters for scoping, not for soundness). -/
def PSub.toSubst (m : PSub) : Nat → Expr := fun i => (m i).getD (var i)

/-- Try the rules in order; return the first strictly size-reducing instance. -/
def tryRules : List (Expr × Expr) → Expr → Option Expr
  | [], _ => none
  | (l, r) :: rs, e =>
    match matchP l e (fun _ => none) with
    | some m =>
      let z := r.subst m.toSubst
      if z.size < e.size then some z else tryRules rs e
    | none => tryRules rs e

/-- EDI01 `rewrite`: rewrite children first, then apply the first reducing rule
and rewrite the result again (fuel-bounded; Python recursion terminates because
each rule application strictly reduces size). -/
def rewriteF (rules : List (Expr × Expr)) : Nat → Expr → Expr
  | 0, e => e
  | _+1, var i => var i
  | _+1, const b => const b
  | f+1, nand a b =>
    let e' := nand (rewriteF rules f a) (rewriteF rules f b)
    match tryRules rules e' with
    | some z => rewriteF rules f z
    | none => e'

theorem tryRules_sound {rules : List (Expr × Expr)} (hR : ∀ p ∈ rules, Equiv p.1 p.2) :
    ∀ {e z : Expr}, tryRules rules e = some z → Equiv z e ∧ z.size < e.size := by
  induction rules with
  | nil => intro e z h; simp [tryRules] at h
  | cons p rs ih =>
    intro e z h
    obtain ⟨l, r⟩ := p
    simp only [tryRules] at h
    split at h
    · next m hm =>
      split at h
      · next hlt =>
        cases h
        have hsub := (matchP_sound l e _ m hm).2 m.toSubst
          (fun i x hx => by simp [PSub.toSubst, hx])
        refine ⟨?_, hlt⟩
        rw [← hsub]
        exact (identity_subst (hR (l, r) (by simp)) _).symm
      · exact ih (fun q hq => hR q (by simp [hq])) h
    · exact ih (fun q hq => hR q (by simp [hq])) h

/-- **O11.b Rewrite soundness.**  With valid rules, the EDI01 rewriter returns
an equivalent formula of no greater size, for any fuel and any input width. -/
theorem rewrite_sound {rules : List (Expr × Expr)} (hR : ∀ p ∈ rules, Equiv p.1 p.2) :
    ∀ (f : Nat) (e : Expr), Equiv (rewriteF rules f e) e ∧ (rewriteF rules f e).size ≤ e.size := by
  intro f
  induction f with
  | zero => intro e; exact ⟨Equiv.refl e, Nat.le_refl _⟩
  | succ f ih =>
    intro e
    cases e with
    | var i => exact ⟨Equiv.refl _, Nat.le_refl _⟩
    | const b => exact ⟨Equiv.refl _, Nat.le_refl _⟩
    | nand a b =>
      obtain ⟨ea, sa⟩ := ih a
      obtain ⟨eb, sb⟩ := ih b
      have he' : Equiv (nand (rewriteF rules f a) (rewriteF rules f b)) (nand a b) := equiv_nand ea eb
      simp only [rewriteF]
      split
      · next z hz =>
        obtain ⟨hzeq, hzs⟩ := tryRules_sound hR hz
        obtain ⟨ez, sz⟩ := ih z
        refine ⟨ez.trans (hzeq.trans he'), ?_⟩
        simp only [size] at hzs ⊢; omega
      · exact ⟨he', by simp only [size]; omega⟩

/-! ### EDI04 local certificates and their scope -/

/-- **O11.c EDI04 local certificate.**  For a two-input predicate module,
agreement of two wires on the four local assignments (exactly what EDI04's
neural `eq(v, target)` over 4 lanes checks) is the complete 2-variable truth
table; hence the wires are equivalent as functions, and replacing one by the
other inside *any* caller — any formula in which the module's output is
substituted for a formal variable, with arbitrary argument formulas — preserves
the caller's semantics. -/
theorem local_certificate_global {w w' : Expr} (hw : w.VarsLt 2) (hw' : w'.VarsLt 2)
    (hcert : tt 2 w = tt 2 w') (args : Nat → Expr) (Q : Expr) (slot : Nat) :
    Equiv (Q.subst (fun i => if i = slot then w.subst args else var i))
          (Q.subst (fun i => if i = slot then w'.subst args else var i)) := by
  have hmod := table_identity_subst hw hw' hcert args
  apply subst_congr_args
  intro i
  split
  · exact hmod
  · exact Equiv.refl _

/-- **O11.d (scope counterexample)** A certificate checked on fewer than all
four local assignments does not license replacement: `x₀ ∧ x₁` (as
`NOT(NAND(x₀,x₁))`) and `x₀` agree on the three lanes other than
`(x₀,x₁) = (1,0)`, yet are not equivalent. -/
theorem partial_local_certificate_unsound :
    (∀ l ∈ [[false, false], [false, true], [true, true]],
        (Expr.and (var 0) (var 1)).eval (asg l) = (var 0).eval (asg l)) ∧
    ¬ Equiv (Expr.and (var 0) (var 1)) (var 0) := by
  refine ⟨by decide, fun h => ?_⟩
  have := h (asg [true, false])
  simp [asg] at this

end EDI
