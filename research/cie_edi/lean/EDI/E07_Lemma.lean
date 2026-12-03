/-
  EDI07 — endogenous proof construction (model theorems).

  Python correspondence: `edi07/edi07.py`.
  * `_learn`: a merge proved by the exhaustive check of `NAND(a, b)` against a candidate
    class `c` is generalized.  The exclusive parts of both cones become the two sides of
    a rule; the cut (frontier) nodes become formal variables `0 … k-1`.
  * `_formal_equal`: the generalization certificate, i.e. equality of the complete
    `2^k`-lane tables of both sides (here `tt k l = tt k r`).
  * When the certificate fails, the cut is deepened through shared nodes, which expands
    them into both sides.
  * `_apply_rules`: the matcher binds formal variables to *class ids* (not to terms),
    consistently across both occurrences.  The instantiated right-hand side is looked up
    through structural hashing.

  The theorems below say why each step is sound or why it is necessary.  They are about
  the model, not the NumPy datapath; the persisted lemma memories are certified
  separately (C7, `E07_Certificates.lean`).
-/
import EDI.O15_Abstraction

namespace EDI
open Expr

/-! ## Instance vs generalization -/

/-- A verified instance does **not** license its naive generalization.  The instance
`NAND(x, NAND(x, x)) = 1` (the sharing of `x` is what makes it true) is a valid identity;
abstracting the two occurrences at a cut as independent variables gives
`NAND(v₀, NAND(v₁, v₁)) = 1`, which is false.  This is why `_learn` re-certifies the
abstraction on its own formal table before storing it (`gen_cut` is the control that
skips this). -/
theorem instance_not_general :
    Equiv (nand (var 0) (nand (var 0) (var 0))) (const true) ∧
    ¬ Equiv (nand (var 0) (nand (var 1) (var 1))) (const true) := by
  refine ⟨fun ρ => by simp only [eval, bnand]; cases ρ 0 <;> rfl, fun h => ?_⟩
  have := h (fun i => i == 0)
  simp [eval, bnand] at this

/-- The instance is recovered from a certified generalization by substituting the frontier.
Hence every *stored* rule also proves the merge it was learned from. -/
theorem general_gives_instance {k : Nat} {l r : Expr} (hl : l.VarsLt k) (hr : r.VarsLt k)
    (htab : tt k l = tt k r) (front : Nat → Expr) : Equiv (l.subst front) (r.subst front) :=
  table_identity_subst hl hr htab front

/-! ## Deepening the cut -/

/-- Deepening the cut through a shared frontier node replaces the variable `i` by that
node's definition over new variables.  Substitution composes, so the deepened rule
instantiates to the same instance. -/
theorem subst_subst (σ τ : Nat → Expr) :
    ∀ e : Expr, (e.subst σ).subst τ = e.subst (fun i => (σ i).subst τ)
  | var _ => rfl
  | const _ => rfl
  | nand a b => by simp [Expr.subst, subst_subst σ τ a, subst_subst σ τ b]

theorem deepen_sound {k : Nat} {l r : Expr} (hl : l.VarsLt k) (hr : r.VarsLt k)
    (htab : tt k l = tt k r) (σ τ : Nat → Expr) :
    Equiv ((l.subst σ).subst τ) ((r.subst σ).subst τ) := by
  rw [subst_subst, subst_subst]; exact table_identity_subst hl hr htab _

/-! ## Proof-directed application (matching on classes) -/

/-- **Class-level rule application.**
* the stored rule `l ≈ r` is a universal identity (C7);
* the node being ingested is equivalent to `l` instantiated with representatives `σ`;
* the machine's class ids are exact, so the bound classes are equivalent to any
  members `τ`.

Then the node is equivalent to `r` instantiated with `τ`.  This is the soundness of
merging on a rule hit without running the exhaustive check. -/
theorem rule_apply_sound {l r e : Expr} (hlr : Equiv l r) {σ τ : Nat → Expr}
    (hmatch : Equiv e (l.subst σ)) (hcls : ∀ i, Equiv (σ i) (τ i)) : Equiv e (r.subst τ) :=
  hmatch.trans ((identity_subst hlr σ).trans (subst_congr_args hcls r))

/-- **Proof-directed verdict.**  If the rule's instantiated right-hand side is the
unresolved signature candidate `c`, then the node may be merged into `c`. -/
theorem rule_resolves_candidate {l r e c : Expr} (hlr : Equiv l r) {σ : Nat → Expr}
    (hmatch : Equiv e (l.subst σ)) (hc : Equiv (r.subst σ) c) : Equiv e c :=
  hmatch.trans ((identity_subst hlr σ).trans hc)

/-! ## The lemma memory invariant -/

/-- All stored rules are universal identities. -/
def MemOK (R : List (Expr × Expr)) : Prop := ∀ p ∈ R, Equiv p.1 p.2

/-- Storing a rule that passes the generalization certificate preserves the invariant. -/
theorem store_preserves {R : List (Expr × Expr)} (h : MemOK R) {k : Nat} {l r : Expr}
    (hl : l.VarsLt k) (hr : r.VarsLt k) (htab : tt k l = tt k r) : MemOK ((l, r) :: R) := by
  intro p hp
  rcases List.mem_cons.1 hp with rfl | hp
  · exact (tt_eq_iff_equiv hl hr).1 htab
  · exact h p hp

/-- Migration (H_init) of a certified memory into another machine, at any `n`, keeps the
invariant: universality does not depend on the number of inputs. -/
theorem migrate_preserves {R R' : List (Expr × Expr)} (h : MemOK R) (hsub : ∀ p ∈ R', p ∈ R) :
    MemOK R' := fun p hp => h p (hsub p hp)

/-- A corrupted memory (one rule whose sides differ somewhere) breaks the invariant, so
any certificate that decides `MemOK` must reject it. -/
theorem corrupt_breaks {R : List (Expr × Expr)} {l r : Expr} (hmem : (l, r) ∈ R)
    (hne : ¬ Equiv l r) : ¬ MemOK R := fun h => hne (h _ hmem)

end EDI
