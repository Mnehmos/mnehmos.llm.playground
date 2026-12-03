/-
  EDI08: model theorems for
  (A) dependency-local refinement with partial signatures (lazy lanes),
  (B) conditional inequality and distinction certificates,
  (C) transactional knowledge admission (migration integrity),
  (D) failure-certificate reuse in an append-only node table,
  (E) the economic ceiling of a fixed equality-lemma repertoire,
  (F) constant-aware patterns,
  (G) reclamation that preserves justification dependencies,
  (H) attempt economics and the log-domain judgment comparator.

  Python correspondence: `edi08/edi08.py`. These are theorems about models; the
  correspondence to the NumPy datapath is checked experimentally (`edi08/run.py`).
-/
import EDI.E07_Lemma
import EDI.E06S_Struct

namespace EDI
open Expr

/-! ## A. Partial signatures (lazy lanes) -/

/-- A partial signature: lane `l` holds `some v` when it is valid. -/
abbrev PSig := Nat → Option Bool

/-- Validity soundness: every valid lane holds the true value of `e` at that lane's point. -/
def SigOK (pt : Nat → Nat → Bool) (e : Expr) (s : PSig) : Prop :=
  ∀ l v, s l = some v → e.eval (pt l) = v

/-- Masked agreement on the first `m` (active) lanes: equal wherever both are valid.
This is the EDI08 candidate test (`_masked_candidates`). -/
def MAgree (m : Nat) (s t : PSig) : Prop :=
  ∀ l, l < m → ∀ u v, s l = some u → t l = some v → u = v

/-- **Masked agreement is necessary for equivalence.** A true equivalent is always a
candidate, whatever lanes are missing. So a new class (no candidate) is never a duplicate
function: functional reduction survives lazy lanes. -/
theorem masked_complete {pt : Nat → Nat → Bool} {e f : Expr} {s t : PSig} (m : Nat)
    (hs : SigOK pt e s) (ht : SigOK pt f t) (hef : Equiv e f) : MAgree m s t := by
  intro l _ u v hu hv
  rw [← hs l u hu, ← ht l v hv]; exact hef _

/-- The new-class decision is sound: if no stored representative is a masked candidate,
the new node is inequivalent to all of them. -/
theorem new_class_sound {pt : Nat → Nat → Bool} {e : Expr} {s : PSig} (m : Nat)
    (reps : List (Expr × PSig)) (hs : SigOK pt e s) (hr : ∀ p ∈ reps, SigOK pt p.1 p.2)
    (hnone : ∀ p ∈ reps, ¬ MAgree m s p.2) : ∀ p ∈ reps, ¬ Equiv e p.1 :=
  fun p hp hq => hnone p hp (masked_complete m hs (hr p hp) hq)

/-- Signatures are total on the first `m` lanes. -/
def Total (m : Nat) (s : PSig) : Prop := ∀ l, l < m → ∃ v, s l = some v

/-- **Exact mode equals eager mode.** On lanes where both signatures are total, masked
agreement is ordinary signature equality. Completing the pending node and the candidate
therefore reproduces the eager decision. -/
theorem magree_total_iff {m : Nat} {s t : PSig} (hs : Total m s) (ht : Total m t) :
    MAgree m s t ↔ ∀ l, l < m → s l = t l := by
  constructor
  · intro h l hl
    obtain ⟨u, hu⟩ := hs l hl; obtain ⟨v, hv⟩ := ht l hl
    rw [hu, hv, h l hl u v hu hv]
  · intro h l hl u v hu hv
    have := h l hl; rw [hu, hv] at this; exact Option.some.inj this

/-- Writing a correct value preserves validity soundness (memo write-back and
refinement write). -/
theorem sigok_update {pt : Nat → Nat → Bool} {e : Expr} {s : PSig} (hs : SigOK pt e s) (l₀ : Nat) :
    SigOK pt e (fun l => if l = l₀ then some (e.eval (pt l₀)) else s l) := by
  intro l v h
  by_cases hl : l = l₀
  · subst hl; simp only [if_pos rfl] at h; exact Option.some.inj h
  · simp only [if_neg hl] at h; exact hs l v h

/-- A new node's lanes are computed only where both children are valid; the result is
sound. -/
theorem sigok_nand {pt : Nat → Nat → Bool} {a b : Expr} {sa sb : PSig}
    (ha : SigOK pt a sa) (hb : SigOK pt b sb) :
    SigOK pt (nand a b) (fun l => match sa l, sb l with
      | some u, some v => some (bnand u v) | _, _ => none) := by
  intro l w h
  cases hu : sa l with
  | none => simp [hu] at h
  | some u =>
    cases hv : sb l with
    | none => simp [hu, hv] at h
    | some v =>
      simp only [hu, hv, Option.some.injEq] at h
      rw [← h, eval_nand, ha l u hu, hb l v hv]

/-- **Dependency-local refinement separates the refuted pair.** Suppose a check found a
point where `e` and `f` differ, and lane `m` of both signatures is written with their
values there (only their cones are touched). Then the pair is no longer a masked
candidate on `m + 1` lanes. No other node's lane needs to be computed for this progress
step. -/
theorem local_refine_separates {pt : Nat → Nat → Bool} {e f : Expr} {s t : PSig} {m : Nat}
    (hd : e.eval (pt m) ≠ f.eval (pt m))
    (hs : s m = some (e.eval (pt m))) (ht : t m = some (f.eval (pt m))) : ¬ MAgree (m + 1) s t :=
  fun h => hd (h m (Nat.lt_succ_self m) _ _ hs ht)

/-! ## B. Conditional inequality -/

/-- **Inequality is not stable under substitution.** `x₀ ≢ x₁`, but substituting `x₀` for
both makes them equal. A reusable distinction therefore needs explicit preconditions. -/
theorem ineq_not_stable :
    ¬ Equiv (var 0) (var 1) ∧ Equiv ((var 0).subst (fun _ => var 0)) ((var 1).subst (fun _ => var 0)) := by
  refine ⟨fun h => ?_, fun _ => rfl⟩
  have := h (fun i => i == 0)
  simp at this

/-- **Conditional inequality under substitution.** A retained distinguishing assignment
`ρ₀` survives a substitution `σ` when some `ρ` realizes `ρ₀` through `σ` on the
variables in scope. This is the precondition a reusable distinction certificate must
carry. -/
theorem cond_ineq_subst {k : Nat} {e f : Expr} {σ : Nat → Expr} {ρ₀ ρ : Nat → Bool}
    (he : e.VarsLt k) (hf : f.VarsLt k) (hd : e.eval ρ₀ ≠ f.eval ρ₀)
    (hreal : ∀ i, i < k → (σ i).eval ρ = ρ₀ i) : ¬ Equiv (e.subst σ) (f.subst σ) := by
  intro h
  have h1 := h ρ
  rw [eval_subst, eval_subst, eval_congr he hreal, eval_congr hf hreal] at h1
  exact hd h1

/-- Flip one input. -/
def flip (ρ : Nat → Bool) (i : Nat) : Nat → Bool := fun j => if j = i then !ρ i else ρ j

/-- **Dependency certificate.** If `e` provably depends on `xᵢ` (two assignments differing
only in `xᵢ` give different values) and `xᵢ` is outside `f`'s structural support, then
`e ≢ f`, and one of the two assignments separates them. -/
theorem dependency_certificate {S : Nat → Bool} {e f : Expr} {ρ : Nat → Bool} {i : Nat}
    (hf : VarsIn S f) (hi : S i = false) (hdep : e.eval ρ ≠ e.eval (flip ρ i)) :
    e.eval ρ ≠ f.eval ρ ∨ e.eval (flip ρ i) ≠ f.eval (flip ρ i) := by
  have hsame : f.eval ρ = f.eval (flip ρ i) := by
    apply eval_supp hf
    intro j hj
    have : j ≠ i := fun h => by subst h; rw [hi] at hj; exact Bool.false_ne_true hj
    simp [flip, this]
  by_cases h1 : e.eval ρ = f.eval ρ
  · right; intro h2; exact hdep (by rw [h1, hsame, h2])
  · left; exact h1

theorem dependency_ineq {S : Nat → Bool} {e f : Expr} {ρ : Nat → Bool} {i : Nat}
    (hf : VarsIn S f) (hi : S i = false) (hdep : e.eval ρ ≠ e.eval (flip ρ i)) : ¬ Equiv e f := by
  intro h
  rcases dependency_certificate hf hi hdep with h1 | h1
  · exact h1 (h _)
  · exact h1 (h _)

/-! ## C. Transactional admission (migration integrity) -/

/-- The receiver's admission test: variable bounds of both sides and equality of their
complete formal tables (`_struct_ok` + `_sem_ok`). -/
def admitOK (p : Nat × Expr × Expr) : Bool :=
  decide (p.2.1.VarsLt p.1) && decide (p.2.2.VarsLt p.1) && (tt p.1 p.2.1 == tt p.1 p.2.2)

theorem admitOK_universal {p : Nat × Expr × Expr} (h : admitOK p = true) (σ : Nat → Expr) :
    Equiv (p.2.1.subst σ) (p.2.2.subst σ) := by
  simp only [admitOK, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact table_identity_subst h.1.1 h.1.2 h.2 σ

/-- **Full endogenous admission.** Whatever the incoming memory contains, every admitted
rule is a universal identity. The receiver needs no external `MemOK`. -/
theorem admit_sound (R : List (Nat × Expr × Expr)) :
    ∀ p ∈ R.filter admitOK, ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  fun p hp σ => admitOK_universal (List.mem_filter.1 hp).2 σ

/-- **Incremental admission (certificate reuse).** An incoming rule identical to one the
receiver has already certified needs no new check. -/
theorem admit_reuse {C : List (Nat × Expr × Expr)} (hC : C.all admitOK = true) {q : Nat × Expr × Expr}
    (hq : q ∈ C) : ∀ σ, Equiv (q.2.1.subst σ) (q.2.2.subst σ) :=
  admitOK_universal (List.all_eq_true.1 hC q hq)

/-- **Lazy admission.** A rule may justify a merge only once its certificate bit is set,
and the bit is set only by a passing check. Every applied rule is universal. -/
theorem lazy_sound (R : List (Nat × Expr × Expr)) (cert : Nat × Expr × Expr → Bool)
    (hcert : ∀ p, cert p = true → admitOK p = true) :
    ∀ p ∈ R, cert p = true → ∀ σ, Equiv (p.2.1.subst σ) (p.2.2.subst σ) :=
  fun p _ hc σ => admitOK_universal (hcert p hc) σ

/-- Illustration of the corruption kind used in the controls (an RHS root redirected to
a formal variable): redirecting the RHS root of `NAND(x₀, x₁) ≈ NAND(x₁, x₀)` to `x₀`
fails `admitOK`.  The actual corrupted memories are covered by certificate C8. -/
theorem admit_rejects_example : admitOK (2, nand (var 0) (var 1), var 0) = false := by decide

/-! ## D. Failure certificates in an append-only table -/

/-- A node table is a list of definitions, read by id with a default. -/
def readT (T : List (Nat × Nat)) (i : Nat) : Nat × Nat := T.getD i (0, 0)

/-- Appending nodes never changes the definition read at an existing id. -/
theorem readT_append (T U : List (Nat × Nat)) {i : Nat} (hi : i < T.length) :
    readT (T ++ U) i = readT T i := by
  simp [readT, List.getD_eq_getElem?_getD, List.getElem?_append_left hi]

/-- **Failure-certificate reuse.** Any analysis that reads the table only at ids
`< T.length` (cones of existing nodes: children have smaller ids) gives the same result
after any append. A failed abstraction attempt on `(a, b, c)` stays failed for as long
as the table is append-only (EDI08 has no reclamation of nodes). -/
theorem analysis_append_stable {β : Type} (F : (Nat → Nat × Nat) → β) (T U : List (Nat × Nat))
    (hF : ∀ r r' : Nat → Nat × Nat, (∀ i, i < T.length → r i = r' i) → F r = F r') :
    F (readT (T ++ U)) = F (readT T) :=
  hF _ _ (fun _ hi => readT_append T U hi)

/-- Without append-only storage the certificate can become wrong: overwriting a node changes
what is read. -/
theorem overwrite_breaks : readT [(1, 1)] 0 ≠ readT [(2, 2)] 0 := by decide

/-! ## E. Economic ceiling of a fixed repertoire -/

/-- **Equality lemmas cannot refute.** If a sound memory resolves `e` to candidate `c`,
then `e ≡ c`. So a check that refutes (`e ≢ c`), and the refinement it triggers, lies
outside the reach of any equality-lemma repertoire, under any selection policy. -/
theorem equality_lemmas_cannot_refute {l r e c : Expr} (hlr : Equiv l r) {σ : Nat → Expr}
    (hmatch : Equiv e (l.subst σ)) (hc : Equiv (r.subst σ) c) (hne : ¬ Equiv e c) : False :=
  hne (rule_resolves_candidate hlr hmatch hc)

/-- **Ceiling (additive cost model).** Suppose an intervention can remove at most the
targeted work `R` of a total `T`, saves `s ≤ R`, and adds overhead `O`. Then its cost is
at least `T - R + O`, and its net saving is at most `R - O`. With `O ≥ R` it can never
pay. -/
theorem ceiling (T R s O : Nat) (hR : R ≤ T) (hs : s ≤ R) : T - R + O ≤ T - s + O := by omega

theorem never_pays (T R s O : Nat) (hs : s ≤ R) (hO : R ≤ O) : T ≤ T - s + O := by omega

/-! ## F. Constant-aware patterns (P7.2) -/

/-- Substitution never touches constants, so a pattern constant matches only the constant
itself; `table_identity_subst` covers rules with constants unchanged. -/
theorem const_subst_fixed (b : Bool) (σ : Nat → Expr) : (const b).subst σ = const b := rfl

/-- The identity behind the EDI07 `instance_only` diagnostic, `NAND(x, NAND(x, x)) ≡ 1`,
is a universal rule once the constant is a pattern constant. -/
theorem const_rule_universal (σ : Nat → Expr) :
    Equiv ((nand (var 0) (nand (var 0) (var 0))).subst σ) ((const true).subst σ) :=
  identity_subst instance_not_general.1 σ

/-! ## G. Reclamation that preserves justification dependencies -/

/-- Rule memory: slot ↦ rule (or empty); justifications: the rule slots that recorded
merges depend on (`n_rule` of `learned_rule` nodes). -/
def JustOK {α : Type} (mem : Nat → Option α) (J : List Nat) : Prop := ∀ j ∈ J, (mem j).isSome

def clearSlot {α : Type} (mem : Nat → Option α) (v : Nat) : Nat → Option α :=
  fun j => if j = v then none else mem j

/-- **Reclamation is safe exactly for unreferenced victims.** Clearing a slot that no
justification references keeps every justification's rule present. -/
theorem rule_reclaim_preserves {α : Type} {mem : Nat → Option α} {J : List Nat} (h : JustOK mem J)
    {v : Nat} (hv : v ∉ J) : JustOK (clearSlot mem v) J := by
  intro j hj
  have hne : j ≠ v := fun e => hv (e ▸ hj)
  simp only [clearSlot, hne, if_false]
  exact h j hj

/-- …and clearing a referenced slot breaks a justification. -/
theorem reclaim_referenced_breaks {α : Type} (mem : Nat → Option α) {J : List Nat} {v : Nat}
    (hv : v ∈ J) : ¬ JustOK (clearSlot mem v) J := by
  intro h
  have := h v hv
  simp [clearSlot] at this

/-! ## H. Economics of attempting a repertoire -/

/-- **Attempt threshold.** Over `N` decisions of which `h` would be resolved by a rule,
attempting every time costs `N·a + (N−h)·c` (every attempt, plus the checks that are still
needed); never attempting costs `N·c`.  Attempting is strictly cheaper iff `N·a < h·c`. -/
theorem attempt_pays_iff (N h a c : Nat) (hh : h ≤ N) :
    N * a + (N - h) * c < N * c ↔ N * a < h * c := by
  have e : N * c = (N - h) * c + h * c := by
    rw [← Nat.add_mul, Nat.sub_add_cancel hh]
  rw [e, Nat.add_comm (N * a), Nat.add_lt_add_iff_left]

/-- **Log-domain comparator is conservative.** The machine's judgment compares sums of
priority-encoder outputs (`msb`).  With exponents bracketing the quantities
(`2^m ≤ x < 2^(m+1)`), a margin of 2 in exponent sums proves the product inequality: an
"attempt" verdict at margin ≥ 2 is never a false positive of the cost comparison. -/
theorem log_compare_sound {a b c d ma mb mc md : Nat} (ha : 2 ^ ma ≤ a) (hb : 2 ^ mb ≤ b)
    (hc : c < 2 ^ (mc + 1)) (hd : d < 2 ^ (md + 1)) (h : mc + md + 2 ≤ ma + mb) : c * d < a * b := by
  have h1 : c * d < 2 ^ (mc + 1) * 2 ^ (md + 1) :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_left c (Nat.le_of_lt hd))
      (Nat.mul_lt_mul_of_pos_right hc (Nat.pow_pos (by decide)))
  have h2 : 2 ^ (mc + 1) * 2 ^ (md + 1) ≤ 2 ^ ma * 2 ^ mb := by
    rw [← Nat.pow_add, ← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  exact Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le h1 h2) (Nat.mul_le_mul ha hb)

end EDI
