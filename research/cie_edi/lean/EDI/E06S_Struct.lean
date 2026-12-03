/-
  EDI06S — structural, dependency, observational and proof geometry.

  The EDI06S machine identifies a node by its slot id. The node's executable
  definition is `NAND(child a, child b)` over class ids, not a truth table. It decides
  equivalence by the following routes.

  **Proof rules and structural hashing** (§A). These are local identities and
  congruence. They are valid for all assignments, so they need no observation.

  **Signatures** (§C). These are values at the active observation points.
  * A differing lane *refutes* equivalence (`sig_refutes`).
  * Agreement on any set of points that misses an assignment does **not** establish
    equivalence (`sig_insufficient`). The witness is a single-point (minterm)
    difference, which is exactly the near-collision workload family F3.
  * Agreement is sufficient only when the points cover every assignment
    (`complete_sufficient`). That is the `full` policy, or `selective` once all 2^n
    points are active.

  **Support-reduced exhaustive checks** (§B). Two expressions whose variables lie in
  a structural support `S` are equivalent iff they agree on every assignment that is
  zero outside `S` (`support_sufficient`).
  * Dropping the candidate's support from `S` is unsound (`support_cut_unsound`).
    That is the machine's `support_cut` negative control.

  **Class invariant** (§D). Functional reduction, with retained alternatives, makes
  class identity exact: two nodes compute the same function iff they have the same
  class id (`fr_exact`).
  * Every machine write preserves it:
    * new class: `addNew_preserves`, justified by a signature refutation against
      every representative;
    * retained member: `addMember_preserves`, justified by a rule, structural
      hashing, a check or complete observation.
  * Pairwise signature-distinct representatives imply functional reduction
    (`sigDistinct_reduced`) and a unique candidate (`unique_candidate`).
  * Counterexample refinement separates the refuted pair and keeps every earlier
    separation (`refine_separates`, `refine_keeps`).

  These results concern models. The correspondence with the NumPy machine is audited
  experimentally (`edi06s/run.py`, `audit`); it is not proved.
-/
import EDI.Basic

namespace EDI
open Expr

/-! ## §A  Local proof rules and congruence (no observation needed) -/

theorem rule_comm (a b : Expr) : Equiv (nand a b) (nand b a) := by
  intro ρ; simp [bnand, Bool.and_comm]

theorem rule_zero (x : Expr) : Equiv (nand x (const false)) (const true) := by
  intro ρ; simp [bnand]

theorem rule_one_one : Equiv (nand (const true) (const true)) (const false) := by
  intro ρ; simp [bnand]

theorem rule_one (x : Expr) : Equiv (nand x (const true)) (nand x x) := by
  intro ρ; simp [bnand]

theorem rule_dneg (y : Expr) : Equiv (nand (nand y y) (nand y y)) y := by
  intro ρ; cases h : y.eval ρ <;> simp [bnand, h]

theorem rule_comp (x : Expr) : Equiv (nand x (nand x x)) (const true) := by
  intro ρ; cases h : x.eval ρ <;> simp [bnand, h]

/-- Structural hashing / congruence: nodes with equivalent children are equivalent.
With children replaced by class representatives, an equal child pair is a proof. -/
theorem strash_congr {a a' b b' : Expr} (ha : Equiv a a') (hb : Equiv b b') :
    Equiv (nand a b) (nand a' b') := by
  intro ρ; simp [ha ρ, hb ρ]

/-! ## §B  Structural support and support-reduced exhaustive checks -/

/-- All variables of `e` satisfy `S` (the machine's `n_supp` register is the union of
the children's supports, so it satisfies this by construction). -/
def VarsIn (S : Nat → Bool) : Expr → Prop
  | var i => S i = true
  | const _ => True
  | nand a b => VarsIn S a ∧ VarsIn S b

theorem VarsIn.mono {S T : Nat → Bool} (h : ∀ i, S i = true → T i = true) :
    ∀ {e : Expr}, VarsIn S e → VarsIn T e
  | var i, hv => h i hv
  | const _, _ => trivial
  | nand _ _, ⟨ha, hb⟩ => ⟨VarsIn.mono h ha, VarsIn.mono h hb⟩

/-- Evaluation reads only the structural support. -/
theorem eval_supp {S : Nat → Bool} : ∀ {e : Expr}, VarsIn S e →
    ∀ {ρ σ : Nat → Bool}, (∀ i, S i = true → ρ i = σ i) → e.eval ρ = e.eval σ
  | var i, hv, _, _, h => h i hv
  | const _, _, _, _, _ => rfl
  | nand _ _, ⟨ha, hb⟩, _, _, h => by simp only [eval, eval_supp ha h, eval_supp hb h]

/-- The assignment `ρ` restricted to `S` (zero elsewhere): the check's lane wiring. -/
def restrictTo (S : Nat → Bool) (ρ : Nat → Bool) : Nat → Bool := fun i => S i && ρ i

/-- **Support sufficiency.** Agreement on the 2^|S| assignments that are zero outside the
joint support `S` proves equivalence. -/
theorem support_sufficient {S : Nat → Bool} {e₁ e₂ : Expr} (h₁ : VarsIn S e₁) (h₂ : VarsIn S e₂)
    (hag : ∀ ρ, (∀ i, S i = false → ρ i = false) → e₁.eval ρ = e₂.eval ρ) : Equiv e₁ e₂ := by
  intro ρ
  have hr : ∀ i, S i = true → ρ i = restrictTo S ρ i := by intro i hi; simp [restrictTo, hi]
  rw [eval_supp h₁ hr, eval_supp h₂ hr]
  apply hag
  intro i hi; simp [restrictTo, hi]

/-- The joint support is needed: checking only the *new* node's support can accept a
non-equivalence (the `support_cut` control: g = x₀x₁ ∨ x₁x₃ against f = x₀x₁). -/
theorem support_cut_unsound :
    ∃ (S : Nat → Bool) (f g : Expr), VarsIn S f ∧ ¬ VarsIn S g ∧
      (∀ ρ, (∀ i, S i = false → ρ i = false) → f.eval ρ = g.eval ρ) ∧ ¬ Equiv f g := by
  refine ⟨fun i => i == 0 || i == 1, and (var 0) (var 1),
    or (and (var 0) (var 1)) (and (var 1) (var 3)), ?_, ?_, ?_, ?_⟩
  · simp [VarsIn, Expr.and, Expr.not]
  · intro h; simp [VarsIn, Expr.or, Expr.and, Expr.not] at h
  · intro ρ hz
    have h3 : ρ 3 = false := hz 3 rfl
    simp [h3]
  · intro h
    have := h (fun i => i == 1 || i == 3)
    simp at this

/-! ## §C  Observation: refutation, insufficiency, completeness -/

/-- Agreement at every observation point. -/
def SigEq (P : List (Nat → Bool)) (e₁ e₂ : Expr) : Prop := ∀ p, p ∈ P → e₁.eval p = e₂.eval p

/-- **Refutation soundness.** A differing signature lane proves the functions differ. -/
theorem sig_refutes {P : List (Nat → Bool)} {e₁ e₂ : Expr} (h : ¬ SigEq P e₁ e₂) : ¬ Equiv e₁ e₂ :=
  fun he => h (fun p _ => he p)

/-- Literal and minterm of an assignment `q` on the first `k` variables. -/
def lit (q : Nat → Bool) (i : Nat) : Expr := if q i then var i else Expr.not (var i)

def minterm (q : Nat → Bool) : Nat → Expr
  | 0 => const true
  | k + 1 => Expr.and (minterm q k) (lit q k)

theorem eval_lit (q ρ : Nat → Bool) (i : Nat) : (lit q i).eval ρ = (ρ i == q i) := by
  unfold lit; cases hq : q i <;> cases hρ : ρ i <;> simp [hρ]

theorem eval_minterm (q ρ : Nat → Bool) : ∀ k, (minterm q k).eval ρ = true ↔ ∀ i, i < k → ρ i = q i
  | 0 => by simp [minterm]
  | k + 1 => by
      simp only [minterm, eval_and, Bool.and_eq_true, eval_minterm q ρ k, eval_lit, beq_iff_eq]
      constructor
      · rintro ⟨h, hk⟩ i hi
        rcases Nat.lt_succ_iff_lt_or_eq.mp hi with hi | rfl
        · exact h i hi
        · exact hk
      · intro h; exact ⟨fun i hi => h i (Nat.lt_succ_of_lt hi), h k (Nat.lt_succ_self k)⟩

theorem minterm_varsLt (q : Nat → Bool) : ∀ k, (minterm q k).VarsLt k
  | 0 => trivial
  | k + 1 => by
      have hm := VarsLt.mono (Nat.le_succ k) (minterm_varsLt q k)
      have hl : (lit q k).VarsLt (k + 1) := by
        unfold lit; split <;> simp [VarsLt, Expr.not]
      simp only [minterm, Expr.and, Expr.not, VarsLt]
      exact ⟨⟨hm, hl⟩, ⟨hm, hl⟩⟩

/-- **Signature insufficiency.** If the observation points miss some assignment `q` (on
the first `n` variables), then a single-point difference is invisible: `0` and the
minterm of `q` agree on every point but are not equivalent. -/
theorem sig_insufficient (n : Nat) (P : List (Nat → Bool)) (q : Nat → Bool)
    (hq : ∀ p, p ∈ P → ¬ ∀ i, i < n → p i = q i) :
    SigEq P (const false) (minterm q n) ∧ ¬ Equiv (const false) (minterm q n) := by
  constructor
  · intro p hp
    have : (minterm q n).eval p ≠ true := fun h => hq p hp ((eval_minterm q p n).mp h)
    simpa using (Bool.eq_false_iff.mpr this).symm
  · intro h
    have := (eval_minterm q q n).mpr (fun _ _ => rfl)
    rw [← h q] at this; simp at this

/-- **Complete observation is sufficient.** If the points cover every assignment on the
first `n` variables, signature agreement of well-scoped expressions is equivalence. -/
theorem complete_sufficient (n : Nat) (P : List (Nat → Bool))
    (hcov : ∀ ρ : Nat → Bool, ∃ p, p ∈ P ∧ ∀ i, i < n → p i = ρ i)
    {e₁ e₂ : Expr} (h₁ : e₁.VarsLt n) (h₂ : e₂.VarsLt n) : SigEq P e₁ e₂ ↔ Equiv e₁ e₂ := by
  constructor
  · intro hs ρ
    obtain ⟨p, hp, hpρ⟩ := hcov ρ
    rw [← eval_congr h₁ hpρ, ← eval_congr h₂ hpρ]; exact hs p hp
  · intro he p _; exact he p

/-! ## §D  Class invariant: functional reduction with retained alternatives -/

/-- Abstract node table: node functions, class ids, representative bits, valid nodes. -/
structure NTab where
  nodes : List Nat
  fn : Nat → (Nat → Bool) → Bool
  rep : Nat → Nat
  isRep : Nat → Bool

def FEq (f g : (Nat → Bool) → Bool) : Prop := ∀ ρ, f ρ = g ρ

/-- Functional reduction:
* every node's class id is a valid representative computing the same function;
* distinct representatives compute distinct functions. -/
structure FR (t : NTab) : Prop where
  rep_mem : ∀ i, i ∈ t.nodes → t.rep i ∈ t.nodes
  rep_isRep : ∀ i, i ∈ t.nodes → t.isRep (t.rep i) = true
  rep_fn : ∀ i, i ∈ t.nodes → FEq (t.fn i) (t.fn (t.rep i))
  reduced : ∀ r s, r ∈ t.nodes → s ∈ t.nodes → t.isRep r = true → t.isRep s = true →
    FEq (t.fn r) (t.fn s) → r = s

/-- **Exact class identity.** Under functional reduction, two nodes compute the same
function iff they carry the same class id. -/
theorem fr_exact {t : NTab} (h : FR t) {i j : Nat} (hi : i ∈ t.nodes) (hj : j ∈ t.nodes) :
    FEq (t.fn i) (t.fn j) ↔ t.rep i = t.rep j := by
  constructor
  · intro he
    apply h.reduced _ _ (h.rep_mem i hi) (h.rep_mem j hj) (h.rep_isRep i hi) (h.rep_isRep j hj)
    intro ρ; rw [← h.rep_fn i hi ρ, ← h.rep_fn j hj ρ]; exact he ρ
  · intro hr ρ; rw [h.rep_fn i hi ρ, h.rep_fn j hj ρ, hr]

/-- Pairwise signature-distinct representatives are functionally reduced. -/
theorem sigDistinct_reduced {t : NTab} (P : List (Nat → Bool))
    (hd : ∀ r s, r ∈ t.nodes → s ∈ t.nodes → t.isRep r = true → t.isRep s = true → r ≠ s →
      ∃ p, p ∈ P ∧ t.fn r p ≠ t.fn s p) :
    ∀ r s, r ∈ t.nodes → s ∈ t.nodes → t.isRep r = true → t.isRep s = true →
      FEq (t.fn r) (t.fn s) → r = s := by
  intro r s hr hs hrr hsr he
  apply Classical.byContradiction
  intro hne
  obtain ⟨p, _, hp⟩ := hd r s hr hs hrr hsr hne
  exact hp (he p)

/-- With pairwise signature-distinct representatives, at most one representative
matches a new signature: the CAM hit is unique. -/
theorem unique_candidate {t : NTab} (P : List (Nat → Bool)) (f : (Nat → Bool) → Bool)
    (hd : ∀ r s, r ∈ t.nodes → s ∈ t.nodes → t.isRep r = true → t.isRep s = true → r ≠ s →
      ∃ p, p ∈ P ∧ t.fn r p ≠ t.fn s p)
    {r s : Nat} (hr : r ∈ t.nodes) (hs : s ∈ t.nodes) (hrr : t.isRep r = true) (hsr : t.isRep s = true)
    (h₁ : ∀ p, p ∈ P → t.fn r p = f p) (h₂ : ∀ p, p ∈ P → t.fn s p = f p) : r = s := by
  apply Classical.byContradiction
  intro hne
  obtain ⟨p, hp, hneq⟩ := hd r s hr hs hrr hsr hne
  exact hneq ((h₁ p hp).trans (h₂ p hp).symm)

/-- Point update. -/
def updN {α : Type} (g : Nat → α) (w : Nat) (v : α) : Nat → α := fun i => if i = w then v else g i

/-- Write a new class: node `w` with function `f`, its own representative. -/
def addNew (t : NTab) (w : Nat) (f : (Nat → Bool) → Bool) : NTab :=
  ⟨w :: t.nodes, updN t.fn w f, updN t.rep w w, updN t.isRep w true⟩

/-- Write a retained alternative member of class `c`. -/
def addMember (t : NTab) (w c : Nat) (f : (Nat → Bool) → Bool) : NTab :=
  ⟨w :: t.nodes, updN t.fn w f, updN t.rep w c, updN t.isRep w false⟩

/-- **New class preserves the invariant** when the new function differs from every
existing representative (the machine's justification: a signature lane differs). -/
theorem addNew_preserves {t : NTab} (h : FR t) {w : Nat} (hw : w ∉ t.nodes) (f : (Nat → Bool) → Bool)
    (hnew : ∀ r, r ∈ t.nodes → t.isRep r = true → ¬ FEq (t.fn r) f) : FR (addNew t w f) := by
  have ne_of_mem : ∀ i, i ∈ t.nodes → i ≠ w := fun i hi he => hw (he ▸ hi)
  constructor
  · intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · simp [addNew, updN]
    · simp only [addNew, updN, if_neg (ne_of_mem i hi)]
      exact List.mem_cons_of_mem _ (h.rep_mem i hi)
  · intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · simp [addNew, updN]
    · simp only [addNew, updN, if_neg (ne_of_mem i hi), if_neg (ne_of_mem _ (h.rep_mem i hi))]
      exact h.rep_isRep i hi
  · intro i hi ρ
    rcases List.mem_cons.mp hi with rfl | hi
    · simp [addNew, updN]
    · simp only [addNew, updN, if_neg (ne_of_mem i hi), if_neg (ne_of_mem _ (h.rep_mem i hi))]
      exact h.rep_fn i hi ρ
  · intro r s hr hs hrr hsr he
    by_cases hrw : r = w <;> by_cases hsw : s = w
    · exact hrw.trans hsw.symm
    · have hs' : s ∈ t.nodes := (List.mem_cons.mp hs).resolve_left hsw
      subst hrw
      simp only [addNew, updN, if_neg hsw] at hsr he
      exact absurd (fun ρ => (he ρ).symm) (hnew s hs' hsr)
    · have hr' : r ∈ t.nodes := (List.mem_cons.mp hr).resolve_left hrw
      subst hsw
      simp only [addNew, updN, if_neg hrw] at hrr he
      exact absurd he (hnew r hr' hrr)
    · have hr' := (List.mem_cons.mp hr).resolve_left hrw
      have hs' := (List.mem_cons.mp hs).resolve_left hsw
      simp only [addNew, updN, if_neg hrw, if_neg hsw] at hrr hsr he
      exact h.reduced r s hr' hs' hrr hsr he

/-- **Retained member preserves the invariant** when the new function equals the class
representative's function (justified by a rule, structural hashing, a check or
complete observation). -/
theorem addMember_preserves {t : NTab} (h : FR t) {w c : Nat} (hw : w ∉ t.nodes) (f : (Nat → Bool) → Bool)
    (hc : c ∈ t.nodes) (hcr : t.isRep c = true) (hf : FEq f (t.fn c)) : FR (addMember t w c f) := by
  have ne_of_mem : ∀ i, i ∈ t.nodes → i ≠ w := fun i hi he => hw (he ▸ hi)
  have hcw := ne_of_mem c hc
  constructor
  · intro i hi
    by_cases hiw : i = w
    · simp only [addMember, updN, if_pos hiw]; exact List.mem_cons_of_mem _ hc
    · have hi' := (List.mem_cons.mp hi).resolve_left hiw
      simp only [addMember, updN, if_neg hiw]
      exact List.mem_cons_of_mem _ (h.rep_mem i hi')
  · intro i hi
    by_cases hiw : i = w
    · simp only [addMember, updN, if_pos hiw, if_neg hcw]; exact hcr
    · have hi' := (List.mem_cons.mp hi).resolve_left hiw
      simp only [addMember, updN, if_neg hiw, if_neg (ne_of_mem _ (h.rep_mem i hi'))]
      exact h.rep_isRep i hi'
  · intro i hi ρ
    by_cases hiw : i = w
    · simp only [addMember, updN, if_pos hiw, if_neg hcw]; exact hf ρ
    · have hi' := (List.mem_cons.mp hi).resolve_left hiw
      simp only [addMember, updN, if_neg hiw, if_neg (ne_of_mem _ (h.rep_mem i hi'))]
      exact h.rep_fn i hi' ρ
  · intro r s hr hs hrr hsr he
    by_cases hrw : r = w
    · simp [addMember, updN, hrw] at hrr
    by_cases hsw : s = w
    · simp [addMember, updN, hsw] at hsr
    have hr' := (List.mem_cons.mp hr).resolve_left hrw
    have hs' := (List.mem_cons.mp hs).resolve_left hsw
    simp only [addMember, updN, if_neg hrw, if_neg hsw] at hrr hsr he
    exact h.reduced r s hr' hs' hrr hsr he

/-- Counterexample refinement: the added point separates the refuted pair ... -/
theorem refine_separates (P : List (Nat → Bool)) (x : Nat → Bool) (f g : (Nat → Bool) → Bool)
    (hx : f x ≠ g x) : ∃ p, p ∈ x :: P ∧ f p ≠ g p := ⟨x, List.mem_cons_self, hx⟩

/-- ... and every earlier separation survives (observation is monotone). -/
theorem refine_keeps (P : List (Nat → Bool)) (x : Nat → Bool) (f g : (Nat → Bool) → Bool)
    (h : ∃ p, p ∈ P ∧ f p ≠ g p) : ∃ p, p ∈ x :: P ∧ f p ≠ g p := by
  obtain ⟨p, hp, hne⟩ := h; exact ⟨p, List.mem_cons_of_mem _ hp, hne⟩

/-! ## §E  Point-register invariant (found by the EDI06S S2_p32 n = 4 anomaly)

The machine declares complete observation when all `2^n` point lanes are active.  That
count test is sound only if the active points are pairwise distinct. -/

/-- **Counting is not coverage.** A register of `2^1` lanes holding a duplicated point
is full by count, yet agreement on it does not imply equivalence. -/
theorem count_complete_needs_distinct :
    ∃ P : List (Nat → Bool), P.length = 2 ^ 1 ∧
      ∃ e₁ e₂ : Expr, e₁.VarsLt 1 ∧ e₂.VarsLt 1 ∧ SigEq P e₁ e₂ ∧ ¬ Equiv e₁ e₂ := by
  refine ⟨[fun _ => false, fun _ => false], rfl, const false, minterm (fun _ => true) 1,
    trivial, minterm_varsLt _ 1, ?_⟩
  apply sig_insufficient
  intro p hp h
  have hp' : p = fun _ => false := by simp at hp; exact hp
  have := h 0 (Nat.zero_lt_one); rw [hp'] at this; exact Bool.false_ne_true this

/-- **Counterexamples are fresh.** If two well-scoped expressions agree on every active
point and differ at `x`, then `x` agrees with no active point on the first `n` variables.
Hence refinement never duplicates a point, and distinct seeded points (the H_init
precondition the machine now enforces) keep the register duplicate-free. -/
theorem cex_fresh (n : Nat) (P : List (Nat → Bool)) {e₁ e₂ : Expr}
    (h₁ : e₁.VarsLt n) (h₂ : e₂.VarsLt n) (hs : SigEq P e₁ e₂) (x : Nat → Bool)
    (hx : e₁.eval x ≠ e₂.eval x) : ∀ p, p ∈ P → ¬ ∀ i, i < n → p i = x i := by
  intro p hp hpx
  apply hx
  rw [← eval_congr h₁ hpx, ← eval_congr h₂ hpx]; exact hs p hp

end EDI
