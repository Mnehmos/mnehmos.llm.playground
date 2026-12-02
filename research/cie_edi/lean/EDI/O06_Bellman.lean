import EDI.Basic
/-
  EDI-M01 obligation 6 — cost optimality via the Bellman fixed point.

  Generic setting: a finite or infinite semantic space `S`, a binary semantic
  operation `op` (lane-wise NAND for EDI), leaf semantics with leaf costs, and a
  positive per-cell cost `κ`.  A *cost table* is a validity predicate `v` and a
  cost `c`.  Two finitely checkable properties of a table:

  * **closure** (no relaxation improves it; this is what a no-change sweep of
    EDI03 certifies), with an overflow bound `B` (candidates costing `≥ B` are
    discarded, as EDI03 does with its 8-bit carry flags `ov`, `ov2`);
  * **witness soundness** (every valid entry is a leaf, or is `op` of two valid
    entries whose costs plus `κ` do not exceed it — the EDI03 child pointers).

  Theorem: closure + witness soundness + `κ ≥ 1` ⇒ the table is exactly the
  minimum tree cost, on precisely the semantics whose minimum is `< B`.
  Positivity is necessary (counterexample with `κ = 0`).
-/
namespace EDI

/-- Binary trees over leaves of type `L` (generic NAND formulas). -/
inductive Tree (L : Type) where
  | leaf (l : L)
  | node (a b : Tree L)
  deriving DecidableEq, Repr

namespace Tree
variable {L S : Type}

def sem (lsem : L → S) (op : S → S → S) : Tree L → S
  | leaf l => lsem l
  | node a b => op (sem lsem op a) (sem lsem op b)

def cost (lcost : L → Nat) (κ : Nat) : Tree L → Nat
  | leaf l => lcost l
  | node a b => cost lcost κ a + cost lcost κ b + κ

def size : Tree L → Nat
  | leaf _ => 0
  | node a b => size a + size b + 1

end Tree

section Bellman
variable {L S : Type} (lsem : L → S) (lcost : L → Nat) (op : S → S → S) (κ B : Nat)
  (v : S → Bool) (c : S → Nat)

/-- Closure of a table under one relaxation, with overflow bound `B`. -/
def Closed : Prop :=
  (∀ l, lcost l < B → v (lsem l) = true ∧ c (lsem l) ≤ lcost l) ∧
  (∀ a b, v a = true → v b = true → c a + c b + κ < B →
      v (op a b) = true ∧ c (op a b) ≤ c a + c b + κ)

/-- Every valid entry is justified by a leaf or by two valid entries. -/
def WitnessSound : Prop :=
  ∀ s, v s = true → (∃ l, lsem l = s ∧ lcost l ≤ c s) ∨
    (∃ a b, op a b = s ∧ v a = true ∧ v b = true ∧ c a + c b + κ ≤ c s)

variable {lsem lcost op κ B v c}

/-- Closure gives a lower bound: no tree cheaper than `B` beats the table. -/
theorem closed_lower (hC : Closed lsem lcost op κ B v c) :
    ∀ t : Tree L, t.cost lcost κ < B →
      v (t.sem lsem op) = true ∧ c (t.sem lsem op) ≤ t.cost lcost κ := by
  intro t
  induction t with
  | leaf l => intro h; exact hC.1 l h
  | node a b iha ihb =>
    intro h
    simp only [Tree.cost] at h
    obtain ⟨va, ca⟩ := iha (by omega)
    obtain ⟨vb, cb⟩ := ihb (by omega)
    have := hC.2 _ _ va vb (by omega)
    simp only [Tree.sem, Tree.cost]
    exact ⟨this.1, by omega⟩

/-- Witness soundness with positive operation cost gives an upper bound: every
valid entry is realized by a tree of no greater cost (well-founded on `c`). -/
theorem witness_upper (hκ : 1 ≤ κ) (hW : WitnessSound lsem lcost op κ v c) :
    ∀ s, v s = true → ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ ≤ c s := by
  intro s
  suffices H : ∀ k s, c s ≤ k → v s = true →
      ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ ≤ c s from H _ s (Nat.le_refl _)
  intro k
  induction k with
  | zero =>
    intro s hk hv
    rcases hW s hv with ⟨l, rfl, hl⟩ | ⟨a, b, rfl, va, vb, hab⟩
    · exact ⟨.leaf l, rfl, by simp [Tree.cost]; omega⟩
    · omega
  | succ k ih =>
    intro s hk hv
    rcases hW s hv with ⟨l, rfl, hl⟩ | ⟨a, b, rfl, va, vb, hab⟩
    · exact ⟨.leaf l, rfl, by simp [Tree.cost]; omega⟩
    · obtain ⟨ta, hta, cta⟩ := ih a (by omega) va
      obtain ⟨tb, htb, ctb⟩ := ih b (by omega) vb
      exact ⟨.node ta tb, by simp [Tree.sem, hta, htb], by simp [Tree.cost]; omega⟩

/-- **O6.a Bellman certificate theorem.**  A table that is closed, witness-sound
and bounded by `B`, with positive operation cost, is *exactly* the minimum tree
cost: an entry is valid iff some tree of cost `< B` realizes it, its cost is
attained, and no tree with that semantics is cheaper. -/
theorem bellman_exact (hκ : 1 ≤ κ) (hC : Closed lsem lcost op κ B v c)
    (hW : WitnessSound lsem lcost op κ v c) (hB : ∀ s, v s = true → c s < B) (s : S) :
    (v s = true ↔ ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ < B) ∧
    (v s = true → (∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ = c s) ∧
       ∀ t : Tree L, t.sem lsem op = s → c s ≤ t.cost lcost κ) := by
  refine ⟨⟨fun hv => ?_, fun ⟨t, ht, hc⟩ => ht ▸ (closed_lower hC t hc).1⟩, fun hv => ⟨?_, ?_⟩⟩
  · obtain ⟨t, ht, hc⟩ := witness_upper hκ hW s hv
    exact ⟨t, ht, Nat.lt_of_le_of_lt hc (hB s hv)⟩
  · obtain ⟨t, ht, hc⟩ := witness_upper hκ hW s hv
    have := closed_lower hC t (Nat.lt_of_le_of_lt hc (hB s hv))
    rw [ht] at this
    exact ⟨t, ht, by omega⟩
  · intro t ht
    by_cases hlt : t.cost lcost κ < B
    · have := closed_lower hC t hlt; rw [ht] at this; exact this.2
    · have := hB s hv; omega

/-- **O6.b Bellman recurrence.**  On a certified table, every valid entry is
attained *with equality* by a leaf or by one relaxation step, and is bounded by
every relaxation step: `c(s) = min(leaf costs, min_{op a b = s} c a + c b + κ)`. -/
theorem bellman_recurrence (hκ : 1 ≤ κ) (hC : Closed lsem lcost op κ B v c)
    (hW : WitnessSound lsem lcost op κ v c) (hB : ∀ s, v s = true → c s < B) (s : S)
    (hv : v s = true) :
    ((∃ l, lsem l = s ∧ lcost l = c s) ∨
      (∃ a b, op a b = s ∧ v a = true ∧ v b = true ∧ c a + c b + κ = c s)) ∧
    (∀ l, lsem l = s → c s ≤ lcost l) ∧
    (∀ a b, op a b = s → v a = true → v b = true → c s ≤ c a + c b + κ) := by
  refine ⟨?_, fun l hl => ?_, fun a b hab va vb => ?_⟩
  · rcases hW s hv with ⟨l, hl, hc⟩ | ⟨a, b, hab, va, vb, hc⟩
    · left; refine ⟨l, hl, Nat.le_antisymm hc ?_⟩
      have := (bellman_exact hκ hC hW hB s).2 hv |>.2 (.leaf l) hl
      simpa [Tree.cost] using this
    · right; refine ⟨a, b, hab, va, vb, Nat.le_antisymm hc ?_⟩
      obtain ⟨ta, hta, cta⟩ := ((bellman_exact hκ hC hW hB a).2 va).1
      obtain ⟨tb, htb, ctb⟩ := ((bellman_exact hκ hC hW hB b).2 vb).1
      have := ((bellman_exact hκ hC hW hB s).2 hv).2 (.node ta tb) (by simp [Tree.sem, hta, htb, hab])
      simp [Tree.cost] at this; omega
  · exact ((bellman_exact hκ hC hW hB s).2 hv).2 (.leaf l) hl
  · obtain ⟨ta, hta, cta⟩ := ((bellman_exact hκ hC hW hB a).2 va).1
    obtain ⟨tb, htb, ctb⟩ := ((bellman_exact hκ hC hW hB b).2 vb).1
    have := ((bellman_exact hκ hC hW hB s).2 hv).2 (.node ta tb) (by simp [Tree.sem, hta, htb, hab])
    simp [Tree.cost] at this; omega

/-- Uniqueness: two certified tables coincide. -/
theorem bellman_unique (hκ : 1 ≤ κ) {v' : S → Bool} {c' : S → Nat}
    (hC : Closed lsem lcost op κ B v c) (hW : WitnessSound lsem lcost op κ v c)
    (hB : ∀ s, v s = true → c s < B)
    (hC' : Closed lsem lcost op κ B v' c') (hW' : WitnessSound lsem lcost op κ v' c')
    (hB' : ∀ s, v' s = true → c' s < B) (s : S) :
    v s = v' s ∧ (v s = true → c s = c' s) := by
  have e := bellman_exact hκ hC hW hB s
  have e' := bellman_exact hκ hC' hW' hB' s
  have hvv : v s = v' s := by
    cases h1 : v s <;> cases h2 : v' s
    · rfl
    · have := e.1.2 (e'.1.1 h2); rw [h1] at this; exact absurd this (by simp)
    · have := e'.1.2 (e.1.1 h1); rw [h2] at this; exact absurd this (by simp)
    · rfl
  refine ⟨hvv, fun hv => ?_⟩
  have hv' : v' s = true := hvv ▸ hv
  obtain ⟨t, ht, hc⟩ := (e.2 hv).1
  obtain ⟨t', ht', hc'⟩ := (e'.2 hv').1
  have h1 := (e.2 hv).2 t' ht'
  have h2 := (e'.2 hv').2 t ht
  omega

end Bellman

/-! ### Positivity is necessary -/

/-- Leaf `()` with semantics `true` and cost 1; operation NAND; `κ = 0`. -/
def zeroLsem : Unit → Bool := fun _ => true
def zeroLcost : Unit → Nat := fun _ => 1

/-- **O6.c (counterexample, κ = 0)** The all-zero table is closed and
witness-sound (by the cyclic justification `true = NAND(false,false)`,
`false = NAND(true,true)`) but claims cost 0 for `true`, which no tree attains:
with zero-cost operations, witness pointers can be cyclic and self-justifying. -/
theorem zero_cost_cycle_counterexample :
    Closed zeroLsem zeroLcost bnand 0 100 (fun _ => true) (fun _ => 0) ∧
    WitnessSound zeroLsem zeroLcost bnand 0 (fun _ => true) (fun _ => 0) ∧
    ¬ ∃ t : Tree Unit, t.sem zeroLsem bnand = true ∧ t.cost zeroLcost 0 ≤ 0 := by
  refine ⟨⟨fun _ _ => ⟨rfl, Nat.zero_le _⟩, fun _ _ _ _ _ => ⟨rfl, Nat.zero_le _⟩⟩, ?_, ?_⟩
  · intro s _
    right
    cases s
    · exact ⟨true, true, rfl, rfl, rfl, Nat.le_refl _⟩
    · exact ⟨false, false, rfl, rfl, rfl, Nat.le_refl _⟩
  · rintro ⟨t, _, ht⟩
    have pos : ∀ t : Tree Unit, 1 ≤ t.cost zeroLcost 0 := by
      intro t; induction t with
      | leaf _ => simp [Tree.cost, zeroLcost]
      | node a b iha _ => simp [Tree.cost]; omega
    have := pos t; omega

/-! ### Overflow -/

/-- **O6.d (overflow)** On a certified table with bound `B`, semantics whose
minimum tree cost is `≥ B` are *absent* (never valid): bounded relaxation
computes the truncated optimum, not the optimum.  EDI03's 8-bit cost field
therefore certifies optimality only for functions of minimum cost `≤ 255`. -/
theorem overflow_absent {L S : Type} {lsem : L → S} {lcost : L → Nat} {op : S → S → S}
    {κ B : Nat} {v : S → Bool} {c : S → Nat} (hκ : 1 ≤ κ)
    (hC : Closed lsem lcost op κ B v c) (hW : WitnessSound lsem lcost op κ v c)
    (hB : ∀ s, v s = true → c s < B) (s : S)
    (hmin : ∀ t : Tree L, t.sem lsem op = s → B ≤ t.cost lcost κ) : v s = false := by
  cases h : v s
  · rfl
  · obtain ⟨t, ht, hc⟩ := ((bellman_exact hκ hC hW hB s).1).1 h
    have := hmin t ht; omega

/-- Wrapping arithmetic is unsound: if costs were added modulo `B` instead of
being discarded on carry, a cost-`B` relaxation would be recorded as cost 0. -/
theorem wraparound_unsound : (127 + 128 + 1) % 256 = 0 := by decide

end EDI
