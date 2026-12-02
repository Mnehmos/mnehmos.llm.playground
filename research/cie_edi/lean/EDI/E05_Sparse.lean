/-
  EDI05 finding → theorem P5.4: exactness criterion for *sparse* semantic stores.

  A sparse store holds only some semantics `v`.  When full, a candidate whose
  result is not stored is refused, so at a no-change round the store is closed
  only *relative to itself*: pairs of stored entries whose result is stored.
  EDI05's capacity-128 run produced a sound store with one cost above the
  optimum.  This file characterizes exactly when stored costs are optimal.
-/
import EDI.O06_Bellman

namespace EDI

section Sparse
variable {L S : Type} (lsem : L → S) (lcost : L → Nat) (op : S → S → S) (κ B : Nat)
  (v : S → Bool) (c : S → Nat)

/-- Every intermediate semantics of the tree (every subtree) is stored. -/
def Tree.allIn : Tree L → Prop
  | .leaf l => v (lsem l) = true
  | .node a b => v (op (a.sem lsem op) (b.sem lsem op)) = true ∧ a.allIn ∧ b.allIn

/-- Closure relative to the store (what a no-change round of a full sparse
store certifies). -/
def ClosedRel : Prop :=
  (∀ l, lcost l < B → v (lsem l) = true → c (lsem l) ≤ lcost l) ∧
  (∀ a b, v a = true → v b = true → v (op a b) = true → c a + c b + κ < B →
      c (op a b) ≤ c a + c b + κ)

variable {lsem lcost op κ B v c}

theorem allIn_root : ∀ {t : Tree L}, t.allIn lsem op v → v (t.sem lsem op) = true
  | .leaf _, h => h
  | .node _ _, h => h.1

/-- Relative lower bound: no tree *inside the store* beats the stored cost. -/
theorem sparse_lower (hC : ClosedRel lsem lcost op κ B v c) :
    ∀ t : Tree L, t.allIn lsem op v → t.cost lcost κ < B → c (t.sem lsem op) ≤ t.cost lcost κ := by
  intro t
  induction t with
  | leaf l => intro hin h; exact hC.1 l h hin
  | node a b iha ihb =>
    intro hin h
    obtain ⟨hv, ha, hb⟩ := hin
    simp only [Tree.cost] at h
    have ca := iha ha (by omega)
    have cb := ihb hb (by omega)
    have := hC.2 _ _ (allIn_root ha) (allIn_root hb) hv (by omega)
    simp only [Tree.sem, Tree.cost]
    omega

/-- Witness pointers stay inside the store, so every stored cost is attained by
a tree all of whose intermediates are stored. -/
theorem sparse_witness (hκ : 1 ≤ κ) (hW : WitnessSound lsem lcost op κ v c) :
    ∀ s, v s = true → ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ ≤ c s ∧ t.allIn lsem op v := by
  intro s
  suffices H : ∀ k s, c s ≤ k → v s = true →
      ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ ≤ c s ∧ t.allIn lsem op v from H _ s (Nat.le_refl _)
  intro k
  induction k with
  | zero =>
    intro s hk hv
    rcases hW s hv with ⟨l, rfl, hl⟩ | ⟨a, b, rfl, va, vb, hab⟩
    · exact ⟨.leaf l, rfl, by simp [Tree.cost]; omega, hv⟩
    · omega
  | succ k ih =>
    intro s hk hv
    rcases hW s hv with ⟨l, rfl, hl⟩ | ⟨a, b, rfl, va, vb, hab⟩
    · exact ⟨.leaf l, rfl, by simp [Tree.cost]; omega, hv⟩
    · obtain ⟨ta, hta, cta, ia⟩ := ih a (by omega) va
      obtain ⟨tb, htb, ctb, ib⟩ := ih b (by omega) vb
      refine ⟨.node ta tb, by simp [Tree.sem, hta, htb], by simp [Tree.cost]; omega, ?_⟩
      exact ⟨by simp [hta, htb, hv], ia, ib⟩

/-- **P5.4 Sparse exactness criterion.**  In a store that is closed relative to
itself and witness-sound (κ ≥ 1), a stored entry's cost equals the true optimum
`opt` (below `B`) **iff** some optimal tree for it has all of its intermediate
semantics stored.  Hence an admission policy must keep optimal witnesses
downward closed; first-come admission does not. -/
theorem sparse_exact_iff (hκ : 1 ≤ κ) (hC : ClosedRel lsem lcost op κ B v c)
    (hW : WitnessSound lsem lcost op κ v c) (s : S) (hv : v s = true) (opt : Nat)
    (hopt : (∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ = opt) ∧
      ∀ t : Tree L, t.sem lsem op = s → opt ≤ t.cost lcost κ) (hB : opt < B) :
    c s = opt ↔ ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ = opt ∧ t.allIn lsem op v := by
  constructor
  · intro hc
    obtain ⟨t, ht, hct, hin⟩ := sparse_witness hκ hW s hv
    exact ⟨t, ht, Nat.le_antisymm (hc ▸ hct) (hopt.2 t ht), hin⟩
  · rintro ⟨t, ht, hct, hin⟩
    have h1 := sparse_lower hC t hin (by omega)
    rw [ht] at h1
    obtain ⟨t', ht', hct', _⟩ := sparse_witness hκ hW s hv
    have h2 := hopt.2 t' ht'
    omega

/-- Soundness survives sparsity: every stored cost is an *upper bound* attained
by a real tree (no false claims of cheapness), even when it is not optimal. -/
theorem sparse_sound (hκ : 1 ≤ κ) (hW : WitnessSound lsem lcost op κ v c) (s : S) (hv : v s = true) :
    ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ ≤ c s := by
  obtain ⟨t, h1, h2, _⟩ := sparse_witness hκ hW s hv
  exact ⟨t, h1, h2⟩

end Sparse

end EDI
