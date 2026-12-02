/-
  EDI06 design theorem: cost-layered admission makes sparse stores exact.

  P5.4 (`sparse_exact_iff`) says a stored cost in a sparse store is optimal iff
  some optimal tree has all of its intermediates stored.  The EDI05 capacity-128
  run violated that because first-come admission is not downward closed.

  P6.1 below: if the store is *downward closed in the optimum* (whenever `s` is
  stored, every semantics with a strictly smaller optimum is stored) and holds
  every leaf, then every stored cost is exactly the optimum.  Cost-layered
  admission (write only candidates of the current level `L`; advance `L` after a
  complete round) keeps the store downward closed even when capacity runs out in
  the middle of a level, which is what EDI06 implements and tests.
-/
import EDI.E05_Sparse

namespace EDI

section Layered
variable {L S : Type} {lsem : L → S} {lcost : L → Nat} {op : S → S → S} {κ B T : Nat}
  {v : S → Bool} {c : S → Nat}

/-- Every tree strictly cheaper than `bound` has all intermediates stored,
provided every semantics with optimum below `bound` is stored. -/
theorem allIn_of_cheap (hκ : 1 ≤ κ) (opt : S → Nat)
    (hlow : ∀ t : Tree L, opt (t.sem lsem op) ≤ t.cost lcost κ)
    (hleaf : ∀ l, v (lsem l) = true) (bound : Nat)
    (hdown : ∀ s', opt s' < bound → v s' = true) :
    ∀ t : Tree L, t.cost lcost κ < bound → t.allIn lsem op v := by
  intro t
  induction t with
  | leaf l => intro _; exact hleaf l
  | node a b iha ihb =>
    intro h
    have hn := hlow (.node a b)
    simp only [Tree.cost, Tree.sem] at h hn
    exact ⟨hdown _ (by omega), iha (by omega), ihb (by omega)⟩

/-- **P6.1 Downward-closed sparse stores are exact.**  A witness-sound store,
closed relative to itself, that holds every leaf and is downward closed in the
optimum, stores every entry at exactly its optimum (below `B`). -/
theorem downward_closed_exact (hκ : 1 ≤ κ) (hC : ClosedRel lsem lcost op κ B v c)
    (hW : WitnessSound lsem lcost op κ v c) (opt : S → Nat)
    (hlow : ∀ t : Tree L, opt (t.sem lsem op) ≤ t.cost lcost κ)
    (hleaf : ∀ l, v (lsem l) = true)
    (hdown : ∀ s s', v s = true → opt s' < opt s → v s' = true)
    (s : S) (hv : v s = true) (hex : ∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ = opt s)
    (hB : opt s < B) : c s = opt s := by
  obtain ⟨t, ht, hct⟩ := hex
  have hin : t.allIn lsem op v := by
    cases t with
    | leaf l => exact hleaf l
    | node a b =>
      have hlt : ∀ u : Tree L, u.cost lcost κ < opt s → u.allIn lsem op v :=
        allIn_of_cheap hκ opt hlow hleaf (opt s) (fun s' h => hdown s s' hv h)
      simp only [Tree.cost] at hct
      refine ⟨?_, hlt a (by omega), hlt b (by omega)⟩
      have : (Tree.node a b).sem lsem op = s := ht
      simp only [Tree.sem] at this
      rw [this]; exact hv
  have hopt : (∃ t : Tree L, t.sem lsem op = s ∧ t.cost lcost κ = opt s) ∧
      ∀ t : Tree L, t.sem lsem op = s → opt s ≤ t.cost lcost κ :=
    ⟨⟨t, ht, hct⟩, fun t' ht' => ht' ▸ hlow t'⟩
  exact (sparse_exact_iff hκ hC hW s hv (opt s) hopt hB).2 ⟨t, ht, hct, hin⟩

/-- Closure *below a level* `T`: every pair of stored entries whose combined cost
is below `T` has its result stored at no more than that cost, and every leaf
cheaper than `T` is stored at no more than its cost.  This is what a layered
sweep certifies for all levels it completed (`lvl ≤ T` with `T` the last level). -/
def LowClosed (lsem : L → S) (lcost : L → Nat) (op : S → S → S) (κ : Nat) (v : S → Bool) (c : S → Nat)
    (T : Nat) : Prop :=
  (∀ l, lcost l < T → v (lsem l) = true ∧ c (lsem l) ≤ lcost l) ∧
  (∀ a b, v a = true → v b = true → c a + c b + κ < T →
      v (op a b) = true ∧ c (op a b) ≤ c a + c b + κ)

/-- Every tree cheaper than `T` denotes a stored semantics at no more than its cost. -/
theorem lowClosed_tree (h : LowClosed lsem lcost op κ v c T) :
    ∀ t : Tree L, t.cost lcost κ < T → v (t.sem lsem op) = true ∧ c (t.sem lsem op) ≤ t.cost lcost κ := by
  intro t
  induction t with
  | leaf l => intro ht; exact h.1 l ht
  | node a b iha ihb =>
    intro ht
    simp only [Tree.cost] at ht
    obtain ⟨va, ca⟩ := iha (by omega)
    obtain ⟨vb, cb⟩ := ihb (by omega)
    obtain ⟨vr, cr⟩ := h.2 _ _ va vb (by omega)
    simp only [Tree.sem, Tree.cost]
    exact ⟨vr, by omega⟩

/-- **P6.1′ Layered-store certificate.**  If the store is closed below `T` and
every stored cost is at most `T`, then every stored cost is a lower bound for
every tree of the same semantics, i.e. optimal (with `sparse_sound`, attained).
The certificate is finite: it never mentions semantics that are not stored. -/
theorem layered_optimal (h : LowClosed lsem lcost op κ v c T) (htop : ∀ s, v s = true → c s ≤ T)
    (s : S) (hv : v s = true) : ∀ t : Tree L, t.sem lsem op = s → c s ≤ t.cost lcost κ := by
  intro t ht
  by_cases hc : t.cost lcost κ < T
  · have := (lowClosed_tree h t hc).2; rw [ht] at this; exact this
  · have := htop s hv; omega

/-- Completeness below the level: every semantics with a tree cheaper than `T`
is stored. -/
theorem layered_complete (h : LowClosed lsem lcost op κ v c T) (t : Tree L)
    (ht : t.cost lcost κ < T) : v (t.sem lsem op) = true :=
  (lowClosed_tree h t ht).1

end Layered

end EDI
