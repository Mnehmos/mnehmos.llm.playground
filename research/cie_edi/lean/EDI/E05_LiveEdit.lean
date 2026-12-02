/-
  EDI05 — the corrected editor (architecture changes A1, A2 of ARCHITECTURE.md).

  EDI04 committed the *earliest* 4-lane-equivalent wire (address proxy).  EDI05
  measures the live dependency cone of every wire and commits the cheapest
  strictly-cheaper equivalent wire (ties: lowest index — the gate tournament keeps
  the left entry), and refuses to load modules with forward or out-of-range
  references.  This file proves the transaction semantics of that policy and
  shows that both EDI04 counterexamples are eliminated.
-/
import EDI.O12_Editing

namespace EDI

/-- Load-time validity checked by the EDI05 `load` circuit. -/
def ValidModule (p : Prog) (out : Nat) : Prop := WellFormed p ∧ out < 4 + p.length

instance (p : Prog) (out : Nat) : Decidable (ValidModule p out) := by
  unfold ValidModule; infer_instance

/-- Candidate `w` for replacing output `old`: same 4-lane table, strictly smaller
live cone.  Cost component = live cone size. -/
def liveCand (p : Prog) (old w : Nat) : Cand :=
  if wtab p w = wtab p old ∧ liveSize p w < liveSize p old then some (liveSize p w, w) else none

/-- Left-to-right argmin over all wires (= the EDI05 gate tournament, O8.b). -/
def bestLive (p : Prog) (old : Nat) : Cand :=
  argminFold (liveCand p old) (List.range (4 + p.length)) none

/-- One EDI05 edit transaction. -/
def editL (p : Prog) (s : ModState) : ModState :=
  match bestLive p s.out with
  | some (_, w) => { s with out := w, committed := true }
  | none => { s with done := true }

theorem liveCand_some {p : Prog} {old w : Nat} {q : Nat × Nat} (h : liveCand p old w = some q) :
    q = (liveSize p w, w) ∧ wtab p w = wtab p old ∧ liveSize p w < liveSize p old := by
  unfold liveCand at h
  split at h
  · next hc => cases h; exact ⟨rfl, hc.1, hc.2⟩
  · contradiction

theorem bestLive_some {p : Prog} {old : Nat} {q : Nat × Nat} (h : bestLive p old = some q) :
    q.2 < 4 + p.length ∧ q.1 = liveSize p q.2 ∧ wtab p q.2 = wtab p old ∧
      liveSize p q.2 < liveSize p old ∧
      ∀ u, u < 4 + p.length → wtab p u = wtab p old → liveSize p u < liveSize p old →
        liveSize p q.2 ≤ liveSize p u := by
  rcases argmin_origin _ _ none q h with h0 | ⟨j, hj, hjq⟩
  · cases h0
  obtain ⟨rfl, he, hl⟩ := liveCand_some hjq
  refine ⟨List.mem_range.1 hj, rfl, he, hl, fun u hu heu hlu => ?_⟩
  have hc : liveCand p old u = some (liveSize p u, u) := by simp [liveCand, heu, hlu]
  exact (argmin_le _ _ none _ h).2 u (List.mem_range.2 hu) _ hc

theorem bestLive_none {p : Prog} {old : Nat} (h : bestLive p old = none) :
    ∀ u, u < 4 + p.length → wtab p u = wtab p old → liveSize p old ≤ liveSize p u := by
  intro u hu he
  have := (argmin_none _ _ none h).2 u (List.mem_range.2 hu)
  apply Classical.byContradiction; intro hlt
  simp [liveCand, he, Nat.lt_of_not_le hlt] at this

/-- **E5.a Transaction semantics with measured cost.**  A transaction either
commits a wire with the same Boolean function whose live cone is *strictly
smaller* — and minimal among all strictly cheaper equivalent wires — or rolls
back (output unchanged, `done` set) exactly when no equivalent wire is cheaper. -/
theorem editL_transaction (p : Prog) (s : ModState) :
    (∃ w, editL p s = { s with out := w, committed := true } ∧
        (∀ x y, wire p w x y = wire p s.out x y) ∧ liveSize p w < liveSize p s.out ∧
        ∀ u, u < 4 + p.length → wtab p u = wtab p s.out → liveSize p u < liveSize p s.out →
          liveSize p w ≤ liveSize p u) ∨
    (editL p s = { s with done := true } ∧
        ∀ u, u < 4 + p.length → wtab p u = wtab p s.out → liveSize p s.out ≤ liveSize p u) := by
  unfold editL
  cases h : bestLive p s.out with
  | some q =>
    obtain ⟨c, w⟩ := q
    obtain ⟨_, _, he, hl, hmin⟩ := bestLive_some h
    exact Or.inl ⟨w, rfl, module_fn_of_wtab he, hl, hmin⟩
  | none => exact Or.inr ⟨rfl, bestLive_none h⟩

/-- **E5.b At most two transactions per module.**  After a commit, the next
transaction on the module rolls back: the committed wire is already a minimum
live-cost representative of the function among the wires that beat the old
output, so nothing beats it. -/
theorem editL_two_step (p : Prog) (s : ModState) :
    (editL p (editL p s)).done = true := by
  rcases editL_transaction p s with ⟨w, hw, hf, hl, hmin⟩ | ⟨hr, _⟩
  · rw [hw]
    unfold editL
    cases h : bestLive p w with
    | none => rfl
    | some q =>
      exfalso
      obtain ⟨hu, _, he, hl', _⟩ := bestLive_some h
      have hw' : wtab p w = wtab p s.out := by simp [wtab, lanes, hf]
      have := hmin q.2 hu (he.trans hw') (by omega)
      omega
  · rw [hr]; simp [editL]; split <;> rfl

/-- **E5.c Monotone cost.**  Along any sequence of transactions the live cost
of the output never increases (commit: strict decrease; rollback: unchanged). -/
theorem editL_cost_mono (p : Prog) (s : ModState) :
    liveSize p (editL p s).out ≤ liveSize p s.out := by
  rcases editL_transaction p s with ⟨w, hw, _, hl, _⟩ | ⟨hr, _⟩
  · rw [hw]; exact Nat.le_of_lt hl
  · rw [hr]; exact Nat.le_refl _

/-- **E5.d EDI04 counterexample eliminated.**  On the program where EDI04's
address rule committed 6 → 5 and grew the live cone from 1 to 2, the EDI05
transaction rolls back and keeps output 6. -/
theorem address_proxy_counterexample_fixed :
    editL proxyCE ⟨6, false, false⟩ = ⟨6, true, false⟩ ∧
    edit proxyCE ⟨6, false, false⟩ = ⟨5, false, true⟩ := by
  decide

/-- **E5.e Forward references are refused at load.** -/
theorem forward_reference_refused :
    ¬ ValidModule [(5, 5)] 4 ∧ ¬ ValidModule [(4, 0)] 4 ∧ ¬ ValidModule [(0, 1)] 13 ∧
    ValidModule [(0, 1)] 4 := by
  decide

/-- **E5.f Where EDI04's choice was cheaper, EDI05 is at least as cheap.**  For
a module whose output is in range, if EDI04's earliest equivalent wire `w` has a
strictly smaller live cone than the output, the EDI05 transaction commits a wire
whose live cone is no larger than `w`'s. -/
theorem editL_vs_edit (p : Prog) (s : ModState) (hout : s.out < 4 + p.length) (w : Nat)
    (hw : firstEq p s.out = some w) (hcheap : liveSize p w < liveSize p s.out) :
    ∃ w', editL p s = { s with out := w', committed := true } ∧ liveSize p w' ≤ liveSize p w := by
  obtain ⟨hlt, he, _⟩ := firstEq_spec hw
  rcases editL_transaction p s with ⟨w', hw', _, _, hmin⟩ | ⟨_, hno⟩
  · exact ⟨w', hw', hmin w (by omega) he hcheap⟩
  · exact absurd (hno w (by omega) he) (by omega)

end EDI
