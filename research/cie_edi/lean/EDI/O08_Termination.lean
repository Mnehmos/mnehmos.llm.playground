/-
  EDI-M01 obligation 8 — termination of EDI03 by an explicit bounded sweep
  ranking, and what a no-change sweep certifies.

  Also completes the EDI03 refinement chain:
  * `step3` is the deterministic EDI03 tick (best candidate per target: minimum
    cost, earliest index on ties), and it satisfies the relational `Step` of O07;
  * the Python pairwise tournament (`take = r ∧ (¬l ∨ rc < lc)`, rounds of
    adjacent pairs) selects the same candidate as a linear left-to-right argmin,
    because the selection operator is associative (`tournament_eq_argmin`);
  * a sweep (`pc = 0 … cap-1`) either changes nothing — and then certifies
    closure under NAND relaxation for every tested pair — or strictly lowers the
    potential `Φ = Σ_k (c k if valid else B)`;
  * hence EDI03 halts within `Φ₀ + 1 ≤ cap·B + 1` sweeps, and the halted table
    is the exact minimum NAND-tree cost table (`edi03_halted_table_optimal`).

  Not modelled at gate level (checked empirically by the Python reference
  closure only): the ripple-carry adder, the bit-serial `less` comparator, the
  equality decoder and the `changed`/`halt` flag wiring.
-/
import EDI.O07_Memory

namespace EDI

/-! ### Abstract finite-height progress -/

def iter {S : Type} (F : S → S) : Nat → S → S
  | 0, s => s
  | k+1, s => iter F k (F s)

/-- **O8.a** If every non-fixed application of `F` strictly lowers a natural
potential, a fixed point is reached within `Φ s` applications. -/
theorem ranking_terminates {S : Type} (F : S → S) (Φ : S → Nat)
    (h : ∀ s, F s ≠ s → Φ (F s) < Φ s) : ∀ s, ∃ k, k ≤ Φ s ∧ F (iter F k s) = iter F k s := by
  intro s
  suffices H : ∀ n s, Φ s ≤ n → ∃ k, k ≤ Φ s ∧ F (iter F k s) = iter F k s from H _ s (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro s hs
    by_cases hf : F s = s
    · exact ⟨0, Nat.zero_le _, hf⟩
    · have := h s hf; omega
  | succ n ih =>
    intro s hs
    by_cases hf : F s = s
    · exact ⟨0, Nat.zero_le _, hf⟩
    · have hlt := h s hf
      obtain ⟨k, hk, hfix⟩ := ih (F s) (by omega)
      exact ⟨k + 1, by omega, hfix⟩

/-! ### Tournament selection -/

abbrev Cand := Option (Nat × Nat)

/-- Python tournament merge: keep the left entry unless the right one matches
and is strictly cheaper (or the left does not match). -/
def pick : Cand → Cand → Cand
  | x, none => x
  | none, y => y
  | some x, some y => if y.1 < x.1 then some y else some x

theorem pick_assoc : ∀ x y z : Cand, pick (pick x y) z = pick x (pick y z)
  | none, none, none => rfl
  | none, none, some _ => rfl
  | none, some _, none => rfl
  | some _, none, none => rfl
  | some _, none, some _ => rfl
  | none, some _, some _ => by first | rfl | (simp only [pick]; split <;> rfl) | simp only [pick]
  | some _, some _, none => by first | rfl | (simp only [pick]; split <;> rfl) | simp only [pick]
  | some a, some b, some c => by
    by_cases h1 : b.1 < a.1 <;> by_cases h2 : c.1 < b.1 <;> by_cases h3 : c.1 < a.1 <;>
      simp [pick, h1, h2, h3] <;> omega

theorem pick_cases : ∀ {a b : Cand} {p : Nat × Nat}, pick a b = some p → a = some p ∨ b = some p
  | none, none, _, h => by simp [pick] at h
  | none, some _, _, h => Or.inr h
  | some _, none, _, h => Or.inl h
  | some _, some _, _, h => by
    simp only [pick] at h
    split at h
    · exact Or.inr h
    · exact Or.inl h

theorem pick_none : ∀ {a b : Cand}, pick a b = none → a = none ∧ b = none
  | none, none, _ => ⟨rfl, rfl⟩
  | none, some _, h => by simp [pick] at h
  | some _, none, h => by simp [pick] at h
  | some _, some _, h => by simp only [pick] at h; split at h <;> simp at h

theorem pick_le : ∀ {a b : Cand} {p : Nat × Nat}, pick a b = some p →
    (∀ q, a = some q → p.1 ≤ q.1) ∧ (∀ q, b = some q → p.1 ≤ q.1)
  | none, none, _, h => by simp [pick] at h
  | none, some _, _, h => by
    simp only [pick, Option.some.injEq] at h; subst h; exact ⟨by simp, by simp⟩
  | some _, none, _, h => by
    simp only [pick, Option.some.injEq] at h; subst h; exact ⟨by simp, by simp⟩
  | some a, some b, _, h => by
    simp only [pick] at h
    split at h
    · next hlt => simp only [Option.some.injEq] at h; subst h; exact ⟨by simp; omega, by simp⟩
    · next hnlt => simp only [Option.some.injEq] at h; subst h; exact ⟨by simp, by simp; omega⟩

theorem pick_some_l (q : Nat × Nat) : ∀ b : Cand, ∃ r, pick (some q) b = some r
  | none => ⟨q, rfl⟩
  | some b => by simp only [pick]; split <;> exact ⟨_, rfl⟩

theorem pick_some_r : ∀ (a : Cand) (q : Nat × Nat), ∃ r, pick a (some q) = some r
  | none, q => ⟨q, rfl⟩
  | some a, q => by simp only [pick]; split <;> exact ⟨_, rfl⟩

/-- One tournament round over adjacent pairs. -/
def tround : List Cand → List Cand
  | x :: y :: r => pick x y :: tround r
  | l => l

theorem foldl_tround : ∀ (l : List Cand) (acc : Cand), (tround l).foldl pick acc = l.foldl pick acc
  | x :: y :: r, acc => by
    simp only [tround, List.foldl_cons]
    rw [foldl_tround r, pick_assoc]
  | [_], _ => rfl
  | [], _ => rfl

def tourn : Nat → List Cand → List Cand
  | 0, l => l
  | k+1, l => tourn k (tround l)

/-- **O8.b (tournament refinement)** Any number of pairwise tournament rounds
selects the same candidate as the linear left-to-right argmin. -/
theorem tournament_eq_argmin (k : Nat) (l : List Cand) :
    (tourn k l).foldl pick none = l.foldl pick none := by
  induction k generalizing l with
  | zero => rfl
  | succ k ih => simp only [tourn]; rw [ih, foldl_tround]

theorem foldl_pick_singleton (x : Cand) : [x].foldl pick none = x := by
  cases x <;> rfl

/-! ### Generic argmin facts -/

section Argmin
variable (g : Nat → Cand)

def argminFold (xs : List Nat) (acc : Cand) : Cand := xs.foldl (fun a j => pick a (g j)) acc

theorem argmin_origin : ∀ (xs : List Nat) (acc : Cand) (p : Nat × Nat),
    argminFold g xs acc = some p → acc = some p ∨ ∃ j ∈ xs, g j = some p
  | [], acc, p, h => Or.inl h
  | j :: xs, acc, p, h => by
    rcases argmin_origin xs _ p h with h' | ⟨j', hj', h'⟩
    · rcases pick_cases h' with h'' | h''
      · exact Or.inl h''
      · exact Or.inr ⟨j, by simp, h''⟩
    · exact Or.inr ⟨j', by simp [hj'], h'⟩

theorem argmin_none : ∀ (xs : List Nat) (acc : Cand),
    argminFold g xs acc = none → acc = none ∧ ∀ j ∈ xs, g j = none
  | [], acc, h => ⟨h, by simp⟩
  | j :: xs, acc, h => by
    obtain ⟨h1, h2⟩ := argmin_none xs _ h
    obtain ⟨h3, h4⟩ := pick_none h1
    exact ⟨h3, fun j' hj' => by
      rcases List.mem_cons.1 hj' with rfl | hj'
      · exact h4
      · exact h2 j' hj'⟩

theorem argmin_le : ∀ (xs : List Nat) (acc : Cand) (p : Nat × Nat),
    argminFold g xs acc = some p →
      (∀ q, acc = some q → p.1 ≤ q.1) ∧ (∀ j ∈ xs, ∀ q, g j = some q → p.1 ≤ q.1)
  | [], acc, p, h => ⟨fun q hq => by
      simp only [argminFold, List.foldl] at h; rw [h] at hq; cases hq; exact Nat.le_refl _, by simp⟩
  | j :: xs, acc, p, h => by
    obtain ⟨h1, h2⟩ := argmin_le xs _ p h
    refine ⟨fun q hq => ?_, fun j' hj' q hq => ?_⟩
    · subst hq
      obtain ⟨r, hr⟩ := pick_some_l q (g j)
      have := h1 r hr
      have := (pick_le hr).1 q rfl
      omega
    · rcases List.mem_cons.1 hj' with rfl | hj'
      · obtain ⟨r, hr⟩ := pick_some_r acc q
        rw [← hq] at hr
        have := h1 r hr
        have := (pick_le hr).2 q hq
        omega
      · exact h2 j' hj' q hq

end Argmin

/-! ### The deterministic EDI03 tick -/

section EDI03
variable (cap B : Nat) (op : Nat → Nat → Nat)

/-- Candidate `j` for target `k` at `pc`. -/
def cand (m : Mem) (pc k j : Nat) : Cand :=
  if m.v pc = true ∧ m.v j = true ∧ op pc j = k ∧ m.c pc + m.c j + 1 < B
  then some (m.c pc + m.c j + 1, j) else none

def best (m : Mem) (pc k : Nat) : Cand := argminFold (cand B op m pc k) (List.range cap) none

def writeBit (m : Mem) (pc k : Nat) : Bool :=
  match best cap B op m pc k with
  | some p => !m.v k || decide (p.1 < m.c k)
  | none => false

def bestC (m : Mem) (pc k : Nat) : Nat := ((best cap B op m pc k).map Prod.fst).getD 0
def bestJ (m : Mem) (pc k : Nat) : Nat := ((best cap B op m pc k).map Prod.snd).getD 0

/-- Deterministic EDI03 tick. -/
def step3 (m : Mem) (pc : Nat) : Mem where
  v := fun k => m.v k || writeBit cap B op m pc k
  c := fun k => if writeBit cap B op m pc k then bestC cap B op m pc k else m.c k
  a := fun k => if writeBit cap B op m pc k then pc else m.a k
  b := fun k => if writeBit cap B op m pc k then bestJ cap B op m pc k else m.b k
  leaf := m.leaf

variable {cap B op}

theorem cand_some {m : Mem} {pc k j : Nat} {p : Nat × Nat} (h : cand B op m pc k j = some p) :
    m.v pc = true ∧ m.v j = true ∧ op pc j = k ∧ m.c pc + m.c j + 1 < B ∧
      p = (m.c pc + m.c j + 1, j) := by
  unfold cand at h
  split at h
  · next hc => cases h; exact ⟨hc.1, hc.2.1, hc.2.2.1, hc.2.2.2, rfl⟩
  · contradiction

theorem best_some {m : Mem} {pc k : Nat} {p : Nat × Nat} (h : best cap B op m pc k = some p) :
    p.2 < cap ∧ cand B op m pc k p.2 = some p := by
  rcases argmin_origin _ _ _ p h with h' | ⟨j, hj, h'⟩
  · contradiction
  · have := (cand_some h').2.2.2.2
    subst this
    exact ⟨List.mem_range.1 hj, h'⟩

theorem writeBit_true {m : Mem} {pc k : Nat} (h : writeBit cap B op m pc k = true) :
    ∃ p, best cap B op m pc k = some p ∧ (m.v k = false ∨ p.1 < m.c k) := by
  unfold writeBit at h
  split at h
  · next p hp =>
    refine ⟨p, hp, ?_⟩
    cases hv : m.v k
    · exact Or.inl rfl
    · simp [hv] at h; exact Or.inr h
  · contradiction

/-- **O8.c (refinement)** The deterministic tick satisfies the relational tick
of O07, so all memory invariants (O7) apply to it. -/
theorem step3_is_Step (m : Mem) (pc : Nat) : Step cap B op m pc (step3 cap B op m pc) := by
  refine ⟨rfl, fun k => ?_⟩
  cases hw : writeBit cap B op m pc k
  · left; simp [Unchanged, step3, hw]
  · right
    obtain ⟨p, hp, hdec⟩ := writeBit_true hw
    obtain ⟨hj, hc⟩ := best_some hp
    obtain ⟨vpc, vj, hk, hB, hpe⟩ := cand_some hc
    refine ⟨p.2, hj, vpc, vj, hk, hB, ?_, ?_, ?_, ?_, ?_⟩ <;>
      simp only [step3, hw, if_true, bestC, bestJ, hp, Option.map_some, Option.getD_some, Bool.or_true]
    · rw [hpe]
    · rcases hdec with h | h
      · exact Or.inl h
      · exact Or.inr h

theorem writeBit_bound (hop : ∀ x y, x < cap → y < cap → op x y < cap) {m : Mem} {pc k : Nat}
    (hpc : pc < cap) (h : writeBit cap B op m pc k = true) : k < cap := by
  obtain ⟨p, hp, _⟩ := writeBit_true h
  obtain ⟨hj, hc⟩ := best_some hp
  obtain ⟨_, _, hk, _⟩ := cand_some hc
  exact hk ▸ hop _ _ hpc hj

/-- **O8.d (what no-change certifies)** If the tick at `pc` writes nothing,
the table is closed under NAND relaxation for every pair `(pc, j)`, `j < cap`,
that fits the bound — and nothing more: only the tested operation and the
tested operands are certified. -/
theorem nowrite_closure {m : Mem} {pc : Nat} (h : ∀ k, writeBit cap B op m pc k = false) :
    ∀ j, j < cap → m.v pc = true → m.v j = true → m.c pc + m.c j + 1 < B →
      m.v (op pc j) = true ∧ m.c (op pc j) ≤ m.c pc + m.c j + 1 := by
  intro j hj vpc vj hB
  have hcand : cand B op m pc (op pc j) j = some (m.c pc + m.c j + 1, j) := by
    simp [cand, vpc, vj, hB]
  cases hb : best cap B op m pc (op pc j) with
  | none =>
    have := (argmin_none _ _ _ hb).2 j (List.mem_range.2 hj)
    rw [hcand] at this; contradiction
  | some p =>
    have hle := (argmin_le _ _ _ p hb).2 j (List.mem_range.2 hj) _ hcand
    have hw := h (op pc j)
    unfold writeBit at hw
    rw [hb] at hw
    simp only [Bool.or_eq_false_iff, Bool.not_eq_eq_eq_not, Bool.not_false,
      decide_eq_false_iff_not, Nat.not_lt] at hw
    exact ⟨hw.1, by simp at hle; omega⟩

theorem step3_eq_of_nowrite {m : Mem} {pc : Nat} (h : ∀ k, writeBit cap B op m pc k = false) :
    step3 cap B op m pc = m := by
  cases m
  simp [step3, h]

/-! ### Sweeps and the potential -/

/-- Potential: invalid entries count `B`, valid ones their cost. -/
def pot (cap B : Nat) (m : Mem) : Nat := ((List.range cap).map (fun k => if m.v k then m.c k else B)).sum

/-- One sweep `pc = 0 … cap-1`, returning the final state and whether any tick
wrote (the Python `changed` flag of a full round). -/
def sweepF (cap B : Nat) (op : Nat → Nat → Nat) (m : Mem) : List Nat → Mem × Bool
  | [] => (m, false)
  | pc :: ps =>
    let w := (List.range cap).any (fun k => writeBit cap B op m pc k)
    let r := sweepF cap B op (step3 cap B op m pc) ps
    (r.1, w || r.2)

theorem sum_map_le {f g : Nat → Nat} : ∀ (l : List Nat), (∀ k ∈ l, f k ≤ g k) →
    (l.map f).sum ≤ (l.map g).sum
  | [], _ => Nat.le_refl _
  | k :: l, h => by
    simp only [List.map_cons, List.sum_cons]
    have := sum_map_le l (fun x hx => h x (by simp [hx]))
    have := h k (by simp); omega

theorem sum_map_lt {f g : Nat → Nat} : ∀ (l : List Nat), (∀ k ∈ l, f k ≤ g k) →
    (∃ k ∈ l, f k < g k) → (l.map f).sum < (l.map g).sum
  | [], _, ⟨_, hk, _⟩ => by simp at hk
  | k :: l, h, ⟨k', hk', hlt⟩ => by
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 hk' with rfl | hk'
    · have := sum_map_le l (fun x hx => h x (by simp [hx])); omega
    · have := sum_map_lt l (fun x hx => h x (by simp [hx])) ⟨k', hk', hlt⟩
      have := h k (by simp); omega

theorem term_step {m : Mem} {pc k : Nat} :
    (if (step3 cap B op m pc).v k then (step3 cap B op m pc).c k else B) ≤
      (if m.v k then m.c k else B) ∧
    (writeBit cap B op m pc k = true →
      (if (step3 cap B op m pc).v k then (step3 cap B op m pc).c k else B) <
        (if m.v k then m.c k else B)) := by
  cases hw : writeBit cap B op m pc k
  · simp [step3, hw]
  · obtain ⟨p, hp, hdec⟩ := writeBit_true hw
    obtain ⟨_, hc⟩ := best_some hp
    obtain ⟨_, _, _, hB, hpe⟩ := cand_some hc
    have hlt : (if (step3 cap B op m pc).v k then (step3 cap B op m pc).c k else B) <
        (if m.v k then m.c k else B) := by
      simp only [step3, hw, Bool.or_true, if_true, bestC, hp, Option.map_some, Option.getD_some]
      cases hv : m.v k
      · simp; rw [hpe]; exact hB
      · rcases hdec with h | h
        · rw [hv] at h; contradiction
        · simpa using h
    exact ⟨Nat.le_of_lt hlt, fun _ => hlt⟩

theorem pot_step (m : Mem) (pc : Nat) :
    pot cap B (step3 cap B op m pc) ≤ pot cap B m ∧
    ((List.range cap).any (fun k => writeBit cap B op m pc k) = true →
      pot cap B (step3 cap B op m pc) < pot cap B m) := by
  refine ⟨sum_map_le _ (fun k _ => term_step.1), fun h => ?_⟩
  rw [List.any_eq_true] at h
  obtain ⟨k, hk, hw⟩ := h
  exact sum_map_lt _ (fun k _ => term_step.1) ⟨k, hk, term_step.2 hw⟩

theorem sweep_pot (m : Mem) : ∀ ps : List Nat,
    pot cap B (sweepF cap B op m ps).1 ≤ pot cap B m ∧
    ((sweepF cap B op m ps).2 = true → pot cap B (sweepF cap B op m ps).1 < pot cap B m)
  | [] => ⟨Nat.le_refl _, by simp [sweepF]⟩
  | pc :: ps => by
    obtain ⟨h1, h2⟩ := pot_step (cap := cap) (B := B) (op := op) m pc
    obtain ⟨h3, h4⟩ := sweep_pot (step3 cap B op m pc) ps
    refine ⟨by simp only [sweepF]; omega, fun h => ?_⟩
    simp only [sweepF, Bool.or_eq_true] at h ⊢
    rcases h with h | h
    · have := h2 h; omega
    · have := h4 h; omega

theorem sweep_nochange (hop : ∀ x y, x < cap → y < cap → op x y < cap) (m : Mem) :
    ∀ ps : List Nat, (∀ pc ∈ ps, pc < cap) → (sweepF cap B op m ps).2 = false →
      (sweepF cap B op m ps).1 = m ∧ ∀ pc ∈ ps, ∀ k, writeBit cap B op m pc k = false
  | [], _, _ => ⟨rfl, by simp⟩
  | pc :: ps, hps, h => by
    simp only [sweepF, Bool.or_eq_false_iff] at h
    have hpc : pc < cap := hps pc (by simp)
    have hall : ∀ k, writeBit cap B op m pc k = false := by
      intro k
      cases hw : writeBit cap B op m pc k
      · rfl
      · have hk := writeBit_bound hop hpc hw
        have := h.1
        rw [List.any_eq_false] at this
        exact absurd hw (by simpa using this k (List.mem_range.2 hk))
    have heq := step3_eq_of_nowrite hall
    rw [heq] at h
    obtain ⟨r1, r2⟩ := sweep_nochange hop m ps (fun x hx => hps x (by simp [hx])) h.2
    refine ⟨by simp only [sweepF]; rw [heq]; exact r1, fun pc' hpc' => ?_⟩
    rcases List.mem_cons.1 hpc' with rfl | hpc'
    · exact hall
    · exact r2 pc' hpc'

theorem sweep_inv (hop : ∀ x y, x < cap → y < cap → op x y < cap) {isLeaf : Nat → Bool} :
    ∀ (m : Mem) (ps : List Nat), (∀ pc ∈ ps, pc < cap) → MemInv cap B op isLeaf m →
      MemInv cap B op isLeaf (sweepF cap B op m ps).1 ∧ (sweepF cap B op m ps).1.leaf = m.leaf
  | _, [], _, I => ⟨I, rfl⟩
  | m, pc :: ps, hps, I => by
    have I' := step_preserves_inv hop (hps pc (by simp)) I (step3_is_Step m pc)
    obtain ⟨h1, h2⟩ := sweep_inv hop _ ps (fun x hx => hps x (by simp [hx])) I'
    exact ⟨h1, by simpa [step3] using h2⟩

/-- Full sweep. -/
def sweep (cap B : Nat) (op : Nat → Nat → Nat) (m : Mem) : Mem × Bool := sweepF cap B op m (List.range cap)

/-- Sweeps iterated: the EDI03 run measured in rounds. -/
def rounds (cap B : Nat) (op : Nat → Nat → Nat) (m : Mem) : Nat → Mem
  | 0 => m
  | t+1 => rounds cap B op (sweep cap B op m).1 t

theorem pot_bound {isLeaf : Nat → Bool} (m : Mem) (I : MemInv cap B op isLeaf m) :
    pot cap B m ≤ cap * B := by
  unfold pot
  have : ∀ l : List Nat, ((l.map fun k => if m.v k then m.c k else B)).sum ≤ l.length * B := by
    intro l; induction l with
    | nil => simp
    | cons k l ih =>
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
      have : (if m.v k then m.c k else B) ≤ B := by
        split
        · next hv => exact Nat.le_of_lt (I.costB k hv)
        · exact Nat.le_refl _
      omega
  simpa using this (List.range cap)

/-- **O8.e Bounded sweep ranking.**  From any invariant state, EDI03 reaches a
no-change sweep within `pot m₀ ≤ cap·B` rounds. -/
theorem edi03_terminates (hop : ∀ x y, x < cap → y < cap → op x y < cap) {isLeaf : Nat → Bool} :
    ∀ m : Mem, MemInv cap B op isLeaf m →
      ∃ t, t ≤ pot cap B m ∧ (sweep cap B op (rounds cap B op m t)).2 = false := by
  intro m
  suffices H : ∀ n (m : Mem), pot cap B m ≤ n → MemInv cap B op isLeaf m →
      ∃ t, t ≤ pot cap B m ∧ (sweep cap B op (rounds cap B op m t)).2 = false
    from H _ m (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro m hp I
    cases hs : (sweep cap B op m).2
    · exact ⟨0, Nat.zero_le _, hs⟩
    · have := (sweep_pot (op := op) m (List.range cap)).2 hs; simp only [sweep] at *; omega
  | succ n ih =>
    intro m hp I
    cases hs : (sweep cap B op m).2
    · exact ⟨0, Nat.zero_le _, hs⟩
    · have hlt := (sweep_pot (op := op) m (List.range cap)).2 hs
      have I' := (sweep_inv hop m (List.range cap) (fun x hx => List.mem_range.1 hx) I).1
      obtain ⟨t, ht, hfix⟩ := ih _ (by simp only [sweep] at *; omega) I'
      exact ⟨t + 1, by simp only [sweep] at *; omega, hfix⟩

theorem rounds_inv (hop : ∀ x y, x < cap → y < cap → op x y < cap) {isLeaf : Nat → Bool} :
    ∀ t (m : Mem), MemInv cap B op isLeaf m →
      MemInv cap B op isLeaf (rounds cap B op m t) ∧
        (rounds cap B op m t).leaf = m.leaf
  | 0, _, I => ⟨I, rfl⟩
  | t+1, m, I => by
    obtain ⟨I', hl⟩ := sweep_inv hop m (List.range cap) (fun x hx => List.mem_range.1 hx) I
    obtain ⟨h1, h2⟩ := rounds_inv hop t _ I'
    exact ⟨h1, h2.trans hl⟩

/-- **O8.f′ Every no-change round is optimal.**  For the EDI03 initial state,
the table at *any* round `t` whose sweep writes nothing — in particular the
first one, where the Python machine raises `halt` — is the exact minimum
NAND-tree cost table. -/
theorem edi03_nochange_round_optimal (hop : ∀ x y, x < cap → y < cap → op x y < cap)
    (isLeaf : Nat → Bool) (hleaf : ∀ k, isLeaf k = true → k < cap) (hB : 0 < B)
    (m₀ : Mem) (hv₀ : ∀ k, m₀.v k = isLeaf k) (hl₀ : ∀ k, m₀.leaf k = isLeaf k)
    (hc₀ : ∀ k, isLeaf k = true → m₀.c k = 0) (t : Nat)
    (hfix : (sweep cap B op (rounds cap B op m₀ t)).2 = false) (s : Nat) :
    let m := rounds cap B op m₀ t
    (m.v s = true ↔ ∃ tr : Tree Nat, tr.sem id op = s ∧ tr.cost (leafCost B isLeaf) 1 < B) ∧
    (m.v s = true → (∃ tr : Tree Nat, tr.sem id op = s ∧ tr.cost (leafCost B isLeaf) 1 = m.c s) ∧
      ∀ tr : Tree Nat, tr.sem id op = s → m.c s ≤ tr.cost (leafCost B isLeaf) 1) := by
  have I₀ : MemInv cap B op isLeaf m₀ := by
    constructor
    · intro k hv; rw [hv₀] at hv; exact hleaf k hv
    · intro k hv; rw [hv₀] at hv; rw [hc₀ k hv]; exact hB
    · intro k hl; rw [hl₀] at hl; exact ⟨by rw [hv₀]; exact hl, hc₀ k hl, hl⟩
    · intro k hv hnl; rw [hv₀] at hv; rw [hl₀] at hnl; rw [hv] at hnl; contradiction
  obtain ⟨I, hl⟩ := rounds_inv hop t m₀ I₀
  generalize rounds cap B op m₀ t = m at I hl hfix ⊢
  obtain ⟨_, hnw⟩ := sweep_nochange hop m (List.range cap) (fun x hx => List.mem_range.1 hx) hfix
  have hC : Closed id (leafCost B isLeaf) op 1 B m.v m.c := by
    constructor
    · intro l hlc
      have hL : isLeaf l = true := by
        unfold leafCost at hlc; cases h : isLeaf l <;> simp_all
      have hfl : m.leaf l = true := by rw [hl, hl₀]; exact hL
      obtain ⟨hv, hc, _⟩ := I.leafOk l hfl
      exact ⟨hv, by simp [leafCost, hL, hc]⟩
    · intro a b va vb hab
      exact nowrite_closure (hnw a (List.mem_range.2 (I.bound a va))) b (I.bound b vb) va vb hab
  have hW : WitnessSound id (leafCost B isLeaf) op 1 m.v m.c := by
    intro k hv
    cases hlk : m.leaf k
    · right
      obtain ⟨_, _, va, vb, hop', hcost⟩ := I.node k hv hlk
      exact ⟨m.a k, m.b k, hop', va, vb, hcost⟩
    · left
      obtain ⟨_, hc, hL⟩ := I.leafOk k hlk
      exact ⟨k, rfl, by simp [leafCost, hL]⟩
  exact bellman_exact (Nat.le_refl 1) hC hW I.costB s

/-- **O8.f / O6 / O7 combined — EDI03 halted-table optimality.**  Start EDI03
with exactly the leaves valid (cost 0, leaf flag set) and every other address
invalid.  Within `cap·B` rounds a no-change round occurs, and the table at that
round is the exact minimum NAND-tree cost table: an address is valid iff some
NAND tree over the leaves with cost `< B` computes it, the stored cost is
attained, and no tree computing it is cheaper. -/
theorem edi03_halted_table_optimal (hop : ∀ x y, x < cap → y < cap → op x y < cap)
    (isLeaf : Nat → Bool) (hleaf : ∀ k, isLeaf k = true → k < cap) (hB : 0 < B)
    (m₀ : Mem) (hv₀ : ∀ k, m₀.v k = isLeaf k) (hl₀ : ∀ k, m₀.leaf k = isLeaf k)
    (hc₀ : ∀ k, isLeaf k = true → m₀.c k = 0) :
    ∃ t, t ≤ cap * B ∧
      (sweep cap B op (rounds cap B op m₀ t)).2 = false ∧
      ∀ s, let m := rounds cap B op m₀ t
        (m.v s = true ↔ ∃ tr : Tree Nat, tr.sem id op = s ∧ tr.cost (leafCost B isLeaf) 1 < B) ∧
        (m.v s = true → (∃ tr : Tree Nat, tr.sem id op = s ∧ tr.cost (leafCost B isLeaf) 1 = m.c s) ∧
          ∀ tr : Tree Nat, tr.sem id op = s → m.c s ≤ tr.cost (leafCost B isLeaf) 1) := by
  have I₀ : MemInv cap B op isLeaf m₀ := by
    constructor
    · intro k hv; rw [hv₀] at hv; exact hleaf k hv
    · intro k hv; rw [hv₀] at hv; rw [hc₀ k hv]; exact hB
    · intro k hl; rw [hl₀] at hl; exact ⟨by rw [hv₀]; exact hl, hc₀ k hl, hl⟩
    · intro k hv hnl; rw [hv₀] at hv; rw [hl₀] at hnl; rw [hv] at hnl; contradiction
  obtain ⟨t, ht, hfix⟩ := edi03_terminates hop m₀ I₀
  exact ⟨t, Nat.le_trans ht (pot_bound m₀ I₀), hfix,
    edi03_nochange_round_optimal hop isLeaf hleaf hB m₀ hv₀ hl₀ hc₀ t hfix⟩

end EDI03

end EDI
