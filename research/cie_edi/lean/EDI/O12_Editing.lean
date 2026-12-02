/-
  EDI-M01 obligation 12 — transactional editing (EDI04).

  Python state (audited, EDI04 `Machine`): two predicate modules, each a fixed
  straight-line NAND program over wires `0..3` = `x, y, 0, 1` and wires `4+i`
  (gate `i`); an output address `out[j]` (initially the last wire), `done[j]`,
  `commits[j]`.  A tick:
    choose = ¬done[1] ∧ (done[0] ∨ out[0] < out[1])   (larger output first,
                                                      ties → module 0)
    evaluate every wire of the chosen module on the four local assignments,
    valid[w] = (lanes(w) = lanes(out)) ∧ w < out, pick = first(valid),
    commit `out := pick` if found, else set `done`.
  Reads use a one-hot address decoder, so an address `≥` the number of wires
  computed so far reads 0.

  What is edited: the *output reference* of synthetic, controller-shaped
  predicate modules.  The program, the scheduler and every other piece of
  operative logic are fixed; nothing here edits the optimizer that performs the
  edit (no self-modification of the editing procedure).
-/
import EDI.O11_ProofCalculus
import EDI.O08_Termination

namespace EDI

abbrev Prog := List (Nat × Nat)

/-- Wire values of a program on input `(x, y)`, with EDI04's neural read
(out-of-range addresses read `false`). -/
def wires (p : Prog) (x y : Bool) : List Bool :=
  p.foldl (fun v g => v ++ [bnand (v.getD g.1 false) (v.getD g.2 false)]) [x, y, false, true]

def wire (p : Prog) (w : Nat) (x y : Bool) : Bool := (wires p x y).getD w false

/-- The four local lanes, in EDI04's order `(0,0), (0,1), (1,0), (1,1)`. -/
def lanes : List (Bool × Bool) := [(false, false), (false, true), (true, false), (true, true)]

def wtab (p : Prog) (w : Nat) : List Bool := lanes.map fun xy => wire p w xy.1 xy.2

/-- Ascending search `i, i+1, …, i+k-1` for the first index satisfying `P`. -/
def findFrom (P : Nat → Bool) : Nat → Nat → Option Nat
  | _, 0 => none
  | i, k+1 => if P i then some i else findFrom P (i+1) k

theorem findFrom_some (P : Nat → Bool) : ∀ k i w, findFrom P i k = some w →
    i ≤ w ∧ w < i + k ∧ P w = true ∧ ∀ u, i ≤ u → u < w → P u = false
  | 0, i, w, h => by simp [findFrom] at h
  | k+1, i, w, h => by
    simp only [findFrom] at h
    split at h
    · next hp => cases h; exact ⟨Nat.le_refl _, by omega, hp, fun u h1 h2 => by omega⟩
    · next hp =>
      obtain ⟨h1, h2, h3, h4⟩ := findFrom_some P k (i+1) w h
      refine ⟨by omega, by omega, h3, fun u hu hw => ?_⟩
      by_cases hui : u = i
      · subst hui; simpa using hp
      · exact h4 u (by omega) hw

theorem findFrom_none (P : Nat → Bool) : ∀ k i, findFrom P i k = none →
    ∀ u, i ≤ u → u < i + k → P u = false
  | 0, i, _, u, h1, h2 => by omega
  | k+1, i, h, u, h1, h2 => by
    simp only [findFrom] at h
    split at h
    · contradiction
    · next hp =>
      by_cases hui : u = i
      · subst hui; simpa using hp
      · exact findFrom_none P k (i+1) h u (by omega) (by omega)

/-- Earliest wire below `old` with the same local lanes (EDI04 `first(valid)`). -/
def firstEq (p : Prog) (old : Nat) : Option Nat :=
  findFrom (fun w => wtab p w == wtab p old) 0 old

/-- Per-module transactional state. -/
structure ModState where
  out : Nat
  done : Bool
  committed : Bool
  deriving DecidableEq, Repr

/-- One transaction on a module: commit the earliest equivalent earlier wire,
or record "no improvement" and leave the output untouched. -/
def edit (p : Prog) (s : ModState) : ModState :=
  match firstEq p s.out with
  | some w => { s with out := w, committed := true }
  | none => { s with done := true }

/-! ### Validity, preservation, strict decrease, atomicity -/

theorem firstEq_spec {p : Prog} {old w : Nat} (h : firstEq p old = some w) :
    w < old ∧ wtab p w = wtab p old ∧ ∀ u, u < w → wtab p u ≠ wtab p old := by
  obtain ⟨_, h2, h3, h4⟩ := findFrom_some _ old 0 w h
  refine ⟨by omega, by simpa using h3, fun u hu heq => ?_⟩
  have := h4 u (Nat.zero_le _) hu
  simp [heq] at this

theorem firstEq_none {p : Prog} {old : Nat} (h : firstEq p old = none) :
    ∀ w, w < old → wtab p w ≠ wtab p old := by
  intro w hw heq
  have := findFrom_none _ old 0 h w (Nat.zero_le _) (by omega)
  simp [heq] at this

theorem module_fn_of_wtab {p : Prog} {w w' : Nat} (h : wtab p w = wtab p w') :
    ∀ x y, wire p w x y = wire p w' x y := by
  intro x y
  simp only [wtab, lanes, List.map_cons, List.map_nil, List.cons.injEq] at h
  cases x <;> cases y <;> simp_all

/-- **O12.a Transaction semantics.**  A transaction either commits — the new
output is an earlier wire (strict decrease of the address proxy) computing the
same Boolean function of the module inputs (validity + preservation) — or rolls
back to the identical output with only the `done` flag set. -/
theorem edit_transaction (p : Prog) (s : ModState) :
    (∃ w, edit p s = { s with out := w, committed := true } ∧ w < s.out ∧
        ∀ x y, wire p w x y = wire p s.out x y) ∨
    (edit p s = { s with done := true } ∧ ∀ w, w < s.out → wtab p w ≠ wtab p s.out) := by
  unfold edit
  cases h : firstEq p s.out with
  | some w =>
    obtain ⟨hlt, heq, _⟩ := firstEq_spec h
    exact Or.inl ⟨w, rfl, hlt, module_fn_of_wtab heq⟩
  | none =>
    exact Or.inr ⟨rfl, firstEq_none h⟩

/-- **O12.b Idempotence.**  After a commit to the earliest equivalent wire, the
next transaction on that module finds no improvement (explains EDI04's exact
240 commits / 240 no-improvement decisions over 120 two-module trials). -/
theorem edit_idempotent (p : Prog) (s : ModState) (w : Nat) (h : firstEq p s.out = some w) :
    firstEq p w = none := by
  obtain ⟨_, heq, hmin⟩ := firstEq_spec h
  cases h' : firstEq p w with
  | none => rfl
  | some u =>
    obtain ⟨hu, hequ, _⟩ := firstEq_spec h'
    exact absurd (hequ.trans heq) (hmin u hu)

/-! ### Two-module machine: scheduler, framing, termination -/

structure M2 where
  m0 : ModState
  m1 : ModState
  deriving DecidableEq, Repr

def chooseOne (st : M2) : Bool := !st.m1.done && (st.m0.done || decide (st.m0.out < st.m1.out))

def halted (st : M2) : Bool := st.m0.done && st.m1.done

def tick (p0 p1 : Prog) (st : M2) : M2 :=
  if chooseOne st then { st with m1 := edit p1 st.m1 } else { st with m0 := edit p0 st.m0 }

/-- Frame: a tick touches exactly one module. -/
theorem tick_frame (p0 p1 : Prog) (st : M2) :
    (chooseOne st = true ∧ (tick p0 p1 st).m0 = st.m0) ∨
    (chooseOne st = false ∧ (tick p0 p1 st).m1 = st.m1) := by
  unfold tick; cases h : chooseOne st <;> simp

/-- Scheduler never selects a finished module unless both are finished. -/
theorem chosen_not_done (st : M2) (h : halted st = false) :
    (chooseOne st = true → st.m1.done = false) ∧ (chooseOne st = false → st.m0.done = false) := by
  unfold chooseOne halted at *
  cases h0 : st.m0.done <;> cases h1 : st.m1.done <;> simp_all

/-- Module-local invariant: a committed module's output is already earliest. -/
def ModInv (p : Prog) (s : ModState) : Prop := s.committed = true → firstEq p s.out = none

theorem edit_inv (p : Prog) (s : ModState) (I : ModInv p s) : ModInv p (edit p s) := by
  unfold edit ModInv
  cases h : firstEq p s.out with
  | some w => intro _; exact edit_idempotent p s w h
  | none => intro hc; exact I hc

/-- Transaction budget per module: 2 before any edit, 1 after a commit, 0 once
done. -/
def budget (p : Prog) (s : ModState) : Nat := if s.done then 0 else if s.committed then 1 else 2

theorem budget_zero {p : Prog} {s : ModState} (h : budget p s = 0) : s.done = true := by
  unfold budget at h
  split at h
  · assumption
  · split at h <;> omega

theorem edit_budget (p : Prog) (s : ModState) (I : ModInv p s) (hd : s.done = false) :
    budget p (edit p s) < budget p s := by
  unfold edit budget
  cases h : firstEq p s.out with
  | some w =>
    simp only [hd]
    cases hc : s.committed
    · simp
    · rw [I hc] at h; contradiction
  | none => simp [hd]; split <;> omega

/-- **O12.c Termination.**  From any state satisfying the module invariants
(in particular the EDI04 initial state: nothing committed, nothing done), the
two-module editor halts within 4 ticks. -/
theorem m2_terminates (p0 p1 : Prog) :
    ∀ (st : M2), ModInv p0 st.m0 → ModInv p1 st.m1 →
      ∃ k, k ≤ budget p0 st.m0 + budget p1 st.m1 ∧ halted (iter (fun s => if halted s then s else tick p0 p1 s) k st) = true := by
  intro st
  suffices H : ∀ n (st : M2), budget p0 st.m0 + budget p1 st.m1 ≤ n → ModInv p0 st.m0 → ModInv p1 st.m1 →
      ∃ k, k ≤ budget p0 st.m0 + budget p1 st.m1 ∧
        halted (iter (fun s => if halted s then s else tick p0 p1 s) k st) = true from H _ st (Nat.le_refl _)
  intro n
  induction n with
  | zero =>
    intro st hb _ _
    have h0 := budget_zero (p := p0) (s := st.m0) (by omega)
    have h1 := budget_zero (p := p1) (s := st.m1) (by omega)
    exact ⟨0, Nat.zero_le _, by simp [iter, halted, h0, h1]⟩
  | succ n ih =>
    intro st hb I0 I1
    cases hh : halted st
    · have hc := chosen_not_done st hh
      cases hch : chooseOne st
      · have hd := hc.2 hch
        have hlt := edit_budget p0 st.m0 I0 hd
        obtain ⟨k, hk, hk'⟩ := ih { st with m0 := edit p0 st.m0 } (by simp; omega)
          (edit_inv p0 _ I0) I1
        refine ⟨k + 1, by simp at hk; omega, ?_⟩
        simp only [iter, hh, Bool.false_eq_true, if_false, tick, hch]
        exact hk'
      · have hd := hc.1 hch
        have hlt := edit_budget p1 st.m1 I1 hd
        obtain ⟨k, hk, hk'⟩ := ih { st with m1 := edit p1 st.m1 } (by simp; omega)
          I0 (edit_inv p1 _ I1)
        refine ⟨k + 1, by simp at hk; omega, ?_⟩
        simp only [iter, hh, Bool.false_eq_true, if_false, tick, hch]
        exact hk'
    · exact ⟨0, Nat.zero_le _, hh⟩

/-! ### The address is only a proxy for cost -/

/-- Live gate cone of a wire (gate wire indices reachable from it). -/
def live (p : Prog) : Nat → Nat → List Nat
  | 0, _ => []
  | f+1, w =>
    if w < 4 then [] else
      match p[w - 4]? with
      | some (a, b) => w :: (live p f a ++ live p f b)
      | none => []

def liveSize (p : Prog) (w : Nat) : Nat := ((live p (w + 1) w).eraseDups).length

/-- A well-formed module: gate `i` reads only wires `< 4 + i`. -/
def WellFormed (p : Prog) : Prop := ∀ i, (h : i < p.length) → p[i].1 < 4 + i ∧ p[i].2 < 4 + i

instance (p : Prog) : Decidable (WellFormed p) := by unfold WellFormed; infer_instance

/-- Counterexample program: `w4 = NAND(0,0) = 1`, `w5 = NAND(w4, x) = ¬x`,
`w6 = NAND(x, x) = ¬x`. -/
def proxyCE : Prog := [(2, 2), (4, 0), (0, 0)]

/-- **O12.d (prefix length is only a proxy)** EDI04's editor, starting from
output 6, commits to the earlier equivalent wire 5 — a strict decrease of the
address — but the live NAND cone grows from 1 gate to 2. -/
theorem address_proxy_counterexample :
    WellFormed proxyCE ∧
    edit proxyCE ⟨6, false, false⟩ = ⟨5, false, true⟩ ∧
    liveSize proxyCE 6 = 1 ∧ liveSize proxyCE 5 = 2 := by
  decide

/-- **O12.e (address bounds)** Without well-formedness, EDI04's neural read
silently returns 0 for a forward reference: gate 0 reading wire 5 yields the
constant 1 rather than an error. -/
theorem forward_reference_reads_zero :
    ¬ WellFormed [(5, 5)] ∧ wtab [(5, 5)] 4 = [true, true, true, true] := by
  decide

end EDI
