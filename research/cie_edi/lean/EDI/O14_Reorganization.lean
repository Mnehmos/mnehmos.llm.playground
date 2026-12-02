/-
  EDI-M01 obligation 14 — reorganization of shared DAG memory.

  A store is a list of nodes; node `k` is a leaf formula or a NAND gate reading
  two *earlier* nodes (dependency integrity).  Under purity (evaluation is a
  function of the node and its inputs), sharing a node among consumers is sound
  (DAG evaluation = evaluation of the unfolded tree), equivalent node
  replacement preserves every node's interface, and reclamation of nodes that
  no live node depends on preserves every live node.
-/
import EDI.O15_Abstraction

namespace EDI
open Expr

inductive Node where
  | leaf (e : Expr)
  | gate (i j : Nat)
  deriving DecidableEq, Repr

abbrev Store := List Node

def Store.node (s : Store) (k : Nat) : Node := s.getD k (.leaf (const false))

/-- Dependency integrity: every gate reads strictly earlier nodes. -/
def Integrity (s : Store) : Prop := ∀ k i j, s.node k = .gate i j → i < k ∧ j < k

/-- Evaluation of node `k` (fuel-bounded; fuel `k+1` suffices under integrity). -/
def evalD (s : Store) (ρ : Nat → Bool) : Nat → Nat → Bool
  | 0, _ => false
  | f+1, k =>
    match s.node k with
    | .leaf e => e.eval ρ
    | .gate i j => bnand (evalD s ρ f i) (evalD s ρ f j)

/-- Unfold node `k` into a tree (sharing duplicated). -/
def unfold (s : Store) : Nat → Nat → Expr
  | 0, _ => const false
  | f+1, k =>
    match s.node k with
    | .leaf e => e
    | .gate i j => nand (unfold s f i) (unfold s f j)

/-- **O14.a Shared reuse is sound under purity.**  Evaluating the DAG (each
shared node used by several consumers) equals evaluating its unfolded tree. -/
theorem evalD_unfold (s : Store) (ρ : Nat → Bool) : ∀ f k, evalD s ρ f k = (unfold s f k).eval ρ
  | 0, _ => rfl
  | f+1, k => by
    simp only [evalD, unfold]
    split <;> simp [evalD_unfold s ρ f]

/-- Fuel independence above the node index, under integrity. -/
theorem evalD_fuel {s : Store} (hI : Integrity s) (ρ : Nat → Bool) :
    ∀ f f' k, k < f → k < f' → evalD s ρ f k = evalD s ρ f' k
  | 0, _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | _, 0, _, _, h => absurd h (Nat.not_lt_zero _)
  | f+1, f'+1, k, h, h' => by
    simp only [evalD]
    split
    · rfl
    · next i j hn =>
      obtain ⟨hi, hj⟩ := hI k i j hn
      rw [evalD_fuel hI ρ f f' i (by omega) (by omega), evalD_fuel hI ρ f f' j (by omega) (by omega)]

def val (s : Store) (ρ : Nat → Bool) (k : Nat) : Bool := evalD s ρ (k + 1) k

theorem val_gate {s : Store} (hI : Integrity s) (ρ) {k i j : Nat} (h : s.node k = .gate i j) :
    val s ρ k = bnand (val s ρ i) (val s ρ j) := by
  obtain ⟨hi, hj⟩ := hI k i j h
  show evalD s ρ (k+1) k = bnand (evalD s ρ (i+1) i) (evalD s ρ (j+1) j)
  rw [evalD.eq_2]
  simp only [h]
  rw [evalD_fuel hI ρ k (i+1) i (by omega) (by omega), evalD_fuel hI ρ k (j+1) j (by omega) (by omega)]

theorem val_leaf {s : Store} (ρ) {k : Nat} {e : Expr} (h : s.node k = .leaf e) : val s ρ k = e.eval ρ := by
  simp [val, evalD, h]

/-- **O14.b Interface preservation under node replacement.**  Replacing node
`r` by a different node with the same value (reading only earlier nodes)
leaves the value of *every* node unchanged. -/
theorem replace_preserves {s s' : Store} (hI : Integrity s) (hI' : Integrity s') (r : Nat)
    (hsame : ∀ k, k ≠ r → s'.node k = s.node k)
    (hr : ∀ ρ, val s' ρ r = val s ρ r) : ∀ ρ k, val s' ρ k = val s ρ k := by
  intro ρ k
  induction k using Nat.strongRecOn with
  | _ k ih =>
    by_cases hk : k = r
    · subst hk; exact hr ρ
    · have hn := hsame k hk
      cases h : s.node k with
      | leaf e => rw [val_leaf ρ (hn.trans h), val_leaf ρ h]
      | gate i j =>
        obtain ⟨hi, hj⟩ := hI k i j h
        rw [val_gate hI' ρ (hn.trans h), val_gate hI ρ h, ih i hi, ih j hj]

/-- Reclaim (tombstone) every node in `T`. -/
def reclaim (s : Store) (T : Nat → Bool) : Store :=
  (List.range s.length).map fun k => if T k then .leaf (const false) else s.node k

theorem reclaim_node (s : Store) (T : Nat → Bool) (k : Nat) :
    (reclaim s T).node k = if T k then .leaf (const false) else s.node k := by
  unfold reclaim Store.node
  by_cases hk : k < s.length
  · simp [List.getD_eq_getElem?_getD, hk]
  · simp only [List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by omega)]
    split <;> rfl

/-- **O14.c Reclamation with dependency integrity.**  If no live node (outside
`T`) reads a reclaimed node, reclaiming `T` preserves the value of every live
node. -/
theorem reclaim_preserves {s : Store} (hI : Integrity s) (T : Nat → Bool)
    (hclosed : ∀ k i j, T k = false → s.node k = .gate i j → T i = false ∧ T j = false) :
    ∀ ρ k, T k = false → val (reclaim s T) ρ k = val s ρ k := by
  have hI' : Integrity (reclaim s T) := by
    intro k i j h
    rw [reclaim_node] at h
    split at h
    · contradiction
    · exact hI k i j h
  intro ρ k
  induction k using Nat.strongRecOn with
  | _ k ih =>
    intro hk
    have hn : (reclaim s T).node k = s.node k := by rw [reclaim_node, hk]; rfl
    cases h : s.node k with
    | leaf e => rw [val_leaf ρ (hn.trans h), val_leaf ρ h]
    | gate i j =>
      obtain ⟨hi, hj⟩ := hI k i j h
      obtain ⟨ti, tj⟩ := hclosed k i j hk h
      rw [val_gate hI' ρ (hn.trans h), val_gate hI ρ h, ih i hi ti, ih j hj tj]

/-- XOR as a shared DAG: `t = NAND(x₀,x₁)`, `u = NAND(x₀,t)`, `w = NAND(x₁,t)`,
`out = NAND(u,w)`. -/
def xorStore : Store :=
  [.leaf (var 0), .leaf (var 1), .gate 0 1, .gate 0 2, .gate 1 2, .gate 3 4]

/-- **O14.d (reclaiming a live dependency breaks integrity)** Tombstoning node
2 of the XOR DAG while node 5 still depends on it changes node 5's value. -/
theorem reclaim_live_dependency_breaks :
    val (reclaim xorStore (fun k => k == 2)) (fun i => i == 0) 5 ≠ val xorStore (fun i => i == 0) 5 := by
  decide

/-- **O14.e (sharing beats tree cost)** The XOR DAG uses 4 NAND nodes; its
unfolded tree has 5 NAND cells, and the DAG computes XOR. -/
theorem xor_dag_vs_tree :
    (xorStore.filter fun n => match n with | .gate _ _ => true | .leaf _ => false).length = 4 ∧
    (unfold xorStore 6 5).size = 5 ∧
    ∀ x y : Bool, val xorStore (fun i => if i = 0 then x else y) 5 = (x != y) := by
  decide

/-! ### Lifecycle cost -/

/-- **O14.f Lifecycle inequality.**  A reorganization with one-time cost `R`
that lowers per-use cost from `b + δ` to `b` pays off over `u` uses exactly when
`R ≤ u·δ`. -/
theorem lifecycle (R b δ u : Nat) : R + u * b ≤ u * (b + δ) ↔ R ≤ u * δ := by
  rw [Nat.mul_add]; omega

/-- Without a per-use saving, a reorganization with positive one-time cost
never pays off, however many uses follow. -/
theorem lifecycle_no_saving (R a b u : Nat) (hab : a ≤ b) (hR : 0 < R) : u * a < R + u * b := by
  have := Nat.mul_le_mul_left u hab
  omega

end EDI
