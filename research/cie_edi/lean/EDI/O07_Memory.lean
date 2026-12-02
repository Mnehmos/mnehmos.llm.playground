/-
  EDI-M01 obligation 7 — executable memory of EDI03.

  Python state (audited, EDI03 `Computer`): for every address `k < cap = 2^(2^n)`
  (the address *is* the truth table of the stored function) there are
  `v[k]` (valid), `c[k]` (8-bit cost), `a[k]`, `b[k]` (child addresses, `w`-bit
  vectors, hence `< cap` by width) and `leaf[k]`.  A tick at `pc` may write any
  target `k = NAND(pc, j)` with `a[k] := pc`, `b[k] := j`,
  `c[k] := c[pc] + c[j] + 1` provided `v[pc]`, `v[j]`, no 8-bit carry, and
  (`¬v[k]` or strictly cheaper).  Several targets may be written in one tick,
  all computed from the pre-tick state.

  `Step` below is exactly that per-tick write relation (all targets at once).
  The deterministic tournament that chooses `j` refines it (O08).
-/
import EDI.O06_Bellman

namespace EDI

structure Mem where
  v : Nat → Bool
  c : Nat → Nat
  a : Nat → Nat
  b : Nat → Nat
  leaf : Nat → Bool

section Memory
variable (cap B : Nat) (op : Nat → Nat → Nat) (isLeaf : Nat → Bool)

/-- Target `k` unchanged by a tick. -/
def Unchanged (m m' : Mem) (k : Nat) : Prop :=
  m'.v k = m.v k ∧ m'.c k = m.c k ∧ m'.a k = m.a k ∧ m'.b k = m.b k

/-- Target `k` written at `pc` from child `j`. -/
def Written (m m' : Mem) (pc k : Nat) : Prop :=
  ∃ j, j < cap ∧ m.v pc = true ∧ m.v j = true ∧ op pc j = k ∧
    m.c pc + m.c j + 1 < B ∧ m'.c k = m.c pc + m.c j + 1 ∧
    (m.v k = false ∨ m'.c k < m.c k) ∧ m'.v k = true ∧ m'.a k = pc ∧ m'.b k = j

/-- One EDI03 tick at program counter `pc` (parallel writes, old-state reads). -/
def Step (m : Mem) (pc : Nat) (m' : Mem) : Prop :=
  m'.leaf = m.leaf ∧ ∀ k, Unchanged m m' k ∨ Written cap B op m m' pc k

/-- Memory invariant: semantic addressing, bounds, child validity, strict cost
decrease along child pointers, untouchable leaves. -/
structure MemInv (m : Mem) : Prop where
  bound : ∀ k, m.v k = true → k < cap
  costB : ∀ k, m.v k = true → m.c k < B
  leafOk : ∀ k, m.leaf k = true → m.v k = true ∧ m.c k = 0 ∧ isLeaf k = true
  node : ∀ k, m.v k = true → m.leaf k = false →
    m.a k < cap ∧ m.b k < cap ∧ m.v (m.a k) = true ∧ m.v (m.b k) = true ∧
    op (m.a k) (m.b k) = k ∧ m.c (m.a k) + m.c (m.b k) + 1 ≤ m.c k

variable {cap B op isLeaf} {m : Mem}

theorem step_mono {m m' : Mem} {pc : Nat} (hS : Step cap B op m pc m') (k : Nat)
    (hv : m.v k = true) : m'.v k = true ∧ m'.c k ≤ m.c k := by
  rcases hS.2 k with ⟨h1, h2, _, _⟩ | ⟨j, _, _, _, _, _, _, hdec, hv', _, _⟩
  · exact ⟨h1 ▸ hv, h2 ▸ Nat.le_refl _⟩
  · rcases hdec with h | h
    · rw [hv] at h; contradiction
    · exact ⟨hv', Nat.le_of_lt h⟩

/-- **O7.a Invariant preservation.**  Every EDI03 tick from a valid `pc`
preserves semantic addressing, address bounds, child validity and the strict
cost decrease along child pointers. -/
theorem step_preserves_inv (hop : ∀ x y, x < cap → y < cap → op x y < cap)
    {m m' : Mem} {pc : Nat} (hpc : pc < cap) (I : MemInv cap B op isLeaf m)
    (hS : Step cap B op m pc m') : MemInv cap B op isLeaf m' := by
  constructor
  · intro k hv
    rcases hS.2 k with ⟨h1, _, _, _⟩ | ⟨j, hj, _, _, hk, _⟩
    · exact I.bound k (h1 ▸ hv)
    · exact hk ▸ hop _ _ hpc hj
  · intro k hv
    rcases hS.2 k with ⟨h1, h2, _, _⟩ | ⟨j, _, _, _, _, hB, hc, _⟩
    · rw [h2]; exact I.costB k (h1 ▸ hv)
    · rw [hc]; exact hB
  · intro k hl
    rw [hS.1] at hl
    obtain ⟨hv, hc, hL⟩ := I.leafOk k hl
    rcases hS.2 k with ⟨h1, h2, _, _⟩ | ⟨j, _, _, _, _, _, _, hdec, _⟩
    · exact ⟨h1 ▸ hv, h2 ▸ hc, hL⟩
    · rcases hdec with h | h
      · rw [hv] at h; contradiction
      · omega
  · intro k hv hnl
    rw [hS.1] at hnl
    rcases hS.2 k with ⟨h1, h2, h3, h4⟩ | ⟨j, hj, vpc, vj, hk, _, hc, _, _, ha, hb⟩
    · obtain ⟨ha, hb, va, vb, hopk, hcost⟩ := I.node k (h1 ▸ hv) hnl
      obtain ⟨va', ca'⟩ := step_mono hS _ va
      obtain ⟨vb', cb'⟩ := step_mono hS _ vb
      rw [h3, h4, h2]
      exact ⟨ha, hb, va', vb', hopk, by omega⟩
    · obtain ⟨va', ca'⟩ := step_mono hS _ vpc
      obtain ⟨vb', cb'⟩ := step_mono hS _ vj
      rw [ha, hb, hc]
      exact ⟨hpc, hj, va', vb', hk, by omega⟩

/-- **O7.b Acyclicity.**  Child pointers strictly decrease cost, so the
dependency graph of valid non-leaf entries has no cycles (cost is a ranking). -/
theorem children_rank_lower (I : MemInv cap B op isLeaf m) (k : Nat)
    (hv : m.v k = true) (hnl : m.leaf k = false) :
    m.c (m.a k) < m.c k ∧ m.c (m.b k) < m.c k := by
  obtain ⟨_, _, _, _, _, h⟩ := I.node k hv hnl
  omega

/-- Iterated child pointer (following `a` or `b` according to a path). -/
def follow (m : Mem) : List Bool → Nat → Nat
  | [], k => k
  | d :: p, k => follow m p (if d then m.b k else m.a k)

def child (m : Mem) (d : Bool) (k : Nat) : Nat := if d then m.b k else m.a k

/-- Every node visited before the last step of the path is a non-leaf. -/
def NonleafPath (m : Mem) : List Bool → Nat → Prop
  | [], _ => True
  | d :: p, k => m.leaf k = false ∧ NonleafPath m p (child m d k)

/-- Following `p` pointers from a valid address lowers the cost by at least
the path length and stays inside valid memory. -/
theorem follow_rank (I : MemInv cap B op isLeaf m) :
    ∀ (p : List Bool) (k : Nat), m.v k = true → NonleafPath m p k →
      m.c (follow m p k) + p.length ≤ m.c k ∧ m.v (follow m p k) = true := by
  intro p
  induction p with
  | nil => intro k hv _; exact ⟨by simp [follow], hv⟩
  | cons d p ih =>
    intro k hv ⟨hl, hp⟩
    obtain ⟨_, _, va, vb, _, hcost⟩ := I.node k hv hl
    have hvc : m.v (child m d k) = true := by cases d <;> simpa [child]
    have hcc : m.c (child m d k) + 1 ≤ m.c k := by cases d <;> simp [child] <;> omega
    obtain ⟨h1, h2⟩ := ih (child m d k) hvc hp
    have hf : follow m (d :: p) k = follow m p (child m d k) := rfl
    rw [hf, List.length_cons]
    exact ⟨by omega, h2⟩

/-- No pointer path of positive length returns to its start. -/
theorem no_pointer_cycle (I : MemInv cap B op isLeaf m) (p : List Bool) (k : Nat)
    (hp : p ≠ []) (hv : m.v k = true) (hn : NonleafPath m p k) : follow m p k ≠ k := by
  intro h
  have := (follow_rank I p k hv hn).1
  rw [h] at this
  cases p with
  | nil => exact hp rfl
  | cons _ _ => simp at this; omega

/-! ### Well-founded evaluation of the dependency graph -/

/-- Reconstruct the stored formula at address `k` (fuel-bounded, as in the
Python recursive `evalp`). -/
def recon (m : Mem) : Nat → Nat → Tree Nat
  | 0, k => .leaf k
  | f+1, k => if m.leaf k then .leaf k else .node (recon m f (m.a k)) (recon m f (m.b k))

/-- Leaf cost for reconstruction: genuine leaves cost 0; any other address used
as a leaf would cost `B` (i.e. is forbidden under the bound). -/
def leafCost (B : Nat) (isLeaf : Nat → Bool) : Nat → Nat := fun l => if isLeaf l then 0 else B

/-- **O7.c Well-founded evaluation.**  With fuel above the stored cost,
reconstruction terminates, realizes exactly the function named by the address,
and costs no more than the stored cost (and only uses genuine leaves). -/
theorem recon_correct (I : MemInv cap B op isLeaf m) :
    ∀ f k, m.v k = true → m.c k < f →
      (recon m f k).sem id op = k ∧ (recon m f k).cost (leafCost B isLeaf) 1 ≤ m.c k := by
  intro f
  induction f with
  | zero => intro k _ h; omega
  | succ f ih =>
    intro k hv hf
    simp only [recon]
    split
    · next hl =>
      obtain ⟨_, hc, hL⟩ := I.leafOk k hl
      simp [Tree.sem, Tree.cost, leafCost, hL]
    · next hl =>
      have hl' : m.leaf k = false := by simpa using hl
      obtain ⟨_, _, va, vb, hop, hcost⟩ := I.node k hv hl'
      obtain ⟨sa, ca⟩ := ih (m.a k) va (by omega)
      obtain ⟨sb, cb⟩ := ih (m.b k) vb (by omega)
      simp only [Tree.sem, Tree.cost]
      rw [sa, sb]
      exact ⟨hop, by omega⟩

/-! ### Stable references -/

/-- **O7.d Stable references.**  Along any run of EDI03 ticks from an invariant
state, a valid address stays valid, its cost never increases, and the formula
reconstructed from it always denotes the function named by the address — even
though its stored children may be replaced. -/
theorem stable_reference (hop : ∀ x y, x < cap → y < cap → op x y < cap)
    (ms : Nat → Mem) (pcs : Nat → Nat) (hpc : ∀ t, pcs t < cap)
    (I0 : MemInv cap B op isLeaf (ms 0)) (hS : ∀ t, Step cap B op (ms t) (pcs t) (ms (t+1)))
    (k : Nat) (t₀ : Nat) (hv : (ms t₀).v k = true) :
    ∀ t, t₀ ≤ t → MemInv cap B op isLeaf (ms t) ∧ (ms t).v k = true ∧ (ms t).c k ≤ (ms t₀).c k ∧
      (recon (ms t) ((ms t).c k + 1) k).sem id op = k := by
  have Iall : ∀ t, MemInv cap B op isLeaf (ms t) := by
    intro t; induction t with
    | zero => exact I0
    | succ t ih => exact step_preserves_inv hop (hpc t) ih (hS t)
  intro t ht
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le ht
  induction d with
  | zero =>
    exact ⟨Iall _, hv, Nat.le_refl _, (recon_correct (Iall _) _ k hv (Nat.lt_succ_self _)).1⟩
  | succ d ih =>
    obtain ⟨_, hv', hc', _⟩ := ih (by omega)
    obtain ⟨hv'', hc''⟩ := step_mono (hS (t₀ + d)) k hv'
    rw [← Nat.add_assoc]
    exact ⟨Iall _, hv'', by omega,
      (recon_correct (Iall _) _ k hv'' (Nat.lt_succ_self _)).1⟩

end Memory

end EDI
